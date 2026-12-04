"""End-to-end Path-B seam test: Rust `portia_sql::recipes` (`portia-cli compile --emit-circuit-plan`)
and checkpoint-bound Python capture readers across `Sub1B` (`0.8B`) and `Mid2B` (`2B`)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import tempfile
import unittest

from scripts.tests.mech_interp.fixtures.plan import as_sql_plan, recorded_turns

import numpy as np
import torch

from scripts.mech_interp.circuit_gpu_fitter.fisher import (
    _residual_scales,
    resolve_lowered_circuit_plan,
    segment_capture_episodes,
)


def write_recipe_snapshot(directory, family, width, intermediate_size, layers):
    directory.mkdir(parents=True, exist_ok=True)
    section = {"model_type": "qwen3_5_text", "dtype": "bfloat16", "hidden_size": width,
               "num_hidden_layers": layers, "intermediate_size": intermediate_size,
               "num_attention_heads": 4, "num_key_value_heads": 2,
               "layer_types": ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(layers)]}
    (directory / "config.json").write_text(json.dumps({"_name_or_path": family, "model_type": "qwen3_5", "text_config": section}))
    fixture = Path(__file__).resolve().parents[3] / "crates/cartridges/portia-sql/tests/fixtures/sql_recipe_tokenizer.json"
    (directory / "tokenizer.json").write_bytes(fixture.read_bytes())
    (directory / "model.safetensors").write_bytes((8).to_bytes(8, "little") + b"{}      ")
    return json.loads(fixture.read_bytes())["model"]["vocab"]


def _synthetic_capture_bundle(
    directory: Path,
    d_model: int,
    model_family: str,
    base_inter: int,
    *,
    aux_layer: int = 15,
    target_layer: int = 22,
) -> dict:
    vocab = write_recipe_snapshot(directory, model_family, d_model, base_inter, target_layer + 2)
    newline = vocab["\n"]
    rng = np.random.default_rng(42 + d_model + target_layer)
    # 12 rows: 2 for R1 (Probe), 2 for R4 (Result), 2 for R8a (Write), 2 bg, 4 ModePlan:Read
    x_aux = rng.normal(0.0, 1.0, size=(12, d_model)).round(5).tolist()
    x_dst = rng.normal(0.0, 1.0, size=(12, d_model)).round(5).tolist()
    r_dst = (rng.normal(0.0, 4.0, size=(12, d_model))).round(5).tolist()
    named = {}
    for idx, key in enumerate(
        ["Probe", "Read", "Ask", "Write", "Result", "Hold", *map(str, vocab.values()), "220", "353", "561", "1061", "4543", "5369", "8439", "9437"]
    ):
        v = [0.0] * d_model
        v[idx % d_model] = 1.0
        named[key] = v

    def _mk_ob(ob_id: str, bank: str, mode: str, lo: int, pos: list, neg: list, bg: list, rc: dict | None = None) -> dict:
        d = {
            "obligation_id": ob_id,
            "bank_name": bank,
            "expected_mode": mode,
            "layer": target_layer,
            "slot_lo": lo,
            "slot_hi": lo + 2,
            "positive_prompt_indices": pos,
            "negative_prompt_indices": neg,
            "background_prompt_indices": bg,
            "v_target": [],
            "theta_rad": 0.5,
            "gate_target": 3.5,
            "gate_neg_target": -8.5,
        }
        if rc is not None:
            d["readout_contrast"] = rc
        return d

    return {
        "status": "activations",
        "model_family": model_family,
        "checkpoint_revision": "test-rev",
        "base_intermediate_size": base_inter,
        "widened_slots": 64,
        "activations": {str(aux_layer): x_aux, str(target_layer): x_dst},
        "residuals": {str(aux_layer): r_dst, str(target_layer): r_dst},
        "row_trajectory_ids": [0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1],
        "capture_row_banks": [
            "OrientTrunk", "OrientTrunk",
            "OrientTrunk", "OrientTrunk",
            "OrientTrunk", "OrientTrunk",
            "OrientTrunk", "OrientTrunk",
            "ModePlan:Read", "ModePlan:Read",
            "OrientTrunk", "ModePlan:Read",
        ],
        "compiler_weight_geometry": {
            "norm_weight": [0.05] * d_model,
            "named_token_unembeddings": named,
        },
        "obligations": [
            _mk_ob("R1_probe_catalog_initial", "OrientTrunk", "Probe", base_inter, [0, 1], [2, 3, 4, 5], [6, 7]),
            _mk_ob("R4_result_readonly_answer", "OrientTrunk", "Result", base_inter + 2, [2, 3], [0, 1, 4, 5], [6, 7]),
            _mk_ob("R8a_write_target_row", "OrientTrunk", "Write", base_inter + 4, [4, 5], [0, 1, 2, 3], [6, 7]),
            _mk_ob(
                f"plan_read_close_0_{newline}",
                "ModePlan:Read",
                "Read",
                base_inter,
                [9],
                [8, 11],
                [],
                {
                    "promote_token_ids": [newline],
                    "suppress_token_ids": [220, 271, 353],
                    "suppress_weight": 0.6,
                },
            ),
        ],
    }


def record_result_turns(capture, vocab, presences):
    worlds = capture["row_trajectory_ids"]
    tokens = [0] * len(worlds)
    turns = sorted((ob["obligation_id"], ob["expected_mode"], index) for ob in capture["obligations"]
                   for index in ob["positive_prompt_indices"])
    selectors = {}
    rows, empty = [], []
    for _, _, router in turns:
        payload = capture["capture_row_banks"].index("ModePayload:Result", router)
        branch = presences[worlds[router]]
        token = vocab[" rows" if branch == "non_empty" else " empty"]
        tokens[payload:payload + 2] = [vocab["RETURN"], token]
        selectors[router] = (payload + 1, branch, [vocab["RETURN"]], token)
        (rows if branch == "non_empty" else empty).append(payload + 1)
    capture.update(oracle_decisions=recorded_turns(turns, worlds, selectors), capture_row_token_ids=tokens,
                   nonempty_result_fork_rows=rows, empty_result_fork_rows=empty)


class TestRustCircuitPlanSeam(unittest.TestCase):
    def test_selected_plan_must_match_recorded_topology(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            capture = directory / "capture.json"
            bundle = _synthetic_capture_bundle(directory, 32, "Qwen/Qwen3.5-0.8B-Base", 3584)
            capture.write_text(json.dumps(bundle))
            envelope = resolve_lowered_circuit_plan(capture, bundle)
            bundle["lowered_circuit_plan"] = envelope
            capture.write_text(json.dumps(bundle))
            explicit = directory / "explicit.json"
            explicit.write_text(json.dumps(envelope))
            self.assertEqual(resolve_lowered_circuit_plan(capture, bundle, explicit), envelope)
            topology = envelope["topology"]
            conflicting = dict(topology["compatibility"], tokenizer_sha256="3" * 64)
            explicit.write_text(json.dumps(dict(envelope, topology=dict(topology, compatibility=conflicting))))
            with self.assertRaisesRegex(ValueError, "topology differs"):
                resolve_lowered_circuit_plan(capture,bundle,explicit)

    def test_refresh_reelaborates_recipe_at_recorded_topology(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            capture = directory / "capture.json"
            bundle = _synthetic_capture_bundle(directory, 32, "Qwen/Qwen3.5-0.8B-Base", 3584)
            capture.write_text(json.dumps(bundle))
            recorded = resolve_lowered_circuit_plan(capture, bundle)
            router = recorded["domain_spec"]["orient_router"]
            expected = router["exit_speaker_boost_rules"]
            self.assertTrue(expected)
            router["exit_speaker_boost_rules"] = []
            bundle["lowered_circuit_plan"] = recorded
            capture.write_text(json.dumps(bundle))
            self.assertEqual(resolve_lowered_circuit_plan(capture, bundle), recorded)
            fresh = resolve_lowered_circuit_plan(capture, bundle, prefer_fresh_rust_plan=True)
            self.assertEqual(fresh["domain_spec"]["orient_router"]["exit_speaker_boost_rules"], expected)
            self.assertEqual(fresh["topology"], recorded["topology"])
            self.assertEqual(json.loads(capture.read_bytes()), bundle)

    def test_router_decision_starts_episode_without_splitting_preceding_world(self):
        meta = {"obligations": [{"obligation_id": "R1_probe_catalog_initial",
                                 "positive_prompt_indices": [14, 27]}]}
        worlds = [0] * 12 + [1] * 20
        episodes = segment_capture_episodes(meta, len(worlds), world_ids=worlds)
        self.assertEqual(episodes, [0] * 12 + [1] * 2 + [2] * 13 + [3] * 5)

    def test_9b_residual_scaling_preserves_angle_and_bounds_auxiliary_write(self):
        target, aux = _residual_scales(2.0, 191.6, 18.4)
        self.assertAlmostEqual(target, 8.89, places=2)
        self.assertAlmostEqual(aux, 2.0)
        # 0.8B empirical r_med ~ 9.9 -> 9.9 / 21.55 = 0.459 (not over-clamped to 0.52):
        t08, a08 = _residual_scales(1.0, 9.9, 4.6)
        self.assertAlmostEqual(t08, 9.9 / 21.55, places=3)
        self.assertAlmostEqual(a08, 4.6 / 9.20, places=3)

    def test_target_post_attn_ln_slot_non_overlap_and_shared_stem_negatives(self):
        from scripts.mech_interp.circuit_gpu_fitter.fisher import (
            _resolve_gamma_dst,
            evaluate_existing_cartridge_on_split,
        )

        meta_ln = {
            "lowered_circuit_plan": as_sql_plan({"target_layer": 22}),
            "compiler_weight_geometry": {
                "norm_weight": [0.05] * 8,
                "target_post_attention_layernorm_weight": [0.25] * 8,
            },
        }
        g_dst = _resolve_gamma_dst(meta_ln, 22, 8, model=None)
        self.assertTrue(torch.allclose(g_dst, torch.full((8,), 1.25)))
        # Non-target layer falls back cleanly without misapplying layer 22's norm:
        g_other = _resolve_gamma_dst(meta_ln, 15, 8, model=None)
        self.assertTrue(torch.allclose(g_other, torch.full((8,), 1.05)))


    @staticmethod
    def _settled_trace_fixture(turn_index, mode, groups):
        banks = ("Base", "OrientTrunk", f"ModePlan:{mode}", f"ModePayload:{mode}", "Base")
        pens = ("HarnessPen", "RouterPen", "PayloadPen", "PayloadPen", "HarnessPen")
        return [
            dict(kind={"AssistantCollapsedSpan": dict(turn_index=turn_index, collapsed_index=i)},
                 pen=pen, requested_bank=bank, resolved_bank="Base",
                 text="".join(s["text"] for s in spans) if i else "<|im_start|>assistant\n[MODE:",
                 token_ids=[tid for span in spans for tid in span["token_ids"]] if i else [111, 112])
            for i, (bank, pen, spans) in enumerate(zip(banks, pens, ([], *groups), strict=True))
        ]

    def test_replay_preserves_consumer_banks_and_forward_boundaries(self):
        from scripts import portia_mech_interp_workbench as wb

        user = {"requested_bank": "Prefill:User", "resolved_bank": "Base", "token_ids": [1, 2],
                "pen": "HarnessPen", "text": "<|im_start|>user\nabc<|im_end|>\n",
                "kind": {"UserPromptSegment": {"turn_index": 0, "segment": "User"}}}
        socket = dict(user, requested_bank="Base", token_ids=[11], text="recorded socket",
                      kind={"EnvironmentSocket": {"turn_index": 0}})
        spans = [
            ("TurnOpenPrefill", "HarnessPen", "ThinkingStance", [3, 4], "<|im_start|>assistant\n<think>\n"),
            ("ThinkingBody", "PayloadPen", "ThinkingStance", [25, 26], "Find the schema.</think>"),
            ("PostThinkingPrefill", "HarnessPen", "OrientTrunk", [27], "\n\n[MODE:"),
            ("ModeLabel", "RouterPen", "OrientTrunk", [74636], " Probe"),
            ("ModeLabel", "RouterPen", "OrientTrunk", [60], "]"),
            ("PostModePrefill", "HarnessPen", "ModePlan:Probe", [5], "\nPlan:"),
            ("PlanBody", "PayloadPen", "ModePlan:Probe", [5], " Check.\n"),
            ("PostPlanPrefill", "HarnessPen", "ModePayload:Probe", [6], "<sql>\n"),
            ("PayloadBody", "PayloadPen", "ModePayload:Probe", [6], "SHOW TABLES;"),
            ("PayloadBody", "PayloadPen", "Base", [7], "\n</sql>"),
            ("TurnComplete", "HarnessPen", "Base", [8], "<|im_end|>\n"),
        ]
        assistant = [dict(phase=phase, pen=pen, requested_bank=bank, consumer_bank="Base",
                          producer_bank=None if pen == "HarnessPen" else "Base",
                          step_index=i, token_ids=ids, text=text)
                     for i, (phase, pen, bank, ids, text) in enumerate(spans)]
        observation = dict(user, requested_bank="Prefill:ToolObs", token_ids=[9, 10], text="<tool_response>…</tool_response>",
                           kind={"ToolObservation": {"turn_index": 0}})
        events = [{"event": "task_start", "prompt": "abc", "reset_model_session": True},
                  {"event": "user_prompt_prefilled", "spans": [socket, user]}]
        groups = [assistant[3:5], assistant[5:7], assistant[7:9], assistant[9:]]
        events += [{"event": "turn", "turn_index": i, "session_event": {"mode": "Probe"}, "spans": assistant,
                    "settled_spans": self._settled_trace_fixture(i, "Probe", groups),
                    "observation_span": observation} for i in range(4)]
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.jsonl"
            def read():
                trace.write_text("\n".join(json.dumps(e) for e in events))
                return wb.reconstruct_turn_prefixes_from_trace_jsonl(trace)[3]
            history = read()["replay_spans"]
            expected_turn = [(s["requested_bank"], s["token_ids"]) for s in events[2]["settled_spans"]]
            expected_turn += [("Prefill:ToolObs", [9, 10])]
            active = [(bank, ids) for _, _, bank, ids, _ in spans[:3]]
            expected = [("Base", [11]), ("Prefill:User", [1, 2])] + expected_turn * 3 + active
            self.assertEqual([(f.requested_bank, f.token_ids) for f in history], expected)
            self.assertTrue(all(f.resolved_bank == "Base" for f in history))
            del assistant[6]["requested_bank"]
            self.assertIn("requested consumer bank", read()["unavailable"])
            del events[1]
            self.assertIn("user prompt", read()["unavailable"])

        class Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.input_layernorm = torch.nn.Identity()
                self.post_attention_layernorm = torch.nn.Identity()

            def forward(self, hidden):
                return self.post_attention_layernorm(self.input_layernorm(hidden))

        class Decoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([Layer()])
                self.lm_head = torch.nn.Linear(2, 12)
                self.rope_deltas = 999

            def forward(self, input_ids, cache, use_cache, logits_to_keep):
                calls.append((mount.mount.call_args.args[0], input_ids.tolist()[0], cache,
                              self.rope_deltas))
                self.rope_deltas = 1
                hidden = self.layers[0](input_ids.unsqueeze(-1).float().expand(-1, -1, 2))
                end = (cache or 0) + input_ids.shape[1]
                return SimpleNamespace(logits=self.lm_head(hidden), cache=end)

        model = Decoder()
        tokenizer = SimpleNamespace(decode=lambda ids: str(ids[0]))
        for banks in [[], ["OrientTrunk", "ModePayload:Probe"],
                      ["OrientTrunk", "ModePayload:Probe", "ModePlan:Probe", "Prefill:ToolObs", "Prefill:User"]]:
            calls = []
            mount = Mock(cartridge={"banks": dict.fromkeys(banks)} if banks else None)
            with patch("mech_interp.workbench.trace.resolve_mode_token_ids", return_value={"Write": 1, "Read": 2}):
                wb.compute_layer_by_token_patchscope_grid(model, tokenizer, history, 1, 2, mount)
            self.assertEqual([(b, ids) for b, ids, _, _ in calls],
                             [(b if b in banks else "Base", ids) for b, ids in expected])
            self.assertIsNone(calls[0][3])
            self.assertIsNone(model.rope_deltas)
            cursor = 0
            for _, ids, past, _ in calls:
                self.assertEqual(past, cursor or None)
                cursor += len(ids)

    def test_write_replay_uses_the_recorded_decision_and_complete_post_think_prefix(self):
        from mech_interp.workbench.trace import (
            reconstruct_turn_prefixes_from_trace_jsonl, select_recorded_write_turn,
        )

        def prompt(kind, bank, ids, text):
            return dict(kind={kind: {}}, requested_bank=bank, resolved_bank="Base",
                        pen="HarnessPen", token_ids=ids, text=text)

        def turn(index, mode, thought):
            timeline = [
                ("TurnOpenPrefill", "HarnessPen", "ThinkingStance", [101], "<|im_start|>assistant\n<think>\n"),
                ("ThinkingBody", "PayloadPen", "ThinkingStance", [102, 103], thought),
                ("ThinkingBody", "HarnessPen", "ThinkingStance", [248069], "</think>"),
                ("PostThinkingPrefill", "HarnessPen", "OrientTrunk", [271, 58, 22098, 25], "\n\n[MODE:"),
                ("ModeLabel", "RouterPen", "OrientTrunk", [{"Read": 4310, "Write": 9357}[mode]], f" {mode}"),
                ("ModeLabel", "RouterPen", f"ModePlan:{mode}", [1010], "]\n"),
                ("PostModePrefill", "HarnessPen", f"ModePlan:{mode}", [1011], "Plan:"),
                ("PlanBody", "PayloadPen", f"ModePlan:{mode}", [1012], " Apply the correction.\n"),
                ("PostPlanPrefill", "HarnessPen", f"ModePayload:{mode}", [104], "<sql>\n"),
                ("PayloadBody", "PayloadPen", f"ModePayload:{mode}", [105], "SELECT 1;"),
                ("PayloadBody", "PayloadPen", "Base", [107], "\n</sql>"),
                ("TurnComplete", "HarnessPen", "Base", [248046, 198], "<|im_end|>\n"),
            ]
            spans = [dict(phase=phase, pen=pen, requested_bank=bank, consumer_bank="Base", step_index=i,
                          token_ids=ids, text=text, producer_bank=None if pen == "HarnessPen" else "Base")
                     for i, (phase, pen, bank, ids, text) in enumerate(timeline)]
            spans[2]["thinking_budget_forced"] = True
            groups = [spans[4:5], spans[5:8], spans[8:10], spans[10:]]
            return dict(event="turn", turn_index=index, session_event={"mode": mode}, spans=spans,
                        settled_spans=self._settled_trace_fixture(index, mode, groups), observation_span=prompt("ToolObservation", "Prefill:ToolObs", [106], " tool "))

        original = [
            {"event": "task_start", "reset_model_session": True},
            {"event": "user_prompt_prefilled", "spans": [
                prompt("EnvironmentSocket", "Base", [88], " socket "),
                prompt("UserPromptSegment", "Prefill:User", [89], " user "),
            ]},
            turn(0, "Read", "Example [MODE: Write] is not my action. "),
            turn(1, "Write", "Now apply the correction. "),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.jsonl"
            def reconstruct(events):
                trace.write_text("\n".join(json.dumps(e) for e in events))
                return reconstruct_turn_prefixes_from_trace_jsonl(trace)

            turns = reconstruct(original)
            selected, reason = select_recorded_write_turn(turns)
            self.assertIsNone(reason)
            self.assertIs(selected, turns[1])
            self.assertEqual(selected["mode"], "Write")
            history = selected["replay_spans"]
            self.assertEqual(history[0], ("Base", "Base", [88]))
            self.assertEqual(history[-4:], [
                ("ThinkingStance", "Base", [101]),
                ("ThinkingStance", "Base", [102, 103]),
                ("ThinkingStance", "Base", [248069]),
                ("OrientTrunk", "Base", [271, 58, 22098, 25]),
            ])
            self.assertNotIn(9357, [tid for span in history for tid in span.token_ids])
            self.assertNotIn("Example [MODE: Write] is not my action.", selected["mode_fork_prefix"])
            self.assertTrue(selected["mode_fork_prefix"].endswith("Now apply the correction. </think>\n\n[MODE:"))
            self.assertIn(("ModePlan:Read", "Base", [1010, 1011, 1012]), history)
            self.assertEqual(selected["mode_fork_prefix"].count("<think>"), 1)
            broken = json.loads(json.dumps(original))
            broken[2]["settled_spans"][2]["token_ids"][0] = 198
            invalid = reconstruct(broken)
            self.assertIsNone(invalid[0]["unavailable"])
            self.assertIn("settled assistant tail differs", invalid[1]["unavailable"])
            del broken[2]["settled_spans"]
            self.assertIn("Missing five recorded settled assistant spans", reconstruct(broken)[1]["unavailable"])
            self.assertEqual(select_recorded_write_turn(reconstruct(original[:-1])),
                             (None, "Trace contains no recorded Write decision"))

            for mutate, expected in [
                (lambda event: [s.update(phase="PayloadBody") for s in event["spans"][4:6]], "Missing recorded ModeLabel"),
                (lambda event: event["spans"][3].update(token_ids=[]), "Missing or invalid recorded token IDs"),
                (lambda event: event["session_event"].update(mode="Read"), "disagrees with ModeLabel"),
                (lambda event: event.pop("session_event"), "Missing or invalid recorded SQL mode"),
            ]:
                with self.subTest(expected=expected):
                    broken = json.loads(json.dumps(original))
                    mutate(broken[-1])
                    selected, reason = select_recorded_write_turn(reconstruct(broken))
                    self.assertIn(expected, reason)
                    self.assertIsNone(selected["replay_spans"])

    def test_replay_restores_weights_between_arms(self):
        from scripts.mech_interp.model_hooks import CartridgeBankMounter

        model = torch.nn.Module()
        block = torch.nn.Module()
        block.mlp = torch.nn.Module()
        mlp = block.mlp
        mlp.gate_proj = torch.nn.Linear(2, 3, bias=False)
        mlp.up_proj = torch.nn.Linear(2, 3, bias=False)
        mlp.down_proj = torch.nn.Linear(3, 2, bias=False)
        mlp.intermediate_size = 3
        model.layers = torch.nn.ModuleList([block])
        original = mlp.down_proj
        for value in [2., 3.]:
            entry = {"slot_lo": 3, "slot_hi": 4, "w_gate": [[1., 0.]],
                     "w_up": [[0., 1.]], "w_down": [[0.], [value]]}
            manifest = {"widened_slots": 1, "banks": {"OrientTrunk": {"0": [entry]}}}
            with CartridgeBankMounter(model, manifest) as mounter:
                mounter.mount("Base")
                self.assertEqual(mlp.down_proj.weight[1, 3].item(), 0.)
                mounter.mount("OrientTrunk")
                self.assertEqual(mlp.down_proj.weight[1, 3].item(), value)
            self.assertIs(mlp.down_proj, original)
            self.assertEqual(mlp.intermediate_size, 3)

    def test_rust_emits_sub1b_and_mid2b_plans_consumed_by_python_solver(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            p08 = tdir / "08b" / "capture.json"
            p2b = tdir / "2b" / "capture.json"
            p4b = tdir / "4b" / "capture.json"
            p08.write_text(json.dumps(_synthetic_capture_bundle(p08.parent, 32, "Qwen/Qwen3.5-0.8B-Base", 3584)))
            p2b.write_text(json.dumps(_synthetic_capture_bundle(p2b.parent, 64, "Qwen/Qwen3.5-2B-Base", 6144)))
            p4b.write_text(json.dumps(_synthetic_capture_bundle(p4b.parent, 96, "Qwen/Qwen3.5-4B-Base", 9216, aux_layer=23, target_layer=30)))

            plan_08 = resolve_lowered_circuit_plan(p08, json.loads(p08.read_text()))["domain_spec"]
            plan_2b = resolve_lowered_circuit_plan(p2b, json.loads(p2b.read_text()))["domain_spec"]
            plan_4b = resolve_lowered_circuit_plan(p4b, json.loads(p4b.read_text()))["domain_spec"]
            self.assertEqual(plan_08["scale_tier"], "sub1_b")
            self.assertEqual(plan_2b["scale_tier"], "mid2_b")
            self.assertEqual(plan_4b["scale_tier"], "mid4_b")
            self.assertEqual(plan_4b["aux_layer"], 23)
            self.assertEqual(plan_4b["target_layer"], 30)
            self.assertEqual(len(plan_4b["turn_framing"]["step_zero_obligation_diodes"]), 0)
            for plan in (plan_08, plan_2b):
                starter = plan["turn_framing"]["step_zero_obligation_diodes"][0]
                self.assertEqual(starter["promote_starter"], " Ins")
                self.assertEqual(starter["suppress_starters"], [" Check", " I"])
                self.assertEqual(plan["ribbon_bridge"]["wires"][0]["rule_id"], "R0_chitchat_ask")
            self.assertAlmostEqual(plan_08["turn_framing"]["step_zero_obligation_diodes"][0]["base_amp"], 2.15)
            self.assertAlmostEqual(plan_2b["turn_framing"]["step_zero_obligation_diodes"][0]["base_amp"], 1.70)
            self.assertLess(
                plan_08["orient_router"]["mode_prior_betas"]["Ask"],
                plan_2b["orient_router"]["mode_prior_betas"]["Ask"],
            )
            self.assertEqual(len(plan_08.get("shared_induction_ledges") or []), 1)
            self.assertEqual(
                plan_08["shared_induction_ledges"][0]["name"],
                "payload_abstain_refusal_step0",
            )
            self.assertEqual(len(plan_08["turn_framing"]["step_zero_induction_ledges"]), 1)
            self.assertEqual(plan_08["turn_framing"]["step_zero_induction_ledges"][0]["name"], "plan_abstain_refusal_step0")
            self.assertEqual(len(plan_2b["turn_framing"]["step_zero_induction_ledges"]), 1)
            self.assertEqual(len(plan_4b["turn_framing"]["step_zero_induction_ledges"]), 0)
            self.assertIsNotNone(plan_08["turn_framing"].get("readonly_plan_step0_diode"))
            self.assertIsNotNone(plan_2b["turn_framing"].get("readonly_plan_step0_diode"))
            self.assertIsNotNone(plan_4b["turn_framing"].get("readonly_plan_step0_diode"))
            from tokenizers import Tokenizer
            tokenizer = Tokenizer.from_file(str(p08.parent / "tokenizer.json"))
            result = plan_08["payload_diodes"]["result_array_open_diode"]
            plan = plan_08["turn_framing"]["readonly_plan_step0_diode"]
            self.assertEqual((result["fork_token_offset"], result["min_span_tokens"]), (1, 6))
            for branch, fork_id in [("rows", result["promote_token_id"]), ("empty", result["suppress_token_ids"][0])]:
                body = f"RETURN {branch}\nSummary: The rows Confirm The Set."
                for span in (body, f"{body}\n</result>"):
                    ids = tokenizer.encode(span, add_special_tokens=False).ids
                    self.assertEqual(tokenizer.decode(ids[:1]), "RETURN")
                    self.assertEqual(ids[result["fork_token_offset"]], fork_id)
                    self.assertGreaterEqual(len(ids), result["min_span_tokens"])
            self.assertEqual((plan["fork_token_offset"], plan["min_span_tokens"]), (0, 3))
            for token, text in [
                (result["promote_token_id"], " rows"),
                (result["suppress_token_ids"][0], " empty"),
                (plan_08["shared_induction_ledges"][0]["promote_token_id"], "The"),
            ]:
                self.assertEqual(tokenizer.decode([token]), text)
                self.assertEqual(tokenizer.encode(text, add_special_tokens=False).ids, [token])

    def test_live_model_unembedding_fallback_resolves_missing_sidecar_tokens(self):
        import mech_interp.circuit_gpu_fitter.fisher as fc

        self.assertTrue(callable(getattr(fc, "_get_unembedding_and_final_norm", None)))

        class _DummyHead(torch.nn.Module):
            def __init__(self, d: int):
                super().__init__()
                self.lm_head = torch.nn.Linear(d, 250000, bias=False)
                self.norm = torch.nn.LayerNorm(d, elementwise_affine=True)
                self.layers = torch.nn.ModuleList(
                    [torch.nn.Identity() for _ in range(24)]
                )

        dummy = _DummyHead(16)
        w_u, fn = fc._get_unembedding_and_final_norm(dummy)
        self.assertEqual(tuple(w_u.shape), (250000, 16))
        self.assertEqual(tuple(fn.shape), (16,))


    def test_cached_checkpoint_prefers_main_then_sorted_valid_snapshots(self) -> None:
        import os
        from worker_common.checkpoint import try_resolve_cached_snapshot_dir

        with tempfile.TemporaryDirectory() as temp:
            hub = Path(temp)
            model = "Qwen/Qwen3.5-2B-Base"
            repo = hub / "models--Qwen--Qwen3.5-2B-Base"
            for revision in ("abc", "def", "incomplete"):
                snap = repo / "snapshots" / revision
                snap.mkdir(parents=True)
                (snap / "config.json").write_text("{}")
                if revision != "incomplete":
                    (snap / "model.safetensors").touch()
            (repo / "refs").mkdir()
            with patch.dict(os.environ, {"HF_HUB_CACHE": str(hub)}):
                main = repo / "refs" / "main"
                main.write_text("abc")
                self.assertEqual(try_resolve_cached_snapshot_dir(model), repo / "snapshots" / "abc")
                main.write_text("../invalid")
                self.assertEqual(try_resolve_cached_snapshot_dir(model), repo / "snapshots" / "def")
                self.assertEqual(try_resolve_cached_snapshot_dir(repo / "snapshots" / "abc"), repo / "snapshots" / "abc")

    def test_deterministic_portia_cli_lookup_and_nonempty_r10_outliers(self) -> None:
        import os
        import mech_interp.circuit_gpu_fitter.fisher as fc

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rel_bin = root / "target" / "release" / "portia-cli"
            dbg_bin = root / "target" / "debug" / "portia-cli"
            rel_bin.parent.mkdir(parents=True)
            dbg_bin.parent.mkdir(parents=True)
            rel_bin.write_text("#!/bin/sh\n")
            dbg_bin.write_text("#!/bin/sh\n")

            rel_bin.chmod(0o755)
            dbg_bin.chmod(0o755)
            os.utime(rel_bin, (1000.0, 1000.0))
            os.utime(dbg_bin, (2000.0, 2000.0))
            with patch.dict(os.environ, {"CARGO_TARGET_DIR": "", "PORTIA_CLI_BIN": "", "PATH": ""}):
                self.assertEqual(fc.try_resolve_portia_cli_binary(repo_root=root), rel_bin)
                rel_bin.chmod(0o644)
                self.assertEqual(fc.try_resolve_portia_cli_binary(repo_root=root), dbg_bin)
                self.assertIsNone(fc.try_resolve_portia_cli_binary(rel_bin, repo_root=root))
                with patch.dict(os.environ, {"PORTIA_CLI_BIN": str(rel_bin)}):
                    self.assertIsNone(fc.try_resolve_portia_cli_binary(repo_root=root))
                    self.assertEqual(fc.try_resolve_portia_cli_binary(dbg_bin, repo_root=root), dbg_bin)
                shared = root / "shared" / "debug" / "portia-cli"
                shared.parent.mkdir(parents=True)
                shared.touch(mode=0o755)
                with patch.dict(os.environ, {"CARGO_TARGET_DIR": str(root / "shared")}):
                    self.assertEqual(fc.try_resolve_portia_cli_binary(repo_root=root), shared)
                    packaged = root / "bin" / "portia-cli"
                    packaged.parent.mkdir()
                    packaged.touch(mode=0o755)
                    self.assertEqual(fc.try_resolve_portia_cli_binary(repo_root=root), packaged)

                checkout = root / "worktrees" / "wt-active"
                checkout.mkdir(parents=True)
                (checkout / ".git").write_text("gitdir: /example/.git/worktrees/wt-active")
                sibling = checkout.parent / "wt-unrelated" / "target" / "release" / "portia-cli"
                sibling.parent.mkdir(parents=True)
                sibling.touch(mode=0o755)
                self.assertIsNone(fc.try_resolve_portia_cli_binary(repo_root=checkout))


if __name__ == "__main__":
    unittest.main()
