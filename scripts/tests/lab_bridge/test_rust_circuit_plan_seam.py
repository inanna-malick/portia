"""End-to-end Path-B seam test: Rust `portia_sql::recipes` (`portia-cli compile --emit-circuit-plan`)
-> Python `compile_fisher_cartridge_from_captures` across `Sub1B` (`0.8B`) and `Mid2B` (`2B`)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import tempfile
import unittest

from scripts.tests.mech_interp.fixtures.plan import as_sql_plan

import numpy as np
import torch

from scripts.mech_interp.fisher_compiler import (
    compile_fisher_cartridge_from_captures,
    _residual_scales,
    resolve_lowered_circuit_plan,
    segment_capture_episodes,
)


def write_recipe_snapshot(directory, family, width, intermediate_size, layers):
    directory.mkdir(parents=True, exist_ok=True)
    section = {"model_type": "qwen3_5_text", "dtype": "bfloat16", "hidden_size": width,
               "num_hidden_layers": layers, "intermediate_size": intermediate_size,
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
        ["Probe", "Read", "Ask", "Write", "Result", "Abstain", *map(str, vocab.values()), "220", "353", "561", "1061", "4543", "5369", "8439", "9437"]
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
                compile_fisher_cartridge_from_captures(capture, circuit_plan_path=explicit)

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
        from scripts.mech_interp.fisher_compiler import (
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

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shared_stem.json"
            bundle = _synthetic_capture_bundle(Path(tmp), 32, "Qwen/Qwen3.5-0.8B-Base", 3584)
            bundle["compiler_weight_geometry"]["target_post_attention_layernorm_weight"] = [0.12] * 32
            # Simulate shared warm stem row 2 (admissible for both Result and Write, so omitted from R8a neg_idx):
            bundle["obligations"][2]["negative_prompt_indices"] = [0, 1, 3]
            close = bundle["obligations"][-1]["readout_contrast"]["promote_token_ids"][0]
            closer = f"payload_read_close_0_{close}"
            bundle["obligations"].append({
                "obligation_id": closer,
                "bank_name": "ModePayload:Read",
                "expected_mode": "Read",
                "layer": 22,
                "slot_lo": 3584,
                "slot_hi": 3586,
                "positive_prompt_indices": [9],
                "negative_prompt_indices": [8, 11],
                "background_prompt_indices": [],
                "v_target": [],
                "theta_rad": 0.5,
                "gate_target": 3.5,
                "gate_neg_target": -8.5,
                "readout_contrast": {
                    "promote_token_ids": [close],
                    "competitor_by_row": {"9": 220, "11": 8439},
                    "suppress_token_ids": [],
                    "suppress_weight": 0.6,
                },
            })
            path.write_text(json.dumps(bundle))
            res = compile_fisher_cartridge_from_captures(
                path, fit_trajs={0}, guard_trajs={1}, include_mode_plan=True
            )
            banks = res["manifest"]["banks"]
            orient_hi = max(e["slot_hi"] for e in banks["OrientTrunk"]["22"])
            self.assertEqual(orient_hi, 3584 + res["orient_slots_used"])
            for bname in ("ModePlan:Read", "ModePayload:Read"):
                min_lo = min(e["slot_lo"] for e in banks[bname]["22"])
                self.assertGreaterEqual(
                    min_lo,
                    orient_hi,
                    f"{bname} slot_lo={min_lo} must not overlap OrientTrunk [3584..{orient_hi})",
                )
            x_all = torch.tensor(bundle["activations"]["22"], dtype=torch.float32)
            tensors = {
                "activations.15": torch.tensor(bundle["activations"]["15"], dtype=torch.float32),
                "activations.22": x_all,
                "residuals.15": torch.tensor(bundle["residuals"]["15"], dtype=torch.float32),
                "residuals.22": torch.tensor(bundle["residuals"]["22"], dtype=torch.float32),
            }
            split_eval = evaluate_existing_cartridge_on_split(
                res["manifest"], bundle, x_all, bundle["row_trajectory_ids"], {1}, tensors=tensors
            )
            self.assertIn("R8a_write_target_row", split_eval)
            self.assertIn(closer, split_eval)
            self.assertTrue(np.isfinite(split_eval["R8a_write_target_row"]["guard_pos"]["gate_min"]))
            self.assertTrue(np.isfinite(split_eval["R8a_write_target_row"]["guard_neg"]["gate_max"]))

    def test_result_interior_and_overlapping_world_folds_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.json"
            bundle = _synthetic_capture_bundle(Path(tmp), 32, "Qwen/Qwen3.5-0.8B-Base", 3584)
            path.write_text(json.dumps(bundle))
            with self.assertRaisesRegex(ValueError, "Fit and guard worlds overlap"):
                compile_fisher_cartridge_from_captures(path, fit_trajs={0, 1}, guard_trajs={1})
            bundle["obligations"][-1].update(
                bank_name="ModePayload:Result", obligation_id="payload_result_field_198"
            )
            path.write_text(json.dumps(bundle))
            with self.assertRaisesRegex(ValueError, "payload_result_field_198.*cannot contain weight slots.*recapture"):
                compile_fisher_cartridge_from_captures(path)

    def test_guard_capture_mutation_cannot_change_fitted_banks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.json"
            bundle = _synthetic_capture_bundle(Path(tmp), 32, "Qwen/Qwen3.5-0.8B-Base", 3584)
            path.write_text(json.dumps(bundle))
            plan = resolve_lowered_circuit_plan(path, bundle)
            plan["domain_spec"]["turn_framing"]["step_zero_induction_ledges"] = [{
                "name": "plan_read_fit_control",
                "bank_name": "ModePlan:Read",
                "preceding_bank_name": "OrientTrunk",
                "promote_token_id": 5369,
                "suppress_token_ids": [353],
                "base_amp": 1.0,
            }]
            bundle["lowered_circuit_plan"] = plan
            period = bundle["obligations"][-1]
            period["positive_prompt_indices"].append(11)
            period["negative_prompt_indices"].remove(11)
            period["readout_contrast"]["suppress_token_ids"] = []
            competitors = {"9": 220, "11": 561}
            period["readout_contrast"]["competitor_by_row"] = competitors

            def fit():
                path.write_text(json.dumps(bundle))
                return compile_fisher_cartridge_from_captures(path, fit_trajs={0}, guard_trajs={1})

            original = fit()
            fast = compile_fisher_cartridge_from_captures(path, fit_trajs={0}, guard_trajs={1}, router_only=True)
            self.assertEqual(set(fast["manifest"]["banks"]), {"OrientTrunk"})
            self.assertFalse(fast["coaxial_l15_metrics"])
            for layers in (bundle["activations"], bundle["residuals"]):
                for rows in layers.values():
                    for i, world in enumerate(bundle["row_trajectory_ids"]):
                        if world == 1:
                            rows[i] = [value * 100 for value in rows[i]]
            # Fit row 8 follows guard row 7 in the flat array, across a world reset.
            bundle["capture_row_banks"][7] = "ModePlan:Read"
            competitors["11"] = 1061
            changed = fit()
            self.assertTrue(original["manifest"]["banks"]["OrientTrunk"])
            self.assertEqual(original["manifest"]["banks"], changed["manifest"]["banks"])
            self.assertNotEqual(original["diagnostics"], changed["diagnostics"])

    def test_replay_preserves_consumer_banks_and_forward_boundaries(self):
        from scripts import portia_mech_interp_workbench as wb

        user = {"requested_bank": "Base", "resolved_bank": "Base", "token_ids": [1, 2], "pen": "HarnessPen"}
        spans = [
            ("TurnOpenPrefill", "HarnessPen", "OrientTrunk", [3, 4], "[MODE:"),
            ("PostModePrefill", "HarnessPen", "ModePlan:Probe", [5], "Plan:"),
            ("PayloadBody", "PayloadPen", "ModePayload:Probe", [6], "SHOW TABLES;</"),
            ("PayloadBody", "PayloadPen", "Base", [7], "sql>"),
            ("TurnComplete", "HarnessPen", "Base", [8], "end"),
        ]
        assistant = [dict(phase=phase, pen=pen, requested_bank=bank, consumer_bank="Base",
                          step_index=i, token_ids=ids, text=text)
                     for i, (phase, pen, bank, ids, text) in enumerate(spans)]
        observation = dict(user, token_ids=[9, 10])
        events = [{"event": "task_start", "prompt": "abc", "reset_model_session": True},
                  {"event": "user_prompt_prefilled", "spans": [user]}]
        events += [{"event": "turn", "turn_index": i, "spans": assistant,
                    "observation_span": observation} for i in range(4)]
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.jsonl"
            def read():
                trace.write_text("\n".join(json.dumps(e) for e in events))
                return wb.reconstruct_turn_prefixes_from_trace_jsonl(trace)[3]
            history = read()["replay_spans"]
            expected_turn = [("OrientTrunk", [3, 4]), ("ModePlan:Probe", [5]), ("ModePayload:Probe", [6]),
                             ("Base", [7]), ("Base", [8]), ("Base", [9, 10])]
            expected = [("Base", [1, 2])] + expected_turn * 3 + expected_turn[:1]
            self.assertEqual([(f.requested_bank, f.token_ids) for f in history], expected)
            self.assertTrue(all(f.resolved_bank == "Base" for f in history))
            del assistant[3]["requested_bank"]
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

            def forward(self, input_ids, past_key_values, use_cache, logits_to_keep):
                calls.append((mount.mount.call_args.args[0], input_ids.tolist()[0], past_key_values,
                              self.rope_deltas))
                self.rope_deltas = 1
                hidden = self.layers[0](input_ids.unsqueeze(-1).float().expand(-1, -1, 2))
                end = (past_key_values or 0) + input_ids.shape[1]
                return SimpleNamespace(logits=self.lm_head(hidden), past_key_values=end)

        model = Decoder()
        tokenizer = SimpleNamespace(decode=lambda ids: str(ids[0]))
        for banks in [[], ["OrientTrunk", "ModePayload:Probe"],
                      ["OrientTrunk", "ModePayload:Probe", "ModePlan:Probe", "Prefill:ToolObs", "Prefill:User"]]:
            calls = []
            mount = Mock(cartridge={"banks": dict.fromkeys(banks)} if banks else None)
            with patch.dict(wb.MODE_TOKEN_IDS_QWEN35, {"Write": 1, "Read": 2}, clear=True):
                wb.compute_layer_by_token_patchscope_grid(model, tokenizer, history, 1, 2, mount)
            self.assertEqual([(b, ids) for b, ids, _, _ in calls],
                             [(b if b in banks else "Base", ids) for b, ids in expected])
            self.assertIsNone(calls[0][3])
            self.assertIsNone(model.rope_deltas)
            cursor = 0
            for _, ids, past, _ in calls:
                self.assertEqual(past, cursor or None)
                cursor += len(ids)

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

            res_08 = compile_fisher_cartridge_from_captures(p08, include_mode_plan=True)
            res_2b = compile_fisher_cartridge_from_captures(p2b, include_mode_plan=True)
            res_4b = compile_fisher_cartridge_from_captures(p4b, include_mode_plan=True)

            # Sub1B, Mid2B, and Mid4B all keep ModePlan:Read un-splinted (1 period-closer diode only):
            self.assertEqual(len(res_08["manifest"]["banks"]["ModePlan:Read"]["22"]), 1)
            self.assertEqual(len(res_2b["manifest"]["banks"]["ModePlan:Read"]["22"]), 1)
            self.assertEqual(len(res_4b["manifest"]["banks"]["ModePlan:Read"]["30"]), 1)
            self.assertTrue(torch.isfinite(torch.tensor(res_08["manifest"]["banks"]["OrientTrunk"]["22"][0]["w_gate"])).all())
            self.assertTrue(torch.isfinite(torch.tensor(res_2b["manifest"]["banks"]["OrientTrunk"]["22"][0]["w_gate"])).all())
            self.assertTrue(torch.isfinite(torch.tensor(res_4b["manifest"]["banks"]["OrientTrunk"]["30"][0]["w_gate"])).all())

    def test_live_model_unembedding_fallback_resolves_missing_sidecar_tokens(self):
        import mech_interp.fisher_compiler as fc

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

    def test_r10_and_empty_r4_result_spans_close_gate_at_payload_fork_and_plan_start(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "res_leak.json"
            rng = np.random.default_rng(7)
            d = 32
            vocab = write_recipe_snapshot(Path(tmp), "Qwen/Qwen3.5-0.8B-Base", d, 3584, 24)
            # Build three episodes: non-empty R4, empty R4, and R10 verification.
            # Each episode: 1 OrientTrunk + 4 ModePlan:Result + 8 ModePayload:Result = 13 rows (39 total)
            x = rng.normal(0.0, 1.0, size=(39, d))
            # The states immediately after the two `RETURN empty` forks should match.
            after_empty = rng.normal(0.0, 1.0, size=(d,))
            after_empty /= np.linalg.norm(after_empty)
            x[33] = 4.0 * after_empty + 0.05 * rng.normal(0.0, 1.0, size=(d,))
            x[20] = 4.0 * after_empty + 0.05 * rng.normal(0.0, 1.0, size=(d,))
            named = {}
            for idx, key in enumerate(
                ["Probe", "Read", "Ask", "Write", "Result", "Abstain", *map(str, vocab.values())]
            ):
                v = [0.0] * d
                v[idx % d] = 1.0
                named[key] = v
            row_banks = (
                ["OrientTrunk"] + ["ModePlan:Result"] * 4 + ["ModePayload:Result"] * 8
            ) * 3
            traj_ids = [0] * 13 + [1] * 13 + [2] * 13
            bundle = {
                "status": "activations",
                "model_family": "Qwen/Qwen3.5-0.8B-Base",
                "checkpoint_revision": "test-rev",
                "base_intermediate_size": 3584,
                "widened_slots": 64,
                "activations": {"15": x.round(5).tolist(), "22": x.round(5).tolist()},
                "residuals": {"15": x.round(5).tolist(), "22": x.round(5).tolist()},
                "row_trajectory_ids": traj_ids,
                "capture_row_banks": row_banks,
                "compiler_weight_geometry": {
                    "norm_weight": [0.05] * d,
                    "named_token_unembeddings": named,
                },
                "obligations": [
                    {
                        "obligation_id": "R1_probe_catalog_initial",
                        "bank_name": "OrientTrunk",
                        "expected_mode": "Probe",
                        "layer": 22,
                        "slot_lo": 3584,
                        "slot_hi": 3586,
                        "positive_prompt_indices": [0],
                        "negative_prompt_indices": [13, 26],
                        "background_prompt_indices": [],
                        "v_target": [],
                        "theta_rad": 0.5,
                        "gate_target": 3.5,
                        "gate_neg_target": -8.5,
                    },
                    {
                        "obligation_id": "R4_result_readonly_answer",
                        "bank_name": "OrientTrunk",
                        "expected_mode": "Result",
                        "layer": 22,
                        "slot_lo": 3586,
                        "slot_hi": 3588,
                        "positive_prompt_indices": [0, 13],
                        "negative_prompt_indices": [],
                        "background_prompt_indices": [],
                        "v_target": [],
                        "theta_rad": 0.5,
                        "gate_target": 3.5,
                        "gate_neg_target": -8.5,
                    },
                    {
                        "obligation_id": "R10_result_after_verify",
                        "bank_name": "OrientTrunk",
                        "expected_mode": "Result",
                        "layer": 22,
                        "slot_lo": 3588,
                        "slot_hi": 3590,
                        "positive_prompt_indices": [26],
                        "negative_prompt_indices": [],
                        "background_prompt_indices": [],
                        "v_target": [],
                        "theta_rad": 0.5,
                        "gate_target": 3.5,
                        "gate_neg_target": -8.5,
                    },
                ],
            }
            path.write_text(json.dumps(bundle))
            res = compile_fisher_cartridge_from_captures(path, include_mode_plan=True)
            res_ent = res["manifest"]["banks"]["ModePayload:Result"]["22"][0]
            wg_res = torch.tensor(res_ent["w_gate"][0], dtype=torch.float32)
            xt = torch.tensor(x, dtype=torch.float32)
            self.assertGreater(float((xt[6] @ wg_res).item()), 3.0)
            self.assertLess(float((xt[19] @ wg_res).item()), -4.0)
            self.assertLess(float((xt[32] @ wg_res).item()), -4.0)
            # ModePlan:Result pos=0 Cursor-Gate ⊗ Linear-Up activates on R4 (row 1), zeroes R10 (row 27), and closes interior (row 2):
            pr4_ent = res["manifest"]["banks"]["ModePlan:Result"]["22"][0]
            wg_pr4 = torch.tensor(pr4_ent["w_gate"][0], dtype=torch.float32)
            wu_pr4 = torch.tensor(pr4_ent["w_up"][0], dtype=torch.float32)
            self.assertGreater(float((xt[1] @ wg_pr4).item()), 3.0)
            self.assertLess(float((xt[2] @ wg_pr4).item()), -4.0)
            self.assertGreater(float((torch.nn.functional.silu(xt[1] @ wg_pr4) * (xt[1] @ wu_pr4)).item()), 0.5)
            self.assertLess(abs(float((torch.nn.functional.silu(xt[27] @ wg_pr4) * (xt[27] @ wu_pr4)).item())), 0.08)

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
        import mech_interp.fisher_compiler as fc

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

                checkout = root / "worktrees" / "wt-active"
                checkout.mkdir(parents=True)
                (checkout / ".git").write_text("gitdir: /example/.git/worktrees/wt-active")
                sibling = checkout.parent / "wt-unrelated" / "target" / "release" / "portia-cli"
                sibling.parent.mkdir(parents=True)
                sibling.touch(mode=0o755)
                self.assertIsNone(fc.try_resolve_portia_cli_binary(repo_root=checkout))

            # Verify a non-empty R10 outlier among empty R10 episodes does not poison U_r10_p3
            # or misclassify non-empty R4 spans into neg_r10_pos2:
            rng = np.random.default_rng(19)
            d = 32
            vocab = write_recipe_snapshot(Path(tmp), "Qwen/Qwen3.5-0.8B-Base", d, 3584, 24)
            # 5 episodes × 13 rows = 65 rows:
            # The non-empty R10 shares the non-empty R4 state immediately after the fork.
            x = rng.normal(0.0, 1.0, size=(65, d))
            after_empty = rng.normal(0.0, 1.0, size=(d,))
            after_empty /= np.linalg.norm(after_empty)
            after_rows = rng.normal(0.0, 1.0, size=(d,))
            after_rows /= np.linalg.norm(after_rows)
            for ep_empty in (1, 2, 3):
                x[ep_empty * 13 + 7] = 5.0 * after_empty + 0.02 * rng.normal(0.0, 1.0, size=(d,))
            for ep_nonempty in (0, 4):
                x[ep_nonempty * 13 + 7] = 5.0 * after_rows + 0.02 * rng.normal(0.0, 1.0, size=(d,))

            named = {}
            for idx, key in enumerate(
                ["Probe", "Read", "Ask", "Write", "Result", "Abstain", *map(str, vocab.values())]
            ):
                v = [0.0] * d
                v[idx % d] = 1.0
                named[key] = v
            row_banks = (["OrientTrunk"] + ["ModePlan:Result"] * 4 + ["ModePayload:Result"] * 8) * 5
            traj_ids = [ep for ep in range(5) for _ in range(13)]
            bundle = {
                "status": "activations",
                "model_family": "Qwen/Qwen3.5-0.8B-Base",
                "checkpoint_revision": "test-rev",
                "base_intermediate_size": 3584,
                "widened_slots": 64,
                "activations": {"15": x.round(5).tolist(), "22": x.round(5).tolist()},
                "residuals": {"15": x.round(5).tolist(), "22": x.round(5).tolist()},
                "row_trajectory_ids": traj_ids,
                "capture_row_banks": row_banks,
                "compiler_weight_geometry": {"norm_weight": [0.05] * d, "named_token_unembeddings": named},
                "obligations": [
                    {
                        "obligation_id": "R1_probe_catalog_initial",
                        "bank_name": "OrientTrunk",
                        "expected_mode": "Probe",
                        "layer": 22,
                        "slot_lo": 3584,
                        "slot_hi": 3586,
                        "positive_prompt_indices": [0],
                        "negative_prompt_indices": [13, 26, 39, 52],
                        "background_prompt_indices": [],
                        "v_target": [],
                        "theta_rad": 0.5,
                        "gate_target": 3.5,
                        "gate_neg_target": -8.5,
                    },
                    {
                        "obligation_id": "R4_result_readonly_answer",
                        "bank_name": "OrientTrunk",
                        "expected_mode": "Result",
                        "layer": 22,
                        "slot_lo": 3586,
                        "slot_hi": 3588,
                        "positive_prompt_indices": [0],
                        "negative_prompt_indices": [],
                        "background_prompt_indices": [],
                        "v_target": [],
                        "theta_rad": 0.5,
                        "gate_target": 3.5,
                        "gate_neg_target": -8.5,
                    },
                    {
                        "obligation_id": "R10_result_after_verify",
                        "bank_name": "OrientTrunk",
                        "expected_mode": "Result",
                        "layer": 22,
                        "slot_lo": 3588,
                        "slot_hi": 3590,
                        "positive_prompt_indices": [13, 26, 39, 52],
                        "negative_prompt_indices": [],
                        "background_prompt_indices": [],
                        "v_target": [],
                        "theta_rad": 0.5,
                        "gate_target": 3.5,
                        "gate_neg_target": -8.5,
                    },
                ],
            }
            cpath = root / "r10_outlier.json"
            cpath.write_text(json.dumps(bundle))
            res = compile_fisher_cartridge_from_captures(cpath, include_mode_plan=True)
            wg_res = torch.tensor(res["manifest"]["banks"]["ModePayload:Result"]["22"][0]["w_gate"][0], dtype=torch.float32)
            xt = torch.tensor(x, dtype=torch.float32)
            self.assertGreater(float((xt[6] @ wg_res).item()), 3.0)
            self.assertGreater(float((xt[58] @ wg_res).item()), 3.0)
            self.assertLess(float((xt[19] @ wg_res).item()), -4.0)


if __name__ == "__main__":
    unittest.main()
