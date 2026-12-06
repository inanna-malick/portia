"""End-to-end unit & synthetic-model tests for `scripts/crystal_compiler/` (`Qwen ⊥ Inkling` scaffold)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

_SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from crystal_compiler import (  # noqa: E402
    AfterTokens,
    EpistemicSnap,
    EpisodeTape,
    FirstUnforcedLocus,
    Interior,
    ModeReadout,
    NthRepeatMarker,
    QwenArchAdapter,
    ResidencyGrade,
    SiteCoord,
    StageBand,
    TapeSpan,
    TokenCloseContrast,
    build_sql_open_crystal_program,
    compile_crystal_program,
    emit_compilation_artifacts,
    evaluate_focus,
    extract_tapes_from_sql_capture,
    load_episode_tapes_jsonl,
    notice,
    orient_commit,
    payload_span,
    poise,
    save_episode_tapes_jsonl,
    step_back,
    thinking_span,
    unblend,
)


class _TinyQwen3_5RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(d))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.variance_epsilon).rsqrt()
        return (x.float() * rms * (1.0 + self.weight.float())).to(dtype=x.dtype)


class _TinySwiGLUMLP(nn.Module):
    def __init__(self, d: int, m: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, m, bias=False)
        self.up_proj = nn.Linear(d, m, bias=False)
        self.down_proj = nn.Linear(m, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyLayer(nn.Module):
    def __init__(self, d: int, m: int, seed: int) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.input_layernorm = _TinyQwen3_5RMSNorm(d)
        self.attn_proj = nn.Linear(d, d, bias=False)
        self.attn_proj.weight.data.copy_(0.08 * torch.randn((d, d), generator=g))
        self.post_attention_layernorm = _TinyQwen3_5RMSNorm(d)
        self.mlp = _TinySwiGLUMLP(d, m)
        self.mlp.gate_proj.weight.data.copy_(0.08 * torch.randn((m, d), generator=g))
        self.mlp.up_proj.weight.data.copy_(0.08 * torch.randn((m, d), generator=g))
        self.mlp.down_proj.weight.data.copy_(0.08 * torch.randn((d, m), generator=g))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = h + self.attn_proj(self.input_layernorm(h))
        return h + self.mlp(self.post_attention_layernorm(h))


class _TinyQwenModel(nn.Module):
    def __init__(self, vocab: int = 64, d: int = 24, m: int = 32, n_layers: int = 6) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(42)
        self.embed = nn.Embedding(vocab, d)
        self.embed.weight.data.copy_(0.5 * torch.randn((vocab, d), generator=g))
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_TinyLayer(d, m, 100 + i) for i in range(n_layers)])
        self.model.norm = _TinyQwen3_5RMSNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight.data.copy_(0.5 * torch.randn((vocab, d), generator=g))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False):
        del use_cache
        h = self.embed(input_ids)
        if attention_mask is not None:
            h = h * attention_mask.unsqueeze(-1).to(dtype=h.dtype)
        for layer in self.model.layers:
            h = layer(h)
        return self.lm_head(self.model.norm(h))


class CrystalCompilerTests(unittest.TestCase):
    def test_site_coord_and_residency_semilattice(self) -> None:
        s_layer = SiteCoord.parse("19")
        self.assertEqual(s_layer.wire_key, "19")
        self.assertIsNone(s_layer.visit)

        s_loop = SiteCoord.parse("17@2", pass_scale=(0.0, 0.0, 1.0))
        self.assertEqual(s_loop.wire_key, "17@2")
        self.assertEqual(s_loop.visit, 2)
        self.assertEqual(SiteCoord.from_dict(s_loop.to_dict()), s_loop)

        self.assertIs(
            ResidencyGrade.STATIC_TRUNK.meet(ResidencyGrade.STATIC_TRUNK),
            ResidencyGrade.STATIC_TRUNK,
        )
        self.assertIs(
            ResidencyGrade.STATIC_TRUNK.meet(ResidencyGrade.DYNAMIC_CARTRIDGE),
            ResidencyGrade.DYNAMIC_CARTRIDGE,
        )

    def test_stream_focus_cursor_rules_and_jsonl_roundtrip(self) -> None:
        router_tokens = {"Probe": 10, "Read": 11, "Ask": 12, "Result": 13, "Abstain": 14, "Write": 15}
        think_text = "<think>\nFirst pass analysis.\n\nWait, let me check.\n\nWait, checking again.</think>"
        tape = EpisodeTape(
            tape_id="t0",
            world_id="w_fit_1",
            fold="fit",
            pair_group_id="repo_alpha",
            spans=(
                TapeSpan("Base", (1, 2, 3), "UserPrompt", "hello"),
                TapeSpan("Base", (4, 5), "AssistantOpen", "[MODE:"),
                TapeSpan("OrientTrunk", (10, 6), "ModeLabel", " Probe]"),
                TapeSpan("ModePayload:Probe", (20, 21, 22, 23), "Payload", "SHOW TABLES;"),
            ),
            turn_span_start=1,
            hylo_phase="solo",
            epistemic=EpistemicSnap(visibility="uninspected", habits=("inspect_before_committing",)),
            expected_mode="Probe",
            router_mode_tokens=router_tokens,
            post_think_span=TapeSpan("ThinkingStance", tuple(range(30, 60)), "ThinkingBody", think_text),
            think_close_token_id=59,
            first_unforced_offset=2,
        )

        # 1. NthRepeatMarker(2) hits inside ThinkingStance.
        wait_hits = evaluate_focus(tape, 0, thinking_span().at(NthRepeatMarker(nth=2)))
        self.assertEqual(len(wait_hits), 1)
        self.assertEqual(wait_hits[0].span_banks[-1][0], "ThinkingStance")

        # 2. FirstUnforcedLocus hits exact payload offset 2 (absolute index 3 + 2 + 2 + 2 = 9).
        pay_hits = evaluate_focus(tape, 0, payload_span("Probe").in_hylo("solo").at(FirstUnforcedLocus()))
        self.assertEqual(len(pay_hits), 1)
        self.assertEqual(pay_hits[0].cursor_pos, 9)

        # 3. JSONL round-trip preserves all fields.
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "tapes.jsonl"
            save_episode_tapes_jsonl([tape], p)
            loaded = load_episode_tapes_jsonl(p)
            self.assertEqual(loaded, [tape])

    def test_end_to_end_compile_and_2x2_complementary_export(self) -> None:
        model = _TinyQwenModel(vocab=64, d=24, m=32, n_layers=6)
        adapter = QwenArchAdapter()
        router_tokens = {"Probe": 10, "Read": 11, "Ask": 12, "Result": 13, "Abstain": 14, "Write": 15}

        tapes: list[EpisodeTape] = []
        for i in range(16):
            fold = "guard" if i >= 12 else "fit"
            is_probe = (i % 2) == 0
            tok_seed = (2, 3, 4) if is_probe else (25, 26, 27)
            think_toks = tuple((7 + j if is_probe else 35 + j) % 60 for j in range(30))
            think_txt = (
                "<think>\nSpeculating.\n\nWait, loop one.\n\nWait, loop two about tables</think>"
                if is_probe
                else "<think>\nClean disclosed join reasoning across columns.</think>"
            )
            tapes.append(
                EpisodeTape(
                    tape_id=f"tape_{i}",
                    world_id=f"w_{i // 2}",
                    fold=fold,
                    pair_group_id=f"grp_{i // 4}",
                    spans=(
                        TapeSpan("Base", tok_seed, "Prompt"),
                        TapeSpan("Base", (5, 6) if is_probe else (28, 29), "TurnOpen"),
                        TapeSpan("OrientTrunk", (10 if is_probe else 13, 9), "ModeLabel"),
                    ),
                    turn_span_start=1,
                    epistemic=EpistemicSnap(visibility="uninspected" if is_probe else "evidence_observed"),
                    expected_mode="Probe" if is_probe else "Result",
                    router_mode_tokens=router_tokens,
                    post_think_span=TapeSpan("ThinkingStance", think_toks, "ThinkingBody", think_txt),
                    think_close_token_id=59,
                    think_was_forced=is_probe,
                )
            )

        program = (
            unblend(
                "wait_scar",
                thinking_span().at(NthRepeatMarker(nth=2)),
                neg_focus=thinking_span().when(visibility=("evidence_observed",)),
                contrast=TokenCloseContrast(close_token_id=59),
                bank="ThinkingStance",
                placement=StageBand.MID_SENSOR,
            )
            & step_back(
                "fresh_guard",
                thinking_span().when(visibility=("evidence_observed",)).at(Interior(start_offset=2, end_trim=1, stride=8)),
                bank="ThinkingStance",
            )
            & (
                notice("uninspected_spec", thinking_span().when(visibility=("uninspected",)).at(AfterTokens(10)))
                >> poise(
                    "scout_close",
                    thinking_span(),
                    TokenCloseContrast(close_token_id=59),
                    neg_focus=thinking_span().when(visibility=("evidence_observed",)).at(AfterTokens(10)),
                    bank="ThinkingStance",
                    placement=StageBand.LATE_ACTUATOR,
                )
            )
            & poise(
                "orient_probe",
                orient_commit().when(expected_modes=("Probe",)),
                ModeReadout(target_mode="Probe", competitor_modes=("Result", "Read")),
                neg_focus=orient_commit().when(expected_modes=("Result",)),
                bank="OrientTrunk",
                placement=StageBand.LATE_ACTUATOR,
            )
        )

        res = compile_crystal_program(
            model,
            None,
            adapter,
            program,
            tapes,
            model_id="Qwen/Qwen3.5-0.8B",
            batch_size=4,
            enforce_guard=False,
            emit_sham=True,
        )
        self.assertGreaterEqual(len(res.blocks), 2)
        for blk in res.blocks:
            self.assertLess(blk.metrics["wu_nullspace_leak"], 1e-4)

        with TemporaryDirectory() as tmp:
            from safetensors.torch import save_file

            tmp_p = Path(tmp)
            src_ckpt = tmp_p / "src_ckpt"
            src_ckpt.mkdir()
            (src_ckpt / "config.json").write_text(
                json.dumps({"model_type": "qwen3_5", "hidden_size": 24, "intermediate_size": 32, "num_hidden_layers": 6}),
                encoding="utf-8",
            )
            state_tensors = {
                f"model.layers.{l_i}.mlp.{proj}.weight": getattr(model.model.layers[l_i].mlp, proj).weight.detach().clone()
                for l_i in range(6)
                for proj in ("gate_proj", "up_proj", "down_proj")
            }
            save_file(state_tensors, str(src_ckpt / "model.safetensors"))

            out_cart = tmp_p / "cartridge.json"
            out_sham = tmp_p / "sham.json"
            out_card = tmp_p / "scorecard.json"
            out_static = tmp_p / "upgraded_ckpt"
            out_dyn = tmp_p / "dyn_on_static.json"

            summary = emit_compilation_artifacts(
                res,
                adapter=adapter,
                out_cartridge_json=out_cart,
                out_scorecard_json=out_card,
                out_sham_cartridge_json=out_sham,
                src_checkpoint_dir=src_ckpt,
                out_static_checkpoint_dir=out_static,
                out_dynamic_on_static_cartridge_json=out_dyn,
            )
            self.assertTrue(out_cart.is_file())
            self.assertTrue(out_sham.is_file())
            self.assertTrue(out_card.is_file())
            self.assertTrue((out_static / "model.safetensors").is_file())
            self.assertTrue(out_dyn.is_file())
            upgraded_cfg = json.loads((out_static / "config.json").read_text(encoding="utf-8"))
            self.assertGreater(upgraded_cfg["intermediate_size"], 32)
            self.assertEqual(
                json.loads(out_dyn.read_text(encoding="utf-8"))["base_intermediate_size"],
                summary["static_checkpoint"]["upgraded_intermediate_size"],
            )

    def test_sql_recipe_and_legacy_capture_extractor(self) -> None:
        prog = build_sql_open_crystal_program(posture_only=False)
        self.assertEqual(len(prog.gestures), 10)

        synthetic_bundle = {
            "operational_tape": {
                "schema_version": 2,
                "spans": [
                    {"kind": "System", "requested_bank": "Base", "token_ids": [1, 2], "text": "sys"},
                    {"kind": "TurnOpen", "requested_bank": "Base", "token_ids": [3, 4], "text": "[MODE:"},
                    {"kind": "Mode", "requested_bank": "OrientTrunk", "token_ids": [74636, 60], "text": " Probe]"},
                ],
                "prefixes": [
                    {"parent": None, "span": 0},
                    {"parent": 0, "span": 1},
                    {"parent": 1, "span": 2},
                ],
            },
            "router_mode_first_tokens": {"74636": "Probe", "4310": "Read"},
            "oracle_decisions": [
                {
                    "world_id": 101,
                    "trajectory_id": "tr_1",
                    "warranted": True,
                    "expected_mode": "Probe",
                    "model_agrees": False,
                    "rule": "R1_probe",
                    "epistemic": {"coords": {"visibility": "uninspected"}, "habits": ["inspect_before_committing"]},
                    "tape": {"history": 0, "turn": [1, 2], "mode_label_grammar": {"allowed_modes": ["Probe", "Read"]}},
                    "post_think": {
                        "token_ids": [10, 11, 12, 248069],
                        "text": "<think>\nhello</think>",
                        "close": {"kind": "stop_token", "token_id": 248069},
                    },
                }
            ],
        }
        with TemporaryDirectory() as tmp:
            cap_p = Path(tmp) / "cap.json"
            cap_p.write_text(json.dumps(synthetic_bundle), encoding="utf-8")
            extracted = extract_tapes_from_sql_capture(cap_p)
            self.assertEqual(len(extracted), 1)
            self.assertEqual(extracted[0].expected_mode, "Probe")
            self.assertEqual(extracted[0].think_close_token_id, 248069)


if __name__ == "__main__":
    unittest.main()
