"""End-to-end unit & synthetic-model tests for `scripts/crystal_compiler/` v2 (`Qwen ⊥ Inkling` scaffold)."""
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
    CapturedCursorPoint,
    CompilationResult,
    EpistemicSnap,
    EpisodeTape,
    FirstUnforcedLocus,
    FittedSlotBlock,
    Interior,
    ModelGeometry,
    ModeReadout,
    NthRepeatMarker,
    QwenArchAdapter,
    ResidencyGrade,
    SiteCoord,
    StageBand,
    TapeSpan,
    TokenCloseContrast,
    allocate_non_overlapping_slots,
    build_sql_open_crystal_program,
    build_wire_cartridge_manifest,
    compile_crystal_program,
    emit_compilation_artifacts,
    eval_swiglu_activation,
    evaluate_focus,
    exo_plan_span,
    exo_thinking_span,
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
from crystal_compiler.scanner import resolve_target_direction_for_gesture  # noqa: E402
from crystal_compiler.solver import _build_role_separated_within_and_twin_cov  # noqa: E402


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


class _TinyBackbone(nn.Module):
    def __init__(self, vocab: int, d: int, m: int, n_layers: int) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(42)
        self.embed = nn.Embedding(vocab, d)
        self.embed.weight.data.copy_(0.5 * torch.randn((vocab, d), generator=g))
        self.layers = nn.ModuleList([_TinyLayer(d, m, 100 + i) for i in range(n_layers)])
        self.norm = _TinyQwen3_5RMSNorm(d)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False):
        del use_cache
        h = self.embed(input_ids)
        if attention_mask is not None:
            h = h * attention_mask.unsqueeze(-1).to(dtype=h.dtype)
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)


class _TinyQwenModel(nn.Module):
    def __init__(self, vocab: int = 64, d: int = 24, m: int = 32, n_layers: int = 6) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(77)
        self.model = _TinyBackbone(vocab, d, m, n_layers)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight.data.copy_(0.5 * torch.randn((vocab, d), generator=g))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False):
        return self.lm_head(self.model(input_ids, attention_mask=attention_mask, use_cache=use_cache))


class CrystalCompilerV2Tests(unittest.TestCase):
    def test_adr03_site_canonicalization_and_cross_pass_slot_non_collision(self) -> None:
        # 1. `visit == 0` MUST canonicalize to `visit=None` (`"17"`, never `"17@0"`).
        s_zero = SiteCoord.parse("17@0")
        self.assertIsNone(s_zero.visit)
        self.assertEqual(s_zero.wire_key, "17")

        s_pass2 = SiteCoord.parse("17@2", pass_scale=(0.0, 0.0, 1.0))
        self.assertEqual(s_pass2.wire_key, "17@2")

        # 2. Static `"17"` + dynamic `"17"` + dynamic `"17@2"` on the same bank must receive strictly disjoint slots!
        z_g = torch.ones((1, 8))
        z_d = torch.ones((8, 1))
        b_static = FittedSlotBlock("st", s_zero, "Base", ResidencyGrade.STATIC_TRUNK, 0, 1, z_g, z_g, z_d)
        b_dyn0 = FittedSlotBlock("d0", s_zero, "ExoRole:implementer", ResidencyGrade.DYNAMIC_CARTRIDGE, 0, 1, z_g, z_g, z_d)
        b_dyn2 = FittedSlotBlock("d2", s_pass2, "ExoRole:implementer", ResidencyGrade.DYNAMIC_CARTRIDGE, 0, 1, z_g, z_g, z_d)
        placed, widened = allocate_non_overlapping_slots([b_static, b_dyn0, b_dyn2], base_intermediate_size=1152)
        self.assertEqual(widened, 3)
        self.assertEqual([(p.slot_lo, p.slot_hi) for p in placed], [(1152, 1153), (1153, 1154), (1154, 1155)])

        # 3. Empty `blocks` with `vocab_patches` / `inkling_brakes` preserves `widened_slots == 0`!
        empty_placed, empty_w = allocate_non_overlapping_slots([], base_intermediate_size=1152)
        self.assertEqual((empty_placed, empty_w), ([], 0))
        geom = ModelGeometry(
            model_id="thinkingmachines/Inkling-2-Mini",
            family="inkling_loop",
            d_model=8,
            base_intermediate_size=1152,
            num_layers=24,
            total_visits=48,
            vocab_size=64,
            compute_dtype="bfloat16",
            rmsnorm_convention="direct_weight",
            rms_norm_eps=1e-6,
            w_u=torch.zeros((64, 8)),
            final_norm_scale=torch.ones(8),
            w_u_top_basis=torch.zeros((0, 8), dtype=torch.float64),
            gate_softcap=4.0,
            up_softcap=25.0,
        )
        manifest = build_wire_cartridge_manifest(
            geom,
            [],
            vocab_patches=({"token_id": 50, "donor_token_id": 10, "label": "bash"},),
            inkling_brakes={"alcoves": [], "antitilt": None},
        )
        self.assertEqual(manifest["widened_slots"], 0)
        self.assertEqual(manifest["softcapped_swiglu"], {"gate_softcap": 4.0, "up_softcap": 25.0})
        self.assertEqual(len(manifest["vocab_patches"]), 1)

        # Verify SoftcappedSwiGLU helper matches `(4*tanh(g/4))*sigmoid(g)*(25*tanh(u/25))`.
        val = eval_swiglu_activation(torch.tensor([4.2]), torch.tensor([1.0]), gate_softcap=4.0, up_softcap=25.0)
        self.assertAlmostEqual(float(val.item()), float((4.0 * torch.tanh(torch.tensor(4.2 / 4.0)) * torch.sigmoid(torch.tensor(4.2)) * 25.0 * torch.tanh(torch.tensor(1.0 / 25.0))).item()), places=5)

    def test_router_commit_exo_spans_and_suffix_vjp_cotangent(self) -> None:
        router_tokens = {"Probe": 74636, "Read": 4310, "Ask": 19814}
        tape = EpisodeTape(
            tape_id="t_router",
            world_id="100",
            fold="fit",
            spans=(
                TapeSpan("Base", (1, 2, 3), "Prompt", "hi"),
                TapeSpan("ThinkingStance", (10, 11, 12, 13, 248069), "ThinkingBody", "<think>\nabc</think>"),
                TapeSpan("OrientTrunk", (271, 58, 22098, 25, 74636, 60), "ModeLabel", "\n\n[MODE: Probe]"),
                TapeSpan("ExoPlan:read", (40, 41), "Plan", "## Read Plan"),
                TapeSpan("ExoPlan:edit", (42, 43), "Plan", "## Edit Plan"),
            ),
            turn_span_start=1,
            router_span_offset=2,
            router_cursor_offset=3,
            hylo_phase="unfold",
            role_stance="coordinator",
            expected_mode="Probe",
            router_mode_tokens=router_tokens,
            think_close_token_id=248069,
            think_was_forced=True,
        )
        # 1. `orient_commit()` MUST hit `OrientTrunk` token 3 (`25` `':'` preceding `74636` `' Probe'`), NOT `<think>`!
        r_hits = evaluate_focus(tape, 0, orient_commit())
        self.assertEqual(len(r_hits), 1)
        self.assertEqual(r_hits[0].span_banks[-1], ("OrientTrunk", 4))
        self.assertEqual(r_hits[0].token_ids[-1], 25)
        self.assertEqual(r_hits[0].observed_next_token, 74636)

        # 2. Forced `ThinkingBody` `SpanEnd` selects `n - 3` (`12`, whose next token is `13 != 248069`).
        th_hits = evaluate_focus(tape, 0, thinking_span())
        self.assertEqual(len(th_hits), 1)
        self.assertEqual(th_hits[0].token_ids[-1], 12)
        self.assertEqual(th_hits[0].observed_next_token, 13)

        # 3. `exo_thinking_span` on `ExoRole:coordinator` & multi-span `exo_plan_span` (`match_occurrence="all"`).
        exo_tape = EpisodeTape(
            tape_id="t_exo",
            world_id="200",
            fold="fit",
            spans=(
                TapeSpan("Base", (1, 2), "Prompt"),
                TapeSpan("ExoRole:coordinator", (10, 11, 12, 13, 199999), "ThinkingBody"),
                TapeSpan("ExoPlan:read", (30, 31), "Plan"),
                TapeSpan("ExoPlan:edit", (32, 33), "Plan"),
            ),
            turn_span_start=1,
            hylo_phase="unfold",
            role_stance="coordinator",
            think_was_forced=False,
        )
        self.assertEqual(len(evaluate_focus(exo_tape, 0, exo_plan_span().in_hylo("unfold", "solo").for_role("coordinator"))), 2)
        exo_th = evaluate_focus(exo_tape, 0, exo_thinking_span("coordinator"))
        self.assertEqual(len(exo_th), 1)
        self.assertEqual(exo_th[0].token_ids[-1], 13)
        # Homogeneous `exo_thinking_span()` (`role=None`) matches both `ExoRole:*` and `ThinkingBody` spans:
        exo_solo = EpisodeTape(
            tape_id="t_exo_solo",
            world_id="201",
            fold="fit",
            spans=(
                TapeSpan("Base", (1, 2), "Prompt"),
                TapeSpan("ThinkingStance", (20, 21, 22, 199999), "ThinkingBody"),
            ),
            turn_span_start=1,
            hylo_phase="solo",
        )
        self.assertEqual(evaluate_focus(exo_tape, 0, exo_thinking_span())[0].token_ids[-1], 13)
        self.assertEqual(evaluate_focus(exo_solo, 0, exo_thinking_span())[0].token_ids[-1], 22)

        # 4. `FirstUnforcedLocus` returns `[]` when `first_unforced_offset is None`.
        self.assertEqual(evaluate_focus(tape, 0, payload_span()), [])

        # 5. `readout_cotangent` takes priority when populated by upstream suffix-VJP (`v < 42`).
        pt_cot = CapturedCursorPoint(
            resid_pre=torch.ones(8),
            mlp_in=torch.ones(8),
            readout_cotangent=torch.tensor([0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        )
        dummy_geom = ModelGeometry(
            "m", "f", 8, 16, 4, 4, 32, "float32", "direct_weight", 1e-6,
            torch.zeros((32, 8)), torch.ones(8), torch.zeros((0, 8), dtype=torch.float64),
        )
        g_test = poise("p", orient_commit(), ModeReadout("Probe"))
        v_cot = resolve_target_direction_for_gesture(
            g_test, r_hits, (), [tape], QwenArchAdapter(), dummy_geom, pos_cursor_points=[pt_cot]
        )
        self.assertEqual(v_cot.tolist(), [0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    def test_role_separated_within_blocks_never_cancel_pos_minus_neg(self) -> None:
        # Turn 0 (`pos`) and Turn 1 (`neg`) share `repo_group_id="world_7"` (`pair_group_id=None`).
        t_pos = EpisodeTape("tp", "7", "fit", (TapeSpan("Base", (1, 2)),), repo_group_id="world_7", pair_group_id=None)
        t_neg = EpisodeTape("tn", "7", "fit", (TapeSpan("Base", (1, 3)),), repo_group_id="world_7", pair_group_id=None)
        h_pos = evaluate_focus(t_pos, 0, orient_commit().at(AfterTokens(0)))  # empty on orient, make direct hits:
        del h_pos
        from crystal_compiler import CursorHit

        pos_hits = [CursorHit(0, (1, 2), (("Base", 2),), 1)]
        neg_hits = [CursorHit(1, (1, 3), (("Base", 2),), 1)]
        xp = torch.tensor([[10.0, 0.0, 0.0, 0.0]])
        xn = torch.tensor([[-10.0, 0.0, 0.0, 0.0]])
        within_blocks, g_pair = _build_role_separated_within_and_twin_cov(pos_hits, xp, neg_hits, xn, [t_pos, t_neg])
        self.assertEqual(within_blocks, [])
        self.assertIsNone(g_pair)

    def test_end_to_end_compile_and_2x2_complementary_export(self) -> None:
        model = _TinyQwenModel(vocab=64, d=24, m=32, n_layers=6)
        adapter = QwenArchAdapter()
        router_tokens = {"Probe": 10, "Read": 11, "Ask": 12, "Result": 13, "Abstain": 14, "Write": 15}

        tapes: list[EpisodeTape] = []
        for i in range(16):
            fold = "guard" if i >= 12 else "fit"
            is_probe = (i % 2) == 0
            tok_seed = (2, 3, 4) if is_probe else (25, 26, 27)
            think_toks = tuple([*(7 + j if is_probe else 35 + j for j in range(28)), 59])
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
                    repo_group_id=f"world_{i // 2}",
                    spans=(
                        TapeSpan("Base", tok_seed, "Prompt"),
                        TapeSpan("ThinkingStance", think_toks, "ThinkingBody", think_txt),
                        TapeSpan("OrientTrunk", (5, 6, 10 if is_probe else 13, 9), "ModeLabel"),
                    ),
                    turn_span_start=1,
                    router_span_offset=2,
                    router_cursor_offset=1,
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
        self.assertGreaterEqual(len(res.blocks), 3)
        for blk in res.blocks:
            self.assertLess(blk.metrics["wu_nullspace_leak"], 0.08)

        with TemporaryDirectory() as tmp:
            from safetensors.torch import save_file

            tmp_p = Path(tmp)
            src_ckpt = tmp_p / "src_ckpt"
            (src_ckpt / "chat_templates").mkdir(parents=True)
            (src_ckpt / "chat_templates" / "template.jinja").write_text("{{ messages }}", encoding="utf-8")
            (src_ckpt / "config.json").write_text(
                json.dumps({"model_type": "qwen3_5", "hidden_size": 24, "intermediate_size": 32, "num_hidden_layers": 6}),
                encoding="utf-8",
            )
            (src_ckpt / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": 1}, "weight_map": {}}), encoding="utf-8"
            )
            state_tensors = {
                f"model.layers.{l_i}.mlp.{proj}.weight": getattr(model.model.layers[l_i].mlp, proj).weight.detach().clone()
                for l_i in range(6)
                for proj in ("gate_proj", "up_proj", "down_proj")
            }
            save_file(state_tensors, str(src_ckpt / "model.safetensors"), metadata={"format": "pt"})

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
            self.assertTrue((out_static / "chat_templates" / "template.jinja").is_file())
            idx_out = json.loads((out_static / "model.safetensors.index.json").read_text(encoding="utf-8"))
            self.assertEqual(idx_out["metadata"]["total_size"], summary["static_checkpoint"]["total_byte_size"])
            self.assertEqual(
                json.loads(out_dyn.read_text(encoding="utf-8"))["base_intermediate_size"],
                summary["static_checkpoint"]["upgraded_intermediate_size"],
            )

    def test_sql_recipe_and_legacy_capture_extractor(self) -> None:
        prog = build_sql_open_crystal_program(posture_only=False)
        # Note `notice >> poise` expands Sub-cone A into 2 causal stages (mid-sensor + late-actuator) => 11 gestures.
        self.assertEqual(len(prog.gestures), 11)

        synthetic_bundle = {
            "operational_tape": {
                "schema_version": 2,
                "spans": [
                    {"kind": "System", "requested_bank": "Base", "token_ids": [1, 2], "text": "sys"},
                    {"kind": "Think", "requested_bank": "ThinkingStance", "token_ids": [10, 11, 248069], "text": "<think>\nhi</think>"},
                    {"kind": "Mode", "requested_bank": "OrientTrunk", "token_ids": [271, 58, 22098, 25, 74636, 60], "text": "\n\n[MODE: Probe]"},
                ],
                "prefixes": [{"parent": None, "span": 0}],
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
                    "tape": {
                        "history": 0,
                        "turn": [1, 2],
                        "router": {"span": 2, "token": 3},
                        "mode_label_grammar": {"allowed_modes": ["Probe", "Read"]},
                    },
                    "post_think": {
                        "token_ids": [10, 11, 12, 248069],
                        "text": "<think>\nhello</think>",
                        "close": {"kind": "model_generated"},
                    },
                }
            ],
        }
        with TemporaryDirectory() as tmp:
            cap_p = Path(tmp) / "cap.json"
            cap_p.write_text(json.dumps(synthetic_bundle), encoding="utf-8")
            extracted = extract_tapes_from_sql_capture(cap_p)
            self.assertEqual(len(extracted), 1)
            self.assertEqual(extracted[0].router_span_offset, 2)
            self.assertEqual(extracted[0].router_cursor_offset, 3)
            self.assertEqual(extracted[0].think_close_token_id, 248069)


if __name__ == "__main__":
    unittest.main()
