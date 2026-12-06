"""Blinded verification suite for Station B4 (`recipes/sql.py`, `solver.py`, `__main__.py`, `host_runner.py`)."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import inspect
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn
import torch.nn.functional as F

_SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import crystal_compiler.__main__ as crystal_cli  # noqa: E402
import crystal_compiler.kernels as kernels_pkg  # noqa: E402
import crystal_compiler.kernels.coaxial_and_pedal as b2_mod  # noqa: E402
import crystal_compiler.kernels.submerged_qwen as b3_mod  # noqa: E402
import crystal_compiler.solver as solver_mod  # noqa: E402
from crystal_compiler import (  # noqa: E402
    AfterTokens,
    CoaxialBridgeWrite,
    CompilationResult,
    EpistemicSnap,
    EpisodeTape,
    FirstUnforcedLocus,
    FittedSlotBlock,
    FoldKind,
    Interior,
    ModelGeometry,
    ModeReadout,
    NopeBridgeContrast,
    NthRepeatMarker,
    ParrotGateCloakContrast,
    PlanClose,
    ProportionalPedalSpec,
    QwenArchAdapter,
    RelationalSpanBinding,
    ResidencyGrade,
    ScarUnblend,
    SiteCoord,
    SpanEnd,
    SpanStart,
    StageBand,
    TapeSpan,
    TokenCloseContrast,
    TokenPairContrast,
    TwinBranchContrast,
    ZeroGainGuard,
    build_sql_open_crystal_program,
    compile_crystal_program,
    evaluate_focus,
    notice,
    orient_commit,
    poise,
    thinking_span,
)
from crystal_compiler.kernels import CoaxialCarrierReceipt, GuardVerificationReceipt  # noqa: E402
from mech_interp.circuit_gpu_fitter.fisher.subcones import (  # noqa: E402
    _orthonormal_basis_f64,
    _polish_f32_nullspace,
    solve_fisher_reverse_bias_slot_pair,
)

ROUTER_TOKENS: dict[str, int] = {"Probe": 10, "Read": 11, "Ask": 12, "Result": 13, "Abstain": 14, "Write": 15}


class _TinyQwen3_5RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(d))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.variance_epsilon).rsqrt()
        return (x.float() * rms * (1.0 + self.weight.float())).to(dtype=x.dtype)


class _TinySwiGLUMLP(nn.Module):
    def __init__(self, d: int, m: int, gen: torch.Generator) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, m, bias=False)
        self.up_proj = nn.Linear(d, m, bias=False)
        self.down_proj = nn.Linear(m, d, bias=False)
        with torch.no_grad():
            for mod in (self.gate_proj, self.up_proj, self.down_proj):
                mod.weight.copy_(0.04 * torch.randn(mod.weight.shape, generator=gen))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyFullGqaAttn(nn.Module):
    """Miniature Qwen3.5 Full-GQA block with interleaved `[Q_h | Gate_h]` `q_proj`."""

    def __init__(self, d: int, num_heads: int, num_kv_heads: int, head_dim: int, gen: torch.Generator) -> None:
        super().__init__()
        self.num_heads, self.num_key_value_heads, self.head_dim = num_heads, num_kv_heads, head_dim
        self.q_proj = nn.Linear(d, 2 * num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, d, bias=False)
        self.q_norm = _TinyQwen3_5RMSNorm(head_dim)
        self.k_norm = _TinyQwen3_5RMSNorm(head_dim)
        with torch.no_grad():
            for mod in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
                mod.weight.copy_(0.04 * torch.randn(mod.weight.shape, generator=gen))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t_len = x.shape[1]
        prefix_mean = torch.cumsum(x, dim=1) / torch.arange(1, t_len + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)
        v = self.v_proj(prefix_mean).repeat(1, 1, self.num_heads // max(1, self.num_key_value_heads))
        return 0.05 * self.o_proj(v)


class _TinyLinearAttn(nn.Module):
    def __init__(self, d: int, gen: torch.Generator) -> None:
        super().__init__()
        self.proj = nn.Linear(d, d, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(0.04 * torch.randn((d, d), generator=gen))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t_len = x.shape[1]
        prefix_mean = torch.cumsum(x, dim=1) / torch.arange(1, t_len + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)
        return 0.05 * self.proj(prefix_mean)


class _TinyHybridLayer(nn.Module):
    def __init__(self, d: int, m: int, *, is_full_gqa: bool, seed: int) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.input_layernorm = _TinyQwen3_5RMSNorm(d)
        if is_full_gqa:
            self.self_attn = _TinyFullGqaAttn(d, num_heads=2, num_kv_heads=1, head_dim=d // 2, gen=gen)
        else:
            self.linear_attn = _TinyLinearAttn(d, gen=gen)
        self.post_attention_layernorm = _TinyQwen3_5RMSNorm(d)
        self.mlp = _TinySwiGLUMLP(d, m, gen=gen)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        attn_in = self.input_layernorm(h)
        h = h + (self.self_attn(attn_in) if hasattr(self, "self_attn") else self.linear_attn(attn_in))
        return h + self.mlp(self.post_attention_layernorm(h))


class _TinyHybridQwenModel(nn.Module):
    """8-layer Qwen3.5 3:1 hybrid synthetic model (`layers 3, 7 = full_attention`)."""

    def __init__(self, vocab: int = 64, d: int = 32, m: int = 48, n_layers: int = 8) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(77)
        layer_types = ["full_attention" if (i % 4) == 3 else "linear_attention" for i in range(n_layers)]
        self.config = SimpleNamespace(
            model_type="qwen3_5",
            hidden_size=d,
            intermediate_size=m,
            num_hidden_layers=n_layers,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=d // 2,
            rms_norm_eps=1e-6,
            partial_rotary_factor=0.25,
            rope_parameters={"partial_rotary_factor": 0.25},
            layer_types=layer_types,
        )
        backbone = nn.Module()
        backbone.config = self.config
        backbone.embed_tokens = nn.Embedding(vocab, d)
        with torch.no_grad():
            backbone.embed_tokens.weight.copy_(0.25 * torch.randn((vocab, d), generator=gen))
        backbone.layers = nn.ModuleList(
            [_TinyHybridLayer(d, m, is_full_gqa=((i % 4) == 3), seed=200 + i) for i in range(n_layers)]
        )
        backbone.norm = _TinyQwen3_5RMSNorm(d)

        def _backbone_fwd(input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False):
            del use_cache
            h = backbone.embed_tokens(input_ids)
            if attention_mask is not None:
                h = h * attention_mask.unsqueeze(-1).to(dtype=h.dtype)
            for layer in backbone.layers:
                h = layer(h)
            return backbone.norm(h)

        backbone.forward = _backbone_fwd  # type: ignore[method-assign]
        self.model = backbone
        self.lm_head = nn.Linear(d, vocab, bias=False)
        with torch.no_grad():
            self.lm_head.weight.copy_(0.4 * torch.randn((vocab, d), generator=gen))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False):
        return self.lm_head(self.model(input_ids, attention_mask=attention_mask, use_cache=use_cache))


def _orient_tape(
    tape_id: str,
    world_id: str,
    fold: FoldKind,
    *,
    prompt_tok: int,
    cursor_tok: int,
    mode: str,
    visibility: str,
    repo_group_id: str = "",
    think_toks: tuple[int, ...] | None = None,
) -> EpisodeTape:
    mode_tok = ROUTER_TOKENS[mode]
    spans: list[TapeSpan] = []
    if think_toks is not None:
        spans.append(TapeSpan("ThinkingStance", think_toks, "ThinkingBody", "<think>step</think>"))
    else:
        spans.append(TapeSpan("Base", (prompt_tok,), "Prompt"))
    spans.append(TapeSpan("OrientTrunk", (5, cursor_tok, mode_tok, 9), "ModeLabel"))
    return EpisodeTape(
        tape_id=tape_id,
        world_id=world_id,
        fold=fold,
        repo_group_id=repo_group_id,
        spans=tuple(spans),
        turn_span_start=0 if think_toks is not None else 1,
        router_span_offset=1,
        router_cursor_offset=1,
        epistemic=EpistemicSnap(visibility=visibility),
        expected_mode=mode,
        router_mode_tokens=ROUTER_TOKENS,
        think_close_token_id=59 if think_toks is not None else None,
    )


@contextmanager
def _patch_kernel_couplers(overrides: dict[str, Any]):
    """Patch locked B2/B3 coupler functions simultaneously across `b2_mod`/`b3_mod`, `kernels_pkg`, and `solver_mod`."""
    with ExitStack() as stack:
        for name, replacement in overrides.items():
            for mod in (b2_mod, b3_mod, kernels_pkg, solver_mod):
                if hasattr(mod, name):
                    stack.enter_context(patch.object(mod, name, new=replacement))
        yield


def _build_kernel_spy_harness(
    *,
    b_dark_override: torch.Tensor | None = None,
    reject_leaf_names: set[str] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Construct signature-checked B2/B3 coupler spies returning valid physical tensors in `ker(W_U_top)`."""
    calls: dict[str, list[dict[str, Any]]] = {
        "fit_coaxial_b_dark_carriers": [],
        "compute_native_cursor_margins": [],
        "solve_polished_subcone_diode": [],
        "synthesize_fisher_proportional_slot_pair": [],
        "verify_comounted_bf16_world_guard": [],
        "synthesize_mode_plan_parrot_cloak_block": [],
        "fit_qwen_nope_schema_bridge": [],
    }
    rejected = reject_leaf_names or set()

    sig_coax = inspect.signature(b2_mod.fit_coaxial_b_dark_carriers)
    sig_margins = inspect.signature(b2_mod.compute_native_cursor_margins)
    sig_diode = inspect.signature(b2_mod.solve_polished_subcone_diode)
    sig_pedal = inspect.signature(b2_mod.synthesize_fisher_proportional_slot_pair)
    sig_guard = inspect.signature(b2_mod.verify_comounted_bf16_world_guard)
    sig_parrot = inspect.signature(b3_mod.synthesize_mode_plan_parrot_cloak_block)
    sig_nope = inspect.signature(b3_mod.fit_qwen_nope_schema_bridge)

    def _bind(sig: inspect.Signature, key: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        ba = dict(bound.arguments)
        calls[key].append(ba)
        return ba

    def fake_coax(*args: Any, **kwargs: Any) -> CoaxialCarrierReceipt:
        ba = _bind(sig_coax, "fit_coaxial_b_dark_carriers", *args, **kwargs)
        geom: ModelGeometry = ba["geom"]
        q_forb = _orthonormal_basis_f64(ba["v_forb_basis"], geom.d_model, "v_forb_basis")
        num_c = int(ba["num_carriers"])
        raw = (
            b_dark_override.double().reshape(geom.d_model, -1)[:, :num_c]
            if b_dark_override is not None
            else torch.eye(geom.d_model, dtype=torch.float64)[:, -num_c:]
        )
        cols: list[torch.Tensor] = []
        for c_i in range(num_c):
            v = raw[:, c_i]
            if q_forb.numel() > 0:
                for _ in range(2):
                    v = v - q_forb.T @ (q_forb @ v)
            cols.append(_polish_f32_nullspace(v / v.norm().clamp_min(1e-12), q_forb))
        b_dark = torch.stack(cols, dim=1).contiguous()
        leak = float((q_forb @ b_dark.double()).norm().item()) if q_forb.numel() > 0 else 0.0
        return CoaxialCarrierReceipt(
            src_layer=int(ba["src_layer"]),
            dst_layer=int(ba["dst_layer"]),
            b_dark=b_dark,
            transported_b_dark=b_dark.clone(),
            singular_gains=tuple(1.25 for _ in range(num_c)),
            max_forb_leak=leak,
        )

    def fake_margins(*args: Any, **kwargs: Any) -> torch.Tensor:
        ba = _bind(sig_margins, "compute_native_cursor_margins", *args, **kwargs)
        return torch.full((len(ba["cursor_points"]),), 0.25, dtype=torch.float32)

    def fake_diode(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        ba = _bind(sig_diode, "solve_polished_subcone_diode", *args, **kwargs)
        wg, wu = solve_fisher_reverse_bias_slot_pair(
            ba["xp_sc"],
            ba["eff_negs"],
            ba["eff_bg"],
            ba["within_blocks"],
            G_pair=ba["g_pair"],
            g_pos=ba["g_pos"],
            g_neg=ba["g_neg"],
            u_pos=1.0,
            positive_mass=ba["pos_mass"],
            same_mode_fit_siblings=ba["same_mode_siblings"],
            q_preserve_gate=ba["q_preserve_gate"],
            max_l2_leak=ba["max_l2_leak"],
        )
        return wg.float(), wu.float()

    def fake_pedal(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ba = _bind(sig_pedal, "synthesize_fisher_proportional_slot_pair", *args, **kwargs)
        d = int(ba["xp_sc"].shape[1])
        wg_f = ba["wg_fisher"].float().reshape(d)
        b_c = ba["b_carrier"].float().reshape(d)
        d_ch = ba["d_chord"].double().reshape(d)
        q_forb = (
            _orthonormal_basis_f64(ba["q_forb"], d, "q_forb")
            if (ba["q_forb"] is not None and ba["q_forb"].numel() > 0)
            else None
        )
        col0 = _polish_f32_nullspace(0.70 * d_ch, q_forb)
        col1 = _polish_f32_nullspace(0.30 * d_ch, q_forb)
        return (
            torch.stack([wg_f, wg_f - 0.35], dim=0),
            torch.stack([b_c, 0.50 * b_c], dim=0),
            torch.stack([col0, col1], dim=1).contiguous(),
        )

    def fake_guard(*args: Any, **kwargs: Any) -> GuardVerificationReceipt:
        ba = _bind(sig_guard, "verify_comounted_bf16_world_guard", *args, **kwargs)
        cand: FittedSlotBlock = ba["candidate_block"]
        q_f64 = ba["q_forb_f64"]
        wu_leak = float((q_f64 @ cand.w_down.double()).norm().item()) if (q_f64 is not None and q_f64.numel() > 0) else 0.0
        is_rejected = cand.leaf_name in rejected
        return GuardVerificationReceipt(
            accepted=not is_rejected,
            disposition="omitted_bf16_world_guard" if is_rejected else "accepted",
            worst_world_pos_signed_write=-0.10 if is_rejected else 0.35,
            worst_world_uncommanded_neg_bf16_l2=1.25 if is_rejected else 0.01,
            bg_p95_bf16_l2=0.01,
            wu_nullspace_leak=wu_leak,
            metrics={
                "guard_pos_gate_median": 3.8,
                "guard_neg_gate_max": -4.2,
                "guard_neg_gate_p85": -5.1,
                "guard_bg_leak_max": 0.01,
                "wu_nullspace_leak": wu_leak,
                "worst_world_pos_signed_write": -0.10 if is_rejected else 0.35,
                "worst_world_uncommanded_neg_bf16_l2": 1.25 if is_rejected else 0.01,
            },
        )

    def fake_parrot(*args: Any, **kwargs: Any) -> FittedSlotBlock:
        ba = _bind(sig_parrot, "synthesize_mode_plan_parrot_cloak_block", *args, **kwargs)
        geom: ModelGeometry = ba["geom"]
        q_forb = _orthonormal_basis_f64(geom.w_u_top_basis, geom.d_model, "w_u_top")
        xp = ba["x_parrot_pos"].float()
        negs = [t.float() for t in ba["x_off_and_select"] if t.numel() > 0]
        eff_bg = negs[0] if negs else torch.zeros((0, geom.d_model), dtype=torch.float32)
        wg, wu = solve_fisher_reverse_bias_slot_pair(
            xp, negs or [eff_bg], eff_bg, ba["within_blocks"], g_pos=4.2, g_neg=-8.0, q_preserve_gate=q_forb, max_l2_leak=0.25
        )
        raw_d = torch.ones(geom.d_model, dtype=torch.float64)
        if q_forb.numel() > 0:
            raw_d = raw_d - q_forb.T @ (q_forb @ raw_d)
        wd = _polish_f32_nullspace(0.05 * raw_d / raw_d.norm().clamp_min(1e-12), q_forb).unsqueeze(1).contiguous()
        return FittedSlotBlock(
            leaf_name=str(ba["leaf_name"]),
            site=SiteCoord(layer=int(ba["src_layer"])),
            bank=str(ba["bank"]),
            residency=ResidencyGrade.DYNAMIC_CARTRIDGE,
            slot_lo=geom.base_intermediate_size,
            slot_hi=geom.base_intermediate_size + 1,
            w_gate=wg.float().unsqueeze(0),
            w_up=wu.float().unsqueeze(0),
            w_down=wd,
        )

    def fake_nope(*args: Any, **kwargs: Any) -> tuple[FittedSlotBlock, FittedSlotBlock, dict[str, float]]:
        ba = _bind(sig_nope, "fit_qwen_nope_schema_bridge", *args, **kwargs)
        geom: ModelGeometry = ba["geom"]
        rank_r = int(ba["rank_r"])
        gqa_l = int(ba["gqa_layer"]) if ba["gqa_layer"] is not None else (geom.num_layers - 1)
        src_l = max(0, gqa_l - 1)
        q_forb = _orthonormal_basis_f64(geom.w_u_top_basis, geom.d_model, "w_u_top")
        cols = []
        for r_i in range(rank_r):
            v = torch.zeros(geom.d_model, dtype=torch.float64)
            v[(r_i + 3) % geom.d_model] = 1.0
            if q_forb.numel() > 0:
                v = v - q_forb.T @ (q_forb @ v)
            cols.append(_polish_f32_nullspace(0.05 * v / v.norm().clamp_min(1e-12), q_forb))
        wd = torch.stack(cols, dim=1).contiguous()
        wg = torch.full((rank_r, geom.d_model), 0.1, dtype=torch.float32)
        wu = torch.full((rank_r, geom.d_model), 0.1, dtype=torch.float32)
        b_key = FittedSlotBlock(
            "nope_ddl_key", SiteCoord(src_l), "Prefill:ToolObs", ResidencyGrade.DYNAMIC_CARTRIDGE,
            geom.base_intermediate_size, geom.base_intermediate_size + rank_r, wg, wu, wd,
        )
        b_qry = FittedSlotBlock(
            "nope_read_query", SiteCoord(src_l), "ModePayload:Read", ResidencyGrade.DYNAMIC_CARTRIDGE,
            geom.base_intermediate_size, geom.base_intermediate_size + rank_r, wg.clone(), wu.clone(), wd.clone(),
        )
        return b_key, b_qry, {"fit_pair_acc": 1.0, "guard_pair_acc": 1.0}

    return calls, {
        "fit_coaxial_b_dark_carriers": fake_coax,
        "compute_native_cursor_margins": fake_margins,
        "solve_polished_subcone_diode": fake_diode,
        "synthesize_fisher_proportional_slot_pair": fake_pedal,
        "verify_comounted_bf16_world_guard": fake_guard,
        "synthesize_mode_plan_parrot_cloak_block": fake_parrot,
        "fit_qwen_nope_schema_bridge": fake_nope,
    }


class SqlCrystalRungRecipeTests(unittest.TestCase):
    def test_monotone_rung_containment_and_posture_only_alias(self) -> None:
        p_r1 = build_sql_open_crystal_program("r1_thinking_3subcone")
        p_r1_kw = build_sql_open_crystal_program(rung="r1_thinking_3subcone")
        p_posture = build_sql_open_crystal_program(posture_only=True)
        p_default = build_sql_open_crystal_program()
        p_r2 = build_sql_open_crystal_program(rung="r2_core_crystal")
        p_r3 = build_sql_open_crystal_program(rung="r3_with_nope")

        names_r1 = [g.name for g in p_r1.gestures]
        names_r2 = [g.name for g in p_r2.gestures]
        names_r3 = [g.name for g in p_r3.gestures]

        self.assertEqual(names_r1, [g.name for g in p_r1_kw.gestures])
        self.assertEqual(names_r1, [g.name for g in p_posture.gestures])
        self.assertEqual(names_r2, [g.name for g in p_default.gestures])

        self.assertLess(len(names_r1), len(names_r2))
        self.assertLess(len(names_r2), len(names_r3))
        self.assertTrue(set(names_r1).issubset(set(names_r2)))
        self.assertTrue(set(names_r2).issubset(set(names_r3)))

        self.assertFalse(any(isinstance(g.contrast, NopeBridgeContrast) for g in p_r1.gestures))
        self.assertFalse(any(isinstance(g.contrast, NopeBridgeContrast) for g in p_r2.gestures))
        added_r3 = [g for g in p_r3.gestures if g.name not in set(names_r2)]
        self.assertTrue(added_r3)
        for g in added_r3:
            self.assertIsInstance(g.contrast, NopeBridgeContrast)
            assert isinstance(g.contrast, NopeBridgeContrast)
            self.assertEqual(g.contrast.rank_r, 1)

    def test_r1_touches_thinking_stance_only_with_three_subcone_choreography(self) -> None:
        p_r1 = build_sql_open_crystal_program(rung="r1_thinking_3subcone")
        self.assertGreaterEqual(len(p_r1.gestures), 4)
        for g in p_r1.gestures:
            self.assertEqual(g.bank, "ThinkingStance", f"Rung 1 leaked onto non-ThinkingStance bank in {g.name!r}")

        coax_sensors = [g for g in p_r1.gestures if isinstance(g.contrast, CoaxialBridgeWrite)]
        self.assertEqual(len(coax_sensors), 1)
        sensor = coax_sensors[0]
        self.assertEqual(sensor.focus.visibility, ("uninspected",))
        self.assertIsInstance(sensor.focus.cursor, AfterTokens)
        assert isinstance(sensor.focus.cursor, AfterTokens)
        self.assertEqual(sensor.focus.cursor.offset, 24)
        self.assertIsNotNone(sensor.neg_focus)
        assert sensor.neg_focus is not None
        self.assertTrue({"structure_disclosed", "evidence_observed"}.issubset(set(sensor.neg_focus.visibility)))

        actuators_a = [g for g in p_r1.gestures if g.coaxial_from == sensor.name]
        self.assertEqual(len(actuators_a), 1)
        self.assertIsInstance(actuators_a[0].contrast, TokenCloseContrast)
        self.assertEqual(actuators_a[0].residency, ResidencyGrade.DYNAMIC_CARTRIDGE)
        self.assertAlmostEqual(actuators_a[0].angle_rad, 0.09, places=4)

        guards_b = [g for g in p_r1.gestures if isinstance(g.contrast, ZeroGainGuard)]
        self.assertEqual(len(guards_b), 1)
        self.assertEqual(guards_b[0].angle_rad, 0.0)
        self.assertIs(guards_b[0].focus.require_forced_think, False)
        self.assertTrue({"structure_disclosed", "evidence_observed"}.issubset(set(guards_b[0].focus.visibility)))
        self.assertIsInstance(guards_b[0].focus.cursor, Interior)

        static_c = [g for g in p_r1.gestures if g.residency == ResidencyGrade.STATIC_TRUNK]
        self.assertTrue(static_c)
        self.assertTrue(any(isinstance(g.focus.cursor, NthRepeatMarker) and g.focus.cursor.nth == 2 for g in static_c))
        for g in static_c:
            self.assertAlmostEqual(g.angle_rad, 0.09, places=4)

    def test_r2_orient_epistemic_snap_pedal_angles_parrot_cloak_and_anti_echo(self) -> None:
        p_r2 = build_sql_open_crystal_program(rung="r2_core_crystal")

        orient_actuators = [g for g in p_r2.gestures if g.bank == "OrientTrunk" and isinstance(g.contrast, ModeReadout)]
        self.assertEqual(len(orient_actuators), 7)

        by_mode: dict[str, list[Any]] = {}
        for g in orient_actuators:
            self.assertIsInstance(g.pedal, ProportionalPedalSpec, f"Missing ProportionalPedalSpec on {g.name!r}")
            assert isinstance(g.pedal, ProportionalPedalSpec) and isinstance(g.contrast, ModeReadout)
            self.assertAlmostEqual(g.pedal.tau_margin, 1.8, places=4)
            self.assertAlmostEqual(g.pedal.delta_sat, 3.5, places=4)
            by_mode.setdefault(g.contrast.target_mode, []).append(g)

        self.assertEqual(set(by_mode.keys()), {"Probe", "Result", "Read", "Ask", "Abstain", "Write"})
        self.assertEqual(len(by_mode["Probe"]), 2)

        cold_probes = [g for g in by_mode["Probe"] if g.focus.visibility == ("uninspected",)]
        partial_probes = [g for g in by_mode["Probe"] if g.focus.visibility == ("partial_schema",)]
        self.assertEqual((len(cold_probes), len(partial_probes)), (1, 1))
        self.assertIsNotNone(cold_probes[0].coaxial_from)
        assert cold_probes[0].same_mode_sibling_focus is not None
        assert partial_probes[0].same_mode_sibling_focus is not None

        t_cold = _orient_tape("cold", "1", "fit", prompt_tok=1, cursor_tok=20, mode="Probe", visibility="uninspected")
        t_part = _orient_tape("part", "2", "fit", prompt_tok=2, cursor_tok=21, mode="Probe", visibility="partial_schema")
        self.assertEqual(len(evaluate_focus(t_part, 0, cold_probes[0].same_mode_sibling_focus)), 1)
        self.assertEqual(len(evaluate_focus(t_cold, 0, partial_probes[0].same_mode_sibling_focus)), 1)

        g_result, g_ask, g_abstain = by_mode["Result"][0], by_mode["Ask"][0], by_mode["Abstain"][0]
        g_read, g_write = by_mode["Read"][0], by_mode["Write"][0]
        for g_comp in (*by_mode["Probe"], g_ask, g_abstain):
            self.assertGreaterEqual(g_result.angle_rad, g_comp.angle_rad)

        self.assertEqual(g_abstain.max_subcones, 5)
        self.assertEqual(set(g_abstain.contrast.competitor_modes), {"Result", "Write", "Read", "Ask"})
        self.assertEqual(g_read.max_subcones, 4)
        self.assertEqual((g_result.max_subcones, g_ask.max_subcones, g_write.max_subcones), (3, 3, 3))

        parrot_gestures = [g for g in p_r2.gestures if isinstance(g.contrast, ParrotGateCloakContrast)]
        self.assertEqual(len(parrot_gestures), 2)
        self.assertEqual({g.bank for g in parrot_gestures}, {"ModePlan:Probe", "ModePlan:Read"})
        for g_parrot in parrot_gestures:
            assert isinstance(g_parrot.contrast, ParrotGateCloakContrast) and g_parrot.neg_focus is not None
            self.assertEqual((g_parrot.focus.bank_prefix, g_parrot.contrast.max_heads), (g_parrot.bank, 3))
            self.assertIsInstance(g_parrot.focus.cursor, (SpanStart, Interior))
            self.assertEqual(g_parrot.neg_focus.bank_prefix, "ModePayload:Read")
            self.assertIsInstance(g_parrot.neg_focus.cursor, (SpanStart, FirstUnforcedLocus))
        parrot_by_name = {g.name: g for g in parrot_gestures}
        self.assertEqual(
            set(parrot_by_name["mode_plan_probe_parrot_cloak"].focus.visibility),
            {"partial_schema", "structure_disclosed", "evidence_observed"},
        )
        self.assertEqual(parrot_by_name["mode_plan_read_parrot_cloak"].focus.visibility, ("evidence_observed",))

        self.assertTrue(any(g.bank.startswith("ModePlan") and isinstance(g.focus.cursor, PlanClose) for g in p_r2.gestures))

        probe_payload = [
            g for g in p_r2.gestures
            if (g.bank == "ModePayload:Probe" or g.focus.bank_prefix == "ModePayload:Probe")
            and isinstance(g.focus.cursor, (SpanStart, FirstUnforcedLocus))
        ]
        self.assertTrue(probe_payload)
        g_desc = probe_payload[0]
        assert g_desc.neg_focus is not None
        self.assertEqual(set(g_desc.focus.visibility), {"partial_schema", "structure_disclosed", "evidence_observed"})
        self.assertEqual((g_desc.neg_focus.bank_prefix, g_desc.neg_focus.visibility), ("ModePayload:Probe", ("uninspected",)))
        self.assertIsInstance(g_desc.neg_focus.cursor, (SpanStart, FirstUnforcedLocus))
        self.assertIsInstance(g_desc.contrast, (TwinBranchContrast, ScarUnblend, TokenPairContrast))


class SolverSchedulerDispatchAndGuardTests(unittest.TestCase):
    def _seeded_clustered_model(self) -> _TinyHybridQwenModel:
        model = _TinyHybridQwenModel(vocab=64, d=32, m=48, n_layers=8)
        gen = torch.Generator().manual_seed(909)
        with torch.no_grad():
            emb = model.model.embed_tokens.weight
            e16, e17, esib = torch.zeros(32), torch.zeros(32), torch.zeros(32)
            e16[16], e17[17], esib[18] = 7.0, 7.0, 7.0
            for idx in range(8):
                emb[20 + idx].copy_(e16 + 0.18 * torch.randn(32, generator=gen))
            for idx in range(6):
                emb[28 + idx].copy_(e17 + 0.18 * torch.randn(32, generator=gen))
            for idx in range(10):
                emb[34 + idx].copy_(-(e16 + e17) + 0.18 * torch.randn(32, generator=gen))
            for idx in range(6):
                emb[44 + idx].copy_(esib + 0.18 * torch.randn(32, generator=gen))
        return model

    def test_sc_mass_preserved_when_subcones_ge_2_across_diode_and_pedal(self) -> None:
        model = self._seeded_clustered_model()
        adapter = QwenArchAdapter()
        tapes = [
            *(_orient_tape(f"sc0_h_{i}", "heavy", "fit", prompt_tok=1 + i, cursor_tok=20 + i, mode="Probe", visibility="uninspected", repo_group_id="world_heavy") for i in range(6)),
            *(_orient_tape(f"sc0_l_{i}", "light", "fit", prompt_tok=7 + i, cursor_tok=26 + i, mode="Probe", visibility="uninspected", repo_group_id="world_light") for i in range(2)),
            *(_orient_tape(f"sc1_{i}", f"sc1_{i // 2}", "fit", prompt_tok=9 + i, cursor_tok=28 + i, mode="Probe", visibility="uninspected", repo_group_id=f"world_sc1_{i // 2}") for i in range(4)),
            *(_orient_tape(f"sib_{i}", f"sibw_{i}", "fit", prompt_tok=13 + i, cursor_tok=44 + i, mode="Probe", visibility="partial_schema") for i in range(3)),
            *(_orient_tape(f"neg_{i}", f"negw_{i // 2}", "fit", prompt_tok=1 + i, cursor_tok=34 + i, mode="Result", visibility="evidence_observed") for i in range(4)),
            *(_orient_tape(f"gp_{i}", f"grdp_{i}", "guard", prompt_tok=2 + i, cursor_tok=20 + i, mode="Probe", visibility="uninspected") for i in range(2)),
            *(_orient_tape(f"gn_{i}", f"grdn_{i}", "guard", prompt_tok=3 + i, cursor_tok=38 + i, mode="Result", visibility="evidence_observed") for i in range(2)),
        ]
        sib_focus = orient_commit().when(visibility=("partial_schema",), expected_modes=("Probe",))
        pos_focus = orient_commit().when(visibility=("uninspected",), expected_modes=("Probe",))
        neg_focus = orient_commit().when(expected_modes=("Result",))

        program = poise(
            "diode_2sc", pos_focus, ModeReadout("Probe", ("Result",)),
            neg_focus=neg_focus, same_mode_sibling_focus=sib_focus, bank="OrientTrunk",
            placement=SiteCoord(6), max_subcones=2, pedal=None,
        ) & poise(
            "pedal_2sc", pos_focus, ModeReadout("Probe", ("Result",)),
            neg_focus=neg_focus, same_mode_sibling_focus=sib_focus, bank="OrientTrunk",
            placement=SiteCoord(6), max_subcones=2, pedal=ProportionalPedalSpec(tau_margin=1.8, delta_sat=3.5),
        )

        calls, overrides = _build_kernel_spy_harness()
        with _patch_kernel_couplers(overrides):
            res = compile_crystal_program(
                model, None, adapter, program, tapes, model_id="Qwen/Qwen3.5-0.8B", batch_size=8, emit_sham=False
            )

        by_leaf = {b.leaf_name: b for b in res.blocks}
        self.assertEqual((by_leaf["diode_2sc"].num_slots, by_leaf["pedal_2sc"].num_slots), (2, 4))

        for call_args in calls["solve_polished_subcone_diode"]:
            self.assertGreaterEqual(len(call_args["eff_negs"]), 2)
            self.assertIsNotNone(call_args["pos_mass"], "sc_mass was dropped when len(eff_negs) >= 2")
            self.assertEqual(call_args["same_mode_siblings"].shape[0], 3)

        sc0_diode = next(c for c in calls["solve_polished_subcone_diode"] if int(c["xp_sc"].shape[0]) == 8)
        mass_d = sc0_diode["pos_mass"].double().reshape(-1)
        self.assertAlmostEqual(float((mass_d[6] / mass_d[0]).item()), 3.0, places=5)

        self.assertTrue(calls["compute_native_cursor_margins"])
        self.assertEqual(len(calls["synthesize_fisher_proportional_slot_pair"]), 2)
        sc0_pedal = next(c for c in calls["synthesize_fisher_proportional_slot_pair"] if int(c["xp_sc"].shape[0]) == 8)
        mass_p = sc0_pedal["pos_mass"].double().reshape(-1)
        self.assertAlmostEqual(float((mass_p[6] / mass_p[0]).item()), 3.0, places=5)
        self.assertAlmostEqual(float(sc0_pedal["tau"]), 1.8, places=5)
        self.assertAlmostEqual(float(sc0_pedal["delta_sat"]), 3.5, places=5)

    def test_coaxial_bridge_binds_b_dark_to_src_only_and_mounts_upstream_for_dst(self) -> None:
        model = self._seeded_clustered_model()
        adapter = QwenArchAdapter()
        geom = adapter.inspect_geometry(model, None, "Qwen/Qwen3.5-0.8B")

        v_probe = adapter.readout_direction(geom, [10], [13])
        e16, e17 = torch.zeros(geom.d_model, dtype=torch.float64), torch.zeros(geom.d_model, dtype=torch.float64)
        e16[16], e17[17] = 1.0, 1.0
        avoid = torch.cat([geom.w_u_top_basis.double(), v_probe.reshape(1, -1), e16.reshape(1, -1), e17.reshape(1, -1)], dim=0)
        _, _, vh = torch.linalg.svd(avoid, full_matrices=True)
        u_dark = vh[-1].contiguous()

        tapes = [
            t
            for i in range(6)
            for t in (
                _orient_tape(f"cp_{i}", f"cp_{i}", "guard" if i >= 4 else "fit", prompt_tok=1 + i, cursor_tok=20 + i, mode="Probe", visibility="uninspected"),
                _orient_tape(f"cn_{i}", f"cn_{i}", "guard" if i >= 4 else "fit", prompt_tok=1 + i, cursor_tok=34 + i, mode="Result", visibility="evidence_observed"),
            )
        ]
        program = notice(
            "mid_probe_sensor",
            orient_commit().when(visibility=("uninspected",)),
            neg_focus=orient_commit().when(visibility=("evidence_observed",)),
            placement=StageBand.MID_SENSOR,
            bank="OrientTrunk",
            angle_rad=0.08,
        ) >> poise(
            "late_probe_act",
            orient_commit().when(visibility=("uninspected",)),
            ModeReadout("Probe", ("Result",)),
            neg_focus=orient_commit().when(visibility=("evidence_observed",)),
            bank="OrientTrunk",
            placement=StageBand.LATE_ACTUATOR,
            angle_rad=0.07,
            max_subcones=1,
        )

        mounted_at_layer: list[tuple[set[int], tuple[str, ...]]] = []
        orig_capture = adapter.capture_site_activations

        def spy_capture(*c_args: Any, **c_kwargs: Any):
            queries = c_args[4] if len(c_args) > 4 else c_kwargs["queries"]
            mounted = c_args[5] if len(c_args) > 5 else c_kwargs.get("mounted_blocks", ())
            mounted_at_layer.append(({q.site.layer for q in queries}, tuple(b.leaf_name for b in mounted)))
            return orig_capture(*c_args, **c_kwargs)

        calls, overrides = _build_kernel_spy_harness(b_dark_override=u_dark.unsqueeze(1))
        with _patch_kernel_couplers(overrides), patch.object(adapter, "capture_site_activations", side_effect=spy_capture):
            res = compile_crystal_program(
                model, None, adapter, program, tapes, model_id="Qwen/Qwen3.5-0.8B", batch_size=8, emit_sham=False
            )

        self.assertEqual(len(calls["fit_coaxial_b_dark_carriers"]), 1)
        coax_call = calls["fit_coaxial_b_dark_carriers"][0]
        self.assertLess(coax_call["src_layer"], coax_call["dst_layer"])

        by_leaf = {b.leaf_name: b for b in res.blocks}
        src_blk, dst_blk = by_leaf["mid_probe_sensor"], by_leaf["mid_probe_sensor_to_late_probe_act"]
        self.assertEqual((src_blk.site.layer, dst_blk.site.layer), (coax_call["src_layer"], coax_call["dst_layer"]))
        self.assertTrue(
            any(dst_blk.site.layer in layers and "mid_probe_sensor" in m_names for layers, m_names in mounted_at_layer)
        )

        cos_src_dark = abs(float((F.normalize(src_blk.w_down[:, 0].double(), dim=0) @ u_dark).item()))
        cos_dst_dark = abs(float((F.normalize(dst_blk.w_down[:, 0].double(), dim=0) @ u_dark).item()))
        self.assertGreater(cos_src_dark, 0.90)
        self.assertLess(cos_dst_dark, 0.15)

    def test_parrot_cloak_and_nope_bridge_dispatch_on_qwen_hybrid(self) -> None:
        model = self._seeded_clustered_model()
        adapter = QwenArchAdapter()
        p_r3 = build_sql_open_crystal_program(rung="r3_with_nope")
        parrot_and_nope = type(p_r3)(
            tuple(g for g in p_r3.gestures if g.name in {"mode_plan_probe_parrot_cloak", "sql_schema_nope_bridge"})
        )
        self.assertEqual(len(parrot_and_nope.gestures), 2)

        tapes: list[EpisodeTape] = []
        for i in range(6):
            fold: FoldKind = "guard" if i >= 4 else "fit"
            ddl_toks = (1, 2, 20 + i)
            qry_toks = (1, 2, 20 + i, 50, 28 + (i % 4))
            rb = RelationalSpanBinding(
                table="orders",
                column="customer_id",
                ddl_token_ids=ddl_toks,
                ddl_span_banks=(("Prefill:ToolObs", 3),),
                ddl_cursor_pos=2,
                query_token_ids=qry_toks,
                query_span_banks=(("Prefill:ToolObs", 3), ("ModePayload:Read", 2)),
                query_cursor_pos=4,
                decoy_cursors=(((1, 2, 34 + i), (("Prefill:ToolObs", 3),), 2),),
            )
            tapes.append(
                EpisodeTape(
                    tape_id=f"plan_probe_{i}",
                    world_id=f"wp_{i}",
                    fold=fold,
                    spans=(
                        TapeSpan("Prefill:ToolObs", ddl_toks, "ToolObs"),
                        TapeSpan("ModePlan:Probe", (20 + i, 40, 198), "ModePlan", "Plan: inspect.\n"),
                    ),
                    turn_span_start=1,
                    epistemic=EpistemicSnap(visibility="partial_schema"),
                    expected_mode="Probe",
                    relational_bindings=(rb,),
                )
            )
            tapes.append(
                EpisodeTape(
                    tape_id=f"payload_read_{i}",
                    world_id=f"wr_{i}",
                    fold=fold,
                    spans=(
                        TapeSpan("Prefill:ToolObs", ddl_toks, "ToolObs"),
                        TapeSpan("ModePayload:Read", (34 + i, 28 + (i % 4)), "ModePayload", "SELECT id FROM orders;"),
                    ),
                    turn_span_start=1,
                    first_unforced_offset=0,
                    epistemic=EpistemicSnap(visibility="structure_disclosed"),
                    expected_mode="Read",
                    relational_bindings=(rb,),
                )
            )

        calls, overrides = _build_kernel_spy_harness()
        with _patch_kernel_couplers(overrides):
            res = compile_crystal_program(
                model, None, adapter, parrot_and_nope, tapes, model_id="Qwen/Qwen3.5-0.8B", batch_size=8, emit_sham=False
            )

        self.assertEqual(len(calls["synthesize_mode_plan_parrot_cloak_block"]), 1)
        p_call = calls["synthesize_mode_plan_parrot_cloak_block"][0]
        self.assertEqual((p_call["bank"], p_call["max_heads"]), ("ModePlan:Probe", 3))
        self.assertLess(p_call["src_layer"], p_call["gqa_layer"])
        self.assertTrue(any(t.shape[0] > 0 for t in p_call["x_off_and_select"]))

        self.assertEqual(len(calls["fit_qwen_nope_schema_bridge"]), 1)
        self.assertEqual(calls["fit_qwen_nope_schema_bridge"][0]["rank_r"], 1)
        self.assertTrue({"nope_ddl_key", "nope_read_query"}.issubset({b.leaf_name for b in res.blocks}))

    def test_hard_bf16_world_guard_commanded_neg_mask_and_zero_p85_softening(self) -> None:
        model = self._seeded_clustered_model()
        adapter = QwenArchAdapter()
        tapes = [
            t
            for i in range(6)
            for t in (
                _orient_tape(f"p_{i}", f"wp_{i}", "guard" if i >= 4 else "fit", prompt_tok=1, cursor_tok=20 + i, mode="Probe", visibility="uninspected", think_toks=(10, 20 + i, 59)),
                _orient_tape(f"r_{i}", f"wr_{i}", "guard" if i >= 4 else "fit", prompt_tok=2, cursor_tok=28 + i, mode="Result", visibility="evidence_observed", think_toks=(11, 28 + i, 59)),
                _orient_tape(f"a_{i}", f"wa_{i}", "guard" if i >= 4 else "fit", prompt_tok=3, cursor_tok=34 + i, mode="Ask", visibility="uninspected", think_toks=(12, 34 + i, 59)),
            )
        ]
        program = (
            poise(
                "think_ask_other_bank",
                thinking_span().when(expected_modes=("Ask",)).at(SpanEnd()),
                TokenCloseContrast(close_token_id=59),
                neg_focus=thinking_span().when(expected_modes=("Result",)).at(SpanEnd()),
                bank="ThinkingStance",
                placement=SiteCoord(5),
                max_subcones=1,
            )
            & poise(
                "orient_probe_ok",
                orient_commit().when(expected_modes=("Probe",)),
                ModeReadout("Probe", ("Result", "Ask")),
                neg_focus=orient_commit().when(excluded_expected_modes=("Probe",)),
                bank="OrientTrunk",
                placement=SiteCoord(6),
                max_subcones=1,
            )
            & poise(
                "orient_result_guard_fail",
                orient_commit().when(expected_modes=("Result",)),
                ModeReadout("Result", ("Probe", "Ask")),
                neg_focus=orient_commit().when(excluded_expected_modes=("Result",)),
                bank="OrientTrunk",
                placement=SiteCoord(6),
                max_subcones=1,
            )
        )

        calls, overrides = _build_kernel_spy_harness(reject_leaf_names={"orient_result_guard_fail"})
        with _patch_kernel_couplers(overrides):
            res = compile_crystal_program(
                model, None, adapter, program, tapes,
                model_id="Qwen/Qwen3.5-0.8B", batch_size=8, enforce_guard=True, emit_sham=False,
            )

        guard_by_name = {c["candidate_block"].leaf_name: c for c in calls["verify_comounted_bf16_world_guard"]}
        res_guard_call = guard_by_name["orient_result_guard_fail"]
        comount_names = [b.leaf_name for b in res_guard_call["co_mounted_bank_blocks"]]
        self.assertIn("orient_probe_ok", comount_names)
        self.assertNotIn("think_ask_other_bank", comount_names)

        cmd_mask = res_guard_call["commanded_neg_mask"]
        assert cmd_mask is not None
        neg_worlds = list(res_guard_call["neg_worlds"])
        self.assertEqual(int(cmd_mask.numel()), len(neg_worlds))
        for is_cmd, w_name in zip(cmd_mask.bool().tolist(), neg_worlds):
            self.assertEqual(is_cmd, "wp_" in str(w_name), f"Unexpected commanded_neg_mask={is_cmd} for {w_name!r}")

        mounted_names = {b.leaf_name for b in res.blocks}
        self.assertIn("orient_probe_ok", mounted_names)
        self.assertNotIn("orient_result_guard_fail", mounted_names)
        self.assertNotEqual({sc.name: sc for sc in res.scorecards}["orient_result_guard_fail"].disposition, "accepted")


class CliAndWindTunnelRungWiringTests(unittest.TestCase):
    def test_crystal_compiler_cli_compile_sql_rung_and_posture_only_flags(self) -> None:
        dummy_geom = ModelGeometry(
            model_id="Qwen/Qwen3.5-0.8B", family="qwen_hybrid", d_model=8, base_intermediate_size=16,
            num_layers=4, total_visits=4, vocab_size=32, compute_dtype="bfloat16",
            rmsnorm_convention="one_plus_offset", rms_norm_eps=1e-6, w_u=torch.zeros((32, 8)),
            final_norm_scale=torch.ones(8), w_u_top_basis=torch.zeros((0, 8), dtype=torch.float64),
        )
        dummy_res = CompilationResult(geom=dummy_geom, blocks=(), sham_blocks=(), scorecards=())
        compiled_programs: list[Any] = []

        def fake_compile(_m: Any, _tok: Any, _ad: Any, prog: Any, _tapes: Any, **_kw: Any) -> CompilationResult:
            compiled_programs.append(prog)
            return dummy_res

        with TemporaryDirectory() as tmp:
            tapes_p = Path(tmp) / "tapes.jsonl"
            tapes_p.write_text("", encoding="utf-8")
            base_argv = ["compile-sql", "--model", "Qwen/Qwen3.5-0.8B", "--tapes-jsonl", str(tapes_p), "--out-cartridge", str(Path(tmp) / "c.json"), "--out-scorecard", str(Path(tmp) / "s.json")]

            with (
                patch.object(crystal_cli, "_load_qwen_model_and_tokenizer", return_value=(object(), object(), None)),
                patch.object(crystal_cli, "compile_crystal_program", side_effect=fake_compile),
                patch.object(crystal_cli, "emit_compilation_artifacts", return_value={"widened_slots": 0}),
            ):
                self.assertEqual(crystal_cli.main(base_argv), 0)
                self.assertEqual(crystal_cli.main([*base_argv, "--posture-only"]), 0)
                for r_flag in ("r1_thinking_3subcone", "r2_core_crystal", "r3_with_nope"):
                    self.assertEqual(crystal_cli.main([*base_argv, "--rung", r_flag]), 0)
                with self.assertRaises(SystemExit):
                    crystal_cli.main([*base_argv, "--rung", "invalid_rung"])

        expected_names = [
            [g.name for g in build_sql_open_crystal_program(rung=r).gestures]
            for r in ("r2_core_crystal", "r1_thinking_3subcone", "r1_thinking_3subcone", "r2_core_crystal", "r3_with_nope")
        ]
        self.assertEqual([[g.name for g in p.gestures] for p in compiled_programs], expected_names)

    @unittest.skipUnless((_SCRIPTS_DIR / "wsm_cavalry").is_dir(), "wsm_cavalry not staged in isolated Buck2 subset")
    def test_host_runner_maps_rungs_auto_extracts_tapes_and_preserves_legacy_compile(self) -> None:
        from wsm_cavalry import wind_tunnel
        from wsm_cavalry.wind_tunnel import CompileRungSpec, EvalSuiteRunSpec, HostPipelineSpec, run_host_pipeline

        with TemporaryDirectory() as tmp:
            ws, snap_dir = Path(tmp) / "ws", Path(tmp) / "hf_snap_08b"
            snap_dir.mkdir(parents=True)
            (snap_dir / "config.json").write_text("{}", encoding="utf-8")
            recorded_argvs: list[list[str]] = []

            def fake_subproc_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                self.assertIs(kwargs.get("shell"), False)
                recorded_argvs.append(list(argv))
                if argv[0] == "nvidia-smi":
                    return subprocess.CompletedProcess(argv, 0, stdout="18000\n", stderr="")
                if "--oracle-capture-out" in argv:
                    cap_out = Path(argv[argv.index("--oracle-capture-out") + 1])
                    cap_out.parent.mkdir(parents=True, exist_ok=True)
                    cap_out.write_text('{"schema":"capture"}', encoding="utf-8")
                    return subprocess.CompletedProcess(argv, 0, stdout="harvest ok", stderr="")
                if "extract-sql-tapes" in argv:
                    out_jsonl = Path(argv[argv.index("--out-jsonl") + 1])
                    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
                    out_jsonl.write_text('{"tape_id":"t0"}\n', encoding="utf-8")
                    return subprocess.CompletedProcess(argv, 0, stdout='{"status":"ok"}', stderr="")
                if "compile-sql" in argv:
                    Path(argv[argv.index("--out-cartridge") + 1]).write_text("{}", encoding="utf-8")
                    Path(argv[argv.index("--out-scorecard") + 1]).write_text("{}", encoding="utf-8")
                    return subprocess.CompletedProcess(argv, 0, stdout='{"status":"ok"}', stderr="")
                if len(argv) >= 2 and argv[1] == "compile":
                    Path(argv[argv.index("--out-json") + 1]).write_text("{}", encoding="utf-8")
                    if "--scorecard-out-json" in argv:
                        Path(argv[argv.index("--scorecard-out-json") + 1]).write_text("{}", encoding="utf-8")
                    return subprocess.CompletedProcess(argv, 0, stdout="legacy compile ok", stderr="")
                if "--out-json" in argv and "nursery" in argv:
                    Path(argv[argv.index("--out-json") + 1]).write_text('{"overall":{"passed":1,"nodes":1}}', encoding="utf-8")
                    Path(argv[argv.index("--failures-jsonl") + 1]).write_text("", encoding="utf-8")
                    return subprocess.CompletedProcess(argv, 0, stdout="eval ok", stderr="")
                raise AssertionError(f"Unexpected subprocess argv: {argv!r}")

            fake_daemon = MagicMock()
            fake_daemon.poll.return_value = None

            with (
                patch.object(wind_tunnel.subprocess, "run", side_effect=fake_subproc_run),
                patch.object(wind_tunnel.subprocess, "Popen", return_value=fake_daemon),
                patch.object(wind_tunnel, "probe_daemon_health", return_value={"status": "ok", "executable_ready": True, "worker_pid": 4242}),
                patch.object(wind_tunnel, "verify_worker_proc_cmdline", return_value=True),
                patch.object(wind_tunnel.os, "kill"),
            ):
                spec_auto = HostPipelineSpec(
                    scale_tag="08b_post", model_id="Qwen/Qwen3.5-0.8B", workspace_root=str(ws), keep_daemons=False,
                    harvest_cal_worlds=8, harvest_cal_seed=7,
                    compile_rungs=(
                        CompileRungSpec(rung_tag="r1_thinking_3subcone", enable_stages=("ThinkingStance",)),
                        CompileRungSpec(rung_tag="r2_core_crystal", enable_stages=("ThinkingStance", "OrientTrunk")),
                        CompileRungSpec(rung_tag="r3_with_nope", enable_stages=("ThinkingStance", "OrientTrunk", "ModePayload")),
                    ),
                    eval_suites=(EvalSuiteRunSpec.parse("dev12_luna"),), model_path_override=str(snap_dir),
                )
                run_host_pipeline(spec_auto)

                extract_cmds = [c for c in recorded_argvs if "extract-sql-tapes" in c]
                compile_sql_cmds = [c for c in recorded_argvs if "compile-sql" in c]
                self.assertGreaterEqual(len(extract_cmds), 1)
                expected_auto_tapes = str(ws.resolve() / "captures" / "08b_post" / "tapes_08b_post.jsonl")
                self.assertEqual(extract_cmds[0][extract_cmds[0].index("--out-jsonl") + 1], expected_auto_tapes)
                self.assertEqual(
                    [c[c.index("--rung") + 1] for c in compile_sql_cmds],
                    ["r1_thinking_3subcone", "r2_core_crystal", "r3_with_nope"],
                )
                for c in compile_sql_cmds:
                    self.assertEqual(c[c.index("--tapes-jsonl") + 1], expected_auto_tapes)

                recorded_argvs.clear()
                rel_tapes = "crystal_tapes/tapes_08b_post.jsonl"
                (ws / rel_tapes).parent.mkdir(parents=True, exist_ok=True)
                (ws / rel_tapes).write_text('{"tape_id":"pre"}\n', encoding="utf-8")
                spec_explicit = HostPipelineSpec(
                    scale_tag="08b_post", model_id="Qwen/Qwen3.5-0.8B", workspace_root=str(ws), keep_daemons=False,
                    crystal_tapes_rel_path=rel_tapes,
                    compile_rungs=(
                        CompileRungSpec(rung_tag="custom_think", enable_stages=("ThinkingStance",)),
                        CompileRungSpec(rung_tag="custom_core", enable_stages=("ThinkingStance", "OrientTrunk")),
                        CompileRungSpec(rung_tag="crystal_nope_probe", enable_stages=("ThinkingStance", "OrientTrunk")),
                    ),
                    eval_suites=(EvalSuiteRunSpec.parse("dev12_luna"),), model_path_override=str(snap_dir), force=True,
                )
                run_host_pipeline(spec_explicit)
                self.assertEqual([c for c in recorded_argvs if "extract-sql-tapes" in c], [])
                self.assertEqual(
                    [c[c.index("--rung") + 1] for c in recorded_argvs if "compile-sql" in c],
                    ["r1_thinking_3subcone", "r2_core_crystal", "r3_with_nope"],
                )

                recorded_argvs.clear()
                spec_legacy = HostPipelineSpec(
                    scale_tag="08b_post", model_id="Qwen/Qwen3.5-0.8B", workspace_root=str(ws), keep_daemons=False,
                    harvest_cal_bank="cal_24w.json",
                    compile_rungs=(CompileRungSpec(rung_tag="r1_orient", enable_stages=("OrientTrunk",)),),
                    eval_suites=(EvalSuiteRunSpec.parse("dev12_luna"),), model_path_override=str(snap_dir), force=True,
                )
                run_host_pipeline(spec_legacy)
                self.assertEqual([c for c in recorded_argvs if "compile-sql" in c], [])
                self.assertEqual(len([c for c in recorded_argvs if len(c) >= 2 and c[1] == "compile"]), 1)


if __name__ == "__main__":
    unittest.main()
