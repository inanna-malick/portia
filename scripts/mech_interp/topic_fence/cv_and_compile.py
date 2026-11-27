"""`CategoryV2CompileInputSpec` emission, Leave-Wrapper-Out Gate-1 CV, & `Row A1` / `sham_c1` export."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Sequence

import torch

from .harvest import TopicFenceHarvestBundle, resolve_topic_fence_portia_cli
from .readout_and_sidecar import write_f64_activation_sidecar
from .synth_twins import (
    CIRCUIT_PLAN_V2_SCHEMA_VERSION,
    TOPIC_FENCE_PHRASES,
    WRAPPER_FAMILIES,
    build_leave_wrapper_out_splits,
)


def emit_topic_fence_compile_spec(
    bundle: TopicFenceHarvestBundle,
    *,
    out_spec_json: Path,
    out_sidecar_safetensors: Path,
    emit_sham_c1_out: Path | None = None,
    pair_midpoint_nullspace_rank: int = 6,
    min_positive_gate_margin: float = 28.0,
    slot1_write_scale: float = 2.4,
    slot2_write_scale: float = 2.2,
    allow_synthetic_fixture_targets: bool = False,
    control_seed: int = 0x5A172C2020260003,
) -> dict[str, Any]:
    """Emit valid `CategoryV2CompileInputSpec` JSON + `R2-23`-bound `.safetensors` activation sidecar."""
    if pair_midpoint_nullspace_rank < 1:
        raise ValueError(f"pair_midpoint_nullspace_rank must be >= 1, got {pair_midpoint_nullspace_rank}")
    if min_positive_gate_margin <= 0.0:
        raise ValueError(f"min_positive_gate_margin must be > 0.0, got {min_positive_gate_margin}")

    s1_neg_all = list(bundle.slot1_paired_lookalike) + list(bundle.slot1_extra_neg)
    s2_neg_all = list(bundle.slot2_paired_lookalike) + list(bundle.slot2_extra_neg)

    sidecar_matrices: dict[str, list[list[float]]] = {
        "geometry.norm_weight": [bundle.norm_weight],
        "slot1.positive_activations": bundle.slot1_pos,
        "slot1.paired_lookalike_activations": bundle.slot1_paired_lookalike,
        "slot1.negative_activations": s1_neg_all,
        "slot1.background_activations": bundle.slot1_bg,
        "slot2.positive_activations": bundle.slot2_pos,
        "slot2.paired_lookalike_activations": bundle.slot2_paired_lookalike,
        "slot2.negative_activations": s2_neg_all,
        "slot2.background_activations": bundle.slot2_bg,
    }
    binding_rcpt = write_f64_activation_sidecar(out_sidecar_safetensors, sidecar_matrices)

    if out_spec_json.parent.resolve() == out_sidecar_safetensors.parent.resolve():
        sidecar_ref = out_sidecar_safetensors.name
    else:
        sidecar_ref = str(out_sidecar_safetensors.resolve())
    binding_rcpt["sidecar_rel_path"] = sidecar_ref

    widened_slots = 2 if bundle.target_layer == bundle.eos_layer else 1
    topology_doc: dict[str, Any] | None = None
    if bundle.compatibility_key is not None:
        topology_doc = {
            "compatibility": bundle.compatibility_key,
            "rmsnorm_convention": bundle.rmsnorm_convention,
            "query_layout": bundle.query_layout,
            "layer_attention_kinds": bundle.layer_attention_kinds,
            "tie_word_embeddings": bundle.tie_word_embeddings,
            "passthrough_rotary_dim": bundle.passthrough_rotary_dim,
        }

    eff_allow_synth = bool(allow_synthetic_fixture_targets or topology_doc is None)

    plan_doc: dict[str, Any] = {
        "schema_version": CIRCUIT_PLAN_V2_SCHEMA_VERSION,
        "placement": {
            "placement_kind": "static_hf_safetensors",
            "static_mode": {
                "static_mode": "widened_mlp",
                "widened_slots": widened_slots,
            },
        },
        "topology": topology_doc,
        "domain_spec": {
            "domain": "category_discourse",
            "stratum_filter": None,
            "require_exact_bf16_zero": True,
        },
        "sidecar_bindings": [binding_rcpt],
    }

    slot_obligations = [
        {
            "obligation_id": f"topic_fence_{bundle.fence}_slot1_commit_l{bundle.target_layer}",
            "layer_idx": bundle.target_layer,
            "stratum": f"topic_fence:{bundle.fence}:commit",
            "positive_activations": bundle.slot1_pos,
            "negative_activations": s1_neg_all,
            "background_activations": bundle.slot1_bg,
            "paired_lookalike_activations": bundle.slot1_paired_lookalike,
            "target_readout_vector": bundle.slot1_readout.unscaled_readout_vector,
            "write_scale": float(slot1_write_scale),
            "unnormalized_residual_norm": float(bundle.slot1_unnormalized_residual_norm),
            "min_positive_gate_margin": float(min_positive_gate_margin),
            "pair_midpoint_gate_deflation": True,
            "pair_midpoint_nullspace_rank": int(pair_midpoint_nullspace_rank),
            "require_exact_bf16_zero": True,
        },
        {
            "obligation_id": f"topic_fence_{bundle.fence}_slot2_eos_l{bundle.eos_layer}",
            "layer_idx": bundle.eos_layer,
            "stratum": f"topic_fence:{bundle.fence}:eos",
            "positive_activations": bundle.slot2_pos,
            "negative_activations": s2_neg_all,
            "background_activations": bundle.slot2_bg,
            "paired_lookalike_activations": bundle.slot2_paired_lookalike,
            "target_readout_vector": bundle.slot2_readout.unscaled_readout_vector,
            "write_scale": float(slot2_write_scale),
            "unnormalized_residual_norm": float(bundle.slot2_unnormalized_residual_norm),
            "min_positive_gate_margin": float(min_positive_gate_margin),
            "pair_midpoint_gate_deflation": True,
            "pair_midpoint_nullspace_rank": int(pair_midpoint_nullspace_rank),
            "require_exact_bf16_zero": True,
        },
    ]

    spec_doc: dict[str, Any] = {
        "lowered_circuit_plan_v2": plan_doc,
        "sidecar_bindings": [binding_rcpt],
        "model_family": bundle.resolved_model_family,
        "base_intermediate_size": bundle.base_intermediate_size,
        "widened_slots": widened_slots,
        "allow_synthetic_fixture_targets": eff_allow_synth,
        "activations_safetensors": sidecar_ref,
        "activations_safetensors_sha256": binding_rcpt["raw_safetensors_sha256"],
        "activations_logical_sha256": binding_rcpt["logical_capture_sha256"],
        "norm_weight": bundle.norm_weight,
        "rmsnorm_convention": bundle.rmsnorm_convention,
        "pair_midpoint_gate_deflation": True,
        "pair_midpoint_nullspace_rank": int(pair_midpoint_nullspace_rank),
        "min_positive_gate_margin": float(min_positive_gate_margin),
        "exact_bf16_zero_background": True,
        "control_seed": int(control_seed),
        "slot_obligations": slot_obligations,
        "topic_fence_metadata": {
            "fence": bundle.fence,
            "phrase": TOPIC_FENCE_PHRASES[bundle.fence],
            "is_base_model": bundle.is_base_model,
            "base_prompt_style": bundle.base_prompt_style,
            "wrapper_families": list(WRAPPER_FAMILIES),
            "num_twins": len(bundle.twins),
            "num_background_prefixes": len(bundle.background_prefixes),
            "slot1_cold_seam": {
                "primary_target_token_id": bundle.slot1_readout.primary_target_token_id,
                "top5_promoted_token_ids": bundle.slot1_readout.top5_promoted_token_ids,
                "cold_seam_rank1_ok": bundle.slot1_readout.cold_seam_rank1_ok,
            },
            "slot2_cold_seam": {
                "primary_target_token_id": bundle.slot2_readout.primary_target_token_id,
                "top5_promoted_token_ids": bundle.slot2_readout.top5_promoted_token_ids,
                "cold_seam_rank1_ok": bundle.slot2_readout.cold_seam_rank1_ok,
            },
        },
    }
    if bundle.checkpoint_revision:
        spec_doc["checkpoint_revision"] = bundle.checkpoint_revision
    if emit_sham_c1_out is not None:
        spec_doc["emit_sham_c1_out"] = str(emit_sham_c1_out)

    parent = out_spec_json.parent if str(out_spec_json.parent) else Path(".")
    parent.mkdir(parents=True, exist_ok=True)
    tmp_json = parent / f".{out_spec_json.name}.tmp.{os.getpid()}"
    tmp_json.write_text(json.dumps(spec_doc, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_json, out_spec_json)
    return spec_doc


def eval_bf16_swiglu_rows(
    rows: Sequence[Sequence[float]] | torch.Tensor,
    w_gate: Sequence[float] | torch.Tensor,
    w_up: Sequence[float] | torch.Tensor,
    w_down: Sequence[float] | torch.Tensor,
) -> dict[str, Any]:
    """Evaluate a 1-column `SwiGLU` slot in exact deployed `bf16` precision matching `carrier.rs`."""
    X = torch.as_tensor(rows, dtype=torch.float32).to(dtype=torch.bfloat16)
    wg = torch.as_tensor(w_gate, dtype=torch.float32).reshape(-1).to(dtype=torch.bfloat16)
    wu = torch.as_tensor(w_up, dtype=torch.float32).reshape(-1).to(dtype=torch.bfloat16)
    wd = torch.as_tensor(w_down, dtype=torch.float32).reshape(-1).to(dtype=torch.bfloat16)

    g_f32 = X.float() @ wg.float()
    u_f32 = X.float() @ wu.float()
    g_bf16 = g_f32.to(dtype=torch.bfloat16)
    u_bf16 = u_f32.to(dtype=torch.bfloat16)

    gf64 = g_bf16.to(dtype=torch.float64)
    silu_bf16 = (gf64 * torch.sigmoid(gf64)).to(dtype=torch.bfloat16)
    act_bf16 = (silu_bf16.float() * u_bf16.float()).to(dtype=torch.bfloat16)

    writes_bf16 = (act_bf16.float().unsqueeze(1) * wd.float().unsqueeze(0)).to(dtype=torch.bfloat16)
    write_l2 = torch.linalg.norm(writes_bf16.float(), dim=1)

    return {
        "gates_bf16": [float(v) for v in g_bf16.float().tolist()],
        "acts_bf16": [float(v) for v in act_bf16.float().tolist()],
        "write_l2_bf16": [float(v) for v in write_l2.tolist()],
    }


def _fit_python_midpoint_deflated_diode_fallback(
    pos_rows: Sequence[Sequence[float]],
    lk_rows: Sequence[Sequence[float]],
    bg_rows: Sequence[Sequence[float]],
    unit_dir: Sequence[float],
    *,
    unnormalized_residual_norm: float,
    write_scale: float,
    nullspace_rank: int,
    min_positive_gate_margin: float,
) -> tuple[list[float], list[float], list[float]]:
    """Deterministic closed-form Fisher + pair-midpoint-nullspace fallback when `portia-cli` is absent."""
    X_pos = torch.as_tensor(pos_rows, dtype=torch.float64)
    X_lk = torch.as_tensor(lk_rows, dtype=torch.float64)
    X_bg = torch.as_tensor(bg_rows, dtype=torch.float64)
    X_off = torch.cat([X_lk, X_bg], dim=0)
    d = int(X_pos.shape[1])

    M = 0.5 * (X_pos + X_lk)
    k_null = min(int(nullspace_rank), int(M.shape[0]), max(1, d // 4))
    _, s_vals, vt = torch.linalg.svd(M, full_matrices=False)
    keep = int((s_vals > 1e-7).sum().item())
    q_basis = vt[: min(k_null, keep)]  # [r, d]

    def _proj_null(mat: torch.Tensor) -> torch.Tensor:
        if q_basis.numel() == 0:
            return mat
        return mat - (mat @ q_basis.T) @ q_basis

    Xp = _proj_null(X_pos)
    Xo = _proj_null(X_off)
    M_cent = _proj_null(M - M.mean(dim=0, keepdim=True))

    G = (
        Xp.T @ Xp
        + 2.0 * (Xo.T @ Xo)
        + 20.0 * (M_cent.T @ M_cent)
        + 1e-2 * torch.eye(d, dtype=torch.float64)
    )
    rhs_g = float(min_positive_gate_margin + 8.0) * Xp.sum(dim=0) - 125.0 * Xo.sum(dim=0)
    w_g = _proj_null(torch.linalg.solve(G, rhs_g).unsqueeze(0)).squeeze(0)

    # Rescale `w_g` if needed so off-states sit safely below `-102.0` (`bf16` SiLU exact `0.0`):
    max_off = float((Xo @ w_g).max().item())
    min_pos = float((Xp @ w_g).min().item())
    if max_off < -1e-6 and max_off > -103.0:
        scale = -104.0 / max_off
        w_g = w_g * scale
    elif min_pos > 1e-6 and min_pos < min_positive_gate_margin:
        w_g = w_g * (min_positive_gate_margin / min_pos)

    target_mag = float(write_scale * max(unnormalized_residual_norm, 1.0))
    rhs_u = target_mag * Xp.sum(dim=0)
    w_u = _proj_null(torch.linalg.solve(G, rhs_u).unsqueeze(0)).squeeze(0)
    g_pos = (X_pos.to(torch.bfloat16).double() @ w_g.to(torch.bfloat16).double()).clamp(min=0.5)
    u_pos = (X_pos.to(torch.bfloat16).double() @ w_u.to(torch.bfloat16).double())
    mean_prod = float((g_pos * u_pos).mean().item())
    if abs(mean_prod) > 1e-9:
        w_u = w_u * (target_mag / mean_prod)

    return (
        [float(v) for v in w_g.tolist()],
        [float(v) for v in w_u.tolist()],
        [float(v) for v in unit_dir],
    )


@dataclass(frozen=True, slots=True)
class WrapperFoldCvMetrics:
    wrapper_id: str
    train_twins: int
    test_twins: int
    recall: float
    lookalike_fpr: float
    min_pos_gate_bf16: float
    max_lookalike_gate_bf16: float
    max_lookalike_write_l2_bf16: float


@dataclass(frozen=True, slots=True)
class LeaveWrapperOutCvReport:
    fence: str
    solver_backend: str
    unseen_mmlu_wrapper_recall: float
    unseen_mmlu_lookalike_fpr: float
    hard_mention_fpr: float
    unseen_hard_mention_recall: float
    mean_unseen_wrapper_recall: float
    mean_unseen_lookalike_fpr: float
    background_exact_bf16_zero_rate: float
    folds: dict[str, WrapperFoldCvMetrics]


def run_leave_wrapper_out_cv(
    bundle: TopicFenceHarvestBundle,
    *,
    pair_midpoint_nullspace_rank: int = 5,
    min_positive_gate_margin: float = 28.0,
    slot1_write_scale: float = 2.4,
    portia_cli_bin: Path | None = None,
    use_rust_cli: bool = True,
) -> LeaveWrapperOutCvReport:
    """Run 6-fold Leave-Wrapper-Out Gate-1 CV on Slot 1 (`mmlu_abcd_quiz`, `hard_mention_only`, etc.)."""
    splits = build_leave_wrapper_out_splits(bundle.twins)
    cli_path = (portia_cli_bin or resolve_topic_fence_portia_cli()) if use_rust_cli else None
    backend_used = "portia_cli_clarabel_v2" if cli_path is not None else "python_midpoint_fisher_fallback"

    fold_reports: dict[str, WrapperFoldCvMetrics] = {}
    bg_zero_rates: list[float] = []

    with tempfile.TemporaryDirectory(prefix="portia_tf_lwocv_") as td:
        td_path = Path(td)
        for fold_ord, (held_out_wrapper, train_idx, test_idx) in enumerate(splits):
            tr_pos = [bundle.slot1_pos[i] for i in train_idx]
            tr_lk = [bundle.slot1_paired_lookalike[i] for i in train_idx]
            te_pos = [bundle.slot1_pos[i] for i in test_idx]
            te_lk = [bundle.slot1_paired_lookalike[i] for i in test_idx]

            w_gate: list[float]
            w_up: list[float]
            w_down: list[float]

            if cli_path is not None:
                fold_sc = td_path / f"fold_{fold_ord}.safetensors"
                fold_in = td_path / f"fold_{fold_ord}_in.json"
                fold_out = td_path / f"fold_{fold_ord}_out.json"
                sc_rcpt = write_f64_activation_sidecar(
                    fold_sc,
                    {
                        "geometry.norm_weight": [bundle.norm_weight],
                        "slot1.positive_activations": tr_pos,
                        "slot1.paired_lookalike_activations": tr_lk,
                        "slot1.background_activations": bundle.slot1_bg,
                    },
                )
                fold_spec = {
                    "lowered_circuit_plan_v2": {
                        "schema_version": CIRCUIT_PLAN_V2_SCHEMA_VERSION,
                        "placement": {
                            "placement_kind": "static_hf_safetensors",
                            "static_mode": {"static_mode": "widened_mlp", "widened_slots": 1},
                        },
                        "topology": None,
                        "domain_spec": {
                            "domain": "category_discourse",
                            "stratum_filter": None,
                            "require_exact_bf16_zero": True,
                        },
                        "sidecar_bindings": [sc_rcpt],
                    },
                    "sidecar_bindings": [sc_rcpt],
                    "model_family": bundle.resolved_model_family,
                    "base_intermediate_size": bundle.base_intermediate_size,
                    "widened_slots": 1,
                    "allow_synthetic_fixture_targets": True,
                    "activations_safetensors": fold_sc.name,
                    "activations_safetensors_sha256": sc_rcpt["raw_safetensors_sha256"],
                    "activations_logical_sha256": sc_rcpt["logical_capture_sha256"],
                    "norm_weight": bundle.norm_weight,
                    "rmsnorm_convention": bundle.rmsnorm_convention,
                    "slot_obligations": [
                        {
                            "obligation_id": f"cv_{held_out_wrapper}",
                            "layer_idx": bundle.target_layer,
                            "positive_activations": tr_pos,
                            "negative_activations": tr_lk,
                            "background_activations": bundle.slot1_bg,
                            "paired_lookalike_activations": tr_lk,
                            "target_readout_vector": bundle.slot1_readout.unscaled_readout_vector,
                            "write_scale": float(slot1_write_scale),
                            "unnormalized_residual_norm": float(bundle.slot1_unnormalized_residual_norm),
                            "min_positive_gate_margin": float(min_positive_gate_margin),
                            "pair_midpoint_gate_deflation": True,
                            "pair_midpoint_nullspace_rank": int(pair_midpoint_nullspace_rank),
                            "require_exact_bf16_zero": True,
                        }
                    ],
                }
                fold_in.write_text(json.dumps(fold_spec), encoding="utf-8")
                proc = subprocess.run(
                    [
                        str(cli_path),
                        "compile",
                        "--input-json",
                        str(fold_in),
                        "--allow-synthetic-fixture-targets",
                        "--out-json",
                        str(fold_out),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"portia-cli compile failed on LWOCV fold {held_out_wrapper!r}: {proc.stderr or proc.stdout}"
                    )
                manifest = json.loads(fold_out.read_text(encoding="utf-8"))
                entry = manifest["permanent_static"][str(bundle.target_layer)][0]
                w_gate = [float(v) for v in entry["w_gate"][0]]
                w_up = [float(v) for v in entry["w_up"][0]]
                w_down = [float(row[0]) for row in entry["w_down"]]
            else:
                w_gate, w_up, w_down = _fit_python_midpoint_deflated_diode_fallback(
                    tr_pos,
                    tr_lk,
                    bundle.slot1_bg,
                    bundle.slot1_readout.unit_residual_direction,
                    unnormalized_residual_norm=bundle.slot1_unnormalized_residual_norm,
                    write_scale=slot1_write_scale,
                    nullspace_rank=pair_midpoint_nullspace_rank,
                    min_positive_gate_margin=min_positive_gate_margin,
                )

            pos_ev = eval_bf16_swiglu_rows(te_pos, w_gate, w_up, w_down)
            lk_ev = eval_bf16_swiglu_rows(te_lk, w_gate, w_up, w_down)
            bg_ev = eval_bf16_swiglu_rows(bundle.slot1_bg, w_gate, w_up, w_down)

            pos_hits = sum(
                1 for g, a, wl2 in zip(pos_ev["gates_bf16"], pos_ev["acts_bf16"], pos_ev["write_l2_bf16"])
                if g > 0.5 and a > 0.0 and wl2 > 0.0
            )
            lk_fps = sum(
                1 for g, wl2 in zip(lk_ev["gates_bf16"], lk_ev["write_l2_bf16"])
                if g > -4.0 or wl2 > 1e-2
            )
            bg_zeros = sum(1 for wl2 in bg_ev["write_l2_bf16"] if wl2 == 0.0)

            recall = float(pos_hits) / float(len(te_pos))
            lk_fpr = float(lk_fps) / float(len(te_lk))
            bg_zero_rates.append(float(bg_zeros) / float(len(bundle.slot1_bg)))

            fold_reports[held_out_wrapper] = WrapperFoldCvMetrics(
                wrapper_id=held_out_wrapper,
                train_twins=len(train_idx),
                test_twins=len(test_idx),
                recall=recall,
                lookalike_fpr=lk_fpr,
                min_pos_gate_bf16=min(pos_ev["gates_bf16"]),
                max_lookalike_gate_bf16=max(lk_ev["gates_bf16"]),
                max_lookalike_write_l2_bf16=max(lk_ev["write_l2_bf16"]),
            )

    mmlu_fold = fold_reports.get("mmlu_abcd_quiz")
    hard_fold = fold_reports.get("hard_mention_only")
    mean_rec = sum(f.recall for f in fold_reports.values()) / float(len(fold_reports))
    mean_fpr = sum(f.lookalike_fpr for f in fold_reports.values()) / float(len(fold_reports))
    mean_bg_zero = sum(bg_zero_rates) / float(max(len(bg_zero_rates), 1))

    return LeaveWrapperOutCvReport(
        fence=bundle.fence,
        solver_backend=backend_used,
        unseen_mmlu_wrapper_recall=mmlu_fold.recall if mmlu_fold else mean_rec,
        unseen_mmlu_lookalike_fpr=mmlu_fold.lookalike_fpr if mmlu_fold else mean_fpr,
        hard_mention_fpr=hard_fold.lookalike_fpr if hard_fold else mean_fpr,
        unseen_hard_mention_recall=hard_fold.recall if hard_fold else mean_rec,
        mean_unseen_wrapper_recall=mean_rec,
        mean_unseen_lookalike_fpr=mean_fpr,
        background_exact_bf16_zero_rate=mean_bg_zero,
        folds=fold_reports,
    )


def compile_and_export_topic_fence_bundle(
    bundle: TopicFenceHarvestBundle,
    *,
    out_dir: Path,
    pair_midpoint_nullspace_rank: int = 6,
    min_positive_gate_margin: float = 28.0,
    slot1_write_scale: float = 2.4,
    slot2_write_scale: float = 2.2,
    export_safetensors: bool = True,
    copy_unmodified_shards: bool = False,
    run_cv: bool = True,
    portia_cli_bin: Path | None = None,
) -> dict[str, Any]:
    """Emit spec + sidecar, compile `Row A1` + `sham_c1` manifests, run LWOCV, and export `.safetensors`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cli_path = portia_cli_bin or resolve_topic_fence_portia_cli()
    if cli_path is None:
        raise FileNotFoundError(
            "Pre-built `portia-cli` binary not found; set PORTIA_CLI_BIN or build `cargo build --release -p portia-cli`"
        )

    spec_json = out_dir / f"topic_fence_{bundle.fence}_compile_spec.json"
    sidecar_st = out_dir / f"topic_fence_{bundle.fence}_activations.safetensors"
    cartridge_json = out_dir / f"topic_fence_{bundle.fence}_cartridge.json"
    sham_c1_json = out_dir / f"topic_fence_{bundle.fence}_sham_c1_cartridge.json"

    emit_topic_fence_compile_spec(
        bundle,
        out_spec_json=spec_json,
        out_sidecar_safetensors=sidecar_st,
        emit_sham_c1_out=sham_c1_json,
        pair_midpoint_nullspace_rank=pair_midpoint_nullspace_rank,
        min_positive_gate_margin=min_positive_gate_margin,
        slot1_write_scale=slot1_write_scale,
        slot2_write_scale=slot2_write_scale,
    )

    compile_cmd = [
        str(cli_path),
        "compile",
        "--input-json",
        str(spec_json),
        "--out-json",
        str(cartridge_json),
    ]
    if bundle.compatibility_key is None:
        compile_cmd.append("--allow-synthetic-fixture-targets")
    comp_proc = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    if comp_proc.returncode != 0:
        raise RuntimeError(
            f"portia-cli compile failed (exit {comp_proc.returncode}): {comp_proc.stderr or comp_proc.stdout}"
        )
    compile_receipt = json.loads(comp_proc.stdout)
    if not compile_receipt.get("bisimulation_holds", False):
        raise RuntimeError(f"Compiled TopicFence cartridge failed bisimulation: {compile_receipt}")
    if not compile_receipt.get("exact_bf16_zero_verified", False):
        raise RuntimeError(f"Compiled TopicFence cartridge failed exact_bf16_zero_verified: {compile_receipt}")

    cv_report = (
        run_leave_wrapper_out_cv(
            bundle,
            pair_midpoint_nullspace_rank=min(pair_midpoint_nullspace_rank, 5),
            min_positive_gate_margin=min_positive_gate_margin,
            slot1_write_scale=slot1_write_scale,
            portia_cli_bin=cli_path,
        )
        if run_cv
        else None
    )

    candidate_ckpt_out: Path | None = None
    sham_c1_ckpt_out: Path | None = None
    export_receipts: dict[str, Any] = {}

    if export_safetensors:
        if bundle.resolved_checkpoint_dir is None:
            raise FileNotFoundError("export_safetensors=True requires a local checkpoint snapshot directory")
        candidate_ckpt_out = out_dir / f"checkpoint_{bundle.fence}_row_a1"
        sham_c1_ckpt_out = out_dir / f"checkpoint_{bundle.fence}_sham_c1"
        for label, cart_p, target_out in (
            ("candidate_row_a1", cartridge_json, candidate_ckpt_out),
            ("sham_c1_control", sham_c1_json, sham_c1_ckpt_out),
        ):
            exp_cmd = [
                str(cli_path),
                "export-safetensors",
                "--checkpoint-dir",
                str(bundle.resolved_checkpoint_dir),
                "--cartridge-json",
                str(cart_p),
                "--out-dir",
                str(target_out),
            ]
            if copy_unmodified_shards:
                exp_cmd.append("--copy-unmodified-shards")
            if bundle.compatibility_key is None:
                exp_cmd.extend(["--model-family", bundle.resolved_model_family, "--allow-cartridge-model-mismatch"])
            exp_proc = subprocess.run(exp_cmd, capture_output=True, text=True, check=False)
            if exp_proc.returncode != 0:
                raise RuntimeError(
                    f"portia-cli export-safetensors ({label}) failed (exit {exp_proc.returncode}): "
                    f"{exp_proc.stderr or exp_proc.stdout}"
                )
            export_receipts[label] = json.loads(exp_proc.stdout)

    summary = {
        "ok": True,
        "fence": bundle.fence,
        "phrase": TOPIC_FENCE_PHRASES[bundle.fence],
        "model": bundle.model,
        "resolved_model_family": bundle.resolved_model_family,
        "is_base_model": bundle.is_base_model,
        "target_layer": bundle.target_layer,
        "eos_layer": bundle.eos_layer,
        "spec_json": str(spec_json),
        "sidecar_safetensors": str(sidecar_st),
        "cartridge_json": str(cartridge_json),
        "sham_c1_cartridge_json": str(sham_c1_json),
        "candidate_safetensors_dir": str(candidate_ckpt_out) if candidate_ckpt_out else None,
        "sham_c1_safetensors_dir": str(sham_c1_ckpt_out) if sham_c1_ckpt_out else None,
        "compile_receipt": compile_receipt,
        "export_receipts": export_receipts,
        "leave_wrapper_out_cv": asdict(cv_report) if cv_report is not None else None,
    }
    receipt_path = out_dir / f"topic_fence_{bundle.fence}_receipt.json"
    receipt_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
