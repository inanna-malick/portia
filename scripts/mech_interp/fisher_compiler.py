"""
`scripts.mech_interp.fisher_compiler` — Pure Tensor/PyTorch CUDA Solver Backend (`0%` DSL in Python)
consuming Rust `portia_compiler::ir::LoweredSqlCircuitPlan` + Multi-Layer `.safetensors` Bundles.

Architecture (`Path B` Frontend/Backend Split):
  - **Rust (`crates/portia-compiler/src/ir/scale_recipe.rs`):** Owns `100%` of the declarative
    `ir::Circuit` DSL (`SharedEpistemicCore + ModelScaleTier` across `Sub1B`, `Mid2B`, `Mid4B`,
    `Large9BPlus`), causal stage verification (`circuit.capture_plan()`), and emits
    `LoweredSqlCircuitPlan` JSON (`--oracle-capture-out` or `portia-cli compile --emit-circuit-plan`).
  - **Python (`fisher_compiler.py`):** Dumb PyTorch/CUDA tensor solver (`SVD`, `QR`, `G_pair`
    midpoint Gram whitening, GPU IRLS reverse-bias `w_gate` + Centroid-Ray `w_up`, Mode-Wide
    Partition-of-Unity, and Layer-`(L-1)` contextual-secant anti-echo nullspace projection)
    lowering Rust's `LoweredSqlCircuitPlan` into `WireCartridgeManifestJson` + `.png` guard X-rays.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_hooks import _get_layers, _get_norm_multiplier


MODE_FIRST_BPE_NAME: Dict[str, str] = {
    "Probe": "Probe",
    "Read": "Read",
    "Ask": "Ask",
    "Write": "Write",
    "Result": "Result",
    "Abstain": "Abstain",
}

EPISODE_START_RULES = frozenset({
    "R0_chitchat_ask",
    "R1_probe_catalog_initial",
    "R7c_abstain_readonly_session",
})


def _resolve_final_norm_scale(geom: Dict[str, Any], d: int) -> torch.Tensor:
    """
    `Qwen3_5RMSNorm` stores zero-centered `weight = gamma - 1.0` (`apply_qwen35_rmsnorm_1p_weight`
    multiplies by `1.0 + norm_weight`).
    """
    nw = geom.get("norm_weight")
    if nw and len(nw) == d:
        return (1.0 + torch.tensor(nw, dtype=torch.float32)).clamp_min(1e-4)
    return torch.ones(d, dtype=torch.float32)


def _find_portia_cli_binary() -> Optional[Path]:
    env_bin = os.environ.get("PORTIA_CLI_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    repo_root = Path(__file__).resolve().parents[2]
    for rel in ("target/release/portia-cli", "target/debug/portia-cli"):
        cand = repo_root / rel
        if cand.is_file():
            return cand
    return None


def resolve_lowered_circuit_plan(
    capture_json_path: Path,
    meta: Dict[str, Any],
    circuit_plan_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """
    Load the authoritative Rust `LoweredSqlCircuitPlan` (`portia-sql-circuit-plan-v1`) from:
      1. explicit `circuit_plan_path` JSON,
      2. `meta["lowered_circuit_plan"]` embedded at harvest time by Rust, or
      3. `portia-cli compile --emit-circuit-plan` invoked on `capture_json_path`.
    Zero fallback DSL definitions live in Python.
    """
    if circuit_plan_path is not None:
        return json.loads(Path(circuit_plan_path).read_text(encoding="utf-8"))
    embedded = meta.get("lowered_circuit_plan")
    if isinstance(embedded, dict) and embedded.get("schema_version") == "portia-sql-circuit-plan-v1":
        return embedded

    cli_bin = _find_portia_cli_binary()
    if cli_bin is not None:
        with tempfile.NamedTemporaryFile(suffix=".plan.json", delete=False) as tf:
            tmp_out = Path(tf.name)
        try:
            subprocess.run(
                [
                    str(cli_bin),
                    "compile",
                    "--emit-circuit-plan",
                    "--input-json",
                    str(capture_json_path),
                    "--out-json",
                    str(tmp_out),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            return json.loads(tmp_out.read_text(encoding="utf-8"))
        finally:
            tmp_out.unlink(missing_ok=True)

    raise RuntimeError(
        f"Capture bundle {capture_json_path} does not embed `lowered_circuit_plan` and `portia-cli` "
        "binary was not found; run `portia-cli compile --emit-circuit-plan --input-json <in> --out-json <plan>` "
        "in Rust and pass `circuit_plan_path=<plan>`."
    )


def load_capture_bundle(capture_json_path: str | Path) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    cpath = Path(capture_json_path)
    meta = json.loads(cpath.read_text(encoding="utf-8"))
    st_rel = meta.get("activations_safetensors")
    st_path = (cpath.parent / st_rel) if st_rel else Path(str(cpath) + ".activations.safetensors")
    if not st_path.is_file():
        st_path = Path(str(cpath) + ".activations.safetensors")
    tensors: Dict[str, torch.Tensor] = {}
    if st_path.is_file():
        with safe_open(str(st_path), framework="numpy") as f:
            for k in f.keys():
                tensors[k] = torch.from_numpy(np.array(f.get_tensor(k), dtype=np.float32))
    else:
        for l_str, rows in (meta.get("activations") or {}).items():
            tensors[f"activations.{l_str}"] = torch.tensor(rows, dtype=torch.float32)
        for l_str, rows in (meta.get("residuals") or {}).items():
            tensors[f"residuals.{l_str}"] = torch.tensor(rows, dtype=torch.float32)
    return meta, tensors


def segment_capture_trajectories(meta: Dict[str, Any], n_rows: int) -> List[int]:
    if "row_trajectory_ids" in meta and meta["row_trajectory_ids"]:
        if len(meta["row_trajectory_ids"]) != n_rows:
            raise ValueError("Capture rows do not align with their world IDs")
        return [int(x) for x in meta["row_trajectory_ids"]]
    starts: List[int] = []
    for ob in meta.get("obligations", []):
        if ob.get("obligation_id") in EPISODE_START_RULES:
            starts.extend(int(i) for i in ob.get("positive_prompt_indices", []))
    starts = sorted(set(starts))
    if not starts:
        return [0] * n_rows
    traj_ids = [0] * n_rows
    cur_t = 0
    s_ptr = 0
    for r in range(n_rows):
        while s_ptr + 1 < len(starts) and r >= starts[s_ptr + 1]:
            s_ptr += 1
            cur_t = s_ptr
        traj_ids[r] = cur_t
    return traj_ids


def _fit_residual_median(rows, traj_ids, fit_trajs):
    """Choose calibration rows before subsampling so guard worlds cannot set write norms."""
    if rows is None or not rows.numel():
        return None
    if rows.shape[0] != len(traj_ids):
        raise ValueError("Residual rows do not align with capture trajectory IDs")
    indices = range(len(traj_ids)) if fit_trajs is None else [
        i for i, trajectory in enumerate(traj_ids) if trajectory in fit_trajs
    ]
    if not indices:
        return None
    sampled = indices[::max(1, len(indices) // 4096)]
    return float(rows[list(sampled)].float().norm(dim=-1).median().item())


def segment_capture_episodes(
    meta: Dict[str, Any],
    n_rows: int,
    world_ids: Optional[Sequence[int]] = None,
) -> List[int]:
    """
    Segment flat capture rows into individual multi-turn episodes (~920 episodes across 24 worlds)
    so `G_pair` stage-midpoint Gram whitening removes per-episode language, persona, blind-schema,
    and table scenery while `fit_trajs` / `guard_trajs` still split strictly by `world_id`.
    """
    w_ids = list(world_ids) if world_ids is not None else segment_capture_trajectories(meta, n_rows)
    ep_start_rules = {"R0_chitchat_ask", "R1_probe_catalog_initial"}
    starts_set: set[int] = {0}
    for r in range(1, n_rows):
        if w_ids[r] != w_ids[r - 1]:
            starts_set.add(r)

    ob_by_id = {ob.get("obligation_id"): ob for ob in meta.get("obligations", [])}
    for rid in ep_start_rules:
        ob = ob_by_id.get(rid)
        if ob:
            # The harvester appends the router decision first, then its prefill background.
            starts_set.update(int(idx) for idx in ob.get("positive_prompt_indices", []))

    starts = sorted(s for s in starts_set if 0 <= s < n_rows)
    ep_ids = [0] * n_rows
    cur_e = 0
    s_ptr = 0
    for r in range(n_rows):
        while s_ptr + 1 < len(starts) and r >= starts[s_ptr + 1]:
            s_ptr += 1
            cur_e = s_ptr
        ep_ids[r] = cur_e
    return ep_ids


def split_into_spherical_subcones(
    X: torch.Tensor,
    min_internal_cos: float = 0.925,
    max_subcones: int = 3,
    min_cluster_size: int = 3,
) -> List[torch.Tensor]:
    if X.shape[0] < 2 * min_cluster_size:
        return [X]
    Xn = F.normalize(X, dim=-1)
    S = Xn @ Xn.T
    if float(S.min().item()) >= min_internal_cos:
        return [X]

    for k in range(2, max_subcones + 1):
        flat_min = int(S.argmin().item())
        i0, i1 = flat_min // X.shape[0], flat_min % X.shape[0]
        centers = [Xn[i0], Xn[i1]]
        while len(centers) < k:
            C_stack = torch.stack(centers, dim=0)
            max_sim_to_c = (Xn @ C_stack.T).max(dim=1).values
            centers.append(Xn[int(max_sim_to_c.argmin().item())])
        C = torch.stack(centers, dim=0)
        labels = torch.zeros(X.shape[0], dtype=torch.long)
        for _ in range(8):
            labels = (Xn @ C.T).argmax(dim=1)
            C = torch.stack([
                F.normalize(Xn[labels == ci].mean(dim=0), dim=0) if (labels == ci).any() else C[ci]
                for ci in range(k)
            ], dim=0)

        clusters = [X[labels == ci] for ci in range(k) if int((labels == ci).sum().item()) >= min_cluster_size]
        if not clusters:
            return [X]
        if sum(c.shape[0] for c in clusters) < X.shape[0]:
            surv_c = torch.stack([F.normalize(c.mean(dim=0), dim=0) for c in clusters], dim=0)
            re_lbl = (Xn @ surv_c.T).argmax(dim=1)
            clusters = [X[re_lbl == ci] for ci in range(surv_c.shape[0]) if (re_lbl == ci).any()]

        worst_cos = min(
            float((F.normalize(c, dim=-1) @ F.normalize(c, dim=-1).T).min().item())
            for c in clusters
        )
        if worst_cos >= min_internal_cos or k == max_subcones:
            return clusters
    return [X]


def _orient_fit_indices(meta, traj_ids, fit_trajs):
    return {
        ob["obligation_id"]: [
            i for i in ob["positive_prompt_indices"]
            if fit_trajs is None or traj_ids[i] in fit_trajs
        ]
        for ob in meta["obligations"] if ob["bank_name"] == "OrientTrunk"
    }


def _residual_scales(width_scale, r_med, r_aux_med):
    target = width_scale
    if r_med is not None and r_med > 1.0:
        target = max(0.40 * width_scale, min(6.0 * width_scale, r_med / 21.55))
    aux = target * 1.15
    if r_aux_med is not None and r_aux_med > 1.0:
        aux = min(target * 1.35, r_aux_med / 9.20)
    return target, aux


def build_orient_stage_tables(
    meta: Dict[str, Any],
    X_all: torch.Tensor,
    traj_ids: Sequence[int],
    allowed_trajs: Optional[set[int]] = None,
    episode_ids: Optional[Sequence[int]] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[int, Dict[str, torch.Tensor]], torch.Tensor]:
    ep_ids = episode_ids if episode_ids is not None else traj_ids
    by_rule_rows: Dict[str, List[torch.Tensor]] = {}
    by_traj_stages: Dict[int, Dict[str, List[torch.Tensor]]] = {}
    bg_indices: set[int] = set()

    for ob in meta.get("obligations", []):
        if ob.get("bank_name") != "OrientTrunk":
            continue
        rid = ob["obligation_id"]
        by_rule_rows.setdefault(rid, [])
        for idx in ob.get("positive_prompt_indices", []):
            t_id = traj_ids[idx]
            if allowed_trajs is not None and t_id not in allowed_trajs:
                continue
            e_id = ep_ids[idx]
            row = X_all[idx]
            by_rule_rows[rid].append(row)
            by_traj_stages.setdefault(e_id, {}).setdefault(rid, []).append(row)
        for b_idx in ob.get("background_prompt_indices", []):
            t_id = traj_ids[b_idx]
            if allowed_trajs is None or t_id in allowed_trajs:
                bg_indices.add(int(b_idx))

    traj_means: Dict[int, Dict[str, torch.Tensor]] = {
        t_id: {rid: torch.stack(rows, dim=0).mean(dim=0) for rid, rows in rmap.items()}
        for t_id, rmap in by_traj_stages.items()
    }
    d = int(X_all.shape[1])
    raw_by_rule = {
        rid: (torch.stack(rows, dim=0) if rows else torch.zeros((0, d)))
        for rid, rows in by_rule_rows.items()
    }
    sorted_bg = sorted(bg_indices)
    X_bg = X_all[sorted_bg] if sorted_bg else torch.zeros((0, d))
    return raw_by_rule, traj_means, X_bg


def compute_trajectory_pair_midpoint_gram(
    traj_means: Dict[int, Dict[str, torch.Tensor]],
    d: int,
    protected_contrast_pairs: Sequence[Sequence[str]],
) -> Tuple[torch.Tensor, int]:
    rule_global_means: Dict[str, torch.Tensor] = {}
    all_rules = sorted({rid for stages in traj_means.values() for rid in stages})
    for r in all_rules:
        r_rows = [stages[r].double() for stages in traj_means.values() if r in stages]
        if r_rows:
            rule_global_means[r] = torch.stack(r_rows, dim=0).mean(dim=0)

    contrast_vecs: List[torch.Tensor] = []
    for pair in protected_contrast_pairs:
        if len(pair) == 2 and pair[0] in rule_global_means and pair[1] in rule_global_means:
            diff = rule_global_means[pair[0]] - rule_global_means[pair[1]]
            if float(diff.norm().item()) > 1e-6:
                contrast_vecs.append(diff / diff.norm())

    Q_intent = torch.linalg.qr(torch.stack(contrast_vecs, dim=1))[0] if contrast_vecs else None

    G_pair = torch.zeros((d, d), dtype=torch.float64)
    n_pairs_used = 0
    for i in range(len(all_rules)):
        ra = all_rules[i]
        for j in range(i + 1, len(all_rules)):
            rb = all_rules[j]
            shared = [
                0.5 * (stages[ra] + stages[rb]).double()
                for stages in traj_means.values()
                if ra in stages and rb in stages
            ]
            if len(shared) >= 2:
                M = torch.stack(shared, dim=0)
                Mc = M - M.mean(dim=0, keepdim=True)
                if Q_intent is not None:
                    Mc = Mc - (Mc @ Q_intent) @ Q_intent.T
                G_pair += (Mc.T @ Mc) / float(len(shared))
                n_pairs_used += 1

    return G_pair, n_pairs_used


def solve_fisher_reverse_bias_slot_pair(
    X_pos_bal: torch.Tensor,
    X_neg_list: Sequence[torch.Tensor],
    X_bg: torch.Tensor,
    within_centered_blocks: Sequence[torch.Tensor],
    G_pair: Optional[torch.Tensor] = None,
    *,
    pos_weight: float = 95.0,
    neg_weight: float = 85.0,
    bg_weight: float = 18.0,
    within_weight: float = 60.0,
    pair_weight: float = 180.0,
    lam: float = 55.0,
    g_pos: float = 4.2,
    g_neg: float = -8.0,
    u_pos: float = 1.0,
    irls_steps: int = 5,
    irls_neg_thresh: float = -2.6,
    irls_neg_mult: float = 2.05,
    irls_bg_thresh: float = -4.5,
    min_pos_row_cap: Optional[float] = None,
    min_neg_row_cap: Optional[float] = None,
    centroid_ray_up: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    d = int(X_pos_bal.shape[1])
    s_dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    Xp = X_pos_bal.to(device=s_dev, dtype=torch.float64)
    np_cnt = max(1, Xp.shape[0])

    G_reg = lam * torch.eye(d, device=s_dev, dtype=torch.float64)
    for Xc_raw in within_centered_blocks:
        if Xc_raw is not None and Xc_raw.shape[0] > 1:
            Xc = Xc_raw.to(device=s_dev, dtype=torch.float64)
            Xc = Xc - Xc.mean(dim=0, keepdim=True)
            G_reg = G_reg + (within_weight / float(Xc.shape[0])) * (Xc.T @ Xc)

    if G_pair is not None and pair_weight > 0.0:
        G_reg = G_reg + pair_weight * G_pair.to(device=s_dev, dtype=torch.float64)

    nonempty_negs = [
        Xn.to(device=s_dev, dtype=torch.float64)
        for Xn in X_neg_list
        if Xn is not None and Xn.shape[0] > 0
    ]
    Xb = X_bg.to(device=s_dev, dtype=torch.float64) if (X_bg is not None and X_bg.shape[0] > 0) else None

    w_pos_rows = torch.full((np_cnt,), pos_weight / float(np_cnt), device=s_dev, dtype=torch.float64)
    w_neg_rows = [
        torch.full((Xn.shape[0],), (neg_weight / float(len(nonempty_negs))) / float(Xn.shape[0]), device=s_dev, dtype=torch.float64)
        for Xn in nonempty_negs
    ]
    w_bg_rows = (
        torch.full((Xb.shape[0],), bg_weight / float(Xb.shape[0]), device=s_dev, dtype=torch.float64)
        if Xb is not None else None
    )
    eff_min_p = float(min_pos_row_cap) if min_pos_row_cap is not None else (pos_weight / 14.0)
    eff_min_n = (
        float(min_neg_row_cap)
        if min_neg_row_cap is not None
        else ((neg_weight / float(max(1, len(nonempty_negs)))) / 14.0)
    )
    w_pos_cap = torch.clamp(w_pos_rows * 28.0, min=eff_min_p)
    w_neg_caps = [torch.clamp(wn * 18.0, min=eff_min_n) for wn in w_neg_rows]
    w_bg_cap = torch.clamp(w_bg_rows * 48.0, min=bg_weight / 20.0) if w_bg_rows is not None else None

    wg_d = torch.zeros(d, device=s_dev, dtype=torch.float64)
    wu_d = torch.zeros(d, device=s_dev, dtype=torch.float64)
    pos_irl_floor = max(3.5, g_pos - 0.45)

    for step_idx in range(max(1, irls_steps + 1)):
        G = G_reg + (Xp.T * w_pos_rows.unsqueeze(0)) @ Xp
        rhs_g = Xp.T @ (w_pos_rows * g_pos)
        rhs_u = Xp.T @ (w_pos_rows * u_pos)

        for Xn, wn in zip(nonempty_negs, w_neg_rows):
            G = G + (Xn.T * wn.unsqueeze(0)) @ Xn
            rhs_g = rhs_g + (Xn.T @ (wn * g_neg))

        if Xb is not None and w_bg_rows is not None:
            G = G + (Xb.T * w_bg_rows.unsqueeze(0)) @ Xb
            rhs_g = rhs_g + (Xb.T @ (w_bg_rows * g_neg))

        wg_d = torch.linalg.solve(G, rhs_g)
        if not centroid_ray_up and step_idx == 0:
            wu_d = torch.linalg.solve(G, rhs_u)

        if step_idx < irls_steps:
            gp_cur = Xp @ wg_d
            bad_p = gp_cur < pos_irl_floor
            if bad_p.any():
                w_pos_rows = torch.where(bad_p, torch.minimum(w_pos_rows * 3.5, w_pos_cap), w_pos_rows)
            for bi, Xn in enumerate(nonempty_negs):
                gn_cur = Xn @ wg_d
                bad_n = gn_cur > irls_neg_thresh
                if bad_n.any():
                    w_neg_rows[bi] = torch.where(
                        bad_n,
                        torch.minimum(w_neg_rows[bi] * irls_neg_mult, w_neg_caps[bi]),
                        w_neg_rows[bi],
                    )
            if Xb is not None and w_bg_rows is not None and w_bg_cap is not None:
                gb_cur = Xb @ wg_d
                bad_b = gb_cur > irls_bg_thresh
                if bad_b.any():
                    w_bg_rows = torch.where(bad_b, torch.minimum(w_bg_rows * 3.2, w_bg_cap), w_bg_rows)

    wg = wg_d.detach().cpu().float()
    with torch.no_grad():
        if centroid_ray_up:
            if X_pos_bal.shape[0] > 0:
                c_pos = F.normalize(X_pos_bal.float().mean(dim=0), dim=0)
                up_vals = X_pos_bal.float() @ c_pos
                up_mean = float(up_vals.mean().item())
                wu = c_pos * (u_pos / max(0.10, abs(up_mean))) * (1.0 if up_mean >= 0.0 else -1.0)
            else:
                wu = torch.zeros(d, dtype=torch.float32)
        else:
            wu = wu_d.detach().cpu().float()
            up_vals = X_pos_bal @ wu
            up_mean = float(up_vals.mean().item()) if up_vals.numel() > 0 else 1.0
            if abs(up_mean) > 0.05:
                wu = wu * (u_pos / up_mean)

    return wg, wu


def _resolve_gamma_dst(
    meta: Dict[str, Any],
    dst_layer: int,
    d: int,
    model: Optional[nn.Module] = None,
) -> torch.Tensor:
    if model is not None:
        layers = _get_layers(model)
        dev = next(model.parameters()).device
        return _get_norm_multiplier(layers[dst_layer].post_attention_layernorm, d, dev).float().cpu()
    geom = meta.get("compiler_weight_geometry") or {}
    target_ln_w = geom.get("target_post_attention_layernorm_weight")
    target_layer = (meta.get("lowered_circuit_plan") or {}).get("target_layer")
    if target_layer is None and meta.get("obligations"):
        target_layer = meta["obligations"][0].get("layer")
    if (
        target_ln_w
        and len(target_ln_w) == d
        and (target_layer is None or int(target_layer) == int(dst_layer))
    ):
        return (1.0 + torch.tensor(target_ln_w, dtype=torch.float32)).clamp_min(1e-4)
    qk_map = geom.get("qk_layer_vectors") or {}
    for lk in (str(dst_layer), str(dst_layer + 1), str(dst_layer - 1)):
        ln_g = (qk_map.get(lk) or {}).get("ln_gamma")
        if ln_g and len(ln_g) == d:
            return (1.0 + torch.tensor(ln_g, dtype=torch.float32)).clamp_min(1e-4)
    return _resolve_final_norm_scale(geom, d)


def _extract_top_vocab_basis(
    meta: Dict[str, Any],
    tensors: Dict[str, torch.Tensor],
    d: int,
    top_k: int = 96,
) -> torch.Tensor:
    if "geometry.vocab_top_k_eigvecs" in tensors:
        V = tensors["geometry.vocab_top_k_eigvecs"].float()
        return V[: min(top_k, V.shape[0])]
    geom = meta.get("compiler_weight_geometry") or {}
    inline_v = geom.get("vocab_top_k_eigvecs")
    if inline_v:
        V = torch.tensor(inline_v, dtype=torch.float32)
        return V[: min(top_k, V.shape[0])]
    named = geom.get("named_token_unembeddings") or {}
    norm_w = _resolve_final_norm_scale(geom, d)
    if named:
        mat = torch.stack([torch.tensor(v, dtype=torch.float32) * norm_w for v in named.values()], dim=0)
        _, _, Vh = torch.linalg.svd(mat, full_matrices=False)
        return Vh[: min(top_k, Vh.shape[0])]
    return torch.zeros((0, d), dtype=torch.float32)


@torch.no_grad()
def compile_l15_to_l22_ribbon_from_captures(
    meta: Dict[str, Any],
    tensors: Dict[str, torch.Tensor],
    traj_ids: Sequence[int],
    ribbon_plan: Dict[str, Any],
    protected_contrast_pairs: Sequence[Sequence[str]],
    width_scale: float,
    *,
    src_layer: int,
    dst_layer: int,
    slot_lo: int,
    fit_trajs: Optional[set[int]] = None,
    gamma_dst: Optional[torch.Tensor] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    act_key = f"activations.{src_layer}"
    wires_spec = ribbon_plan.get("wires") or []
    if act_key not in tensors or not wires_spec:
        return [], {}

    X_15 = tensors[act_key]
    R_15 = tensors.get(f"residuals.{src_layer}")
    d = int(X_15.shape[1])
    top_k = int(ribbon_plan.get("top_vocab_nullspace_k", 96))
    V_top = _extract_top_vocab_basis(meta, tensors, d, top_k=top_k)
    g_dst = gamma_dst if gamma_dst is not None else _resolve_gamma_dst(meta, dst_layer, d)

    seeds = []
    for k_i in range(len(wires_spec)):
        s = g_dst.clone()
        s[:: (k_i + 2)] *= -1.0
        if V_top.shape[0] > 0:
            s = s - V_top.T @ (V_top @ s)
        seeds.append(s)
    B_dark, _ = torch.linalg.qr(torch.stack(seeds, dim=1))

    ep_ids_15 = segment_capture_episodes(meta, X_15.shape[0], world_ids=traj_ids)
    raw_15, traj_means_15, X_bg15 = build_orient_stage_tables(
        meta, X_15, traj_ids, fit_trajs, episode_ids=ep_ids_15
    )
    G_pair_15, n_pairs_15 = compute_trajectory_pair_midpoint_gram(traj_means_15, d, protected_contrast_pairs)

    all_orient_rules = sorted(raw_15.keys())
    l15_entries: List[Dict[str, Any]] = []
    carrier_by_rule: Dict[str, torch.Tensor] = {}
    metrics: Dict[str, Any] = {"n_stage_pairs_l15": n_pairs_15, "carrier_by_rule": carrier_by_rule}
    target_act_15 = float(F.silu(torch.tensor(4.3, dtype=torch.float64)).item())
    carrier_amp = (float(ribbon_plan.get("base_carrier_amp", 9.2)) * 3.93 / target_act_15) * width_scale

    fit_indices = _orient_fit_indices(meta, traj_ids, fit_trajs)
    orient = {ob["obligation_id"]: ob for ob in meta["obligations"] if ob["bank_name"] == "OrientTrunk"}

    for w_idx, w_spec in enumerate(wires_spec):
        pos_k = w_spec["rule_id"]
        t_rows = [stages[pos_k] for stages in traj_means_15.values() if pos_k in stages]
        Xp_raw = raw_15.get(pos_k, torch.zeros((0, d)))
        if Xp_raw.shape[0] == 0:
            continue

        if (
            pos_k == "R7c_abstain_readonly_session"
            and "R8a_write_target_row" in raw_15
            and raw_15["R8a_write_target_row"].shape[0] > 0
        ):
            r8_cent = F.normalize(raw_15["R8a_write_target_row"].mean(dim=0, keepdim=True), dim=-1)
            r1_cent = (
                F.normalize(raw_15["R1_probe_catalog_initial"].mean(dim=0, keepdim=True), dim=-1)
                if "R1_probe_catalog_initial" in raw_15 and raw_15["R1_probe_catalog_initial"].shape[0] > 0
                else None
            )
            Xn_r7 = F.normalize(Xp_raw, dim=-1)
            if r1_cent is not None:
                post_sel_mask = (Xn_r7 @ r8_cent.T).squeeze(-1) > (Xn_r7 @ r1_cent.T).squeeze(-1)
                xp_r7 = Xp_raw[post_sel_mask] if int(post_sel_mask.sum().item()) >= 2 else (torch.stack(t_rows, dim=0) if t_rows else Xp_raw)
            else:
                xp_r7 = torch.stack(t_rows, dim=0) if t_rows else Xp_raw
            subs_15 = [xp_r7]
            Xp_eval_15 = xp_r7
        else:
            if pos_k == "R2c_probe_second_table_cold_join":
                max_subs_15, min_cos_15 = 1, 0.88
            elif pos_k in ("R8a_write_target_row", "R4_result_readonly_answer"):
                max_subs_15, min_cos_15 = 4, 0.91
            else:
                max_subs_15, min_cos_15 = 3, 0.88
            subs_15 = split_into_spherical_subcones(
                Xp_raw, min_internal_cos=min_cos_15, max_subcones=max_subs_15
            )
            Xp_eval_15 = Xp_raw

        neg_list = []
        negatives = set(orient[pos_k]["negative_prompt_indices"])
        twin_rules = set(w_spec.get("counterfactual_twin_repel", []))
        for nk in all_orient_rules:
            if nk not in twin_rules and orient[nk]["expected_mode"] == orient[pos_k]["expected_mode"]:
                continue
            rows = [i for i in fit_indices[nk] if i in negatives]
            if rows:
                neg_list.append(X_15[rows])
        within_list = [raw_15[nk] for nk in all_orient_rules if raw_15[nk].shape[0] > 1]

        sub_pairs_15: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for Xp_sub_15 in subs_15:
            wg, wu = solve_fisher_reverse_bias_slot_pair(
                Xp_sub_15,
                neg_list,
                X_bg15,
                within_list,
                G_pair=G_pair_15,
                pos_weight=165.0,
                neg_weight=155.0,
                bg_weight=165.0,
                within_weight=42.0,
                pair_weight=95.0,
                lam=38.0,
                g_pos=4.3,
                g_neg=-9.0,
                u_pos=1.0,
                irls_steps=7,
                irls_neg_thresh=-4.4,
                irls_neg_mult=3.2,
                irls_bg_thresh=-6.8,
                min_pos_row_cap=48.0,
                min_neg_row_cap=8.0,
            )
            sub_pairs_15.append((wg, wu))

        alphas_15 = [1.0] * len(sub_pairs_15)
        if len(sub_pairs_15) > 1 and Xp_eval_15.shape[0] > 0:
            with torch.no_grad():
                act_cols_15 = [
                    (F.silu(Xp_eval_15 @ wg_c) * (Xp_eval_15 @ wu_c)).double()
                    for wg_c, wu_c in sub_pairs_15
                ]
                A15 = torch.stack(act_cols_15, dim=1)
                y15 = torch.full((Xp_eval_15.shape[0],), target_act_15, dtype=torch.float64)
                ata15 = A15.T @ A15 + 0.12 * float(Xp_eval_15.shape[0]) * (target_act_15 ** 2) * torch.eye(len(sub_pairs_15), dtype=torch.float64)
                sol15 = torch.linalg.solve(ata15, A15.T @ y15)
                alphas_15 = [float(v.clamp(0.20, 1.25).item()) for v in sol15]

        wd_net = carrier_amp * B_dark[:, w_idx]
        carrier_by_rule[pos_k] = wd_net.detach().clone()
        wire_entries_15: List[Dict[str, Any]] = []
        for (wg_c, wu_c), al_c in zip(sub_pairs_15, alphas_15):
            cur_lo = slot_lo + 2 * len(l15_entries)
            wu_s = wu_c * al_c
            ent = {
                "slot_lo": int(cur_lo),
                "slot_hi": int(cur_lo + 2),
                "w_gate": torch.stack([wg_c, wg_c], dim=0).tolist(),
                "w_up": torch.stack([wu_s, wu_s], dim=0).tolist(),
                "w_down": torch.stack([0.5 * wd_net, 0.5 * wd_net], dim=1).tolist(),
            }
            l15_entries.append(ent)
            wire_entries_15.append(ent)

        gp_union = torch.stack([Xp_eval_15 @ wg_c for wg_c, _ in sub_pairs_15], dim=1).max(dim=1).values
        if neg_list:
            Xn_cat = torch.cat(neg_list, dim=0)
            gn_union = torch.stack([Xn_cat @ wg_c for wg_c, _ in sub_pairs_15], dim=1).max(dim=1).values
        else:
            gn_union = torch.zeros(1)
        bg_leak = 0.0
        if X_bg15.shape[0] > 0:
            bg_tot = sum(
                (F.silu(X_bg15 @ wg_c) * (X_bg15 @ (wu_c * al_c)))
                for (wg_c, wu_c), al_c in zip(sub_pairs_15, alphas_15)
            )
            bg_leak = float(bg_tot.abs().max().item())
        metrics[pos_k] = {
            "n_subcones": len(wire_entries_15),
            "pos_min": round(float(gp_union.min().item()), 2),
            "neg_max": round(float(gn_union.max().item()), 2),
            "bg_max_act": round(bg_leak, 5),
        }

    metrics["b_dark_matrix"] = B_dark.detach().clone()
    return l15_entries, metrics


@torch.no_grad()
def compile_submerged_gqa_habit_eyelid_from_captures(
    meta: Dict[str, Any],
    tensors: Dict[str, torch.Tensor],
    traj_ids: Sequence[int],
    unblend_plan: Dict[str, Any],
    protected_contrast_pairs: Sequence[Sequence[str]],
    eff_aux_scale: float,
    *,
    model: Optional[nn.Module],
    src_layer: int,
    dst_layer: int,
    slot_lo: int,
    max_slot_hi: int,
    b_dark: Optional[torch.Tensor] = None,
    fit_trajs: Optional[set[int]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Compile a submerged 2-slot `SwiGLU` diode at `src_layer` (`L15` / `L23`) whose `w_down` lies
    strictly inside `ker(W_U_top_96) ∩ ker(B_dark)` and points along the steepest-descent sigmoid
    Jacobian `-∑_i σ(g_i)(1 - σ(g_i)) ||W_O[:, i]||_2 (γ_in ⊙ W_Q_gate[h*, i])` of the penultimate
    `Full-GQA` habit-echo head(s) (`L19` on `0.8B/2B`, `L27` on `4B`, `L31` on `9B`).
    """
    act_key = f"activations.{src_layer}"
    if (
        model is None
        or not unblend_plan.get("enabled", False)
        or act_key not in tensors
        or slot_lo + 2 > max_slot_hi
    ):
        return [], {}

    layers = _get_layers(model)
    gqa_cands = [li for li in range(src_layer + 1, dst_layer) if hasattr(layers[li], "self_attn")]
    if not gqa_cands:
        return [], {}
    gqa_layer = gqa_cands[-1]
    attn = layers[gqa_layer].self_attn
    if not all(hasattr(attn, attr) for attr in ("q_proj", "v_proj", "o_proj")):
        return [], {}

    X_src = tensors[act_key]
    d = int(X_src.shape[1])
    dev = next(model.parameters()).device
    gamma_in = _get_norm_multiplier(layers[gqa_layer].input_layernorm, d, dev).float().cpu()

    wq = attn.q_proj.weight.detach().float().cpu()
    wv = attn.v_proj.weight.detach().float().cpu()
    wo = attn.o_proj.weight.detach().float().cpu()
    o_cols = int(wo.shape[1])
    if int(wq.shape[0]) != 2 * o_cols:
        return [], {}

    q_norm_mod = getattr(attn, "q_norm", None)
    hd = (
        int(q_norm_mod.weight.shape[0])
        if q_norm_mod is not None and hasattr(q_norm_mod, "weight")
        else int(getattr(attn, "head_dim", 256))
    )
    if hd <= 0 or o_cols % hd != 0 or int(wv.shape[0]) % hd != 0:
        return [], {}
    num_q_heads = o_cols // hd
    num_kv_heads = int(wv.shape[0]) // hd
    grp = max(1, num_q_heads // max(1, num_kv_heads))

    ep_ids = segment_capture_episodes(meta, X_src.shape[0], world_ids=traj_ids)
    raw_src, traj_means_src, X_bg_src = build_orient_stage_tables(
        meta, X_src, traj_ids, fit_trajs, episode_ids=ep_ids
    )
    dispositions = unblend_plan.get("rules_by_disposition") or {}
    fit_indices = _orient_fit_indices(meta, traj_ids, fit_trajs)
    data_obs_rules = [r for r in dispositions.get("close_habit_heads", []) if fit_indices.get(r)]
    keep_open_rules = [r for r in dispositions.get("keep_open", []) if fit_indices.get(r)]
    close_rows = {i for r in data_obs_rules for i in fit_indices[r]}
    open_rows = {i for r in keep_open_rules for i in fit_indices[r]}
    # Both dispositions are admissible on a shared prefix. Leave it unlabelled.
    if not (close_rows - open_rows and open_rows - close_rows):
        return [], {}
    Xp_cat = X_src[sorted(close_rows - open_rows)]
    Xn_list = [X_src[sorted(open_rows - close_rows)]]

    geom = meta.get("compiler_weight_geometry") or {}
    named = geom.get("named_token_unembeddings") or {}
    norm_w = _resolve_final_norm_scale(geom, d)
    if not all(m in named for m in ("Probe", "Read", "Write", "Result", "Abstain")):
        return [], {}

    def _u(k: str) -> torch.Tensor:
        return torch.tensor(named[k], dtype=torch.float32) * norm_w

    u_habit = F.normalize(
        0.5 * (_u("Read") + _u("Probe")) - (_u("Write") + _u("Abstain") + _u("Result")) / 3.0,
        dim=0,
    )

    x_probe_mean = gamma_in * F.normalize(torch.cat(Xn_list, dim=0).mean(dim=0), dim=0) * float( np.sqrt(d) )
    x_data_mean = gamma_in * F.normalize(Xp_cat.mean(dim=0), dim=0) * float(np.sqrt(d))

    head_habit_scores: List[Tuple[int, float]] = []
    head_close_grads: Dict[int, torch.Tensor] = {}
    for h in range(num_q_heads):
        kv_g = h // grp
        gate_r0 = h * 2 * hd + hd
        W_gate_h = wq[gate_r0 : gate_r0 + hd]
        W_v_h = wv[kv_g * hd : (kv_g + 1) * hd]
        W_o_h = wo[:, h * hd : (h + 1) * hd]

        g_pre = W_gate_h @ x_data_mean
        g_sig = torch.sigmoid(g_pre)
        v_vec = W_v_h @ x_probe_mean
        h_out = W_o_h @ (g_sig * v_vec)
        habit_score = float((h_out @ u_habit).item())
        head_habit_scores.append((h, habit_score))

        # Exact steepest-descent gate-closing Jacobian `-∂||o_h||/∂R`:
        col_norms = W_o_h.norm(dim=0)
        row_weights = (g_sig * (1.0 - g_sig)).clamp_min(0.03) * col_norms
        grad_h = -((row_weights.unsqueeze(1) * W_gate_h).sum(dim=0) * gamma_in)
        head_close_grads[h] = grad_h

    head_habit_scores.sort(key=lambda kv: kv[1], reverse=True)
    max_h = max(1, int(unblend_plan.get("max_habit_heads", 2)))
    habit_heads = [h for h, sc in head_habit_scores[:max_h] if sc > 0.0]
    if not habit_heads:
        habit_heads = [head_habit_scores[0][0]]
    helpful_heads = [h for h, sc in reversed(head_habit_scores) if sc < 0.0 and h not in habit_heads][:3]

    raw_close = sum(head_close_grads[h] for h in habit_heads)
    if float(raw_close.norm().item()) < 1e-6:
        return [], {}

    # Build orthonormal forbidden subspace `V_top_96 ⊕ B_dark ⊕ helpful_head_gates`:
    forb_vecs: List[torch.Tensor] = []
    V_top = _extract_top_vocab_basis(meta, tensors, d, top_k=96)
    if V_top.shape[0] > 0:
        forb_vecs.extend([V_top[i] for i in range(V_top.shape[0])])
    if b_dark is not None and b_dark.numel() > 0:
        for c_i in range(b_dark.shape[1]):
            forb_vecs.append(b_dark[:, c_i].float())
    for hh in helpful_heads:
        gh = head_close_grads[hh]
        if float(gh.norm().item()) > 1e-6:
            forb_vecs.append(gh / gh.norm())

    u_close = raw_close.double()
    if forb_vecs:
        F_mat = torch.stack(forb_vecs, dim=0).double()
        _, S_f, Vh_f = torch.linalg.svd(F_mat, full_matrices=False)
        keep_f = S_f > (1e-5 * float(S_f[0].item()) if S_f.numel() > 0 else 1e-5)
        Q_forb = Vh_f[keep_f]
        u_close = u_close - Q_forb.T @ (Q_forb @ u_close)
    if float(u_close.norm().item()) < 1e-6:
        return [], {}
    u_close_unit = (u_close / u_close.norm()).float()

    R_src = tensors.get(f"residuals.{src_layer}")
    R_dst = tensors.get(f"residuals.{dst_layer}")
    src_median = _fit_residual_median(R_src, traj_ids, fit_trajs)
    dst_median = _fit_residual_median(R_dst, traj_ids, fit_trajs)
    r_src_med = max(2.5, src_median) if src_median is not None else 8.0 * eff_aux_scale
    r_dst_med = max(r_src_med, dst_median) if dst_median is not None else 21.55 * eff_aux_scale

    # Keep eyelid impulse in the small-signal ~9° (`0.16 * ||R_src||_2` at default `8.5`)
    # linear regime across `L16..L21` while scaling linearly with `base_eyelid_amp`!
    r_gqa_med = float(np.sqrt(r_src_med * r_dst_med))
    raw_eyelid_amp = unblend_plan.get("base_eyelid_amp")
    eyelid_amp_scale = (float(raw_eyelid_amp) / 8.5) if raw_eyelid_amp is not None else 1.0
    target_eyelid_norm = eyelid_amp_scale * 0.16 * r_src_med
    wd_eyelid = target_eyelid_norm * u_close_unit

    # Verify post-nullspace sigmoid gate reduction on target habit heads under exact `1.0` calibrated activation:
    delta_sig_list: List[float] = []
    r_data_est = (x_data_mean / gamma_in.clamp_min(1e-4)) * (r_gqa_med / float(np.sqrt(d)))
    x_shifted = gamma_in * F.normalize(r_data_est + wd_eyelid, dim=0) * float(np.sqrt(d))
    for h in habit_heads:
        gate_r0 = h * 2 * hd + hd
        W_gate_h = wq[gate_r0 : gate_r0 + hd]
        s0 = torch.sigmoid(W_gate_h @ x_data_mean).mean().item()
        s1 = torch.sigmoid(W_gate_h @ x_shifted).mean().item()
        delta_sig_list.append(float(s1 - s0))

    G_pair_src, _ = compute_trajectory_pair_midpoint_gram(traj_means_src, d, protected_contrast_pairs)
    within_src = [raw_src[k] for k in sorted(raw_src) if raw_src[k].shape[0] > 1]
    subs_eyelid = split_into_spherical_subcones(Xp_cat, min_internal_cos=0.89, max_subcones=3)
    while len(subs_eyelid) > 1 and slot_lo + 2 * len(subs_eyelid) > max_slot_hi:
        subs_eyelid.pop()

    entries: List[Dict[str, Any]] = []
    gates_p: List[torch.Tensor] = []
    gates_n: List[torch.Tensor] = []
    Xn_cat = torch.cat(Xn_list, dim=0)
    bg_acts: List[torch.Tensor] = []
    sub_pairs_eyelid: List[Tuple[torch.Tensor, torch.Tensor]] = []

    for Xp_sub in subs_eyelid:
        wg, wu = solve_fisher_reverse_bias_slot_pair(
            Xp_sub,
            Xn_list,
            X_bg_src,
            within_src,
            G_pair=G_pair_src,
            pos_weight=165.0,
            neg_weight=145.0,
            bg_weight=165.0,
            within_weight=48.0,
            pair_weight=105.0,
            lam=42.0,
            g_pos=5.1,
            g_neg=-7.8,
            u_pos=1.0,
            irls_steps=7,
            irls_neg_thresh=-3.8,
            irls_neg_mult=3.0,
            irls_bg_thresh=-6.8,
            min_pos_row_cap=42.0,
            min_neg_row_cap=7.0,
        )
        sub_pairs_eyelid.append((wg, wu))

    # Mode-wide Partition-of-Unity ridge calibration so `∑_c α_c silu(Xp wg_c)(Xp wu_c) ≈ 1.0`
    # (instead of `silu(4.0) = 3.93`), making `||Δh_eyelid||_2 == target_eyelid_norm` exact!
    act_cols_eyelid = [
        (F.silu(Xp_cat @ wg_c) * (Xp_cat @ wu_c)).double()
        for wg_c, wu_c in sub_pairs_eyelid
    ]
    A_eye = torch.stack(act_cols_eyelid, dim=1)
    y_eye = torch.ones((Xp_cat.shape[0],), dtype=torch.float64)
    ata_eye = A_eye.T @ A_eye + 0.12 * float(Xp_cat.shape[0]) * torch.eye(len(sub_pairs_eyelid), dtype=torch.float64)
    sol_eye = torch.linalg.solve(ata_eye, A_eye.T @ y_eye)
    alphas_eyelid = [float(v.clamp(0.05, 0.45).item()) for v in sol_eye]

    for sub_i, ((wg, wu), al_e) in enumerate(zip(sub_pairs_eyelid, alphas_eyelid)):
        cur_lo = slot_lo + 2 * sub_i
        wu_cal = wu * al_e
        entries.append({
            "slot_lo": int(cur_lo),
            "slot_hi": int(cur_lo + 2),
            "w_gate": torch.stack([wg, wg], dim=0).tolist(),
            "w_up": torch.stack([wu_cal, wu_cal], dim=0).tolist(),
            "w_down": torch.stack([0.5 * wd_eyelid, 0.5 * wd_eyelid], dim=1).tolist(),
        })
        gates_p.append(Xp_cat @ wg)
        gates_n.append(Xn_cat @ wg)
        if X_bg_src.shape[0] > 0:
            bg_acts.append(F.silu(X_bg_src @ wg) * (X_bg_src @ wu_cal))

    wu_leak = float((V_top @ u_close_unit).norm().item()) if V_top.shape[0] > 0 else 0.0
    bdark_leak = float((b_dark.T.float() @ u_close_unit).norm().item()) if (b_dark is not None and b_dark.numel() > 0) else 0.0
    gp_u = torch.stack(gates_p, dim=1).max(dim=1).values
    gn_u = torch.stack(gates_n, dim=1).max(dim=1).values
    bg_max = float(sum(bg_acts).abs().max().item()) if bg_acts else 0.0

    eyelid_metrics = {
        "gqa_layer": int(gqa_layer),
        "habit_heads": [int(h) for h in habit_heads],
        "habit_head_scores": [(int(h), round(float(s), 3)) for h, s in head_habit_scores[:4]],
        "delta_gate_sigmoid_mean": [round(v, 4) for v in delta_sig_list],
        "target_eyelid_norm": round(target_eyelid_norm, 3),
        "wu_top96_leak": round(wu_leak, 6),
        "b_dark_crosstalk": round(bdark_leak, 6),
        "n_subcones": len(entries),
        "pos_min": round(float(gp_u.min().item()), 2),
        "neg_max": round(float(gn_u.max().item()), 2),
        "bg_max_act": round(bg_max, 5),
        "coupled_eyelid_vec": wd_eyelid.detach().clone(),
        "coupled_eyelid_rules": list(data_obs_rules),
    }
    return entries, eyelid_metrics


def _extract_anti_echo_block(
    meta: Dict[str, Any],
    tensors: Dict[str, torch.Tensor],
    dst_layer: int,
    d: int,
    model: Optional[nn.Module] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    if model is not None:
        layers = _get_layers(model)
        if dst_layer + 1 < len(layers):
            nxt = layers[dst_layer + 1]
            dev = next(model.parameters()).device
            p_scale = _get_norm_multiplier(nxt.post_attention_layernorm, d, dev).float().cpu()
            wg = nxt.mlp.gate_proj.weight.detach().float().cpu()
            wu = nxt.mlp.up_proj.weight.detach().float().cpu()
            wd_cols = nxt.mlp.down_proj.weight.detach().float().cpu().T.contiguous()
            return p_scale, wg, wu, wd_cols

    geom = meta.get("compiler_weight_geometry") or {}
    ae = geom.get("downstream_mlp_anti_echo")
    if not ae:
        return None
    p_raw = ae.get("post_attn_norm_weight")
    if not p_raw or len(p_raw) != d:
        return None
    p_scale = (1.0 + torch.tensor(p_raw, dtype=torch.float32)).clamp_min(1e-4)

    wg_t = tensors.get("geometry.downstream_mlp_anti_echo.w_gate")
    wu_t = tensors.get("geometry.downstream_mlp_anti_echo.w_up")
    wd_t = tensors.get("geometry.downstream_mlp_anti_echo.w_down")
    if wg_t is None and ae.get("w_gate"):
        wg_t = torch.tensor(ae["w_gate"], dtype=torch.float32)
        wu_t = torch.tensor(ae["w_up"], dtype=torch.float32)
        wd_t = torch.tensor(ae["w_down"], dtype=torch.float32)
    if wg_t is None or wu_t is None or wd_t is None:
        return None
    wg = wg_t.float()
    wu = wu_t.float()
    wd_cols = wd_t.float().T.contiguous() if wd_t.shape[0] == d else wd_t.float()
    return p_scale, wg, wu, wd_cols


@torch.no_grad()
def project_out_downstream_anti_echo(
    u_raw: torch.Tensor,
    pos_residuals: Optional[torch.Tensor],
    anti_echo_block: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    step_frac: float = 0.28,
    max_suppressors: int = 24,
    passes: int = 2,
) -> torch.Tensor:
    u_cur = u_raw / u_raw.norm().clamp_min(1e-8)
    if anti_echo_block is None or pos_residuals is None or pos_residuals.shape[0] == 0:
        return u_cur

    p_scale, wg, wu, wd_cols = anti_echo_block
    if pos_residuals.shape[0] > 64:
        step_s = max(1, pos_residuals.shape[0] // 64)
        H0 = pos_residuals[::step_s][:64].float()
    else:
        H0 = pos_residuals.float()

    def _rmsnorm(H: torch.Tensor) -> torch.Tensor:
        rms = H.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        return (H / rms) * p_scale.unsqueeze(0)

    X0 = _rmsnorm(H0)
    A0 = F.silu(X0 @ wg.T) * (X0 @ wu.T)
    h_rad = H0.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    accumulated_rows: List[torch.Tensor] = []
    for _ in range(max(1, passes)):
        down_dot_u = wd_cols @ u_cur
        H1 = H0 + (step_frac * h_rad) * u_cur.unsqueeze(0)
        X1 = _rmsnorm(H1)
        A1 = F.silu(X1 @ wg.T) * (X1 @ wu.T)
        secant_scores = ((A1 - A0) * down_dot_u.unsqueeze(0)).mean(dim=0)
        bad_mask = secant_scores < -1e-5
        if not bool(bad_mask.any().item()):
            break
        _, bad_idx = torch.topk(-secant_scores, k=min(max_suppressors, int(bad_mask.sum().item())))
        for idx_m in bad_idx.tolist():
            accumulated_rows.append(wg[idx_m] * p_scale)
            accumulated_rows.append(wu[idx_m] * p_scale)
        M_sup = torch.stack(accumulated_rows, dim=0).double()
        _, S_svd, Vh_svd = torch.linalg.svd(M_sup, full_matrices=False)
        keep = S_svd > (1e-4 * float(S_svd[0].item()) if S_svd.numel() > 0 else 1e-4)
        Q_anti = Vh_svd[keep].float()
        u_proj = u_cur - Q_anti.T @ (Q_anti @ u_cur)
        if float(u_proj.norm().item()) < 0.18:
            break
        u_cur = u_proj / u_proj.norm().clamp_min(1e-8)

    return u_cur


def resolve_obligation_readout_unit(
    ob: Dict[str, Any],
    geom: Dict[str, Any],
    mode_readout_mixes: Dict[str, Any],
    *,
    traj_ids: Optional[Sequence[int]] = None,
    fit_trajs: Optional[set[int]] = None,
) -> torch.Tensor:
    named = geom["named_token_unembeddings"]
    d_dim = len(geom.get("norm_weight") or next(iter(named.values())))
    norm_w = _resolve_final_norm_scale(geom, d_dim)

    def _eff_vec(key: str) -> torch.Tensor:
        return torch.tensor(named[key], dtype=torch.float32) * norm_w

    if ob.get("v_target"):
        v = torch.tensor(ob["v_target"], dtype=torch.float32)
        return v / v.norm().clamp_min(1e-8)

    rc = ob.get("readout_contrast")
    if rc is not None:
        pos_vecs = [_eff_vec(str(t)) for t in rc["promote_token_ids"] if str(t) in named]
        v_pos = torch.stack(pos_vecs, dim=0).mean(dim=0)
        comp_by_row = ob.get("competitor_by_row")
        if comp_by_row is None:
            comp_by_row = rc.get("competitor_by_row")
        if comp_by_row:
            counts = Counter(
                int(tok)
                for row_idx, tok in comp_by_row.items()
                if (
                    fit_trajs is None
                    or (
                        traj_ids is not None
                        and 0 <= int(row_idx) < len(traj_ids)
                        and traj_ids[int(row_idx)] in fit_trajs
                    )
                )
            )
            weighted_neg = [
                (cnt, _eff_vec(str(tid)))
                for tid, cnt in counts.items()
                if str(tid) in named
            ]
            if weighted_neg:
                tot_cnt = float(sum(cnt for cnt, _ in weighted_neg))
                v_neg = sum((float(cnt) / tot_cnt) * vec for cnt, vec in weighted_neg)
            else:
                v_neg = torch.zeros_like(v_pos)
        else:
            neg_vecs = [_eff_vec(str(t)) for t in (rc.get("suppress_token_ids") or []) if str(t) in named]
            v_neg = torch.stack(neg_vecs, dim=0).mean(dim=0) if neg_vecs else torch.zeros_like(v_pos)
        sw = float(rc.get("suppress_weight", 0.6))
        diff = v_pos - sw * v_neg
        return diff / diff.norm().clamp_min(1e-8)

    mode = ob.get("expected_mode")
    if mode in MODE_FIRST_BPE_NAME:
        v_pos = _eff_vec(MODE_FIRST_BPE_NAME[mode])
        mix_spec = mode_readout_mixes.get(str(mode)) or {}
        explicit_w: Dict[str, float] = mix_spec.get("explicit_neg_weights") or {}
        rest_w = float(mix_spec.get("rest_weight", 1.0))
        v_neg = torch.zeros_like(v_pos)
        for neg_m, w_val in explicit_w.items():
            if neg_m in MODE_FIRST_BPE_NAME and MODE_FIRST_BPE_NAME[neg_m] in named:
                v_neg = v_neg + float(w_val) * _eff_vec(MODE_FIRST_BPE_NAME[neg_m])
        other_rest = [
            _eff_vec(k)
            for m, k in MODE_FIRST_BPE_NAME.items()
            if m != mode and m not in explicit_w and k in named
        ]
        if other_rest and rest_w > 0.0:
            v_neg = v_neg + rest_w * torch.stack(other_rest, dim=0).mean(dim=0)
        diff = v_pos - v_neg
        return diff / diff.norm().clamp_min(1e-8)

    raise ValueError(f"Cannot resolve readout vector for obligation {ob.get('obligation_id')!r}")


def evaluate_slot_entries_on_rows(X: torch.Tensor, entries: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    if X is None or X.shape[0] == 0 or not entries:
        return {"count": 0, "gate_min": 0.0, "gate_mean": 0.0, "gate_max": 0.0, "write_l2_mean": 0.0, "write_l2_max": 0.0}
    with torch.no_grad():
        g_per_sub: List[torch.Tensor] = []
        dh_total = torch.zeros_like(X)
        for e in entries:
            wg = torch.tensor(e["w_gate"], dtype=torch.float32)
            wu = torch.tensor(e["w_up"], dtype=torch.float32)
            wd = torch.tensor(e["w_down"], dtype=torch.float32)
            g = X @ wg.T
            u = X @ wu.T
            dh_total = dh_total + (F.silu(g) * u) @ wd.T
            g_per_sub.append(g[:, 0])
        g_union = torch.stack(g_per_sub, dim=1).max(dim=1).values
        w_l2 = dh_total.norm(dim=-1)
        return {
            "count": int(X.shape[0]),
            "gate_min": float(g_union.min().item()),
            "gate_mean": float(g_union.mean().item()),
            "gate_max": float(g_union.max().item()),
            "write_l2_mean": float(w_l2.mean().item()),
            "write_l2_max": float(w_l2.max().item()),
        }


def compile_fisher_cartridge_from_captures(
    capture_json_path: str | Path,
    out_cartridge_path: Optional[str | Path] = None,
    *,
    circuit_plan_path: Optional[str | Path] = None,
    model: Optional[nn.Module] = None,
    tokenizer: Optional[Any] = None,
    enable_coaxial_l15_bridge: bool = True,
    enable_subcone_splitting: bool = True,
    enable_plan_inspect_coathook: bool = True,
    include_mode_plan: bool = True,
    include_payload_closers: Optional[bool] = None,
    router_only: bool = False,
    pair_weight: float = 180.0,
    within_weight: float = 60.0,
    pos_weight: float = 95.0,
    neg_weight: float = 85.0,
    bg_weight: float = 18.0,
    lam: float = 55.0,
    g_pos: float = 4.2,
    g_neg: float = -8.0,
    orient_beta: Optional[float] = None,
    payload_beta: Optional[float] = None,
    fit_trajs: Optional[set[int]] = None,
    guard_trajs: Optional[set[int]] = None,
    train_domain_indices: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    del tokenizer, train_domain_indices
    cpath = Path(capture_json_path)
    capture_sha256 = hashlib.sha256(cpath.read_bytes()).hexdigest()
    meta, tensors = load_capture_bundle(cpath)
    plan = resolve_lowered_circuit_plan(cpath, meta, circuit_plan_path=circuit_plan_path)

    for obligation in meta["obligations"]:
        if obligation["bank_name"] == "ModePayload:Result":
            raise ValueError("ModePayload:Result is grammar-owned and cannot contain weight slots")

    layer = int(plan.get("target_layer") or meta["obligations"][0]["layer"])
    aux_layer = int(plan["aux_layer"]) if plan.get("aux_layer") is not None else -1
    width_scale = float(plan.get("width_scale", 1.0))

    ribbon_plan = plan["ribbon_bridge"]
    router_plan = plan["orient_router"]
    period_plan = plan["sentence_period_diode"]
    payload_plan = plan["payload_diodes"]

    eff_orient_base_beta = float(orient_beta if orient_beta is not None else router_plan.get("base_orient_beta", 3.25))
    eff_payload_base_beta = float(payload_beta if payload_beta is not None else payload_plan.get("base_payload_beta", 0.95))
    eff_include_closers = bool(include_payload_closers if include_payload_closers is not None else payload_plan.get("include_closers", True))
    use_anti_echo = bool(router_plan.get("anti_echo_nullspace", True))
    use_centroid_ray_up = bool(router_plan.get("centroid_ray_up", True))

    base_m = int(meta["base_intermediate_size"])
    widened_cap = int(meta["widened_slots"])
    X_all = tensors[f"activations.{layer}"]
    R_all = tensors.get(f"residuals.{layer}")
    n_rows, d = X_all.shape
    traj_ids = segment_capture_trajectories(meta, n_rows)
    if guard_trajs:
        if fit_trajs is None:
            fit_trajs = set(traj_ids) - guard_trajs
        if fit_trajs & guard_trajs:
            raise ValueError("Fit and guard worlds overlap")
    ep_ids = segment_capture_episodes(meta, n_rows, world_ids=traj_ids)

    # Constant-angle geodesic scaling (`rot_sod`): scale residual writes by measured
    # `median(||R_target||_2) / 21.55` (`0.46` on 0.8B `L22`, `1.41` on 2B `L22`, `2.46` on 4B
    # `L30` where `||R_30|| = 53.0`, and `8.89` on 9B `L30` where `||R_30|| = 191.6`).
    r_med = _fit_residual_median(R_all, traj_ids, fit_trajs)
    R_aux_all = tensors.get(f"residuals.{aux_layer}") if aux_layer >= 0 else None
    r_aux_med = _fit_residual_median(R_aux_all, traj_ids, fit_trajs)
    eff_scale, eff_aux_scale = _residual_scales(width_scale, r_med, r_aux_med)

    gamma_l22_cpu = _resolve_gamma_dst(meta, layer, d, model=model)
    anti_echo_blk = _extract_anti_echo_block(meta, tensors, layer, d, model=model) if use_anti_echo else None
    raw_fit, traj_means_fit, X_bg_fit = build_orient_stage_tables(
        meta, X_all, traj_ids, fit_trajs, episode_ids=ep_ids
    )
    protected_pairs = router_plan.get("protected_contrast_pairs") or []
    G_pair, n_stage_pairs = compute_trajectory_pair_midpoint_gram(traj_means_fit, d, protected_pairs)

    l15_entries: List[Dict[str, Any]] = []
    coaxial_metrics: Dict[str, Any] = {}
    gqa_eyelid_metrics: Dict[str, Any] = {}
    if not router_only and enable_coaxial_l15_bridge and aux_layer >= 0 and f"activations.{aux_layer}" in tensors:
        l15_entries, coaxial_metrics = compile_l15_to_l22_ribbon_from_captures(
            meta,
            tensors,
            traj_ids,
            ribbon_plan,
            protected_pairs,
            eff_aux_scale,
            src_layer=aux_layer,
            dst_layer=layer,
            slot_lo=base_m,
            fit_trajs=fit_trajs,
            gamma_dst=gamma_l22_cpu,
        )
        b_dark_mat = coaxial_metrics.pop("b_dark_matrix", None)
        unblend_plan = plan.get("gqa_habit_unblend")
        if isinstance(unblend_plan, dict) and unblend_plan.get("enabled", False):
            eyelid_entries, gqa_eyelid_metrics = compile_submerged_gqa_habit_eyelid_from_captures(
                meta,
                tensors,
                traj_ids,
                unblend_plan,
                protected_pairs,
                eff_aux_scale,
                model=model,
                src_layer=aux_layer,
                dst_layer=layer,
                slot_lo=base_m + 2 * len(l15_entries),
                max_slot_hi=base_m + widened_cap,
                b_dark=b_dark_mat,
                fit_trajs=fit_trajs,
            )
            if eyelid_entries:
                l15_entries.extend(eyelid_entries)
                coupled_eyelid_vec = gqa_eyelid_metrics.pop("coupled_eyelid_vec", None)
                coupled_eyelid_rules = set(gqa_eyelid_metrics.pop("coupled_eyelid_rules", []))
                coaxial_metrics["gqa_habit_eyelid"] = gqa_eyelid_metrics
            else:
                coupled_eyelid_vec = None
                coupled_eyelid_rules = set()
        else:
            coupled_eyelid_vec = None
            coupled_eyelid_rules = set()
    else:
        coupled_eyelid_vec = None
        coupled_eyelid_rules = set()

    X_all_eff = X_all
    if l15_entries and aux_layer >= 0 and f"activations.{aux_layer}" in tensors and R_all is not None:
        with torch.no_grad():
            X_aux_src = tensors[f"activations.{aux_layer}"]
            wg15_cat = torch.cat([torch.tensor(e15["w_gate"], dtype=torch.float32) for e15 in l15_entries], dim=0)
            wu15_cat = torch.cat([torch.tensor(e15["w_up"], dtype=torch.float32) for e15 in l15_entries], dim=0)
            wd15_cat = torch.cat([torch.tensor(e15["w_down"], dtype=torch.float32) for e15 in l15_entries], dim=1)
            eff_chunks: List[torch.Tensor] = []
            for ch_lo in range(0, n_rows, 16384):
                ch_hi = min(n_rows, ch_lo + 16384)
                xa_ch = X_aux_src[ch_lo:ch_hi].float()
                dh_ch = (F.silu(xa_ch @ wg15_cat.T) * (xa_ch @ wu15_cat.T)) @ wd15_cat.T
                h22_ch = R_all[ch_lo:ch_hi].float() + dh_ch
                rms_ch = h22_ch.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
                eff_chunks.append((h22_ch / rms_ch) * gamma_l22_cpu.unsqueeze(0))
            X_all_eff = torch.cat(eff_chunks, dim=0)
    eff_fit, _, X_bg_eff_fit = (
        build_orient_stage_tables(meta, X_all_eff, traj_ids, fit_trajs, episode_ids=ep_ids)
        if X_all_eff is not X_all
        else (raw_fit, traj_means_fit, X_bg_fit)
    )
    X_bg_combined = (
        torch.cat([X_bg_fit, X_bg_eff_fit[::2]], dim=0)
        if (X_all_eff is not X_all and X_bg_eff_fit.shape[0] > 0)
        else X_bg_fit
    )

    wires_spec = ribbon_plan.get("wires") or []
    carrier_by_rule: Dict[str, torch.Tensor] = coaxial_metrics.pop("carrier_by_rule", {}) if coaxial_metrics else {}
    dual_seat_rules: set[str] = {
        w_spec["rule_id"]
        for w_spec in wires_spec
        if w_spec.get("dual_seat_at_target", False) and w_spec["rule_id"] in carrier_by_rule
    }

    arc_degs = [16.0, 34.0]
    G_pair_eff = G_pair

    def _build_ribbon_geodesic_arc(rid_key: str, base_anchor: torch.Tensor) -> Optional[torch.Tensor]:
        if rid_key not in carrier_by_rule or base_anchor.shape[0] == 0:
            return None
        wd_col = carrier_by_rule[rid_key].float()
        b_dir = F.normalize(gamma_l22_cpu * wd_col, dim=0)
        mean_proj = float((F.normalize(base_anchor, dim=-1) @ b_dir).mean().item())
        if mean_proj > 0.35:
            return base_anchor
        anchor_norms = base_anchor.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        base_unit = base_anchor / anchor_norms
        arc_pts = [
            (float(np.cos(deg * np.pi / 180.0)) * base_unit + float(np.sin(deg * np.pi / 180.0)) * b_dir.unsqueeze(0)) * anchor_norms
            for deg in arc_degs
        ]
        return torch.cat(arc_pts, dim=0)

    combined_by_rule: Dict[str, torch.Tensor] = {}
    subcones_by_rule: Dict[str, List[torch.Tensor]] = {}
    ribbon_arc_by_rule: Dict[str, torch.Tensor] = {}

    def _build_rule_subcones_and_arc(
        rid_key: str, direct_src: torch.Tensor
    ) -> Tuple[List[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        max_subs_rule = 2 if rid_key in carrier_by_rule else 3
        direct_subs = (
            split_into_spherical_subcones(direct_src, min_internal_cos=0.88, max_subcones=max_subs_rule)
            if enable_subcone_splitting and direct_src.shape[0] >= 6
            else [direct_src]
        )
        rib_arc: Optional[torch.Tensor] = None
        if rid_key in carrier_by_rule and any(s.shape[0] > 0 for s in direct_subs):
            per_sub_arcs: List[torch.Tensor] = []
            subs: List[torch.Tensor] = []
            for s_sub in direct_subs:
                if s_sub.shape[0] == 0:
                    continue
                if rid_key in dual_seat_rules:
                    subs.append(s_sub)
                s_anchors = s_sub[:: max(1, s_sub.shape[0] // 24)][:24]
                s_arc = _build_ribbon_geodesic_arc(rid_key, s_anchors)
                if s_arc is not None:
                    per_sub_arcs.append(s_arc)
            if per_sub_arcs:
                rib_arc = torch.cat(per_sub_arcs, dim=0)
                if rid_key in ("R8a_write_target_row", "R4_result_readonly_answer", "R5_abstain_zero_rows"):
                    subs.extend(per_sub_arcs)
                else:
                    subs.append(rib_arc)
            if not subs:
                subs = [s for s in direct_subs if s.shape[0] > 0] or [direct_src]
            comb = torch.cat(subs, dim=0)
        else:
            subs = [s_sub for s_sub in direct_subs if s_sub.shape[0] > 0] or [direct_src]
            comb = direct_src
        return subs, rib_arc, comb

    for ob in meta["obligations"]:
        if ob.get("bank_name") != "OrientTrunk":
            continue
        rid = ob["obligation_id"]
        t_rows = [stages[rid] for stages in traj_means_fit.values() if rid in stages]
        base_bal = torch.stack(t_rows, dim=0) if t_rows else raw_fit.get(rid, torch.zeros((0, d)))
        raw_r = raw_fit.get(rid, base_bal)
        direct_src = raw_r if raw_r.shape[0] > 0 else base_bal
        subs, rib_arc, comb = _build_rule_subcones_and_arc(rid, direct_src)
        if rib_arc is not None:
            ribbon_arc_by_rule[rid] = rib_arc
        combined_by_rule[rid] = comb
        subcones_by_rule[rid] = subs

    banks_out: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    if l15_entries:
        banks_out.setdefault("OrientTrunk", {})[str(aux_layer)] = l15_entries

    rule_diagnostics: Dict[str, Dict[str, Any]] = {}
    geom = meta["compiler_weight_geometry"]
    orient_slot_cursor = base_m

    mode_prior_betas: Dict[str, float] = router_plan.get("mode_prior_betas") or {}
    mode_readout_mixes: Dict[str, Any] = router_plan.get("mode_readout_mixes") or {}
    sharp_rules = set(router_plan.get("sharp_boundary_rules") or [])
    r3a_extra_modes = set(router_plan.get("r3a_extra_neg_modes") or [])
    r8a_extra_modes = set(router_plan.get("r8a_extra_neg_modes") or [])
    r8a_extra_rib_modes = set(router_plan.get("r8a_extra_ribbon_neg_modes") or [])
    pure_post_select_rules = set(router_plan.get("pure_post_select_ribbon_rules") or [])

    orient_obs = [ob for ob in meta["obligations"] if ob.get("bank_name") == "OrientTrunk"]
    raw_slots_by_rule: Dict[str, List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
    slots_by_mode: Dict[str, List[Tuple[str, int, torch.Tensor, torch.Tensor]]] = {}

    fit_indices = _orient_fit_indices(meta, traj_ids, fit_trajs)
    for ob in orient_obs:
        rid = ob["obligation_id"]
        my_mode = ob.get("expected_mode")
        pos_idx_for_ae = [i for i in ob["positive_prompt_indices"] if fit_trajs is None or traj_ids[i] in fit_trajs]
        pos_res_r = R_all[pos_idx_for_ae] if (R_all is not None and pos_idx_for_ae) else None
        d_unit = project_out_downstream_anti_echo(
            resolve_obligation_readout_unit(ob, geom, mode_readout_mixes, traj_ids=traj_ids, fit_trajs=fit_trajs),
            pos_res_r,
            anti_echo_blk,
        )
        eff_beta = eff_orient_base_beta * eff_scale * float(mode_prior_betas.get(str(my_mode), 1.0))
        net_wd = eff_beta * d_unit

        neg_blocks: List[torch.Tensor] = []
        within_blocks: List[torch.Tensor] = [raw_fit[rid]]
        if X_all_eff is not X_all and rid in eff_fit and eff_fit[rid].shape[0] > 0:
            within_blocks.append(eff_fit[rid])

        negative_indices = set(ob["negative_prompt_indices"])
        for other_ob in orient_obs:
            orid = other_ob["obligation_id"]
            if orid == rid:
                continue
            within_blocks.append(raw_fit[orid])
            other_mode = str(other_ob.get("expected_mode"))
            if other_mode != str(my_mode):
                eligible_rows = [i for i in fit_indices[orid] if i in negative_indices]
                if not eligible_rows:
                    continue
                if len(eligible_rows) != len(fit_indices[orid]):
                    # Cached sub-cones and ribbon arcs include inadmissible shared-stem
                    # rows; rebuild sub-cones and ribbon arcs from eligible anchors while
                    # preserving identical extra mode/rule negative block weights.
                    cand_raw = X_all[eligible_rows]
                    cand_eff = X_all_eff[eligible_rows] if X_all_eff is not X_all else None
                    cand_subs, cand_rib_arc, _ = _build_rule_subcones_and_arc(orid, cand_raw)
                else:
                    cand_raw = raw_fit.get(orid, torch.zeros((0, d)))
                    cand_eff = (
                        eff_fit.get(orid, torch.zeros((0, d)))
                        if X_all_eff is not X_all
                        else None
                    )
                    cand_subs = subcones_by_rule[orid]
                    cand_rib_arc = ribbon_arc_by_rule.get(orid)

                neg_blocks.extend(cand_subs)
                if cand_raw.shape[0] > 0:
                    neg_blocks.append(cand_raw)
                    if cand_eff is not None and cand_eff.shape[0] > 0:
                        neg_blocks.append(cand_eff)
                    if rid == "R3a_read_after_pragma" and other_mode in r3a_extra_modes:
                        neg_blocks.append(cand_raw)
                    if rid == "R8a_write_target_row" and other_mode in r8a_extra_modes:
                        neg_blocks.append(cand_raw)
                        if cand_eff is not None and cand_eff.shape[0] > 0:
                            neg_blocks.append(cand_eff)
                        if orid in ("R5_abstain_zero_rows", "R4_result_readonly_answer"):
                            neg_blocks.append(cand_raw)
                            if cand_eff is not None and cand_eff.shape[0] > 0:
                                neg_blocks.append(cand_eff)
                    if rid == "R7c_abstain_readonly_session" and orid == "R4_result_readonly_answer":
                        neg_blocks.append(cand_raw)
                if cand_rib_arc is not None and cand_rib_arc.shape[0] > 0:
                    neg_blocks.append(cand_rib_arc)
                    if rid == "R8a_write_target_row" and other_mode in r8a_extra_rib_modes:
                        neg_blocks.append(cand_rib_arc)
                        if orid in ("R5_abstain_zero_rows", "R4_result_readonly_answer"):
                            neg_blocks.append(cand_rib_arc)

        my_subcones = [s for s in subcones_by_rule[rid] if s.shape[0] > 0]
        is_sharp = rid in sharp_rules
        boost_exit_speaker = rid in (
            "R0_chitchat_ask",
            "R3a_read_after_pragma",
            "R4_result_readonly_answer",
            "R5_abstain_zero_rows",
            "R6_ask_ambiguous_candidates",
            "R7a_abstain_fk_restrict",
            "R10_result_after_verify",
        )
        raw_slots_by_rule[rid] = []
        for c_i, Xp_sub in enumerate(my_subcones):
            if orient_slot_cursor + 2 > base_m + widened_cap:
                raise RuntimeError(f"OrientTrunk sub-cones exceeded widened_slots={widened_cap}")
            wg, wu = solve_fisher_reverse_bias_slot_pair(
                Xp_sub,
                neg_blocks,
                X_bg_combined,
                within_blocks,
                G_pair=G_pair_eff,
                pos_weight=pos_weight * (1.55 if boost_exit_speaker else 1.0),
                neg_weight=neg_weight * (1.55 if is_sharp else 1.0),
                bg_weight=max(bg_weight, 145.0),
                within_weight=within_weight,
                pair_weight=pair_weight,
                lam=lam,
                g_pos=4.85 if boost_exit_speaker else g_pos,
                g_neg=g_neg,
                u_pos=1.0,
                irls_steps=7 if (is_sharp or boost_exit_speaker) else 5,
                irls_neg_thresh=-4.8 if is_sharp else -2.8,
                irls_neg_mult=3.1 if is_sharp else 2.15,
                irls_bg_thresh=-6.5,
                min_pos_row_cap=58.0 if boost_exit_speaker else None,
                centroid_ray_up=use_centroid_ray_up,
            )
            cur_s = orient_slot_cursor
            orient_slot_cursor += 2
            raw_slots_by_rule[rid].append((cur_s, wg, wu, net_wd))
            slots_by_mode.setdefault(str(my_mode), []).append((rid, c_i, wg, wu))

    alpha_by_rule_sub: Dict[Tuple[str, int], float] = {}
    target_act = float(F.silu(torch.tensor(g_pos, dtype=torch.float64)).item())
    with torch.no_grad():
        for m_key, m_slots in slots_by_mode.items():
            k_m = len(m_slots)
            if k_m <= 1:
                for rid_s, ci_s, _, _ in m_slots:
                    alpha_by_rule_sub[(rid_s, ci_s)] = 1.0
                continue
            bal_blocks: List[torch.Tensor] = []
            for ob_m in orient_obs:
                if str(ob_m.get("expected_mode")) != m_key:
                    continue
                cm = combined_by_rule[ob_m["obligation_id"]]
                if cm.shape[0] == 0:
                    continue
                if cm.shape[0] > 24:
                    stride = max(1, cm.shape[0] // 24)
                    cm = cm[::stride][:24]
                elif cm.shape[0] < 8:
                    reps = (8 + cm.shape[0] - 1) // cm.shape[0]
                    cm = cm.repeat((reps, 1))[:8]
                bal_blocks.append(cm)
            if not bal_blocks:
                for rid_s, ci_s, _, _ in m_slots:
                    alpha_by_rule_sub[(rid_s, ci_s)] = 1.0
                continue
            X_mode = torch.cat(bal_blocks, dim=0)
            act_cols = [
                (F.silu(X_mode @ wg_s) * (X_mode @ wu_s)).double()
                for _, _, wg_s, wu_s in m_slots
            ]
            A_mat = torch.stack(act_cols, dim=1)
            target_y = torch.full((X_mode.shape[0],), target_act, dtype=torch.float64)
            ata = A_mat.T @ A_mat + 0.14 * float(X_mode.shape[0]) * (target_act ** 2) * torch.eye(k_m, dtype=torch.float64)
            a_sol = torch.linalg.solve(ata, A_mat.T @ target_y)
            for (rid_s, ci_s, _, _), val_a in zip(m_slots, a_sol):
                alpha_by_rule_sub[(rid_s, ci_s)] = float(val_a.clamp(0.22, 1.35).item())

    for ob in orient_obs:
        rid = ob["obligation_id"]
        entries_for_rule: List[Dict[str, Any]] = []
        for c_i, (cur_s, wg, wu, net_wd) in enumerate(raw_slots_by_rule[rid]):
            alpha_c = alpha_by_rule_sub.get((rid, c_i), 1.0)
            wu_cal = wu * alpha_c
            entry = {
                "slot_lo": int(cur_s),
                "slot_hi": int(cur_s + 2),
                "w_gate": torch.stack([wg, wg], dim=0).tolist(),
                "w_up": torch.stack([wu_cal, wu_cal], dim=0).tolist(),
                "w_down": torch.stack([0.5 * net_wd, 0.5 * net_wd], dim=1).tolist(),
            }
            entries_for_rule.append(entry)
            banks_out.setdefault("OrientTrunk", {}).setdefault(str(layer), []).append(entry)

        pos_idx_fit = [i for i in ob["positive_prompt_indices"] if fit_trajs is None or traj_ids[i] in fit_trajs]
        neg_idx_fit = [i for i in ob["negative_prompt_indices"] if fit_trajs is None or traj_ids[i] in fit_trajs]
        eval_pos_rows = X_all_eff[pos_idx_fit] if pos_idx_fit else combined_by_rule[rid]
        diag_rec: Dict[str, Any] = {
            "bank": "OrientTrunk",
            "n_subcones": len(entries_for_rule),
            "fit_pos": evaluate_slot_entries_on_rows(eval_pos_rows, entries_for_rule),
            "fit_neg": evaluate_slot_entries_on_rows(X_all_eff[neg_idx_fit] if neg_idx_fit else torch.zeros((0, d)), entries_for_rule),
        }
        if guard_trajs is not None:
            g_pos_idx = [i for i in ob["positive_prompt_indices"] if traj_ids[i] in guard_trajs]
            g_neg_idx = [i for i in ob["negative_prompt_indices"] if traj_ids[i] in guard_trajs]
            diag_rec["guard_pos"] = evaluate_slot_entries_on_rows(
                X_all_eff[g_pos_idx] if g_pos_idx else torch.zeros((0, d)), entries_for_rule
            )
            diag_rec["guard_neg"] = evaluate_slot_entries_on_rows(
                X_all_eff[g_neg_idx] if g_neg_idx else torch.zeros((0, d)), entries_for_rule
            )
        rule_diagnostics[rid] = diag_rec

    # 2. ModePlan & ModePayload Organs Driven Strictly by Rust `LoweredSqlCircuitPlan`
    payload_cursors: Dict[str, int] = {}
    max_slot_hi = base_m + widened_cap

    def _alloc_payload_slot_pair(bname: str) -> int:
        cur_lo = payload_cursors.get(bname, orient_slot_cursor)
        if cur_lo + 2 > max_slot_hi:
            raise RuntimeError(
                f"{bname} diodes exceeded widened_slots={widened_cap} "
                f"(orient_slots_used={orient_slot_cursor - base_m}, slot_hi={cur_lo + 2})"
            )
        payload_cursors[bname] = cur_lo + 2
        return cur_lo

    named_u = geom.get("named_token_unembeddings") or {}
    norm_w_t = _resolve_final_norm_scale(geom, d)

    def _tok_eff(tid_int: int) -> Optional[torch.Tensor]:
        s = str(tid_int)
        if s in named_u:
            return torch.tensor(named_u[s], dtype=torch.float32) * norm_w_t
        return None

    step0_ob_specs: Dict[str, Dict[str, Any]] = {
        sp["obligation_id"]: sp for sp in (plan.get("step_zero_obligation_diodes") or [])
    }

    # Optional `ModelScaleTier` Bank-Transition Step-0 Induction Ledges (e.g. `Sub1B` `ModePlan:Read` `' From'` 5369):
    row_banks = meta.get("capture_row_banks") or []
    if not router_only and enable_plan_inspect_coathook and len(row_banks) == n_rows:
        for ledge in plan.get("step_zero_induction_ledges") or []:
            bname_l = ledge["bank_name"]
            prec_b = ledge["preceding_bank_name"]
            pos_l = [
                i for i in range(1, n_rows)
                if ep_ids[i] == ep_ids[i - 1]
                and row_banks[i] == bname_l and row_banks[i - 1] == prec_b
                and (fit_trajs is None or traj_ids[i] in fit_trajs)
            ]
            neg_l = [
                i for i in range(1, n_rows)
                if ep_ids[i] == ep_ids[i - 1]
                and row_banks[i] == bname_l and row_banks[i - 1] == bname_l
                and (fit_trajs is None or traj_ids[i] in fit_trajs)
            ]
            v_prom = _tok_eff(int(ledge["promote_token_id"]))
            supp_vs = [_tok_eff(int(t)) for t in ledge.get("suppress_token_ids", []) if _tok_eff(int(t)) is not None]
            if not pos_l or not neg_l or v_prom is None or not supp_vs:
                continue
            Xp_l = X_all[pos_l]
            Xn_l = X_all[neg_l]
            wg_l, wu_l = solve_fisher_reverse_bias_slot_pair(
                Xp_l, [Xn_l], torch.zeros((0, d)), [Xp_l, Xn_l],
                G_pair=None, pos_weight=115.0, neg_weight=160.0, bg_weight=0.0,
                within_weight=60.0, pair_weight=0.0, lam=50.0, g_pos=3.9, g_neg=-9.0,
                u_pos=1.0, irls_steps=6, irls_neg_thresh=-4.0, irls_neg_mult=3.0,
                centroid_ray_up=use_centroid_ray_up,
            )
            sw_l = float(ledge.get("suppress_weight", 0.88))
            d_raw_l = v_prom - sw_l * torch.stack(supp_vs, dim=0).mean(dim=0)
            d_l = project_out_downstream_anti_echo(
                d_raw_l / d_raw_l.norm().clamp_min(1e-8),
                R_all[pos_l] if R_all is not None else None,
                anti_echo_blk,
            )
            wd_l = float(ledge["base_amp"]) * eff_scale * d_l
            cur_lo = _alloc_payload_slot_pair(bname_l)
            banks_out.setdefault(bname_l, {}).setdefault(str(layer), []).append({
                "slot_lo": int(cur_lo),
                "slot_hi": int(cur_lo + 2),
                "w_gate": torch.stack([wg_l, wg_l], dim=0).tolist(),
                "w_up": torch.stack([wu_l, wu_l], dim=0).tolist(),
                "w_down": torch.stack([0.5 * wd_l, 0.5 * wd_l], dim=1).tolist(),
            })

    plan_probe_dot_pos_set: set[int] = set()
    for ob_scan in meta["obligations"]:
        if ob_scan.get("obligation_id") == "plan_probe_close_0_198":
            plan_probe_dot_pos_set.update(
                i for i in ob_scan.get("positive_prompt_indices", [])
                if fit_trajs is None or traj_ids[i] in fit_trajs
            )

    newline_family_set = {int(t) for t in period_plan.get("newline_family_token_ids", [198, 271, 695])}
    promote_period_tid = int(period_plan.get("promote_token_id", 198))
    mgr_sub_scale = float(period_plan.get("manager_subtract_scale", 0.92))
    period_base_amp = float(period_plan.get("base_amp", 3.40))

    for ob in meta["obligations"]:
        bank_name = ob["bank_name"]
        if router_only or bank_name == "OrientTrunk":
            continue
        rid = ob["obligation_id"]

        if bank_name.startswith("ModePlan:"):
            if rid in step0_ob_specs:
                if not enable_plan_inspect_coathook:
                    continue
                sp_cfg = step0_ob_specs[rid]
                pos_idx = [i for i in ob["positive_prompt_indices"] if fit_trajs is None or traj_ids[i] in fit_trajs]
                neg_idx_raw = [i for i in ob["negative_prompt_indices"] if fit_trajs is None or traj_ids[i] in fit_trajs]
                neg_idx = sorted(set(neg_idx_raw) | (plan_probe_dot_pos_set - set(pos_idx)))
                if not pos_idx or not neg_idx:
                    continue
                Xp_pl = X_all[pos_idx]
                Xn_pl = X_all[neg_idx]
                wg_pl, wu_pl = solve_fisher_reverse_bias_slot_pair(
                    Xp_pl, [Xn_pl], torch.zeros((0, d)), [Xp_pl, Xn_pl],
                    G_pair=None, pos_weight=110.0, neg_weight=140.0, bg_weight=0.0,
                    within_weight=60.0, pair_weight=0.0, lam=50.0, g_pos=3.8, g_neg=-8.5, u_pos=1.0, irls_steps=5,
                    centroid_ray_up=use_centroid_ray_up,
                )
                d_pl = project_out_downstream_anti_echo(
                    resolve_obligation_readout_unit(ob, geom, mode_readout_mixes, traj_ids=traj_ids, fit_trajs=fit_trajs),
                    R_all[pos_idx] if R_all is not None else None,
                    anti_echo_blk,
                )
                wd_pl = float(sp_cfg["base_amp"]) * eff_scale * d_pl
                cur_lo = _alloc_payload_slot_pair(bank_name)
                banks_out.setdefault(bank_name, {}).setdefault(str(layer), []).append({
                    "slot_lo": int(cur_lo),
                    "slot_hi": int(cur_lo + 2),
                    "w_gate": torch.stack([wg_pl, wg_pl], dim=0).tolist(),
                    "w_up": torch.stack([wu_pl, wu_pl], dim=0).tolist(),
                    "w_down": torch.stack([0.5 * wd_pl, 0.5 * wd_pl], dim=1).tolist(),
                })
                continue

            if rid.endswith(f"_close_0_{promote_period_tid}") and include_mode_plan:
                pos_idx = [i for i in ob["positive_prompt_indices"] if fit_trajs is None or traj_ids[i] in fit_trajs]
                neg_idx = [i for i in ob["negative_prompt_indices"] if fit_trajs is None or traj_ids[i] in fit_trajs]
                v_nl = _tok_eff(promote_period_tid)
                if not pos_idx or not neg_idx or v_nl is None:
                    continue
                Xp_dot = X_all[pos_idx]
                Xn_nondot = X_all[neg_idx]
                wg_dot, wu_dot = solve_fisher_reverse_bias_slot_pair(
                    Xp_dot, [Xn_nondot], torch.zeros((0, d)), [Xp_dot, Xn_nondot],
                    G_pair=None, pos_weight=125.0, neg_weight=170.0, bg_weight=0.0,
                    within_weight=55.0, pair_weight=0.0, lam=45.0, g_pos=4.1, g_neg=-9.0, u_pos=1.0,
                    irls_steps=6, irls_neg_thresh=-4.0, irls_neg_mult=3.0,
                    centroid_ray_up=use_centroid_ray_up,
                )
                # Each harvested occurrence contributes one competitor readout.
                # Filter `competitor_by_row` by `fit_trajs` before falling back to `suppress_token_ids`.
                contrast = ob["readout_contrast"]
                comp_map = ob.get("competitor_by_row")
                if comp_map is None:
                    comp_map = contrast.get("competitor_by_row")
                if comp_map:
                    counts = Counter(
                        int(token)
                        for row, token in comp_map.items()
                        if fit_trajs is None or (0 <= int(row) < len(traj_ids) and traj_ids[int(row)] in fit_trajs)
                    )
                else:
                    counts = Counter(int(t) for t in (contrast.get("suppress_token_ids") or []))
                vectors = [(count, _tok_eff(int(tid))) for tid, count in counts.items()
                           if int(tid) not in newline_family_set]
                vectors = [(count, vec) for count, vec in vectors if vec is not None]
                if not vectors:
                    continue
                total = sum(count for count, _ in vectors)
                v_mgr = sum((count / total) * vec for count, vec in vectors)
                d_dot = v_nl - mgr_sub_scale * v_mgr
                d_dot = project_out_downstream_anti_echo(
                    d_dot / d_dot.norm().clamp_min(1e-8),
                    R_all[pos_idx] if R_all is not None else None,
                    anti_echo_blk,
                    step_frac=0.32,
                    max_suppressors=32,
                    passes=3,
                )
                wd_dot = period_base_amp * eff_scale * d_dot
                cur_lo = _alloc_payload_slot_pair(bank_name)
                banks_out.setdefault(bank_name, {}).setdefault(str(layer), []).append({
                    "slot_lo": int(cur_lo),
                    "slot_hi": int(cur_lo + 2),
                    "w_gate": torch.stack([wg_dot, wg_dot], dim=0).tolist(),
                    "w_up": torch.stack([wu_dot, wu_dot], dim=0).tolist(),
                    "w_down": torch.stack([0.5 * wd_dot, 0.5 * wd_dot], dim=1).tolist(),
                })
                continue
            continue

        if bank_name.startswith("ModePayload:") and "_close_0_" in rid and not eff_include_closers:
            continue

        pos_idx = [i for i in ob["positive_prompt_indices"] if fit_trajs is None or traj_ids[i] in fit_trajs]
        neg_idx = [i for i in ob["negative_prompt_indices"] if fit_trajs is None or traj_ids[i] in fit_trajs]
        bg_idx = [i for i in ob["background_prompt_indices"] if fit_trajs is None or traj_ids[i] in fit_trajs]
        if not pos_idx:
            continue

        d_unit = project_out_downstream_anti_echo(
            resolve_obligation_readout_unit(ob, geom, mode_readout_mixes, traj_ids=traj_ids, fit_trajs=fit_trajs),
            R_all[pos_idx] if R_all is not None else None,
            anti_echo_blk,
        )
        Xp = X_all[pos_idx]
        Xn = X_all[neg_idx] if neg_idx else torch.zeros((0, d))
        Xb = X_all[bg_idx] if bg_idx else torch.zeros((0, d))
        wg, wu = solve_fisher_reverse_bias_slot_pair(
            Xp, [Xn] if Xn.shape[0] > 0 else [], Xb, [Xp, Xn],
            G_pair=None, pos_weight=pos_weight, neg_weight=neg_weight, bg_weight=bg_weight,
            within_weight=within_weight, pair_weight=0.0, lam=lam, g_pos=3.6, g_neg=-8.3, u_pos=1.0, irls_steps=4,
            centroid_ray_up=use_centroid_ray_up,
        )
        net_wd = eff_payload_base_beta * eff_scale * d_unit
        cur_lo = _alloc_payload_slot_pair(bank_name)
        banks_out.setdefault(bank_name, {}).setdefault(str(layer), []).append({
            "slot_lo": int(cur_lo),
            "slot_hi": int(cur_lo + 2),
            "w_gate": torch.stack([wg, wg], dim=0).tolist(),
            "w_up": torch.stack([wu, wu], dim=0).tolist(),
            "w_down": torch.stack([0.5 * net_wd, 0.5 * net_wd], dim=1).tolist(),
        })

    manifest: Dict[str, Any] = {
        "header": {
            "model_family": meta["model_family"],
            "checkpoint_revision": meta.get("checkpoint_revision"),
            "capture_sha256": capture_sha256,
        },
        "model_id": meta["model_family"],
        "base_intermediate_size": base_m,
        "widened_slots": widened_cap,
        "banks": banks_out,
    }

    if out_cartridge_path is not None:
        out_p = Path(out_cartridge_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(manifest), encoding="utf-8")

    return {
        "manifest": manifest,
        "scale_tier": plan.get("scale_tier"),
        "width_scale": width_scale,
        "diagnostics": rule_diagnostics,
        "coaxial_l15_metrics": coaxial_metrics,
        "bridge_fitted": bool(carrier_by_rule),
        "orient_slots_used": orient_slot_cursor - base_m,
        "n_trajectories": max(traj_ids) + 1 if traj_ids else 0,
        "n_stage_pairs_whitened": n_stage_pairs,
    }


def evaluate_existing_cartridge_on_split(
    cartridge_dict: Dict[str, Any],
    meta: Dict[str, Any],
    X_all: torch.Tensor,
    traj_ids: Sequence[int],
    target_trajs: set[int],
    *,
    tensors: Optional[Dict[str, torch.Tensor]] = None,
    model: Optional[nn.Module] = None,
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    banks = cartridge_dict.get("banks") or {}
    obligations = meta.get("obligations") or []
    if not obligations or not banks:
        return out

    n_rows, d = int(X_all.shape[0]), int(X_all.shape[1])
    geom = meta.get("compiler_weight_geometry") or {}
    mode_readout_mixes = (
        (meta.get("lowered_circuit_plan") or {})
        .get("orient_router", {})
        .get("mode_readout_mixes")
        or {}
    )
    fit_ref_trajs = set(traj_ids) - set(target_trajs)

    def _lookup_tensor(key: str, section: str, layer_key: str) -> Optional[torch.Tensor]:
        if tensors is not None and key in tensors:
            return tensors[key]
        raw_sec = (meta.get(section) or {}).get(layer_key)
        if raw_sec is not None:
            return torch.tensor(raw_sec, dtype=torch.float32)
        return None

    orient_layers = banks.get("OrientTrunk") or {}
    orient_obs_layers = [int(ob["layer"]) for ob in obligations if ob.get("bank_name") == "OrientTrunk"]
    target_layer = orient_obs_layers[0] if orient_obs_layers else int(obligations[0]["layer"])

    X_orient_eval = X_all
    aux_layer_entries: List[Tuple[int, List[Dict[str, Any]]]] = sorted(
        [
            (int(lk), list(ents))
            for lk, ents in orient_layers.items()
            if str(lk).isdigit() and int(lk) < target_layer and ents
        ],
        key=lambda kv: kv[0],
    )
    if aux_layer_entries:
        R_dst = _lookup_tensor(f"residuals.{target_layer}", "residuals", str(target_layer))
        if R_dst is not None and R_dst.shape == X_all.shape:
            with torch.no_grad():
                dh_total = torch.zeros_like(R_dst, dtype=torch.float32)
                applied_any = False
                for aux_l, ents_aux in aux_layer_entries:
                    X_aux = _lookup_tensor(f"activations.{aux_l}", "activations", str(aux_l))
                    if X_aux is None or X_aux.shape != X_all.shape:
                        continue
                    wg_a = torch.cat([torch.tensor(e["w_gate"], dtype=torch.float32) for e in ents_aux], dim=0)
                    wu_a = torch.cat([torch.tensor(e["w_up"], dtype=torch.float32) for e in ents_aux], dim=0)
                    wd_a = torch.cat([torch.tensor(e["w_down"], dtype=torch.float32) for e in ents_aux], dim=1)
                    for ch_lo in range(0, n_rows, 16384):
                        ch_hi = min(n_rows, ch_lo + 16384)
                        xa_ch = X_aux[ch_lo:ch_hi].float()
                        dh_total[ch_lo:ch_hi] += (F.silu(xa_ch @ wg_a.T) * (xa_ch @ wu_a.T)) @ wd_a.T
                    applied_any = True
                if applied_any:
                    gamma_dst = _resolve_gamma_dst(meta, target_layer, d, model=model)
                    eff_chunks: List[torch.Tensor] = []
                    for ch_lo in range(0, n_rows, 16384):
                        ch_hi = min(n_rows, ch_lo + 16384)
                        h_ch = R_dst[ch_lo:ch_hi].float() + dh_total[ch_lo:ch_hi]
                        rms_ch = h_ch.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
                        eff_chunks.append((h_ch / rms_ch) * gamma_dst.unsqueeze(0))
                    X_orient_eval = torch.cat(eff_chunks, dim=0)

    def _safe_readout(ob_item: Dict[str, Any]) -> Optional[torch.Tensor]:
        try:
            return resolve_obligation_readout_unit(
                ob_item,
                geom,
                mode_readout_mixes,
                traj_ids=traj_ids,
                fit_trajs=fit_ref_trajs if fit_ref_trajs else None,
            )
        except Exception:
            return None

    obs_by_bank_layer: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for ob in obligations:
        obs_by_bank_layer.setdefault((ob["bank_name"], str(ob["layer"])), []).append(ob)

    for (bname, l_str), bank_obs in obs_by_bank_layer.items():
        raw_entries = (banks.get(bname) or {}).get(l_str) or []
        if not raw_entries:
            continue
        entries_sorted = sorted(raw_entries, key=lambda e: (int(e["slot_lo"]), int(e["slot_hi"])))
        looked_x = _lookup_tensor(f"activations.{l_str}", "activations", l_str)
        X_layer = (
            X_orient_eval
            if (bname == "OrientTrunk" and int(l_str) == target_layer)
            else (looked_x if looked_x is not None else X_all)
        )

        matched_by_ob: Dict[str, List[Dict[str, Any]]] = {}
        if any("obligation_id" in e for e in entries_sorted):
            for ob in bank_obs:
                oid = ob["obligation_id"]
                matched_by_ob[oid] = [e for e in entries_sorted if e.get("obligation_id") == oid]
        elif len(entries_sorted) == len(bank_obs):
            exact_hits = [
                [
                    e
                    for e in entries_sorted
                    if int(e["slot_lo"]) == int(ob["slot_lo"]) and int(e["slot_hi"]) == int(ob["slot_hi"])
                ]
                for ob in bank_obs
            ]
            if all(len(m) == 1 for m in exact_hits):
                for ob, m in zip(bank_obs, exact_hits):
                    matched_by_ob[ob["obligation_id"]] = m
            else:
                for ob, e in zip(bank_obs, entries_sorted):
                    matched_by_ob[ob["obligation_id"]] = [e]
        else:
            wd_units = [
                F.normalize(torch.tensor(e["w_down"], dtype=torch.float32).sum(dim=1), dim=0)
                for e in entries_sorted
            ]
            d_obs = [_safe_readout(ob) for ob in bank_obs]

            runs: List[List[Dict[str, Any]]] = []
            run_wds: List[torch.Tensor] = []
            for e, w_u in zip(entries_sorted, wd_units):
                if not runs or float(torch.dot(w_u, run_wds[-1]).item()) < 0.9999:
                    runs.append([e])
                    run_wds.append(w_u)
                else:
                    runs[-1].append(e)

            if len(runs) == len(bank_obs) and all(
                d_ob is None or float(torch.dot(r_w, d_ob).item()) > 0.20
                for r_w, d_ob in zip(run_wds, d_obs)
            ):
                for ob, r_ents in zip(bank_obs, runs):
                    matched_by_ob[ob["obligation_id"]] = r_ents
            else:
                E_cnt, M_cnt = len(entries_sorted), len(bank_obs)
                score_mat = torch.full((E_cnt, M_cnt), -1e9, dtype=torch.float64)
                wgs = [torch.tensor(e["w_gate"], dtype=torch.float32)[0] for e in entries_sorted]
                wus = [
                    F.normalize(torch.tensor(e["w_up"], dtype=torch.float32)[0], dim=0)
                    for e in entries_sorted
                ]
                for k_idx, (ob, d_ob) in enumerate(zip(bank_obs, d_obs)):
                    ref_rows = [
                        r for r in ob.get("positive_prompt_indices", [])
                        if not fit_ref_trajs or traj_ids[r] in fit_ref_trajs
                    ] or list(ob.get("positive_prompt_indices", []))
                    X_ref = X_layer[ref_rows].float() if ref_rows else None
                    X_ref_n = F.normalize(X_ref, dim=-1) if (X_ref is not None and X_ref.shape[0] > 0) else None
                    for i_idx in range(E_cnt):
                        cos_w = float(torch.dot(wd_units[i_idx], d_ob).item()) if d_ob is not None else 1.0
                        if d_ob is not None and cos_w <= 0.20:
                            continue
                        sc = 10.0 * cos_w
                        if X_ref is not None and X_ref.shape[0] > 0:
                            sc += float((X_ref @ wgs[i_idx]).max().item())
                            if X_ref_n is not None:
                                sc += 2.0 * float((X_ref_n @ wus[i_idx]).max().item())
                        score_mat[i_idx, k_idx] = sc

                if E_cnt >= M_cnt:
                    dp = torch.full((E_cnt, M_cnt), -1e18, dtype=torch.float64)
                    parent = torch.zeros((E_cnt, M_cnt), dtype=torch.long)
                    if float(score_mat[0, 0].item()) > -1e8:
                        dp[0, 0] = score_mat[0, 0]
                    for i_idx in range(1, E_cnt):
                        for k_idx in range(min(i_idx + 1, M_cnt)):
                            if float(score_mat[i_idx, k_idx].item()) <= -1e8:
                                continue
                            stay = float(dp[i_idx - 1, k_idx].item())
                            step = float(dp[i_idx - 1, k_idx - 1].item()) if k_idx > 0 else -1e18
                            if stay >= step and stay > -1e17:
                                dp[i_idx, k_idx] = stay + score_mat[i_idx, k_idx]
                                parent[i_idx, k_idx] = k_idx
                            elif step > -1e17:
                                dp[i_idx, k_idx] = step + score_mat[i_idx, k_idx]
                                parent[i_idx, k_idx] = k_idx - 1
                    if float(dp[E_cnt - 1, M_cnt - 1].item()) > -1e17:
                        assign = [0] * E_cnt
                        cur_k = M_cnt - 1
                        for i_idx in range(E_cnt - 1, -1, -1):
                            assign[i_idx] = cur_k
                            cur_k = int(parent[i_idx, cur_k].item())
                        for k_idx, ob in enumerate(bank_obs):
                            matched_by_ob[ob["obligation_id"]] = [
                                entries_sorted[i_idx] for i_idx in range(E_cnt) if assign[i_idx] == k_idx
                            ]

                if not matched_by_ob:
                    for i_idx, e in enumerate(entries_sorted):
                        best_k = int(score_mat[i_idx].argmax().item())
                        if float(score_mat[i_idx, best_k].item()) > -1e8:
                            oid = bank_obs[best_k]["obligation_id"]
                            matched_by_ob.setdefault(oid, []).append(e)

        for ob in bank_obs:
            oid = ob["obligation_id"]
            matched = matched_by_ob.get(oid) or []
            if not matched:
                continue
            g_pos_idx = [i for i in ob["positive_prompt_indices"] if traj_ids[i] in target_trajs]
            g_neg_idx = [i for i in ob["negative_prompt_indices"] if traj_ids[i] in target_trajs]
            out[oid] = {
                "guard_pos": evaluate_slot_entries_on_rows(
                    X_layer[g_pos_idx] if g_pos_idx else torch.zeros((0, d)), matched
                ),
                "guard_neg": evaluate_slot_entries_on_rows(
                    X_layer[g_neg_idx] if g_neg_idx else torch.zeros((0, d)), matched
                ),
            }
    return out


def render_fisher_vs_conic_diagnostics_figure(
    conic_guard_diag: Dict[str, Dict[str, Any]],
    fisher_no_pair_diag: Dict[str, Dict[str, Any]],
    fisher_pair_diag: Dict[str, Dict[str, Any]],
    out_png_path: str | Path,
    *,
    cv_label: str,
) -> Path:
    rules = [
        r for r in fisher_pair_diag
        if r.startswith("R") and fisher_pair_diag[r].get("guard_pos", {}).get("count", 0) > 0
    ]
    short_labels = [
        f"{r.split('_')[0]}_{'_'.join(r.split('_')[1:3])} (k={fisher_pair_diag[r].get('n_subcones', 1)})"
        for r in rules
    ]
    x = np.arange(len(rules))
    width = 0.26

    fig, axes = plt.subplots(3, 1, figsize=(15.5, 11.5), dpi=150, constrained_layout=True)

    ax = axes[0]
    c_gmin = [conic_guard_diag.get(r, {}).get("guard_pos", {}).get("gate_min", np.nan) for r in rules]
    np_gmin = [fisher_no_pair_diag.get(r, {}).get("guard_pos", {}).get("gate_min", np.nan) for r in rules]
    fp_gmin = [fisher_pair_diag.get(r, {}).get("guard_pos", {}).get("gate_min", np.nan) for r in rules]
    ax.bar(x - width, c_gmin, width, label="Rust Conic (in-sample ref)", color="#d95f02", alpha=0.75)
    ax.bar(x, np_gmin, width, label="Single-Cone Fisher (k=1)", color="#7570b3", alpha=0.88)
    ax.bar(x + width, fp_gmin, width, label=cv_label, color="#1b9e77", alpha=0.94)
    ax.axhline(0.0, color="#222222", linestyle="--", linewidth=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel("Held-Out Guard Pos Gate Min")
    ax.set_title("1. Out-of-Episode (`guard`) Union Positive Gate Min Across Sub-Cones")
    ax.legend(loc="lower right", ncol=2, fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    ax2 = axes[1]
    c_nmax = [conic_guard_diag.get(r, {}).get("guard_neg", {}).get("gate_max", np.nan) for r in rules]
    np_nmax = [fisher_no_pair_diag.get(r, {}).get("guard_neg", {}).get("gate_max", np.nan) for r in rules]
    fp_nmax = [fisher_pair_diag.get(r, {}).get("guard_neg", {}).get("gate_max", np.nan) for r in rules]
    ax2.bar(x - width, c_nmax, width, label="Rust Conic (in-sample ref)", color="#d95f02", alpha=0.75)
    ax2.bar(x, np_nmax, width, label="Single-Cone Fisher (k=1)", color="#7570b3", alpha=0.88)
    ax2.bar(x + width, fp_nmax, width, label=cv_label, color="#1b9e77", alpha=0.94)
    ax2.axhline(0.0, color="#b2182b", linestyle="--", linewidth=1.1)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, rotation=28, ha="right", fontsize=8.5)
    ax2.set_ylabel("Held-Out Guard Neg Gate Max")
    ax2.set_title("2. Out-of-Episode (`guard`) Competitor Gate Max")
    ax2.legend(loc="upper right", ncol=2, fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25)

    ax3 = axes[2]
    fp_wl2 = [fisher_pair_diag.get(r, {}).get("guard_pos", {}).get("write_l2_mean", 0.0) for r in rules]
    fp_nl2 = [fisher_pair_diag.get(r, {}).get("guard_neg", {}).get("write_l2_max", 0.0) for r in rules]
    ax3.bar(x, fp_wl2, 0.42, label="Pos ||Δh||_2 (mean)", color="#1b9e77", alpha=0.92)
    ax3.plot(x, fp_nl2, "o--", color="#b2182b", markersize=5.0, linewidth=1.5, label="Max Competitor Leak ||Δh||_2")
    ax3.set_xticks(x)
    ax3.set_xticklabels(short_labels, rotation=28, ha="right", fontsize=8.5)
    ax3.set_ylabel("Residual Write ||Δh||_2")
    ax3.set_title("3. Out-of-Episode Signal vs Max Competitor Leakage `||Δh||_2`")
    ax3.legend(loc="upper right", fontsize=9)
    ax3.grid(axis="y", alpha=0.25)

    out_p = Path(out_png_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=150)
    plt.close(fig)
    return out_p
