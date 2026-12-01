"""Resolve readout vectors and fit induction ledges and payload diodes."""
from __future__ import annotations

from .. import fisher as _pkg
from .capture import localized_abstain_openers, result_span_rules
from portia_schemas.capture_and_plan import partition_observed_starters

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


def _extract_anti_echo_block(
    meta: Dict[str, Any],
    tensors: Dict[str, torch.Tensor],
    dst_layer: int,
    d: int,
    model: Optional[nn.Module] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    if model is not None:
        layers = _pkg._get_layers(model)
        if dst_layer + 1 < len(layers):
            nxt = layers[dst_layer + 1]
            dev = next(model.parameters()).device
            p_scale = _pkg._get_norm_multiplier(
                nxt.post_attention_layernorm, d, dev, model=model
            ).float().cpu()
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
    conv, _ = _pkg._resolve_rmsnorm_convention_and_eps(meta=meta, geom=geom, model=model)
    p_scale = _pkg._scale_raw_norm_weight(p_raw, d, conv)

    wg_t = tensors.get("geometry.downstream_mlp_anti_echo.w_gate")
    wu_t = tensors.get("geometry.downstream_mlp_anti_echo.w_up")
    wd_t = tensors.get("geometry.downstream_mlp_anti_echo.w_down")
    if wg_t is None and ae.get("w_gate"):
        wg_t = _pkg.torch.tensor(ae["w_gate"], dtype=_pkg.torch.float32)
        wu_t = _pkg.torch.tensor(ae["w_up"], dtype=_pkg.torch.float32)
        wd_t = _pkg.torch.tensor(ae["w_down"], dtype=_pkg.torch.float32)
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
    rms_norm_eps: float = 1e-6,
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
        rms = H.pow(2).mean(dim=-1, keepdim=True).add(float(rms_norm_eps)).sqrt()
        return (H / rms) * p_scale.unsqueeze(0)

    X0 = _rmsnorm(H0)
    A0 = _pkg.F.silu(X0 @ wg.T) * (X0 @ wu.T)
    h_rad = H0.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    accumulated_rows: List[torch.Tensor] = []
    for _ in range(max(1, passes)):
        down_dot_u = wd_cols @ u_cur
        H1 = H0 + (step_frac * h_rad) * u_cur.unsqueeze(0)
        X1 = _rmsnorm(H1)
        A1 = _pkg.F.silu(X1 @ wg.T) * (X1 @ wu.T)
        secant_scores = ((A1 - A0) * down_dot_u.unsqueeze(0)).mean(dim=0)
        bad_mask = secant_scores < -1e-5
        if not bool(bad_mask.any().item()):
            break
        _, bad_idx = _pkg.torch.topk(-secant_scores, k=min(max_suppressors, int(bad_mask.sum().item())))
        for idx_m in bad_idx.tolist():
            accumulated_rows.append(wg[idx_m] * p_scale)
            accumulated_rows.append(wu[idx_m] * p_scale)
        M_sup = _pkg.torch.stack(accumulated_rows, dim=0).double()
        _, S_svd, Vh_svd = _pkg.torch.linalg.svd(M_sup, full_matrices=False)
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
    meta: Optional[Dict[str, Any]] = None,
    model: Optional[nn.Module] = None,
) -> torch.Tensor:
    named = geom["named_token_unembeddings"]
    d_dim = len(geom.get("norm_weight") or next(iter(named.values())))
    norm_w = _pkg._resolve_final_norm_scale(geom, d_dim, meta=meta, model=model)
    conv_ro, _ = _pkg._resolve_rmsnorm_convention_and_eps(meta=meta, geom=geom, model=model)

    def _eff_vec(key: str) -> torch.Tensor:
        return _pkg.torch.tensor(named[key], dtype=_pkg.torch.float32) * norm_w

    if ob.get("v_target"):
        v = _pkg.torch.tensor(ob["v_target"], dtype=_pkg.torch.float32)
        return v / v.norm().clamp_min(1e-8)

    rc = ob.get("readout_contrast")
    if rc is not None:
        promote = [int(tid) for tid in rc["promote_token_ids"]]
        if not promote:
            raise ValueError(f"Obligation {ob.get('obligation_id')!r} has no promote token IDs")
        comp_by_row = ob.get("competitor_by_row")
        if comp_by_row is None:
            comp_by_row = rc.get("competitor_by_row")
        if comp_by_row:
            negative_counts = _pkg.Counter(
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
        else:
            negative_counts = _pkg.Counter(int(tid) for tid in (rc.get("suppress_token_ids") or []))

        required = set(promote).union(negative_counts)
        live_head = None
        if model is not None:
            try:
                live_head, _ = _pkg._get_unembedding_and_final_norm(model)
            except AttributeError:
                pass
        if live_head is not None:
            vocab_size = live_head.shape[0]
            invalid = sorted(tid for tid in required if not 0 <= tid < vocab_size)
            if invalid:
                raise ValueError(f"Obligation {ob.get('obligation_id')!r}: out-of-bounds token IDs {invalid} (vocab_size={vocab_size})")
        else:
            missing = sorted(tid for tid in required if tid < 0 or str(tid) not in named)
            if missing:
                raise ValueError(f"Obligation {ob.get('obligation_id')!r}: missing unembedding token IDs {missing}")

        def token_vec(tid):
            if str(tid) in named:
                return _eff_vec(str(tid))
            return live_head[tid].detach().float().cpu() * norm_w

        v_pos = _pkg.torch.stack([token_vec(tid) for tid in promote]).mean(dim=0)
        total = sum(negative_counts.values())
        v_neg = sum((cnt / total) * token_vec(tid) for tid, cnt in negative_counts.items()) if total else _pkg.torch.zeros_like(v_pos)
        sw = float(rc.get("suppress_weight", 0.6))
        diff = v_pos - sw * v_neg
        return _pkg.whiten_readout_vector(diff, model, d_dim, conv_ro)

    mode = ob.get("expected_mode")
    if mode in _pkg.MODE_FIRST_BPE_NAME:
        v_pos = _eff_vec(_pkg.MODE_FIRST_BPE_NAME[mode])
        mix_spec = mode_readout_mixes.get(str(mode)) or {}
        explicit_w: Dict[str, float] = mix_spec.get("explicit_neg_weights") or {}
        rest_w = float(mix_spec.get("rest_weight", 1.0))
        v_neg = _pkg.torch.zeros_like(v_pos)
        for neg_m, w_val in explicit_w.items():
            if neg_m in _pkg.MODE_FIRST_BPE_NAME and _pkg.MODE_FIRST_BPE_NAME[neg_m] in named:
                v_neg = v_neg + float(w_val) * _pkg.F.normalize(_eff_vec(_pkg.MODE_FIRST_BPE_NAME[neg_m]), dim=0) * _eff_vec(_pkg.MODE_FIRST_BPE_NAME[neg_m]).norm()
        other_rest = [
            _eff_vec(k)
            for m, k in _pkg.MODE_FIRST_BPE_NAME.items()
            if m != mode and m not in explicit_w and k in named
        ]
        if other_rest and rest_w > 0.0:
            v_neg = v_neg + rest_w * _pkg.torch.stack(other_rest, dim=0).mean(dim=0)
        diff = v_pos - v_neg
        return _pkg.whiten_readout_vector(diff, model, d_dim, conv_ro)

    raise ValueError(f"Cannot resolve readout vector for obligation {ob.get('obligation_id')!r}")
