"""Verify deployed slot banks, evaluate held-out splits and export guarded manifests."""
from __future__ import annotations

from .. import fisher_compiler as _pkg

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


def _is_hf_internal_output_capturing_hook(fn: Any) -> bool:
    mod_name = str(getattr(fn, "__module__", "") or "")
    qual_name = str(getattr(fn, "__qualname__", "") or "")
    return mod_name.startswith("transformers.") and "output_cap" in qual_name


def _count_recursive_hooks(model: nn.Module) -> int:
    total = 0
    for m in model.modules():
        for hmap in (m._forward_hooks, m._forward_pre_hooks, m._backward_hooks):
            total += sum(0 if _pkg._is_hf_internal_output_capturing_hook(fn) else 1 for fn in hmap.values())
    return total


def evaluate_slot_entries_on_rows(
    X: torch.Tensor,
    entries: Sequence[Dict[str, Any]],
    *,
    pos0_indices: Optional[Sequence[int]] = None,
) -> Dict[str, float]:
    """Evaluate all serialized columns `0..(slot_hi - slot_lo)` in both `fp32` and deployed `torch.bfloat16` (`R2-23`).

    For multi-subcone (`k >= 2`) slot unions, `gate_min` and `bf16_all_columns_gate_min` compute the exact
    per-row sub-cone union over full-entry column minima: `min_{row} max_{entry} min_{col in entry} g`.
    """
    if X is None or X.shape[0] == 0 or not entries:
        return {
            "count": 0,
            "num_columns_checked": 0,
            "gate_min": 0.0,
            "gate_mean": 0.0,
            "gate_max": 0.0,
            "write_l2_mean": 0.0,
            "write_l2_max": 0.0,
            "bf16_all_columns_gate_min": 0.0,
            "bf16_all_columns_gate_max": 0.0,
            "bf16_exact_zero_fraction": 1.0,
            "bf16_write_l2_mean": 0.0,
            "bf16_write_l2_max": 0.0,
            "pos0_gate_max": 0.0,
            "pos0_bf16_write_l2": 0.0,
        }
    with _pkg.torch.no_grad():
        x_f32 = X.float()
        x_bf16 = x_f32.to(_pkg.torch.bfloat16)
        g_cols_f32: List[torch.Tensor] = []
        g_cols_bf16: List[torch.Tensor] = []
        entry_min_f32: List[torch.Tensor] = []
        entry_min_bf16: List[torch.Tensor] = []
        silu_cols_bf16: List[torch.Tensor] = []
        dh_total_f32 = _pkg.torch.zeros_like(x_f32)
        dh_total_bf16 = _pkg.torch.zeros_like(x_f32)
        total_cols = 0

        for e in entries:
            wg = _pkg.torch.tensor(e["w_gate"], dtype=_pkg.torch.float32, device=x_f32.device)
            wu = _pkg.torch.tensor(e["w_up"], dtype=_pkg.torch.float32, device=x_f32.device)
            wd = _pkg.torch.tensor(e["w_down"], dtype=_pkg.torch.float32, device=x_f32.device)
            n_c = int(wg.shape[0])
            total_cols += n_c

            g_f = _pkg.F.linear(x_f32, wg)
            u_f = _pkg.F.linear(x_f32, wu)
            dh_total_f32 = dh_total_f32 + _pkg.F.linear(_pkg.F.silu(g_f) * u_f, wd)
            g_cols_f32.append(g_f)
            entry_min_f32.append(g_f.min(dim=1).values)

            wg_b = wg.to(_pkg.torch.bfloat16)
            wu_b = wu.to(_pkg.torch.bfloat16)
            wd_b = wd.to(_pkg.torch.bfloat16)
            g_b = _pkg.F.linear(x_bf16, wg_b)
            u_b = _pkg.F.linear(x_bf16, wu_b)
            silu_b = _pkg.F.silu(g_b)
            dh_b = _pkg.F.linear(silu_b * u_b, wd_b).float()
            dh_total_bf16 = dh_total_bf16 + dh_b
            g_b_f32 = g_b.float()
            g_cols_bf16.append(g_b_f32)
            entry_min_bf16.append(g_b_f32.min(dim=1).values)
            silu_cols_bf16.append(silu_b)

        g_mat_f32 = _pkg.torch.cat(g_cols_f32, dim=1)
        g_mat_bf16 = _pkg.torch.cat(g_cols_bf16, dim=1)
        silu_mat_bf16 = _pkg.torch.cat(silu_cols_bf16, dim=1)

        union_row_gate_f32 = _pkg.torch.stack(entry_min_f32, dim=1).max(dim=1).values
        union_row_gate_bf16 = _pkg.torch.stack(entry_min_bf16, dim=1).max(dim=1).values
        w_l2_f32 = dh_total_f32.norm(dim=-1)
        w_l2_bf16 = dh_total_bf16.norm(dim=-1)
        bf16_zero_frac = float((silu_mat_bf16 == 0).float().mean().item())

        if pos0_indices is not None:
            valid_p0 = [int(i) for i in pos0_indices if 0 <= int(i) < int(x_f32.shape[0])]
            if valid_p0:
                p0_gmax = float(g_mat_bf16[valid_p0].max().item())
                p0_wl2 = float(w_l2_bf16[valid_p0].max().item())
            else:
                p0_gmax = 0.0
                p0_wl2 = 0.0
        else:
            p0_gmax = float(g_mat_bf16[0].max().item())
            p0_wl2 = float(w_l2_bf16[0].item())

        return {
            "count": int(x_f32.shape[0]),
            "num_columns_checked": int(total_cols),
            "gate_min": float(union_row_gate_f32.min().item()),
            "gate_mean": float(union_row_gate_f32.mean().item()),
            "gate_max": float(g_mat_f32.max().item()),
            "write_l2_mean": float(w_l2_f32.mean().item()),
            "write_l2_max": float(w_l2_f32.max().item()),
            "bf16_all_columns_gate_min": float(union_row_gate_bf16.min().item()),
            "bf16_all_columns_gate_max": float(g_mat_bf16.max().item()),
            "bf16_exact_zero_fraction": bf16_zero_frac,
            "bf16_write_l2_mean": float(w_l2_bf16.mean().item()),
            "bf16_write_l2_max": float(w_l2_bf16.max().item()),
            "pos0_gate_max": p0_gmax,
            "pos0_bf16_write_l2": p0_wl2,
        }


def verify_deployed_bf16_bank_guard(
    banks_out: Dict[str, Dict[str, List[Dict[str, Any]]]],
    tensors: Dict[str, torch.Tensor],
    *,
    neg_indices_by_bank: Optional[Dict[str, Sequence[int]]] = None,
    max_neg_bf16_write_l2: Optional[float] = None,
    effective_activations_by_bank: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
    pos0_indices_by_bank: Optional[Dict[str, Sequence[int]]] = None,
    indexed_layers: Optional[set[str]] = None,
    synthetic_guard_rows: Optional[Dict[str, torch.Tensor]] = None,
    permanent_static: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    model: Optional[nn.Module] = None,
    probe_token_ids: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Run full-column `torch.bfloat16` SwiGLU guard across all compiled `(bank, layer)` entries (`R2-23`).

    `unhooked_forward_verified` is ONLY stamped `True` when `model` and non-empty `probe_token_ids` are provided
    and `banks_out` is genuinely mounted via `CartridgeBankMounter` and executed with `0` PyTorch hooks.
    """
    bank_receipts: Dict[str, Dict[str, Any]] = {}
    if synthetic_guard_rows:
        tensors = {**tensors, **synthetic_guard_rows}
    total_cols_checked = 0
    all_entries_flat: List[Dict[str, Any]] = []
    ceiling = None if max_neg_bf16_write_l2 is None else float(max_neg_bf16_write_l2)
    if ceiling is not None and not (math.isfinite(ceiling) and ceiling >= 0.0):
        bank, layer = next(((bank, layer) for bank, layers in (banks_out or {}).items()
                            for layer in layers), (None, None))
        raise ValueError(f"Deployed bf16 guard bank={bank!r} layer={layer}: invalid max_neg_bf16_write_l2={ceiling}")

    def check_stats(stats, context):
        for metric, value in stats.items():
            if not math.isfinite(value):
                raise ValueError(f"Deployed bf16 guard {context}: non-finite {metric}={value}")

    deployed = dict(banks_out or {})
    if permanent_static:
        if deployed:
            raise ValueError('Static fusion guard expects only permanent_static slots')
        deployed['Base'] = permanent_static
    for bank_name, layer_map in sorted(deployed.items()):
        bank_receipts[bank_name] = {}
        eff_layer_map = (effective_activations_by_bank or {}).get(bank_name) or {}
        p0_bank_seq = (pos0_indices_by_bank or {}).get(bank_name) if pos0_indices_by_bank is not None else None
        for l_str, entries in sorted((layer_map or {}).items()):
            if not entries:
                continue
            context = f"bank={bank_name!r} layer={l_str}"
            all_entries_flat.extend(entries)
            if l_str in eff_layer_map:
                X_layer = eff_layer_map[l_str]
            elif f"activations.{l_str}" in tensors:
                X_layer = tensors[f"activations.{l_str}"]
            else:
                continue
            valid_p0 = (
                [int(i) for i in p0_bank_seq if 0 <= int(i) < int(X_layer.shape[0])]
                if p0_bank_seq is not None and (indexed_layers is None or l_str in indexed_layers)
                else None
            )
            all_stats = _pkg.evaluate_slot_entries_on_rows(X_layer, entries, pos0_indices=valid_p0)
            check_stats(all_stats, context)
            total_cols_checked += int(all_stats["num_columns_checked"])
            cell: Dict[str, Any] = {
                "all_rows": all_stats,
                "pos0_checked": bool(valid_p0),
                "negative_rows_checked": 0,
            }
            negative_batches = {}
            if neg_indices_by_bank and bank_name in neg_indices_by_bank and (indexed_layers is None or l_str in indexed_layers):
                neg_idx = [int(i) for i in neg_indices_by_bank[bank_name] if 0 <= int(i) < int(X_layer.shape[0])]
                if neg_idx:
                    negative_batches['neg_rows'] = X_layer[neg_idx], entries
            prefix = f'negative_rows.{bank_name}.{l_str}'
            synthetic_negatives = tensors.get(prefix)
            if synthetic_negatives is not None:
                negative_batches['synthetic_neg_rows'] = synthetic_negatives, entries
            scoped_rows = {key[len(prefix) + 1:]: value for key, value in tensors.items() if key.startswith(prefix + '.')}
            if ceiling is not None and not permanent_static:
                missing = {entry['guard_organ'] for entry in entries if 'guard_organ' in entry} - scoped_rows.keys()
                if missing:
                    raise ValueError(f'{context}: missing scoped negative rows for {sorted(missing)}')
            for organ, negatives in scoped_rows.items():
                organ_entries = [entry for entry in entries if entry.get('guard_organ') == organ]
                if not organ_entries or not len(negatives):
                    raise ValueError(f'{context}: missing entries or negative rows for {organ}')
                negative_batches[organ] = negatives, organ_entries
            for source, (negatives, checked_entries) in negative_batches.items():
                neg_stats = _pkg.evaluate_slot_entries_on_rows(negatives, checked_entries)
                check_stats(neg_stats, context)
                cell[source] = neg_stats
                cell['negative_rows_checked'] += int(neg_stats['count'])
                if ceiling is not None and neg_stats['bf16_write_l2_max'] > ceiling:
                    raise ValueError(f"Deployed bf16 guard leak on {context} ({source}): "
                                     f"bf16_write_l2_max={neg_stats['bf16_write_l2_max']:.6f} > {ceiling:.6f}")
            bank_receipts[bank_name][l_str] = cell

    unhooked_forward_verified = False
    hook_count_after = 0
    if model is not None:
        hook_count_before = _pkg._count_recursive_hooks(model)
        if hook_count_before != 0:
            raise RuntimeError(f"Expected 0 hooks before unhooked deployed bf16 check, found {hook_count_before}")
        if probe_token_ids and len(probe_token_ids) > 0 and all_entries_flat:
            dev = next(model.parameters()).device
            ids_t = _pkg.torch.tensor([[int(t) for t in probe_token_ids]], dtype=_pkg.torch.long, device=dev)
            lm_layers = _pkg._get_layers(model)
            base_m_live = int(lm_layers[0].mlp.gate_proj.weight.shape[0])
            max_slot_hi_live = max(int(e["slot_hi"]) for e in all_entries_flat)
            widened_live = max(2, max_slot_hi_live - base_m_live)
            temp_cart = {
                "base_intermediate_size": base_m_live,
                "widened_slots": widened_live,
                "banks": banks_out,
                "permanent_static": permanent_static or {},
            }
            with _pkg.torch.no_grad(), _pkg.CartridgeBankMounter(model, temp_cart) as mounter:
                mounter.mount("Base")
                if _pkg._count_recursive_hooks(model) != 0:
                    raise RuntimeError("CartridgeBankMounter('Base') registered unexpected PyTorch hooks")
                base_out = model(input_ids=ids_t, use_cache=False)
                if not bool(_pkg.torch.isfinite(base_out.logits).all().item()):
                    raise ValueError("Non-finite logits during unhooked Base forward check")
                base_pos0_logits = base_out.logits[0, 0].detach().float()
                for bank_name, layer_map in sorted((banks_out or {}).items()):
                    if not any(layer_map.values()):
                        continue
                    mounter.mount(bank_name)
                    if _pkg._count_recursive_hooks(model) != 0:
                        raise RuntimeError(f"CartridgeBankMounter({bank_name!r}) registered unexpected PyTorch hooks")
                    bank_out = model(input_ids=ids_t, use_cache=False)
                    if not bool(_pkg.torch.isfinite(bank_out.logits).all().item()):
                        raise ValueError(
                            f"Non-finite logits during mounted unhooked bf16 check on bank={bank_name!r}"
                        )
                    p0_logit_linf = float(
                        (bank_out.logits[0, 0].detach().float() - base_pos0_logits).abs().max().item()
                    )
                    for cell in bank_receipts.get(bank_name, {}).values():
                        cell["pos0_live_logit_max_diff"] = p0_logit_linf
                        cell["pos0_checked"] = True
            hook_count_after = _pkg._count_recursive_hooks(model)
            if hook_count_after != 0:
                raise RuntimeError(f"Lingering hooks after deployed bf16 check: {hook_count_after}")
            unhooked_forward_verified = True
        else:
            hook_count_after = _pkg._count_recursive_hooks(model)
            if hook_count_after != 0:
                raise RuntimeError(f"Lingering hooks after deployed bf16 check: {hook_count_after}")

    return {
        "dtype": "bfloat16",
        "total_columns_checked": int(total_cols_checked),
        "total_negative_rows_checked": sum(cell["negative_rows_checked"] for layers in bank_receipts.values() for cell in layers.values()),
        "unhooked_forward_verified": unhooked_forward_verified,
        "recursive_hook_count_after": int(hook_count_after),
        "banks": bank_receipts,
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
        _pkg._try_peek_sql_circuit_plan(meta.get("lowered_circuit_plan"))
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
            return _pkg.torch.tensor(raw_sec, dtype=_pkg.torch.float32)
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
            with _pkg.torch.no_grad():
                dh_total = _pkg.torch.zeros_like(R_dst, dtype=_pkg.torch.float32)
                applied_any = False
                for aux_l, ents_aux in aux_layer_entries:
                    X_aux = _lookup_tensor(f"activations.{aux_l}", "activations", str(aux_l))
                    if X_aux is None or X_aux.shape != X_all.shape:
                        continue
                    wg_a = _pkg.torch.cat([_pkg.torch.tensor(e["w_gate"], dtype=_pkg.torch.float32) for e in ents_aux], dim=0)
                    wu_a = _pkg.torch.cat([_pkg.torch.tensor(e["w_up"], dtype=_pkg.torch.float32) for e in ents_aux], dim=0)
                    wd_a = _pkg.torch.cat([_pkg.torch.tensor(e["w_down"], dtype=_pkg.torch.float32) for e in ents_aux], dim=1)
                    for ch_lo in range(0, n_rows, 16384):
                        ch_hi = min(n_rows, ch_lo + 16384)
                        xa_ch = X_aux[ch_lo:ch_hi].float()
                        dh_total[ch_lo:ch_hi] += (_pkg.F.silu(xa_ch @ wg_a.T) * (xa_ch @ wu_a.T)) @ wd_a.T
                    applied_any = True
                if applied_any:
                    _, eval_eps = _pkg._resolve_rmsnorm_convention_and_eps(meta=meta, geom=geom, model=model)
                    gamma_dst = _pkg._resolve_gamma_dst(meta, target_layer, d, model=model)
                    eff_chunks: List[torch.Tensor] = []
                    for ch_lo in range(0, n_rows, 16384):
                        ch_hi = min(n_rows, ch_lo + 16384)
                        h_ch = R_dst[ch_lo:ch_hi].float() + dh_total[ch_lo:ch_hi]
                        rms_ch = h_ch.pow(2).mean(dim=-1, keepdim=True).add(eval_eps).sqrt()
                        eff_chunks.append((h_ch / rms_ch) * gamma_dst.unsqueeze(0))
                    X_orient_eval = _pkg.torch.cat(eff_chunks, dim=0)

    def _safe_readout(ob_item: Dict[str, Any]) -> Optional[torch.Tensor]:
        try:
            return _pkg.resolve_obligation_readout_unit(
                ob_item,
                geom,
                mode_readout_mixes,
                traj_ids=traj_ids,
                fit_trajs=fit_ref_trajs if fit_ref_trajs else None,
                meta=meta,
                model=model,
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
                _pkg.F.normalize(_pkg.torch.tensor(e["w_down"], dtype=_pkg.torch.float32).sum(dim=1), dim=0)
                for e in entries_sorted
            ]
            d_obs = [_safe_readout(ob) for ob in bank_obs]

            runs: List[List[Dict[str, Any]]] = []
            run_wds: List[torch.Tensor] = []
            for e, w_u in zip(entries_sorted, wd_units):
                if not runs or float(_pkg.torch.dot(w_u, run_wds[-1]).item()) < 0.9999:
                    runs.append([e])
                    run_wds.append(w_u)
                else:
                    runs[-1].append(e)

            if len(runs) == len(bank_obs) and all(
                d_ob is None or float(_pkg.torch.dot(r_w, d_ob).item()) > 0.20
                for r_w, d_ob in zip(run_wds, d_obs)
            ):
                for ob, r_ents in zip(bank_obs, runs):
                    matched_by_ob[ob["obligation_id"]] = r_ents
            else:
                E_cnt, M_cnt = len(entries_sorted), len(bank_obs)
                score_mat = _pkg.torch.full((E_cnt, M_cnt), -1e9, dtype=_pkg.torch.float64)
                wgs = [_pkg.torch.tensor(e["w_gate"], dtype=_pkg.torch.float32)[0] for e in entries_sorted]
                wus = [
                    _pkg.F.normalize(_pkg.torch.tensor(e["w_up"], dtype=_pkg.torch.float32)[0], dim=0)
                    for e in entries_sorted
                ]
                for k_idx, (ob, d_ob) in enumerate(zip(bank_obs, d_obs)):
                    ref_rows = [
                        r for r in ob.get("positive_prompt_indices", [])
                        if not fit_ref_trajs or traj_ids[r] in fit_ref_trajs
                    ] or list(ob.get("positive_prompt_indices", []))
                    X_ref = X_layer[ref_rows].float() if ref_rows else None
                    X_ref_n = _pkg.F.normalize(X_ref, dim=-1) if (X_ref is not None and X_ref.shape[0] > 0) else None
                    for i_idx in range(E_cnt):
                        cos_w = float(_pkg.torch.dot(wd_units[i_idx], d_ob).item()) if d_ob is not None else 1.0
                        if d_ob is not None and cos_w <= 0.20:
                            continue
                        sc = 10.0 * cos_w
                        if X_ref is not None and X_ref.shape[0] > 0:
                            sc += float((X_ref @ wgs[i_idx]).max().item())
                            if X_ref_n is not None:
                                sc += 2.0 * float((X_ref_n @ wus[i_idx]).max().item())
                        score_mat[i_idx, k_idx] = sc

                if E_cnt >= M_cnt:
                    dp = _pkg.torch.full((E_cnt, M_cnt), -1e18, dtype=_pkg.torch.float64)
                    parent = _pkg.torch.zeros((E_cnt, M_cnt), dtype=_pkg.torch.long)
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
                "guard_pos": _pkg.evaluate_slot_entries_on_rows(
                    X_layer[g_pos_idx] if g_pos_idx else _pkg.torch.zeros((0, d)), matched
                ),
                "guard_neg": _pkg.evaluate_slot_entries_on_rows(
                    X_layer[g_neg_idx] if g_neg_idx else _pkg.torch.zeros((0, d)), matched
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
    x = _pkg.np.arange(len(rules), dtype=float)
    width = 0.26

    fig, axes = _pkg.plt.subplots(3, 1, figsize=(15.5, 11.5), dpi=150, constrained_layout=True)

    ax = axes[0]
    c_gmin = [conic_guard_diag.get(r, {}).get("guard_pos", {}).get("gate_min", _pkg.np.nan) for r in rules]
    np_gmin = [fisher_no_pair_diag.get(r, {}).get("guard_pos", {}).get("gate_min", _pkg.np.nan) for r in rules]
    fp_gmin = [fisher_pair_diag.get(r, {}).get("guard_pos", {}).get("gate_min", _pkg.np.nan) for r in rules]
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
    c_nmax = [conic_guard_diag.get(r, {}).get("guard_neg", {}).get("gate_max", _pkg.np.nan) for r in rules]
    np_nmax = [fisher_no_pair_diag.get(r, {}).get("guard_neg", {}).get("gate_max", _pkg.np.nan) for r in rules]
    fp_nmax = [fisher_pair_diag.get(r, {}).get("guard_neg", {}).get("gate_max", _pkg.np.nan) for r in rules]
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

    out_p = _pkg.Path(out_png_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=150)
    _pkg.plt.close(fig)
    return out_p


class _SolveManifest:
    def export(self, *, retain_guard_inputs=False):
        orient_pos_fit_all = {
            int(i)
            for ob in self.orient_obs
            for i in ob.get("positive_prompt_indices", [])
            if self.fit_trajs is None or self.traj_ids[int(i)] in self.fit_trajs
        }
        orient_bg_fit_all = sorted(
            {
                int(i)
                for ob in self.orient_obs
                for i in ob.get("background_prompt_indices", [])
                if self.fit_trajs is None or self.traj_ids[int(i)] in self.fit_trajs
            }
            - orient_pos_fit_all
        )
        neg_indices_by_bank_compile, pos0_indices_by_bank_compile = _pkg.collect_pure_bank_guard_negatives(
            self,
            orient_bg_fit_all,
        )

        eff_neg_ceiling = (
            float(self.max_neg_bf16_write_l2)
            if self.max_neg_bf16_write_l2 is not None
            else 0.65 * max(1.0, float(self.eff_scale), float(self.eff_aux_scale))
        )
        resolved_probe_ids: Optional[List[int]] = None
        if self.probe_token_ids is not None:
            resolved_probe_ids = [int(t) for t in self.probe_token_ids]
        elif self.model is not None:
            lang_cfg_m = _pkg._resolve_language_config(self.model)
            v_sz = int(getattr(lang_cfg_m, "vocab_size", 0) or 16)
            if self.tokenizer is not None and hasattr(self.tokenizer, "encode"):
                try:
                    probe_txt = (
                        "<|im_start|>user\nInspect schema.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n[MODE:"
                        if _pkg._is_post_think_capture(self.meta)
                        else "<|im_start|>user\nInspect schema.<|im_end|>\n<|im_start|>assistant\n<think>\n[MODE:"
                    )
                    enc_p = self.tokenizer.encode(probe_txt, add_special_tokens=False)
                    if enc_p:
                        resolved_probe_ids = [int(t) % max(1, v_sz) for t in enc_p[:16]]
                except Exception:
                    resolved_probe_ids = None
            if not resolved_probe_ids:
                row_tids = self.meta.get("capture_row_token_ids") or self.meta.get("row_token_ids") or []
                cand_tids = [int(t) for t in row_tids[:8] if 0 <= int(t) < v_sz]
                resolved_probe_ids = cand_tids if cand_tids else [min(1, v_sz - 1), min(2, v_sz - 1), min(3, v_sz - 1)]

        guard_inputs = dict(
            synthetic_guard_rows=self.synthetic_guard_rows,
            neg_indices_by_bank=neg_indices_by_bank_compile,
            max_neg_bf16_write_l2=eff_neg_ceiling,
            pos0_indices_by_bank=pos0_indices_by_bank_compile,
            indexed_layers={key.split('.', 1)[1] for key in self.tensors if key.startswith('activations.')},
        )
        bf16_guard_receipt = _pkg.verify_deployed_bf16_bank_guard(
            self.banks_out, self.tensors, model=self.model, probe_token_ids=resolved_probe_ids,
            effective_activations_by_bank={'OrientTrunk': {str(self.layer): self.X_all_eff}}, **guard_inputs,
        )

        manifest_header: Dict[str, Any] = {
            "model_family": self.meta["model_family"],
            "checkpoint_revision": self.meta.get("checkpoint_revision"),
            "capture_sha256": self.capture_sha256,
            "rmsnorm_convention": self.rmsnorm_conv,
            "rms_norm_eps": self.rms_norm_eps,
            "sidecar_bytes_sha256": self.opened_sidecar_sha,
            "bf16_guard_receipt": {
                "dtype": bf16_guard_receipt["dtype"],
                "total_columns_checked": bf16_guard_receipt["total_columns_checked"],
                "total_negative_rows_checked": bf16_guard_receipt["total_negative_rows_checked"],
                "unhooked_forward_verified": bf16_guard_receipt["unhooked_forward_verified"],
                "recursive_hook_count_after": bf16_guard_receipt["recursive_hook_count_after"],
            },
        }

        manifest: Dict[str, Any] = {
            "header": manifest_header,
            "model_id": self.meta["model_family"],
            "base_intermediate_size": self.base_m,
            "widened_slots": self.widened_cap,
            "banks": self.banks_out,
        }

        if self.out_cartridge_path is not None:
            out_p = _pkg.Path(self.out_cartridge_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(_pkg.json.dumps(manifest), encoding="utf-8")

        return {
            "manifest": manifest,
            **({'guard_inputs': dict(guard_inputs, auxiliary_projection=(str(self.aux_layer), str(self.layer),
                                      self.gamma_l22_cpu, self.rms_norm_eps))} if retain_guard_inputs else {}),
            "bf16_guard_receipt": bf16_guard_receipt,
            "sidecar_bytes_sha256": self.opened_sidecar_sha,
            "scale_tier": self.plan.get("scale_tier"),
            "width_scale": self.width_scale,
            "diagnostics": self.rule_diagnostics,
            "coaxial_l15_metrics": self.coaxial_metrics,
            "bridge_fitted": bool(self.carrier_by_rule),
            "orient_slots_used": self.orient_slot_cursor - self.base_m,
            "n_trajectories": max(self.traj_ids) + 1 if self.traj_ids else 0,
            "n_stage_pairs_whitened": self.n_stage_pairs,
            "sibling_pair_whitening": self.sibling_pair_diagnostics,
            **({"oracle_fit_support": self.oracle_fit_report} if self.oracle_fit_report is not None else {}),
        }
