"""Qwen3 / Qwen3.5 (`Gated-DeltaNet + Full-GQA`) `ArchAdapter` with zero-`lm_head` capture & multi-shard export."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from contextlib import ExitStack
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
from typing import Any

import torch

from worker_common.banks import validate_mlp_bundle_tensors
from worker_common.qwen_mlp import ProjectionRows, SlotProjection, StaticBankRouting, physical_bank_projections

from ..optics import PlacementSpec, ResidencyGrade, StageBand
from ..tape import SiteCoord
from .base import (
    ArchAdapter,
    CapturedCursorPoint,
    CursorCaptureQuery,
    FittedSlotBlock,
    ModelGeometry,
    StaticWeightEdit,
    eval_swiglu_activation,
)

QWEN35_NATURAL_VOCAB_LIMIT: int = 248_077


def _unwrap_qwen_backbone(model: Any) -> tuple[Any, Any, Any]:
    try:
        from worker_common.checkpoint.loading import unwrap_text_backbone

        backbone = unwrap_text_backbone(model)
    except Exception:
        backbone = None
    if backbone is None or not hasattr(backbone, "layers"):
        if hasattr(model, "model") and hasattr(model.model, "layers"):
            backbone = model.model
        elif hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
            backbone = model.model.language_model
        elif hasattr(model, "language_model") and hasattr(model.language_model, "model"):
            backbone = model.language_model.model
        else:
            backbone = model
    layers = backbone.layers
    final_norm = getattr(backbone, "norm", None)
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None and hasattr(model, "language_model"):
        lm_head = getattr(model.language_model, "lm_head", None)
    if lm_head is None:
        raise ValueError("Unable to locate lm_head on Qwen model")
    return backbone, layers, (final_norm, lm_head)


def _detect_rmsnorm_convention(norm_mod: Any, model_id: str) -> tuple[str, float]:
    eps = float(getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", 1e-6)))
    cls_name = type(norm_mod).__name__.lower() if norm_mod is not None else ""
    mid = model_id.lower()
    if "qwen3_5" in cls_name or "qwen3.5" in mid or "qwen3_5" in mid:
        return "one_plus_offset", eps
    return "direct_weight", eps


def _norm_scale_vec(norm_mod: Any, convention: str, d_model: int) -> torch.Tensor:
    if norm_mod is None or getattr(norm_mod, "weight", None) is None:
        return torch.ones(d_model, dtype=torch.float32)
    w = norm_mod.weight.detach().float().cpu().reshape(-1)
    return (1.0 + w).clamp_min(1e-4) if convention == "one_plus_offset" else w


def _extract_backbone_hidden_state(out: Any, d_model: int) -> torch.Tensor | None:
    if isinstance(out, torch.Tensor):
        return out if (out.ndim == 3 and int(out.shape[-1]) == d_model) else None
    lhs = getattr(out, "last_hidden_state", None)
    if isinstance(lhs, torch.Tensor) and lhs.ndim == 3 and int(lhs.shape[-1]) == d_model:
        return lhs
    if isinstance(out, (tuple, list)) and len(out) > 0 and isinstance(out[0], torch.Tensor):
        t0 = out[0]
        if t0.ndim == 3 and int(t0.shape[-1]) == d_model:
            return t0
    return None


def _resolve_attention_topology(model: Any, layers: Any) -> tuple[tuple[str, ...], int | None, int | None, int | None]:
    layer_kinds = tuple("full_attention" if hasattr(layer, "self_attn") else "linear_attention" for layer in layers)
    cfg = getattr(model, "config", None)
    tcfg = getattr(cfg, "text_config", None) or getattr(cfg, "language_config", None) or cfg
    attn_mod = next((layer.self_attn for layer in layers if hasattr(layer, "self_attn")), None)
    head_dim: int | None = None
    num_q_heads: int | None = None
    num_kv_heads: int | None = None

    if attn_mod is not None:
        o_cols = (
            int(attn_mod.o_proj.weight.shape[1])
            if getattr(getattr(attn_mod, "o_proj", None), "weight", None) is not None
            else 0
        )
        k_rows = (
            int(attn_mod.k_proj.weight.shape[0])
            if getattr(getattr(attn_mod, "k_proj", None), "weight", None) is not None
            else 0
        )
        for norm_attr in ("q_norm", "k_norm"):
            nw = getattr(getattr(attn_mod, norm_attr, None), "weight", None)
            if isinstance(nw, torch.Tensor) and int(nw.numel()) > 0:
                head_dim = int(nw.numel())
                break
        if head_dim is None:
            for cand in (
                getattr(attn_mod, "head_dim", None),
                getattr(tcfg, "head_dim", None) if tcfg is not None else None,
            ):
                if isinstance(cand, int) and not isinstance(cand, bool) and cand > 0:
                    head_dim = int(cand)
                    break
        if head_dim is None and o_cols > 0:
            for nh_cand in (
                getattr(attn_mod, "num_attention_heads", None),
                getattr(attn_mod, "num_heads", None),
                getattr(tcfg, "num_attention_heads", None) if tcfg is not None else None,
            ):
                if isinstance(nh_cand, int) and not isinstance(nh_cand, bool) and nh_cand > 0 and o_cols % nh_cand == 0:
                    head_dim = o_cols // nh_cand
                    break
        if head_dim is None and k_rows > 0:
            for nkv_cand in (
                getattr(attn_mod, "num_key_value_heads", None),
                getattr(tcfg, "num_key_value_heads", None) if tcfg is not None else None,
            ):
                if isinstance(nkv_cand, int) and not isinstance(nkv_cand, bool) and nkv_cand > 0 and k_rows % nkv_cand == 0:
                    head_dim = k_rows // nkv_cand
                    break
        if head_dim is not None and head_dim > 0:
            if o_cols > 0 and o_cols % head_dim == 0:
                num_q_heads = o_cols // head_dim
            if k_rows > 0 and k_rows % head_dim == 0:
                num_kv_heads = k_rows // head_dim

    if tcfg is not None:
        raw_hd = getattr(tcfg, "head_dim", None)
        if head_dim is None and isinstance(raw_hd, int) and not isinstance(raw_hd, bool) and raw_hd > 0:
            head_dim = int(raw_hd)
        raw_nh = getattr(tcfg, "num_attention_heads", None)
        if num_q_heads is None and isinstance(raw_nh, int) and not isinstance(raw_nh, bool) and raw_nh > 0:
            num_q_heads = int(raw_nh)
        raw_nkv = getattr(tcfg, "num_key_value_heads", None)
        if num_kv_heads is None and isinstance(raw_nkv, int) and not isinstance(raw_nkv, bool) and raw_nkv > 0:
            num_kv_heads = int(raw_nkv)

    return layer_kinds, head_dim, num_q_heads, num_kv_heads


def _build_route_grid(
    batch_banks: Sequence[tuple[tuple[str, int], ...]],
    max_len: int,
    bank_to_route_id: dict[str, int],
) -> torch.Tensor:
    routes = torch.zeros((len(batch_banks), max_len), dtype=torch.long)
    for row_i, spans in enumerate(batch_banks):
        pos = 0
        for bank_name, length in spans:
            rid = bank_to_route_id.get(bank_name, 0)
            end = min(max_len, pos + int(length))
            if rid != 0 and end > pos:
                routes[row_i, pos:end] = rid
            pos = end
    return routes


class QwenArchAdapter(ArchAdapter):
    """Concrete `ArchAdapter` for `Qwen3.5-{0.8B, 2B, 4B, 9B}` (`Post` and `-Base`) & `Qwen3`."""

    def family_name(self) -> str:
        return "qwen_hybrid"

    @torch.no_grad()
    def inspect_geometry(
        self,
        model: Any,
        tokenizer: Any,
        model_id: str,
        *,
        top_k_wu: int = 192,
        checkpoint_dir: Path | None = None,
    ) -> ModelGeometry:
        _, layers, (final_norm, lm_head) = _unwrap_qwen_backbone(model)
        num_layers = len(layers)
        gate_w = layers[0].mlp.gate_proj.weight
        base_m, d_model = int(gate_w.shape[0]), int(gate_w.shape[1])
        conv, eps = _detect_rmsnorm_convention(layers[0].post_attention_layernorm, model_id)
        final_scale = _norm_scale_vec(final_norm, conv, d_model)
        w_u = lm_head.weight.detach().float().cpu()
        vocab_size = int(w_u.shape[0])
        dtype_name = str(gate_w.dtype).removeprefix("torch.")

        nat_limit = vocab_size
        if "qwen3.5" in model_id.lower() or "qwen3_5" in model_id.lower():
            nat_limit = min(vocab_size, QWEN35_NATURAL_VOCAB_LIMIT)
        elif tokenizer is not None and hasattr(tokenizer, "__len__"):
            nat_limit = min(vocab_size, max(1, len(tokenizer)))

        # Exact full-vocabulary `[d_model, d_model]` Gram `eigh` excluding dead padded tail rows (`< 30 ms`).
        eff_wu = (w_u[:nat_limit] * final_scale.unsqueeze(0)).to(dtype=torch.float64)
        gram = eff_wu.T @ eff_wu
        eigvals, eigvecs = torch.linalg.eigh(gram)
        k_keep = min(int(top_k_wu), d_model, max(2, d_model // 3))
        top_vals = eigvals[-k_keep:].flip(0)
        top_vecs = eigvecs[:, -k_keep:].flip(1).T.contiguous()
        if top_vals.numel() > 0 and float(top_vals[0].item()) > 0.0:
            w_u_top = top_vecs[top_vals > (1e-14 * float(top_vals[0].item()))].contiguous()
        else:
            w_u_top = torch.zeros((0, d_model), dtype=torch.float64)

        layer_kinds, head_dim, num_q_heads, num_kv_heads = _resolve_attention_topology(model, layers)

        return ModelGeometry(
            model_id=model_id,
            family=self.family_name(),
            d_model=d_model,
            base_intermediate_size=base_m,
            num_layers=num_layers,
            total_visits=num_layers,
            vocab_size=vocab_size,
            compute_dtype=dtype_name,
            rmsnorm_convention=conv,
            rms_norm_eps=eps,
            w_u=w_u,
            final_norm_scale=final_scale,
            w_u_top_basis=w_u_top,
            natural_vocab_limit=nat_limit,
            checkpoint_dir=checkpoint_dir,
            layer_attention_kinds=layer_kinds,
            head_dim=head_dim,
            num_attention_heads=num_q_heads,
            num_key_value_heads=num_kv_heads,
        )

    def candidate_sites(self, geom: ModelGeometry, band: StageBand) -> tuple[SiteCoord, ...]:
        n = geom.num_layers
        if band is StageBand.EARLY:
            idxs = sorted({max(1, n // 6), max(2, n // 4)})
        elif band is StageBand.MID_SENSOR:
            idxs = sorted({max(2, int(round(0.45 * n))), max(3, int(round(0.58 * n))), max(4, int(round(0.67 * n)))})
        elif band is StageBand.FINAL_CODA:
            idxs = [max(0, n - 1)]
        else:
            idxs = sorted({max(2, int(round(0.75 * n))), max(2, int(round(0.84 * n))), max(2, n - 2)})
        return tuple(SiteCoord(layer=min(n - 1, i)) for i in idxs)

    def visit_step_index(self, geom: ModelGeometry, plc: PlacementSpec) -> int:
        if isinstance(plc, SiteCoord):
            return plc.layer
        cands = self.candidate_sites(geom, plc)
        return cands[0].layer if cands else 0

    def diode_targets(self, geom: ModelGeometry) -> tuple[float, float, float]:
        del geom
        return (4.2, -8.0, -2.0)

    def eval_gated_activation(
        self,
        geom: ModelGeometry,
        gate_pre: torch.Tensor,
        up_pre: torch.Tensor,
    ) -> torch.Tensor:
        return eval_swiglu_activation(gate_pre, up_pre, gate_softcap=geom.gate_softcap, up_softcap=geom.up_softcap)

    def forbidden_write_basis(
        self,
        geom: ModelGeometry,
        site: SiteCoord,
        x_pos: torch.Tensor | None = None,
        *,
        residency: ResidencyGrade = ResidencyGrade.DYNAMIC_CARTRIDGE,
    ) -> torch.Tensor:
        del site, x_pos, residency
        return geom.w_u_top_basis

    @torch.no_grad()
    def capture_site_activations(
        self,
        model: Any,
        geom: ModelGeometry,
        sequences: Sequence[tuple[int, ...]],
        sequence_banks: Sequence[tuple[tuple[str, int], ...]],
        queries: Sequence[CursorCaptureQuery],
        mounted_blocks: Sequence[FittedSlotBlock] = (),
        *,
        batch_size: int = 16,
    ) -> dict[tuple[int, int, str], CapturedCursorPoint]:
        if not queries or not sequences:
            return {}
        backbone, layers, (final_norm, _) = _unwrap_qwen_backbone(model)
        dev = next(model.parameters()).device
        m_dtype = layers[0].mlp.gate_proj.weight.dtype

        queries_by_seq: dict[int, list[CursorCaptureQuery]] = defaultdict(list)
        wanted_layers: set[int] = set()
        for q in queries:
            queries_by_seq[q.seq_idx].append(q)
            wanted_layers.add(q.site.layer)

        # Sort descending by sequence length so similar-length prefixes batch tightly with minimal padding.
        active_seq_indices = sorted(queries_by_seq.keys(), key=lambda s: len(sequences[s]), reverse=True)
        eff_batch = int(batch_size)
        if dev.type == "cuda" and torch.cuda.is_available():
            if torch.cuda.get_device_properties(dev).total_memory < 20 * (1024**3):
                eff_batch = min(eff_batch, 8)

        results: dict[tuple[int, int, str], CapturedCursorPoint] = {}
        last_heartbeat = time.monotonic()

        with ExitStack() as mount_stack:
            bank_to_route_id: dict[str, int] = {}
            layer_bank_specs: dict[int, list[tuple[int, list[SlotProjection]]]] = defaultdict(list)
            if mounted_blocks:
                max_slot = max([geom.base_intermediate_size, *(b.slot_hi for b in mounted_blocks)])
                touched_layers = sorted({b.site.layer for b in mounted_blocks})
                for l_idx in touched_layers:
                    mlp = layers[l_idx].mlp
                    cur_m = int(mlp.gate_proj.weight.shape[0])
                    if max_slot > cur_m:
                        pad_m = max_slot - cur_m
                        old_g, old_u, old_d = (
                            mlp.gate_proj.weight.data,
                            mlp.up_proj.weight.data,
                            mlp.down_proj.weight.data,
                        )
                        mount_stack.callback(setattr, mlp.gate_proj.weight, "data", old_g)
                        mount_stack.callback(setattr, mlp.up_proj.weight, "data", old_u)
                        mount_stack.callback(setattr, mlp.down_proj.weight, "data", old_d)
                        mlp.gate_proj.weight.data = torch.cat(
                            [old_g, torch.zeros((pad_m, geom.d_model), device=dev, dtype=m_dtype)], dim=0
                        )
                        mlp.up_proj.weight.data = torch.cat(
                            [old_u, torch.zeros((pad_m, geom.d_model), device=dev, dtype=m_dtype)], dim=0
                        )
                        mlp.down_proj.weight.data = torch.cat(
                            [old_d, torch.zeros((geom.d_model, pad_m), device=dev, dtype=m_dtype)], dim=1
                        )

                for blk in mounted_blocks:
                    mlp = layers[blk.site.layer].mlp
                    sl = slice(blk.slot_lo, blk.slot_hi)
                    g_t = blk.w_gate.to(device=dev, dtype=m_dtype)
                    u_t = blk.w_up.to(device=dev, dtype=m_dtype)
                    d_t = blk.w_down.to(device=dev, dtype=m_dtype)
                    if blk.residency is ResidencyGrade.STATIC_TRUNK:
                        mlp.gate_proj.weight.data[sl].copy_(g_t)
                        mlp.up_proj.weight.data[sl].copy_(u_t)
                        mlp.down_proj.weight.data[:, sl].copy_(d_t)
                    else:
                        rid = bank_to_route_id.setdefault(blk.bank, len(bank_to_route_id) + 1)
                        proj = SlotProjection(sl, ProjectionRows(g_t, u_t, d_t))
                        layer_bank_specs[blk.site.layer].append((rid, [proj]))

            cursor = 0
            oom_cap = max(1, eff_batch)
            while cursor < len(active_seq_indices):
                cand_slice = active_seq_indices[cursor : cursor + oom_cap]
                t_max_cand = max(len(sequences[s]) for s in cand_slice)
                step_chunk = oom_cap
                if dev.type == "cuda" and torch.cuda.is_available():
                    total_vram = torch.cuda.get_device_properties(dev).total_memory
                    tok_budget = 12288 if total_vram < 20 * (1024**3) else 32768
                    step_chunk = min(oom_cap, max(1, tok_budget // max(1, t_max_cand)))
                batch_ids = active_seq_indices[cursor : cursor + step_chunk]
                max_len = max(len(sequences[s]) for s in batch_ids)
                min_len = min(len(sequences[s]) for s in batch_ids)
                input_ids = torch.zeros((len(batch_ids), max_len), dtype=torch.long, device=dev)
                attn_mask = (
                    None
                    if min_len == max_len
                    else torch.zeros((len(batch_ids), max_len), dtype=torch.long, device=dev)
                )
                for b_i, s_idx in enumerate(batch_ids):
                    seq = sequences[s_idx]
                    input_ids[b_i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
                    if attn_mask is not None:
                        attn_mask[b_i, : len(seq)] = 1

                # Pre-index per-layer `(b_i, s_idx, token_pos, wire_key)` so hooks slice immediately and free `[B, T, D]`.
                layer_targets: dict[int, list[tuple[int, int, int, str]]] = defaultdict(list)
                final_targets: list[tuple[int, int, int]] = []
                seen_final: set[tuple[int, int]] = set()
                for b_i, s_idx in enumerate(batch_ids):
                    for q in queries_by_seq[s_idx]:
                        layer_targets[q.site.layer].append((b_i, s_idx, q.token_pos, q.site.wire_key))
                        if (s_idx, q.token_pos) not in seen_final:
                            seen_final.add((s_idx, q.token_pos))
                            final_targets.append((b_i, s_idx, q.token_pos))

                sliced_resid: dict[tuple[int, int, str], torch.Tensor] = {}
                sliced_norm: dict[tuple[int, int, str], torch.Tensor] = {}
                sliced_final: dict[tuple[int, int], torch.Tensor] = {}
                try:
                    with ExitStack() as step_stack:
                        if layer_bank_specs:
                            routes = _build_route_grid(
                                [sequence_banks[s] for s in batch_ids], max_len, bank_to_route_id
                            )
                            grouped_specs: dict[int, list[tuple[int, list[SlotProjection]]]] = {}
                            for l_idx, entries in layer_bank_specs.items():
                                by_rid: dict[int, list[SlotProjection]] = defaultdict(list)
                                for rid, plist in entries:
                                    by_rid[rid].extend(plist)
                                grouped_specs[l_idx] = list(by_rid.items())
                            step_stack.enter_context(
                                physical_bank_projections(layers, grouped_specs, StaticBankRouting(routes))
                            )

                        for l_idx in sorted(wanted_layers):
                            targets = layer_targets[l_idx]

                            def _pre_norm_hook(
                                _mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any], tgs=targets
                            ) -> None:
                                h_in = args[0] if args else next(iter(kwargs.values()))
                                for bi, si, tpos, wkey in tgs:
                                    sliced_resid[(si, tpos, wkey)] = h_in[bi, tpos].detach().float().cpu()

                            def _post_norm_hook(
                                _mod: Any, _args: tuple[Any, ...], out: Any, tgs=targets
                            ) -> None:
                                for bi, si, tpos, wkey in tgs:
                                    sliced_norm[(si, tpos, wkey)] = out[bi, tpos].detach().float().cpu()

                            h1 = layers[l_idx].post_attention_layernorm.register_forward_pre_hook(
                                _pre_norm_hook, with_kwargs=True
                            )
                            h2 = layers[l_idx].post_attention_layernorm.register_forward_hook(_post_norm_hook)
                            step_stack.callback(h1.remove)
                            step_stack.callback(h2.remove)

                        if backbone is model and final_norm is not None:
                            def _final_norm_hook(
                                _mod: Any, _args: tuple[Any, ...], out: Any, ftgs=final_targets
                            ) -> None:
                                h_fn = _extract_backbone_hidden_state(out, geom.d_model)
                                if h_fn is not None:
                                    for bi, si, tpos in ftgs:
                                        sliced_final[(si, tpos)] = h_fn[bi, tpos].detach().float().cpu()

                            h_fn_handle = final_norm.register_forward_hook(_final_norm_hook)
                            step_stack.callback(h_fn_handle.remove)

                        # Call `backbone` directly (skipping `[B, T, 248320]` `lm_head` allocation).
                        try:
                            bb_out = backbone(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                        except TypeError:
                            try:
                                bb_out = (
                                    backbone(input_ids=input_ids, attention_mask=attn_mask)
                                    if attn_mask is not None
                                    else backbone(input_ids)
                                )
                            except TypeError:
                                bb_out = backbone(input_ids)

                        h_final = _extract_backbone_hidden_state(bb_out, geom.d_model)
                        if h_final is not None:
                            for bi, si, tpos in final_targets:
                                sliced_final[(si, tpos)] = h_final[bi, tpos].detach().float().cpu()
                        del bb_out, h_final

                    for key, r_vec in sliced_resid.items():
                        results[key] = CapturedCursorPoint(
                            resid_pre=r_vec,
                            mlp_in=sliced_norm[key],
                            final_norm_out=sliced_final.get((key[0], key[1])),
                        )

                    cursor += len(batch_ids)
                    now = time.monotonic()
                    if now - last_heartbeat >= 5.0:
                        sys.stderr.write(
                            f"[crystal-qwen] captured {cursor}/{len(active_seq_indices)} prefixes (B={len(batch_ids)})\n"
                        )
                        sys.stderr.flush()
                        last_heartbeat = now
                except RuntimeError as exc:
                    is_oom = isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower()
                    if not is_oom or len(batch_ids) <= 1:
                        raise
                    sliced_resid.clear()
                    sliced_norm.clear()
                    sliced_final.clear()
                    del input_ids, attn_mask
                    traceback.clear_frames(exc.__traceback__)
                    gc.collect()
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                    oom_cap = max(1, len(batch_ids) // 2)
        return results

    def readout_direction(
        self,
        geom: ModelGeometry,
        pos_token_ids: Sequence[int],
        neg_token_ids: Sequence[int],
        *,
        coda_states: torch.Tensor | None = None,
        cursor_points: Sequence[CapturedCursorPoint] | None = None,
        per_row_contrasts: Sequence[tuple[int, tuple[int, ...]]] | None = None,
    ) -> torch.Tensor:
        del coda_states, cursor_points
        if not pos_token_ids and not per_row_contrasts:
            raise ValueError("readout_direction requires non-empty pos_token_ids")

        w_u_d = geom.w_u.to(dtype=torch.float64)
        scale_d = geom.final_norm_scale.to(dtype=torch.float64)

        if per_row_contrasts:
            pos_counts = Counter(int(p_tok) for p_tok, _ in per_row_contrasts)
            total_pos = float(sum(pos_counts.values()))
            p_ids = torch.tensor(sorted(pos_counts.keys()), dtype=torch.long)
            p_weights = torch.tensor([pos_counts[int(i)] / total_pos for i in p_ids.tolist()], dtype=torch.float64)
            v_pos = (w_u_d.index_select(0, p_ids) * p_weights.unsqueeze(1)).sum(dim=0)

            comp_counts: Counter[int] = Counter()
            for p_tok, comps in per_row_contrasts:
                p_int = int(p_tok)
                for c_tok in comps:
                    c_int = int(c_tok)
                    if c_int != p_int:
                        comp_counts[c_int] += 1

            if comp_counts:
                total_comp = float(sum(comp_counts.values()))
                c_ids = torch.tensor(sorted(comp_counts.keys()), dtype=torch.long)
                c_weights = torch.tensor([comp_counts[int(i)] / total_comp for i in c_ids.tolist()], dtype=torch.float64)
                v_neg = (w_u_d.index_select(0, c_ids) * c_weights.unsqueeze(1)).sum(dim=0)
            elif neg_token_ids:
                neg_idx = torch.tensor(list(neg_token_ids), dtype=torch.long)
                v_neg = w_u_d.index_select(0, neg_idx).mean(dim=0)
            else:
                nat = geom.natural_vocab_limit or geom.vocab_size
                v_neg = w_u_d[: min(4096, nat)].mean(dim=0)

            return (v_pos - 0.85 * v_neg) * scale_d

        pos_idx = torch.tensor(list(pos_token_ids), dtype=torch.long)
        pos_mean = w_u_d.index_select(0, pos_idx).mean(dim=0)
        if neg_token_ids:
            neg_idx = torch.tensor(list(neg_token_ids), dtype=torch.long)
            neg_mean = w_u_d.index_select(0, neg_idx).mean(dim=0)
        else:
            nat = geom.natural_vocab_limit or geom.vocab_size
            neg_mean = w_u_d[: min(4096, nat)].mean(dim=0)
        return (pos_mean - neg_mean) * scale_d

    def quantize_slot_block(self, block: FittedSlotBlock, geom: ModelGeometry) -> FittedSlotBlock:
        dt = getattr(torch, geom.compute_dtype, torch.bfloat16)
        if dt not in (torch.bfloat16, torch.float16, torch.float32):
            dt = torch.bfloat16
        return FittedSlotBlock(
            leaf_name=block.leaf_name,
            site=block.site,
            bank=block.bank,
            residency=block.residency,
            slot_lo=block.slot_lo,
            slot_hi=block.slot_hi,
            w_gate=block.w_gate.to(dtype=dt).float(),
            w_up=block.w_up.to(dtype=dt).float(),
            w_down=block.w_down.to(dtype=dt).float(),
            post_conv_calibrated=block.post_conv_calibrated,
            router_weights=block.router_weights,
            router_biases=block.router_biases,
            alcove_habitat=block.alcove_habitat,
            metrics=dict(block.metrics),
        )

    def validate_manifest(self, manifest: dict[str, Any], geom: ModelGeometry, *, base_m: int) -> None:
        validate_mlp_bundle_tensors(manifest, d_model=geom.d_model, base_m=base_m, num_layers=geom.num_layers)

    def export_static_checkpoint(
        self,
        src_checkpoint_dir: Path,
        dst_checkpoint_dir: Path,
        geom: ModelGeometry,
        static_blocks: Sequence[FittedSlotBlock],
        static_edits: Sequence[StaticWeightEdit] = (),
    ) -> dict[str, Any]:
        """Materialize a standalone upgraded `.safetensors` checkpoint (`0` runtime hooks required)."""
        from safetensors import safe_open
        from safetensors.torch import save_file

        src_dir, dst_dir = Path(src_checkpoint_dir).resolve(), Path(dst_checkpoint_dir).resolve()
        if src_dir == dst_dir:
            raise ValueError("dst_checkpoint_dir must be distinct from src_checkpoint_dir")
        dst_dir.mkdir(parents=True, exist_ok=True)

        added_slots = 0
        blocks_by_layer: dict[int, list[FittedSlotBlock]] = defaultdict(list)
        for blk in static_blocks:
            if blk.residency is not ResidencyGrade.STATIC_TRUNK:
                raise ValueError(f"Non-static block {blk.leaf_name!r} passed to export_static_checkpoint")
            blocks_by_layer[blk.site.layer].append(blk)
            added_slots = max(added_slots, blk.slot_hi - geom.base_intermediate_size)
        new_m = geom.base_intermediate_size + added_slots

        # Copy all companion files AND subdirectories (e.g. `chat_templates/*.jinja`) so tokenizer digests stay identical.
        for item in sorted(src_dir.iterdir()):
            if item.name.endswith(".safetensors") or item.name in ("config.json", "model.safetensors.index.json"):
                continue
            dst_item = dst_dir / item.name
            if item.is_dir():
                shutil.copytree(item, dst_item, dirs_exist_ok=True)
            elif item.is_file():
                shutil.copy2(item, dst_item)

        cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
        text_cfg = cfg["text_config"] if ("text_config" in cfg and isinstance(cfg["text_config"], dict)) else cfg
        text_cfg["intermediate_size"] = new_m
        num_q_cfg = int(text_cfg.get("num_attention_heads") or geom.num_attention_heads or 16)
        head_dim = int(text_cfg.get("head_dim") or geom.head_dim or max(1, geom.d_model // max(1, num_q_cfg)))
        (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        head_cloaks_by_layer: dict[int, list[tuple[int, float]]] = defaultdict(list)
        rank1_subs_by_layer: dict[int, list[tuple[list[int], float, torch.Tensor]]] = defaultdict(list)
        for ed in static_edits:
            if ed.kind == "q_proj_head_gate_cloak" and ed.site is not None:
                head_cloaks_by_layer[ed.site.layer].append(
                    (int(ed.payload["head_idx"]), float(ed.payload.get("bias_shift_scale", 0.0)))
                )
            elif ed.kind == "q_proj_head_rank1_sub" and ed.site is not None:
                raw_heads = ed.payload.get("head_indices")
                heads = [int(h) for h in raw_heads] if raw_heads is not None else [int(ed.payload["head_idx"])]
                beta = float(ed.payload.get("beta", 8.0))
                u_vec = torch.as_tensor(ed.payload["u_parrot"], dtype=torch.float32).detach().cpu().reshape(-1)
                if int(u_vec.numel()) != geom.d_model:
                    raise ValueError(
                        f"q_proj_head_rank1_sub u_parrot width {int(u_vec.numel())} != d_model={geom.d_model}"
                    )
                rank1_subs_by_layer[ed.site.layer].append((heads, beta, u_vec))

        patched_q_layers = set(head_cloaks_by_layer) | set(rank1_subs_by_layer)
        shards_patched = 0
        total_byte_size = 0
        for shard_path in sorted(src_dir.glob("*.safetensors")):
            with safe_open(str(shard_path), framework="pt", device="cpu") as f_in:
                meta = f_in.metadata()
                keys = list(f_in.keys())
                needs_patch = False
                if added_slots > 0 and any(".mlp." in k for k in keys):
                    needs_patch = True
                if any(
                    f"layers.{li}.self_attn.q_proj.weight" in k
                    for li in patched_q_layers
                    for k in keys
                ):
                    needs_patch = True

                dst_shard = dst_dir / shard_path.name
                if not needs_patch:
                    if dst_shard.exists():
                        dst_shard.unlink()
                    try:
                        os.link(shard_path, dst_shard)
                    except OSError:
                        shutil.copy2(shard_path, dst_shard)
                    for k in keys:
                        t_slice = f_in.get_tensor(k)
                        total_byte_size += t_slice.numel() * t_slice.element_size()
                    continue

                tensors = {k: f_in.get_tensor(k) for k in keys}

            if added_slots > 0:
                for l_idx in range(geom.num_layers):
                    for prefix in (f"model.layers.{l_idx}.mlp", f"model.language_model.layers.{l_idx}.mlp"):
                        gk, uk, dk = f"{prefix}.gate_proj.weight", f"{prefix}.up_proj.weight", f"{prefix}.down_proj.weight"
                        if gk in tensors:
                            g0 = tensors[gk]
                            pad_g = torch.zeros((added_slots, geom.d_model), dtype=g0.dtype)
                            for blk in blocks_by_layer.get(l_idx, ()):
                                lo, hi = blk.slot_lo - geom.base_intermediate_size, blk.slot_hi - geom.base_intermediate_size
                                pad_g[lo:hi] = blk.w_gate.to(dtype=g0.dtype)
                            tensors[gk] = torch.cat([g0, pad_g], dim=0).contiguous()
                        if uk in tensors:
                            u0 = tensors[uk]
                            pad_u = torch.zeros((added_slots, geom.d_model), dtype=u0.dtype)
                            for blk in blocks_by_layer.get(l_idx, ()):
                                lo, hi = blk.slot_lo - geom.base_intermediate_size, blk.slot_hi - geom.base_intermediate_size
                                pad_u[lo:hi] = blk.w_up.to(dtype=u0.dtype)
                            tensors[uk] = torch.cat([u0, pad_u], dim=0).contiguous()
                        if dk in tensors:
                            d0 = tensors[dk]
                            pad_d = torch.zeros((geom.d_model, added_slots), dtype=d0.dtype)
                            for blk in blocks_by_layer.get(l_idx, ()):
                                lo, hi = blk.slot_lo - geom.base_intermediate_size, blk.slot_hi - geom.base_intermediate_size
                                pad_d[:, lo:hi] = blk.w_down.to(dtype=d0.dtype)
                            tensors[dk] = torch.cat([d0, pad_d], dim=1).contiguous()

            # Target ONLY the specific copy head's interleaved `Gate_h` slice `[h*2*D_h + D_h : (h+1)*2*D_h]`
            # (or non-interleaved `[h*D_h : (h+1)*D_h]` fallback on synthetic test checkpoints).
            for l_idx in sorted(patched_q_layers):
                cloaks = head_cloaks_by_layer.get(l_idx, ())
                rank1_subs = rank1_subs_by_layer.get(l_idx, ())
                for prefix in (f"model.layers.{l_idx}.self_attn", f"model.language_model.layers.{l_idx}.self_attn"):
                    qk = f"{prefix}.q_proj.weight"
                    if qk in tensors:
                        qw = tensors[qk].float().clone()
                        q_rows = int(qw.shape[0])
                        exp_interleaved = 2 * num_q_cfg * head_dim
                        is_interleaved = q_rows == exp_interleaved or (
                            geom.num_attention_heads is None
                            and "num_attention_heads" not in text_cfg
                            and q_rows % (2 * head_dim) == 0
                            and q_rows >= 2 * geom.d_model
                        )
                        for h_i, scale in cloaks:
                            g_lo = h_i * 2 * head_dim + head_dim if is_interleaved else h_i * head_dim
                            g_hi = (h_i + 1) * 2 * head_dim if is_interleaved else (h_i + 1) * head_dim
                            if 0 <= g_lo < g_hi <= q_rows:
                                qw[g_lo:g_hi] = qw[g_lo:g_hi] * scale
                        for heads, beta, u_vec in rank1_subs:
                            delta = beta * u_vec.unsqueeze(0)
                            for h_i in heads:
                                g_lo = h_i * 2 * head_dim + head_dim if is_interleaved else h_i * head_dim
                                g_hi = (h_i + 1) * 2 * head_dim if is_interleaved else (h_i + 1) * head_dim
                                if 0 <= g_lo < g_hi <= q_rows:
                                    qw[g_lo:g_hi] -= delta
                        tensors[qk] = qw.to(dtype=tensors[qk].dtype).contiguous()

            for t in tensors.values():
                total_byte_size += t.numel() * t.element_size()
            save_file(tensors, str(dst_dir / shard_path.name), metadata=meta)
            shards_patched += 1

        index_path = src_dir / "model.safetensors.index.json"
        if index_path.is_file():
            idx_json = json.loads(index_path.read_text(encoding="utf-8"))
            idx_json.setdefault("metadata", {})["total_size"] = total_byte_size
            (dst_dir / "model.safetensors.index.json").write_text(
                json.dumps(idx_json, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )

        return {
            "dst_checkpoint_dir": str(dst_dir),
            "base_intermediate_size": geom.base_intermediate_size,
            "upgraded_intermediate_size": new_m,
            "added_static_slots": added_slots,
            "shards_patched": shards_patched,
            "total_byte_size": total_byte_size,
        }
