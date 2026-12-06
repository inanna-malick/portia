"""Qwen3 / Qwen3.5 (`Gated-DeltaNet + Full-GQA`) `ArchAdapter` with in-VRAM causal mounting & `.safetensors` export."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from contextlib import ExitStack
import gc
import json
from pathlib import Path
import shutil
import sys
import time
import traceback
from typing import Any

import torch

from worker_common.qwen_mlp import ProjectionRows, SlotProjection, StaticBankRouting, physical_bank_projections

from ..optics import ResidencyGrade, StageBand
from ..tape import SiteCoord
from .base import ArchAdapter, CursorCaptureQuery, FittedSlotBlock, ModelGeometry, StaticWeightEdit


def _unwrap_qwen_backbone(model: Any) -> tuple[Any, Any, Any]:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        backbone = model.model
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
    ) -> ModelGeometry:
        del tokenizer
        _, layers, (final_norm, lm_head) = _unwrap_qwen_backbone(model)
        num_layers = len(layers)
        gate_w = layers[0].mlp.gate_proj.weight
        base_m, d_model = int(gate_w.shape[0]), int(gate_w.shape[1])
        conv, eps = _detect_rmsnorm_convention(layers[0].post_attention_layernorm, model_id)
        final_scale = _norm_scale_vec(final_norm, conv, d_model)
        w_u = lm_head.weight.detach().float().cpu()
        vocab_size = int(w_u.shape[0])
        dtype_name = str(gate_w.dtype).removeprefix("torch.")

        eff_wu = (w_u * final_scale.unsqueeze(0)).to(dtype=torch.float64)
        max_rows = min(vocab_size, 32768)
        if vocab_size > max_rows:
            row_norms = eff_wu.norm(dim=1)
            top_rows = torch.topk(row_norms, k=max_rows).indices
            eff_wu_sub = eff_wu.index_select(0, top_rows)
        else:
            eff_wu_sub = eff_wu
        _, s_vals, vh = torch.linalg.svd(eff_wu_sub, full_matrices=False)
        k_keep = min(int(top_k_wu), int(vh.shape[0]), max(2, d_model // 3))
        if s_vals.numel() > 0 and float(s_vals[0].item()) > 0.0:
            valid = s_vals[:k_keep] > (1e-8 * float(s_vals[0].item()))
            w_u_top = vh[:k_keep][valid].contiguous()
        else:
            w_u_top = torch.zeros((0, d_model), dtype=torch.float64)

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
    ) -> dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]]:
        if not queries or not sequences:
            return {}
        _, layers, _ = _unwrap_qwen_backbone(model)
        dev = next(model.parameters()).device
        m_dtype = layers[0].mlp.gate_proj.weight.dtype

        queries_by_seq: dict[int, list[CursorCaptureQuery]] = defaultdict(list)
        wanted_layers: set[int] = set()
        for q in queries:
            queries_by_seq[q.seq_idx].append(q)
            wanted_layers.add(q.site.layer)

        active_seq_indices = sorted(queries_by_seq.keys())
        eff_batch = int(batch_size)
        if dev.type == "cuda" and torch.cuda.is_available():
            total_mem = torch.cuda.get_device_properties(dev).total_memory
            if total_mem < 20 * (1024**3):
                eff_batch = min(eff_batch, 8)

        results: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}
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
                        old_g = mlp.gate_proj.weight.data
                        old_u = mlp.up_proj.weight.data
                        old_d = mlp.down_proj.weight.data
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
            cur_chunk = max(1, eff_batch)
            while cursor < len(active_seq_indices):
                t_max = max(len(sequences[s]) for s in active_seq_indices[cursor : cursor + cur_chunk])
                if dev.type == "cuda" and torch.cuda.is_available():
                    if torch.cuda.get_device_properties(dev).total_memory < 20 * (1024**3):
                        cur_chunk = min(cur_chunk, max(1, 8192 // max(1, t_max)))
                batch_ids = active_seq_indices[cursor : cursor + cur_chunk]
                max_len = max(len(sequences[s]) for s in batch_ids)
                input_ids = torch.zeros((len(batch_ids), max_len), dtype=torch.long, device=dev)
                attn_mask = torch.zeros((len(batch_ids), max_len), dtype=torch.long, device=dev)
                for b_i, s_idx in enumerate(batch_ids):
                    seq = sequences[s_idx]
                    input_ids[b_i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
                    attn_mask[b_i, : len(seq)] = 1

                captured_resid: dict[int, torch.Tensor] = {}
                captured_norm: dict[int, torch.Tensor] = {}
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

                            def _pre_norm_hook(_mod: Any, args: tuple[Any, ...], li: int = l_idx) -> None:
                                captured_resid[li] = args[0].detach()

                            def _post_norm_hook(_mod: Any, _args: tuple[Any, ...], out: Any, li: int = l_idx) -> None:
                                captured_norm[li] = out.detach()

                            h1 = layers[l_idx].post_attention_layernorm.register_forward_pre_hook(_pre_norm_hook)
                            h2 = layers[l_idx].post_attention_layernorm.register_forward_hook(_post_norm_hook)
                            step_stack.callback(h1.remove)
                            step_stack.callback(h2.remove)

                        model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)

                    for b_i, s_idx in enumerate(batch_ids):
                        for q in queries_by_seq[s_idx]:
                            li = q.site.layer
                            r_vec = captured_resid[li][b_i, q.token_pos].float().cpu()
                            x_vec = captured_norm[li][b_i, q.token_pos].float().cpu()
                            results[(s_idx, q.token_pos, q.site.wire_key)] = (r_vec, x_vec)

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
                    captured_resid.clear()
                    captured_norm.clear()
                    del input_ids, attn_mask
                    traceback.clear_frames(exc.__traceback__)
                    gc.collect()
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                    cur_chunk = max(1, len(batch_ids) // 2)
        return results

    def readout_direction(
        self,
        geom: ModelGeometry,
        pos_token_ids: Sequence[int],
        neg_token_ids: Sequence[int],
    ) -> torch.Tensor:
        if not pos_token_ids:
            raise ValueError("readout_direction requires non-empty pos_token_ids")
        pos_idx = torch.tensor(list(pos_token_ids), dtype=torch.long)
        pos_mean = geom.w_u.index_select(0, pos_idx).mean(dim=0)
        if neg_token_ids:
            neg_idx = torch.tensor(list(neg_token_ids), dtype=torch.long)
            neg_mean = geom.w_u.index_select(0, neg_idx).mean(dim=0)
        else:
            neg_mean = geom.w_u[: min(4096, geom.vocab_size)].mean(dim=0)
        return ((pos_mean - neg_mean) * geom.final_norm_scale).to(dtype=torch.float64)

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
            metrics=dict(block.metrics),
        )

    def export_static_checkpoint(
        self,
        src_checkpoint_dir: Path,
        dst_checkpoint_dir: Path,
        geom: ModelGeometry,
        static_blocks: Sequence[FittedSlotBlock],
        static_edits: Sequence[StaticWeightEdit] = (),
    ) -> dict[str, Any]:
        """Materialize a standalone upgraded `.safetensors` checkpoint (`0` runtime hooks required)."""
        from safetensors.torch import load_file, save_file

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

        for item in sorted(src_dir.iterdir()):
            if item.name.endswith(".safetensors") or item.name == "config.json":
                continue
            if item.is_file():
                shutil.copy2(item, dst_dir / item.name)

        cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
        if "text_config" in cfg and isinstance(cfg["text_config"], dict):
            cfg["text_config"]["intermediate_size"] = new_m
        else:
            cfg["intermediate_size"] = new_m
        (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        q_cloak_by_layer: dict[int, float] = {}
        for ed in static_edits:
            if ed.kind == "q_proj_gate_attenuate" and ed.site is not None:
                q_cloak_by_layer[ed.site.layer] = float(ed.payload.get("scale", 0.5))

        shards_patched = 0
        for shard_path in sorted(src_dir.glob("*.safetensors")):
            tensors = load_file(str(shard_path), device="cpu")
            mutated = False
            if added_slots > 0:
                for l_idx in range(geom.num_layers):
                    for prefix in (f"model.layers.{l_idx}.mlp", f"model.language_model.layers.{l_idx}.mlp"):
                        gk, uk, dk = f"{prefix}.gate_proj.weight", f"{prefix}.up_proj.weight", f"{prefix}.down_proj.weight"
                        if gk in tensors:
                            g0 = tensors[gk]
                            pad_g = torch.zeros((added_slots, geom.d_model), dtype=g0.dtype)
                            for blk in blocks_by_layer.get(l_idx, ()):
                                off_lo = blk.slot_lo - geom.base_intermediate_size
                                off_hi = blk.slot_hi - geom.base_intermediate_size
                                pad_g[off_lo:off_hi] = blk.w_gate.to(dtype=g0.dtype)
                            tensors[gk] = torch.cat([g0, pad_g], dim=0).contiguous()
                            mutated = True
                        if uk in tensors:
                            u0 = tensors[uk]
                            pad_u = torch.zeros((added_slots, geom.d_model), dtype=u0.dtype)
                            for blk in blocks_by_layer.get(l_idx, ()):
                                off_lo = blk.slot_lo - geom.base_intermediate_size
                                off_hi = blk.slot_hi - geom.base_intermediate_size
                                pad_u[off_lo:off_hi] = blk.w_up.to(dtype=u0.dtype)
                            tensors[uk] = torch.cat([u0, pad_u], dim=0).contiguous()
                            mutated = True
                        if dk in tensors:
                            d0 = tensors[dk]
                            pad_d = torch.zeros((geom.d_model, added_slots), dtype=d0.dtype)
                            for blk in blocks_by_layer.get(l_idx, ()):
                                off_lo = blk.slot_lo - geom.base_intermediate_size
                                off_hi = blk.slot_hi - geom.base_intermediate_size
                                pad_d[:, off_lo:off_hi] = blk.w_down.to(dtype=d0.dtype)
                            tensors[dk] = torch.cat([d0, pad_d], dim=1).contiguous()
                            mutated = True
            for l_idx, scale in q_cloak_by_layer.items():
                for prefix in (f"model.layers.{l_idx}.self_attn", f"model.language_model.layers.{l_idx}.self_attn"):
                    qk = f"{prefix}.q_proj.weight"
                    if qk in tensors:
                        tensors[qk] = (tensors[qk].float() * scale).to(dtype=tensors[qk].dtype).contiguous()
                        mutated = True
            if mutated:
                shards_patched += 1
            save_file(tensors, str(dst_dir / shard_path.name))

        index_path = src_dir / "model.safetensors.index.json"
        if index_path.is_file():
            shutil.copy2(index_path, dst_dir / "model.safetensors.index.json")

        return {
            "dst_checkpoint_dir": str(dst_dir),
            "base_intermediate_size": geom.base_intermediate_size,
            "upgraded_intermediate_size": new_m,
            "added_static_slots": added_slots,
            "shards_patched": shards_patched,
        }
