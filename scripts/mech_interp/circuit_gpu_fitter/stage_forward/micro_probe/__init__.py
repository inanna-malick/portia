"""In-VRAM `< 0.4s` inline stem `micro_probe` runner on `ResidentCheckpoint` (`0` `.safetensors` disk ferry)."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Any

from safetensors import safe_open
import torch

from portia_schemas._json import Field, parse_json
from worker_common.banks import BASE_BANK, canonical_manifest_bank, validate_and_stage_recurrent_span_gates
from worker_common.checkpoint import unwrap_text_backbone
from worker_common.qwen_mlp import (
    ProjectionRows,
    SlotProjection,
    StaticBankRouting,
    StaticRecurrentRouting,
    build_recurrent_gate_tables,
    physical_bank_projections,
    physical_recurrent_gates,
)

from ...fisher import Float, jaxtyped
from mech_interp.model_hooks import _get_layers, _get_unembedding_and_final_norm, inspect_hf_norm_spec
from ...wire import identifier, members, sha256
from ..mount import apply_layer_a_dense_deltas


MAX_MICRO_PROBE_STEMS: int = 64
PROBE_HOOKS: frozenset[str] = frozenset({"resid_pre", "pre_mlp_normalized", "resid_post", "residual_after_attention"})


class _StopAtProbeCeiling(Exception):
    """Abort backbone execution immediately after capturing the highest requested layer."""


@dataclass(frozen=True)
class ProbeStem:
    stem_id: str
    spans: tuple[tuple[str, tuple[int, ...]], ...]
    cursor_pos: int | None = None

    @property
    def flat_tokens(self) -> tuple[int, ...]:
        return tuple(tid for _bank, toks in self.spans for tid in toks)

    @property
    def resolved_cursor(self) -> int:
        total = sum(len(toks) for _b, toks in self.spans)
        pos = (total - 1) if self.cursor_pos is None else int(self.cursor_pos)
        if not (0 <= pos < total):
            raise ValueError(f"stem {self.stem_id!r}: cursor_pos={self.cursor_pos} out of [0, {total})")
        return pos


@dataclass(frozen=True)
class BaseDeltaSpec:
    base_checkpoint: Path
    installed_substrate_sha256: str | None
    tensor_names: tuple[str, ...]
    top_k: int = 16


def parse_micro_probe_spec(field: Field) -> dict[str, Any]:
    """Validate an inline `micro_probe` object from `FitRequest` or a standalone RPC frame."""
    members(
        field,
        {"stems", "layers"},
        {
            "hook",
            "capture_residuals",
            "capture_final_norm",
            "vocab_token_ids",
            "w_u_top_k",
            "output_prefix",
            "layer_outputs",
            "mount_manifest",
            "layer_a_dense_deltas",
            "base_delta",
            "prefix_window",
        },
    )
    raw_stems = list(field.get("stems").items())
    if not (1 <= len(raw_stems) <= MAX_MICRO_PROBE_STEMS):
        field.get("stems").fail(f"expected 1..={MAX_MICRO_PROBE_STEMS} stems")
    seen_ids: set[str] = set()
    stems: list[ProbeStem] = []
    for item in raw_stems:
        members(item, {"stem_id", "spans"}, {"cursor_pos"})
        sid = identifier(item.get("stem_id"))
        if sid in seen_ids:
            item.fail(f"duplicate stem_id {sid!r}")
        seen_ids.add(sid)
        spans_list: list[tuple[str, tuple[int, ...]]] = []
        for sp in item.get("spans").items():
            members(sp, {"bank", "token_ids"})
            bank = canonical_manifest_bank(sp.get("bank").text())
            toks = tuple(t.uint(2**32 - 1) for t in sp.get("token_ids").items())
            if not toks:
                sp.fail("empty stem token span")
            spans_list.append((bank, toks))
        if not spans_list:
            item.fail("stem requires at least one span")
        cpos_field = item.get("cursor_pos", None)
        cpos = None if cpos_field.value is None else cpos_field.uint()
        stem = ProbeStem(sid, tuple(spans_list), cpos)
        _ = stem.resolved_cursor
        stems.append(stem)

    layers = tuple(l.uint(1023) for l in field.get("layers").items())
    if not layers or len(set(layers)) != len(layers):
        field.get("layers").fail("expected nonempty distinct physical layer indices")

    hook = field.get("hook").one_of(PROBE_HOOKS) if "hook" in field.obj() else "pre_mlp_normalized"
    cap_res = field.get("capture_residuals").boolean() if "capture_residuals" in field.obj() else True
    cap_fn = field.get("capture_final_norm").boolean() if "capture_final_norm" in field.obj() else False
    vocab_ids = (
        tuple(t.uint(2**32 - 1) for t in field.get("vocab_token_ids").items())
        if "vocab_token_ids" in field.obj() and field.get("vocab_token_ids").value is not None
        else ()
    )
    wu_k = field.get("w_u_top_k").uint() if ("w_u_top_k" in field.obj() and field.get("w_u_top_k").value is not None) else 0
    prefix_win = (
        field.get("prefix_window").uint()
        if ("prefix_window" in field.obj() and field.get("prefix_window").value is not None)
        else None
    )
    if prefix_win is not None and (prefix_win < 1 or any(len(s.flat_tokens) < prefix_win for s in stems)):
        field.get("prefix_window").fail("prefix_window must be >= 1 and <= every stem token length")

    out_prefix = identifier(field.get("output_prefix")) if "output_prefix" in field.obj() else "probe"
    layer_outputs: dict[int, dict[str, str]] = {}
    if "layer_outputs" in field.obj() and field.get("layer_outputs").value is not None:
        lo_field = field.get("layer_outputs")
        for l_key in lo_field.obj():
            if not l_key.isdigit() or int(l_key) not in layers:
                lo_field.fail(f"layer_outputs key {l_key!r} is not in declared probe layers")
            entry = lo_field.get(l_key)
            members(entry, set(), {"activations", "residuals"})
            layer_outputs[int(l_key)] = {k: identifier(entry.get(k)) for k in entry.obj()}

    base_delta: BaseDeltaSpec | None = None
    if "base_delta" in field.obj() and field.get("base_delta").value is not None:
        bd = field.get("base_delta")
        members(bd, {"base_checkpoint", "tensor_names"}, {"installed_substrate_sha256", "top_k"})
        bpath = Path(identifier(bd.get("base_checkpoint")))
        if not bpath.is_absolute():
            bd.get("base_checkpoint").fail("base_checkpoint requires an absolute directory path")
        bsha = (
            sha256(bd.get("installed_substrate_sha256"))
            if ("installed_substrate_sha256" in bd.obj() and bd.get("installed_substrate_sha256").value is not None)
            else None
        )
        tnames = tuple(identifier(t) for t in bd.get("tensor_names").items())
        if not tnames:
            bd.get("tensor_names").fail("expected nonempty tensor_names")
        top_k = bd.get("top_k").uint() if "top_k" in bd.obj() else 16
        if top_k < 1:
            bd.get("top_k").fail("top_k must be >= 1")
        base_delta = BaseDeltaSpec(bpath, bsha, tnames, top_k)

    manifest = (
        field.get("mount_manifest").obj()
        if ("mount_manifest" in field.obj() and field.get("mount_manifest").value is not None)
        else None
    )
    dense_deltas = (
        tuple(d.obj() for d in field.get("layer_a_dense_deltas").items())
        if ("layer_a_dense_deltas" in field.obj() and field.get("layer_a_dense_deltas").value is not None)
        else ()
    )
    return {
        "stems": tuple(stems),
        "layers": layers,
        "hook": hook,
        "capture_residuals": cap_res,
        "capture_final_norm": cap_fn,
        "vocab_token_ids": vocab_ids,
        "w_u_top_k": wu_k,
        "prefix_window": prefix_win,
        "output_prefix": out_prefix,
        "layer_outputs": layer_outputs,
        "mount_manifest": manifest,
        "layer_a_dense_deltas": dense_deltas,
        "base_delta": base_delta,
    }


def _stream_base_weight_deltas(
    model: torch.nn.Module, spec: BaseDeltaSpec, device: torch.device, prefix: str
) -> dict[str, torch.Tensor]:
    """Compute thin right-singular bases of `W_Post - W_Base` directly in VRAM without loading a 2nd model."""
    from worker_common.checkpoint.digests import compute_installed_substrate_sha256

    base_dir = spec.base_checkpoint.resolve(strict=True)
    if spec.installed_substrate_sha256 is not None:
        if compute_installed_substrate_sha256(base_dir) != spec.installed_substrate_sha256:
            raise ValueError("base_checkpoint digest differs from base_delta.installed_substrate_sha256")
    index_file = base_dir / "model.safetensors.index.json"
    weight_map: dict[str, str] = {}
    if index_file.is_file():
        weight_map = json.loads(index_file.read_bytes()).get("weight_map", {})
    named_post = dict(model.named_parameters())

    def resolve_post_param(tname: str) -> torch.Tensor:
        if tname in named_post:
            return named_post[tname]
        alt = tname.replace("model.layers.", "model.language_model.layers.", 1)
        if alt in named_post:
            return named_post[alt]
        short = tname.removeprefix("model.")
        if short in named_post:
            return named_post[short]
        raise ValueError(f"resident model lacks parameter {tname!r}")

    out: dict[str, torch.Tensor] = {}
    vh_stack: list[torch.Tensor] = []
    s_stack: list[torch.Tensor] = []
    for tname in spec.tensor_names:
        post_w = resolve_post_param(tname).detach().to(device=device, dtype=torch.float32)
        shard_name = weight_map.get(tname)
        if shard_name is None:
            alt = tname.replace("model.layers.", "model.language_model.layers.", 1)
            shard_name = weight_map.get(alt, "model.safetensors")
        shard_path = base_dir / shard_name
        with safe_open(shard_path, framework="pt", device="cpu") as reader:
            keys = set(reader.keys())
            bkey = tname if tname in keys else tname.replace("model.layers.", "model.language_model.layers.", 1)
            if bkey not in keys:
                raise ValueError(f"base shard {shard_path} lacks tensor {tname!r}")
            base_w = reader.get_tensor(bkey).to(device=device, dtype=torch.float32)
        if base_w.shape != post_w.shape or post_w.ndim != 2:
            raise ValueError(f"W_Post vs W_Base shape mismatch for {tname!r}: {tuple(post_w.shape)} vs {tuple(base_w.shape)}")
        diff = (post_w - base_w).double()
        _, s_vals, vh = torch.linalg.svd(diff, full_matrices=False)
        k_eff = min(int(spec.top_k), int(vh.shape[0]))
        vh_top = vh[:k_eff].float().contiguous()
        s_top = s_vals[:k_eff].float().contiguous()
        vh_stack.append(vh_top)
        s_stack.append(s_top)
        out[f"{prefix}.w_diff_vh.{tname}"] = vh_top
        out[f"{prefix}.w_diff_s.{tname}"] = s_top
    if len({tuple(t.shape) for t in vh_stack}) == 1:
        out[f"{prefix}.w_diff_vh"] = torch.stack(vh_stack, dim=0)
        out[f"{prefix}.w_diff_s"] = torch.stack(s_stack, dim=0)
    return out


def _stage_inline_mount(
    layers: Any, manifest: dict[str, Any] | None, stems: Sequence[ProbeStem], t_max: int, device: torch.device
):
    """Build `[B, T_max]` MLP and RecurrentSpanGate route tables for an inline `mount_manifest`."""
    if not manifest:
        return {}, None, {}, None, ()

    base_m = int(manifest.get("base_intermediate_size", layers[0].mlp.gate_proj.weight.shape[0]))
    d_model = int(layers[0].mlp.gate_proj.weight.shape[1])
    m_dtype = layers[0].mlp.gate_proj.weight.dtype
    widened = int(manifest.get("widened_slots", 0))
    total_m = base_m + widened

    bank_names: list[str] = []
    for b in (*(manifest.get("banks") or {}).keys(), *(manifest.get("recurrent_span_gates") or {}).keys()):
        cb = canonical_manifest_bank(b)
        if cb != BASE_BANK and cb not in bank_names:
            bank_names.append(cb)
    bank_to_col = {name: idx for idx, name in enumerate(bank_names)}

    bsz = len(stems)
    mlp_routes = torch.full((bsz, t_max), -1, dtype=torch.long)
    staged_rec = (
        validate_and_stage_recurrent_span_gates(
            manifest, num_layers=len(layers), d_model=d_model, layers=layers, torch_mod=torch
        )
        if manifest.get("recurrent_span_gates")
        else {}
    )
    rec_b2c, rec_pad, rec_tables = (
        build_recurrent_gate_tables(layers, staged_rec, include_pad_col=True)
        if staged_rec
        else ({}, None, {})
    )
    rec_routes = (
        torch.full((bsz, t_max), rec_pad if rec_pad is not None else 0, dtype=torch.long)
        if rec_tables
        else None
    )
    for row_i, stem in enumerate(stems):
        cursor = 0
        for bank_name, toks in stem.spans:
            slen = len(toks)
            col = bank_to_col.get(bank_name)
            if rec_routes is not None:
                rec_routes[row_i, cursor : cursor + slen] = rec_b2c.get(bank_name, 0)
            if col is not None:
                mlp_routes[row_i, cursor : cursor + slen] = col
            cursor += slen

    restore_callbacks = []
    mlp_specs: dict[int, list[tuple[int, list[SlotProjection]]]] = defaultdict(list)
    if widened > 0 and (manifest.get("permanent_static") or manifest.get("banks")):
        for l_idx, blk in enumerate(layers):
            mlp = blk.mlp
            cur_m = int(mlp.gate_proj.weight.shape[0])
            if total_m > cur_m:
                pad_m = total_m - cur_m
                og, ou, od = mlp.gate_proj.weight.data, mlp.up_proj.weight.data, mlp.down_proj.weight.data
                restore_callbacks.extend((
                    (setattr, mlp.gate_proj.weight, "data", og),
                    (setattr, mlp.up_proj.weight, "data", ou),
                    (setattr, mlp.down_proj.weight, "data", od),
                ))
                mlp.gate_proj.weight.data = torch.cat([og, torch.zeros((pad_m, d_model), device=device, dtype=m_dtype)], dim=0)
                mlp.up_proj.weight.data = torch.cat([ou, torch.zeros((pad_m, d_model), device=device, dtype=m_dtype)], dim=0)
                mlp.down_proj.weight.data = torch.cat([od, torch.zeros((d_model, pad_m), device=device, dtype=m_dtype)], dim=1)
        for l_str, entries in (manifest.get("permanent_static") or {}).items():
            mlp = layers[int(l_str)].mlp
            for ent in entries:
                sl = slice(int(ent["slot_lo"]), int(ent["slot_hi"]))
                mlp.gate_proj.weight.data[sl].copy_(torch.as_tensor(ent["w_gate"], dtype=torch.float32, device=device).to(m_dtype))
                mlp.up_proj.weight.data[sl].copy_(torch.as_tensor(ent["w_up"], dtype=torch.float32, device=device).to(m_dtype))
                mlp.down_proj.weight.data[:, sl].copy_(torch.as_tensor(ent["w_down"], dtype=torch.float32, device=device).to(m_dtype))
        for b_name, lmap in (manifest.get("banks") or {}).items():
            col = bank_to_col.get(b_name)
            if col is None:
                continue
            for l_str, entries in lmap.items():
                projs = [
                    SlotProjection(
                        slice(int(e["slot_lo"]), int(e["slot_hi"])),
                        ProjectionRows(
                            torch.as_tensor(e["w_gate"], dtype=torch.float32, device=device).to(m_dtype),
                            torch.as_tensor(e["w_up"], dtype=torch.float32, device=device).to(m_dtype),
                            torch.as_tensor(e["w_down"], dtype=torch.float32, device=device).to(m_dtype),
                        ),
                    )
                    for e in entries
                ]
                if projs:
                    mlp_specs[int(l_str)].append((col, projs))

    return (
        dict(mlp_specs),
        StaticBankRouting(mlp_routes) if mlp_specs else None,
        rec_tables,
        StaticRecurrentRouting(rec_routes.to(device=device)) if (rec_tables and rec_routes is not None) else None,
        tuple(restore_callbacks),
    )


@jaxtyped
@torch.inference_mode()
def execute_micro_probe_vram(
    model: torch.nn.Module,
    spec: dict[str, Any],
    *,
    device: torch.device | None = None,
    cached_w_u_top: dict[int, torch.Tensor] | None = None,
) -> tuple[dict[str, Float[torch.Tensor, "..."]], dict[str, float]]:
    """Run `1..=64` inline token-ID stems on the resident GPU/CPU model and return VRAM tensors (`0` disk I/O)."""
    started = perf_counter()
    layers = _get_layers(model)
    n_layers = len(layers)
    req_layers: tuple[int, ...] = spec["layers"]
    if any(l >= n_layers for l in req_layers):
        raise ValueError(f"micro_probe layer out of model range [0, {n_layers}): {req_layers}")

    first_param = next(model.parameters(), None)
    dev = device if device is not None else (first_param.device if first_param is not None else torch.device("cpu"))
    d_model = int(layers[0].mlp.gate_proj.weight.shape[1])
    stems: tuple[ProbeStem, ...] = spec["stems"]
    bsz = len(stems)
    lengths = [len(s.flat_tokens) for s in stems]
    t_max, t_min = max(lengths), min(lengths)
    cursors = torch.tensor([s.resolved_cursor for s in stems], dtype=torch.long, device=dev)
    batch_rows = torch.arange(bsz, dtype=torch.long, device=dev)

    input_ids = torch.zeros((bsz, t_max), dtype=torch.long, device=dev)
    valid_mask = torch.zeros((bsz, t_max), dtype=torch.bool, device=dev)
    for b_i, stem in enumerate(stems):
        toks = stem.flat_tokens
        input_ids[b_i, : len(toks)] = torch.tensor(toks, dtype=torch.long, device=dev)
        valid_mask[b_i, : len(toks)] = True
    attn_mask = None if t_min == t_max else valid_mask.to(dtype=torch.long)
    pos_ids = (
        None
        if t_min == t_max
        else torch.arange(t_max, dtype=torch.long, device=dev).unsqueeze(0).expand(bsz, t_max)
    )

    hook_kind: str = spec["hook"]
    cap_res: bool = spec["capture_residuals"]
    cap_fn: bool = spec["capture_final_norm"]
    prefix_win: int | None = spec["prefix_window"]
    prefix: str = spec["output_prefix"]

    captured_act: dict[int, torch.Tensor] = {}
    captured_res: dict[int, torch.Tensor] = {}
    captured_fn: list[torch.Tensor] = []

    def slice_sites(tensor: torch.Tensor) -> torch.Tensor:
        out_t = tensor[0] if isinstance(tensor, tuple) else tensor
        if prefix_win is not None:
            return out_t[:, :prefix_win].detach().to(dtype=torch.float32).clone()
        return out_t[batch_rows, cursors].detach().to(dtype=torch.float32).clone()

    backbone = unwrap_text_backbone(model)
    max_layer = max(req_layers)

    with ExitStack() as stack:
        stack.enter_context(apply_layer_a_dense_deltas(model, spec["layer_a_dense_deltas"]))
        mlp_specs, mlp_route, rec_tables, rec_route, restores = _stage_inline_mount(
            layers, spec["mount_manifest"], stems, t_max, dev
        )
        for fn, *fn_args in reversed(restores):
            stack.callback(fn, *fn_args)
        if mlp_specs and mlp_route is not None:
            stack.enter_context(physical_bank_projections(layers, mlp_specs, mlp_route))
        if rec_tables and rec_route is not None:
            stack.enter_context(physical_recurrent_gates(layers, rec_tables, rec_route))
        elif t_min != t_max:
            # Silence DeltaNet recurrence on right-padding tokens when no recurrent route table already masks padding.
            def _mute_pad(_mod, _args, out):
                return out.masked_fill(~valid_mask[..., None], float("-inf"))

            for blk in layers:
                lin = getattr(blk, "linear_attn", None)
                if lin is not None:
                    for proj_name in ("in_proj_a", "in_proj_b"):
                        proj = getattr(lin, proj_name, None)
                        if proj is not None:
                            stack.callback(proj.register_forward_hook(_mute_pad).remove)

        for l_idx in req_layers:
            blk = layers[l_idx]
            norm_mod = getattr(blk, "post_attention_layernorm", None)
            if hook_kind == "pre_mlp_normalized" and norm_mod is not None:
                if cap_res:
                    def _pre_res(_m, args, kwargs, lid=l_idx):
                        inp = args[0] if args else kwargs.get("hidden_states", kwargs.get("x"))
                        captured_res[lid] = slice_sites(inp)

                    stack.callback(norm_mod.register_forward_pre_hook(_pre_res, with_kwargs=True).remove)

                def _post_norm(_m, _args, out, lid=l_idx):
                    captured_act[lid] = slice_sites(out)

                stack.callback(norm_mod.register_forward_hook(_post_norm).remove)
            elif hook_kind == "residual_after_attention" and norm_mod is not None:
                def _res_attn(_m, args, kwargs, lid=l_idx):
                    inp = args[0] if args else kwargs.get("hidden_states", kwargs.get("x"))
                    sliced = slice_sites(inp)
                    captured_act[lid] = sliced
                    if cap_res:
                        captured_res[lid] = sliced

                stack.callback(norm_mod.register_forward_pre_hook(_res_attn, with_kwargs=True).remove)
            elif hook_kind == "resid_pre":
                def _r_pre(_m, args, kwargs, lid=l_idx):
                    inp = args[0] if args else kwargs.get("hidden_states", kwargs.get("x"))
                    sliced = slice_sites(inp)
                    captured_act[lid] = sliced
                    if cap_res:
                        captured_res[lid] = sliced

                stack.callback(blk.register_forward_pre_hook(_r_pre, with_kwargs=True).remove)
            else:
                def _r_post(_m, _args, out, lid=l_idx):
                    sliced = slice_sites(out)
                    captured_act[lid] = sliced
                    if cap_res:
                        captured_res[lid] = sliced

                stack.callback(blk.register_forward_hook(_r_post).remove)

        if not cap_fn and max_layer + 1 < n_layers:
            def _abort_early(_m, _args, _kwargs):
                raise _StopAtProbeCeiling()

            stack.callback(layers[max_layer + 1].register_forward_pre_hook(_abort_early, with_kwargs=True).remove)

        try:
            try:
                bb_out = backbone(
                    input_ids=input_ids, attention_mask=attn_mask, position_ids=pos_ids, use_cache=False
                )
            except TypeError:
                bb_out = backbone(input_ids, attention_mask=attn_mask) if attn_mask is not None else backbone(input_ids)
            if cap_fn:
                hidden = getattr(bb_out, "last_hidden_state", bb_out[0] if isinstance(bb_out, tuple) else bb_out)
                captured_fn.append(slice_sites(hidden))
        except _StopAtProbeCeiling:
            pass

    if set(captured_act) != set(req_layers):
        raise ValueError(f"micro_probe missed layer hooks: expected {req_layers}, got {sorted(captured_act)}")

    tensors: dict[str, torch.Tensor] = {
        f"{prefix}.activations": torch.stack([captured_act[l] for l in req_layers], dim=0),
    }
    if cap_res and set(captured_res) == set(req_layers):
        tensors[f"{prefix}.residuals"] = torch.stack([captured_res[l] for l in req_layers], dim=0)
    if len(req_layers) == 1:
        only_l = req_layers[0]
        tensors[f"{prefix}.layer_activations"] = captured_act[only_l]
        if only_l in captured_res:
            tensors[f"{prefix}.layer_residuals"] = captured_res[only_l]
    for l_idx, role_map in spec["layer_outputs"].items():
        if "activations" in role_map:
            tensors[role_map["activations"]] = captured_act[l_idx]
        if "residuals" in role_map and l_idx in captured_res:
            tensors[role_map["residuals"]] = captured_res[l_idx]
    if cap_fn and captured_fn:
        tensors[f"{prefix}.final_norm"] = captured_fn[-1]

    vocab_ids: tuple[int, ...] = spec["vocab_token_ids"]
    wu_top_k: int = spec["w_u_top_k"]
    if vocab_ids or wu_top_k > 0:
        w_u, final_norm = _get_unembedding_and_final_norm(model)
        if final_norm is not None:
            if isinstance(final_norm, torch.Tensor):
                scale = final_norm.detach().to(device=dev, dtype=torch.float32).reshape(-1)
            else:
                scale = inspect_hf_norm_spec(final_norm, d_model, dev, model=model)[1].to(device=dev, dtype=torch.float32)
        else:
            scale = torch.ones(d_model, device=dev, dtype=torch.float32)
        if vocab_ids:
            if any(tid >= int(w_u.shape[0]) for tid in vocab_ids):
                raise ValueError(f"vocab_token_ids exceed model unembedding rows ({w_u.shape[0]})")
            idx_t = torch.tensor(vocab_ids, dtype=torch.long, device=w_u.device)
            wu_sel = w_u.detach().index_select(0, idx_t).to(device=dev, dtype=torch.float32) * scale.unsqueeze(0)
            tensors[f"{prefix}.w_u_slice"] = wu_sel.contiguous()
        if wu_top_k > 0:
            from ...stages import _extract_model_w_u_top_basis

            if cached_w_u_top is not None and wu_top_k in cached_w_u_top:
                tensors[f"{prefix}.w_u_top_basis"] = cached_w_u_top[wu_top_k].to(device=dev, dtype=torch.float32)
            else:
                basis = _extract_model_w_u_top_basis(model, d_model, wu_top_k, dev).float()
                if cached_w_u_top is not None:
                    cached_w_u_top[wu_top_k] = basis.detach()
                tensors[f"{prefix}.w_u_top_basis"] = basis

    if spec["base_delta"] is not None:
        tensors.update(_stream_base_weight_deltas(model, spec["base_delta"], dev, prefix))

    elapsed_ms = (perf_counter() - started) * 1000.0
    metrics = {
        "micro_probe_elapsed_ms": elapsed_ms,
        "micro_probe_stems": float(bsz),
        "micro_probe_layers": float(len(req_layers)),
        "micro_probe_max_seq_len": float(t_max),
    }
    return tensors, metrics


def run_micro_probe_rpc(
    request_path: Path, response_path: Path, *, checkpoint_path=None, device=None, resident=None
) -> dict[str, Any]:
    """Execute a zero-disk-ferry `micro_probe` RPC on `ResidentCheckpoint`, caching VRAM tensors by `probe_sha256`."""
    from ...worker import ResidentCheckpoint, _atomic_write

    request_path, response_path = Path(request_path).resolve(), Path(response_path).resolve()
    if request_path == response_path:
        raise ValueError("micro_probe output path aliases its request")
    raw = request_path.read_bytes()
    req_sha = hashlib.sha256(raw).hexdigest()
    root = Field(parse_json(raw, request_path))
    members(
        root,
        {"schema_version", "installed_substrate_sha256", "checkpoint", "micro_probe"},
        {"probe_id"},
    )
    root.get("schema_version").one_of({"portia-micro-probe-request-v1"})
    expected_sha = sha256(root.get("installed_substrate_sha256"))
    checkpoint = root.get("checkpoint")
    members(checkpoint, {"compatibility", "revision"})
    identifier(checkpoint.get("revision"))
    compat = checkpoint.get("compatibility")
    members(
        compat,
        {"canonical_model_family", "checkpoint_config_sha256", "tokenizer_sha256", "compute_dtype"},
        {"git_tree_digest"},
    )
    compat.get("compute_dtype").one_of({"float32", "float16", "bfloat16"})
    spec = parse_micro_probe_spec(root.get("micro_probe"))

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    models = resident if resident is not None else ResidentCheckpoint()
    source = models.authenticate_source(checkpoint_path, expected_sha)
    if response_path.is_relative_to(source.root):
        raise ValueError("micro_probe response would overwrite the checkpoint")
    model = models.acquire(source.root, checkpoint.obj(), expected_sha, dev)
    models.check_files(source, "complete installed checkpoint changed during model load")

    wu_cache = models.w_u_top_cache()
    tensors, metrics = execute_micro_probe_vram(model, spec, device=dev, cached_w_u_top=wu_cache)
    models.put_vram_probe(req_sha, tensors)

    result = {
        "schema_version": "portia-micro-probe-response-v1",
        "request_sha256": req_sha,
        "probe_sha256": req_sha,
        "tensor_shapes": {k: list(v.shape) for k, v in sorted(tensors.items())},
        "measurements": metrics,
    }
    encoded = json.dumps(result, allow_nan=False, sort_keys=True).encode("utf-8")
    _atomic_write(
        response_path,
        encoded,
        before_publish=lambda: models.check_files(source, "complete installed checkpoint changed during micro_probe"),
    )
    return result
