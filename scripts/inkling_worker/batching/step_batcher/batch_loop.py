"""Batched recurrent steps, cursor types, slot leases and sampling."""
from __future__ import annotations

from .. import step_batcher as _pkg

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any
from enum import Enum

import torch

from ...batched_decode_1tok import (
    forward_batched_base_attn_and_post_conv_1tok,
    forward_batched_post_mlp_conv_1tok,
)
from ...sidecar_banks import SidecarMoEWrapper
from ...sidecar_banks.batched_gather import resolve_decode_batch_fusion
from ..gpu_deflator import GpuVisit41DeflationStepper
from worker_common.banks import AnchorKind, LoopSiteKey
from worker_common.inkling_loop_pass import LayerVisitResult, VisitCallContext


MAX_DEFLATED_SIBLINGS: int = 8
MAX_DEFLATED_SIBLING_STEM_TOKENS: int = 256
DEFAULT_DEFLATED_SIBLING_GAMMA: float = 1.0


def compute_lane_basis_sha256(rows: Any) -> str:
    """Compute canonical lowercase SHA-256 hex over `[r, D]` `float32` basis rows (`-0.0 -> +0.0`),
    matching `portia_core::compute_lane_basis_sha256` bit-for-bit (`B1`)."""
    if isinstance(rows, _pkg.torch.Tensor):
        if rows.numel() == 0:
            n_rows = int(rows.shape[0]) if rows.ndim >= 1 else 0
            width = int(rows.shape[1]) if rows.ndim >= 2 and n_rows > 0 else 0
            return _pkg.hashlib.sha256(_pkg.struct.pack("<QQ", n_rows, width)).hexdigest()
        t_f32 = rows.detach().to(device="cpu", dtype=_pkg.torch.float32).contiguous()
    elif not rows:
        return _pkg.hashlib.sha256(_pkg.struct.pack("<QQ", 0, 0)).hexdigest()
    else:
        t_f32 = _pkg.torch.tensor(rows, dtype=_pkg.torch.float32)
    if t_f32.ndim != 2 or int(t_f32.shape[0]) == 0:
        return _pkg.hashlib.sha256(_pkg.struct.pack("<QQ", 0, 0)).hexdigest()
    n_rows, width = int(t_f32.shape[0]), int(t_f32.shape[1])
    clean = _pkg.torch.where(t_f32 == 0.0, _pkg.torch.zeros_like(t_f32), t_f32).contiguous()
    vals = clean.reshape(-1).tolist()
    payload = _pkg.struct.pack("<QQ", n_rows, width) + _pkg.struct.pack(f"<{len(vals)}f", *vals)
    return _pkg.hashlib.sha256(payload).hexdigest()


_CANONICAL_ANCHOR_KINDS: dict[str, str] = {
    AnchorKind.TURN_OPEN_THINK.value: AnchorKind.TURN_OPEN_THINK.value,
    AnchorKind.COT_MID_REALIZATION.value: AnchorKind.COT_MID_REALIZATION.value,
    AnchorKind.COT_END_HANDOFF.value: AnchorKind.COT_END_HANDOFF.value,
    AnchorKind.CODE_FENCE_HINGE.value: AnchorKind.CODE_FENCE_HINGE.value,
    AnchorKind.COMMAND_HEAD.value: AnchorKind.COMMAND_HEAD.value,
    AnchorKind.SUBCOMMAND_HEAD.value: AnchorKind.SUBCOMMAND_HEAD.value,
    AnchorKind.POST_PROBE_DIGEST.value: AnchorKind.POST_PROBE_DIGEST.value,
    "post_probe_turn": AnchorKind.POST_PROBE_DIGEST.value,
}


def normalize_anchor_kind(raw_kind: Any) -> str:
    key = str(raw_kind).strip().lower()
    if key not in _pkg._CANONICAL_ANCHOR_KINDS:
        raise ValueError(f"Unsupported ExoAnchorKind {raw_kind!r}")
    return _pkg._CANONICAL_ANCHOR_KINDS[key]


_TURN_EFFORT_PRESETS: dict[str, float] = {
    "none": 0.0,
    "minimal": 0.1,
    "low": 0.2,
    "medium": 0.7,
    "high": 0.9,
    "xhigh": 0.99,
    "xhigh099": 0.99,
    "max": 0.99,
}


class ThinkingBudgetAborted(Exception):
    def __init__(self, phase: str, budget: int, slot_id: str):
        super().__init__(f"{phase} exhausted its {budget}-token budget on {slot_id}")
        self.phase = phase
        self.budget = budget
        self.slot_id = slot_id

    def wire(self, tag: str) -> dict[str, Any]:
        return {tag: "thinking_budget_aborted", "phase": self.phase, "budget": self.budget, "slot_id": self.slot_id}


class ThinkingBudgetPolicy(Enum):
    ABORT = "abort_on_budget"
    FORCE_CLOSE = "force_close_at_budget"

    def close(self, exhausted: bool, phase: str, budget: int, slot_id: str) -> bool:
        if exhausted and self is ThinkingBudgetPolicy.ABORT:
            raise ThinkingBudgetAborted(phase, budget, slot_id)
        return exhausted


def parse_tml_effort(raw: Any, presets: dict[str, float] = _TURN_EFFORT_PRESETS) -> float:
    """Parse the explicit milliscalar carried by a turn or capture."""
    if raw is None or isinstance(raw, bool):
        raise ValueError("tml_v0 turn requires explicit effort in [0,1)")
    if isinstance(raw, dict):
        if set(raw) == {"milli"}:
            raw = raw["milli"]
        elif set(raw) == {"value"}:
            raw = raw["value"]
    if isinstance(raw, str):
        raw = raw.strip().lower()
        if raw in presets:
            raw = presets[raw]
        else:
            raw = float(raw)
    if type(raw) is int:
        milli = raw
    elif type(raw) is float and _pkg.math.isfinite(raw) and 0.0 <= raw < 1.0:
        milli = _pkg.math.floor(raw * 1000 + 0.5)
    else:
        raise ValueError(f"invalid tml_v0 effort {raw!r}")
    if not 0 <= milli < 1000:
        raise ValueError(f"tml_v0 effort {milli} outside 0..999 milliscalars")
    return milli / 1000


@contextmanager
def _slot_lease_guard(eng: Any, slot: Any, slot_id: str, *, op_name: str) -> Iterator[None]:
    """Enter `SlotPhase.LEASED`, poison on any unwind, and verify token/KV parity on commit."""
    if hasattr(eng, "_begin_slot_lease"):
        eng._begin_slot_lease(slot, slot_id)
    try:
        yield
        if hasattr(eng, "_commit_slot_lease"):
            eng._commit_slot_lease(slot, slot_id)
    except BaseException as exc:
        reason = f"{op_name} failed: {exc}"
        if hasattr(eng, "_poison_slot"):
            eng._poison_slot(slot, reason)
        elif hasattr(slot, "mark_poisoned"):
            slot.mark_poisoned(reason)
        raise


def _sample_branch_from_logits(
    eng: Any,
    branches: list[Any],
    logits_1d: torch.Tensor,
    *,
    temperature: float,
    min_p: float | None,
    generator: Any,
) -> Any:
    if len(branches) == 1:
        return branches[0]
    r_logits = logits_1d.detach().float().clone()
    masked_op = r_logits.clone().fill_(float("-inf"))
    for b in branches:
        if 0 <= b.token_id < int(r_logits.shape[-1]):
            masked_op[b.token_id] = r_logits[b.token_id]
    picked_tok_id = eng._sample_from_logits(
        masked_op, temperature=temperature, min_p=min_p, generator=generator
    )
    return next(b for b in branches if b.token_id == picked_tok_id)


@dataclass(slots=True)
class BatchStepCursor:
    """Single `q_len = 1` decode step demand for one active slot inside `ContinuousStepBatcher`."""

    slot: Any
    token_id: int
    resolved_bank: str
    record_token: bool = True
    sidecar_bank: Any = None
    capture_sites: list[LoopSiteKey] | None = None
    capture_layers: list[int] | None = None
    capture_residual: bool = False
    active_thinking: bool = False
    deflator: GpuVisit41DeflationStepper | None = None
    observe_passive_v41: bool = False
    clause_token_spans: list[tuple[int, int]] | None = None
    clause_mass_acc: list[float] | torch.Tensor | None = None
    anchor_site_steps: list[int] | None = None
    anchor_named_spans: list[tuple[str, int, int]] | None = None


@dataclass(slots=True)
class BatchStepResult:
    """Per-slot result returned by `ContinuousStepBatcher.step_decode_batch`."""

    logits_1d: torch.Tensor
    tok_idx: int = 0
    token_id: int = 0
    captured_sites: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    captured_layers: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    anchor_mlp_in_bf16: torch.Tensor | None = None
    anchor_resid_post_bf16: torch.Tensor | None = None
    anchor_router_ids_i32: torch.Tensor | None = None
    anchor_router_weights_f32: torch.Tensor | None = None
    anchor_global_attn_f32: torch.Tensor | None = None
    anchor_global_visits: tuple[int, ...] = ()


class _BatchLoop:
    """Subblock-split `[B, 1, D]` continuous decode batcher sharing `SparseMoeBlock` + `SidecarMoEWrapper`
    + `lm_head` weights once per step across $B$ unpadded per-slot `DynamicCache` instances (`D4`)."""

    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self._layer_wrappers: dict[int, SidecarMoEWrapper] = {}
        self._can_use_layer_wrappers: bool = self._init_layer_wrappers()
        self.max_observed_batch_size: int = 0
        self.total_batched_steps: int = 0

    def refresh_layer_wrappers(self) -> None:
        """Rebuild cached `SidecarMoEWrapper` instances after a cartridge hot-swap (`reload_cartridge_bundle`)."""
        self._layer_wrappers.clear()
        self._can_use_layer_wrappers = self._init_layer_wrappers()

    def _init_layer_wrappers(self) -> bool:
        sb = self.engine.sidecar_bank
        if not sb.is_mounted:
            return True
        if sb._permanent_static:
            return False
        topo = self.engine.topology
        loop_start = topo.prelude_layers
        loop_end = loop_start + topo.loop_layers
        tm = sb._braked_backbone.text_model if sb._braked_backbone is not None else self.engine.text_model

        for layer_idx in range(topo.total_physical_layers):
            is_loop = loop_start <= layer_idx < loop_end
            passes = list(range(topo.loop_passes)) if is_loop else [0]
            max_span = 0
            for smap in sb._by_bank.values():
                span_sum = 0
                matched_sc = []
                for p_i in passes:
                    vs = _pkg.coord_to_visit_step(_pkg.LoopSiteKey(layer=layer_idx, visit=p_i), topo)
                    if vs in smap:
                        sc = smap[vs]
                        matched_sc.append(sc)
                        span_sum += int(sc.w_gate.shape[0])
                if not matched_sc:
                    continue
                first_sc = matched_sc[0]
                same_w = len(matched_sc) == len(passes) and all(
                    _pkg.sidecars_share_identical_pack(first_sc, sc)
                    for sc in matched_sc[1:]
                )
                eff_span = int(first_sc.w_gate.shape[0]) if same_w else span_sum
                max_span = max(max_span, eff_span)

            if max_span > 0:
                lyr = tm.layers[layer_idx]
                self._layer_wrappers[layer_idx] = sb.build_layer_moe_wrapper(
                    layer_idx,
                    d_model=self.engine.d_model,
                    max_slots=max_span,
                    base_mlp=getattr(lyr, "mlp", None),
                    post_mlp_conv=getattr(lyr, "post_mlp_convolution", None),
                    device=self.engine.device,
                    use_compile=self.engine.decode_kernels.use_compile,
                )
        return True

    def _apply_batched_sidecar_at_visit(
        self,
        v_step: int,
        layer_idx: int,
        post_mlp_batch: torch.Tensor,
        z_pre_batch: torch.Tensor,
        resolved_banks: list[str],
        *,
        slot_sidecar_banks: list[Any] | None = None,
    ) -> torch.Tensor:
        default_sb = self.engine.sidecar_bank
        if slot_sidecar_banks is not None and any(sb is not default_sb for sb in slot_sidecar_banks):
            out_custom: torch.Tensor | None = None
            for idx, (sb_item, b_key) in enumerate(zip(slot_sidecar_banks, resolved_banks)):
                eff_sb_i = sb_item if sb_item is not None else default_sb
                if not eff_sb_i.is_mounted or (b_key == _pkg.BASE_BANK and not eff_sb_i._permanent_static):
                    continue
                patched_i = eff_sb_i.apply_visit_step(
                    b_key,
                    v_step,
                    post_mlp_batch[idx : idx + 1],
                    pre_mlp_input=z_pre_batch[idx : idx + 1],
                )
                if out_custom is None:
                    out_custom = post_mlp_batch.clone()
                out_custom[idx : idx + 1] = patched_i
            return post_mlp_batch if out_custom is None else out_custom

        sb = default_sb
        if not sb.is_mounted:
            return post_mlp_batch
        if all(b == _pkg.BASE_BANK and not sb._permanent_static for b in resolved_banks):
            return post_mlp_batch

        coord = _pkg.visit_step_to_coord(v_step, self.engine.topology)
        wrapper = self._layer_wrappers.get(layer_idx) if self._can_use_layer_wrappers else None

        # Group batch indices by `resolved_bank` so identical banks share 1 vectorized sidecar pass:
        groups: dict[str, list[int]] = {}
        for idx, b_key in enumerate(resolved_banks):
            groups.setdefault(b_key, []).append(idx)

        out = post_mlp_batch.clone()
        for b_key, indices in groups.items():
            if b_key == _pkg.BASE_BANK and not sb._permanent_static:
                continue
            if len(indices) == len(resolved_banks):
                sub_post = post_mlp_batch
                sub_z = z_pre_batch
            else:
                idx_t = _pkg.torch.cat(
                    [_pkg.torch.full((1,), i, dtype=_pkg.torch.long, device=post_mlp_batch.device) for i in indices],
                    dim=0,
                )
                sub_post = post_mlp_batch.index_select(0, idx_t)
                sub_z = z_pre_batch.index_select(0, idx_t)

            if wrapper is not None and b_key not in sb._phase_layer_mlp_mods:
                swapped = wrapper.swap_bank(b_key)
                if swapped == _pkg.BASE_BANK or not wrapper.is_pass_active(coord.visit):
                    patched = sub_post
                else:
                    delta = wrapper.forward_sidecar_delta(sub_z, pass_idx=coord.visit)
                    patched = (sub_post.float() + delta).to(dtype=sub_post.dtype)
            else:
                patched = sb.apply_visit_step(b_key, v_step, sub_post, pre_mlp_input=sub_z)

            if len(indices) == len(resolved_banks):
                return patched
            for local_i, batch_i in enumerate(indices):
                out[batch_i : batch_i + 1] = patched[local_i : local_i + 1]
        return out

    def step_decode_batch(self, cursors: list[BatchStepCursor]) -> list[BatchStepResult]:
        """Step `B >= 1` active `q_len = 1` decode cursors in one `[B, 1, D]` trunk/MoE/LM-head pass."""
        if not cursors:
            return []
        eng = self.engine
        cursor_sbs = [
            cur.sidecar_bank if cur.sidecar_bank is not None else eng._effective_sidecar_bank_for_slot(cur.slot)
            for cur in cursors
        ]
        group_idxs, fused_pb, model = resolve_decode_batch_fusion(
            eng.model, cursor_sbs, [cur.resolved_bank for cur in cursors],
            loop_passes=eng.topology.loop_passes, device=eng.device,
        )
        if len(group_idxs) > 1:
            ordered = []
            for idxs in group_idxs:
                outputs = self.step_decode_batch([cursors[i] for i in idxs])
                ordered.extend(zip(idxs, outputs, strict=True))
            return [item for _, item in sorted(ordered, key=lambda pair: pair[0])]

        cfg = eng.text_config
        topo = eng.topology
        dev = eng.device
        total_steps = topo.total_visit_steps
        b_sz = len(cursors)
        if b_sz > self.max_observed_batch_size:
            self.max_observed_batch_size = b_sz
        self.total_batched_steps += 1

        pos_ids_per_slot: list[torch.Tensor] = []
        prev_seq_lens: list[int] = []
        site_targets_per_slot: list[dict[int, str]] = []
        layer_targets_per_slot: list[dict[int, str]] = []
        anchor_step_pos_per_slot: list[dict[int, int] | None] = []
        anchor_z_per_slot: list[torch.Tensor | None] = []
        anchor_h_per_slot: list[torch.Tensor | None] = []
        anchor_r_ids_per_slot: list[torch.Tensor | None] = []
        anchor_r_w_per_slot: list[torch.Tensor | None] = []
        anchor_g_attn_per_slot: list[torch.Tensor | None] = []
        resolved_banks: list[str] = []
        slot_sidecar_banks: list[Any] = []

        global_visits_tuple = tuple(
            v_i
            for v_i in range(total_steps)
            if not getattr(
                eng.text_model.layers[_pkg.visit_step_to_coord(v_i, topo).layer].self_attn,
                "is_sliding",
                False,
            )
        )
        global_visit_pos = {v_i: idx for idx, v_i in enumerate(global_visits_tuple)}
        n_global_heads = int(getattr(cfg, "num_attention_heads", 4))

        try:
            for cur in cursors:
                eng._ensure_slot_resident(cur.slot)
                if cur.slot.cache is None:
                    cur.slot.cache = _pkg.create_inkling_loop_cache(cfg, device=dev)
                else:
                    _pkg.upgrade_inkling_cache_inplace(cur.slot.cache, cfg, device=dev)
                _pkg.enforce_no_record_past(cur.slot.cache)
                past_seen = int(cur.slot.cache.get_seq_length())
                prev_seq_lens.append(past_seen)
                pos_ids_per_slot.append(_pkg.torch.full((1, 1), past_seen, dtype=_pkg.torch.long, device=dev))
                resolved_banks.append(cur.resolved_bank)
                cur_sb = (
                    cur.sidecar_bank
                    if cur.sidecar_bank is not None
                    else eng._effective_sidecar_bank_for_slot(cur.slot)
                )
                slot_sidecar_banks.append(cur_sb)

                st_map: dict[int, str] = {}
                if cur.capture_sites:
                    for coord in cur.capture_sites:
                        st_map[_pkg.coord_to_visit_step(coord, topo)] = coord.to_canonical_wire_key()
                site_targets_per_slot.append(st_map)

                lt_map: dict[int, str] = {}
                if cur.capture_layers:
                    for lid in cur.capture_layers:
                        if 0 <= int(lid) < topo.total_physical_layers:
                            vs = _pkg.coord_to_visit_step(_pkg.LoopSiteKey(layer=int(lid), visit=0), topo)
                            lt_map[vs] = str(int(lid))
                layer_targets_per_slot.append(lt_map)

                if cur.anchor_site_steps:
                    n_anc = len(cur.anchor_site_steps)
                    anchor_step_pos_per_slot.append({int(s): i for i, s in enumerate(cur.anchor_site_steps)})
                    anchor_z_per_slot.append(_pkg.torch.empty((n_anc, eng.d_model), dtype=_pkg.torch.bfloat16, device=dev))
                    anchor_h_per_slot.append(_pkg.torch.empty((n_anc, eng.d_model), dtype=_pkg.torch.bfloat16, device=dev))
                    anchor_r_ids_per_slot.append(_pkg.torch.full((n_anc, 8), 255, dtype=_pkg.torch.int32, device=dev))
                    anchor_r_w_per_slot.append(_pkg.torch.zeros((n_anc, 8), dtype=_pkg.torch.float32, device=dev))
                    if cur.anchor_named_spans and global_visits_tuple:
                        anchor_g_attn_per_slot.append(
                            _pkg.torch.zeros(
                                (len(global_visits_tuple), n_global_heads, len(cur.anchor_named_spans)),
                                dtype=_pkg.torch.float32,
                                device=dev,
                            )
                        )
                    else:
                        anchor_g_attn_per_slot.append(None)
                else:
                    anchor_step_pos_per_slot.append(None)
                    anchor_z_per_slot.append(None)
                    anchor_h_per_slot.append(None)
                    anchor_r_ids_per_slot.append(None)
                    anchor_r_w_per_slot.append(None)
                    anchor_g_attn_per_slot.append(None)

            any_anchor_capture = any(m is not None for m in anchor_step_pos_per_slot)
            results = [_pkg.BatchStepResult(logits_1d=_pkg.torch.empty(0)) for _ in range(b_sz)]

            def _vec_1d(t_1d: torch.Tensor) -> list[float]:
                return [float(x) for x in t_1d.detach().to("cpu", dtype=_pkg.torch.float32).tolist()]

            def _attn_and_post_conv_batched(
                ctx: VisitCallContext,
                q_in: torch.Tensor,
                k_in: torch.Tensor,
                v_in: torch.Tensor,
            ) -> torch.Tensor:
                lyr = ctx.decoder_layer
                c_idx = ctx.cache_layer_idx
                v_step = ctx.visit_idx
                g_pos = global_visit_pos.get(v_step)
                if fused_pb is not None:
                    out_cat = fused_pb.forward_decode_attn_and_post_conv_1tok(
                        ctx.layer_idx,
                        c_idx,
                        q_in,
                        k_in,
                        v_in,
                        pos_ids_per_slot,
                        [c.slot.cache for c in cursors],
                        eng.decode_kernels,
                    )
                elif b_sz > 1 and hasattr(eng.decode_kernels, "_get_layer_pack"):
                    out_cat = forward_batched_base_attn_and_post_conv_1tok(
                        eng.decode_kernels, lyr, c_idx, q_in, k_in, v_in, pos_ids_per_slot, [c.slot.cache for c in cursors]
                    )
                else:
                    attn_parts = [
                        eng.decode_kernels.forward_layer_attn_and_post_conv_1tok(
                            lyr,
                            q_in[b_i : b_i + 1],
                            k_in[b_i : b_i + 1],
                            v_in[b_i : b_i + 1],
                            pos_ids_per_slot[b_i],
                            cur.slot.cache,
                            c_idx,
                        )
                        for b_i, cur in enumerate(cursors)
                    ]
                    out_cat = attn_parts[0] if b_sz == 1 else _pkg.torch.cat(attn_parts, dim=0)
                for b_i, cur in enumerate(cursors):
                    q_b = q_in[b_i : b_i + 1]
                    attn_mod = (
                        fused_pb.self_attn_for_row(ctx.layer_idx, b_i) if fused_pb is not None else lyr.self_attn
                    )
                    if v_step == total_steps - 1 and cur.clause_token_spans and cur.clause_mass_acc is not None:
                        _pkg.compute_l23_post_sink_clause_mass_step(
                            attn_mod,
                            q_b,
                            pos_ids_per_slot[b_i],
                            cur.slot.cache.layers[c_idx].keys,
                            cur.clause_token_spans,
                            cur.clause_mass_acc,
                        )
                    g_buf = anchor_g_attn_per_slot[b_i]
                    if g_pos is not None and g_buf is not None and cur.anchor_named_spans:
                        _pkg._compute_per_head_global_span_mass_1tok(
                            attn_mod,
                            q_b,
                            pos_ids_per_slot[b_i],
                            cur.slot.cache.layers[c_idx].keys,
                            cur.anchor_named_spans,
                            g_buf[g_pos],
                        )
                return out_cat

            def _post_mlp_conv_batched(ctx: VisitCallContext, mlp_out: torch.Tensor) -> torch.Tensor:
                if b_sz > 1 and hasattr(eng.decode_kernels, "_get_layer_pack"):
                    return forward_batched_post_mlp_conv_1tok(
                        eng.decode_kernels, ctx.decoder_layer, ctx.cache_layer_idx, mlp_out, [c.slot.cache for c in cursors]
                    )
                post_parts = [
                    eng.decode_kernels.forward_post_mlp_conv_1tok(
                        ctx.decoder_layer, mlp_out[b_i : b_i + 1], cursors[b_i].slot.cache, ctx.cache_layer_idx
                    )
                    for b_i in range(b_sz)
                ]
                return post_parts[0] if b_sz == 1 else _pkg.torch.cat(post_parts, dim=0)

            def _sidecar_hook(
                v_step: int,
                layer_idx: int,
                post_mlp: torch.Tensor,
                z_pre: torch.Tensor,
            ) -> torch.Tensor:
                return self._apply_batched_sidecar_at_visit(
                    v_step,
                    layer_idx,
                    post_mlp,
                    z_pre,
                    resolved_banks,
                    slot_sidecar_banks=slot_sidecar_banks,
                )

            def _execute_batched_visit(ctx: VisitCallContext) -> LayerVisitResult:
                want_router_here = any_anchor_capture and any(
                    m is not None and ctx.visit_idx in m for m in anchor_step_pos_per_slot
                )
                v_res = _pkg.execute_visit_subblocks(
                    ctx,
                    attn_and_post_conv_fn=_attn_and_post_conv_batched,
                    post_mlp_conv_fn=_post_mlp_conv_batched,
                    post_mlp_hook=_sidecar_hook,
                    capture_router=want_router_here,
                )
                v_step = ctx.visit_idx
                h_out = v_res.hidden_states
                z_pre = v_res.mlp_in
                assert z_pre is not None

                if any(
                    (c.active_thinking or c.observe_passive_v41)
                    and c.deflator is not None
                    and v_step == c.deflator.target_visit
                    for c in cursors
                ):
                    h_cloned: torch.Tensor | None = None
                    for b_i, cur in enumerate(cursors):
                        if cur.deflator is None or v_step != cur.deflator.target_visit:
                            continue
                        if cur.active_thinking:
                            upd = cur.deflator.step_visit(v_step, h_out[b_i : b_i + 1], active_thinking=True)
                            if upd is not h_out[b_i : b_i + 1]:
                                if h_cloned is None:
                                    h_cloned = h_out.clone()
                                h_cloned[b_i : b_i + 1] = upd
                        elif cur.observe_passive_v41:
                            cur.deflator.observe_passive_turn_vector(h_out[b_i : b_i + 1])
                    if h_cloned is not None:
                        h_out = h_cloned
                        v_res.hidden_states = h_out

                for b_i, cur in enumerate(cursors):
                    st_map = site_targets_per_slot[b_i]
                    lt_map = layer_targets_per_slot[b_i]
                    if v_step in st_map or v_step in lt_map:
                        rec: dict[str, list[float]] = {"pre_mlp": _vec_1d(z_pre[b_i, 0])}
                        if cur.capture_residual:
                            rec["residual"] = _vec_1d(h_out[b_i, 0])
                        if v_step in st_map:
                            results[b_i].captured_sites[st_map[v_step]] = rec
                        if v_step in lt_map:
                            results[b_i].captured_layers[lt_map[v_step]] = dict(rec)

                    anc_map = anchor_step_pos_per_slot[b_i]
                    if anc_map is not None and v_step in anc_map:
                        anc_pos = anc_map[v_step]
                        z_buf = anchor_z_per_slot[b_i]
                        h_buf = anchor_h_per_slot[b_i]
                        assert z_buf is not None and h_buf is not None
                        z_buf[anc_pos].copy_(z_pre[b_i, 0].detach().to(dtype=_pkg.torch.bfloat16))
                        h_buf[anc_pos].copy_(h_out[b_i, 0].detach().to(dtype=_pkg.torch.bfloat16))
                        r_ids_buf = anchor_r_ids_per_slot[b_i]
                        r_w_buf = anchor_r_w_per_slot[b_i]
                        if (
                            r_ids_buf is not None
                            and r_w_buf is not None
                            and v_res.router_indices is not None
                            and v_res.router_weights is not None
                        ):
                            ri_b = v_res.router_indices.view(b_sz, -1)[b_i]
                            rw_b = v_res.router_weights.view(b_sz, -1)[b_i]
                            k_cp = min(8, int(ri_b.shape[0]))
                            r_ids_buf[anc_pos, :k_cp].copy_(ri_b[:k_cp].to(dtype=_pkg.torch.int32))
                            r_w_buf[anc_pos, :k_cp].copy_(rw_b[:k_cp].to(dtype=_pkg.torch.float32))

                return v_res

            any_embed_ov = any(getattr(sb, "has_embed_overlay", False) for sb in slot_sidecar_banks)
            any_unembed_ov = any(getattr(sb, "has_unembed_overlay", False) for sb in slot_sidecar_banks)
            same_sb = all(sb is slot_sidecar_banks[0] for sb in slot_sidecar_banks)

            def _batched_embed_overlay(inp_b: torch.Tensor, raw_e: torch.Tensor) -> torch.Tensor:
                if same_sb:
                    return slot_sidecar_banks[0].apply_embed_overlay(inp_b, raw_e)
                parts = [
                    (
                        sb_i.apply_embed_overlay(inp_b[i : i + 1], raw_e[i : i + 1])
                        if getattr(sb_i, "has_embed_overlay", False)
                        else raw_e[i : i + 1]
                    )
                    for i, sb_i in enumerate(slot_sidecar_banks)
                ]
                return _pkg.torch.cat(parts, dim=0)

            def _batched_unembed_overlay(normed_h: torch.Tensor, raw_l: torch.Tensor) -> torch.Tensor:
                if same_sb:
                    return slot_sidecar_banks[0].apply_unembed_overlay(normed_h, raw_l)
                parts = [
                    (
                        sb_i.apply_unembed_overlay(normed_h[i : i + 1], raw_l[i : i + 1])
                        if getattr(sb_i, "has_unembed_overlay", False)
                        else raw_l[i : i + 1]
                    )
                    for i, sb_i in enumerate(slot_sidecar_banks)
                ]
                return _pkg.torch.cat(parts, dim=0)

            with _pkg.torch.no_grad():
                input_ids = (
                    _pkg.torch.full((1, 1), int(cursors[0].token_id), dtype=_pkg.torch.long, device=dev)
                    if b_sz == 1
                    else _pkg.torch.cat(
                        [_pkg.torch.full((1, 1), int(c.token_id), dtype=_pkg.torch.long, device=dev) for c in cursors],
                        dim=0,
                    )
                )
                position_ids = pos_ids_per_slot[0] if b_sz == 1 else _pkg.torch.cat(pos_ids_per_slot, dim=0)
                with fused_pb.activate() if fused_pb is not None else nullcontext():
                    pass_out = _pkg.run_48_visit_pass(
                        model,
                        input_ids,
                        position_ids=position_ids,
                        use_cache=False,
                        logits_to_keep=1,
                        return_logits=True,
                        layer_executor=_execute_batched_visit,
                        build_hf_masks=False,
                        embed_overlay_fn=_batched_embed_overlay if any_embed_ov else None,
                        unembed_overlay_fn=_batched_unembed_overlay if any_unembed_ov else None,
                        topology=topo,
                    )
                assert pass_out.logits is not None
                logits_batch = pass_out.logits  # [B, 1, V]

                for b_i, cur in enumerate(cursors):
                    actual_seq_len = int(cur.slot.cache.get_seq_length())
                    expected_seq_len = prev_seq_lens[b_i] + 1
                    if actual_seq_len != expected_seq_len:
                        raise RuntimeError(
                            f"step_decode_batch cache length mismatch on batch index {b_i}: "
                            f"expected {expected_seq_len}, observed {actual_seq_len}"
                        )

                for b_i, cur in enumerate(cursors):
                    if hasattr(eng, "_record_slot_overlay_forward"):
                        eng._record_slot_overlay_forward(
                            cur.slot, slot_sidecar_banks[b_i], prior_seq_len=prev_seq_lens[b_i]
                        )
                    if cur.record_token:
                        eng._record_forwarded_tokens(cur.slot, cur.resolved_bank, [int(cur.token_id)])
                    l_1d = logits_batch[b_i, 0, :].detach().float()
                    cur.slot.last_logits = l_1d
                    cur.slot.last_captured_sites = dict(results[b_i].captured_sites)
                    cur.slot.last_captured_layers = dict(results[b_i].captured_layers)
                    results[b_i].logits_1d = l_1d
                    results[b_i].tok_idx = prev_seq_lens[b_i]
                    results[b_i].token_id = int(cur.token_id)
                    results[b_i].anchor_mlp_in_bf16 = anchor_z_per_slot[b_i]
                    results[b_i].anchor_resid_post_bf16 = anchor_h_per_slot[b_i]
                    results[b_i].anchor_router_ids_i32 = anchor_r_ids_per_slot[b_i]
                    results[b_i].anchor_router_weights_f32 = anchor_r_w_per_slot[b_i]
                    results[b_i].anchor_global_attn_f32 = anchor_g_attn_per_slot[b_i]
                    results[b_i].anchor_global_visits = global_visits_tuple if anchor_g_attn_per_slot[b_i] is not None else ()

            return results
        except BaseException as exc:
            poison_fn = getattr(eng, "_poison_slot", None)
            reason = f"step_decode_batch failed: {exc}"
            for cur in cursors:
                if callable(poison_fn):
                    poison_fn(cur.slot, reason)
                elif hasattr(cur.slot, "mark_poisoned"):
                    cur.slot.mark_poisoned(reason)
            raise
