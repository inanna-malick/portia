"""Single-GEMM bank-ID gather lowering for `phase_brakes` across mixed-stance `[B, 1, D]` decode batches.

Lowers per-bank `router_nudges`, `router_repoints`, `.bss` `_FurnishedExperts` quiet alcoves, and
`antitilt` / `antitilts` (`geodesic_heads`, `sink_proj`, `o_proj.gate_proj`) into pre-stacked
`[num_banks, ...]` tables cached on `(id(base_model), id(sidecar_bank))`. Concurrent slots in
distinct cognitive stances (`Base`, `ExoRole:*`, `Prefill:*`, `OrientTrunk`, `ExoPayload:*`) share
one physical `[B, 1, D]` MoE + Q/K/V/O weight read per decode step (`< 0.1%` VRAM overhead).
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from typing import Any
import weakref

import torch
from torch import nn
from torch.nn import functional as F

from worker_common.inkling_loop_pass import (
    UnwrappedInklingBackbone,
    run_48_visit_pass,
    unwrap_inkling_text_backbone,
)

from ..attention_kernels import (
    _get_compiled,
    _global_proj_and_dyn_conv_raw,
    _pad_batch_dim,
    _short_conv_step_raw,
    _swa_proj_and_conv_raw,
    pad_batch_bucket,
)
from .brakes import _module_view, bind_brakes


_ACTIVE_BANK_IDS: ContextVar[torch.Tensor | None] = ContextVar("_ACTIVE_BANK_IDS", default=None)
_GATHER_TABLE_CACHE_CAP: int = 16
_GATHER_TABLE_CACHE: OrderedDict[tuple[int, int], _PhaseBankGatherTable] = OrderedDict()


def _expand_row_bank_ids(bank_ids: torch.Tensor, total_rows: int) -> torch.Tensor:
    b_sz = int(bank_ids.shape[0])
    if total_rows == b_sz:
        return bank_ids
    if b_sz <= 0 or total_rows % b_sz != 0:
        raise ValueError(f"BatchedPhaseBrakeModel row count {total_rows} not divisible by batch size {b_sz}")
    return bank_ids.unsqueeze(1).expand(b_sz, total_rows // b_sz).reshape(-1)


def _unwrap_furnished_experts(experts_mod: nn.Module) -> tuple[nn.Module, dict[int, tuple[torch.Tensor, torch.Tensor]]]:
    """Unwrap nested `_FurnishedExperts` views to `(root_stock_experts, {expert_idx: (gate_up, down)})`."""
    chain: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = []
    cur: Any = experts_mod
    while hasattr(cur, "rows") and hasattr(cur, "base") and isinstance(cur.rows, dict):
        chain.append(cur.rows)
        cur = cur.base
    merged: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for rows_map in reversed(chain):
        for exp_idx, pair in rows_map.items():
            merged[int(exp_idx)] = pair
    return cur, merged


class _BankIdStateCell:
    """Holds fallback `bank_ids` when `BatchedPhaseBrakeModel` is invoked outside `activate()`."""

    __slots__ = ("default_bank_ids",)

    def __init__(self) -> None:
        self.default_bank_ids: torch.Tensor | None = None

    def resolve(self, device: torch.device) -> torch.Tensor:
        ids = _ACTIVE_BANK_IDS.get()
        if ids is None:
            ids = self.default_bank_ids
        if ids is None:
            raise RuntimeError("BatchedPhaseBrakeModel invoked without bound row_banks / bank_ids")
        return ids if ids.device == device else ids.to(device=device)


class _BatchedPhaseRouterGate(nn.Module):
    """Bank-gathered `Inkling2LoopTopKRouter` preserving exact post-`score_fn` bias top-k semantics."""

    def __init__(self, base_gate: nn.Module, gate_models: Sequence[nn.Module], state_cell: _BankIdStateCell) -> None:
        super().__init__()
        self._state_cell = state_cell
        self.top_k = int(base_gate.top_k)
        self.num_experts = int(base_gate.num_experts)
        self.hidden_dim = int(base_gate.hidden_dim)
        self.score_fn = base_gate.score_fn
        self.routed_scaling_factor = float(base_gate.routed_scaling_factor)
        self.weight = base_gate.weight
        self.e_score_correction_bias = base_gate.e_score_correction_bias

        w0 = base_gate.weight.detach().float()
        b0 = base_gate.e_score_correction_bias.detach().float()
        has_w_diff = any(not torch.equal(g.weight.detach().float(), w0) for g in gate_models[1:])
        stacked_w = torch.stack([g.weight.detach().float() for g in gate_models], dim=0).contiguous() if has_w_diff else None
        stacked_b = torch.stack([g.e_score_correction_bias.detach().float() for g in gate_models], dim=0).contiguous()
        self.register_buffer("stacked_gate_w", stacked_w, persistent=False)
        self.register_buffer("stacked_gate_bias", stacked_b, persistent=False)
        self.has_weight_diff = has_w_diff
        self.has_bias_diff = any(not torch.equal(g.e_score_correction_bias.detach().float(), b0) for g in gate_models[1:])

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = hidden_states.float().reshape(-1, self.hidden_dim)
        bank_ids = _expand_row_bank_ids(self._state_cell.resolve(flat.device), int(flat.shape[0]))
        if self.stacked_gate_w is not None:
            gw = self.stacked_gate_w if self.stacked_gate_w.device == flat.device else self.stacked_gate_w.to(flat.device)
            logits = torch.einsum("bd,bed->be", flat, gw.index_select(0, bank_ids))
        else:
            wb = self.weight.float()
            logits = F.linear(flat, wb if wb.device == flat.device else wb.to(flat.device))
        scores = self.score_fn(logits)
        gb = self.stacked_gate_bias if self.stacked_gate_bias.device == flat.device else self.stacked_gate_bias.to(flat.device)
        indices = torch.topk(scores + gb.index_select(0, bank_ids), self.top_k, dim=-1, sorted=False).indices
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return logits, weights * self.routed_scaling_factor, indices


class _BatchedFurnishedExperts(nn.Module):
    """Row-masked `.bss` alcove dispatcher sharing one single `stock_experts` call across all `B` rows."""

    def __init__(
        self,
        stock_experts: nn.Module,
        per_bank_alcoves: Sequence[dict[int, tuple[torch.Tensor, torch.Tensor]]],
        state_cell: _BankIdStateCell,
    ) -> None:
        super().__init__()
        self.base = stock_experts
        self._state_cell = state_cell
        self.hidden_dim = stock_experts.hidden_dim
        self.num_experts = stock_experts.num_experts
        self.intermediate_dim = stock_experts.intermediate_dim

        num_banks = len(per_bank_alcoves)
        grouped: OrderedDict[tuple[int, int, int], tuple[int, list[bool], torch.Tensor, torch.Tensor]] = OrderedDict()
        for p_idx, alc_map in enumerate(per_bank_alcoves):
            for exp_idx, (gate_up, down) in alc_map.items():
                sig = (int(exp_idx), int(gate_up.data_ptr()), int(down.data_ptr()))
                entry = grouped.get(sig)
                if entry is None:
                    owners = [False] * num_banks
                    owners[p_idx] = True
                    grouped[sig] = (int(exp_idx), owners, gate_up.detach(), down.detach())
                else:
                    entry[1][p_idx] = True

        self._entries: list[int] = []
        for idx_i, (exp_idx, owners, gate_up, down) in enumerate(grouped.values()):
            self.register_buffer(f"_owner_mask_{idx_i}", torch.tensor(owners, dtype=torch.bool, device=gate_up.device), persistent=False)
            self.register_buffer(f"_gate_up_{idx_i}", gate_up, persistent=False)
            self.register_buffer(f"_down_{idx_i}", down, persistent=False)
            self._entries.append(exp_idx)

    def _apply_gate(self, x: torch.Tensor) -> torch.Tensor:
        return self.base._apply_gate(x)

    def forward(self, x: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        row_bank_ids = _expand_row_bank_ids(self._state_cell.resolve(x.device), int(x.shape[0]))
        mask = torch.ones_like(indices, dtype=torch.bool)
        contribution = torch.zeros_like(x, dtype=torch.float32)

        for idx_i, exp_idx in enumerate(self._entries):
            owner_mask: torch.Tensor = getattr(self, f"_owner_mask_{idx_i}")
            gate_up: torch.Tensor = getattr(self, f"_gate_up_{idx_i}")
            down: torch.Tensor = getattr(self, f"_down_{idx_i}")
            if owner_mask.device != x.device:
                owner_mask = owner_mask.to(device=x.device)
            owns = owner_mask.index_select(0, row_bank_ids)
            hit = (indices == exp_idx) & owns.unsqueeze(-1)
            mask = mask & ~hit
            weight = (weights * hit).sum(dim=-1, keepdim=True)
            gu = gate_up if (gate_up.device == x.device and gate_up.dtype == x.dtype) else gate_up.to(x.device, x.dtype)
            dn = down if (down.device == x.device and down.dtype == x.dtype) else down.to(x.device, x.dtype)
            alc_contrib = (F.linear(self.base._apply_gate(F.linear(x, gu)), dn) * weight).float()
            contribution = contribution + torch.where(owns.unsqueeze(-1), alc_contrib, torch.zeros_like(alc_contrib))

        return (self.base(x, indices, weights * mask).float() + contribution).to(x.dtype)


class _BatchedRowSubsetLinear(nn.Module):
    """Bias-free linear layer gathering only modified head rows `[P, M, D]` (`M << out_features`)."""

    def __init__(
        self,
        base_linear: nn.Module,
        bank_linears: Sequence[nn.Module],
        mod_rows: torch.Tensor,
        state_cell: _BankIdStateCell,
    ) -> None:
        super().__init__()
        self._state_cell = state_cell
        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        self.weight = base_linear.weight
        self.bias = None
        self.mod_count = int(mod_rows.numel())
        self.register_buffer("mod_rows", mod_rows.long().contiguous(), persistent=False)
        stacked = torch.stack([lin.weight.detach().index_select(0, mod_rows) for lin in bank_linears], dim=0).contiguous()
        self.register_buffer("stacked_mod_w", stacked, persistent=False)

    def project_modified(self, x: torch.Tensor, bank_ids: torch.Tensor) -> torch.Tensor:
        sw = self.stacked_mod_w
        if sw.device != x.device or sw.dtype != x.dtype:
            sw = sw.to(device=x.device, dtype=x.dtype)
        w_sel = sw.index_select(0, bank_ids)
        if x.ndim == 3:
            return torch.einsum("bsd,bmd->bsm", x, w_sel)
        x_3d = x.reshape(int(bank_ids.shape[0]), -1, self.in_features)
        return torch.einsum("bsd,bmd->bsm", x_3d, w_sel).reshape(int(x.shape[0]), self.mod_count)

    def forward_with_bank_ids(self, x: torch.Tensor, bank_ids: torch.Tensor) -> torch.Tensor:
        mod_out = self.project_modified(x, bank_ids)
        if self.mod_count == self.out_features:
            return mod_out
        bw = self.weight if (self.weight.device == x.device and self.weight.dtype == x.dtype) else self.weight.to(x.device, x.dtype)
        out = F.linear(x, bw)
        idx = self.mod_rows if self.mod_rows.device == x.device else self.mod_rows.to(device=x.device)
        out.index_copy_(-1, idx, mod_out.to(dtype=out.dtype))
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_bank_ids(x, self._state_cell.resolve(x.device))


def _find_modified_linear_rows(bank_linears: Sequence[nn.Module]) -> torch.Tensor | None:
    w0 = bank_linears[0].weight.detach()
    diff_mask = torch.zeros((int(w0.shape[0]),), dtype=torch.bool, device=w0.device)
    for lin in bank_linears[1:]:
        diff_mask |= (lin.weight.detach() != w0).any(dim=-1)
    if not bool(diff_mask.any().item()):
        return None
    return torch.nonzero(diff_mask, as_tuple=False).squeeze(-1).long()


class _PhaseBankGatherTable:
    """Cached pre-stacked gather tables and fused `_module_view` backbone for `(base_model, sidecar_bank)`."""

    def __init__(self, base_model: Any, sidecar_bank: Any) -> None:
        self._base_model_ref = weakref.ref(base_model)
        self._sidecar_bank_ref = weakref.ref(sidecar_bank)
        self.state_cell = _BankIdStateCell()

        base_bb = unwrap_inkling_text_backbone(sidecar_bank.effective_model(base_model, bank="Base"))
        self.base_backbone: UnwrappedInklingBackbone = base_bb

        pb_map: dict[str, Any] = dict(getattr(sidecar_bank, "_phase_braked_backbones", {}) or {})
        if not pb_map and getattr(sidecar_bank, "_phase_brake_specs", None):
            base_for_phase = sidecar_bank._braked_backbone if sidecar_bank._braked_backbone is not None else base_model
            for pb_key, pb_spec in sidecar_bank._phase_brake_specs.items():
                pb_map[pb_key] = bind_brakes(base_for_phase, pb_spec, stock_model=base_model)

        self.signature = (
            id(getattr(sidecar_bank, "_braked_backbone", None)),
            tuple((k, id(v)) for k, v in sorted(pb_map.items())),
        )
        phase_names = sorted(k for k in pb_map if k != "Base")
        self.bank_names: tuple[str, ...] = ("Base", *phase_names)
        self.bank_to_id: dict[str, int] = {name: idx for idx, name in enumerate(self.bank_names)}
        self.bank_backbones: tuple[UnwrappedInklingBackbone, ...] = (
            base_bb,
            *(unwrap_inkling_text_backbone(pb_map[name]) for name in phase_names),
        )
        self.num_banks = len(self.bank_names)
        self.sink_gathers: dict[int, _BatchedRowSubsetLinear] = {}
        self.ogate_gathers: dict[int, _BatchedRowSubsetLinear] = {}
        self.router_gathers: dict[int, _BatchedPhaseRouterGate] = {}
        self.alcove_gathers: dict[int, _BatchedFurnishedExperts] = {}

        base_tm = base_bb.text_model
        fused_tm = _module_view(base_tm)
        fused_layers = list(base_tm.layers)

        for layer_idx, base_lyr in enumerate(fused_layers):
            bank_lyrs = [bb.text_model.layers[layer_idx] for bb in self.bank_backbones]
            gates = [ly.mlp.gate for ly in bank_lyrs]
            w0, b0 = gates[0].weight.detach().float(), gates[0].e_score_correction_bias.detach().float()
            gate_diff = any(
                not torch.equal(g.weight.detach().float(), w0)
                or not torch.equal(g.e_score_correction_bias.detach().float(), b0)
                for g in gates[1:]
            )
            unwrapped_exps = [_unwrap_furnished_experts(ly.mlp.experts) for ly in bank_lyrs]
            stock_exp = unwrapped_exps[0][0]
            if any(root is not stock_exp for root, _ in unwrapped_exps[1:]):
                raise ValueError(f"Layer {layer_idx} banks do not share a common stock experts table")
            any_alcoves = any(bool(alc_map) for _, alc_map in unwrapped_exps)

            sink_linears = [ly.self_attn.sink_proj for ly in bank_lyrs]
            mod_sink_rows = _find_modified_linear_rows(sink_linears)
            ogate_linears = [ly.self_attn.o_proj.gate_proj for ly in bank_lyrs]
            mod_ogate_rows = _find_modified_linear_rows(ogate_linears)

            if not (gate_diff or any_alcoves or mod_sink_rows is not None or mod_ogate_rows is not None):
                continue

            lyr_view = _module_view(base_lyr)
            if gate_diff or any_alcoves:
                mlp_view = _module_view(base_lyr.mlp)
                if gate_diff:
                    rg = _BatchedPhaseRouterGate(gates[0], gates, self.state_cell)
                    mlp_view.gate = rg
                    self.router_gathers[layer_idx] = rg
                if any_alcoves:
                    fe = _BatchedFurnishedExperts(stock_exp, [alc for _, alc in unwrapped_exps], self.state_cell)
                    mlp_view.experts = fe
                    self.alcove_gathers[layer_idx] = fe
                lyr_view.mlp = mlp_view

            if mod_sink_rows is not None or mod_ogate_rows is not None:
                attn_view = _module_view(base_lyr.self_attn)
                if mod_sink_rows is not None:
                    sg = _BatchedRowSubsetLinear(sink_linears[0], sink_linears, mod_sink_rows, self.state_cell)
                    attn_view.sink_proj = sg
                    self.sink_gathers[layer_idx] = sg
                if mod_ogate_rows is not None:
                    og = _BatchedRowSubsetLinear(ogate_linears[0], ogate_linears, mod_ogate_rows, self.state_cell)
                    o_proj_view = _module_view(base_lyr.self_attn.o_proj)
                    o_proj_view.gate_proj = og
                    attn_view.o_proj = o_proj_view
                    self.ogate_gathers[layer_idx] = og
                lyr_view.self_attn = attn_view

            fused_layers[layer_idx] = lyr_view

        fused_tm.layers = nn.ModuleList(fused_layers)
        self.fused_backbone: UnwrappedInklingBackbone = replace(base_bb, text_model=fused_tm)

    def matches(self, base_model: Any, sidecar_bank: Any) -> bool:
        if self._base_model_ref() is not base_model or self._sidecar_bank_ref() is not sidecar_bank:
            return False
        pb_map = getattr(sidecar_bank, "_phase_braked_backbones", {}) or {}
        if pb_map:
            cur_sig = (id(getattr(sidecar_bank, "_braked_backbone", None)), tuple((k, id(v)) for k, v in sorted(pb_map.items())))
            return cur_sig == self.signature
        return True

    def resolve_bank_ids(
        self, sidecar_bank: Any, row_banks: Sequence[str], *, device: torch.device | str | None = None
    ) -> tuple[tuple[int, ...], torch.Tensor]:
        dev = torch.device(device) if device is not None else self.base_backbone.text_model.embed_tokens.weight.device
        ids = tuple(self.bank_to_id.get(sidecar_bank.resolve_bank_key(b_name), 0) for b_name in row_banks)
        return ids, torch.tensor(ids, dtype=torch.long, device=dev)


def _get_or_build_gather_table(base_model: Any, sidecar_bank: Any) -> _PhaseBankGatherTable:
    key = (id(base_model), id(sidecar_bank))
    cached = _GATHER_TABLE_CACHE.get(key)
    if cached is not None and cached.matches(base_model, sidecar_bank):
        _GATHER_TABLE_CACHE.move_to_end(key)
        return cached
    built = _PhaseBankGatherTable(base_model, sidecar_bank)
    _GATHER_TABLE_CACHE[key] = built
    _GATHER_TABLE_CACHE.move_to_end(key)
    while len(_GATHER_TABLE_CACHE) > _GATHER_TABLE_CACHE_CAP:
        _GATHER_TABLE_CACHE.popitem(last=False)
    return built


def clear_phase_bank_gather_cache() -> None:
    """Clear cached `_PhaseBankGatherTable` entries."""
    _GATHER_TABLE_CACHE.clear()


def can_fuse_phase_brake_batch(
    sidecar_banks: Sequence[Any], row_banks: Sequence[str], *, expected_loop_passes: int | None = None
) -> bool:
    """Return `True` when `B >= 2` decode cursors share one pure `Base` + `phase_brakes` `VisitStepSidecarBank`."""
    if len(sidecar_banks) <= 1 or len(sidecar_banks) != len(row_banks):
        return False
    sb0 = sidecar_banks[0]
    if sb0 is None or any(sb is not sb0 for sb in sidecar_banks[1:]):
        return False
    if not getattr(sb0, "_phase_braked_backbones", None) and not getattr(sb0, "_phase_brake_specs", None):
        return False
    if expected_loop_passes is not None:
        sb_topo = getattr(sb0, "topology", None)
        if sb_topo is not None and int(sb_topo.loop_passes) != int(expected_loop_passes):
            return False
    return all(not sb0.has_active_sidecar(b_name) for b_name in row_banks)


def resolve_decode_batch_fusion(
    base_model: Any,
    cursor_sbs: Sequence[Any],
    cursor_banks: Sequence[str],
    *,
    loop_passes: int,
    device: torch.device | str | None = None,
) -> tuple[list[list[int]], BatchedPhaseBrakeModel | None, Any]:
    """Partition `B` decode cursors into compatible forward groups and build `BatchedPhaseBrakeModel` when fused."""
    groups: OrderedDict[Any, list[int]] = OrderedDict()
    last_model: Any = base_model
    eff_models: list[int] = []
    for idx, (sb, b_name) in enumerate(zip(cursor_sbs, cursor_banks, strict=True)):
        last_model = sb.effective_model(base_model, bank=b_name)
        eff_models.append(id(last_model))
        g_key: Any = (
            ("pb", id(sb))
            if (getattr(sb, "_phase_braked_backbones", None) and not sb.has_active_sidecar(b_name))
            else id(last_model)
        )
        groups.setdefault(g_key, []).append(idx)
    if len(groups) > 1:
        return list(groups.values()), None, last_model
    only_key = next(iter(groups))
    if (
        isinstance(only_key, tuple)
        and len(cursor_banks) > 1
        and len(set(eff_models)) > 1
        and can_fuse_phase_brake_batch(cursor_sbs, cursor_banks, expected_loop_passes=loop_passes)
    ):
        fused = BatchedPhaseBrakeModel.for_batch(base_model, cursor_sbs[0], cursor_banks, device=device)
        return [list(range(len(cursor_banks)))], fused, fused.backbone
    return [list(range(len(cursor_banks)))], None, last_model


class BatchedPhaseBrakeModel(nn.Module):
    """Non-invasive `[B, 1, D]` single-GEMM wrapper fusing `Base` + `phase_brakes` views across rows."""

    def __init__(
        self,
        base_model: Any,
        sidecar_bank: Any,
        row_banks: Sequence[str] | None = None,
        *,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self._table = _get_or_build_gather_table(base_model, sidecar_bank)
        self._sidecar_bank = sidecar_bank
        self.backbone: UnwrappedInklingBackbone = self._table.fused_backbone
        self.text_model = self.backbone.text_model
        self.model = self.backbone.text_model
        self.lm_head = self.backbone.lm_head
        self.text_config = self.backbone.text_config
        self.config = self.backbone.text_config
        self.logit_softcap = self.backbone.logit_softcap
        self._bank_id_tuple: tuple[int, ...] = ()
        self._bank_ids: torch.Tensor | None = None
        if row_banks is not None:
            self.bind_batch(row_banks, device=device)

    @classmethod
    def for_batch(
        cls, base_model: Any, sidecar_bank: Any, row_banks: Sequence[str], *, device: torch.device | str | None = None
    ) -> BatchedPhaseBrakeModel:
        return cls(base_model, sidecar_bank, row_banks=row_banks, device=device)

    @property
    def bank_names(self) -> tuple[str, ...]:
        return self._table.bank_names

    @property
    def bank_ids(self) -> torch.Tensor | None:
        return self._bank_ids

    @property
    def gather_table(self) -> _PhaseBankGatherTable:
        return self._table

    def bind_batch(self, row_banks: Sequence[str], *, device: torch.device | str | None = None) -> BatchedPhaseBrakeModel:
        id_tuple, ids_t = self._table.resolve_bank_ids(self._sidecar_bank, row_banks, device=device)
        self._bank_id_tuple = id_tuple
        self._bank_ids = ids_t
        self._table.state_cell.default_bank_ids = ids_t
        return self

    @contextmanager
    def activate(
        self, row_banks: Sequence[str] | None = None, *, device: torch.device | str | None = None
    ) -> Iterator[BatchedPhaseBrakeModel]:
        if row_banks is not None:
            self.bind_batch(row_banks, device=device)
        if self._bank_ids is None:
            raise RuntimeError("BatchedPhaseBrakeModel.activate() requires bound row_banks")
        token = _ACTIVE_BANK_IDS.set(self._bank_ids)
        try:
            yield self
        finally:
            _ACTIVE_BANK_IDS.reset(token)

    def self_attn_for_row(self, layer_idx: int, row_idx: int) -> nn.Module:
        return self._table.bank_backbones[self._bank_id_tuple[row_idx]].text_model.layers[layer_idx].self_attn

    def forward_decode_attn_and_post_conv_1tok(
        self,
        layer_idx: int,
        cache_layer_idx: int,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        pos_ids_per_slot: Sequence[torch.Tensor],
        caches: Sequence[Any],
        decode_kernels: Any,
    ) -> torch.Tensor:
        """Execute `Q/K/V/RelBias/O` projections ONCE across `[B, 1, D]` while gathering modified
        `sink_proj` / `o_proj.gate_proj` head slices per row and updating per-slot unpadded KV caches."""
        b_orig, _, d_model = q_in.shape
        b_pad = pad_batch_bucket(b_orig)
        dev = q_in.device
        k_sz = int(decode_kernels.text_config.conv_kernel_size)
        pack = decode_kernels._get_layer_pack(self._table.base_backbone.text_model.layers[layer_idx])
        bank_ids = self._table.state_cell.resolve(dev)
        if int(bank_ids.shape[0]) != b_orig:
            raise ValueError(f"Expected {b_orig} bank_ids, got {int(bank_ids.shape[0])}")

        q_pad, k_pad, v_pad = _pad_batch_dim(q_in, b_pad), _pad_batch_dim(k_in, b_pad), _pad_batch_dim(v_in, b_pad)
        k_prev = _pad_batch_dim(
            torch.cat([decode_kernels._read_or_zeros_conv(caches[b].layers[cache_layer_idx], 0, 1, pack.c_kv, k_sz, dev) for b in range(b_orig)], dim=0),
            b_pad,
        )
        v_prev = _pad_batch_dim(
            torch.cat([decode_kernels._read_or_zeros_conv(caches[b].layers[cache_layer_idx], 1, 1, pack.c_kv, k_sz, dev) for b in range(b_orig)], dim=0),
            b_pad,
        )
        if pack.is_sliding:
            proj_fn = _get_compiled("swa_proj_conv", _swa_proj_and_conv_raw, dev, enabled=decode_kernels.use_compile)
            q_st, k_st, v_st, k_next, v_next, rev_rel, sink_l = proj_fn(q_pad, k_pad, v_pad, k_prev, v_prev, *pack.proj_tail_args)
        else:
            pos_cat = pos_ids_per_slot[0] if b_orig == 1 else torch.cat(list(pos_ids_per_slot), dim=0)
            proj_fn = _get_compiled("global_proj_dyn_conv", _global_proj_and_dyn_conv_raw, dev, enabled=decode_kernels.use_compile)
            q_st, k_st, v_st, k_next, v_next, rev_rel, sink_l = proj_fn(
                q_pad, k_pad, v_pad, _pad_batch_dim(pos_cat, b_pad), k_prev, v_prev, *pack.proj_tail_args
            )

        sink_valid = sink_l[:b_orig]
        sink_gather = self._table.sink_gathers.get(layer_idx)
        if sink_gather is not None:
            mod_sink = sink_gather.project_modified(q_in, bank_ids).float().transpose(1, 2).unsqueeze(-1)
            sink_valid = sink_valid.clone()
            idx_s = sink_gather.mod_rows if sink_gather.mod_rows.device == dev else sink_gather.mod_rows.to(dev)
            sink_valid.index_copy_(1, idx_s, mod_sink)

        attn_parts: list[torch.Tensor] = []
        for b_i in range(b_orig):
            c_layer = caches[b_i].layers[cache_layer_idx]
            decode_kernels._write_conv_state(c_layer, 0, k_next[b_i : b_i + 1], k_sz)
            decode_kernels._write_conv_state(c_layer, 1, v_next[b_i : b_i + 1], k_sz)
            full_k, full_v = caches[b_i].update(k_st[b_i : b_i + 1], v_st[b_i : b_i + 1], cache_layer_idx)
            if pack.is_sliding:
                ao_b = decode_kernels.swa_kernel.forward_decode_step(
                    q_st[b_i : b_i + 1], full_k, full_v, sink_valid[b_i : b_i + 1], rev_rel[b_i : b_i + 1],
                    valid_kv_len=int(full_k.shape[2]), scaling=pack.scaling,
                )
            else:
                ao_b = decode_kernels.global_kernel.forward_decode_step(
                    q_st[b_i : b_i + 1], full_k, full_v, rev_rel[b_i : b_i + 1], sink_valid[b_i : b_i + 1], scaling=pack.scaling,
                )
            attn_parts.append(ao_b)

        attn_out = attn_parts[0] if b_orig == 1 else torch.cat(attn_parts, dim=0)
        flat = attn_out.transpose(1, 2).reshape(b_orig, 1, -1).to(q_in.dtype)
        ogate_gather = self._table.ogate_gathers.get(layer_idx)
        gate_lin = ogate_gather.forward_with_bank_ids(q_in, bank_ids) if ogate_gather is not None else F.linear(q_in, pack.out_tail_args[0])
        proj = F.linear((flat.float() * torch.sigmoid(gate_lin.float())).to(q_in.dtype), pack.out_tail_args[1])

        p_prev = _pad_batch_dim(
            torch.cat([decode_kernels._read_or_zeros_conv(caches[b].layers[cache_layer_idx], 2, 1, d_model, k_sz, dev) for b in range(b_orig)], dim=0),
            b_pad,
        )
        conv_fn = _get_compiled("post_attn_short_conv", _short_conv_step_raw, dev, enabled=decode_kernels.use_compile)
        post_attn_pad, p_next = conv_fn(_pad_batch_dim(proj, b_pad), p_prev, pack.out_tail_args[2], pack.out_tail_args[3])
        for b_i in range(b_orig):
            decode_kernels._write_conv_state(caches[b_i].layers[cache_layer_idx], 2, p_next[b_i : b_i + 1], k_sz)
        return post_attn_pad[:b_orig]

    def forward(self, input_ids: torch.LongTensor | None = None, *, row_banks: Sequence[str] | None = None, **kwargs: Any) -> Any:
        with self.activate(row_banks):
            return run_48_visit_pass(self.backbone, input_ids, **kwargs)


__all__ = [
    "BatchedPhaseBrakeModel",
    "can_fuse_phase_brake_batch",
    "clear_phase_bank_gather_cache",
    "resolve_decode_batch_fusion",
]
