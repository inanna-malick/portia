"""Intra-layer SwiGLU MLP slot widening, dynamic bank swapping, and MPS -> CPU fallback."""
from __future__ import annotations

from typing import Any

from worker_common.banks import (
    _is_canonical_layer_key,
    canonical_manifest_bank,
    normalize_bank_key,
    resolve_fallback_bank_key,
    validate_mlp_bundle_tensors as validate_bundle_tensors,
)
from worker_common.checkpoint import _resolve_startup_load_dtype, unwrap_text_backbone as _unwrap_language_model
from worker_common.grammar import _is_unconstrained_grammar_spec


class _MlpBankAndDeviceMixin:
    """SwiGLU weight-bank widening, hot-swap mounting, and device fallback methods for `LiveQwen35Engine`."""

    torch: Any
    model: Any
    device: Any
    load_dtype: Any
    d_model: int
    base_intermediate_size: int
    reserved_slots: int
    extended_intermediate_size: int
    modified_layers: set[int]
    cartridges: dict[str, dict[str, list[dict[str, Any]]]]
    permanent_static_layers: dict[str, list[dict[str, Any]]]
    manifest_mode_grammars: dict[str, Any]
    active_bank: str
    _cached_ll_bitmasks: Any
    runtime_provenance: dict[str, Any]

    @staticmethod
    def _iter_bundle_layers(raw_bundle: dict[str, Any]) -> list[tuple[str, str, Any]]:
        banks = raw_bundle.get("banks", {})
        if not isinstance(banks, dict):
            return []
        return [
            (b, l, e)
            for b, bs in banks.items()
            if isinstance(bs, dict)
            for l, e in bs.items()
            if _is_canonical_layer_key(l)
        ]

    def _widen_mlp_layers_once(self, base_m: int, added_slots: int) -> None:
        torch, nn = self.torch, self.torch.nn
        layers = _unwrap_language_model(self.model).layers
        cur_m = int(layers[0].mlp.gate_proj.weight.shape[0])
        if cur_m >= base_m + added_slots:
            self.base_intermediate_size, self.reserved_slots, self.extended_intermediate_size = base_m, added_slots, cur_m
            return
        m_ext = base_m + added_slots
        with torch.no_grad():
            for block in layers:
                blk_mlp = block.mlp
                gw, uw, dw = blk_mlp.gate_proj.weight, blk_mlp.up_proj.weight, blk_mlp.down_proj.weight
                d_model, dtype, dev = int(gw.shape[1]), gw.dtype, gw.device
                ng = nn.Linear(d_model, m_ext, bias=False, device=dev, dtype=dtype)
                nu = nn.Linear(d_model, m_ext, bias=False, device=dev, dtype=dtype)
                nd = nn.Linear(m_ext, d_model, bias=False, device=dev, dtype=dtype)
                ng.weight.zero_()
                nu.weight.zero_()
                nd.weight.zero_()
                ng.weight[:base_m].copy_(gw.detach()[:base_m])
                nu.weight[:base_m].copy_(uw.detach()[:base_m])
                nd.weight[:, :base_m].copy_(dw.detach()[:, :base_m])
                if hasattr(blk_mlp, "intermediate_size"):
                    blk_mlp.intermediate_size = m_ext
                blk_mlp.gate_proj, blk_mlp.up_proj, blk_mlp.down_proj = ng, nu, nd
        self.base_intermediate_size, self.reserved_slots, self.extended_intermediate_size = base_m, m_ext - base_m, m_ext
        if getattr(self.device, "type", "cpu") in ("mps", "cuda"):
            self._release_accelerator_cache()  # type: ignore[attr-defined]

    def _widen_mlp_layers(self, base_m: int, added_slots: int) -> None:
        try:
            self._widen_mlp_layers_once(base_m, added_slots)
        except (NotImplementedError, RuntimeError):
            if getattr(self.device, "type", "cpu") != "mps":
                raise
            self._fallback_mps_to_cpu()
            self._widen_mlp_layers_once(base_m, added_slots)

    def _load_and_widen_cartridge_bundle(self, raw_bundle: dict[str, Any]) -> None:
        validate_bundle_tensors(
            {**raw_bundle, "widened_slots": raw_bundle.get("widened_slots", 128)},
            d_model=self.d_model,
            base_m=self.base_intermediate_size,
            num_layers=len(_unwrap_language_model(self.model).layers),
        )
        self.permanent_static_layers = getattr(self, "permanent_static_layers", {})
        self.manifest_mode_grammars = getattr(self, "manifest_mode_grammars", {})
        max_hi = self.base_intermediate_size
        layer_items = [
            (self.cartridges.setdefault(canonical_manifest_bank(b), {}), l, d)
            for b, l, d in self._iter_bundle_layers(raw_bundle)
        ] + [
            (self.permanent_static_layers, l, d)
            for l, d in raw_bundle.get("permanent_static", {}).items()
            if _is_canonical_layer_key(l)
        ]
        for target_map, lkey, slot_data in layer_items:
            self.modified_layers.add(int(lkey))
            entries = list(slot_data if isinstance(slot_data, list) else [slot_data])
            target_map.setdefault(str(int(lkey)), []).extend(entries)
            max_hi = max([max_hi] + [int(e["slot_hi"]) for e in entries if isinstance(e, dict) and "slot_hi" in e])
        mode_grammars = raw_bundle.get("mode_grammars")
        if isinstance(mode_grammars, dict):
            for mkey, gspec in mode_grammars.items():
                norm_bkey = normalize_bank_key(mkey)
                self.manifest_mode_grammars[norm_bkey] = gspec
                short_key = norm_bkey.split(":", 1)[1] if norm_bkey.startswith("ModePayload:") else str(mkey).strip()
                self.manifest_mode_grammars[short_key] = gspec
        if max_hi > self.base_intermediate_size:
            added = max(int(raw_bundle.get("widened_slots", 128)), max_hi - self.base_intermediate_size)
            self._widen_mlp_layers(self.base_intermediate_size, added)
        self.active_bank = "Uninitialized"

    def resolve_manifest_grammar(self, bank: Any) -> Any | None:
        grammars = getattr(self, "manifest_mode_grammars", None) or {}
        bank_key = normalize_bank_key(bank)
        cands = [bank_key]
        if bank_key.startswith("ModePayload:") and (s := bank_key.split(":", 1)[1]):
            cands.extend([s, s.upper(), s.lower()])
        return next((grammars[k] for k in cands if k in grammars and not _is_unconstrained_grammar_spec(grammars[k])), None)

    def _infer_current_load_dtype(self) -> Any:
        if (dt := getattr(self, "load_dtype", None)) is not None:
            return dt
        layers = getattr(_unwrap_language_model(getattr(self, "model", None)), "layers", None)
        if layers:
            gw = getattr(getattr(layers[0], "mlp", None), "gate_proj", None)
            if gw is not None and hasattr(gw, "weight") and hasattr(gw.weight, "dtype"):
                return gw.weight.dtype
        return _resolve_startup_load_dtype(self.torch)

    def _iter_all_slot_entry_dicts(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for entries in (getattr(self, "permanent_static_layers", None) or {}).values():
            for s in entries if isinstance(entries, list) else [entries]:
                if isinstance(s, dict):
                    out.append(s)
        for layer_map in (getattr(self, "cartridges", None) or {}).values():
            if not isinstance(layer_map, dict):
                continue
            for entries in layer_map.values():
                for s in entries if isinstance(entries, list) else [entries]:
                    if isinstance(s, dict):
                        out.append(s)
        return out

    def _sync_cached_cartridge_tensors(self, dev: Any, dtype: Any) -> None:
        for s in self._iter_all_slot_entry_dicts():
            for k in ("w_gate", "w_up", "w_down"):
                v = s.get(k)
                if isinstance(v, self.torch.Tensor) and (v.device != dev or v.dtype != dtype or not v.is_contiguous()):
                    s[k] = v.detach().to(device=dev, dtype=dtype).contiguous()

    def _fallback_mps_to_cpu(self) -> None:
        cpu_dev = self.torch.device("cpu")
        preferred_dtype = self._infer_current_load_dtype()
        target_dtype = preferred_dtype
        if hasattr(self.model, "to"):
            try:
                self.model.to(cpu_dev, dtype=target_dtype)
            except (NotImplementedError, RuntimeError, TypeError):
                target_dtype = self.torch.float32
                self.model.to(cpu_dev, dtype=target_dtype)
        self.device = cpu_dev
        self.load_dtype = target_dtype
        self.active_bank = "Uninitialized"
        self._cached_ll_bitmasks = None
        self._bitmask_buffer = None
        self._sync_cached_cartridge_tensors(cpu_dev, target_dtype)
        slots, _ = self._ensure_kv_slot_table()  # type: ignore[attr-defined]
        for st in slots.values():
            had_kv_or_tokens = st.past_key_values is not None or bool(st.session_token_ids)
            st.past_key_values = None
            st.needs_kv_rebuild = bool(had_kv_or_tokens and st.session_token_ids)
            if st.last_logits is not None and hasattr(st.last_logits, "detach"):
                logit_dt = (
                    st.last_logits.dtype
                    if getattr(st.last_logits, "dtype", None) in (target_dtype, self.torch.float32)
                    else self.torch.float32
                )
                try:
                    st.last_logits = st.last_logits.detach().to(cpu_dev, dtype=logit_dt)
                except (NotImplementedError, RuntimeError, TypeError):
                    st.last_logits = st.last_logits.detach().to(cpu_dev, dtype=self.torch.float32)
        if isinstance(prov := getattr(self, "runtime_provenance", None), dict):
            prov["device"] = str(cpu_dev)
            prov["dtype"] = str(target_dtype)
        self._release_accelerator_cache()  # type: ignore[attr-defined]

    def _copy_slot_entries(self, layer_idx: int, slot_entries: Any) -> None:
        mlp = _unwrap_language_model(self.model).layers[int(layer_idx)].mlp
        gw = mlp.gate_proj.weight
        dtype, dev = gw.dtype, gw.device
        for s in slot_entries if isinstance(slot_entries, list) else [slot_entries]:
            lo, hi = int(s["slot_lo"]), int(s["slot_hi"])
            for k in ("w_gate", "w_up", "w_down"):
                v = s[k]
                if isinstance(v, self.torch.Tensor):
                    if v.device != dev or v.dtype != dtype or not v.is_contiguous():
                        s[k] = v.detach().to(device=dev, dtype=dtype).contiguous()
                else:
                    s[k] = self.torch.tensor(v, dtype=self.torch.float32, device="cpu").to(dtype=dtype).to(device=dev).contiguous()
            mlp.gate_proj.weight[lo:hi].copy_(s["w_gate"])
            mlp.up_proj.weight[lo:hi].copy_(s["w_up"])
            mlp.down_proj.weight[:, lo:hi].copy_(s["w_down"])

    active_bank_name = property(lambda self: self.active_bank, lambda self, v: setattr(self, "active_bank", v))

    def _apply_bank_weights(self, bank_key: str) -> None:
        lo, hi = self.base_intermediate_size, self.extended_intermediate_size
        with self.torch.no_grad():
            if hi > lo:
                layers = _unwrap_language_model(self.model).layers
                for l_idx in self.modified_layers or range(len(layers)):
                    mlp = layers[int(l_idx)].mlp
                    if int(mlp.gate_proj.weight.shape[0]) >= hi:
                        mlp.gate_proj.weight[lo:hi].zero_()
                        mlp.up_proj.weight[lo:hi].zero_()
                        mlp.down_proj.weight[:, lo:hi].zero_()
            for l_str, entries in getattr(self, "permanent_static_layers", {}).items():
                self._copy_slot_entries(int(l_str), entries)
            if bank_key != "Base":
                for l_str, entries in self.cartridges.get(bank_key, {}).items():
                    self._copy_slot_entries(int(l_str), entries)

    def _mount_bank(self, bank: Any) -> None:
        bank_key = resolve_fallback_bank_key(bank, self.cartridges)
        if bank_key == self.active_bank:
            return
        try:
            self._apply_bank_weights(bank_key)
        except (NotImplementedError, RuntimeError):
            if getattr(self.device, "type", "cpu") != "mps":
                raise
            self._fallback_mps_to_cpu()
            self._apply_bank_weights(bank_key)
        self.active_bank = bank_key
