"""Intra-layer SwiGLU MLP slot widening, dynamic bank swapping, branchless register mux gating, and MPS -> CPU fallback."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
import contextlib
from contextlib import ExitStack
from typing import Any

from worker_common.banks import (
    _is_canonical_layer_key,
    canonical_manifest_bank,
    compute_mounted_qwen_banks_sha256,
    copy_qwen_mlp_slot_entries,
    resolve_fallback_bank_key,
    resize_qwen_mlp_projections,
    restore_qwen_mlp_tail_slices,
    snapshot_qwen_mlp_tail_slices,
    stage_qwen_mlp_coefficient,
    stage_qwen_mlp_slot_entries,
    validate_and_stage_recurrent_span_gates,
    validate_mlp_bundle_tensors,
    validate_mlp_slot_ownership,
    widen_qwen_mlp_projections,
)
from worker_common.checkpoint import unwrap_text_backbone
from worker_common.grammar import _is_unconstrained_grammar_spec
from worker_common.qwen_mlp import build_recurrent_gate_tables, physical_recurrent_gates

def _validate_mux_flags_tensor(
    flags_t: Any,
    num_banks: int,
    *,
    seq_len: int | None = None,
    torch_mod: Any,
) -> Any:
    """Validate `[B_banks]`, `[1, B_banks]`, or `[seq_len, B_banks]` binary `{0, 1}` mux flags."""
    if not isinstance(flags_t, torch_mod.Tensor):
        raise ValueError(f"mux_scope flags must be a torch.Tensor, got {type(flags_t).__name__}")
    if flags_t.ndim == 1:
        if int(flags_t.shape[0]) != num_banks:
            raise ValueError(
                f"Invalid 1-D mux flags shape {tuple(flags_t.shape)} for num_banks={num_banks}; "
                f"expected ({num_banks},)"
            )
    elif flags_t.ndim == 2:
        rows, cols = int(flags_t.shape[0]), int(flags_t.shape[1])
        if cols != num_banks or rows < 1:
            raise ValueError(
                f"Invalid 2-D mux flags shape {tuple(flags_t.shape)} for num_banks={num_banks}; "
                f"expected (1, {num_banks}) or (seq_len, {num_banks})"
            )
        if seq_len is not None and rows not in (1, seq_len):
            raise ValueError(
                f"Invalid mux flags shape {tuple(flags_t.shape)} for seq_len={seq_len} and "
                f"num_banks={num_banks}; expected ({num_banks},), (1, {num_banks}), or ({seq_len}, {num_banks})"
            )
    else:
        raise ValueError(
            f"Unsupported mux flags rank {flags_t.ndim} with shape {tuple(flags_t.shape)}; "
            f"expected 1-D or 2-D tensor"
        )
    if flags_t.dtype == torch_mod.bool:
        return flags_t
    if flags_t.is_complex():
        raise ValueError("mux_scope flags must be real binary {0, 1} values, not complex")
    if flags_t.is_floating_point() and not bool(torch_mod.isfinite(flags_t).all().item()):
        raise ValueError("mux_scope flags must be finite binary {0, 1} values")
    if not bool(((flags_t == 0) | (flags_t == 1)).all().item()):
        raise ValueError("mux_scope flags must contain only binary {0, 1} values")
    return flags_t > 0.5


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
    recurrent_span_gates: dict[str, dict[int, tuple[Any, Any]]]
    _recurrent_bank_to_col: dict[str, int]
    _recurrent_pad_col: int | None = None
    _recurrent_routing_override: tuple[Any, frozenset[int]] | None = None
    _recurrent_gate_stack: ExitStack | None = None
    active_bank: str
    _in_mux_scope: bool = False
    _cached_ll_bitmasks: Any
    runtime_provenance: dict[str, Any]

    def _steered_bank_keys(self) -> frozenset[str]:
        carts = getattr(self, "cartridges", None) or {}
        gates = getattr(self, "recurrent_span_gates", None) or {}
        return frozenset(k for k in carts if k != "Base") | frozenset(
            k for k, m in gates.items() if k != "Base" and m
        )

    def _route_recurrent_gates(self) -> tuple[Any, frozenset[int] | None]:
        override = getattr(self, "_recurrent_routing_override", None)
        if override is not None:
            return override
        bank_to_col = getattr(self, "_recurrent_bank_to_col", None) or {}
        return bank_to_col.get(getattr(self, "active_bank", "Base"), 0), None

    def _close_recurrent_gates(self) -> None:
        stack = getattr(self, "_recurrent_gate_stack", None)
        self._recurrent_gate_stack = None
        self._recurrent_routing_override = None
        if stack is not None:
            stack.close()

    def _install_recurrent_gates(self, staged_gates: dict[str, dict[int, tuple[Any, Any]]]) -> None:
        self._close_recurrent_gates()
        layers = unwrap_text_backbone(self.model).layers
        bank_to_col, pad_col, tables = build_recurrent_gate_tables(layers, staged_gates, include_pad_col=True)
        self.recurrent_span_gates = staged_gates
        self._recurrent_bank_to_col = bank_to_col
        self._recurrent_pad_col = pad_col
        if tables:
            def _poison(exc: BaseException) -> None:
                self._worker_poisoned = True  # type: ignore[attr-defined]
                self._worker_poison_reason = str(exc)  # type: ignore[attr-defined]
                self.active_bank = "Poisoned"

            stack = ExitStack()
            try:
                stack.enter_context(
                    physical_recurrent_gates(layers, tables, self._route_recurrent_gates, on_restore_error=_poison)
                )
            except BaseException:
                stack.close()
                raise
            self._recurrent_gate_stack = stack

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
        layers = unwrap_text_backbone(self.model).layers
        # An interrupted startup pass can have installed only some widened layers.
        m_ext = base_m + added_slots
        pending = [layer for layer in layers if int(layer.mlp.gate_proj.weight.shape[0]) < m_ext]
        if pending:
            widen_qwen_mlp_projections(pending, base_m, added_slots, torch_mod=self.torch)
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

    def _resize_cartridge_projections(self, width: int) -> None:
        base = self.base_intermediate_size
        # Zero tails alone leave a different GEMM geometry, even for Base.
        resize_qwen_mlp_projections(unwrap_text_backbone(self.model).layers, base, width, torch_mod=self.torch)
        self.reserved_slots, self.extended_intermediate_size = width - base, width

    def _replace_cartridge(self, carts, permanent, grammars, recurrent_gates, layers, release, width) -> None:
        old_width = self.extended_intermediate_size
        old_bank = self.active_bank
        old_release = getattr(self, "_verified_release", None)
        old_recurrent = dict(getattr(self, "recurrent_span_gates", None) or {})
        old_maps = self.cartridges, self.permanent_static_layers, self.manifest_mode_grammars, self.modified_layers
        try:
            if width != old_width:
                self._resize_cartridge_projections(width)
            self._install_recurrent_gates(recurrent_gates)
            self.cartridges, self.permanent_static_layers, self.manifest_mode_grammars = carts, permanent, grammars
            self.modified_layers = layers | old_maps[3]
            self._verified_release = release
            self.active_bank = "Uninitialized"
            self._mount_bank("Base")
        except BaseException as exc:
            self.cartridges, self.permanent_static_layers, self.manifest_mode_grammars, self.modified_layers = old_maps
            self._verified_release = old_release
            if not getattr(self, "_worker_poisoned", False):
                try:
                    self._install_recurrent_gates(old_recurrent)
                    if width != old_width:
                        self._resize_cartridge_projections(old_width)
                        self.active_bank = "Uninitialized"
                        self._mount_bank("Base" if old_bank == "Uninitialized" else old_bank)
                    self.active_bank = old_bank
                except BaseException as restore_exc:
                    self._worker_poisoned = True
                    self._worker_poison_reason = f"cartridge mount failed ({exc}) and rollback failed ({restore_exc})"
                    self.active_bank = "Poisoned"
                    raise RuntimeError(f"worker_poisoned: {self._worker_poison_reason}") from restore_exc
            raise
        self.modified_layers = layers

    def _stage_validated_bundle_maps(
        self, raw_bundle: dict[str, Any], verified_release=None
    ) -> tuple[
        dict[str, dict[str, list[dict[str, Any]]]],
        dict[str, list[dict[str, Any]]],
        dict[str, Any],
        dict[str, dict[int, tuple[Any, Any]]],
        set[int],
        int,
    ]:
        layers = unwrap_text_backbone(self.model).layers
        default_widened = (
            0
            if (
                raw_bundle.get("recurrent_span_gates")
                and not raw_bundle.get("banks")
                and not raw_bundle.get("permanent_static")
            )
            else 128
        )
        validate_mlp_bundle_tensors(
            raw_bundle
            if verified_release is not None
            else {**raw_bundle, "widened_slots": raw_bundle.get("widened_slots", default_widened)},
            verified_release=verified_release,
            d_model=self.d_model,
            base_m=self.base_intermediate_size,
            num_layers=len(layers),
            layers=layers,
        )
        new_recurrent_gates = validate_and_stage_recurrent_span_gates(
            raw_bundle,
            num_layers=len(layers),
            d_model=self.d_model,
            layers=layers,
            compute_dtype=getattr(self, "load_dtype", None),
            torch_mod=self.torch,
        )
        new_cartridges: dict[str, dict[str, list[dict[str, Any]]]] = {}
        new_perm_static: dict[str, list[dict[str, Any]]] = {}
        new_mode_grammars: dict[str, Any] = {}
        new_mod_layers: set[int] = set()
        max_hi = self.base_intermediate_size
        layer_items = [
            (new_cartridges.setdefault(canonical_manifest_bank(b), {}), l, d)
            for b, l, d in self._iter_bundle_layers(raw_bundle)
        ] + [
            (new_perm_static, l, d)
            for l, d in raw_bundle.get("permanent_static", {}).items()
            if _is_canonical_layer_key(l)
        ]
        for target_map, lkey, slot_data in layer_items:
            new_mod_layers.add(int(lkey))
            entries = list(slot_data if isinstance(slot_data, list) else [slot_data])
            # Released overlays use the verified replay digest rather than the legacy
            # coefficient hash. Check the same cast here before adopting their maps.
            if verified_release is not None:
                for entry in entries:
                    for name in ("w_gate", "w_up", "w_down"):
                        stage_qwen_mlp_coefficient(
                            entry[name], name, dtype=self.load_dtype, device="cpu", torch_mod=self.torch,
                        )
            target_map.setdefault(str(int(lkey)), []).extend(entries)
            max_hi = max([max_hi] + [int(e["slot_hi"]) for e in entries if isinstance(e, dict) and "slot_hi" in e])
        mode_grammars = raw_bundle.get("mode_grammars")
        if isinstance(mode_grammars, dict):
            for mkey, gspec in mode_grammars.items():
                key = canonical_manifest_bank(f"ModePayload:{mkey}")
                new_mode_grammars[key] = gspec
        return new_cartridges, new_perm_static, new_mode_grammars, new_recurrent_gates, new_mod_layers, max_hi

    def _load_and_widen_cartridge_bundle(self, raw_bundle: dict[str, Any], verified_release=None) -> None:
        new_carts, new_perm, new_grams, new_rec_gates, new_mods, max_hi = self._stage_validated_bundle_maps(
            raw_bundle, verified_release
        )
        if (verified_release is not None or getattr(self, "_verified_release", None) is not None) and (
            self.cartridges
            or self.permanent_static_layers
            or getattr(self, "recurrent_span_gates", None)
            or getattr(self, "_verified_release", None)
        ):
            raise ValueError("A sealed bank release cannot be merged with an existing overlay")
        self._verified_release = verified_release
        def merged(existing, incoming):
            return {**existing, **{layer: [*existing.get(layer, []), *entries] for layer, entries in incoming.items()}}

        cartridges = dict(getattr(self, "cartridges", {}))
        for b_key, lmap in new_carts.items():
            cartridges[b_key] = merged(cartridges.get(b_key, {}), lmap)
        permanent = merged(getattr(self, "permanent_static_layers", {}), new_perm)
        validate_mlp_slot_ownership(cartridges, permanent)
        rec_gates = dict(getattr(self, "recurrent_span_gates", None) or {})
        for b_key, lmap in new_rec_gates.items():
            rec_gates[b_key] = {**rec_gates.get(b_key, {}), **lmap}
        self._install_recurrent_gates(rec_gates)
        self.cartridges, self.permanent_static_layers = cartridges, permanent
        self.manifest_mode_grammars = {**getattr(self, "manifest_mode_grammars", {}), **new_grams}
        self.modified_layers.update(new_mods)
        if max_hi > self.extended_intermediate_size:
            added = max(int(raw_bundle.get("widened_slots", 128)), max_hi - self.base_intermediate_size)
            self._widen_mlp_layers(self.base_intermediate_size, added)
        self._mounted_banks_sha256 = compute_mounted_qwen_banks_sha256(
            self.cartridges,
            self.permanent_static_layers,
            torch_mod=self.torch,
            compute_dtype=getattr(self, "load_dtype", None),
            recurrent_span_gates=self.recurrent_span_gates,
        )
        if verified_release is not None:
            self._mounted_banks_sha256 = verified_release.replay_sha256
        prov = getattr(self, "runtime_provenance", None)
        if isinstance(prov, dict) and isinstance(prov.get("measured_hello"), dict):
            if isinstance(self._mounted_banks_sha256, str) and len(self._mounted_banks_sha256) == 64:
                prov["measured_hello"]["mounted_banks_sha256"] = self._mounted_banks_sha256
            else:
                prov["measured_hello"].pop("mounted_banks_sha256", None)
        self.active_bank = "Uninitialized"

    def resolve_manifest_grammar(self, bank: Any) -> Any | None:
        grammars = getattr(self, "manifest_mode_grammars", None) or {}
        spec = grammars.get(canonical_manifest_bank(bank))
        return None if _is_unconstrained_grammar_spec(spec) else spec

    def _fallback_mps_to_cpu(self) -> None:
        """Move the model to CPU during startup, before the worker accepts any requests."""
        cpu = self.torch.device("cpu")
        try:
            self.model.to(cpu, dtype=self.load_dtype)
        except (NotImplementedError, RuntimeError, TypeError):
            self.model.to(cpu, dtype=self.torch.float32)
            self.load_dtype = self.torch.float32
        self.device = cpu
        if getattr(self, "recurrent_span_gates", None):
            self._install_recurrent_gates(self.recurrent_span_gates)
        self._release_accelerator_cache()  # type: ignore[attr-defined]

    def _copy_slot_entries(self, layer_idx: int, slot_entries: Any) -> None:
        mlp = unwrap_text_backbone(self.model).layers[int(layer_idx)].mlp
        copy_qwen_mlp_slot_entries(mlp, slot_entries, torch_mod=self.torch, cache_in_dict=True)

    active_bank_name = property(lambda self: self.active_bank, lambda self, v: setattr(self, "active_bank", v))

    def _apply_bank_weights(self, bank_key: str) -> None:
        lo, hi = self.base_intermediate_size, self.extended_intermediate_size
        layers = unwrap_text_backbone(self.model).layers
        perm_map = getattr(self, "permanent_static_layers", {}) or {}
        dyn_map = (self.cartridges.get(bank_key, {}) if bank_key != "Base" else {}) or {}

        # Stage and validate all incoming tensors BEFORE mutating any MLP slice (`R2-19`):
        staged_layers: list[tuple[int, Any]] = []
        for l_str, entries in perm_map.items():
            l_idx = int(l_str)
            stage_qwen_mlp_slot_entries(layers[l_idx].mlp, entries, torch_mod=self.torch, cache_in_dict=True)
            staged_layers.append((l_idx, entries))
        for l_str, entries in dyn_map.items():
            l_idx = int(l_str)
            stage_qwen_mlp_slot_entries(layers[l_idx].mlp, entries, torch_mod=self.torch, cache_in_dict=True)
            staged_layers.append((l_idx, entries))

        affected_layers = set(int(i) for i in (self.modified_layers or range(len(layers))))
        for l_idx, _ in staged_layers:
            affected_layers.add(l_idx)
        backup = snapshot_qwen_mlp_tail_slices(layers, affected_layers, lo, hi)

        try:
            with self.torch.no_grad():
                if hi > lo:
                    for l_idx in sorted(affected_layers):
                        if 0 <= l_idx < len(layers):
                            mlp = layers[l_idx].mlp
                            if int(mlp.gate_proj.weight.shape[0]) >= hi:
                                mlp.gate_proj.weight[lo:hi].zero_()
                                mlp.up_proj.weight[lo:hi].zero_()
                                mlp.down_proj.weight[:, lo:hi].zero_()
                for l_idx, entries in staged_layers:
                    self._copy_slot_entries(l_idx, entries)
        except BaseException as exc:
            try:
                restore_qwen_mlp_tail_slices(layers, backup, lo, hi, torch_mod=self.torch)
            except BaseException as restore_exc:
                self._worker_poisoned = True  # type: ignore[attr-defined]
                self._worker_poison_reason = (  # type: ignore[attr-defined]
                    f"bank mount failed ({exc}) and slice rollback failed ({restore_exc})"
                )
                self.active_bank = "Poisoned"
                raise RuntimeError(f"worker_poisoned: {self._worker_poison_reason}") from restore_exc
            raise

    def _mount_bank(self, bank: Any) -> None:
        if getattr(self, "_worker_poisoned", False):
            raise RuntimeError(
                f"worker_poisoned: {getattr(self, '_worker_poison_reason', 'unrecoverable bank mount failure')}"
            )
        bank_key = resolve_fallback_bank_key(bank, self._steered_bank_keys(), getattr(self, "_verified_release", None))
        if bank_key == self.active_bank:
            return
        self.active_bank = "Uninitialized"
        self._apply_bank_weights(bank_key)
        self.active_bank = bank_key

    def _stage_candidate_bank_projections(
        self, mlp: Any, entries: Any
    ) -> tuple[Any, Any, Any] | None:
        gw = mlp.gate_proj.weight
        dtype, dev = gw.dtype, gw.device
        m_total, d_model = int(gw.shape[0]), int(gw.shape[1])
        ent_list = entries if isinstance(entries, list) else [entries]
        if not ent_list:
            return None
        max_hi = max(int(s["slot_hi"]) for s in ent_list)
        if max_hi <= m_total:
            staged = stage_qwen_mlp_slot_entries(mlp, ent_list, torch_mod=self.torch, cache_in_dict=True)
            wg = self.torch.cat([item[2] for item in staged], dim=0)
            wu = self.torch.cat([item[3] for item in staged], dim=0)
            wd = self.torch.cat([item[4] for item in staged], dim=1)
            return wg, wu, wd
        wg_list, wu_list, wd_list = [], [], []
        for s in ent_list:
            span = int(s["slot_hi"]) - int(s["slot_lo"])
            if span <= 0:
                raise ValueError("Invalid non-positive slot span in candidate bank")
            for k, exp_shape, acc in (
                ("w_gate", (span, d_model), wg_list),
                ("w_up", (span, d_model), wu_list),
                ("w_down", (d_model, span), wd_list),
            ):
                v = s[k]
                t = (
                    v.detach().to(device=dev, dtype=dtype).contiguous()
                    if isinstance(v, self.torch.Tensor)
                    else self.torch.tensor(v, dtype=self.torch.float32, device="cpu").to(device=dev, dtype=dtype).contiguous()
                )
                if tuple(t.shape) != exp_shape or not bool(self.torch.isfinite(t).all().item()):
                    raise ValueError(f"Invalid candidate mux tensor {k} shape {tuple(t.shape)} (expected {exp_shape})")
                acc.append(t)
        return (
            self.torch.cat(wg_list, dim=0),
            self.torch.cat(wu_list, dim=0),
            self.torch.cat(wd_list, dim=1),
        )

    @contextlib.contextmanager
    def mux_scope(self, banks: Sequence[str], flags: Any) -> Iterator[None]:
        """Mount `Base` (retaining `permanent_static` only) and gate candidate bank MLP deltas with exact binary masking."""
        release = getattr(self, "_verified_release", None)
        if release is not None and release.manifest["compilation"]["mode"] == "release_sealed":
            raise ValueError("A sealed cartridge must execute its declared single phase bank")
        if bool(getattr(self, "_in_mux_scope", False)):
            raise RuntimeError("Nested mux_scope is forbidden; detach outer mux_scope first")
        bank_list = list(banks)
        num_banks = len(bank_list)
        if num_banks < 1:
            raise ValueError("mux_scope requires at least one bank")
        if flags is None or isinstance(flags, (str, bytes, dict)):
            raise ValueError(f"mux_scope flags must be a tensor or numeric sequence, got {type(flags).__name__}")
        flags_ref = flags if isinstance(flags, self.torch.Tensor) else self.torch.as_tensor(flags)
        _validate_mux_flags_tensor(flags_ref, num_banks, seq_len=None, torch_mod=self.torch)

        self._in_mux_scope = True
        handles: list[Any] = []
        try:
            self._mount_bank("Base")
            layers = unwrap_text_backbone(self.model).layers
            per_layer_banks: dict[int, list[tuple[int, Any, Any, Any]]] = {}
            for b_idx, b_name in enumerate(bank_list):
                if b_name == "Base":
                    continue
                lmap = self.cartridges.get(b_name)
                if not isinstance(lmap, dict):
                    raise ValueError(f"register_mux bank {b_name!r} is not mounted on engine")
                for l_str, entries in lmap.items():
                    l_idx = int(l_str)
                    if not 0 <= l_idx < len(layers):
                        raise ValueError(f"register_mux bank {b_name!r} layer {l_idx} out of bounds")
                    projs = self._stage_candidate_bank_projections(layers[l_idx].mlp, entries)
                    if projs is not None:
                        per_layer_banks.setdefault(l_idx, []).append((b_idx, projs[0], projs[1], projs[2]))

            f_nn = self.torch.nn.functional

            def _make_mlp_mux_hook(bank_specs: list[tuple[int, Any, Any, Any]]) -> Any:
                def _hook(_mod: Any, args: tuple[Any, ...], out: Any) -> Any:
                    if not args:
                        return out
                    x_in = args[0]
                    out_t = out[0] if isinstance(out, tuple) else out
                    if x_in.ndim == 3:
                        seq_len = int(x_in.shape[1])
                    elif x_in.ndim == 2:
                        seq_len = int(x_in.shape[0])
                    else:
                        raise ValueError(f"Unsupported MLP input rank {x_in.ndim} in mux_scope")
                    active_flags = _validate_mux_flags_tensor(
                        flags_ref,
                        num_banks,
                        seq_len=seq_len,
                        torch_mod=self.torch,
                    ).to(device=out_t.device)
                    if not bank_specs:
                        return out
                    acc = out_t
                    zeros = self.torch.zeros_like(out_t)
                    for b_idx, wg, wu, wd in bank_specs:
                        if active_flags.ndim == 1:
                            mask_b = active_flags[b_idx].reshape((1, 1, 1) if x_in.ndim == 3 else (1, 1))
                        elif int(active_flags.shape[0]) == 1:
                            mask_b = active_flags[0, b_idx].reshape((1, 1, 1) if x_in.ndim == 3 else (1, 1))
                        else:
                            mask_b = active_flags[:, b_idx].reshape(
                                (1, seq_len, 1) if x_in.ndim == 3 else (seq_len, 1)
                            )
                        x_cast = x_in.to(dtype=wg.dtype)
                        act = f_nn.silu(f_nn.linear(x_cast, wg)) * f_nn.linear(x_cast, wu)
                        v_delta = f_nn.linear(act, wd).to(dtype=out_t.dtype)
                        gated_delta = self.torch.where(mask_b, v_delta, zeros)
                        if not bool(self.torch.isfinite(gated_delta).all().item()):
                            raise RuntimeError(
                                f"Enabled mux bank {bank_list[b_idx]!r} produced non-finite MLP delta"
                            )
                        acc = acc + gated_delta
                    return (acc,) + out[1:] if isinstance(out, tuple) else acc

                return _hook

            for l_idx in sorted(per_layer_banks):
                mlp_mod = layers[l_idx].mlp
                if not hasattr(mlp_mod, "register_forward_hook"):
                    raise RuntimeError(f"Layer {l_idx} mlp does not support register_forward_hook for register_mux")
                handles.append(mlp_mod.register_forward_hook(_make_mlp_mux_hook(per_layer_banks[l_idx])))
            if not per_layer_banks and len(layers) > 0 and hasattr(layers[0].mlp, "register_forward_hook"):
                handles.append(layers[0].mlp.register_forward_hook(_make_mlp_mux_hook([])))
            yield
        finally:
            self._in_mux_scope = False
            for h in handles:
                h.remove()

    branchless_mux_scope = mux_scope
