"""Transactional cartridge mounting and restoration."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn

from .. import model_hooks as _pkg


class CartridgeBankMounter:
    """
    Context-managed in-place bank mounter so `Patchscopes`, `AtP*`, `DLA`, and
    `DeltaNetStateScopeAnalyzer` can inspect `W_0` vs any `WireCartridgeManifestJson` bank
    (including v2 `native_slot_replacements` and `vocab_patches`) directly on the live PyTorch model.
    """

    def __init__(
        self,
        model: nn.Module,
        cartridge_dict: Optional[Dict[str, Any]] = None,
        bank_name: str = "Base",
    ) -> None:
        self.model = model
        self.layers = _pkg._get_layers(model)
        self.base_m = int(self.layers[0].mlp.gate_proj.weight.shape[0])
        _pkg.validate_cartridge_base_width(cartridge_dict, self.base_m)
        self.cartridge = cartridge_dict
        self._default_bank = bank_name
        self.widened = 0
        self.original_projections: List[Tuple[nn.Module, nn.Module, nn.Module]] = []
        self._original_proj_weights: List[Tuple[nn.Parameter, nn.Parameter, nn.Parameter]] = []
        self._orig_native_slots: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._orig_embed_rows: Dict[int, Tuple[nn.Module, nn.Parameter, torch.Tensor]] = {}
        self._orig_unembed_rows: Dict[int, Tuple[nn.Module, nn.Parameter, torch.Tensor]] = {}
        self._applied_static_cart_id: Optional[int] = None

    def _capture_base_projections_once(self) -> None:
        if self.original_projections:
            return
        for block in self.layers:
            mlp = block.mlp
            self.original_projections.append((mlp.gate_proj, mlp.up_proj, mlp.down_proj))
            self._original_proj_weights.append(
                (mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight)
            )

    @staticmethod
    def _resolve_widened_slots(cartridge_json: Dict[str, Any]) -> int:
        has_native_or_vocab = bool(cartridge_json.get("native_slot_replacements")) or bool(
            cartridge_json.get("vocab_patches")
        )
        has_widened_entries = bool(cartridge_json.get("permanent_static")) or any(
            bool(v) for v in (cartridge_json.get("banks") or {}).values() if isinstance(v, dict)
        )
        if "widened_slots" in cartridge_json and cartridge_json["widened_slots"] is not None:
            raw_ws = cartridge_json["widened_slots"]
            if isinstance(raw_ws, bool) or not isinstance(raw_ws, int) or int(raw_ws) < 0:
                raise ValueError(f"Invalid cartridge widened_slots={raw_ws!r}")
            ws = int(raw_ws)
            if ws == 0 and not has_native_or_vocab:
                raise ValueError(
                    "widened_slots == 0 requires non-empty native_slot_replacements or vocab_patches"
                )
            return ws
        if has_native_or_vocab and not has_widened_entries:
            return 0
        return 128

    def _stage_native_and_vocab_edits(
        self, cartridge_json: Dict[str, Any]
    ) -> Tuple[
        List[Tuple[int, List[int], torch.Tensor, torch.Tensor, torch.Tensor]],
        Optional[Tuple[nn.Module, Optional[nn.Module], bool, List[Tuple[int, torch.Tensor, Optional[torch.Tensor]]]]],
    ]:
        raw_reps = cartridge_json.get("native_slot_replacements")
        staged_native: List[Tuple[int, List[int], torch.Tensor, torch.Tensor, torch.Tensor]] = []
        if raw_reps is not None:
            if not isinstance(raw_reps, list):
                raise ValueError("native_slot_replacements must be a list")
            d_model = int(self.layers[0].mlp.gate_proj.weight.shape[1])
            seen_slots: set[Tuple[int, int]] = set()
            for rep in raw_reps:
                if not isinstance(rep, dict):
                    raise ValueError("native_slot_replacements entry must be a dict")
                raw_l = rep.get("layer_index") if "layer_index" in rep else rep.get("layer_idx")
                if raw_l is None or isinstance(raw_l, bool) or not (0 <= int(raw_l) < len(self.layers)):
                    raise ValueError(
                        f"native_slot_replacements layer_index={raw_l!r} out of [0, {len(self.layers)})"
                    )
                l_idx = int(raw_l)
                raw_slots = rep.get("slot_indices")
                if not isinstance(raw_slots, (list, tuple)) or not raw_slots:
                    raise ValueError("native_slot_replacements slot_indices must be non-empty")
                s_list: List[int] = []
                for s in raw_slots:
                    if isinstance(s, bool) or not isinstance(s, int) or not (0 <= int(s) < self.base_m):
                        raise ValueError(
                            f"native_slot_replacements slot_idx={s!r} out of [0, {self.base_m})"
                        )
                    key_ls = (l_idx, int(s))
                    if key_ls in seen_slots:
                        raise ValueError(f"Duplicate native_slot_replacements slot {key_ls}")
                    seen_slots.add(key_ls)
                    s_list.append(int(s))

                k = len(s_list)
                gw = self.layers[l_idx].mlp.gate_proj.weight
                dtype, dev = gw.dtype, gw.device

                def _parse_row_mat(field_name: str, expected_k: int) -> torch.Tensor:
                    if field_name not in rep or rep[field_name] is None:
                        raise ValueError(f"native_slot_replacements missing {field_name}")
                    t = _pkg.torch.as_tensor(rep[field_name], dtype=_pkg.torch.float32)
                    if not bool(_pkg.torch.isfinite(t).all().item()):
                        raise ValueError(f"native_slot_replacements {field_name} has non-finite values")
                    if t.ndim == 1 and int(t.numel()) == expected_k * d_model:
                        t = t.reshape(expected_k, d_model)
                    elif t.ndim != 2 or tuple(t.shape) != (expected_k, d_model):
                        raise ValueError(
                            f"native_slot_replacements {field_name} shape {tuple(t.shape)} != ({expected_k}, {d_model})"
                        )
                    return t.to(device=dev, dtype=dtype).contiguous()

                gate_t = _parse_row_mat("gate_rows", k)
                up_t = _parse_row_mat("up_rows", k)

                if "down_cols" not in rep or rep["down_cols"] is None:
                    raise ValueError("native_slot_replacements missing down_cols")
                down_f = _pkg.torch.as_tensor(rep["down_cols"], dtype=_pkg.torch.float32)
                if not bool(_pkg.torch.isfinite(down_f).all().item()):
                    raise ValueError("native_slot_replacements down_cols has non-finite values")
                if down_f.ndim == 1 and int(down_f.numel()) == d_model * k:
                    down_f = down_f.reshape(d_model, k)
                elif down_f.ndim == 2 and tuple(down_f.shape) == (d_model, k):
                    pass
                elif down_f.ndim == 2 and k != d_model and tuple(down_f.shape) == (k, d_model):
                    down_f = down_f.T.contiguous()
                else:
                    raise ValueError(
                        f"native_slot_replacements down_cols shape {tuple(down_f.shape)} incompatible with ({d_model}, {k})"
                    )
                down_t = down_f.to(device=dev, dtype=dtype).contiguous()
                staged_native.append((l_idx, s_list, gate_t, up_t, down_t))

        raw_vps = cartridge_json.get("vocab_patches")
        staged_vocab: Optional[
            Tuple[nn.Module, Optional[nn.Module], bool, List[Tuple[int, torch.Tensor, Optional[torch.Tensor]]]]
        ] = None
        if raw_vps is not None:
            if not isinstance(raw_vps, list):
                raise ValueError("vocab_patches must be a list")
            if raw_vps:
                embed_mod, lm_head_mod, is_untied = _pkg._locate_embed_and_lm_head(self.model)
                emb_w = embed_mod.weight
                vocab_size, d_emb = int(emb_w.shape[0]), int(emb_w.shape[1])
                seen_tids: set[int] = set()
                vp_rows: List[Tuple[int, torch.Tensor, Optional[torch.Tensor]]] = []
                for vp in raw_vps:
                    if not isinstance(vp, dict):
                        raise ValueError("vocab_patches entry must be a dict")
                    raw_tid = vp.get("token_id")
                    if raw_tid is None or isinstance(raw_tid, bool) or not isinstance(raw_tid, int):
                        raise ValueError(f"Invalid vocab_patches token_id={raw_tid!r}")
                    tid = int(raw_tid)
                    if tid in _pkg.QWEN3_FIM_TOKEN_IDS:
                        raise ValueError(
                            f"vocab_patches rejects protected Qwen3 FIM token_id={tid} in 151659..=151664"
                        )
                    if not (0 <= tid < vocab_size):
                        raise ValueError(
                            f"vocab_patches token_id={tid} out of range [0, {vocab_size})"
                        )
                    if tid in seen_tids:
                        raise ValueError(f"Duplicate vocab_patches token_id={tid}")
                    seen_tids.add(tid)

                    if "embed_row" not in vp or vp["embed_row"] is None:
                        raise ValueError(f"vocab_patches token_id={tid} missing embed_row")
                    emb_t = _pkg.torch.as_tensor(vp["embed_row"], dtype=_pkg.torch.float32)
                    if (
                        emb_t.ndim != 1
                        or int(emb_t.numel()) != d_emb
                        or not bool(_pkg.torch.isfinite(emb_t).all().item())
                    ):
                        raise ValueError(
                            f"vocab_patches token_id={tid} invalid embed_row shape={tuple(emb_t.shape)} (expected ({d_emb},))"
                        )
                    emb_cast = emb_t.to(device=emb_w.device, dtype=emb_w.dtype).contiguous()

                    unemb_cast: Optional[torch.Tensor] = None
                    raw_unemb = vp.get("unembed_row")
                    if raw_unemb is not None:
                        unemb_t = _pkg.torch.as_tensor(raw_unemb, dtype=_pkg.torch.float32)
                        if (
                            unemb_t.ndim != 1
                            or int(unemb_t.numel()) != d_emb
                            or not bool(_pkg.torch.isfinite(unemb_t).all().item())
                        ):
                            raise ValueError(
                                f"vocab_patches token_id={tid} invalid unembed_row shape={tuple(unemb_t.shape)} (expected ({d_emb},))"
                            )
                        if is_untied and lm_head_mod is not None:
                            lm_w = lm_head_mod.weight
                            if tid >= int(lm_w.shape[0]) or int(lm_w.shape[1]) != d_emb:
                                raise ValueError(
                                    f"vocab_patches token_id={tid} incompatible with untied lm_head shape={tuple(lm_w.shape)}"
                                )
                            unemb_cast = unemb_t.to(device=lm_w.device, dtype=lm_w.dtype).contiguous()
                    vp_rows.append((tid, emb_cast, unemb_cast))
                staged_vocab = (embed_mod, lm_head_mod, is_untied, vp_rows)

        return staged_native, staged_vocab

    def _restore_native_and_vocab_in_place(self) -> None:
        with _pkg.torch.no_grad():
            for (l_idx, s_idx), (g_bak, u_bak, d_bak) in self._orig_native_slots.items():
                mlp = self.layers[l_idx].mlp
                mlp.gate_proj.weight[s_idx].copy_(g_bak)
                mlp.up_proj.weight[s_idx].copy_(u_bak)
                mlp.down_proj.weight[:, s_idx].copy_(d_bak)
                if l_idx < len(self._original_proj_weights):
                    gw_o, uw_o, dw_o = self._original_proj_weights[l_idx]
                    gw_o[s_idx].copy_(g_bak)
                    uw_o[s_idx].copy_(u_bak)
                    dw_o[:, s_idx].copy_(d_bak)
            for tid, (emb_mod, orig_param, row_bak) in self._orig_embed_rows.items():
                emb_mod.weight[tid].copy_(row_bak)
                orig_param[tid].copy_(row_bak)
            for tid, (lm_mod, orig_param, row_bak) in self._orig_unembed_rows.items():
                lm_mod.weight[tid].copy_(row_bak)
                orig_param[tid].copy_(row_bak)
        self._applied_static_cart_id = None

    def _apply_staged_native_and_vocab(
        self,
        staged_native: List[Tuple[int, List[int], torch.Tensor, torch.Tensor, torch.Tensor]],
        staged_vocab: Optional[
            Tuple[nn.Module, Optional[nn.Module], bool, List[Tuple[int, torch.Tensor, Optional[torch.Tensor]]]]
        ],
    ) -> None:
        with _pkg.torch.no_grad():
            for l_idx, s_list, gate_t, up_t, down_t in staged_native:
                mlp = self.layers[l_idx].mlp
                src_gw, src_uw, src_dw = (
                    self._original_proj_weights[l_idx]
                    if l_idx < len(self._original_proj_weights)
                    else (mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight)
                )
                for pos_i, s_idx in enumerate(s_list):
                    key_ls = (l_idx, s_idx)
                    if key_ls not in self._orig_native_slots:
                        self._orig_native_slots[key_ls] = (
                            src_gw[s_idx].detach().clone(),
                            src_uw[s_idx].detach().clone(),
                            src_dw[:, s_idx].detach().clone(),
                        )
                    mlp.gate_proj.weight[s_idx].copy_(gate_t[pos_i])
                    mlp.up_proj.weight[s_idx].copy_(up_t[pos_i])
                    mlp.down_proj.weight[:, s_idx].copy_(down_t[:, pos_i])

            if staged_vocab is not None:
                embed_mod, lm_head_mod, is_untied, vp_rows = staged_vocab
                for tid, emb_cast, unemb_cast in vp_rows:
                    if tid not in self._orig_embed_rows:
                        self._orig_embed_rows[tid] = (
                            embed_mod,
                            embed_mod.weight,
                            embed_mod.weight[tid].detach().clone(),
                        )
                    embed_mod.weight[tid].copy_(emb_cast)
                    if unemb_cast is not None and is_untied and lm_head_mod is not None:
                        if tid not in self._orig_unembed_rows:
                            self._orig_unembed_rows[tid] = (
                                lm_head_mod,
                                lm_head_mod.weight,
                                lm_head_mod.weight[tid].detach().clone(),
                            )
                        lm_head_mod.weight[tid].copy_(unemb_cast)

    def __enter__(self) -> CartridgeBankMounter:
        if self.cartridge is not None:
            try:
                self.mount(self._default_bank)
            except Exception:
                self.unmount()
                raise
        return self

    def __exit__(self, *_: Any) -> None:
        self.unmount()

    def unmount(self) -> None:
        """Restore `100%` of original base MLP projections, native slot rows/cols, and vocab rows."""
        with _pkg.torch.no_grad():
            for block, projections, orig_weights in zip(
                self.layers, self.original_projections, self._original_proj_weights
            ):
                g_mod, u_mod, d_mod = projections
                gw_orig, uw_orig, dw_orig = orig_weights
                if g_mod.weight is not gw_orig:
                    g_mod.weight = gw_orig
                if u_mod.weight is not uw_orig:
                    u_mod.weight = uw_orig
                if d_mod.weight is not dw_orig:
                    d_mod.weight = dw_orig
                mlp = block.mlp
                mlp.gate_proj, mlp.up_proj, mlp.down_proj = g_mod, u_mod, d_mod
                if hasattr(mlp, "intermediate_size"):
                    mlp.intermediate_size = self.base_m
            for (l_idx, s_idx), (g_bak, u_bak, d_bak) in self._orig_native_slots.items():
                mlp = self.layers[l_idx].mlp
                mlp.gate_proj.weight[s_idx].copy_(g_bak)
                mlp.up_proj.weight[s_idx].copy_(u_bak)
                mlp.down_proj.weight[:, s_idx].copy_(d_bak)
            for tid, (emb_mod, orig_param, row_bak) in self._orig_embed_rows.items():
                if emb_mod.weight is not orig_param:
                    emb_mod.weight = orig_param
                emb_mod.weight[tid].copy_(row_bak)
            for tid, (lm_mod, orig_param, row_bak) in self._orig_unembed_rows.items():
                if lm_mod.weight is not orig_param:
                    lm_mod.weight = orig_param
                lm_mod.weight[tid].copy_(row_bak)
        self.original_projections.clear()
        self._original_proj_weights.clear()
        self._orig_native_slots.clear()
        self._orig_embed_rows.clear()
        self._orig_unembed_rows.clear()
        self.widened = 0
        self._applied_static_cart_id = None

    def _ensure_widened(self, added: int) -> None:
        if added <= 0:
            return
        from worker_common.banks import widen_qwen_mlp_projections

        m_ext = widen_qwen_mlp_projections(self.layers, self.base_m, added, torch_mod=_pkg.torch)
        self.widened = m_ext - self.base_m

    def mount_cartridge(self, cartridge_json: Dict[str, Any], bank_name: str = "Base") -> None:
        """Validate `int(cartridge_json['base_intermediate_size']) == self.base_m` and mount `cartridge_json`."""
        _pkg.validate_cartridge_base_width(cartridge_json, self.base_m, require_present=True)
        added = self._resolve_widened_slots(cartridge_json)
        staged_native, staged_vocab = self._stage_native_and_vocab_edits(cartridge_json)
        del staged_native, staged_vocab
        self._capture_base_projections_once()
        if self._applied_static_cart_id is not None and self._applied_static_cart_id != id(cartridge_json):
            self._restore_native_and_vocab_in_place()
        self.cartridge = cartridge_json
        try:
            if added > 0 and int(self.layers[0].mlp.gate_proj.weight.shape[0]) < self.base_m + added:
                self._ensure_widened(added)
            self.mount(bank_name)
        except Exception:
            self.unmount()
            raise

    def mount_stock_w0(self) -> None:
        """Restore native base slots/vocab to `W_0` and zero all widened slots `[self.base_m:]`."""
        self._restore_native_and_vocab_in_place()
        with _pkg.torch.no_grad():
            for blk in self.layers:
                mlp = blk.mlp
                if int(mlp.gate_proj.weight.shape[0]) > self.base_m:
                    mlp.gate_proj.weight[self.base_m :].zero_()
                    mlp.up_proj.weight[self.base_m :].zero_()
                    mlp.down_proj.weight[:, self.base_m :].zero_()

    def mount(self, bank_name: str | Dict[str, Any] = "Base") -> None:
        """Mount `'Base'` (zeros widened slots + applies static/native/vocab edits) or a named bank."""
        if isinstance(bank_name, dict):
            _pkg.validate_cartridge_base_width(bank_name, self.base_m)
            if self._applied_static_cart_id is not None and self._applied_static_cart_id != id(bank_name):
                self._restore_native_and_vocab_in_place()
            self.cartridge = bank_name
            bank_name = "Base"

        staged_native: List[Tuple[int, List[int], torch.Tensor, torch.Tensor, torch.Tensor]] = []
        staged_vocab: Optional[
            Tuple[nn.Module, Optional[nn.Module], bool, List[Tuple[int, torch.Tensor, Optional[torch.Tensor]]]]
        ] = None
        need_static_apply = False
        if self.cartridge is not None:
            _pkg.validate_cartridge_base_width(self.cartridge, self.base_m)
            added = self._resolve_widened_slots(self.cartridge)
            need_static_apply = not (
                _pkg.torch.is_grad_enabled() and self._applied_static_cart_id == id(self.cartridge)
            )
            if need_static_apply:
                staged_native, staged_vocab = self._stage_native_and_vocab_edits(self.cartridge)
            self._capture_base_projections_once()
            if added > 0 and int(self.layers[0].mlp.gate_proj.weight.shape[0]) < self.base_m + added:
                self._ensure_widened(added)
                staged_native, staged_vocab = self._stage_native_and_vocab_edits(self.cartridge)
                need_static_apply = True

        with _pkg.torch.no_grad():
            for blk in self.layers:
                mlp = blk.mlp
                if int(mlp.gate_proj.weight.shape[0]) > self.base_m:
                    mlp.gate_proj.weight[self.base_m :].zero_()
                    mlp.up_proj.weight[self.base_m :].zero_()
                    mlp.down_proj.weight[:, self.base_m :].zero_()
            if self.cartridge is None:
                return
            if need_static_apply:
                if self._orig_native_slots or self._orig_embed_rows or self._orig_unembed_rows:
                    self._restore_native_and_vocab_in_place()
                self._apply_staged_native_and_vocab(staged_native, staged_vocab)
                self._applied_static_cart_id = id(self.cartridge)
            for l_str, entries in (self.cartridge.get("permanent_static") or {}).items():
                self._apply_entries(int(l_str), entries)
            if bank_name == "Base":
                return
            bank_layers = (self.cartridge.get("banks") or {}).get(bank_name) or {}
            for l_str, entries in bank_layers.items():
                self._apply_entries(int(l_str), entries)

    def _apply_entries(self, layer_idx: int, entries: Any) -> None:
        from worker_common.banks import copy_qwen_mlp_slot_entries

        mlp = self.layers[layer_idx].mlp
        m_total = int(mlp.gate_proj.weight.shape[0])
        for ent in entries if isinstance(entries, list) else [entries]:
            lo, hi = int(ent["slot_lo"]), int(ent["slot_hi"])
            if not (self.base_m <= lo < hi <= m_total):
                raise ValueError(
                    f"Cartridge slot [{lo}, {hi}) out of widened range [{self.base_m}, {m_total})"
                )
        copy_qwen_mlp_slot_entries(mlp, entries, torch_mod=_pkg.torch, cache_in_dict=False)


CartridgeMounter = CartridgeBankMounter
