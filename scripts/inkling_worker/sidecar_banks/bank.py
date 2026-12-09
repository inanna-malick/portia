"""Per-visit bank table, model binding and vocabulary overlays."""
from __future__ import annotations

from typing import Any
import torch
import torch.nn as nn

from .. import sidecar_banks as _pkg
from .manifest import _ManifestLoader
from .brakes import bind_brakes, has_direct_brakes


_CANONICAL_EXO_ROLES: frozenset[str] = frozenset(
    {
        "ExoRole:coordinator",
        "ExoRole:spec_tester",
        "ExoRole:implementer",
        "ExoRole:reviewer",
    }
)


class VisitStepSidecarBank(_ManifestLoader):
    """`48`-step sidecar table + non-mutating dynamic `vocab_patches` overlay (`0.0` `conv_states[3]` bleed,
    `max|W - W_0| == 0.0`, `ADR-10`)."""

    def __init__(
        self,
        *,
        topology: _pkg.RecurrentLoopTopology = _pkg.INKLING_2_MINI_3PASS,
        gate_cap: float = 4.0,
        up_cap: float = 25.0,
    ) -> None:
        self.verified_release = None
        self._brakes = None
        self._braked_backbone = None
        self._phase_brake_specs: dict[str, dict[str, Any]] = {}
        self._phase_braked_backbones: dict[str, Any] = {}
        self.topology = topology
        self.gate_cap = float(gate_cap)
        self.up_cap = float(up_cap)
        self._by_bank: dict[str, dict[int, _pkg.SoftcappedSwiGLUSidecar]] = {}
        self._has_role_banks: bool = False
        self._permanent_static: dict[int, _pkg.SoftcappedSwiGLUSidecar] = {}
        self._vocab_patches: list[_pkg.VocabChannelPatch] = []
        self._embed_lut: torch.Tensor | None = None
        self._embed_patch_matrix: torch.Tensor | None = None
        self._unembed_patch_ids: torch.Tensor | None = None
        self._unembed_patch_matrix: torch.Tensor | None = None
        self._bound_embed_mod: nn.Module | None = None
        self._bound_lm_head: nn.Module | None = None
        self._layer_mlp_mods: dict[int, nn.Module] = {}
        self._phase_layer_mlp_mods: dict[str, dict[int, nn.Module]] = {}
        self._layer_sconv_gains: dict[int, torch.Tensor] = {}

    @property
    def available_banks(self) -> list[str]:
        keys = set(self._by_bank) | set(self._phase_brake_specs) | set(self._phase_braked_backbones)
        return sorted(k for k in keys if k != "Base")

    @property
    def vocab_patches(self) -> tuple[_pkg.VocabChannelPatch, ...]:
        return tuple(self._vocab_patches)

    @property
    def has_embed_overlay(self) -> bool:
        return self._embed_lut is not None and self._embed_patch_matrix is not None

    @property
    def has_unembed_overlay(self) -> bool:
        return self._unembed_patch_ids is not None and self._unembed_patch_matrix is not None

    @property
    def embed_overlay_fn(self) -> Any:
        return self.apply_embed_overlay if self.has_embed_overlay else None

    @property
    def unembed_overlay_fn(self) -> Any:
        return self.apply_unembed_overlay if self.has_unembed_overlay else None

    @property
    def is_mounted(self) -> bool:
        return bool(self._brakes or self.verified_release or self._by_bank or self._permanent_static or self._vocab_patches)

    def effective_model(self, stock: Any, bank: Any = None) -> Any:
        base_eff = stock if self._braked_backbone is None else self._braked_backbone
        if bank is None:
            return base_eff
        return self._phase_braked_backbones.get(self.resolve_bank_key(bank), base_eff)

    def resolve_bank_key(self, bank: Any) -> str:
        if bank is None:
            return "Base"
        key = _pkg.canonical_manifest_bank(bank)
        if self.verified_release is not None:
            avail = set(self._by_bank) | set(self._phase_braked_backbones) | set(self._phase_brake_specs)
            return self.verified_release.resolve(key, avail)
        if key == "Base" or not self.is_mounted:
            return "Base"
        if key in self._by_bank or key in self._phase_braked_backbones or key in self._phase_brake_specs:
            return key
        if key.startswith("ExoRole:"):
            if key not in _CANONICAL_EXO_ROLES:
                raise ValueError(f"Unknown ExoRoleStance bank {key!r}")
            if key in ("ExoRole:spec_tester", "ExoRole:reviewer") and (
                "ExoRole:implementer" in self._phase_braked_backbones
                or "ExoRole:implementer" in self._phase_brake_specs
            ):
                return "ExoRole:implementer"
            return "Base"
        if key == "OrientTrunk" or key.startswith("ModePayload:"):
            return key
        return "Base"

    def has_active_sidecar(self, bank: Any) -> bool:
        if self._permanent_static:
            return True
        resolved = self.resolve_bank_key(bank)
        return resolved != "Base" and bool(self._by_bank.get(resolved))

    def banks_have_identical_weights(self, bank_a: Any, bank_b: Any) -> bool:
        """Return `True` when `bank_a` and `bank_b` resolve to identical per-visit sidecar & phase-brake weights."""
        ra = self.resolve_bank_key(bank_a)
        rb = self.resolve_bank_key(bank_b)
        if ra == rb:
            return True
        if self._phase_braked_backbones:
            bb_a = self._phase_braked_backbones.get(ra, self._braked_backbone)
            bb_b = self._phase_braked_backbones.get(rb, self._braked_backbone)
            if bb_a is not bb_b:
                return False
        elif self._phase_brake_specs.get(ra) != self._phase_brake_specs.get(rb):
            return False
        map_a = {} if ra == "Base" else self._by_bank.get(ra, {})
        map_b = {} if rb == "Base" else self._by_bank.get(rb, {})
        if not map_a and not map_b:
            return True
        if set(map_a.keys()) != set(map_b.keys()):
            return False

        for vs, sca in map_a.items():
            scb = map_b[vs]
            if not _pkg.sidecars_share_identical_pack(sca, scb):
                return False
        return True

    def apply_embed_overlay(self, input_ids: torch.Tensor, raw_embeds: torch.Tensor) -> torch.Tensor:
        """Apply non-mutating `vocab_patches` `embed_row` overrides *before* `embed_norm` (`0` host syncs)."""
        lut = self._embed_lut
        mat = self._embed_patch_matrix
        if lut is None or mat is None:
            return raw_embeds
        if lut.device != input_ids.device:
            lut = lut.to(device=input_ids.device)
            self._embed_lut = lut
        if mat.device != raw_embeds.device or mat.dtype != raw_embeds.dtype:
            mat = mat.to(device=raw_embeds.device, dtype=raw_embeds.dtype)
            self._embed_patch_matrix = mat
        lut_len = int(lut.shape[0])
        in_range = (input_ids >= 0) & (input_ids < lut_len)
        safe_tids = input_ids.clamp(0, max(0, lut_len - 1))
        row_idx = lut[safe_tids]
        hit_mask = in_range & (row_idx >= 0)
        safe_rows = row_idx.clamp_min(0).long()
        patched = mat[safe_rows]
        return _pkg.torch.where(hit_mask.unsqueeze(-1), patched, raw_embeds)

    def apply_unembed_overlay(self, normed_hidden: torch.Tensor, raw_logits: torch.Tensor) -> torch.Tensor:
        """Apply non-mutating `vocab_patches` `unembed_row` overrides *after* `lm_head` and *before* `30*tanh`."""
        pids = self._unembed_patch_ids
        mat = self._unembed_patch_matrix
        if pids is None or mat is None:
            return raw_logits
        if pids.device != raw_logits.device:
            pids = pids.to(device=raw_logits.device)
            self._unembed_patch_ids = pids
        if mat.device != normed_hidden.device or mat.dtype != normed_hidden.dtype:
            mat = mat.to(device=normed_hidden.device, dtype=normed_hidden.dtype)
            self._unembed_patch_matrix = mat
        patched_cols = _pkg.F.linear(normed_hidden, mat).to(dtype=raw_logits.dtype)
        out_logits = raw_logits.clone()
        out_logits.index_copy_(-1, pids, patched_cols)
        return out_logits

    def bind_model(
        self,
        model: nn.Module,
        text_model: nn.Module | None = None,
        *,
        project_vocab_hyperspheres: bool = False,
    ) -> None:
        """Cache per-layer `mlp` + `(1 + w_conv[:, 3]) / sqrt(5)` `ShortConv` gains and stage
        non-mutating GPU `vocab_patches` overlay tables (`embed_tokens.weight` and `lm_head.weight`
        remain 100% immutable in HBM3e)."""
        self.unbind_model()
        tm = text_model if text_model is not None else getattr(model, "model", model)
        lm_inner = getattr(tm, "language_model", None)
        if lm_inner is not None:
            tm = lm_inner
        if self._brakes is not None:
            if has_direct_brakes(self._brakes):
                self._braked_backbone = bind_brakes(model, self._brakes, stock_model=model)
                tm = self._braked_backbone.text_model
            raw_phase = self._brakes.get("phase_brakes")
            if raw_phase is not None:
                if not isinstance(raw_phase, dict):
                    raise ValueError("inkling_brakes.phase_brakes must be a bank map")
                base_for_phase = self._braked_backbone if self._braked_backbone is not None else model
                for raw_bname, phase_spec in raw_phase.items():
                    canon_b = _pkg.canonical_manifest_bank(raw_bname)
                    if canon_b == "Base":
                        raise ValueError("phase_brakes bank 'Base' is forbidden; use top-level inkling_brakes")
                    if canon_b in self._phase_braked_backbones:
                        raise ValueError(f"Duplicate canonical phase_brakes bank {canon_b!r}")
                    if not isinstance(phase_spec, dict) or "phase_brakes" in phase_spec or not has_direct_brakes(phase_spec):
                        raise ValueError(f"Invalid or empty phase_brakes spec for {canon_b!r}")
                    pb_bb = bind_brakes(base_for_phase, phase_spec, stock_model=model)
                    self._phase_braked_backbones[canon_b] = pb_bb
                    self._phase_layer_mlp_mods[canon_b] = {
                        li: m for li, lyr_p in enumerate(getattr(pb_bb.text_model, "layers", ()))
                        if isinstance((m := getattr(lyr_p, "mlp", None)), _pkg.nn.Module)
                    }
        self._bound_embed_mod = getattr(tm, "embed_tokens", None) or getattr(tm, "embed", None)
        self._bound_lm_head = getattr(model, "lm_head", None) or getattr(getattr(model, "llm", None), "unembed", None)

        layers = getattr(tm, "layers", ())
        for l_idx, lyr in enumerate(layers):
            mlp_mod = getattr(lyr, "mlp", None)
            if isinstance(mlp_mod, _pkg.nn.Module):
                self._layer_mlp_mods[l_idx] = mlp_mod
            post_conv = getattr(lyr, "post_mlp_convolution", None)
            gain = _pkg.compute_shortconv_cursor_gain(post_conv)
            if gain is not None:
                self._layer_sconv_gains[l_idx] = gain

        if not self._vocab_patches:
            return
        embed_w = getattr(self._bound_embed_mod, "weight", None)
        unembed_w = getattr(self._bound_lm_head, "weight", None)

        embed_ids: list[int] = []
        embed_rows: list[torch.Tensor] = []
        unembed_ids: list[int] = []
        unembed_rows: list[torch.Tensor] = []

        with _pkg.torch.no_grad():
            for vp in self._vocab_patches:
                tid = vp.token_id
                e_vec, u_vec = vp.embed_row, vp.unembed_row
                if project_vocab_hyperspheres and (e_vec is not None or u_vec is not None):
                    d_ref = len(e_vec) if e_vec is not None else len(u_vec or ())
                    e_proj, u_proj = _pkg.project_vocab_rows_to_inkling_hypersphere(
                        list(e_vec) if e_vec is not None else None,
                        list(u_vec) if u_vec is not None else None,
                        d_model=d_ref,
                    )
                else:
                    e_proj = _pkg.torch.tensor(e_vec, dtype=_pkg.torch.float32) if e_vec is not None else None
                    u_proj = _pkg.torch.tensor(u_vec, dtype=_pkg.torch.float32) if u_vec is not None else None

                if e_proj is not None and isinstance(embed_w, _pkg.torch.Tensor):
                    if tid >= int(embed_w.shape[0]):
                        raise ValueError(f"vocab_patches[{vp.label}] token_id={tid} >= embed vocab {int(embed_w.shape[0])}")
                    if int(e_proj.shape[0]) != int(embed_w.shape[1]):
                        raise ValueError(f"vocab_patches[{vp.label}] embed dim != {int(embed_w.shape[1])}")
                    embed_ids.append(int(tid))
                    embed_rows.append(e_proj.to(device=embed_w.device, dtype=embed_w.dtype))

                if u_proj is not None and isinstance(unembed_w, _pkg.torch.Tensor):
                    if tid >= int(unembed_w.shape[0]):
                        raise ValueError(f"vocab_patches[{vp.label}] token_id={tid} >= unembed vocab {int(unembed_w.shape[0])}")
                    if int(u_proj.shape[0]) != int(unembed_w.shape[1]):
                        raise ValueError(f"vocab_patches[{vp.label}] unembed dim != {int(unembed_w.shape[1])}")
                    unembed_ids.append(int(tid))
                    unembed_rows.append(u_proj.to(device=unembed_w.device, dtype=unembed_w.dtype))

            if embed_ids and isinstance(embed_w, _pkg.torch.Tensor):
                lut = _pkg.torch.full((int(embed_w.shape[0]),), -1, dtype=_pkg.torch.int16, device=embed_w.device)
                for row_i, tid in enumerate(embed_ids):
                    lut[tid] = int(row_i)
                self._embed_lut = lut
                self._embed_patch_matrix = _pkg.torch.stack(embed_rows, dim=0).contiguous()

            if unembed_ids and isinstance(unembed_w, _pkg.torch.Tensor):
                self._unembed_patch_ids = _pkg.torch.tensor(unembed_ids, dtype=_pkg.torch.long, device=unembed_w.device)
                self._unembed_patch_matrix = _pkg.torch.stack(unembed_rows, dim=0).contiguous()

    def unbind_model(self) -> None:
        """Detach cached module pointers (`embed.weight` and `lm_head.weight` were never mutated)."""
        self._braked_backbone = None
        self._phase_braked_backbones.clear()
        self._embed_lut = None
        self._embed_patch_matrix = None
        self._unembed_patch_ids = None
        self._unembed_patch_matrix = None
        self._bound_embed_mod = None
        self._bound_lm_head = None
        self._layer_mlp_mods.clear()
        self._phase_layer_mlp_mods.clear()
        self._layer_sconv_gains.clear()

    def build_layer_moe_wrapper(
        self,
        layer_idx: int,
        *,
        d_model: int,
        max_slots: int,
        base_mlp: nn.Module | None = None,
        post_mlp_conv: nn.Module | None = None,
        device: torch.device | str = "cpu",
        use_compile: bool = True,
    ) -> _pkg.SidecarMoEWrapper:
        """Materialize a zero-graph-break `SidecarMoEWrapper` for `layer_idx` across all mounted banks."""
        wrapper = _pkg.SidecarMoEWrapper(
            d_model=d_model,
            max_slots=max_slots,
            base_mlp=base_mlp,
            post_mlp_conv=post_mlp_conv,
            gate_cap=self.gate_cap,
            up_cap=self.up_cap,
            device=device,
            use_compile=use_compile,
        )
        loop_start = self.topology.prelude_layers
        loop_end = loop_start + self.topology.loop_layers
        is_loop = loop_start <= layer_idx < loop_end
        passes = range(self.topology.loop_passes) if is_loop else range(1)

        for bank_key, smap in self._by_bank.items():
            matched: list[tuple[int, _pkg.SoftcappedSwiGLUSidecar]] = []
            for p_i in passes:
                vs = _pkg.coord_to_visit_step(_pkg.LoopSiteKey(layer=layer_idx, visit=p_i), self.topology)
                if vs in smap:
                    matched.append((p_i, smap[vs]))
            if not matched:
                continue
            first_sc = matched[0][1]
            same_weights = len(matched) == len(list(passes)) and all(
                _pkg.sidecars_share_identical_pack(first_sc, sc)
                for _, sc in matched[1:]
            )
            if same_weights:
                wrapper.register_bank_slots(
                    bank_key,
                    w_gate=first_sc.w_gate,
                    w_up=first_sc.w_up,
                    w_down=first_sc.w_down,
                    slot_pass_scales=first_sc.slot_pass_scales,
                    post_conv_calibrated=first_sc.post_conv_calibrated,
                    slot_calib_mask=first_sc.slot_calib_mask,
                    router_weights=first_sc.router_weights,
                    router_biases=first_sc.router_biases,
                    router_slot_mask=first_sc.router_slot_mask,
                )
            else:
                wg_cat = _pkg.torch.cat([sc.w_gate for _, sc in matched], dim=0)
                wu_cat = _pkg.torch.cat([sc.w_up for _, sc in matched], dim=0)
                wd_cat = _pkg.torch.cat([sc.w_down for _, sc in matched], dim=1)
                total_span = int(wg_cat.shape[0])
                cat_dev = wg_cat.device
                sm = _pkg.torch.zeros((3, total_span), dtype=_pkg.torch.float32, device=cat_dev)
                cm = _pkg.torch.zeros((total_span,), dtype=_pkg.torch.float32, device=cat_dev)
                any_router = any(sc.router_weights is not None for _, sc in matched)
                rw_cat = (
                    _pkg.torch.zeros((total_span, d_model), dtype=_pkg.torch.float32, device=cat_dev)
                    if any_router
                    else None
                )
                rb_cat = (
                    _pkg.torch.zeros((total_span,), dtype=_pkg.torch.float32, device=cat_dev)
                    if any_router
                    else None
                )
                rm_cat = (
                    _pkg.torch.zeros((total_span,), dtype=_pkg.torch.float32, device=cat_dev)
                    if any_router
                    else None
                )
                offset = 0
                for p_i, sc in matched:
                    sp = int(sc.w_gate.shape[0])
                    assert sc.slot_pass_scales is not None
                    sm[p_i, offset : offset + sp] = sc.slot_pass_scales[p_i]
                    if sc.slot_calib_mask is not None:
                        cm[offset : offset + sp] = sc.slot_calib_mask.to(device=cat_dev, dtype=_pkg.torch.float32)
                    else:
                        cm[offset : offset + sp] = 0.0 if sc.post_conv_calibrated else 1.0
                    if any_router and sc.router_weights is not None:
                        assert rw_cat is not None and rb_cat is not None and rm_cat is not None
                        rw_cat[offset : offset + sp] = sc.router_weights.to(device=cat_dev, dtype=_pkg.torch.float32)
                        if sc.router_biases is not None:
                            rb_cat[offset : offset + sp] = sc.router_biases.to(device=cat_dev, dtype=_pkg.torch.float32)
                        if sc.router_slot_mask is not None:
                            rm_cat[offset : offset + sp] = sc.router_slot_mask.to(device=cat_dev, dtype=_pkg.torch.float32)
                        else:
                            rm_cat[offset : offset + sp] = 1.0
                    offset += sp
                wrapper.register_bank_slots(
                    bank_key,
                    w_gate=wg_cat,
                    w_up=wu_cat,
                    w_down=wd_cat,
                    slot_pass_scales=sm,
                    post_conv_calibrated=all(sc.post_conv_calibrated for _, sc in matched),
                    slot_calib_mask=cm,
                    router_weights=rw_cat,
                    router_biases=rb_cat,
                    router_slot_mask=rm_cat,
                )
        return wrapper

    @staticmethod
    def _concat_disjoint_sidecars(
        existing: _pkg.SoftcappedSwiGLUSidecar,
        incoming: _pkg.SoftcappedSwiGLUSidecar,
    ) -> _pkg.SoftcappedSwiGLUSidecar:
        dev = existing.w_gate.device
        d_mod = int(existing.w_gate.shape[1])
        sp1, sp2 = int(existing.w_gate.shape[0]), int(incoming.w_gate.shape[0])
        assert existing.slot_pass_scales is not None and incoming.slot_pass_scales is not None
        sm1 = existing.slot_pass_scales.to(dev)
        sm2 = incoming.slot_pass_scales.to(dev)
        cm1 = (
            existing.slot_calib_mask.to(dev)
            if existing.slot_calib_mask is not None
            else _pkg.torch.full((sp1,), 0.0 if existing.post_conv_calibrated else 1.0, dtype=_pkg.torch.float32, device=dev)
        )
        cm2 = (
            incoming.slot_calib_mask.to(dev)
            if incoming.slot_calib_mask is not None
            else _pkg.torch.full((sp2,), 0.0 if incoming.post_conv_calibrated else 1.0, dtype=_pkg.torch.float32, device=dev)
        )
        rw_merged: torch.Tensor | None = None
        rb_merged: torch.Tensor | None = None
        rm_merged: torch.Tensor | None = None
        if existing.router_weights is not None or incoming.router_weights is not None:
            rw1 = existing.router_weights.to(dev) if existing.router_weights is not None else _pkg.torch.zeros((sp1, d_mod), dtype=_pkg.torch.float32, device=dev)
            rw2 = incoming.router_weights.to(dev) if incoming.router_weights is not None else _pkg.torch.zeros((sp2, d_mod), dtype=_pkg.torch.float32, device=dev)
            b1 = existing.router_biases.to(dev) if existing.router_biases is not None else _pkg.torch.zeros((sp1,), dtype=_pkg.torch.float32, device=dev)
            b2 = incoming.router_biases.to(dev) if incoming.router_biases is not None else _pkg.torch.zeros((sp2,), dtype=_pkg.torch.float32, device=dev)
            m1 = (
                existing.router_slot_mask.to(dev)
                if existing.router_slot_mask is not None
                else _pkg.torch.full((sp1,), 1.0 if existing.router_weights is not None else 0.0, dtype=_pkg.torch.float32, device=dev)
            )
            m2 = (
                incoming.router_slot_mask.to(dev)
                if incoming.router_slot_mask is not None
                else _pkg.torch.full((sp2,), 1.0 if incoming.router_weights is not None else 0.0, dtype=_pkg.torch.float32, device=dev)
            )
            rw_merged = _pkg.torch.cat([rw1, rw2], dim=0)
            rb_merged = _pkg.torch.cat([b1, b2], dim=0)
            rm_merged = _pkg.torch.cat([m1, m2], dim=0)
        return _pkg.SoftcappedSwiGLUSidecar(
            visit_step=incoming.visit_step,
            w_gate=_pkg.torch.cat([existing.w_gate, incoming.w_gate.to(dev)], dim=0),
            w_up=_pkg.torch.cat([existing.w_up, incoming.w_up.to(dev)], dim=0),
            w_down=_pkg.torch.cat([existing.w_down, incoming.w_down.to(dev)], dim=1),
            gate_cap=existing.gate_cap,
            up_cap=existing.up_cap,
            pass_scale=_pkg.DEFAULT_PASS_SCALE,
            slot_pass_scales=_pkg.torch.cat([sm1, sm2], dim=1),
            router_weights=rw_merged,
            router_biases=rb_merged,
            router_slot_mask=rm_merged,
            post_conv_calibrated=existing.post_conv_calibrated and incoming.post_conv_calibrated,
            slot_calib_mask=_pkg.torch.cat([cm1, cm2], dim=0),
        )

    def mount_sidecar(self, bank_key: str, sidecar: _pkg.SoftcappedSwiGLUSidecar) -> None:
        if not 0 <= sidecar.visit_step < self.topology.total_visit_steps:
            raise ValueError(
                f"visit_step {sidecar.visit_step} out of range 0..{self.topology.total_visit_steps}"
            )
        if bank_key in ("__permanent_static__", "UnifiedStatic"):
            existing_perm = self._permanent_static.get(sidecar.visit_step)
            self._permanent_static[sidecar.visit_step] = (
                sidecar
                if existing_perm is None
                else self._concat_disjoint_sidecars(existing_perm, sidecar)
            )
            return
        canon = _pkg.canonical_manifest_bank(bank_key)
        if canon == "Base":
            raise ValueError("Dynamic sidecar cannot be mounted directly onto 'Base'; use permanent_static")
        if canon.startswith("ExoRole:"):
            self._has_role_banks = True
        existing = self._by_bank.setdefault(canon, {}).get(sidecar.visit_step)
        self._by_bank[canon][sidecar.visit_step] = (
            sidecar if existing is None else self._concat_disjoint_sidecars(existing, sidecar)
        )

    def to_device(self, device: Any) -> None:
        dev = _pkg.torch.device(device)

        def _move(sc: _pkg.SoftcappedSwiGLUSidecar) -> _pkg.SoftcappedSwiGLUSidecar:
            return _pkg.SoftcappedSwiGLUSidecar(
                visit_step=sc.visit_step,
                w_gate=sc.w_gate.to(device=dev, dtype=_pkg.torch.float32),
                w_up=sc.w_up.to(device=dev, dtype=_pkg.torch.float32),
                w_down=sc.w_down.to(device=dev, dtype=_pkg.torch.float32),
                gate_cap=sc.gate_cap,
                up_cap=sc.up_cap,
                pass_scale=sc.pass_scale,
                slot_pass_scales=sc.slot_pass_scales.to(device=dev, dtype=_pkg.torch.float32) if sc.slot_pass_scales is not None else None,
                router_weights=sc.router_weights.to(device=dev, dtype=_pkg.torch.float32) if sc.router_weights is not None else None,
                router_biases=sc.router_biases.to(device=dev, dtype=_pkg.torch.float32) if sc.router_biases is not None else None,
                router_slot_mask=sc.router_slot_mask.to(device=dev, dtype=_pkg.torch.float32) if sc.router_slot_mask is not None else None,
                post_conv_calibrated=sc.post_conv_calibrated,
                slot_calib_mask=sc.slot_calib_mask.to(device=dev, dtype=_pkg.torch.float32) if sc.slot_calib_mask is not None else None,
            )

        self._permanent_static = {vs: _move(sc) for vs, sc in self._permanent_static.items()}
        self._by_bank = {bk: {vs: _move(sc) for vs, sc in smap.items()} for bk, smap in self._by_bank.items()}
        self._layer_sconv_gains = {li: g.to(device=dev, dtype=_pkg.torch.float32) for li, g in self._layer_sconv_gains.items()}
        if self._embed_lut is not None:
            self._embed_lut = self._embed_lut.to(device=dev)
        if self._embed_patch_matrix is not None:
            self._embed_patch_matrix = self._embed_patch_matrix.to(device=dev)
        if self._unembed_patch_ids is not None:
            self._unembed_patch_ids = self._unembed_patch_ids.to(device=dev)
        if self._unembed_patch_matrix is not None:
            self._unembed_patch_matrix = self._unembed_patch_matrix.to(device=dev)

    def apply_visit_step(
        self,
        bank_key: str,
        visit_step: int,
        post_conv_hidden: torch.Tensor,
        *,
        pre_mlp_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        perm = self._permanent_static.get(visit_step)
        resolved = self.resolve_bank_key(bank_key)
        dyn = None if resolved == "Base" else self._by_bank.get(resolved, {}).get(visit_step)
        if perm is None and dyn is None:
            return post_conv_hidden
        coord = _pkg.visit_step_to_coord(visit_step, self.topology)
        mlp_mod = self._phase_layer_mlp_mods.get(resolved, self._layer_mlp_mods).get(coord.layer)
        sconv_gain = self._layer_sconv_gains.get(coord.layer)
        out = post_conv_hidden
        if perm is not None:
            out = perm.apply(
                out,
                pre_mlp_input=pre_mlp_input,
                pass_idx=coord.visit,
                mlp_module=mlp_mod,
                sconv_cursor_gain=sconv_gain,
            )
        if dyn is not None:
            out = dyn.apply(
                out,
                pre_mlp_input=pre_mlp_input,
                pass_idx=coord.visit,
                mlp_module=mlp_mod,
                sconv_cursor_gain=sconv_gain,
            )
        return out
