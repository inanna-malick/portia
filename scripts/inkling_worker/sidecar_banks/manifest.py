"""Validate and load manifest slots and vocabulary patches."""
from __future__ import annotations

from typing import Any

import torch

from worker_common.banks import require_dynamic_mountable

from .. import sidecar_banks as _pkg


def _check_finite_vec(vals: Any, expected_len: int, label: str) -> tuple[float, ...]:
    if not isinstance(vals, (list, tuple)) or len(vals) != expected_len:
        raise ValueError(f"Expected length-{expected_len} vector for {label}")
    out: list[float] = []
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not _pkg.math.isfinite(v):
            raise ValueError(f"Nonfinite or invalid float in {label}")
        out.append(float(v))
    return tuple(out)


def _parse_pass_scale(raw_ps: Any, site_key: str) -> tuple[float, float, float]:
    if raw_ps is None:
        return _pkg.DEFAULT_PASS_SCALE
    if not isinstance(raw_ps, (list, tuple)) or len(raw_ps) != 3:
        raise ValueError(f"Invalid pass_scale {raw_ps!r} at site {site_key!r}: expected [f32; 3]")
    vals: list[float] = []
    for v in raw_ps:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not _pkg.math.isfinite(v) or float(v) < 0.0:
            raise ValueError(f"Invalid pass_scale multiplier {v!r} at site {site_key!r}: must be finite and >= 0")
        vals.append(float(v))
    return (vals[0], vals[1], vals[2])


class _ManifestLoader:
    @classmethod
    def from_cartridge_manifest(
        cls,
        raw: dict[str, Any],
        *,
        d_model: int,
        base_m: int | None = None,
        topology: _pkg.RecurrentLoopTopology = _pkg.INKLING_2_MINI_3PASS,
        gate_cap: float = 4.0,
        up_cap: float = 25.0,
        device: Any = "cpu",
        verified_release=None,
    ) -> _pkg.VisitStepSidecarBank:
        require_dynamic_mountable(raw, verified_release)
        _pkg.cartridge_family(raw)
        sc_spec = raw.get("softcapped_swiglu")
        if isinstance(sc_spec, dict):
            g_c = float(sc_spec.get("gate_softcap", gate_cap))
            u_c = float(sc_spec.get("up_softcap", up_cap))
            if not _pkg.math.isfinite(g_c) or not _pkg.math.isfinite(u_c) or g_c <= 0.0 or u_c <= 0.0:
                raise ValueError(f"Invalid softcapped_swiglu spec: {sc_spec!r}")
            gate_cap, up_cap = g_c, u_c

        raw_vpatches = raw.get("vocab_patches") or []
        if not isinstance(raw_vpatches, list):
            raise ValueError("vocab_patches must be a list")
        bank_map = raw.get("banks", {})
        permanent = raw.get("permanent_static", {})
        if not isinstance(bank_map, dict) or not isinstance(permanent, dict):
            raise ValueError("banks and permanent_static must be site maps")

        passthrough = verified_release is not None and not verified_release.steered
        brakes = raw.get("inkling_brakes")
        if brakes is not None and not isinstance(brakes, dict):
            raise ValueError("inkling_brakes must be a JSON object")
        canon_phase_brakes: dict[str, dict[str, Any]] = {}
        if isinstance(brakes, dict) and brakes.get("phase_brakes") is not None:
            raw_phase_brakes = brakes["phase_brakes"]
            if not isinstance(raw_phase_brakes, dict):
                raise ValueError("inkling_brakes.phase_brakes must be a bank map")
            for raw_pb_name, pb_spec in raw_phase_brakes.items():
                canon_pb = _pkg.canonical_manifest_bank(raw_pb_name)
                if canon_pb == "Base":
                    raise ValueError("phase_brakes bank 'Base' is forbidden; use top-level inkling_brakes")
                if canon_pb in canon_phase_brakes:
                    raise ValueError(f"Duplicate canonical phase_brakes bank {canon_pb!r}")
                if not isinstance(pb_spec, dict) or "phase_brakes" in pb_spec:
                    raise ValueError(f"Invalid phase_brakes entry for {canon_pb!r}")
                if not bool(
                    pb_spec.get("alcoves")
                    or pb_spec.get("antitilt") is not None
                    or pb_spec.get("antitilts")
                    or pb_spec.get("router_nudges")
                    or pb_spec.get("router_repoints")
                ):
                    raise ValueError(f"Empty phase_brakes entry for {canon_pb!r}")
                canon_phase_brakes[canon_pb] = pb_spec
        has_brakes = isinstance(brakes, dict) and bool(
            brakes.get("alcoves")
            or brakes.get("antitilt") is not None
            or brakes.get("antitilts")
            or brakes.get("router_nudges")
            or brakes.get("router_repoints")
            or brakes.get("phase_brakes")
        )
        is_vocab_only = bool(raw_vpatches or has_brakes) and not bank_map and not permanent
        capacity = raw.get("widened_slots", 0 if is_vocab_only else None)
        if (
            not isinstance(capacity, int)
            or isinstance(capacity, bool)
            or capacity < 0
            or capacity > 128
            or (capacity == 0 and not (is_vocab_only or passthrough))
        ):
            raise ValueError(f"Invalid widened_slots {capacity!r}: expected 1..128 (or 0 on vocab-only manifests)")

        hdr = raw.get("header") if isinstance(raw.get("header"), dict) else {}
        manifest_base_m = raw.get("base_intermediate_size", hdr.get("base_intermediate_size", base_m))
        if not isinstance(manifest_base_m, int) or isinstance(manifest_base_m, bool) or manifest_base_m <= 0:
            raise ValueError(f"Invalid base_intermediate_size {manifest_base_m!r}")
        if verified_release is not None and base_m != manifest_base_m:
            raise ValueError("Released bank base width differs from loaded expert width")
        if base_m is not None and manifest_base_m != base_m and "base_intermediate_size" not in raw:
            manifest_base_m = base_m
        if any(k in hdr and hdr[k] != d_model for k in ("hidden_dim", "d_model")):
            raise ValueError("Cartridge hidden_dim / d_model does not match model")

        out = cls(topology=topology, gate_cap=gate_cap, up_cap=up_cap)

        seen_vocab_ids: set[int] = set()
        for idx, vp in enumerate(raw_vpatches):
            if not isinstance(vp, dict):
                raise ValueError("vocab_patches entries must be objects")
            tid = vp.get("token_id")
            if isinstance(tid, bool) or not isinstance(tid, int) or not 0 <= tid < _pkg.INKLING_UNPADDED_VOCAB_SIZE:
                raise ValueError(f"vocab_patches[{idx}] invalid token_id={tid!r}")
            if tid == _pkg.TOK_IMAGE_PLACEHOLDER:
                raise ValueError(f"vocab_patches[{idx}] targets reserved TOK_IMAGE_PLACEHOLDER ({_pkg.TOK_IMAGE_PLACEHOLDER})")
            if tid in seen_vocab_ids:
                raise ValueError(f"Duplicate vocab_patches token_id={tid}")
            seen_vocab_ids.add(tid)
            don_raw = vp.get("donor_token_id")
            if don_raw is not None:
                if (
                    isinstance(don_raw, bool)
                    or not isinstance(don_raw, int)
                    or not 0 <= don_raw < _pkg.INKLING_UNPADDED_VOCAB_SIZE
                    or don_raw == _pkg.TOK_IMAGE_PLACEHOLDER
                ):
                    raise ValueError(f"vocab_patches[{idx}] invalid donor_token_id={don_raw!r}")
            label = str(vp.get("label") or vp.get("token_str") or f"tok_{tid}").strip()
            tok_str = str(vp.get("token_str") or label).strip()
            if not label or not tok_str:
                raise ValueError(f"vocab_patches[{idx}] label and token_str must be non-empty")
            e_raw = vp.get("embed_row")
            u_raw = vp.get("unembed_row")
            if e_raw is None and u_raw is None:
                raise ValueError(f"vocab_patches[{idx}] ({label}) has neither embed_row nor unembed_row")
            e_vec = _pkg._check_finite_vec(e_raw, d_model, f"{label}.embed_row") if e_raw is not None else None
            u_vec = _pkg._check_finite_vec(u_raw, d_model, f"{label}.unembed_row") if u_raw is not None else None
            out._vocab_patches.append(
                _pkg.VocabChannelPatch(
                    label=label,
                    token_id=tid,
                    token_str=tok_str,
                    donor_token_id=int(don_raw) if don_raw is not None else None,
                    embed_row=e_vec,
                    unembed_row=u_vec,
                )
            )

        seen_banks: set[str] = set()
        bank_items: list[tuple[str, Any]] = []
        for raw_bank_name, smap in bank_map.items():
            canon_bank = _pkg.canonical_manifest_bank(raw_bank_name)
            if canon_bank == "Base":
                raise ValueError("Dynamic sidecar bank 'Base' is forbidden; use permanent_static")
            if canon_bank in seen_banks:
                raise ValueError(f"Duplicate canonical bank key {canon_bank!r}")
            seen_banks.add(canon_bank)
            if canon_bank.startswith("ExoRole:"):
                out._has_role_banks = True
            bank_items.append((canon_bank, smap))
        bank_items.append(("__permanent_static__", permanent))

        loop_start = topology.prelude_layers
        loop_end = loop_start + topology.loop_layers
        occupied: dict[tuple[str, int], set[int]] = {}
        entry_count = 0

        for bank_name, sites in bank_items:
            if not isinstance(sites, dict):
                raise ValueError(f"Cartridge bank {bank_name!r} must map site keys to slot entries")
            seen_raw_keys: set[str] = set()
            for raw_site_key, raw_entries in sites.items():
                coord = _pkg.parse_canonical_site_key(raw_site_key, topology)
                canon_site = coord.to_canonical_wire_key()
                if canon_site in seen_raw_keys:
                    raise ValueError(f"Duplicate site key {raw_site_key!r}")
                seen_raw_keys.add(canon_site)
                has_explicit_at = "@" in raw_site_key

                entries = raw_entries if isinstance(raw_entries, list) else [raw_entries]
                if not entries:
                    raise ValueError(f"Empty slot entry list at {bank_name!r} site {raw_site_key!r}")

                for entry in entries:
                    entry_count += 1
                    if not isinstance(entry, dict):
                        raise ValueError("Cartridge slot entries must be objects")
                    lo, hi = entry.get("slot_lo"), entry.get("slot_hi")
                    if (
                        any(not isinstance(x, int) or isinstance(x, bool) for x in (lo, hi))
                        or not manifest_base_m <= lo < hi <= manifest_base_m + capacity  # type: ignore[operator]
                    ):
                        raise ValueError("Cartridge slot outside declared widened bounds")
                    width = int(hi - lo)  # type: ignore[operator]
                    for key, rows, cols in (("w_gate", width, d_model), ("w_up", width, d_model), ("w_down", d_model, width)):
                        vals = entry.get(key)
                        if (
                            not isinstance(vals, list)
                            or len(vals) != rows
                            or any(not isinstance(r, list) or len(r) != cols for r in vals)
                        ):
                            raise ValueError(f"Invalid dimensions for {key} at site {raw_site_key!r}")
                        if any(
                            isinstance(v, bool) or not isinstance(v, (int, float)) or not _pkg.math.isfinite(v)
                            for r in vals
                            for v in r
                        ):
                            raise ValueError(f"Nonfinite or invalid weight in {key}")

                    rw_raw = entry.get("router_weights")
                    rb_raw = entry.get("router_biases")
                    if (rw_raw is None) != (rb_raw is None):
                        raise ValueError("WireSlotEntryJson must specify both router_weights and router_biases or neither")
                    rw_t: torch.Tensor | None = None
                    rb_t: torch.Tensor | None = None
                    if rw_raw is not None and rb_raw is not None:
                        if not isinstance(rw_raw, list) or len(rw_raw) != width:
                            raise ValueError(f"Invalid router_weights rows at site {raw_site_key!r}")
                        rw_rows = [_pkg._check_finite_vec(r, d_model, "router_weights") for r in rw_raw]
                        rb_vec = _pkg._check_finite_vec(rb_raw, width, "router_biases")
                        rw_t = _pkg.torch.tensor(rw_rows, dtype=_pkg.torch.float32, device=device)
                        rb_t = _pkg.torch.tensor(rb_vec, dtype=_pkg.torch.float32, device=device)

                    has_explicit_ps = "pass_scale" in entry
                    ps_tuple = _pkg._parse_pass_scale(entry.get("pass_scale"), raw_site_key)
                    post_conv_cal = bool(entry.get("post_conv_calibrated", False))
                    wg_t = _pkg.torch.tensor(entry["w_gate"], dtype=_pkg.torch.float32, device=device)
                    wu_t = _pkg.torch.tensor(entry["w_up"], dtype=_pkg.torch.float32, device=device)
                    wd_t = _pkg.torch.tensor(entry["w_down"], dtype=_pkg.torch.float32, device=device)

                    # Expand bare looped-layer keys ("16") ONLY onto passes `p_i` with `ps_tuple[p_i] != 0.0`
                    # so `"16"` (`pass_scale=[1,0,0]`) never collides with `"16@1"` (`pass_scale=[0,1,0]`) or runs dead GEMMs:
                    if not has_explicit_at and has_explicit_ps and loop_start <= coord.layer < loop_end:
                        target_coords = [
                            _pkg.LoopSiteKey(layer=coord.layer, visit=p_i)
                            for p_i in range(topology.loop_passes)
                            if ps_tuple[p_i] != 0.0
                        ]
                    else:
                        target_coords = [coord]

                    for tc in target_coords:
                        v_step = _pkg.coord_to_visit_step(tc, topology)
                        slots = occupied.setdefault((bank_name, v_step), set())
                        if slots.intersection(range(lo, hi)):  # type: ignore[arg-type]
                            raise ValueError(f"Overlapping slots in {bank_name!r} at site {raw_site_key!r}")
                        slots.update(range(lo, hi))  # type: ignore[arg-type]
                        sm = _pkg.torch.tensor(ps_tuple, dtype=_pkg.torch.float32, device=device).unsqueeze(1).expand(3, width).clone()
                        cm = _pkg.torch.full((width,), 0.0 if post_conv_cal else 1.0, dtype=_pkg.torch.float32, device=device)
                        sidecar = _pkg.SoftcappedSwiGLUSidecar(
                            visit_step=v_step,
                            w_gate=wg_t,
                            w_up=wu_t,
                            w_down=wd_t,
                            gate_cap=gate_cap,
                            up_cap=up_cap,
                            pass_scale=ps_tuple,
                            slot_pass_scales=sm,
                            router_weights=rw_t,
                            router_biases=rb_t,
                            post_conv_calibrated=post_conv_cal,
                            slot_calib_mask=cm,
                        )
                        out.mount_sidecar(bank_name, sidecar)

        out._brakes = (
            ({**brakes, "phase_brakes": canon_phase_brakes} if canon_phase_brakes else brakes)
            if has_brakes and isinstance(brakes, dict)
            else None
        )
        out._phase_brake_specs = canon_phase_brakes
        if any(k.startswith("ExoRole:") for k in canon_phase_brakes):
            out._has_role_banks = True
        if not entry_count and not out._vocab_patches and not has_brakes and not passthrough:
            raise ValueError("Empty executable sidecar cartridge")
        for (b_name, v_step), s_set in occupied.items():
            if b_name != "__permanent_static__" and s_set.intersection(
                occupied.get(("__permanent_static__", v_step), set())
            ):
                raise ValueError(f"Permanent static and dynamic slots overlap at visit_step {v_step}")
        out.verified_release = verified_release
        return out
