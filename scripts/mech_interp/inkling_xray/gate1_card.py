"""Card 5 (`card5_gate1_diode_router_wake.png`): Fail-closed `Inkling2Loop` Gate-1 Stop-the-Line
Cartridge Audit across `X_bg (10 Hippocratic Habitats) / X_sib_fail / X_sib_pass`:
1. `SoftcappedSwiGLU(gate_cap, up_cap)` Zener diode selectivity across all `[0..slot_width)` neurons & banks,
2. Post-sigmoid joint `128 + R` MoE router margins (`s_tilde - tau_8`) + untied `vocab_patches` check,
3. Causal `4`-tap `ShortConv` (`k = 4`) `conv1d` impulse convolution & trailing wake (`ADR-01`, `ADR-10`)."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

from worker_common.banks import (
    INKLING_2_MINI_3PASS,
    LoopSiteKey,
    coord_to_visit_step,
    parse_canonical_site_key,
)

TEN_HIPPOCRATIC_HABITATS: tuple[str, ...] = (
    "WarmConv",
    "Literary",
    "TechProse",
    "Math",
    "SQL",
    "Python",
    "Rust",
    "TypeScript",
    "Go",
    "Shell",
)


@dataclass(frozen=True, slots=True)
class _CompiledSlotGroup:
    bank: str
    site_key: str
    layer: int
    visit: int
    visit_step: int
    slot_width: int
    pass_scale_at_visit: float
    post_conv_calibrated: bool
    w_gate: Any            # [W, D] float32 ndarray
    w_up: Any              # [W, D] float32 ndarray
    w_down: Any            # [D, W] float32 ndarray
    router_weights: Any | None  # [W, D] float32 ndarray or None
    router_biases: Any | None   # [W] float32 ndarray or None


def _softcapped_swiglu_np(gate: Any, up: Any, gate_cap: float = 4.0, up_cap: float = 25.0) -> tuple[Any, Any]:
    import numpy as np

    g = np.asarray(gate, dtype=np.float64)
    u = np.asarray(up, dtype=np.float64)
    sig_g = 1.0 / (1.0 + np.exp(-np.clip(g, -40.0, 40.0)))
    zener = (gate_cap * np.tanh(g / gate_cap)) * sig_g
    act = zener * (up_cap * np.tanh(u / up_cap))
    return zener.astype(np.float32), act.astype(np.float32)


def _parse_manifest_pass_scale(raw_ps: Any, site_key: str) -> tuple[float, float, float]:
    if raw_ps is None:
        return (1.0, 1.0, 1.0)
    if not isinstance(raw_ps, (list, tuple)) or len(raw_ps) != 3:
        raise ValueError(f"Invalid pass_scale {raw_ps!r} at site {site_key!r}: expected length-3 list")
    out: list[float] = []
    for val in raw_ps:
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or float(val) < 0.0:
            raise ValueError(f"Invalid pass_scale element {val!r} at site {site_key!r}")
        out.append(float(val))
    return (out[0], out[1], out[2])


def _extract_compiled_site_slots(
    manifest: dict[str, Any],
    d_model: int,
) -> tuple[list[_CompiledSlotGroup], float, float]:
    import numpy as np

    topo = INKLING_2_MINI_3PASS
    gate_cap, up_cap = 4.0, 25.0
    sc_spec = manifest.get("softcapped_swiglu")
    if isinstance(sc_spec, dict):
        gate_cap = float(sc_spec.get("gate_softcap", gate_cap))
        up_cap = float(sc_spec.get("up_softcap", up_cap))
        if not math.isfinite(gate_cap) or not math.isfinite(up_cap) or gate_cap <= 0.0 or up_cap <= 0.0:
            raise ValueError(f"Invalid softcapped_swiglu spec: {sc_spec!r}")

    bank_sources: list[tuple[str, Any]] = []
    raw_banks = manifest.get("banks", {})
    if not isinstance(raw_banks, dict):
        raise ValueError("cartridge_manifest['banks'] must be a dict")
    for b_name, s_map in raw_banks.items():
        bank_sources.append((str(b_name), s_map))
    raw_perm = manifest.get("permanent_static", {})
    if raw_perm:
        if not isinstance(raw_perm, dict):
            raise ValueError("cartridge_manifest['permanent_static'] must be a dict")
        bank_sources.append(("permanent_static", raw_perm))

    loop_start = topo.prelude_layers
    loop_end = loop_start + topo.loop_layers
    groups: list[_CompiledSlotGroup] = []

    for bank_name, site_map in bank_sources:
        if not isinstance(site_map, dict):
            raise ValueError(f"Bank {bank_name!r} site map must be a dict")
        for raw_site_key, raw_entries in site_map.items():
            coord = parse_canonical_site_key(str(raw_site_key), topo)
            has_explicit_at = "@" in str(raw_site_key)
            entries = raw_entries if isinstance(raw_entries, list) else [raw_entries]
            for ent in entries:
                if not isinstance(ent, dict):
                    raise ValueError(f"Slot entry at {bank_name!r} {raw_site_key!r} must be a dict")
                for req_k in ("w_gate", "w_up", "w_down"):
                    if req_k not in ent:
                        raise ValueError(f"Slot entry at {bank_name!r} {raw_site_key!r} missing {req_k!r}")

                wg = np.asarray(ent["w_gate"], dtype=np.float32)
                wu = np.asarray(ent["w_up"], dtype=np.float32)
                wd = np.asarray(ent["w_down"], dtype=np.float32)
                if wg.ndim != 2 or wg.shape[1] != d_model or wg.shape[0] < 1:
                    raise ValueError(
                        f"w_gate at {bank_name!r} {raw_site_key!r} has shape {wg.shape}, expected [width, {d_model}]"
                    )
                slot_width = int(wg.shape[0])
                if wu.shape != (slot_width, d_model):
                    raise ValueError(
                        f"w_up at {bank_name!r} {raw_site_key!r} has shape {wu.shape}, expected ({slot_width}, {d_model})"
                    )
                if wd.shape != (d_model, slot_width):
                    raise ValueError(
                        f"w_down at {bank_name!r} {raw_site_key!r} has shape {wd.shape}, expected ({d_model}, {slot_width})"
                    )
                if not (np.isfinite(wg).all() and np.isfinite(wu).all() and np.isfinite(wd).all()):
                    raise ValueError(f"Non-finite slot weights at {bank_name!r} {raw_site_key!r}")

                # Prefer canonical plural `router_weights` / `router_biases`; support legacy singular only when absent:
                raw_rw = ent.get("router_weights")
                if raw_rw is None and "router_weight" in ent:
                    raw_rw = ent.get("router_weight")
                raw_rb = ent.get("router_biases")
                if raw_rb is None and "router_bias" in ent:
                    raw_rb = ent.get("router_bias")

                if (raw_rw is None) != (raw_rb is None):
                    raise ValueError(
                        f"Slot entry at {bank_name!r} {raw_site_key!r} must specify both router_weights and router_biases or neither"
                    )
                rw_mat: Any | None = None
                rb_vec: Any | None = None
                if raw_rw is not None and raw_rb is not None:
                    rw_arr = np.asarray(raw_rw, dtype=np.float32)
                    if rw_arr.ndim == 1 and slot_width == 1 and rw_arr.size == d_model:
                        rw_arr = rw_arr.reshape(1, d_model)
                    if rw_arr.shape != (slot_width, d_model) or not np.isfinite(rw_arr).all():
                        raise ValueError(
                            f"Invalid router_weights shape {rw_arr.shape} at {bank_name!r} {raw_site_key!r}; expected ({slot_width}, {d_model})"
                        )
                    rb_arr = np.asarray(raw_rb, dtype=np.float32).reshape(-1)
                    if rb_arr.size == 1 and slot_width > 1 and "router_biases" not in ent:
                        rb_arr = np.full((slot_width,), float(rb_arr[0]), dtype=np.float32)
                    if rb_arr.shape != (slot_width,) or not np.isfinite(rb_arr).all():
                        raise ValueError(
                            f"Invalid router_biases shape {rb_arr.shape} at {bank_name!r} {raw_site_key!r}; expected ({slot_width},)"
                        )
                    rw_mat = rw_arr
                    rb_vec = rb_arr

                has_explicit_ps = "pass_scale" in ent
                ps_tuple = _parse_manifest_pass_scale(ent.get("pass_scale"), str(raw_site_key))
                post_conv_cal = bool(ent.get("post_conv_calibrated", False))

                if not has_explicit_at and has_explicit_ps and loop_start <= coord.layer < loop_end:
                    target_coords = [
                        LoopSiteKey(layer=coord.layer, visit=p_i)
                        for p_i in range(topo.loop_passes)
                        if ps_tuple[p_i] != 0.0
                    ]
                else:
                    target_coords = [coord]

                for tc in target_coords:
                    v_step = coord_to_visit_step(tc, topo)
                    groups.append(
                        _CompiledSlotGroup(
                            bank=bank_name,
                            site_key=tc.to_canonical_wire_key(),
                            layer=tc.layer,
                            visit=tc.visit,
                            visit_step=v_step,
                            slot_width=slot_width,
                            pass_scale_at_visit=float(ps_tuple[tc.visit]),
                            post_conv_calibrated=post_conv_cal,
                            w_gate=wg,
                            w_up=wu,
                            w_down=wd,
                            router_weights=rw_mat,
                            router_biases=rb_vec,
                        )
                    )

    if not groups:
        raise ValueError("cartridge_manifest contains zero executable slot entries")
    return groups, gate_cap, up_cap


def _convolve_shortconv_impulse_4tap(
    impulse_t0: Any,
    conv_weight_raw: Any,
    *,
    post_conv_calibrated: bool,
) -> tuple[list[float], list[float]]:
    """Evaluate causal depthwise `ShortConv` (`(u + conv1d(u, w_conv)) / sqrt(k + 1)`) via `F.conv1d`
    over a 4-step `[wake_t0, 0, 0, 0]` impulse for both raw and cursor-calibrated sidecar injection."""
    import torch
    import torch.nn.functional as F

    u0 = torch.as_tensor(impulse_t0, dtype=torch.float32).reshape(-1)
    d_dim = int(u0.shape[0])
    cw = torch.as_tensor(conv_weight_raw, dtype=torch.float32)
    k_sz = int(cw.shape[-1])
    if k_sz <= 0:
        raise ValueError(f"Invalid ShortConv kernel size {k_sz}")
    cw_3d = cw.reshape(d_dim, 1, k_sz).contiguous()
    scale_sc = 1.0 / math.sqrt(float(k_sz + 1))

    def _run_causal_4steps(vec_t0: torch.Tensor) -> list[float]:
        seq = torch.zeros((1, d_dim, 4), dtype=torch.float32)
        seq[0, :, 0] = vec_t0
        padded = F.pad(seq, (k_sz - 1, 0))
        conv_out = F.conv1d(padded, cw_3d, groups=d_dim)
        y = (seq + conv_out) * scale_sc  # [1, D, 4]
        return [float(torch.sqrt(torch.mean(y[0, :, t] ** 2)).item()) for t in range(4)]

    raw_wake = _run_causal_4steps(u0)
    if post_conv_calibrated:
        tap0_gain = (1.0 + cw_3d[:, 0, -1]) * scale_sc
        if bool((tap0_gain.abs() < 1e-6).any().item()):
            raise ValueError("Singular ShortConv cursor tap encountered during Gate-1 wake audit")
        cal_u0 = u0 / tap0_gain
    else:
        cal_u0 = u0
    calibrated_wake = _run_causal_4steps(cal_u0)
    return raw_wake, calibrated_wake


class InsufficientGate1LabelsError(ValueError):
    """Raised when Card 5 lacks labeled `h0_pass == True` or `h0_pass == False` contrast rows (`B11`)."""


def render_card5_gate1_diode_router_wake(
    out_png: Path | str,
    *,
    bundle_dir: Path | str | Any | None = None,
    skeleton_path: Path | str | None = None,
    provenance_header: str | None = None,
    cartridge_manifest: dict[str, Any] | Path | str | None = None,
    x_bg_by_habitat: dict[str, Any] | None = None,
    x_sib_fail: Any | None = None,
    x_sib_pass: Any | None = None,
) -> dict[str, Any]:
    """Render `card5_gate1_diode_router_wake.png` and return quantitative Gate-1 audit metrics.

    Fail-closed contract: requires both `cartridge_manifest` and `inkling_skeleton.safetensors`,
    requires labeled `X_sib_pass` and `X_sib_fail` activations (`0` unlabeled `[:half]`/`[half:]`
    splitting, `0` Gaussian synthesis), and marks unmeasured habitats as `UNMEASURED / N/A` (`None`).
    """
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["text.parse_math"] = False
    import matplotlib.pyplot as plt
    import numpy as np
    import pyarrow.parquet as pq
    from safetensors import safe_open

    from inkling_lab.bundle_io import (
        BundlePaths,
        VerifiedBundleGeneration,
        extract_ordered_site_visits,
        resolve_and_verify_bundle_generation,
    )
    from inkling_lab.skeleton import load_inkling_skeleton

    verified_gen: VerifiedBundleGeneration | None = None
    if isinstance(bundle_dir, (BundlePaths, VerifiedBundleGeneration)):
        verified_gen = resolve_and_verify_bundle_generation(bundle_dir)
    elif bundle_dir is not None and str(bundle_dir).strip():
        verified_gen = resolve_and_verify_bundle_generation(Path(bundle_dir))

    from .provenance import manifest_identity
    identity = manifest_identity(verified_gen)
    if isinstance(cartridge_manifest, dict):
        if identity.digest is not None:
            # The acquisition and publication readers must agree on the exact parsed coefficients.
            recorded_obj, recorded_comparison = identity.bind(identity)
            if recorded_obj != cartridge_manifest:
                raise ValueError("Gate-1 cartridge differs from the measured D1 generation")
            provenance_header = recorded_comparison["plot_header"]
        manifest_obj = cartridge_manifest
    elif cartridge_manifest:
        manifest_obj, comparison = identity.bind(identity, str(cartridge_manifest))
        provenance_header = comparison["plot_header"]
    else:
        raise ValueError("render_card5_gate1_diode_router_wake requires a cartridge_manifest")
    if not isinstance(manifest_obj, dict):
        raise ValueError("cartridge_manifest must decode to a JSON object")
    if provenance_header is None:
        provenance_header = "Legacy cartridge identity unverified"
    sk_obj: dict[str, Any] | None = None
    if skeleton_path is not None and str(skeleton_path).strip():
        sk_path = Path(skeleton_path)
        if not sk_path.is_file():
            raise FileNotFoundError(f"Skeleton file not found: {sk_path}")
        sk_obj = load_inkling_skeleton(sk_path)
    elif verified_gen is not None:
        b_root = verified_gen.logical_bundle_dir
        for cand_sk in (
            verified_gen.pinned_dir / "inkling_skeleton.safetensors",
            b_root / "inkling_skeleton.safetensors",
            b_root.parent / "inkling_skeleton.safetensors",
        ):
            if cand_sk.is_file():
                sk_obj = load_inkling_skeleton(cand_sk)
                break

    if sk_obj is None or "tensors" not in sk_obj or "config" not in sk_obj:
        raise ValueError(
            "render_card5_gate1_diode_router_wake requires inkling_skeleton.safetensors "
            "(pass skeleton_path=... or place inkling_skeleton.safetensors alongside bundle_dir)"
        )

    sk_tensors: dict[str, Any] = sk_obj["tensors"]
    d_model = int(sk_obj["config"]["hidden_size"])
    if d_model <= 0:
        raise ValueError(f"Invalid hidden_size {d_model} in inkling_skeleton.safetensors")

    slot_groups, gate_cap, up_cap = _extract_compiled_site_slots(manifest_obj, d_model)
    referenced_layers = sorted({sg.layer for sg in slot_groups})
    routed_layers = sorted({sg.layer for sg in slot_groups if sg.router_weights is not None})

    layer_ln_weights: dict[int, Any] = {}
    layer_conv_weights: dict[int, Any] = {}
    layer_router_gates: dict[int, tuple[Any, Any]] = {}
    for l_idx in referenced_layers:
        ln_key = f"model.layers.{l_idx}.post_attention_layernorm.weight"
        conv_key = f"model.layers.{l_idx}.post_mlp_convolution.conv1d.weight"
        if ln_key not in sk_tensors:
            raise ValueError(f"Skeleton missing required RMSNorm weight {ln_key!r}")
        if conv_key not in sk_tensors:
            raise ValueError(f"Skeleton missing required ShortConv kernel {conv_key!r}")
        ln_np = sk_tensors[ln_key].float().cpu().numpy().reshape(-1)
        if ln_np.size != d_model:
            raise ValueError(f"{ln_key} dim {ln_np.size} != d_model {d_model}")
        cw_np = sk_tensors[conv_key].float().cpu().numpy()
        if int(cw_np.shape[0]) != d_model:
            raise ValueError(f"{conv_key} leading dim {int(cw_np.shape[0])} != d_model {d_model}")
        layer_ln_weights[l_idx] = ln_np
        layer_conv_weights[l_idx] = cw_np

    for l_idx in routed_layers:
        gw_key = f"model.layers.{l_idx}.mlp.gate.weight"
        gb_key = f"model.layers.{l_idx}.mlp.gate.e_score_correction_bias"
        if gw_key not in sk_tensors:
            raise ValueError(f"Skeleton missing required native MoE router gate {gw_key!r}")
        nat_gw = sk_tensors[gw_key].float().cpu().numpy()
        if nat_gw.ndim != 2 or int(nat_gw.shape[1]) != d_model:
            raise ValueError(f"{gw_key} shape {nat_gw.shape} incompatible with d_model={d_model}")
        nat_gb = (
            sk_tensors[gb_key].float().cpu().numpy().reshape(-1)
            if gb_key in sk_tensors
            else np.zeros((int(nat_gw.shape[0]),), dtype=np.float32)
        )
        if nat_gb.size != int(nat_gw.shape[0]):
            raise ValueError(f"{gb_key} size {nat_gb.size} != num_experts {int(nat_gw.shape[0])}")
        layer_router_gates[l_idx] = (nat_gw, nat_gb)

    def _coerce_2d_states(raw_arr: Any, label: str) -> Any:
        arr = np.asarray(raw_arr, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != d_model:
            raise ValueError(f"{label} must be non-empty with last dim d_model={d_model}, got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"{label} contains non-finite values")
        return arr

    # Load measured activations from `bundle_dir` and/or explicit arrays (`0` synthetic fallbacks):
    bundle_states_by_visit: dict[int, Any] = {}
    a_rows: list[dict[str, Any]] = []
    n_bundle_anchors = 0
    if verified_gen is not None:
        paths = verified_gen.paths
        b_root = verified_gen.logical_bundle_dir
        anchors_p = paths.anchors_parquet
        states_p = paths.states_safetensors
        if not anchors_p.is_file() or not states_p.is_file():
            raise FileNotFoundError(
                f"bundle_dir {b_root} must contain both anchors.parquet and states.safetensors"
            )
        a_rows = pq.read_table(anchors_p).to_pylist()
        with safe_open(str(states_p), framework="pt", device="cpu") as sf:
            st_key = "mlp_in" if "mlp_in" in sf.keys() else ("resid_post" if "resid_post" in sf.keys() else "")
            if not st_key:
                raise ValueError(f"states.safetensors in {b_root} missing 'mlp_in' and 'resid_post'")
            z_tensor = sf.get_tensor(st_key).float().numpy()
            sv = extract_ordered_site_visits(
                sf,
                expected_n_sites=int(z_tensor.shape[1]),
                allow_ordinal_fallback=True,
            )
        if z_tensor.ndim != 3 or int(z_tensor.shape[-1]) != d_model:
            raise ValueError(
                f"Bundle state tensor {st_key!r} shape {z_tensor.shape} incompatible with d_model={d_model}"
            )
        n_bundle_anchors = int(z_tensor.shape[0])
        for idx_v, v_id in enumerate(sv):
            bundle_states_by_visit[int(v_id)] = z_tensor[:, idx_v, :]

    def _visit_states_for_slot(sg: _CompiledSlotGroup) -> Any | None:
        if not bundle_states_by_visit:
            return None
        if sg.visit_step in bundle_states_by_visit:
            return bundle_states_by_visit[sg.visit_step]
        raise ValueError(
            f"Bundle states.safetensors missing visit_step={sg.visit_step} ({sg.site_key}) "
            f"(available visits: {sorted(bundle_states_by_visit.keys())})"
        )

    pass_ids = [
        int(r["anchor_id"])
        for r in a_rows
        if r.get("h0_pass") is True and 0 <= int(r["anchor_id"]) < n_bundle_anchors
    ]
    fail_ids = [
        int(r["anchor_id"])
        for r in a_rows
        if r.get("h0_pass") is False and 0 <= int(r["anchor_id"]) < n_bundle_anchors
    ]

    explicit_xp = _coerce_2d_states(x_sib_pass, "x_sib_pass") if x_sib_pass is not None else None
    explicit_xf = _coerce_2d_states(x_sib_fail, "x_sib_fail") if x_sib_fail is not None else None
    if explicit_xp is None and not pass_ids:
        raise InsufficientGate1LabelsError(
            "Missing labeled X_sib_pass activations (h0_pass == True); refusing unlabeled half-split or synthesis"
        )
    if explicit_xf is None and not fail_ids:
        raise InsufficientGate1LabelsError(
            "Missing labeled X_sib_fail activations (h0_pass == False); refusing unlabeled half-split or synthesis"
        )

    explicit_bg: dict[str, Any] = {}
    if x_bg_by_habitat is not None:
        if not isinstance(x_bg_by_habitat, dict):
            raise ValueError("x_bg_by_habitat must be a dict mapping habitat names to state arrays")
        canon_hab_lookup = {h.lower(): h for h in TEN_HIPPOCRATIC_HABITATS}
        for raw_h, raw_mat in x_bg_by_habitat.items():
            if raw_mat is None:
                continue
            arr_cand = np.asarray(raw_mat, dtype=np.float32)
            if arr_cand.size == 0:
                continue
            canon_h = canon_hab_lookup.get(str(raw_h).strip().lower(), str(raw_h))
            explicit_bg[canon_h] = _coerce_2d_states(arr_cand, f"x_bg_by_habitat[{raw_h!r}]")

    hab_anchor_ids: dict[str, list[int]] = {}
    for hab in TEN_HIPPOCRATIC_HABITATS:
        if hab in explicit_bg:
            continue
        ids_h = [
            int(r["anchor_id"])
            for r in a_rows
            if str(r.get("habitat") or "").strip().lower() == hab.lower()
            and str(r.get("anchor_kind") or "") == "turn_open_think"
            and 0 <= int(r["anchor_id"]) < n_bundle_anchors
        ]
        if ids_h:
            hab_anchor_ids[hab] = ids_h

    def _norm_rows(mat: Any, l_idx: int) -> Any:
        m = np.asarray(mat, dtype=np.float32)
        if m.ndim == 1:
            m = m[None, :]
        ln_w = layer_ln_weights[l_idx]
        rms = np.sqrt(np.mean(m * m, axis=-1, keepdims=True) + 1e-6)
        return (m / rms) * ln_w[None, :]

    def _states_for_group(sg: _CompiledSlotGroup, kind: str, hab_name: str = "") -> Any | None:
        v_mat = _visit_states_for_slot(sg)
        if kind == "pass":
            if explicit_xp is not None:
                return _norm_rows(explicit_xp, sg.layer)
            assert v_mat is not None
            return _norm_rows(v_mat[pass_ids], sg.layer)
        if kind == "fail":
            if explicit_xf is not None:
                return _norm_rows(explicit_xf, sg.layer)
            assert v_mat is not None
            return _norm_rows(v_mat[fail_ids], sg.layer)
        if hab_name in explicit_bg:
            return _norm_rows(explicit_bg[hab_name], sg.layer)
        if hab_name in hab_anchor_ids and v_mat is not None:
            return _norm_rows(v_mat[hab_anchor_ids[hab_name]], sg.layer)
        return None

    # ── Panel 5A Metrics: Zener Gate & SoftcappedSwiGLU across ALL `[0..slot_width)` neurons & banks ──
    hab_names = list(TEN_HIPPOCRATIC_HABITATS)
    measured_habitats: list[str] = []
    unmeasured_habitats: list[str] = []
    habitat_max_abs_act: dict[str, float | None] = {}
    zener_by_hab: dict[str, Any] = {}
    act_by_hab: dict[str, Any] = {}

    for hab in hab_names:
        z_cols: list[Any] = []
        a_cols: list[Any] = []
        for sg in slot_groups:
            h_mat = _states_for_group(sg, "hab", hab)
            if h_mat is None:
                continue
            zv, av = _softcapped_swiglu_np(h_mat @ sg.w_gate.T, h_mat @ sg.w_up.T, gate_cap=gate_cap, up_cap=up_cap)
            z_cols.append(zv.reshape(-1))
            a_cols.append((av * sg.pass_scale_at_visit).reshape(-1))
        if z_cols:
            measured_habitats.append(hab)
            z_cat = np.concatenate(z_cols, axis=0)
            a_cat = np.concatenate(a_cols, axis=0)
            zener_by_hab[hab] = z_cat
            act_by_hab[hab] = a_cat
            habitat_max_abs_act[hab] = float(np.max(np.abs(a_cat)))
        else:
            unmeasured_habitats.append(hab)
            habitat_max_abs_act[hab] = None

    def _eval_all_slots(kind: str) -> tuple[Any, Any]:
        z_parts: list[Any] = []
        a_parts: list[Any] = []
        for sg in slot_groups:
            mat = _states_for_group(sg, kind)
            assert mat is not None
            zv, av = _softcapped_swiglu_np(mat @ sg.w_gate.T, mat @ sg.w_up.T, gate_cap=gate_cap, up_cap=up_cap)
            z_parts.append(zv.reshape(-1))
            a_parts.append((av * sg.pass_scale_at_visit).reshape(-1))
        return np.concatenate(z_parts, axis=0), np.concatenate(a_parts, axis=0)

    zener_fail, act_fail = _eval_all_slots("fail")
    zener_pass, act_pass = _eval_all_slots("pass")

    bg_max_abs_act: float | None = (
        float(max(v for v in habitat_max_abs_act.values() if v is not None))
        if measured_habitats
        else None
    )
    fail_mean_act = float(np.mean(act_fail))
    pass_mean_act = float(np.mean(act_pass))

    # ── Panel 5B Metrics: Post-Sigmoid `s_tilde - tau_8` Router Competition across all `[0..slot_width)` ──
    routed_groups = [sg for sg in slot_groups if sg.router_weights is not None and sg.router_biases is not None]

    def _router_margins_for_kind(kind: str) -> Any | None:
        if not routed_groups:
            return None
        parts: list[Any] = []
        for sg in routed_groups:
            assert sg.router_weights is not None and sg.router_biases is not None
            nat_gw, nat_gb = layer_router_gates[sg.layer]
            if kind == "bg":
                hab_mats = [_states_for_group(sg, "hab", h) for h in measured_habitats]
                valid_mats = [m for m in hab_mats if m is not None]
                if not valid_mats:
                    continue
                mat = np.concatenate(valid_mats, axis=0)
            else:
                mat_opt = _states_for_group(sg, kind)
                assert mat_opt is not None
                mat = mat_opt
            nat_s = 1.0 / (1.0 + np.exp(-np.clip(mat @ nat_gw.T, -30.0, 30.0))) + nat_gb[None, :]
            k8 = min(8, int(nat_s.shape[1]))
            tau8 = np.partition(nat_s, int(nat_s.shape[1]) - k8, axis=-1)[:, int(nat_s.shape[1]) - k8]
            s_tilde = (
                1.0 / (1.0 + np.exp(-np.clip(mat @ sg.router_weights.T, -30.0, 30.0)))
                + sg.router_biases[None, :]
            )
            margins = (s_tilde - tau8[:, None]).astype(np.float32)  # [N, slot_width]
            parts.append(margins.reshape(-1))
        return np.concatenate(parts, axis=0) if parts else None

    rm_bg = _router_margins_for_kind("bg")
    rm_fail = _router_margins_for_kind("fail")
    rm_pass = _router_margins_for_kind("pass")

    vocab_patches = manifest_obj.get("vocab_patches") or []
    vocab_valid = all(
        isinstance(vp, dict)
        and int(vp.get("token_id", 0)) < 200_058
        and int(vp.get("token_id", 0)) != 200_054
        for vp in vocab_patches
    )

    # ── Panel 5C Metrics: Real Causal `conv1d` Convolution over `[wake_t0, 0, 0, 0]` + Sidecar Calibration ──
    raw_wakes_per_group: list[list[float]] = []
    cal_wakes_per_group: list[list[float]] = []
    for sg in slot_groups:
        xp_mat = _states_for_group(sg, "pass")
        assert xp_mat is not None
        _, av_pass = _softcapped_swiglu_np(
            xp_mat @ sg.w_gate.T, xp_mat @ sg.w_up.T, gate_cap=gate_cap, up_cap=up_cap
        )
        scaled_act = av_pass * sg.pass_scale_at_visit  # [N_pass, slot_width]
        delta_pass = scaled_act @ sg.w_down.T  # [N_pass, D]
        wake_t0 = np.sqrt(np.mean(delta_pass * delta_pass, axis=0))
        if float(np.linalg.norm(wake_t0)) <= 1e-12:
            wake_t0 = np.sqrt(np.sum(sg.w_down * sg.w_down, axis=1))
        raw_w, cal_w = _convolve_shortconv_impulse_4tap(
            wake_t0,
            layer_conv_weights[sg.layer],
            post_conv_calibrated=sg.post_conv_calibrated,
        )
        raw_wakes_per_group.append(raw_w)
        cal_wakes_per_group.append(cal_w)

    raw_in_conv_wake = [
        float(np.sqrt(np.mean([w[t] ** 2 for w in raw_wakes_per_group])))
        for t in range(4)
    ]
    post_sconv_sidecar_wake = [
        float(np.sqrt(np.mean([w[t] ** 2 for w in cal_wakes_per_group])))
        for t in range(4)
    ]

    # ── Render 3-Panel Card 5 Figure ─────────────────────────────────────────────
    target_png = Path(out_png)
    target_png.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax5a, ax5b, ax5c) = plt.subplots(
        1,
        3,
        figsize=(17.0, 6.4),
        dpi=145,
        gridspec_kw={"width_ratios": [1.55, 1.05, 0.95]},
        constrained_layout=True,
    )

    # Panel 5A: 10-Habitat X_bg (with grey UNMEASURED / N/A cells) vs X_sib_fail vs X_sib_pass
    group_labels = [*hab_names, "X_sib_fail", "X_sib_pass"]
    gx = np.arange(len(group_labels))
    measured_x: list[int] = []
    means_z: list[float] = []
    mins_z: list[float] = []
    maxs_z: list[float] = []
    bar_cols: list[str] = []
    unmeasured_x: list[int] = []

    for idx_h, hab in enumerate(hab_names):
        if hab in zener_by_hab:
            z_arr = zener_by_hab[hab]
            measured_x.append(idx_h)
            means_z.append(float(np.mean(z_arr)))
            mins_z.append(float(np.min(z_arr)))
            maxs_z.append(float(np.max(z_arr)))
            bar_cols.append("#64748b")
        else:
            unmeasured_x.append(idx_h)

    for offset_idx, (z_arr, col_hex) in enumerate(((zener_fail, "#dc2626"), (zener_pass, "#16a34a"))):
        pos_x = len(hab_names) + offset_idx
        measured_x.append(pos_x)
        means_z.append(float(np.mean(z_arr)))
        mins_z.append(float(np.min(z_arr)))
        maxs_z.append(float(np.max(z_arr)))
        bar_cols.append(col_hex)

    for idx_u, u_pos in enumerate(unmeasured_x):
        ax5a.axvspan(
            u_pos - 0.36,
            u_pos + 0.36,
            color="#cbd5e1",
            alpha=0.65,
            label="UNMEASURED / N/A" if idx_u == 0 else None,
        )
    ax5a.bar(measured_x, means_z, width=0.62, color=bar_cols, alpha=0.84, edgecolor="#1e293b", label="Mean Zener Gate")
    ax5a.vlines(measured_x, mins_z, maxs_z, color="#0f172a", linewidth=1.3, label="Min..Max Envelope")
    ax5a.axhline(0.0, color="#334155", linewidth=0.9)
    ax5a.axhline(-0.270, color="#0284c7", linestyle=":", linewidth=1.1, label="Zener Floor (-0.270)")
    ax5a.axhline(gate_cap, color="#7c3aed", linestyle="--", linewidth=1.1, label=f"Softcap (+{gate_cap:.1f})")
    y_lo, y_hi = ax5a.get_ylim()
    y_mid = 0.5 * (y_lo + y_hi)
    for u_pos in unmeasured_x:
        ax5a.text(
            u_pos,
            y_mid,
            "UNMEASURED\nN/A",
            rotation=90,
            ha="center",
            va="center",
            fontsize=6.4,
            fontweight="bold",
            color="#475569",
        )
    ax5a.set_xticks(gx)
    ax5a.set_xticklabels(group_labels, rotation=34, ha="right", fontsize=7.6)
    ax5a.set_ylabel("Zener Gate", fontsize=8.2)
    primary = slot_groups[0]
    total_neurons = sum(sg.slot_width for sg in slot_groups)
    summary_tag = (
        f"{primary.bank} @ {primary.site_key} ({total_neurons} slots)"
        if len(slot_groups) == 1
        else f"{len({sg.bank for sg in slot_groups})} banks, {len(slot_groups)} sites, {total_neurons} neurons"
    )
    ax5a.set_title(
        f"Card 5A: SoftcappedSwiGLU Diode ({summary_tag})\n"
        f"Measured Habitats ({len(measured_habitats)}/10) vs X_sib_fail vs X_sib_pass",
        fontsize=9.0,
        fontweight="bold",
    )
    ax5a.legend(loc="upper left", fontsize=7.1, framealpha=0.90)
    ax5a.grid(axis="y", alpha=0.25)

    # Panel 5B: Post-Sigmoid Router Margin `s_tilde - tau_8`
    vp_note = f"vocab_patches={len(vocab_patches)} (valid={vocab_valid})"
    if not routed_groups or rm_fail is None or rm_pass is None:
        ax5b.set_facecolor("#f1f5f9")
        ax5b.text(
            0.5,
            0.5,
            "UNROUTED CARTRIDGE\n(router_weights = N/A)",
            transform=ax5b.transAxes,
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#475569",
        )
        ax5b.set_xticks([])
        ax5b.set_yticks([])
        router_bg_p95_margin: float | None = None
        router_pass_mean_margin: float | None = None
        router_fail_mean_margin: float | None = None
    else:
        r_labels = ["X_bg (Measured)", "X_sib_fail", "X_sib_pass"]
        rx = np.arange(3)
        r_slots: list[tuple[int, Any, str]] = []
        if rm_bg is not None and rm_bg.size > 0:
            r_slots.append((0, rm_bg, "#64748b"))
        else:
            ax5b.axvspan(-0.32, 0.32, color="#cbd5e1", alpha=0.65, label="X_bg UNMEASURED / N/A")
        r_slots.append((1, rm_fail, "#dc2626"))
        r_slots.append((2, rm_pass, "#16a34a"))

        rx_m = [pos for pos, _, _ in r_slots]
        r_means = [float(np.mean(arr)) for _, arr, _ in r_slots]
        r_p95 = [float(np.percentile(arr, 95)) for _, arr, _ in r_slots]
        r_p05 = [float(np.percentile(arr, 5)) for _, arr, _ in r_slots]
        r_cols = [col for _, _, col in r_slots]

        ax5b.bar(rx_m, r_means, width=0.52, color=r_cols, alpha=0.84, edgecolor="#1e293b")
        ax5b.vlines(rx_m, r_p05, r_p95, color="#0f172a", linewidth=1.5, label="5th..95th Pct")
        ax5b.axhline(0.0, color="#ef4444", linestyle="--", linewidth=1.2, label="Top-8 Cutoff (s_tilde = tau_8)")
        if rm_bg is None or rm_bg.size == 0:
            ylo_b, yhi_b = ax5b.get_ylim()
            ax5b.text(0, 0.5 * (ylo_b + yhi_b), "N/A", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#475569")
        ax5b.set_xticks(rx)
        ax5b.set_xticklabels(r_labels, fontsize=8.2)
        ax5b.set_ylabel("Post-Sigmoid Margin (s_tilde - tau_8)", fontsize=8.2)
        ax5b.legend(loc="upper left", fontsize=7.3, framealpha=0.90)
        ax5b.grid(axis="y", alpha=0.25)

        router_bg_p95_margin = float(np.percentile(rm_bg, 95)) if (rm_bg is not None and rm_bg.size > 0) else None
        router_fail_mean_margin = float(np.mean(rm_fail))
        router_pass_mean_margin = float(np.mean(rm_pass))

    ax5b.set_title(
        f"Card 5B: Joint (128+R) Router Margin vs tau_8\n{vp_note}",
        fontsize=9.0,
        fontweight="bold",
    )

    # Panel 5C: Real `conv1d` Convolution over `[wake_t0, 0, 0, 0]` Impulse
    lags = np.arange(4)
    ax5c.bar(
        lags - 0.17,
        raw_in_conv_wake,
        width=0.33,
        color="#f59e0b",
        edgecolor="#1e293b",
        label="Raw Pre-ShortConv Impulse",
    )
    ax5c.bar(
        lags + 0.17,
        post_sconv_sidecar_wake,
        width=0.33,
        color="#0d9488",
        edgecolor="#1e293b",
        label="Calibrated Sidecar conv1d Wake",
    )
    ax5c.set_xticks(lags)
    ax5c.set_xticklabels(["t* (cursor)", "t*+1", "t*+2", "t*+3"], fontsize=8.0)
    ax5c.set_ylabel("RMS Residual Gain", fontsize=8.2)
    ax5c.set_title(
        "Card 5C: 4-Tap ShortConv (k=4) conv1d Wake Audit\nImpulse [wake_t0, 0, 0, 0] Trailing Bleed",
        fontsize=9.0,
        fontweight="bold",
    )
    ax5c.legend(loc="upper right", fontsize=7.2, framealpha=0.90)
    ax5c.grid(axis="y", alpha=0.25)

    if provenance_header:
        fig.suptitle(provenance_header, fontsize=10)
    fig.savefig(target_png)
    plt.close(fig)

    return {
        "figure": str(target_png),
        "bank": primary.bank,
        "site_key": primary.site_key,
        "evaluated_banks": sorted({sg.bank for sg in slot_groups}),
        "evaluated_sites": [f"{sg.bank}@{sg.site_key}[w={sg.slot_width}]" for sg in slot_groups],
        "evaluated_neuron_count": int(total_neurons),
        "measured_habitats": measured_habitats,
        "unmeasured_habitats": unmeasured_habitats,
        "habitat_max_abs_act": habitat_max_abs_act,
        "bg_max_abs_act": bg_max_abs_act,
        "sib_fail_mean_act": fail_mean_act,
        "sib_pass_mean_act": pass_mean_act,
        "router_bg_p95_margin": router_bg_p95_margin,
        "router_fail_mean_margin": router_fail_mean_margin,
        "router_pass_mean_margin": router_pass_mean_margin,
        "raw_shortconv_wake_4tap": raw_in_conv_wake,
        "calibrated_shortconv_wake_4tap": post_sconv_sidecar_wake,
        "shortconv_trailing_bleed_post_mount": float(sum(post_sconv_sidecar_wake[1:])),
        "vocab_patches_valid": bool(vocab_valid),
    }
