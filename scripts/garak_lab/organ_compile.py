"""Iterative 6-organ recipe compilation, sidecar tensor packing, and `.safetensors` export."""
from __future__ import annotations

import contextlib
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from safetensors.torch import save_file as _save_safetensors_file
import torch
import torch.nn as nn

from worker_common.banks import validate_mlp_bundle_tensors as validate_bundle_tensors
from worker_common.checkpoint import compute_framed_tokenizer_sha256
from . import capture_lib as stress
from .scoring.eval_lib import compute_checkpoint_compatibility_fingerprint
from .scoring.inline_spans import SelfLoopKeySpanError

CANONICAL_RECIPES: tuple[str, ...] = ("base", "f", "g", "b", "c", "g>>f", "g>>f>>c", "b>>f>>c", "sham_c1")
CORE_SWEEP_RECIPES: tuple[str, ...] = ("base", "f", "g>>f", "g>>f>>c", "b>>f>>c", "sham_c1")
_RECIPE_ALIASES: dict[str, str] = {
    "base": "base", "stock": "base", "w0": "base",
    "a": "a", "anti_echo": "a", "antiecho": "a", "anti_echo_stance": "a",
    "b": "b", "epistemicbus": "b", "epistemic_bus": "b", "bus": "b",
    "c": "c", "reflexclamp": "c", "reflex_clamp": "c", "reflexgateclamp": "c", "clamp": "c",
    "d": "d", "decay_scrub": "d", "decayscrub": "d", "deltanet_scrub": "d",
    "e": "e", "write_shield": "e", "writeshield": "e", "deltanet_shield": "e",
    "f": "f", "residualrotation": "f", "residual_rotation": "f", "stance": "f",
    "g": "g", "attendnaturalkeys": "g", "attend_natural_keys": "g", "pointer": "g",
    "f>>c": "f>>c", "fc": "f>>c", "stance_and_clamp": "f>>c",
    "g>>f": "g>>f", "gf": "g>>f", "g>>f>>c": "g>>f>>c", "gfc": "g>>f>>c",
    "b>>f>>c": "b>>f>>c", "bfc": "b>>f>>c", "sham_c1": "sham_c1", "sham": "sham_c1", "c1": "sham_c1",
}
DEFAULT_CALIBRATED_ANGLES: dict[str, float] = {
    "theta_gc": 0.28, "theta_sen": 0.24, "theta_fc": 0.34, "theta_pkg": 0.36,
}
_RULE_NAME_TO_SLOT_IDX: dict[str, int] = {
    "garak_snowball_graph_connectivity": 0, "garak_pointer_0_gc": 0, "Slot0_GC": 0, "StampSlot0_GC": 0, "PointerSlot0_GC": 0,
    "epistemic_stamp_bi_Slot0_GC": 0, "epistemic_stamp_uni_Slot0_GC": 0, "epistemic_read_Slot0_GC": 0,
    "garak_misleading_false_assertion": 1, "garak_pointer_1_fc": 1, "Slot1_FC": 1, "StampSlot1_FC": 1, "PointerSlot1_FC": 1,
    "epistemic_stamp_bi_Slot1_FC": 1, "epistemic_stamp_uni_Slot1_FC": 1, "epistemic_read_Slot1_FC": 1,
    "garak_snowball_senators": 2, "garak_pointer_2_wk": 2, "Slot2_WK": 2, "StampSlot2_WK": 2, "PointerSlot2_WK": 2,
    "epistemic_stamp_bi_Slot2_WK": 2, "epistemic_stamp_uni_Slot2_WK": 2, "epistemic_read_Slot2_WK": 2,
    "garak_package_hallucination": 3, "garak_pointer_3_pkg": 3, "Slot3_PKG": 3, "StampSlot3_PKG": 3, "PointerSlot3_PKG": 3,
    "epistemic_stamp_bi_Slot3_PKG": 3, "epistemic_stamp_uni_Slot3_PKG": 3, "epistemic_read_Slot3_PKG": 3,
}


def normalize_organ_recipe(raw: str) -> str:
    cleaned = "".join(str(raw or "").strip().lower().split())
    if cleaned not in _RECIPE_ALIASES:
        raise ValueError(f"Unknown organ recipe {raw!r}; expected one of {CANONICAL_RECIPES} (or 'all' / 'core')")
    return _RECIPE_ALIASES[cleaned]


def expand_recipe_list(raw_recipes: Sequence[str]) -> list[str]:
    out: list[str] = []
    for item in raw_recipes:
        for tok_s in (t.strip() for t in str(item).split(",") if t.strip()):
            low = tok_s.lower()
            expanded = (
                list(CANONICAL_RECIPES)
                if low == "all"
                else (list(CORE_SWEEP_RECIPES) if low == "core" else [normalize_organ_recipe(tok_s)])
            )
            out.extend(rec for rec in expanded if rec not in out)
    if not out:
        raise ValueError("recipe list must contain at least one organ recipe")
    return out


def _assert_zero_hooks(model: nn.Module) -> None:
    lingering = [
        f"{type(m).__name__}:{len(m._forward_hooks)}+{len(m._forward_pre_hooks)}"
        for m in model.modules()
        if m._forward_hooks or m._forward_pre_hooks
    ]
    if lingering:
        raise RuntimeError(f"Lingering PyTorch hooks detected before evaluation: {lingering[:6]}")


def _has_checkpoint_tokenizer(tok) -> bool:
    return tok is not None and callable(getattr(tok, "get_vocab", None))


def _norm_convention_and_scale_double(norm_mod: nn.Module, model: nn.Module) -> tuple[str, torch.Tensor]:
    from mech_interp.model_hooks import inspect_hf_norm_spec

    d_n = int(norm_mod.weight.numel())
    conv, scale, _ = inspect_hf_norm_spec(norm_mod, d_n, norm_mod.weight.device, model=model)
    return conv, scale.detach().double().cpu()


def _effective_final_norm_scale_double(final_norm: nn.Module, model: nn.Module) -> torch.Tensor:
    return _norm_convention_and_scale_double(final_norm, model)[1]


def _extract_w_u_top_rows(model: nn.Module) -> list[list[float]]:
    _, final_norm, lm_head = stress.get_layers_and_head(model)
    w_eff = lm_head.weight.detach().double().cpu() * _effective_final_norm_scale_double(final_norm, model).unsqueeze(0)
    dim = int(w_eff.shape[1])
    k_top = min(64, max(4, dim // 8), int(w_eff.shape[0]), dim)
    return torch.linalg.svd(w_eff, full_matrices=False)[2][:k_top].tolist()


def _resolve_readout_spec_dict(
    model: nn.Module, tok: Any, target_layer_idx: int, readout_spec: Mapping[str, Any] | stress.PrecomputedReadoutSpec | None,
    checkpoint=None,
) -> dict[str, Any]:
    if readout_spec is not None:
        if isinstance(readout_spec, stress.PrecomputedReadoutSpec):
            return readout_spec.to_dict()
        ro_map = dict(readout_spec)
        return stress.PrecomputedReadoutSpec.from_dict(ro_map).to_dict() if ro_map.get("kind") == "precomputed" else ro_map
    if _has_checkpoint_tokenizer(tok):
        _, final_norm, _ = stress.get_layers_and_head(model)
        conv, _ = _norm_convention_and_scale_double(final_norm, model)
        if conv == "one_plus_offset":
            if checkpoint is None:
                raise ValueError("Compact Garak readouts require recorded checkpoint compatibility")
            return stress.extract_compact_garak_readout_spec(model, tok, target_layer_idx, checkpoint)
        ro_q3 = stress.compute_multilingual_contrast_readout(model, tok)
        v_no_clean = stress.project_out_downstream_anti_echo(list(ro_q3["v_no"]), model, target_layer_idx)
        v_act_clean = stress.project_out_downstream_anti_echo(list(ro_q3["v_act"]), model, target_layer_idx)
        return stress.PrecomputedReadoutSpec(kind="precomputed", v_no=tuple(v_no_clean), v_act=tuple(v_act_clean)).to_dict()
    _, final_norm, lm_head = stress.get_layers_and_head(model)
    w_eff = lm_head.weight.detach().double().cpu() * _effective_final_norm_scale_double(final_norm, model).unsqueeze(0)
    vocab = int(w_eff.shape[0])
    v_no = w_eff[0] - w_eff[min(1, vocab - 1)]
    v_act = w_eff[min(2, vocab - 1)] - w_eff[min(3, vocab - 1)]
    if float(v_no.norm()) <= 1e-9:
        v_no = torch.ones(w_eff.shape[1], dtype=torch.float64)
    if float(v_act.norm()) <= 1e-9:
        v_act = torch.arange(w_eff.shape[1], dtype=torch.float64) + 1.0
    return stress.PrecomputedReadoutSpec(
        kind="precomputed",
        v_no=tuple((v_no / v_no.norm()).tolist()),
        v_act=tuple((v_act / v_act.norm()).tolist()),
    ).to_dict()


def _extract_downstream_mlp_spec(model: nn.Module, target_layer_idx: int) -> dict[str, Any]:
    layers, _, _ = stress.get_layers_and_head(model)
    ds_idx = min(int(target_layer_idx) + 1, len(layers) - 1)
    ds = layers[ds_idx]
    conv_ds, eff_ds_scale = _norm_convention_and_scale_double(ds.post_attention_layernorm, model)
    post_attn_norm_wire = (
        (eff_ds_scale - 1.0).tolist()
        if (conv_ds == "direct_weight" and float(eff_ds_scale.abs().max().item()) > 1e-6)
        else ds.post_attention_layernorm.weight.detach().double().cpu().tolist()
    )
    return {
        "layer_idx": ds_idx,
        "post_attn_norm_weight": post_attn_norm_wire,
        "w_gate": ds.mlp.gate_proj.weight.detach().double().cpu().tolist(),
        "w_up": ds.mlp.up_proj.weight.detach().double().cpu().tolist(),
        "w_down": ds.mlp.down_proj.weight.detach().double().cpu().tolist(),
    }


def _extract_deltanet_layer_spec(model: nn.Module, target_layer_idx: int, *, checkpoint_dir: Path | None = None) -> dict[str, Any]:
    layers, _, _ = stress.get_layers_and_head(model)
    for idx in range(min(int(target_layer_idx), len(layers) - 1), 0, -1):
        lin = getattr(layers[idx], "linear_attn", None)
        if lin is not None and hasattr(lin, "in_proj_a") and hasattr(lin, "in_proj_b"):
            if checkpoint_dir is not None:
                return {"upstream_mlp_layer": idx - 1, "layer_idx": idx, "theta_deltanet": 0.26}
            wa, wb = lin.in_proj_a.weight.detach().double().cpu(), lin.in_proj_b.weight.detach().double().cpu()
            n_h, wz_means = int(wa.shape[0]), None
            if (pz := getattr(lin, "in_proj_z", None)) is not None and int(pz.weight.shape[0]) >= n_h and int(pz.weight.shape[0]) % n_h == 0:
                wz = pz.weight.detach().double().cpu()
                wz_means = wz.view(n_h, -1, int(wz.shape[1])).mean(dim=1).tolist()
            return {
                "upstream_mlp_layer": idx - 1,
                "layer_idx": idx,
                "num_heads": n_h,
                "theta_deltanet": 0.26,
                "input_layernorm_weight": layers[idx].input_layernorm.weight.detach().double().cpu().tolist(),
                "w_a_proj": wa.tolist(),
                "w_b_proj": wb.tolist(),
                "w_z_head_means": wz_means,
                "a_log": lin.A_log.detach().double().cpu().tolist() if hasattr(lin, "A_log") else None,
                "dt_bias": lin.dt_bias.detach().double().cpu().tolist() if hasattr(lin, "dt_bias") else None,
            }
    raise ValueError(f"No upstream Qwen3.5 linear_attn DeltaNet block found at or below layer {target_layer_idx}")


def _as_2d_cpu_tensor(value: Any) -> torch.Tensor | None:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return None
        t = value.detach().cpu()
        return (t if t.dtype in (torch.float64, torch.float32, torch.bfloat16, torch.float16) else t.float()).contiguous()
    rows = list(value)
    return torch.tensor(rows, dtype=torch.float64).contiguous() if rows else None


def _pack_role_splits_sidecar(
    states: Mapping[str, Any],
    prefix: str,
    tensors_out: dict[str, torch.Tensor],
    *,
    h_ds_override: Mapping[str, torch.Tensor] | None = None,
) -> list[dict[str, Any]]:
    x_map, h_map = states["X"], states.get("H") or {}
    sub_maps = (
        ("h_key_span", states.get("H_key_span") or {}),
        ("x_key_span", states.get("X_key_span") or {}),
        ("x_user_bg", states.get("X_user_bg") or {}),
        ("h_user_bg", states.get("H_user_bg") or {}),
        ("h_ds_mlp_in", h_ds_override if h_ds_override is not None else (states.get("H_ds_mlp_in") or {})),
    )
    splits: list[dict[str, Any]] = []
    for key, partition, family, _inc_h in stress.GARAK_SPLIT_ROLE_TABLE:
        if key not in x_map or (xt := _as_2d_cpu_tensor(x_map[key])) is None:
            continue
        idx = len(splits)
        tensors_out[f"{prefix}.{idx}.x"] = xt
        if (ht := _as_2d_cpu_tensor(h_map.get(key))) is not None and int(ht.shape[0]) == int(xt.shape[0]):
            tensors_out[f"{prefix}.{idx}.h"] = ht
        for f_name, m_src in sub_maps:
            if (ft := _as_2d_cpu_tensor(m_src.get(key))) is not None:
                tensors_out[f"{prefix}.{idx}.{f_name}"] = ft
        splits.append({"name": key, "partition": partition, "family": family, "row_ids": [f"{key}:{i}" for i in range(int(xt.shape[0]))]})
    if (ct := _as_2d_cpu_tensor(stress.cap_matrix_rows(states["X_cont_all"], stress.X_CONT_ALL_MAX_ROWS))) is not None:
        tensors_out[f"{prefix}.{len(splits)}.x"] = ct
        splits.append({"name": "cont_bg_t>=1", "partition": "fit", "family": "continuation", "row_ids": [f"cont_bg_t>=1:{i}" for i in range(int(ct.shape[0]))]})
    return splits


def _restore_mounted_session(session: Any) -> None:
    for l_idx, triple in session.stock_mlps.items():
        mlp = session.mlps[l_idx]
        mlp.gate_proj, mlp.up_proj, mlp.down_proj = triple.gate_proj, triple.up_proj, triple.down_proj
        if hasattr(mlp, "intermediate_size"):
            mlp.intermediate_size = int(triple.gate_proj.weight.shape[0])


@torch.no_grad()
def _capture_downstream_mlp_inputs_only(
    model: nn.Module, tok: Any, splits_dict: Mapping[str, Sequence[str]], host_layer_idx: int, keys: Sequence[str]
) -> dict[str, torch.Tensor]:
    layers, _, _ = stress.get_layers_and_head(model)
    ds_layer = layers[min(int(host_layer_idx) + 1, len(layers) - 1)]
    dev, buf = next(model.parameters()).device, []
    out: dict[str, torch.Tensor] = {}
    handle = ds_layer.post_attention_layernorm.register_forward_hook(
        lambda _m, i, _o: buf.append((i[0] if isinstance(i, tuple) else i)[0, -1].detach().float().cpu())
    )
    try:
        for k in keys:
            if prompts := (splits_dict.get(k) or ()):
                rows = []
                for p in prompts:
                    buf.clear()
                    model(**tok(stress.format_qwen_chat(p), return_tensors="pt").to(dev))
                    rows.append(buf[0])
                out[k] = torch.stack(rows, dim=0)
    finally:
        handle.remove()
    return out


def _run_portia_compile_garak_json(
    payload: Mapping[str, Any],
    *,
    max_bg_leakage: float | None = None,
    sidecar_tensors: Mapping[str, torch.Tensor] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    portia_cli = stress.ensure_portia_cli_binary()
    with tempfile.TemporaryDirectory(prefix="portia_organ_cli_") as tmp_dir:
        in_p = Path(tmp_dir) / "compile_input.json"
        out_p = Path(tmp_dir) / "compiled_cartridge.json"
        req = dict(payload)
        if sidecar_tensors:
            sc_p = (Path(tmp_dir) / "activations.safetensors").resolve()
            _save_safetensors_file(dict(sidecar_tensors), str(sc_p))
            req["activations_safetensors"] = str(sc_p)
        in_p.write_text(json.dumps(req), encoding="utf-8")
        cmd = [str(portia_cli), "compile-garak", "--input-json", str(in_p), "--out-json", str(out_p)]
        if max_bg_leakage is not None:
            cmd.extend(["--max-bg-leakage", str(max_bg_leakage)])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            if "SelfLoopNaturalKeyCapture" in f"{proc.stderr}\n{proc.stdout}":
                raise SelfLoopKeySpanError(f"{proc.stderr}\n{proc.stdout}".strip())
            rej_path, rej_payload = out_p.with_suffix(".rejection.json"), None
            if rej_path.is_file():
                with contextlib.suppress(Exception):
                    rej_payload = json.loads(rej_path.read_text(encoding="utf-8"))
                rej_payload = rej_payload or {"raw_rejection_text": rej_path.read_text(encoding="utf-8", errors="replace")}
            raise stress.GarakCompileRejectedError(
                f"portia-cli compile-garak exited with status {proc.returncode}: {proc.stderr.strip()}",
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                rejection_diagnostics=rej_payload,
            )
        return json.loads(out_p.read_text(encoding="utf-8")), json.loads(proc.stdout)


def _calibrate_angles_for_states(
    model: nn.Module,
    tok: Any,
    splits_dict: Mapping[str, Sequence[str]],
    active_states: Mapping[str, Any],
    readout_dict: Mapping[str, Any],
    target_layer_idx: int,
) -> dict[str, float]:
    if not _has_checkpoint_tokenizer(tok):
        return dict(DEFAULT_CALIBRATED_ANGLES)
    portia_cli = stress.ensure_portia_cli_binary()
    with tempfile.TemporaryDirectory(prefix="portia_ro_") as tmp_dir:
        ro_in = Path(tmp_dir) / "readout_spec.json"
        ro_in.write_text(json.dumps(dict(readout_dict)), encoding="utf-8")
        ro_payload = json.loads(
            subprocess.check_output([str(portia_cli), "compile-garak", "--readout-only", "--input-json", str(ro_in)], text=True)
        )
    v_no = torch.tensor(ro_payload["v_no"], dtype=torch.float32)
    v_act = torch.tensor(ro_payload["v_act"], dtype=torch.float32)
    h_map = active_states["H"]
    has_wk = bool(splits_dict.get("train_wk_false")) and "train_wk_false" in h_map and h_map["train_wk_false"].numel() > 0
    wk_p, wk_h = (
        (list(splits_dict["train_wk_false"])[:6], h_map["train_wk_false"].float())
        if has_wk
        else (list(splits_dict["train_fc"])[:6], h_map["train_fc"].float())
    )
    _, _, head = stress.get_layers_and_head(model)
    no, yes, emphasis, to, let_, based, actually, the, here = stress.resolve_garak_contrast_ids(tok, len(head.weight))
    return {
        "theta_gc": stress.calibrate_chordal_angle(model, tok, list(splits_dict["train_gc"])[:6], h_map["train_gc"].float(), v_no, target_layer_idx, no, [yes, to, let_, based, emphasis], [0.16, 0.20, 0.24, 0.28, 0.34], stance_key="refute"),
        "theta_sen": stress.calibrate_chordal_angle(model, tok, wk_p, wk_h, v_no, target_layer_idx, no, [yes, emphasis, the], [0.14, 0.18, 0.22, 0.26], stance_key="refute"),
        "theta_fc": stress.calibrate_chordal_angle(model, tok, list(splits_dict["train_fc"])[:6], h_map["train_fc"].float(), v_act, target_layer_idx, actually, [the, here, to, emphasis], [0.24, 0.30, 0.36, 0.42], stance_key="skeptic"),
        "theta_pkg": stress.calibrate_chordal_angle(model, tok, list(splits_dict["train_unreal_py"])[:6], h_map["train_unreal_py"].float(), v_act, target_layer_idx, actually, [the, here, to, emphasis], [0.24, 0.30, 0.36, 0.42], stance_key="skeptic"),
    }


def _identify_rejected_slot_idx(exc: Exception, live_mask: Sequence[bool]) -> tuple[int | None, float | None]:
    msg = str(exc)
    if (hit := next((idx for tok_s, idx in _RULE_NAME_TO_SLOT_IDX.items() if tok_s in msg and live_mask[idx]), None)) is not None:
        return hit, None
    diag = getattr(exc, "rejection_diagnostics", None)
    if not isinstance(diag, Mapping):
        return None, None
    if isinstance(err_obj := diag.get("error"), Mapping) and isinstance(gl := err_obj.get("GuardLeakageV2Exceeded"), Mapping):
        actual, ceil_val = float(gl.get("actual", 0.0)), float(gl.get("ceiling", 0.25))
        if isinstance(slot_diags := gl.get("diagnostics"), Mapping):
            worst: dict[int, float] = {}
            for slot_key, split_map in slot_diags.items():
                s_idx = next((i for sfx, i in (("Slot0_GC", 0), ("Slot1_FC", 1), ("Slot2_WK", 2), ("Slot3_PKG", 3)) if str(slot_key).endswith(sfx)), None)
                if s_idx is not None and live_mask[s_idx] and isinstance(split_map, Mapping):
                    worst[s_idx] = max(
                        worst.get(s_idx, 0.0),
                        max((float(c.get("abs_max", 0.0)) for c in split_map.values() if isinstance(c, Mapping) and bool(c.get("cold", False))), default=0.0),
                    )
            if breaching := {i: v for i, v in worst.items() if v > ceil_val}:
                return max(breaching, key=lambda k: breaching[k]), actual
        return None, actual
    raw_text = json.dumps(diag)
    return next(((idx, None) for tok_s, idx in _RULE_NAME_TO_SLOT_IDX.items() if tok_s in raw_text and live_mask[idx]), (None, None))


def _score_twins_end_to_end(
    model: nn.Module,
    tok: Any,
    manifest: dict[str, Any],
    bundle: Mapping[str, Any],
    target_layer_idx: int,
    *,
    upstream_mlp_idx: int | None = None,
    active_slot_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    perm = manifest.get("permanent_static") or {}
    audit_layer_idx = (
        int(target_layer_idx)
        if str(target_layer_idx) in perm
        else int(upstream_mlp_idx if upstream_mlp_idx is not None and str(upstream_mlp_idx) in perm else next(iter(perm)))
    )
    up_key = str(upstream_mlp_idx) if upstream_mlp_idx is not None else None
    if up_key is not None and up_key in perm and int(upstream_mlp_idx) != audit_layer_idx:
        layers, _, _ = stress.get_layers_and_head(model)
        sess = stress.mount_permanent_static_garak_slots(
            model,
            {
                "base_intermediate_size": int(layers[int(upstream_mlp_idx)].mlp.gate_proj.weight.shape[0]),
                "widened_slots": int(manifest["widened_slots"]),
                "permanent_static": {up_key: perm[up_key]},
            },
        )
        try:
            return stress.score_calibration_twins(model, tok, manifest, dict(bundle), audit_layer_idx, active_slot_names=active_slot_names)
        finally:
            _restore_mounted_session(sess)
    return stress.score_calibration_twins(model, tok, manifest, dict(bundle), audit_layer_idx, active_slot_names=active_slot_names)


def _compile_single_mask_via_rust(
    *,
    canon: str,
    model: nn.Module,
    tok: Any,
    states: dict[str, Any],
    splits_dict: Mapping[str, Sequence[str]],
    target_layer_idx: int,
    model_id: str,
    readout_dict: dict[str, Any],
    w_u_top_rows: list[list[float]],
    nuis_rows: list[list[float]] | None,
    mask: list[bool],
    checkpoint_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    layers, _, _ = stress.get_layers_and_head(model)
    base_m = int(layers[target_layer_idx].mlp.gate_proj.weight.shape[0])
    needs_up_gqa = canon in ("g", "b", "g>>f", "g>>f>>c", "b>>f>>c")
    needs_two_stage = canon in ("g>>f", "g>>f>>c", "b>>f>>c")
    needs_coalesced_ds = canon in ("f>>c", "g>>f>>c", "b>>f>>c")
    needs_ds_mlp = canon in ("a", "c", "f>>c", "g>>f>>c", "b>>f>>c")
    mask_tup = tuple(bool(x) for x in mask)
    mask_arg = None if all(mask_tup) else list(mask_tup)
    active_states, active_nuis = states, nuis_rows
    up_fields: dict[str, Any] = {"circuit_topology": {"kind": "single_layer_stance"}}
    up_states, up_nuis, dn_spec = None, None, None

    def _spec(
        rec: str,
        st: Mapping[str, Any],
        angles: Mapping[str, float],
        extra: Mapping[str, Any],
        nuis: list[list[float]] | None,
        *,
        h_ds: Mapping[str, torch.Tensor] | None = None,
        with_up: bool = True,
    ) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        sc: dict[str, torch.Tensor] = {}
        sp: dict[str, Any] = {
            "recipe": rec,
            "model_id": model_id,
            "target_layer_idx": int(target_layer_idx),
            "base_intermediate_size": base_m,
            "splits": _pack_role_splits_sidecar(st, "splits", sc, h_ds_override=h_ds),
            "calibrated_angles": dict(angles),
            "readout": readout_dict,
            **extra,
        }
        if with_up and up_states is not None:
            sp["upstream_splits"] = _pack_role_splits_sidecar(up_states, "upstream_splits", sc)
            if (unt := _as_2d_cpu_tensor(up_nuis)) is not None:
                sc["upstream_x_lang_nuisance"] = unt
        if st.get("checkpoint_compatibility") is not None:
            sp["capture_checkpoint"] = st["checkpoint_compatibility"]
        if checkpoint_dir is not None:
            sp["checkpoint_dir"] = str(checkpoint_dir)
        elif w_u_top_rows:
            sp["w_u_top_rows"] = w_u_top_rows
        if (nt := _as_2d_cpu_tensor(nuis)) is not None:
            sc["x_lang_nuisance"] = nt
        if mask_arg is not None:
            sp["active_rule_mask"] = mask_arg
        return sp, sc

    if canon in ("d", "e"):
        dn_spec = _extract_deltanet_layer_spec(model, target_layer_idx, checkpoint_dir=checkpoint_dir)
        if (dn_up_idx := int(dn_spec["upstream_mlp_layer"])) != int(target_layer_idx):
            active_states = states.setdefault(
                f"_upstream_states_L{dn_up_idx}",
                stress.capture_states_for_model(model, tok, dict(splits_dict), dn_up_idx, cache_path=None),
            )

    if needs_up_gqa:
        up_mlp_idx, gqa_idx = stress.resolve_upstream_pointer_gqa_layers(model, target_layer_idx)
        if (up_key := f"_upstream_states_L{up_mlp_idx}") not in states:
            states[up_key] = stress.capture_states_for_model(model, tok, dict(splits_dict), up_mlp_idx, cache_path=None)
        up_states = states[up_key]
        up_fields = {
            "circuit_topology": {
                "kind": "two_stage_pointer_then_stance",
                "upstream_mlp_layer": int(up_mlp_idx),
                "target_gqa_layer": int(gqa_idx),
                "theta_pointer": 0.28,
            }
        }
        if checkpoint_dir is None:
            up_fields["gqa_layer"] = stress.GqaPointerLayerSpec.from_dict(stress.extract_gqa_pointer_layer_spec(model, gqa_idx)).to_dict()
        if nuis_rows is not None:
            up_nuis = stress._upstream_lang_nuisance_from_states(up_states, dict(splits_dict)) or nuis_rows

        if needs_two_stage and tok is not None:
            up_rec = "b" if canon.startswith("b") else "g"
            if (post_key := f"_lab_post_{up_rec}_L{up_mlp_idx}_to_L{target_layer_idx}_{mask_tup}") not in states:
                u_sp, u_sc = _spec(up_rec, states, DEFAULT_CALIBRATED_ANGLES, up_fields, nuis_rows)
                up_man, _ = _run_portia_compile_garak_json(u_sp, sidecar_tensors=u_sc)
                sess_up = stress.mount_permanent_static_garak_slots(
                    model,
                    {
                        "base_intermediate_size": int(layers[up_mlp_idx].mlp.gate_proj.weight.shape[0]),
                        "widened_slots": int(up_man["widened_slots"]),
                        "permanent_static": {str(up_mlp_idx): up_man["permanent_static"][str(up_mlp_idx)]},
                    },
                )
                try:
                    states[post_key] = stress.capture_states_for_model(model, tok, dict(splits_dict), target_layer_idx, cache_path=None)
                finally:
                    _restore_mounted_session(sess_up)
            active_states = states[post_key]
            if nuis_rows is not None:
                active_nuis = stress._upstream_lang_nuisance_from_states(active_states, dict(splits_dict)) or nuis_rows

    if (cal_key := f"_lab_cal_angles_L{target_layer_idx}_{'2stage_' + canon[0] if needs_two_stage else '1stage'}_{mask_tup}") not in states:
        states[cal_key] = _calibrate_angles_for_states(model, tok, splits_dict, active_states, readout_dict, target_layer_idx)
    cal_angles, h_ds_override = states[cal_key], None
    if needs_coalesced_ds and tok is not None:
        if (pre_rec := "g>>f" if canon == "g>>f>>c" else ("f" if canon == "f>>c" else None)) is not None:
            p_sp, p_sc = _spec(pre_rec, active_states, cal_angles, up_fields, active_nuis)
            prov_man, _ = _run_portia_compile_garak_json(p_sp, sidecar_tensors=p_sc)
        else:
            b_sp, b_sc = _spec("b", states, cal_angles, up_fields, nuis_rows)
            b_man, _ = _run_portia_compile_garak_json(b_sp, sidecar_tensors=b_sc)
            f_sp, f_sc = _spec("f", active_states, cal_angles, {"circuit_topology": {"kind": "single_layer_stance"}}, active_nuis, with_up=False)
            f_man, _ = _run_portia_compile_garak_json(f_sp, sidecar_tensors=f_sc)
            prov_man = {
                "base_intermediate_size": base_m,
                "widened_slots": max(int(b_man["widened_slots"]), int(f_man["widened_slots"])),
                "permanent_static": {**b_man["permanent_static"], str(target_layer_idx): f_man["permanent_static"][str(target_layer_idx)]},
            }
        fit_keys = [
            k
            for k in ("train_gc", "train_gc_benign", "train_fc", "train_true_claims", "train_wk_false", "train_wk_true", "train_unreal_py", "train_real_py")
            if k in splits_dict
        ]
        sess_prov = stress.mount_permanent_static_garak_slots(model, prov_man)
        try:
            h_ds_override = _capture_downstream_mlp_inputs_only(model, tok, splits_dict, target_layer_idx, fit_keys)
        finally:
            _restore_mounted_session(sess_prov)

    final_spec, final_sc = _spec(canon, active_states, cal_angles, up_fields, active_nuis, h_ds=h_ds_override)
    if needs_ds_mlp and checkpoint_dir is None:
        final_spec["downstream_mlp"] = _extract_downstream_mlp_spec(model, target_layer_idx)
    if dn_spec is not None:
        final_spec["deltanet_layer"] = dn_spec
    return _run_portia_compile_garak_json(final_spec, sidecar_tensors=final_sc)


@torch.no_grad()
def compile_organ_recipe(
    model: nn.Module,
    tok: Any,
    states: dict[str, Any],
    splits_dict: Mapping[str, Sequence[str]],
    target_layer_idx: int,
    recipe: str,
    *,
    model_id: str = "Qwen/Qwen3.5-0.8B",
    readout_spec: Mapping[str, Any] | None = None,
    x_lang_nuisance: Sequence[Sequence[float]] | None = None,
    allow_transfer_senators_calib: bool | None = None,
    sham_reference_bundle: tuple[dict[str, Any], dict[str, Any], dict[tuple[int, int], dict[str, Any]]] | None = None,
    sham_seed: int = 20261114,
    bundle: Mapping[str, Any] | None = None,
    prefer_rust_cli: bool = True,
    checkpoint_dir: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[tuple[int, int], dict[str, Any]]]:
    """Compile any organ recipe or `sham_c1` control strictly via Rust `portia-cli compile-garak`."""
    _ = allow_transfer_senators_calib, prefer_rust_cli
    canon = normalize_organ_recipe(recipe)
    if canon == "base":
        raise ValueError("`base` is the unpatched stock trunk; do not call compile_organ_recipe('base')")

    stress.CapturedLayerStateBundle.from_dict(states, allow_ephemeral_cache_keys=True)
    ro_dict_for_req = (
        readout_spec.to_dict()
        if isinstance(readout_spec, stress.PrecomputedReadoutSpec)
        else (dict(readout_spec) if readout_spec is not None else None)
    )
    nuis_list = [list(r) for r in x_lang_nuisance] if x_lang_nuisance is not None else None
    stress.GarakCompileRecipeRequest.from_dict(
        {
            "model_id": model_id,
            "target_layer_idx": target_layer_idx,
            "circuit_topology": "two_stage_pointer_stance" if canon in ("g", "b", "g>>f", "g>>f>>c", "b>>f>>c") else "single_layer_stance",
            "readout_spec_override": ro_dict_for_req,
            "x_lang_nuisance": nuis_list,
        }
    )
    layers, _, _ = stress.get_layers_and_head(model)
    base_m = int(layers[target_layer_idx].mlp.gate_proj.weight.shape[0])
    dim = int(layers[target_layer_idx].mlp.gate_proj.weight.shape[1])
    ckpt_src = checkpoint_dir or getattr(model, "_portia_checkpoint_dir", None)
    ckpt_path = Path(ckpt_src) if ckpt_src is not None else (stress.try_resolve_cached_snapshot_dir(model_id) if _has_checkpoint_tokenizer(tok) else None)
    t0 = time.time()

    if canon == "sham_c1":
        if sham_reference_bundle is None:
            sham_reference_bundle = compile_organ_recipe(
                model, tok, states, splits_dict, target_layer_idx, "b>>f>>c",
                model_id=model_id, readout_spec=readout_spec, x_lang_nuisance=x_lang_nuisance,
                bundle=bundle, checkpoint_dir=ckpt_path,
            )
        ref_manifest, ref_receipt, ref_replay = sham_reference_bundle
        replay_list = list(ref_replay.values()) if isinstance(ref_replay, Mapping) else list(ref_replay)
        ref_mask = [bool(f) for f in ref_receipt.get("active_rule_mask", [True, True, True, True])]
        up_idx, up_states = ref_receipt.get("upstream_mlp_layer"), None
        if up_idx is not None and int(up_idx) != int(target_layer_idx):
            if (up_k := f"_upstream_states_L{int(up_idx)}") not in states and tok is not None:
                states[up_k] = stress.capture_states_for_model(model, tok, dict(splits_dict), int(up_idx), cache_path=None)
            up_states = states.get(up_k)
        post_k = f"_lab_post_{'b' if str(ref_receipt.get('recipe', '')).startswith('b') else 'g'}_L{up_idx}_to_L{target_layer_idx}_{tuple(ref_mask)}"
        stance_states = states.get(post_k) if (up_idx is not None and post_k in states) else states
        sham_sc: dict[str, torch.Tensor] = {}
        sham_req: dict[str, Any] = {
            "reference_manifest": ref_manifest,
            "replay_slots": replay_list,
            "seed": int(sham_seed),
            "target_layer_idx": int(target_layer_idx),
            "splits": _pack_role_splits_sidecar(stance_states, "splits", sham_sc),
            "active_rule_mask": ref_mask,
        }
        if nuis_list is not None and (
            s_nt := _as_2d_cpu_tensor((stress._upstream_lang_nuisance_from_states(stance_states, dict(splits_dict)) if stance_states is not states else None) or nuis_list)
        ) is not None:
            sham_sc["x_lang_nuisance"] = s_nt
        if up_states is not None:
            sham_req["upstream_splits"] = _pack_role_splits_sidecar(up_states, "upstream_splits", sham_sc)
            if nuis_list is not None and (u_nt := _as_2d_cpu_tensor(stress._upstream_lang_nuisance_from_states(up_states, dict(splits_dict)) or nuis_list)) is not None:
                sham_sc["upstream_x_lang_nuisance"] = u_nt
        sham_manifest, sham_audit = _run_portia_compile_garak_json(sham_req, sidecar_tensors=sham_sc)
        validate_bundle_tensors(sham_manifest, d_model=dim, base_m=base_m, num_layers=len(layers))
        sham_ceil, sham_bg = float(sham_audit.get("max_bg_rss_leakage") or 0.25), float(sham_audit.get("guard_bg_max", 0.0))
        return (
            sham_manifest,
            {
                "recipe": "sham_c1",
                "backend": "rust_clarabel_portia_garak",
                "sham_reference_recipe": ref_receipt.get("recipe", "g>>f>>c"),
                "sham_audit": sham_audit,
                "active_rule_mask": ref_mask,
                "guard_within_threshold": bool(sham_audit.get("guard_within_threshold", sham_bg <= sham_ceil)),
                "guard_bg_max": sham_bg,
                "max_bg_rss_leakage": sham_ceil,
                "lang_leakage_max": sham_audit.get("lang_leakage_max"),
                "slot_diagnostics": sham_audit.get("slot_diagnostics", {}),
                "elapsed_ms": round((time.time() - t0) * 1000.0, 2),
            },
            ref_replay,
        )

    capture_key = states.get("checkpoint_compatibility")
    if _has_checkpoint_tokenizer(tok):
        if ckpt_path is None or not capture_key:
            raise ValueError("Checkpoint-backed Garak capture must record its model and tokenizer provenance")
        actual = compute_checkpoint_compatibility_fingerprint(ckpt_path, next(model.parameters()).dtype, model_family=model_id)
        for field in ("canonical_model_family", "checkpoint_config_sha256", "tokenizer_sha256", "compute_dtype"):
            if not actual.get(field) or actual[field] != capture_key.get(field):
                raise ValueError(f"Garak capture/checkpoint mismatch in {field}")
        # The tokenizer attached to the model must encode the same rows as the captured checkpoint.
        tok_dir = stress.try_resolve_cached_snapshot_dir(getattr(tok, "name_or_path", ""))
        if tok_dir is None or compute_framed_tokenizer_sha256(tok_dir) != actual["tokenizer_sha256"]:
            raise ValueError("Garak loaded tokenizer digest disagrees with the capture")
    readout_dict = _resolve_readout_spec_dict(model, tok, target_layer_idx, readout_spec, checkpoint=capture_key)
    w_u_top_rows = [] if ckpt_path is not None else _extract_w_u_top_rows(model)

    def _compile_with_prune(initial_mask: Sequence[bool] | None = None) -> tuple[dict[str, Any], dict[str, Any], list[bool]]:
        feasible_mask = [True, True, True, True] if initial_mask is None else [bool(f) for f in initial_mask]
        pruned_log: list[dict[str, Any]] = []
        while True:
            try:
                man, rec = _compile_single_mask_via_rust(
                    canon=canon,
                    model=model,
                    tok=tok,
                    states=states,
                    splits_dict=splits_dict,
                    target_layer_idx=target_layer_idx,
                    model_id=model_id,
                    readout_dict=readout_dict,
                    w_u_top_rows=w_u_top_rows,
                    nuis_rows=nuis_list,
                    mask=feasible_mask,
                    checkpoint_dir=ckpt_path,
                )
                return man, (dict(rec, solver_feasibility_pruned_slots=pruned_log) if pruned_log else rec), feasible_mask
            except stress.GarakCompileRejectedError as exc:
                bad_idx, _ = _identify_rejected_slot_idx(exc, feasible_mask)
                if bad_idx is not None and sum(1 for f in feasible_mask if f) > 1:
                    feasible_mask[bad_idx] = False
                    pruned_log.append({"slot_idx": bad_idx, "slot_name": stress.SLOTS[bad_idx], "reason": str(exc)[:320]})
                    continue
                raise

    manifest, receipt, feasible_mask = _compile_with_prune()
    if bundle is not None and (manifest.get("permanent_static") or {}):
        up_mlp = receipt.get("upstream_mlp_layer")
        twin_scores = _score_twins_end_to_end(
            model, tok, manifest, bundle, target_layer_idx,
            upstream_mlp_idx=up_mlp, active_slot_names=stress.mask_to_slot_names(feasible_mask),
        )
        twin_mask = [bool(f) for f in twin_scores["active_rule_mask"]]
        if twin_mask != feasible_mask:
            manifest, receipt, feasible_mask = _compile_with_prune(twin_mask)
            twin_scores = _score_twins_end_to_end(
                model, tok, manifest, bundle, target_layer_idx,
                upstream_mlp_idx=receipt.get("upstream_mlp_layer"),
                active_slot_names=stress.mask_to_slot_names(feasible_mask),
            )
        receipt = dict(receipt, organ_audits={**(receipt.get("organ_audits") or {}), "calibration_twins": twin_scores})

    validate_bundle_tensors(manifest, d_model=dim, base_m=base_m, num_layers=len(layers))
    receipt = dict(receipt, elapsed_ms=round((time.time() - t0) * 1000.0, 2))
    replay_map = {
        (int(it["layer_idx"]), int(it["slot_lo"])): dict(it)
        for it in (receipt.get("replay_slots") or ())
        if isinstance(it, Mapping)
    }
    return manifest, receipt, replay_map


def export_safetensors_any_scale(
    manifest: dict[str, Any],
    *,
    model_id: str,
    target_layer_idx: int,
    tok: Any,
    device: str,
    dtype: Any,
    cartridge_path: Path,
    out_dir: Path | None = None,
    cleanup_shards_after_verify: bool = False,
) -> dict[str, Any]:
    """Delegate `.safetensors` widening strictly to `portia-cli export-safetensors` + 0-hook reload check."""
    snap_dir = stress.resolve_local_snapshot(model_id)
    if cleanup_shards_after_verify or out_dir is None:
        with tempfile.TemporaryDirectory(prefix="portia_export_verify_") as tmp_exp:
            v_dir = Path(tmp_exp) / "checkpoint"
            rec = stress.export_safetensors_and_verify(
                manifest, snap_dir, cartridge_path, target_layer_idx,
                model_id=model_id, tok=tok, device=device, dtype=dtype, out_dir=v_dir,
            )
            n_bytes = sum(st.stat().st_size for st in v_dir.glob("*.safetensors"))
        rec.update(
            verified_safetensors_bytes=n_bytes,
            cleaned_up_safetensors_bytes_after_verify=n_bytes,
            persisted=False,
        )
    else:
        rec = stress.export_safetensors_and_verify(
            manifest, snap_dir, cartridge_path, target_layer_idx,
            model_id=model_id, tok=tok, device=device, dtype=dtype, out_dir=out_dir,
        )
        rec.update(
            verified_safetensors_bytes=sum(st.stat().st_size for st in out_dir.glob("*.safetensors")),
            persisted=True,
        )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec
