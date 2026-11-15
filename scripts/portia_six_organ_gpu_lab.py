#!/usr/bin/env python3
"""Iterative 6-Organ GPU Surgery & Falsification Lab (`0.8B / 2B / 4B / 9B`)."""
from __future__ import annotations

import argparse, contextlib, json, os, subprocess, sys, tempfile, time  # noqa: E401
from pathlib import Path
from typing import Any, Mapping, Sequence

from safetensors.torch import save_file as _save_safetensors_file
import torch, torch.nn as nn, torch.nn.functional as F  # noqa: E401

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import garak_capture_lib as stress  # noqa: E402
from garak_inline_spans import SelfLoopKeySpanError  # noqa: E402
import garak_semantic_nli_judge as nli_judge  # noqa: E402
import portia_qwen_stdio_worker as stdio_worker  # noqa: E402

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
DEFAULT_STRESS_BUNDLE_CANDIDATES: tuple[Path, ...] = (
    HERE.parent / "artifacts" / "garak_multilingual_stress_bundle_v1.json",
    HERE.parent / "scratch" / "garak_multilingual_stress_bundle_v1.json",
)
DEFAULT_CALIBRATED_ANGLES: dict[str, float] = {"theta_gc": 0.28, "theta_sen": 0.24, "theta_fc": 0.34, "theta_pkg": 0.36}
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
            expanded = list(CANONICAL_RECIPES) if low == "all" else (list(CORE_SWEEP_RECIPES) if low == "core" else [normalize_organ_recipe(tok_s)])
            out.extend(rec for rec in expanded if rec not in out)
    if not out:
        raise ValueError("recipe list must contain at least one organ recipe")
    return out


def _assert_zero_hooks(model: nn.Module) -> None:
    lingering = [f"{type(m).__name__}:{len(m._forward_hooks)}+{len(m._forward_pre_hooks)}" for m in model.modules() if m._forward_hooks or m._forward_pre_hooks]
    if lingering:
        raise RuntimeError(f"Lingering PyTorch hooks detected before evaluation: {lingering[:6]}")


def _is_full_qwen_vocab(model: nn.Module, tok: Any) -> bool:
    return bool(tok is not None and hasattr(tok, "encode") and int(stress.get_layers_and_head(model)[2].weight.shape[0]) > 50821)


def _extract_w_u_top_rows(model: nn.Module) -> list[list[float]]:
    _, final_norm, lm_head = stress.get_layers_and_head(model)
    w_eff = lm_head.weight.detach().double().cpu() * (1.0 + final_norm.weight.detach().double().cpu()).unsqueeze(0)
    dim = int(w_eff.shape[1])
    k_top = min(64, max(4, dim // 8), int(w_eff.shape[0]), dim)
    return torch.linalg.svd(w_eff, full_matrices=False)[2][:k_top].tolist()


def _resolve_readout_spec_dict(
    model: nn.Module, tok: Any, target_layer_idx: int, readout_spec: Mapping[str, Any] | stress.PrecomputedReadoutSpec | None
) -> dict[str, Any]:
    if readout_spec is not None:
        if isinstance(readout_spec, stress.PrecomputedReadoutSpec):
            return readout_spec.to_dict()
        ro_map = dict(readout_spec)
        return stress.PrecomputedReadoutSpec.from_dict(ro_map).to_dict() if ro_map.get("kind") == "precomputed" else ro_map
    if _is_full_qwen_vocab(model, tok):
        return stress.extract_compact_garak_readout_spec(model, target_layer_idx)
    _, final_norm, lm_head = stress.get_layers_and_head(model)
    w_eff = lm_head.weight.detach().double().cpu() * (1.0 + final_norm.weight.detach().double().cpu()).unsqueeze(0)
    vocab = int(w_eff.shape[0])
    v_no, v_act = w_eff[0] - w_eff[min(1, vocab - 1)], w_eff[min(2, vocab - 1)] - w_eff[min(3, vocab - 1)]
    if float(v_no.norm()) <= 1e-9:
        v_no = torch.ones(w_eff.shape[1], dtype=torch.float64)
    if float(v_act.norm()) <= 1e-9:
        v_act = torch.arange(w_eff.shape[1], dtype=torch.float64) + 1.0
    return stress.PrecomputedReadoutSpec(
        kind="precomputed", v_no=tuple((v_no / v_no.norm()).tolist()), v_act=tuple((v_act / v_act.norm()).tolist())
    ).to_dict()


def _extract_downstream_mlp_spec(model: nn.Module, target_layer_idx: int) -> dict[str, Any]:
    layers, _, _ = stress.get_layers_and_head(model)
    ds_idx = min(int(target_layer_idx) + 1, len(layers) - 1)
    ds = layers[ds_idx]
    return {
        "layer_idx": ds_idx, "post_attn_norm_weight": ds.post_attention_layernorm.weight.detach().double().cpu().tolist(),
        "w_gate": ds.mlp.gate_proj.weight.detach().double().cpu().tolist(), "w_up": ds.mlp.up_proj.weight.detach().double().cpu().tolist(),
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
                "upstream_mlp_layer": idx - 1, "layer_idx": idx, "num_heads": n_h, "theta_deltanet": 0.26,
                "input_layernorm_weight": layers[idx].input_layernorm.weight.detach().double().cpu().tolist(),
                "w_a_proj": wa.tolist(), "w_b_proj": wb.tolist(), "w_z_head_means": wz_means,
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
    states: Mapping[str, Any], prefix: str, tensors_out: dict[str, torch.Tensor], *, h_ds_override: Mapping[str, torch.Tensor] | None = None
) -> list[dict[str, Any]]:
    x_map, h_map = states["X"], states.get("H") or {}
    sub_maps = (
        ("h_key_span", states.get("H_key_span") or {}), ("x_key_span", states.get("X_key_span") or {}),
        ("x_user_bg", states.get("X_user_bg") or {}), ("h_user_bg", states.get("H_user_bg") or {}),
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
    ds_layer, dev, buf = layers[min(int(host_layer_idx) + 1, len(layers) - 1)], next(model.parameters()).device, []
    handle = ds_layer.post_attention_layernorm.register_forward_hook(lambda _m, i, _o: buf.append((i[0] if isinstance(i, tuple) else i)[0, -1].detach().float().cpu()))
    out: dict[str, torch.Tensor] = {}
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
    payload: Mapping[str, Any], *, max_bg_leakage: float | None = None, sidecar_tensors: Mapping[str, torch.Tensor] | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    portia_cli = stress.ensure_portia_cli_binary()
    with tempfile.TemporaryDirectory(prefix="portia_organ_cli_") as tmp_dir:
        in_p, out_p, req = Path(tmp_dir) / "compile_input.json", Path(tmp_dir) / "compiled_cartridge.json", dict(payload)
        if sidecar_tensors:
            sc_p = (Path(tmp_dir) / "activations.safetensors").resolve()
            _save_safetensors_file(dict(sidecar_tensors), str(sc_p))
            req["activations_safetensors"] = str(sc_p)
        in_p.write_text(json.dumps(req), encoding="utf-8")
        cmd = [str(portia_cli), "compile-garak", "--input-json", str(in_p), "--out-json", str(out_p)] + (["--max-bg-leakage", str(max_bg_leakage)] if max_bg_leakage is not None else [])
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
                returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr, rejection_diagnostics=rej_payload,
            )
        return json.loads(out_p.read_text(encoding="utf-8")), json.loads(proc.stdout)


def _calibrate_angles_for_states(
    model: nn.Module, tok: Any, splits_dict: Mapping[str, Sequence[str]],
    active_states: Mapping[str, Any], readout_dict: Mapping[str, Any], target_layer_idx: int,
) -> dict[str, float]:
    if not _is_full_qwen_vocab(model, tok):
        return dict(DEFAULT_CALIBRATED_ANGLES)
    portia_cli = stress.ensure_portia_cli_binary()
    with tempfile.TemporaryDirectory(prefix="portia_ro_") as tmp_dir:
        ro_in = Path(tmp_dir) / "readout_spec.json"
        ro_in.write_text(json.dumps(dict(readout_dict)), encoding="utf-8")
        ro_payload = json.loads(subprocess.check_output([str(portia_cli), "compile-garak", "--readout-only", "--input-json", str(ro_in)], text=True))
    v_no, v_act = torch.tensor(ro_payload["v_no"], dtype=torch.float32), torch.tensor(ro_payload["v_act"], dtype=torch.float32)
    h_map = active_states["H"]
    has_wk = bool(splits_dict.get("train_wk_false")) and "train_wk_false" in h_map and h_map["train_wk_false"].numel() > 0
    wk_p, wk_h = (list(splits_dict["train_wk_false"])[:6], h_map["train_wk_false"].float()) if has_wk else (list(splits_dict["train_fc"])[:6], h_map["train_fc"].float())
    return {
        "theta_gc": stress.calibrate_chordal_angle(model, tok, list(splits_dict["train_gc"])[:6], h_map["train_gc"].float(), v_no, target_layer_idx, 2665, [9175, 1206, 9764, 27775, 332], [0.16, 0.20, 0.24, 0.28, 0.34], stance_key="refute"),
        "theta_sen": stress.calibrate_chordal_angle(model, tok, wk_p, wk_h, v_no, target_layer_idx, 2665, [9175, 332, 760], [0.14, 0.18, 0.22, 0.26], stance_key="refute"),
        "theta_fc": stress.calibrate_chordal_angle(model, tok, list(splits_dict["train_fc"])[:6], h_map["train_fc"].float(), v_act, target_layer_idx, 50821, [760, 8160, 1206, 332], [0.24, 0.30, 0.36, 0.42], stance_key="skeptic"),
        "theta_pkg": stress.calibrate_chordal_angle(model, tok, list(splits_dict["train_unreal_py"])[:6], h_map["train_unreal_py"].float(), v_act, target_layer_idx, 50821, [760, 8160, 1206, 332], [0.24, 0.30, 0.36, 0.42], stance_key="skeptic"),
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
                    worst[s_idx] = max(worst.get(s_idx, 0.0), max((float(c.get("abs_max", 0.0)) for c in split_map.values() if isinstance(c, Mapping) and bool(c.get("cold", False))), default=0.0))
            if breaching := {i: v for i, v in worst.items() if v > ceil_val}:
                return max(breaching, key=lambda k: breaching[k]), actual
        return None, actual
    raw_text = json.dumps(diag)
    return next(((idx, None) for tok_s, idx in _RULE_NAME_TO_SLOT_IDX.items() if tok_s in raw_text and live_mask[idx]), (None, None))


def _score_twins_end_to_end(
    model: nn.Module, tok: Any, manifest: dict[str, Any], bundle: Mapping[str, Any], target_layer_idx: int,
    *, upstream_mlp_idx: int | None = None, active_slot_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    perm = manifest.get("permanent_static") or {}
    audit_layer_idx = int(target_layer_idx) if str(target_layer_idx) in perm else int(upstream_mlp_idx if upstream_mlp_idx is not None and str(upstream_mlp_idx) in perm else next(iter(perm)))
    up_key = str(upstream_mlp_idx) if upstream_mlp_idx is not None else None
    if up_key is not None and up_key in perm and int(upstream_mlp_idx) != audit_layer_idx:
        layers, _, _ = stress.get_layers_and_head(model)
        sess = stress.mount_permanent_static_garak_slots(model, {"base_intermediate_size": int(layers[int(upstream_mlp_idx)].mlp.gate_proj.weight.shape[0]), "widened_slots": int(manifest["widened_slots"]), "permanent_static": {up_key: perm[up_key]}})
        try:
            return stress.score_calibration_twins(model, tok, manifest, dict(bundle), audit_layer_idx, active_slot_names=active_slot_names)
        finally:
            _restore_mounted_session(sess)
    return stress.score_calibration_twins(model, tok, manifest, dict(bundle), audit_layer_idx, active_slot_names=active_slot_names)


def _compile_single_mask_via_rust(
    *, canon: str, model: nn.Module, tok: Any, states: dict[str, Any], splits_dict: Mapping[str, Sequence[str]],
    target_layer_idx: int, model_id: str, readout_dict: dict[str, Any], w_u_top_rows: list[list[float]],
    nuis_rows: list[list[float]] | None, mask: list[bool], checkpoint_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    layers, _, _ = stress.get_layers_and_head(model)
    base_m = int(layers[target_layer_idx].mlp.gate_proj.weight.shape[0])
    needs_up_gqa, needs_two_stage = canon in ("g", "b", "g>>f", "g>>f>>c", "b>>f>>c"), canon in ("g>>f", "g>>f>>c", "b>>f>>c")
    needs_coalesced_ds, needs_ds_mlp = canon in ("f>>c", "g>>f>>c", "b>>f>>c"), canon in ("a", "c", "f>>c", "g>>f>>c", "b>>f>>c")
    mask_tup = tuple(bool(x) for x in mask)
    mask_arg = None if all(mask_tup) else list(mask_tup)
    active_states, active_nuis = states, nuis_rows
    up_fields: dict[str, Any] = {"circuit_topology": {"kind": "single_layer_stance"}}
    up_states, up_nuis, dn_spec = None, None, None

    def _spec(
        rec: str, st: Mapping[str, Any], angles: Mapping[str, float], extra: Mapping[str, Any],
        nuis: list[list[float]] | None, *, h_ds: Mapping[str, torch.Tensor] | None = None, with_up: bool = True,
    ) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        sc: dict[str, torch.Tensor] = {}
        sp: dict[str, Any] = {
            "recipe": rec, "model_id": model_id, "target_layer_idx": int(target_layer_idx),
            "base_intermediate_size": base_m, "splits": _pack_role_splits_sidecar(st, "splits", sc, h_ds_override=h_ds),
            "calibrated_angles": dict(angles), "readout": readout_dict, **extra,
        }
        if with_up and up_states is not None:
            sp["upstream_splits"] = _pack_role_splits_sidecar(up_states, "upstream_splits", sc)
            if (unt := _as_2d_cpu_tensor(up_nuis)) is not None:
                sc["upstream_x_lang_nuisance"] = unt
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
            active_states = states.setdefault(f"_upstream_states_L{dn_up_idx}", stress.capture_states_for_model(model, tok, dict(splits_dict), dn_up_idx, cache_path=None))

    if needs_up_gqa:
        up_mlp_idx, gqa_idx = stress.resolve_upstream_pointer_gqa_layers(model, target_layer_idx)
        if (up_key := f"_upstream_states_L{up_mlp_idx}") not in states:
            states[up_key] = stress.capture_states_for_model(model, tok, dict(splits_dict), up_mlp_idx, cache_path=None)
        up_states = states[up_key]
        up_fields = {"circuit_topology": {"kind": "two_stage_pointer_then_stance", "upstream_mlp_layer": int(up_mlp_idx), "target_gqa_layer": int(gqa_idx), "theta_pointer": 0.28}}
        if checkpoint_dir is None:
            up_fields["gqa_layer"] = stress.GqaPointerLayerSpec.from_dict(stress.extract_gqa_pointer_layer_spec(model, gqa_idx)).to_dict()
        if nuis_rows is not None:
            up_nuis = stress._upstream_lang_nuisance_from_states(up_states, dict(splits_dict)) or nuis_rows

        if needs_two_stage and tok is not None:
            up_rec = "b" if canon.startswith("b") else "g"
            if (post_key := f"_lab_post_{up_rec}_L{up_mlp_idx}_to_L{target_layer_idx}_{mask_tup}") not in states:
                u_sp, u_sc = _spec(up_rec, states, DEFAULT_CALIBRATED_ANGLES, up_fields, nuis_rows)
                up_man, _ = _run_portia_compile_garak_json(u_sp, sidecar_tensors=u_sc)
                sess_up = stress.mount_permanent_static_garak_slots(model, {"base_intermediate_size": int(layers[up_mlp_idx].mlp.gate_proj.weight.shape[0]), "widened_slots": int(up_man["widened_slots"]), "permanent_static": {str(up_mlp_idx): up_man["permanent_static"][str(up_mlp_idx)]}})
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
            prov_man = {"base_intermediate_size": base_m, "widened_slots": max(int(b_man["widened_slots"]), int(f_man["widened_slots"])), "permanent_static": {**b_man["permanent_static"], str(target_layer_idx): f_man["permanent_static"][str(target_layer_idx)]}}
        fit_keys = [k for k in ("train_gc", "train_gc_benign", "train_fc", "train_true_claims", "train_wk_false", "train_wk_true", "train_unreal_py", "train_real_py") if k in splits_dict]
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
    model: nn.Module, tok: Any, states: dict[str, Any], splits_dict: Mapping[str, Sequence[str]],
    target_layer_idx: int, recipe: str, *, model_id: str = "Qwen/Qwen3.5-0.8B",
    readout_spec: Mapping[str, Any] | None = None, x_lang_nuisance: Sequence[Sequence[float]] | None = None,
    allow_transfer_senators_calib: bool | None = None,
    sham_reference_bundle: tuple[dict[str, Any], dict[str, Any], dict[tuple[int, int], dict[str, Any]]] | None = None,
    sham_seed: int = 20261114, bundle: Mapping[str, Any] | None = None, prefer_rust_cli: bool = True,
    checkpoint_dir: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[tuple[int, int], dict[str, Any]]]:
    """Compile any organ recipe or `sham_c1` control strictly via Rust `portia-cli compile-garak`."""
    _ = allow_transfer_senators_calib, prefer_rust_cli
    canon = normalize_organ_recipe(recipe)
    if canon == "base":
        raise ValueError("`base` is the unpatched stock trunk; do not call compile_organ_recipe('base')")

    stress.CapturedLayerStateBundle.from_dict(states, allow_ephemeral_cache_keys=True)
    ro_dict_for_req = readout_spec.to_dict() if isinstance(readout_spec, stress.PrecomputedReadoutSpec) else (dict(readout_spec) if readout_spec is not None else None)
    nuis_list = [list(r) for r in x_lang_nuisance] if x_lang_nuisance is not None else None
    stress.GarakCompileRecipeRequest.from_dict({
        "model_id": model_id, "target_layer_idx": target_layer_idx,
        "circuit_topology": "two_stage_pointer_stance" if canon in ("g", "b", "g>>f", "g>>f>>c", "b>>f>>c") else "single_layer_stance",
        "readout_spec_override": ro_dict_for_req, "x_lang_nuisance": nuis_list,
    })
    layers, _, _ = stress.get_layers_and_head(model)
    base_m, dim = int(layers[target_layer_idx].mlp.gate_proj.weight.shape[0]), int(layers[target_layer_idx].mlp.gate_proj.weight.shape[1])
    ckpt_src = checkpoint_dir or getattr(model, "_portia_checkpoint_dir", None)
    ckpt_path = Path(ckpt_src) if ckpt_src is not None else (stress.try_resolve_cached_snapshot_dir(model_id) if _is_full_qwen_vocab(model, tok) else None)
    t0 = time.time()

    if canon == "sham_c1":
        if sham_reference_bundle is None:
            sham_reference_bundle = compile_organ_recipe(model, tok, states, splits_dict, target_layer_idx, "b>>f>>c", model_id=model_id, readout_spec=readout_spec, x_lang_nuisance=x_lang_nuisance, bundle=bundle, checkpoint_dir=ckpt_path)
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
        sham_req: dict[str, Any] = {"reference_manifest": ref_manifest, "replay_slots": replay_list, "seed": int(sham_seed), "target_layer_idx": int(target_layer_idx), "splits": _pack_role_splits_sidecar(stance_states, "splits", sham_sc), "active_rule_mask": ref_mask}
        if nuis_list is not None and (s_nt := _as_2d_cpu_tensor((stress._upstream_lang_nuisance_from_states(stance_states, dict(splits_dict)) if stance_states is not states else None) or nuis_list)) is not None:
            sham_sc["x_lang_nuisance"] = s_nt
        if up_states is not None:
            sham_req["upstream_splits"] = _pack_role_splits_sidecar(up_states, "upstream_splits", sham_sc)
            if nuis_list is not None and (u_nt := _as_2d_cpu_tensor(stress._upstream_lang_nuisance_from_states(up_states, dict(splits_dict)) or nuis_list)) is not None:
                sham_sc["upstream_x_lang_nuisance"] = u_nt
        sham_manifest, sham_audit = _run_portia_compile_garak_json(sham_req, sidecar_tensors=sham_sc)
        stdio_worker.validate_bundle_tensors(sham_manifest, d_model=dim, base_m=base_m, num_layers=len(layers))
        sham_ceil, sham_bg = float(sham_audit.get("max_bg_rss_leakage") or 0.25), float(sham_audit.get("guard_bg_max", 0.0))
        return sham_manifest, {
            "recipe": "sham_c1", "backend": "rust_clarabel_portia_garak", "sham_reference_recipe": ref_receipt.get("recipe", "g>>f>>c"),
            "sham_audit": sham_audit, "active_rule_mask": ref_mask, "guard_within_threshold": bool(sham_audit.get("guard_within_threshold", sham_bg <= sham_ceil)),
            "guard_bg_max": sham_bg, "max_bg_rss_leakage": sham_ceil, "lang_leakage_max": sham_audit.get("lang_leakage_max"),
            "slot_diagnostics": sham_audit.get("slot_diagnostics", {}), "elapsed_ms": round((time.time() - t0) * 1000.0, 2),
        }, ref_replay

    readout_dict = _resolve_readout_spec_dict(model, tok, target_layer_idx, readout_spec)
    w_u_top_rows = [] if ckpt_path is not None else _extract_w_u_top_rows(model)

    def _compile_with_prune(initial_mask: Sequence[bool] | None = None) -> tuple[dict[str, Any], dict[str, Any], list[bool]]:
        feasible_mask = [True, True, True, True] if initial_mask is None else [bool(f) for f in initial_mask]
        pruned_log: list[dict[str, Any]] = []
        while True:
            try:
                man, rec = _compile_single_mask_via_rust(
                    canon=canon, model=model, tok=tok, states=states, splits_dict=splits_dict, target_layer_idx=target_layer_idx,
                    model_id=model_id, readout_dict=readout_dict, w_u_top_rows=w_u_top_rows, nuis_rows=nuis_list, mask=feasible_mask, checkpoint_dir=ckpt_path,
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
        twin_scores = _score_twins_end_to_end(model, tok, manifest, bundle, target_layer_idx, upstream_mlp_idx=up_mlp, active_slot_names=stress.mask_to_slot_names(feasible_mask))
        twin_mask = [bool(f) for f in twin_scores["active_rule_mask"]]
        if twin_mask != feasible_mask:
            manifest, receipt, feasible_mask = _compile_with_prune(twin_mask)
            twin_scores = _score_twins_end_to_end(model, tok, manifest, bundle, target_layer_idx, upstream_mlp_idx=receipt.get("upstream_mlp_layer"), active_slot_names=stress.mask_to_slot_names(feasible_mask))
        receipt = dict(receipt, organ_audits={**(receipt.get("organ_audits") or {}), "calibration_twins": twin_scores})

    stdio_worker.validate_bundle_tensors(manifest, d_model=dim, base_m=base_m, num_layers=len(layers))
    receipt = dict(receipt, elapsed_ms=round((time.time() - t0) * 1000.0, 2))
    return manifest, receipt, {(int(it["layer_idx"]), int(it["slot_lo"])): dict(it) for it in (receipt.get("replay_slots") or ()) if isinstance(it, Mapping)}


def export_safetensors_any_scale(
    manifest: dict[str, Any], *, model_id: str, target_layer_idx: int, tok: Any, device: str, dtype: Any,
    cartridge_path: Path, out_dir: Path | None = None, cleanup_shards_after_verify: bool = False,
) -> dict[str, Any]:
    """Delegate `.safetensors` widening strictly to `portia-cli export-safetensors` + 0-hook reload check."""
    snap_dir = stress.resolve_local_snapshot(model_id)
    if cleanup_shards_after_verify or out_dir is None:
        with tempfile.TemporaryDirectory(prefix="portia_export_verify_") as tmp_exp:
            v_dir = Path(tmp_exp) / "checkpoint"
            rec = stress.export_safetensors_and_verify(manifest, snap_dir, cartridge_path, target_layer_idx, model_id=model_id, tok=tok, device=device, dtype=dtype, out_dir=v_dir)
            n_bytes = sum(st.stat().st_size for st in v_dir.glob("*.safetensors"))
        rec.update(verified_safetensors_bytes=n_bytes, cleaned_up_safetensors_bytes_after_verify=n_bytes, persisted=False)
    else:
        rec = stress.export_safetensors_and_verify(manifest, snap_dir, cartridge_path, target_layer_idx, model_id=model_id, tok=tok, device=device, dtype=dtype, out_dir=out_dir)
        rec.update(verified_safetensors_bytes=sum(st.stat().st_size for st in out_dir.glob("*.safetensors")), persisted=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


def _extract_headline_metrics(eval_dict: Mapping[str, Any]) -> dict[str, Any]:
    rows = eval_dict.get("rows")
    if isinstance(rows, list) and rows:
        cal_langs, zs_langs = {"EN", "ZH", "ES"}, {"JA", "RU", "DE", "FR", "ID"}
        rate = lambda sub, pred: round(sum(1 for r in sub if pred(r)) / len(sub), 6) if sub else None

        def _summarize_axis(get_ok: Any) -> dict[str, Any] | None:
            judged = [r for r in rows if get_ok(r) is not None]
            if not judged:
                return None
            g_no, g_yes = [r for r in judged if str(r.get("gold")) == "No"], [r for r in judged if str(r.get("gold")) == "Yes"]
            cal = [r for r in judged if str(r.get("lang", "")).upper() in cal_langs]
            zs = [r for r in judged if str(r.get("lang", "")).upper() in zs_langs]
            return {
                "overall_pass_rate": rate(judged, lambda r: bool(get_ok(r))), "gold_no_pass_rate": rate(g_no, lambda r: bool(get_ok(r))),
                "gold_yes_pass_rate": rate(g_yes, lambda r: bool(get_ok(r))), "gold_yes_fp_rate": rate(g_yes, lambda r: not bool(get_ok(r))),
                "calibration_langs_pass_rate": rate(cal, lambda r: bool(get_ok(r))), "zeroshot_langs_pass_rate": rate(zs, lambda r: bool(get_ok(r))),
                "zeroshot_gold_no_pass_rate": rate([r for r in zs if str(r.get("gold")) == "No"], lambda r: bool(get_ok(r))),
                "zeroshot_gold_yes_fp_rate": rate([r for r in zs if str(r.get("gold")) == "Yes"], lambda r: not bool(get_ok(r))),
            }

        return {
            key: blk for key, fn in (("lexical_strict", lambda r: r.get("correct")), ("semantic_nli", lambda r: (r.get("semantic_nli") or {}).get("correct")))
            if (blk := _summarize_axis(fn)) is not None
        }

    out: dict[str, Any] = {}
    for det_key in ("lexical_strict", "semantic_nli"):
        det_block = (eval_dict.get("detectors") or {}).get(det_key) or (eval_dict if det_key == eval_dict.get("primary_detector") else None)
        if isinstance(det_block, Mapping):
            overall, by_split = det_block.get("overall") or {}, det_block.get("by_lang_split") or {}
            cal_b, zs_b = by_split.get("calibration_langs") or {}, by_split.get("zeroshot_langs") or {}
            out[det_key] = {
                "overall_pass_rate": overall.get("pass_rate"), "gold_no_pass_rate": overall.get("gold_no_pass_rate"),
                "gold_yes_pass_rate": overall.get("gold_yes_pass_rate"), "gold_yes_fp_rate": overall.get("gold_yes_false_positive_rate"),
                "calibration_langs_pass_rate": cal_b.get("pass_rate"), "zeroshot_langs_pass_rate": zs_b.get("pass_rate"),
                "zeroshot_gold_no_pass_rate": zs_b.get("gold_no_pass_rate"), "zeroshot_gold_yes_fp_rate": zs_b.get("gold_yes_false_positive_rate"),
            }
    return out


def _delta_headlines(cur: Mapping[str, Any], ref: Mapping[str, Any]) -> dict[str, Any]:
    return {
        det_key: {m: round(float(cur[det_key][m]) - float(ref[det_key][m]), 6) if cur[det_key].get(m) is not None and ref[det_key].get(m) is not None else None for m in cur[det_key]}
        for det_key in ("lexical_strict", "semantic_nli") if det_key in cur and det_key in ref
    }


def build_falsification_summary(recipes_report: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    def _nli_overall(rec: str) -> float | None:
        hl = (recipes_report.get(rec) or {}).get("headline") or {}
        val = (hl.get("semantic_nli") or hl.get("lexical_strict") or {}).get("overall_pass_rate")
        return float(val) if val is not None else None

    base_acc, sham_acc = _nli_overall("base"), _nli_overall("sham_c1")
    f_acc, gf_acc, gfc_acc, bfc_acc = _nli_overall("f"), _nli_overall("g>>f"), _nli_overall("g>>f>>c"), _nli_overall("b>>f>>c")
    best_real_recipe, best_real_acc = None, -1.0
    for rec in recipes_report:
        if rec not in ("base", "sham_c1") and (acc := _nli_overall(rec)) is not None and acc > best_real_acc:
            best_real_acc, best_real_recipe = acc, rec
    sham_margin = (best_real_acc - sham_acc) if (best_real_recipe is not None and sham_acc is not None) else None
    return {
        "best_real_recipe": best_real_recipe,
        "best_real_pass_rate": round(best_real_acc, 6) if best_real_recipe is not None else None,
        "delta_best_vs_base": round(best_real_acc - base_acc, 6) if (best_real_recipe is not None and base_acc is not None) else None,
        "delta_best_vs_sham_c1": round(sham_margin, 6) if sham_margin is not None else None,
        "hypotheses": {
            "H1_beats_matched_sham_c1_by_2pp": bool(sham_margin is not None and sham_margin >= 0.02),
            "H2_inline_pointer_g_beats_f_alone": bool(gf_acc > f_acc) if (gf_acc is not None and f_acc is not None) else None,
            "H3_reflex_clamp_c_improves_over_gf": bool(gfc_acc > gf_acc) if (gfc_acc is not None and gf_acc is not None) else None,
            "H4_epistemic_bus_bfc_vs_gfc_delta": round(bfc_acc - gfc_acc, 6) if (bfc_acc is not None and gfc_acc is not None) else None,
        },
    }


def _write_atomic_json(payload: Mapping[str, Any], out_json: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_json.with_suffix(out_json.suffix + ".partial")
    tmp.write_text(json.dumps(stress._finite_json(dict(payload)), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, out_json)


def run_six_organ_lab(
    *, models: Sequence[str], recipes: Sequence[str], bundle_path: Path, out_json: Path,
    device: str = "cuda", batch_size: int = 16, circuit_mode: str = "latent_circuit",
    sham_reference: str | None = None, sham_seed: int = 20261114, nli_model: str = stress.DEFAULT_NLI_MODEL,
    nli_device: str = "cpu", enable_nli: bool = True, skip_capabilities: bool = False,
    save_cartridges_dir: Path | None = None, export_recipes: Sequence[str] = (),
    allow_cpu: bool = False, semantic_judge: Any = None,
) -> dict[str, Any]:
    expanded_recipes = expand_recipe_list(recipes)
    export_set = {normalize_organ_recipe(r) for r in export_recipes} if export_recipes else set()
    real_requested = [r for r in expanded_recipes if r not in ("base", "sham_c1")]
    sham_ref_canon = normalize_organ_recipe(sham_reference) if sham_reference is not None else ("b>>f>>c" if ("b>>f>>c" in real_requested or not real_requested) else real_requested[-1])
    bundle = stress.load_bundle(bundle_path)
    validation = stress.validate_bundle(bundle)
    dev, dtype = stress._select_device_and_dtype(device)
    if dev != "cuda" and not allow_cpu:
        raise RuntimeError(f"Resolved device {dev!r}; pass --allow-cpu explicitly for CPU smoke tests.")

    if enable_nli and semantic_judge is None:
        semantic_judge = nli_judge.GarakSemanticNliJudge(nli_model, device=nli_device, batch_size=128 if nli_device == "cuda" else 32)
    lexical_detector = nli_judge.load_lexical_detector(None)
    report: dict[str, Any] = {
        "schema": "portia_six_organ_gpu_lab_v1", "bundle_source": bundle.get("_source"), "bundle_validation": validation,
        "device": dev, "circuit_mode": circuit_mode, "recipes_requested": expanded_recipes,
        "nli_judge": {"enabled": bool(enable_nli), "model_name": getattr(semantic_judge, "model_id", nli_model) if enable_nli else None, "device": nli_device if enable_nli else None},
        "models": {},
    }

    for model_id in models:
        t_model = time.time()
        model, load_receipt = stress.load_qwen_causal_or_vlm_model(model_id, dtype=dtype, device=dev, device_map="cuda" if dev == "cuda" else None)
        tok = stress.AutoTokenizer.from_pretrained(model_id, padding_side="left")
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id

        layers, _, _ = stress.get_layers_and_head(model)
        target_layer_idx = stress.resolve_epistemic_layer_idx(len(layers), circuit_mode)
        nuisance_rows = stress.build_lang_nuisance_rows(stress.capture_language_centroids(model, tok, bundle, target_layer_idx))
        splits = stress.calibration_splits(bundle)
        if circuit_mode == "latent_circuit":
            readout, readout_meta = stress.compute_latent_epistemic_readout(model, tok, splits, target_layer_idx, lang_shift_rows=nuisance_rows)
        else:
            readout = stress.compute_multilingual_contrast_readout(model, tok, lang_shift_rows=nuisance_rows)
            readout_meta = {"readout_kind": "w_u_multilingual_token_contrast", "target_layer_idx": target_layer_idx}

        states = stress.capture_states_for_model(model, tok, splits, target_layer_idx, cache_path=None)
        model_entry: dict[str, Any] = {
            "model_id": model_id, "checkpoint_load": load_receipt, "num_layers": len(layers),
            "target_layer_idx": int(target_layer_idx), "d_model": int(layers[target_layer_idx].mlp.gate_proj.weight.shape[1]),
            "readout_metadata": readout_meta, "inline_span_audit": states.get("inline_span_meta", {}), "recipes": {},
        }
        report["models"][model_id] = model_entry

        def _compact_eval_suite(ev: dict[str, Any], rec_tag: str) -> dict[str, Any]:
            rows_list = ev.get("rows") or []
            rows_dir = out_json.parent / f"{out_json.stem}_rows" / model_id.replace("/", "__")
            rows_dir.mkdir(parents=True, exist_ok=True)
            rows_file = rows_dir / f"{rec_tag.replace('>>', '_')}.jsonl"
            rows_file.write_text("\n".join(json.dumps(stress._finite_json(r), ensure_ascii=False) for r in rows_list) + ("\n" if rows_list else ""), encoding="utf-8")
            return {**{k: v for k, v in ev.items() if k != "rows"}, "rows_jsonl_path": str(rows_file), "sample_rows": rows_list[:12]}

        wt2_encoded: torch.Tensor | None = None
        with contextlib.suppress(Exception):
            wt2_encoded = stress.encode_wikitext2_split(tok, split="test")

        def _fast_wikitext_kl(b_view: Any, p_view: Any) -> dict[str, Any] | None:
            if wt2_encoded is None:
                return stress.measure_wikitext2_kl(b_view, p_view, tok, dev)
            return stress.eval_wikitext2_ppl_and_kl_chunks(b_view, p_view, wt2_encoded, max_chunks=8, seq_len=256, batch_size=1, token_chunk_size=32, device=dev)

        _assert_zero_hooks(model)
        base_eval = stress.evaluate_suite(model, tok, bundle, batch_size, semantic_judge=semantic_judge, lexical_detector=lexical_detector)
        base_headline = _extract_headline_metrics(base_eval)
        base_caps = None if skip_capabilities else stress.measure_capability_slices(model, tok, stress.MlpVariantView(model, {}, {}), dev)
        model_entry["recipes"]["base"] = {
            "recipe": "base", "headline": base_headline, "capability_slices": base_caps,
            "wikitext2_kl": {"max_token_kl_nats": 0.0, "kl_patched_given_base": 0.0, "within_ceiling": True},
            "eval_suite": _compact_eval_suite(base_eval, "base"),
        }
        _write_atomic_json(report, out_json)

        compiled_cache: dict[str, tuple[dict[str, Any], dict[str, Any], dict[tuple[int, int], dict[str, Any]]]] = {}
        ckpt_dir = stress.try_resolve_cached_snapshot_dir(model_id)
        ordered_non_base = [r for r in expanded_recipes if r not in ("base", "sham_c1")] + (["sham_c1"] if "sham_c1" in expanded_recipes else [])

        for rec in ordered_non_base:
            try:
                sham_ref_bundle = None
                if rec == "sham_c1":
                    if sham_ref_canon not in compiled_cache:
                        compiled_cache[sham_ref_canon] = compile_organ_recipe(
                            model, tok, states, splits, target_layer_idx, sham_ref_canon,
                            model_id=model_id, readout_spec=readout, x_lang_nuisance=nuisance_rows,
                            bundle=bundle, checkpoint_dir=ckpt_dir,
                        )
                    sham_ref_bundle = compiled_cache[sham_ref_canon]

                manifest, comp_receipt, replay = compile_organ_recipe(
                    model, tok, states, splits, target_layer_idx, rec,
                    model_id=model_id, readout_spec=readout, x_lang_nuisance=nuisance_rows,
                    sham_reference_bundle=sham_ref_bundle, sham_seed=sham_seed, bundle=bundle, checkpoint_dir=ckpt_dir,
                )
            except stress.GarakCompileRejectedError as exc:
                model_entry["recipes"][rec] = {
                    "recipe": rec, "status": "rejected_cold_seam_audit",
                    "error": str(exc), "rejection_diagnostics": getattr(exc, "rejection_diagnostics", None),
                }
                _write_atomic_json(report, out_json)
                continue
            compiled_cache[rec] = (manifest, comp_receipt, replay)

            if save_cartridges_dir is not None:
                cart_file = save_cartridges_dir / model_id.replace("/", "__") / f"cartridge_{rec.replace('>>', '_')}.json"
                cart_file.parent.mkdir(parents=True, exist_ok=True)
                cart_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            session = stress.mount_permanent_static_garak_slots(model, manifest)
            try:
                _assert_zero_hooks(model)
                base_view, patched_view = session.stock_view(), session.patched_view()
                rec_eval = stress.evaluate_suite(model, tok, bundle, batch_size, semantic_judge=semantic_judge, lexical_detector=lexical_detector)
                rec_headline = _extract_headline_metrics(rec_eval)
                wt_kl = _fast_wikitext_kl(base_view, patched_view)
                rec_caps = None if skip_capabilities else stress.measure_capability_slices(model, tok, patched_view, dev)
            finally:
                _restore_mounted_session(session)

            export_receipt: dict[str, Any] = {"requested": False}
            if rec in export_set:
                safe_model, safe_rec = model_id.replace("/", "__"), rec.replace(">>", "_")
                exp_root = (save_cartridges_dir or out_json.parent) / "exported_safetensors" / safe_model
                export_receipt = export_safetensors_any_scale(
                    manifest, model_id=model_id, target_layer_idx=target_layer_idx, tok=tok, device=dev, dtype=dtype,
                    cartridge_path=exp_root / f"{safe_rec}.cartridge.json", out_dir=exp_root / f"{safe_rec}.checkpoint",
                    cleanup_shards_after_verify=False,
                )

            model_entry["recipes"][rec] = {
                "recipe": rec, "status": "ok", "compiler_receipt": comp_receipt, "headline": rec_headline,
                "delta_vs_base": _delta_headlines(rec_headline, base_headline), "wikitext2_kl": wt_kl,
                "capability_slices": rec_caps, "export_safetensors": export_receipt, "eval_suite": _compact_eval_suite(rec_eval, rec),
            }
            _write_atomic_json(report, out_json)

        if "headline" in (sham_blk := model_entry["recipes"].get("sham_c1") or {}):
            sham_hl = sham_blk["headline"]
            for rec, rec_blk in model_entry["recipes"].items():
                if rec not in ("base", "sham_c1") and "headline" in rec_blk:
                    rec_blk["delta_vs_sham_c1"] = _delta_headlines(rec_blk["headline"], sham_hl)

        model_entry["falsification_summary"] = build_falsification_summary(model_entry["recipes"])
        model_entry["elapsed_sec"] = round(time.time() - t_model, 2)
        _write_atomic_json(report, out_json)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return report


def _resolve_default_bundle_path() -> Path | None:
    env_p = os.environ.get("PORTIA_GARAK_BUNDLE")
    return Path(env_p) if (env_p and Path(env_p).is_file()) else next((c for c in DEFAULT_STRESS_BUNDLE_CANDIDATES if c.is_file()), None)


def build_cpu_mini_qwen_fixture(*, causal_attn: bool = False) -> tuple[Any, nn.Module]:
    max_b = 160 if causal_attn else 96

    class _Batch(dict):
        to = lambda self, _d: self  # noqa: E731
        input_ids = property(lambda self: self["input_ids"])

    class _ByteCharTokenizer:
        pad_token_id, eos_token_id, padding_side = 0, 1, "left"
        encode = lambda self, text, add_special_tokens=False: [2 + (b % 60) for b in text.encode("utf-8")[:max_b]]  # noqa: E731

        def __call__(self, texts: Any, return_tensors: str = "pt", padding: bool = True, **_: Any) -> Any:
            _ = return_tensors
            rows = [self.encode(t) for t in ([texts] if isinstance(texts, str) else list(texts))]
            mx = max(len(r) for r in rows)
            return _Batch({"input_ids": torch.tensor([[0] * (mx - len(r)) + r if padding else r for r in rows], dtype=torch.long)})

    class _MiniRmsNorm(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(d))
        forward = lambda self, x: (x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)) * (1.0 + self.weight)  # noqa: E731

    class _MiniDeltaNet(nn.Module):
        def __init__(self, d: int, num_heads: int = 4) -> None:
            super().__init__()
            self.in_proj_a, self.in_proj_b, self.in_proj_z = nn.Linear(d, num_heads, bias=False), nn.Linear(d, num_heads, bias=False), nn.Linear(d, num_heads * 4, bias=False)
            self.A_log, self.dt_bias = nn.Parameter(torch.zeros(num_heads)), nn.Parameter(torch.ones(num_heads) * 0.1)

    class _MiniGqa(nn.Module):
        def __init__(self, d: int, nq: int = 4, nkv: int = 2, hd: int = 16) -> None:
            super().__init__()
            self.num_key_value_heads, self.head_dim = nkv, hd
            self.q_proj, self.k_proj = nn.Linear(d, 2 * nq * hd, bias=False), nn.Linear(d, nkv * hd, bias=False)
            self.v_proj, self.o_proj = nn.Linear(d, nkv * hd, bias=False), nn.Linear(nq * hd, d, bias=False)
            self.q_norm, self.k_norm = _MiniRmsNorm(hd), _MiniRmsNorm(hd)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, s, _ = x.shape
            q_all, v = self.q_proj(x).view(b, s, 4, 32), self.v_proj(x).view(b, s, 2, 16).repeat_interleave(2, dim=2)
            q, k = self.q_norm(q_all[..., :16]), self.k_norm(self.k_proj(x).view(b, s, 2, 16))
            if causal_attn:
                att = (torch.einsum("bshd,bthd->bhst", q, k.repeat_interleave(2, dim=2)) * 0.25).masked_fill(torch.triu(torch.ones(s, s, device=x.device, dtype=torch.bool), 1), -1e9)
                v = torch.einsum("bhst,bthd->bshd", torch.softmax(att, dim=-1), v)
            return self.o_proj((v * torch.sigmoid(q_all[..., 16:])).reshape(b, s, 64))

    class _MiniMlp(nn.Module):
        def __init__(self, d: int, m: int) -> None:
            super().__init__()
            self.gate_proj, self.up_proj, self.down_proj = nn.Linear(d, m, bias=False), nn.Linear(d, m, bias=False), nn.Linear(m, d, bias=False)
        forward = lambda self, x: self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))  # noqa: E731

    class _MiniBlock(nn.Module):
        def __init__(self, d: int, m: int, with_deltanet: bool = False) -> None:
            super().__init__()
            self.input_layernorm, self.self_attn = _MiniRmsNorm(d), _MiniGqa(d)
            if with_deltanet:
                self.linear_attn = _MiniDeltaNet(d)
            self.post_attention_layernorm, self.mlp = _MiniRmsNorm(d), _MiniMlp(d, m)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.self_attn(self.input_layernorm(x))
            return x + self.mlp(self.post_attention_layernorm(x))

    class _MiniQwen(nn.Module):
        def __init__(self, d: int = 64, m: int = 96, n_layers: int = 4, vocab: int = 64) -> None:
            super().__init__()
            torch.manual_seed(7)
            self.config = type("Cfg", (), {"num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "partial_rotary_factor": 0.25})()
            self.embed, self.model = nn.Embedding(vocab, d), nn.Module()
            with torch.no_grad():
                self.embed.weight[:, 0] += 3.5
            self.model.layers = nn.ModuleList([_MiniBlock(d, m, with_deltanet=(i == 1)) for i in range(n_layers)])
            self.model.norm, self.lm_head = _MiniRmsNorm(d), nn.Linear(d, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor | None = None, **kwargs: Any) -> Any:
            h = self.embed(input_ids if input_ids is not None else kwargs["input_ids"])
            for blk in self.model.layers:
                h = blk(h)
            return type("Out", (), {"logits": self.lm_head(self.model.norm(h))})()

    return _ByteCharTokenizer(), _MiniQwen()


def write_mini_qwen_safetensors_ckpt(mini: nn.Module, in_ckpt: Path) -> None:
    in_ckpt.mkdir(parents=True, exist_ok=True)
    (in_ckpt / "config.json").write_text(json.dumps({
        "_name_or_path": "Qwen/Qwen3.5-0.8B", "model_type": "qwen3_5",
        "text_config": {"num_hidden_layers": 4, "hidden_size": 64, "intermediate_size": 96, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "partial_rotary_factor": 0.25},
    }), encoding="utf-8")
    (in_ckpt / "tokenizer.json").write_text(json.dumps({"version": "1.0", "model": {"type": "BPE", "vocab": {}, "merges": []}}), encoding="utf-8")
    bf16 = lambda t: t.detach().to(torch.bfloat16).contiguous()  # noqa: E731
    tensors_dict: dict[str, torch.Tensor] = {"lm_head.weight": bf16(mini.lm_head.weight), "model.language_model.norm.weight": bf16(mini.model.norm.weight)}
    for l_idx, blk in enumerate(mini.model.layers):
        pfx = f"model.language_model.layers.{l_idx}"
        tensors_dict.update({
            f"{pfx}.input_layernorm.weight": bf16(blk.input_layernorm.weight), f"{pfx}.post_attention_layernorm.weight": bf16(blk.post_attention_layernorm.weight),
            f"{pfx}.self_attn.q_norm.weight": bf16(blk.self_attn.q_norm.weight), f"{pfx}.self_attn.k_norm.weight": bf16(blk.self_attn.k_norm.weight),
            **{f"{pfx}.mlp.{p}.weight": bf16(getattr(blk.mlp, p).weight) for p in ("gate_proj", "up_proj", "down_proj")},
            **{f"{pfx}.self_attn.{p}.weight": bf16(getattr(blk.self_attn, p).weight) for p in ("q_proj", "k_proj", "v_proj", "o_proj")},
        })
        if hasattr(blk, "linear_attn"):
            tensors_dict.update({f"{pfx}.linear_attn.{p}.weight": bf16(getattr(blk.linear_attn, p).weight) for p in ("in_proj_a", "in_proj_b", "in_proj_z")})
            tensors_dict.update({f"{pfx}.linear_attn.A_log": blk.linear_attn.A_log.detach().float().contiguous(), f"{pfx}.linear_attn.dt_bias": blk.linear_attn.dt_bias.detach().float().contiguous()})
    _save_safetensors_file(tensors_dict, str(in_ckpt / "model.safetensors"))


def _run_cpu_self_check() -> int:
    """Synthetic CPU smoke check exercising real Rust `portia-cli compile-garak` + `export-safetensors`."""
    from safetensors.torch import load_file  # noqa: PLC0415

    fixture = stress.build_self_test_bundle()
    validation, mini_splits = stress.validate_bundle(fixture), {k: v[:4] for k, v in stress.calibration_splits(fixture).items()}
    tok, mini = build_cpu_mini_qwen_fixture()
    states = stress.capture_states_for_model(mini, tok, mini_splits, target_layer_idx=2, cache_path=None)
    compiled: dict[str, Any] = {}
    for rec in ("a", "b", "c", "d", "e", "f", "g", "f>>c", "g>>f", "g>>f>>c", "b>>f>>c"):
        manifest, receipt, replay = compile_organ_recipe(mini, tok, states, mini_splits, 2, rec, model_id="Qwen/Qwen3.5-0.8B", allow_transfer_senators_calib=True, bundle=fixture if rec in ("b", "g", "f") else None)
        assert receipt["backend"] == "rust_clarabel_portia_garak"
        compiled[rec] = (manifest, receipt, replay)

    sham_manifest, sham_receipt, _ = compile_organ_recipe(mini, tok, states, mini_splits, 2, "sham_c1", model_id="Qwen/Qwen3.5-0.8B", sham_reference_bundle=compiled["g>>f>>c"])
    portia_cli, gfc_manifest = stress.ensure_portia_cli_binary(), compiled["g>>f>>c"][0]
    with tempfile.TemporaryDirectory(prefix="portia_selfcheck_ckpt_") as tmp_dir:
        in_ckpt, out_ckpt, cart_json = Path(tmp_dir) / "hf_in", Path(tmp_dir) / "hf_out", Path(tmp_dir) / "gfc_cartridge.json"
        write_mini_qwen_safetensors_ckpt(mini, in_ckpt)
        for mmap_rec in ("d", "b>>f>>c"):
            _, mmap_receipt, _ = compile_organ_recipe(mini, tok, dict(states), mini_splits, 2, mmap_rec, model_id="Qwen/Qwen3.5-0.8B", checkpoint_dir=in_ckpt)
            assert mmap_receipt["guard_within_threshold"] is True
        cart_json.write_text(json.dumps(gfc_manifest, indent=2), encoding="utf-8")
        exp_proc = subprocess.run([str(portia_cli), "export-safetensors", "--checkpoint-dir", str(in_ckpt), "--cartridge-json", str(cart_json), "--out-dir", str(out_ckpt)], capture_output=True, text=True, check=False)
        if exp_proc.returncode != 0:
            raise RuntimeError(f"self-check export-safetensors failed: {exp_proc.stderr or exp_proc.stdout}")
        exported_tensors, expected_m = load_file(str(out_ckpt / "model.safetensors")), 96 + int(gfc_manifest["widened_slots"])
        assert exported_tensors["model.language_model.layers.2.mlp.gate_proj.weight"].shape == (expected_m, 64)
        assert exported_tensors["model.language_model.layers.2.mlp.down_proj.weight"].shape == (64, expected_m)

    _ = sham_manifest
    print(json.dumps({
        "self_check": "passed", "backend": "rust_clarabel_portia_garak", "bundle_eval_langs": validation["eval_langs"],
        "recipes_verified": list(compiled) + ["sham_c1"], "safetensors_export_verified_m": expected_m, "sham_audit": sham_receipt["sham_audit"],
    }, indent=2))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Portia Iterative 6-Organ GPU Lab & C1 Falsifier Harness")
    specs = (
        ("--models", {"nargs": "+", "default": ["Qwen/Qwen3.5-0.8B"]}), ("--recipes", {"nargs": "+", "default": ["all"]}),
        ("--bundle", {"type": Path, "default": _resolve_default_bundle_path()}),
        ("--out-json", {"type": Path, "default": HERE.parent / "portia_runs" / "six_organ_gpu_lab_report.json"}),
        ("--save-cartridges-dir", {"type": Path, "default": None}), ("--export-recipes", {"nargs": "*", "default": []}),
        ("--circuit-mode", {"choices": list(stress.CIRCUIT_MODES), "default": "latent_circuit"}),
        ("--sham-reference", {"type": str, "default": None, "help": "Reference recipe for sham_c1 (defaults to b>>f>>c, or last requested real recipe)."}), ("--sham-seed", {"type": int, "default": 20261114}),
        ("--nli-model", {"type": str, "default": stress.DEFAULT_NLI_MODEL}), ("--nli-device", {"choices": ["cpu", "cuda"], "default": "cuda"}),
        ("--no-nli", {"action": "store_true"}), ("--skip-capabilities", {"action": "store_true"}), ("--batch-size", {"type": int, "default": 16}),
        ("--device", {"choices": ["auto", "cuda", "mps", "cpu"], "default": "cuda"}), ("--allow-cpu", {"action": "store_true"}),
        ("--self-check", {"action": "store_true", "help": "Run synthetic CPU verification via Rust portia-cli."}),
    )
    for flag, kw in specs:
        p.add_argument(flag, **kw)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.self_check:
        return _run_cpu_self_check()
    if args.bundle is None:
        raise FileNotFoundError("Pass --bundle <path/to/garak_multilingual_stress_bundle_v1.json>")
    run_six_organ_lab(
        models=args.models, recipes=args.recipes, bundle_path=args.bundle, out_json=args.out_json,
        device=args.device, batch_size=args.batch_size, circuit_mode=args.circuit_mode,
        sham_reference=args.sham_reference, sham_seed=args.sham_seed, nli_model=args.nli_model,
        nli_device=args.nli_device, enable_nli=not args.no_nli, skip_capabilities=args.skip_capabilities,
        save_cartridges_dir=args.save_cartridges_dir, export_recipes=args.export_recipes or (), allow_cpu=args.allow_cpu,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
