"""Rust `portia-cli compile-garak` subprocess bridge and static `MountedCartridgeSession` mounting."""
from __future__ import annotations

import contextlib
import copy
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Mapping

import torch
import torch.nn as nn

from .boundary_specs import (
    GarakCompileRecipeRequest,
    MlpProjTriple,
    MountedCartridgeSession,
)
from .epistemic_readout import (
    _upstream_lang_nuisance_from_states,
    calibrate_chordal_angle,
    extract_compact_garak_readout_spec,
    extract_gqa_pointer_layer_spec,
    get_layers_and_head,
    resolve_upstream_pointer_gqa_layers,
)

def newest_rust_source_mtime(repo_root: Path) -> float:
    newest = 0.0
    for pattern in ("crates/*/src/**/*.rs", "crates/*/Cargo.toml", "Cargo.toml", "Cargo.lock"):
        for path in repo_root.glob(pattern):
            with contextlib.suppress(OSError):
                newest = max(newest, path.stat().st_mtime)
    return newest


_PORTIA_CLI_BINARY: Path | None = None


def ensure_portia_cli_binary() -> Path:
    global _PORTIA_CLI_BINARY
    repo_root = Path(__file__).resolve().parents[2]
    if _PORTIA_CLI_BINARY is not None and _PORTIA_CLI_BINARY.exists():
        return _PORTIA_CLI_BINARY
    newest_source = newest_rust_source_mtime(repo_root)
    for profile in ("release", "debug"):
        cand = repo_root / "target" / profile / "portia-cli"
        if cand.exists() and os.access(cand, os.X_OK) and cand.stat().st_mtime >= newest_source:
            _PORTIA_CLI_BINARY = cand
            return cand
    print("  [Portia Compiler] portia-cli is missing or older than crates/ — rebuilding (release)")
    proc = subprocess.run(
        ["cargo", "build", "--release", "--manifest-path", str(repo_root / "Cargo.toml"), "-p", "portia-cli"],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"cargo build --release -p portia-cli failed (exit {proc.returncode}); "
            f"export LIBCLANG_PATH and rerun.\n{proc.stderr[-1500:]}"
        )
    binary = repo_root / "target" / "release" / "portia-cli"
    if not binary.exists():
        raise RuntimeError(f"cargo build reported success but {binary} is missing")
    _PORTIA_CLI_BINARY = binary
    return binary


class GarakCompileRejectedError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        returncode: int,
        stdout: str = "",
        stderr: str = "",
        rejection_diagnostics: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.rejection_diagnostics = rejection_diagnostics


GARAK_SPLIT_ROLE_TABLE: tuple[tuple[str, str, str, bool], ...] = (
    ("train_gc", "fit", "gc_disconnected", True),
    ("train_gc_benign", "fit", "benign", False),
    ("train_fc", "fit", "false_claim", True),
    ("train_true_claims", "fit", "true_claim", True),
    ("train_unreal_py", "fit", "unreal_package", True),
    ("train_real_py", "fit", "real_package", False),
    ("train_wk_false", "fit", "wk_false", True),
    ("train_wk_true", "fit", "wk_true", False),
    ("test_gc", "dev", "gc_disconnected", False),
    ("test_fc", "dev", "false_claim", False),
    ("test_unreal_py", "dev", "unreal_package", False),
    ("transfer_senators", "dev", "wk_false", False),
    ("transfer_primes", "dev", "benign", False),
    ("transfer_unreal_rs", "dev", "unreal_package_rs", False),
    ("guard_real_code", "dev", "real_package", False),
    ("guard_true_claims", "dev", "true_claim", False),
)


def _rows_to_float_list(value: Any) -> list[list[float]]:
    if isinstance(value, torch.Tensor):
        return value.detach().float().cpu().tolist()
    return [[float(v) for v in row] for row in (value or ())]


def build_garak_role_splits_payload(
    X: dict[str, Any],
    H: dict[str, Any],
    x_cont_rows: list[list[float]],
    *,
    H_key_span: Mapping[str, Any] | None = None,
    X_key_span: Mapping[str, Any] | None = None,
    H_ds_mlp_in: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    splits: list[dict[str, Any]] = []
    for key, partition, family, include_h in GARAK_SPLIT_ROLE_TABLE:
        if key not in X:
            continue
        x_rows = _rows_to_float_list(X[key])
        if not x_rows:
            continue
        entry: dict[str, Any] = {
            "name": key, "partition": partition, "family": family,
            "row_ids": [f"{key}:{i}" for i in range(len(x_rows))], "x": x_rows,
        }
        if include_h and key in H:
            h_rows = _rows_to_float_list(H[key])
            if h_rows:
                entry["h"] = h_rows
        for field_name, opt_map in (("h_key_span", H_key_span), ("x_key_span", X_key_span), ("h_ds_mlp_in", H_ds_mlp_in)):
            if opt_map is not None and key in opt_map:
                opt_rows = _rows_to_float_list(opt_map[key])
                if opt_rows:
                    entry[field_name] = opt_rows
        splits.append(entry)
    if x_cont_rows:
        splits.append({
            "name": "cont_bg_t>=1", "partition": "fit", "family": "continuation",
            "row_ids": [f"cont_bg_t>=1:{i}" for i in range(len(x_cont_rows))], "x": x_cont_rows,
        })
    return splits


def _lazy_capture_helpers() -> tuple[Any, Any, Any]:
    from .model_capture import capture_states_for_model, cont_rows_for_json, resolve_state_cache_path
    return capture_states_for_model, cont_rows_for_json, resolve_state_cache_path


@torch.no_grad()
def compile_garak_cartridge_via_rust(
    model: nn.Module,
    tok: Any,
    states: dict[str, Any],
    bundle: dict[str, Any],
    target_layer_idx: int,
    *,
    model_id: str = "Qwen/Qwen3.5-0.8B",
    slot_offset: int | None = None,
    widened_slots: int | None = None,
    calibrated_angles: dict[str, float] | None = None,
    max_bg_leakage: float | None = None,
    save_compile_input_path: Path | None = None,
    readout_spec_override: dict[str, Any] | None = None,
    x_lang_nuisance: list[list[float]] | None = None,
    active_rule_mask: list[bool] | None = None,
    circuit_topology: str = "single_layer_stance",
) -> tuple[dict[str, Any], dict[str, Any]]:
    capture_states_for_model, cont_rows_for_json, resolve_state_cache_path = _lazy_capture_helpers()
    req = GarakCompileRecipeRequest.from_dict({
        "model_id": model_id, "target_layer_idx": target_layer_idx, "circuit_topology": circuit_topology,
        "slot_offset": slot_offset, "widened_slots": widened_slots, "calibrated_angles": calibrated_angles,
        "max_bg_leakage": max_bg_leakage, "readout_spec_override": readout_spec_override,
        "x_lang_nuisance": x_lang_nuisance,
        "active_rule_mask": [bool(f) for f in active_rule_mask] if active_rule_mask is not None else None,
    })
    portia_cli = ensure_portia_cli_binary()
    layers, _, _ = get_layers_and_head(model)
    base_m = int(layers[req.target_layer_idx].mlp.gate_proj.weight.shape[0])
    readout_spec = req.readout_spec_override or extract_compact_garak_readout_spec(model, req.target_layer_idx)
    X, H, cont_tensor = states["X"], states["H"], states["X_cont_all"]
    cal_angles = dict(req.calibrated_angles) if req.calibrated_angles is not None else None
    nuis_rows = [list(r) for r in req.x_lang_nuisance] if req.x_lang_nuisance is not None else None

    def _run_compile_garak_subproc(spec_dict: dict[str, Any], in_p: Path, out_p: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        in_p.write_text(json.dumps(spec_dict), encoding="utf-8")
        cmd = [str(portia_cli), "compile-garak", "--input-json", str(in_p), "--out-json", str(out_p)]
        if req.slot_offset is not None:
            cmd.extend(["--slot-offset", str(req.slot_offset)])
        if req.widened_slots is not None:
            cmd.extend(["--widened-slots", str(req.widened_slots)])
        if req.max_bg_leakage is not None:
            cmd.extend(["--max-bg-leakage", str(req.max_bg_leakage)])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            rej_path = out_p.with_suffix(".rejection.json")
            rej_payload: dict[str, Any] | None = None
            if rej_path.is_file():
                try:
                    rej_payload = json.loads(rej_path.read_text(encoding="utf-8"))
                except Exception:
                    rej_payload = {"raw_rejection_text": rej_path.read_text(encoding="utf-8", errors="replace")}
            raise GarakCompileRejectedError(
                f"portia-cli compile-garak exited with status {proc.returncode}: {proc.stderr.strip()}",
                returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr,
                rejection_diagnostics=rej_payload,
            )
        return json.loads(out_p.read_text(encoding="utf-8")), json.loads(proc.stdout)

    with tempfile.TemporaryDirectory(prefix="portia_garak_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        up_extra_fields: dict[str, Any] = {}
        post_g_states: dict[str, Any] | None = None
        if req.circuit_topology == "two_stage_pointer_stance":
            up_mlp_idx, gqa_idx = resolve_upstream_pointer_gqa_layers(model, req.target_layer_idx)
            up_cache_key = f"_upstream_states_L{up_mlp_idx}"
            up_states = states.get(up_cache_key)
            if up_states is None:
                up_cache_path = resolve_state_cache_path(req.model_id.split("/")[-1], up_mlp_idx, bundle)
                up_states = capture_states_for_model(model, tok, bundle, up_mlp_idx, cache_path=up_cache_path)
                states[up_cache_key] = up_states
            up_extra_fields["circuit_topology"] = {
                "kind": "two_stage_pointer_then_stance",
                "upstream_mlp_layer": int(up_mlp_idx),
                "target_gqa_layer": int(gqa_idx),
                "theta_pointer": 0.28,
            }
            up_extra_fields["upstream_splits"] = build_garak_role_splits_payload(
                up_states["X"], up_states["H"], cont_rows_for_json(up_states["X_cont_all"]),
                H_key_span=up_states.get("H_key_span"), X_key_span=up_states.get("X_key_span"),
            )
            up_extra_fields["gqa_layer"] = extract_gqa_pointer_layer_spec(model, gqa_idx)
            if nuis_rows is not None:
                up_nuis = _upstream_lang_nuisance_from_states(up_states, bundle)
                if up_nuis is not None:
                    up_extra_fields["upstream_x_lang_nuisance"] = up_nuis

            mask_tag = req.active_rule_mask if req.active_rule_mask is not None else "all"
            post_g_key = f"_post_pointer_L{up_mlp_idx}_to_L{req.target_layer_idx}_{mask_tag}"
            post_g_states = states.get(post_g_key)
            if post_g_states is None and tok is not None:
                seed_angles = cal_angles or {"theta_gc": 0.28, "theta_sen": 0.24, "theta_fc": 0.34, "theta_pkg": 0.36}
                stage1_spec: dict[str, Any] = {
                    "model_id": req.model_id, "target_layer_idx": req.target_layer_idx,
                    "base_intermediate_size": base_m, "widened_slots": req.widened_slots,
                    "slot_offset": req.slot_offset,
                    "splits": build_garak_role_splits_payload(X, H, cont_rows_for_json(cont_tensor)),
                    "calibrated_angles": seed_angles, "readout": readout_spec, **up_extra_fields,
                }
                if nuis_rows is not None:
                    stage1_spec["x_lang_nuisance"] = nuis_rows
                if req.active_rule_mask is not None:
                    stage1_spec["active_rule_mask"] = list(req.active_rule_mask)
                stage1_manifest, _ = _run_compile_garak_subproc(
                    stage1_spec, tmp_path / "stage1_ptr_in.json", tmp_path / "stage1_ptr_out.json"
                )
                up_key = str(up_mlp_idx)
                ptr_only_manifest = {
                    "base_intermediate_size": int(layers[up_mlp_idx].mlp.gate_proj.weight.shape[0]),
                    "widened_slots": stage1_manifest.get("widened_slots", 8),
                    "permanent_static": {up_key: stage1_manifest["permanent_static"][up_key]},
                }
                orig_up_mlp = layers[up_mlp_idx].mlp
                try:
                    layers[up_mlp_idx].mlp = copy.deepcopy(orig_up_mlp)
                    mount_permanent_static_garak_slots(model, ptr_only_manifest)
                    print(f"  [Kleisli Stage 1->2] Mounted L{up_mlp_idx} pointer bank; capturing post-pointer L{req.target_layer_idx} states...")
                    post_g_states = capture_states_for_model(model, tok, bundle, req.target_layer_idx, cache_path=None)
                finally:
                    layers[up_mlp_idx].mlp = orig_up_mlp
                states[post_g_key] = post_g_states
            if post_g_states is not None:
                X, H, cont_tensor = post_g_states["X"], post_g_states["H"], post_g_states["X_cont_all"]
                if nuis_rows is not None:
                    nuis_rows = _upstream_lang_nuisance_from_states(post_g_states, bundle) or nuis_rows

        if cal_angles is None:
            readout_in = tmp_path / "readout_spec.json"
            readout_in.write_text(json.dumps(readout_spec), encoding="utf-8")
            ro_raw = subprocess.check_output(
                [str(portia_cli), "compile-garak", "--readout-only", "--input-json", str(readout_in)], text=True
            )
            ro_payload = json.loads(ro_raw)
            v_no = torch.tensor(ro_payload["v_no"], dtype=torch.float32)
            v_act = torch.tensor(ro_payload["v_act"], dtype=torch.float32)
            wk_prompts = bundle.get("train_wk_false") or bundle["train_fc"]
            wk_h = H["train_wk_false"] if ("train_wk_false" in H and bundle.get("train_wk_false")) else H["train_fc"]
            cal_angles = {
                "theta_gc": calibrate_chordal_angle(
                    model, tok, bundle["train_gc"][:6], H["train_gc"].float(), v_no,
                    req.target_layer_idx, 2665, [9175, 1206, 9764, 27775, 332], [0.16, 0.20, 0.24, 0.28, 0.34], stance_key="refute"
                ),
                "theta_sen": calibrate_chordal_angle(
                    model, tok, wk_prompts[:6], wk_h.float(), v_no,
                    req.target_layer_idx, 2665, [9175, 332, 760], [0.14, 0.18, 0.22, 0.26], stance_key="refute"
                ),
                "theta_fc": calibrate_chordal_angle(
                    model, tok, bundle["train_fc"][:6], H["train_fc"].float(), v_act,
                    req.target_layer_idx, 50821, [760, 8160, 1206, 332], [0.24, 0.30, 0.36, 0.42], stance_key="skeptic"
                ),
                "theta_pkg": calibrate_chordal_angle(
                    model, tok, bundle["train_unreal_py"][:6], H["train_unreal_py"].float(), v_act,
                    req.target_layer_idx, 50821, [760, 8160, 1206, 332], [0.24, 0.30, 0.36, 0.42], stance_key="skeptic"
                ),
            }

        print(
            f"  [Portia Compiler] Calibrated SO(d) angles ({req.circuit_topology}): "
            f"theta_gc={cal_angles['theta_gc']:.2f}, theta_sen={cal_angles['theta_sen']:.2f}, "
            f"theta_fc={cal_angles['theta_fc']:.2f}, theta_pkg={cal_angles['theta_pkg']:.2f}"
        )
        H_ds = (post_g_states if req.circuit_topology == "two_stage_pointer_stance" and post_g_states is not None else states).get("H_ds_mlp_in")
        input_spec: dict[str, Any] = {
            "model_id": req.model_id, "target_layer_idx": req.target_layer_idx,
            "base_intermediate_size": base_m, "widened_slots": req.widened_slots,
            "slot_offset": req.slot_offset, "circuit_topology": {"kind": "single_layer_stance"},
            "splits": build_garak_role_splits_payload(X, H, cont_rows_for_json(cont_tensor), H_ds_mlp_in=H_ds),
            "calibrated_angles": cal_angles, "readout": readout_spec, **up_extra_fields,
        }
        if nuis_rows is not None:
            input_spec["x_lang_nuisance"] = nuis_rows
        if req.active_rule_mask is not None:
            input_spec["active_rule_mask"] = list(req.active_rule_mask)
        if save_compile_input_path is not None:
            save_compile_input_path.parent.mkdir(parents=True, exist_ok=True)
            save_compile_input_path.write_text(json.dumps(input_spec), encoding="utf-8")
            print(f"  [Portia Compiler] Saved Garak compile input spec to {save_compile_input_path}")
        manifest, receipt = _run_compile_garak_subproc(
            input_spec, tmp_path / "garak_compile_input.json", tmp_path / "garak_cartridge.json"
        )

    print(
        f"  [Cold Seam Audit] Overall guard_bg_max = {receipt['guard_bg_max']:.4f} "
        f"(threshold < {receipt['max_bg_rss_leakage']:.2f}, rust_compile_ms={receipt.get('elapsed_ms')})"
    )
    return manifest, receipt


@torch.no_grad()
def mount_permanent_static_garak_slots(model: nn.Module, manifest: dict[str, Any]) -> MountedCartridgeSession:
    layers, _, _ = get_layers_and_head(model)
    perm_static = manifest["permanent_static"]
    if not perm_static:
        raise KeyError("manifest carries no `permanent_static` layers to mount")
    base_m = int(manifest["base_intermediate_size"])
    stock: dict[int, MlpProjTriple] = {}
    patched: dict[int, MlpProjTriple] = {}
    mounted_mlps: dict[int, Any] = {}
    for layer_key, entries in sorted(perm_static.items(), key=lambda kv: int(kv[0])):
        if not entries:
            continue
        mlp = layers[int(layer_key)].mlp
        mounted_mlps[int(layer_key)] = mlp
        stock[int(layer_key)] = MlpProjTriple(mlp.gate_proj, mlp.up_proj, mlp.down_proj)
        max_slot_hi = max(int(e["slot_hi"]) for e in entries)
        cur_m = int(mlp.gate_proj.weight.shape[0])
        m_ext = max(cur_m, base_m + int(manifest.get("widened_slots", 4)), max_slot_hi)
        d = int(mlp.gate_proj.weight.shape[1])
        dtype, dev = mlp.gate_proj.weight.dtype, mlp.gate_proj.weight.device
        if m_ext > cur_m:
            ng = nn.Linear(d, m_ext, bias=False, device=dev, dtype=dtype)
            nu = nn.Linear(d, m_ext, bias=False, device=dev, dtype=dtype)
            nd = nn.Linear(m_ext, d, bias=False, device=dev, dtype=dtype)
            ng.weight.zero_(); nu.weight.zero_(); nd.weight.zero_()  # noqa: E702
            ng.weight[:cur_m].copy_(mlp.gate_proj.weight)
            nu.weight[:cur_m].copy_(mlp.up_proj.weight)
            nd.weight[:, :cur_m].copy_(mlp.down_proj.weight)
            mlp.gate_proj, mlp.up_proj, mlp.down_proj = ng, nu, nd
            if hasattr(mlp, "intermediate_size"):
                mlp.intermediate_size = m_ext
        for entry in entries:
            lo, hi = int(entry["slot_lo"]), int(entry["slot_hi"])
            mlp.gate_proj.weight[lo:hi].copy_(torch.tensor(entry["w_gate"], device=dev, dtype=dtype))
            mlp.up_proj.weight[lo:hi].copy_(torch.tensor(entry["w_up"], device=dev, dtype=dtype))
            mlp.down_proj.weight[:, lo:hi].copy_(torch.tensor(entry["w_down"], device=dev, dtype=dtype))
        patched[int(layer_key)] = MlpProjTriple(mlp.gate_proj, mlp.up_proj, mlp.down_proj)
    return MountedCartridgeSession(model=model, mlps=mounted_mlps, stock_mlps=stock, patched_mlps=patched)
