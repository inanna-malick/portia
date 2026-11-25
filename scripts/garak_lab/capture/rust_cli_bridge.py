"""Rust `portia-cli` binary resolver, rejection error type, split role table, and static `MountedCartridgeSession` mounting."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from worker_common.checkpoint import newest_rust_source_mtime, resolve_portia_cli_binary
from .boundary_specs import MlpProjTriple, MountedCartridgeSession
from .epistemic_readout import get_layers_and_head

_PORTIA_CLI_BINARY: Path | None = None


def ensure_portia_cli_binary() -> Path:
    global _PORTIA_CLI_BINARY
    if _PORTIA_CLI_BINARY is not None and _PORTIA_CLI_BINARY.is_file():
        return _PORTIA_CLI_BINARY
    repo_root = Path(__file__).resolve().parents[3]
    binary = resolve_portia_cli_binary(repo_root=repo_root, rebuild_if_stale=True)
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
