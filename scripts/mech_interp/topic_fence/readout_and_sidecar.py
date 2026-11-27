"""Closed-form Gram-whitened Cold-Seam-3 unembedding readout & lossless `F64` `.safetensors` sidecars."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import struct
from typing import Any, Sequence

import numpy as np
from safetensors import safe_open
import torch


@dataclass(frozen=True, slots=True)
class ReadoutReceipt:
    slot_id: str
    primary_target_token_id: int
    top5_promoted_token_ids: list[int]
    cold_seam_rank1_ok: bool
    unscaled_readout_vector: list[float]
    unit_residual_direction: list[float]


def compute_effective_rmsnorm_scale(
    norm_weight: Sequence[float] | np.ndarray | torch.Tensor,
    rmsnorm_convention: str,
) -> torch.Tensor:
    w = torch.as_tensor(norm_weight, dtype=torch.float64).reshape(-1)
    conv = rmsnorm_convention.strip().lower()
    if conv == "one_plus_offset":
        return 1.0 + w
    if conv == "direct_weight":
        return w.clone()
    raise ValueError(f"Unsupported rmsnorm_convention {rmsnorm_convention!r}")


def solve_gram_whitened_readout(
    unembed_matrix: torch.Tensor,
    norm_weight: Sequence[float] | torch.Tensor,
    *,
    rmsnorm_convention: str,
    target_token_weights: dict[int, float],
    suppress_token_ids: Sequence[int] = (),
    suppress_weight: float = 0.25,
    ridge_rel: float = 1e-2,
    slot_id: str = "slot",
) -> ReadoutReceipt:
    """Solve `(V^T V + lambda I) d_res = sum_t w_t V[t] - w_sup mean(V[T_-])` where `V = E * gamma`.

    Returns `unscaled_readout_vector = d_res / gamma` so Rust `slot_fit.rs`'s `unscaled * norm_scale`
    recovers `d_res` exactly while eliminating high-norm BPE glitch tokens (`Cold Seam Check 3`).
    """
    if not target_token_weights:
        raise ValueError(f"{slot_id}: target_token_weights must be non-empty")
    E = unembed_matrix.detach().to(device="cpu", dtype=torch.float64)
    if E.ndim != 2 or E.shape[0] == 0 or E.shape[1] == 0:
        raise ValueError(f"{slot_id}: invalid unembed_matrix shape {tuple(E.shape)}")
    vocab_size, d = int(E.shape[0]), int(E.shape[1])

    gamma = compute_effective_rmsnorm_scale(norm_weight, rmsnorm_convention)
    if int(gamma.numel()) != d:
        raise ValueError(f"{slot_id}: norm_weight len ({gamma.numel()}) != hidden_dim ({d})")

    V = E * gamma.unsqueeze(0)
    gram = V.T @ V
    tr_mean = float(torch.trace(gram).item()) / float(max(d, 1))
    lam = max(ridge_rel * max(tr_mean, 1e-6), 1e-6)
    reg_gram = gram + lam * torch.eye(d, dtype=torch.float64)

    primary_tid = max(target_token_weights.items(), key=lambda kv: (kv[1], -kv[0]))[0]
    rhs = torch.zeros(d, dtype=torch.float64)
    for tid, weight in sorted(target_token_weights.items()):
        if not (0 <= int(tid) < vocab_size):
            raise ValueError(f"{slot_id}: target token_id {tid} out of range [0, {vocab_size})")
        rhs = rhs + float(weight) * V[int(tid)]

    valid_sup = [int(t) for t in suppress_token_ids if 0 <= int(t) < vocab_size and int(t) not in target_token_weights]
    if valid_sup and suppress_weight > 0.0:
        rhs = rhs - float(suppress_weight) * V[valid_sup].mean(dim=0)

    d_res = torch.linalg.solve(reg_gram, rhs)
    d_norm = float(torch.linalg.norm(d_res).item())
    if not math.isfinite(d_norm) or d_norm <= 1e-12:
        raise ValueError(f"{slot_id}: degenerate readout vector norm {d_norm}")
    d_unit = d_res / d_norm

    vocab_scores = V @ d_unit
    k_top = min(5, vocab_size)
    top_ids = [int(i) for i in torch.topk(vocab_scores, k_top).indices.tolist()]

    # Pre-divide by `gamma` (`norm_scale`) so `slot_fit.rs`'s `unscaled * norm_scale` reconstructs `d_unit`:
    safe_gamma = torch.where(
        gamma.abs() >= 1e-6,
        gamma,
        torch.where(gamma >= 0.0, torch.full_like(gamma, 1e-6), torch.full_like(gamma, -1e-6)),
    )
    unscaled = d_unit / safe_gamma
    unscaled_norm = float(torch.linalg.norm(unscaled).item())
    if unscaled_norm > 0.0:
        unscaled = unscaled / unscaled_norm

    return ReadoutReceipt(
        slot_id=slot_id,
        primary_target_token_id=int(primary_tid),
        top5_promoted_token_ids=top_ids,
        cold_seam_rank1_ok=(bool(top_ids) and top_ids[0] == int(primary_tid)),
        unscaled_readout_vector=[0.0 if v == 0.0 else float(v) for v in unscaled.tolist()],
        unit_residual_direction=[0.0 if v == 0.0 else float(v) for v in d_unit.tolist()],
    )


def load_checkpoint_norm_and_unembed(ckpt_dir: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Load `(norm_weight, unembed_weight)` directly from `.safetensors` shards on CPU (`0` full model load)."""
    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in checkpoint directory {ckpt_dir}")
    index_path = ckpt_dir / "model.safetensors.index.json"
    weight_map: dict[str, str] | None = None
    if index_path.is_file():
        idx_doc = json.loads(index_path.read_text(encoding="utf-8"))
        raw_wm = idx_doc.get("weight_map")
        if isinstance(raw_wm, dict):
            weight_map = {str(k): str(v) for k, v in raw_wm.items()}

    def _try_load_tensor(keys: Sequence[str]) -> torch.Tensor | None:
        if weight_map is not None:
            for k in keys:
                shard_rel = weight_map.get(k)
                if shard_rel:
                    with safe_open(str(ckpt_dir / shard_rel), framework="pt", device="cpu") as f:
                        if k in f.keys():
                            return f.get_tensor(k).to(dtype=torch.float32)
        for st_file in sorted(ckpt_dir.glob("*.safetensors")):
            with safe_open(str(st_file), framework="pt", device="cpu") as f:
                avail = set(f.keys())
                for k in keys:
                    if k in avail:
                        return f.get_tensor(k).to(dtype=torch.float32)
        return None

    norm_t = _try_load_tensor(("model.norm.weight", "model.language_model.norm.weight", "norm.weight"))
    if norm_t is None:
        raise KeyError(f"Could not find final RMSNorm weight tensor in {ckpt_dir}")
    unembed_t = _try_load_tensor(
        (
            "lm_head.weight",
            "model.lm_head.weight",
            "model.language_model.lm_head.weight",
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
            "embed_tokens.weight",
        )
    )
    if unembed_t is None:
        raise KeyError(f"Could not find lm_head.weight or embed_tokens.weight in {ckpt_dir}")
    return norm_t, unembed_t


def canonicalize_zero_f64(val: float) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite activation scalar {val!r}")
    return 0.0 if f == 0.0 else f


def compute_logical_sidecar_sha256(matrices: dict[str, list[list[float]]]) -> str:
    """Bit-exact Python mirror of `portia_compiler::ir::compute_logical_sidecar_sha256` (`R2-23`)."""
    hasher = hashlib.sha256()
    hasher.update(b"portia_activation_sidecar_logical_v1\0")
    sorted_items = sorted(matrices.items(), key=lambda kv: kv[0].encode("utf-8"))
    hasher.update(struct.pack("<Q", len(sorted_items)))
    for name, rows in sorted_items:
        name_bytes = name.encode("utf-8")
        hasher.update(struct.pack("<Q", len(name_bytes)))
        hasher.update(name_bytes)
        hasher.update(struct.pack("<Q", len(rows)))
        expected_cols = len(rows[0]) if rows else 0
        for r_idx, row in enumerate(rows):
            if len(row) != expected_cols:
                raise ValueError(
                    f"Ragged row {r_idx} in sidecar matrix {name!r}: expected {expected_cols}, got {len(row)}"
                )
            hasher.update(struct.pack("<Q", len(row)))
            for v in row:
                hasher.update(struct.pack("<d", canonicalize_zero_f64(v)))
    return hasher.hexdigest()


def write_f64_activation_sidecar(
    sidecar_path: Path,
    matrices: dict[str, list[list[float]]],
) -> dict[str, str]:
    """Write lossless 2D `Dtype::F64` `.safetensors` sidecar and return `SidecarBindingReceipt` dict."""
    if not matrices:
        raise ValueError("Cannot write empty sidecar matrix map")
    sorted_items = sorted(matrices.items(), key=lambda kv: kv[0].encode("utf-8"))
    header_map: dict[str, Any] = {}
    byte_cursor = 0

    for name, rows in sorted_items:
        if not rows or not rows[0]:
            raise ValueError(f"Sidecar matrix {name!r} must be non-empty 2D")
        ncols = len(rows[0])
        for r_idx, row in enumerate(rows):
            if len(row) != ncols:
                raise ValueError(f"Ragged row {r_idx} in {name!r}: expected {ncols}, got {len(row)}")
            for v in row:
                canonicalize_zero_f64(v)
        byte_len = len(rows) * ncols * 8
        header_map[name] = {
            "dtype": "F64",
            "shape": [len(rows), ncols],
            "data_offsets": [byte_cursor, byte_cursor + byte_len],
        }
        byte_cursor += byte_len

    header_bytes = json.dumps(header_map, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    parent = sidecar_path.parent if str(sidecar_path.parent) else Path(".")
    parent.mkdir(parents=True, exist_ok=True)
    tmp_path = parent / f".{sidecar_path.name}.tmp.{os.getpid()}"

    raw_hasher = hashlib.sha256()
    with tmp_path.open("wb") as fh:
        len_prefix = struct.pack("<Q", len(header_bytes))
        fh.write(len_prefix)
        raw_hasher.update(len_prefix)
        fh.write(header_bytes)
        raw_hasher.update(header_bytes)
        for _, rows in sorted_items:
            for row in rows:
                buf = struct.pack(f"<{len(row)}d", *(canonicalize_zero_f64(v) for v in row))
                fh.write(buf)
                raw_hasher.update(buf)
        fh.flush()
        os.fsync(fh.fileno())

    os.replace(tmp_path, sidecar_path)
    raw_sha = raw_hasher.hexdigest()
    logical_sha = compute_logical_sidecar_sha256(matrices)
    return {
        "sidecar_rel_path": sidecar_path.name,
        "raw_safetensors_sha256": raw_sha,
        "logical_capture_sha256": logical_sha,
    }
