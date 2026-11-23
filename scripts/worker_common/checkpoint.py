"""Shared local-first HuggingFace checkpoint resolution helpers."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from typing import Any

from qwen_worker.checkpoint import (
    _resolve_hf_hub_cache_root,
    _resolve_hf_repo_cache,
    _resolve_startup_load_dtype,
)


@dataclass(frozen=True, slots=True)
class CheckpointLoadSpec:
    requested_model: str
    resolved_dir: Path
    checkpoint_sha256: str
    tokenizer_sha256: str
    dtype_name: str


def _hash_file_bounded(path: Path, max_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        remaining = max_bytes
        while remaining > 0:
            chunk = fh.read(min(65536, remaining))
            if not chunk:
                break
            h.update(chunk)
            remaining -= len(chunk)
    h.update(f":{path.stat().st_size}".encode("ascii"))
    return h.hexdigest()


def _compute_dir_digests(resolved_dir: Path) -> tuple[str, str]:
    ckpt_hasher = hashlib.sha256()
    found_ckpt = False
    for name in ("config.json", "model.safetensors.index.json", "model.safetensors"):
        cand = resolved_dir / name
        if cand.is_file():
            ckpt_hasher.update(name.encode("utf-8"))
            ckpt_hasher.update(_hash_file_bounded(cand).encode("ascii"))
            found_ckpt = True
    if not found_ckpt:
        for shard in sorted(resolved_dir.glob("*.safetensors")):
            ckpt_hasher.update(shard.name.encode("utf-8"))
            ckpt_hasher.update(_hash_file_bounded(shard, max_bytes=65536).encode("ascii"))
            found_ckpt = True
    ckpt_sha = ckpt_hasher.hexdigest() if found_ckpt else ""

    tok_hasher = hashlib.sha256()
    found_tok = False
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        cand = resolved_dir / name
        if cand.is_file():
            tok_hasher.update(name.encode("utf-8"))
            tok_hasher.update(_hash_file_bounded(cand).encode("ascii"))
            found_tok = True
    tok_sha = tok_hasher.hexdigest() if found_tok else ""
    return ckpt_sha, tok_sha


def _dtype_canonical_name(raw_dtype: str | None = None) -> str:
    import torch

    dt = _resolve_startup_load_dtype(torch, raw_dtype)
    if dt == torch.bfloat16:
        return "bfloat16"
    if dt == torch.float16:
        return "float16"
    return "float32"


def resolve_local_or_hf_checkpoint(
    model_path: str,
    *,
    allow_remote_download: bool = True,
    raw_dtype: str | None = None,
) -> CheckpointLoadSpec:
    """Resolve `model_path` against local directories or the HF cache with digest provenance."""
    requested = model_path.strip()
    if not requested:
        raise ValueError("model_path must be non-empty")
    dtype_name = _dtype_canonical_name(raw_dtype if raw_dtype is not None else os.environ.get("PORTIA_DTYPE"))

    cand = Path(requested)
    resolved_str: str | None = None
    if cand.exists():
        if (cand / "snapshots").is_dir():
            resolved_str = _resolve_hf_repo_cache(cand)
        elif cand.name == "snapshots" and cand.is_dir():
            resolved_str = _resolve_hf_repo_cache(cand.parent)
        elif cand.is_dir():
            resolved_str = str(cand.resolve())
        elif cand.is_file():
            resolved_str = str(cand.parent.resolve())
    else:
        hub = _resolve_hf_hub_cache_root()
        repo_dir_name = requested if requested.startswith("models--") else "models--" + requested.replace("/", "--")
        repo_dir = hub / repo_dir_name
        resolved_str = _resolve_hf_repo_cache(repo_dir)
        if resolved_str is None and (repo_dir / "snapshots").is_dir():
            snaps = sorted(p for p in (repo_dir / "snapshots").iterdir() if p.is_dir())
            if snaps:
                resolved_str = str(snaps[-1].resolve())

    if resolved_str is None:
        if not allow_remote_download:
            raise FileNotFoundError(f"Checkpoint {requested!r} not found in local paths or HuggingFace cache")
        from transformers.utils.hub import cached_file

        cfg_path = cached_file(requested, "config.json", local_files_only=False)
        if cfg_path is None:
            raise FileNotFoundError(f"Unable to resolve config.json for {requested!r}")
        resolved_str = str(Path(cfg_path).resolve().parent)

    resolved_dir = Path(resolved_str)
    ckpt_sha, tok_sha = _compute_dir_digests(resolved_dir)
    return CheckpointLoadSpec(
        requested_model=requested,
        resolved_dir=resolved_dir,
        checkpoint_sha256=ckpt_sha,
        tokenizer_sha256=tok_sha,
        dtype_name=dtype_name,
    )


def unwrap_inkling_text_model(model: Any) -> Any:
    """Resolve `Inkling2LoopTextModel` across `Inkling2LoopForCausalLM` and VLM wrappers."""
    inner = getattr(model, "model", model)
    lm = getattr(inner, "language_model", None)
    if lm is not None:
        return lm
    return inner
