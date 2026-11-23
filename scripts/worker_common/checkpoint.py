"""Shared local-first HuggingFace checkpoint resolution helpers."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class CheckpointLoadSpec:
    requested_model: str
    resolved_dir: Path
    checkpoint_sha256: str
    tokenizer_sha256: str
    dtype_name: str


def resolve_local_or_hf_checkpoint(
    model_path: str,
    *,
    allow_remote_download: bool = True,
) -> CheckpointLoadSpec:
    """Resolve `model_path` against local directories or the HF cache with digest provenance."""
    raise NotImplementedError("@scaffold: Station 4")
