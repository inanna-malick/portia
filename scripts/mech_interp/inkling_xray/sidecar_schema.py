"""Typed schema validator and loader for `portia-inkling-visit48-v1` `.safetensors` sidecars (`ADR-03`)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

PORTIA_INKLING_VISIT48_SCHEMA_V1: str = "portia-inkling-visit48-v1"


@dataclass(frozen=True, slots=True)
class Visit48SidecarBundle:
    schema_version: str
    model_id: str
    token_ids: tuple[int, ...]
    token_pieces: tuple[str, ...]
    visit_steps: tuple[int, ...]
    tensors: dict[str, Any]


def load_visit48_sidecar(path: Path) -> Visit48SidecarBundle:
    """Load and validate a `portia-inkling-visit48-v1` `.safetensors` sidecar bundle."""
    raise NotImplementedError("@scaffold: Station 4")
