"""Streaming `48`-visit `portia-inkling-visit48-v1` `.safetensors` sidecar exporter (`ADR-03`, `ADR-10`)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

PORTIA_INKLING_VISIT48_SCHEMA_V1: str = "portia-inkling-visit48-v1"


def capture_visit48_safetensors(
    engine: Any,
    output_safetensors_path: Path,
    *,
    site_steps: list[int] | None = None,
    spans: list[dict[str, Any]] | None = None,
    top_k_coda_logits: int = 16,
    kv_slot: str = "default",
) -> dict[str, Any]:
    """Capture `48`-visit hidden states, router top-k indices/weights, MessageGate values, and BlockAttnRes weights to `output_safetensors_path`."""
    raise NotImplementedError("@scaffold: Station 4")
