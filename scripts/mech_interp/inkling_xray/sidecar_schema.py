"""Typed schema validator and loader for `portia-inkling-visit48-v1` `.safetensors` sidecars (`ADR-03`)."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

PORTIA_INKLING_VISIT48_SCHEMA_V1: str = "portia-inkling-visit48-v1"

REQUIRED_VISIT48_TENSOR_NAMES: tuple[str, ...] = (
    "hidden_48",
    "z_pre_mlp_48",
    "coda_top_logits",
    "coda_top_ids",
    "dla_attn_48",
    "dla_mlp_48",
    "atp_visit_48",
    "msg_gate_norms",
    "router_topk_idx",
    "router_tau8_48",
    "block_alpha",
    "l23_clause_attn",
)


@dataclass(frozen=True, slots=True)
class Visit48SidecarBundle:
    schema_version: str
    model_id: str
    token_ids: tuple[int, ...]
    token_pieces: tuple[str, ...]
    visit_steps: tuple[int, ...]
    tensors: dict[str, Any]


def load_visit48_sidecar(path: Path | str) -> Visit48SidecarBundle:
    """Load and validate a `portia-inkling-visit48-v1` `.safetensors` sidecar bundle."""
    from safetensors import safe_open

    sidecar_path = Path(path)
    if not sidecar_path.is_file():
        raise FileNotFoundError(f"Visit48 sidecar file not found: {sidecar_path}")

    tensors: dict[str, Any] = {}
    with safe_open(str(sidecar_path), framework="pt", device="cpu") as reader:
        meta = dict(reader.metadata() or {})
        for key in reader.keys():
            tensors[key] = reader.get_tensor(key)

    schema_ver = str(meta.get("schema_version", ""))
    if schema_ver != PORTIA_INKLING_VISIT48_SCHEMA_V1:
        raise ValueError(
            f"Unsupported visit48 sidecar schema_version {schema_ver!r}; expected {PORTIA_INKLING_VISIT48_SCHEMA_V1!r}"
        )

    missing = [name for name in REQUIRED_VISIT48_TENSOR_NAMES if name not in tensors]
    if missing:
        raise ValueError(f"Visit48 sidecar missing required tensors: {missing}")

    token_ids = tuple(int(x) for x in json.loads(meta.get("token_ids_json", "[]")))
    token_pieces = tuple(str(x) for x in json.loads(meta.get("token_pieces_json", "[]")))
    visit_steps = tuple(int(x) for x in json.loads(meta.get("visit_steps_json", "[]")))
    model_id = str(meta.get("model_id", "thinkingmachines/Inkling-2-Mini"))

    n_visits = len(visit_steps)
    n_toks = len(token_ids)
    if len(token_pieces) != n_toks:
        raise ValueError(f"token_pieces length ({len(token_pieces)}) != token_ids length ({n_toks})")
    if tuple(tensors["hidden_48"].shape[:2]) != (n_visits, n_toks):
        raise ValueError(
            f"hidden_48 shape {tuple(tensors['hidden_48'].shape)} inconsistent with ({n_visits}, {n_toks}, D)"
        )
    if tuple(tensors["z_pre_mlp_48"].shape) != tuple(tensors["hidden_48"].shape):
        raise ValueError("z_pre_mlp_48 shape must match hidden_48")
    for two_d in ("dla_attn_48", "dla_mlp_48", "atp_visit_48"):
        if tuple(tensors[two_d].shape) != (n_visits, n_toks):
            raise ValueError(f"{two_d} shape {tuple(tensors[two_d].shape)} != ({n_visits}, {n_toks})")
    if tuple(tensors["msg_gate_norms"].shape) != (n_visits, n_toks, 4):
        raise ValueError(f"msg_gate_norms shape {tuple(tensors['msg_gate_norms'].shape)} != ({n_visits}, {n_toks}, 4)")
    if tuple(tensors["block_alpha"].shape) != (n_visits, n_toks, 5):
        raise ValueError(f"block_alpha shape {tuple(tensors['block_alpha'].shape)} != ({n_visits}, {n_toks}, 5)")
    if tuple(tensors["l23_clause_attn"].shape[1:]) != (n_toks, n_toks + 1):
        raise ValueError(
            f"l23_clause_attn shape {tuple(tensors['l23_clause_attn'].shape)} must end with ({n_toks}, {n_toks + 1})"
        )

    return Visit48SidecarBundle(
        schema_version=schema_ver,
        model_id=model_id,
        token_ids=token_ids,
        token_pieces=token_pieces,
        visit_steps=visit_steps,
        tensors=tensors,
    )
