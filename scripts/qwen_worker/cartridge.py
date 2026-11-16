"""Cartridge bank canonicalization, identity checks, and tensor bounds validation."""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SIMPLE_BANKS = {"Base": "Base", "OrientTrunk": "OrientTrunk"}
_CANONICAL_MODES = ("PROBE", "READ", "ASK", "WRITE", "RESULT", "ABSTAIN")
_PREFILL_BANKS = {"Schema": "Prefill:Schema", "User": "Prefill:User", "ToolObs": "Prefill:ToolObs"}
_MAX_WIRE_LAYER_INDEX = 1024


def _is_canonical_layer_key(raw: Any) -> bool:
    """Match Rust `portia_compiler::wire::layer::parse_canonical_layer_key` (`"0"` or `[1-9][0-9]*` in `0..1024`)."""
    if not isinstance(raw, str) or not raw or not raw.isascii() or not raw.isdigit():
        return False
    if len(raw) > 1 and raw.startswith("0"):
        return False
    return 0 <= int(raw) < _MAX_WIRE_LAYER_INDEX


def _canonicalize_mode_token(raw_mode: str, prefix: str = "ModePayload") -> str | None:
    mode = raw_mode.strip().upper()
    return f"{prefix}:{mode.capitalize()}" if mode in _CANONICAL_MODES else None


def canonical_manifest_bank(name: str) -> str:
    """Match Rust `CartridgeBank::from_wire_key` strictly on canonical serialized dynamic bank names."""
    text = name.strip()
    if text in _SIMPLE_BANKS:
        return _SIMPLE_BANKS[text]
    for prefix in ("ModePayload", "ModePlan"):
        if text.startswith(f"{prefix}:") and (res := _canonicalize_mode_token(text.split(":", 1)[1], prefix)) is not None:
            return res
    if text.startswith("Prefill:") and (seg := text.split(":", 1)[1].strip()) in _PREFILL_BANKS:
        return _PREFILL_BANKS[seg]
    raise ValueError(f"Unsupported cartridge bank {name!r}")


def normalize_bank_key(bank: Any) -> str:
    if isinstance(bank, dict):
        for prefix in ("ModePayload", "ModePlan"):
            if prefix in bank:
                raw_mode = str(bank[prefix])
                return _canonicalize_mode_token(raw_mode, prefix) or f"{prefix}:{raw_mode.strip().capitalize()}"
        if "PrefillSegment" in bank:
            return _PREFILL_BANKS.get(seg := str(bank["PrefillSegment"]).strip(), f"Prefill:{seg}")
    s = str(bank).strip()
    if s in _SIMPLE_BANKS:
        return _SIMPLE_BANKS[s]
    if s.startswith("ModePlan:"):
        return _canonicalize_mode_token(s.split(":", 1)[1], "ModePlan") or s
    if s.startswith("Prefill:"):
        return _PREFILL_BANKS.get(s.split(":", 1)[1].strip(), s)
    return _canonicalize_mode_token(s.split(":", 1)[1] if s.startswith("ModePayload:") else s, "ModePayload") or s


def resolve_fallback_bank_key(bank: Any, available_banks: Any) -> str:
    """Resolve `bank` to itself when mounted in `available_banks`; otherwise fall back strictly to `'Base'`."""
    bank_key = normalize_bank_key(bank)
    return bank_key if bank_key != "Base" and bank_key in available_banks else "Base"


def cartridge_family(raw: dict[str, Any]) -> str | None:
    hdr = raw.get("header") if isinstance(raw.get("header"), dict) else {}
    h_compat = hdr.get("checkpoint_compatibility") if isinstance(hdr.get("checkpoint_compatibility"), dict) else {}
    t_compat = raw.get("checkpoint_compatibility") if isinstance(raw.get("checkpoint_compatibility"), dict) else {}
    cands = (
        hdr.get("model_family"),
        h_compat.get("canonical_model_family"),
        t_compat.get("canonical_model_family"),
        raw.get("model_family"),
        raw.get("model_id"),
    )
    ids = [v for v in cands if v is not None]
    if any(not isinstance(v, str) or not v.strip() for v in ids) or len(set(ids)) > 1:
        raise ValueError("Conflicting or empty cartridge identities across header / checkpoint_compatibility / model_id")
    return ids[0] if ids else None


def validate_bundle_tensors(raw: dict[str, Any], *, d_model: int, base_m: int, num_layers: int) -> None:
    """Validate every mounted entry's dimensions, slot bounds, non-overlap, and finite weights before mounting."""
    cartridge_family(raw)
    capacity = raw.get("widened_slots")
    if not isinstance(capacity, int) or isinstance(capacity, bool) or not 1 <= capacity <= 128:
        raise ValueError("Invalid widened_slots: expected 1..128")
    hdr = raw.get("header") or {}
    if raw.get("base_intermediate_size", base_m) != base_m or hdr.get("base_intermediate_size", base_m) != base_m:
        raise ValueError("Cartridge base_intermediate_size does not match model")
    if any(k in hdr and hdr[k] != d_model for k in ("hidden_dim", "d_model")):
        raise ValueError("Cartridge hidden_dim / d_model does not match model")
    bank_map, permanent = raw.get("banks", {}), raw.get("permanent_static", {})
    mode_grammars = raw.get("mode_grammars")
    if not isinstance(bank_map, dict) or not isinstance(permanent, dict):
        raise ValueError("banks and permanent_static must be layer maps")
    if mode_grammars is not None and not isinstance(mode_grammars, dict):
        raise ValueError("mode_grammars must be an object when present")
    seen_banks: set[str] = set()
    bank_items: list[tuple[str, Any]] = []
    for raw_bank_name, lmap in bank_map.items():
        canon_bank = canonical_manifest_bank(raw_bank_name)
        if canon_bank in seen_banks:
            raise ValueError(f"Duplicate canonical bank key {canon_bank!r} in banks map")
        seen_banks.add(canon_bank)
        bank_items.append((canon_bank, lmap))
    bank_items.append(("__permanent_static__", permanent))
    occupied: dict[tuple[str, int], set[int]] = {}
    entry_count = 0
    for bank, layers in bank_items:
        if not isinstance(layers, dict):
            raise ValueError(f"Cartridge bank {bank!r} must be a layer map")
        for layer, entries in layers.items():
            if not _is_canonical_layer_key(layer) or not 0 <= int(layer) < num_layers:
                raise ValueError(f"Invalid layer {layer!r} for {num_layers} model layers")
            slots = occupied.setdefault((bank, int(layer)), set())
            for entry in entries if isinstance(entries, list) else [entries]:
                entry_count += 1
                if not isinstance(entry, dict):
                    raise ValueError("Cartridge slot entries must be objects")
                lo, hi = entry.get("slot_lo"), entry.get("slot_hi")
                if any(not isinstance(x, int) or isinstance(x, bool) for x in (lo, hi)) or not base_m <= lo < hi <= base_m + capacity:  # type: ignore[operator]
                    raise ValueError("Cartridge slot outside declared widened bounds")
                if slots.intersection(range(lo, hi)):  # type: ignore[arg-type]
                    raise ValueError("Overlapping slots in cartridge bank")
                slots.update(range(lo, hi))  # type: ignore[arg-type]
                for key, rows, cols in (("w_gate", hi - lo, d_model), ("w_up", hi - lo, d_model), ("w_down", d_model, hi - lo)):  # type: ignore[operator]
                    vals = entry.get(key)
                    if not isinstance(vals, list) or len(vals) != rows or any(not isinstance(r, list) or len(r) != cols for r in vals):
                        raise ValueError(f"Invalid dimensions for {key}")
                    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for r in vals for v in r):
                        raise ValueError(f"Nonfinite or invalid weight in {key}")
    if not entry_count:
        raise ValueError("Empty executable cartridge")
    if any(b != "__permanent_static__" and s.intersection(occupied.get(("__permanent_static__", l), set())) for (b, l), s in occupied.items()):
        raise ValueError("Permanent static and dynamic slots overlap")


def _load_explicit_cartridge_file(cartridge_arg: str | None) -> Path | None:
    raw = cartridge_arg if cartridge_arg is not None else os.environ.get("PORTIA_CARTRIDGE_JSON")
    if raw is None or not raw.strip() or raw.strip().lower() == "none":
        return None
    cand = Path(raw.strip())
    if not cand.is_absolute() and not cand.is_file() and (rc := _REPO_ROOT / cand).is_file():
        return rc
    if cand.is_file():
        return cand
    raise FileNotFoundError(f"Cartridge JSON file not found: {raw!r}")
