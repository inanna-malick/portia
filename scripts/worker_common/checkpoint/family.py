"""Canonical model-family hints and measured geometry."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .. import checkpoint as _pkg


_QWEN3_GEOM_TO_SCALE: dict[tuple[int, int, int, int], str] = {
    (28, 1024, 3072, 16): "0.6B",
    (28, 2048, 6144, 16): "1.7B",
    (36, 2560, 9728, 32): "4B",
    (36, 4096, 12288, 32): "8B",
    (40, 5120, 17408, 40): "14B",
    (64, 5120, 25600, 64): "32B",
}

_QWEN35_GEOM_TO_SCALE: dict[tuple[int, int, int], str] = {
    (24, 1024, 3584): "0.8B",
    (24, 2048, 6144): "2B",
    (32, 2560, 9216): "4B",
    (32, 4096, 12288): "9B",
    (64, 5120, 17408): "27B",
}


_QWEN3_VALID_SCALES: dict[str, str] = {
    "0.6b": "0.6B",
    "06b": "0.6B",
    "1.7b": "1.7B",
    "17b": "1.7B",
    "4b": "4B",
    "8b": "8B",
    "14b": "14B",
    "32b": "32B",
}
_QWEN35_VALID_SCALES: dict[str, str] = {
    "0.8b": "0.8B",
    "08b": "0.8B",
    "2b": "2B",
    "4b": "4B",
    "9b": "9B",
    "27b": "27B",
}
_ALL_QWEN_SCALES: set[str] = set(_QWEN3_VALID_SCALES) | set(_QWEN35_VALID_SCALES)


def _parse_requested_family_hint(raw: str | None) -> str | None:
    """Canonicalize explicit model-family hints matching Rust `ModelFamily::parse_flexible` (`1:1`)."""
    if raw is None or not str(raw).strip():
        return None
    s = str(raw).strip()
    low = s.lower()
    if "models--thinkingmachines--inkling-2-mini" in low or low in (
        "inkling",
        "inkling2",
        "inkling-2-mini",
        "inkling2-mini",
        "inkling_2_mini",
        "inkling2_mini",
        "thinkingmachines/inkling-2-mini",
        "thinkingmachines/inkling2-mini",
        "thinkingmachines/inkling_2_mini",
        "thinkingmachines/inkling2_mini",
    ):
        return "thinkingmachines/Inkling-2-Mini"

    for marker, canon_family, valid_scales in (
        ("models--qwen--qwen3.5-", "Qwen3.5", _pkg._QWEN35_VALID_SCALES),
        ("models--qwen--qwen3-", "Qwen3", _pkg._QWEN3_VALID_SCALES),
    ):
        idx = low.find(marker)
        if idx != -1:
            seg = low[idx + len(marker) :].split("/", 1)[0]
            is_base = seg.endswith("-base") or seg.endswith("_base")
            sz_raw = seg[:-5] if is_base else seg
            if sz_raw not in valid_scales:
                raise ValueError(f"Invalid {canon_family} model family or scale {raw!r}")
            return f"Qwen/{canon_family}-{valid_scales[sz_raw]}{'-Base' if is_base else ''}"

    for pfx, canon_family, valid_scales in (
        ("qwen/qwen3.5-", "Qwen3.5", _pkg._QWEN35_VALID_SCALES),
        ("qwen3.5-", "Qwen3.5", _pkg._QWEN35_VALID_SCALES),
        ("qwen/qwen3-", "Qwen3", _pkg._QWEN3_VALID_SCALES),
        ("qwen3-", "Qwen3", _pkg._QWEN3_VALID_SCALES),
        ("qwen-", "Qwen3.5", _pkg._QWEN35_VALID_SCALES),
    ):
        if low.startswith(pfx):
            rem = low[len(pfx) :]
            is_base = rem.endswith("-base") or rem.endswith("_base")
            sz_raw = rem[:-5] if is_base else rem
            if sz_raw not in valid_scales:
                raise ValueError(f"Invalid {canon_family} model family or scale {raw!r}")
            return f"Qwen/{canon_family}-{valid_scales[sz_raw]}{'-Base' if is_base else ''}"

    # Unprefixed SQL shorthands ("0.8b-base", "2b-base", "4b-base", "9b-base", "27b-base") resolve to Qwen3.5;
    # Qwen3-only unprefixed scales ("0.6b", "1.7b", "8b", "14b", "32b") fail closed per `ModelFamily::parse_flexible`.
    is_base_s = low.endswith("-base") or low.endswith("_base")
    sz_s = low[:-5] if is_base_s else low
    if sz_s in _pkg._ALL_QWEN_SCALES:
        if sz_s in _pkg._QWEN35_VALID_SCALES:
            return f"Qwen/Qwen3.5-{_pkg._QWEN35_VALID_SCALES[sz_s]}{'-Base' if is_base_s else ''}"
        raise ValueError(f"Invalid unprefixed Qwen3.5 scale shorthand {raw!r}")

    if "/" in s and not _pkg.Path(s).exists() and len(s.split("/")) == 2:
        parts = s.split("/")
        if all(
            p and p not in (".", "..") and all(ch.isalnum() or ch in "-_." for ch in p)
            for p in parts
        ):
            return s
    return None


def _extract_eos_ids(cfg: Any, text_cfg: Any, tokenizer: Any = None, *, generation: Any = None) -> list[int]:
    ids: list[int] = []
    sources = (generation, tokenizer) if getattr(generation, "eos_token_id", None) is not None else (text_cfg, cfg, tokenizer)
    for src in sources:
        if src is None:
            continue
        raw = getattr(src, "eos_token_id", None)
        if isinstance(raw, int) and not isinstance(raw, bool):
            if raw not in ids:
                ids.append(raw)
        elif isinstance(raw, (list, tuple)):
            for x in raw:
                if isinstance(x, int) and not isinstance(x, bool) and x not in ids:
                    ids.append(x)
    return ids


def _infer_measured_canonical_family(
    *,
    model_type: str,
    num_layers: int,
    hidden_size: int,
    base_intermediate_size: int,
    num_q_heads: int,
    eos_ids: list[int],
    cfg_name_or_path: str,
    resolved_dir: Path | None,
) -> str | None:
    mt = model_type.strip().lower()
    if mt in ("inkling2", "inkling2_loop", "inkling2_loop_text"):
        return "thinkingmachines/Inkling-2-Mini"
    path_hints = " ".join(
        s for s in (cfg_name_or_path, str(resolved_dir) if resolved_dir is not None else "") if s
    ).lower()
    explicit_path_base = "-base" in path_hints or "_base" in path_hints
    explicit_path_chat = "-instruct" in path_hints or "-chat" in path_hints
    if mt == "qwen3":
        scale = _pkg._QWEN3_GEOM_TO_SCALE.get((num_layers, hidden_size, base_intermediate_size, num_q_heads))
        if scale is None:
            return None
        # Qwen3 Base declares EOS 151643, whereas Chat declares 151645:
        if 151645 in eos_ids and not explicit_path_base:
            is_base = False
        elif 151643 in eos_ids and 151645 not in eos_ids:
            is_base = True
        elif explicit_path_base and not explicit_path_chat:
            is_base = True
        else:
            is_base = False
        return f"Qwen/Qwen3-{scale}{'-Base' if is_base else ''}"
    if mt in ("qwen3_5", "qwen3_5_text"):
        scale = _pkg._QWEN35_GEOM_TO_SCALE.get((num_layers, hidden_size, base_intermediate_size))
        if scale is None:
            return None
        if 248046 in eos_ids and not explicit_path_base:
            is_base = False
        elif 248044 in eos_ids and 248046 not in eos_ids:
            is_base = True
        elif explicit_path_base and not explicit_path_chat:
            is_base = True
        else:
            is_base = False
        return f"Qwen/Qwen3.5-{scale}{'-Base' if is_base else ''}"
    return None
