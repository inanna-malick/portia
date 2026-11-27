"""Embedding bindings and native cartridge slot validation."""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
import torch.nn as nn

from .. import model_hooks as _pkg


QWEN3_FIM_TOKEN_IDS: frozenset[int] = frozenset(range(151659, 151665))


def _locate_embed_and_lm_head(model: nn.Module) -> Tuple[nn.Module, Optional[nn.Module], bool]:
    """Locate `(embed_tokens_mod, lm_head_mod_or_none, is_untied_lm_head)` across Qwen & synthetic wrappers."""
    lm = _pkg._unwrap_language_model(model)
    embed_mod: Optional[nn.Module] = getattr(lm, "embed_tokens", None)
    if embed_mod is None and hasattr(model, "get_input_embeddings"):
        try:
            embed_mod = model.get_input_embeddings()
        except Exception:
            embed_mod = None
    if embed_mod is None:
        embed_mod = getattr(model, "embed_tokens", None)
    if embed_mod is None or getattr(embed_mod, "weight", None) is None:
        raise AttributeError(f"Cannot locate embed_tokens on {type(model).__name__}")

    lm_head_mod: Optional[nn.Module] = None
    for cand in (
        getattr(model, "lm_head", None),
        getattr(getattr(model, "language_model", None), "lm_head", None),
        getattr(lm, "lm_head", None),
    ):
        if cand is not None and getattr(cand, "weight", None) is not None:
            lm_head_mod = cand
            break
    if lm_head_mod is None and hasattr(model, "get_output_embeddings"):
        try:
            cand_out = model.get_output_embeddings()
            if cand_out is not None and getattr(cand_out, "weight", None) is not None:
                lm_head_mod = cand_out
        except Exception:
            lm_head_mod = None

    is_untied = (
        lm_head_mod is not None
        and lm_head_mod.weight.data_ptr() != embed_mod.weight.data_ptr()
    )
    return embed_mod, lm_head_mod, is_untied


def _validate_native_slot_bounds(cartridge_json: Dict[str, Any], base_m: int) -> None:
    raw_reps = cartridge_json.get("native_slot_replacements")
    if raw_reps is None:
        return
    if not isinstance(raw_reps, list):
        raise ValueError("Cartridge native_slot_replacements must be a list")
    for rep in raw_reps:
        if not isinstance(rep, dict):
            raise ValueError("Each native_slot_replacements entry must be a dict")
        raw_slots = rep.get("slot_indices")
        if not isinstance(raw_slots, (list, tuple)) or not raw_slots:
            raise ValueError("native_slot_replacements entry must specify non-empty slot_indices")
        for s in raw_slots:
            if isinstance(s, bool) or not isinstance(s, int) or not (0 <= int(s) < int(base_m)):
                raise ValueError(
                    f"native_slot_replacements slot index {s!r} out of [0, {base_m})"
                )


def validate_cartridge_base_width(
    cartridge_json: Optional[Dict[str, Any]],
    base_m: int,
    *,
    require_present: bool = False,
) -> None:
    """Verify `int(cartridge_json["base_intermediate_size"]) == base_m` fail-closed before mounting."""
    if cartridge_json is None:
        if require_present:
            raise ValueError(f"Expected cartridge manifest dict for base_m={base_m}, got None")
        return
    if not isinstance(cartridge_json, dict):
        raise ValueError(f"Cartridge manifest must be a dict, got {type(cartridge_json).__name__}")
    _pkg._validate_native_slot_bounds(cartridge_json, base_m)
    if "base_intermediate_size" in cartridge_json:
        raw_base = cartridge_json["base_intermediate_size"]
        if raw_base is None or isinstance(raw_base, bool):
            raise ValueError(
                f"Invalid cartridge base_intermediate_size={raw_base!r} (expected {base_m})"
            )
        declared_base_m = int(raw_base)
        if declared_base_m != int(base_m):
            raise ValueError(
                f"Cartridge base_intermediate_size={declared_base_m} mismatches model base_m={base_m}"
            )
        return
    if require_present:
        raise ValueError(
            f"Cartridge manifest missing required base_intermediate_size (model base_m={base_m})"
        )
    # Guard minimal synthetic dicts omitting `base_intermediate_size` against cross-scale slot overwrites:
    for lmap in [
        cartridge_json.get("permanent_static") or {},
        *((cartridge_json.get("banks") or {}).values()),
    ]:
        if not isinstance(lmap, dict):
            continue
        for entries in lmap.values():
            ent_list = entries if isinstance(entries, list) else [entries]
            for ent in ent_list:
                if isinstance(ent, dict) and "slot_lo" in ent and int(ent["slot_lo"]) < int(base_m):
                    raise ValueError(
                        f"Cartridge slot_lo={ent['slot_lo']} < model base_m={base_m} (mismatched base width)"
                    )
