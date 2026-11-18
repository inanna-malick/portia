"""Per-session KV/DeltaNet cache slot state and incremental byte-level UTF-8 decoding."""
from __future__ import annotations

import codecs
import copy
import dataclasses
from typing import Any

_BS = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
_EXTRA_BS = [b for b in range(256) if b not in _BS]
_GPT2_UNICODE_TO_BYTE = {
    chr(c): b for b, c in zip(_BS + _EXTRA_BS, _BS + [256 + i for i in range(len(_EXTRA_BS))])
}


def _new_utf8_decoder() -> codecs.IncrementalDecoder:
    return codecs.getincrementaldecoder("utf-8")(errors="replace")


@dataclasses.dataclass
class _KvSlotState:
    """Isolated per-session KV/DeltaNet cache, logits, llguidance automaton, and UTF-8 stream state."""

    past_key_values: Any = None
    last_logits: Any = None
    session_token_ids: list[int] = dataclasses.field(default_factory=list)
    last_step_token_ids: list[int] = dataclasses.field(default_factory=list)
    last_captured_layers: dict[str, dict[str, list[float]]] = dataclasses.field(default_factory=dict)
    active_ll_matcher: Any = None
    active_grammar_span_key: tuple[str, str] | None = None
    utf8_decoder: codecs.IncrementalDecoder = dataclasses.field(default_factory=_new_utf8_decoder)
    needs_kv_rebuild: bool = False
    rope_deltas: tuple[Any, Any] | None = None


def _normalize_kv_slot_id(raw_slot: Any) -> str:
    if raw_slot is None:
        return "default"
    text = str(raw_slot).strip()
    return text if text else "default"


def _iter_object_slot_names(cls: type) -> list[str]:
    names: list[str] = []
    for base in cls.__mro__:
        raw_slots = getattr(base, "__slots__", ())
        if isinstance(raw_slots, str):
            raw_slots = (raw_slots,)
        for slot_name in raw_slots:
            if slot_name not in ("__dict__", "__weakref__") and slot_name not in names:
                names.append(slot_name)
    return names


def _clone_cache_value(val: Any, memo: dict[int, Any]) -> Any:
    if val is None or isinstance(val, (bool, int, float, complex, str, bytes, type)):
        return val
    # Never deep-walk nn.Module or PretrainedConfig references if attached to a Cache object.
    mod_cls_name = type(val).__name__
    if mod_cls_name.endswith("Config") or callable(getattr(val, "parameters", None)):
        return val
    if callable(getattr(val, "detach", None)) and callable(getattr(val, "clone", None)):
        return val.detach().clone()
    obj_id = id(val)
    if obj_id in memo:
        return memo[obj_id]
    if isinstance(val, list):
        out_list: list[Any] = []
        memo[obj_id] = out_list
        out_list.extend(_clone_cache_value(item, memo) for item in val)
        return out_list
    if isinstance(val, tuple):
        items = [_clone_cache_value(item, memo) for item in val]
        if type(val) is tuple:
            out_tuple: Any = tuple(items)
        elif hasattr(val, "_fields"):
            out_tuple = type(val)(*items)
        else:
            out_tuple = type(val)(items)
        memo[obj_id] = out_tuple
        return out_tuple
    if isinstance(val, dict):
        if type(val) is dict:
            out_dict: Any = {}
        else:
            out_dict = copy.copy(val)
            out_dict.clear()
        memo[obj_id] = out_dict
        for k, v in val.items():
            out_dict[_clone_cache_value(k, memo)] = _clone_cache_value(v, memo)
        return out_dict
    if isinstance(val, set):
        out_set: set[Any] = set()
        memo[obj_id] = out_set
        for item in val:
            out_set.add(_clone_cache_value(item, memo))
        return out_set
    if isinstance(val, frozenset):
        out_fset = frozenset(_clone_cache_value(item, memo) for item in val)
        memo[obj_id] = out_fset
        return out_fset
    if isinstance(val, bytearray):
        out_ba = bytearray(val)
        memo[obj_id] = out_ba
        return out_ba
    slot_names = _iter_object_slot_names(type(val))
    has_dict = hasattr(val, "__dict__")
    if not has_dict and not slot_names:
        try:
            return copy.copy(val)
        except TypeError:
            return val
    try:
        cloned_obj = copy.copy(val)
    except Exception:
        cloned_obj = object.__new__(type(val))
    if cloned_obj is val:
        cloned_obj = object.__new__(type(val))
    memo[obj_id] = cloned_obj
    if has_dict:
        for attr_k, attr_v in val.__dict__.items():
            cloned_obj.__dict__[attr_k] = _clone_cache_value(attr_v, memo)
    for slot_name in slot_names:
        if hasattr(val, slot_name):
            object.__setattr__(
                cloned_obj, slot_name, _clone_cache_value(getattr(val, slot_name), memo)
            )
    return cloned_obj


def _clone_past_key_values(pkv: Any) -> Any:
    """Deep-clone `past_key_values` (`Qwen3.5` hybrid `Gated-DeltaNet + Full-GQA`, `Cache`, or tuples) with zero shared tensor storage."""
    if pkv is None:
        return None
    return _clone_cache_value(pkv, {})
