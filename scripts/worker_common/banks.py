"""Canonical `CartridgeBank` and `LoopSiteCoord` (`"22"` / `"17@2"`) wire parsers and shared KV/cartridge helpers (`ADR-01`, `ADR-02`, `ADR-03`, `ADR-10`)."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from enum import StrEnum
import hashlib
import math
import os
from pathlib import Path
from typing import Any, Literal, TypedDict

_REPO_ROOT = Path(__file__).resolve().parents[2]

MAX_WIRE_LAYER_INDEX: int = 1024
MAX_WIRE_VISIT_INDEX: int = 64
INKLING_2_MINI_TOTAL_VISITS: int = 48
INKLING_2_MINI_HIDDEN_SIZE: int = 2304
INKLING_2_MINI_GLOBAL_VISITS: tuple[int, ...] = (5, 11, 17, 23, 29, 35, 41, 47)

BASE_BANK: str = "Base"
ORIENT_TRUNK_BANK: str = "OrientTrunk"

_BS = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
_EXTRA_BS = [b for b in range(256) if b not in _BS]
_GPT2_UNICODE_TO_BYTE: dict[str, int] = {
    chr(c): b for b, c in zip(_BS + _EXTRA_BS, _BS + [256 + i for i in range(len(_EXTRA_BS))])
}


class AnchorKind(StrEnum):
    """Canonical `5` biological `ExoAnchorKind` discriminants (`ADR-03`, `D1`, `D2`)."""

    TURN_OPEN_THINK = "turn_open_think"
    COT_MID_REALIZATION = "cot_mid_realization"
    COT_END_HANDOFF = "cot_end_handoff"
    CODE_FENCE_HINGE = "code_fence_hinge"
    POST_PROBE_DIGEST = "post_probe_digest"


class SpliceRegime(StrEnum):
    """Canonical `ExoSpliceRegime` wire discriminants (`ADR-08`)."""

    TIP_OF_PHASE_EXACT = "tip_of_phase_exact"
    INTERIOR_COLLARED_SPLICE = "interior_collared_splice"


class RmsNormWeightConvention(StrEnum):
    """Canonical RMSNorm learned-scale convention shared with Rust `portia_core::RmsNormWeightConvention`."""

    DIRECT_WEIGHT = "direct_weight"
    ONE_PLUS_OFFSET = "one_plus_offset"


class QueryLayout(StrEnum):
    """Canonical GQA query projection layout shared with Rust `portia_core::QueryLayout`."""

    PLAIN = "plain"
    INTERLEAVED_OUTPUT_GATE = "interleaved_output_gate"


class LayerAttentionKind(StrEnum):
    """Per-layer attention operator class shared with Rust `portia_core::LayerAttentionKind`."""

    FULL_GQA = "full_gqa"
    GATED_DELTANET = "gated_delta_net"


class LayerHookPoint(StrEnum):
    """Sublayer activation hook site shared with Rust `portia_core::LayerHookPoint`."""

    PRE_MLP_NORMALIZED = "pre_mlp_normalized"
    RESID_PRE = "resid_pre"
    RESID_POST = "resid_post"


class OutputHeadBinding(StrEnum):
    """Physical `lm_head` tying state shared with Rust `portia_core::OutputHeadBinding`."""

    TIED_TO_EMBED = "tied_to_embed"
    UNTIED = "untied"


class DiscoveryArm(StrEnum):
    """Three-arm sibling discovery & denominator-retention control modes (`Deflated@K`, `Random@K`, `ShamDeflate@K`)."""

    DEFLATED = "deflated"
    RANDOM = "random"
    SHAM_DEFLATE = "sham_deflate"


class _StopToken(TypedDict):
    kind: Literal["stop_token"]
    token_id: int


class _NonTokenStop(TypedDict):
    kind: Literal["stop_delimiter", "length_cap_censored"]


GenerationStopReason = _StopToken | _NonTokenStop


def token_or_length_stop(token_id: int | None) -> GenerationStopReason:
    """Record the sampled terminal ID, or that the token budget ran out."""
    if token_id is None:
        return {"kind": "length_cap_censored"}
    return {"kind": "stop_token", "token_id": token_id}


_SIMPLE_BANKS: dict[str, str] = {BASE_BANK: BASE_BANK, ORIENT_TRUNK_BANK: ORIENT_TRUNK_BANK}
_CANONICAL_MODES: tuple[str, ...] = ("PROBE", "READ", "ASK", "WRITE", "RESULT", "ABSTAIN")
_PREFILL_BANKS: dict[str, str] = {
    "Schema": "Prefill:Schema",
    "User": "Prefill:User",
    "ToolObs": "Prefill:ToolObs",
}
_EXO_ROLE_STANCES: dict[str, str] = {
    "coordinator": "ExoRole:coordinator",
    "spec_tester": "ExoRole:spec_tester",
    "spectester": "ExoRole:spec_tester",
    "implementer": "ExoRole:implementer",
    "reviewer": "ExoRole:reviewer",
}
EXO_13_CHANNELS: frozenset[str] = frozenset(
    {
        "fork",
        "bash",
        "rewind",
        "msg_subagent",
        "msg_parent",
        "respond",
        "read",
        "rg",
        "edit",
        "commit",
        "escalate",
        "fold",
        "python",
    }
)


def _is_canonical_layer_key(raw: Any) -> bool:
    """Match Rust `portia_compiler::wire::layer::parse_canonical_layer_key` (`"0"` or `[1-9][0-9]*` in `0..1024`)."""
    if not isinstance(raw, str) or not raw or not raw.isascii() or not raw.isdigit():
        return False
    if len(raw) > 1 and raw.startswith("0"):
        return False
    return 0 <= int(raw) < MAX_WIRE_LAYER_INDEX


def cartridge_family(raw: dict[str, Any]) -> str | None:
    """Resolve and validate unified cartridge model-family provenance across header/top-level fields."""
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


def _load_explicit_cartridge_file(cartridge_arg: str | None) -> Path | None:
    """Resolve explicit `--cartridge-json` or `$PORTIA_CARTRIDGE_JSON` file path."""
    raw = cartridge_arg if cartridge_arg is not None else os.environ.get("PORTIA_CARTRIDGE_JSON")
    if raw is None or not raw.strip() or raw.strip().lower() in ("none", "stock"):
        return None
    return resolve_cartridge_file(Path(raw.strip()))


def resolve_cartridge_file(cand: Path) -> Path:
    if not cand.is_absolute() and not cand.is_file() and (rc := _REPO_ROOT / cand).is_file():
        return rc
    if cand.is_file():
        return cand
    raise FileNotFoundError(f"Cartridge JSON file not found: {str(cand)!r}")


def validate_mlp_slot_ownership(banks, permanent):
    """Dynamic banks may reuse each other's slots, but never an always-on slot."""
    static_slots = {}
    for name, layers in [(None, permanent), *banks.items()]:
        for layer, entries in layers.items():
            occupied = set()
            for entry in entries if isinstance(entries, list) else [entries]:
                slots = range(entry['slot_lo'], entry['slot_hi'])
                if occupied.intersection(slots):
                    raise ValueError(f'Overlapping slots in {name or "permanent_static"} layer {layer}')
                occupied.update(slots)
            if name is None:
                static_slots[layer] = occupied
            elif occupied.intersection(static_slots.get(layer, ())):
                raise ValueError(f'Permanent static and dynamic slots overlap on layer {layer}')


def require_dynamic_mountable(raw: dict[str, Any]) -> None:
    for name in ("pin_intents", "native_slot_replacements"):
        if raw.get(name, []) != []:
            raise ValueError(f"{name} requires a physically exported checkpoint; run export-safetensors")


def validate_mlp_bundle_tensors(raw: dict[str, Any], *, d_model: int, base_m: int, num_layers: int) -> None:
    """Validate every mounted MLP slot entry's dimensions, bounds, non-overlap, and finite weights."""
    require_dynamic_mountable(raw)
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
        if canon_bank == BASE_BANK and lmap:
            raise ValueError('Base bank must be empty; use permanent_static for always-on slots')
        if canon_bank in seen_banks:
            raise ValueError(f"Duplicate canonical bank key {canon_bank!r} in banks map")
        seen_banks.add(canon_bank)
        bank_items.append((canon_bank, lmap))
    bank_items.append(("__permanent_static__", permanent))
    entry_count = 0
    for bank, layers in bank_items:
        if not isinstance(layers, dict):
            raise ValueError(f"Cartridge bank {bank!r} must be a layer map")
        for layer, entries in layers.items():
            if not _is_canonical_layer_key(layer) or not 0 <= int(layer) < num_layers:
                raise ValueError(f"Invalid layer {layer!r} for {num_layers} model layers")
            for entry in entries if isinstance(entries, list) else [entries]:
                entry_count += 1
                if not isinstance(entry, dict):
                    raise ValueError("Cartridge slot entries must be objects")
                lo, hi = entry.get("slot_lo"), entry.get("slot_hi")
                if any(not isinstance(x, int) or isinstance(x, bool) for x in (lo, hi)) or not base_m <= lo < hi <= base_m + capacity:  # type: ignore[operator]
                    raise ValueError("Cartridge slot outside declared widened bounds")
                for key, rows, cols in (("w_gate", hi - lo, d_model), ("w_up", hi - lo, d_model), ("w_down", d_model, hi - lo)):  # type: ignore[operator]
                    vals = entry.get(key)
                    if not isinstance(vals, list) or len(vals) != rows or any(not isinstance(r, list) or len(r) != cols for r in vals):
                        raise ValueError(f"Invalid dimensions for {key}")
                    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for r in vals for v in r):
                        raise ValueError(f"Nonfinite or invalid weight in {key}")
    if not entry_count:
        raise ValueError("Empty executable cartridge")
    validate_mlp_slot_ownership(bank_map, permanent)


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


_CACHE_TENSOR_ATTRS: tuple[str, ...] = (
    "key_cache",
    "value_cache",
    "k_cache",
    "v_cache",
    "conv_states",
    "recurrent_states",
)


def _is_cache_like_object(val: Any, _seen: set[int] | None = None) -> bool:
    if val is None or isinstance(val, (bool, int, float, complex, str, bytes, type)):
        return False
    seen = _seen if _seen is not None else set()
    vid = id(val)
    if vid in seen:
        return False
    seen.add(vid)
    for base in type(val).__mro__:
        bname = base.__name__
        if not bname.endswith("Config") and "cache" in bname.lower():
            return True
    if any(hasattr(val, attr) for attr in _CACHE_TENSOR_ATTRS):
        return True
    if (
        hasattr(val, "keys")
        and hasattr(val, "values")
        and not callable(getattr(val, "keys", None))
        and not callable(getattr(val, "values", None))
    ):
        return True
    layers_attr = getattr(val, "layers", None)
    if layers_attr is not None and not isinstance(layers_attr, (str, bytes, dict)):
        try:
            if any(_is_cache_like_object(item, seen) for item in layers_attr):
                return True
        except TypeError:
            pass
    sub_mods = getattr(val, "_modules", None)
    if isinstance(sub_mods, dict):
        if any(sub is not None and _is_cache_like_object(sub, seen) for sub in sub_mods.values()):
            return True
    return False


def _clone_cache_value(val: Any, memo: dict[int, Any], *, is_root: bool = False) -> Any:
    if val is None or isinstance(val, (bool, int, float, complex, str, bytes, type)):
        return val
    mod_cls_name = type(val).__name__
    if mod_cls_name.endswith("Config"):
        return val
    obj_id = id(val)
    if obj_id in memo:
        return memo[obj_id]
    if callable(getattr(val, "detach", None)) and callable(getattr(val, "clone", None)):
        cloned_t = val.detach().clone()
        if mod_cls_name == "Parameter" and callable(type(val)):
            try:
                cloned_t = type(val)(cloned_t, requires_grad=bool(getattr(val, "requires_grad", False)))
            except Exception:
                pass
        memo[obj_id] = cloned_t
        return cloned_t
    if callable(getattr(val, "parameters", None)):
        if not is_root and not _is_cache_like_object(val):
            has_params = False
            try:
                has_params = next(iter(val.parameters()), None) is not None
            except Exception:
                has_params = True
            if has_params and not bool(getattr(val, "_buffers", None)):
                return val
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
    """Deep-clone `past_key_values` (`Cache` or tuples) with zero shared tensor storage."""
    if pkv is None:
        return None
    return _clone_cache_value(pkv, {}, is_root=True)


def _canonicalize_mode_token(raw_mode: str, prefix: str = "ModePayload") -> str | None:
    mode = raw_mode.strip().upper()
    return f"{prefix}:{mode.capitalize()}" if mode in _CANONICAL_MODES else None


def _canonicalize_exo_channel(raw_ch: str, prefix: str) -> str | None:
    ch = raw_ch.strip().lower()
    return f"{prefix}:{ch}" if ch in EXO_13_CHANNELS else None


def _canonicalize_exo_role(raw_role: str) -> str | None:
    return _EXO_ROLE_STANCES.get(raw_role.strip().lower())


def canonical_manifest_bank(name: str) -> str:
    """Match Rust `CartridgeBank::from_wire_key` strictly on canonical serialized dynamic bank names."""
    text = name.strip()
    if text in _SIMPLE_BANKS:
        return _SIMPLE_BANKS[text]
    for prefix in ("ModePayload", "ModePlan"):
        if (
            text.startswith(f"{prefix}:")
            and (res := _canonicalize_mode_token(text.split(":", 1)[1], prefix)) is not None
        ):
            return res
    for prefix in ("ExoPayload", "ExoPlan"):
        if (
            text.startswith(f"{prefix}:")
            and (res := _canonicalize_exo_channel(text.split(":", 1)[1], prefix)) is not None
        ):
            return res
    if ":" in text:
        pfx, rest = text.split(":", 1)
        if pfx.strip().lower() in ("exorole", "exo_role", "role") and (
            role := _canonicalize_exo_role(rest)
        ) is not None:
            return role
    if text.startswith("Prefill:") and (seg := text.split(":", 1)[1].strip()) in _PREFILL_BANKS:
        return _PREFILL_BANKS[seg]
    raise ValueError(f"Unsupported cartridge bank {name!r}")


def token_pair_wire_bytes(bank: Any, token_id: int) -> bytes:
    """Canonical digest framing shared by Qwen and Inkling KV receipts."""
    return f"{normalize_bank_key(bank)}\t{int(token_id)}\n".encode("utf-8")


def normalize_bank_key(bank: Any) -> str:
    """Normalize canonical colon strings or legacy externally-tagged enum objects into `CartridgeBank::wire_key`."""
    if isinstance(bank, dict):
        for key_name, prefix in (
            ("ModePayload", "ModePayload"),
            ("mode_payload", "ModePayload"),
            ("ModePlan", "ModePlan"),
            ("mode_plan", "ModePlan"),
        ):
            if key_name in bank:
                raw_mode = str(bank[key_name])
                return _canonicalize_mode_token(raw_mode, prefix) or f"{prefix}:{raw_mode.strip().capitalize()}"
        for key_name, prefix in (
            ("ExoPayload", "ExoPayload"),
            ("exo_payload", "ExoPayload"),
            ("ExoPlan", "ExoPlan"),
            ("exo_plan", "ExoPlan"),
        ):
            if key_name in bank:
                raw_ch = str(bank[key_name])
                return _canonicalize_exo_channel(raw_ch, prefix) or f"{prefix}:{raw_ch.strip().lower()}"
        for key_name in ("ExoRole", "exo_role", "RoleStance", "role_stance"):
            if key_name in bank:
                raw_role = str(bank[key_name]).strip()
                return _canonicalize_exo_role(raw_role) or f"ExoRole:{raw_role.lower()}"
        for key_name in ("PrefillSegment", "prefill_segment"):
            if key_name in bank:
                return _PREFILL_BANKS.get(seg := str(bank[key_name]).strip(), f"Prefill:{seg}")
    s = str(bank).strip()
    if s in _SIMPLE_BANKS:
        return _SIMPLE_BANKS[s]
    if s.startswith("ModePlan:"):
        return _canonicalize_mode_token(s.split(":", 1)[1], "ModePlan") or s
    if s.startswith("ModePayload:"):
        return _canonicalize_mode_token(s.split(":", 1)[1], "ModePayload") or s
    if ":" in s:
        pfx, rest = s.split(":", 1)
        pfx_low = pfx.strip().lower()
        if pfx_low == "exoplan":
            return _canonicalize_exo_channel(rest, "ExoPlan") or s
        if pfx_low == "exopayload":
            return _canonicalize_exo_channel(rest, "ExoPayload") or s
        if pfx_low in ("exorole", "exo_role", "role"):
            return _canonicalize_exo_role(rest) or s
    if s.startswith("Prefill:"):
        return _PREFILL_BANKS.get(s.split(":", 1)[1].strip(), s)
    return _canonicalize_mode_token(s, "ModePayload") or s


def resolve_fallback_bank_key(bank: Any, available_banks: Any) -> str:
    """Resolve `bank` to itself when mounted in `available_banks`; otherwise fall back strictly to `BASE_BANK`."""
    bank_key = normalize_bank_key(bank)
    return bank_key if bank_key != BASE_BANK and bank_key in available_banks else BASE_BANK


@dataclass(frozen=True, slots=True)
class LoopSiteKey:
    """Typed `(layer, visit)` coordinate mirroring `portia_core::coords::LoopSiteCoord` (`ADR-03`)."""

    layer: int
    visit: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.layer, bool) or not isinstance(self.layer, int) or not 0 <= self.layer < MAX_WIRE_LAYER_INDEX:
            raise ValueError(f"Invalid layer index {self.layer!r}")
        if isinstance(self.visit, bool) or not isinstance(self.visit, int) or not 0 <= self.visit < MAX_WIRE_VISIT_INDEX:
            raise ValueError(f"Invalid visit index {self.visit!r}")

    def to_canonical_wire_key(self) -> str:
        if self.visit == 0:
            return str(self.layer)
        return f"{self.layer}@{self.visit}"


@dataclass(frozen=True, slots=True)
class RecurrentLoopTopology:
    """Prelude + middle-loop + coda transformer visit topology (`ADR-03`, `ADR-10`)."""

    prelude_layers: int = 6
    loop_layers: int = 12
    loop_passes: int = 3
    coda_layers: int = 6

    @classmethod
    def from_text_config(cls, text_cfg: Any) -> RecurrentLoopTopology:
        n_layers = int(getattr(text_cfg, "num_hidden_layers", 24))
        loop_start = int(getattr(text_cfg, "loop_layer_index_start", 6))
        loop_end = int(getattr(text_cfg, "loop_layer_index_end", 18))
        loop_passes = int(getattr(text_cfg, "loop_num_passes", 3))
        return cls(
            prelude_layers=loop_start,
            loop_layers=loop_end - loop_start,
            loop_passes=loop_passes,
            coda_layers=n_layers - loop_end,
        )

    @property
    def total_physical_layers(self) -> int:
        return self.prelude_layers + self.loop_layers + self.coda_layers

    @property
    def total_visit_steps(self) -> int:
        return self.prelude_layers + (self.loop_layers * self.loop_passes) + self.coda_layers


INKLING_2_MINI_3PASS = RecurrentLoopTopology(6, 12, 3, 6)


def _parse_canonical_decimal(raw_part: str, whole_key: str) -> int:
    if not raw_part or not raw_part.isascii() or not raw_part.isdigit():
        raise ValueError(f"Non-canonical coordinate key {whole_key!r}")
    if len(raw_part) > 1 and raw_part.startswith("0"):
        raise ValueError(f"Non-canonical leading-zero coordinate key {whole_key!r}")
    return int(raw_part)


def parse_canonical_site_key(
    raw_key: str,
    topology: RecurrentLoopTopology | None = None,
) -> LoopSiteKey:
    """Parse `"22"` -> `(22, 0)` or `"17@2"` -> `(17, 2)`, rejecting `"17@0"` fail-closed (`ADR-03`)."""
    if not isinstance(raw_key, str) or not raw_key:
        raise ValueError(f"Empty or non-string coordinate key {raw_key!r}")
    if "@" in raw_key:
        layer_str, visit_str = raw_key.split("@", 1)
        if "@" in visit_str:
            raise ValueError(f"Multiple '@' separators in coordinate key {raw_key!r}")
        layer_idx = _parse_canonical_decimal(layer_str, raw_key)
        visit_idx = _parse_canonical_decimal(visit_str, raw_key)
        if layer_idx >= MAX_WIRE_LAYER_INDEX:
            raise ValueError(f"Layer index {layer_idx} out of range (< {MAX_WIRE_LAYER_INDEX})")
        if visit_idx == 0:
            raise ValueError(f"Redundant @0 visit suffix in {raw_key!r}; serialize visit 0 as {layer_idx!r}")
        if visit_idx >= MAX_WIRE_VISIT_INDEX:
            raise ValueError(f"Visit index {visit_idx} out of range (< {MAX_WIRE_VISIT_INDEX})")
        site = LoopSiteKey(layer=layer_idx, visit=visit_idx)
    else:
        layer_idx = _parse_canonical_decimal(raw_key, raw_key)
        if layer_idx >= MAX_WIRE_LAYER_INDEX:
            raise ValueError(f"Layer index {layer_idx} out of range (< {MAX_WIRE_LAYER_INDEX})")
        site = LoopSiteKey(layer=layer_idx, visit=0)
    if topology is not None:
        coord_to_visit_step(site, topology)
    return site


def coord_to_visit_step(
    coord: LoopSiteKey | str,
    topology: RecurrentLoopTopology = INKLING_2_MINI_3PASS,
) -> int:
    """Map `LoopSiteKey(layer, visit)` onto `0..47` under `INKLING_2_MINI_3PASS` (`ADR-03`)."""
    site = parse_canonical_site_key(coord) if isinstance(coord, str) else coord
    l, v = site.layer, site.visit
    loop_end = topology.prelude_layers + topology.loop_layers
    total_layers = loop_end + topology.coda_layers
    if not 0 <= l < total_layers:
        raise ValueError(f"Coordinate {site} layer out of topology range 0..{total_layers}")
    if l < topology.prelude_layers:
        if v != 0:
            raise ValueError(f"Prelude layer {l} only visits once (visit=0), got visit={v}")
        return l
    if l < loop_end:
        if not 0 <= v < topology.loop_passes:
            raise ValueError(f"Loop layer {l} visit={v} out of range 0..{topology.loop_passes}")
        return topology.prelude_layers + (v * topology.loop_layers) + (l - topology.prelude_layers)
    if v != 0:
        raise ValueError(f"Coda layer {l} only visits once (visit=0), got visit={v}")
    return topology.prelude_layers + (topology.loop_layers * topology.loop_passes) + (l - loop_end)


def visit_step_to_coord(
    visit_step: int,
    topology: RecurrentLoopTopology = INKLING_2_MINI_3PASS,
) -> LoopSiteKey:
    """Map unrolled `visit_step` (`0..47`) onto `LoopSiteKey(layer, visit)` (`ADR-03`)."""
    if isinstance(visit_step, bool) or not isinstance(visit_step, int):
        raise ValueError(f"visit_step must be int, got {visit_step!r}")
    loop_span = topology.loop_layers * topology.loop_passes
    total = topology.prelude_layers + loop_span + topology.coda_layers
    if not 0 <= visit_step < total:
        raise ValueError(f"visit_step {visit_step} out of range 0..{total}")
    if visit_step < topology.prelude_layers:
        return LoopSiteKey(layer=visit_step, visit=0)
    after_prelude = visit_step - topology.prelude_layers
    if after_prelude < loop_span and topology.loop_layers > 0:
        return LoopSiteKey(
            layer=topology.prelude_layers + (after_prelude % topology.loop_layers),
            visit=after_prelude // topology.loop_layers,
        )
    coda_offset = after_prelude - loop_span
    return LoopSiteKey(layer=topology.prelude_layers + topology.loop_layers + coda_offset, visit=0)


def visit_to_cache_idx(
    visit_step: int,
    topology: RecurrentLoopTopology = INKLING_2_MINI_3PASS,
) -> int:
    """Map unrolled `visit_step` (`0..47`) onto HF `DynamicCache.layers` index (`ADR-08`, `ADR-10`)."""
    if isinstance(visit_step, bool) or not isinstance(visit_step, int):
        raise ValueError(f"visit_step must be int, got {visit_step!r}")
    loop_span = topology.loop_layers * topology.loop_passes
    total = topology.prelude_layers + loop_span + topology.coda_layers
    if not 0 <= visit_step < total:
        raise ValueError(f"visit_step {visit_step} out of range 0..{total}")
    pass0_end = topology.prelude_layers + topology.loop_layers
    loop_steps_end = topology.prelude_layers + loop_span
    n_layers = topology.total_physical_layers
    if visit_step < pass0_end:
        return visit_step
    if visit_step >= loop_steps_end:
        return pass0_end + (visit_step - loop_steps_end)
    return n_layers + (visit_step - pass0_end)


def widen_qwen_mlp_projections(
    layers: Any,
    base_m: int,
    added_slots: int,
    *,
    torch_mod: Any,
) -> int:
    """Widen `Qwen3.5` `SwiGLU` `(gate_proj, up_proj, down_proj)` across `layers` to `base_m + added_slots`,
    zero-initializing appended slots while preserving `[:base_m]` base weights."""
    cur_m = int(layers[0].mlp.gate_proj.weight.shape[0])
    if cur_m >= base_m + added_slots:
        return cur_m
    nn = torch_mod.nn
    m_ext = base_m + added_slots
    with torch_mod.no_grad():
        for block in layers:
            blk_mlp = block.mlp
            gw, uw, dw = blk_mlp.gate_proj.weight, blk_mlp.up_proj.weight, blk_mlp.down_proj.weight
            d_model, dtype, dev = int(gw.shape[1]), gw.dtype, gw.device
            ng = nn.Linear(d_model, m_ext, bias=False, device=dev, dtype=dtype)
            nu = nn.Linear(d_model, m_ext, bias=False, device=dev, dtype=dtype)
            nd = nn.Linear(m_ext, d_model, bias=False, device=dev, dtype=dtype)
            ng.weight.zero_()
            nu.weight.zero_()
            nd.weight.zero_()
            ng.weight[:base_m].copy_(gw.detach()[:base_m])
            nu.weight[:base_m].copy_(uw.detach()[:base_m])
            nd.weight[:, :base_m].copy_(dw.detach()[:, :base_m])
            if hasattr(blk_mlp, "intermediate_size"):
                blk_mlp.intermediate_size = m_ext
            blk_mlp.gate_proj, blk_mlp.up_proj, blk_mlp.down_proj = ng, nu, nd
    return m_ext


def copy_qwen_mlp_slot_entries(
    mlp: Any,
    slot_entries: Any,
    *,
    torch_mod: Any,
    cache_in_dict: bool = False,
) -> None:
    """Copy `[slot_lo:slot_hi]` `(w_gate, w_up, w_down)` slot entries into widened `mlp.{gate_proj,up_proj,down_proj}`."""
    gw = mlp.gate_proj.weight
    dtype, dev = gw.dtype, gw.device
    for s in slot_entries if isinstance(slot_entries, list) else [slot_entries]:
        lo, hi = int(s["slot_lo"]), int(s["slot_hi"])
        resolved: dict[str, Any] = {}
        for k in ("w_gate", "w_up", "w_down"):
            v = s[k]
            if isinstance(v, torch_mod.Tensor):
                t = (
                    v.detach().to(device=dev, dtype=dtype).contiguous()
                    if (v.device != dev or v.dtype != dtype or not v.is_contiguous())
                    else v
                )
            else:
                t = (
                    torch_mod.tensor(v, dtype=torch_mod.float32, device="cpu")
                    .to(dtype=dtype)
                    .to(device=dev)
                    .contiguous()
                )
            if cache_in_dict:
                s[k] = t
            resolved[k] = t
        mlp.gate_proj.weight[lo:hi].copy_(resolved["w_gate"])
        mlp.up_proj.weight[lo:hi].copy_(resolved["w_up"])
        mlp.down_proj.weight[:, lo:hi].copy_(resolved["w_down"])


def stage_qwen_mlp_slot_entries(
    mlp: Any,
    slot_entries: Any,
    *,
    torch_mod: Any,
    cache_in_dict: bool = False,
) -> list[tuple[int, int, Any, Any, Any]]:
    """Pre-convert and validate all `(lo, hi, w_gate, w_up, w_down)` tensors on target device/dtype
    before mutating any physical MLP parameter slice (`R2-19` staged bank installation)."""
    gw = mlp.gate_proj.weight
    dtype, dev = gw.dtype, gw.device
    m_total, d_model = int(gw.shape[0]), int(gw.shape[1])
    staged: list[tuple[int, int, Any, Any, Any]] = []
    for s in slot_entries if isinstance(slot_entries, list) else [slot_entries]:
        lo, hi = int(s["slot_lo"]), int(s["slot_hi"])
        if not 0 <= lo < hi <= m_total:
            raise ValueError(f"Slot range [{lo}, {hi}) out of bounds for MLP width {m_total}")
        span = hi - lo
        resolved: dict[str, Any] = {}
        for k, exp_shape in (("w_gate", (span, d_model)), ("w_up", (span, d_model)), ("w_down", (d_model, span))):
            v = s[k]
            if isinstance(v, torch_mod.Tensor):
                t = (
                    v.detach().to(device=dev, dtype=dtype).contiguous()
                    if (v.device != dev or v.dtype != dtype or not v.is_contiguous())
                    else v
                )
            else:
                t = (
                    torch_mod.tensor(v, dtype=torch_mod.float32, device="cpu")
                    .to(dtype=dtype)
                    .to(device=dev)
                    .contiguous()
                )
            if tuple(t.shape) != exp_shape:
                raise ValueError(f"Staged {k} shape {tuple(t.shape)} != expected {exp_shape}")
            if not bool(torch_mod.isfinite(t).all().item()):
                raise ValueError(f"Staged {k} contains non-finite values")
            if cache_in_dict:
                s[k] = t
            resolved[k] = t
        staged.append((lo, hi, resolved["w_gate"], resolved["w_up"], resolved["w_down"]))
    return staged


def snapshot_qwen_mlp_tail_slices(
    layers: Any,
    layer_indices: Any,
    lo: int,
    hi: int,
) -> dict[int, tuple[Any, Any, Any]]:
    """Snapshot `[lo:hi]` `(gate, up, down)` weight slices before an in-place bank mount for rollback."""
    snap: dict[int, tuple[Any, Any, Any]] = {}
    if hi <= lo:
        return snap
    for raw_idx in sorted(int(i) for i in layer_indices):
        if 0 <= raw_idx < len(layers):
            mlp = layers[raw_idx].mlp
            if int(mlp.gate_proj.weight.shape[0]) >= hi:
                snap[raw_idx] = (
                    mlp.gate_proj.weight[lo:hi].detach().clone(),
                    mlp.up_proj.weight[lo:hi].detach().clone(),
                    mlp.down_proj.weight[:, lo:hi].detach().clone(),
                )
    return snap


def restore_qwen_mlp_tail_slices(
    layers: Any,
    snapshot: dict[int, tuple[Any, Any, Any]],
    lo: int,
    hi: int,
    *,
    torch_mod: Any,
) -> None:
    """Restore snapshotted `[lo:hi]` `(gate, up, down)` slices under `torch.no_grad()`."""
    if hi <= lo or not snapshot:
        return
    with torch_mod.no_grad():
        for l_idx, (g_bak, u_bak, d_bak) in snapshot.items():
            mlp = layers[l_idx].mlp
            mlp.gate_proj.weight[lo:hi].copy_(g_bak)
            mlp.up_proj.weight[lo:hi].copy_(u_bak)
            mlp.down_proj.weight[:, lo:hi].copy_(d_bak)


def compute_mounted_qwen_banks_sha256(
    cartridges: dict[str, Any],
    permanent_static_layers: dict[str, Any],
    *,
    torch_mod: Any,
    compute_dtype: Any = None,
) -> str | None:
    """Compute a deterministic SHA-256 over all mounted dynamic & permanent-static SwiGLU slot banks (`R2-19`)."""
    non_base_keys = sorted(k for k in cartridges.keys() if k != BASE_BANK and cartridges[k])
    has_perm = any(bool(v) for v in (permanent_static_layers or {}).values())
    if not non_base_keys and not has_perm:
        return None
    dt = compute_dtype if compute_dtype is not None else torch_mod.bfloat16
    hasher = hashlib.sha256()
    hasher.update(b"portia-mounted-qwen-banks-v1\0")

    def _hash_layer_map(tag: str, lmap: dict[str, Any]) -> None:
        hasher.update(tag.encode("utf-8") + b"\0")
        for lkey in sorted(lmap.keys(), key=lambda s: int(s) if str(s).isdigit() else -1):
            entries = lmap[lkey]
            ent_list = entries if isinstance(entries, list) else [entries]
            hasher.update(f"L{lkey}:{len(ent_list)}\0".encode("utf-8"))
            for ent in sorted(ent_list, key=lambda e: (int(e["slot_lo"]), int(e["slot_hi"]))):
                lo, hi = int(ent["slot_lo"]), int(ent["slot_hi"])
                hasher.update(lo.to_bytes(4, "little", signed=False))
                hasher.update(hi.to_bytes(4, "little", signed=False))
                for wname in ("w_gate", "w_up", "w_down"):
                    v = ent[wname]
                    t = (
                        v.detach().to(device="cpu", dtype=dt)
                        if isinstance(v, torch_mod.Tensor)
                        else torch_mod.tensor(v, dtype=torch_mod.float32, device="cpu").to(dtype=dt)
                    )
                    # Canonicalize IEEE-754f32 view for numpy byte stability across torch versions:
                    tf = t.to(dtype=torch_mod.float32).contiguous()
                    tf = torch_mod.where(tf == 0.0, torch_mod.zeros_like(tf), tf)
                    hasher.update(tf.numpy().tobytes())

    _hash_layer_map("__permanent_static__", permanent_static_layers)
    for bkey in sorted(k for k in cartridges.keys() if k != BASE_BANK):
        if isinstance(cartridges[bkey], dict):
            _hash_layer_map(bkey, cartridges[bkey])
    return hasher.hexdigest()
