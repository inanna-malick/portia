"""Canonical `CartridgeBank` and `LoopSiteCoord` (`"22"` / `"17@2"`) wire parsers and shared KV/cartridge helpers (`ADR-01`, `ADR-02`, `ADR-03`, `ADR-10`)."""
from __future__ import annotations

from collections.abc import Mapping
import copy
from dataclasses import dataclass
from enum import StrEnum
import hashlib
import math
import os
from pathlib import Path
from typing import Any, Literal, TypedDict

from portia_schemas.capture_and_plan import EXO_13_CHANNELS, WIRE_BANK_KEYS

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
    """Canonical `7` biological `ExoAnchorKind` discriminants (`ADR-03`, `D1`, `D2`)."""

    TURN_OPEN_THINK = "turn_open_think"
    COT_MID_REALIZATION = "cot_mid_realization"
    COT_END_HANDOFF = "cot_end_handoff"
    CODE_FENCE_HINGE = "code_fence_hinge"
    COMMAND_HEAD = "command_head"
    SUBCOMMAND_HEAD = "subcommand_head"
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


def requires_placement_evidence(raw: dict[str, Any]) -> bool:
    profile = raw.get("placement_profile") or {}
    return raw.get("placement_study") is not None or profile.get("source") is not None or any(
        leaf["requested"]["kind"] != "fixed" for leaf in profile.get("leaves", ())
    )


def require_dynamic_mountable(raw: dict[str, Any], verified_release=None) -> None:
    if verified_release is not None and verified_release.manifest is not raw:
        raise ValueError("Physical verification refers to a different manifest")
    if verified_release is None:
        if requires_placement_evidence(raw):
            raise ValueError("Measured placement requires verification for a dynamically mounted cartridge")
        if raw.get("compilation") is not None or raw.get("bank_release") is not None:
            raise ValueError("A fitted dynamic cartridge requires an exhaustive verified bank release")
    for name in ("pin_intents", "native_slot_replacements"):
        if raw.get(name, []) != []:
            raise ValueError(f"{name} requires a physically exported checkpoint; run export-safetensors")


def _linear_attn_v_heads_from_layers(layers: Any, *, d_model: int | None = None) -> dict[int, int]:
    heads: dict[int, int] = {}
    for idx, block in enumerate(layers):
        lin = getattr(block, "linear_attn", None)
        if lin is None:
            continue
        proj_a = getattr(lin, "in_proj_a", None)
        proj_b = getattr(lin, "in_proj_b", None)
        if proj_a is None or proj_b is None:
            raise ValueError(f"Layer {idx} linear_attn is missing in_proj_a or in_proj_b")
        if getattr(proj_a, "bias", None) is not None or getattr(proj_b, "bias", None) is not None:
            raise ValueError(f"Layer {idx} linear_attn in_proj_a/in_proj_b must be bias-free")
        wa, wb = proj_a.weight, proj_b.weight
        if wa.ndim != 2 or tuple(wb.shape) != tuple(wa.shape):
            raise ValueError(f"Layer {idx} linear_attn in_proj_a/in_proj_b weight shapes disagree")
        if d_model is not None and int(wa.shape[1]) != d_model:
            raise ValueError(f"Layer {idx} linear_attn hidden dim {int(wa.shape[1])} != d_model {d_model}")
        heads[idx] = int(wa.shape[0])
    return heads


def validate_and_stage_recurrent_span_gates(
    raw: dict[str, Any],
    *,
    num_layers: int,
    d_model: int | None = None,
    layers: Any = None,
    n_v_heads_by_layer: Mapping[int, int] | None = None,
    compute_dtype: Any = None,
    torch_mod: Any = None,
) -> dict[str, dict[int, tuple[Any, Any]]]:
    """Validate and optionally stage `recurrent_span_gates` (`WireDeltaNetHeadGateBiasJson`)."""
    raw_gates = raw.get("recurrent_span_gates")
    if raw_gates is None:
        return {}
    if not isinstance(raw_gates, dict):
        raise ValueError("recurrent_span_gates must be a bank-keyed map")
    if layers is not None:
        head_counts: dict[int, int] | None = _linear_attn_v_heads_from_layers(layers, d_model=d_model)
    elif n_v_heads_by_layer is not None:
        head_counts = {int(k): int(v) for k, v in n_v_heads_by_layer.items()}
    else:
        head_counts = None
    hdr = raw.get("header") if isinstance(raw.get("header"), dict) else {}
    hdr_v_heads = hdr.get("linear_num_value_heads")
    if hdr_v_heads is not None and (isinstance(hdr_v_heads, bool) or not isinstance(hdr_v_heads, int) or hdr_v_heads <= 0):
        raise ValueError("Invalid header linear_num_value_heads")

    seen_banks: set[str] = set()
    inferred_heads: dict[int, int] = {}
    staged: dict[str, dict[int, tuple[Any, Any]]] = {}
    for raw_bank_name, layer_map in raw_gates.items():
        canon_bank = canonical_manifest_bank(raw_bank_name)
        if not isinstance(layer_map, dict):
            raise ValueError(f"recurrent_span_gates[{canon_bank!r}] must be a layer map")
        if canon_bank == BASE_BANK and layer_map:
            raise ValueError("Base bank must be empty in recurrent_span_gates")
        if canon_bank in seen_banks:
            raise ValueError(f"Duplicate canonical bank key {canon_bank!r} in recurrent_span_gates")
        seen_banks.add(canon_bank)
        bank_staged: dict[int, tuple[Any, Any]] = {}
        for layer_key, entry in layer_map.items():
            if not _is_canonical_layer_key(layer_key) or not 0 <= int(layer_key) < num_layers:
                raise ValueError(f"Invalid recurrent_span_gates layer {layer_key!r} for {num_layers} model layers")
            l_idx = int(layer_key)
            if head_counts is not None and l_idx not in head_counts:
                raise ValueError(f"recurrent_span_gates layer {l_idx} is not a linear_attention layer")
            if not isinstance(entry, dict) or set(entry.keys()) != {"in_proj_a_bias", "in_proj_b_bias"}:
                raise ValueError(
                    f"recurrent_span_gates[{canon_bank!r}][{layer_key!r}] must contain exact keys "
                    "'in_proj_a_bias' and 'in_proj_b_bias'"
                )
            a_vals, b_vals = entry["in_proj_a_bias"], entry["in_proj_b_bias"]
            if not isinstance(a_vals, list) or not isinstance(b_vals, list) or not a_vals or len(a_vals) != len(b_vals):
                raise ValueError(
                    f"Invalid in_proj_a_bias/in_proj_b_bias vector dimensions at {canon_bank!r} layer {l_idx}"
                )
            exp_h = (
                head_counts[l_idx]
                if head_counts is not None
                else (int(hdr_v_heads) if hdr_v_heads is not None else inferred_heads.setdefault(l_idx, len(a_vals)))
            )
            if exp_h <= 0 or len(a_vals) != exp_h:
                raise ValueError(
                    f"recurrent_span_gates[{canon_bank!r}][{layer_key!r}] bias length {len(a_vals)} != n_v_heads {exp_h}"
                )
            for key_name, vec in (("in_proj_a_bias", a_vals), ("in_proj_b_bias", b_vals)):
                if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in vec):
                    raise ValueError(f"Nonfinite or invalid weight in {key_name}")
            if torch_mod is not None:
                dt = compute_dtype if compute_dtype is not None else torch_mod.bfloat16
                a_t = stage_qwen_mlp_coefficient(
                    a_vals, "in_proj_a_bias", dtype=dt, device="cpu", torch_mod=torch_mod, expected_shape=(exp_h,),
                )
                b_t = stage_qwen_mlp_coefficient(
                    b_vals, "in_proj_b_bias", dtype=dt, device="cpu", torch_mod=torch_mod, expected_shape=(exp_h,),
                )
                bank_staged[l_idx] = (a_t, b_t)
            else:
                bank_staged[l_idx] = (tuple(float(v) for v in a_vals), tuple(float(v) for v in b_vals))
        if bank_staged:
            staged[canon_bank] = bank_staged
    return staged


def validate_mlp_bundle_tensors(
    raw: dict[str, Any],
    *,
    d_model: int,
    base_m: int,
    num_layers: int,
    verified_release=None,
    layers: Any = None,
    n_v_heads_by_layer: Mapping[int, int] | None = None,
) -> None:
    """Validate every mounted MLP slot entry and DeltaNet recurrent span gate."""
    require_dynamic_mountable(raw, verified_release)
    cartridge_family(raw)
    staged_recurrent = validate_and_stage_recurrent_span_gates(
        raw,
        num_layers=num_layers,
        d_model=d_model,
        layers=layers,
        n_v_heads_by_layer=n_v_heads_by_layer,
    )
    has_recurrent_gates = bool(staged_recurrent)
    capacity = raw.get("widened_slots")
    passthrough = verified_release is not None and not verified_release.steered
    minimum = 0 if (passthrough or has_recurrent_gates) else 1
    if not isinstance(capacity, int) or isinstance(capacity, bool) or not minimum <= capacity <= 128:
        raise ValueError(f"Invalid widened_slots: expected {minimum}..128")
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
    for bank, layer_entries in bank_items:
        if not isinstance(layer_entries, dict):
            raise ValueError(f"Cartridge bank {bank!r} must be a layer map")
        for layer, entries in layer_entries.items():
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
    if not entry_count and not has_recurrent_gates and not passthrough:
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


def canonical_manifest_bank(name: object) -> str:
    """Require the exact key Rust serializes for a dynamic cartridge bank."""
    if isinstance(name, str) and name in WIRE_BANK_KEYS:
        return name
    raise ValueError(f"Unsupported cartridge bank {name!r}")


def bind_replay_prefix(pairs_sha256: str, release) -> str:
    """Bind the ordered effective bank/token digest to the installed release."""
    if release is None:
        return pairs_sha256
    material = b"portia.kv_prefix.v1\0" + release.replay_sha256.encode("ascii") + pairs_sha256.encode("ascii")
    return hashlib.sha256(material).hexdigest()


def token_pair_wire_bytes(bank: Any, token_id: int) -> bytes:
    """Canonical digest framing shared by Qwen and Inkling KV receipts."""
    return f"{canonical_manifest_bank(bank)}\t{int(token_id)}\n".encode("utf-8")


def resolve_declared_bank(requested, available, steered, passthrough):
    """Resolve a bank against the declared partition and physically occupied hardware."""
    requested = canonical_manifest_bank(requested)
    if requested in passthrough:
        return BASE_BANK
    if requested in steered and requested in available:
        return requested
    raise ValueError(f"Missing or unreachable released bank {requested!r}")


def resolve_fallback_bank_key(bank: Any, available_banks: Any, release=None) -> str:
    """Resolve `bank` to itself when mounted in `available_banks`; otherwise fall back strictly to `BASE_BANK`."""
    bank_key = canonical_manifest_bank(bank)
    if release is not None:
        return release.resolve(bank_key, available_banks)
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


def _resize_qwen_mlp_layer(mlp: Any, base_m: int, width: int, torch_mod: Any) -> None:
    cur_m, d_model = mlp.gate_proj.weight.shape
    if cur_m == width:
        return
    nn = torch_mod.nn
    replacements = []
    for proj, old_shape, new_shape, base_rows, base_cols in (
        (mlp.gate_proj, (cur_m, d_model), (width, d_model), base_m, d_model),
        (mlp.up_proj, (cur_m, d_model), (width, d_model), base_m, d_model),
        (mlp.down_proj, (d_model, cur_m), (d_model, width), d_model, base_m),
    ):
        if proj.bias is not None or proj.weight.shape != old_shape or cur_m < base_m:
            raise ValueError("Cartridge geometry requires bias-free Qwen MLP projections covering the base width")
        weight = proj.weight
        # Meta construction avoids allocating or randomly initializing a temporary matrix.
        rows, cols = new_shape
        linear = nn.Linear(cols, rows, bias=False, device="meta", dtype=weight.dtype)
        with torch_mod.no_grad():
            resized = weight.new_zeros(new_shape)
            resized[:base_rows, :base_cols].copy_(weight[:base_rows, :base_cols])
        linear.weight = nn.Parameter(resized, requires_grad=weight.requires_grad)
        linear.train(proj.training)
        replacements.append(linear)
    # Publish all three projections together, and release old storage before resizing another layer.
    mlp.gate_proj, mlp.up_proj, mlp.down_proj = replacements
    if hasattr(mlp, "intermediate_size"):
        mlp.intermediate_size = width


def resize_qwen_mlp_projections(layers: Any, base_m: int, width: int, *, torch_mod: Any) -> None:
    """Resize Qwen SwiGLU one layer at a time, copying base weights and discarding old tails."""
    if width < base_m:
        raise ValueError("Qwen MLP width cannot be smaller than its base width")
    for layer in layers:
        _resize_qwen_mlp_layer(layer.mlp, base_m, width, torch_mod)


def widen_qwen_mlp_projections(layers: Any, base_m: int, added_slots: int, *, torch_mod: Any) -> int:
    """Grow Qwen SwiGLU to at least the requested width without changing already-wide layers."""
    width = base_m + added_slots
    cur_m = int(layers[0].mlp.gate_proj.weight.shape[0])
    pending = (layer for layer in layers if int(layer.mlp.gate_proj.weight.shape[0]) < width)
    resize_qwen_mlp_projections(pending, base_m, width, torch_mod=torch_mod)
    return max(cur_m, width)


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


def stage_qwen_mlp_coefficient(
    value: Any, name: str, *, dtype: Any, device: Any, torch_mod: Any, expected_shape=None,
) -> Any:
    """Cast through the wire's f32 representation and reject overflow in the compute dtype."""
    if isinstance(value, torch_mod.Tensor):
        tensor = value.detach().to(dtype=dtype, device=device).contiguous()
    else:
        tensor = torch_mod.tensor(value, dtype=torch_mod.float32, device="cpu").to(dtype=dtype).to(device=device)
    if expected_shape is not None and tuple(tensor.shape) != expected_shape:
        raise ValueError(f"Staged {name} shape {tuple(tensor.shape)} != expected {expected_shape}")
    if not bool(torch_mod.isfinite(tensor).all().item()):
        raise ValueError(f"Staged {name} contains non-finite values in {dtype}")
    return tensor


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
            t = stage_qwen_mlp_coefficient(
                s[k], k, dtype=dtype, device=dev, torch_mod=torch_mod, expected_shape=exp_shape,
            )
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
    recurrent_span_gates: Mapping[str, Any] | None = None,
) -> str | None:
    """Compute a deterministic SHA-256 over mounted dynamic/static SwiGLU banks and DeltaNet gates (`R2-19`)."""
    non_base_keys = sorted(k for k in cartridges.keys() if k != BASE_BANK and cartridges[k])
    has_perm = any(bool(v) for v in (permanent_static_layers or {}).values())
    non_base_gate_keys = sorted(k for k, m in (recurrent_span_gates or {}).items() if k != BASE_BANK and m)
    if not non_base_keys and not has_perm and not non_base_gate_keys:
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
                    t = stage_qwen_mlp_coefficient(
                        ent[wname], wname, dtype=dt, device="cpu", torch_mod=torch_mod,
                    )
                    # Canonicalize IEEE-754f32 view for numpy byte stability across torch versions:
                    tf = t.to(dtype=torch_mod.float32).contiguous()
                    tf = torch_mod.where(tf == 0.0, torch_mod.zeros_like(tf), tf)
                    hasher.update(tf.numpy().tobytes())

    _hash_layer_map("__permanent_static__", permanent_static_layers)
    for bkey in sorted(k for k in cartridges.keys() if k != BASE_BANK):
        if isinstance(cartridges[bkey], dict):
            _hash_layer_map(bkey, cartridges[bkey])
    if non_base_gate_keys and recurrent_span_gates is not None:
        hasher.update(b"__recurrent_span_gates__\0")
        for bkey in non_base_gate_keys:
            lmap = recurrent_span_gates[bkey]
            hasher.update(bkey.encode("utf-8") + b"\0")
            for lkey in sorted(lmap.keys(), key=lambda s: int(s)):
                entry = lmap[lkey]
                hasher.update(f"L{int(lkey)}\0".encode("utf-8"))
                pair = (
                    (entry["in_proj_a_bias"], entry["in_proj_b_bias"])
                    if isinstance(entry, dict)
                    else (entry[0], entry[1])
                )
                for wname, raw_vec in zip(("in_proj_a_bias", "in_proj_b_bias"), pair, strict=True):
                    t = stage_qwen_mlp_coefficient(raw_vec, wname, dtype=dt, device="cpu", torch_mod=torch_mod)
                    tf = t.to(dtype=torch_mod.float32).contiguous()
                    tf = torch_mod.where(tf == 0.0, torch_mod.zeros_like(tf), tf)
                    hasher.update(int(tf.numel()).to_bytes(4, "little", signed=False))
                    hasher.update(tf.numpy().tobytes())
    return hasher.hexdigest()
