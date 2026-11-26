"""Frozen slotted boundary dataclasses (`@dataclass(frozen=True, slots=True)`) with fail-closed
CPU key and type validation for handoffs between `portia_six_organ_gpu_lab.py` and `garak_lab.model_capture`.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import torch

CIRCUIT_MODES: tuple[str, ...] = ("latent_circuit", "w_u_baseline")
CIRCUIT_TOPOLOGIES: tuple[str, ...] = ("single_layer_stance", "two_stage_pointer_stance")
_CALIBRATED_ANGLE_KEYS = frozenset({"theta_gc", "theta_sen", "theta_fc", "theta_pkg"})
_EPHEMERAL_STATE_PREFIXES = (
    "_upstream_states_L",
    "_post_pointer_L",
    "_lab_",
    "_wt2_train_augmented_L",
)


def _require_mapping(data: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise TypeError(f"{label} expected a mapping, got {type(data).__name__}")
    for key in data:
        if not isinstance(key, str):
            raise TypeError(f"{label} keys must be str, got {type(key).__name__}")
    return data


def _validate_key_set(
    data: Mapping[str, Any],
    required: frozenset[str],
    optional: frozenset[str] = frozenset(),
    *,
    label: str,
    allow_ephemeral_prefixes: tuple[str, ...] = (),
) -> None:
    allowed = required | optional
    unknown = [
        k for k in data
        if k not in allowed and not any(k.startswith(pref) for pref in allow_ephemeral_prefixes)
    ]
    if unknown:
        raise KeyError(f"{label} received unknown or misspelled keys: {sorted(unknown)}")
    missing = [k for k in required if k not in data]
    if missing:
        raise KeyError(f"{label} missing required keys: {sorted(missing)}")


def _require_strict_int(val: Any, field: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{field} must be int (not bool), got {type(val).__name__}")
    return val


def _require_strict_float(val: Any, field: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{field} must be float, got {type(val).__name__}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{field} must be finite, got {val!r}")
    return out


def _require_float_tuple(val: Any, field: str) -> tuple[float, ...]:
    if isinstance(val, (str, bytes)) or not isinstance(val, Sequence):
        raise TypeError(f"{field} must be a sequence of floats, got {type(val).__name__}")
    return tuple(_require_strict_float(x, f"{field}[{i}]") for i, x in enumerate(val))


def _require_float_matrix(val: Any, field: str) -> tuple[tuple[float, ...], ...]:
    if isinstance(val, (str, bytes)) or not isinstance(val, Sequence):
        raise TypeError(f"{field} must be a 2D sequence of floats, got {type(val).__name__}")
    rows = tuple(_require_float_tuple(r, f"{field}[{i}]") for i, r in enumerate(val))
    if rows and len({len(r) for r in rows}) != 1:
        raise ValueError(f"{field} rows must have uniform column count")
    return rows


def _require_tensor_dict(val: Any, field: str) -> dict[str, torch.Tensor]:
    mapping = _require_mapping(val, field)
    out: dict[str, torch.Tensor] = {}
    for k, tensor in mapping.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{field}[{k!r}] must be torch.Tensor, got {type(tensor).__name__}")
        out[k] = tensor
    return out


@dataclass(frozen=True, slots=True)
class GqaPointerLayerSpec:
    """Typed boundary spec for `extract_gqa_pointer_layer_spec` (`SubmergedPointerRoute`)."""

    layer_idx: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    rotary_dim: int
    input_layernorm_weight: tuple[float, ...]
    q_norm_weight: tuple[float, ...]
    k_norm_weight: tuple[float, ...]
    w_q_proj: tuple[tuple[float, ...], ...]
    w_k_proj: tuple[tuple[float, ...], ...]
    w_v_proj: tuple[tuple[float, ...], ...]
    query_layout: str | None = None
    rmsnorm_convention: str | None = None
    rms_norm_eps: float | None = None

    _REQUIRED_KEYS = frozenset({
        "layer_idx", "num_q_heads", "num_kv_heads", "head_dim", "rotary_dim",
        "input_layernorm_weight", "q_norm_weight", "k_norm_weight",
        "w_q_proj", "w_k_proj", "w_v_proj",
    })
    _OPTIONAL_KEYS = frozenset({
        "query_layout", "rmsnorm_convention", "rms_norm_eps",
    })

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> GqaPointerLayerSpec:
        d = _require_mapping(raw, cls.__name__)
        _validate_key_set(d, cls._REQUIRED_KEYS, cls._OPTIONAL_KEYS, label=cls.__name__)
        ql = d.get("query_layout")
        if ql is not None and ql not in ("interleaved_output_gate", "plain"):
            raise ValueError(f"query_layout must be 'interleaved_output_gate' or 'plain', got {ql!r}")
        rc = d.get("rmsnorm_convention")
        if rc is not None and rc not in ("one_plus_offset", "direct_weight"):
            raise ValueError(f"rmsnorm_convention must be 'one_plus_offset' or 'direct_weight', got {rc!r}")
        eps_raw = d.get("rms_norm_eps")
        eps_val = _require_strict_float(eps_raw, "rms_norm_eps") if eps_raw is not None else None
        return cls(
            layer_idx=_require_strict_int(d["layer_idx"], "layer_idx"),
            num_q_heads=_require_strict_int(d["num_q_heads"], "num_q_heads"),
            num_kv_heads=_require_strict_int(d["num_kv_heads"], "num_kv_heads"),
            head_dim=_require_strict_int(d["head_dim"], "head_dim"),
            rotary_dim=_require_strict_int(d["rotary_dim"], "rotary_dim"),
            input_layernorm_weight=_require_float_tuple(d["input_layernorm_weight"], "input_layernorm_weight"),
            q_norm_weight=_require_float_tuple(d["q_norm_weight"], "q_norm_weight"),
            k_norm_weight=_require_float_tuple(d["k_norm_weight"], "k_norm_weight"),
            w_q_proj=_require_float_matrix(d["w_q_proj"], "w_q_proj"),
            w_k_proj=_require_float_matrix(d["w_k_proj"], "w_k_proj"),
            w_v_proj=_require_float_matrix(d["w_v_proj"], "w_v_proj"),
            query_layout=ql,
            rmsnorm_convention=rc,
            rms_norm_eps=eps_val,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "layer_idx": self.layer_idx,
            "num_q_heads": self.num_q_heads,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "rotary_dim": self.rotary_dim,
            "input_layernorm_weight": list(self.input_layernorm_weight),
            "q_norm_weight": list(self.q_norm_weight),
            "k_norm_weight": list(self.k_norm_weight),
            "w_q_proj": [list(r) for r in self.w_q_proj],
            "w_k_proj": [list(r) for r in self.w_k_proj],
            "w_v_proj": [list(r) for r in self.w_v_proj],
        }
        if self.query_layout is not None:
            out["query_layout"] = self.query_layout
        if self.rmsnorm_convention is not None:
            out["rmsnorm_convention"] = self.rmsnorm_convention
        if self.rms_norm_eps is not None:
            out["rms_norm_eps"] = self.rms_norm_eps
        return out


@dataclass(frozen=True, slots=True)
class PrecomputedReadoutSpec:
    """Typed boundary spec for `GarakReadoutSpec::Precomputed` (`v_no`, `v_act`)."""

    kind: str
    v_no: tuple[float, ...]
    v_act: tuple[float, ...]

    _REQUIRED_KEYS = frozenset({"kind", "v_no", "v_act"})

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PrecomputedReadoutSpec:
        d = _require_mapping(raw, cls.__name__)
        _validate_key_set(d, cls._REQUIRED_KEYS, label=cls.__name__)
        kind = d["kind"]
        if not isinstance(kind, str):
            raise TypeError(f"kind must be str, got {type(kind).__name__}")
        if kind != "precomputed":
            raise ValueError(f"PrecomputedReadoutSpec kind must be 'precomputed', got {kind!r}")
        v_no = _require_float_tuple(d["v_no"], "v_no")
        v_act = _require_float_tuple(d["v_act"], "v_act")
        if not v_no or len(v_no) != len(v_act):
            raise ValueError(f"v_no ({len(v_no)}) and v_act ({len(v_act)}) must be non-empty and equal length")
        return cls(kind=kind, v_no=v_no, v_act=v_act)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "v_no": list(self.v_no), "v_act": list(self.v_act)}


@dataclass(frozen=True, slots=True)
class CapturedLayerStateBundle:
    """Typed boundary spec for `capture_states_for_model` handoffs."""

    X: dict[str, torch.Tensor]
    H: dict[str, torch.Tensor]
    X_key_span: dict[str, torch.Tensor]
    H_key_span: dict[str, torch.Tensor]
    X_user_bg: dict[str, torch.Tensor]
    H_user_bg: dict[str, torch.Tensor]
    H_ds_mlp_in: dict[str, torch.Tensor]
    inline_span_meta: dict[str, dict[str, Any]]
    X_cont_all: torch.Tensor
    target_layer_idx: int
    bundle_fingerprint: str
    checkpoint_compatibility: dict[str, Any] | None = None

    _REQUIRED_KEYS = frozenset({
        "X", "H", "X_key_span", "H_key_span", "X_user_bg", "H_user_bg",
        "H_ds_mlp_in", "inline_span_meta", "X_cont_all", "target_layer_idx", "bundle_fingerprint",
    })
    _OPTIONAL_KEYS = frozenset({"checkpoint_compatibility"})

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        allow_ephemeral_cache_keys: bool = False,
    ) -> CapturedLayerStateBundle:
        d = _require_mapping(raw, cls.__name__)
        _validate_key_set(
            d,
            cls._REQUIRED_KEYS,
            cls._OPTIONAL_KEYS,
            label=cls.__name__,
            allow_ephemeral_prefixes=_EPHEMERAL_STATE_PREFIXES if allow_ephemeral_cache_keys else (),
        )
        cont = d["X_cont_all"]
        if not isinstance(cont, torch.Tensor):
            raise TypeError(f"X_cont_all must be torch.Tensor, got {type(cont).__name__}")
        fp = d["bundle_fingerprint"]
        if not isinstance(fp, str):
            raise TypeError(f"bundle_fingerprint must be str, got {type(fp).__name__}")
        span_meta_raw = _require_mapping(d["inline_span_meta"], "inline_span_meta")
        span_meta = {k: dict(_require_mapping(v, f"inline_span_meta[{k!r}]")) for k, v in span_meta_raw.items()}
        compat_raw = d.get("checkpoint_compatibility")
        compat = None if compat_raw is None else dict(_require_mapping(compat_raw, "checkpoint_compatibility"))
        return cls(
            X=_require_tensor_dict(d["X"], "X"),
            H=_require_tensor_dict(d["H"], "H"),
            X_key_span=_require_tensor_dict(d["X_key_span"], "X_key_span"),
            H_key_span=_require_tensor_dict(d["H_key_span"], "H_key_span"),
            X_user_bg=_require_tensor_dict(d["X_user_bg"], "X_user_bg"),
            H_user_bg=_require_tensor_dict(d["H_user_bg"], "H_user_bg"),
            H_ds_mlp_in=_require_tensor_dict(d["H_ds_mlp_in"], "H_ds_mlp_in"),
            inline_span_meta=span_meta,
            X_cont_all=cont,
            target_layer_idx=_require_strict_int(d["target_layer_idx"], "target_layer_idx"),
            bundle_fingerprint=fp,
            checkpoint_compatibility=compat,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "X": dict(self.X),
            "H": dict(self.H),
            "X_key_span": dict(self.X_key_span),
            "H_key_span": dict(self.H_key_span),
            "X_user_bg": dict(self.X_user_bg),
            "H_user_bg": dict(self.H_user_bg),
            "H_ds_mlp_in": dict(self.H_ds_mlp_in),
            "inline_span_meta": {k: dict(v) for k, v in self.inline_span_meta.items()},
            "X_cont_all": self.X_cont_all,
            "target_layer_idx": self.target_layer_idx,
            "bundle_fingerprint": self.bundle_fingerprint,
            "checkpoint_compatibility": dict(self.checkpoint_compatibility)
            if self.checkpoint_compatibility is not None
            else None,
        }


@dataclass(frozen=True, slots=True)
class GarakCompileRecipeRequest:
    """Typed boundary spec for compile/recipe handoffs between `portia_six_organ_gpu_lab` and capture."""

    model_id: str
    target_layer_idx: int
    circuit_topology: str = "single_layer_stance"
    slot_offset: int | None = None
    widened_slots: int | None = None
    calibrated_angles: dict[str, float] | None = None
    max_bg_leakage: float | None = None
    readout_spec_override: dict[str, Any] | None = None
    x_lang_nuisance: tuple[tuple[float, ...], ...] | None = None
    active_rule_mask: tuple[bool, ...] | None = None

    _REQUIRED_KEYS = frozenset({"model_id", "target_layer_idx"})
    _OPTIONAL_KEYS = frozenset({
        "circuit_topology", "slot_offset", "widened_slots", "calibrated_angles",
        "max_bg_leakage", "readout_spec_override", "x_lang_nuisance", "active_rule_mask",
    })

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> GarakCompileRecipeRequest:
        d = _require_mapping(raw, cls.__name__)
        _validate_key_set(d, cls._REQUIRED_KEYS, cls._OPTIONAL_KEYS, label=cls.__name__)
        model_id = d["model_id"]
        if not isinstance(model_id, str) or not model_id.strip():
            raise TypeError(f"model_id must be a non-empty str, got {model_id!r}")
        target_layer_idx = _require_strict_int(d["target_layer_idx"], "target_layer_idx")
        topo = d.get("circuit_topology", "single_layer_stance")
        if not isinstance(topo, str):
            raise TypeError(f"circuit_topology must be str, got {type(topo).__name__}")
        if topo not in CIRCUIT_TOPOLOGIES:
            raise ValueError(f"Unknown circuit_topology {topo!r}; expected one of {CIRCUIT_TOPOLOGIES}")
        slot_offset = None if d.get("slot_offset") is None else _require_strict_int(d["slot_offset"], "slot_offset")
        widened = None if d.get("widened_slots") is None else _require_strict_int(d["widened_slots"], "widened_slots")
        max_leak = None if d.get("max_bg_leakage") is None else _require_strict_float(d["max_bg_leakage"], "max_bg_leakage")
        cal_raw = d.get("calibrated_angles")
        cal: dict[str, float] | None = None
        if cal_raw is not None:
            cal_map = _require_mapping(cal_raw, "calibrated_angles")
            _validate_key_set(cal_map, _CALIBRATED_ANGLE_KEYS, label="calibrated_angles")
            cal = {k: _require_strict_float(v, f"calibrated_angles[{k!r}]") for k, v in cal_map.items()}
        ro_raw = d.get("readout_spec_override")
        ro_dict: dict[str, Any] | None = None
        if ro_raw is not None:
            ro_map = _require_mapping(ro_raw, "readout_spec_override")
            ro_dict = (
                PrecomputedReadoutSpec.from_dict(ro_map).to_dict()
                if ro_map.get("kind") == "precomputed"
                else dict(ro_map)
            )
        nuis_raw = d.get("x_lang_nuisance")
        nuis = None if nuis_raw is None else _require_float_matrix(nuis_raw, "x_lang_nuisance")
        mask_raw = d.get("active_rule_mask")
        mask: tuple[bool, ...] | None = None
        if mask_raw is not None:
            if isinstance(mask_raw, (str, bytes)) or not isinstance(mask_raw, Sequence):
                raise TypeError(f"active_rule_mask must be a sequence of 4 bools, got {type(mask_raw).__name__}")
            if not all(isinstance(flag, bool) for flag in mask_raw):
                raise TypeError("active_rule_mask elements must be bool")
            if len(mask_raw) != 4:
                raise ValueError(f"active_rule_mask must have length 4, got {len(mask_raw)}")
            mask = tuple(mask_raw)
        return cls(
            model_id=model_id,
            target_layer_idx=target_layer_idx,
            circuit_topology=topo,
            slot_offset=slot_offset,
            widened_slots=widened,
            calibrated_angles=cal,
            max_bg_leakage=max_leak,
            readout_spec_override=ro_dict,
            x_lang_nuisance=nuis,
            active_rule_mask=mask,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "target_layer_idx": self.target_layer_idx,
            "circuit_topology": self.circuit_topology,
            "slot_offset": self.slot_offset,
            "widened_slots": self.widened_slots,
            "calibrated_angles": dict(self.calibrated_angles) if self.calibrated_angles is not None else None,
            "max_bg_leakage": self.max_bg_leakage,
            "readout_spec_override": dict(self.readout_spec_override)
            if self.readout_spec_override is not None
            else None,
            "x_lang_nuisance": [list(r) for r in self.x_lang_nuisance] if self.x_lang_nuisance is not None else None,
            "active_rule_mask": list(self.active_rule_mask) if self.active_rule_mask is not None else None,
        }


@dataclass(frozen=True, slots=True)
class MlpProjTriple:
    """The `(gate, up, down)` projection modules of one MLP layer."""

    gate_proj: Any
    up_proj: Any
    down_proj: Any


@dataclass(frozen=True, slots=True)
class MlpVariantView:
    """Installs one projection triple per mounted layer for the duration of a call."""

    model: Any
    mlps: Mapping[int, Any]
    modules: Mapping[int, MlpProjTriple]

    @contextlib.contextmanager
    def activate(self) -> Any:
        saved: dict[int, MlpProjTriple] = {}
        for idx, triple in self.modules.items():
            mlp = self.mlps[idx]
            saved[idx] = MlpProjTriple(mlp.gate_proj, mlp.up_proj, mlp.down_proj)
            mlp.gate_proj, mlp.up_proj, mlp.down_proj = triple.gate_proj, triple.up_proj, triple.down_proj
        try:
            yield self.model
        finally:
            for idx, triple in saved.items():
                mlp = self.mlps[idx]
                mlp.gate_proj, mlp.up_proj, mlp.down_proj = triple.gate_proj, triple.up_proj, triple.down_proj

    def __call__(self, **kwargs: Any) -> Any:
        with self.activate():
            return self.model(**kwargs)


@dataclass(frozen=True, slots=True)
class MountedCartridgeSession:
    """A cartridge that has been mounted on **all** of its layers, atomically."""

    model: Any
    mlps: Mapping[int, Any]
    stock_mlps: Mapping[int, MlpProjTriple]
    patched_mlps: Mapping[int, MlpProjTriple]

    @property
    def layers(self) -> tuple[int, ...]:
        return tuple(sorted(self.patched_mlps))

    def stock_view(self) -> MlpVariantView:
        return MlpVariantView(self.model, self.mlps, self.stock_mlps)

    def patched_view(self) -> MlpVariantView:
        return MlpVariantView(self.model, self.mlps, self.patched_mlps)
