"""Verify live SwiGLU rows for Rust-allocated stage projections during forced token replay."""

from collections import defaultdict
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal
import hashlib
import struct

import torch

from portia_schemas._json import Field, parse_json, read_json_object
from ..wire import identifier, members, sha256
from mech_interp.model_hooks import CartridgeBankMounter, _get_layers
from worker_common.banks import (
    canonical_manifest_bank,
    cartridge_family,
    copy_qwen_mlp_slot_entries,
    resolve_fallback_bank_key,
    validate_and_stage_recurrent_span_gates,
    validate_mlp_bundle_tensors,
)
from worker_common.checkpoint.verified_banks import inspect_recorded_qwen_banks, require_recurrent_release
from worker_common.checkpoint.family import _parse_requested_family_hint
from worker_common.qwen_mlp import (
    LayerRecurrentGateTable,
    StaticRecurrentRouting,
    build_recurrent_gate_tables,
    physical_recurrent_gates,
)


def read_layer_a_dense_deltas(field: Field) -> tuple[dict[str, Any], ...]:
    if "layer_a_dense_deltas" not in field.obj() or field.get("layer_a_dense_deltas").value is None:
        return ()
    parsed: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for entry in field.get("layer_a_dense_deltas").items():
        members(
            entry,
            {"tensor_name", "rows", "cols"},
            {
                "source",
                "delta_row_major",
                "rank",
                "left_rows_by_rank",
                "right_rank_by_cols",
                "protected_input_subspace",
                "protected_basis_rows",
                "protected_input_basis_rows",
                "q_rank",
            },
        )
        tname = identifier(entry.get("tensor_name"))
        if tname in seen_names:
            entry.fail(f"duplicate layer_a_dense_deltas target {tname!r}")
        seen_names.add(tname)
        rows = entry.get("rows").uint()
        cols = entry.get("cols").uint()
        if rows == 0 or cols == 0:
            entry.fail("layer_a_dense_deltas requires positive rows and cols")
        parsed.append(entry.obj())
    return tuple(parsed)


@contextmanager
def apply_layer_a_dense_deltas(model: torch.nn.Module, deltas: tuple[dict[str, Any], ...] | list[dict[str, Any]]):
    """Apply `safetensors-surgeon` `AddProjectedDense2D` edits in-place with `0` hooks (`forkable_text_model`-safe)."""
    if not deltas:
        yield
        return
    named = dict(model.named_parameters())

    def _resolve_param(tname: str) -> torch.nn.Parameter:
        for cand in (
            tname,
            tname.replace("model.layers.", "model.language_model.layers.", 1),
            tname.replace("model.language_model.layers.", "model.layers.", 1),
            tname.removeprefix("model."),
        ):
            if cand in named:
                return named[cand]
        raise ValueError(f"layer_a_dense_deltas target {tname!r} is absent from resident model")

    def _extract_q_rows(spec: dict[str, Any], cols: int, dev: torch.device) -> torch.Tensor:
        sub = spec.get("protected_input_subspace", spec.get("protected_basis_rows"))
        if isinstance(sub, dict):
            rows_raw = sub.get("basis_rows", sub.get("rows", []))
            q_mat = torch.as_tensor(rows_raw, dtype=torch.float64, device=dev).reshape(-1, cols) if rows_raw else torch.zeros((0, cols), dtype=torch.float64, device=dev)
        elif isinstance(sub, list):
            q_mat = torch.as_tensor(sub, dtype=torch.float64, device=dev).reshape(-1, cols) if sub else torch.zeros((0, cols), dtype=torch.float64, device=dev)
        elif spec.get("protected_input_basis_rows"):
            flat = spec["protected_input_basis_rows"]
            if len(flat) % cols != 0:
                raise ValueError("protected_input_basis_rows length is not a multiple of cols")
            q_mat = torch.as_tensor(flat, dtype=torch.float64, device=dev).reshape(-1, cols)
            if spec.get("q_rank") is not None and int(spec["q_rank"]) != int(q_mat.shape[0]):
                raise ValueError("q_rank disagrees with protected_input_basis_rows")
        else:
            return torch.zeros((0, cols), dtype=torch.float64, device=dev)
        if not torch.isfinite(q_mat).all():
            raise ValueError("nonfinite protected_input_subspace in layer_a_dense_deltas")
        if int(q_mat.shape[0]) == 0:
            return q_mat
        _, s_q, vh_q = torch.linalg.svd(q_mat, full_matrices=False)
        return vh_q[s_q > (1e-9 * float(s_q[0].item()))].contiguous() if float(s_q[0].item()) > 0.0 else q_mat[:0]

    def _extract_delta_f64(spec: dict[str, Any], rows: int, cols: int, q_rows: torch.Tensor, dev: torch.device) -> torch.Tensor:
        src = spec.get("source")
        lr = None
        flat = None
        if isinstance(src, dict):
            if "low_rank_factors" in src or "LowRankFactors" in src:
                lr = src.get("low_rank_factors") or src.get("LowRankFactors")
            elif src.get("kind") in ("low_rank_factors", "LowRankFactors") or src.get("type") in ("low_rank_factors", "LowRankFactors"):
                lr = src
            elif "materialized_row_major" in src or "MaterializedRowMajor" in src:
                flat = src.get("materialized_row_major") or src.get("MaterializedRowMajor")
            elif "data" in src or "values" in src or "delta_row_major" in src:
                flat = src.get("data") or src.get("values") or src.get("delta_row_major")
        elif isinstance(src, list):
            flat = src
        elif spec.get("delta_row_major") is not None:
            flat = spec["delta_row_major"]
        elif spec.get("rank") is not None:
            lr = spec

        if lr is not None:
            r = int(lr["rank"])
            left = torch.as_tensor(lr["left_rows_by_rank"], dtype=torch.float32, device=dev)
            right = torch.as_tensor(lr["right_rank_by_cols"], dtype=torch.float32, device=dev)
            if r <= 0 or int(left.numel()) != rows * r or int(right.numel()) != r * cols:
                raise ValueError(f"LowRankFactors buffer mismatch for ({rows}, {cols}), rank={r}")
            if not (torch.isfinite(left).all() and torch.isfinite(right).all()):
                raise ValueError("nonfinite LowRankFactors in layer_a_dense_deltas")
            r_f64 = right.reshape(r, cols).double()
            if int(q_rows.shape[0]) > 0:
                for _ in range(2):
                    r_f64 = r_f64 - (r_f64 @ q_rows.T) @ q_rows
            return left.reshape(rows, r).double() @ r_f64
        if flat is not None:
            mat = torch.as_tensor(flat, dtype=torch.float32, device=dev)
            if int(mat.numel()) != rows * cols or not torch.isfinite(mat).all():
                raise ValueError(f"MaterializedRowMajor buffer mismatch or nonfinite for ({rows}, {cols})")
            d_f64 = mat.reshape(rows, cols).double()
            if int(q_rows.shape[0]) > 0:
                for _ in range(2):
                    d_f64 = d_f64 - (d_f64 @ q_rows.T) @ q_rows
            return d_f64
        raise ValueError(f"layer_a_dense_deltas on {spec.get('tensor_name')!r} lacks source factors")

    staged_patches: list[tuple[torch.nn.Parameter, torch.Tensor, torch.Tensor]] = []
    seen_ptrs: set[int] = set()
    with torch.no_grad():
        for spec in deltas:
            param = _resolve_param(spec["tensor_name"])
            ptr = param.data_ptr()
            if ptr in seen_ptrs:
                raise ValueError(f"aliased layer_a_dense_deltas parameter {spec['tensor_name']!r}")
            seen_ptrs.add(ptr)
            rows, cols = int(spec["rows"]), int(spec["cols"])
            if param.ndim != 2 or tuple(param.shape) != (rows, cols):
                raise ValueError(f"layer_a_dense_deltas {spec['tensor_name']!r} expected {(rows, cols)}, got {tuple(param.shape)}")
            q_rows = _extract_q_rows(spec, cols, param.device)
            delta_f64 = _extract_delta_f64(spec, rows, cols, q_rows, param.device)
            patched_f32 = (param.detach().double() + delta_f64).float()
            patched = patched_f32.to(dtype=param.dtype)
            if not torch.isfinite(patched).all():
                raise ValueError(f"nonfinite patched weight in layer_a_dense_deltas {spec['tensor_name']!r}")
            staged_patches.append((param, param.detach().clone(), patched))

        try:
            for param, _orig, patched in staged_patches:
                param.data.copy_(patched)
            yield
        finally:
            for param, orig, _patched in reversed(staged_patches):
                param.data.copy_(orig)
                int_dt = {2: torch.int16, 4: torch.int32, 8: torch.int64}[orig.element_size()]
                if not torch.equal(param.detach().contiguous().view(int_dt), orig.contiguous().view(int_dt)):
                    raise RuntimeError("failed bit-exact restoration of layer_a_dense_deltas")


@dataclass(frozen=True)
class Substrate:
    """Replay the original checkpoint without mounting a projected group."""


@dataclass(frozen=True)
class InstalledNative:
    path: Path
    installed_substrate_sha256: str


@dataclass(frozen=True)
class Overlay:
    groups: tuple[int, ...]
    executable_sha256: str
    manifest: dict
    realization: Literal["runtime"] | InstalledNative


@dataclass(frozen=True)
class StageBankSwitch:
    """A verified stage switch and the physical MLP / recurrent gate coordinates it can change."""

    activate: Callable[[str], str]
    resolve: Callable[[str], str]
    slots_by_layer: dict[int, tuple[int, ...]]
    recurrent_gates: dict[str, dict[int, tuple[torch.Tensor | None, torch.Tensor | None]]] = field(default_factory=dict)

    def __call__(self, requested: str) -> str:
        return self.activate(self.resolve(requested))

    @property
    def has_recurrent_gates(self) -> bool:
        return bool(self.recurrent_gates)

    @classmethod
    def projected(cls, activate, resolve, manifest, *, layers=None):
        slots = defaultdict(set)
        rec_gates = {}
        if manifest is not None:
            for layer_map in manifest.get("banks", {}).values():
                for layer, entries in layer_map.items():
                    for entry in entries:
                        slots[int(layer)].update(range(entry["slot_lo"], entry["slot_hi"]))
            for native in manifest.get("native_slot_replacements", ()):
                slots[native["layer_index"]].update(native["slot_indices"])
            if manifest.get("recurrent_span_gates") and layers is not None:
                rec_gates = validate_and_stage_recurrent_span_gates(
                    manifest, num_layers=len(layers), layers=layers, torch_mod=torch
                )
        return cls(
            activate,
            resolve,
            {layer: tuple(sorted(ids)) for layer, ids in slots.items()},
            rec_gates,
        )


def read_mount(field: Field) -> Substrate | Overlay:
    kind = field.get("kind").one_of({"substrate", "overlay"})
    if kind == "substrate":
        members(field, {"kind"})
        return Substrate()
    members(field, {"kind", "groups", "executable_sha256", "manifest", "realization"})
    groups = tuple(group.uint() for group in field.get("groups").items())
    if not groups or groups != tuple(sorted(set(groups))):
        field.get("groups").fail("overlay requires nonempty, strictly increasing group IDs")
    executable = sha256(field.get("executable_sha256"))
    manifest = field.get("manifest")
    pins = [pin.obj() for pin in manifest.get("pin_intents", []).items()]
    arm = field.get("realization")
    kind = arm.get("kind").one_of({"runtime", "installed_native"})
    if kind == "runtime":
        members(arm, {"kind"})
        if pins:
            arm.fail("PIN projection requires an installed native checkpoint")
        realization = "runtime"
    else:
        members(arm, {"kind", "path", "installed_substrate_sha256"})
        path = Path(identifier(arm.get("path")))
        if not path.is_absolute() or not pins:
            arm.fail("installed_native requires an absolute checkpoint path and a PIN projection")
        realization = InstalledNative(path, sha256(arm.get("installed_substrate_sha256")))
    return Overlay(groups, executable, manifest.obj(), realization)


def acquisition_resolver(request: Field, checkpoint_path: Path | None):
    """Validate the source that recorded the tokens. The stage mounts its own projection."""
    def stock(requested):
        return resolve_fallback_bank_key(requested, {})

    if "acquisition" not in request.obj():
        return stock
    origin = request.get("acquisition")
    kind = origin.get("kind").one_of({"stock", "mounted"})
    fields = {"kind", "installed_substrate_sha256"}
    members(origin, fields if kind == "stock" else fields | {"manifest_json", "manifest_sha256", "mounted_banks_sha256"})
    if sha256(origin.get("installed_substrate_sha256")) != request.get("installed_substrate_sha256").value:
        origin.fail("acquisition was recorded on a different installed substrate")
    if checkpoint_path is None:
        origin.fail("acquisition requires the installed source checkpoint")
    if kind == "stock":
        require_recurrent_release(None, checkpoint_path)
        return stock

    raw = origin.get("manifest_json").text().encode("utf-8")
    digest = sha256(origin.get("manifest_sha256"))
    if hashlib.sha256(raw).hexdigest() != digest:
        origin.fail("acquisition manifest bytes differ from their recorded digest")
    manifest = Field(parse_json(raw, origin.path), origin.path).obj()
    compat = request.get("checkpoint").get("compatibility")
    family = cartridge_family(manifest)
    if family is not None and (_parse_requested_family_hint(family) or family) != compat.get("canonical_model_family").text():
        origin.fail("acquisition manifest names a different model family")
    # The Qwen worker's Rust release verifier opens the exact original manifest.
    # Its installed-substrate and placement confirmations are checked at their source paths.
    config = read_json_object(checkpoint_path / "config.json")
    with TemporaryDirectory(prefix="portia-acquisition-") as tmp:
        path = Path(tmp) / "manifest.json"
        path.write_bytes(raw)
        return inspect_recorded_qwen_banks(manifest, checkpoint_path, path, digest, sha256(origin.get("mounted_banks_sha256")),
                                           compat.get("compute_dtype").text(), config.get("text_config", config))


def _triplet(mlp, slots):
    return mlp.gate_proj.weight[slots], mlp.up_proj.weight[slots], mlp.down_proj.weight[:, slots]


def _checked_values(live, expected, name, *, flat=False, reconstruct=False):
    # The Rust wire uses f32. Comparing the bit patterns also detects signed-zero changes.
    actual = live.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if flat:
        actual = actual.flatten()
    target = torch.as_tensor(expected, dtype=torch.float32)
    if not torch.isfinite(actual).all() or not torch.equal(actual.view(torch.int32), target.view(torch.int32)):
        raise ValueError(f"{name}: live projection differs from declared f32 coefficients")
    return actual.tolist() if reconstruct else None


def _check_base_digest(mlp, replacement):
    slots = replacement["slot_indices"]
    d = mlp.gate_proj.weight.shape[1]
    digest = hashlib.sha256(b"portia-native-base-triplet-v1\0")
    digest.update(struct.pack("<QQQ", replacement["layer_index"], d, len(slots)))
    for index in slots:
        digest.update(struct.pack("<Q", index))
        for row in _triplet(mlp, index):
            # Match compute_native_base_triplet_sha256, including canonicalizing negative zero.
            row = row.detach().cpu()
            bits = torch.where(row == 0, 0., row).to(torch.bfloat16)
            if not torch.isfinite(bits).all():
                raise ValueError("nonfinite native source row")
            digest.update(bits.contiguous().view(torch.uint16).numpy().astype("<u2", copy=False).tobytes())
    if digest.hexdigest() != replacement["expected_base_triplet_sha256"]:
        raise ValueError("native source triplet digest differs from installed checkpoint")


class _StageProjection:
    def __init__(self, model, manifest, *, exported):
        self.layers = _get_layers(model)
        self.base = manifest["base_intermediate_size"]
        self.width = manifest["widened_slots"]
        self.static = manifest.get("permanent_static", {})
        self.banks = manifest.get("banks", {})
        self.native = manifest.get("native_slot_replacements", [])
        self.readback = deepcopy(manifest)
        if manifest.get("vocab_patches") or manifest.get("softcapped_swiglu"):
            raise ValueError("stage replay cannot attest vocabulary edits or softcapped SwiGLU")
        if manifest.get("pin_intents") and not exported:
            raise ValueError("PIN stage requires a Rust-verified exported checkpoint")
        if type(self.base) is not int or self.base <= 0 or type(self.width) is not int or not 0 <= self.width <= 128:
            raise ValueError("invalid stage SwiGLU geometry")
        d = self.layers[0].mlp.gate_proj.weight.shape[1]
        self.check_shape(self.base + self.width if exported else self.base)
        for name in self.banks:
            canonical_manifest_bank(name)
        if manifest.get("recurrent_span_gates") is not None:
            validate_and_stage_recurrent_span_gates(
                manifest, num_layers=len(self.layers), d_model=d, layers=self.layers, torch_mod=torch
            )
        if self.static or any(self.banks.values()):
            # The worker validator owns the MLP tensor dimensions and bank ownership. The
            # native edit and export provenance are checked independently on live weights.
            validate_mlp_bundle_tensors(
                {"base_intermediate_size": self.base, "widened_slots": self.width,
                 "permanent_static": self.static, "banks": self.banks},
                d_model=d, base_m=self.base, num_layers=len(self.layers),
            )
        for layer_map in (self.static, *self.banks.values()):
            for entries in layer_map.values():
                for entry in entries:
                    if (entry.get("router_weights") is not None or entry.get("router_biases") is not None
                            or entry.get("post_conv_calibrated") or entry.get("pass_scale", [1., 1., 1.]) != [1., 1., 1.]):
                        raise ValueError("stage requires a plain SwiGLU row")
        seen = set()
        for rep in self.native:
            layer, slots = rep["layer_index"], rep["slot_indices"]
            if type(layer) is not int or not 0 <= layer < len(self.layers) or not slots:
                raise ValueError("invalid native stage layer or empty slot selection")
            for slot in slots:
                if type(slot) is not int or not 0 <= slot < self.base or (layer, slot) in seen:
                    raise ValueError("invalid or duplicate native stage slot")
                seen.add((layer, slot))
            if not exported:
                _check_base_digest(self.layers[layer].mlp, rep)
        self.active = "Base"

    def check_shape(self, width):
        d = self.layers[0].mlp.gate_proj.weight.shape[1]
        for block in self.layers:
            mlp = block.mlp
            if (mlp.gate_proj.weight.shape != (width, d) or mlp.up_proj.weight.shape != (width, d)
                    or mlp.down_proj.weight.shape != (d, width)):
                raise ValueError("live MLP projection dimensions disagree with stage geometry")

    def inspect(self, bank, *, reconstruct=False):
        self.check_shape(self.base + self.width)
        for index, rep in enumerate(self.native):
            rows = _triplet(self.layers[rep["layer_index"]].mlp, rep["slot_indices"])
            for key, live in zip(("gate_rows", "up_rows", "down_cols"), rows, strict=True):
                values = _checked_values(live, rep[key], key, flat=True, reconstruct=reconstruct)
                if reconstruct:
                    self.readback["native_slot_replacements"][index][key] = values
        active = self.banks.get(bank, {})
        for layer, block in enumerate(self.layers):
            coordinate = str(layer)
            occupied = []
            for entries, dest in (
                (self.static, self.readback.get("permanent_static", {})),
                (active, self.readback.get("banks", {}).get(bank, {})),
            ):
                for i, ent in enumerate(entries.get(coordinate, ())):
                    lo, hi = ent["slot_lo"], ent["slot_hi"]
                    occupied.append((lo, hi))
                    for key, live in zip(("w_gate", "w_up", "w_down"), _triplet(block.mlp, slice(lo, hi)), strict=True):
                        values = _checked_values(live, ent[key], f"{bank} L{layer}/{lo}:{hi}/{key}", reconstruct=reconstruct)
                        if reconstruct:
                            dest[coordinate][i][key] = values
            cursor = self.base
            for lo, hi in sorted(occupied) + [(self.base + self.width, self.base + self.width)]:
                if cursor < lo and any(tensor.count_nonzero().item() for tensor in _triplet(block.mlp, slice(cursor, lo))):
                    raise ValueError(f"{bank} L{layer}: unallocated widened row is nonzero")
                cursor = hi

    def overlay_export(self, bank):
        # Only bank-owned rows are mutable on the Rust-certified static export.
        for layer, entries in self.banks.get(self.active, {}).items():
            for ent in entries:
                for tensor in _triplet(self.layers[int(layer)].mlp, slice(ent["slot_lo"], ent["slot_hi"])):
                    tensor.zero_()
        # Record the new set before copying so a partial mount is also cleared on exit.
        self.active = bank
        for layer, entries in self.banks.get(bank, {}).items():
            copy_qwen_mlp_slot_entries(self.layers[int(layer)].mlp, entries, torch_mod=torch)

    @contextmanager
    def replay(self, switch):
        def activate(bank):
            canonical_manifest_bank(bank)
            switch(bank)
            self.inspect(bank)
            return bank

        for bank in ("Base", *self.banks):
            switch(bank)
            self.inspect(bank, reconstruct=True)
        activate("Base")
        yield activate, self.readback


@contextmanager
def checked_stage_mount(model, manifest):
    """Mount from stock, preflight every bank, and restore the original projections on exit."""
    if manifest is None:
        yield canonical_manifest_bank, None
        return
    with torch.no_grad():
        projection = _StageProjection(model, manifest, exported=False)
        if (
            manifest.get("widened_slots", 0) == 0
            and not manifest.get("native_slot_replacements")
            and not manifest.get("vocab_patches")
            and manifest.get("recurrent_span_gates")
        ):
            with projection.replay(canonical_manifest_bank) as checked:
                yield checked
            return
        with CartridgeBankMounter(model, manifest) as mounter, projection.replay(mounter.mount) as checked:
            yield checked


@contextmanager
def checked_exported_stage_mount(model, manifest):
    """Overlay banks on the Rust-authenticated static export, preserving its native and PIN edits."""
    with torch.no_grad():
        projection = _StageProjection(model, manifest, exported=True)
        projection.inspect("Base")
        try:
            with projection.replay(projection.overlay_export) as checked:
                yield checked
        finally:
            projection.overlay_export("Base")
            projection.inspect("Base")
