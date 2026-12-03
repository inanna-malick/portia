"""Verify live SwiGLU rows for Rust-allocated stage projections during forced token replay."""

from collections import defaultdict
from collections.abc import Callable
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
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
    validate_mlp_bundle_tensors,
)
from worker_common.checkpoint.verified_banks import inspect_recorded_qwen_banks, require_recurrent_release
from worker_common.checkpoint.family import _parse_requested_family_hint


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
    """A verified stage switch and the physical MLP coordinates it can change."""

    activate: Callable[[str], str]
    resolve: Callable[[str], str]
    slots_by_layer: dict[int, tuple[int, ...]]

    def __call__(self, requested: str) -> str:
        return self.activate(self.resolve(requested))

    @classmethod
    def projected(cls, activate, resolve, manifest):
        slots = defaultdict(set)
        if manifest is not None:
            for layer_map in manifest.get("banks", {}).values():
                for layer, entries in layer_map.items():
                    for entry in entries:
                        slots[int(layer)].update(range(entry["slot_lo"], entry["slot_hi"]))
            for native in manifest.get("native_slot_replacements", ()):
                slots[native["layer_index"]].update(native["slot_indices"])
        return cls(activate, resolve, {layer: tuple(sorted(ids)) for layer, ids in slots.items()})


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
