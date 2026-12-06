"""Commutativity-split emitter producing validated `Wire*CartridgeManifestJson`, `.safetensors` trunks, & scorecards."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from worker_common.banks import validate_mlp_bundle_tensors

from .adapters.base import (
    ArchAdapter,
    FittedSlotBlock,
    ModelGeometry,
    StaticWeightEdit,
    allocate_non_overlapping_slots,
)
from .optics import ResidencyGrade
from .solver import CompilationResult


def _slot_entry_dict(blk: FittedSlotBlock) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "slot_lo": blk.slot_lo,
        "slot_hi": blk.slot_hi,
        "w_gate": blk.w_gate.tolist(),
        "w_up": blk.w_up.tolist(),
        "w_down": blk.w_down.tolist(),
    }
    if blk.site.pass_scale is not None:
        entry["pass_scale"] = list(blk.site.pass_scale)
    if blk.post_conv_calibrated:
        entry["post_conv_calibrated"] = True
    if blk.router_weights is not None:
        entry["router_weights"] = blk.router_weights.tolist()
    if blk.router_biases is not None:
        entry["router_biases"] = blk.router_biases.tolist()
    return entry


def build_wire_cartridge_manifest(
    geom: ModelGeometry,
    blocks: Sequence[FittedSlotBlock],
    *,
    adapter: ArchAdapter | None = None,
    base_intermediate_override: int | None = None,
    include_static_in_manifest: bool = True,
    vocab_patches: Sequence[dict[str, Any]] = (),
    inkling_brakes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize `FittedSlotBlock`s into `WireCartridgeManifestJson` / `WireSiteCartridgeManifestJson`.

    Preserves `widened_slots == 0` when `eff_blocks` is empty so alcove/vocab-only Inkling manifests validate
    cleanly across both Python (`sidecar_banks/manifest.py`) and Rust (`manifest.rs:359-373`).
    """
    eff_blocks = [
        b for b in blocks if include_static_in_manifest or b.residency is ResidencyGrade.DYNAMIC_CARTRIDGE
    ]
    base_m = base_intermediate_override if base_intermediate_override is not None else geom.base_intermediate_size
    placed, widened_slots = allocate_non_overlapping_slots(eff_blocks, base_intermediate_size=base_m)

    permanent_static: dict[str, list[dict[str, Any]]] = defaultdict(list)
    banks: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    has_visit_coord = False

    for blk in placed:
        key = blk.site.wire_key
        if blk.site.visit is not None:
            has_visit_coord = True
        entry = _slot_entry_dict(blk)
        if blk.residency is ResidencyGrade.STATIC_TRUNK:
            permanent_static[key].append(entry)
        else:
            banks[blk.bank][key].append(entry)

    manifest: dict[str, Any] = {
        "model_id": geom.model_id,
        "base_intermediate_size": base_m,
        "widened_slots": widened_slots,
        "banks": {b: dict(lmap) for b, lmap in sorted(banks.items())},
    }
    if permanent_static:
        manifest["permanent_static"] = dict(sorted(permanent_static.items()))
    if geom.gate_softcap is not None and geom.up_softcap is not None:
        manifest["softcapped_swiglu"] = {
            "gate_softcap": float(geom.gate_softcap),
            "up_softcap": float(geom.up_softcap),
        }
    if vocab_patches:
        manifest["vocab_patches"] = list(vocab_patches)
    if inkling_brakes is not None:
        manifest["inkling_brakes"] = dict(inkling_brakes)

    if manifest["banks"] or manifest.get("permanent_static") or vocab_patches or inkling_brakes is not None:
        if adapter is not None:
            adapter.validate_manifest(manifest, geom, base_m=base_m)
        elif not has_visit_coord and (manifest["banks"] or manifest.get("permanent_static")):
            validate_mlp_bundle_tensors(
                manifest,
                d_model=geom.d_model,
                base_m=base_m,
                num_layers=geom.num_layers,
            )
    return manifest


def emit_compilation_artifacts(
    result: CompilationResult,
    *,
    adapter: ArchAdapter | None = None,
    out_cartridge_json: Path | str | None = None,
    out_scorecard_json: Path | str | None = None,
    out_sham_cartridge_json: Path | str | None = None,
    src_checkpoint_dir: Path | str | None = None,
    out_static_checkpoint_dir: Path | str | None = None,
    out_dynamic_on_static_cartridge_json: Path | str | None = None,
    static_edits: Sequence[StaticWeightEdit] = (),
) -> dict[str, Any]:
    """Emit all requested artifacts for the `2 x 2` Complementary Matrix (`Static .safetensors ⊕ Cartridge`)."""
    summary: dict[str, Any] = {
        "model_id": result.geom.model_id,
        "family": result.geom.family,
        "accepted_organs": len(result.blocks),
        "static_trunk_organs": sum(1 for b in result.blocks if b.residency is ResidencyGrade.STATIC_TRUNK),
        "dynamic_cartridge_organs": sum(1 for b in result.blocks if b.residency is ResidencyGrade.DYNAMIC_CARTRIDGE),
    }

    if out_scorecard_json is not None:
        card_payload = {
            "schema": "portia-crystal-scorecard-v1",
            "summary": dict(summary),
            "stages": {sc.name: asdict(sc) for sc in result.scorecards},
        }
        dst_c = Path(out_scorecard_json)
        dst_c.parent.mkdir(parents=True, exist_ok=True)
        dst_c.write_text(json.dumps(card_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        summary["scorecard_json"] = str(dst_c)

    has_any_payload = bool(result.blocks or result.vocab_patches or result.inkling_brakes is not None)
    if out_cartridge_json is not None:
        if not has_any_payload:
            raise RuntimeError(
                f"Cannot emit executable cartridge to {out_cartridge_json}: 0 organs/patches passed Fit/Guard gates"
            )
        manifest = build_wire_cartridge_manifest(
            result.geom,
            result.blocks,
            adapter=adapter,
            include_static_in_manifest=True,
            vocab_patches=result.vocab_patches,
            inkling_brakes=result.inkling_brakes,
        )
        dst = Path(out_cartridge_json)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        summary["cartridge_json"] = str(dst)

    if out_sham_cartridge_json is not None and (result.sham_blocks or result.vocab_patches or result.inkling_brakes is not None):
        sham_manifest = build_wire_cartridge_manifest(
            result.geom,
            result.sham_blocks,
            adapter=adapter,
            include_static_in_manifest=True,
            vocab_patches=result.vocab_patches,
            inkling_brakes=result.inkling_brakes,
        )
        dst_s = Path(out_sham_cartridge_json)
        dst_s.parent.mkdir(parents=True, exist_ok=True)
        dst_s.write_text(json.dumps(sham_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        summary["sham_cartridge_json"] = str(dst_s)

    if out_static_checkpoint_dir is not None:
        eff_src = Path(src_checkpoint_dir) if src_checkpoint_dir is not None else result.geom.checkpoint_dir
        if eff_src is None or not eff_src.is_dir() or adapter is None:
            raise ValueError(
                f"out_static_checkpoint_dir ({out_static_checkpoint_dir}) requires a resolved local src_checkpoint_dir and adapter"
            )
        static_only = [b for b in result.blocks if b.residency is ResidencyGrade.STATIC_TRUNK]
        placed_static, _ = allocate_non_overlapping_slots(
            static_only, base_intermediate_size=result.geom.base_intermediate_size
        )
        merged_edits = (*result.static_edits, *static_edits)
        export_receipt = adapter.export_static_checkpoint(
            eff_src,
            Path(out_static_checkpoint_dir),
            result.geom,
            placed_static,
            static_edits=merged_edits,
        )
        summary["static_checkpoint"] = export_receipt
        new_base_m = int(export_receipt["upgraded_intermediate_size"])
        dyn_only = [b for b in result.blocks if b.residency is ResidencyGrade.DYNAMIC_CARTRIDGE]
        if out_dynamic_on_static_cartridge_json is not None and (
            dyn_only or result.vocab_patches or result.inkling_brakes is not None
        ):
            dyn_manifest = build_wire_cartridge_manifest(
                result.geom,
                dyn_only,
                adapter=adapter,
                base_intermediate_override=new_base_m,
                include_static_in_manifest=False,
                vocab_patches=result.vocab_patches,
                inkling_brakes=result.inkling_brakes,
            )
            dst_d = Path(out_dynamic_on_static_cartridge_json)
            dst_d.parent.mkdir(parents=True, exist_ok=True)
            dst_d.write_text(json.dumps(dyn_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            summary["dynamic_on_static_cartridge_json"] = str(dst_d)

    return summary
