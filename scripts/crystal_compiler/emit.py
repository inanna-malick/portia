"""Commutativity-split emitter producing validated `Wire*CartridgeManifestJson`, `.safetensors` trunks, & scorecards."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from worker_common.banks import validate_mlp_bundle_tensors

from .adapters.base import ArchAdapter, FittedSlotBlock, ModelGeometry, StaticWeightEdit
from .optics import ResidencyGrade
from .solver import CompilationResult


def allocate_non_overlapping_slots(
    blocks: Sequence[FittedSlotBlock],
    *,
    base_intermediate_size: int,
) -> tuple[list[FittedSlotBlock], int]:
    """Pack `STATIC_TRUNK` slots in `[base_m .. base_m + static_w)` and reuse dynamic lanes across disjoint `banks`."""
    static_by_site: dict[str, int] = defaultdict(int)
    placed: list[FittedSlotBlock] = []

    for blk in blocks:
        if blk.residency is ResidencyGrade.STATIC_TRUNK:
            cur = base_intermediate_size + static_by_site[blk.site.wire_key]
            width = blk.num_slots
            placed.append(
                FittedSlotBlock(
                    leaf_name=blk.leaf_name,
                    site=blk.site,
                    bank=blk.bank,
                    residency=blk.residency,
                    slot_lo=cur,
                    slot_hi=cur + width,
                    w_gate=blk.w_gate,
                    w_up=blk.w_up,
                    w_down=blk.w_down,
                    metrics=blk.metrics,
                )
            )
            static_by_site[blk.site.wire_key] += width

    max_static_width = max(static_by_site.values(), default=0)
    dyn_base = base_intermediate_size + max_static_width
    dyn_by_bank_site: dict[tuple[str, str], int] = defaultdict(int)

    for blk in blocks:
        if blk.residency is ResidencyGrade.DYNAMIC_CARTRIDGE:
            key = (blk.bank, blk.site.wire_key)
            cur = dyn_base + dyn_by_bank_site[key]
            width = blk.num_slots
            placed.append(
                FittedSlotBlock(
                    leaf_name=blk.leaf_name,
                    site=blk.site,
                    bank=blk.bank,
                    residency=blk.residency,
                    slot_lo=cur,
                    slot_hi=cur + width,
                    w_gate=blk.w_gate,
                    w_up=blk.w_up,
                    w_down=blk.w_down,
                    metrics=blk.metrics,
                )
            )
            dyn_by_bank_site[key] += width

    max_dyn_width = max(dyn_by_bank_site.values(), default=0)
    widened_slots = max(1, max_static_width + max_dyn_width)
    return placed, widened_slots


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
    return entry


def build_wire_cartridge_manifest(
    geom: ModelGeometry,
    blocks: Sequence[FittedSlotBlock],
    *,
    base_intermediate_override: int | None = None,
    include_static_in_manifest: bool = True,
) -> dict[str, Any]:
    """Serialize `FittedSlotBlock`s into `WireCartridgeManifestJson` / `WireSiteCartridgeManifestJson`."""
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

    if not has_visit_coord and (manifest["banks"] or manifest.get("permanent_static")):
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

    if out_cartridge_json is not None and result.blocks:
        manifest = build_wire_cartridge_manifest(result.geom, result.blocks, include_static_in_manifest=True)
        dst = Path(out_cartridge_json)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        summary["cartridge_json"] = str(dst)

    if out_sham_cartridge_json is not None and result.sham_blocks:
        sham_manifest = build_wire_cartridge_manifest(result.geom, result.sham_blocks, include_static_in_manifest=True)
        dst_s = Path(out_sham_cartridge_json)
        dst_s.parent.mkdir(parents=True, exist_ok=True)
        dst_s.write_text(json.dumps(sham_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        summary["sham_cartridge_json"] = str(dst_s)

    if out_static_checkpoint_dir is not None and src_checkpoint_dir is not None and adapter is not None:
        static_only = [b for b in result.blocks if b.residency is ResidencyGrade.STATIC_TRUNK]
        placed_static, _ = allocate_non_overlapping_slots(
            static_only, base_intermediate_size=result.geom.base_intermediate_size
        )
        export_receipt = adapter.export_static_checkpoint(
            Path(src_checkpoint_dir),
            Path(out_static_checkpoint_dir),
            result.geom,
            placed_static,
            static_edits=static_edits,
        )
        summary["static_checkpoint"] = export_receipt
        new_base_m = int(export_receipt["upgraded_intermediate_size"])
        dyn_only = [b for b in result.blocks if b.residency is ResidencyGrade.DYNAMIC_CARTRIDGE]
        if out_dynamic_on_static_cartridge_json is not None and dyn_only:
            dyn_manifest = build_wire_cartridge_manifest(
                result.geom,
                dyn_only,
                base_intermediate_override=new_base_m,
                include_static_in_manifest=False,
            )
            dst_d = Path(out_dynamic_on_static_cartridge_json)
            dst_d.parent.mkdir(parents=True, exist_ok=True)
            dst_d.write_text(json.dumps(dyn_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            summary["dynamic_on_static_cartridge_json"] = str(dst_d)

    if out_scorecard_json is not None:
        card_payload = {
            "schema": "portia-crystal-scorecard-v1",
            "summary": summary,
            "stages": {sc.name: asdict(sc) for sc in result.scorecards},
        }
        dst_c = Path(out_scorecard_json)
        dst_c.parent.mkdir(parents=True, exist_ok=True)
        dst_c.write_text(json.dumps(card_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        summary["scorecard_json"] = str(dst_c)

    return summary
