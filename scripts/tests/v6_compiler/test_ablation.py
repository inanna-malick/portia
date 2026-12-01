#!/usr/bin/env python3
"""Adversarial offline CPU unit tests for Station S3 (`evaluate_and_prune_organ_slices`)."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
from typing import Any
import unittest

import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mech_interp.v6_compiler import (  # noqa: E402
    AblationVerdict,
    OrganAblationReport,
    OrganAblationRow,
    OrganSliceSpec,
    evaluate_and_prune_organ_slices,
)

from mech_interp.workbench.ribbon import compute_ribbon_crossfire_and_tail_margins

D_MODEL = 16
AUX_LAYER = 2
TARGET_LAYER = 4
BASE_INTERMEDIATE_SIZE = 64


def _unit_vec(coord: int, scale: float = 1.0) -> list[float]:
    vec = [0.0] * D_MODEL
    vec[coord] = float(scale)
    return vec


def _gate_vec(active_coord: int | None, active_gain: float = 30.0, bias: float = -20.0) -> list[float]:
    vec = [0.0] * D_MODEL
    vec[D_MODEL - 1] = float(bias)
    if active_coord is not None:
        vec[active_coord] = float(active_gain)
    return vec


def _make_slot_entry(
    slot_lo: int,
    slot_hi: int,
    w_gate_row: list[float],
    w_up_row: list[float],
    w_down_total: list[float],
    obligation_id: str,
) -> dict[str, Any]:
    width = slot_hi - slot_lo
    assert width >= 1
    return {
        "slot_lo": int(slot_lo),
        "slot_hi": int(slot_hi),
        "obligation_id": obligation_id,
        "w_gate": [list(w_gate_row) for _ in range(width)],
        "w_up": [list(w_up_row) for _ in range(width)],
        "w_down": [[float(w_down_total[r]) / float(width)] * width for r in range(D_MODEL)],
    }


def _build_two_rule_capture_fixture() -> tuple[dict[str, Any], dict[str, torch.Tensor], list[int], set[int]]:
    """Build deterministic 2-rule (`Read` vs `Result`, `d = 16`, `layer = 4`, `aux_layer = 2`) capture."""
    n_rows = 40
    traj_ids = [i // 2 for i in range(n_rows)]
    guard_trajs = {t for t in range(max(traj_ids) + 1) if t % 2 == 1}

    x_aux = torch.zeros((n_rows, D_MODEL), dtype=torch.float32)
    x_tgt = torch.zeros((n_rows, D_MODEL), dtype=torch.float32)
    # Non-negative coordinates with unit bias in coord 15 so all-(-20) gates give <= -20 pre-activations.
    x_aux[:, D_MODEL - 1] = 1.0
    x_tgt[:, D_MODEL - 1] = 1.0
    x_aux[0:20, 6] = 1.0
    x_aux[20:40, 7] = 1.0
    # Rows 0..19: Read rule (`coord 2 = 1.0`). Rows 20..39: Result rule (`coord 3 = 1.0`).
    x_tgt[0:20, 2] = 1.0
    x_tgt[20:40, 3] = 1.0
    # Tail Result rows (20% of Result fit & guard splits): `coord 4 = 1.0` triggers cross-firing clutch.
    x_tgt[36:40, 4] = 1.0

    meta: dict[str, Any] = {
        "model_family": "qwen3_5",
        "base_intermediate_size": BASE_INTERMEDIATE_SIZE,
        "widened_slots": 12,
        "obligations": [
            {
                "obligation_id": "R1_read",
                "bank_name": "OrientTrunk",
                "layer": TARGET_LAYER,
                "expected_mode": "Read",
                "positive_prompt_indices": list(range(0, 20)),
                "negative_prompt_indices": list(range(20, 40)),
            },
            {
                "obligation_id": "R4_result",
                "bank_name": "OrientTrunk",
                "layer": TARGET_LAYER,
                "expected_mode": "Result",
                "positive_prompt_indices": list(range(20, 40)),
                "negative_prompt_indices": list(range(0, 20)),
            },
        ],
    }
    tensors = {f"activations.{AUX_LAYER}": x_aux, f"activations.{TARGET_LAYER}": x_tgt}
    return meta, tensors, traj_ids, guard_trajs


class TestOrganSliceAblation(unittest.TestCase):
    """Station S3 blinded unit tests (`LOAD_BEARING` vs `REDUNDANT_BARNACLE` vs `ACTIVELY_HARMFUL`)."""

    def test_three_way_classification_compaction_and_immutability(self) -> None:
        meta, tensors, traj_ids, guard_trajs = _build_two_rule_capture_fixture()
        dead_gate = [-20.0] * D_MODEL

        # (a) Core router `64..68`, (b) dead barnacle `68..72` (w_gate=-20), (c) tail cross-fire clutch `72..74`.
        e_core_read = _make_slot_entry(64, 66, _gate_vec(2, 30.0, -20.0), _unit_vec(2, 1.0), _unit_vec(0, 1.0), "R1_read")
        e_core_res = _make_slot_entry(66, 68, _gate_vec(3, 30.0, -20.0), _unit_vec(3, 1.0), _unit_vec(1, 1.0), "R4_result")
        e_dead_read = _make_slot_entry(68, 70, dead_gate, _unit_vec(D_MODEL - 1, 1.0), _unit_vec(0, 1.0), "R1_read")
        e_dead_res = _make_slot_entry(70, 72, dead_gate, _unit_vec(D_MODEL - 1, 1.0), _unit_vec(1, 1.0), "R4_result")
        e_clutch = _make_slot_entry(72, 74, _gate_vec(4, 22.0, -20.0), _unit_vec(4, 1.0), _unit_vec(0, 1.1353), "R1_read")

        manifest: dict[str, Any] = {
            "model_id": "qwen3_5",
            "base_intermediate_size": BASE_INTERMEDIATE_SIZE,
            "widened_slots": 10,
            "banks": {"OrientTrunk": {str(TARGET_LAYER): [e_core_read, e_core_res, e_dead_read, e_dead_res, e_clutch]}},
        }
        manifest_snapshot = copy.deepcopy(manifest)

        organ_slices = (
            OrganSliceSpec("core_router", (("OrientTrunk", str(TARGET_LAYER), 64, 68),)),
            OrganSliceSpec("dead_barnacle", (("OrientTrunk", str(TARGET_LAYER), 68, 72),)),
            OrganSliceSpec("crossfire_clutch", (("OrientTrunk", str(TARGET_LAYER), 72, 74),)),
        )
        report = evaluate_and_prune_organ_slices(
            manifest, meta, tensors, traj_ids, guard_trajs, organ_slices, margin_eps=0.15, bleed_improvement_eps=0.50
        )

        self.assertIsInstance(report, OrganAblationReport)
        self.assertEqual(manifest, manifest_snapshot, "Caller manifest dict must never be mutated")
        self.assertIsNot(report.pruned_manifest, manifest)

        rows_by_name = {row.organ_name: row for row in report.rows}
        self.assertEqual(set(rows_by_name.keys()), {"core_router", "dead_barnacle", "crossfire_clutch"})
        for row in report.rows:
            self.assertIsInstance(row, OrganAblationRow)
            self.assertGreater(row.frobenius_norm_removed, 0.0)
            self.assertTrue(math.isfinite(row.frobenius_norm_removed))
            self.assertAlmostEqual(
                row.delta_min_q05_margin, row.ablated_min_q05_margin - row.baseline_min_q05_margin, places=5
            )

        self.assertEqual(rows_by_name["core_router"].verdict, AblationVerdict.LOAD_BEARING)
        self.assertEqual(rows_by_name["core_router"].columns_removed, 4)
        self.assertGreaterEqual(rows_by_name["core_router"].baseline_min_q05_margin, 7.95)
        self.assertLessEqual(rows_by_name["core_router"].ablated_min_q05_margin, 0.0)
        self.assertEqual(rows_by_name["core_router"].worst_rule_after_ablation, "R4_result")

        self.assertEqual(rows_by_name["dead_barnacle"].verdict, AblationVerdict.REDUNDANT_BARNACLE)
        self.assertEqual(rows_by_name["dead_barnacle"].columns_removed, 4)
        self.assertAlmostEqual(rows_by_name["dead_barnacle"].delta_min_q05_margin, 0.0, places=4)

        self.assertEqual(rows_by_name["crossfire_clutch"].verdict, AblationVerdict.ACTIVELY_HARMFUL)
        self.assertEqual(rows_by_name["crossfire_clutch"].columns_removed, 2)
        self.assertGreater(rows_by_name["crossfire_clutch"].delta_min_q05_margin, 1.5)
        self.assertLess(
            rows_by_name["crossfire_clutch"].ablated_max_bleed_l2,
            rows_by_name["crossfire_clutch"].baseline_max_bleed_l2 - 1.5,
        )

        self.assertEqual(report.baseline_columns, 10)
        self.assertEqual(report.pruned_columns, 4)
        self.assertGreater(report.pruned_min_q05_margin, report.baseline_min_q05_margin)
        self.assertLess(report.pruned_max_bleed_l2, report.baseline_max_bleed_l2)
        self.assertEqual(report.pruned_manifest["widened_slots"], 4)
        pruned_l4 = report.pruned_manifest["banks"]["OrientTrunk"][str(TARGET_LAYER)]
        self.assertEqual([(e["slot_lo"], e["slot_hi"]) for e in pruned_l4], [(64, 66), (66, 68)])

    def test_s3_crossfire_ignores_rules_without_support_in_the_selected_fold(self):
        meta, tensors, worlds, _ = _build_two_rule_capture_fixture()
        slots = [
            _make_slot_entry(64, 66, _gate_vec(2), _unit_vec(2), _unit_vec(0), 'R1_read'),
            _make_slot_entry(66, 68, _gate_vec(3), _unit_vec(3), _unit_vec(1), 'R4_result'),
        ]
        manifest = dict(banks={'OrientTrunk': {str(TARGET_LAYER): slots}})
        scores = compute_ribbon_crossfire_and_tail_margins(manifest, meta, tensors, worlds, {0})
        self.assertEqual(set(scores['rule_margin_tails']), {'R1_read'})

    def test_codependent_backup_pair_removes_at_most_one_half(self) -> None:
        meta, tensors, traj_ids, guard_trajs = _build_two_rule_capture_fixture()
        dead_gate = [-20.0] * D_MODEL

        # Duplicate backup organs A (`64..68`) and B (`68..72`) each carry R1_read at +10.5.
        # Dropping either alone keeps min_q05 at +10.0; dropping BOTH collapses R1_read to +0.5.
        a_read = _make_slot_entry(64, 66, _gate_vec(2, 30.0, -20.0), _unit_vec(2, 1.05), _unit_vec(0, 1.0), "R1_read")
        a_pad = _make_slot_entry(66, 68, dead_gate, _unit_vec(D_MODEL - 1, 1.0), _unit_vec(1, 1e-3), "R4_result")
        b_read = _make_slot_entry(68, 70, _gate_vec(2, 30.0, -20.0), _unit_vec(2, 1.05), _unit_vec(0, 1.0), "R1_read")
        b_pad = _make_slot_entry(70, 72, dead_gate, _unit_vec(D_MODEL - 1, 1.0), _unit_vec(1, 1e-3), "R4_result")
        c_res = _make_slot_entry(72, 74, _gate_vec(3, 30.0, -20.0), _unit_vec(3, 1.0), _unit_vec(1, 1.0), "R4_result")
        c_floor = _make_slot_entry(74, 76, _gate_vec(2, 30.0, -20.0), _unit_vec(2, 0.05), _unit_vec(0, 1.0), "R1_read")

        manifest: dict[str, Any] = {
            "model_id": "qwen3_5",
            "base_intermediate_size": BASE_INTERMEDIATE_SIZE,
            "widened_slots": 12,
            "banks": {"OrientTrunk": {str(TARGET_LAYER): [a_read, a_pad, b_read, b_pad, c_res, c_floor]}},
        }
        organ_slices = (
            OrganSliceSpec("backup_a", (("OrientTrunk", str(TARGET_LAYER), 64, 68),)),
            OrganSliceSpec("backup_b", (("OrientTrunk", str(TARGET_LAYER), 68, 72),)),
            OrganSliceSpec("core_result_and_floor", (("OrientTrunk", str(TARGET_LAYER), 72, 76),)),
        )

        margin_eps = 0.15
        report = evaluate_and_prune_organ_slices(
            manifest, meta, tensors, traj_ids, guard_trajs, organ_slices, margin_eps=margin_eps
        )
        rows_by_name = {row.organ_name: row for row in report.rows}
        self.assertEqual(rows_by_name["backup_a"].verdict, AblationVerdict.REDUNDANT_BARNACLE)
        self.assertEqual(rows_by_name["backup_b"].verdict, AblationVerdict.REDUNDANT_BARNACLE)
        self.assertEqual(rows_by_name["core_result_and_floor"].verdict, AblationVerdict.LOAD_BEARING)

        self.assertEqual(report.baseline_columns, 12)
        self.assertEqual(report.pruned_columns, 8)
        self.assertGreaterEqual(report.pruned_min_q05_margin, report.baseline_min_q05_margin - margin_eps)
        pruned_l4 = report.pruned_manifest["banks"]["OrientTrunk"][str(TARGET_LAYER)]
        self.assertEqual([(e["slot_lo"], e["slot_hi"]) for e in pruned_l4], [(64, 66), (66, 68), (68, 70), (70, 72)])
        self.assertEqual(report.pruned_manifest["widened_slots"], 8)

    def test_aux_layer_ribbon_and_bleed_only_harmful_compaction(self) -> None:
        meta, tensors_base, traj_ids, guard_trajs = _build_two_rule_capture_fixture()

        # 1. Orthogonal bleed-only harmful organ at `[64, 66)`: delta_min_q05 < margin_eps, bleed drop ~3.0 > 0.50.
        e_bleed = _make_slot_entry(64, 66, _gate_vec(3, 30.0, -20.0), _unit_vec(3, 0.3), _unit_vec(5, 1.0), "R1_read")
        e_read = _make_slot_entry(66, 68, _gate_vec(2, 30.0, -20.0), _unit_vec(2, 0.1), _unit_vec(0, 100.0), "R1_read")
        e_res = _make_slot_entry(68, 70, _gate_vec(3, 30.0, -20.0), _unit_vec(3, 1.0), _unit_vec(1, 1.0), "R4_result")
        bleed_manifest: dict[str, Any] = {
            "base_intermediate_size": BASE_INTERMEDIATE_SIZE,
            "widened_slots": 6,
            "banks": {"OrientTrunk": {str(TARGET_LAYER): [e_bleed, e_read, e_res]}},
        }
        bleed_slices = (
            OrganSliceSpec("orth_bleed", (("OrientTrunk", str(TARGET_LAYER), 64, 66),)),
            OrganSliceSpec("core_pair", (("OrientTrunk", str(TARGET_LAYER), 66, 70),)),
        )
        bleed_report = evaluate_and_prune_organ_slices(
            bleed_manifest, meta, tensors_base, traj_ids, guard_trajs, bleed_slices,
            margin_eps=0.15, bleed_improvement_eps=0.50,
        )
        self.assertEqual({r.organ_name: r.verdict for r in bleed_report.rows}["orth_bleed"], AblationVerdict.ACTIVELY_HARMFUL)
        self.assertEqual(bleed_report.pruned_columns, 4)
        pruned_bleed_l4 = bleed_report.pruned_manifest["banks"]["OrientTrunk"][str(TARGET_LAYER)]
        self.assertEqual([(e["slot_lo"], e["slot_hi"]) for e in pruned_bleed_l4], [(64, 66), (66, 68)])

        # 2. Multi-layer `aux_layer = 2` -> `layer = 4` dark-ribbon bridge + odd-column even ceiling (`3 -> 4`).
        r4_clean = torch.zeros((40, D_MODEL), dtype=torch.float32)
        r4_clean[:, D_MODEL - 1] = 1.0
        x4_clean = r4_clean / r4_clean.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        tensors_rib = {
            f"activations.{AUX_LAYER}": tensors_base[f"activations.{AUX_LAYER}"],
            f"activations.{TARGET_LAYER}": x4_clean,
            f"residuals.{TARGET_LAYER}": r4_clean,
        }
        l2_r = _make_slot_entry(64, 65, _gate_vec(6, 30.0, -20.0), _unit_vec(6, 1.0), _unit_vec(2, 2.0), "R1_read")
        l2_s = _make_slot_entry(65, 66, _gate_vec(7, 30.0, -20.0), _unit_vec(7, 1.0), _unit_vec(3, 2.0), "R4_result")
        l4_barn = _make_slot_entry(64, 66, [-20.0] * D_MODEL, _unit_vec(D_MODEL - 1, 1.0), _unit_vec(0, 1.0), "R1_read")
        l4_r = _make_slot_entry(66, 68, _gate_vec(2, 6.0, -10.0), _unit_vec(2, 5.0), _unit_vec(0, 20.0), "R1_read")
        l4_s = _make_slot_entry(68, 69, _gate_vec(3, 6.0, -10.0), _unit_vec(3, 5.0), _unit_vec(1, 20.0), "R4_result")
        rib_manifest: dict[str, Any] = {
            "base_intermediate_size": BASE_INTERMEDIATE_SIZE,
            "widened_slots": 6,
            "banks": {"OrientTrunk": {str(AUX_LAYER): [l2_r, l2_s], str(TARGET_LAYER): [l4_barn, l4_r, l4_s]}},
        }
        rib_slices = (
            OrganSliceSpec("ribbon_l2", (("OrientTrunk", str(AUX_LAYER), 64, 66),)),
            OrganSliceSpec("barnacle_l4", (("OrientTrunk", str(TARGET_LAYER), 64, 66),)),
            OrganSliceSpec("core_l4_odd", (("OrientTrunk", str(TARGET_LAYER), 66, 69),)),
        )
        rib_report = evaluate_and_prune_organ_slices(rib_manifest, meta, tensors_rib, traj_ids, guard_trajs, rib_slices)
        rib_verdicts = {r.organ_name: r.verdict for r in rib_report.rows}
        self.assertEqual(rib_verdicts["ribbon_l2"], AblationVerdict.LOAD_BEARING)
        self.assertEqual(rib_verdicts["barnacle_l4"], AblationVerdict.REDUNDANT_BARNACLE)
        self.assertEqual(rib_verdicts["core_l4_odd"], AblationVerdict.LOAD_BEARING)
        self.assertEqual(rib_report.pruned_columns, 5)
        self.assertEqual(rib_report.pruned_manifest["widened_slots"], 4)
        pruned_rib_l4 = rib_report.pruned_manifest["banks"]["OrientTrunk"][str(TARGET_LAYER)]
        self.assertEqual([(e["slot_lo"], e["slot_hi"]) for e in pruned_rib_l4], [(64, 66), (66, 67)])

    def test_fail_closed_validation_on_unknown_or_overlapping_spans(self) -> None:
        meta, tensors, traj_ids, guard_trajs = _build_two_rule_capture_fixture()
        e0 = _make_slot_entry(64, 66, _gate_vec(2, 30.0, -20.0), _unit_vec(2, 1.0), _unit_vec(0, 1.0), "R1_read")
        e1 = _make_slot_entry(66, 68, _gate_vec(3, 30.0, -20.0), _unit_vec(3, 1.0), _unit_vec(1, 1.0), "R4_result")
        manifest: dict[str, Any] = {
            "base_intermediate_size": BASE_INTERMEDIATE_SIZE,
            "widened_slots": 4,
            "banks": {"OrientTrunk": {str(TARGET_LAYER): [e0, e1]}},
        }
        snapshot = copy.deepcopy(manifest)

        invalid_cases = [
            (OrganSliceSpec("bad_bank", (("MissingBank", str(TARGET_LAYER), 64, 66),)),),
            (OrganSliceSpec("bad_layer", (("OrientTrunk", "99", 64, 66),)),),
            (OrganSliceSpec("bad_range", (("OrientTrunk", str(TARGET_LAYER), 80, 84),)),),
            (OrganSliceSpec("straddled", (("OrientTrunk", str(TARGET_LAYER), 65, 67),)),),
            (
                OrganSliceSpec("overlap_a", (("OrientTrunk", str(TARGET_LAYER), 64, 68),)),
                OrganSliceSpec("overlap_b", (("OrientTrunk", str(TARGET_LAYER), 66, 68),)),
            ),
        ]
        for bad_slices in invalid_cases:
            with self.subTest(bad_slices=bad_slices):
                with self.assertRaises(ValueError):
                    evaluate_and_prune_organ_slices(manifest, meta, tensors, traj_ids, guard_trajs, bad_slices)
                self.assertEqual(manifest, snapshot)


if __name__ == "__main__":
    unittest.main()
