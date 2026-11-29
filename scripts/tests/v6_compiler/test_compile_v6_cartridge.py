"""Offline unit tests for `v6_compiler.compile_v6_cartridge` orchestration helpers."""
from __future__ import annotations

import unittest
import torch
import torch.nn.functional as F

from mech_interp.v6_compiler import build_orient_ablation_slices, fuse_v6_manifest_two_tier


def _make_diode_entry(lo: int, d: int, dir_idx: int, amp: float = 0.25) -> dict:
    wg = torch.zeros((2, d), dtype=torch.float32)
    wu = torch.zeros((2, d), dtype=torch.float32)
    wd = torch.zeros((d, 2), dtype=torch.float32)
    wg[:, dir_idx] = 6.0
    wu[:, dir_idx] = 1.0
    wd[(dir_idx + 1) % d, :] = amp
    return {
        "slot_lo": lo,
        "slot_hi": lo + 2,
        "w_gate": wg.tolist(),
        "w_up": wu.tolist(),
        "w_down": wd.tolist(),
    }


class TestCompileV6CartridgeOrchestration(unittest.TestCase):
    def test_build_orient_ablation_slices_isolates_aux_machine1_and_eyelid_without_touching_core_router(self) -> None:
        d = 8
        manifest = {
            "base_intermediate_size": 32,
            "banks": {
                "OrientTrunk": {
                    "15": [_make_diode_entry(32, d, 0), _make_diode_entry(34, d, 1)],
                    "19": [_make_diode_entry(32, d, 2)],
                    "22": [_make_diode_entry(32, d, 3), _make_diode_entry(34, d, 4), _make_diode_entry(36, d, 5)],
                }
            },
        }
        slices = build_orient_ablation_slices(manifest, aux_layer=15, target_layer=22, core_target_entry_count=2)
        names = [s.organ_name for s in slices]
        self.assertEqual(names, ["aux_L15_wire_00", "aux_L15_wire_01", "machine1_orient_recv_L19", "machine1_final_gqa_eyelid"])
        self.assertEqual(slices[-1].spans, (("OrientTrunk", "22", 36, 38),))

    def test_fuse_v6_manifest_two_tier_merges_capture_and_supplemental_layers_into_single_base_bank(self) -> None:
        d = 8
        base_m = 16
        # Orthogonal positive bank vectors so reverse-bias gates separate cleanly
        x_cap_15 = torch.zeros((12, d), dtype=torch.float32)
        x_cap_22 = torch.zeros((12, d), dtype=torch.float32)
        row_banks = ["OrientTrunk"] * 6 + ["ModePayload:Read"] * 6
        x_cap_15[:6, 0] = 2.0
        x_cap_15[6:, 1] = 2.0
        x_cap_22[:6, 2] = 2.0
        x_cap_22[6:, 3] = 2.0

        # Negative bias on off-bank coordinates
        e_orient_15 = _make_diode_entry(base_m, d, 0, amp=0.05)
        e_orient_15["w_gate"][0][1] = e_orient_15["w_gate"][1][1] = -8.0
        e_orient_22 = _make_diode_entry(base_m, d, 2, amp=0.05)
        e_orient_22["w_gate"][0][3] = e_orient_22["w_gate"][1][3] = -8.0
        e_read_22 = _make_diode_entry(base_m, d, 3, amp=0.05)
        e_read_22["w_gate"][0][2] = e_read_22["w_gate"][1][2] = -8.0

        # Supplemental layer 18 (`Station S2`)
        e_obs_18 = _make_diode_entry(base_m, d, 4, amp=0.05)
        e_obs_18["w_gate"][0][5] = e_obs_18["w_gate"][1][5] = -8.0
        e_read_18 = _make_diode_entry(base_m, d, 5, amp=0.05)
        e_read_18["w_gate"][0][4] = e_read_18["w_gate"][1][4] = -8.0

        x_supp_18 = torch.zeros((10, d), dtype=torch.float32)
        supp_banks = ["Prefill:ToolObs"] * 5 + ["ModePayload:Read"] * 5
        x_supp_18[:5, 4] = 2.0
        x_supp_18[5:, 5] = 2.0

        manifest = {
            "base_intermediate_size": base_m,
            "widened_slots": 2,
            "banks": {
                "OrientTrunk": {"15": [e_orient_15], "22": [e_orient_22]},
                "Prefill:ToolObs": {"18": [e_obs_18]},
                "ModePayload:Read": {"18": [e_read_18], "22": [e_read_22]},
            },
        }
        tensors = {"activations.15": x_cap_15, "activations.22": x_cap_22}
        fused = fuse_v6_manifest_two_tier(manifest, tensors, row_banks, {"18": (supp_banks, x_supp_18)})
        stat = fused["static_manifest"]
        self.assertEqual(list(stat["banks"].keys()), ["Base"])
        self.assertEqual(sorted(stat["banks"]["Base"].keys(), key=int), ["15", "18", "22"])
        self.assertLessEqual(fused["max_cross_bank_leak_l2_f32"], 0.03)
        self.assertLessEqual(fused["max_bisimulation_error_l2_bf16"], 0.08)
        # Verify disjoint slot packing on layer 18 and layer 22
        l18 = stat["banks"]["Base"]["18"]
        self.assertEqual([(e["slot_lo"], e["slot_hi"]) for e in l18], [(16, 18), (18, 20)])


if __name__ == "__main__":
    unittest.main()
