"""Adversarial offline CPU tests for Station S4 cross-bank static manifest fusion."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
from typing import Any, Sequence
import unittest

import torch
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mech_interp.v6_compiler.static_fusion import fuse_banks_into_static_manifest, fusion_capture_indices
from mech_interp.v6_compiler.types import StaticFusionReceipt
from worker_common.banks import validate_mlp_bundle_tensors

DYNAMIC_BANKS: tuple[str, ...] = (
    "Prefill:ToolObs",
    "OrientTrunk",
    "ModePlan:Read",
    "ModePayload:Read",
)


def _random_orthogonal(d: int, generator: torch.Generator) -> torch.Tensor:
    q64, r64 = torch.linalg.qr(torch.randn(d, d, generator=generator, dtype=torch.float64))
    diag_sign = torch.where(torch.diag(r64) >= 0.0, 1.0, -1.0)
    return (q64 * diag_sign.unsqueeze(0)).to(dtype=torch.float32)


def _eval_entries_f32(x: torch.Tensor, entries: Sequence[dict[str, Any]]) -> torch.Tensor:
    x_f32 = x.to(dtype=torch.float32)
    dh = torch.zeros_like(x_f32)
    for ent in entries:
        wg = torch.as_tensor(ent["w_gate"], dtype=torch.float32, device=x_f32.device)
        wu = torch.as_tensor(ent["w_up"], dtype=torch.float32, device=x_f32.device)
        wd = torch.as_tensor(ent["w_down"], dtype=torch.float32, device=x_f32.device)
        dh = dh + F.linear(F.silu(F.linear(x_f32, wg)) * F.linear(x_f32, wu), wd)
    return dh


def _eval_entries_bf16(x: torch.Tensor, entries: Sequence[dict[str, Any]]) -> torch.Tensor:
    x_f32 = x.to(dtype=torch.float32)
    if not entries:
        return torch.zeros_like(x_f32)
    ordered = sorted(entries, key=lambda e: (int(e["slot_lo"]), int(e["slot_hi"])))
    wg = torch.cat([torch.as_tensor(e["w_gate"], dtype=torch.float32, device=x_f32.device) for e in ordered], dim=0).to(torch.bfloat16)
    wu = torch.cat([torch.as_tensor(e["w_up"], dtype=torch.float32, device=x_f32.device) for e in ordered], dim=0).to(torch.bfloat16)
    wd = torch.cat([torch.as_tensor(e["w_down"], dtype=torch.float32, device=x_f32.device) for e in ordered], dim=1).to(torch.bfloat16)
    xb = x_f32.to(dtype=torch.bfloat16)
    return F.linear(F.silu(F.linear(xb, wg)) * F.linear(xb, wu), wd).to(dtype=torch.float32)


def _compute_dynamic_bank_switched_bf16(
    manifest: dict[str, Any], x: torch.Tensor, row_banks: Sequence[str], layer: str
) -> torch.Tensor:
    banks = manifest.get("banks", {})
    out = torch.zeros_like(x, dtype=torch.float32)
    for i, bank_name in enumerate(row_banks):
        entries = (banks.get(bank_name) or {}).get(layer) or []
        if entries:
            out[i : i + 1] = _eval_entries_bf16(x[i : i + 1], entries)
    return out


def _make_slot_entry(
    base_m: int, wg: torch.Tensor, wu: torch.Tensor, wd: torch.Tensor
) -> dict[str, Any]:
    return {
        "slot_lo": base_m,
        "slot_hi": base_m + int(wg.shape[0]),
        "w_gate": wg.tolist(),
        "w_up": wu.tolist(),
        "w_down": wd.tolist(),
    }


def _build_contaminated_layer_fixture(
    seed: int, *, d: int = 48, base_m: int = 128
) -> tuple[torch.Tensor, list[str], dict[str, list[dict[str, Any]]], dict[str, list[int]]]:
    """Construct an O(d)-rotated N=64 trace where each dynamic bank is clean intra-bank
    yet leaks strongly (||dh||_2 > 5.0) onto other banks via a shared nuisance feature."""
    n_rows = 64
    row_banks = [b for b in DYNAMIC_BANKS for _ in range(13)] + ["Base"] * 12
    gen = torch.Generator().manual_seed(seed)
    q_rot = _random_orthogonal(d, gen)

    v = torch.zeros(n_rows, d, dtype=torch.float32)
    v[:, 0] = 3.0
    v[:, 19:] = F.normalize(torch.randn(n_rows, d - 19, generator=gen, dtype=torch.float32), dim=-1) * 1.4

    angles = torch.linspace(-0.45, 0.45, steps=6, dtype=torch.float32)
    pos_indices_by_bank: dict[str, list[int]] = {}
    for k, bank_name in enumerate(DYNAMIC_BANKS):
        lo = k * 13
        pos_idx, intra_idx = list(range(lo, lo + 6)), list(range(lo + 6, lo + 13))
        pos_indices_by_bank[bank_name] = pos_idx
        v[pos_idx, 1 + 2 * k] = 3.0
        v[pos_idx, 2 + 2 * k] = 1.6 * torch.sin(angles)
        v[pos_idx, 18] = 1.6 * torch.cos(angles)
        v[pos_idx, 13 + k] = 3.0
        v[intra_idx, 9 + k] = 3.0
        v[intra_idx, 18] = 1.6

    for k in range(len(DYNAMIC_BANKS)):
        next_intra = list(range(((k + 1) % 4) * 13 + 6, ((k + 1) % 4) * 13 + 11))
        base_victims = list(range(52 + 3 * k, 52 + 3 * k + 3))
        v[next_intra + base_victims, 13 + k] = 5.2

    v[52:64, 17] = 2.5
    v[52:64, 18] = 1.6
    x = (v / v.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()) @ q_rot.T

    entries_by_bank: dict[str, list[dict[str, Any]]] = {}
    for k, bank_name in enumerate(DYNAMIC_BANKS):
        wg_c = torch.zeros(1, d, dtype=torch.float32)
        wg_c[0, 0], wg_c[0, 13 + k] = -3.0, 4.1
        wu_c = torch.zeros(1, d, dtype=torch.float32)
        wu_c[0, 13 + k], wu_c[0, 2 + 2 * k] = 0.22, 0.16
        wd_c = torch.zeros(d, 1, dtype=torch.float32)
        wd_c[20 + k, 0] = 0.55
        entries_by_bank[bank_name] = [_make_slot_entry(base_m, wg_c @ q_rot.T, wu_c @ q_rot.T, q_rot @ wd_c)]
    return x, row_banks, entries_by_bank, pos_indices_by_bank


class StaticFusionTests(unittest.TestCase):
    def test_capture_sampler_preserves_rare_and_over_budget_active_rows(self):
        labels = ['OrientTrunk'] * 640 + ['Base'] * 641
        slot = dict(w_gate=[[1.]], w_up=[[1.]], w_down=[[1.]])
        manifest = dict(banks={'OrientTrunk': {'2': [slot]}})
        rows = torch.zeros(len(labels), 1)
        rows[639] = 1.
        keep = fusion_capture_indices(manifest, {'activations.2': rows}, labels, device='cpu')
        self.assertIn(639, keep)
        self.assertEqual(len(keep), 640)
        rows[:400] = 1.
        keep = fusion_capture_indices(manifest, {'activations.2': rows}, labels, device='cpu')
        self.assertTrue(set(range(400)).issubset(keep))
        self.assertIn(639, keep)
        self.assertGreaterEqual(len(set(range(400, 639)).intersection(keep)), 1)

    def test_source_slot_overlap_and_absent_off_bank_rows_fail_closed(self):
        read = 'ModePayload:Read'
        weights = dict(slot_lo=8, slot_hi=9, w_gate=[[0.]], w_up=[[0.]], w_down=[[0.]])
        manifest = dict(base_intermediate_size=8, widened_slots=2, banks={read: {'0': [weights]}})
        tensors = {'activations.0': torch.ones(2, 1)}
        with self.assertRaisesRegex(ValueError, 'Permanent static and dynamic slots overlap on layer 0'):
            fuse_banks_into_static_manifest(dict(manifest, permanent_static={'0': [weights]}), tensors, [read, 'Base'])
        weights.update(w_gate=[[1.]], w_up=[[1.]], w_down=[[1.]])
        with self.assertRaisesRegex(ValueError, 'no off-bank rows for ModePayload:Read on layer 0'):
            fuse_banks_into_static_manifest(manifest, tensors, [read, read])

    def test_packed_capacity_uses_worker_limit_not_dynamic_bank_maximum(self):
        for width in (64, 65, 66):
            entry = dict(slot_lo=8, slot_hi=8 + width, w_gate=[[0.]] * width, w_up=[[0.]] * width, w_down=[[0.] * width])
            labels = ['OrientTrunk', 'ModePayload:Read']
            manifest = dict(base_intermediate_size=8, widened_slots=width, banks={name: {'0': [entry]} for name in labels})
            args = manifest, {'activations.0': torch.ones(2, 1)}, labels
            if width == 64:
                self.assertEqual(fuse_banks_into_static_manifest(*args).total_static_slots, 128)
            else:
                with self.assertRaisesRegex(ValueError, 'widened_slots'):
                    fuse_banks_into_static_manifest(*args)

    def test_four_bank_cross_contaminated_refit_passes_bf16_bisimulation(self) -> None:
        d, n_rows, base_m = 48, 64, 128
        x18, row_banks, ents18, pos_by_bank = _build_contaminated_layer_fixture(1801, d=d, base_m=base_m)
        x22, row_banks_22, ents22, _ = _build_contaminated_layer_fixture(2202, d=d, base_m=base_m)
        self.assertEqual((row_banks, len(row_banks)), (row_banks_22, n_rows))
        self.assertEqual(set(row_banks), {*DYNAMIC_BANKS, "Base"})

        manifest: dict[str, Any] = {
            "model_id": "qwen3_5",
            "base_intermediate_size": base_m,
            "widened_slots": 4,
            "banks": {b: {"18": ents18[b], "22": ents22[b]} for b in DYNAMIC_BANKS},
        }
        validate_mlp_bundle_tensors(manifest, d_model=d, base_m=base_m, num_layers=28)
        tensors = {"activations.18": x18, "activations.22": x22}

        for layer, x_l, ents_l in (("18", x18, ents18), ("22", x22, ents22)):
            naive_concat: list[dict[str, Any]] = []
            for idx_b, bank_name in enumerate(DYNAMIC_BANKS):
                ent = ents_l[bank_name][0]
                dh_all = _eval_entries_f32(x_l, [ent]).norm(dim=-1)
                pos_idx = pos_by_bank[bank_name]
                intra_neg = [i for i, rb in enumerate(row_banks) if rb == bank_name and i not in pos_idx]
                cross_neg = [i for i, rb in enumerate(row_banks) if rb != bank_name]
                self.assertGreater(float(dh_all[pos_idx].min().item()), 1.2)
                self.assertGreater(float(dh_all[pos_idx].std().item()), 0.10)
                self.assertLessEqual(float(dh_all[intra_neg].max().item()), 1e-4)
                self.assertGreater(float(dh_all[cross_neg].max().item()), 5.0)
                naive_concat.append(dict(ent, slot_lo=base_m + idx_b, slot_hi=base_m + idx_b + 1))
            dh_dyn = _compute_dynamic_bank_switched_bf16(manifest, x_l, row_banks, layer)
            dh_naive = _eval_entries_bf16(x_l, naive_concat)
            self.assertGreater(float((dh_naive - dh_dyn).norm(dim=-1).max().item()), 5.0)

        manifest_before = copy.deepcopy(manifest)
        receipt = fuse_banks_into_static_manifest(
            manifest, tensors, row_banks, bisimulation_tol_bf16=0.10, max_cross_bank_leak_f32=0.03
        )
        self.assertEqual(manifest, manifest_before)
        self.assertIsInstance(receipt, StaticFusionReceipt)
        self.assertLessEqual(receipt.max_bisimulation_error_l2_bf16, 0.10)
        self.assertLessEqual(receipt.max_cross_bank_leak_l2_f32, 0.03)
        self.assertEqual(set(receipt.layers_fused), {"18", "22"})
        self.assertTrue(set(DYNAMIC_BANKS).issubset(set(receipt.banks_fused)))

        static_manifest = receipt.static_manifest
        self.assertEqual(static_manifest["banks"], {})
        validate_mlp_bundle_tensors(static_manifest, d_model=d, base_m=base_m, num_layers=28)
        self.assertEqual(static_manifest.get("base_intermediate_size"), base_m)
        base_layers = static_manifest["permanent_static"]
        self.assertEqual(set(base_layers.keys()), {"18", "22"})
        widened_slots = int(static_manifest["widened_slots"])
        self.assertGreaterEqual(widened_slots, 4)

        base_row_idx = [i for i, rb in enumerate(row_banks) if rb == "Base"]
        for layer, x_l in (("18", x18), ("22", x22)):
            entries_sorted = sorted(base_layers[layer], key=lambda e: (int(e["slot_lo"]), int(e["slot_hi"])))
            self.assertTrue(len(entries_sorted) >= 1)
            cursor = base_m
            for ent in entries_sorted:
                lo, hi = int(ent["slot_lo"]), int(ent["slot_hi"])
                self.assertEqual(lo, cursor)
                self.assertGreater(hi, lo)
                span = hi - lo
                wg_t = torch.as_tensor(ent["w_gate"], dtype=torch.float32)
                wu_t = torch.as_tensor(ent["w_up"], dtype=torch.float32)
                wd_t = torch.as_tensor(ent["w_down"], dtype=torch.float32)
                self.assertEqual((tuple(wg_t.shape), tuple(wu_t.shape), tuple(wd_t.shape)), ((span, d), (span, d), (d, span)))
                self.assertTrue(bool(torch.isfinite(wg_t).all() and torch.isfinite(wu_t).all() and torch.isfinite(wd_t).all()))
                cursor = hi
            self.assertEqual(cursor - base_m, 4)
            self.assertLessEqual(cursor - base_m, widened_slots)

            dh_dyn_bf16 = _compute_dynamic_bank_switched_bf16(manifest, x_l, row_banks, layer)
            dh_static_bf16 = _eval_entries_bf16(x_l, entries_sorted)
            dh_static_f32 = _eval_entries_f32(x_l, entries_sorted)
            self.assertLessEqual(float((dh_static_bf16 - dh_dyn_bf16).norm(dim=-1).max().item()), 0.10)
            self.assertLessEqual(float(dh_static_bf16[base_row_idx].norm(dim=-1).max().item()), 0.03)
            self.assertLessEqual(float(dh_static_f32[base_row_idx].norm(dim=-1).max().item()), 0.03)

    def test_clean_entries_preserved_unchanged(self) -> None:
        d, n_rows, base_m = 48, 24, 128
        row_banks = ["OrientTrunk"] * 8 + ["ModePlan:Read"] * 8 + ["Base"] * 8
        x = torch.zeros(n_rows, d, dtype=torch.float32)
        x[:, 0] = 3.0
        x[0:4, 1] = 3.0
        x[8:12, 2] = 3.0

        def clean_entry(feat_col: int, out_col: int) -> dict[str, Any]:
            wg, wu, wd = torch.zeros(1, d), torch.zeros(1, d), torch.zeros(d, 1)
            wg[0, 0], wg[0, feat_col], wu[0, feat_col], wd[out_col, 0] = -4.0, 5.5, 0.30, 0.60
            return _make_slot_entry(base_m, wg, wu, wd)

        e_orient, e_plan = clean_entry(1, 10), clean_entry(2, 11)
        manifest = {
            "base_intermediate_size": base_m,
            "widened_slots": 2,
            "banks": {"OrientTrunk": {"22": [e_orient]}, "ModePlan:Read": {"22": [e_plan]}},
        }
        receipt = fuse_banks_into_static_manifest(
            manifest, {"activations.22": x}, row_banks, bisimulation_tol_bf16=0.08, max_cross_bank_leak_f32=0.03
        )
        fused = sorted(receipt.static_manifest["permanent_static"]["22"], key=lambda e: int(e["slot_lo"]))
        wg_f = torch.cat([torch.as_tensor(e["w_gate"], dtype=torch.float32) for e in fused], dim=0)
        wu_f = torch.cat([torch.as_tensor(e["w_up"], dtype=torch.float32) for e in fused], dim=0)
        wd_f = torch.cat([torch.as_tensor(e["w_down"], dtype=torch.float32) for e in fused], dim=1)
        self.assertEqual(tuple(wg_f.shape), (2, d))
        for orig in (e_orient, e_plan):
            wg_o = torch.tensor(orig["w_gate"], dtype=torch.float32)[0]
            wu_o = torch.tensor(orig["w_up"], dtype=torch.float32)[0]
            wd_o = torch.tensor(orig["w_down"], dtype=torch.float32)[:, 0]
            hits = [
                c for c in range(2)
                if torch.allclose(wg_f[c], wg_o, atol=1e-5)
                and torch.allclose(wu_f[c], wu_o, atol=1e-5)
                and torch.allclose(wd_f[:, c], wd_o, atol=1e-5)
            ]
            self.assertEqual(len(hits), 1)

    def test_inseparable_identical_vector_cross_bank_collision_fails_closed(self) -> None:
        d, n_rows, base_m = 48, 16, 128
        row_banks = ["OrientTrunk", "ModePayload:Read"] + ["OrientTrunk"] * 3 + ["ModePayload:Read"] * 3 + ["Base"] * 8
        gen = torch.Generator().manual_seed(9901)
        x = torch.zeros(n_rows, d, dtype=torch.float32)
        x[:, 0] = 3.0
        x[:, 10:30] = 0.25 * torch.randn(n_rows, 20, generator=gen, dtype=torch.float32)
        shared_vec = torch.zeros(d, dtype=torch.float32)
        shared_vec[0], shared_vec[1] = 3.0, 3.5
        x[0] = shared_vec
        x[1] = shared_vec.clone()
        self.assertTrue(torch.equal(x[0], x[1]))

        def colliding_entry(out_col: int) -> dict[str, Any]:
            wg, wu, wd = torch.zeros(1, d), torch.zeros(1, d), torch.zeros(d, 1)
            wg[0, 0], wg[0, 1], wu[0, 1], wd[out_col, 0] = -3.5, 4.5, 0.40, 0.85
            return _make_slot_entry(base_m, wg, wu, wd)

        manifest = {
            "base_intermediate_size": base_m,
            "widened_slots": 2,
            "banks": {"OrientTrunk": {"22": [colliding_entry(5)]}, "ModePayload:Read": {"22": [colliding_entry(6)]}},
        }
        with self.assertRaises(ValueError):
            fuse_banks_into_static_manifest(
                manifest, {"activations.22": x}, row_banks, bisimulation_tol_bf16=0.10, max_cross_bank_leak_f32=0.03
            )

    def test_validation_rejects_missing_layer_tensor_and_row_banks_mismatch(self) -> None:
        d, base_m = 48, 128
        x18, row_banks, ents18, _ = _build_contaminated_layer_fixture(3101, d=d, base_m=base_m)
        x22, _, ents22, _ = _build_contaminated_layer_fixture(3102, d=d, base_m=base_m)
        manifest = {
            "base_intermediate_size": base_m,
            "widened_slots": 4,
            "banks": {b: {"18": ents18[b], "22": ents22[b]} for b in DYNAMIC_BANKS},
        }
        with self.assertRaises(ValueError):
            fuse_banks_into_static_manifest(manifest, {"activations.18": x18}, row_banks)
        with self.assertRaises(ValueError):
            fuse_banks_into_static_manifest(manifest, {"activations.18": x18, "activations.22": x22}, row_banks[:-1])
        with self.assertRaises(ValueError):
            fuse_banks_into_static_manifest(manifest, {"activations.18": x18, "activations.22": x22[:60]}, row_banks)


if __name__ == "__main__":
    unittest.main()
