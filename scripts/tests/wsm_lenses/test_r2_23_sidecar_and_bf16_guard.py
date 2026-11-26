#!/usr/bin/env python3
"""Unit tests for R2-23 sidecar SHA-256 fail-closed loading and full-column deployed-bf16 SwiGLU guard."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

from safetensors.torch import save_file
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mech_interp.fisher_compiler import (  # noqa: E402
    _resolve_final_norm_scale,
    compile_fisher_cartridge_from_captures,
    evaluate_slot_entries_on_rows,
    fit_sibling_pair_g_pair_whitener,
    load_capture_bundle,
    resolve_lowered_circuit_plan,
    verify_deployed_bf16_bank_guard,
)


class TestR223SidecarAndBf16Guard(unittest.TestCase):
    def test_load_capture_bundle_fails_closed_on_missing_or_corrupt_sidecar_and_binds_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cap_missing = td_p / "missing_sidecar.json"
            cap_missing.write_text(
                json.dumps(
                    {
                        "model_family": "Qwen/Qwen3-1.7B",
                        "activations_safetensors": "does_not_exist.safetensors",
                        "activations": {"18": [[1.0, 2.0]]},  # Inline fallback MUST NOT mask missing declared sidecar!
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(FileNotFoundError, "refusing silent fallback"):
                load_capture_bundle(cap_missing)

            st_path = td_p / "valid.safetensors"
            save_file(
                {
                    "activations.1": torch.ones((4, 8), dtype=torch.float32),
                    "residuals.1": torch.ones((4, 8), dtype=torch.float32) * 2.0,
                },
                str(st_path),
            )
            true_sha = hashlib.sha256(st_path.read_bytes()).hexdigest()

            cap_bad_sha = td_p / "bad_sha.json"
            cap_bad_sha.write_text(
                json.dumps(
                    {
                        "model_family": "Qwen/Qwen3-1.7B",
                        "activations_safetensors": st_path.name,
                        "activations_safetensors_sha256": "f" * 64,
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_capture_bundle(cap_bad_sha)

            cap_ok = td_p / "ok.json"
            cap_ok.write_text(
                json.dumps(
                    {
                        "model_family": "Qwen/Qwen3-1.7B",
                        "activations_safetensors": st_path.name,
                        "activations_safetensors_sha256": true_sha,
                    }
                ),
                encoding="utf-8",
            )
            meta_ok, tensors_ok = load_capture_bundle(cap_ok)
            self.assertEqual(meta_ok["_opened_sidecar_bytes_sha256"], true_sha)
            self.assertEqual(tuple(tensors_ok["activations.1"].shape), (4, 8))

            # Unbound preloaded_bundle claiming `activations_safetensors` without `_opened_sidecar_bytes_sha256` must be rejected:
            with self.assertRaisesRegex(ValueError, "_opened_sidecar_bytes_sha256"):
                compile_fisher_cartridge_from_captures(
                    cap_ok,
                    preloaded_bundle=(
                        {"model_family": "Qwen/Qwen3-1.7B", "activations_safetensors": st_path.name},
                        tensors_ok,
                    ),
                )

    def test_full_column_bf16_guard_catches_second_column_leak_and_verifies_pos0_and_unhooked_model(self) -> None:
        d = 8
        X = torch.ones((3, d), dtype=torch.float32)
        # Entry has 2 columns: column 0 is deeply reverse-biased shut (-120.0 -> exact 0 in bf16 SiLU),
        # while column 1 leaks (+16.0)! Old `g[:, 0]` first-column-only check missed column 1 completely.
        wg_col0 = [-15.0] * d   # dot(1, wg_col0) = -120.0
        wg_col1 = [2.0] * d     # dot(1, wg_col1) = +16.0
        entry_two_col = {
            "slot_lo": 16,
            "slot_hi": 18,
            "w_gate": [wg_col0, wg_col1],
            "w_up": [[1.0] * d, [1.0] * d],
            "w_down": [[0.0, 1.0] for _ in range(d)],
        }
        stats_leak = evaluate_slot_entries_on_rows(X, [entry_two_col])
        self.assertEqual(stats_leak["num_columns_checked"], 2)
        self.assertAlmostEqual(stats_leak["gate_max"], 16.0, places=4)
        self.assertAlmostEqual(stats_leak["bf16_all_columns_gate_max"], 16.0, places=2)
        self.assertGreater(stats_leak["bf16_write_l2_max"], 10.0)

        # Pure -120.0 2-column shut bank underflows to exact 0.0 in bf16 SiLU (`bf16_exact_zero_fraction == 1.0`):
        entry_shut = {
            "slot_lo": 16,
            "slot_hi": 18,
            "w_gate": [wg_col0, wg_col0],
            "w_up": [[3.0] * d, [3.0] * d],
            "w_down": [[2.0, 2.0] for _ in range(d)],
        }
        stats_shut = evaluate_slot_entries_on_rows(X, [entry_shut])
        self.assertEqual(stats_shut["bf16_exact_zero_fraction"], 1.0)
        self.assertEqual(stats_shut["bf16_write_l2_max"], 0.0)
        self.assertEqual(stats_shut["pos0_bf16_write_l2"], 0.0)

        q3 = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=24,
                hidden_size=d,
                intermediate_size=16,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=4,
            )
        ).to(dtype=torch.bfloat16).eval()

        receipt = verify_deployed_bf16_bank_guard(
            {"OrientTrunk": {"1": [entry_shut]}},
            {"activations.1": X},
            neg_indices_by_bank={"OrientTrunk": [0, 1, 2]},
            max_neg_bf16_write_l2=1e-6,
            model=q3,
            probe_token_ids=[2, 4, 6],
        )
        self.assertEqual(receipt["total_columns_checked"], 2)
        self.assertTrue(receipt["unhooked_forward_verified"])
        self.assertEqual(receipt["recursive_hook_count_after"], 0)
        self.assertTrue(receipt["banks"]["OrientTrunk"]["1"]["pos0_checked"])

        # Leaky 2nd column must trigger ValueError when `max_neg_bf16_write_l2` is enforced:
        with self.assertRaisesRegex(ValueError, "Deployed bf16 guard leak"):
            verify_deployed_bf16_bank_guard(
                {"OrientTrunk": {"1": [entry_two_col]}},
                {"activations.1": X},
                neg_indices_by_bank={"OrientTrunk": [0, 1, 2]},
                max_neg_bf16_write_l2=1e-3,
            )

    def test_family_norm_resolution_v2_plan_schema_and_sibling_pair_g_pair_helper(self) -> None:
        geom = {"norm_weight": [0.5, 1.5, 2.0, 0.25]}
        s_q3 = _resolve_final_norm_scale(geom, 4, meta={"model_family": "Qwen/Qwen3-1.7B"})
        s_q35 = _resolve_final_norm_scale(geom, 4, meta={"model_family": "Qwen/Qwen3.5-0.8B"})
        self.assertTrue(torch.allclose(s_q3, torch.tensor([0.5, 1.5, 2.0, 0.25])))
        self.assertTrue(torch.allclose(s_q35, torch.tensor([1.5, 2.5, 3.0, 1.25])))

        with tempfile.TemporaryDirectory() as td:
            cpath = Path(td) / "v2_plan_bundle.json"
            v2_plan = {"schema_version": "portia-circuit-plan-v2", "target_layer": 18}
            meta = {"lowered_circuit_plan": v2_plan}
            cpath.write_text(json.dumps(meta), encoding="utf-8")
            resolved = resolve_lowered_circuit_plan(cpath, meta)
            self.assertEqual(resolved["schema_version"], "portia-circuit-plan-v2")

        tensors = {
            "sibling_pairs.post_pos_mean.18": torch.tensor([[3.0, 1.0], [1.0, 5.0]], dtype=torch.float32),
            "sibling_pairs.post_neg_mean.18": torch.tensor([[1.0, 1.0], [1.0, 3.0]], dtype=torch.float32),
        }
        g_mat, n_pairs = fit_sibling_pair_g_pair_whitener(tensors, 18, 2)
        assert g_mat is not None
        self.assertEqual(n_pairs, 2)
        self.assertTrue(torch.allclose(g_mat, torch.tensor([[0.25, -0.75], [-0.75, 2.25]])))


if __name__ == "__main__":
    unittest.main()
