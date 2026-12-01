#!/usr/bin/env python3
"""Unit tests for R2-23 sidecar SHA-256 fail-closed loading and full-column deployed-bf16 SwiGLU guard."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.tests.mech_interp.fixtures.plan import as_sql_plan

from safetensors.torch import save_file
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mech_interp.fisher_compiler import (  # noqa: E402
    _SolveManifest,
    _SolveObligations,
    _resolve_final_norm_scale,
    compile_fisher_cartridge_from_captures,
    evaluate_slot_entries_on_rows,
    fit_sibling_pair_g_pair_whitener,
    load_capture_bundle,
    resolve_lowered_circuit_plan,
    resolve_obligation_readout_unit,
    verify_deployed_bf16_bank_guard,
)


class TestR223SidecarAndBf16Guard(unittest.TestCase):
    def test_closer_does_not_exempt_other_compiled_negative_rows(self) -> None:
        bank = "ModePayload:Read"
        rows = torch.tensor([[-120.0], [1.0]])
        entry = {"slot_lo": 0, "slot_hi": 1, "w_gate": [[1.0]], "w_up": [[1.0]], "w_down": [[1.0]]}
        state = SimpleNamespace(
            orient_obs=[], fit_trajs=None, include_mode_plan=True, layer=4,
            X_all=rows, X_all_eff=rows, n_rows=rows.shape[0], row_banks=[bank, "Base"], ep_ids=[0, 0],
            non_orient_obs_by_bank={bank: ["payload_read_close_0_198"]},
            banks_out={bank: {"4": [entry]}}, tensors={"activations.4": rows}, synthetic_guard_rows={},
            compiled_neg_rows_by_bank={bank: {0, 1}}, compiled_pos_rows_by_bank={},
            meta={"obligations": [{"bank_name": bank, "obligation_id": "payload_read_close_0_198",
                                   "negative_prompt_indices": [0]}]},
            model=None, probe_token_ids=None, max_neg_bf16_write_l2=0.0,
        )
        with self.assertRaisesRegex(ValueError, "guard leak.*ModePayload:Read.*layer=4"):
            _SolveManifest.export(state)

    def test_enabled_payload_without_positive_fit_rows_fails(self) -> None:
        obligation = {"bank_name": "ModePayload:Read", "obligation_id": "read_opener",
                      "positive_prompt_indices": [0], "negative_prompt_indices": [], "background_prompt_indices": []}
        state = SimpleNamespace(turn_framing={"kind": "post_think_direct"}, payload_plan={"close_token_id": 198}, meta={"obligations": [obligation]},
                                fit_trajs={1}, traj_ids=[0], router_only=False, non_orient_obs_by_bank={})
        with self.assertRaisesRegex(ValueError, "read_opener.*no positive fit rows"):
            _SolveObligations.solve_payload(state)

    def test_nonfinite_guard_metrics_and_invalid_ceiling(self) -> None:
        entry = {"slot_lo": 0, "slot_hi": 1, "w_gate": [[1.0]], "w_up": [[1.0]], "w_down": [[0.0]]}
        def guard(ceiling):
            return verify_deployed_bf16_bank_guard(
                {"ModePlan:Probe": {"4": [entry]}}, {"activations.4": torch.ones(2, 1)},
                neg_indices_by_bank={"ModePlan:Probe": [0, 1]}, max_neg_bf16_write_l2=ceiling,
            )

        self.assertEqual(guard(0.0)["banks"]["ModePlan:Probe"]["4"]["negative_rows_checked"], 2)
        for ceiling in (float("nan"), float("inf"), -1.0):
            with self.subTest(ceiling=ceiling), self.assertRaisesRegex(ValueError, "ModePlan:Probe.*layer=4.*max_neg_bf16_write_l2"):
                guard(ceiling)
        for weight, metric in (("w_gate", "gate"), ("w_down", "write_l2")):
            with self.subTest(weight=weight):
                original = entry[weight]
                entry[weight] = [[float("nan")]]
                with self.assertRaisesRegex(ValueError, f"ModePlan:Probe.*layer=4.*{metric}"):
                    guard(0.0)
                entry[weight] = original

    def test_token_contrast_validates_required_live_and_sparse_rows(self) -> None:
        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=8, hidden_size=8, intermediate_size=16,
                                  num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2, head_dim=4))
        geometry = {"norm_weight": [1.0] * 8, "named_token_unembeddings": {"3": [1.0] * 8}}
        for contrast in ({"promote_token_ids": [-1, 8]},
                         {"promote_token_ids": [3], "suppress_token_ids": [-1, 8]},
                         {"promote_token_ids": [3], "competitor_by_row": {"0": -1, "1": 8}}):
            obligation = {"obligation_id": "read_open", "readout_contrast": contrast}
            for source, error in ((model, "out-of-bounds"), (None, "missing")):
                with self.subTest(contrast=contrast, source=error), self.assertRaisesRegex(ValueError, rf"read_open.*{error}.*\[-1, 8\]"):
                    resolve_obligation_readout_unit(obligation, geometry, {}, model=source)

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

            # Unbound preloaded_bundle OMITTING `activations_safetensors` AND `_opened_sidecar_bytes_sha256` must ALSO be rejected!
            with self.assertRaisesRegex(ValueError, "_opened_sidecar_bytes_sha256"):
                compile_fisher_cartridge_from_captures(
                    cap_ok,
                    preloaded_bundle=(
                        {"model_family": "Qwen/Qwen3-1.7B"},
                        tensors_ok,
                    ),
                )

            # Forged/tampered preloaded_bundle where `tensors` was mutated in-memory after `load_capture_bundle` must be rejected!
            tampered_tensors = {k: v.clone() for k, v in tensors_ok.items()}
            tampered_tensors["activations.1"][0, 0] += 99.0
            with self.assertRaisesRegex(ValueError, "digest|mismatch"):
                compile_fisher_cartridge_from_captures(
                    cap_ok,
                    preloaded_bundle=(dict(meta_ok), tampered_tensors),
                )

            # Forged `_opened_sidecar_bytes_sha256` without `_opened_tensors_content_sha256` + tampered arrays must also fail against disk sidecar:
            forged_meta = {"model_family": "Qwen/Qwen3-1.7B", "_opened_sidecar_bytes_sha256": true_sha}
            with self.assertRaisesRegex(ValueError, "do not match|mismatch"):
                compile_fisher_cartridge_from_captures(
                    cap_ok,
                    preloaded_bundle=(forged_meta, tampered_tensors),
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

        # `probe_token_ids=None` MUST NOT stamp `unhooked_forward_verified = True` even when `model` is passed:
        receipt_no_probe = verify_deployed_bf16_bank_guard(
            {"OrientTrunk": {"1": [entry_shut]}},
            {"activations.1": X},
            model=q3,
            probe_token_ids=None,
        )
        self.assertFalse(receipt_no_probe["unhooked_forward_verified"])
        self.assertFalse(receipt_no_probe["banks"]["OrientTrunk"]["1"]["pos0_checked"])

        # Zero captured rows stay finite; opposite gates overflow only on live model activations.
        orig_gate_w = q3.model.layers[1].mlp.gate_proj.weight.detach().clone()
        entry_overflow = {
            "slot_lo": 16,
            "slot_hi": 18,
            "w_gate": [[sign * 1e12] + [0.0] * (d - 1) for sign in (-1, 1)],
            "w_up": [[1e12] + [0.0] * (d - 1)] * 2,
            "w_down": [[1e30, 1e30] for _ in range(d)],
        }
        with self.assertRaisesRegex(ValueError, "Non-finite logits"):
            verify_deployed_bf16_bank_guard(
                {"OrientTrunk": {"1": [entry_overflow]}},
                {"activations.1": torch.zeros_like(X)},
                model=q3,
                probe_token_ids=[2, 4, 6],
            )
        self.assertEqual(tuple(q3.model.layers[1].mlp.gate_proj.weight.shape), tuple(orig_gate_w.shape))
        self.assertTrue(torch.equal(q3.model.layers[1].mlp.gate_proj.weight, orig_gate_w))

        # `effective_activations_by_bank` (`X_all_eff`) must be used for `OrientTrunk` instead of raw `activations.1`:
        X_eff_override = -torch.ones((3, d), dtype=torch.float32)  # flips `wg_col0 = [-15]*d` to +120.0!
        receipt_eff = verify_deployed_bf16_bank_guard(
            {"OrientTrunk": {"1": [entry_shut]}},
            {"activations.1": X},
            effective_activations_by_bank={"OrientTrunk": {"1": X_eff_override}},
        )
        self.assertAlmostEqual(
            receipt_eff["banks"]["OrientTrunk"]["1"]["all_rows"]["gate_min"],
            120.0,
            places=2,
        )

    def test_multi_subcone_k_ge_2_union_gate_min_and_intra_entry_column_min(self) -> None:
        d = 4
        # Sub-cone 0 fires along +e_0 and shuts along +e_1; sub-cone 1 fires along +e_1 and shuts along +e_0:
        X_pos = torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],  # belongs to sub-cone 0
                [0.0, 1.0, 0.0, 0.0],  # belongs to sub-cone 1
            ],
            dtype=torch.float32,
        )
        sub0 = {
            "slot_lo": 16,
            "slot_hi": 18,
            "w_gate": [[4.5, -7.5, 0.0, 0.0], [4.25, -7.5, 0.0, 0.0]],
            "w_up": [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
            "w_down": [[0.5, 0.5] for _ in range(d)],
        }
        sub1 = {
            "slot_lo": 18,
            "slot_hi": 20,
            "w_gate": [[-7.0, 4.75, 0.0, 0.0], [-7.0, 4.5, 0.0, 0.0]],
            "w_up": [[0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            "w_down": [[0.5, 0.5] for _ in range(d)],
        }
        stats = evaluate_slot_entries_on_rows(X_pos, [sub0, sub1])
        # Row 0: max(min(4.5, 4.25), min(-7.0, -7.0)) = 4.25
        # Row 1: max(min(-7.5, -7.5), min(4.75, 4.5)) = 4.50
        # Union min across rows = min(4.25, 4.50) = +4.25 (NOT -7.5!)
        self.assertAlmostEqual(stats["gate_min"], 4.25, places=4)
        self.assertAlmostEqual(stats["bf16_all_columns_gate_min"], 4.25, places=2)

        # If column 1 of sub-cone 0 drops to -3.0, row 0's full-column active entry min drops to -3.0:
        sub0_col1_weak = dict(sub0, w_gate=[[4.5, -7.5, 0.0, 0.0], [-3.0, -7.5, 0.0, 0.0]])
        stats_weak = evaluate_slot_entries_on_rows(X_pos, [sub0_col1_weak, sub1])
        self.assertAlmostEqual(stats_weak["gate_min"], -3.0, places=4)

    def test_family_norm_resolution_v2_plan_schema_and_sibling_pair_g_pair_helper(self) -> None:
        geom = {"norm_weight": [0.5, 1.5, 2.0, 0.25]}
        s_q3 = _resolve_final_norm_scale(geom, 4, meta={"model_family": "Qwen/Qwen3-1.7B"})
        s_q35 = _resolve_final_norm_scale(geom, 4, meta={"model_family": "Qwen/Qwen3.5-0.8B"})
        self.assertTrue(torch.allclose(s_q3, torch.tensor([0.5, 1.5, 2.0, 0.25])))
        self.assertTrue(torch.allclose(s_q35, torch.tensor([1.5, 2.5, 3.0, 1.25])))

        with tempfile.TemporaryDirectory() as td:
            cpath = Path(td) / "v2_plan_bundle.json"
            v2_plan = as_sql_plan({"target_layer": 18})
            meta = {"lowered_circuit_plan": v2_plan}
            cpath.write_text(json.dumps(meta), encoding="utf-8")
            resolved = resolve_lowered_circuit_plan(cpath, meta)
            self.assertEqual(resolved, v2_plan)
            with patch("mech_interp.fisher_compiler.try_resolve_portia_cli_binary", return_value=None):
                with self.assertRaisesRegex(RuntimeError, "fresh SQL recipe requires"):
                    resolve_lowered_circuit_plan(cpath, meta, prefer_fresh_rust_plan=True)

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
