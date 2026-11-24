"""Tests for `D2` `inkling_skeleton.safetensors` extraction and `10`-Habitat Hippocratic Preflight."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from safetensors.torch import save_file
import torch

from inkling_lab import (
    ALL_DEEPSWE_113_TASK_IDS,
    ALL_DEEPSWE_REPO_SLUGS,
    CANONICAL_10_HABITAT_NAMES,
    PORTIA_INKLING_SKELETON_SCHEMA_V1,
    audit_deepswe_113_firewall,
    build_canonical_10_habitat_prompts,
    extract_inkling_skeleton,
    load_inkling_skeleton,
    run_hippocratic_preflight,
    verify_deepswe_113_firewall,
)
from inkling_worker.self_test import (
    build_miniature_inkling_components,
    save_miniature_inkling_checkpoint,
)


class SkeletonAndHippocraticSuite(unittest.TestCase):
    def test_inkling_skeleton_extraction_skips_3d_experts_and_retains_all_routers_sconv_and_queries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ckpt_dir = save_miniature_inkling_checkpoint(tmp_path / "mini_ckpt")
            skel_path = tmp_path / "inkling_skeleton.safetensors"

            receipt = extract_inkling_skeleton(ckpt_dir, skel_path)
            self.assertTrue(skel_path.is_file())
            self.assertEqual(receipt.num_layers, 24)
            self.assertEqual(receipt.num_router_layers, 24)
            self.assertEqual(receipt.num_shortconv_kernels, 48)
            self.assertEqual(receipt.expert_tensors_skipped, 48)
            self.assertGreater(receipt.skipped_bytes, 0)

            loaded = load_inkling_skeleton(skel_path)
            self.assertEqual(loaded["schema_version"], PORTIA_INKLING_SKELETON_SCHEMA_V1)
            tensors = loaded["tensors"]

            # Strictly zero `mlp.experts` weights inside `inkling_skeleton.safetensors`:
            self.assertFalse(any(".mlp.experts" in k for k in tensors))

            # All 24 router gates/biases, 48 ShortConv kernels, final_input, message_input, and BlockAttnRes queries:
            for layer_idx in range(24):
                self.assertIn(f"model.layers.{layer_idx}.mlp.gate.weight", tensors)
                self.assertIn(f"model.layers.{layer_idx}.mlp.gate.e_score_correction_bias", tensors)
                self.assertIn(
                    f"model.layers.{layer_idx}.post_attention_convolution.conv1d.weight", tensors
                )
                self.assertIn(
                    f"model.layers.{layer_idx}.post_mlp_convolution.conv1d.weight", tensors
                )
                self.assertIn(f"model.layers.{layer_idx}.mlp_input.query", tensors)
                self.assertIn(f"model.layers.{layer_idx}.post_attention_layernorm.weight", tensors)
                if layer_idx > 0:
                    self.assertIn(f"model.layers.{layer_idx}.attention_input.query", tensors)

            self.assertIn("model.final_input.query", tensors)
            self.assertIn("model.message_input.query", tensors)
            self.assertIn("model.norm.weight", tensors)
            self.assertEqual(loaded["vocab_metadata"]["unpadded_vocab_size"], 200_058)
            self.assertEqual(len(loaded["vocab_metadata"]["embed_shape"]), 2)
            self.assertEqual(len(loaded["vocab_metadata"]["lm_head_shape"]), 2)

    def test_deepswe_113_firewall_exhaustively_blocks_all_113_tasks_and_all_repo_slugs(self) -> None:
        self.assertEqual(len(ALL_DEEPSWE_113_TASK_IDS), 113)
        suite = build_canonical_10_habitat_prompts(prompts_per_habitat=3)
        self.assertEqual(tuple(suite.keys()), CANONICAL_10_HABITAT_NAMES)
        self.assertTrue(
            verify_deepswe_113_firewall([p for plist in suite.values() for p in plist])
        )

        for tid in ALL_DEEPSWE_113_TASK_IDS:
            res = audit_deepswe_113_firewall([f"Investigate issue in {tid} module."])
            self.assertFalse(res.clean, f"Task ID {tid} failed to trip DeepSWE firewall")
            self.assertIn(tid, res.matched_task_ids)

        for slug in ALL_DEEPSWE_REPO_SLUGS:
            res = audit_deepswe_113_firewall([f"Check upstream {slug.upper()} behavior."])
            self.assertFalse(res.clean, f"Repo slug {slug} failed to trip DeepSWE firewall")
            self.assertIn(slug, res.matched_repo_slugs)

    def test_10_habitat_hippocratic_preflight_kl_h_budget_cot_truncation_and_firewall_gate(self) -> None:
        model, tokenizer, _ = build_miniature_inkling_components()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            quiet_patch = tmp_path / "quiet_alcove.safetensors"
            loud_patch = tmp_path / "loud_perturbation.safetensors"
            report_json = tmp_path / "hippocratic_report.json"

            # 1. Dormant native alcove (`e_score_correction_bias[7] = -0.95` never enters top-2 on mini D=64):
            quiet_bias = model.model.layers[23].mlp.gate.e_score_correction_bias.detach().clone()
            quiet_bias[7] = -0.95
            save_file(
                {
                    "layers.23.mlp.gate.e_score_correction_bias": quiet_bias,
                    "layers.23.mlp.experts.7.down_proj": torch.zeros(
                        (64, 32), dtype=torch.bfloat16
                    ),
                },
                str(quiet_patch),
            )

            report_pass = run_hippocratic_preflight(
                model=model,
                tokenizer=tokenizer,
                patch_safetensors_path=quiet_patch,
                is_delta=False,
                prompts_per_habitat=1,
                max_new_tokens=5,
                kl_budget_nats=1e-3,
                out_json_path=report_json,
            )
            self.assertTrue(report_pass["deepswe_firewall_clean"])
            self.assertTrue(report_pass["passed"])
            self.assertLessEqual(report_pass["max_weighted_kl_nats"], 1e-3)
            self.assertEqual(len(report_pass["habitats"]), 10)
            self.assertEqual(
                tuple(h["habitat"] for h in report_pass["habitats"]),
                CANONICAL_10_HABITAT_NAMES,
            )
            # Random D=64 weights over 5 tokens never emit `<|end_message|>`, exercising `cot_truncated_pct`:
            self.assertGreater(report_pass["cot_truncated_pct"], 0.0)
            parsed_disk = json.loads(report_json.read_text(encoding="utf-8"))
            self.assertEqual(parsed_disk["passed"], True)

            # 2. Aggressive final_norm perturbation must exceed `KL_H <= 1e-3` nats and fail closed:
            loud_norm = model.model.norm.weight.detach().clone() * -3.0
            save_file({"model.norm.weight": loud_norm}, str(loud_patch))
            report_fail = run_hippocratic_preflight(
                model=model,
                tokenizer=tokenizer,
                patch_safetensors_path=loud_patch,
                is_delta=False,
                prompts_per_habitat=1,
                max_new_tokens=5,
                kl_budget_nats=1e-3,
            )
            self.assertFalse(report_fail["passed"])
            self.assertGreater(report_fail["max_weighted_kl_nats"], 1e-3)


if __name__ == "__main__":
    unittest.main()
