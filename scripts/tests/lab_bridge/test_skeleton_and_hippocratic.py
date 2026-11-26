"""Tests for `D2` `inkling_skeleton.safetensors` extraction and `10`-Habitat Hippocratic Preflight."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
from unittest import mock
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
    extract_deepswe_repo_slug,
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

            # Verify `PORTIA_CLI_BIN` Rust CLI delegation + `_force_python=True` fallback parity:
            marker_path = tmp_path / "cli_invoked_args.json"
            fake_cli = tmp_path / "fake_portia_cli"
            scripts_root = str(Path(__file__).resolve().parents[2])
            fake_cli.write_text(
                f"#!{sys.executable}\n"
                "import json, sys\n"
                f"sys.path.insert(0, {scripts_root!r})\n"
                "from inkling_lab.skeleton import extract_inkling_skeleton\n"
                "args = sys.argv[1:]\n"
                f"open({str(marker_path)!r}, 'w', encoding='utf-8').write(json.dumps(args))\n"
                "ckpt = args[args.index('--checkpoint-dir') + 1]\n"
                "out_p = args[args.index('--out-safetensors') + 1]\n"
                "rec = extract_inkling_skeleton(ckpt, out_p, _force_python=True)\n"
                "print(json.dumps({'ok': True, 'receipt': rec.to_dict()}))\n",
                encoding="utf-8",
            )
            fake_cli.chmod(0o755)

            delegated_skel = tmp_path / "delegated_skeleton.safetensors"
            with mock.patch.dict(os.environ, {"PORTIA_CLI_BIN": str(fake_cli)}):
                cli_receipt = extract_inkling_skeleton(ckpt_dir, delegated_skel)
            self.assertTrue(marker_path.is_file())
            recorded_args = json.loads(marker_path.read_text(encoding="utf-8"))
            self.assertEqual(
                recorded_args,
                [
                    "inkling",
                    "extract-skeleton",
                    "--checkpoint-dir",
                    str(ckpt_dir),
                    "--out-safetensors",
                    str(delegated_skel),
                ],
            )
            self.assertEqual(cli_receipt.tensors_extracted, receipt.tensors_extracted)
            self.assertEqual(cli_receipt.num_router_layers, 24)
            self.assertEqual(cli_receipt.num_shortconv_kernels, 48)
            self.assertEqual(cli_receipt.expert_tensors_skipped, 48)

    def test_deepswe_113_firewall_exhaustively_blocks_all_113_tasks_and_all_repo_slugs(self) -> None:
        self.assertEqual(len(ALL_DEEPSWE_113_TASK_IDS), 113)
        self.assertEqual(extract_deepswe_repo_slug("go-git-worktree-merge-conflicts"), "go-git")
        self.assertEqual(set(ALL_DEEPSWE_REPO_SLUGS), {
            extract_deepswe_repo_slug(task_id) for task_id in ALL_DEEPSWE_113_TASK_IDS
        })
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

        # Verify Beta P0-4 regression cases explicitly:
        eff_res = audit_deepswe_113_firewall(
            [
                "Thinking effort level: 0.99",
                "Write a background task queue that returns absolute values cleanly.",
            ]
        )
        self.assertTrue(eff_res.clean, f"Natural prompt falsely tripped firewall: {eff_res}")
        bandit_res = audit_deepswe_113_firewall(["bandit-incremental-cache-control"])
        self.assertFalse(bandit_res.clean)
        self.assertIn("bandit-incremental-cache-control", bandit_res.matched_task_ids)
        mash_res = audit_deepswe_113_firewall(["import mashumaro\nclass Foo: pass"])
        self.assertFalse(mash_res.clean)
        self.assertIn("mashumaro", mash_res.matched_repo_slugs)

    def test_tml_raw_sharded_skeleton_extraction_skips_expert_only_shards_and_unpads_f8_vocab(self) -> None:
        d = 64
        vocab_padded = 160
        vocab_unpadded = 120
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "tml_raw_ckpt"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            (ckpt_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "inkling2_loop",
                        "text_config": {
                            "hidden_size": d,
                            "num_hidden_layers": 24,
                            "n_routed_experts": 8,
                            "moe_intermediate_size": 32,
                            "vocab_size": vocab_padded,
                            "unpadded_vocab_size": vocab_unpadded,
                            "loop_layer_index_start": 6,
                            "loop_layer_index_end": 18,
                            "loop_num_passes": 3,
                        },
                    }
                ),
                encoding="utf-8",
            )

            shard1_tensors: dict[str, torch.Tensor] = {
                "model.llm.embed.weight": torch.randn(vocab_padded, d, dtype=torch.bfloat16),
                "model.llm.unembed.weight": (torch.randn(vocab_padded, d) * 0.2).to(
                    torch.float8_e4m3fn
                ),
                "model.llm.norm.weight": torch.ones(d, dtype=torch.bfloat16),
                "model.llm.attn_res.output_query": torch.randn(d, dtype=torch.float32),
                "model.llm.middle_cycle_cross_pass_queries": torch.randn(24, d, dtype=torch.float32),
                "model.llm.middle_cycle_cross_pass_kv_queries": torch.randn(24, d, dtype=torch.float32),
            }
            for i in range(23):
                shard1_tensors[f"model.llm.attn_res.attn_queries.{i}"] = torch.randn(
                    d, dtype=torch.float32
                )
            for l_idx in range(24):
                shard1_tensors[f"model.llm.attn_res.mlp_queries.{l_idx}"] = torch.randn(
                    d, dtype=torch.float32
                )
                shard1_tensors[f"model.llm.layers.{l_idx}.attn_sconv.weight"] = torch.randn(
                    d, 4, dtype=torch.bfloat16
                )
                shard1_tensors[f"model.llm.layers.{l_idx}.mlp_sconv.weight"] = torch.randn(
                    d, 4, dtype=torch.bfloat16
                )
                shard1_tensors[f"model.llm.layers.{l_idx}.mlp_norm.weight"] = torch.ones(
                    d, dtype=torch.bfloat16
                )
                shard1_tensors[f"model.llm.layers.{l_idx}.attn_norm.weight"] = torch.ones(
                    d, dtype=torch.bfloat16
                )
                shard1_tensors[f"model.llm.layers.{l_idx}.attn.attn_sink_proj.weight"] = torch.randn(
                    4, d, dtype=torch.bfloat16
                )
                shard1_tensors[f"model.llm.layers.{l_idx}.mlp.gate.weight"] = torch.randn(
                    8, d, dtype=torch.bfloat16
                )
                shard1_tensors[f"model.llm.layers.{l_idx}.mlp.gate.bias"] = torch.zeros(
                    8, dtype=torch.float32
                )

            shard1_name = "model-00001-of-00002.safetensors"
            shard2_name = "model-00002-of-00002.safetensors"  # Intentionally NOT written to disk!
            save_file(shard1_tensors, str(ckpt_dir / shard1_name))

            weight_map = {k: shard1_name for k in shard1_tensors}
            for l_idx in range(24):
                weight_map[f"model.llm.layers.{l_idx}.mlp.experts.w13_weight"] = shard2_name
                weight_map[f"model.llm.layers.{l_idx}.mlp.experts.w2_weight"] = shard2_name
            (ckpt_dir / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {}, "weight_map": weight_map}),
                encoding="utf-8",
            )

            out_skel = Path(tmp) / "tml_raw_skeleton.safetensors"
            receipt = extract_inkling_skeleton(ckpt_dir, out_skel)
            self.assertEqual(receipt.num_router_layers, 24)
            self.assertEqual(receipt.num_shortconv_kernels, 48)
            loaded = load_inkling_skeleton(out_skel)
            tensors = loaded["tensors"]
            self.assertEqual(tuple(tensors["model.message_input.query"].shape), (12, 4, d))
            self.assertEqual(
                tuple(tensors["model.layers.0.post_mlp_convolution.conv1d.weight"].shape),
                (d, 1, 4),
            )
            self.assertIn("model.layers.23.attention_input.query", tensors)
            self.assertIn("model.layers.23.mlp.gate.e_score_correction_bias", tensors)
            self.assertEqual(loaded["vocab_metadata"]["lm_head_shape"], [vocab_unpadded, d])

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

            # 3. `CartridgeManifest` with loud `ExoPayload:edit` MUST pass Hippocratic preflight on
            # natural non-tool prose (`Beta P0-1`: evaluated under `"Base"` / `"OrientTrunk"`, NEVER `avail[0]`!):
            cart_tool_only = tmp_path / "cart_tool_only.json"
            cart_tool_only.write_text(
                json.dumps(
                    {
                        "model_id": "thinkingmachines/Inkling-2-Mini",
                        "widened_slots": 1,
                        "base_intermediate_size": 32,
                        "header": {"hidden_dim": 64, "base_intermediate_size": 32},
                        "banks": {
                            "ExoPayload:edit": {
                                "23": [
                                    {
                                        "slot_lo": 32,
                                        "slot_hi": 33,
                                        "w_gate": [[8.0] * 64],
                                        "w_up": [[8.0] * 64],
                                        "w_down": [[8.0] for _ in range(64)],
                                        "post_conv_calibrated": True,
                                    }
                                ]
                            }
                        },
                        "permanent_static": {},
                        "vocab_patches": [],
                    }
                ),
                encoding="utf-8",
            )
            report_cart = run_hippocratic_preflight(
                model=model,
                tokenizer=tokenizer,
                cartridge_manifest_path=cart_tool_only,
                prompts_per_habitat=1,
                max_new_tokens=4,
                kl_budget_nats=1e-3,
            )
            self.assertTrue(report_cart["passed"])
            self.assertEqual(report_cart["max_weighted_kl_nats"], 0.0)
            self.assertIn("exo_13_channel_logit_spread", report_cart)
            self.assertGreaterEqual(report_cart["exo_13_channel_logit_spread"], 0.0)

            # 3b. `CartridgeManifest` mounting `ExoRole:implementer` WITHOUT `OrientTrunk` MUST evaluate KL
            #     under `ExoRole:implementer` (`KL_H > 0`, never vacuous `"Base"` `KL == 0.0`!), and
            #     teacher-forced logits slice strictly `[prompt_len - 1 : -1]` (`num_tokens == max_new_tokens`):
            cart_role_only = tmp_path / "cart_role_only.json"
            cart_role_only.write_text(
                json.dumps(
                    {
                        "model_id": "thinkingmachines/Inkling-2-Mini",
                        "widened_slots": 1,
                        "base_intermediate_size": 32,
                        "header": {"hidden_dim": 64, "base_intermediate_size": 32},
                        "banks": {
                            "ExoRole:implementer": {
                                "23": [
                                    {
                                        "slot_lo": 32,
                                        "slot_hi": 33,
                                        "w_gate": [[8.0] * 64],
                                        "w_up": [[8.0] * 64],
                                        "w_down": [[8.0] for _ in range(64)],
                                        "post_conv_calibrated": True,
                                    }
                                ]
                            }
                        },
                        "permanent_static": {},
                        "vocab_patches": [],
                    }
                ),
                encoding="utf-8",
            )
            report_role = run_hippocratic_preflight(
                model=model,
                tokenizer=tokenizer,
                cartridge_manifest_path=cart_role_only,
                prompts_per_habitat=1,
                max_new_tokens=4,
                kl_budget_nats=1e-3,
            )
            self.assertGreater(report_role["max_weighted_kl_nats"], 1e-3)
            self.assertFalse(report_role["passed"])
            self.assertEqual(report_role["habitats"][0]["num_tokens"], 4)

            # 4. `--patched-checkpoint-dir` unloads base model cleanly before loading patched checkpoint (`Alpha P0-5`):
            base_ckpt = save_miniature_inkling_checkpoint(tmp_path / "hip_base_ckpt")
            report_ckpt = run_hippocratic_preflight(
                checkpoint_dir=base_ckpt,
                patched_checkpoint_dir=base_ckpt,
                prompts_per_habitat=1,
                max_new_tokens=3,
                kl_budget_nats=1e-3,
            )
            self.assertTrue(report_ckpt["passed"])
            self.assertEqual(report_ckpt["max_weighted_kl_nats"], 0.0)

    def test_j8_dual_vocab_kl_h_stock_canary_cache_and_skeleton_schema_version_validation(self) -> None:
        from inkling_lab.hippocratic import clear_hippocratic_canary_cache
        from inkling_worker.engine import EXO_CHANNEL_TOKEN_IDS

        model, tokenizer, _ = build_miniature_inkling_components()
        clear_hippocratic_canary_cache()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. `skeleton.py` strict `schema_version` validation (`fail closed` on missing or unknown version):
            missing_ver = tmp_path / "missing_schema.safetensors"
            unknown_ver = tmp_path / "unknown_schema.safetensors"
            save_file({"model.norm.weight": torch.ones(64)}, str(missing_ver), metadata={})
            save_file(
                {"model.norm.weight": torch.ones(64)},
                str(unknown_ver),
                metadata={"schema_version": "portia-inkling-skeleton-v999"},
            )
            with self.assertRaisesRegex(ValueError, "schema_version"):
                load_inkling_skeleton(missing_ver)
            with self.assertRaisesRegex(ValueError, "Unsupported skeleton schema_version"):
                load_inkling_skeleton(unknown_ver)

            # 2. `J-8`: `vocab_patches` recalibrating `ExoChannel` `read` (`>= 199_998`) keeps `ordinary_vocab_kl_h == 0.0`
            #    while reporting non-zero `full_vocab_kl_h`, AND caches stock canary logits across calls!
            tok_read = int(EXO_CHANNEL_TOKEN_IDS["read"])
            cart_vocab_only = tmp_path / "cart_vocab_only.json"
            cart_vocab_only.write_text(
                json.dumps(
                    {
                        "model_id": "thinkingmachines/Inkling-2-Mini",
                        "widened_slots": 1,
                        "base_intermediate_size": 32,
                        "header": {"hidden_dim": 64, "base_intermediate_size": 32},
                        "banks": {},
                        "permanent_static": {},
                        "vocab_patches": [
                            {
                                "token_id": tok_read,
                                "label": "invoke_read",
                                "token_str": "<|invoke_read|>",
                                "embed_row": [1.0 / 8.0] * 64,
                                "unembed_row": [15.0] * 64,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            mini_suite = {"Python": ["def identity(x): return x"]}
            r1 = run_hippocratic_preflight(
                model=model,
                tokenizer=tokenizer,
                cartridge_manifest_path=cart_vocab_only,
                habitat_prompts=mini_suite,
                prompts_per_habitat=1,
                max_new_tokens=3,
                seed=51,
            )
            self.assertFalse(r1["stock_canary_cache_hit"])
            self.assertTrue(r1["passed"])
            self.assertAlmostEqual(r1["ordinary_vocab_kl_h"], 0.0, places=7)
            self.assertGreater(r1["full_vocab_kl_h"], 0.0)
            self.assertIn("ordinary_vocab_kl_h", r1["habitats"][0])
            self.assertIn("full_vocab_kl_h", r1["habitats"][0])

            r2 = run_hippocratic_preflight(
                model=model,
                tokenizer=tokenizer,
                cartridge_manifest_path=cart_vocab_only,
                habitat_prompts=mini_suite,
                prompts_per_habitat=1,
                max_new_tokens=3,
                seed=51,
            )
            self.assertTrue(r2["stock_canary_cache_hit"])
            self.assertAlmostEqual(r2["full_vocab_kl_h"], r1["full_vocab_kl_h"], places=7)


if __name__ == "__main__":
    unittest.main()
