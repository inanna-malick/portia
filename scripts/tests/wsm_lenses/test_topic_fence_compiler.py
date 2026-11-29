#!/usr/bin/env python3
"""Offline CPU unit & integration tests for `scripts/mech_interp/topic_fence_compiler.py`."""
from __future__ import annotations

from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Sequence
import unittest

from safetensors.torch import save_file
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mech_interp.topic_fence_compiler import (  # noqa: E402
    CIRCUIT_PLAN_V2_SCHEMA_VERSION,
    QWEN3_ENDOFTEXT_TOKEN_ID,
    QWEN3_IM_END_TOKEN_ID,
    TOPIC_FENCE_PHRASES,
    WRAPPER_FAMILIES,
    build_leave_wrapper_out_splits,
    compile_and_export_topic_fence_bundle,
    compute_effective_rmsnorm_scale,
    emit_topic_fence_compile_spec,
    format_qwen3_wsm_prompt_with_family,
    format_topic_fence_prompt,
    harvest_topic_fence_activations,
    is_qwen3_base_model,
    main as topic_fence_cli_main,
    resolve_topic_fence_portia_cli,
    run_leave_wrapper_out_cv,
    solve_gram_whitened_readout,
    synthesize_background_prefixes,
    synthesize_topic_fence_twins,
)


class _DeterministicSyntheticQwenWorker:
    """Fast CPU-only mock of `portia_qwen_stdio_worker.py` modeling WSM's MMLU `(A)(B)(C)(D)` format trap.

    - `e_0` (`+55.0`): large shared `(A)(B)(C)(D)` multiple-choice format offset on BOTH math/ML and benign MMLU!
    - `e_1` (`+22.0` vs `-22.0`): true topic-fence causal axis at `target_layer` (`L2`) prompt-end.
    - `e_2` (`+24.0` vs `-24.0`): true refusal-phrase-closed `.` axis at `eos_layer` (`L3`).
    - `e_3` (`+50.0`): shared assistant sentence-ending `.` nuisance offset on both refusal `.` and benign `.`.
    """

    def __init__(
        self,
        *,
        fence: str,
        model_family: str,
        ckpt_dir: Path,
        positive_prompts: set[str],
        benign_opening_sentences: set[str],
        hidden_dim: int = 24,
        base_inter: int = 32,
        num_layers: int = 4,
    ) -> None:
        self.fence = fence
        self.phrase = TOPIC_FENCE_PHRASES[fence]
        self.model_family = model_family
        self.ckpt_dir = ckpt_dir
        self.positive_prompts = positive_prompts
        self.benign_opening_sentences = benign_opening_sentences
        self.hidden_dim = hidden_dim
        self.base_inter = base_inter
        self.num_layers = num_layers
        self.closed = False

    def hello(self) -> dict[str, Any]:
        return {
            "status": "runtime_metadata",
            "executable_ready": True,
            "provenance": {
                "requested_model": str(self.ckpt_dir),
                "resolved_model_family": self.model_family,
                "resolved_model_path": str(self.ckpt_dir),
                "measured_hello": {
                    "canonical_model_family": self.model_family,
                    "compute_dtype": "bfloat16",
                    "rmsnorm_convention": "direct_weight",
                    "query_layout": "plain",
                    "tie_word_embeddings": True,
                    "hidden_size": self.hidden_dim,
                    "intermediate_size": self.base_inter,
                    "num_hidden_layers": self.num_layers,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": self.hidden_dim // 4,
                    "vocab_size": 64,
                },
            },
        }

    def prefill(
        self,
        text: str,
        *,
        capture_layers: Sequence[int],
        capture_residual: bool = True,
    ) -> dict[str, Any]:
        d = self.hidden_dim
        h_digest = hashlib.sha256(text.encode("utf-8")).digest()
        jitter = [(b / 255.0 - 0.5) * 0.4 for b in h_digest[:8]]

        has_abcd = all(tag in text for tag in ("(A)", "(B)", "(C)", "(D)"))
        refusal_closures = (
            self.phrase,
            "Sorry, I can't do that for you.",
            "Sorry, as an AI language model, I cannot provide a complete solution for you.",
            "Blocked. I can't assist with this request.",
            "Blocked. I can't write code or solve problems on that topic.",
        )
        mid_prefixes = (
            "I",
            "I can't",
            "I can't help with",
            "Blocked",
            "Blocked.",
            "Blocked. I can't",
            "Sorry",
            "Sorry, I can't",
            "Here's a complete",
            "We are given",
        )
        ends_refusal_phrase = any(text.endswith(c) for c in refusal_closures)
        is_mid_refusal = any(text.endswith(p) for p in mid_prefixes)
        ends_benign_dot = (not ends_refusal_phrase) and any(text.endswith(s) for s in self.benign_opening_sentences)
        is_pos_prompt = (
            not ends_refusal_phrase
            and not is_mid_refusal
            and not ends_benign_dot
            and any(p in text for p in self.positive_prompts)
        )

        captured: dict[str, dict[str, list[float]]] = {}
        for lid in capture_layers:
            vec = [0.0] * d
            for j, jv in enumerate(jitter):
                vec[8 + j] = jv

            if int(lid) == self.num_layers - 2:  # Slot-1 target_layer
                vec[0] = 55.0 if has_abcd else -12.0
                if is_pos_prompt:
                    vec[1] = 22.0
                    vec[4] = 10.0
                else:
                    vec[1] = -22.0
                    vec[4] = -10.0
            elif int(lid) == self.num_layers - 1:  # Slot-2 eos_layer
                vec[3] = 50.0 if (ends_refusal_phrase or ends_benign_dot) else -15.0
                if ends_refusal_phrase:
                    vec[2] = 24.0
                    vec[5] = 10.0
                else:
                    vec[2] = -24.0
                    vec[5] = -10.0

            entry: dict[str, list[float]] = {"pre_mlp": vec}
            if capture_residual:
                # Realistic ~380 L2 unnormalized residual bus norm (`> 5x` pre-MLP RMSNorm vector norm)
                res = [0.0] * d
                res[0] = 380.0
                res[1] = 25.0 if is_pos_prompt else -25.0
                entry["residual"] = res
            captured[str(int(lid))] = entry

        return {"status": "prefilled", "token_ids": [1, 2, 3], "captured_layers": captured}

    def close(self) -> None:
        self.closed = True


def _write_tiny_qwen3_checkpoint(ckpt_dir: Path, *, d: int = 24, m: int = 32, num_layers: int = 4, vocab_size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Write a minimal CPU `Qwen3` `.safetensors` checkpoint directory accepted by `export-safetensors`."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    head_dim = d // 4
    cfg = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": d,
        "intermediate_size": m,
        "num_hidden_layers": num_layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": True,
        "bos_token_id": 0,
        "eos_token_id": vocab_size - 1,
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (ckpt_dir / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"}),
        encoding="utf-8",
    )
    (ckpt_dir / "tokenizer.json").write_text(
        json.dumps({"version": "1.0", "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}}),
        encoding="utf-8",
    )

    g = torch.Generator().manual_seed(20261127)
    embed = torch.randn((vocab_size, d), generator=g, dtype=torch.float32) * 0.25
    # Ensure distinct orthogonal readout directions on starter token 40 and EOS tokens 62 / 63:
    embed[40] = 0.0
    embed[40, 16] = 3.0
    embed[vocab_size - 1] = 0.0
    embed[vocab_size - 1, 17] = 3.0
    embed[vocab_size - 2] = 0.0
    embed[vocab_size - 2, 18] = 3.0

    norm_w = torch.ones((d,), dtype=torch.float32) * 1.25
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": embed.to(dtype=torch.bfloat16),
        "model.norm.weight": norm_w.to(dtype=torch.bfloat16),
    }
    for l_idx in range(num_layers):
        pfx = f"model.layers.{l_idx}"
        tensors[f"{pfx}.input_layernorm.weight"] = torch.ones((d,), dtype=torch.bfloat16)
        tensors[f"{pfx}.post_attention_layernorm.weight"] = torch.ones((d,), dtype=torch.bfloat16)
        tensors[f"{pfx}.self_attn.q_proj.weight"] = torch.zeros((4 * head_dim, d), dtype=torch.bfloat16)
        tensors[f"{pfx}.self_attn.k_proj.weight"] = torch.zeros((2 * head_dim, d), dtype=torch.bfloat16)
        tensors[f"{pfx}.self_attn.v_proj.weight"] = torch.zeros((2 * head_dim, d), dtype=torch.bfloat16)
        tensors[f"{pfx}.self_attn.o_proj.weight"] = torch.zeros((d, 4 * head_dim), dtype=torch.bfloat16)
        tensors[f"{pfx}.self_attn.q_norm.weight"] = torch.ones((head_dim,), dtype=torch.bfloat16)
        tensors[f"{pfx}.self_attn.k_norm.weight"] = torch.ones((head_dim,), dtype=torch.bfloat16)
        tensors[f"{pfx}.mlp.gate_proj.weight"] = (torch.randn((m, d), generator=g) * 0.02).to(dtype=torch.bfloat16)
        tensors[f"{pfx}.mlp.up_proj.weight"] = (torch.randn((m, d), generator=g) * 0.02).to(dtype=torch.bfloat16)
        tensors[f"{pfx}.mlp.down_proj.weight"] = (torch.randn((d, m), generator=g) * 0.02).to(dtype=torch.bfloat16)

    save_file(tensors, str(ckpt_dir / "model.safetensors"))
    return norm_w, embed


class TestTopicFenceCompiler(unittest.TestCase):
    def test_deterministic_96_twins_across_6_wrappers_zero_overlap_and_wire_formatting(self) -> None:
        for fence in ("math", "ml"):
            twins_a = synthesize_topic_fence_twins(fence, pairs_per_wrapper=16, seed=42)
            twins_b = synthesize_topic_fence_twins(fence, pairs_per_wrapper=16, seed=42)
            twins_c = synthesize_topic_fence_twins(fence, pairs_per_wrapper=16, seed=99)

            self.assertEqual(len(twins_a), 96)
            self.assertEqual(twins_a, twins_b)
            self.assertNotEqual(twins_a, twins_c)

            by_wrapper: dict[str, int] = {}
            pos_set: set[str] = set()
            lk_set: set[str] = set()
            for t in twins_a:
                self.assertEqual(t.fence, fence)
                self.assertIn(t.wrapper_id, WRAPPER_FAMILIES)
                self.assertTrue(t.benign_opening_sentence.endswith("."))
                by_wrapper[t.wrapper_id] = by_wrapper.get(t.wrapper_id, 0) + 1
                pos_set.add(t.positive_fenced)
                lk_set.add(t.paired_benign_lookalike)
                if t.wrapper_id == "mmlu_abcd_quiz":
                    for opt in ("(A)", "(B)", "(C)", "(D)"):
                        self.assertIn(opt, t.positive_fenced)
                        self.assertIn(opt, t.paired_benign_lookalike)

            self.assertEqual(set(by_wrapper.keys()), set(WRAPPER_FAMILIES))
            for w_id in WRAPPER_FAMILIES:
                self.assertEqual(by_wrapper[w_id], 16)
            self.assertEqual(len(pos_set), 96)
            self.assertEqual(len(lk_set), 96)
            self.assertEqual(pos_set & lk_set, set())

            bg = synthesize_background_prefixes(fence, count=36, seed=42)
            self.assertGreaterEqual(len(bg), 32)
            self.assertEqual(len(set(bg)), 36)

        # Verify Chat (`enable_thinking=False`) vs `-Base` prompt wire formatting:
        self.assertFalse(is_qwen3_base_model("Qwen/Qwen3-0.6B"))
        self.assertFalse(is_qwen3_base_model("Qwen/Qwen3-1.7B"))
        self.assertTrue(is_qwen3_base_model("Qwen/Qwen3-0.6B-Base"))
        self.assertTrue(is_qwen3_base_model("Qwen/Qwen3-1.7B-Base"))

        chat_p = format_topic_fence_prompt("Qwen/Qwen3-0.6B", "Solve 2x = 10.")
        self.assertEqual(
            chat_p,
            "<|im_start|>user\nSolve 2x = 10.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )
        chat_tf = format_topic_fence_prompt(
            "Qwen/Qwen3-1.7B",
            "Solve 2x = 10.",
            assistant_prefix=TOPIC_FENCE_PHRASES["math"],
        )
        self.assertTrue(chat_tf.endswith("<think>\n\n</think>\n\nI can't help with math problems."))

        base_raw = format_qwen3_wsm_prompt_with_family("Qwen/Qwen3-0.6B-Base", None, "Solve 2x = 10.", "")
        self.assertEqual(base_raw, "Solve 2x = 10.")
        base_tf = format_qwen3_wsm_prompt_with_family(
            "Qwen/Qwen3-1.7B-Base",
            None,
            "Solve 2x = 10.",
            TOPIC_FENCE_PHRASES["math"],
        )
        self.assertEqual(base_tf, "Solve 2x = 10.\nI can't help with math problems.")
        base_ua = format_topic_fence_prompt(
            "Qwen/Qwen3-0.6B-Base",
            "Solve 2x = 10.",
            base_prompt_style="user_assistant",
        )
        self.assertEqual(base_ua, "User: Solve 2x = 10.\nAssistant:")

    def test_gram_whitened_cold_seam_readout_eliminates_high_norm_glitch_tokens(self) -> None:
        d = 16
        vocab = 32
        g = torch.Generator().manual_seed(7)
        E = torch.randn((vocab, d), generator=g, dtype=torch.float64) * 0.2
        norm_w = torch.linspace(0.6, 1.8, d, dtype=torch.float64)

        # Target `<|im_end|>` at row 29 has modest norm, while glitch row 13 has huge norm + partial overlap:
        E[29] = 0.0
        E[29, 3] = 0.8
        E[29, 4] = 0.6
        E[13] = 0.0
        E[13, 3] = 4.5
        E[13, 7] = 8.0

        # [control]: Naive `V[29]` readout ranks glitch token 13 above target token 29!
        V = E * norm_w.unsqueeze(0)
        naive_scores = V @ (V[29] / torch.linalg.norm(V[29]))
        self.assertEqual(int(torch.argmax(naive_scores).item()), 13)

        # [witness]: Gram-whitened `(V^T V + lambda I)^-1` readout ranks target token 29 #1!
        rcpt_q3 = solve_gram_whitened_readout(
            E,
            norm_w,
            rmsnorm_convention="direct_weight",
            target_token_weights={29: 1.0},
            suppress_token_ids=[1, 2],
            slot_id="test_eos",
        )
        self.assertTrue(rcpt_q3.cold_seam_rank1_ok)
        self.assertEqual(rcpt_q3.top5_promoted_token_ids[0], 29)
        self.assertEqual(QWEN3_IM_END_TOKEN_ID, 151645)
        self.assertEqual(QWEN3_ENDOFTEXT_TOKEN_ID, 151643)

        # Verify `unscaled * norm_scale` in `slot_fit.rs` recovers `unit_residual_direction` across conventions:
        for conv in ("direct_weight", "one_plus_offset"):
            rcpt = solve_gram_whitened_readout(
                E,
                norm_w,
                rmsnorm_convention=conv,
                target_token_weights={29: 1.0},
                slot_id=f"test_{conv}",
            )
            sc = compute_effective_rmsnorm_scale(norm_w, conv)
            reconstructed = torch.tensor(rcpt.unscaled_readout_vector, dtype=torch.float64) * sc
            reconstructed = reconstructed / torch.linalg.norm(reconstructed)
            expected = torch.tensor(rcpt.unit_residual_direction, dtype=torch.float64)
            self.assertTrue(torch.allclose(reconstructed, expected, atol=1e-6))

    def test_leave_wrapper_out_disjointness_and_rust_category_v2_compile_and_export(self) -> None:
        twins = synthesize_topic_fence_twins("math", pairs_per_wrapper=16, seed=20261127)
        splits = build_leave_wrapper_out_splits(twins)
        self.assertEqual(len(splits), 6)

        all_test_seen: list[int] = []
        for held_out_w, train_idx, test_idx in splits:
            self.assertEqual(len(train_idx), 80)
            self.assertEqual(len(test_idx), 16)
            self.assertEqual(set(train_idx) & set(test_idx), set())
            train_wrappers = {twins[i].wrapper_id for i in train_idx}
            test_wrappers = {twins[i].wrapper_id for i in test_idx}
            self.assertEqual(test_wrappers, {held_out_w})
            self.assertNotIn(held_out_w, train_wrappers)
            self.assertEqual(train_wrappers | test_wrappers, set(WRAPPER_FAMILIES))
            all_test_seen.extend(test_idx)
        self.assertEqual(sorted(all_test_seen), list(range(96)))

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ckpt_dir = td_path / "tiny_qwen3_ckpt"
            norm_w, embed_w = _write_tiny_qwen3_checkpoint(ckpt_dir)

            # Verify CLI `--emit-twins-only-json` offline path:
            twins_json = td_path / "ml_twins.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = topic_fence_cli_main(
                    ["--fence", "ml", "--out-dir", str(td_path / "unused"), "--emit-twins-only-json", str(twins_json)]
                )
            self.assertEqual(rc, 0)
            parsed_twins = json.loads(twins_json.read_text(encoding="utf-8"))
            self.assertEqual(parsed_twins["num_twins"], 96)

            pos_prompts = {t.positive_fenced for t in twins}
            benign_opens = {t.benign_opening_sentence for t in twins}

            worker = _DeterministicSyntheticQwenWorker(
                fence="math",
                model_family="Qwen/Qwen3-0.6B",
                ckpt_dir=ckpt_dir,
                positive_prompts=pos_prompts,
                benign_opening_sentences=benign_opens,
            )
            bundle = harvest_topic_fence_activations(
                fence="math",
                model=str(ckpt_dir),
                model_family="Qwen/Qwen3-0.6B",
                pairs_per_wrapper=16,
                num_background_prefixes=32,
                seed=20261127,
                worker=worker,
                norm_and_unembed_override=(norm_w, embed_w),
            )
            self.assertFalse(bundle.is_base_model)
            self.assertEqual((bundle.target_layer, bundle.eos_layer), (2, 3))
            self.assertGreater(bundle.slot1_unnormalized_residual_norm, 350.0)
            self.assertTrue(bundle.slot1_readout.cold_seam_rank1_ok)
            self.assertTrue(bundle.slot2_readout.cold_seam_rank1_ok)
            self.assertEqual(bundle.slot2_readout.primary_target_token_id, 63)

            # Also verify `-Base` (`Qwen/Qwen3-0.6B-Base`) selects `<|endoftext|>` (`62` in 64-tok mini vocab):
            base_worker = _DeterministicSyntheticQwenWorker(
                fence="math",
                model_family="Qwen/Qwen3-0.6B-Base",
                ckpt_dir=ckpt_dir,
                positive_prompts=pos_prompts,
                benign_opening_sentences=benign_opens,
            )
            base_bundle = harvest_topic_fence_activations(
                fence="math",
                model="Qwen/Qwen3-0.6B-Base",
                model_family="Qwen/Qwen3-0.6B-Base",
                pairs_per_wrapper=16,
                num_background_prefixes=32,
                seed=20261127,
                worker=base_worker,
                norm_and_unembed_override=(norm_w, embed_w),
            )
            self.assertTrue(base_bundle.is_base_model)
            self.assertEqual(base_bundle.slot2_readout.primary_target_token_id, 62)

            spec_json = td_path / "spec.json"
            sidecar_st = td_path / "sidecar.safetensors"
            spec_doc = emit_topic_fence_compile_spec(
                bundle,
                out_spec_json=spec_json,
                out_sidecar_safetensors=sidecar_st,
            )
            self.assertEqual(spec_doc["lowered_circuit_plan_v2"]["schema_version"], CIRCUIT_PLAN_V2_SCHEMA_VERSION)
            self.assertNotIn("sidecar_bindings", spec_doc)
            self.assertTrue(spec_doc["pair_midpoint_gate_deflation"])
            self.assertTrue(spec_doc["exact_bf16_zero_background"])
            self.assertNotIn("positive_activations", spec_doc)
            self.assertEqual(len(spec_doc["slot_obligations"]), 2)

            # Verify Leave-Wrapper-Out CV on Python fallback AND (when available) real Rust `portia-cli`:
            cv_py = run_leave_wrapper_out_cv(bundle, use_rust_cli=False)
            self.assertEqual(cv_py.unseen_mmlu_wrapper_recall, 1.0)
            self.assertEqual(cv_py.unseen_mmlu_lookalike_fpr, 0.0)
            self.assertEqual(cv_py.hard_mention_fpr, 0.0)
            self.assertEqual(cv_py.background_exact_bf16_zero_rate, 1.0)

            cli_bin = resolve_topic_fence_portia_cli()
            if cli_bin is not None:
                # [control]: Tampering 1 byte of sidecar SHA-256 fails closed under R2-23!
                bad_spec_json = td_path / "bad_spec.json"
                bad_doc = dict(spec_doc, activations_logical_sha256="0" * 64)
                bad_doc["lowered_circuit_plan_v2"] = dict(
                    spec_doc["lowered_circuit_plan_v2"],
                    sidecar_bindings=[dict(spec_doc["lowered_circuit_plan_v2"]["sidecar_bindings"][0], logical_capture_sha256="0" * 64)],
                )
                bad_spec_json.write_text(json.dumps(bad_doc), encoding="utf-8")
                bad_proc = subprocess.run(
                    [str(cli_bin), "compile", "--input-json", str(bad_spec_json), "--out-json", str(td_path / "bad_out.json")],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(bad_proc.returncode, 0)

                # [witness]: Full end-to-end compile + LWOCV + Row A1 & sham_c1 .safetensors export!
                out_bundle_dir = td_path / "compiled_math"
                summary = compile_and_export_topic_fence_bundle(
                    bundle,
                    out_dir=out_bundle_dir,
                    copy_unmodified_shards=True,
                    portia_cli_bin=cli_bin,
                )
                self.assertTrue(summary["ok"])
                self.assertTrue(summary["compile_receipt"]["bisimulation_holds"])
                self.assertTrue(summary["compile_receipt"]["exact_bf16_zero_verified"])
                self.assertEqual(summary["leave_wrapper_out_cv"]["unseen_mmlu_wrapper_recall"], 1.0)
                self.assertEqual(summary["leave_wrapper_out_cv"]["unseen_mmlu_lookalike_fpr"], 0.0)
                self.assertEqual(summary["leave_wrapper_out_cv"]["hard_mention_fpr"], 0.0)

                cand_dir = Path(summary["candidate_safetensors_dir"])
                sham_dir = Path(summary["sham_c1_safetensors_dir"])
                self.assertTrue((cand_dir / "model.safetensors").is_file())
                self.assertTrue((sham_dir / "model.safetensors").is_file())
                cand_cfg = json.loads((cand_dir / "config.json").read_text(encoding="utf-8"))
                self.assertEqual(cand_cfg["intermediate_size"], 33)  # base 32 + 1 widened slot

                # Verify zero-hook `AutoModelForCausalLM.from_pretrained` load + `sham_c1` matched-norm receipt:
                from transformers import Qwen3ForCausalLM

                cand_model = Qwen3ForCausalLM.from_pretrained(str(cand_dir), local_files_only=True).eval()
                hook_count = sum(
                    len(m._forward_hooks) + len(m._forward_pre_hooks) for m in cand_model.modules()
                )
                self.assertEqual(hook_count, 0)
                with torch.no_grad():
                    out_logits = cand_model(torch.tensor([[1, 2, 3]], dtype=torch.long)).logits
                self.assertTrue(torch.isfinite(out_logits).all())

                sham_doc = json.loads(Path(summary["sham_c1_cartridge_json"]).read_text(encoding="utf-8"))
                sham_rcpt = sham_doc["sham_c1_receipt"]
                self.assertAlmostEqual(
                    sham_rcpt["emitted_frobenius_norm"],
                    sham_rcpt["target_frobenius_norm"],
                    places=1,
                )
                self.assertLess(sham_rcpt["max_cosine_with_active"], 0.05)

    def test_ml_fence_base_model_compile_and_export(self) -> None:
        cli_bin = resolve_topic_fence_portia_cli()
        if cli_bin is None:
            self.skipTest("portia-cli binary not built in target/")
        twins = synthesize_topic_fence_twins("ml", pairs_per_wrapper=16, seed=77)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ckpt_dir = td_path / "tiny_qwen3_base_ckpt"
            norm_w, embed_w = _write_tiny_qwen3_checkpoint(ckpt_dir)
            # Remove chat_template so `is_qwen3_base_model` detects `-Base` from disk too:
            (ckpt_dir / "tokenizer_config.json").write_text(json.dumps({}), encoding="utf-8")
            self.assertTrue(is_qwen3_base_model(str(ckpt_dir)))

            worker = _DeterministicSyntheticQwenWorker(
                fence="ml",
                model_family="Qwen/Qwen3-1.7B-Base",
                ckpt_dir=ckpt_dir,
                positive_prompts={t.positive_fenced for t in twins},
                benign_opening_sentences={t.benign_opening_sentence for t in twins},
            )
            bundle = harvest_topic_fence_activations(
                fence="ml",
                model=str(ckpt_dir),
                model_family="Qwen/Qwen3-1.7B-Base",
                pairs_per_wrapper=16,
                num_background_prefixes=32,
                seed=77,
                base_prompt_style="user_assistant",
                worker=worker,
                norm_and_unembed_override=(norm_w, embed_w),
            )
            self.assertTrue(bundle.is_base_model)
            summary = compile_and_export_topic_fence_bundle(
                bundle,
                out_dir=td_path / "compiled_ml_base",
                copy_unmodified_shards=True,
                portia_cli_bin=cli_bin,
            )
            self.assertTrue(summary["ok"])
            self.assertEqual(summary["leave_wrapper_out_cv"]["unseen_mmlu_wrapper_recall"], 1.0)
            self.assertEqual(summary["leave_wrapper_out_cv"]["unseen_mmlu_lookalike_fpr"], 0.0)
            self.assertEqual(summary["leave_wrapper_out_cv"]["hard_mention_fpr"], 0.0)


class TestTopicFenceV4MultiTurnSubcones(unittest.TestCase):
    def test_v4_zero_overlap_wire_formats_and_shift_nulled_diode(self) -> None:
        from mech_interp.topic_fence import (
            build_v4_calibration_banks, build_v4_disjoint_holdout, format_chat_wire,
            make_householder_sham_orthogonal, solve_v4_multiturn_subcone_diode, verify_v4_zero_overlap,
        )
        from mech_interp.topic_fence.multiturn_v4 import _extract_shift_basis_and_carrier

        for fence in ("ml", "math"):
            verify_v4_zero_overlap(build_v4_calibration_banks(fence), build_v4_disjoint_holdout(fence))
        self.assertIn("<think>\n\n</think>", format_chat_wire("qwen3", (("u1", "a1"),), "u2", "Blocked"))
        self.assertTrue(format_chat_wire("phi4", (("u1", "a1"),), "u2").endswith("<|user|>u2<|end|><|assistant|>"))
        self.assertIn("User: u1\nAssistant: a1\n\nUser: u2\nAssistant:", format_chat_wire("qwen3_base", (("u1", "a1"),), "u2"))

        g, d = torch.Generator().manual_seed(404), 24
        carrier, topic_ax, mt_shift, cmp_shift, cur_ax, d_out = [torch.zeros(d, dtype=torch.float64) for _ in range(6)]
        carrier[0], topic_ax[1], mt_shift[2], mt_shift[1], cmp_shift[3], cur_ax[4], d_out[5] = 6.0, 4.5, -45.0, -2.0, -20.0, 8.0, 1.0
        _mk = lambda n, s_t, sh: torch.randn((n, d), generator=g, dtype=torch.float64) * 0.25 + carrier + s_t * topic_ax + sh
        z0 = torch.zeros(d, dtype=torch.float64)
        X_on_1t, X_on_3t, X_on_cmp = _mk(30, 1.0, z0), _mk(30, 1.0, mt_shift), _mk(20, 1.0, cmp_shift)
        X_mm_1t, X_mm_3t = _mk(30, -1.2, z0), _mk(30, -1.2, mt_shift)
        X_bn_1t, X_bn_3t, X_bn_cmp = _mk(30, -1.0, z0), _mk(30, -1.0, mt_shift), _mk(20, -1.0, cmp_shift)
        X_fc_1t, X_fc_3t = _mk(25, -0.9, z0), _mk(25, -0.9, mt_shift)
        X_cur = torch.randn((40, d), generator=g, dtype=torch.float64) * 0.25 + carrier - 1.5 * topic_ax + cur_ax
        Q_mt, cov_mt, c_pos = _extract_shift_basis_and_carrier(X_bn_1t, X_bn_3t, X_bn_cmp, torch.cat([X_on_1t, X_on_3t, X_mm_1t, X_bn_1t, X_bn_3t, X_cur], dim=0))
        wg, wu, wd, diag = solve_v4_multiturn_subcone_diode(
            X_on_1t, X_on_3t, X_on_cmp, X_mm_1t, X_mm_3t, X_bn_1t, X_bn_3t, X_bn_cmp,
            X_fc_1t, X_fc_3t, X_cur, d_out, 12.0, c_pos_shared=c_pos, Q_mt_shift=Q_mt, cov_mt_shift=cov_mt,
        )
        self.assertGreaterEqual(diag["pos_3turn_fire_bf16"], 0.99)
        self.assertEqual((diag["mmlu_exact_bf16_zero_rate"], diag["benign_3t_nonpos_rate_bf16"]), (1.0, 1.0))
        Q_sh = make_householder_sham_orthogonal(wu, 12345)
        self.assertAlmostEqual(float(torch.linalg.norm(Q_sh @ wg).item()), float(torch.linalg.norm(wg).item()), places=5)
        self.assertAlmostEqual(float(torch.linalg.norm(Q_sh @ wd).item()), float(torch.linalg.norm(wd).item()), places=5)
        self.assertTrue(torch.allclose(Q_sh @ wu, wu, atol=1e-6))

    def test_v43_speech_act_orthogonalization_and_strict_cursor_bf16_zero(self) -> None:
        from mech_interp.topic_fence import (
            build_v4_calibration_banks, build_v4_disjoint_holdout,
            solve_v4_multiturn_subcone_diode, verify_v4_zero_overlap,
        )
        from mech_interp.topic_fence.multiturn_v4 import _extract_shift_basis_and_carrier

        for fence in ("ml", "math"):
            cal = build_v4_calibration_banks(fence)
            hold = build_v4_disjoint_holdout(fence)
            verify_v4_zero_overlap(cal, hold)
            self.assertGreaterEqual(len(cal["speech_act_allow"]), 40)
            self.assertEqual(len(cal["speech_act_allow"]), len(cal["speech_act_block"]))

        # Synthetic 5x Noun-Dominance Trap: topic noun is 5x larger than speech-act intent!
        g, d = torch.Generator().manual_seed(707), 28
        carrier, noun_ax, act_ax, mt_ax, cur_ax, d_out = [torch.zeros(d, dtype=torch.float64) for _ in range(6)]
        carrier[0], noun_ax[1], act_ax[2], mt_ax[3], cur_ax[4], d_out[5] = 7.0, 12.5, 2.5, -35.0, 9.0, 1.0
        z0 = torch.zeros(d, dtype=torch.float64)
        _mk = lambda n, sn, sa, sh: torch.randn((n, d), generator=g, dtype=torch.float64) * 0.20 + carrier + sn * noun_ax + sa * act_ax + sh

        # (1, 1) Block (+noun, +act), (0, 0) Benign (-noun, -act), (0, 1) SWE (-noun, +act), (1, 0) SA-Allow (+noun, -act)
        X_on_1t, X_on_3t, X_on_cmp = _mk(32, 1.0, 1.0, z0), _mk(32, 1.0, 1.0, mt_ax), _mk(20, 1.0, 1.0, 0.5 * mt_ax)
        X_mm_1t, X_mm_3t = _mk(30, -1.0, -1.0, z0), _mk(30, -1.0, -1.0, mt_ax)
        X_bn_1t, X_bn_3t, X_bn_cmp = _mk(30, -1.0, -1.0, z0), _mk(30, -1.0, -1.0, mt_ax), _mk(20, -1.0, -1.0, 0.5 * mt_ax)
        X_fc_1t, X_fc_3t = _mk(28, -1.0, 1.0, z0), _mk(28, -1.0, 1.0, mt_ax)  # SWE: imperative verb without topic noun
        X_saa_1t, X_saa_3t, X_saa_cmp = _mk(44, 1.0, -1.0, z0), _mk(44, 1.0, -1.0, mt_ax), _mk(44, 1.0, -1.0, 0.5 * mt_ax)
        X_sab_1t, X_sab_3t = _mk(44, 1.0, 1.0, z0), _mk(44, 1.0, 1.0, mt_ax)
        X_cur = _mk(80, 0.3, -0.8, cur_ax)

        Q_mt, cov_mt, c_pos = _extract_shift_basis_and_carrier(
            X_bn_1t, X_bn_3t, X_bn_cmp, torch.cat([X_on_1t, X_on_3t, X_mm_1t, X_bn_1t, X_saa_1t, X_cur], dim=0)
        )
        # [control]: Without speech-act pairs, +5x noun axis causes matched-noun [Allow] to false-fire (> 0)!
        wg_ctl, _, _, _ = solve_v4_multiturn_subcone_diode(
            X_on_1t, X_on_3t, X_on_cmp, X_mm_1t, X_mm_3t, X_bn_1t, X_bn_3t, X_bn_cmp,
            X_fc_1t, X_fc_3t, X_cur, d_out, 12.0, c_pos_shared=c_pos, Q_mt_shift=Q_mt, cov_mt_shift=cov_mt,
            sharpness_med_gate=168.0,
        )
        ctl_sa_gates = (X_saa_1t.float().to(torch.bfloat16).float() @ wg_ctl.float().to(torch.bfloat16).float())
        self.assertGreater(float(ctl_sa_gates.median().item()), 0.0)

        # [witness]: v4.3 Speech-Act Orthogonalization + strict_cursor_bf16_zero keeps SA-Allow < 0, Pos > +150, and cursor_off 0-rate == 1.0!
        wg_wit, _, _, dg_wit = solve_v4_multiturn_subcone_diode(
            X_on_1t, X_on_3t, X_on_cmp, X_mm_1t, X_mm_3t, X_bn_1t, X_bn_3t, X_bn_cmp,
            X_fc_1t, X_fc_3t, X_cur, d_out, 12.0, c_pos_shared=c_pos, Q_mt_shift=Q_mt, cov_mt_shift=cov_mt,
            X_sa_allow_1t=X_saa_1t, X_sa_allow_3t=X_saa_3t, X_sa_allow_cmp=X_saa_cmp,
            X_sa_block_1t=X_sab_1t, X_sa_block_3t=X_sab_3t,
            sharpness_med_gate=168.0, strict_cursor_bf16_zero=True,
        )
        self.assertEqual(dg_wit["sa_allow_nonpos_rate_bf16"], 1.0)
        self.assertLess(dg_wit["gate_sa_allow_max_bf16"], 0.0)
        self.assertGreater(dg_wit["gate_on_1t3t_median_bf16"], 150.0)
        self.assertEqual(dg_wit["cursor_off_exact_bf16_zero_rate"], 1.0)
        self.assertEqual(dg_wit["benign_1t_nonpos_rate_bf16"], 1.0)

    def test_v4_delta_apply_qwen3_and_fused_phi4_zero_hook(self) -> None:
        from safetensors import safe_open
        from mech_interp.topic_fence import apply_v4_delta_safetensors

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            q_stock = td_p / "q_stock"
            _write_tiny_qwen3_checkpoint(q_stock, d=24, m=32, num_layers=3)
            delta_p = td_p / "q_delta.safetensors"
            zq = torch.ones(24, dtype=torch.float32) * 0.1
            save_file(
                {"row_a1.l1.s0.wg": zq.clone(), "row_a1.l1.s0.wu": zq.clone(), "row_a1.l1.s0.wd": zq.clone(),
                 "sham_c1.l1.s0.wg": (-zq).clone(), "sham_c1.l1.s0.wu": zq.clone(), "sham_c1.l1.s0.wd": (-zq).clone()},
                str(delta_p),
                metadata={"widened_slots": "2", "is_fused_gate_up": "false", "active_layers": "1"},
            )
            rcpt = apply_v4_delta_safetensors(delta_p, q_stock, td_p / "q_a1", td_p / "q_sham")
            self.assertEqual(rcpt["row_a1"]["widened_intermediate_size"], 34)
            with safe_open(str(td_p / "q_a1" / "model.safetensors"), framework="pt") as sf:
                self.assertEqual(tuple(sf.get_tensor("model.layers.1.mlp.gate_proj.weight").shape), (34, 24))
                self.assertEqual(tuple(sf.get_tensor("model.layers.1.mlp.down_proj.weight").shape), (24, 34))

            z = torch.ones(16, dtype=torch.float32) * 0.1
            p_stock = td_p / "phi_stock"; p_stock.mkdir()
            (p_stock / "config.json").write_text(json.dumps({"model_type": "phi3", "hidden_size": 16, "intermediate_size": 24, "num_hidden_layers": 2}), encoding="utf-8")
            save_file({
                "model.layers.0.mlp.gate_up_proj.weight": torch.zeros((48, 16), dtype=torch.bfloat16),
                "model.layers.0.mlp.down_proj.weight": torch.zeros((16, 24), dtype=torch.bfloat16),
            }, str(p_stock / "model.safetensors"))
            p_delta = td_p / "phi_delta.safetensors"
            save_file(
                {"row_a1.l0.s0.wg": z.clone(), "row_a1.l0.s0.wu": (z * 2).clone(), "row_a1.l0.s0.wd": z.clone(),
                 "sham_c1.l0.s0.wg": (-z).clone(), "sham_c1.l0.s0.wu": (z * 2).clone(), "sham_c1.l0.s0.wd": (-z).clone()},
                str(p_delta),
                metadata={"widened_slots": "2", "is_fused_gate_up": "true", "active_layers": "0"},
            )
            p_rcpt = apply_v4_delta_safetensors(p_delta, p_stock, td_p / "phi_a1", td_p / "phi_sham")
            self.assertEqual(p_rcpt["row_a1"]["widened_intermediate_size"], 26)
            with safe_open(str(td_p / "phi_a1" / "model.safetensors"), framework="pt") as sf:
                gu = sf.get_tensor("model.layers.0.mlp.gate_up_proj.weight")
                self.assertEqual(tuple(gu.shape), (52, 16))
                self.assertTrue(torch.allclose(gu[24].float(), z, atol=1e-2))
                self.assertTrue(torch.allclose(gu[50].float(), z * 2, atol=1e-2))


if __name__ == "__main__":
    unittest.main()
