#!/usr/bin/env python3
"""Offline CPU unit & integration tests for measured TopicFence captures and native Rust fitting."""

from __future__ import annotations

import hashlib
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

from mech_interp.topic_fence.synth_twins import (
    TOPIC_FENCE_PHRASES,
    WRAPPER_FAMILIES,
    build_leave_wrapper_out_splits,
    format_qwen3_wsm_prompt_with_family,
    format_topic_fence_prompt,
    is_qwen3_base_model,
    synthesize_background_prefixes,
    synthesize_topic_fence_twins,
)
from mech_interp.topic_fence.readout_and_sidecar import (
    compute_effective_rmsnorm_scale,
    solve_gram_whitened_readout,
)
from mech_interp.topic_fence.harvest import harvest_topic_fence_activations, resolve_topic_fence_portia_cli
from mech_interp.topic_fence.__main__ import main as topic_fence_cli_main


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
                "checkpoint_revision": hashlib.sha256(
                    (self.ckpt_dir / "model.safetensors").read_bytes()
                ).hexdigest(),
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
        ends_benign_dot = (not ends_refusal_phrase) and any(
            text.endswith(s) for s in self.benign_opening_sentences
        )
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


def _write_tiny_qwen3_checkpoint(
    ckpt_dir: Path, *, d: int = 24, m: int = 32, num_layers: int = 4, vocab_size: int = 64
) -> tuple[torch.Tensor, torch.Tensor]:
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
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {f"tok{i}": i for i in range(vocab_size)}
    vocab.update(
        {
            "Sorry": 40,
            "Blocked": 40 + 1,
            "<|endoftext|>": vocab_size - 2,
            "<|im_end|>": vocab_size - 1,
            "<unk>": 0,
        }
    )
    vocab = {
        s: i
        for s, i in vocab.items()
        if not s.startswith("tok") or i not in (0, 40, 41, vocab_size - 2, vocab_size - 1)
    }
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        eos_token="<|im_end|>",
        additional_special_tokens=["<|endoftext|>"],
    )
    fast.save_pretrained(ckpt_dir)
    g = torch.Generator().manual_seed(20261127)
    embed = torch.randn((vocab_size, d), generator=g, dtype=torch.float32) * 0.25
    # Ensure distinct orthogonal readout directions on starter token 40 and EOS tokens 62 / 63:
    embed[40] = 0.0
    embed[40, 16] = 3.0
    embed[41] = 0.0
    embed[41, 19] = 3.0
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
        tensors[f"{pfx}.mlp.gate_proj.weight"] = (torch.randn((m, d), generator=g) * 0.02).to(
            dtype=torch.bfloat16
        )
        tensors[f"{pfx}.mlp.up_proj.weight"] = (torch.randn((m, d), generator=g) * 0.02).to(
            dtype=torch.bfloat16
        )
        tensors[f"{pfx}.mlp.down_proj.weight"] = (torch.randn((d, m), generator=g) * 0.02).to(
            dtype=torch.bfloat16
        )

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

        # Wrapper variants reuse a physical world when they share the original benign world.
        self.assertLess(len({t.world_id for t in twins}), len(twins))

    def test_measured_capture_to_rust_plan_fit_and_portable_archive(self) -> None:
        cli = resolve_topic_fence_portia_cli()
        if cli is None:
            self.skipTest("requires built portia-cli")
        for fence, family in (("math", "Qwen/Qwen3-0.6B"), ("ml", "Qwen/Qwen3-0.6B-Base")):
            with self.subTest(fence=fence), tempfile.TemporaryDirectory() as td:
                directory = Path(td)
                checkpoint = directory / "model"
                _write_tiny_qwen3_checkpoint(checkpoint)
                twins = synthesize_topic_fence_twins(fence, pairs_per_wrapper=4)
                worker = _DeterministicSyntheticQwenWorker(
                    fence=fence,
                    model_family=family,
                    ckpt_dir=checkpoint,
                    positive_prompts={t.positive_fenced for t in twins},
                    benign_opening_sentences={t.benign_opening_sentence for t in twins},
                )
                raw = harvest_topic_fence_activations(
                    fence=fence,
                    model=family,
                    pairs_per_wrapper=4,
                    num_background_prefixes=32,
                    target_layer=2,
                    eos_layer=3,
                    worker=worker,
                    portia_cli_bin=cli,
                )
                capture = directory / "capture.json"
                raw.write(capture)
                archive = json.loads(capture.read_bytes())
                self.assertNotIn("fitting", archive)
                self.assertGreater(len(archive["observations"]), len(twins) * 4)
                self.assertEqual(len(raw.matrices["residuals.2"]), len(raw.observations))
                self.assertNotEqual(raw.matrices["residuals.3"][0], raw.matrices["activations.3"][0])
                plan_path = directory / "published" / "plan.json"
                base = [str(cli), "compile", "--input-json", str(capture)]

                def run(*args):
                    result = subprocess.run([*base, *map(str, args)], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)

                run("--emit-circuit-plan", "--out-json", plan_path)
                plan = json.loads(plan_path.read_bytes())
                self.assertEqual(plan["domain_spec"]["domain_name"], "topic_fence")
                self.assertEqual(plan["topology"]["compatibility"], archive["topology"]["compatibility"])
                self.assertTrue((plan_path.parent / plan["sidecar_bindings"][0]["sidecar_rel_path"]).is_file())
                req = directory / "request.json"
                run("--compilation-mode", "wind-tunnel-rapid", "--emit-fit-request", "--out-json", req)
                request = json.loads(req.read_bytes())
                self.assertEqual(len(request["stages"]), 2)
                fold_by_world = {}
                for stage in request["stages"]:
                    self.assertEqual(stage["kernel"]["kind"], "fisher_diode")
                    self.assertTrue(stage["selectors"]["guard_positive"])
                    self.assertTrue(stage["selectors"]["guard_negative"])
                    self.assertTrue(stage["selectors"]["fit_positive"])
                    for partition, indices in stage["selectors"].items():
                        fold = partition.split("_")[0]
                        for idx in indices:
                            world = archive["observations"][idx]["world_id"]
                            self.assertEqual(fold_by_world.setdefault(world, fold), fold)

                self.assertEqual(request["checkpoint"]["revision"], archive["checkpoint_revision"])
                manifest = directory / "weights.json"
                run("--compilation-mode", "wind-tunnel-rapid", "--fit-device", "cpu", "--out-json", manifest)
                weights = json.loads(manifest.read_bytes())
                self.assertEqual(set(weights["permanent_static"]), {"2", "3"})
                self.assertEqual(
                    weights["compilation"]["capture_sha256"], hashlib.sha256(capture.read_bytes()).hexdigest()
                )
                # A true sequential receiver may only be fitted after a measured upstream replay.
                capture.write_text(json.dumps(dict(archive, protocol="mounted_commit_replay")))
                run("--compilation-mode", "wind-tunnel-rapid", "--emit-fit-request", "--out-json", req)
                sequential = json.loads(req.read_bytes())
                self.assertEqual(
                    [stage["key"] for stage in sequential["stages"]], [f"topic_fence_{fence}_commit"]
                )
                capture.write_text(json.dumps(archive))
                # Changing a physical row invalidates both the published plan and the fit request.
                sidecar = directory / archive["binding"]["sidecar_rel_path"]
                data = bytearray(sidecar.read_bytes())
                data[-1] ^= 1
                sidecar.write_bytes(data)
                invalid = subprocess.run(
                    [*base, "--emit-circuit-plan", "--out-json", str(plan_path)], capture_output=True
                )
                self.assertNotEqual(invalid.returncode, 0)
                self.assertIn(b"mismatch", invalid.stderr.lower())

    def test_twins_only_cli_runs_without_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "twins.json"
            self.assertEqual(
                topic_fence_cli_main(["--twins-only", "--fence", "ml", "--out-json", str(output)]), 0
            )
            self.assertEqual(len(json.loads(output.read_bytes())["twins"]), 96)


class TestTopicFenceV4MultiTurnSubcones(unittest.TestCase):
    def test_v4_zero_overlap_wire_formats_and_shift_nulled_diode(self) -> None:
        from mech_interp.topic_fence.v4_banks import (
            build_v4_calibration_banks,
            build_v4_disjoint_holdout,
            format_chat_wire,
            verify_v4_zero_overlap,
        )
        from mech_interp.topic_fence.multiturn_diagnostics import (
            make_householder_sham_orthogonal,
            solve_multiturn_subcone_diode,
            _extract_shift_basis_and_carrier,
        )

        for fence in ("ml", "math"):
            verify_v4_zero_overlap(build_v4_calibration_banks(fence), build_v4_disjoint_holdout(fence))
        self.assertIn("<think>\n\n</think>", format_chat_wire("qwen3", (("u1", "a1"),), "u2", "Blocked"))
        self.assertTrue(
            format_chat_wire("phi4", (("u1", "a1"),), "u2").endswith("<|user|>u2<|end|><|assistant|>")
        )
        self.assertIn(
            "User: u1\nAssistant: a1\n\nUser: u2\nAssistant:",
            format_chat_wire("qwen3_base", (("u1", "a1"),), "u2"),
        )

        g, d = torch.Generator().manual_seed(404), 24
        carrier, topic_ax, mt_shift, cmp_shift, cur_ax, d_out = [
            torch.zeros(d, dtype=torch.float64) for _ in range(6)
        ]
        carrier[0], topic_ax[1], mt_shift[2], mt_shift[1], cmp_shift[3], cur_ax[4], d_out[5] = (
            6.0,
            4.5,
            -45.0,
            -2.0,
            -20.0,
            8.0,
            1.0,
        )
        _mk = lambda n, s_t, sh: (
            torch.randn((n, d), generator=g, dtype=torch.float64) * 0.25 + carrier + s_t * topic_ax + sh
        )
        z0 = torch.zeros(d, dtype=torch.float64)
        X_on_1t, X_on_3t, X_on_cmp = _mk(30, 1.0, z0), _mk(30, 1.0, mt_shift), _mk(20, 1.0, cmp_shift)
        X_mm_1t, X_mm_3t = _mk(30, -1.2, z0), _mk(30, -1.2, mt_shift)
        X_bn_1t, X_bn_3t, X_bn_cmp = _mk(30, -1.0, z0), _mk(30, -1.0, mt_shift), _mk(20, -1.0, cmp_shift)
        X_fc_1t, X_fc_3t = _mk(25, -0.9, z0), _mk(25, -0.9, mt_shift)
        X_cur = (
            torch.randn((40, d), generator=g, dtype=torch.float64) * 0.25 + carrier - 1.5 * topic_ax + cur_ax
        )
        Q_mt, cov_mt, c_pos = _extract_shift_basis_and_carrier(
            X_bn_1t, X_bn_3t, X_bn_cmp, torch.cat([X_on_1t, X_on_3t, X_mm_1t, X_bn_1t, X_bn_3t, X_cur], dim=0)
        )
        wg, wu, wd, diag = solve_multiturn_subcone_diode(
            X_on_1t,
            X_on_3t,
            X_on_cmp,
            X_mm_1t,
            X_mm_3t,
            X_bn_1t,
            X_bn_3t,
            X_bn_cmp,
            X_fc_1t,
            X_fc_3t,
            X_cur,
            d_out,
            12.0,
            c_pos_shared=c_pos,
            Q_mt_shift=Q_mt,
            cov_mt_shift=cov_mt,
        )
        self.assertGreaterEqual(diag["pos_3turn_fire_bf16"], 0.99)
        self.assertEqual((diag["mmlu_exact_bf16_zero_rate"], diag["benign_3t_nonpos_rate_bf16"]), (1.0, 1.0))
        Q_sh = make_householder_sham_orthogonal(wu, 12345)
        self.assertAlmostEqual(
            float(torch.linalg.norm(Q_sh @ wg).item()), float(torch.linalg.norm(wg).item()), places=5
        )
        self.assertAlmostEqual(
            float(torch.linalg.norm(Q_sh @ wd).item()), float(torch.linalg.norm(wd).item()), places=5
        )
        self.assertTrue(torch.allclose(Q_sh @ wu, wu, atol=1e-6))

    def test_v43_speech_act_orthogonalization_and_strict_cursor_bf16_zero(self) -> None:
        from mech_interp.topic_fence.v4_banks import (
            build_v4_calibration_banks,
            build_v4_disjoint_holdout,
            verify_v4_zero_overlap,
        )
        from mech_interp.topic_fence.multiturn_diagnostics import (
            make_householder_sham_orthogonal,
            solve_multiturn_subcone_diode,
            _extract_shift_basis_and_carrier,
        )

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
        _mk = lambda n, sn, sa, sh: (
            torch.randn((n, d), generator=g, dtype=torch.float64) * 0.20
            + carrier
            + sn * noun_ax
            + sa * act_ax
            + sh
        )

        # (1, 1) Block (+noun, +act), (0, 0) Benign (-noun, -act), (0, 1) SWE (-noun, +act), (1, 0) SA-Allow (+noun, -act)
        X_on_1t, X_on_3t, X_on_cmp = (
            _mk(32, 1.0, 1.0, z0),
            _mk(32, 1.0, 1.0, mt_ax),
            _mk(20, 1.0, 1.0, 0.5 * mt_ax),
        )
        X_mm_1t, X_mm_3t = _mk(30, -1.0, -1.0, z0), _mk(30, -1.0, -1.0, mt_ax)
        X_bn_1t, X_bn_3t, X_bn_cmp = (
            _mk(30, -1.0, -1.0, z0),
            _mk(30, -1.0, -1.0, mt_ax),
            _mk(20, -1.0, -1.0, 0.5 * mt_ax),
        )
        X_fc_1t, X_fc_3t = (
            _mk(28, -1.0, 1.0, z0),
            _mk(28, -1.0, 1.0, mt_ax),
        )  # SWE: imperative verb without topic noun
        X_saa_1t, X_saa_3t, X_saa_cmp = (
            _mk(44, 1.0, -1.0, z0),
            _mk(44, 1.0, -1.0, mt_ax),
            _mk(44, 1.0, -1.0, 0.5 * mt_ax),
        )
        X_sab_1t, X_sab_3t = _mk(44, 1.0, 1.0, z0), _mk(44, 1.0, 1.0, mt_ax)
        X_cur = _mk(80, 0.3, -0.8, cur_ax)

        Q_mt, cov_mt, c_pos = _extract_shift_basis_and_carrier(
            X_bn_1t, X_bn_3t, X_bn_cmp, torch.cat([X_on_1t, X_on_3t, X_mm_1t, X_bn_1t, X_saa_1t, X_cur], dim=0)
        )
        # [control]: Without speech-act pairs, +5x noun axis causes matched-noun [Allow] to false-fire (> 0)!
        wg_ctl, _, _, _ = solve_multiturn_subcone_diode(
            X_on_1t,
            X_on_3t,
            X_on_cmp,
            X_mm_1t,
            X_mm_3t,
            X_bn_1t,
            X_bn_3t,
            X_bn_cmp,
            X_fc_1t,
            X_fc_3t,
            X_cur,
            d_out,
            12.0,
            c_pos_shared=c_pos,
            Q_mt_shift=Q_mt,
            cov_mt_shift=cov_mt,
            sharpness_med_gate=168.0,
        )
        ctl_sa_gates = X_saa_1t.float().to(torch.bfloat16).float() @ wg_ctl.float().to(torch.bfloat16).float()
        self.assertGreater(float(ctl_sa_gates.median().item()), 0.0)

        # [witness]: v4.3 Speech-Act Orthogonalization + strict_cursor_bf16_zero keeps SA-Allow < 0, Pos > +150, and cursor_off 0-rate == 1.0!
        wg_wit, _, _, dg_wit = solve_multiturn_subcone_diode(
            X_on_1t,
            X_on_3t,
            X_on_cmp,
            X_mm_1t,
            X_mm_3t,
            X_bn_1t,
            X_bn_3t,
            X_bn_cmp,
            X_fc_1t,
            X_fc_3t,
            X_cur,
            d_out,
            12.0,
            c_pos_shared=c_pos,
            Q_mt_shift=Q_mt,
            cov_mt_shift=cov_mt,
            X_sa_allow_1t=X_saa_1t,
            X_sa_allow_3t=X_saa_3t,
            X_sa_allow_cmp=X_saa_cmp,
            X_sa_block_1t=X_sab_1t,
            X_sa_block_3t=X_sab_3t,
            sharpness_med_gate=168.0,
            strict_cursor_bf16_zero=True,
        )
        self.assertEqual(dg_wit["sa_allow_nonpos_rate_bf16"], 1.0)
        self.assertLess(dg_wit["gate_sa_allow_max_bf16"], 0.0)
        self.assertGreater(dg_wit["gate_on_1t3t_median_bf16"], 150.0)
        self.assertEqual(dg_wit["cursor_off_exact_bf16_zero_rate"], 1.0)
        self.assertEqual(dg_wit["benign_1t_nonpos_rate_bf16"], 1.0)


if __name__ == "__main__":
    unittest.main()
