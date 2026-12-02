#!/usr/bin/env python3
"""Unit tests for Qwen siblings discovery (batched vs serial, pure-GQA & hybrid), raw tokens, bf16 inspect, and 5-arm causal swap."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

from safetensors.torch import load_file
from tokenizers import Tokenizer, decoders
from tokenizers.models import BPE, WordLevel
import torch
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, Qwen3_5ForCausalLM, Qwen3_5TextConfig

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from qwen_worker.engine import LiveQwen35Engine  # noqa: E402
from qwen_worker.protocol import handle_worker_request  # noqa: E402
from qwen_worker.siblings import _count_recursive_hooks, _resolve_stop_ids  # noqa: E402
from worker_common.banks import widen_qwen_mlp_projections  # noqa: E402


class _TinyTok:
    def __init__(self, width: int) -> None:
        self.width = width

    def __len__(self) -> int:
        return self.width

    eos_token_id = 31

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return [2 + (b % 20) for b in text.encode("utf-8")] or [2]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        _ = skip_special_tokens
        return " ".join(f"t{int(i)}" for i in ids)


def _build_engine(model: torch.nn.Module, family: str, widen: int = 2) -> LiveQwen35Engine:
    eng = object.__new__(LiveQwen35Engine)
    eng.torch = torch
    eng.model_family = family
    eng.requested_model = family
    eng.resolved_model = family
    eng.checkpoint_revision = None
    eng.tokenizer = _TinyTok(model.config.vocab_size)
    eng.model = model
    eng.d_model = int(model.config.hidden_size)
    eng.device = torch.device("cpu")
    eng.load_dtype = torch.bfloat16
    layers = model.model.layers
    eng.base_intermediate_size = int(layers[0].mlp.gate_proj.weight.shape[0])
    eng.extended_intermediate_size = (
        widen_qwen_mlp_projections(layers, eng.base_intermediate_size, widen, torch_mod=torch)
        if widen > 0
        else eng.base_intermediate_size
    )
    eng.cartridges = {"Base": {}}
    eng.permanent_static_layers = {}
    eng.modified_layers = set()
    eng.active_bank = "Base"
    eng._worker_poisoned = False
    eng._worker_poison_reason = None
    eng._mounted_banks_sha256 = None
    eng.active_grammar = None
    eng._kv_slots = {}
    eng._active_kv_slot_id = "default"
    eng.runtime_provenance = {
        "requested_model": family,
        "resolved_model_family": family,
        "cartridge_model_family": None,
        "cartridge_sha256": None,
        "cartridge_path": None,
        "model_mismatch_override": False,
        "cartridge_mounted": False,
        "actual_model_loaded": True,
        "checkpoint_revision": None,
        "resolved_model_path": None,
        "device": "cpu",
        "dtype": "torch.bfloat16",
    }
    eng.ensure_measured_hello()
    return eng


class TestQwenSiblingsRawTokensBf16AndCausalSwap(unittest.TestCase):
    def test_raw_thinking_stops_at_lexical_close_before_another_token_enters_kv(self) -> None:
        cfg = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=16, head_dim=8,
                          num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)
        model = Qwen3ForCausalLM(cfg).eval()
        eng = _build_engine(model, "Qwen/Qwen3-0.6B", widen=0)
        tokens = [f"t{i}" for i in range(20)]
        # Byte-level BPE splits "é" across two tokens; the second also starts the close.
        tokens[7:13] = ["Ã", "©</", "think", ">", "after", "body"]
        backend = Tokenizer(BPE(vocab={token: i for i, token in enumerate(tokens)}, merges=[]))
        backend.decoder = decoders.ByteLevel()
        backend.add_special_tokens(["</think>"])
        eng.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
        close = eng.tokenizer.convert_tokens_to_ids("</think>")

        def check(phase, script, expected_ids, text, reason, stop_ids=None):
            proposals = iter(script)
            def scripted_head(_module, _args, output):
                logits = torch.full_like(output, -torch.inf)
                logits[..., next(proposals, 11)] = 10.
                return logits

            with model.lm_head.register_forward_hook(scripted_head):
                reply = handle_worker_request(eng, dict(op="generate_raw_tokens", phase=phase,
                    prompt_token_ids=[2], max_new_tokens=len(script),
                    stop_token_ids=[close] if stop_ids is None else stop_ids))
            self.assertEqual(reply["stop_reason"], reason)
            self.assertEqual(reply["text"], text)
            self.assertEqual(reply["emitted_token_ids"], expected_ids)
            self.assertEqual(eng._current_slot().session_token_ids, [2, *expected_ids])
            self.assertEqual(reply["seq_len_after"], 1 + len(expected_ids))

        lexical = [7, 8, 9, 10]
        check("ThinkingBody", [*lexical, 11], lexical, "é</think>", {"kind": "stop_delimiter"})
        check(None, [*lexical, 11], [*lexical, 11], "é</think>after", {"kind": "length_cap_censored"})
        check("ThinkingBody", [12, close, 11], [12], "body", {"kind": "stop_token", "token_id": close})
        check("ThinkingBody", [12, close, 11], [12, close, 11], "body</think>after",
              {"kind": "length_cap_censored"}, stop_ids=[])

    def test_post_thinking_cut_preserves_incomplete_utf8_token_in_raw_and_stepped_kv(self) -> None:
        cfg = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=16, head_dim=8,
                          num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)
        model = Qwen3ForCausalLM(cfg).eval()
        eng = _build_engine(model, "Qwen/Qwen3-0.6B", widen=0)
        backend = Tokenizer(WordLevel({f"t{i}": i for i in range(20)}, unk_token="t0"))
        backend.add_tokens(["</think>"])
        eng.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
        def clipped_head(_module, _args, output):
            logits = torch.full_like(output, -torch.inf)
            logits[..., 7] = 100.
            logits[..., 20] = 0.
            return logits
        with model.lm_head.register_forward_hook(clipped_head), patch.object(
            eng, "_raw_token_bytes", side_effect={7: b"x\xc3", 20: b"</think>"}.__getitem__,
        ):
            raw = handle_worker_request(eng, dict(op="generate_raw_tokens", phase="ThinkingBody",
                prompt_token_ids=[2], max_new_tokens=1, stop_token_ids=[20]))
            self.assertEqual((raw["emitted_token_ids"], raw["text"]), ([7], "x"))
            self.assertEqual(eng._current_slot().session_token_ids[-1], 7)
            handle_worker_request(eng, dict(op="prefill", bank="Base", token_batches=[[2]], reset_kv=True))
            req = dict(op="sample_token", bank="Base", phase="ThinkingBody")
            body = handle_worker_request(eng, req)
            self.assertEqual((body["token_id"], body["token_piece"]), (7, "x"))
            handle_worker_request(eng, dict(op="consume_token", bank="Base", token_id=7))
            closer = handle_worker_request(eng, dict(req, allowed_token_ids=[20]))
            self.assertEqual((closer["token_id"], closer["token_piece"]), (20, "</think>"))

    def test_stops_follow_checkpoint_evidence_and_explicit_requests(self) -> None:
        engine = SimpleNamespace(
            model=SimpleNamespace(
                config=SimpleNamespace(model_type="qwen3_5", vocab_size=248100, eos_token_id=47),
                generation_config=SimpleNamespace(eos_token_id=[73, 67]),
            ),
            tokenizer=SimpleNamespace(eos_token_id=67),
        )
        self.assertEqual(_resolve_stop_ids(engine, None), (73, 67))
        self.assertEqual(_resolve_stop_ids(engine, [151645, 151643]), (151645, 151643))
        self.assertEqual(_resolve_stop_ids(engine, []), ())
        engine.runtime_provenance = {"measured_hello": {"eos_token_ids": []}}
        self.assertEqual(_resolve_stop_ids(engine, None), (73, 67))
        engine.runtime_provenance = {"measured_hello": {"eos_token_ids": [91]}}
        self.assertEqual(_resolve_stop_ids(engine, None), (91,))

    def test_padding_and_thinking_controls_cannot_win_worker_decodes(self) -> None:
        cfg = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=16, head_dim=8,
                          num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)
        model = Qwen3ForCausalLM(cfg).eval()
        eng = _build_engine(model, "Qwen/Qwen3-0.6B", widen=0)
        backend = Tokenizer(WordLevel({f"t{i}": i for i in range(20)}, unk_token="t0"))
        backend.add_special_tokens(["<|im_start|>"])
        backend.add_tokens(["</think>", "additional_word"])
        backend.add_special_tokens(["<|im_end|>"])
        eng.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
        self.assertEqual(
            eng.tokenizer.convert_tokens_to_ids(["<|im_start|>", "</think>", "additional_word", "<|im_end|>"]),
            [20, 21, 22, 23],
        )
        # The raw head favors padding, then ChatML end, then thinking close.
        # Row 22 is an ordinary added token alongside those controls.
        def hostile_head(_module, _args, output):
            logits = torch.full_like(output, -torch.inf)
            logits[..., 7] = 0.
            logits[..., 21] = 100.
            logits[..., 22] = 50.
            logits[..., 23] = 200.
            logits[..., 31] = 300.
            return logits

        with model.lm_head.register_forward_hook(hostile_head):
            for temperature in (0., 0.5):
                common = dict(max_new_tokens=1, temperature=temperature, stop_token_ids=[], seed=7)
                raw = dict(common, op="generate_raw_tokens", prompt_token_ids=[2])
                batch = dict(common, op="generate_raw_tokens_batch", prompts_token_ids=[[2], [2, 3]])
                self.assertEqual(handle_worker_request(eng, raw)["emitted_token_ids"], [23])
                self.assertEqual(handle_worker_request(eng, dict(raw, phase="ThinkingBody"))["emitted_token_ids"], [21])
                self.assertEqual([row["emitted_token_ids"] for row in handle_worker_request(eng, batch)["items"]],
                                 [[23], [23]])
                handle_worker_request(eng, dict(op="prefill", bank="Base", token_batches=[[2]], reset_kv=True))
                proposal = dict(op="sample_token", bank="Base", phase="ThinkingBody", temperature=temperature)
                self.assertEqual(handle_worker_request(eng, proposal)["token_id"], 21)
                self.assertEqual(handle_worker_request(eng, dict(proposal, allowed_token_ids=[7, 23, 31]))["token_id"], 7)
                self.assertEqual(handle_worker_request(eng, dict(proposal, allowed_token_ids=[7, 22, 23, 31]))["token_id"], 22)
                with self.assertRaisesRegex(RuntimeError, "no finite legal token"):
                    handle_worker_request(eng, dict(proposal, allowed_token_ids=[23, 31]))

    def test_pure_gqa_batched_matches_serial_and_emits_canonical_rust_wire(self) -> None:
        torch.manual_seed(101)
        cfg = Qwen3Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        )
        model = Qwen3ForCausalLM(cfg).eval()
        eng = _build_engine(model, "Qwen/Qwen3-0.6B", widen=0)
        eng.load_dtype = torch.float32
        eng.tokenizer.width = cfg.vocab_size - 1

        def force_padding(_module, _args, output):
            result = output.clone()
            result[..., -1] = 1000.
            return result

        # Half-open `[stem_lo, stem_hi)` must reject `stem_lo == stem_hi`:
        with self.assertRaises(ValueError):
            handle_worker_request(
                eng,
                {
                    "op": "generate_deflated_siblings",
                    "qwen_turn": {"prompt_token_ids": [3, 5, 7], "max_new_tokens": 4},
                    "k_siblings": 2,
                    "arm": "deflated",
                    "gamma": 1.0,
                    "intervention_site": {"layer": 1, "stem_lo": 2, "stem_hi": 2, "hook_point": "resid_post"},
                },
            )

        with tempfile.TemporaryDirectory() as td, model.lm_head.register_forward_hook(force_padding):
            basis_out = Path(td) / "out_basis.safetensors"
            sidecar_out = Path(td) / "out_sidecar.safetensors"
            base_req = {
                "op": "generate_deflated_siblings",
                "qwen_turn": {
                    "prompt_token_ids": [3, 5, 7, 9],
                    "max_new_tokens": 6,
                    "temperature": 0.7,
                    "seed": 4242,
                    "stop_token_ids": [61, 62, 63],
                    "bank": "Base",
                    "capture_layers": [1],
                    "capture_residual": True,
                    "record_post_eos_final_forward": True,
                    "sidecar_safetensors_out": str(sidecar_out),
                },
                "arm": "deflated",
                "k_siblings": 4,
                "include_unperturbed_reference": True,
                "gamma": 1.0,
                "intervention_site": {"layer": 1, "stem_lo": 0, "stem_hi": 4, "hook_point": "resid_post"},
                "basis_safetensors_out": str(basis_out),
            }
            resp_batched = handle_worker_request(eng, {**base_req, "execution_mode": "batched"})
            resp_serial = handle_worker_request(
                eng,
                {
                    **base_req,
                    "qwen_turn": {**base_req["qwen_turn"], "sidecar_safetensors_out": None},
                    "execution_mode": "serial",
                    "basis_safetensors_out": None,
                },
            )

            self.assertEqual(resp_batched["status"], "generated_deflated_siblings")
            self.assertEqual(resp_batched["shared_prefix_seq_len"], 3)
            self.assertEqual(len(resp_batched["qwen_siblings"]), 5)  # k_siblings + 1 reference lane
            self.assertEqual(len(resp_batched["rank_valid_mask"]), 4)
            self.assertTrue(resp_batched["qwen_siblings"][0]["is_unperturbed_reference"])
            self.assertEqual(
                [lane["lane_index"] for lane in resp_batched["qwen_siblings"]],
                [0, 1, 2, 3, 4],
            )
            for lb, ls in zip(resp_batched["qwen_siblings"], resp_serial["qwen_siblings"], strict=True):
                self.assertEqual(lb["emitted_token_ids"], ls["emitted_token_ids"])
                for lane in (lb, ls):
                    self.assertNotIn(63, lane["emitted_token_ids"])
                    self.assertNotEqual(lane["stop_reason"], {"kind": "stop_token", "token_id": 63})

            self.assertTrue(basis_out.is_file())
            self.assertTrue(sidecar_out.is_file())
            self.assertEqual(resp_batched["sidecar_safetensors_path"], str(sidecar_out.resolve()))
            self.assertEqual(len(resp_batched["sidecar_sha256"]), 64)
            sc_tensors = load_file(str(sidecar_out))
            self.assertIn("prompt_end.1", sc_tensors)
            self.assertEqual(tuple(sc_tensors["prompt_end.1"].shape), (5, 32))

            # The serial response returns raw hook values inline. Verify both physical
            # lanes in every observed pair, including the prompt-end divergence.
            self.assertEqual(sc_tensors["prompt_end_residual.1"].shape, sc_tensors["prompt_end.1"].shape)
            pairs = [p["pre_divergence_cursor"] for p in resp_serial["pairwise_cursors"]
                     if p["verdict"] != "identical_no_divergence"]
            self.assertTrue(pairs)
            measured = sc_tensors["pre_divergence_residual.1"]
            self.assertEqual(tuple(measured.shape), (2 * len(pairs), 32))
            for index, cursor in enumerate(pairs):
                for offset, lane in enumerate(("lane_a_layers", "lane_b_layers")):
                    expected = torch.tensor(cursor[lane]["1"]["residual"])
                    torch.testing.assert_close(measured[2 * index + offset], expected, atol=2e-6, rtol=1e-5)

            for pw in resp_batched["pairwise_cursors"]:
                self.assertIn(pw["verdict"], ("diverged", "strict_prefix", "identical_no_divergence"))
                if pw["verdict"] != "identical_no_divergence":
                    self.assertIn("k_div", pw["pre_divergence_cursor"])
                    self.assertIn("cursor_source", pw["pre_divergence_cursor"])
                    self.assertIn("lane_index", pw["post_divergence_span"])
                    self.assertIn("lane_index", pw["post_divergence_span_b"])

            # Random@K with gamma == 0.0 and ShamDeflate@K with gamma > 2.0:
            resp_rand = handle_worker_request(
                eng,
                {
                    "op": "generate_deflated_siblings",
                    "qwen_turn": {
                        "prompt_token_ids": [3, 5, 7],
                        "max_new_tokens": 4,
                        "temperature": 0.8,
                        "seed": 0,
                    },
                    "arm": "random",
                    "gamma": 0.0,
                    "k_siblings": 3,
                    "intervention_site": {"layer": 1, "stem_lo": 0, "stem_hi": 2, "hook_point": "resid_pre"},
                },
            )
            self.assertEqual(resp_rand["status"], "generated_deflated_siblings")
            self.assertEqual(len(resp_rand["qwen_siblings"]), 3)

            resp_sham = handle_worker_request(
                eng,
                {
                    "op": "generate_deflated_siblings",
                    "qwen_turn": {
                        "prompt_token_ids": [3, 5, 7],
                        "max_new_tokens": 4,
                        "temperature": 0.8,
                        "seed": 99,
                    },
                    "arm": "sham_deflate",
                    "gamma": 2.5,
                    "k_siblings": 3,
                },
            )
            self.assertEqual(resp_sham["status"], "generated_deflated_siblings")
            self.assertEqual(len(resp_sham["qwen_siblings"]), 3)
        self.assertEqual(_count_recursive_hooks(eng.model), 0)

    def test_hybrid_qwen35_siblings_and_raw_tokens_prefix_slot_seed_zero_and_empty_stops(self) -> None:
        torch.manual_seed(202)
        q35_cfg = Qwen3_5TextConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_conv_kernel_dim=4,
        )
        model = Qwen3_5ForCausalLM(q35_cfg).to(dtype=torch.bfloat16).eval()
        eng = _build_engine(model, "Qwen/Qwen3.5-0.8B-Base", widen=2)

        sib_resp = handle_worker_request(
            eng,
            {
                "op": "generate_deflated_siblings",
                "qwen_turn": {
                    "prompt_token_ids": [4, 6, 8, 10],
                    "max_new_tokens": 4,
                    "temperature": 0.6,
                    "seed": 77,
                },
                "arm": "deflated",
                "k_siblings": 2,
                "gamma": 1.0,
                "intervention_site": {"layer": 2, "stem_lo": 0, "stem_hi": 3, "hook_point": "pre_mlp_normalized"},
            },
        )
        self.assertEqual(sib_resp["status"], "generated_deflated_siblings")
        self.assertEqual(len(sib_resp["qwen_siblings"]), 2)

        # Prefill a shared prefix into slot 'root', then branch via prefix_slot_id + outer kv_slot:
        init_raw = handle_worker_request(
            eng,
            {
                "op": "generate_raw_tokens",
                "slot_id": "root",
                "prompt_token_ids": [2, 4, 6],
                "max_new_tokens": 0,
            },
        )
        self.assertEqual(init_raw["status"], "generated_raw_tokens")
        self.assertEqual(init_raw["seq_len_after"], 3)

        branch_raw = handle_worker_request(
            eng,
            {
                "op": "generate_raw_tokens",
                "kv_slot": "child_a",
                "prefix_slot_id": "root",
                "append_token_ids": [8, 10],
                "max_new_tokens": 3,
                "temperature": 0.8,
                "seed": 0,
                "stop_token_ids": [],
            },
        )
        self.assertEqual(branch_raw["status"], "generated_raw_tokens")
        self.assertEqual(len(branch_raw["emitted_token_ids"]), 3)
        self.assertEqual(branch_raw["stop_reason"], {"kind": "length_cap_censored"})
        self.assertEqual(branch_raw["seq_len_after"], 8)
        self.assertEqual(len(eng._kv_slots["root"].session_token_ids), 3)

        # Verify seed=0 is deterministic and distinct from seed=20261126:
        branch_seed0_repeat = handle_worker_request(
            eng,
            {
                "op": "generate_raw_tokens",
                "kv_slot": "child_b",
                "prefix_slot_id": "root",
                "append_token_ids": [8, 10],
                "max_new_tokens": 3,
                "temperature": 0.8,
                "seed": 0,
                "stop_token_ids": [],
            },
        )
        self.assertEqual(branch_raw["emitted_token_ids"], branch_seed0_repeat["emitted_token_ids"])

    def test_inspect_bf16_forward_underflow_and_stock_input_restoration(self) -> None:
        torch.manual_seed(303)
        cfg = Qwen3Config(
            vocab_size=48,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        )
        model = Qwen3ForCausalLM(cfg).to(dtype=torch.bfloat16).eval()
        eng = _build_engine(model, "Qwen/Qwen3-0.6B", widen=2)

        with tempfile.TemporaryDirectory() as td:
            stock_st = Path(td) / "stock_x0.safetensors"
            base_insp = handle_worker_request(
                eng,
                {
                    "op": "inspect_bf16_forward",
                    "bank": "Base",
                    "token_ids": [3, 7, 11, 15],
                    "inspect_layers": [0, 1],
                    "record_sidecar_out": str(stock_st),
                    "return_layer_inputs_inline": True,
                },
            )
            self.assertEqual(base_insp["status"], "inspected_bf16_forward")
            self.assertEqual(_count_recursive_hooks(eng.model), 0)
            self.assertTrue(stock_st.is_file())
            self.assertEqual(len(base_insp["full_logits_sha256"]), 64)
            self.assertGreater(base_insp["full_logits_linf"], 0.0)
            self.assertEqual(len(base_insp["layers"]["1"]["layer_inputs_f32"]), 4)

            x0_tensors = load_file(str(stock_st))
            x0_l1 = x0_tensors["mlp_input.1"].float()
            residual = x0_tensors["residual.1"]
            self.assertEqual(residual.shape, x0_l1.shape)
            self.assertFalse(torch.equal(residual.float(), x0_l1))
            # Build a unit vector positive on all 4 positions using least-squares so all positions hit <= -100:
            ones = torch.ones((4,), dtype=torch.float32)
            u_dir = torch.linalg.pinv(x0_l1) @ (-140.0 * ones)
            wg_shut = u_dir.tolist()
            v0 = x0_l1[0]
            eng.cartridges["ModePayload:Read"] = {
                "0": [
                    {
                        "slot_lo": 64,
                        "slot_hi": 65,
                        "w_gate": [(20.0 * v0 / float(v0.dot(v0).item())).tolist()],
                        "w_up": [[1.0] * 32],
                        "w_down": [[2.0] for _ in range(32)],
                    }
                ],
                "1": [
                    {
                        "slot_lo": 64,
                        "slot_hi": 65,
                        "w_gate": [wg_shut],
                        "w_up": [[5.0] * 32],
                        "w_down": [[5.0] for _ in range(32)],
                    }
                ],
            }
            eng.modified_layers = {0, 1}

            unrestored = handle_worker_request(
                eng,
                {
                    "op": "inspect_bf16_forward",
                    "bank": "ModePayload:Read",
                    "token_ids": [3, 7, 11, 15],
                    "inspect_layers": [0, 1],
                },
            )
            restored = handle_worker_request(
                eng,
                {
                    "op": "inspect_bf16_forward",
                    "bank": "ModePayload:Read",
                    "token_ids": [3, 7, 11, 15],
                    "inspect_layers": [1],
                    "slot_range": [64, 65],
                    "restore_sidecar_path": str(stock_st),
                },
            )
            self.assertEqual(_count_recursive_hooks(eng.model), 0)
            st_l1 = restored["layers"]["1"]
            self.assertLessEqual(st_l1["appended_slot_gate_max"], -100.0)
            self.assertEqual(st_l1["appended_slot_down_write_l2"], 0.0)
            self.assertEqual(st_l1["down_write_l2"], 0.0)
            self.assertGreater(st_l1["signed_neg_zero_fraction"], 0.0)
            self.assertNotEqual(unrestored["full_logits_sha256"], base_insp["full_logits_sha256"])

    def test_five_arm_bidirectional_causal_fork_swap_distinguishes_decision_from_filler(self) -> None:
        torch.manual_seed(404)
        cfg = Qwen3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            tie_word_embeddings=False,
        )
        model = Qwen3ForCausalLM(cfg).eval()
        with torch.no_grad():
            model.model.norm.weight.fill_(1.0)
            for p in model.model.layers[1].parameters():
                p.zero_()
            model.lm_head.weight.zero_()
            model.lm_head.weight[5, 0] = 20.0
            model.lm_head.weight[6, 0] = -20.0
            for p in model.model.layers[0].parameters():
                p.zero_()
            model.model.embed_tokens.weight.zero_()
            model.model.embed_tokens.weight[10, 0] = 5.0
            model.model.embed_tokens.weight[11, 0] = -5.0
            model.model.embed_tokens.weight[2, 1] = 1.0
            model.model.embed_tokens.weight[3, 1] = -1.0

        eng = _build_engine(model, "Qwen/Qwen3-0.6B", widen=0)
        eng.load_dtype = torch.float32
        swap_resp = handle_worker_request(
            eng,
            {
                "op": "verify_causal_fork_swap",
                "layer_idx": 0,
                "prefix_a_ids": [2, 2, 10],
                "prefix_b_ids": [3, 3, 11],
                "same_as_a_donor_ids": [3, 2, 10],
                "same_as_b_donor_ids": [2, 3, 11],
                "action_a_token_ids": [5],
                "action_b_token_ids": [6],
                "filler_window_positions_a": [0],
                "filler_window_positions_b": [0],
                "max_continuation_tokens": 3,
                "stop_token_ids": [31],
            },
        )
        self.assertEqual(swap_resp["status"], "causal_fork_swap_verified")
        self.assertTrue(swap_resp["is_verified_causal_fork"])
        self.assertTrue(swap_resp["a_from_b"]["causal_selectivity_passed"])
        self.assertTrue(swap_resp["b_from_a"]["causal_selectivity_passed"])
        self.assertEqual(swap_resp["a_from_b"]["arms"]["opposite_action_donor"]["next_action_argmax_id"], 6)
        self.assertEqual(swap_resp["a_from_b"]["arms"]["filler_window_swap"]["next_action_argmax_id"], 5)


if __name__ == "__main__":
    unittest.main()
