#!/usr/bin/env python3
"""Unit tests for Qwen siblings discovery (batched vs serial, pure-GQA & hybrid), raw tokens, bf16 inspect, and 5-arm causal swap."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

from safetensors.torch import load_file
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3_5ForCausalLM, Qwen3_5TextConfig

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from qwen_worker.engine import LiveQwen35Engine  # noqa: E402
from qwen_worker.protocol import handle_worker_request  # noqa: E402
from worker_common.banks import widen_qwen_mlp_projections  # noqa: E402


class _TinyTok:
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
    eng.tokenizer = _TinyTok()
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
    eng.active_grammar = None
    eng._kv_slots = {}
    eng._active_kv_slot_id = "default"
    eng.runtime_provenance = {
        "actual_model_loaded": True,
        "requested_model_id": family,
        "resolved_model_id": family,
        "resolved_local_path": None,
        "checkpoint_revision": None,
        "tokenizer_source": family,
    }
    eng.ensure_measured_hello()
    return eng


class TestQwenSiblingsRawTokensBf16AndCausalSwap(unittest.TestCase):
    def test_pure_gqa_batched_matches_serial_and_exports_basis_and_sidecar(self) -> None:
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
        # Run in float32 here so batched vs serial GEMM parity is exact down to deterministic token sampling:
        model = Qwen3ForCausalLM(cfg).eval()
        eng = _build_engine(model, "Qwen/Qwen3-0.6B", widen=0)
        eng.load_dtype = torch.float32

        with tempfile.TemporaryDirectory() as td:
            basis_out = Path(td) / "out_basis.safetensors"
            sidecar_out = Path(td) / "out_sidecar.safetensors"
            base_req = {
                "op": "generate_deflated_siblings",
                "qwen_turn": {
                    "prompt_token_ids": [3, 5, 7, 9],
                    "stop_token_ids": [61, 62, 63],
                    "capture_post_eos": True,
                },
                "arm": "deflated",
                "k_siblings": 4,
                "max_tokens": 6,
                "temperature": 0.7,
                "seed": 4242,
                "gamma": 1.0,
                "intervention_site": {"layer": 1, "stem_lo": 0, "stem_hi": 4, "feature_tap": "resid_post"},
                "basis_safetensors_out": str(basis_out),
                "sidecar_captures_out": str(sidecar_out),
            }
            resp_batched = handle_worker_request(eng, {**base_req, "execution_mode": "batched"})
            resp_serial = handle_worker_request(
                eng,
                {
                    **base_req,
                    "execution_mode": "serial",
                    "basis_safetensors_out": None,
                    "sidecar_captures_out": None,
                },
            )

            self.assertEqual(resp_batched["status"], "deflated_siblings_generated")
            self.assertEqual(resp_batched["shared_prefix_seq_len"], 3)
            self.assertEqual(len(resp_batched["qwen_siblings"]), 4)
            for lb, ls in zip(resp_batched["qwen_siblings"], resp_serial["qwen_siblings"], strict=True):
                self.assertEqual(lb["emitted_token_ids"], ls["emitted_token_ids"])

            self.assertTrue(basis_out.is_file())
            self.assertTrue(sidecar_out.is_file())
            sc_tensors = load_file(str(sidecar_out))
            self.assertIn("prompt_end.1", sc_tensors)
            self.assertEqual(tuple(sc_tensors["prompt_end.1"].shape), (4, 32))

            # Random@K with gamma == 0.0 and ShamDeflate@K:
            resp_rand = handle_worker_request(
                eng,
                {
                    "op": "generate_deflated_siblings",
                    "qwen_turn": {"prompt_token_ids": [3, 5, 7]},
                    "arm": "random",
                    "gamma": 0.0,
                    "k_siblings": 3,
                    "max_tokens": 4,
                    "temperature": 0.8,
                    "seed": 99,
                },
            )
            self.assertEqual(resp_rand["arm"], "random")
            self.assertEqual([s["steps_intervened"] for s in resp_rand["qwen_siblings"]], [0, 0, 0])

            resp_sham = handle_worker_request(
                eng,
                {
                    "op": "generate_deflated_siblings",
                    "qwen_turn": {"prompt_token_ids": [3, 5, 7]},
                    "arm": "sham_deflate",
                    "gamma": 1.0,
                    "k_siblings": 3,
                    "max_tokens": 4,
                    "temperature": 0.8,
                    "seed": 99,
                },
            )
            self.assertEqual(resp_sham["arm"], "sham_deflate")
            self.assertEqual(len(resp_sham["qwen_siblings"]), 3)

    def test_hybrid_qwen35_siblings_and_raw_tokens_prefix_slot_cloning(self) -> None:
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
                "qwen_turn": {"prompt_token_ids": [4, 6, 8, 10]},
                "arm": "deflated",
                "k_siblings": 2,
                "max_tokens": 4,
                "temperature": 0.6,
                "seed": 77,
                "intervention_site": {"layer": 2, "stem_lo": 0, "stem_hi": 3, "feature_tap": "pre_mlp"},
            },
        )
        self.assertEqual(len(sib_resp["qwen_siblings"]), 2)

        # Prefill a shared prefix into slot 'root' via generate_raw_tokens (max_new_tokens=0), then branch via prefix_slot_id:
        init_raw = handle_worker_request(
            eng,
            {
                "op": "generate_raw_tokens",
                "slot_id": "root",
                "prompt_token_ids": [2, 4, 6],
                "max_new_tokens": 0,
            },
        )
        self.assertEqual(init_raw["prompt_seq_len"], 3)

        branch_raw = handle_worker_request(
            eng,
            {
                "op": "generate_raw_tokens",
                "prefix_slot_id": "root",
                "slot_id": "child_a",
                "append_token_ids": [8, 10],
                "max_new_tokens": 3,
                "temperature": 0.0,
            },
        )
        self.assertEqual(branch_raw["prompt_seq_len"], 5)
        self.assertEqual(len(branch_raw["emitted_token_ids"]), 3)
        # Root slot must remain untouched at length 3:
        self.assertEqual(len(eng._kv_slots["root"].session_token_ids), 3)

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
            # 1. Export stock Base MLP inputs x_0 across layers [0, 1]:
            base_insp = handle_worker_request(
                eng,
                {
                    "op": "inspect_bf16_forward",
                    "bank": "Base",
                    "token_ids": [3, 7, 11, 15],
                    "inspect_layers": [0, 1],
                    "export_layer_inputs_safetensors": str(stock_st),
                },
            )
            self.assertEqual(base_insp["recursive_hook_count_after"], 0)
            self.assertTrue(stock_st.is_file())

            # 2. Mount a bank where layer 0 perturbs the stream AND layer 1 has a -100 reverse-biased bf16 diode:
            # Because input x has positive/arbitrary entries, set w_gate on layer 1 to point opposite to observed x_0[0]
            x0_tensors = load_file(str(stock_st))
            x0_l1 = x0_tensors["mlp_input.1"].float()  # [4, 32]
            # Construct direction u that has positive dot product on all 4 positions using mean normalized:
            # Even simpler: verify exact -100 bf16 SiLU == -0.0 on pos 0 by setting w_gate = -100 * x0_l1[0] / ||x0_l1[0]||^2
            v0 = x0_l1[0]
            wg_shut = (-120.0 * v0 / float(v0.dot(v0).item())).tolist()
            eng.cartridges["ShutBank"] = {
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

            # Without restoring layer 1's input x_0, layer 0's perturbation shifts x_1 != x_0 (`input_drift_l2_max == 0` vs x_1 itself):
            unrestored = handle_worker_request(
                eng,
                {
                    "op": "inspect_bf16_forward",
                    "bank": "ShutBank",
                    "token_ids": [3, 7, 11, 15],
                    "inspect_layers": [0, 1],
                },
            )
            # Restoring stock x_0 at layer 1 isolates Delta W_1 x_0 and measures nonzero upstream drift ||x_1 - x_0||_2:
            restored = handle_worker_request(
                eng,
                {
                    "op": "inspect_bf16_forward",
                    "bank": "ShutBank",
                    "token_ids": [3, 7, 11, 15],
                    "inspect_layers": [1],
                    "slot_range": [64, 65],
                    "restore_layer_inputs_safetensors": str(stock_st),
                },
            )
            self.assertEqual(restored["recursive_hook_count_after"], 0)
            st_l1 = restored["layer_stats"]["1"]
            self.assertTrue(st_l1["restored_stock_input"])
            self.assertGreater(st_l1["input_drift_l2_max"], 0.0)
            self.assertLessEqual(st_l1["pos0_gate_max"], -100.0)
            self.assertEqual(st_l1["pos0_down_write_l2"], 0.0)
            self.assertGreater(st_l1["neg_zero_fraction"], 0.0)
            _ = unrestored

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
        # Plant a clean linear readout at layer 1 -> final norm -> lm_head so token 5 vs token 6 is governed by coord 0 at final pos:
        with torch.no_grad():
            model.model.norm.weight.fill_(1.0)
            for p in model.model.layers[1].parameters():
                p.zero_()
            model.lm_head.weight.zero_()
            model.lm_head.weight[5, 0] = 20.0
            model.lm_head.weight[6, 0] = -20.0
            # Make token 10 embed +5 on coord 0 and token 11 embed -5 on coord 0, while layer 0 is zeroed (pure residual stream):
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
        # Opposite donor flips recipient A (token 5) -> donor B's action (token 6), while filler swap keeps token 5:
        self.assertEqual(swap_resp["a_from_b"]["arms"]["opposite_action_donor"]["next_action_argmax_id"], 6)
        self.assertEqual(swap_resp["a_from_b"]["arms"]["filler_window_swap"]["next_action_argmax_id"], 5)


if __name__ == "__main__":
    unittest.main()
