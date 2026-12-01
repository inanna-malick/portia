#!/usr/bin/env python3
"""Integration tests for Brick 2D1: KV-committed `Row A2` `register_mux` split continuity
(`k in 1..9`, `clone_kv_slot`, `reload_cartridge` invalidation, `consume_stop_token=False`),
device-side greedy `argmax`, `inspect_bf16_forward` `compute_dtype`, missing hook-tap
`ValueError`, and active-bank donor `verify_causal_fork_swap` guards."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
from typing import Any
import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from qwen_worker.engine import LiveQwen35Engine  # noqa: E402
from qwen_worker.protocol import handle_worker_request  # noqa: E402
from worker_common.sampling import QwenSamplingVocabulary
from qwen_worker.siblings import _count_recursive_hooks, _sample_with_generator  # noqa: E402
from worker_common.banks import widen_qwen_mlp_projections  # noqa: E402

CHATML_SEQ_9: list[int] = [151644, 872, 198, 123, 151645, 198, 151644, 77091, 198]
VOCAB_QWEN3: int = 151936
TOK_BASE, TOK_STALE_KV_TRAP, TOK_MUX_A, TOK_MUX_B = 100, 200, 30543, 40404


class _TinyTok:
    def __init__(self, width: int) -> None:
        self.width = width

    def __len__(self) -> int:
        return self.width

    eos_token_id = 151645

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return [2 + (b % 20) for b in text.encode("utf-8")] or [2]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        _ = skip_special_tokens
        return " ".join(f"t{int(i)}" for i in ids)


def _build_engine(
    model: torch.nn.Module,
    family: str = "Qwen/Qwen3-0.6B-Base",
    widen: int = 0,
    dtype: torch.dtype = torch.bfloat16,
) -> LiveQwen35Engine:
    eng = object.__new__(LiveQwen35Engine)
    eng.torch, eng.model_family, eng.requested_model, eng.resolved_model = torch, family, family, family
    eng.checkpoint_revision, eng.tokenizer, eng.model = None, _TinyTok(model.config.vocab_size), model
    eng.d_model, eng.device, eng.load_dtype = int(model.config.hidden_size), torch.device("cpu"), dtype
    layers = model.model.layers
    eng.base_intermediate_size = int(layers[0].mlp.gate_proj.weight.shape[0])
    eng.reserved_slots = max(128, widen)
    eng.extended_intermediate_size = (
        widen_qwen_mlp_projections(layers, eng.base_intermediate_size, widen, torch_mod=torch)
        if widen > 0 else eng.base_intermediate_size
    )
    eng.cartridges, eng.permanent_static_layers, eng.manifest_mode_grammars = {"Base": {}}, {}, {}
    eng.modified_layers, eng.active_bank = set(), "Base"
    eng._worker_poisoned, eng._worker_poison_reason, eng._mounted_banks_sha256 = False, None, None
    eng.active_grammar, eng._kv_slots, eng._active_kv_slot_id = None, {}, "default"
    eng.runtime_provenance = {
        "requested_model": family, "resolved_model_family": family, "cartridge_model_family": None,
        "cartridge_sha256": None, "cartridge_path": None, "model_mismatch_override": False,
        "cartridge_mounted": False, "actual_model_loaded": True, "checkpoint_revision": None,
        "resolved_model_path": None, "device": "cpu", "dtype": str(dtype),
    }
    eng.ensure_measured_hello()
    return eng


def _chatml_mux_spec(bank_name: str = "OrientTrunk", vocab_size: int = VOCAB_QWEN3) -> dict[str, Any]:
    return {
        "bank_names": [bank_name], "num_states": 3, "num_token_classes": 4, "vocab_size": vocab_size,
        "sparse_token_classes": {"151644": 1, "77091": 2, "151645": 3},
        "transition_table": [[0, 2, 0, 0], [1, 2, 1, 0], [0, 2, 1, 0]],
        "state_bank_enable": [[0], [1], [0]], "initial_state": 0,
    }


def _unit_vec(d: int, idx: int, scale: float) -> list[float]:
    return [scale if i == idx else 0.0 for i in range(d)]


def _write_mux_cartridge(path: Path, family: str, pos7_coord: int, pos8_coord: int) -> Path:
    d = 16
    manifest = {
        "model_family": family, "base_intermediate_size": 32, "widened_slots": 4,
        "header": {"model_family": family, "base_intermediate_size": 32, "d_model": d},
        "banks": {"OrientTrunk": {"0": [{
            "slot_lo": 32, "slot_hi": 34,
            "w_gate": [_unit_vec(d, 1, 8.0), _unit_vec(d, 2, 8.0)],
            "w_up": [_unit_vec(d, 1, 2.0), _unit_vec(d, 2, 2.0)],
            "w_down": [[3.0 if r == pos7_coord else 0.0, 0.25 if r == pos8_coord else 0.0] for r in range(d)],
        }]}},
        "permanent_static": {}, "mode_grammars": {},
    }
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def _build_two_layer_mux_fixture(td: Path) -> tuple[LiveQwen35Engine, Path, Path]:
    """2-layer `Qwen3ForCausalLM` where `30543` (`cart_a`) or `40404` (`cart_b`) wins iff
    `OrientTrunk` ran on BOTH pos 7 (`77091`, carried via Layer-1 KV) and pos 8 (`198`)."""
    cfg = Qwen3Config(
        vocab_size=VOCAB_QWEN3, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        head_dim=8, tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(cfg).to(dtype=torch.bfloat16).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.model.norm.weight.fill_(1.0)
        for lyr in model.model.layers:
            lyr.input_layernorm.weight.fill_(1.0)
            lyr.post_attention_layernorm.weight.fill_(1.0)
            if hasattr(lyr.self_attn, "q_norm"):
                lyr.self_attn.q_norm.weight.fill_(1.0)
            if hasattr(lyr.self_attn, "k_norm"):
                lyr.self_attn.k_norm.weight.fill_(1.0)
        for tid in set(CHATML_SEQ_9):
            model.model.embed_tokens.weight[tid, 0] = 1.0
        model.model.embed_tokens.weight[77091, 1] = 4.0
        model.model.embed_tokens.weight[198, 2] = 4.0
        attn1 = model.model.layers[1].self_attn
        attn1.v_proj.weight[0, 3], attn1.v_proj.weight[1, 6] = 8.0, 8.0
        attn1.o_proj.weight[5, 0], attn1.o_proj.weight[7, 1] = 32.0, 32.0
        lm = model.lm_head.weight
        lm[TOK_BASE, 0] = 4.0
        lm[TOK_STALE_KV_TRAP, 4], lm[TOK_STALE_KV_TRAP, 5] = 20.0, -60.0
        lm[TOK_MUX_A, 4], lm[TOK_MUX_A, 5] = 12.0, 60.0
        lm[TOK_MUX_B, 8], lm[TOK_MUX_B, 7] = 12.0, 60.0

    eng = _build_engine(model, family="Qwen/Qwen3-0.6B-Base", widen=4, dtype=torch.bfloat16)
    cart_a = _write_mux_cartridge(td / "cart_a.json", "Qwen/Qwen3-0.6B-Base", 3, 4)
    cart_b = _write_mux_cartridge(td / "cart_b.json", "Qwen/Qwen3-0.6B-Base", 6, 8)
    handle_worker_request(eng, {"op": "reload_cartridge", "cartridge_path": str(cart_a)})
    return eng, cart_a, cart_b


class _TrackedLogitsTensor(torch.Tensor):
    full_vocab_host_copies: int = 0

    @classmethod
    def __torch_function__(cls, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None) -> Any:
        if func in (torch.Tensor.to, torch.Tensor.cpu) and args and isinstance(args[0], torch.Tensor) and args[0].numel() > 1:
            cls.full_vocab_host_copies += 1
        return super().__torch_function__(func, types, args, kwargs or {})


class TestMuxSplitContinuityAndSwap(unittest.TestCase):
    def test_all_splits_k_1_to_9_clone_kv_and_mismatch_replay(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng, _, _ = _build_two_layer_mux_fixture(Path(td))
            mux_spec = _chatml_mux_spec()
            fresh = handle_worker_request(eng, {
                "op": "generate_raw_tokens", "slot_id": "fresh_full", "prompt_token_ids": CHATML_SEQ_9,
                "register_mux": mux_spec, "max_new_tokens": 1, "temperature": 0.0, "stop_token_ids": [],
            })
            self.assertEqual((fresh["final_mux_state"], fresh["emitted_token_ids"]), (1, [TOK_MUX_A]))

            for k in range(1, len(CHATML_SEQ_9) + 1):
                pfx_ids, app_ids = CHATML_SEQ_9[:k], CHATML_SEQ_9[k:]
                pfx_slot, cloned_slot, base_slot = f"mux_pfx_{k}", f"mux_clone_{k}", f"base_pfx_{k}"
                handle_worker_request(eng, {
                    "op": "generate_raw_tokens", "slot_id": pfx_slot, "prompt_token_ids": pfx_ids,
                    "register_mux": mux_spec, "max_new_tokens": 0,
                })
                cont = handle_worker_request(eng, {
                    "op": "generate_raw_tokens", "slot_id": f"mux_cont_{k}", "prefix_slot_id": pfx_slot,
                    "append_token_ids": app_ids, "register_mux": mux_spec,
                    "max_new_tokens": 1, "temperature": 0.0, "stop_token_ids": [],
                })
                self.assertEqual((cont["final_mux_state"], cont["emitted_token_ids"]), (1, [TOK_MUX_A]), f"k={k}")

                self.assertTrue(handle_worker_request(
                    eng, {"op": "clone_kv_slot", "src_kv_slot": pfx_slot, "dst_kv_slot": cloned_slot}
                )["existed"])
                src_st, dst_st = eng._kv_slots[pfx_slot], eng._kv_slots[cloned_slot]
                self.assertIsNotNone(getattr(src_st, "mux_state", None))
                self.assertEqual(
                    (getattr(dst_st, "mux_state", None), getattr(dst_st, "mux_spec_sha256", None), getattr(dst_st, "kv_banks_sha256", None)),
                    (getattr(src_st, "mux_state", None), getattr(src_st, "mux_spec_sha256", None), getattr(src_st, "kv_banks_sha256", None)),
                )
                cloned_cont = handle_worker_request(eng, {
                    "op": "generate_raw_tokens", "slot_id": f"mux_clone_out_{k}", "prefix_slot_id": cloned_slot,
                    "append_token_ids": app_ids, "register_mux": mux_spec,
                    "max_new_tokens": 1, "temperature": 0.0, "stop_token_ids": [],
                })
                self.assertEqual((cloned_cont["final_mux_state"], cloned_cont["emitted_token_ids"]), (1, [TOK_MUX_A]), f"clone k={k}")

                handle_worker_request(eng, {
                    "op": "generate_raw_tokens", "slot_id": base_slot, "prompt_token_ids": pfx_ids,
                    "bank": "Base", "max_new_tokens": 0,
                })
                replayed = handle_worker_request(eng, {
                    "op": "generate_raw_tokens", "slot_id": f"base_replayed_{k}", "prefix_slot_id": base_slot,
                    "append_token_ids": app_ids, "register_mux": mux_spec,
                    "max_new_tokens": 1, "temperature": 0.0, "stop_token_ids": [],
                })
                self.assertEqual((replayed["final_mux_state"], replayed["emitted_token_ids"]), (1, [TOK_MUX_A]), f"replay k={k}")

    def test_reload_cartridge_invalidation_and_consume_stop_false_holds_mux_state(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng, _, cart_b = _build_two_layer_mux_fixture(Path(td))
            mux_spec = _chatml_mux_spec()
            handle_worker_request(eng, {
                "op": "generate_raw_tokens", "slot_id": "pre_reload", "prompt_token_ids": CHATML_SEQ_9[:8],
                "register_mux": mux_spec, "max_new_tokens": 0,
            })
            self.assertEqual(getattr(eng._kv_slots["pre_reload"], "mux_state", None), 1)
            self.assertIsNotNone(eng._kv_slots["pre_reload"].past_key_values)

            handle_worker_request(eng, {"op": "reload_cartridge", "cartridge_path": str(cart_b)})
            slot_after = eng._kv_slots["pre_reload"]
            self.assertIsNone(slot_after.past_key_values)
            self.assertIsNone(slot_after.last_logits)
            self.assertIsNone(getattr(slot_after, "mux_state", None))

            after_b = handle_worker_request(eng, {
                "op": "generate_raw_tokens", "slot_id": "post_reload_out", "prefix_slot_id": "pre_reload",
                "append_token_ids": [198], "register_mux": mux_spec,
                "max_new_tokens": 1, "temperature": 0.0, "stop_token_ids": [],
            })
            self.assertEqual((after_b["final_mux_state"], after_b["emitted_token_ids"]), (1, [TOK_MUX_B]))

            with torch.no_grad():
                eng.model.lm_head.weight[151645, 7] = 120.0
            stopped_hold = handle_worker_request(eng, {
                "op": "generate_raw_tokens", "slot_id": "stop_hold", "prompt_token_ids": CHATML_SEQ_9,
                "register_mux": mux_spec, "max_new_tokens": 2, "temperature": 0.0,
                "stop_token_ids": [151645], "consume_stop_token": False,
            })
            self.assertEqual(stopped_hold["stop_reason"], {"kind": "stop_token", "token_id": 151645})
            self.assertEqual(stopped_hold["seq_len_after"], 9)
            self.assertEqual(getattr(eng._kv_slots["stop_hold"], "mux_state", None), 1)

            with torch.no_grad():
                eng.model.lm_head.weight[151645].zero_()
            resumed = handle_worker_request(eng, {
                "op": "generate_raw_tokens", "slot_id": "stop_hold_resumed", "prefix_slot_id": "stop_hold",
                "append_token_ids": [198], "register_mux": mux_spec,
                "max_new_tokens": 1, "temperature": 0.0, "stop_token_ids": [],
            })
            self.assertEqual((resumed["final_mux_state"], resumed["emitted_token_ids"]), (1, [TOK_MUX_B]))

    def test_greedy_device_argmax_and_inspect_bf16_compute_dtype(self) -> None:
        tracked = torch.tensor([-2.0, 4.5, 9.25, 1.0], dtype=torch.bfloat16).as_subclass(_TrackedLogitsTensor)
        gen = torch.Generator(device="cpu").manual_seed(7)
        vocabulary = QwenSamplingVocabulary.from_tokenizer(range(len(tracked)))
        _TrackedLogitsTensor.full_vocab_host_copies = 0
        for temp in (None, 0.0, 1e-8):
            self.assertEqual(_sample_with_generator(tracked, vocabulary=vocabulary, temperature=temp, top_p=None, min_p=None, generator=gen), 2)
        self.assertEqual(_TrackedLogitsTensor.full_vocab_host_copies, 0)
        _ = _sample_with_generator(tracked, vocabulary=vocabulary, temperature=0.6, top_p=0.9, min_p=0.05, generator=gen)
        self.assertGreaterEqual(_TrackedLogitsTensor.full_vocab_host_copies, 1)

        cfg = Qwen3Config(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, head_dim=8,
        )
        eng = _build_engine(Qwen3ForCausalLM(cfg).to(dtype=torch.bfloat16).eval(), widen=0, dtype=torch.bfloat16)
        self.assertEqual(handle_worker_request(eng, {"op": "inspect_bf16_forward", "token_ids": [2, 3, 4]}).get("compute_dtype"), "bfloat16")
        eng.load_dtype = torch.float32
        self.assertEqual(handle_worker_request(eng, {"op": "inspect_bf16_forward", "token_ids": [2, 3, 4]}).get("compute_dtype"), "float32")

    def test_missing_hook_tap_raises_value_error(self) -> None:
        torch.manual_seed(505)
        cfg = Qwen3Config(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, head_dim=8,
        )
        model_tap = Qwen3ForCausalLM(cfg).eval()
        eng_tap = _build_engine(model_tap, widen=0, dtype=torch.float32)
        with self.assertRaises(ValueError):
            handle_worker_request(eng_tap, {
                "op": "generate_deflated_siblings", "qwen_turn": {"prompt_token_ids": [2, 3, 4], "max_new_tokens": 3},
                "arm": "deflated", "gamma": 1.0, "k_siblings": 2, "feature_tap": "missing_hook_tap",
            })
        orig_norm = model_tap.model.layers[1].post_attention_layernorm
        model_tap.model.layers[1].__dict__["post_attention_layernorm"] = lambda x: orig_norm(x)
        with self.assertRaises(ValueError):
            handle_worker_request(eng_tap, {
                "op": "generate_deflated_siblings",
                "qwen_turn": {"prompt_token_ids": [2, 3, 4], "max_new_tokens": 4, "temperature": 0.9, "capture_layers": [1]},
                "arm": "random", "gamma": 3.0, "k_siblings": 3,
                "intervention_site": {"layer": 0, "stem_lo": 0, "stem_hi": 2, "hook_point": "resid_post"},
            })
        self.assertEqual(_count_recursive_hooks(eng_tap.model), 0)

    def test_donor_causal_fork_swap_guards(self) -> None:
        cfg = Qwen3Config(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, head_dim=8, tie_word_embeddings=False,
        )
        model_sw = Qwen3ForCausalLM(cfg).eval()
        with torch.no_grad():
            for p in model_sw.parameters():
                p.zero_()
            model_sw.model.norm.weight.fill_(1.0)
            model_sw.model.layers[0].post_attention_layernorm.weight.fill_(1.0)
            model_sw.lm_head.weight[5, 0], model_sw.lm_head.weight[6, 0] = 20.0, -20.0
            emb = model_sw.model.embed_tokens.weight
            emb[2, 1], emb[3, 1] = 1.0, -1.0
            emb[10, 0], emb[11, 0] = 5.0, -5.0
            emb[12, 0], emb[15, 1] = -1.0, 1.0
            emb[13, 0], emb[13, 2] = 2.0, 10.0
            emb[14, 0], emb[14, 3] = -2.0, 10.0

        eng_sw = _build_engine(model_sw, widen=2, dtype=torch.float32)
        eng_sw.cartridges["OrientTrunk"] = {"0": [{
            "slot_lo": 32, "slot_hi": 34,
            "w_gate": [_unit_vec(16, 2, 6.0), _unit_vec(16, 3, 6.0)],
            "w_up": [_unit_vec(16, 2, 2.0), _unit_vec(16, 3, 2.0)],
            "w_down": [[-2.0, 2.0] if r == 0 else [0.0, 0.0] for r in range(16)],
        }]}
        eng_sw.modified_layers = {0}
        base_swap = {
            "op": "verify_causal_fork_swap", "layer_idx": 0,
            "prefix_a_ids": [2, 2, 10], "prefix_b_ids": [3, 3, 13],
            "same_as_a_donor_ids": [3, 2, 10], "same_as_b_donor_ids": [2, 3, 14],
            "action_a_token_ids": [5], "action_b_token_ids": [6],
            "filler_window_positions_a": [0], "filler_window_positions_b": [0],
            "max_continuation_tokens": 2, "stop_token_ids": [31],
        }
        self.assertFalse(handle_worker_request(eng_sw, {**base_swap, "bank": "Base"})["a_from_b"]["causal_selectivity_passed"])
        self.assertTrue(handle_worker_request(eng_sw, {**base_swap, "bank": "OrientTrunk"})["a_from_b"]["causal_selectivity_passed"])

        for non_neg_tok in (12, 15):
            pos_stock = handle_worker_request(eng_sw, {
                **base_swap, "bank": "Base",
                "prefix_a_ids": [2, 2, non_neg_tok], "prefix_b_ids": [3, 3, 11], "same_as_a_donor_ids": [3, 2, non_neg_tok],
            })
            self.assertGreaterEqual(pos_stock["a_from_b"]["arms"]["stock"]["next_action_margin"], 0.0)
            self.assertFalse(pos_stock["a_from_b"]["causal_selectivity_passed"])
            self.assertFalse(pos_stock["is_verified_causal_fork"])

        same_rec_opp = handle_worker_request(eng_sw, {
            **base_swap, "bank": "OrientTrunk", "prefix_a_ids": [2, 2, 13], "prefix_b_ids": [2, 2, 13],
        })
        self.assertFalse(same_rec_opp["a_from_b"]["causal_selectivity_passed"])
        self.assertFalse(same_rec_opp["b_from_a"]["causal_selectivity_passed"])
        self.assertFalse(same_rec_opp["is_verified_causal_fork"])


if __name__ == "__main__":
    unittest.main()
