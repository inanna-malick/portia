#!/usr/bin/env python3
"""Non-mocked integration tests for Brick 2C1: in-place `reload_cartridge`, live Row A2
`register_mux` + `prefix_slot_id` bank logit refresh, arm-independent sibling RNG, `sham_deflate`
`rank_valid_mask` parity, and `< 64 KiB` `.safetensors` sidecar JSON output."""
from __future__ import annotations

import hashlib
import json
import os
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

from mech_interp.circuit_gpu_fitter.fisher import fit_sibling_pair_g_pair_whitener  # noqa: E402
from qwen_worker.engine import LiveQwen35Engine  # noqa: E402
from qwen_worker.protocol import handle_worker_request  # noqa: E402
from qwen_worker.siblings import _count_recursive_hooks, derive_lane_seed  # noqa: E402
from worker_common.banks import widen_qwen_mlp_projections  # noqa: E402
from worker_common.deflation import save_deflation_safetensors_with_metadata  # noqa: E402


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


def _build_engine(
    model: torch.nn.Module,
    family: str = "Qwen/Qwen3-0.6B-Base",
    widen: int = 0,
    dtype: torch.dtype = torch.bfloat16,
) -> LiveQwen35Engine:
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
    eng.load_dtype = dtype
    layers = model.model.layers
    eng.base_intermediate_size = int(layers[0].mlp.gate_proj.weight.shape[0])
    eng.reserved_slots = max(128, widen)
    eng.extended_intermediate_size = (
        widen_qwen_mlp_projections(layers, eng.base_intermediate_size, widen, torch_mod=torch)
        if widen > 0
        else eng.base_intermediate_size
    )
    eng.cartridges = {"Base": {}}
    eng.permanent_static_layers = {}
    eng.manifest_mode_grammars = {}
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
        "dtype": str(dtype),
    }
    eng.ensure_measured_hello()
    return eng


def _planted_slot(slot_lo: int, out_coord: int, down_scale: float, d_model: int = 32) -> dict[str, object]:
    return {
        "slot_lo": slot_lo,
        "slot_hi": slot_lo + 1,
        "w_gate": [[2.0] + [0.0] * (d_model - 1)],
        "w_up": [[2.0] + [0.0] * (d_model - 1)],
        "w_down": [[float(down_scale)] if r == out_coord else [0.0] for r in range(d_model)],
    }


def _write_manifest(path: Path, payload: dict[str, object]) -> str:
    raw = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _build_planted_qwen3_model(vocab_size: int = 64, d_model: int = 32, base_m: int = 64) -> Qwen3ForCausalLM:
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=d_model,
        intermediate_size=base_m,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=d_model // 4,
        tie_word_embeddings=False,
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
        # Every token activates input coordinate 0 strongly after RMSNorm:
        model.model.embed_tokens.weight[:, 0] = 4.0
        # Map orthogonal residual coordinates to distinct argmax token IDs:
        #   coord 0 (stock Base)       -> token 9
        #   coord 2 (permanent_static) -> token 10
        #   coord 3 (OrientTrunk v1)   -> token 11
        #   coord 4 (ModePayload:Read) -> token 12
        #   coord 5 (OrientTrunk v2)   -> token 13
        model.lm_head.weight[9, 0] = 2.0
        model.lm_head.weight[10, 2] = 20.0
        model.lm_head.weight[11, 3] = 20.0
        model.lm_head.weight[12, 4] = 20.0
        model.lm_head.weight[13, 5] = 20.0
    return model


class TestReloadMuxAndRngParity(unittest.TestCase):
    def test_reload_rejects_overflow_in_dormant_bank_without_advancing_epoch(self) -> None:
        engine = _build_engine(_build_planted_qwen3_model())
        handle_worker_request(engine, {"op": "prefill", "token_batches": [[2, 3]]})
        slot = engine._current_slot()
        provenance = engine.runtime_provenance
        logits = slot.last_logits
        projection = engine.model.model.layers[0].mlp.gate_proj

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "overflow.json"
            digest = _write_manifest(path, {
                "model_id": "Qwen/Qwen3-0.6B-Base",
                "base_intermediate_size": 64,
                "widened_slots": 3,
                "banks": {"OrientTrunk": {"0": [_planted_slot(64, out_coord=2, down_scale=1e100)]}},
            })
            with self.assertRaisesRegex(ValueError, "w_down contains non-finite values"):
                engine.reload_cartridge(path, expected_sha256=digest, reset_slots=True)

        self.assertIs(engine.runtime_provenance, provenance)
        self.assertIs(engine._current_slot(), slot)
        self.assertIs(slot.last_logits, logits)
        self.assertEqual(slot.session_token_ids, [2, 3])
        self.assertIs(engine.model.model.layers[0].mlp.gate_proj, projection)
        self.assertEqual(engine.active_bank, "Base")
        self.assertFalse(engine._worker_poisoned)

    def test_reload_cartridge_pid_sha_width_stale_logits_and_unmount(self) -> None:
        torch.manual_seed(11)
        model = _build_planted_qwen3_model()
        orig_model_ref = model
        eng = _build_engine(model, "Qwen/Qwen3-0.6B-Base", widen=0)

        hello_resp = handle_worker_request(eng, {"op": "hello"})
        caps = hello_resp["provenance"]["measured_hello"]["capabilities"]
        self.assertIn("reload_cartridge", caps)

        # Prefill a warm KV slot under stock Base (argmax == 9):
        handle_worker_request(
            eng,
            {
                "op": "generate_raw_tokens",
                "slot_id": "warm_slot",
                "prompt_token_ids": [2, 3],
                "bank": "Base",
                "max_new_tokens": 0,
            },
        )
        stock_probe = handle_worker_request(
            eng,
            {
                "op": "generate_raw_tokens",
                "slot_id": "probe_stock",
                "prefix_slot_id": "warm_slot",
                "append_token_ids": [],
                "bank": "Base",
                "max_new_tokens": 1,
                "temperature": 0.0,
                "stop_token_ids": [],
            },
        )
        self.assertEqual(stock_probe["emitted_token_ids"], [9])

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            c_v1 = td_path / "cart_v1.json"
            sha_v1 = _write_manifest(
                c_v1,
                {
                    "model_id": "Qwen/Qwen3-0.6B-Base",
                    "base_intermediate_size": 64,
                    "widened_slots": 4,
                    "permanent_static": {"0": [_planted_slot(64, out_coord=2, down_scale=12.0)]},
                    "banks": {
                        "OrientTrunk": {"0": [_planted_slot(65, out_coord=3, down_scale=24.0)]},
                        "ModePayload:Read": {"0": [_planted_slot(66, out_coord=4, down_scale=8.0)]},
                    },
                },
            )

            rel_v1 = handle_worker_request(
                eng,
                {"op": "reload_cartridge", "cartridge_path": str(c_v1), "expected_sha256": sha_v1},
            )
            self.assertEqual(rel_v1["status"], "reloaded_cartridge")
            self.assertEqual(rel_v1["worker_pid"], os.getpid())
            self.assertIs(eng.model, orig_model_ref)
            self.assertTrue(rel_v1["cartridge_mounted"])
            self.assertIsInstance(rel_v1["mounted_banks_sha256"], str)
            self.assertEqual(len(rel_v1["mounted_banks_sha256"]), 64)
            self.assertEqual(rel_v1["available_banks"], ["ModePayload:Read", "OrientTrunk"])
            self.assertTrue(rel_v1["has_permanent_static"])
            mounted_sha_v1 = rel_v1["mounted_banks_sha256"]

            # Stale cached `last_logits` on `warm_slot` must be invalidated so Base reflects `permanent_static` (10):
            after_v1_base = handle_worker_request(
                eng,
                {
                    "op": "generate_raw_tokens",
                    "slot_id": "probe_v1_base",
                    "prefix_slot_id": "warm_slot",
                    "append_token_ids": [],
                    "bank": "Base",
                    "max_new_tokens": 1,
                    "temperature": 0.0,
                    "stop_token_ids": [],
                },
            )
            self.assertEqual(after_v1_base["emitted_token_ids"], [10])

            # Prefill `orient_cached` under OrientTrunk v1 (argmax == 11):
            handle_worker_request(
                eng,
                {
                    "op": "generate_raw_tokens",
                    "slot_id": "orient_cached",
                    "prompt_token_ids": [2, 3],
                    "bank": "OrientTrunk",
                    "max_new_tokens": 0,
                },
            )
            v1_orient_probe = handle_worker_request(
                eng,
                {
                    "op": "generate_raw_tokens",
                    "slot_id": "probe_v1_orient",
                    "prefix_slot_id": "orient_cached",
                    "append_token_ids": [],
                    "bank": "OrientTrunk",
                    "max_new_tokens": 1,
                    "temperature": 0.0,
                    "stop_token_ids": [],
                },
            )
            self.assertEqual(v1_orient_probe["emitted_token_ids"], [11])

            # SHA-256 mismatch must fail closed without mutating active banks:
            c_v2 = td_path / "cart_v2.json"
            sha_v2 = _write_manifest(
                c_v2,
                {
                    "model_id": "Qwen/Qwen3-0.6B-Base",
                    "base_intermediate_size": 64,
                    "widened_slots": 4,
                    "banks": {
                        "OrientTrunk": {"0": [_planted_slot(65, out_coord=5, down_scale=24.0)]},
                    },
                },
            )
            with self.assertRaises((ValueError, RuntimeError)):
                handle_worker_request(
                    eng,
                    {"op": "reload_cartridge", "cartridge_path": str(c_v2), "expected_sha256": "0" * 64},
                )
            self.assertEqual(eng._mounted_banks_sha256, mounted_sha_v1)
            still_v1 = handle_worker_request(
                eng,
                {
                    "op": "generate_raw_tokens",
                    "slot_id": "still_v1",
                    "prompt_token_ids": [2, 3],
                    "bank": "OrientTrunk",
                    "max_new_tokens": 1,
                    "temperature": 0.0,
                    "stop_token_ids": [],
                },
            )
            self.assertEqual(still_v1["emitted_token_ids"], [11])

            # Width mismatch (`base_intermediate_size != engine.base_intermediate_size`) must fail closed:
            c_bad_width = td_path / "cart_bad_width.json"
            sha_bad_w = _write_manifest(
                c_bad_width,
                {
                    "model_id": "Qwen/Qwen3-0.6B-Base",
                    "base_intermediate_size": 128,
                    "widened_slots": 4,
                    "banks": {
                        "OrientTrunk": {"0": [_planted_slot(128, out_coord=5, down_scale=24.0)]},
                    },
                },
            )
            with self.assertRaises((ValueError, RuntimeError)):
                handle_worker_request(
                    eng,
                    {"op": "reload_cartridge", "cartridge_path": str(c_bad_width), "expected_sha256": sha_bad_w},
                )
            self.assertEqual(eng._mounted_banks_sha256, mounted_sha_v1)
            self.assertEqual(sorted(b for b in eng.cartridges if b != "Base"), ["ModePayload:Read", "OrientTrunk"])

            # Hot-reload v2 (same bank name `OrientTrunk`, new weights -> token 13, no permanent_static):
            rel_v2 = handle_worker_request(
                eng,
                {"op": "reload_cartridge", "cartridge_path": str(c_v2), "expected_sha256": sha_v2},
            )
            self.assertEqual(rel_v2["status"], "reloaded_cartridge")
            self.assertEqual(rel_v2["worker_pid"], os.getpid())
            self.assertTrue(rel_v2["cartridge_mounted"])
            self.assertEqual(rel_v2["available_banks"], ["OrientTrunk"])
            self.assertFalse(rel_v2["has_permanent_static"])
            self.assertNotEqual(rel_v2["mounted_banks_sha256"], mounted_sha_v1)

            # Cached `orient_cached` had `last_logits_bank == "OrientTrunk"` under v1; must now emit 13 (v2), not 11:
            v2_orient_probe = handle_worker_request(
                eng,
                {
                    "op": "generate_raw_tokens",
                    "slot_id": "probe_v2_orient",
                    "prefix_slot_id": "orient_cached",
                    "append_token_ids": [],
                    "bank": "OrientTrunk",
                    "max_new_tokens": 1,
                    "temperature": 0.0,
                    "stop_token_ids": [],
                },
            )
            self.assertEqual(v2_orient_probe["emitted_token_ids"], [13])

            unm = handle_worker_request(eng, {"op": "reload_cartridge", "cartridge_path": None})
            self.assertEqual(unm["status"], "reloaded_cartridge")
            self.assertEqual(unm["worker_pid"], os.getpid())
            self.assertFalse(unm["cartridge_mounted"])
            self.assertIsNone(unm.get("mounted_banks_sha256"))
            self.assertEqual(unm["available_banks"], [])
            self.assertFalse(unm["has_permanent_static"])

            stock_again = handle_worker_request(
                eng,
                {
                    "op": "generate_raw_tokens",
                    "slot_id": "probe_unmounted",
                    "prefix_slot_id": "orient_cached",
                    "append_token_ids": [],
                    "bank": "Base",
                    "max_new_tokens": 1,
                    "temperature": 0.0,
                    "stop_token_ids": [],
                },
            )
            self.assertEqual(stock_again["emitted_token_ids"], [9])

    def test_generate_raw_tokens_prefix_bank_refresh_and_row_a2_register_mux(self) -> None:
        torch.manual_seed(22)
        model = _build_planted_qwen3_model()
        eng = _build_engine(model, "Qwen/Qwen3-0.6B-Base", widen=0)

        with tempfile.TemporaryDirectory() as td:
            c_path = Path(td) / "mux_cart.json"
            # OrientTrunk has 3x larger down_scale than ModePayload:Read so if `BIG` gating failed to
            # zero OrientTrunk in state `[0, 1]`, OrientTrunk (11) would overpower ModePayload:Read (12).
            c_sha = _write_manifest(
                c_path,
                {
                    "model_id": "Qwen/Qwen3-0.6B-Base",
                    "base_intermediate_size": 64,
                    "widened_slots": 4,
                    "banks": {
                        "OrientTrunk": {"0": [_planted_slot(64, out_coord=3, down_scale=24.0)]},
                        "ModePayload:Read": {"0": [_planted_slot(65, out_coord=4, down_scale=8.0)]},
                    },
                },
            )
            handle_worker_request(
                eng, {"op": "reload_cartridge", "cartridge_path": str(c_path), "expected_sha256": c_sha}
            )

        # 1. `prefix_slot_id` with empty `append_token_ids` refreshes `last_logits` when requested bank differs:
        handle_worker_request(
            eng,
            {
                "op": "generate_raw_tokens",
                "slot_id": "pfx_root",
                "prompt_token_ids": [2, 3],
                "bank": "Base",
                "max_new_tokens": 0,
            },
        )
        branch_orient = handle_worker_request(
            eng,
            {
                "op": "generate_raw_tokens",
                "slot_id": "child_orient",
                "prefix_slot_id": "pfx_root",
                "append_token_ids": [],
                "bank": "OrientTrunk",
                "max_new_tokens": 1,
                "temperature": 0.0,
                "stop_token_ids": [],
            },
        )
        self.assertEqual(branch_orient["emitted_token_ids"], [11])
        self.assertEqual(branch_orient["seq_len_after"], 3)

        branch_read = handle_worker_request(
            eng,
            {
                "op": "generate_raw_tokens",
                "slot_id": "child_read",
                "prefix_slot_id": "pfx_root",
                "append_token_ids": [],
                "bank": "ModePayload:Read",
                "max_new_tokens": 1,
                "temperature": 0.0,
                "stop_token_ids": [],
            },
        )
        self.assertEqual(branch_read["emitted_token_ids"], [12])

        # Root slot must remain untouched at Base (argmax == 9, len == 2):
        self.assertEqual(len(eng._kv_slots["pfx_root"].session_token_ids), 2)
        branch_base = handle_worker_request(
            eng,
            {
                "op": "generate_raw_tokens",
                "slot_id": "child_base",
                "prefix_slot_id": "pfx_root",
                "append_token_ids": [],
                "bank": "Base",
                "max_new_tokens": 1,
                "temperature": 0.0,
                "stop_token_ids": [],
            },
        )
        self.assertEqual(branch_base["emitted_token_ids"], [9])

        # 2. `register_mux` validation failures (unknown bank & malformed table dimensions):
        with self.assertRaises((ValueError, RuntimeError)):
            handle_worker_request(
                eng,
                {
                    "op": "generate_raw_tokens",
                    "slot_id": "bad_mux_bank",
                    "prompt_token_ids": [2, 3],
                    "max_new_tokens": 1,
                    "register_mux": {
                        "num_states": 1,
                        "bank_names": ["UnmountedGhostBank"],
                        "vocab_size": 64,
                        "num_token_classes": 1,
                        "transition_table": [0],
                        "state_bank_enable": [1],
                        "initial_state": 0,
                    },
                },
            )
        with self.assertRaises((ValueError, RuntimeError)):
            handle_worker_request(
                eng,
                {
                    "op": "generate_raw_tokens",
                    "slot_id": "bad_mux_dims",
                    "prompt_token_ids": [2, 3],
                    "max_new_tokens": 1,
                    "register_mux": {
                        "num_states": 2,
                        "bank_names": ["OrientTrunk"],
                        "vocab_size": 64,
                        "num_token_classes": 2,
                        "transition_table": [0, 1],  # wrong length (expected 4)
                        "state_bank_enable": [0, 1],
                        "initial_state": 0,
                    },
                },
            )

        # 3. Live 4-state `register_mux` DFA stepping across prompt final token + 3 emitted tokens:
        #   - State 0: [0, 0] (Base)
        #   - State 1: [1, 0] (OrientTrunk -> emits 11)
        #   - State 2: [0, 1] (ModePayload:Read -> emits 12; OrientTrunk gated OFF via BIG ReLU gate)
        #   - State 3: [0, 0] (Base -> emits 9)
        #   Classes: 0 = self-loop; 1 (tok 3) = 0->1; 2 (tok 11) = 1->2; 3 (tok 12) = 2->3.
        mux_spec = {
            "num_states": 4,
            "bank_names": ["OrientTrunk", "ModePayload:Read"],
            "vocab_size": 64,
            "num_token_classes": 4,
            "sparse_token_classes": {"3": 1, "11": 2, "12": 3},
            "transition_table": [
                0, 1, 0, 0,  # from state 0
                1, 1, 2, 1,  # from state 1
                2, 2, 2, 3,  # from state 2
                3, 3, 3, 3,  # from state 3
            ],
            "state_bank_enable": [
                0, 0,  # state 0
                1, 0,  # state 1: OrientTrunk ON
                0, 1,  # state 2: ModePayload:Read ON, OrientTrunk OFF
                0, 0,  # state 3: both OFF -> Base
            ],
            "initial_state": 0,
        }
        mux_fresh = handle_worker_request(
            eng,
            {
                "op": "generate_raw_tokens",
                "slot_id": "mux_fresh",
                "prompt_token_ids": [2, 3],
                "max_new_tokens": 3,
                "temperature": 0.0,
                "stop_token_ids": [],
                "register_mux": mux_spec,
            },
        )
        self.assertEqual(mux_fresh["status"], "generated_raw_tokens")
        self.assertEqual(mux_fresh["emitted_token_ids"], [11, 12, 9])
        self.assertEqual(mux_fresh["final_mux_state"], 3)
        self.assertEqual(_count_recursive_hooks(eng.model), 0)

        # 4. `prefix_slot_id` (`pfx_root` cached at Base) + `append_token_ids=[]` + `register_mux`:
        mux_from_prefix = handle_worker_request(
            eng,
            {
                "op": "generate_raw_tokens",
                "slot_id": "mux_from_pfx",
                "prefix_slot_id": "pfx_root",
                "append_token_ids": [],
                "max_new_tokens": 3,
                "temperature": 0.0,
                "stop_token_ids": [],
                "register_mux": mux_spec,
            },
        )
        self.assertEqual(mux_from_prefix["emitted_token_ids"], [11, 12, 9])
        self.assertEqual(mux_from_prefix["final_mux_state"], 3)

        # 5. Dense `dense_token_class_of_vocab` override + single-token `final_mux_state` check:
        dense_classes = [0] * 64
        dense_classes[3] = 1
        dense_classes[11] = 2
        mux_dense_1step = handle_worker_request(
            eng,
            {
                "op": "generate_raw_tokens",
                "slot_id": "mux_dense_1",
                "prompt_token_ids": [2, 3],
                "max_new_tokens": 1,
                "temperature": 0.0,
                "stop_token_ids": [],
                "register_mux": {
                    **mux_spec,
                    "sparse_token_classes": {},
                    "dense_token_class_of_vocab": dense_classes,
                },
            },
        )
        self.assertEqual(mux_dense_1step["emitted_token_ids"], [11])
        self.assertEqual(mux_dense_1step["final_mux_state"], 2)

        # 6. Hybrid `Qwen3.5` (`3 Gated-DeltaNet + 1 Full-GQA`) `prefix_slot_id` (`append=[]`) refresh + `register_mux`:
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
            tie_word_embeddings=False,
        )
        q35_model = Qwen3_5ForCausalLM(q35_cfg).to(dtype=torch.bfloat16).eval()
        with torch.no_grad():
            for p in q35_model.parameters():
                p.zero_()
            # Qwen3.5 uses OnePlusOffset RMSNorm (`s = 1 + w`), so `weight == 0` gives unit gain `1.0`:
            q35_model.model.embed_tokens.weight[:, 0] = 4.0
            q35_model.lm_head.weight[9, 0] = 2.0
            q35_model.lm_head.weight[11, 3] = 20.0
            q35_model.lm_head.weight[12, 4] = 20.0
        eng35 = _build_engine(q35_model, "Qwen/Qwen3.5-0.8B-Base", widen=0)
        with tempfile.TemporaryDirectory() as td35:
            c35 = Path(td35) / "q35_mux.json"
            sha35 = _write_manifest(
                c35,
                {
                    "model_id": "Qwen/Qwen3.5-0.8B-Base",
                    "base_intermediate_size": 64,
                    "widened_slots": 4,
                    "banks": {
                        "OrientTrunk": {"0": [_planted_slot(64, out_coord=3, down_scale=24.0)]},
                        "ModePayload:Read": {"0": [_planted_slot(65, out_coord=4, down_scale=8.0)]},
                    },
                },
            )
            handle_worker_request(
                eng35, {"op": "reload_cartridge", "cartridge_path": str(c35), "expected_sha256": sha35}
            )
        handle_worker_request(
            eng35,
            {
                "op": "generate_raw_tokens",
                "slot_id": "q35_root",
                "prompt_token_ids": [2, 3],
                "bank": "Base",
                "max_new_tokens": 0,
            },
        )
        q35_orient = handle_worker_request(
            eng35,
            {
                "op": "generate_raw_tokens",
                "slot_id": "q35_child_orient",
                "prefix_slot_id": "q35_root",
                "append_token_ids": [],
                "bank": "OrientTrunk",
                "max_new_tokens": 1,
                "temperature": 0.0,
                "stop_token_ids": [],
            },
        )
        self.assertEqual(q35_orient["emitted_token_ids"], [11])
        q35_mux = handle_worker_request(
            eng35,
            {
                "op": "generate_raw_tokens",
                "slot_id": "q35_child_mux",
                "prefix_slot_id": "q35_root",
                "append_token_ids": [],
                "max_new_tokens": 3,
                "temperature": 0.0,
                "stop_token_ids": [],
                "register_mux": mux_spec,
            },
        )
        self.assertEqual(q35_mux["emitted_token_ids"], [11, 12, 9])
        self.assertEqual(q35_mux["final_mux_state"], 3)

    def test_sibling_rng_arm_parity_and_sham_deflate_rank_valid_mask(self) -> None:
        # 1. Direct `derive_lane_seed(master_seed, lane_idx)` determinism & distinctness:
        s0_a = derive_lane_seed(20261126, 0)
        s0_b = derive_lane_seed(20261126, 0)
        s1_a = derive_lane_seed(20261126, 1)
        s0_other_master = derive_lane_seed(20261127, 0)
        self.assertIsInstance(s0_a, int)
        self.assertEqual(s0_a, s0_b)
        self.assertNotEqual(s0_a, s1_a)
        self.assertNotEqual(s0_a, s0_other_master)

        # 2. End-to-end matched RNG across `"deflated"`, `"sham_deflate"`, and `"random"` (`gamma=0.0`)
        #    at identical high-entropy logits (`64^8` possible sequences per lane):
        torch.manual_seed(33)
        cfg = Qwen3Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            tie_word_embeddings=False,
        )
        model = Qwen3ForCausalLM(cfg).eval()
        with torch.no_grad():
            # Layer 0 stays random so `layers[1].post_attention_layernorm` sees rich non-zero states,
            # while `layers[1].mlp` is zeroed so projecting `pre_mlp_normalized` at layer 1 leaves
            # output logits bit-identical across all arms while exercising uniform multinomial sampling:
            for p in model.model.layers[1].mlp.parameters():
                p.zero_()
            model.lm_head.weight.zero_()
        eng = _build_engine(model, "Qwen/Qwen3-0.6B-Base", widen=0, dtype=torch.float32)

        def _run_arm(arm_name: str, gamma_val: float, include_ref: bool) -> dict[str, object]:
            return handle_worker_request(
                eng,
                {
                    "op": "generate_deflated_siblings",
                    "qwen_turn": {
                        "prompt_token_ids": [3, 5, 7],
                        "max_new_tokens": 8,
                        "temperature": 1.0,
                        "seed": 987654321,
                        "stop_token_ids": [],
                    },
                    "arm": arm_name,
                    "gamma": gamma_val,
                    "k_siblings": 4,
                    "include_unperturbed_reference": include_ref,
                    "intervention_site": {
                        "layer": 1,
                        "stem_lo": 0,
                        "stem_hi": 4,
                        "hook_point": "pre_mlp_normalized",
                    },
                },
            )

        for inc_ref in (False, True):
            r_def = _run_arm("deflated", 1.0, inc_ref)
            r_sham = _run_arm("sham_deflate", 1.0, inc_ref)
            r_rand = _run_arm("random", 0.0, inc_ref)
            seqs_def = [lane["emitted_token_ids"] for lane in r_def["qwen_siblings"]]
            seqs_sham = [lane["emitted_token_ids"] for lane in r_sham["qwen_siblings"]]
            seqs_rand = [lane["emitted_token_ids"] for lane in r_rand["qwen_siblings"]]
            self.assertEqual(seqs_def, seqs_sham)
            self.assertEqual(seqs_def, seqs_rand)
            self.assertEqual(len({tuple(s) for s in seqs_def}), len(seqs_def))

        # 3. `sham_deflate` honors `rank_valid_mask` so dropped invalid ranks match effective rank `r_eff`:
        #    Construct a 2-step circuit with `stem_lo=1, stem_hi=2`:
        #    - At step 0 (`cur_step=0 < stem_lo=1`), logits split 50/50 between stop token `31` and
        #      continuation token `5`. Pick deterministic `seed` where lane 0 draws `31` (stops before
        #      entering `[1, 2)` -> `rank_valid_mask[0] == False`, `r_eff == 0`) while lane 1 draws `5`.
        #    - At step 1 (`cur_step=1` inside `[1, 2)`), token `5` produces residual `e_1 * 6.0` which
        #      maps to token `20` when unperturbed (`r_eff == 0`), whereas a non-zero rank-1 sham basis
        #      in a 1-D retained subspace `[1]` with `gamma=2.0` flips `e_1` -> `-e_1` -> token `21`!
        model_rk = Qwen3ForCausalLM(cfg).eval()
        with torch.no_grad():
            for p in model_rk.parameters():
                p.zero_()
            model_rk.model.norm.weight.fill_(1.0)
            for lyr in model_rk.model.layers:
                lyr.input_layernorm.weight.fill_(1.0)
                lyr.post_attention_layernorm.weight.fill_(1.0)
                if hasattr(lyr.self_attn, "q_norm"):
                    lyr.self_attn.q_norm.weight.fill_(1.0)
                if hasattr(lyr.self_attn, "k_norm"):
                    lyr.self_attn.k_norm.weight.fill_(1.0)
            # Prompt token 7 activates coord 0 -> equal high logits on token 5 and stop token 31:
            model_rk.model.embed_tokens.weight[7, 0] = 6.0
            model_rk.lm_head.weight[5, 0] = 30.0
            model_rk.lm_head.weight[31, 0] = 30.0
            # Continuation token 5 activates coord 1 -> +coord 1 selects token 20, -coord 1 selects token 21:
            model_rk.model.embed_tokens.weight[5, 1] = 6.0
            model_rk.lm_head.weight[20, 1] = 40.0
            model_rk.lm_head.weight[21, 1] = -40.0
        eng_rk = _build_engine(model_rk, "Qwen/Qwen3-0.6B-Base", widen=0, dtype=torch.float32)

        # Find first master_seed where unperturbed lane 0 hits stop 31 and lane 1 hits continuation 5:
        chosen_seed: int | None = None
        for cand_seed in range(1, 256):
            probe = handle_worker_request(
                eng_rk,
                {
                    "op": "generate_deflated_siblings",
                    "qwen_turn": {
                        "prompt_token_ids": [2, 7],
                        "max_new_tokens": 2,
                        "temperature": 1.0,
                        "seed": cand_seed,
                        "stop_token_ids": [31],
                    },
                    "arm": "random",
                    "gamma": 0.0,
                    "k_siblings": 2,
                    "intervention_site": {"layer": 0, "stem_lo": 1, "stem_hi": 2, "hook_point": "resid_post"},
                },
            )
            e0 = probe["qwen_siblings"][0]["emitted_token_ids"]
            e1 = probe["qwen_siblings"][1]["emitted_token_ids"]
            if e0 == [31] and len(e1) == 2 and e1[0] == 5:
                chosen_seed = cand_seed
                break
        self.assertIsNotNone(chosen_seed, "expected a seed with lane 0 -> [31] and lane 1 -> [5, ...]")

        with tempfile.TemporaryDirectory() as td:
            # Also include a prior basis `.safetensors` whose rows are marked `rank_valid_mask=[False, False]`
            # and `retained_coords=[1]`: if `rank_valid_mask` were ignored on either prior rows or lane 0's
            # dropped stem, `sham_deflate` with `gamma=2.0` on `retained_coords=[1]` would reflect `+e_1` -> `-e_1`
            # and emit `[5, 21]` instead of `[5, 20]`!
            prior_st = Path(td) / "prior_invalid_ranks.safetensors"
            padded_prior = torch.zeros((2, 32), dtype=torch.float64)
            padded_prior[0, 1] = 1.0
            padded_prior[1, 1] = 1.0
            _, prior_sha = save_deflation_safetensors_with_metadata(
                prior_st,
                padded_prior,
                d_model=32,
                rank_valid_mask=[False, False],
                metadata={"canonical_model_family": "Qwen/Qwen3-0.6B-Base", "site": "0"},
            )

            common_rk_req = {
                "op": "generate_deflated_siblings",
                "qwen_turn": {
                    "prompt_token_ids": [2, 7],
                    "max_new_tokens": 2,
                    "temperature": 1.0,
                    "seed": chosen_seed,
                    "stop_token_ids": [31],
                },
                "gamma": 2.0,
                "k_siblings": 2,
                "intervention_site": {"layer": 0, "stem_lo": 1, "stem_hi": 2, "hook_point": "resid_post"},
                "whitener_ref": {
                    "safetensors_path": str(prior_st),
                    "sha256": prior_sha,
                    "retained_coords": [1],
                },
            }
            rk_def = handle_worker_request(eng_rk, {**common_rk_req, "arm": "deflated"})
            rk_sham = handle_worker_request(eng_rk, {**common_rk_req, "arm": "sham_deflate"})

            self.assertFalse(rk_def["rank_valid_mask"][0])
            self.assertEqual(rk_def["qwen_siblings"][0]["emitted_token_ids"], [31])
            self.assertEqual(rk_def["qwen_siblings"][1]["emitted_token_ids"], [5, 20])
            self.assertFalse(rk_sham["rank_valid_mask"][0])
            self.assertEqual(rk_sham["qwen_siblings"][0]["emitted_token_ids"], [31])
            self.assertEqual(rk_sham["qwen_siblings"][1]["emitted_token_ids"], [5, 20])

            # Non-zero intermediate rank drop (`rank_valid_mask[:2] == [True, False]` -> `r_eff == 1 < sib_k == 2`):
            # In 2-D `retained_coords=[1, 2]`, using `sib_k == 2` would build a full-rank 2-D projector that
            # zeroes out BOTH coords 1 & 2 completely (falling back to coord 0 -> token 9), whereas `r_eff == 1`
            # leaves the 1-D orthogonal complement in `span{e_1, e_2}` intact (selecting one of `{20, 21, 22, 23}`).
            with torch.no_grad():
                model_rk.model.embed_tokens.weight[5, 0] = 0.5
                model_rk.model.embed_tokens.weight[5, 1] = 8.0
                model_rk.model.embed_tokens.weight[5, 2] = 5.0
                model_rk.lm_head.weight[9, 0] = 10.0
                model_rk.lm_head.weight[22, 2] = 40.0
                model_rk.lm_head.weight[23, 2] = -40.0
            seed_tfc: int | None = None
            for cand_seed in range(1, 512):
                pr3 = handle_worker_request(
                    eng_rk,
                    {
                        "op": "generate_deflated_siblings",
                        "qwen_turn": {
                            "prompt_token_ids": [2, 7],
                            "max_new_tokens": 2,
                            "temperature": 1.0,
                            "seed": cand_seed,
                            "stop_token_ids": [31],
                        },
                        "arm": "random",
                        "gamma": 0.0,
                        "k_siblings": 3,
                        "intervention_site": {"layer": 0, "stem_lo": 1, "stem_hi": 2, "hook_point": "resid_post"},
                    },
                )
                s0, s1, s2 = [x["emitted_token_ids"] for x in pr3["qwen_siblings"]]
                if len(s0) == 2 and s0[0] == 5 and s1 == [31] and len(s2) == 2 and s2[0] == 5:
                    seed_tfc = cand_seed
                    break
            self.assertIsNotNone(seed_tfc)
            sham_3 = handle_worker_request(
                eng_rk,
                {
                    "op": "generate_deflated_siblings",
                    "qwen_turn": {
                        "prompt_token_ids": [2, 7],
                        "max_new_tokens": 2,
                        "temperature": 1.0,
                        "seed": seed_tfc,
                        "stop_token_ids": [31],
                    },
                    "arm": "sham_deflate",
                    "gamma": 1.0,
                    "k_siblings": 3,
                    "intervention_site": {"layer": 0, "stem_lo": 1, "stem_hi": 2, "hook_point": "resid_post"},
                    "whitener_ref": {
                        "safetensors_path": str(prior_st),
                        "sha256": prior_sha,
                        "retained_coords": [1, 2],
                    },
                },
            )
            self.assertEqual(sham_3["rank_valid_mask"][:2], [True, False])
            self.assertIn(sham_3["qwen_siblings"][2]["emitted_token_ids"][1], {20, 21, 22, 23})

    def test_sidecar_safetensors_omits_inline_floats_under_64kib_and_writes_g_pair_keys(self) -> None:
        torch.manual_seed(44)
        d_model = 512
        cfg = Qwen3_5TextConfig(
            vocab_size=64,
            hidden_size=d_model,
            intermediate_size=512,
            num_hidden_layers=4,
            num_attention_heads=8,
            num_key_value_heads=4,
            head_dim=64,
            linear_num_key_heads=4,
            linear_num_value_heads=4,
            linear_key_head_dim=64,
            linear_value_head_dim=64,
            linear_conv_kernel_dim=4,
        )
        model = Qwen3_5ForCausalLM(cfg).to(dtype=torch.bfloat16).eval()
        eng = _build_engine(model, "Qwen/Qwen3.5-0.8B-Base", widen=0)

        with tempfile.TemporaryDirectory() as td:
            sidecar_out = Path(td) / "siblings_sidecar.safetensors"
            req_base = {
                "op": "generate_deflated_siblings",
                "qwen_turn": {
                    "prompt_token_ids": [3, 5, 7, 9],
                    "max_new_tokens": 6,
                    "temperature": 0.9,
                    "seed": 424242,
                    "stop_token_ids": [63],
                    "capture_layers": [0, 1, 2],
                    "capture_residual": True,
                    "record_post_eos_final_forward": True,
                },
                "arm": "deflated",
                "k_siblings": 4,
                "include_unperturbed_reference": True,
                "gamma": 1.5,
                "intervention_site": {"layer": 1, "stem_lo": 0, "stem_hi": 4, "hook_point": "pre_mlp_normalized"},
            }
            # Control without sidecar carries multi-layer 512-dim inline float vectors (> 64 KiB):
            resp_inline = handle_worker_request(eng, req_base)
            inline_bytes = len(json.dumps(resp_inline).encode("utf-8"))
            self.assertGreater(inline_bytes, 65_536)

            # Witness with `sidecar_safetensors_out` omits inline float arrays (< 64 KiB JSON line):
            resp_sidecar = handle_worker_request(
                eng,
                {
                    **req_base,
                    "qwen_turn": {**req_base["qwen_turn"], "sidecar_safetensors_out": str(sidecar_out)},
                },
            )
            sidecar_json_bytes = len(json.dumps(resp_sidecar).encode("utf-8"))
            self.assertLess(sidecar_json_bytes, 65_536)
            self.assertTrue(sidecar_out.is_file())
            self.assertEqual(resp_sidecar["sidecar_safetensors_path"], str(sidecar_out.resolve()))
            self.assertEqual(len(resp_sidecar["sidecar_sha256"]), 64)

            diverged_pairs = [
                pw for pw in resp_sidecar["pairwise_cursors"] if pw["verdict"] == "diverged"
            ]
            self.assertGreaterEqual(len(diverged_pairs), 1)
            for pw in resp_sidecar["pairwise_cursors"]:
                cur = pw.get("pre_divergence_cursor") or {}
                self.assertFalse(cur.get("lane_a_layers"))
                self.assertFalse(cur.get("lane_b_layers"))
                for span_key in ("post_divergence_span", "post_divergence_span_b"):
                    sp = pw.get(span_key) or {}
                    self.assertFalse(sp.get("mean_feature_by_layer"))
                    self.assertFalse(sp.get("post_eos_final_layers"))

            sc_tensors = load_file(str(sidecar_out))
            measured = [p["pre_divergence_cursor"] for p in resp_inline["pairwise_cursors"]
                        if p.get("pre_divergence_cursor")]
            for layer in req_base["qwen_turn"]["capture_layers"]:
                for field, tensor in [("pre_mlp", "pre_divergence"), ("residual", "pre_divergence_residual"),
                                      ("post_mlp_residual", "pre_divergence_post_mlp_residual")]:
                    same_cursors = [p[lane][str(layer)][field] for p in measured
                                    for lane in ("lane_a_layers", "lane_b_layers")]
                    self.assertTrue(torch.equal(sc_tensors[f"{tensor}.{layer}"].float(),
                                                torch.tensor(same_cursors, dtype=torch.float32)),
                                    f"sidecar and inline mismatch for {field} at layer {layer}")
            self.assertIn("post_divergence_mean.1", sc_tensors)
            self.assertIn("sibling_pairs.post_pos_mean.1", sc_tensors)
            self.assertIn("sibling_pairs.post_neg_mean.1", sc_tensors)
            pos_1 = sc_tensors["sibling_pairs.post_pos_mean.1"]
            neg_1 = sc_tensors["sibling_pairs.post_neg_mean.1"]
            self.assertEqual(pos_1.ndim, 2)
            self.assertEqual(tuple(pos_1.shape), tuple(neg_1.shape))
            self.assertEqual(int(pos_1.shape[1]), d_model)
            self.assertGreaterEqual(int(pos_1.shape[0]), 1)
            self.assertTrue(bool(torch.isfinite(pos_1).all().item()))
            self.assertTrue(bool(torch.isfinite(neg_1).all().item()))

            # Verify the numerical fitter consumes the same G_pair covariance:
            g_pair, n_pairs = fit_sibling_pair_g_pair_whitener(sc_tensors, layer=1, d=d_model)
            self.assertIsNotNone(g_pair)
            assert g_pair is not None
            self.assertEqual(tuple(g_pair.shape), (d_model, d_model))
            self.assertEqual(n_pairs, int(pos_1.shape[0]))
            self.assertTrue(torch.allclose(g_pair, g_pair.T, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
