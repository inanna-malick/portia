#!/usr/bin/env python3
"""Unit tests for R2-19 measured worker hello, shard_hash.rs parity, and atomic KV/bank rollback."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3_5ForCausalLM, Qwen3_5TextConfig

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from qwen_worker.engine import LiveQwen35Engine  # noqa: E402
from qwen_worker.protocol import handle_worker_request  # noqa: E402
from worker_common.banks import widen_qwen_mlp_projections  # noqa: E402
from worker_common.checkpoint import (  # noqa: E402
    compute_config_json_sha256,
    compute_framed_tokenizer_sha256,
    compute_measured_worker_hello,
    compute_rust_parity_checkpoint_config_sha256,
)


class _DummyTokenizer:
    eos_token_id = 151645

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return [10 + (b % 50) for b in text.encode("utf-8")] or [10]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        _ = skip_special_tokens
        return "".join(chr(65 + (int(i) % 26)) for i in ids)


def _make_mock_engine(model: torch.nn.Module, model_family: str) -> LiveQwen35Engine:
    eng = object.__new__(LiveQwen35Engine)
    eng.torch = torch
    eng.model_family = model_family
    eng.requested_model = model_family
    eng.resolved_model = model_family
    eng.checkpoint_revision = None
    eng.tokenizer = _DummyTokenizer()
    eng.model = model
    eng.device = torch.device("cpu")
    eng.load_dtype = torch.bfloat16
    layers = model.model.layers
    eng.base_intermediate_size = int(layers[0].mlp.gate_proj.weight.shape[0])
    eng.extended_intermediate_size = widen_qwen_mlp_projections(
        layers, eng.base_intermediate_size, 4, torch_mod=torch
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
        "requested_model_id": model_family,
        "resolved_model_id": model_family,
        "resolved_local_path": None,
        "checkpoint_revision": None,
        "tokenizer_source": model_family,
    }
    eng.ensure_measured_hello()
    return eng


class TestQwenHelloAndAtomicSlots(unittest.TestCase):
    def test_shard_hash_parity_and_framed_tokenizer_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td)
            cfg_bytes = b'{"model_type":"qwen3","hidden_size":32}'
            tok_bytes = b'{"version":"1.0"}'
            tok_cfg_bytes = b'{"eos_token":"<|im_end|>"}'
            (ckpt / "config.json").write_bytes(cfg_bytes)
            (ckpt / "tokenizer.json").write_bytes(tok_bytes)
            (ckpt / "tokenizer_config.json").write_bytes(tok_cfg_bytes)
            save_file({"model.embed_tokens.weight": torch.ones((8, 4), dtype=torch.bfloat16)}, str(ckpt / "model.safetensors"))

            self.assertEqual(compute_config_json_sha256(ckpt), hashlib.sha256(cfg_bytes).hexdigest())

            # Framed tokenizer hash (`shard_hash.rs` parity: `<filename>\0<raw_bytes>\0`):
            h_tok = hashlib.sha256()
            for rel, raw in (("tokenizer.json", tok_bytes), ("tokenizer_config.json", tok_cfg_bytes)):
                h_tok.update(rel.encode("utf-8"))
                h_tok.update(b"\0")
                h_tok.update(raw)
                h_tok.update(b"\0")
            self.assertEqual(compute_framed_tokenizer_sha256(ckpt), h_tok.hexdigest())

            compat_sha = compute_rust_parity_checkpoint_config_sha256(ckpt)
            self.assertEqual(len(compat_sha), 64)

    def test_measured_worker_hello_detects_qwen3_vs_qwen35_and_rejects_family_conflict(self) -> None:
        q3_cfg = Qwen3Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            tie_word_embeddings=True,
            eos_token_id=151643,
        )
        q3_model = Qwen3ForCausalLM(q3_cfg).to(dtype=torch.bfloat16)
        hello_q3, _ = compute_measured_worker_hello(
            model=q3_model,
            tokenizer=_DummyTokenizer(),
            explicit_model_family="Qwen/Qwen3-0.6B-Base",
            requested_model="Qwen/Qwen3-0.6B-Base",
            load_dtype=torch.bfloat16,
        )
        self.assertEqual(hello_q3["rmsnorm_convention"], "direct_weight")
        self.assertEqual(hello_q3["query_layout"], "plain")
        self.assertEqual(hello_q3["output_head_binding"], "tied_to_embed")
        self.assertEqual(hello_q3["layer_attention_kinds"], ["full_gqa"] * 4)
        self.assertIn(151643, hello_q3["eos_token_ids"])

        # Lying --model-family (claiming Qwen3.5 when loaded weights are Qwen3) MUST fail closed:
        with self.assertRaisesRegex(ValueError, "ModelFamilyConflict"):
            compute_measured_worker_hello(
                model=q3_model,
                tokenizer=_DummyTokenizer(),
                explicit_model_family="Qwen/Qwen3.5-0.8B-Base",
                requested_model="Qwen/Qwen3-0.6B-Base",
            )

        q35_cfg = Qwen3_5TextConfig(
            vocab_size=256,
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
        q35_model = Qwen3_5ForCausalLM(q35_cfg).to(dtype=torch.bfloat16)
        eng35 = _make_mock_engine(q35_model, "0.8b-base")
        meta_resp = handle_worker_request(eng35, {"op": "runtime_metadata"})
        self.assertTrue(meta_resp["executable_ready"])
        hello_35 = meta_resp["provenance"]["measured_hello"]
        self.assertEqual(hello_35["rmsnorm_convention"], "one_plus_offset")
        self.assertEqual(hello_35["query_layout"], "interleaved_output_gate")
        self.assertIn("gated_deltanet", hello_35["layer_attention_kinds"])

    def test_atomic_clone_kv_slot_and_staged_mount_bank_rollback_and_poisoning(self) -> None:
        q3_cfg = Qwen3Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        )
        model = Qwen3ForCausalLM(q3_cfg).to(dtype=torch.bfloat16)
        eng = _make_mock_engine(model, "Qwen/Qwen3-0.6B")

        # Populate source slot and existing destination slot:
        eng.select_kv_slot("src")
        eng.prefill("Base", "HarnessPen", "", reset_kv=True, token_batches=[[5, 6, 7]])
        eng.select_kv_slot("dst")
        eng.prefill("Base", "HarnessPen", "", reset_kv=True, token_batches=[[11, 12]])
        dst_tokens_before = list(eng._kv_slots["dst"].session_token_ids)

        with patch("qwen_worker.engine._clone_past_key_values", side_effect=RuntimeError("OOM mid-clone")):
            with self.assertRaisesRegex(RuntimeError, "OOM mid-clone"):
                eng.clone_kv_slot("src", "dst")
        # Destination slot must remain completely untouched after failed clone:
        self.assertEqual(eng._kv_slots["dst"].session_token_ids, dst_tokens_before)
        self.assertEqual(eng._kv_slots["src"].session_token_ids, [5, 6, 7])

        # Stage a valid bank first, then attempt to mount a malformed 2-layer bank that fails on layer 1:
        good_entry = {
            "slot_lo": 64,
            "slot_hi": 65,
            "w_gate": [[1.0] * 32],
            "w_up": [[2.0] * 32],
            "w_down": [[0.5] for _ in range(32)],
        }
        eng.cartridges["GoodBank"] = {"0": [good_entry]}
        eng.modified_layers = {0, 1}
        eng._mount_bank("GoodBank")
        self.assertEqual(eng.active_bank, "GoodBank")
        layer0_gate_good = model.model.layers[0].mlp.gate_proj.weight[64:65].detach().clone()

        bad_entry_layer1 = {
            "slot_lo": 64,
            "slot_hi": 66,  # Claims 2 rows, supplies 1 row -> fails during pre-commit staging
            "w_gate": [[9.0] * 32],
            "w_up": [[9.0] * 32],
            "w_down": [[9.0] for _ in range(32)],
        }
        eng.cartridges["BadBank"] = {"0": [{**good_entry, "w_gate": [[-7.0] * 32]}], "1": [bad_entry_layer1]}
        with self.assertRaises(ValueError):
            eng._mount_bank("BadBank")
        # Layer 0 physical weights must remain intact on staging failure:
        self.assertFalse(eng._worker_poisoned)
        self.assertTrue(torch.equal(model.model.layers[0].mlp.gate_proj.weight[64:65], layer0_gate_good))

        # Now simulate an in-place copy failure AFTER layer 0 mutated, verifying slice rollback:
        eng.cartridges["CopyFailBank"] = {
            "0": [{**good_entry, "w_gate": [[-5.0] * 32]}],
            "1": [good_entry],
        }
        orig_copy = eng._copy_slot_entries

        def _fail_on_layer1(l_idx: int, entries: object) -> None:
            if int(l_idx) == 1:
                raise RuntimeError("GPU copy fault on layer 1")
            orig_copy(l_idx, entries)

        with patch.object(eng, "_copy_slot_entries", side_effect=_fail_on_layer1):
            with self.assertRaisesRegex(RuntimeError, "GPU copy fault on layer 1"):
                eng._mount_bank("CopyFailBank")
        # Rollback restored physical weights on layer 0 and marked active_bank Uninitialized so GoodBank can re-mount cleanly:
        self.assertFalse(eng._worker_poisoned)
        self.assertEqual(eng.active_bank, "Uninitialized")
        self.assertTrue(torch.equal(model.model.layers[0].mlp.gate_proj.weight[64:65], layer0_gate_good))
        eng._mount_bank("GoodBank")
        self.assertEqual(eng.active_bank, "GoodBank")

        # Finally, if rollback ITSELF fails, worker must latch _worker_poisoned and executable_ready=False:
        with (
            patch.object(eng, "_copy_slot_entries", side_effect=_fail_on_layer1),
            patch("qwen_worker.mlp_banks.restore_qwen_mlp_tail_slices", side_effect=RuntimeError("rollback fault")),
        ):
            with self.assertRaisesRegex(RuntimeError, "Worker poisoned"):
                eng._mount_bank("CopyFailBank")
        self.assertTrue(eng._worker_poisoned)
        meta_poisoned = handle_worker_request(eng, {"op": "runtime_metadata"})
        self.assertFalse(meta_poisoned["executable_ready"])
        with self.assertRaisesRegex(RuntimeError, "worker_poisoned"):
            handle_worker_request(eng, {"op": "reset_session"})


if __name__ == "__main__":
    unittest.main()
