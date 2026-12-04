#!/usr/bin/env python3
"""Unit tests for R2-19 measured worker hello, shard_hash.rs parity, and atomic KV/bank rollback."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import shutil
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

import portia_qwen_stdio_worker as stdio_worker  # noqa: E402
from qwen_worker.engine import LiveQwen35Engine  # noqa: E402
from qwen_worker.protocol import handle_worker_request  # noqa: E402
from worker_common.checkpoint.digests import compute_installed_substrate  # noqa: E402
from worker_common.banks import LayerAttentionKind, widen_qwen_mlp_projections  # noqa: E402
from worker_common.checkpoint import (  # noqa: E402
    _parse_requested_family_hint,
    compute_config_json_sha256,
    compute_framed_tokenizer_sha256,
    compute_measured_worker_hello,
    compute_rust_parity_checkpoint_config_sha256,
)

_EXACT_MEASURED_HELLO_KEYS = frozenset(
    {
        "canonical_model_family",
        "config_sha256",
        "tokenizer_sha256",
        "compute_dtype",
        "rmsnorm_convention",
        "rms_norm_eps",
        "query_layout",
        "tie_word_embeddings",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "vocab_size",
        "mounted_banks_sha256",
        "eos_token_ids",
        "capabilities",
    }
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
    eng.d_model = int(model.config.hidden_size)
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
    eng._mounted_banks_sha256 = None
    eng.active_grammar = None
    eng._kv_slots = {}
    eng._active_kv_slot_id = "default"
    eng.runtime_provenance = {
        "requested_model": model_family,
        "resolved_model_family": None,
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


class TestQwenHelloAndAtomicSlots(unittest.TestCase):
    def test_interleaved_physical_banks_match_serial_grammar_captures_and_replayed_draws(self) -> None:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast
        from tests.wsm_deflation.test_reload_mux_and_rng_parity import (
            _build_engine, _build_planted_qwen3_model, _planted_slot,
        )

        alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
        backend = Tokenizer(models.BPE({char: i for i, char in enumerate(alphabet)}, []))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>")
        engine = _build_engine(_build_planted_qwen3_model(vocab_size=len(tokenizer)), widen=1)
        engine.tokenizer = tokenizer
        engine.cartridges["ModePayload:Read"] = {"0": [_planted_slot(64, out_coord=4, down_scale=8.0)]}
        hello = handle_worker_request(engine, {"op": "hello"})
        self.assertIn("isolated_kv_slots", hello["provenance"]["measured_hello"]["capabilities"])

        # The first bank's planted head selects row 9. The second bank's real SwiGLU edit
        # changes the logits to row 12 and the pre-MLP activation at the following layer.
        lanes = [("Base", "éx", 9), ("ModePayload:Read", "ÿy", 12)]
        def conversation(slot, bank, payload, expected_top):
            def call(op, **args):
                return handle_worker_request(engine, {"op": op, "kv_slot": slot, "bank": bank, **args})

            opened = call("prefill", text="P", reset_kv=True, capture_layers=[1], capture_residual=True)
            self.assertEqual(opened["top_token_ids"][0], expected_top)
            yield opened
            grammar = {"LarkGrammar": f"start: {json.dumps(payload, ensure_ascii=False)}"}
            pieces = []
            for tid in tokenizer.encode(payload, add_special_tokens=False):
                sampled = call("sample_token", phase="PayloadBody", grammar_spec=grammar)
                self.assertEqual(sampled["token_id"], tid)
                pieces.append(sampled["token_piece"])
                yield sampled
                yield call("consume_token", token_id=tid, capture_layers=[1], capture_residual=True)
                grammar = None
            self.assertEqual(pieces[0], "")
            self.assertEqual("".join(pieces), payload)

        serial = [list(conversation("default", *spec)) for spec in lanes]
        self.assertNotEqual(serial[0][0]["captured_layers"], serial[1][0]["captured_layers"])
        shared = [conversation(f"tree.{i}", *spec) for i, spec in enumerate(lanes)]
        for i, replies in enumerate(zip(*shared, strict=True)):
            self.assertEqual(list(replies), [run[i] for run in serial])

        args = {"bank": "ModePayload:Read", "phase": "PlanBody", "temperature": 1, "seed": 612,
                "allowed_token_ids": list(range(24, 40))}
        def draw(slot):
            reply = handle_worker_request(engine, {"op": "sample_token", "kv_slot": slot, **args})
            handle_worker_request(engine, {"op": "consume_token", "kv_slot": slot, "bank": args["bank"],
                                           "token_id": reply["token_id"]})
            return reply["token_id"]

        # Fork the Base tip and independently replay it. Switching to the new bank on
        # the first sample refreshes the mutable last BPE on all three cursors.
        self.assertTrue(engine.clone_kv_slot("tree.0", "fork"))
        prefix = list(engine._kv_slots["tree.0"].session_token_ids)
        handle_worker_request(engine, {"op": "prefill", "kv_slot": "replay", "bank": "Base",
                                       "reset_kv": True, "token_batches": [prefix]})
        process_rng = torch.get_rng_state()
        expected = [draw("tree.0") for _ in range(6)]
        for token in expected:
            draw("tree.1")
            self.assertEqual(draw("replay"), token)
            self.assertEqual(draw("fork"), token)
        self.assertTrue(torch.equal(torch.get_rng_state(), process_rng))

        # A dropped then rebuilt slot and a reset then rebuilt slot recover the same stream.
        self.assertTrue(engine.drop_kv_slot("replay"))
        for slot in ("replay", "fork"):
            handle_worker_request(engine, {"op": "reset_session", "kv_slot": slot})
            handle_worker_request(engine, {"op": "prefill", "kv_slot": slot, "bank": "Base",
                                           "token_batches": [[t] for t in prefix]})
            self.assertEqual([draw(slot) for _ in expected], expected)

        args["seed"] += 1
        handle_worker_request(engine, {"op": "prefill", "kv_slot": "fork", "bank": "Base",
                                       "reset_kv": True, "token_batches": [prefix]})
        self.assertNotEqual([draw("fork") for _ in expected], expected)
        del args["seed"]
        state = torch.get_rng_state()
        try:
            draw("fork")
            self.assertFalse(torch.equal(state, torch.get_rng_state()))
        finally:
            torch.set_rng_state(state)

    def test_custom_qwen3_reports_physical_thinking_controls_with_native_eos(self) -> None:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast

        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {"PORTIA_DEVICE": "cpu", "PORTIA_DTYPE": "bfloat16"}):
            checkpoint = Path(td) / "models--research--custom-qwen/snapshots/tiny"
            cfg = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                              num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                              head_dim=8, eos_token_id=20)
            Qwen3ForCausalLM(cfg).save_pretrained(checkpoint)
            for role_open in ("<|im_start|>", "<other_role>"):
                with self.subTest(role_open=role_open):
                    pieces = [f"word{i}" for i in range(20)] + ["<custom_eos>", "<think>", role_open, "<|im_end|>", "</think>"]
                    backend = Tokenizer(models.WordLevel({piece: i for i, piece in enumerate(pieces)}, unk_token="word0"))
                    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
                    backend.decoder = decoders.ByteLevel()
                    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="word0",
                                                       eos_token="<custom_eos>", additional_special_tokens=pieces[21:])
                    tokenizer.save_pretrained(checkpoint)
                    engine = LiveQwen35Engine(str(checkpoint), "none", model_family="research/custom-qwen")
                    try:
                        provenance = handle_worker_request(engine, {"op": "hello"})["provenance"]
                        self.assertEqual(provenance["resolved_model_family"], "research/custom-qwen")
                        if role_open == "<|im_start|>":
                            self.assertEqual(provenance["qwen_thinking_tokens"],
                                             {"endoftext": 20, "im_start": 22, "im_end": 23, "think_close": 24})
                        else:
                            self.assertNotIn("qwen_thinking_tokens", provenance)
                            self.assertEqual(engine.prefill("Base", text="word1"), [1])
                    finally:
                        engine.close()

    def test_installed_substrate_metadata_is_opt_in_and_pinned_across_slots(self) -> None:
        from tests.circuit_gpu_fitter.test_stage_forward import write_sql_checkpoint

        with tempfile.TemporaryDirectory() as td:
            checkpoint = Path(td) / "models--Qwen--Qwen3.5-0.8B/snapshots/tiny-stage-fixture"
            write_sql_checkpoint(checkpoint)
            expected = compute_installed_substrate(checkpoint)
            with patch.dict(os.environ, {"PORTIA_DEVICE": "cpu", "PORTIA_DTYPE": "bfloat16"}), patch(
                "qwen_worker.engine.compute_installed_substrate", wraps=compute_installed_substrate
            ) as measure:
                engine = LiveQwen35Engine(str(checkpoint), "none", model_family="Qwen/Qwen3.5-0.8B")
                self.addCleanup(engine.close)
                bare = handle_worker_request(engine, {"op": "runtime_metadata"})
                self.assertEqual(set(bare), {
                    "status", "worker_pid", "executable_ready", "provenance", "available_banks", "frontier_max_batch_size",
                })
                self.assertEqual(bare["worker_pid"], os.getpid())
                self.assertEqual(bare["provenance"]["checkpoint_load_count"], 1)
                self.assertEqual(bare["frontier_max_batch_size"], 8)
                self.assertRegex(bare["provenance"]["numerical_backend_sha256"], r"^[0-9a-f]{64}$")
                self.assertEqual(bare, handle_worker_request(engine, {"op": "hello"}))
                self.assertEqual(bare, handle_worker_request(engine, {"op": "runtime_metadata", "include_installed_substrate": False}))
                with self.assertRaisesRegex(ValueError, "must be a boolean"):
                    handle_worker_request(engine, {"op": "runtime_metadata", "include_installed_substrate": "true"})
                measure.assert_not_called()

                request = {"op": "runtime_metadata", "include_installed_substrate": True}
                first = handle_worker_request(engine, request)
                self.assertEqual(first, {**bare, "installed_substrate": expected})
                first["installed_substrate"]["files"].clear()
                handle_worker_request(engine, {"op": "reset_session", "kv_slot": "other"})
                self.assertEqual(handle_worker_request(engine, request)["installed_substrate"], expected)
                measure.assert_called_once_with(checkpoint.resolve())

                shard = checkpoint / "model.safetensors"
                replacement = checkpoint / "replacement"
                shutil.copyfile(shard, replacement)
                with replacement.open("r+b") as stream:
                    stream.seek(-1, os.SEEK_END)
                    byte = stream.read(1)[0]
                    stream.seek(-1, os.SEEK_END)
                    stream.write(bytes([byte ^ 1]))
                replacement.replace(shard)
                with self.assertRaisesRegex(ValueError, "differ from the loaded substrate"):
                    handle_worker_request(engine, request)
                self.assertEqual(bare, handle_worker_request(engine, {"op": "runtime_metadata"}))
                measure.assert_called_once_with(checkpoint.resolve())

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

            h_tok = hashlib.sha256()
            for rel, raw in (("tokenizer.json", tok_bytes), ("tokenizer_config.json", tok_cfg_bytes)):
                h_tok.update(rel.encode("utf-8"))
                h_tok.update(b"\0")
                h_tok.update(raw)
                h_tok.update(b"\0")
            self.assertEqual(compute_framed_tokenizer_sha256(ckpt), h_tok.hexdigest())
            template = b"{{ messages[0].content }}"
            (ckpt / "chat_template.jinja").write_bytes(template)
            h_tok.update(b"chat_template.jinja\0" + template + b"\0")
            self.assertEqual(compute_framed_tokenizer_sha256(ckpt), h_tok.hexdigest())
            named_dir = ckpt / "chat_templates"
            named_dir.mkdir()
            for name in ("tools.jinja", "default.jinja"):
                (named_dir / name).write_bytes(template)
            for name in ("default.jinja", "tools.jinja"):
                h_tok.update(f"chat_templates/{name}".encode() + b"\0" + template + b"\0")
            self.assertEqual(compute_framed_tokenizer_sha256(ckpt), h_tok.hexdigest())

            compat_sha = compute_rust_parity_checkpoint_config_sha256(ckpt)
            self.assertEqual(len(compat_sha), 64)

    def test_family_aliases_and_strict_scale_rejection(self) -> None:
        self.assertEqual(LayerAttentionKind.GATED_DELTANET.value, "gated_delta_net")
        for alias in (
            "inkling",
            "inkling2",
            "inkling_2_mini",
            "inkling2_mini",
            "thinkingmachines/inkling2_mini",
        ):
            self.assertEqual(_parse_requested_family_hint(alias), "thinkingmachines/Inkling-2-Mini")
        for invalid in ("Qwen/Qwen3-0.8B", "Qwen/Qwen3.5-0.6B", "0.6b-base", "1.7b"):
            with self.assertRaises(ValueError):
                _parse_requested_family_hint(invalid)

    def test_measured_worker_hello_exact_rust_fields_nonempty_shas_and_family_conflict(self) -> None:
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
        self.assertTrue(set(hello_q3.keys()).issubset(_EXACT_MEASURED_HELLO_KEYS))
        self.assertNotIn("output_head_binding", hello_q3)
        self.assertNotIn("layer_attention_kinds", hello_q3)
        self.assertNotIn("extended_intermediate_size", hello_q3)
        self.assertEqual(len(hello_q3["config_sha256"]), 64)
        self.assertEqual(len(hello_q3["tokenizer_sha256"]), 64)
        self.assertEqual(hello_q3["rmsnorm_convention"], "direct_weight")
        self.assertEqual(hello_q3["query_layout"], "plain")
        self.assertTrue(hello_q3["tie_word_embeddings"])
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
        self.assertEqual(set(meta_resp.keys()), {
            "status", "worker_pid", "executable_ready", "provenance", "available_banks", "frontier_max_batch_size",
        })
        self.assertEqual(meta_resp["worker_pid"], os.getpid())
        self.assertEqual(meta_resp["frontier_max_batch_size"], 8)
        self.assertNotIn("measured_hello", meta_resp)
        self.assertTrue(meta_resp["executable_ready"])
        hello_35 = meta_resp["provenance"]["measured_hello"]
        self.assertIn("frontier_slot_batch", hello_35["capabilities"])
        self.assertTrue(set(hello_35.keys()).issubset(_EXACT_MEASURED_HELLO_KEYS))
        self.assertEqual(len(hello_35["config_sha256"]), 64)
        self.assertEqual(len(hello_35["tokenizer_sha256"]), 64)
        self.assertEqual(hello_35["rmsnorm_convention"], "one_plus_offset")
        self.assertEqual(hello_35["query_layout"], "interleaved_output_gate")

    def test_atomic_clone_kv_slot_missing_src_preserves_dst_and_staged_mount_bank_rollback(self) -> None:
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
        dst_logits_before = eng._kv_slots["dst"].last_logits.detach().clone()

        # S4-1: Missing source slot MUST NOT wipe existing `dst` or insert orphaned `unborn_dst`!
        miss_resp = handle_worker_request(
            eng, {"op": "clone_kv_slot", "src_kv_slot": "missing_ghost", "dst_kv_slot": "dst"}
        )
        self.assertEqual(
            miss_resp,
            {
                "status": "kv_slot_cloned",
                "src_kv_slot": "missing_ghost",
                "dst_kv_slot": "dst",
                "existed": False,
                "reprefilled": False,
                "seq_len": 0,
            },
        )
        self.assertEqual(eng._kv_slots["dst"].session_token_ids, dst_tokens_before)
        self.assertTrue(torch.equal(eng._kv_slots["dst"].last_logits, dst_logits_before))

        miss_unborn = handle_worker_request(
            eng, {"op": "clone_kv_slot", "src_kv_slot": "missing_ghost", "dst_kv_slot": "unborn_dst"}
        )
        self.assertFalse(miss_unborn["existed"])
        self.assertNotIn("unborn_dst", eng._kv_slots)

        with patch("qwen_worker.engine._clone_past_key_values", side_effect=RuntimeError("OOM mid-clone")):
            with self.assertRaisesRegex(RuntimeError, "OOM mid-clone"):
                eng.clone_kv_slot("src", "dst")
        self.assertEqual(eng._kv_slots["dst"].session_token_ids, dst_tokens_before)
        self.assertEqual(eng._kv_slots["src"].session_token_ids, [5, 6, 7])

        # Verify reprefill_spans + dst_role_bank clone_kv_slot support:
        rep_resp = handle_worker_request(
            eng,
            {
                "op": "clone_kv_slot",
                "src_kv_slot": "src",
                "dst_kv_slot": "dst_rep",
                "dst_role_bank": "ExoRole:reviewer",
                "reprefill_spans": [{"bank": "Base", "token_ids": [5, 6, 7, 8]}],
            },
        )
        self.assertEqual(
            rep_resp,
            {
                "status": "kv_slot_cloned",
                "src_kv_slot": "src",
                "dst_kv_slot": "dst_rep",
                "existed": True,
                "reprefilled": True,
                "seq_len": 4,
            },
        )

        # Stage a valid bank first, then attempt to mount a malformed 2-layer bank that fails on layer 1:
        good_entry = {
            "slot_lo": 64,
            "slot_hi": 65,
            "w_gate": [[1.0] * 32],
            "w_up": [[2.0] * 32],
            "w_down": [[0.5] for _ in range(32)],
        }
        valid_bank = "OrientTrunk"
        malformed_bank = "ModePayload:Read"
        copy_fault_bank = "ModePayload:Write"
        eng.cartridges[valid_bank] = {"0": [good_entry]}
        eng.modified_layers = {0, 1}
        eng._mount_bank(valid_bank)
        self.assertEqual(eng.active_bank, valid_bank)
        layer0_gate_good = model.model.layers[0].mlp.gate_proj.weight[64:65].detach().clone()

        bad_entry_layer1 = {
            "slot_lo": 64,
            "slot_hi": 66,
            "w_gate": [[9.0] * 32],
            "w_up": [[9.0] * 32],
            "w_down": [[9.0] for _ in range(32)],
        }
        eng.cartridges[malformed_bank] = {"0": [{**good_entry, "w_gate": [[-7.0] * 32]}], "1": [bad_entry_layer1]}
        with self.assertRaisesRegex(ValueError, r"Staged w_gate shape \(1, 32\) != expected \(2, 32\)"):
            eng._mount_bank(malformed_bank)
        self.assertFalse(eng._worker_poisoned)
        self.assertTrue(torch.equal(model.model.layers[0].mlp.gate_proj.weight[64:65], layer0_gate_good))

        eng.cartridges[copy_fault_bank] = {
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
                eng._mount_bank(copy_fault_bank)
        self.assertFalse(eng._worker_poisoned)
        self.assertEqual(eng.active_bank, "Uninitialized")
        self.assertTrue(torch.equal(model.model.layers[0].mlp.gate_proj.weight[64:65], layer0_gate_good))
        eng._mount_bank(valid_bank)
        self.assertEqual(eng.active_bank, valid_bank)

        input_lines = [
            {"op": "prefill", "bank": malformed_bank, "text": "first"},
            {"op": "runtime_metadata"},
            {"op": "prefill", "bank": copy_fault_bank, "text": "second"},
            {"op": "runtime_metadata"},
        ]
        stdout = io.StringIO()
        with (
            patch.object(stdio_worker, "LiveQwen35Engine", return_value=eng),
            patch.object(sys, "argv", ["portia_qwen_stdio_worker.py"]),
            patch.object(sys, "stdin", io.StringIO("\n".join(map(json.dumps, input_lines)))),
            patch.object(sys, "stdout", stdout),
            patch.object(eng, "close"),
            patch.object(eng, "_copy_slot_entries", side_effect=_fail_on_layer1),
            patch("qwen_worker.mlp_banks.restore_qwen_mlp_tail_slices", side_effect=RuntimeError("rollback fault")),
        ):
            self.assertEqual(stdio_worker.main(), 0)
        ordinary, ready, fatal, unhealthy = map(json.loads, stdout.getvalue().splitlines())
        self.assertEqual(ordinary["status"], "error")
        self.assertEqual(ordinary["error_kind"], "request_error")
        self.assertIn("Staged w_gate shape", ordinary["message"])
        self.assertTrue(ready["executable_ready"])
        self.assertEqual(fatal["status"], "error")
        self.assertEqual(fatal["error_kind"], "worker_poisoned")
        self.assertTrue(fatal["message"].startswith("worker_poisoned:"))
        self.assertIn("rollback fault", fatal["message"])
        self.assertFalse(unhealthy["executable_ready"])
        self.assertTrue(eng._worker_poisoned)
        meta_poisoned = handle_worker_request(eng, {"op": "runtime_metadata"})
        self.assertFalse(meta_poisoned["executable_ready"])
        with self.assertRaisesRegex(RuntimeError, "worker_poisoned"):
            handle_worker_request(eng, {"op": "reset_session"})

    def test_inkling_measured_hello_reload_executable_ready_and_strict_clone(self) -> None:
        try:
            from inkling_worker.engine import LiveInkling2LoopEngine, handle_inkling_worker_request
            from inkling_worker.self_test import build_miniature_inkling_components
        except ImportError:
            self.skipTest("inkling_worker dependencies not installed in this Python environment")

        model, hf_tok, ll_tok = build_miniature_inkling_components(seed=17, vocab_full=False, build_ll_tok=True)
        with tempfile.TemporaryDirectory() as td:
            eng = LiveInkling2LoopEngine.from_model_and_tokenizer(
                model,
                hf_tok,
                ll_tokenizer=ll_tok,
                use_compile=False,
                allow_unpatched_exo_isa=True,
                blob_dir=Path(td) / "blobs",
            )
            meta = handle_inkling_worker_request(eng, {"op": "runtime_metadata"})
            self.assertEqual(set(meta.keys()), {"status", "executable_ready", "provenance", "available_banks"})
            self.assertNotIn("measured_hello", meta)
            self.assertTrue(meta["executable_ready"])
            hello = meta["provenance"]["measured_hello"]
            self.assertTrue(set(hello.keys()).issubset(_EXACT_MEASURED_HELLO_KEYS))
            self.assertEqual(hello["canonical_model_family"], "thinkingmachines/Inkling-2-Mini")
            self.assertEqual(len(hello["config_sha256"]), 64)
            self.assertEqual(len(hello["tokenizer_sha256"]), 64)
            self.assertEqual(hello["intermediate_size"], 32)
            self.assertNotIn("mounted_banks_sha256", hello)

            # Lying model_family on Inkling must fail closed when allow_cartridge_model_mismatch=False:
            with self.assertRaisesRegex(ValueError, "ModelFamilyConflict"):
                LiveInkling2LoopEngine.from_model_and_tokenizer(
                    model,
                    hf_tok,
                    ll_tokenizer=ll_tok,
                    model_family="Qwen/Qwen3-0.6B-Base",
                    use_compile=False,
                    allow_unpatched_exo_isa=True,
                    blob_dir=Path(td) / "blobs_bad",
                )

            # Reloading a valid Inkling cartridge updates mounted_banks_sha256 and keeps executable_ready=True:
            cart_bundle = {
                "model_id": "thinkingmachines/Inkling-2-Mini",
                "base_intermediate_size": 32,
                "widened_slots": 2,
                "banks": {
                    "OrientTrunk": {
                        "17@2": [
                            {
                                "slot_lo": 32,
                                "slot_hi": 33,
                                "w_gate": [[0.1] * 64],
                                "w_up": [[0.2] * 64],
                                "w_down": [[0.1] for _ in range(64)],
                                "post_conv_calibrated": True,
                            }
                        ]
                    }
                },
            }
            c_sha, _ = eng.blob_store.put_bytes(json.dumps(cart_bundle).encode("utf-8"))
            reload_meta = handle_inkling_worker_request(
                eng, {"op": "reload_cartridge_bundle", "cartridge_blob_sha256": c_sha}
            )
            self.assertTrue(reload_meta["executable_ready"])
            self.assertEqual(reload_meta["provenance"]["measured_hello"]["mounted_banks_sha256"], c_sha)

            # Unmounting via None clears mounted_banks_sha256 and keeps executable_ready=True:
            unmount_meta = handle_inkling_worker_request(
                eng, {"op": "reload_cartridge_bundle", "cartridge_blob_sha256": None}
            )
            self.assertTrue(unmount_meta["executable_ready"])
            self.assertNotIn("mounted_banks_sha256", unmount_meta["provenance"]["measured_hello"])

            # S4-1 & S4-2: Missing src slot preserves existing dst and omits extra `kv_slot` key:
            handle_inkling_worker_request(
                eng,
                {"op": "prefill", "kv_slot": "dst_live", "bank": "Base", "token_batches": [[5, 6]], "reset_kv": True},
            )
            miss_clone = handle_inkling_worker_request(
                eng, {"op": "clone_kv_slot", "src_kv_slot": "ghost_src", "dst_kv_slot": "dst_live"}
            )
            self.assertEqual(
                miss_clone,
                {
                    "status": "kv_slot_cloned",
                    "src_kv_slot": "ghost_src",
                    "dst_kv_slot": "dst_live",
                    "existed": False,
                    "reprefilled": False,
                    "seq_len": 0,
                },
            )
            self.assertEqual(eng._kv_slots["dst_live"].session_token_ids, [5, 6])


if __name__ == "__main__":
    unittest.main()
