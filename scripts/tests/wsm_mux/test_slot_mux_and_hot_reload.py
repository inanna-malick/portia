#!/usr/bin/env python3
"""Brick 2E1 `[control]` vs `[witness]` tests for Qwen worker slot mux invalidation on
ordinary writes, post-`reload_cartridge` empty-KV prefix rehydration, and hardware
`native_bf16_supported` reporting in `inspect_bf16_forward_qwen`."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
from typing import Any
import unittest
from unittest import mock

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3_5ForCausalLM, Qwen3_5TextConfig

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from qwen_worker import siblings as qwen_siblings  # noqa: E402
from qwen_worker.engine import LiveQwen35Engine  # noqa: E402
from qwen_worker.protocol import handle_worker_request  # noqa: E402
from qwen_worker.siblings import generate_raw_tokens_qwen, inspect_bf16_forward_qwen  # noqa: E402
from worker_common.banks import widen_qwen_mlp_projections  # noqa: E402

VOCAB_TINY: int = 128
TOK_IM_START: int = 10
TOK_ASSISTANT: int = 11
TOK_IM_END: int = 12
TOK_PREFIX_SIGNAL: int = 15
TOK_QUERY_SUFFIX: int = 16

TOK_EMIT_BASE: int = 20
TOK_EMIT_ORIENT: int = 21
TOK_EMIT_SUFFIX_ONLY: int = 22
TOK_EMIT_PREFIX_CARRIED: int = 23


class _TinyTok:
    eos_token_id = 31

    def __init__(self, size: int = VOCAB_TINY):
        self.size = size

    def __len__(self) -> int:
        return self.size

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return [2 + (b % 8) for b in text.encode("utf-8")] or [2]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        _ = skip_special_tokens
        return " ".join(f"t{int(i)}" for i in ids)


class _FakeCudaDevice:
    type = "cuda"

    def __str__(self) -> str:
        return "cuda:0"


def _build_engine(
    model: torch.nn.Module,
    family: str = "Qwen/Qwen3-0.6B-Base",
    widen: int = 0,
    dtype: torch.dtype = torch.bfloat16,
    device: Any = None,
) -> LiveQwen35Engine:
    dev = torch.device("cpu") if device is None else device
    eng = object.__new__(LiveQwen35Engine)
    eng.torch = torch
    eng.model_family = family
    eng.requested_model = family
    eng.resolved_model = family
    eng.checkpoint_revision = None
    eng.model = model
    cfg = getattr(model.config, "text_config", None) or model.config
    eng.tokenizer = _TinyTok(cfg.vocab_size)
    eng.d_model = int(cfg.hidden_size)
    eng.device = dev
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
        "device": str(dev),
        "dtype": str(dtype),
    }
    eng.ensure_measured_hello()
    return eng


def _unit_vec(d: int, idx: int, scale: float) -> list[float]:
    return [float(scale) if i == idx else 0.0 for i in range(d)]


def _chatml_mux_spec(bank_name: str = "OrientTrunk", vocab_size: int = VOCAB_TINY) -> dict[str, Any]:
    """3-state mux:
    - state 0 (`Base`): `TOK_IM_START (10)` -> state 2; others stay 0
    - state 2 (`Base`): `TOK_ASSISTANT (11)` -> state 1 (latch!); `TOK_IM_START` -> 2; others -> 0
    - state 1 (`OrientTrunk`): `TOK_IM_END (12)` -> state 0; `TOK_IM_START` -> 2; others stay 1"""
    return {
        "bank_names": [bank_name],
        "num_states": 3,
        "num_token_classes": 4,
        "vocab_size": vocab_size,
        "sparse_token_classes": {
            str(TOK_IM_START): 1,
            str(TOK_ASSISTANT): 2,
            str(TOK_IM_END): 3,
        },
        "transition_table": [
            [0, 2, 0, 0],
            [1, 2, 1, 0],
            [0, 2, 1, 0],
        ],
        "state_bank_enable": [[0], [1], [0]],
        "initial_state": 0,
    }


def _write_manifest(path: Path, payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _build_planted_qwen3_fixture(td: Path) -> tuple[LiveQwen35Engine, Path, Path]:
    """Build a 2-layer `Qwen3ForCausalLM` with:
    1. Mux discrimination: under `Base`, ordinary tokens emit `TOK_EMIT_BASE (20)`; when
       `OrientTrunk` (`cart_a`) is enabled on the current token, widened slot 64 writes
       coord 3 so `TOK_EMIT_ORIENT (21)` wins decisively.
    2. Prefix-KV discrimination (`[t0, t1, t2, t3]` vs `[t3]`): `TOK_PREFIX_SIGNAL (15)`
       embeds into coord 6, which Layer-1 `v_proj -> o_proj` carries across causal
       attention into coord 7. On `TOK_QUERY_SUFFIX (16)` (coord 8), `[16]` alone on empty KV
       emits `TOK_EMIT_SUFFIX_ONLY (22)`, whereas `[15, 2, 3, 16]` with prefix KV hydrated
       carries coord 7 + Layer-1 `cart_b` `OrientTrunk` slot 65 (coord 7 -> coord 9) to emit
       `TOK_EMIT_PREFIX_CARRIED (23)`."""
    d_model, base_m = 32, 64
    cfg = Qwen3Config(
        vocab_size=VOCAB_TINY,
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

        emb = model.model.embed_tokens.weight
        emb[:, 0] = 4.0
        emb[TOK_PREFIX_SIGNAL, 6] = 8.0
        emb[TOK_QUERY_SUFFIX, 8] = 6.0

        # Layer-1 causal self-attention carries coord 6 from any prior prefix token into coord 7:
        attn1 = model.model.layers[1].self_attn
        attn1.v_proj.weight[0, 6] = 8.0
        attn1.o_proj.weight[7, 0] = 24.0

        lm = model.lm_head.weight
        lm[TOK_EMIT_BASE, 0] = 4.0
        lm[TOK_EMIT_ORIENT, 3] = 24.0
        lm[TOK_EMIT_SUFFIX_ONLY, 8] = 24.0
        lm[TOK_EMIT_SUFFIX_ONLY, 7] = -48.0
        lm[TOK_EMIT_PREFIX_CARRIED, 7] = 24.0
        lm[TOK_EMIT_PREFIX_CARRIED, 9] = 48.0

    eng = _build_engine(model, family="Qwen/Qwen3-0.6B-Base", widen=4, dtype=torch.bfloat16)

    cart_a = td / "cart_a.json"
    _write_manifest(
        cart_a,
        {
            "model_family": "Qwen/Qwen3-0.6B-Base",
            "base_intermediate_size": base_m,
            "widened_slots": 4,
            "header": {
                "model_family": "Qwen/Qwen3-0.6B-Base",
                "base_intermediate_size": base_m,
                "d_model": d_model,
            },
            "banks": {
                "OrientTrunk": {
                    "0": [
                        {
                            "slot_lo": base_m,
                            "slot_hi": base_m + 1,
                            "w_gate": [_unit_vec(d_model, 0, 6.0)],
                            "w_up": [_unit_vec(d_model, 0, 2.0)],
                            "w_down": [[12.0] if r == 3 else [0.0] for r in range(d_model)],
                        }
                    ]
                }
            },
            "permanent_static": {},
            "mode_grammars": {},
        },
    )

    cart_b = td / "cart_b.json"
    _write_manifest(
        cart_b,
        {
            "model_family": "Qwen/Qwen3-0.6B-Base",
            "base_intermediate_size": base_m,
            "widened_slots": 4,
            "header": {
                "model_family": "Qwen/Qwen3-0.6B-Base",
                "base_intermediate_size": base_m,
                "d_model": d_model,
            },
            "banks": {
                "OrientTrunk": {
                    "1": [
                        {
                            "slot_lo": base_m + 1,
                            "slot_hi": base_m + 2,
                            "w_gate": [_unit_vec(d_model, 7, 6.0)],
                            "w_up": [_unit_vec(d_model, 7, 2.0)],
                            "w_down": [[12.0] if r == 9 else [0.0] for r in range(d_model)],
                        }
                    ]
                }
            },
            "permanent_static": {},
            "mode_grammars": {},
        },
    )

    handle_worker_request(eng, {"op": "reload_cartridge", "cartridge_path": str(cart_a)})
    return eng, cart_a, cart_b


def _record_forward_calls(model: torch.nn.Module) -> tuple[list[list[int]], Any]:
    seen: list[list[int]] = []

    def _pre_hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        inp = kwargs.get("input_ids") if "input_ids" in kwargs else (args[0] if args else None)
        if isinstance(inp, torch.Tensor):
            seen.append([int(t) for t in inp.reshape(-1).tolist()])

    handle = model.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    return seen, handle


class TestWsmWave2eSlotMuxAndReload(unittest.TestCase):
    def test_dynamic_mount_requires_scope_matched_placement_evidence(self) -> None:
        from worker_common.banks import require_dynamic_mountable

        fixed = {"leaves": [{"requested": {"kind": "fixed"}}]}
        require_dynamic_mountable({"placement_profile": fixed})
        for manifest in (
            {"placement_study": "static_writer"},
            {"placement_profile": {"leaves": [{"requested": {"kind": "profile_guided"}}]}},
            {"placement_profile": {**fixed, "source": {"guard_pass": True}}},
        ):
            with self.subTest(manifest=manifest), self.assertRaisesRegex(ValueError, "requires verification"):
                require_dynamic_mountable(manifest)

    def test_unexported_native_payload_is_rejected_by_worker_mount(self) -> None:
        from worker_common.banks import validate_mlp_bundle_tensors

        for field in ("pin_intents", "native_slot_replacements"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "export-safetensors"):
                validate_mlp_bundle_tensors({field: [{}], "widened_slots": 1}, d_model=16, base_m=8, num_layers=1)

    def test_plain_prompt_continuation_replays_mux_history(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine, _, _ = _build_planted_qwen3_fixture(Path(td))
            common = {"temperature": 0.0, "max_new_tokens": 1, "consume_final_token": False}
            prefix = [TOK_IM_START, TOK_ASSISTANT, 3]
            generate_raw_tokens_qwen(engine, dict(common, slot_id="warm", prompt_token_ids=prefix,
                                                  register_mux=_chatml_mux_spec()))
            self.assertIsNotNone(engine._kv_slots["warm"].mux_spec_sha256)
            generate_raw_tokens_qwen(engine, dict(common, slot_id="warm", prompt_token_ids=[4], reset_kv=False))
            generate_raw_tokens_qwen(engine, dict(common, slot_id="cold", prompt_token_ids=prefix + [4]))
            warm, cold = engine._kv_slots["warm"], engine._kv_slots["cold"]
            self.assertIsNone(warm.mux_spec_sha256)
            self.assertEqual(warm.session_token_ids, cold.session_token_ids)
            self.assertTrue(torch.equal(warm.last_logits, cold.last_logits))

    def test_control_mux_latch_no_latch_and_prefix_sensitivity_baselines(self) -> None:
        """`[control]` Verify planted mux state transitions, split mux continuity without
        intervening ordinary writes, and 4-token vs 1-token prefix logit separation."""
        with tempfile.TemporaryDirectory() as td:
            eng, _, cart_b = _build_planted_qwen3_fixture(Path(td))
            mux_spec = _chatml_mux_spec()

            latched = generate_raw_tokens_qwen(
                eng,
                {
                    "slot_id": "ctrl_latched",
                    "prompt_token_ids": [TOK_IM_START, TOK_ASSISTANT, 3, 4],
                    "register_mux": mux_spec,
                    "max_new_tokens": 1,
                    "temperature": 0.0,
                    "stop_token_ids": [],
                },
            )
            self.assertEqual((latched["final_mux_state"], latched["emitted_token_ids"]), (1, [TOK_EMIT_ORIENT]))

            no_latch = generate_raw_tokens_qwen(
                eng,
                {
                    "slot_id": "ctrl_no_latch",
                    "prompt_token_ids": [TOK_IM_START, 2, 3, 4],
                    "register_mux": mux_spec,
                    "max_new_tokens": 1,
                    "temperature": 0.0,
                    "stop_token_ids": [],
                },
            )
            self.assertEqual((no_latch["final_mux_state"], no_latch["emitted_token_ids"]), (0, [TOK_EMIT_BASE]))

            latch_then_exit = generate_raw_tokens_qwen(
                eng,
                {
                    "slot_id": "ctrl_exit",
                    "prompt_token_ids": [TOK_IM_START, TOK_ASSISTANT, TOK_IM_END, 2, 4],
                    "register_mux": mux_spec,
                    "max_new_tokens": 1,
                    "temperature": 0.0,
                    "stop_token_ids": [],
                },
            )
            self.assertEqual(
                (latch_then_exit["final_mux_state"], latch_then_exit["emitted_token_ids"]),
                (0, [TOK_EMIT_BASE]),
            )

            # Split mux continuation on `"default"` WITHOUT any intervening ordinary write preserves state `1`:
            generate_raw_tokens_qwen(
                eng,
                {
                    "slot_id": "default",
                    "prompt_token_ids": [TOK_IM_START, TOK_ASSISTANT],
                    "register_mux": mux_spec,
                    "max_new_tokens": 0,
                },
            )
            self.assertEqual(eng._kv_slots["default"].mux_state, 1)
            cont_mux = generate_raw_tokens_qwen(
                eng,
                {
                    "slot_id": "default",
                    "prefix_slot_id": "default",
                    "append_token_ids": [3, 4],
                    "register_mux": mux_spec,
                    "max_new_tokens": 1,
                    "temperature": 0.0,
                    "stop_token_ids": [],
                },
            )
            self.assertEqual((cont_mux["final_mux_state"], cont_mux["emitted_token_ids"]), (1, [TOK_EMIT_ORIENT]))

            # Prefix sensitivity control under `cart_b` (`[t0, t1, t2, t3]` vs `[t3]`):
            handle_worker_request(eng, {"op": "reload_cartridge", "cartridge_path": str(cart_b)})
            t0, t1, t2, t3 = TOK_PREFIX_SIGNAL, 2, 3, TOK_QUERY_SUFFIX
            eng.select_kv_slot("ctrl_4tok")
            eng.prefill("OrientTrunk", "HarnessPen", "", reset_kv=True, token_batches=[[t0, t1, t2, t3]])
            logits_4tok = eng._kv_slots["ctrl_4tok"].last_logits.detach().clone()

            eng.select_kv_slot("ctrl_1tok")
            eng.prefill("OrientTrunk", "HarnessPen", "", reset_kv=True, token_batches=[[t3]])
            logits_1tok = eng._kv_slots["ctrl_1tok"].last_logits.detach().clone()

            self.assertEqual(int(torch.argmax(logits_4tok).item()), TOK_EMIT_PREFIX_CARRIED)
            self.assertEqual(int(torch.argmax(logits_1tok).item()), TOK_EMIT_SUFFIX_ONLY)
            self.assertFalse(torch.allclose(logits_4tok, logits_1tok, atol=1.0))

    def test_ordinary_prefill_reset_kv_true_invalidates_default_slot_mux_state(self) -> None:
        """`[witness 3a]` Ordinary `prefill(reset_kv=True)` on slot `"default"` after mux
        generation clears `slot.mux_state` & `slot.mux_spec_sha256` (and `slot.kv_banks_sha256`),
        so subsequent `generate_raw_tokens_qwen(prefix_slot_id="default", register_mux=...)` on a
        no-latch prompt matches fresh single-sequence mux generation instead of carrying state `1`."""
        with tempfile.TemporaryDirectory() as td:
            eng, _, _ = _build_planted_qwen3_fixture(Path(td))
            mux_spec = _chatml_mux_spec()

            # `[control]` Fresh single-sequence reference on no-latch `[TOK_IM_START, 2, 3, 4]`:
            fresh_ctrl = generate_raw_tokens_qwen(
                eng,
                {
                    "slot_id": "fresh_no_latch_ctrl",
                    "prompt_token_ids": [TOK_IM_START, 2, 3, 4],
                    "register_mux": mux_spec,
                    "max_new_tokens": 1,
                    "temperature": 0.0,
                    "stop_token_ids": [],
                },
            )
            self.assertEqual((fresh_ctrl["final_mux_state"], fresh_ctrl["emitted_token_ids"]), (0, [TOK_EMIT_BASE]))
            ctrl_logits = eng._kv_slots["fresh_no_latch_ctrl"].last_logits.detach().clone()

            # 1. Latch `"default"` into `mux_state == 1`:
            latched = generate_raw_tokens_qwen(
                eng,
                {
                    "slot_id": "default",
                    "prompt_token_ids": [TOK_IM_START, TOK_ASSISTANT, 3],
                    "register_mux": mux_spec,
                    "max_new_tokens": 1,
                    "temperature": 0.0,
                    "stop_token_ids": [],
                },
            )
            slot_def = eng._kv_slots["default"]
            self.assertEqual(latched["final_mux_state"], 1)
            self.assertEqual(slot_def.mux_state, 1)
            self.assertIsNotNone(slot_def.mux_spec_sha256)

            # 2. Ordinary `prefill(reset_kv=True)` on `"default"` with no-latch prefix `[TOK_IM_START, 2, 3]`:
            eng.select_kv_slot("default")
            eng.prefill("Base", "HarnessPen", "", reset_kv=True, token_batches=[[TOK_IM_START, 2, 3]])
            self.assertIsNone(slot_def.mux_state)
            self.assertIsNone(slot_def.mux_spec_sha256)

            witness = generate_raw_tokens_qwen(
                eng,
                {
                    "slot_id": "default",
                    "prefix_slot_id": "default",
                    "append_token_ids": [4],
                    "register_mux": mux_spec,
                    "max_new_tokens": 1,
                    "temperature": 0.0,
                    "stop_token_ids": [],
                },
            )
            self.assertEqual(witness["final_mux_state"], fresh_ctrl["final_mux_state"])
            self.assertEqual(witness["emitted_token_ids"], fresh_ctrl["emitted_token_ids"])
            self.assertTrue(torch.equal(slot_def.last_logits, ctrl_logits))

            # 3. Also verify via `handle_worker_request` `"prefill"` (`reset_kv=True`) + empty `append_token_ids`:
            generate_raw_tokens_qwen(
                eng,
                {
                    "slot_id": "default",
                    "prompt_token_ids": [TOK_IM_START, TOK_ASSISTANT],
                    "register_mux": mux_spec,
                    "max_new_tokens": 0,
                },
            )
            self.assertEqual(slot_def.mux_state, 1)
            handle_worker_request(
                eng,
                {
                    "op": "prefill",
                    "bank": "Base",
                    "reset_kv": True,
                    "token_batches": [[TOK_IM_START, 2, 3, 4]],
                },
            )
            self.assertIsNone(slot_def.mux_state)
            self.assertIsNone(slot_def.mux_spec_sha256)

            witness_empty_append = generate_raw_tokens_qwen(
                eng,
                {
                    "slot_id": "default",
                    "prefix_slot_id": "default",
                    "append_token_ids": [],
                    "register_mux": mux_spec,
                    "max_new_tokens": 1,
                    "temperature": 0.0,
                    "stop_token_ids": [],
                },
            )
            self.assertEqual(witness_empty_append["final_mux_state"], 0)
            self.assertEqual(witness_empty_append["emitted_token_ids"], [TOK_EMIT_BASE])

            # 4. Empty-batch `prefill(reset_kv=True, token_batches=[])` also clears mux & kv_banks digests:
            generate_raw_tokens_qwen(
                eng,
                {
                    "slot_id": "default",
                    "prompt_token_ids": [TOK_IM_START, TOK_ASSISTANT],
                    "register_mux": mux_spec,
                    "max_new_tokens": 0,
                },
            )
            self.assertEqual(slot_def.mux_state, 1)
            eng.prefill("Base", "HarnessPen", "", reset_kv=True, token_batches=[])
            self.assertIsNone(slot_def.mux_state)
            self.assertIsNone(slot_def.mux_spec_sha256)
            self.assertIsNone(slot_def.kv_banks_sha256)

    def test_ordinary_non_mux_prefill_false_and_consume_token_invalidate_default_slot_mux(self) -> None:
        """`[witness 3a]` Ordinary non-mux `prefill(reset_kv=False)` and `consume_token` on slot
        `"default"` invalidate `slot.mux_state` & `slot.mux_spec_sha256` (including after nested or
        aborted `mux_scope`), forcing clean full-sequence `_step_mux` replay."""
        with tempfile.TemporaryDirectory() as td:
            eng, _, _ = _build_planted_qwen3_fixture(Path(td))
            mux_spec = _chatml_mux_spec()
            slot_def = eng._kv_slots.setdefault("default", eng._current_slot())

            # --- Sub-case 1: Ordinary `prefill(reset_kv=False)` on `"default"` ---
            ctrl_prefill_false = generate_raw_tokens_qwen(
                eng,
                {
                    "slot_id": "ctrl_prefill_false",
                    "prompt_token_ids": [TOK_IM_START, TOK_ASSISTANT, TOK_IM_END, 2, 4],
                    "register_mux": mux_spec,
                    "max_new_tokens": 1,
                    "temperature": 0.0,
                    "stop_token_ids": [],
                },
            )
            self.assertEqual(
                (ctrl_prefill_false["final_mux_state"], ctrl_prefill_false["emitted_token_ids"]),
                (0, [TOK_EMIT_BASE]),
            )
            ctrl_pf_logits = eng._kv_slots["ctrl_prefill_false"].last_logits.detach().clone()

            generate_raw_tokens_qwen(
                eng,
                {
                    "slot_id": "default",
                    "prompt_token_ids": [TOK_IM_START, TOK_ASSISTANT],
                    "register_mux": mux_spec,
                    "max_new_tokens": 0,
                },
            )
            slot_def = eng._kv_slots["default"]
            self.assertEqual(slot_def.mux_state, 1)
            self.assertIsNotNone(slot_def.mux_spec_sha256)

            eng.select_kv_slot("default")
            eng.prefill("Base", "HarnessPen", "", reset_kv=False, token_batches=[[TOK_IM_END, 2]])
            self.assertIsNone(slot_def.mux_state)
            self.assertIsNone(slot_def.mux_spec_sha256)

            wit_prefill_false = generate_raw_tokens_qwen(
                eng,
                {
                    "slot_id": "default",
                    "prefix_slot_id": "default",
                    "append_token_ids": [4],
                    "register_mux": mux_spec,
                    "max_new_tokens": 1,
                    "temperature": 0.0,
                    "stop_token_ids": [],
                },
            )
            self.assertEqual(wit_prefill_false["final_mux_state"], ctrl_prefill_false["final_mux_state"])
            self.assertEqual(wit_prefill_false["emitted_token_ids"], ctrl_prefill_false["emitted_token_ids"])
            self.assertTrue(torch.equal(slot_def.last_logits, ctrl_pf_logits))

            # --- Sub-case 2: Ordinary `consume_token` on `"default"` ---
            ctrl_consume = generate_raw_tokens_qwen(
                eng,
                {
                    "slot_id": "ctrl_consume",
                    "prompt_token_ids": [TOK_IM_START, TOK_ASSISTANT, TOK_IM_END, 4],
                    "register_mux": mux_spec,
                    "max_new_tokens": 1,
                    "temperature": 0.0,
                    "stop_token_ids": [],
                },
            )
            self.assertEqual(
                (ctrl_consume["final_mux_state"], ctrl_consume["emitted_token_ids"]),
                (0, [TOK_EMIT_BASE]),
            )
            ctrl_cons_logits = eng._kv_slots["ctrl_consume"].last_logits.detach().clone()

            generate_raw_tokens_qwen(
                eng,
                {
                    "slot_id": "default",
                    "prompt_token_ids": [TOK_IM_START, TOK_ASSISTANT],
                    "register_mux": mux_spec,
                    "max_new_tokens": 0,
                },
            )
            self.assertEqual(slot_def.mux_state, 1)
            self.assertIsNotNone(slot_def.mux_spec_sha256)

            eng.select_kv_slot("default")
            eng.consume_token("Base", TOK_IM_END)
            self.assertIsNone(slot_def.mux_state)
            self.assertIsNone(slot_def.mux_spec_sha256)

            wit_consume = generate_raw_tokens_qwen(
                eng,
                {
                    "slot_id": "default",
                    "prefix_slot_id": "default",
                    "append_token_ids": [4],
                    "register_mux": mux_spec,
                    "max_new_tokens": 1,
                    "temperature": 0.0,
                    "stop_token_ids": [],
                },
            )
            self.assertEqual(wit_consume["final_mux_state"], ctrl_consume["final_mux_state"])
            self.assertEqual(wit_consume["emitted_token_ids"], ctrl_consume["emitted_token_ids"])
            self.assertTrue(torch.equal(slot_def.last_logits, ctrl_cons_logits))

            # --- Sub-case 3: `mux_scope` exception & nested unwind restores non-mux tracking ---
            generate_raw_tokens_qwen(
                eng,
                {
                    "slot_id": "default",
                    "prompt_token_ids": [TOK_IM_START, TOK_ASSISTANT],
                    "register_mux": mux_spec,
                    "max_new_tokens": 0,
                },
            )
            self.assertEqual(slot_def.mux_state, 1)
            dummy_flags = torch.tensor([[1.0]], dtype=torch.float32)
            with self.assertRaises(RuntimeError):
                with eng.mux_scope(["OrientTrunk"], dummy_flags):
                    with eng.mux_scope(["OrientTrunk"], dummy_flags):
                        pass
                    raise RuntimeError("simulated abort inside mux_scope")

            handle_worker_request(eng, {"op": "consume_token", "bank": "Base", "token_id": TOK_IM_END})
            self.assertIsNone(slot_def.mux_state)
            self.assertIsNone(slot_def.mux_spec_sha256)

    def test_post_reload_consume_token_rehydrates_full_prefix_in_single_forward(self) -> None:
        """`[witness 3b]` After `reload_cartridge`, `slot.past_key_values` is `None` while
        `slot.session_token_ids` holds `[t0, t1, t2]`; ordinary `consume_token(bank, t3)`
        rehydrates `[t0, t1, t2, t3]` in one forward pass matching fresh 4-token `prefill`."""
        with tempfile.TemporaryDirectory() as td:
            eng, _, cart_b = _build_planted_qwen3_fixture(Path(td))
            t0, t1, t2, t3, t4 = TOK_PREFIX_SIGNAL, 2, 3, TOK_QUERY_SUFFIX, 5

            # Seed `[t0, t1, t2]` on `"default"` prior to `reload_cartridge`:
            eng.select_kv_slot("default")
            eng.prefill("Base", "HarnessPen", "", reset_kv=True, token_batches=[[t0, t1, t2]])

            handle_worker_request(eng, {"op": "reload_cartridge", "cartridge_path": str(cart_b)})
            slot_def = eng._kv_slots["default"]
            self.assertIsNone(slot_def.past_key_values)
            self.assertEqual(slot_def.session_token_ids, [t0, t1, t2])

            # Compute `[control]` 4-token fresh prefill (+ 5th step) and 1-token suffix trap on separate slots:
            eng.select_kv_slot("fresh_4tok_ref")
            eng.prefill("OrientTrunk", "HarnessPen", "", reset_kv=True, token_batches=[[t0, t1, t2, t3]])
            ref_4tok_logits = eng._kv_slots["fresh_4tok_ref"].last_logits.detach().clone()
            eng.consume_token("OrientTrunk", t4)
            ref_5tok_logits = eng._kv_slots["fresh_4tok_ref"].last_logits.detach().clone()

            eng.select_kv_slot("suffix_1tok_trap")
            eng.prefill("OrientTrunk", "HarnessPen", "", reset_kv=True, token_batches=[[t3]])
            trap_1tok_logits = eng._kv_slots["suffix_1tok_trap"].last_logits.detach().clone()

            self.assertEqual(int(torch.argmax(ref_4tok_logits).item()), TOK_EMIT_PREFIX_CARRIED)
            self.assertEqual(int(torch.argmax(trap_1tok_logits).item()), TOK_EMIT_SUFFIX_ONLY)

            # Now select `"default"` (still `past_key_values is None`, `session_token_ids == [t0, t1, t2]`)
            # and call `consume_token("OrientTrunk", t3)`:
            eng.select_kv_slot("default")
            self.assertIsNone(slot_def.past_key_values)
            self.assertEqual(slot_def.session_token_ids, [t0, t1, t2])

            seen_forwards, hook_handle = _record_forward_calls(eng.model)
            try:
                eng.consume_token("OrientTrunk", t3)
                rehydrated_logits = slot_def.last_logits.detach().clone()
                self.assertEqual(seen_forwards, [[t0, t1, t2], [t3]])
                self.assertIsNotNone(slot_def.past_key_values)
                self.assertEqual(slot_def.session_token_ids, [t0, t1, t2, t3])
                self.assertEqual(slot_def.session_token_banks, ["Base", "Base", "Base", "OrientTrunk"])
                self.assertEqual(int(torch.argmax(rehydrated_logits).item()), TOK_EMIT_PREFIX_CARRIED)
                self.assertTrue(torch.equal(rehydrated_logits, ref_4tok_logits))
                self.assertFalse(torch.allclose(rehydrated_logits, trap_1tok_logits, atol=1.0))

                # Subsequent `consume_token` advances incrementally by 1 token on the hydrated KV cache:
                eng.consume_token("OrientTrunk", t4)
                self.assertEqual(seen_forwards, [[t0, t1, t2], [t3], [t4]])
                self.assertEqual(slot_def.session_token_ids, [t0, t1, t2, t3, t4])
                self.assertTrue(torch.equal(slot_def.last_logits, ref_5tok_logits))
            finally:
                hook_handle.remove()

    def test_post_reload_prefill_reset_false_rehydrates_qwen3_and_qwen35(self) -> None:
        """`[witness 3b]` After `reload_cartridge`, ordinary `prefill(bank, reset_kv=False,
        token_batches=[[t3]])` (and multi-batch `[[t3], [t4]]`) rehydrates `[t0, t1, t2, t3]` in
        one forward pass on both pure-GQA `Qwen3` and hybrid `Gated-DeltaNet + Full-GQA` `Qwen3.5`."""
        with tempfile.TemporaryDirectory() as td:
            eng, _, cart_b = _build_planted_qwen3_fixture(Path(td))
            t0, t1, t2, t3, t4 = TOK_PREFIX_SIGNAL, 2, 3, TOK_QUERY_SUFFIX, 6

            # 1. Single-batch `prefill(reset_kv=False, token_batches=[[t3]])` on `Qwen3`:
            eng.select_kv_slot("default")
            eng.prefill("Base", "HarnessPen", "", reset_kv=True, token_batches=[[t0, t1, t2]])
            eng.select_kv_slot("multi_batch_slot")
            eng.prefill("Base", "HarnessPen", "", reset_kv=True, token_batches=[[t0, t1, t2]])

            handle_worker_request(eng, {"op": "reload_cartridge", "cartridge_path": str(cart_b)})
            self.assertIsNone(eng._kv_slots["default"].past_key_values)
            self.assertEqual(eng._kv_slots["default"].session_token_ids, [t0, t1, t2])
            self.assertIsNone(eng._kv_slots["multi_batch_slot"].past_key_values)
            self.assertEqual(eng._kv_slots["multi_batch_slot"].session_token_ids, [t0, t1, t2])

            eng.select_kv_slot("ref_4tok")
            eng.prefill("OrientTrunk", "HarnessPen", "", reset_kv=True, token_batches=[[t0, t1, t2, t3]])
            ref_4tok_logits = eng._kv_slots["ref_4tok"].last_logits.detach().clone()
            eng.prefill("OrientTrunk", "HarnessPen", "", reset_kv=False, token_batches=[[t4]])
            ref_5tok_logits = eng._kv_slots["ref_4tok"].last_logits.detach().clone()

            eng.select_kv_slot("default")
            seen_single, h_single = _record_forward_calls(eng.model)
            try:
                eng.prefill("OrientTrunk", "HarnessPen", "", reset_kv=False, token_batches=[[t3]])
                self.assertEqual(seen_single, [[t0, t1, t2], [t3]])
                self.assertEqual(eng._kv_slots["default"].session_token_ids, [t0, t1, t2, t3])
                self.assertEqual(
                    eng._kv_slots["default"].session_token_banks,
                    ["Base", "Base", "Base", "OrientTrunk"],
                )
                self.assertTrue(torch.equal(eng._kv_slots["default"].last_logits, ref_4tok_logits))
            finally:
                h_single.remove()

            # 2. Multi-batch `prefill(reset_kv=False, token_batches=[[t3], [t4]])`:
            eng.select_kv_slot("multi_batch_slot")
            seen_multi, h_multi = _record_forward_calls(eng.model)
            try:
                eng.prefill("OrientTrunk", "HarnessPen", "", reset_kv=False, token_batches=[[t3], [t4]])
                self.assertEqual(seen_multi, [[t0, t1, t2], [t3], [t4]])
                self.assertEqual(eng._kv_slots["multi_batch_slot"].session_token_ids, [t0, t1, t2, t3, t4])
                self.assertTrue(torch.equal(eng._kv_slots["multi_batch_slot"].last_logits, ref_5tok_logits))
            finally:
                h_multi.remove()

        # 3. Hybrid `Qwen3_5ForCausalLM` (`Gated-DeltaNet + Full-GQA`) post-reload rehydration:
        torch.manual_seed(73)
        q35_cfg = Qwen3_5TextConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=4,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_conv_kernel_dim=4,
        )
        q35_model = Qwen3_5ForCausalLM(q35_cfg).to(dtype=torch.float32).eval()
        eng_q35 = _build_engine(q35_model, family="Qwen/Qwen3.5-0.8B-Base", widen=0, dtype=torch.float32)

        p0, p1, p2, p3 = 5, 9, 13, 21
        eng_q35.select_kv_slot("q35_ref_4")
        eng_q35.prefill("Base", "HarnessPen", "", reset_kv=True, token_batches=[[p0, p1, p2, p3]])
        q35_ref4 = eng_q35._kv_slots["q35_ref_4"].last_logits.detach().clone()

        eng_q35.select_kv_slot("q35_trap_1")
        eng_q35.prefill("Base", "HarnessPen", "", reset_kv=True, token_batches=[[p3]])
        q35_trap1 = eng_q35._kv_slots["q35_trap_1"].last_logits.detach().clone()
        self.assertFalse(torch.allclose(q35_ref4, q35_trap1, atol=1e-4))

        eng_q35.select_kv_slot("q35_cons")
        eng_q35.prefill("Base", "HarnessPen", "", reset_kv=True, token_batches=[[p0, p1, p2]])
        eng_q35.select_kv_slot("q35_pref")
        eng_q35.prefill("Base", "HarnessPen", "", reset_kv=True, token_batches=[[p0, p1, p2]])

        handle_worker_request(eng_q35, {"op": "reload_cartridge", "cartridge_path": None})
        self.assertIsNone(eng_q35._kv_slots["q35_cons"].past_key_values)
        self.assertEqual(eng_q35._kv_slots["q35_cons"].session_token_ids, [p0, p1, p2])

        seen_q35, h_q35 = _record_forward_calls(eng_q35.model)
        try:
            handle_worker_request(
                eng_q35, {"op": "consume_token", "kv_slot": "q35_cons", "bank": "Base", "token_id": p3}
            )
            handle_worker_request(
                eng_q35,
                {"op": "prefill", "kv_slot": "q35_pref", "bank": "Base", "reset_kv": False, "token_batches": [[p3]]},
            )
            self.assertEqual(seen_q35, [[p0, p1, p2, p3], [p0, p1, p2, p3]])
            self.assertTrue(torch.equal(eng_q35._kv_slots["q35_cons"].last_logits, q35_ref4))
            self.assertTrue(torch.equal(eng_q35._kv_slots["q35_pref"].last_logits, q35_ref4))
        finally:
            h_q35.remove()

    def test_inspect_bf16_excludes_padded_rows_from_all_receipts(self) -> None:
        from safetensors.torch import load_file

        cfg = Qwen3Config(vocab_size=16, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                          num_attention_heads=2, num_key_value_heads=1, head_dim=4)
        model = Qwen3ForCausalLM(cfg).to(dtype=torch.bfloat16).eval()
        engine = _build_engine(model)
        engine.tokenizer = _TinyTok(9)
        def pad_logits(_module, _args, logits):
            replacement = torch.zeros_like(logits)
            replacement[..., 3] = 2.0
            replacement[..., 9:] = 300.0
            return replacement

        hook = model.lm_head.register_forward_hook(pad_logits)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                sidecar = str(Path(tmp) / "input.safetensors")
                export = str(Path(tmp) / "logits.safetensors")
                req = {"token_ids": [2, 4], "record_sidecar_out": sidecar,
                       "export_logits_safetensors": export, "top_k_logits": 32}
                reply = inspect_bf16_forward_qwen(engine, req)
                expected = torch.zeros(2, 9, dtype=torch.bfloat16)
                expected[:, 3] = 2
                for path in (sidecar, export):
                    self.assertTrue(torch.equal(load_file(path)["logits"], expected))
                self.assertEqual(reply["argmax_token_id"], 3)
                self.assertEqual(reply["full_logits_linf"], 2.0)
                self.assertEqual(reply["full_logits_sha256"],
                                 hashlib.sha256(expected.float().numpy().tobytes()).hexdigest())
                self.assertEqual({r["token_id"] for r in reply["next_token_top_logits"]}, set(range(9)))
                with self.assertRaisesRegex(ValueError, "outside the effective tokenizer"):
                    inspect_bf16_forward_qwen(engine, {"token_ids": [9]})
                engine.tokenizer = _TinyTok(17)
                with self.assertRaisesRegex(ValueError, "LM head"):
                    inspect_bf16_forward_qwen(engine, {"token_ids": [2]})
        finally:
            hook.remove()

    def test_inspect_bf16_forward_native_bf16_supported_cpu_and_cuda(self) -> None:
        """`[witness 3c]` `inspect_bf16_forward_qwen` includes `"native_bf16_supported"` as `None`
        on CPU and `bool(torch.cuda.is_bf16_supported(including_emulation=False))` on CUDA."""
        cfg = Qwen3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
        )
        cpu_model = Qwen3ForCausalLM(cfg).to(dtype=torch.bfloat16).eval()
        eng_cpu = _build_engine(cpu_model, widen=0, dtype=torch.bfloat16, device=torch.device("cpu"))

        # 1. CPU returns explicit `"native_bf16_supported": None` (key MUST exist, not merely `.get()` missing):
        resp_cpu_direct = inspect_bf16_forward_qwen(eng_cpu, {"token_ids": [2, 3, 4]})
        self.assertEqual(resp_cpu_direct["status"], "inspected_bf16_forward")
        self.assertIn("native_bf16_supported", resp_cpu_direct)
        self.assertIsNone(resp_cpu_direct["native_bf16_supported"])

        resp_cpu_rpc = handle_worker_request(eng_cpu, {"op": "inspect_bf16_forward", "token_ids": [2, 3, 4]})
        self.assertIn("native_bf16_supported", resp_cpu_rpc)
        self.assertIsNone(resp_cpu_rpc["native_bf16_supported"])

        # 2. CUDA returns `bool` strictly honoring `including_emulation=False`:
        if torch.cuda.is_available():
            cuda_model = Qwen3ForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
            eng_cuda = _build_engine(cuda_model, widen=0, dtype=torch.bfloat16, device=torch.device("cuda"))

            resp_live_cuda = inspect_bf16_forward_qwen(eng_cuda, {"token_ids": [2, 3, 4]})
            self.assertIn("native_bf16_supported", resp_live_cuda)
            self.assertIsInstance(resp_live_cuda["native_bf16_supported"], bool)
            self.assertIs(
                resp_live_cuda["native_bf16_supported"],
                bool(torch.cuda.is_bf16_supported(including_emulation=False)),
            )

            seen_emulation_flags: list[bool] = []

            def _turing_sm75_probe(including_emulation: bool = True) -> bool:
                seen_emulation_flags.append(bool(including_emulation))
                return bool(including_emulation)

            with mock.patch.object(torch.cuda, "is_bf16_supported", side_effect=_turing_sm75_probe):
                resp_turing = inspect_bf16_forward_qwen(eng_cuda, {"token_ids": [2, 3, 4]})
            self.assertIn("native_bf16_supported", resp_turing)
            self.assertIs(resp_turing["native_bf16_supported"], False)
            self.assertEqual(seen_emulation_flags, [False])

            with mock.patch.object(torch.cuda, "is_bf16_supported", return_value=True):
                resp_ampere = inspect_bf16_forward_qwen(eng_cuda, {"token_ids": [2, 3, 4]})
            self.assertIn("native_bf16_supported", resp_ampere)
            self.assertIs(resp_ampere["native_bf16_supported"], True)
        else:
            fake_cuda = _FakeCudaDevice()
            eng_sim_cuda = _build_engine(cpu_model, widen=0, dtype=torch.bfloat16, device=fake_cuda)
            orig_tensor = qwen_siblings.torch.tensor

            def _cpu_backed_tensor(data: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
                if kwargs.get("device") is fake_cuda:
                    kwargs = {**kwargs, "device": torch.device("cpu")}
                return orig_tensor(data, *args, **kwargs)

            seen_emulation_flags = []

            def _turing_sm75_probe(including_emulation: bool = True) -> bool:
                seen_emulation_flags.append(bool(including_emulation))
                return bool(including_emulation)

            with mock.patch.object(qwen_siblings.torch, "tensor", side_effect=_cpu_backed_tensor):
                with mock.patch.object(torch.cuda, "is_bf16_supported", side_effect=_turing_sm75_probe):
                    resp_turing = inspect_bf16_forward_qwen(eng_sim_cuda, {"token_ids": [2, 3, 4]})
                self.assertIn("native_bf16_supported", resp_turing)
                self.assertIs(resp_turing["native_bf16_supported"], False)
                self.assertEqual(seen_emulation_flags, [False])

                with mock.patch.object(torch.cuda, "is_bf16_supported", return_value=True):
                    resp_ampere = inspect_bf16_forward_qwen(eng_sim_cuda, {"token_ids": [2, 3, 4]})
                self.assertIn("native_bf16_supported", resp_ampere)
                self.assertIs(resp_ampere["native_bf16_supported"], True)


if __name__ == "__main__":
    unittest.main()
