"""Hookless `[B, T]` DeltaNet `recurrent_span_gates` route-table gather, BF16 Base identity, and unmount restoration."""
from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from qwen_worker.engine import LiveQwen35Engine
from qwen_worker.frontier import run_frontier_batch
from qwen_worker.frontier.cache import FrontierForward, forward_slot_batch
from qwen_worker.kv_slot import _KvSlotState, _clone_past_key_values
from qwen_worker.protocol import handle_worker_request
from .test_hybrid_cache import BASE, READ, THINK, resident_tensors, same_bytes, serial
from .test_wire import _Tokenizer
from worker_common.banks import validate_and_stage_recurrent_span_gates, validate_mlp_bundle_tensors
from worker_common.qwen_mlp import (
    ProjectionRestoreError,
    StaticRecurrentRouting,
    build_recurrent_gate_tables,
    physical_recurrent_gates,
)

ERR_OBS = "Prefill:ToolObsError"
PLAN_READ = "ModePlan:Read"


def _stock_engine(dtype: torch.dtype = torch.bfloat16, *, vocab_size: int = 64) -> LiveQwen35Engine:
    with torch.random.fork_rng():
        torch.manual_seed(20261207)
        cfg = Qwen3_5TextConfig(
            vocab_size=vocab_size,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=3,
            layer_types=["linear_attention", "full_attention", "linear_attention"],
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_conv_kernel_dim=4,
        )
        model = Qwen3_5ForCausalLM(cfg).to(dtype=dtype).eval()
        with torch.no_grad():
            for _, param in model.named_parameters():
                if param.ndim >= 2:
                    param.normal_(0.0, 0.12)
        eng = LiveQwen35Engine.__new__(LiveQwen35Engine)
        eng.torch = torch
        eng.device = torch.device("cpu")
        eng.load_dtype = dtype
        eng.model = model
        eng.d_model = 16
        eng.base_intermediate_size = 32
        eng.reserved_slots = 0
        eng.extended_intermediate_size = 32
        eng.modified_layers = set()
        eng.cartridges = {}
        eng.permanent_static_layers = {}
        eng.manifest_mode_grammars = {}
        eng.recurrent_span_gates = {}
        eng._recurrent_bank_to_col = {}
        eng._recurrent_pad_col = None
        eng._recurrent_routing_override = None
        eng._recurrent_gate_stack = None
        eng._verified_release = None
        eng._mounted_banks_sha256 = None
        eng._worker_poisoned = False
        eng._worker_poison_reason = None
        eng.active_bank = "Base"
        eng._kv_slots = {"default": _KvSlotState()}
        eng._active_kv_slot_id = "default"
        eng.runtime_provenance = {
            "requested_model": "synthetic-qwen35",
            "model_mismatch_override": True,
            "measured_hello": {"capabilities": ["isolated_kv_slots", "frontier_slot_batch"]},
        }
        eng.tokenizer = _Tokenizer()
        eng.ll_tokenizer = None
        return eng


def _mmu_only_manifest() -> dict:
    return {
        "base_intermediate_size": 32,
        "widened_slots": 0,
        "banks": {},
        "recurrent_span_gates": {
            THINK: {
                "0": {
                    "in_proj_a_bias": [-5.0, -4.5],
                    "in_proj_b_bias": [-6.5, -6.0],
                }
            },
            ERR_OBS: {
                "0": {
                    "in_proj_a_bias": [5.5, 5.0],
                    "in_proj_b_bias": [6.0, 5.5],
                }
            },
        },
    }


def _mixed_swiglu_and_recurrent_manifest() -> dict:
    return {
        "base_intermediate_size": 32,
        "widened_slots": 2,
        "banks": {
            READ: {
                "1": [
                    {
                        "slot_lo": 32,
                        "slot_hi": 33,
                        "w_gate": [[0.55] * 16],
                        "w_up": [[0.45] * 16],
                        "w_down": [[0.35 if i % 2 == 0 else -0.25] for i in range(16)],
                    }
                ]
            },
            PLAN_READ: {
                "2": [
                    {
                        "slot_lo": 33,
                        "slot_hi": 34,
                        "w_gate": [[0.5] * 16],
                        "w_up": [[-0.4] * 16],
                        "w_down": [[-0.3 if i % 2 == 0 else 0.2] for i in range(16)],
                    }
                ]
            },
        },
        "recurrent_span_gates": _mmu_only_manifest()["recurrent_span_gates"],
    }


class TestRecurrentSpanGates(unittest.TestCase):
    def setUp(self) -> None:
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.old_threads)

    def test_bf16_base_passthrough_signed_zero_and_mmu_only_mount(self) -> None:
        eng = _stock_engine(torch.bfloat16)
        lin0 = eng.model.model.layers[0].linear_attn
        with torch.no_grad():
            # Force head 0 of `in_proj_a` to multiply `-0.0` weights with non-negative activations or zero out to `-0.0`.
            lin0.in_proj_a.weight[0].zero_()
            lin0.in_proj_b.weight[0].zero_()
        probe_x = torch.full((1, 3, 16), -1.0, dtype=torch.bfloat16)
        with torch.no_grad():
            lin0.in_proj_a.weight[0, 0] = torch.tensor(0.0, dtype=torch.bfloat16)
            raw_a_before = lin0.in_proj_a(probe_x)
            # Explicitly verify Mode-0 preserves exact `-0.0` bits returned by the underlying linear projection.
        neg_zero = torch.tensor([-0.0, 1.25], dtype=torch.bfloat16).view(1, 1, 2)
        orig_a = lin0.in_proj_a.forward

        stock_out, _ = serial(eng, None, [(BASE, [3, 7, 11, 15])])
        stock_logits = stock_out.logits[0, -1].clone()
        stock_cache = [t.clone() for t in resident_tensors(stock_out.cache)]

        eng._load_and_widen_cartridge_bundle(_mmu_only_manifest())
        eng._mount_bank(BASE)
        self.assertEqual(eng.extended_intermediate_size, 32)
        self.assertEqual(eng.cartridges, {})
        self.assertIsNotNone(eng._mounted_banks_sha256)
        self.assertEqual(eng._steered_bank_keys(), frozenset({THINK, ERR_OBS}))
        for op in ("runtime_metadata", "hello"):
            self.assertEqual(
                handle_worker_request(eng, {"op": op})["available_banks"],
                sorted([THINK, ERR_OBS]),
            )
        for l_idx in (0, 2):
            self.assertFalse(eng.model.model.layers[l_idx].linear_attn.in_proj_a._forward_hooks)
            self.assertFalse(eng.model.model.layers[l_idx].linear_attn.in_proj_b._forward_hooks)

        with torch.no_grad():
            self.assertTrue(same_bytes(lin0.in_proj_a(probe_x), raw_a_before))
        with patch.object(lin0.in_proj_a, "weight", lin0.in_proj_a.weight):
            # Confirm pure-Base Mode-0 fast-path does not add `+0.0` (which would flip `-0.0` -> `+0.0`).
            _, _, tables = build_recurrent_gate_tables(
                eng.model.model.layers, eng.recurrent_span_gates, include_pad_col=True
            )
            class _NegZeroProj(torch.nn.Module):
                def forward(self, _x: torch.Tensor) -> torch.Tensor:
                    return neg_zero.clone()

            fake_block = SimpleNamespace(
                linear_attn=SimpleNamespace(in_proj_a=_NegZeroProj(), in_proj_b=_NegZeroProj())
            )
            with physical_recurrent_gates([fake_block], {0: tables[0]}, lambda: (0, None)):
                out_neg_zero = fake_block.linear_attn.in_proj_a(probe_x[:, :1, :])
                self.assertTrue(same_bytes(out_neg_zero, neg_zero))
                self.assertTrue(bool(torch.signbit(out_neg_zero[0, 0, 0]).item()))
        self.assertIsNot(lin0.in_proj_a.forward, orig_a)

        base_out, _ = serial(eng, None, [(BASE, [3, 7, 11, 15])])
        self.assertTrue(same_bytes(base_out.logits[0, -1], stock_logits))
        for ref_t, got_t in zip(stock_cache, resident_tensors(base_out.cache), strict=True):
            self.assertTrue(same_bytes(ref_t, got_t))

        [frontier_base] = forward_slot_batch(eng, [FrontierForward(None, None, 0, [3, 7, 11, 15], [BASE] * 4)])
        self.assertTrue(same_bytes(frontier_base.last_logits, stock_logits))

        # Verify ThinkingStance suppresses beta (`sigmoid(b + b_bias) <= 0.03`) while Prefill:ToolObsError opens beta (`> 0.99`).
        observed_b: dict[str, torch.Tensor] = {}
        for bank in (THINK, ERR_OBS):
            captured: list[torch.Tensor] = []
            h = lin0.in_proj_b.register_forward_hook(lambda _m, _a, out: captured.append(out.detach().float()))
            try:
                serial(eng, None, [(bank, [3, 7, 11])])
            finally:
                h.remove()
            observed_b[bank] = torch.sigmoid(captured[0])
        self.assertLessEqual(float(observed_b[THINK].max().item()), 0.03)
        self.assertGreaterEqual(float(observed_b[ERR_OBS].min().item()), 0.99)

    def test_mount_replace_unmount_restoration_and_failed_restore_poisoning(self) -> None:
        eng = _stock_engine(torch.bfloat16)
        layers = eng.model.model.layers
        stock_out, _ = serial(eng, None, [(BASE, [4, 8, 12])])
        stock_logits = stock_out.logits[0, -1].clone()
        stock_rec0 = stock_out.cache.get_recurrent_state(0).clone()

        with TemporaryDirectory() as tmp:
            m_path = Path(tmp) / "cartridge.json"
            m_path.write_text(json.dumps(_mixed_swiglu_and_recurrent_manifest()), encoding="utf-8")
            with patch.object(eng, "model", wraps=eng.model):
                pass
            eng.model.config._name_or_path = "synthetic"
            with patch("qwen_worker.engine.compute_measured_worker_hello", return_value=(
                {"canonical_model_family": "qwen3.5", "capabilities": ["isolated_kv_slots", "frontier_slot_batch"]},
                None,
            )):
                receipt = eng.reload_cartridge(m_path, reset_slots=True)
                self.assertTrue(receipt["cartridge_mounted"])
                self.assertEqual(receipt["available_banks"], sorted([READ, PLAN_READ, THINK, ERR_OBS]))
                for lid in (0, 2):
                    self.assertIn("forward", vars(layers[lid].linear_attn.in_proj_a))
                    self.assertIn("forward", vars(layers[lid].linear_attn.in_proj_b))

                steered_out, _ = serial(eng, None, [(THINK, [4, 8, 12])])
                self.assertFalse(same_bytes(steered_out.cache.get_recurrent_state(0), stock_rec0))

                unmounted = eng.reload_cartridge(None, reset_slots=True)
                self.assertFalse(unmounted["cartridge_mounted"])
                self.assertEqual(unmounted["available_banks"], [])
                self.assertIsNone(unmounted["mounted_banks_sha256"])

        for lid in (0, 2):
            self.assertNotIn("forward", vars(layers[lid].linear_attn.in_proj_a))
            self.assertNotIn("forward", vars(layers[lid].linear_attn.in_proj_b))
            self.assertFalse(layers[lid].linear_attn.in_proj_a._forward_hooks)
            self.assertFalse(layers[lid].linear_attn.in_proj_b._forward_hooks)
        self.assertEqual(eng.extended_intermediate_size, 32)
        restored_out, _ = serial(eng, None, [(BASE, [4, 8, 12])])
        self.assertTrue(same_bytes(restored_out.logits[0, -1], stock_logits))
        self.assertTrue(same_bytes(restored_out.cache.get_recurrent_state(0), stock_rec0))

        # Verify a restoration failure raises ProjectionRestoreError and triggers the worker poison callback.
        class _UnrestorableProj:
            def __init__(self) -> None:
                self.weight = torch.zeros((2, 16), dtype=torch.bfloat16)
                self.bias = None
                self.armed = False

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x[:, :, :2]

            def __delattr__(self, name: str) -> None:
                if name == "forward" and self.armed:
                    raise RuntimeError("simulated delattr failure")
                super().__delattr__(name)

        bad_a = _UnrestorableProj()
        bad_b = _UnrestorableProj()
        bad_layer = SimpleNamespace(linear_attn=SimpleNamespace(in_proj_a=bad_a, in_proj_b=bad_b))
        _, _, bad_tables = build_recurrent_gate_tables(
            [bad_layer], {THINK: {0: (torch.ones(2), -torch.ones(2))}}, include_pad_col=False
        )
        poisoned: list[str] = []
        with self.assertRaises(ProjectionRestoreError):
            with physical_recurrent_gates(
                [bad_layer], bad_tables, lambda: (1, None), on_restore_error=lambda e: poisoned.append(str(e))
            ):
                bad_a.armed = True
        self.assertEqual(len(poisoned), 1)

    def test_mixed_bank_ragged_frontier_gather_and_padding_neg_inf(self) -> None:
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                eng = _stock_engine(dtype)
                eng._load_and_widen_cartridge_bundle(_mixed_swiglu_and_recurrent_manifest())
                eng._mount_bank(BASE)
                layers = eng.model.model.layers

                # Warm prefixes of differing lengths [2, 4, 0] + ragged mixed-bank queries:
                # Lane 0: THINK (len 4, 0 pad), Lane 1: Prefill:ToolObsError (len 2, 2 pad), Lane 2: Base (len 3, 1 pad).
                pref0 = serial(eng, None, [(BASE, [2, 3])])[0].cache
                pref1 = serial(eng, None, [(READ, [5, 6, 7, 8])])[0].cache
                lane_specs = [
                    (pref0, 2, [11, 12, 13, 14], [THINK] * 4),
                    (pref1, 4, [17, 18], [ERR_OBS] * 2),
                    (None, 0, [21, 22, 23], [BASE, PLAN_READ, BASE]),
                ]
                expected = [
                    serial(eng, _clone_past_key_values(pkv), list(zip(banks, [[t] for t in toks], strict=True)))[0]
                    for pkv, _, toks, banks in lane_specs
                ]
                rows = [
                    FrontierForward(_clone_past_key_values(pkv), None, plen, toks, banks)
                    for pkv, plen, toks, banks in lane_specs
                ]

                # Confirm zero `_delta_hooks` are registered during the ragged forward while padded cells get `-inf`
                # on BOTH gated layer 0 AND ungated layer 2.
                hook_counts_during_forward: list[tuple[int, int]] = []
                orig_l0_a = layers[0].linear_attn.in_proj_a.forward
                orig_l2_a = layers[2].linear_attn.in_proj_a.forward
                seen_outputs: dict[int, torch.Tensor] = {}

                def spy(lid: int, fn):
                    def wrapped(x: torch.Tensor) -> torch.Tensor:
                        hook_counts_during_forward.append(
                            (
                                len(layers[lid].linear_attn.in_proj_a._forward_hooks),
                                len(layers[lid].linear_attn.in_proj_b._forward_hooks),
                            )
                        )
                        out = fn(x)
                        seen_outputs[lid] = out.detach().clone()
                        return out

                    return wrapped

                with ExitStack() as spy_stack:
                    spy_stack.callback(setattr, layers[0].linear_attn.in_proj_a, "forward", orig_l0_a)
                    spy_stack.callback(setattr, layers[2].linear_attn.in_proj_a, "forward", orig_l2_a)
                    layers[0].linear_attn.in_proj_a.forward = spy(0, orig_l0_a)
                    layers[2].linear_attn.in_proj_a.forward = spy(2, orig_l2_a)
                    results = forward_slot_batch(eng, rows)

                self.assertEqual(hook_counts_during_forward, [(0, 0), (0, 0)])
                for lid in (0, 2):
                    out_a = seen_outputs[lid]
                    self.assertEqual(tuple(out_a.shape), (3, 4, 2))
                    self.assertTrue(torch.isfinite(out_a[0, :4]).all())
                    self.assertTrue(torch.isfinite(out_a[1, :2]).all())
                    self.assertTrue((out_a[1, 2:] == float("-inf")).all())
                    self.assertTrue(torch.isfinite(out_a[2, :3]).all())
                    self.assertTrue((out_a[2, 3:] == float("-inf")).all())

                tol = {"atol": 0.025, "rtol": 0.025} if dtype == torch.bfloat16 else {"atol": 1e-5, "rtol": 2e-5}
                for got, ref in zip(results, expected, strict=True):
                    self.assertEqual(got.batch_width, 3)
                    torch.testing.assert_close(got.last_logits, ref.logits[0, -1], **tol)
                    for ref_t, got_t in zip(resident_tensors(ref.cache), resident_tensors(got.past_key_values), strict=True):
                        torch.testing.assert_close(got_t, ref_t, **tol)

    def test_mixed_bank_staggered_raw_decode_session_uses_zero_hooks(self) -> None:
        eng = _stock_engine(torch.float32)
        scalar = _stock_engine(torch.float32)
        manifest = _mixed_swiglu_and_recurrent_manifest()
        eng._load_and_widen_cartridge_bundle(manifest)
        scalar._load_and_widen_cartridge_bundle(manifest)
        eng._mount_bank(BASE)
        scalar._mount_bank(BASE)

        # Three lanes with different prompt lengths, mixed banks (`THINK`, `ERR_OBS`, `BASE`), and staggered budgets `[3, 1, 2]`.
        requests = [
            {
                "op": "generate_raw_tokens",
                "kv_slot": "lane_think",
                "bank": THINK,
                "phase": "ThinkingBody",
                "prompt_token_ids": [3, 4, 5],
                "max_new_tokens": 3,
                "temperature": 0.0,
                "allowed_vocab_bounds": [10, 20],
            },
            {
                "op": "generate_raw_tokens",
                "kv_slot": "lane_err",
                "bank": ERR_OBS,
                "phase": "ThinkingBody",
                "prompt_token_ids": [7],
                "max_new_tokens": 1,
                "temperature": 0.0,
                "allowed_vocab_bounds": [10, 20],
            },
            {
                "op": "generate_raw_tokens",
                "kv_slot": "lane_base",
                "bank": BASE,
                "phase": "ThinkingBody",
                "prompt_token_ids": [9, 10],
                "max_new_tokens": 2,
                "temperature": 0.0,
                "allowed_vocab_bounds": [10, 20],
            },
        ]
        batch_reply = run_frontier_batch(eng, {"op": "frontier_slot_batch", "requests": requests}, lambda _r: ((), False))
        self.assertEqual(batch_reply["actual_max_batch_size_by_operation"]["raw"], 3)
        for lid in (0, 2):
            self.assertFalse(eng.model.model.layers[lid].linear_attn.in_proj_a._forward_hooks)
            self.assertFalse(eng.model.model.layers[lid].linear_attn.in_proj_b._forward_hooks)
        self.assertIsNone(eng._recurrent_routing_override)

        for req, outcome in zip(requests, batch_reply["outcomes"], strict=True):
            ref = handle_worker_request(scalar, req)
            self.assertEqual(outcome["response"]["emitted_token_ids"], ref["emitted_token_ids"])
            slot_b = eng._kv_slots[req["kv_slot"]]
            slot_s = scalar._kv_slots[req["kv_slot"]]
            torch.testing.assert_close(slot_b.last_logits, slot_s.last_logits, atol=1e-5, rtol=2e-5)
            for t_b, t_s in zip(resident_tensors(slot_b.past_key_values), resident_tensors(slot_s.past_key_values), strict=True):
                torch.testing.assert_close(t_b, t_s, atol=1e-5, rtol=2e-5)

    def test_worker_common_schema_validation_and_static_routing_stage_forward_contract(self) -> None:
        eng = _stock_engine(torch.bfloat16)
        layers = eng.model.model.layers
        valid = _mmu_only_manifest()
        validate_mlp_bundle_tensors(valid, d_model=16, base_m=32, num_layers=3, layers=layers)

        # Reject legacy `a_bias` / `b_bias` keys, non-linear layer index `1`, non-empty `Base`, and wrong head counts.
        for bad in (
            {**valid, "recurrent_span_gates": {THINK: {"0": {"a_bias": [0.0, 0.0], "b_bias": [0.0, 0.0]}}}},
            {**valid, "recurrent_span_gates": {THINK: {"1": {"in_proj_a_bias": [0.0, 0.0], "in_proj_b_bias": [0.0, 0.0]}}}},
            {**valid, "recurrent_span_gates": {BASE: {"0": {"in_proj_a_bias": [0.0, 0.0], "in_proj_b_bias": [0.0, 0.0]}}}},
            {**valid, "recurrent_span_gates": {THINK: {"0": {"in_proj_a_bias": [0.0], "in_proj_b_bias": [0.0]}}}},
            {**valid, "recurrent_span_gates": {THINK: {"0": {"in_proj_a_bias": [True, 0.0], "in_proj_b_bias": [0.0, 0.0]}}}},
        ):
            with self.assertRaises(ValueError):
                validate_mlp_bundle_tensors(bad, d_model=16, base_m=32, num_layers=3, layers=layers)

        staged = validate_and_stage_recurrent_span_gates(
            valid, num_layers=3, d_model=16, layers=layers, compute_dtype=torch.bfloat16, torch_mod=torch
        )
        bank_to_col, pad_col, tables = build_recurrent_gate_tables(layers, staged, include_pad_col=True)
        self.assertEqual(bank_to_col, {ERR_OBS: 1, THINK: 2})
        self.assertEqual(pad_col, 3)

        x = torch.randn(2, 3, 16, dtype=torch.bfloat16)
        with torch.no_grad():
            base_a0 = layers[0].linear_attn.in_proj_a(x)
            routes = torch.tensor([[0, bank_to_col[THINK], pad_col], [bank_to_col[ERR_OBS], 0, pad_col]], dtype=torch.int32)
            with physical_recurrent_gates(layers, tables, StaticRecurrentRouting(routes)):
                routed_a0 = layers[0].linear_attn.in_proj_a(x)
                routed_a2 = layers[2].linear_attn.in_proj_a(x)
        self.assertNotIn("forward", vars(layers[0].linear_attn.in_proj_a))
        self.assertNotIn("forward", vars(layers[2].linear_attn.in_proj_a))
        self.assertTrue(torch.equal(routed_a0[0, 0], base_a0[0, 0]))
        self.assertTrue(torch.equal(routed_a0[0, 1], base_a0[0, 1] + tables[0].in_proj_a_table[bank_to_col[THINK]]))
        self.assertTrue((routed_a0[:, 2] == float("-inf")).all())
        self.assertTrue((routed_a2[:, 2] == float("-inf")).all())


if __name__ == "__main__":
    unittest.main()
