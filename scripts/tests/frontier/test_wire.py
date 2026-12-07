"""Named frontier replies, warm state, finished lanes, masks and error scope."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from copy import copy
from itertools import groupby
from types import SimpleNamespace
from typing import NamedTuple
import unittest
from unittest.mock import patch

import torch
from transformers import modeling_flash_attention_utils as hf_flash
from transformers.cache_utils import DynamicLayer

from qwen_worker import frontier
from qwen_worker.frontier import banks as frontier_banks
from qwen_worker.frontier import cache as frontier_cache
from qwen_worker.frontier.cache import FrontierWorkerError
from qwen_worker.protocol import handle_worker_request
from qwen_worker.siblings import raw_tokens as scalar_raw
from worker_common.grammar import llguidance

from .test_flash_attention import _CpuFlashWitness
from .test_hybrid_cache import BASE, READ, THINK, engine, resident_tensors, same_bytes


class _Tokenizer:
    eos_token_id = 0
    bos_token_id = None
    pad_token_id = 0
    special_token_ids = all_special_ids = [0, 63]
    tokens = [b"<eos>", b"\xc3", b"\xa9</", b"think>"] + [bytes([i + 32]) for i in range(4, 63)] + [b"</think>"]
    backend_tokenizer = SimpleNamespace(token_to_id={"</think>": 63}.get)

    def __len__(self):
        return len(self.tokens)

    def __call__(self, text):
        return self.encode(text)

    def encode(self, text, add_special_tokens=False):
        return [self.tokens.index(bytes([b])) for b in text.encode()]

    def decode(self, tids, **kwargs):
        return b"".join(self.tokens[t] for t in tids).decode("utf-8", errors="replace")


def _engine(dtype=torch.float32, attention=None):
    eng = engine(dtype)
    if attention:
        eng.model.config._attn_implementation = attention
    eng.tokenizer = _Tokenizer()
    eng.ll_tokenizer = llguidance.LLTokenizer(llguidance.TokenizerWrapper(eng.tokenizer))
    eng.manifest_mode_grammars = {}
    eng.runtime_provenance = {"measured_hello": {"capabilities": list(eng._worker_capabilities())}}
    return eng


def _batch(eng, *requests, raw=False):
    response = handle_worker_request(eng, {
        "op": "generate_raw_tokens_slots_batch" if raw else "frontier_slot_batch",
        "requests": list(requests),
    })
    return response["actual_max_batch_size_by_operation"], {
        o["kv_slot"]: o["response"] for o in response["outcomes"]
    }


def _prefill(kv_slot, ids, bank=BASE, **kwargs):
    return {"op": "prefill", "kv_slot": kv_slot, "token_batches": [ids], "bank": bank, **kwargs}


class _SlotSnapshot(NamedTuple):
    tensors: tuple
    cache: object
    tokens: tuple
    banks: tuple
    logits_bank: str
    kv_banks_sha: str | None
    phase: str
    digest: bytes
    receipt: str | None
    prefix_hash: bytes
    hashed_tokens: int
    utf8_state: tuple


def _slot_snapshot(slot):
    tensors = (*resident_tensors(slot.past_key_values), slot.last_logits)
    # Computing a digest can catch the rolling hash up. Observe it through
    # a copy so that comparing snapshots cannot conceal a hash-state change.
    view = copy(slot)
    view._prefix_hash = slot._prefix_hash.copy()
    return _SlotSnapshot(
        tuple((tensor, tensor.data_ptr(), tensor.untyped_storage().data_ptr(), tensor.clone()) for tensor in tensors),
        slot.past_key_values, tuple(slot.session_token_ids), tuple(slot.session_token_banks), slot.last_logits_bank,
        slot.kv_banks_sha256, slot.phase, view.prefix_digest(), view.resident_prefix_sha256(slot.kv_banks_sha256),
        slot._prefix_hash.copy().digest(), slot._hashed_tokens, slot.utf8_decoder.getstate(),
    )


class FrontierWireTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def assert_reply(self, expected, actual):
        expected, actual = dict(expected), dict(actual)
        expected_caps = expected.pop("captured_layers", {})
        actual_caps = actual.pop("captured_layers", {})
        self.assertEqual(expected, actual)
        self.assertEqual(expected_caps.keys(), actual_caps.keys())
        for layer, sites in expected_caps.items():
            for site, data in sites.items():
                torch.testing.assert_close(
                    torch.tensor(data), torch.tensor(actual_caps[layer][site]), atol=1e-6, rtol=2e-5
                )

    def test_warm_clone_mixed_prefill_and_captured_consume(self):
        scalar, batch = _engine(), _engine()
        hello = handle_worker_request(batch, {"op": "hello"})
        self.assertIn("frontier_slot_batch", hello["provenance"]["measured_hello"]["capabilities"])
        self.assertEqual(hello["frontier_max_batch_size"], 8)
        a, b = _prefill("a", [4, 8, 9]), _prefill("b", [6, 8, 9, 10], THINK)
        _, results = _batch(batch, a, b)
        for req in (a, b):
            self.assert_reply(handle_worker_request(scalar, req), results[req["kv_slot"]])
        clone = {"op": "clone_kv_slot", "src_kv_slot": "a", "dst_kv_slot": "child"}
        self.assertEqual(handle_worker_request(scalar, clone), handle_worker_request(batch, clone))
        captured = {"capture_layers": [0, 2, 99], "capture_residual": True}
        append = _prefill("child", [7, 13, 14], READ, **captured)
        step = {"op": "consume_token", "kv_slot": "b", "bank": THINK, "token_id": 30, **captured}
        bad = _prefill("bad", [10_000], reset_kv=True)
        widths, results = _batch(batch, bad, append, step)
        self.assertEqual(widths, {"prefill": 2, "raw": 0, "constrained": 2})
        self.assertEqual(results["bad"]["error_kind"], "slot_poisoned")
        self.assertEqual(results["bad"]["kv_slot"], "bad")
        for req in (append, step):
            name = req["kv_slot"]
            self.assert_reply(handle_worker_request(scalar, req), results[name])
            self.assertEqual(scalar._kv_slots[name].prefix_digest(), batch._kv_slots[name].prefix_digest())
        self.assertEqual(batch._kv_slots["a"].session_token_ids, [4, 8, 9])
        _, recovered = _batch(batch, _prefill("bad", [11], reset_kv=True))
        self.assertEqual(recovered["bad"]["token_ids"], [11])

    def test_staggered_early_stop_lanes_match_scalar_bf16_and_flash_varlen(self):
        for dtype in (torch.float32, torch.bfloat16):
            for attention in ("eager", "sdpa", "flash_attention_2"):
                for temperature in (0, 0.7):
                    with self.subTest(dtype=dtype, attention=attention, temperature=temperature):
                        self._check_staggered_raw_span(dtype, attention, temperature)

    def _check_staggered_raw_span(self, dtype, attention, temperature):
        witness = _CpuFlashWitness()
        with ExitStack() as stack:
            if attention == "flash_attention_2":
                stack.enter_context(patch.object(frontier_cache, "native_flash2_supported", return_value=True))
                stack.enter_context(patch.object(hf_flash, "lazy_import_flash_attention", side_effect=witness.bound_ops))
            scalar, eng, repeat = (_engine(dtype, attention) for _ in range(3))
            names = ("native", "long", "lexical", "cap")
            raw = []
            for lane, (name, prefill_len, budget) in enumerate(
                zip(names, (2, 5, 0, 7), (12, 12, 12, 7), strict=True)
            ):
                # The cold lane needs one input token to produce its first logits.
                prefill = _prefill(name, list(range(7, 7 + prefill_len)), THINK)
                for worker in (scalar, eng, repeat):
                    handle_worker_request(worker, prefill)
                raw.append({
                    "op": "generate_raw_tokens", "kv_slot": name, "prefix_slot_id": name,
                    "append_token_ids": [] if prefill_len else [17],
                    "phase": "ThinkingBody", "bank": THINK, "temperature": temperature, "seed": 1433,
                    "max_new_tokens": budget, "stop_token_ids": [63],
                    # Tag the lane with a real sampler setting. The scripted
                    # scorer already masks every token below 4.
                    "allowed_vocab_bounds": [lane, 63],
                    "consume_final_token": name != "cap",
                })
            forced = {"native": {3: 63}, "lexical": {1: 1, 2: 2, 3: 3}}
            batch_steps, scalar_steps = Counter(), Counter()
            draw_raw_tokens = frontier.draw_raw_tokens
            sample_with_generator = scalar_raw._sample_with_generator

            def ordinary(logits):
                scores = logits.clone()
                scores[..., :4] = scores[..., 63:] = float("-inf")
                return scores

            def batch_draw(worker, draws, logits):
                result = draw_raw_tokens(worker, draws, ordinary(logits))
                for index, draw in enumerate(draws):
                    name = names[draw.bounds[0]]
                    batch_steps[name] += 1
                    result[index] = forced.get(name, {}).get(batch_steps[name], result[index])
                return result

            def scalar_draw(logits, **kwargs):
                name = scalar._active_kv_slot_id
                scalar_steps[name] += 1
                token = sample_with_generator(ordinary(logits), **kwargs)
                return forced.get(name, {}).get(scalar_steps[name], token)

            with patch.object(scalar_raw, "_sample_with_generator", side_effect=scalar_draw):
                expected = {r["kv_slot"]: handle_worker_request(scalar, r) for r in raw}
            witness.packed_calls.clear()
            frozen_checks = Counter()
            frozen_states = {}

            def observe_frozen_state(_model, _args, kw, output):
                if tuple(kw["input_ids"].shape) != (4, 1):
                    return
                for row, name, stop_at, prefix_len in (
                    (0, "native", 3, 2), (2, "lexical", 3, 1), (3, "cap", 7, 7),
                ):
                    step = batch_steps[name]
                    # Native delimiter and cap don't consume their last draw,
                    # whereas the final lexical BPE token does.
                    checkpoint = stop_at if name == "lexical" else stop_at - 1
                    if step < checkpoint:
                        continue
                    # The 7-wide warm prefix and 1-column ragged prefill
                    # leave every real prefix right-aligned at column 8.
                    retained = tuple(
                        tensor[row:row + 1, :, 8 - prefix_len:8 + checkpoint]
                        if i in (2, 3) else tensor[row:row + 1]
                        for i, tensor in enumerate(resident_tensors(output.cache))
                    )
                    if name not in frozen_states:
                        frozen_states[name] = (tuple(t.clone() for t in retained), output.logits[row, -1].clone())
                    else:
                        for old, new in zip(frozen_states[name][0], retained, strict=True):
                            self.assertTrue(same_bytes(old, new), f"{name} changed after stopping")
                        frozen_checks[name] += 1

            with patch.object(frontier, "draw_raw_tokens", side_effect=batch_draw):
                hook = eng.model.register_forward_hook(observe_frozen_state, with_kwargs=True)
                try:
                    widths, replies = _batch(eng, *raw, raw=True)
                finally:
                    hook.remove()
            self.assertEqual(widths["raw"], 4)
            self.assertEqual(batch_steps, {"native": 3, "long": 12, "lexical": 3, "cap": 7})
            self.assertEqual(batch_steps, scalar_steps)
            self.assertEqual(replies, expected)
            self.assertEqual(replies["native"]["stop_reason"], {"kind": "stop_token", "token_id": 63})
            self.assertEqual(replies["native"]["seq_len_after"], 4)
            self.assertEqual(replies["lexical"]["stop_reason"], {"kind": "stop_delimiter"})
            self.assertEqual(replies["lexical"]["text"], "é</think>")
            self.assertEqual(replies["lexical"]["emitted_token_ids"], [1, 2, 3])
            self.assertEqual(replies["lexical"]["seq_len_after"], 4)
            for name in ("cap", "long"):
                self.assertEqual(replies[name]["stop_reason"], {"kind": "length_cap_censored"})
            self.assertEqual(replies["cap"]["seq_len_after"], 13)
            self.assertEqual(replies["long"]["seq_len_after"], 17)
            self.assertEqual(frozen_checks, {"native": 10, "lexical": 9, "cap": 6})
            if attention == "flash_attention_2":
                self.assertTrue(any(q == [1, 1, 1, 1] and k == [3, 6, 2, 8]
                                    for q, k in witness.packed_calls), witness.packed_calls)
            for name in names:
                self._assert_raw_slot_parity(scalar._kv_slots[name], eng._kv_slots[name], dtype)
                if name in frozen_states:
                    saved, last_logits = frozen_states[name]
                    slot = eng._kv_slots[name]
                    for old, new in zip(saved, resident_tensors(slot.past_key_values), strict=True):
                        self.assertTrue(same_bytes(old, new), f"{name} scattered the wrong stop state")
                    self.assertTrue(same_bytes(last_logits, slot.last_logits), f"{name} lost stop logits")

            batch_steps.clear()
            with patch.object(frontier, "draw_raw_tokens", side_effect=batch_draw):
                self.assertEqual(_batch(repeat, *raw, raw=True), (widths, replies))
            for name in names:
                self._assert_raw_slot_parity(eng._kv_slots[name], repeat._kv_slots[name], dtype, exact=True)

            # Use the actual post-span tensors, including pre-stop logits,
            # rather than rebuilding from a printed token trace.
            for step in (
                {"op": "consume_token", "token_id": 63},
                {"op": "sample_token", "phase": "PayloadBody", "grammar_spec": {"LarkGrammar": 'start: "A"'}},
            ):
                request = {"kv_slot": "native", "bank": THINK, **step}
                expected = handle_worker_request(scalar, request)
                _, outcome = _batch(eng, request)
                self.assertEqual(expected, outcome["native"])
                self._assert_raw_slot_parity(scalar._kv_slots["native"], eng._kv_slots["native"], dtype)

    def _assert_raw_slot_parity(self, expected, actual, dtype, *, exact=False):
        with self.subTest(prefix=expected.session_token_ids):
            self.assertEqual(expected.session_token_ids, actual.session_token_ids)
            self.assertEqual(expected.session_token_banks, actual.session_token_banks)
            self.assertEqual(expected.prefix_digest(), actual.prefix_digest())
            self.assertEqual(expected.last_logits_bank, actual.last_logits_bank)
            self.assertEqual(expected.past_key_values.get_seq_length(), actual.past_key_values.get_seq_length())
            # Ordinary B=4 one-token forwards already round Conv1d by one
            # BF16 unit at 1.0 (0.0078125) vs scalar on default CPU SDPA.
            # Apply the existing hybrid test's BF16 logit envelope across
            # widths, and allow 1e-6 near zero after repeated FP32 forwards.
            atol, rtol = (0.012, 0.016) if dtype == torch.bfloat16 else (1e-6, 2e-5)
            for ref, got in zip(
                (*resident_tensors(expected.past_key_values), expected.last_logits),
                (*resident_tensors(actual.past_key_values), actual.last_logits),
                strict=True,
            ):
                if exact:
                    self.assertEqual(ref.shape, got.shape)
                    self.assertEqual(ref.dtype, got.dtype)
                    self.assertTrue(same_bytes(ref, got), "identical cohort changed tensor bytes")
                else:
                    torch.testing.assert_close(ref, got, atol=atol, rtol=rtol)

    def _assert_slot_unchanged(self, before, slot):
        after = _slot_snapshot(slot)
        self.assertIs(before.cache, after.cache)
        self.assertEqual(before[2:], after[2:])
        for old, new in zip(before.tensors, after.tensors, strict=True):
            self.assertEqual(old[1:3], new[1:3])
            self.assertTrue(same_bytes(old[3], new[3]))

    def test_bf16_two_turn_fold_matches_cold_settled_replay(self):
        for dense in (False, True):
            with self.subTest(dense=dense):
                self.check_two_turn_fold(dense)

    def check_two_turn_fold(self, dense):
        eng = engine(torch.bfloat16, dense=dense, vocab_size=272)
        orient, plan = "OrientTrunk", "ModePlan:Read"
        eng.cartridges[orient] = eng.cartridges[THINK]
        eng.cartridges[plan] = eng.cartridges[READ]
        live, cold = "active", "cold"
        opener = "<|im_start|>assistant\n[MODE:"
        # Only the settled opener is tokenized. All other IDs came from the wire.
        eng.tokenizer = SimpleNamespace(encode=lambda text, **_: {opener: [4, 5]}[text])
        pieces = {
            14: " Read", 15: "]", 16: "]\n", 17: "Plan:", 18: "\n", 19: " Inspect",
            20: " rows.", 21: "<sql>", 22: "\n", 23: "SELECT 1;", 24: "SELECT 2;",
            25: "\n</sql>", 26: "<|im_end|>", 198: "\n", 271: "\n\n",
        }
        forwards = []

        def observe(model, args, kwargs):
            forwards.append((eng.active_bank, kwargs["input_ids"].tolist()))

        hook = eng.model.register_forward_pre_hook(observe, with_kwargs=True)
        self.addCleanup(hook.remove)

        def prefill(slot, bank, batches):
            resp = handle_worker_request(eng, {
                "op": "prefill", "kv_slot": slot, "bank": bank, "token_batches": batches,
            })
            self.assertEqual(resp["token_ids"], [t for batch in batches for t in batch])
            return resp["token_ids"]

        def clone(src, dst):
            receipt = handle_worker_request(eng, {
                "op": "clone_kv_slot", "src_kv_slot": src, "dst_kv_slot": dst,
            })
            self.assertTrue(receipt["existed"])
            self.assertFalse(receipt["reprefilled"])
            return receipt

        history = [(BASE, prefill(live, BASE, [[7, 8]]))]
        for turn in (0, 1):
            snap = f"{live}.__pre_turn_{turn}"
            clone(live, snap)
            saved = eng._kv_slots[snap]
            prefill(live, THINK, [[9, 10], [11 + turn, 12]])
            prefill(live, orient, [[271, 13]])  # "\n\n[MODE:"
            # First turn straddles "]\n", second carries "]" separately.
            # Both retain the completing "\n</sql>" token on Base.
            tail = []
            for bank, batches in (
                (orient, [[14]] if turn == 0 else [[14], [15]]),
                (plan, [[16, 17] if turn == 0 else [18, 17], [19, 20, 198]]),
                (READ, [[21, 22], [23 + turn]]),
                (BASE, [[25], [26, 198]]),
            ):
                tail.append((bank, prefill(live, bank, batches)))
            decoded_tail = "".join(pieces[tid] for _, ids in tail for tid in ids)
            self.assertEqual(decoded_tail, f" Read]\nPlan: Inspect rows.\n<sql>\nSELECT {turn + 1};\n</sql><|im_end|>\n")
            self.assertGreater(len(eng._kv_slots[live].session_token_ids), len(saved.session_token_ids))
            clone(snap, live)
            self.assertEqual(eng._kv_slots[live].session_token_ids, saved.session_token_ids)
            self.assertTrue(handle_worker_request(eng, {"op": "drop_kv_slot", "kv_slot": snap})["existed"])
            self.assertNotIn(snap, eng._kv_slots)
            self.assertIsNone(saved.past_key_values)
            self.assertIsNone(saved.last_logits)
            acknowledged = handle_worker_request(eng, {"op": "prefill", "kv_slot": live, "bank": BASE, "text": opener})
            history.append((BASE, acknowledged["token_ids"]))
            for bank, ids in tail:
                history.append((bank, prefill(live, bank, [ids])))
            history.append((BASE, prefill(live, BASE, [[27 + turn]])))  # tool observation
        history.append((THINK, prefill(live, THINK, [[9, 10]])))  # next active opener

        prefill(cold, THINK, [[31]])
        handle_worker_request(eng, {"op": "reset_session", "kv_slot": cold})
        forwards.clear()
        for bank, group in groupby(history, key=lambda span: span[0]):
            prefill(cold, bank, [ids for _, ids in group])
        self.assertEqual(forwards, [(bank, [ids]) for bank, ids in history])
        expected_ids = [t for _, ids in history for t in ids]
        expected_banks = [bank for bank, ids in history for _ in ids]
        for slot_id in (live, cold):
            slot = eng._kv_slots[slot_id]
            self.assertEqual(slot.session_token_ids, expected_ids)
            self.assertEqual(slot.session_token_banks, expected_banks)
            self.assertEqual(slot.last_logits.dtype, torch.bfloat16)
        digest = clone(live, live)["prefix_sha256"]
        self.assertIsNotNone(digest)
        self.assertEqual(clone(cold, cold)["prefix_sha256"], digest)
        a, b = eng._kv_slots[live], eng._kv_slots[cold]
        self.assertTrue(same_bytes(a.last_logits, b.last_logits))
        for left, right in zip(resident_tensors(a.past_key_values), resident_tensors(b.past_key_values), strict=True):
            self.assertTrue(same_bytes(left, right))


    def test_greedy_raw_batched_caps_and_ordered_prefill_spans(self):
        eng = _engine()
        one = {
            "kv_slot": "one", "phase": "ThinkingBody", "bank": THINK, "max_new_tokens": 2,
            "allowed_vocab_bounds": [5, 6], "stop_token_ids": [63],
            "prefill_spans": [
                {"bank": BASE, "token_ids": [9, 10], "reset_kv": True},
                {"bank": THINK, "token_ids": [11]},
            ],
        }
        widths, replies = _batch(eng, one, {**one, "kv_slot": "two", "allowed_vocab_bounds": [6, 7]}, raw=True)
        self.assertEqual(widths["raw"], 2)
        self.assertEqual(replies["one"]["emitted_token_ids"], [5, 5])
        self.assertEqual(replies["two"]["emitted_token_ids"], [6, 6])
        self.assertEqual(eng._kv_slots["one"].session_token_ids, [9, 10, 11, 5, 5])
        self.assertEqual(eng._kv_slots["one"].session_token_banks, [BASE, BASE, THINK, THINK, THINK])

    def test_raw_span_executes_single_gather_and_zero_per_token_scatters(self):
        names = ["a", "b", "c", "d"]
        for persistence, scatters in (("commit_slot", 4), ("discard_ephemeral", 0)):
            with self.subTest(persistence=persistence):
                eng = _engine()
                for i, name in enumerate(names):
                    handle_worker_request(eng, _prefill(name, list(range(7, 9 + i)), THINK))
                eng._mount_bank(BASE)
                shapes = []
                gqa_storage = []

                def check_forward(_module, _args, kwargs):
                    self.assertEqual(scatter.call_count, 0, "scattered before the span ended")
                    shapes.append(tuple(kwargs["input_ids"].shape))

                def check_storage(_module, _args, output):
                    layer = output.cache.layers[1]
                    gqa_storage.append(tuple(t.untyped_storage().data_ptr() for t in (layer.keys, layer.values)))

                hook = eng.model.register_forward_pre_hook(check_forward, with_kwargs=True)
                storage_hook = eng.model.register_forward_hook(check_storage)
                try:
                    with (
                        patch.object(frontier_cache, "_gather_cache", wraps=frontier_cache._gather_cache) as gather,
                        patch.object(frontier_cache, "_scatter_cache", wraps=frontier_cache._scatter_cache) as scatter,
                        patch.object(frontier_cache, "mount_position_banks", wraps=frontier_cache.mount_position_banks) as mount,
                        patch.object(eng, "_apply_bank_weights", wraps=eng._apply_bank_weights) as apply,
                    ):
                        widths, replies = _batch(eng, *[
                            {"kv_slot": name, "prefix_slot_id": name, "phase": "ThinkingBody",
                             "bank": THINK, "max_new_tokens": 16, "allowed_vocab_bounds": [5, 6],
                             "stop_token_ids": [63], "kv_persistence": persistence}
                            for name in names
                        ], raw=True)
                finally:
                    hook.remove()
                    storage_hook.remove()
                self.assertEqual([r.get("emitted_token_ids") for r in replies.values()], [[5] * 16] * 4, replies)
                self.assertEqual(widths["raw"], 4)
                self.assertEqual(shapes, [(4, 1)] * 16)
                self.assertEqual(len(set(gqa_storage)), 1, "GQA reallocated its prefix during decode")
                self.assertEqual(gather.call_count, 1)
                self.assertEqual(scatter.call_count, scatters)
                self.assertEqual(mount.call_count, 1)
                self.assertEqual([args[0] for args, _ in apply.call_args_list], [THINK, BASE])
                self.assertEqual(eng.active_bank, BASE)

    def test_raw_singleton_geometric_gqa_growth_and_ordinary_continuation(self):
        scalar, eng = _engine(), _engine()
        for worker in (scalar, eng):
            handle_worker_request(worker, _prefill("one", [7, 8, 9], THINK))
        storage = []

        def record(_module, _args, output):
            layer = output.cache.layers[1]
            storage.append((layer.keys.untyped_storage(), layer.values.untyped_storage()))
            self.assertEqual(output.cache.get_seq_length(), len(storage) + 3)

        request = {
            "op": "generate_raw_tokens", "kv_slot": "one", "prefix_slot_id": "one", "bank": THINK,
            "phase": "ThinkingBody", "max_new_tokens": 40, "allowed_vocab_bounds": [5, 6],
        }
        hook = eng.model.register_forward_hook(record)
        try:
            widths, replies = _batch(eng, request, raw=True)
        finally:
            hook.remove()
        self.assertEqual(widths["raw"], 1)
        self.assertEqual(len(storage), 40)
        self.assertEqual(replies["one"], handle_worker_request(scalar, request))
        self.assertEqual(replies["one"]["emitted_token_ids"], [5] * 40)
        self.assertEqual(replies["one"]["seq_len_after"], 43)
        for stores in zip(*storage, strict=True):
            self.assertEqual(len(set(stores)), 3)
        slot = eng._kv_slots["one"]
        self.assertIs(type(slot.past_key_values.layers[1]), DynamicLayer)
        self._assert_raw_slot_parity(scalar._kv_slots["one"], slot, torch.float32)
        step = {"op": "consume_token", "kv_slot": "one", "bank": THINK, "token_id": 11}
        self.assertEqual(handle_worker_request(scalar, step), handle_worker_request(eng, step))
        self._assert_raw_slot_parity(scalar._kv_slots["one"], eng._kv_slots["one"], torch.float32)

    def test_raw_preserves_signed_zero_on_warm_zero_query_and_stopped_lane(self):
        eng = _engine()
        for name in ("stopped", "live"):
            handle_worker_request(eng, _prefill(name, [7, 8, 9], THINK))
        cache = eng._kv_slots["stopped"].past_key_values
        before = []
        for i in (0, 2):
            tensor = cache.get_recurrent_state(i)
            with torch.no_grad():
                tensor.fill_(-0.0)
            before.append(tensor.clone())
        states = []

        def check(_module, _args, kw, output):
            states.append((tuple(kw["input_ids"].shape), tuple(
                output.cache.get_recurrent_state(i)[0:1].clone() for i in (0, 2)
            )))

        common = {"bank": THINK, "phase": "ThinkingBody", "max_new_tokens": 2, "stop_token_ids": [63]}
        hook = eng.model.register_forward_hook(check, with_kwargs=True)
        try:
            with patch.object(frontier, "draw_raw_tokens", side_effect=([63, 5], [5])):
                widths, replies = _batch(
                    eng, {**common, "kv_slot": "stopped", "prefix_slot_id": "stopped"},
                    {**common, "kv_slot": "live", "prefix_slot_id": "live", "append_token_ids": [11, 12]},
                    raw=True,
                )
        finally:
            hook.remove()
        self.assertEqual(widths["raw"], 2)
        self.assertEqual([shape for shape, _ in states], [(2, 2), (2, 1), (2, 1)])
        for step, (_, observed) in enumerate(states):
            for i, saved, got in zip((0, 2), before, observed, strict=True):
                self.assertTrue(same_bytes(saved, got), f"recurrent layer {i} changed on forward {step}")
        self.assertEqual(replies["stopped"]["stop_reason"], {"kind": "stop_token", "token_id": 63})
        self.assertEqual(replies["stopped"]["seq_len_after"], 3)
        self.assertEqual(replies["live"]["emitted_token_ids"], [5, 5])
        committed = eng._kv_slots["stopped"].past_key_values
        for i, saved in zip((0, 2), before, strict=True):
            self.assertTrue(same_bytes(saved, committed.get_recurrent_state(i)))

    def test_raw_mixed_prefill_releases_mux_before_homogeneous_decode(self):
        eng = _engine()
        for name in ("left", "right"):
            handle_worker_request(eng, _prefill(name, [7, 8], THINK))
        eng._mount_bank(READ)
        observed = []
        mlp = eng.model.model.layers[1].mlp

        def check(_module, _args, kw):
            observed.append((tuple(kw["input_ids"].shape), eng.active_bank, "forward" in vars(mlp)))

        common = {"bank": THINK, "phase": "ThinkingBody", "max_new_tokens": 4, "allowed_vocab_bounds": [5, 6]}
        hook = eng.model.register_forward_pre_hook(check, with_kwargs=True)
        try:
            with (
                patch.object(frontier_banks, "_physical_mux", wraps=frontier_banks._physical_mux) as mux,
                patch.object(eng, "_apply_bank_weights", wraps=eng._apply_bank_weights) as apply,
            ):
                widths, replies = _batch(eng, *(
                    {**common, "kv_slot": name, "prefill_spans": [
                        {"bank": bank, "token_ids": [9]}, {"bank": THINK, "token_ids": [11]},
                    ]}
                    for name, bank in (("left", BASE), ("right", READ))
                ), raw=True)
        finally:
            hook.remove()
        self.assertEqual(widths["raw"], 2)
        self.assertEqual([r["emitted_token_ids"] for r in replies.values()], [[5] * 4] * 2)
        self.assertEqual(mux.call_count, 1)
        self.assertEqual([args[0] for args, _ in apply.call_args_list], [BASE, THINK, READ])
        self.assertEqual(observed, [((2, 2), BASE, True), *([((2, 1), THINK, False)] * 4)])
        self.assertEqual(eng.active_bank, READ)

    def test_raw_mixed_commit_and_discard_share_immutable_peer_prefix(self):
        scalar, eng = _engine(), _engine()
        for worker in (scalar, eng):
            handle_worker_request(worker, _prefill("source", [7, 8, 9], THINK))
            handle_worker_request(worker, _prefill("write", [11, 13], THINK))
        before = _slot_snapshot(eng._kv_slots["source"])
        self.assertIsNotNone(before.receipt)
        request = {
            "op": "generate_raw_tokens", "prefix_slot_id": "source", "bank": THINK, "phase": "ThinkingBody",
            "allowed_vocab_bounds": [5, 6], "max_new_tokens": 4, "append_token_ids": [17], "temperature": 0,
        }
        commit = {**request, "kv_slot": "write"}
        discard = {**request, "kv_slot": "source", "kv_persistence": "discard_ephemeral"}
        expected = {
            "write": handle_worker_request(scalar, commit),
            "source": handle_worker_request(scalar, discard),
        }
        with patch.object(frontier_cache, "_scatter_cache", wraps=frontier_cache._scatter_cache) as scatter:
            widths, replies = _batch(eng, discard, commit, raw=True)
        self.assertEqual(widths["raw"], 2)
        self.assertEqual(scatter.call_count, 1)
        self.assertEqual(replies, expected)
        self.assertEqual(replies["source"]["seq_len_after"], 3)
        self.assertEqual(replies["write"]["seq_len_after"], 8)
        self._assert_slot_unchanged(before, eng._kv_slots["source"])
        self._assert_raw_slot_parity(scalar._kv_slots["write"], eng._kv_slots["write"], torch.float32)

    def test_raw_mid_forward_failure_cleans_up_or_poison_worker_on_bad_restore(self):
        for fail_restore in (False, True):
            with self.subTest(fail_restore=fail_restore):
                eng = _engine()
                names = ("left", "right")
                for name in names:
                    handle_worker_request(eng, _prefill(name, [7, 8, 9], THINK))
                eng._mount_bank(READ)
                before = {name: _slot_snapshot(eng._kv_slots[name]) for name in names}
                apply_bank = eng._apply_bank_weights

                def apply(bank, *args, **kwargs):
                    if bank == READ and fail_restore:
                        raise RuntimeError("raw restore failed")
                    return apply_bank(bank, *args, **kwargs)

                def interrupt(*_args):
                    raise RuntimeError("raw model failed after cache update")

                requests = [
                    {"kv_slot": name, "prefix_slot_id": name, "bank": THINK, "phase": "ThinkingBody",
                     "max_new_tokens": 3, "allowed_vocab_bounds": [5, 6], "kv_persistence": "discard_ephemeral"}
                    for name in names
                ]
                hook = eng.model.register_forward_hook(interrupt)
                try:
                    with patch.object(eng, "_apply_bank_weights", side_effect=apply):
                        if fail_restore:
                            with self.assertRaisesRegex(FrontierWorkerError, "raw restore failed"):
                                _batch(eng, *requests, raw=True)
                        else:
                            _, replies = _batch(eng, *requests, raw=True)
                            for reply in replies.values():
                                self.assertEqual(reply["error_kind"], "slot_poisoned")
                                self.assertIn("raw model failed", reply["message"])
                finally:
                    hook.remove()
                for layer in eng.model.model.layers:
                    if hasattr(layer, "linear_attn"):
                        self.assertFalse(layer.linear_attn.in_proj_a._forward_hooks)
                        self.assertFalse(layer.linear_attn.in_proj_b._forward_hooks)
                for name in names:
                    self._assert_slot_unchanged(before[name], eng._kv_slots[name])
                if fail_restore:
                    with self.assertRaisesRegex(RuntimeError, "worker_poisoned"):
                        handle_worker_request(eng, _prefill("unrelated", [7]))
                else:
                    self.assertEqual(eng.active_bank, READ)
                    _, replies = _batch(eng, *requests, raw=True)
                    self.assertEqual([r["emitted_token_ids"] for r in replies.values()], [[5] * 3] * 2)

    def test_discard_ephemeral_raw_batch_leaves_caller_slots_bit_identical(self):
        for width in (1, 4):
            for cross_slot, persistence in (
                (False, "discard_ephemeral"), (True, "discard_ephemeral"), (True, "commit_slot"),
            ):
                with self.subTest(width=width, cross_slot=cross_slot, persistence=persistence):
                    scalar, eng = _engine(), _engine()
                    requests, sources = [], []
                    for i in range(width):
                        source, target = f"source{i}", f"target{i}" if cross_slot else f"source{i}"
                        for worker in (scalar, eng):
                            handle_worker_request(worker, _prefill(source, list(range(7, 9 + i)), BASE))
                            if cross_slot:
                                handle_worker_request(worker, _prefill(target, [21, 22, 23, 24], READ))
                        sources.append(source)
                        requests.append({
                            "op": "generate_raw_tokens", "kv_slot": target, "prefix_slot_id": source,
                            "phase": "ThinkingBody", "bank": THINK, "append_token_ids": [11, 12],
                            "max_new_tokens": 8, "seed": 1448, "temperature": 0.7,
                            "stop_token_ids": [63],
                        })
                    expected = [handle_worker_request(scalar, r) for r in requests]
                    immutable = set(sources)
                    if persistence == "discard_ephemeral":
                        immutable.update(r["kv_slot"] for r in requests)
                    for slot in immutable:
                        # A partial UTF-8 piece already owned by the caller
                        # must not be flushed by transient prefill or decode.
                        eng._kv_slots[slot].utf8_decoder.push_token_bytes(b"\xc3")
                    snapshots = {slot: _slot_snapshot(eng._kv_slots[slot]) for slot in immutable}
                    for snapshot in snapshots.values():
                        self.assertIsNotNone(snapshot.receipt)
                    with (
                        patch.object(frontier_cache, "_scatter_cache", wraps=frontier_cache._scatter_cache) as scatter,
                        patch.object(eng, "clone_kv_slot", side_effect=AssertionError("cloned snapshot")),
                    ):
                        widths, outcomes = _batch(
                            eng, *({**r, "kv_persistence": persistence} for r in requests), raw=True,
                        )
                    self.assertEqual(widths["raw"], width)
                    for r, reply in zip(requests, expected, strict=True):
                        slot = r["kv_slot"]
                        if persistence == "discard_ephemeral":
                            reply = {**reply, "seq_len_after": len(snapshots[slot].tokens)}
                        else:
                            self._assert_raw_slot_parity(scalar._kv_slots[slot], eng._kv_slots[slot], torch.float32)
                        self.assertEqual(outcomes[slot], reply)
                    if persistence == "discard_ephemeral":
                        self.assertEqual(scatter.call_count, 0)
                    for slot, before in snapshots.items():
                        self._assert_slot_unchanged(before, eng._kv_slots[slot])

    def test_invalid_raw_lane_does_not_poison_healthy_siblings(self):
        for overrides, physical_width, expected_kind, diagnostic in (
            ({"kv_persistence": "discard"}, 2, "request_error", "kv_persistence"),
            ({"allowed_vocab_bounds": [64, 65]}, 3, "slot_poisoned", "no finite legal Qwen token"),
        ):
            with self.subTest(overrides=overrides):
                scalar, eng = _engine(), _engine()
                names = ("good_a", "bad", "good_b")
                for worker in (scalar, eng):
                    for name in names:
                        handle_worker_request(worker, _prefill(name, [7, 9, 10], THINK))
                requests = [
                    {"op": "generate_raw_tokens", "kv_slot": name, "prefix_slot_id": name, "phase": "ThinkingBody",
                     "bank": THINK, "max_new_tokens": 4, "stop_token_ids": [63]}
                    for name in names
                ]
                requests[1].update(overrides)
                widths, outcomes = _batch(eng, *requests, raw=True)
                self.assertEqual(widths["raw"], physical_width)
                self.assertEqual(outcomes["bad"]["error_kind"], expected_kind)
                self.assertIn(diagnostic, outcomes["bad"]["message"])
                if expected_kind == "request_error":
                    self._assert_raw_slot_parity(scalar._kv_slots["bad"], eng._kv_slots["bad"], torch.float32)
                for request in (requests[0], requests[2]):
                    name = request["kv_slot"]
                    self.assertEqual(outcomes[name], handle_worker_request(scalar, request))
                    self._assert_raw_slot_parity(scalar._kv_slots[name], eng._kv_slots[name], torch.float32)

    def test_malformed_frontier_rows_preserve_warm_slots_and_primary_exception(self):
        eng = _engine()
        for name in ("s_missing_op", "s_bad_slot", "s_clone_conflict", "s_writer"):
            handle_worker_request(eng, _prefill(name, [7, 8, 9], THINK))
        snapshots = {name: _slot_snapshot(eng._kv_slots[name]) for name in ("s_missing_op", "s_bad_slot", "s_clone_conflict")}
        _, outcomes = _batch(
            eng,
            {"kv_slot": "s_missing_op"},
            {"op": "consume_token", "kv_slot": "s_bad_slot", "slot_id": "other", "token_id": 11},
            {"op": "generate_raw_tokens", "kv_slot": "s_clone_conflict", "prefix_slot_id": "s_writer", "max_new_tokens": 1},
            {"op": "consume_token", "kv_slot": "s_writer", "bank": THINK, "token_id": 11},
        )
        for name in ("s_missing_op", "s_bad_slot", "s_clone_conflict"):
            self.assertEqual(outcomes[name]["error_kind"], "request_error", outcomes[name])
            self._assert_slot_unchanged(snapshots[name], eng._kv_slots[name])
        self.assertEqual(outcomes["s_writer"]["status"], "consumed_token")

        eng2 = _engine()
        handle_worker_request(eng2, _prefill("prev", [7], BASE))
        handle_worker_request(eng2, _prefill("a", [4], BASE))
        eng2.select_kv_slot("prev")
        restore_attempts: list[str] = []
        orig_select = eng2.select_kv_slot

        def _stage_fault(engine_arg, _lanes):
            engine_arg.select_kv_slot("a")
            raise ValueError("primary batch fault")

        with (
            patch("qwen_worker.frontier._run_stages", side_effect=_stage_fault),
            patch.object(eng2, "select_kv_slot") as sel,
        ):
            def _fail_on_restore(slot_id):
                restore_attempts.append(slot_id)
                if slot_id == "prev":
                    raise RuntimeError("secondary restore fault")
                return orig_select(slot_id)
            sel.side_effect = _fail_on_restore
            with self.assertRaisesRegex(ValueError, "primary batch fault"):
                _batch(eng2, _prefill("a", [5]))
        self.assertEqual(restore_attempts, ["a", "prev"])

    def test_warm_logit_dtype_error_is_lane_local(self):
        eng = _engine()
        for name in ("healthy", "malformed"):
            handle_worker_request(eng, _prefill(name, [7, 9], THINK))
        bad = eng._kv_slots["malformed"]
        bad.last_logits = bad.last_logits.double()
        widths, replies = _batch(eng, *(
            {"kv_slot": name, "prefix_slot_id": name, "bank": THINK, "max_new_tokens": 1}
            for name in ("healthy", "malformed")
        ), raw=True)
        self.assertEqual(replies["malformed"]["error_kind"], "slot_poisoned")
        self.assertEqual(replies["healthy"]["status"], "generated_raw_tokens")
        self.assertEqual(widths["raw"], 1)
        self.assertEqual(eng._kv_slots["healthy"].last_logits.dtype, torch.float32)

    def test_scalar_ephemeral_raw_leaves_caller_slots_and_selection_unchanged(self):
        for target in ("source", "target"):
            with self.subTest(target=target):
                oracle, eng = _engine(), _engine()
                for worker in (oracle, eng):
                    handle_worker_request(worker, _prefill("source", [7, 8, 9], BASE))
                    handle_worker_request(worker, _prefill("target", [10, 21, 22, 23], READ))
                    handle_worker_request(worker, _prefill("previous", [7, 29], READ))
                    worker._kv_slots["source"].utf8_decoder.push_token_bytes(b"\xc3")
                    worker._kv_slots["target"].utf8_decoder.push_token_bytes(b"\xc3")
                snapshots = {name: _slot_snapshot(eng._kv_slots[name]) for name in ("source", "target", "previous")}
                request = {
                    "op": "generate_raw_tokens", "slot_id": target, "prefix_slot_id": "source",
                    "phase": "ThinkingBody", "bank": THINK, "append_token_ids": [11, 12],
                    "max_new_tokens": 8, "seed": 1448, "temperature": 0.7, "stop_token_ids": [63],
                }
                expected = handle_worker_request(oracle, request)
                reply = handle_worker_request(eng, {**request, "kv_persistence": "discard_ephemeral"})
                self.assertEqual(reply, {**expected, "seq_len_after": len(snapshots[target].tokens)})
                self.assertEqual(eng._active_kv_slot_id, "previous")
                for name, before in snapshots.items():
                    self._assert_slot_unchanged(before, eng._kv_slots[name])

    def test_ephemeral_raw_replays_evicted_prefix_and_ordered_spans(self):
        scalar, direct, eng = _engine(), _engine(), _engine()
        for worker in (scalar, direct, eng):
            handle_worker_request(worker, _prefill("source", [7, 8], BASE))
            handle_worker_request(worker, _prefill("source", [9, 10], THINK))
            handle_worker_request(worker, _prefill("target", [21, 22, 23], READ))
        source = eng._kv_slots["source"]
        source.past_key_values = source.last_logits = None
        source_tokens = tuple(source.session_token_ids)
        source_banks = tuple(source.session_token_banks)
        source_digest = source.prefix_digest()
        target_before = _slot_snapshot(eng._kv_slots["target"])

        # Scalar reconstructs the same source and suffix with ordinary
        # prefill calls, independently of the frontier span assembly.
        self.assertTrue(scalar.clone_kv_slot("source", "target"))
        for bank, tokens in ((THINK, [11, 12]), (READ, [13]), (THINK, [14, 15])):
            handle_worker_request(scalar, _prefill("target", tokens, bank))
        decode = {
            "op": "generate_raw_tokens", "kv_slot": "target", "prefix_slot_id": "target",
            "phase": "ThinkingBody", "bank": THINK, "max_new_tokens": 6, "stop_token_ids": [63],
            "seed": 1121, "temperature": 0.7,
        }
        expected = handle_worker_request(scalar, decode)
        request = {
            **decode, "prefix_slot_id": "source", "kv_persistence": "discard_ephemeral",
            "append_token_ids": [11, 12], "prefill_spans": [
                {"bank": READ, "token_ids": [13]}, {"bank": THINK, "token_ids": [14, 15]},
            ],
        }
        direct_before = {name: _slot_snapshot(direct._kv_slots[name]) for name in ("source", "target")}
        direct_reply = handle_worker_request(direct, request)
        for name, before in direct_before.items():
            self._assert_slot_unchanged(before, direct._kv_slots[name])
        with patch.object(frontier_cache, "_scatter_cache", wraps=frontier_cache._scatter_cache) as scatter:
            widths, outcomes = _batch(eng, request, raw=True)
        self.assertEqual(widths["raw"], 1)
        self.assertEqual(outcomes["target"], {**expected, "seq_len_after": 3})
        self.assertEqual(outcomes["target"], direct_reply)
        self.assertEqual(scatter.call_count, 0)
        self.assertIsNone(source.past_key_values)
        self.assertIsNone(source.last_logits)
        self.assertEqual(source_tokens, tuple(source.session_token_ids))
        self.assertEqual(source_banks, tuple(source.session_token_banks))
        self.assertEqual(source_digest, source.prefix_digest())
        self._assert_slot_unchanged(target_before, eng._kv_slots["target"])

    def test_seeded_raw_and_per_slot_llguidance_against_scalar(self):
        scalar, eng = _engine(), _engine()
        rows = [_prefill("a", [4, 5, 6]), _prefill("b", [33, 32]), _prefill("bad", [13])]
        _batch(eng, *rows)
        for req in rows:
            handle_worker_request(scalar, req)
        raw = [
            {"op": "generate_raw_tokens", "kv_slot": name, "prefix_slot_id": name, "phase": "ThinkingBody",
             "bank": THINK, "seed": seed, "temperature": 0.8, "min_p": 0.2, "top_p": 0.8,
             "max_new_tokens": 4, "stop_token_ids": [63]}
            for name, seed in (("a", 9243), ("b", 452))
        ]
        widths, replies = _batch(eng, *raw)
        self.assertEqual(widths["raw"], 2)
        for req in raw:
            self.assert_reply(handle_worker_request(scalar, req), replies[req["kv_slot"]])
        for step_i in range(2):
            sample = [
                {"op": "sample_token", "kv_slot": name, "bank": READ, "phase": "PayloadBody",
                 "grammar_spec": {"LarkGrammar": f'start: "{text}"'} if step_i == 0 else None,
                 "thinking_sampling": {"seed": 42, "temperature": 0.6}, "capture_layers": [1]}
                for name, text in (("a", "AB"), ("b", "CD"))
            ]
            bad = {"op": "sample_token", "kv_slot": "bad", "bank": READ, "phase": "PayloadBody",
                   "grammar_spec": {"LarkGrammar": 'start: "Z"'} if step_i == 0 else None}
            # Check that llguidance applies both healthy rows to a single score matrix.
            with patch.object(llguidance.torch, "apply_token_bitmask_inplace",
                              wraps=llguidance.torch.apply_token_bitmask_inplace) as mask:
                _, replies = _batch(eng, *sample, bad)
                widths = [args[0].shape[0] for args, _ in mask.call_args_list]
                self.assertTrue(any(w >= 2 for w in widths), widths)
            if step_i == 0:
                self.assertEqual(replies["bad"]["token_piece"], "Z")
            else:
                # It can no longer sample: EOS is outside ordinary payload.
                self.assertEqual(replies["bad"]["error_kind"], "slot_poisoned")
            consumes = []
            for req in sample:
                name = req["kv_slot"]
                expected = handle_worker_request(scalar, req)
                self.assert_reply(expected, replies[name])
                self.assertEqual(expected["token_piece"], ("AB" if name == "a" else "CD")[step_i])
                step = {
                    "op": "consume_token", "kv_slot": name, "bank": READ,
                    "token_id": expected["token_id"], "capture_layers": [1],
                }
                consumes.append(step)
            widths, replies = _batch(eng, *consumes)
            self.assertEqual(widths["constrained"], 2)
            for req in consumes:
                self.assert_reply(handle_worker_request(scalar, req), replies[req["kv_slot"]])

    def test_failed_physical_restoration_invalidates_worker(self):
        eng = _engine()
        with patch("qwen_worker.frontier.forward_slot_batch", side_effect=FrontierWorkerError("restoration failed")):
            with self.assertRaisesRegex(FrontierWorkerError, "restoration failed"):
                _batch(eng, _prefill("good", [4]), _prefill("bad", [5]))
        with self.assertRaisesRegex(RuntimeError, "worker_poisoned"):
            handle_worker_request(eng, {"op": "prefill", "kv_slot": "different", "text": ""})


if __name__ == "__main__":
    unittest.main()
