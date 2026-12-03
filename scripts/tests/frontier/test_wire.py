"""Named frontier replies, warm state, finished lanes, masks and error scope."""
from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from qwen_worker.frontier.cache import FrontierWorkerError
from qwen_worker.protocol import handle_worker_request
from worker_common.grammar import llguidance

from .test_hybrid_cache import BASE, READ, THINK, engine, resident_tensors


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


def _engine():
    eng = engine(torch.float32)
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

    def test_finished_thinking_lanes_freeze_and_lexical_close_keeps_utf8(self):
        eng = _engine()
        rows = {"native": [63], "lexical": [1, 2, 3], "length": [9, 9, 9, 9]}
        _batch(eng, *(_prefill(name, [4]) for name in rows))
        snapshots = {}
        physical = []

        def inspect_model(_mod, _args, kwargs):
            physical.append(tuple(kwargs["input_ids"].shape))
            for name, stop_len in (("native", 1), ("lexical", 4)):
                slot = eng._kv_slots[name]
                if len(slot.session_token_ids) == stop_len and name not in snapshots:
                    snapshots[name] = (slot.past_key_values, tuple(t.clone() for t in resident_tensors(slot.past_key_values)))

        hook = eng.model.register_forward_pre_hook(inspect_model, with_kwargs=True)
        self.addCleanup(hook.remove)
        scripted = {id(eng._kv_slots[name]): tokens for name, tokens in rows.items()}
        def choose(_engine, draws):
            return [scripted[id(draw.slot)][len(draw.slot.session_token_ids) - 1] for draw in draws]

        with patch("qwen_worker.frontier.draw_raw_tokens", side_effect=choose):
            widths, replies = _batch(eng, *[
                {"kv_slot": name, "phase": "ThinkingBody", "max_new_tokens": 4, "stop_token_ids": [63]}
                for name in rows
            ], raw=True)
        self.assertEqual(widths["raw"], 2)
        self.assertEqual(physical, [(2, 1), (2, 1), (2, 1), (1, 1)])
        self.assertEqual(replies["native"]["seq_len_after"], 1)
        self.assertEqual(replies["native"]["stop_reason"], {"kind": "stop_token", "token_id": 63})
        self.assertEqual(replies["lexical"]["stop_reason"], {"kind": "stop_delimiter"})
        self.assertEqual(replies["lexical"]["text"], "é</think>")
        self.assertEqual(replies["lexical"]["emitted_token_ids"], [1, 2, 3])
        self.assertEqual(replies["length"]["stop_reason"], {"kind": "length_cap_censored"})
        self.assertEqual(set(snapshots), {"native", "lexical"})
        for name, (cache, frozen) in snapshots.items():
            self.assertIs(eng._kv_slots[name].past_key_values, cache)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(resident_tensors(cache), frozen, strict=True)))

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
