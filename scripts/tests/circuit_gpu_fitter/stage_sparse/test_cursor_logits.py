"""Exercise sparse staged logits against an unchanged full-head reference."""
from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from mech_interp.circuit_gpu_fitter.stage_forward.hooks import capture_receivers
from mech_interp.circuit_gpu_fitter.stage_forward.mount import StageBankSwitch
from mech_interp.circuit_gpu_fitter.stage_forward.placement import _actuator
from mech_interp.sql_organs import cursor_logits
from mech_interp.sql_organs.cursor_logits import CursorLogits, project_cursor_logits
from mech_interp.sql_organs.operational_replay import replay_token_spans
from portia_schemas._json import Field


def _spec(name, promote, suppress, indices):
    return {"tensor": name, "promote": promote, "suppress": suppress, "history_indices": indices}


def _history(tail):
    return {
        "world_id": "one-world", "pack": "fixture", "fold": "fit", "role": "positive",
        "spans": [
            {"requested_bank": "Base", "bank": "Base", "token_ids": [2, 3, 5]},
            {"requested_bank": "ThinkingStance", "bank": "Base", "token_ids": tail},
        ],
    }


def _stock(_bank):
    return "Base"


# Both requested phases intentionally run the unchanged stock projection.
_STOCK_STAGE_SWITCH = StageBankSwitch.projected(_stock, _stock, None)


@contextmanager
def _projection_calls(vocab):
    dense, projected = [], []
    linear = F.linear

    def spy_full(x, weight, bias=None):
        if weight.shape[0] == vocab:
            dense.append(tuple(x.shape))
        return linear(x, weight, bias)

    def spy_projected(x, weight, bias=None):
        projected.append((tuple(x.shape), tuple(weight.shape), None if bias is None else tuple(bias.shape)))
        return linear(x, weight, bias)

    with patch.object(F, "linear", side_effect=spy_full), patch.object(
        cursor_logits, "F", SimpleNamespace(linear=spy_projected)
    ):
        yield projected, dense


class CursorLogitTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_large_tied_biased_bf16_head_projects_only_union_with_duplicate_requests(self):
        vocab, width = 248_320, 8
        embedding = torch.nn.Embedding(vocab, width, dtype=torch.bfloat16)
        head = torch.nn.Linear(width, vocab, dtype=torch.bfloat16)
        head.weight = embedding.weight
        requested = [7, 19, 248_319, 4, 11, 19, 248_319]
        with torch.no_grad():
            head.weight[sorted(set(requested))] = torch.arange(40, dtype=torch.bfloat16).reshape(5, 8) / 8
            head.bias[:] = (torch.arange(vocab) % 9 - 4) / 2
        value = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [8, -6, 4, 2, -8, 4, 6, 8]], dtype=torch.bfloat16)
        with torch.inference_mode(), _projection_calls(vocab) as (projected, dense):
            sparse = project_cursor_logits(head, value, requested)
            self.assertEqual(projected, [((2, 8), (5, 8), (5,))])
            self.assertFalse(dense)
            full = CursorLogits(head(value))
        self.assertEqual(dense, [(2, 8)])
        self.assertIs(head.weight, embedding.weight)
        self.assertEqual(sparse.values.dtype, torch.bfloat16)
        torch.testing.assert_close(sparse.values, full.values[:, sorted(set(requested))], rtol=0, atol=0)
        for lane, spec in enumerate([
            _spec("repeat_promote", [19, 11, 19], [4, 7], [0]),
            _spec("overlap_other_spec", [248_319, 7], [19], [1]),
        ]):
            torch.testing.assert_close(sparse.margin(lane, spec), full.margin(lane, spec), rtol=0, atol=0)

    def test_bounds_are_validated_before_sparse_linear_and_dense_handles_unknown_head(self):
        head = torch.nn.Linear(4, 10)
        values = torch.ones(2, 4)
        with _projection_calls(10) as (projected, dense):
            for ids in ([9, 10, 10], [-1, 1], [False, 2], [2.0, 1]):
                with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "outside checkpoint logits"):
                    project_cursor_logits(head, values, ids)
            self.assertFalse(projected or dense)
            full = project_cursor_logits(head, values, range(10))
            self.assertIsNone(full.token_columns)
            self.assertEqual(dense, [(2, 4)])

        class CustomHead(torch.nn.Linear):
            def forward(self, vector):
                return super().forward(vector) + 2 * torch.arange(self.out_features)

        custom = CustomHead(4, 10)
        with _projection_calls(10) as (projected, dense):
            observed = project_cursor_logits(custom, values, [2, 8])
            self.assertIsNone(observed.token_columns)
            self.assertFalse(projected)
            self.assertEqual(dense, [(2, 4)])
        torch.testing.assert_close(observed.values, custom(values), rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "outside checkpoint logits"):
            observed.margin(0, _spec("bad", [-1], [4], [0]))

    @staticmethod
    def _model():
        with torch.random.fork_rng():
            torch.manual_seed(2026)
            config = Qwen3Config(
                vocab_size=53, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                num_attention_heads=2, num_key_value_heads=1, head_dim=8, tie_word_embeddings=True,
            )
            model = Qwen3ForCausalLM(config).eval()
            model.lm_head.bias = torch.nn.Parameter(torch.linspace(-0.4, 0.4, config.vocab_size))
        return model

    def test_batched_and_forked_stage_keep_lane_local_margins_and_repeat_order(self):
        model = self._model()
        histories = [_history([7]), _history([9, 10]), _history([7])]
        specs = [
            _spec("first", [2, 4], [7], [2, 0, 2]),
            _spec("second", [4, 41], [49, 8], [1, 0]),
        ]
        expected = {}
        with torch.inference_mode():
            full = [CursorLogits(model(torch.tensor([[2, 3, 5, *tail]])).logits[:, -1])
                    for tail in ([7], [9, 10], [7])]
            for spec in specs:
                expected[spec["tensor"]] = torch.stack([full[i].margin(0, spec) for i in spec["history_indices"]])
        for batch_size, shapes in (
            (8, [((2, 16), (6, 16), (6,))]),
            (0, [((1, 16), (6, 16), (6,)), ((1, 16), (4, 16), (4,)), ((1, 16), (3, 16), (3,))]),
        ):
            with self.subTest(batch_size=batch_size), _projection_calls(53) as (projected, dense), patch(
                "mech_interp.circuit_gpu_fitter.stage_forward.hooks.resolve_stage_batch_size", return_value=batch_size,
            ):
                observed, tensors = capture_receivers(model, _STOCK_STAGE_SWITCH, [], histories, logit_contrasts=specs)
                self.assertEqual(projected, shapes)
                self.assertFalse(dense)
                self.assertEqual(observed, histories)
                for name, value in expected.items():
                    torch.testing.assert_close(tensors[name], value, atol=1e-6, rtol=0)

    def test_full_logit_requests_and_head_hooks_keep_native_model_forward(self):
        model = self._model()
        spans = [(None, "Base", [2, 3]), (None, "Base", [5])]
        spec = _spec("margin", [2], [13], [0])
        with _projection_calls(53) as (projected, dense):
            replay_token_spans(model, spans, _stock, lambda *_: None)
            self.assertEqual(len(dense), 2)
            self.assertFalse(projected)
            dense.clear()
            replay_token_spans(model, spans, _stock, lambda *_: None, logits_at=(3,))
            self.assertEqual(len(dense), 1)
            self.assertFalse(projected)
        marker = torch.arange(53)
        handle = model.lm_head.register_forward_hook(lambda _m, _i, out: out + marker)
        try:
            expected = replay_token_spans(model, spans, _stock, lambda *_: None).logits[:, -1]
            with _projection_calls(53) as (projected, dense):
                obtained = replay_token_spans(model, spans, _stock, lambda *_: None, logits_at={3: (2, 13)})
            self.assertEqual(dense, [(1, 1, 16)])
            self.assertFalse(projected)
            torch.testing.assert_close(CursorLogits(obtained.logits[:, -1]).margin(0, spec),
                                       CursorLogits(expected).margin(0, spec), rtol=0, atol=0)
        finally:
            handle.remove()

    def test_actuator_projects_only_two_tokens_in_each_physical_arm(self):
        model = self._model()
        histories = [_history([7]), _history([9, 10])]
        contrast = Field({"promote": 2, "suppress": 13})
        capture = partial(capture_receivers, model, _STOCK_STAGE_SWITCH)
        with _projection_calls(53) as (projected, dense):
            observed, measurement = _actuator(capture, model, _STOCK_STAGE_SWITCH, histories, 0, contrast)
        self.assertEqual(observed, histories)
        self.assertEqual(projected, [((2, 16), (2, 16), (2,))] * 3)
        self.assertFalse(dense)
        with patch.object(cursor_logits, "can_project_cursor_logits", return_value=False):
            _, full = _actuator(capture, model, _STOCK_STAGE_SWITCH, histories, 0, contrast)
        for key, value in full["worlds"]["one-world"].items():
            self.assertAlmostEqual(value, measurement["worlds"]["one-world"][key], places=6)
