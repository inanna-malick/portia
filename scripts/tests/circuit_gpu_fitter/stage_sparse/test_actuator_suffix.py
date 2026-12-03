"""Prove placement's stock residual reuse keeps the native upper-layer replay."""
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import wraps
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3_5ForCausalLM, Qwen3_5TextConfig

from mech_interp.circuit_gpu_fitter.stage_forward.hooks import capture_actuator_arms, capture_receivers
from mech_interp.circuit_gpu_fitter.stage_forward.mount import StageBankSwitch
from mech_interp.circuit_gpu_fitter.stage_forward.placement import measure_probe
from mech_interp.circuit_gpu_fitter.stage_forward.suffix_replay import ACTUATOR_ARMS, ActuatorTurns
from mech_interp.model_hooks import CartridgeBankMounter
from portia_schemas._json import Field


def _tiny_model(hybrid):
    cfg = dict(vocab_size=53, hidden_size=16, intermediate_size=32, num_hidden_layers=4,
               num_attention_heads=2, num_key_value_heads=1, head_dim=8)
    with torch.random.fork_rng():
        torch.manual_seed(987)
        if hybrid:
            model = Qwen3_5ForCausalLM(Qwen3_5TextConfig(
                **cfg, layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
                linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
                linear_value_head_dim=8, linear_conv_kernel_dim=4,
            )).bfloat16()
        else:
            model = Qwen3ForCausalLM(Qwen3Config(**cfg))
        return model.eval()


@contextmanager
def _candidate_banks(model):
    stage_manifest = {
        "base_intermediate_size": 32, "widened_slots": 1,
        "banks": {"ThinkingStance": {str(layer): [{
            "slot_lo": 32, "slot_hi": 33,
            "w_gate": [[0.25] * 16], "w_up": [[0.5] * 16], "w_down": [[0.2]] * 16,
        }] for layer in (0, 2)}},
    }
    with CartridgeBankMounter(model, stage_manifest) as mounter:
        def install(bank):
            mounter.mount(bank)
            return bank
        yield StageBankSwitch.projected(install, lambda bank: bank, stage_manifest)


@contextmanager
def _count_decoder_work(model, fail_during_suffix=False):
    layers = model.base_model.layers
    mixers = [(getattr(layer, "linear_attn", None) or layer.self_attn) for layer in layers]
    by_module = {id(mixer): i for i, mixer in enumerate(mixers)}
    counts, forwards = Counter(), []
    decoder_type = type(model.base_model)
    real_forward = decoder_type.forward

    @wraps(real_forward)
    def decoder(self, *args, **kwargs):
        forwards.append(tuple(kwargs["input_ids"].shape))
        return real_forward(self, *args, **kwargs)

    def watch(real):
        @wraps(real)
        def run(self, *args, **kwargs):
            if (i := by_module.get(id(self))) is not None:
                counts[i] += 1
                if fail_during_suffix and i == 2 and counts[2] == 2:
                    raise RuntimeError("injected upper-block failure")
            return real(self, *args, **kwargs)
        return run

    with ExitStack() as cleanup:
        cleanup.enter_context(patch.object(decoder_type, "forward", decoder))
        for cls in set(map(type, mixers)):
            cleanup.enter_context(patch.object(cls, "forward", watch(cls.forward)))
        yield counts, forwards


def _history(id, fold, ending):
    return {
        "world_id": id, "role": "positive", "fold": fold, "pack": "fixture",
        "spans": [
            {"requested_bank": "Base", "bank": "Base", "token_ids": [3, 7, 9]},
            {"requested_bank": "ThinkingStance", "bank": "ThinkingStance", "token_ids": ending},
        ],
    }


def _rotation(tensor, sham):
    # Even an in-place local rotate must not affect the other arm's stock operand.
    tensor[2 if sham else 1] += 0.25
    return tensor


class ActuatorSuffixTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.histories = [
            _history("small", "fit", [11]),
            _history("large", "guard", [12, 14, 16]),
            _history("small-again", "fit", [11]),
        ]
        self.contrast = {"tensor": "margin", "promote": [18, 42], "suppress": [11], "history_indices": [1, 0, 2, 0]}
        self.turn = ActuatorTurns(1, _rotation)

    def test_ragged_hybrid_and_qwen3_match_all_arms_with_once_only_lower_blocks(self):
        for hybrid in (False, True):
            model = _tiny_model(hybrid)
            with _candidate_banks(model) as activate:
                for size, shapes in ((1, [(1, 6), (1, 4)]), (8, [(2, 6)])):
                    n_batches = len(shapes)
                    with self.subTest(hybrid=hybrid, batch_size=size), patch.dict(
                        "os.environ", {"PORTIA_STAGE_BATCH_SIZE": str(size)}
                    ):
                        with _count_decoder_work(model) as (counts, forwards):
                            observed, actual = capture_actuator_arms(model, activate, self.histories, self.contrast, self.turn)
                        self.assertEqual(dict(counts), {0: n_batches, 1: n_batches, 2: 3 * n_batches, 3: 3 * n_batches})
                        self.assertEqual(forwards, [shape for shape in shapes for _ in ACTUATOR_ARMS])
                        self.assertEqual(observed, self.histories)

                        for arm in ACTUATOR_ARMS:
                            edit = None if arm == "stock" else (self.turn.layer, lambda state: _rotation(state, arm == "sham"))
                            expected_history, expected = capture_receivers(
                                model, activate, [], self.histories, logit_contrasts=[self.contrast], residual_turn=edit,
                            )
                            self.assertEqual(observed, expected_history)
                            torch.testing.assert_close(actual[arm], expected["margin"], rtol=0, atol=0)
                        self.assertFalse(torch.equal(actual["stock"], actual["turn"]))
                        self.assertFalse(torch.equal(actual["turn"], actual["sham"]))

    def test_probe_entrypoint_uses_suffix_and_preserves_measurement(self):
        model = _tiny_model(True)
        forward = {
            "pass": "predecessors", "histories": self.histories,
            "checkpoint": {"compatibility": {"canonical_model_family": "Qwen/Qwen3.5-0.8B"}},
        }
        envelope = Field({
            "schema_version": "portia-stage-placement-probe-v1", "history_indices": [0, 1, 2],
            "forward": forward, "contrast": {"promote": 2, "suppress": 13},
            "probe": {"rule": "motor", "site": "1", "role": "actuator_transmission", "allocation_sha256": "a" * 64,
                      "predecessor_groups": []},
        })
        with _candidate_banks(model) as activate, patch.dict("os.environ", {"PORTIA_STAGE_BATCH_SIZE": "8"}):
            with _count_decoder_work(model) as (counts, _):
                fast = measure_probe(envelope, model, activate, forward, {}, {})
            self.assertEqual(dict(counts), {0: 1, 1: 1, 2: 3, 3: 3})
            with patch("mech_interp.circuit_gpu_fitter.stage_forward.placement.capture_actuator_arms", return_value=None):
                reference = measure_probe(envelope, model, activate, forward, {}, {})
            self.assertEqual(fast, reference)

    def test_restores_original_blocks_after_a_failed_suffix_and_declines_custom_paths(self):
        model = _tiny_model(True)
        with _candidate_banks(model) as activate, patch.dict("os.environ", {"PORTIA_STAGE_BATCH_SIZE": "8"}):
            with _count_decoder_work(model, fail_during_suffix=True), self.assertRaisesRegex(
                RuntimeError, "injected upper-block failure"
            ):
                capture_actuator_arms(model, activate, self.histories, self.contrast, self.turn)
            for layer in model.base_model.layers:
                self.assertNotIn("forward", vars(layer))
                self.assertFalse(layer._forward_hooks)
                self.assertFalse(layer.mlp._forward_hooks)
            self.assertIsNotNone(capture_actuator_arms(model, activate, self.histories, self.contrast, self.turn))
            self.assertIsNone(capture_actuator_arms(model, lambda bank: bank, self.histories, self.contrast, self.turn))
            intervened = [{**self.histories[0], "intervention": {"reference_prompt_tokens": 3}}, *self.histories[1:]]
            self.assertIsNone(capture_actuator_arms(model, activate, intervened, self.contrast, self.turn))
            handle = model.register_forward_hook(lambda *_: None)
            try:
                self.assertIsNone(capture_actuator_arms(model, activate, self.histories, self.contrast, self.turn))
            finally:
                handle.remove()
