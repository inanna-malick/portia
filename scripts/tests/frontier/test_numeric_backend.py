"""Physical backend identities follow active hardware and kernels, not the host."""
from __future__ import annotations

from inspect import unwrap
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

from qwen_worker.engine import LiveQwen35Engine
from qwen_worker.numerics import _numerical_backend, numerical_backend_sha256
from qwen_worker.protocol import handle_worker_request


def _engine():
    config = Qwen3_5TextConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
        num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_conv_kernel_dim=4,
    )
    eng = LiveQwen35Engine.__new__(LiveQwen35Engine)
    eng.model, eng.torch, eng.device = Qwen3_5ForCausalLM(config).eval(), torch, torch.device("cpu")
    eng.load_dtype = torch.float32
    eng.runtime_provenance = {"measured_hello": {"canonical_model_family": "Qwen/Qwen3.5-0.8B"}}
    return eng


class NumericBackendTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_real_model_attention_resolution_and_wire(self):
        eng = _engine()
        eng.load_dtype = torch.float32
        before = _numerical_backend(eng)
        self.assertIn(before["attention"]["implementation"], {"eager", "sdpa"})
        self.assertTrue(before["attention"]["callable"][0]["module"].startswith("transformers."))
        self.assertEqual(set(before["recurrent"]), {
            "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn", "causal_conv1d_update",
        })
        hello = handle_worker_request(eng, {"op": "hello"})
        physical = hello["provenance"]["numerical_backend_sha256"]
        self.assertRegex(physical, r"^[0-9a-f]{64}$")
        self.assertEqual(physical, numerical_backend_sha256(eng))
        eng.model.config._attn_implementation = "eager" if before["attention"]["implementation"] == "sdpa" else "sdpa"
        self.assertNotEqual(physical, numerical_backend_sha256(eng))

    @staticmethod
    def cuda_props(device):
        return SimpleNamespace(
            name="NVIDIA Test", major=8, minor=9, multi_processor_count=42,
            uuid=f"host-specific-card-{device.index}", total_memory=8 * 2**30,
        )

    def test_cuda_arch_and_policy_but_not_ordinal_or_uuid(self):
        eng = _engine()
        eng.load_dtype = torch.bfloat16
        eng.device = torch.device("cuda", 0)
        with patch.object(torch.cuda, "get_device_properties", side_effect=self.cuda_props), patch(
            "torch.backends.cudnn.version", return_value=123,
        ), patch("torch.backends.cuda.flash_sdp_enabled", return_value=False):
            first = numerical_backend_sha256(eng)
            self.assertRegex(first, r"^[0-9a-f]{64}$")
            eng.device = torch.device("cuda", 1)
            self.assertEqual(first, numerical_backend_sha256(eng))
            with patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(
                name="NVIDIA Test", major=8, minor=0, multi_processor_count=42, uuid="same-card",
            )):
                self.assertNotEqual(first, numerical_backend_sha256(eng))
            with patch("torch.backends.cuda.flash_sdp_enabled", return_value=True):
                self.assertNotEqual(first, numerical_backend_sha256(eng))

    def test_only_active_fla_binding_contributes_to_its_provider_version(self):
        eng = _engine()
        reference = unwrap(hf.torch_chunk_gated_delta_rule)

        def fake_cuda(*args, **kwargs):
            raise AssertionError("fingerprinting must not invoke the numerical kernel")

        fake_cuda.__module__ = "fla.ops.gated_delta_rule"

        def dispatch(*args, **kwargs):
            raise AssertionError("fingerprinting must not invoke the dispatch wrapper")

        dispatch._portia_numerical_dispatch = {"default": reference, "cuda": fake_cuda}
        with patch.multiple(hf, torch_chunk_gated_delta_rule=dispatch, torch_recurrent_gated_delta_rule=dispatch), patch(
            "qwen_worker.numerics.version", return_value="1.0",
        ), patch.object(torch.cuda, "get_device_properties", side_effect=self.cuda_props), patch(
            "torch.backends.cudnn.version", return_value=123,
        ):
            self.assertNotIn("flash-linear-attention", _numerical_backend(eng)["packages"])
            eng.device = torch.device("cuda", 0)
            backend = _numerical_backend(eng)
            chain = backend["recurrent"]["torch_chunk_gated_delta_rule"]
            self.assertEqual(chain[-1]["module"], "fla.ops.gated_delta_rule")
            self.assertEqual(backend["packages"]["flash-linear-attention"], "1.0")
            first = numerical_backend_sha256(eng)
            with patch("qwen_worker.numerics.version", side_effect=lambda name: "2.0" if name == "triton" else "1.0"):
                self.assertNotEqual(first, numerical_backend_sha256(eng))

    def test_configured_external_flash_attention_contributes_its_version(self):
        eng = _engine()
        eng.model.config._attn_implementation = "flash_attention_2"
        eng.device = torch.device("cuda", 0)

        def native(*args, **kwargs):
            raise AssertionError("fingerprinting must not invoke a flash-attention kernel")

        native.__module__ = "flash_attn.flash_attn_interface"
        with patch("qwen_worker.numerics._bound_flash2_callables", return_value={
            name: native for name in ("dense", "varlen", "pad", "unpad")
        }), patch.object(torch.cuda, "get_device_properties", side_effect=self.cuda_props), patch(
            "torch.backends.cudnn.version", return_value=123,
        ):
            with patch("qwen_worker.numerics.version", return_value="1.0"):
                backend = _numerical_backend(eng)
                self.assertEqual(backend["attention"]["implementation"], "flash_attention_2")
                self.assertEqual(backend["packages"]["flash-attn"], "1.0")
                self.assertEqual(
                    backend["attention"]["bottom_right_causal"]["dense"][0]["module"],
                    "flash_attn.flash_attn_interface",
                )
                physical = numerical_backend_sha256(eng)
                self.assertRegex(physical, r"^[0-9a-f]{64}$")
            with patch("qwen_worker.numerics.version", side_effect=lambda name: "2.0" if name == "flash-attn" else "1.0"):
                self.assertNotEqual(physical, numerical_backend_sha256(eng))
        with patch("qwen_worker.numerics._bound_flash2_callables", return_value=None):
            self.assertIsNone(numerical_backend_sha256(eng))

    def test_unmeasurable_device_does_not_claim_shared_physical_identity(self):
        eng = _engine()
        with patch("qwen_worker.numerics._cpu_hardware", side_effect=ValueError("CPU model unavailable")):
            reply = handle_worker_request(eng, {"op": "runtime_metadata"})
        self.assertNotIn("numerical_backend_sha256", reply["provenance"])
