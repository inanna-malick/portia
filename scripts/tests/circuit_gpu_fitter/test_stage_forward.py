"""Numerical stage observations on stock HF blocks using the public stage-forward entry point."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import torch
from safetensors.torch import load_file
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3_5ForCausalLM, Qwen3_5TextConfig

from mech_interp.circuit_gpu_fitter.stage_forward import _fingerprint, _read_request, measure_stage
from mech_interp.circuit_gpu_fitter.stage_forward.hooks import capture_receivers
from worker_common.checkpoint import compute_framed_tokenizer_sha256, compute_rust_parity_checkpoint_config_sha256


def history(name, banks):
    return {"world_id": name, "pack": "fixture", "fold": "guard", "role": "positive",
            "spans": [{"bank": b, "token_ids": tokens} for b, tokens in banks]}


def receiver(name, layer, hook, indices):
    return {"tensor": name, "layer": layer, "hook": hook, "history_indices": indices}


class StageForwardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.ckpt = self.root / "checkpoint"
        torch.manual_seed(19)
        config = Qwen3Config(vocab_size=24, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                             head_dim=8, tie_word_embeddings=False)
        self.model = Qwen3ForCausalLM(config).to(dtype=torch.bfloat16).eval()
        self.model.save_pretrained(self.ckpt)
        (self.ckpt / "tokenizer.json").write_text("{}")
        self.histories = [
            history("a", [("OrientTrunk", [2, 3]), ("Base", [4])]),
            history("b", [("Base", [2, 3]), ("Base", [4])]),
            history("c", [("Base", [4])]),
        ]
        self.inputs = [receiver(f"receiver.{i}", 1, hook, [0, 1, 2]) for i, hook in enumerate(
            ["pre_mlp_normalized", "residual_after_attention", "resid_pre", "resid_post"])]
        self.manifest = {"base_intermediate_size": 32, "widened_slots": 2,
                         "banks": {"OrientTrunk": {"0": [{
                             "slot_lo": 32, "slot_hi": 33,
                             "w_gate": [[1.] * 16], "w_up": [[1.] * 16], "w_down": [[12.]] + [[0.]] * 15,
                         }]}}, "permanent_static": {}, "mode_grammars": {}}

    def request(self, installed, executable):
        measured = compute_rust_parity_checkpoint_config_sha256(self.ckpt)
        return {"schema_version": "portia-stage-forward-v1", "pass": "deployed", "stage_index": 0,
                "plan_sha256": "d" * 64, "allocation_sha256": "a" * 64, "checkpoint_config_sha256": measured,
                "installed_substrate_sha256": installed, "mounted_groups": [0], "executable_sha256": executable,
                "checkpoint": {"revision": "fixture", "compatibility": {"canonical_model_family": "Qwen/Qwen3-0.6B-Base",
                                "compute_dtype": "bfloat16", "tokenizer_sha256": compute_framed_tokenizer_sha256(self.ckpt),
                                "checkpoint_config_sha256": measured}}, "manifest": self.manifest,
                "histories": self.histories, "inputs": self.inputs}

    def assert_observations(self, response):
        self.assertEqual(response["histories"], self.histories)
        sidecar = self.root / response["sidecar"]["path"]
        self.assertEqual(hashlib.sha256(sidecar.read_bytes()).hexdigest(), response["sidecar"]["sha256"])
        rows = load_file(sidecar)
        self.assertEqual(set(rows), {f["tensor"] for f in self.inputs})
        for states in rows.values():
            self.assertEqual(states.shape, (3, 16))
            self.assertEqual(states.dtype, torch.float64)
        # All three end on the same token and bank. Prior mixed-bank KV changes its receiver.
        self.assertFalse(torch.equal(rows["receiver.1"][0], rows["receiver.1"][1]))
        self.assertFalse(torch.equal(rows["receiver.1"][1], rows["receiver.1"][2]))
        norm = self.model.model.layers[1].post_attention_layernorm
        torch.testing.assert_close(norm(rows["receiver.1"].bfloat16()).double(), rows["receiver.0"], atol=0, rtol=0)

    def test_measured_history_and_bf16_hooks_survive_pinned_local_reload(self):
        # This unit isolates the Rust subprocess; the opt-in sibling exercises its real binary.
        def fingerprint(path, cart, native):
            self.assertIsNone(native)
            self.assertEqual(cart, self.manifest)
            return {"checkpoint_config_sha256": hashlib.sha256((path / "config.json").read_bytes()).hexdigest(),
                    "installed_substrate_sha256": "b" * 64,
                    "executable_sha256": hashlib.sha256(json.dumps(cart, sort_keys=True).encode()).hexdigest()}

        proof = fingerprint(self.ckpt, self.manifest, None)
        req = self.request(proof["installed_substrate_sha256"], proof["executable_sha256"])
        src, dest = self.root / "request.json", self.root / "result.json"
        src.write_text(json.dumps(req))
        with mock.patch("mech_interp.circuit_gpu_fitter.stage_forward._fingerprint", side_effect=fingerprint):
            result = measure_stage(src, dest, checkpoint_path=self.ckpt, device="cpu")
            self.assert_observations(result)
            before = dest.read_bytes()
            req["inputs"][0]["hook"] = "recurrent_input_after_layer_norm"
            src.write_text(json.dumps(req))
            with self.assertRaisesRegex(ValueError, "no recurrent attention"):
                measure_stage(src, dest, checkpoint_path=self.ckpt, device="cpu")
            self.assertEqual(dest.read_bytes(), before)
        req["inputs"][0]["history_indices"] = [len(self.histories)]
        src.write_text(json.dumps(req))
        with self.assertRaisesRegex(ValueError, "integer"):
            _read_request(src)

    def test_recurrent_receiver_is_actual_input_of_hybrid_gated_delta(self):
        cfg = Qwen3_5TextConfig(vocab_size=24, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                num_attention_heads=2, num_key_value_heads=2, head_dim=8,
                                linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
                                linear_value_head_dim=8, linear_conv_kernel_dim=4,
                                layer_types=["linear_attention", "full_attention"])
        model = Qwen3_5ForCausalLM(cfg).eval()
        fields = [receiver("recurrent", 0, "recurrent_input_after_layer_norm", [0])]
        _, rows = capture_receivers(model, lambda bank: bank, fields, [self.histories[0]])
        expected = model.model.layers[0].input_layernorm(model.get_input_embeddings()(torch.tensor([4]))).double()
        torch.testing.assert_close(rows["recurrent"], expected, atol=0, rtol=0)

    @unittest.skipUnless(os.environ.get("PORTIA_STAGE_FORWARD_E2E") == "1", "requires the stage fingerprint CLI")
    def test_public_module_runs_with_rust_physical_readback(self):
        proof = _fingerprint(self.ckpt, self.manifest, None)
        src, dest = self.root / "request.json", self.root / "result.json"
        src.write_text(json.dumps(self.request(proof["installed_substrate_sha256"], proof["executable_sha256"])))
        subprocess.run([sys.executable, "-m", "mech_interp.circuit_gpu_fitter", "--stage-forward", str(src),
                        "--response", str(dest), "--checkpoint", str(self.ckpt), "--device", "cpu"], check=True)
        self.assert_observations(json.loads(dest.read_text()))
