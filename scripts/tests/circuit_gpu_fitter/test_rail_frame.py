"""Bounded stock tensor fixtures for the operator's rail frame proposal."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from safetensors.torch import load_file, save_file
import torch

from mech_interp.circuit_gpu_fitter.rail_capture.frame import _canonical_directions, propose_frame
from worker_common.checkpoint.digests import compute_installed_substrate


class RailFrameTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base = self.root / "base"
        self.base.mkdir()
        (self.base / "config.json").write_text('{"intermediate_size":8}')
        (self.base / "tokenizer.json").write_text("{}")

    def request(self, rare, *, bound, receiver_gain=None):
        # All rows are dense. The first two coordinates cancel only after
        # applying the nonuniform final RMSNorm gain. The last word observes
        # the nominated direction and controls the true worst-token leakage.
        rows = [[1, -0.5, 1 if i % 2 else -1, 1 if i % 3 else -1] for i in range(63)]
        rows.append(rare)
        tensors = {k: torch.tensor(v, dtype=torch.bfloat16) for k, v in {
            "embed.weight": rows, "final.weight": [0, 1, 0, 0],
            "reader_gain.weight": [0, 1, 0, 0],
            "consumer.weight": receiver_gain if receiver_gain is not None else [0, 0, 0, 0],
            "gates.weight": [[1, -0.5, 0, 0]],
            "down.weight": [[0, 0], [0, 0], [1, 0], [0, 1]],
        }.items()}
        # Real indexed shards exercise lazy tensor lookup across physical files.
        names = ["embedding.safetensors", "decoder.safetensors"]
        save_file({"embed.weight": tensors.pop("embed.weight")}, self.base / names[0])
        save_file(tensors, self.base / names[1])
        index = {"weight_map": {"embed.weight": names[0], **{k: names[1] for k in tensors}}}
        (self.base / "model.safetensors.index.json").write_text(json.dumps(index))
        self.spec = {
            "schema_version": "portia-rail-frame-v1", "baseline": compute_installed_substrate(self.base),
            "rank": 1, "hidden_size": 4, "physical_vocab": len(rows), "word_tensor": "embed.weight",
            "final_norm_tensor": "final.weight", "consumer_norm_tensors": ["consumer.weight"],
            "coactive_operands": [
                {"kind": "reader", "tensor": "gates.weight", "norm_tensor": "reader_gain.weight", "index": 0},
                {"kind": "writer", "tensor": "down.weight", "index": 0},
                {"kind": "writer", "tensor": "down.weight", "index": 1},
            ],
            "max_coactive_projection": 0.01, "max_word_projection": bound, "max_reader_norm": 1.1, "amplitude": 0.125, "probe_count": 4,
        }
        request = self.root / "request.json"
        request.write_text(json.dumps(self.spec))
        return request

    def test_rotated_frame_uses_actual_gain_and_reports_worst_word_on_cli(self):
        request = self.request([1, -0.49609375, 1, 1], bound=0.01)
        out = self.root / "proposal.json"
        subprocess.run([
            sys.executable, "-m", "mech_interp.circuit_gpu_fitter", "--request", str(request),
            "--response", str(out), "--checkpoint", str(self.base), "--device", "cpu",
        ], check=True)
        evidence = json.loads(out.read_text())
        frame = evidence["frame"]
        self.assertEqual(frame["claim"], "checked_low_leakage")
        self.assertEqual(frame["wires"], [])
        torch.testing.assert_close(torch.tensor(frame["rail"]), torch.tensor([2**-0.5, 2**-0.5, 0., 0.]))
        self.assertEqual(evidence["largest_token_id"], 63)
        self.assertGreater(evidence["max_bf16_word_projection"], 0.005)
        self.assertLess(evidence["max_bf16_word_projection"], 0.01)
        with self.assertRaises(FileExistsError):
            propose_frame(request, out, self.base, device="cpu")

    def test_dense_table_rejects_rare_over_bound_word_and_ill_conditioned_reader(self):
        out = self.root / "proposal.json"
        # RMS projection across the 64 words is below 0.05; the final token
        # has projection 0.35 even before the BF16 stock transport trial.
        request = self.request([0.25, 0.125, 1, 1], bound=0.2)
        with self.assertRaisesRegex(ValueError, "word projection exceeds"):
            propose_frame(request, out, self.base, device="cpu")
        self.assertFalse(out.exists())
        request = self.request([1, -0.49609375, 1, 1], bound=0.01, receiver_gain=[-0.75, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, "reader norm"):
            propose_frame(request, out, self.base, device="cpu")

    def test_nominal_null_loses_its_bound_after_native_bf16_producer_rounding(self):
        request = self.request([1, -0.5, 1, 1], bound=0.0001)
        embedding = self.base / "embedding.safetensors"
        decoder = self.base / "decoder.safetensors"
        words = load_file(embedding)["embed.weight"].clone()
        words[:, 0] = 6
        save_file({"embed.weight": words}, embedding)
        native = load_file(decoder)
        native["gates.weight"] = torch.tensor([[6., -0.5, 0., 0.]], dtype=torch.bfloat16)
        save_file(native, decoder)
        self.spec["baseline"] = compute_installed_substrate(self.base)
        request.write_text(json.dumps(self.spec))
        # The only allowable unit direction is (1,6)/sqrt(37). Its real-valued
        # word projection vanishes while independent BF16 coordinates leak.
        out = self.root / "proposal.json"
        with self.assertRaisesRegex(ValueError, "BF16="):
            propose_frame(request, out, self.base, device="cpu")
        self.assertFalse(out.exists())

    def test_bf16_producer_and_gain_compensated_consumer_block_rounded_constraint_leaks(self):
        for kind, operand in (("reader", {"norm_tensor": "reader_gain.weight"}), ("writer", {})):
            with self.subTest(kind=kind):
                request = self.request([1, -0.5, 1, 1], bound=1., receiver_gain=[0.5, 0., 0., 0.])
                native = load_file(self.base / "decoder.safetensors")
                native["reader_gain.weight"] = torch.zeros(4, dtype=torch.bfloat16)
                axis = torch.tensor([6., -1., 0., 0.], dtype=torch.bfloat16)
                native["gates.weight"] = axis[None]
                native["down.weight"] = torch.column_stack([axis, torch.eye(4)[:, 2], torch.eye(4)[:, 3]]).bfloat16()
                save_file(native, self.base / "decoder.safetensors")
                self.spec["baseline"] = compute_installed_substrate(self.base)
                self.spec["coactive_operands"] = [
                    dict(kind=kind, tensor="gates.weight" if kind == "reader" else "down.weight", index=0, **operand),
                    *[dict(kind="writer", tensor="down.weight", index=i) for i in [1, 2]],
                ]
                self.spec["max_coactive_projection"] = 1e-6
                request.write_text(json.dumps(self.spec))
                with self.assertRaisesRegex(ValueError, "BF16 co-active projection exceeds"):
                    propose_frame(request, self.root / "rejected.json", self.base, device="cpu")

    def test_one_low_axis_reserves_reference_and_rejects_bright_data(self):
        request = self.request([1, -0.49609375, 1, 1], bound=0.01)
        self.spec["coactive_operands"] = []
        request.write_text(json.dumps(self.spec))
        out = self.root / "one.json"
        propose_frame(request, out, self.base, device="cpu")
        proposal = json.loads(out.read_text())
        axes = proposal["direction_evidence"]
        self.assertEqual([(a["role"], a["index"]) for a in axes], [("reference", 0)])
        self.assertAlmostEqual(axes[0]["word_projection_l2"], proposal["ambient_min_singular"], places=5)
        self.assertEqual(proposal["frame"]["wires"], [])
        self.spec["rank"] = 2
        request.write_text(json.dumps(self.spec))
        with self.assertRaisesRegex(ValueError, "data wire 1 word projection exceeds"):
            propose_frame(request, self.root / "two.json", self.base, device="cpu")
        self.assertFalse((self.root / "two.json").exists())

    def test_repeated_eigenvalue_fixes_basis_across_rotations(self):
        # Same repeated eigenspace expressed in two distinct solver gauges.
        basis = torch.eye(4, dtype=torch.float64)
        from math import cos, sin
        rotated = basis.clone()
        rotated[:2, :2] = torch.tensor([[cos(0.37), -sin(0.37)], [sin(0.37), cos(0.37)]], dtype=basis.dtype)
        values = torch.tensor([0., 0., 1., 2.], dtype=basis.dtype)
        for eigenspace in [basis, rotated]:
            selected = _canonical_directions(values, eigenspace, rank=2, tolerance=1e-12)
            torch.testing.assert_close(selected, basis[:, :2])
