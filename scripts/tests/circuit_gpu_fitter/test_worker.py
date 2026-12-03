"""Exercise the Rust-issued request through the same numerical worker used by CUDA."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import weakref

import torch
from safetensors.torch import load_file, save_file

from mech_interp.circuit_gpu_fitter.worker import fit_request


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selectors(pos, neg=(), bg=(), gp=(), gn=(), gb=()):
    return {
        f"{fold}_{role}": list(indices)
        for fold, parts in (("fit", (pos, neg, bg)), ("guard", (gp, gn, gb)))
        for role, indices in zip(("positive", "negative", "background"), parts, strict=True)
    }


class WorkerTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.capture = self.root / "input.safetensors"
        self.infile = self.root / "request.json"
        self.outfile = self.root / "response.json"
        self.rows = torch.tensor(
            [[3.0, 0.0], [4.0, 1.0], [-3.0, 1.0], [0.0, -3.0], [2.0, 1.0], [-2.0, 2.0], [0.0, -1.0]]
        )
        self.fisher = dict(
            key="rule.1",
            layer=3,
            kernel=dict(kind="fisher_diode", slots=2, write_scale=0.3),
            selectors=selectors([0, 1], [2], [3], [4], [5], [6]),
            inputs=dict(activations="x", residuals="r", target="contrast"),
            outputs={role: "stage.1." + role for role in ("gate", "up", "down")},
        )
        self.base = dict(
            schema_version="portia-circuit-fit-request-v1",
            compilation_mode="release_sealed",
            plan_sha256="3" * 64,
            checkpoint=dict(
                revision="cpu",
                compatibility=dict(
                    canonical_model_family="fixture",
                    checkpoint_config_sha256="4" * 64,
                    tokenizer_sha256="5" * 64,
                    compute_dtype="bfloat16",
                ),
            ),
            stages=[self.fisher],
        )

    def write(self, data=None, extra=None):
        if data is None:
            data = dict(x=self.rows, r=self.rows.clone() * 2, contrast=torch.tensor([0.0, 1.0]))
        save_file(data, self.capture)
        self.base["capture"] = dict(
            path=str(self.capture), sha256=digest(self.capture), logical_sha256="1" * 64
        )
        if extra is not None:
            supplement = self.root / "extra.safetensors"
            save_file(extra, supplement)
            self.base["supplemental"] = dict(path=str(supplement), sha256=digest(supplement))
        self.infile.write_text(json.dumps(self.base))

    def fit(self):
        response = fit_request(self.infile, self.outfile, device="cpu")
        self.assertEqual(response, json.loads(self.outfile.read_bytes()))
        self.assertEqual(response["request_sha256"], digest(self.infile))
        archive = self.root / response["coefficients"]["path"]
        self.assertEqual(digest(archive), response["coefficients"]["sha256"])
        return response["measurements"], load_file(archive)

    def test_resident_model_releases_old_checkpoint_before_host_replacement(self):
        from mech_interp.circuit_gpu_fitter.worker import ResidentCheckpoint

        references = []
        def load(*_args):
            self.assertTrue(all(ref() is None for ref in references))
            model = torch.nn.Linear(1, 1)
            references.append(weakref.ref(model))
            return model

        slot = ResidentCheckpoint()
        device = torch.device("cpu")
        with (patch("mech_interp.circuit_gpu_fitter.worker._load_model", side_effect=load),
              patch("mech_interp.circuit_gpu_fitter.worker._load_local_model", side_effect=load),
              patch("mech_interp.circuit_gpu_fitter.worker._verify_checkpoint_identity")):
            slot.acquire(self.root, self.base["checkpoint"], "1" * 64, device)
            slot.acquire(self.root, self.base["checkpoint"], "2" * 64, device, native_path=self.root / "installed")
            self.assertIs(slot.acquire(self.root, self.base["checkpoint"], "2" * 64, device,
                                       native_path=self.root / "identical-copy"), references[-1]())
            slot.acquire(self.root, self.base["checkpoint"], "1" * 64, device)
        self.assertEqual(len(references), 3)

    def test_guard_mutation_changes_metrics_and_preserves_coefficients(self):
        self.write()
        initial, weights = self.fit()
        self.assertEqual(set(weights), set(self.fisher["outputs"].values()))
        for w in weights.values():
            self.assertEqual(w.shape, (2, 2))
        self.rows[4:] *= 4
        self.write()
        changed, second = self.fit()
        self.assertNotEqual(
            initial["rule.1"]["guard_negative_bf16_max_write_l2"],
            changed["rule.1"]["guard_negative_bf16_max_write_l2"],
        )
        for name in weights:
            torch.testing.assert_close(weights[name], second[name], atol=0, rtol=0)
        self.assertEqual(
            initial["rule.1"]["fit_negative_bf16_max_write_l2"],
            changed["rule.1"]["fit_negative_bf16_max_write_l2"],
        )

    def test_distinct_checkpoint_roots_and_native_proofs_have_separate_custody(self):
        from mech_interp.circuit_gpu_fitter import worker
        from shutil import copytree

        stock = self.root / "stock"
        stock.mkdir()
        (stock / "config.json").write_text('{"intermediate_size":8}')
        (stock / "tokenizer.json").write_text("{}")
        (stock / "model.safetensors").write_bytes(b"weights")
        alternate = self.root / "copy"
        copytree(stock, alternate)
        installed = self.root / "installed"
        copytree(stock, installed)
        receipt = installed / "portia_export_receipt.json"
        receipt.write_text("{}")
        pin = self.root / "portia_stage_pin_projection.json"
        digest = worker.compute_installed_substrate_sha256(stock)
        resident = worker.ResidentCheckpoint()
        with patch.object(worker, "compute_installed_substrate_sha256",
                          wraps=worker.compute_installed_substrate_sha256) as scan:
            resident.authenticate_source(stock, digest)
            (stock / "README.md").write_text("not opened by the checkpoint loader")
            resident.authenticate_source(stock, digest)
            resident.authenticate_source(alternate, digest)
            self.assertEqual([call.args[0] for call in scan.call_args_list], [stock, alternate])

        checked = []
        for executable in ("a", "b", "a"):
            resident.authenticate_native(installed, digest, executable, pin, lambda: checked.append(executable))
        self.assertEqual(checked, ["a", "b"])
        receipt.write_text('{"replacement":true}')
        with self.assertRaisesRegex(ValueError, "native checkpoint changed while resident"):
            resident.authenticate_native(installed, digest, "a", pin, self.fail)

    def test_request_overlap_forward_refs_stale_bytes_and_missing_positive_fail_atomically(self):
        self.write()
        self.fit()
        committed = self.outfile.read_bytes()
        for role, problem in (
            ("selectors", selectors([0], gp=[0])),
            ("selectors", selectors([])),
            ("inputs", dict(self.fisher["inputs"], target="future")),
        ):
            with self.subTest(problem=problem):
                original = self.fisher[role]
                self.fisher[role] = problem
                self.write()
                with self.assertRaises(ValueError):
                    self.fit()
                self.fisher[role] = original
        self.write()
        self.capture.write_bytes(self.capture.read_bytes() + b"x")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            self.fit()
        self.assertEqual(self.outfile.read_bytes(), committed)

    def test_fit_gate_constraints_preserve_own_carrier_and_ignore_guard_and_duplicate_siblings(self):
        rows = torch.tensor([[2., 0., 0.], [4., 0., 0.], [0., .25, 0.], [0., 0., 0.],
                             [2., .1, 0.], [0., .26, 0.], [0., 0., 0.]])
        data = dict(x=rows, r=rows * 2, contrast=torch.tensor([0., 0., 1.]))
        self.write(data)
        _, before = self.fit()
        key = self.fisher["outputs"]["gate"]
        base = before[key][0].bfloat16().double()
        sibling = torch.tensor([[-2. / base[0].item(), 0., 1.]], dtype=torch.float64)
        self.assertGreater((rows[2].double() @ base).item(), -6.)
        self.assertLess((sibling @ base).item(), -0.15)
        band = torch.tensor([[-6., -.15, 4.75, 4.2, -8.3]], dtype=torch.float64)
        self.fisher["inputs"].update(physical_gate_band="band", same_mode_fit_siblings="sib")
        self.write(data, {"sib": sibling, "band": band})
        _, after = self.fit()
        gate = after[key][0].bfloat16().double()
        self.assertLess((rows[2].double() @ gate).item(), -6.)
        self.assertGreater((rows[0].double() @ gate).item(), .5)
        self.assertLess((sibling.bfloat16().double() @ gate).abs().item(), .10)
        physical_rows = torch.cat((rows[[0, 2]], sibling)).bfloat16().double()
        gates, carriers, writers = (
            after[self.fisher["outputs"][role]].bfloat16().double()
            for role in ("gate", "up", "down")
        )
        writes = (torch.nn.functional.silu(physical_rows @ gates.T) * (physical_rows @ carriers.T)) @ writers
        self.assertGreater((writes[0] @ data["contrast"].double()).item(), 0.)
        self.assertLess(writes[1].norm().item(), .02)
        self.assertLess(writes[2].norm().item(), .02)
        for role in ("up", "down"):
            name = self.fisher["outputs"][role]
            self.assertTrue(torch.equal(before[name], after[name]))
        rows[4:] += 8.
        self.write(data, {"sib": sibling.repeat(3, 1), "band": band})
        _, repeated = self.fit()
        for name in after:
            self.assertTrue(torch.equal(repeated[name], after[name]))
        rows[2] = rows[0]
        self.write(data, {"sib": sibling, "band": band})
        with self.assertRaisesRegex(ValueError, "same BF16 receiver"):
            self.fit()

    def test_root_weighted_fisher_is_invariant_to_replication_and_guard_changes(self):
        self.fisher["inputs"].update(world_ids="worlds", row_weights="mass", pair_gram="paired")
        self.fisher["kernel"] = {"kind": "fisher_diode", "slots": 2, "angle_rad": 0.11}
        data = dict(
            x=self.rows.repeat(1, 5),
            r=self.rows.repeat(1, 5) * 2,
            contrast=torch.tensor([0.0, 1.0] * 5),
            worlds=torch.arange(7, dtype=torch.double)[:, None],
            mass=torch.ones((7, 1), dtype=torch.double),
            paired=torch.eye(10, dtype=torch.double),
        )
        self.write(data)
        _, first = self.fit()
        for name in ("x", "r", "worlds", "mass"):
            data[name] = torch.cat((data[name], data[name][0:1]))
        data["mass"][[0, 7]] = 0.5
        self.fisher["selectors"]["fit_positive"].append(7)
        data["x"][4:7] *= 37
        data["r"][4:7] *= 100
        self.write(data)
        _, second = self.fit()
        for key, arr in first.items():
            self.assertTrue(torch.allclose(arr, second[key], rtol=1e-5, atol=1e-6), key)
        data["paired"] = torch.zeros_like(data["paired"])
        self.write(data)
        _, unregularized = self.fit()
        self.assertFalse(torch.allclose(unregularized["stage.1.gate"], first["stage.1.gate"]))
        data["worlds"][4] = data["worlds"][1]
        self.write(data)
        with self.assertRaisesRegex(ValueError, "crosses fit and guard"):
            self.fit()
        data["worlds"][4] = 4
        data["mass"][7] = 1.0
        self.write(data)
        with self.assertRaisesRegex(ValueError, "inverse physical root multiplicity"):
            self.fit()

    def test_middle_shard_bytes_are_bound_before_load_and_after_measurement(self):
        from worker_common.checkpoint import (
            compute_installed_substrate_sha256,
            compute_rust_parity_checkpoint_config_sha256,
        )

        root = self.root / "checkpoint"
        root.mkdir()
        (root / "config.json").write_text('{"intermediate_size":8}')
        (root / "tokenizer.json").write_text("{}")
        shard = root / "model.safetensors"
        save_file({"large": torch.zeros(65536, dtype=torch.float32)}, shard)
        full = compute_installed_substrate_sha256(root)
        templates = root / "chat_templates"
        templates.mkdir()
        named = templates / "alternate.jinja"
        named.write_text("active template")
        self.assertNotEqual(compute_installed_substrate_sha256(root), full)
        named.unlink()
        self.assertEqual(compute_installed_substrate_sha256(root), full)
        sampled = compute_rust_parity_checkpoint_config_sha256(root)
        stage = self.fisher.copy()
        stage["kernel"] = {"kind": "laminar_transport"}
        self.base["stages"] = [stage]
        self.base["installed_substrate_sha256"] = full
        self.write()

        def flip():
            with shard.open("r+b") as f:
                i = shard.stat().st_size // 2
                f.seek(i)
                byte = f.read(1)
                f.seek(i)
                f.write(bytes([byte[0] ^ 1]))

        flip()
        self.assertEqual(compute_rust_parity_checkpoint_config_sha256(root), sampled)
        self.assertNotEqual(compute_installed_substrate_sha256(root), full)
        with patch("mech_interp.circuit_gpu_fitter.worker._load_model") as load:
            with self.assertRaisesRegex(ValueError, "complete installed checkpoint"):
                fit_request(self.infile, self.outfile, checkpoint_path=root, device="cpu")
            load.assert_not_called()
            flip()

            def mutate(stage, inputs, model):
                flip()
                return {k: torch.ones(1) for k in stage.outputs}, {"fit_stat": 1.0}

            with patch("mech_interp.circuit_gpu_fitter.worker.fit_stage", side_effect=mutate):
                with self.assertRaisesRegex(ValueError, "changed during physical fitting"):
                    fit_request(self.infile, self.outfile, checkpoint_path=root, device="cpu")
        self.assertFalse(self.outfile.exists())
        self.assertFalse(list(self.root.glob("coefficients-*.safetensors")))

    def test_installed_recurrent_host_binds_private_executable_in_its_own_domain(self):
        from worker_common.checkpoint import compute_installed_substrate_sha256, compute_framed_tokenizer_sha256

        root = self.root / "checkpoint"
        root.mkdir()
        (root / "tokenizer.json").write_text("{}")
        save_file({"w": torch.ones(1)}, root / "model.safetensors")
        config = {"intermediate_size": 8}
        marker = {"pin_executable_sha256": "8" * 64, "native_source": {
            "kind": "published", "source_substrate_sha256": "1" * 64, "source_manifest_sha256": "2" * 64,
            "compilation_sha256": "3" * 64, "slot_stages_sha256": "4" * 64,
        }}
        config["portia_recurrent_host"] = marker
        cfg = root / "config.json"
        cfg.write_text(json.dumps(config))
        files = {p.name: digest(p) for p in sorted(root.iterdir())}
        fields = [8, files, compute_framed_tokenizer_sha256(root), marker["pin_executable_sha256"]]
        expected = hashlib.sha256(
            b"portia.installed_substrate.recurrent.v1\0" + json.dumps(fields, separators=(",", ":")).encode()
        ).hexdigest()
        self.assertEqual(compute_installed_substrate_sha256(root), expected)
        del marker["pin_executable_sha256"]
        cfg.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "pin_executable_sha256"):
            compute_installed_substrate_sha256(root)

    def test_dark_control_measures_all_four_bf16_ports_and_rejects_pair_leakage(self):
        outcomes = torch.tensor([[1, 1, -1, 1], [-1, 0, 1, 1], [1, -1, 1, 1], [-1, 0, -1, 1.0]]).repeat(2, 1)
        frame = torch.eye(4)
        stage = dict(
            key="native.7",
            layer=7,
            kernel=dict(kind="semantic_dark_control", ridge=0.0001, margin=5.0),
            inputs=dict(activations="act", targets="signs", twin_ids="ids", frame="frame"),
            outputs=dict(controls="port.readers"),
            selectors=selectors([0, 2], [1, 3], gp=[4, 6], gn=[5, 7]),
        )
        self.base["stages"] = [stage]
        data = dict(act=outcomes.clone(), signs=outcomes)
        extra = dict(ids=torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]), frame=frame)
        self.write(data, extra)
        metrics, weights = self.fit()
        self.assertEqual(weights["port.readers"].shape, (4, 4))
        for fold in ("fit", "guard"):
            self.assertGreaterEqual(metrics["native.7"][fold + "_read_signed_min_bf16"], 1.0)
            self.assertGreaterEqual(metrics["native.7"][fold + "_write_signed_min_bf16"], 1.0)
            self.assertAlmostEqual(metrics["native.7"][fold + "_rail_min_bf16"], 1., places=2)
            self.assertAlmostEqual(metrics["native.7"][fold + "_write_signed_min_bf16"], 5., places=1)
            self.assertLess(metrics["native.7"][fold + "_latch_max_abs_error_bf16"], 0.01)
        extra["ids"][4:6] = 0
        self.write(data, extra)
        with self.assertRaisesRegex(ValueError, "shared semantic twin"):
            self.fit()
