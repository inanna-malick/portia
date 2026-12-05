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
    def test_sod_wu_top_norm_conservation_mass_invariance_and_socp_leak_bounds(self):
        from mech_interp.circuit_gpu_fitter.fisher.subcones import (
            construct_stiefel_chordal_frame,
            solve_fisher_reverse_bias_slot_pair,
        )

        torch.manual_seed(1706)
        d = 12
        q_raw = torch.randn(3, d, dtype=torch.float64)
        w_u_top, _ = torch.linalg.qr(q_raw.T, mode="reduced")
        w_u_top = w_u_top.T.contiguous()  # [3, d] orthonormal rows

        # (b.1) Unit-mean-activation StiefelChordalFrame norm conservation (with and without w_u_top_basis)
        res_pos = torch.tensor(
            [[3.0, 1.5, -2.0, 0.5, 4.0, -1.0, 2.0, 0.0, 1.0, -0.5, 0.25, 1.25],
             [2.0, -0.5, 1.0, 2.5, 3.0, 0.5, -1.0, 1.5, 0.5, 1.0, -0.75, 0.5]],
            dtype=torch.float64,
        )
        raw_target = w_u_top[0] * 5.0 + res_pos[0] * 0.7 + torch.tensor(
            [0.0, 0.0, 0.0, 1.0, -0.5, 2.0, 0.5, -1.5, 0.25, 0.75, -1.0, 0.5], dtype=torch.float64
        )
        masses0 = torch.tensor([1.0, 1.0], dtype=torch.float64)
        for basis in (None, w_u_top):
            frame = construct_stiefel_chordal_frame(
                res_pos, raw_target, 0.16, positive_mass=masses0, w_u_top_basis=basis
            )
            down_unit = frame.scaled_down(mean_act_rad=1.0, mean_signed_act_tan=1.0, forbidden_basis=basis)
            mean_h = 0.5 * (res_pos[0] + res_pos[1])
            delta_unit = down_unit.double().sum(dim=0)
            self.assertLessEqual(abs((mean_h + delta_unit).norm().item() - mean_h.norm().item()), 1e-6)
            if basis is not None:
                frob_leak = (w_u_top @ down_unit.double().T).norm().item()
                self.assertLessEqual(frob_leak, 1e-6)

        # (a) & (b.2) End-to-end fit_request: ker(W_U_top) Frobenius bound + SwiGLU norm conservation + mass-split invariance
        x_rows = torch.zeros((7, d), dtype=torch.float32)
        x_rows[0, :4] = torch.tensor([3.5, 1.0, 0.5, 0.0])
        x_rows[1, :4] = torch.tensor([3.0, 1.5, 0.0, 0.5])
        x_rows[2, :4] = torch.tensor([-3.5, -1.0, 0.5, -0.5])
        x_rows[3, 4:8] = torch.tensor([0.5, -2.5, 1.0, 0.0])
        x_rows[4:7] = x_rows[0:3] * 0.9
        r_rows = torch.randn(7, d, dtype=torch.float32) * 2.5
        r_rows[0:2] = res_pos.float()

        self.fisher["inputs"] = dict(
            activations="x", residuals="r", target="contrast",
            world_ids="worlds", row_weights="mass", w_u_top_basis="wu_top",
        )
        self.fisher["kernel"] = {"kind": "fisher_diode", "slots": 2, "angle_rad": 0.14, "rot_sod": True}
        data = dict(
            x=x_rows,
            r=r_rows,
            contrast=raw_target.float(),
            worlds=torch.arange(7, dtype=torch.float64)[:, None],
            mass=torch.ones((7, 1), dtype=torch.float64),
            wu_top=w_u_top.float(),
        )
        self.write(data)
        _, first = self.fit()
        gate1, up1, down1 = (first["stage.1." + k] for k in ("gate", "up", "down"))
        self.assertEqual(down1.shape, (2, d))
        self.assertFalse(torch.allclose(down1[0], down1[1]))
        wu_frob = (w_u_top @ down1.double().T).norm().item()
        self.assertLessEqual(wu_frob, 1e-6)

        pos_x = x_rows[:2].double()
        pos_deltas = (torch.nn.functional.silu(pos_x @ gate1.double().T) * (pos_x @ up1.double().T)) @ down1.double()
        mean_h_e2e = res_pos.mean(dim=0)
        mean_delta_e2e = pos_deltas.mean(dim=0)
        self.assertLessEqual(abs((mean_h_e2e + mean_delta_e2e).norm().item() - mean_h_e2e.norm().item()), 1e-6)

        # Duplicate positive row 0 with mass = 0.5 each -> invariance to < 1e-6
        data_dup = {
            k: (torch.cat((v, v[0:1])) if k in ("x", "r", "worlds", "mass") else v)
            for k, v in data.items()
        }
        data_dup["mass"] = data_dup["mass"].clone()
        data_dup["mass"][[0, 7]] = 0.5
        self.fisher["selectors"] = selectors([0, 1, 7], [2], [3], [4], [5], [6])
        self.write(data_dup)
        _, second = self.fit()
        for key, arr in first.items():
            self.assertLessEqual((arr - second[key]).abs().max().item(), 1e-6, key)

        # Doorway Pin #1: target_column without explicit rot_sod / w_u_top_basis keeps rank-1 carrier sparsity
        d8 = 8
        x8 = torch.zeros((4, d8), dtype=torch.float32)
        x8[[0, 2], 0] = 4.0
        x8[[1, 3], 0] = -4.0
        r8 = torch.zeros((4, d8), dtype=torch.float32)
        r8[:, 0] = 3.0
        carrier8 = torch.zeros((d8, 1), dtype=torch.float32)
        carrier8[7, 0] = 1.0
        self.fisher["inputs"] = dict(activations="x", residuals="r", target="contrast")
        self.fisher["selectors"] = selectors([0], [1], [], [2], [3], [])
        self.fisher["kernel"] = {"kind": "fisher_diode", "slots": 2, "angle_rad": 0.07, "target_column": 0}
        self.write(dict(x=x8, r=r8, contrast=carrier8))
        _, tc_weights = self.fit()
        self.assertLess(tc_weights["stage.1.down"][:, :7].abs().max().item(), 1e-6)
        self.assertGreater(tc_weights["stage.1.down"][:, 7].abs().min().item(), 0.01)

        # (c) Conic BoundedSocSlack: ||Q_preserve^T w_gate||_2 <= max_l2_leak + 1e-5
        q_pres, _ = torch.linalg.qr(torch.randn(d, 4, dtype=torch.float64), mode="reduced")
        q_pres_rows = q_pres.T.contiguous()  # [4, d]
        u_clean = torch.randn(d, dtype=torch.float64)
        u_clean = u_clean - q_pres @ (q_pres.T @ u_clean)
        u_clean = u_clean / u_clean.norm()
        pos_soc = (4.0 * q_pres[:, 0] + 1.5 * q_pres[:, 1] + 2.2 * u_clean).unsqueeze(0).repeat(4, 1).float()
        neg_soc = (-4.0 * q_pres[:, 0] - 1.5 * q_pres[:, 1] - 2.2 * u_clean).unsqueeze(0).repeat(4, 1).float()
        bg_soc = (2.0 * q_pres[:, 2] - 0.8 * u_clean).unsqueeze(0).repeat(3, 1).float()

        wg_unconstrained, _ = solve_fisher_reverse_bias_slot_pair(pos_soc, [neg_soc], bg_soc, [pos_soc])
        unconstrained_leak = (q_pres_rows @ wg_unconstrained.double()).norm().item()
        self.assertGreater(unconstrained_leak, 0.75)

        # Default max_l2_leak == 0.25 when q_preserve_gate is provided without override
        x_soc = torch.cat([pos_soc, neg_soc, bg_soc], dim=0)
        r_soc = torch.randn_like(x_soc) + 2.0
        self.fisher["inputs"] = dict(
            activations="x", residuals="r", target="contrast", q_preserve_gate="q_pres"
        )
        self.fisher["selectors"] = selectors([0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10])
        self.fisher["kernel"] = {"kind": "fisher_diode", "slots": 2, "angle_rad": 0.09, "rot_sod": True}
        self.write(dict(x=x_soc, r=r_soc, contrast=u_clean.float(), q_pres=q_pres_rows.float()))
        _, default_soc = self.fit()
        wg_def = default_soc["stage.1.gate"][0].double()
        self.assertLessEqual((q_pres_rows @ wg_def).norm().item(), 0.25 + 1e-5)
        self.assertGreater((pos_soc.double() @ wg_def).min().item(), 2.0)
        self.assertLess((neg_soc.double() @ wg_def).max().item(), -3.0)

        for ceiling in (0.08, 0.0):
            self.fisher["kernel"] = {
                "kind": "fisher_diode", "slots": 2, "angle_rad": 0.09, "rot_sod": True, "max_l2_leak": ceiling,
            }
            self.write(dict(x=x_soc, r=r_soc, contrast=u_clean.float(), q_pres=q_pres_rows.float()))
            _, tight_soc = self.fit()
            wg_tight = tight_soc["stage.1.gate"][0].double()
            self.assertLessEqual((q_pres_rows @ wg_tight).norm().item(), ceiling + 1e-5)
            self.assertGreater((pos_soc.double() @ wg_tight).min().item(), 1.5)
