"""CPU-only, deterministic checks for `mech_interp.diagonal_scanner`."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import torch

from mech_interp.diagonal_scanner import (
    TRANSPORT_MODES,
    extract_cross_scale_coaxial_diff,
    frozen_rms_dla_margins,
    recommend_synapse_transport,
    scan_2d_layer_span_sensors,
)
from mech_interp.scopes.dark_atlas_scope import compute_wu_topk_basis, project_into_omega_dark
from mech_interp.wire_friction.cache_thrash import compute_span_deltanet_thrash_from_projections

N_LAYERS, N_SPANS, N_REPEATS = 4, 3, 5


def _diagonal_samples(sensor=(2, 1), level=10.0, noise=0.01, seed=17) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    samples = torch.randn(N_LAYERS, N_SPANS, N_REPEATS, generator=gen, dtype=torch.float64) * noise
    samples[sensor[0], sensor[1]] += level
    return samples


def _head_dla() -> torch.Tensor:
    return torch.tensor([
        [0.4, -0.2, 0.1],
        [-3.0, -0.5, 0.9],
        [-1.5, -4.0, -0.1],
        [0.2, -0.3, -2.0],
    ], dtype=torch.float64)


class DiagonalScanTests(unittest.TestCase):
    def test_leave_one_out_noise_matches_jackknife_definition(self):
        samples = torch.zeros(N_LAYERS, N_SPANS, N_REPEATS, dtype=torch.float64)
        cell = torch.tensor([1.0, 2.0, 3.0, 4.0, 9.0], dtype=torch.float64)
        samples[1, 2] = cell
        result = scan_2d_layer_span_sensors(samples, ridge=0.0)
        mean = cell.mean()
        loo = torch.stack([(mean * cell.numel() - v) / (cell.numel() - 1) for v in cell])
        expected = torch.sqrt(torch.mean((cell - loo) ** 2)).item()
        self.assertAlmostEqual(result.loo_noise[1, 2].item(), expected, places=12)
        self.assertAlmostEqual(result.shrunk_means[1, 2].item(), mean.item(), places=12)
        self.assertAlmostEqual(
            result.snr[1, 2].item(), abs(mean.item()) / (expected + 1e-6), places=6
        )

    def test_scan_localizes_sensor_and_averages_span_snr(self):
        result = scan_2d_layer_span_sensors(_diagonal_samples())
        self.assertEqual((result.sensor_layer, result.sensor_span), (2, 1))
        self.assertEqual(tuple(result.snr.shape), (N_LAYERS, N_SPANS))
        self.assertEqual(tuple(result.span_snr.shape), (N_SPANS,))
        self.assertTrue(torch.allclose(result.span_snr, result.snr.mean(dim=0)))
        flat = result.snr.flatten()
        self.assertEqual(int(flat.argmax().item()), 2 * N_SPANS + 1)
        self.assertGreater(result.snr[2, 1].item(), 10.0 * float(flat.median()))
        self.assertEqual(result.parrot_head_ranking, [])
        self.assertIsNone(result.washout)

    def test_ridge_shrinks_cells_toward_additive_marginals(self):
        samples = _diagonal_samples()
        means = samples.mean(dim=-1)
        raw = scan_2d_layer_span_sensors(samples, ridge=0.0)
        shrunk = scan_2d_layer_span_sensors(samples, ridge=6.0)
        self.assertTrue(torch.allclose(raw.shrunk_means, means))
        additive = means.mean(dim=1, keepdim=True) + means.mean(dim=0, keepdim=True) - means.mean()
        self.assertTrue(torch.allclose(shrunk.shrunk_means, (N_REPEATS * means + 6.0 * additive) / (
            N_REPEATS + 6.0)))
        self.assertLess(
            shrunk.shrunk_means[2, 1].abs().item(), raw.shrunk_means[2, 1].abs().item()
        )

    def test_scan_rejects_degenerate_shapes_and_repeat_counts(self):
        with self.assertRaisesRegex(ValueError, r"n_layers, n_spans, n_repeats"):
            scan_2d_layer_span_sensors(torch.zeros(N_LAYERS, N_SPANS))
        with self.assertRaisesRegex(ValueError, r">= 2 repeats"):
            scan_2d_layer_span_sensors(torch.zeros(N_LAYERS, N_SPANS, 1))
        with self.assertRaisesRegex(ValueError, r"ridge must be non-negative"):
            scan_2d_layer_span_sensors(torch.zeros(N_LAYERS, N_SPANS, 2), ridge=-1.0)

    def test_parrot_head_ranking_is_capped_and_feeds_washout(self):
        margins = [0.3, 5.0, 4.6, 0.4]
        result = scan_2d_layer_span_sensors(
            _diagonal_samples(), layer_margins=margins, head_dla=_head_dla(), num_q_heads=3,
        )
        labels = [row["head_label"] for row in result.parrot_head_ranking]
        self.assertEqual(labels, [
            "L02.H01", "L01.H00", "L03.H02", "L02.H00", "L01.H01", "L03.H01", "L00.H01", "L02.H02",
        ])
        self.assertEqual(
            [row["parrot_rank"] for row in result.parrot_head_ranking], list(range(1, 9))
        )
        self.assertTrue(all(row["head_dla"] < 0.0 for row in result.parrot_head_ranking))
        record = result.washout
        self.assertEqual(record.classification, "LATE_CLUTTER_WASHOUT")
        self.assertEqual((record.peak_mid_layer, record.peak_layer), (2, 2))
        self.assertAlmostEqual(record.washout_drop, 4.6, places=9)
        self.assertEqual(
            [row["head_label"] for row in record.overwriting_gqa_heads],
            ["L02.H01", "L03.H02", "L02.H00"],
        )
        capped = scan_2d_layer_span_sensors(
            _diagonal_samples(), head_dla=_head_dla(), num_q_heads=1,
        )
        self.assertEqual({row["head_idx"] for row in capped.parrot_head_ranking}, {0})
        with self.assertRaisesRegex(ValueError, r"2D \[layers, heads\]"):
            scan_2d_layer_span_sensors(_diagonal_samples(), head_dla=torch.zeros(3))

    def test_frozen_rms_dla_margins_hold_the_final_rms_scale(self):
        torch.manual_seed(3)
        w_u = torch.randn(6, 4, dtype=torch.float64)
        gamma = torch.ones(4, dtype=torch.float64)
        hiddens = [torch.randn(1, 3, 4, dtype=torch.float64) for _ in range(4)]
        margins = frozen_rms_dla_margins(
            hiddens, w_u, gamma, target_tok_id=1, foil_tok_id=2, cursor_tok_idx=1,
        )
        rms = torch.sqrt(torch.mean(hiddens[-1][0, 1] ** 2) + 1e-6)
        u_dla = (w_u[1] - w_u[2]) / rms
        expected = [float(torch.dot(h[0, 1], u_dla)) for h in hiddens]
        for got, want in zip(margins, expected):
            self.assertAlmostEqual(got, want, places=4)
        self.assertEqual(frozen_rms_dla_margins([], w_u, gamma, target_tok_id=1, foil_tok_id=2), [])


class SynapseTransportTests(unittest.TestCase):
    def _ranking(self):
        return scan_2d_layer_span_sensors(
            _diagonal_samples(), head_dla=_head_dla(), num_q_heads=3,
        ).parrot_head_ranking

    def test_slow_decay_routes_vertically_without_cloaks(self):
        plan = recommend_synapse_transport(
            [8.0, 7.9, 7.8, 7.7], cardinality=1, rho_thrash=0.1,
            parrot_head_ranking=self._ranking(),
        )
        self.assertEqual(plan.mode, "VerticalResidual")
        self.assertEqual(plan.cardinality_regime, "O(1)")
        self.assertEqual(plan.parrot_heads_to_cloak, [])
        self.assertEqual(plan.assoc_slots, 0)
        self.assertLess(plan.decay_rate, 0.05)
        self.assertAlmostEqual(plan.write_while_hot_threshold, 8.0 * 0.1 / 1.1, places=9)

    def test_fast_decay_single_carrier_latches_a_ballast_copy(self):
        plan = recommend_synapse_transport(
            [9.0, 3.0, 1.0, 0.3], cardinality=1, rho_thrash=0.4,
            parrot_head_ranking=self._ranking(),
        )
        self.assertEqual(plan.mode, "BallastLatch")
        self.assertEqual(plan.parrot_heads_to_cloak, ["L02.H01", "L01.H00", "L03.H02"])
        self.assertGreater(plan.decay_rate, 0.05)
        self.assertAlmostEqual(plan.decay_half_life_spans, math.log(2.0) / plan.decay_rate, places=12)
        self.assertAlmostEqual(plan.write_while_hot_threshold, 9.0 * 0.4 / 1.4, places=9)

    def test_one_of_n_bindings_take_the_sixteen_slot_associative_lane(self):
        plan = recommend_synapse_transport(
            [6.0, 3.5, 2.0, 1.2], cardinality=5, rho_thrash=0.2,
            parrot_head_ranking=self._ranking(), assoc_slots=16,
        )
        self.assertEqual(plan.mode, "AssociativeNoPE16")
        self.assertEqual(plan.cardinality_regime, "1-of-N")
        self.assertEqual(plan.assoc_slots, 16)
        self.assertEqual(len(plan.parrot_heads_to_cloak), 3)
        self.assertIn("AssociativeNoPE16", TRANSPORT_MODES)
        self.assertEqual(
            recommend_synapse_transport(
                [6.0, 3.5, 2.0, 1.2], cardinality=2, rho_thrash=4.0,
            ).mode,
            "AssociativeNoPE16",
        )

    def test_rho_thrash_comes_from_the_householder_recurrence(self):
        torch.manual_seed(11)
        k_f = torch.nn.functional.normalize(torch.randn(8, 2, 4, dtype=torch.float64), dim=-1)
        v_f = torch.randn(8, 2, 3, dtype=torch.float64)
        alpha = torch.full((8, 2), 1.0, dtype=torch.float64)
        beta = torch.full((8, 2), 0.9, dtype=torch.float64)
        spans = [("s0", 0, 4), ("s1", 4, 8)]
        plan = recommend_synapse_transport(
            [5.0, 2.0, 1.0], cardinality=1, k_f=k_f, v_f=v_f, alpha=alpha, beta=beta, spans=spans,
        )
        per_span = compute_span_deltanet_thrash_from_projections(k_f, v_f, alpha, beta, spans)
        expected = sum(per_span[sid]["thrash_ratio"] for sid, _, _ in spans) / len(spans)
        self.assertAlmostEqual(plan.rho_thrash, expected, places=12)
        self.assertGreater(plan.rho_thrash, 0.0)
        near = recommend_synapse_transport(
            [5.0, 2.0, 1.0], cardinality=1, rho_thrash=1e-9,
        )
        self.assertLess(near.write_while_hot_threshold, plan.write_while_hot_threshold)

    def test_transport_rejects_underspecified_inputs(self):
        with self.assertRaisesRegex(ValueError, r">= 2 spans"):
            recommend_synapse_transport([4.0], cardinality=1, rho_thrash=0.1)
        with self.assertRaisesRegex(ValueError, r"cardinality must be >= 1"):
            recommend_synapse_transport([4.0, 2.0], cardinality=0, rho_thrash=0.1)
        with self.assertRaisesRegex(ValueError, r"rho_thrash must be non-negative"):
            recommend_synapse_transport([4.0, 2.0], cardinality=1, rho_thrash=-0.5)
        with self.assertRaisesRegex(ValueError, r"pass rho_thrash"):
            recommend_synapse_transport([4.0, 2.0], cardinality=1)


class CrossScaleCoaxialDiffTests(unittest.TestCase):
    def _trajectories(self, d_donor=12, d_recip=10, total=12, prefix=8, seed=5):
        gen = torch.Generator().manual_seed(seed)
        donor = torch.randn(total, d_donor, generator=gen, dtype=torch.float64)
        rot, _ = torch.linalg.qr(torch.randn(d_donor, d_recip, generator=gen, dtype=torch.float64))
        rot = rot.T.contiguous()
        # `rot` is a `12 -> 10` partial isometry (`rot @ rot.T == I`), so it contracts every donor
        # component outside its own 10-dim image and no norm-preserving Stiefel map can fit the
        # prefix there (~10% head residual). Keep the planted trajectories inside that image.
        donor = donor @ (rot.T @ rot)
        recip = donor @ rot.T * 1.7 + 0.4
        recip = recip + 0.02 * torch.randn(total, d_recip, generator=gen, dtype=torch.float64)
        w_u = torch.randn(20, d_recip, generator=gen, dtype=torch.float64)
        # Plant the tail bridge strictly inside `ker(W_U_top)`: a dark bridge is exactly what the
        # cross-scale lift is supposed to recover, so no `visible` component may leak in.
        bridge = project_into_omega_dark(
            torch.randn(d_recip, generator=gen, dtype=torch.float64), w_u, top_k=6,
        )
        bridge = bridge / torch.linalg.norm(bridge)
        recip[prefix:] += 3.0 * bridge.repeat(total - prefix, 1)
        return donor, recip, w_u, prefix

    def test_alignment_fits_the_shared_prefix_and_exposes_the_tail_bridge(self):
        donor, recip, w_u, prefix = self._trajectories()
        diff = extract_cross_scale_coaxial_diff(
            donor, recip, w_u, rank=4, prefix_len=prefix, top_k=6,
        )
        self.assertEqual(diff.prefix_len, prefix)
        self.assertEqual(diff.bridge_index, 11)
        self.assertEqual(tuple(diff.aligned.shape), (12, 10))
        self.assertGreater(diff.platos.rho_procrustes, 0.99)
        self.assertAlmostEqual(diff.platos.s_quotient, 1.7, delta=0.2)
        # The planted prefix is exactly representable by a norm-preserving `12 -> 10` Stiefel
        # map, so only measurement noise is left unexplained by the conformal fit.
        self.assertLess(diff.alignment_residual_frac, 0.15)
        # 8 anchors in a `12 -> 10` space keep the fitted frame at full data rank, so this
        # Stiefel map loses no variance on the shared prefix.
        self.assertGreaterEqual(diff.platos.ker_variance_lost_frac, 0.0)
        tail = torch.linalg.norm(diff.residual[prefix:], dim=-1)
        head = torch.linalg.norm(diff.residual[:prefix], dim=-1)
        self.assertGreater(tail.min().item(), 10.0 * head.max().item())
        self.assertEqual(tuple(diff.bridge_basis.shape), (4, 10))
        self.assertTrue(torch.all(diff.singular_values[:-1] >= diff.singular_values[1:]))
        self.assertAlmostEqual(diff.explained_var_frac, 1.0, places=9)

    def test_bridge_lands_inside_omega_dark_of_the_recipient_unembedding(self):
        donor, recip, w_u, prefix = self._trajectories()
        diff = extract_cross_scale_coaxial_diff(
            donor, recip, w_u, rank=4, prefix_len=prefix, top_k=6,
        )
        v_top = compute_wu_topk_basis(w_u, top_k=6)
        dark = diff.dark_bridge_basis
        self.assertGreaterEqual(int(dark.shape[0]), 1)
        gram = dark @ dark.T
        self.assertTrue(torch.allclose(gram, torch.eye(int(dark.shape[0]), dtype=gram.dtype), atol=1e-8))
        self.assertLess(float((dark @ v_top.T).abs().max().item()), 1e-9)
        self.assertGreater(float((diff.bridge_basis @ v_top.T).abs().max().item()), 1e-3)
        self.assertAlmostEqual(diff.dark_energy_frac + diff.visible_energy_frac, 1.0, places=12)
        self.assertGreater(diff.dark_energy_frac, 0.0)
        self.assertEqual(int(diff.bridge_coords.numel()), int(dark.shape[0]))
        self.assertEqual(diff.to_dict()["rank_effective"], int(dark.shape[0]))

    def test_bridge_coords_steer_recipient_toward_aligned_donor_and_normalize_devices(self):
        donor, recip, w_u, prefix = self._trajectories()
        diff = extract_cross_scale_coaxial_diff(
            donor, recip, w_u, rank=4, prefix_len=prefix, top_k=6,
        )
        torch.testing.assert_close(diff.residual, diff.aligned - recip)
        idx = diff.bridge_index
        recip_steered = recip[idx] + diff.dark_bridge_basis.T @ diff.bridge_coords
        recip_wrong = recip[idx] - diff.dark_bridge_basis.T @ diff.bridge_coords
        before = float(torch.linalg.norm(project_into_omega_dark(diff.aligned[idx] - recip[idx], w_u, top_k=6)).item())
        after = float(torch.linalg.norm(project_into_omega_dark(diff.aligned[idx] - recip_steered, w_u, top_k=6)).item())
        wrong = float(torch.linalg.norm(project_into_omega_dark(diff.aligned[idx] - recip_wrong, w_u, top_k=6)).item())
        self.assertLess(after, 0.05 * before)
        self.assertGreater(wrong, 1.9 * before)

        # Rank-1 washed-out bridge in an 8D dark space (`d_recip=12, top_k=4`): donor carries full
        # strength along `planted` while recipient retains only `0.2x` on that homologous axis.
        # Overdetermined prefix (`18` anchors in `d_recip=8`, `5D` `Omega_dark` with `rank=1`):
        gen = torch.Generator().manual_seed(19)
        lat = 2.0 * torch.randn(22, 8, generator=gen, dtype=torch.float64)
        rot_d, _ = torch.linalg.qr(torch.randn(8, 8, generator=gen, dtype=torch.float64))
        w_u_b = torch.randn(20, 8, generator=gen, dtype=torch.float64)
        fn_b = 1.0 + 0.1 * torch.randn(8, generator=gen, dtype=torch.float64)
        planted = project_into_omega_dark(
            torch.randn(8, generator=gen, dtype=torch.float64), w_u_b, top_k=3, final_norm_weight=fn_b,
        )
        planted = planted / torch.linalg.norm(planted)
        amp = torch.cat([
            torch.linspace(-1.2, 1.2, 18, dtype=torch.float64),
            torch.full((4,), 3.0, dtype=torch.float64),
        ]).unsqueeze(1)
        donor_b = (lat + amp * planted.unsqueeze(0)) @ rot_d
        recip_b = lat * 1.4 - 0.25
        diff_r1 = extract_cross_scale_coaxial_diff(
            donor_b, recip_b, w_u_b, rank=1, prefix_len=18, top_k=3, final_norm_weight=fn_b,
        )
        steered_r1 = recip_b[-1] + diff_r1.dark_bridge_basis.T @ diff_r1.bridge_coords
        wrong_r1 = recip_b[-1] - diff_r1.dark_bridge_basis.T @ diff_r1.bridge_coords
        before_r1 = float(torch.linalg.norm(
            project_into_omega_dark(diff_r1.aligned[-1] - recip_b[-1], w_u_b, top_k=3, final_norm_weight=fn_b)
        ).item())
        after_r1 = float(torch.linalg.norm(
            project_into_omega_dark(diff_r1.aligned[-1] - steered_r1, w_u_b, top_k=3, final_norm_weight=fn_b)
        ).item())
        wrong_norm_r1 = float(torch.linalg.norm(
            project_into_omega_dark(diff_r1.aligned[-1] - wrong_r1, w_u_b, top_k=3, final_norm_weight=fn_b)
        ).item())
        self.assertLess(after_r1, 0.2 * before_r1)
        self.assertGreater(wrong_norm_r1, 1.8 * before_r1)

        # Cross-device guard: `recip_hidden`, `recip_wu`, and `final_norm_weight` on a simulated CUDA device.
        sim_cuda = torch.device("cuda", 0)

        class _SimDevTensor(torch.Tensor):
            @staticmethod
            def __new__(cls, data: torch.Tensor, sim_dev: torch.device) -> "_SimDevTensor":
                inst = torch.Tensor._make_subclass(cls, data.as_subclass(torch.Tensor).detach().clone(), False)
                inst._sim_dev = sim_dev
                return inst

            @property
            def device(self) -> torch.device:  # type: ignore[override]
                return self._sim_dev

            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                kwargs = {} if kwargs is None else dict(kwargs)
                if func in (torch.Tensor.to, torch.Tensor.float, torch.Tensor.double):
                    self_t = args[0]
                    raw = self_t.as_subclass(torch.Tensor)
                    dev = kwargs.get("device")
                    dtype = torch.float32 if func is torch.Tensor.float else (
                        torch.float64 if func is torch.Tensor.double else kwargs.get("dtype")
                    )
                    for a in args[1:]:
                        if isinstance(a, (str, torch.device)):
                            dev = a
                        elif isinstance(a, torch.dtype):
                            dtype = a
                        elif isinstance(a, torch.Tensor):
                            dev, dtype = a.device, a.dtype
                    t_dev = getattr(self_t, "_sim_dev", raw.device) if dev is None else torch.device(dev)
                    out = raw.to(dtype=dtype) if dtype is not None else raw.clone()
                    return out if t_dev.type == "cpu" else cls(out, t_dev)

                devs = set()
                def _unwrap(x):
                    if isinstance(x, torch.Tensor):
                        devs.add(x.device)
                        return x.as_subclass(torch.Tensor)
                    if isinstance(x, (list, tuple)):
                        return type(x)(_unwrap(v) for v in x)
                    return x

                u_args = tuple(_unwrap(a) for a in args)
                u_kwargs = {k: _unwrap(v) for k, v in kwargs.items()}
                if len(devs) > 1:
                    raise RuntimeError(f"Expected all tensors to be on the same device, got {devs}")
                res = func(*u_args, **u_kwargs)
                only_dev = next(iter(devs), torch.device("cpu"))
                if only_dev.type != "cpu" and isinstance(res, torch.Tensor):
                    return cls(res, only_dev)
                return res

        diff_mixed = extract_cross_scale_coaxial_diff(
            donor_b,
            _SimDevTensor(recip_b, sim_cuda),
            _SimDevTensor(w_u_b, sim_cuda),
            rank=1,
            prefix_len=18,
            top_k=3,
            final_norm_weight=_SimDevTensor(fn_b, sim_cuda),
        )
        torch.testing.assert_close(diff_mixed.bridge_coords, diff_r1.bridge_coords)
        torch.testing.assert_close(diff_mixed.dark_bridge_basis, diff_r1.dark_bridge_basis)

    def test_prefix_length_governs_the_fitted_map(self):
        donor, recip, w_u, _ = self._trajectories()
        prefix = extract_cross_scale_coaxial_diff(donor, recip, w_u, rank=2, prefix_len=6)
        whole = extract_cross_scale_coaxial_diff(donor, recip, w_u, rank=2)
        self.assertEqual(prefix.prefix_len, 6)
        self.assertEqual(whole.prefix_len, 12)
        self.assertNotAlmostEqual(prefix.platos.s_quotient, whole.platos.s_quotient, places=4)
        self.assertLess(prefix.alignment_residual_frac, 0.15)

    def test_coaxial_diff_rejects_incompatible_trajectories(self):
        donor, recip, w_u, _ = self._trajectories()
        with self.assertRaisesRegex(ValueError, r"trajectory length mismatch"):
            extract_cross_scale_coaxial_diff(donor, recip[:-1], w_u, rank=2)
        with self.assertRaisesRegex(ValueError, r"donor_hidden must be 2D"):
            extract_cross_scale_coaxial_diff(donor[0], recip[0], w_u, rank=2)
        with self.assertRaisesRegex(ValueError, r"prefix_len must lie in"):
            extract_cross_scale_coaxial_diff(donor, recip, w_u, rank=2, prefix_len=1)
        with self.assertRaisesRegex(ValueError, r"rank must be >= 1"):
            extract_cross_scale_coaxial_diff(donor, recip, w_u, rank=0)


if __name__ == "__main__":
    unittest.main()
