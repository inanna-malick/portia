"""Gate-1 regressions: rare interior negatives and fit-only sidecar geometry."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch

from mech_interp.fisher_compiler import (
    _solve_two_factor_span_diode, _unwrap_sql_circuit_plan, _verify_preloaded_bundle_provenance,
    compile_fisher_cartridge_from_captures, fit_sibling_pair_g_pair_whitener, load_capture_bundle,
    resolve_lowered_circuit_plan,
)
from tests.lab_bridge.test_rust_circuit_plan_seam import _synthetic_capture_bundle


class CompilerSeams(unittest.TestCase):
    def test_rare_interior_outlier_remains_silent_at_08b_width(self):
        positives = torch.zeros(12, 1024)
        positives[:, 0] = 4.0
        interior = torch.zeros(18000, 1024)
        interior[:, 1] = 4.0
        for bank, contrast, limit, options in [
            ("Result", 0.89, 0.02, dict(g_pos=6.4, g_neg_per_block=[-10.5], pos_weight=300.,
                                       neg_weight=380., within_weight=50., lam_gate=20., lam_up=25., irls_steps=11)),
            ("Plan", 2.05, 0.015, dict(g_pos=6., g_neg_per_block=[-9.5], pos_weight=260.,
                                      neg_weight=260., within_weight=30., lam_gate=85., lam_up=140.)),
        ]:
            with self.subTest(bank=bank):
                interior[-1, :3] = torch.tensor([3., 0., contrast])
                (gate, up), = _solve_two_factor_span_diode(
                    positives, [interior], [interior], [positives, interior], **options,
                )
                activation = torch.nn.functional.silu(interior @ gate) * (interior @ up)
                self.assertLess(activation.abs().max().item(), limit)
                self.assertGreater((positives @ gate).min().item(), 3.5)

    def test_digest_witnesses_select_the_open_file_not_the_first_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            capture = root / 'capture.json'
            sidecar = root / 'acts.st'
            save_file({'activations.22': torch.ones(1, 2)}, sidecar)
            digest = hashlib.sha256(sidecar.read_bytes()).hexdigest()
            other = 'a' * 64
            matching = dict(sidecar_rel_path='./acts.st', raw_safetensors_sha256=digest)
            receipts = [dict(sidecar_rel_path='other/acts.st', raw_safetensors_sha256=other), matching]
            legacy = dict(ribbon_bridge={}, activations_safetensors_sha256=digest.upper())
            plan = dict(schema_version='portia-circuit-plan-v2', domain_spec=dict(domain='sql', legacy_sql_plan=legacy),
                        sidecar_bindings=receipts)
            data = dict(activations_safetensors=sidecar.name, sidecar_bytes_sha256=digest, lowered_circuit_plan=plan)
            capture.write_text(json.dumps(data))
            meta, tensors = load_capture_bundle(capture)
            self.assertEqual(meta['_opened_sidecar_bytes_sha256'], digest)
            self.assertEqual(_unwrap_sql_circuit_plan(plan, opened_sidecar=sidecar, base_dir=root)
                             ['activations_safetensors_sha256'], digest)
            for changed in (dict(activations_safetensors_sha256=other),
                            dict(sidecar_bindings=[*receipts, dict(matching, raw_safetensors_sha256=other)]),
                            dict(sidecar_bindings=receipts[:1])):
                with self.subTest(changed=changed):
                    bad_plan = dict(plan, **changed)
                    with self.assertRaisesRegex(ValueError, 'conflicts|no receipt matches'):
                        _unwrap_sql_circuit_plan(bad_plan, opened_sidecar=sidecar, base_dir=root)
                    capture.write_text(json.dumps(dict(data, lowered_circuit_plan=bad_plan)))
                    with self.assertRaisesRegex(ValueError, 'conflicts|no receipt matches'):
                        load_capture_bundle(capture)
                    with self.assertRaisesRegex(ValueError, 'conflicts|no receipt matches'):
                        _verify_preloaded_bundle_provenance(capture, meta, tensors)
            capture.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'conflicts'):
                _verify_preloaded_bundle_provenance(capture, dict(meta, activations_safetensors_sha256=other), tensors)

    def test_sql_domain_normalization_cannot_hide_inner_digest(self):
        inner = dict(ribbon_bridge={}, activations_safetensors_sha256='a' * 64)
        for key in ('domain_spec', 'domain'):
            plan = dict(schema_version='portia-circuit-plan-v2', sidecar_bytes_sha256='a' * 64,
                        **{key: dict(domain=' SQL ', legacy_sql_plan=inner)})
            self.assertEqual(_unwrap_sql_circuit_plan(plan), inner)
            with self.assertRaisesRegex(ValueError, 'conflicts'):
                _unwrap_sql_circuit_plan(dict(plan, sidecar_bytes_sha256='b' * 64))

    def test_duplicate_capture_plan_and_preload_fields_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp) / 'capture.json'
            save_file({'activations.22': torch.ones(1, 2)}, Path(str(capture) + '.activations.safetensors'))
            capture.write_text('{}')
            bundle = load_capture_bundle(capture)
            capture.write_text('{"lowered_circuit_plan":{"sidecar_bytes_sha256":"a","sidecar_bytes_sha256":"b"}}')
            for read, args in [(load_capture_bundle, (capture,)), (resolve_lowered_circuit_plan, (capture, {}, capture)),
                               (_verify_preloaded_bundle_provenance, (capture, *bundle))]:
                with self.subTest(read=read.__name__), self.assertRaisesRegex(ValueError, 'sidecar_bytes_sha256: duplicate'):
                    read(*args)

    def test_cv_centers_and_weights_only_fit_world_pairs(self):
        rows = torch.tensor([[1., 0.], [800., -800.], [3., 0.], [0., 900.]])
        tensors = {'sibling_pairs.post_pos_mean.22': rows, 'sibling_pairs.post_neg_mean.22': rows.clone(),
                   'sibling_pairs.world_weights': torch.tensor([1., 800., 3., 900.])}
        diagnostics = {}
        for key in ('world_ids', 'pair_trajectory_ids'):
            gram, count = fit_sibling_pair_g_pair_whitener(
                tensors, 22, 2, fit_trajs={0, 2}, meta={'sibling_pairs': {key: [0, 1, 2, None]}},
                diagnostics=diagnostics,
            )
            self.assertEqual(count, 2)
            self.assertEqual(diagnostics, dict(status='fit_only', total_pairs=4, used_pairs=2))
            torch.testing.assert_close(gram, torch.tensor([[.75, 0.], [0., 0.]]))
        self.assertEqual(fit_sibling_pair_g_pair_whitener(tensors, 22, 2, fit_trajs={0, 2},
                                                          diagnostics=diagnostics), (None, 0))
        self.assertEqual(diagnostics, dict(status='omitted_unpartitioned', total_pairs=4, used_pairs=0))
        full, count = fit_sibling_pair_g_pair_whitener(tensors, 22, 2)
        self.assertEqual(count, 4)
        self.assertGreater(full[1, 1].item(), 100.)

    def test_pair_ids_survive_sidecar_load_without_f32_rounding(self):
        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp) / 'capture.json'
            capture.write_text(json.dumps({'activations_safetensors': 'pairs.st'}))
            rows = torch.ones(2, 2)
            ids = [2**24, 2**24 + 1]
            save_file({'sibling_pairs.post_pos_mean.22': rows, 'sibling_pairs.post_neg_mean.22': rows.clone(),
                       'sibling_pairs.world_ids': torch.tensor(ids)}, capture.parent / 'pairs.st',
                      metadata={'pair_trajectory_ids': json.dumps(ids)})
            meta, tensors = load_capture_bundle(capture)
            _, count = fit_sibling_pair_g_pair_whitener(tensors, 22, 2, fit_trajs={ids[0]}, meta=meta)
            self.assertEqual(count, 1)

    def test_pair_ids_are_nullable_u32_across_metadata_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp) / 'capture.json'
            pairs = Path(str(capture) + '.activations.safetensors')
            rows = torch.ones(2, 2)
            arrays = {'sibling_pairs.post_pos_mean.22': rows, 'sibling_pairs.post_neg_mean.22': rows.clone()}
            for source in ('capture', 'header', 'tensor'):
                for invalid in (-1, 2**32, True, 1.0):
                    ids = [invalid, invalid]
                    with self.subTest(source=source, invalid=invalid):
                        capture.write_text(json.dumps({'world_ids': ids} if source == 'capture' else {}))
                        save_file(arrays | ({'sibling_pairs.world_ids': torch.tensor(ids)} if source == 'tensor' else {}),
                                  pairs, metadata={'world_ids': json.dumps(ids)} if source == 'header' else {})
                        with self.assertRaisesRegex(ValueError, 'integer in'):
                            load_capture_bundle(capture)
            ids = [None, 2**32 - 1]
            capture.write_text(json.dumps({'sibling_pairs': {'world_ids': ids}}))
            save_file(arrays, pairs, metadata={'sibling_pairs.pair_trajectory_ids': json.dumps(ids)})
            meta, tensors = load_capture_bundle(capture)
            self.assertEqual(_verify_preloaded_bundle_provenance(capture, meta, tensors), meta['_opened_sidecar_bytes_sha256'])
            _, used = fit_sibling_pair_g_pair_whitener(tensors, 22, 2, meta=meta, fit_trajs={ids[1]})
            self.assertEqual(used, 1)

    def test_preload_rejects_relabelled_missing_or_invented_world_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp) / 'capture.json'
            save_file({'activations.22': torch.ones(1, 2)}, Path(str(capture) + '.activations.safetensors'))
            capture.write_text(json.dumps({'pair_trajectory_ids': [0, 1]}))
            meta, tensors = load_capture_bundle(capture)
            self.assertEqual(_verify_preloaded_bundle_provenance(capture, meta, tensors), meta['_opened_sidecar_bytes_sha256'])
            for disk, memory in [([0, 1], [0, 0]), ([0, 1], None), (None, [0, 1])]:
                capture.write_text(json.dumps({'pair_trajectory_ids': disk} if disk is not None else {}))
                preloaded = dict(meta)
                preloaded.pop('pair_trajectory_ids')
                if memory is not None:
                    preloaded['world_ids'] = memory
                with self.subTest(disk=disk, memory=memory), self.assertRaisesRegex(ValueError, 'sibling-pair world IDs'):
                    _verify_preloaded_bundle_provenance(capture, preloaded, tensors)

    def test_shared_world_result_gram_and_unobserved_fit_world(self):
        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp) / 'capture.json'
            width = 32
            meta = _synthetic_capture_bundle(width, 'Qwen/Qwen3.5-0.8B-Base', 3584)
            capture.write_text(json.dumps(meta))
            plan = resolve_lowered_circuit_plan(capture, meta)
            diode = plan['payload_diodes']['result_array_open_diode']
            named = meta['compiler_weight_geometry']['named_token_unembeddings']
            named[str(diode['promote_token_id'])] = named['Result']
            named[str(diode['suppress_token_ids'][0])] = named['Ask']
            meta['lowered_circuit_plan'] = plan
            rows = torch.tensor(meta.pop('activations')['22'])
            meta.pop('residuals')
            generator = torch.Generator().manual_seed(17)
            for world in (0, 1):
                for nonempty in (True, False):
                    start = len(rows)
                    meta['obligations'][1]['positive_prompt_indices'].append(start)
                    banks = ['OrientTrunk', 'ModePlan:Result'] + ['ModePayload:Result'] * diode['min_span_tokens']
                    episode = torch.randn(len(banks), width, generator=generator)
                    fork = 2 + diode['fork_token_offset']
                    episode[fork].zero_()
                    episode[fork, :2] = torch.tensor([4 if nonempty else -4, 3 if world else -3])
                    label = 'nonempty_result_pos2_indices' if nonempty else 'empty_result_pos2_indices'
                    meta.setdefault(label, []).append(start + fork)
                    rows = torch.cat([rows, episode])
                    meta['capture_row_banks'].extend(banks)
                    meta['row_trajectory_ids'].extend([world] * len(banks))
            meta['world_ids'] = [0, 1, 99, None]
            capture.write_text(json.dumps(meta))
            save_file({'activations.22': rows, 'residuals.22': rows.clone(), 'sibling_pairs.post_pos_mean.22': rows[:4].clone(),
                       'sibling_pairs.post_neg_mean.22': rows[:4].clone()}, Path(str(capture) + '.activations.safetensors'))
            with patch('mech_interp.fisher_compiler._solve_two_factor_span_diode', wraps=_solve_two_factor_span_diode) as solve:
                result = compile_fisher_cartridge_from_captures(capture, fit_trajs={0, 1, 99}, include_mode_plan=False)
            self.assertEqual(result['sibling_pair_whitening'], dict(status='fit_only', total_pairs=4, used_pairs=2))
            result_call, = [call for call in solve.call_args_list if call.kwargs.get('pair_weight') == 450.0]
            expected = torch.zeros(width, width, dtype=torch.float64)
            expected[1, 1] = 9.0
            torch.testing.assert_close(result_call.kwargs['G_pair'], expected)
