"""Run the v6 CLI on physical CPU tapes with planted organ fits at the target-layer capacity boundary."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from scripts.tests.mech_interp.fixtures.plan import as_sql_plan
from unittest.mock import patch

from safetensors.torch import save_file
import torch
from torch import nn

from mech_interp.branch_tree_xray.lineage import MODE_TOKEN_IDS_QWEN35
from mech_interp.v6_compiler import compile_v6_cartridge as compiler
from tests.mech_interp.test_sql_organs import fixture_tokenizer
from tests.v6_compiler.test_compile_v6_cartridge import read_tape
from tests.v6_compiler.test_propagator import _ToySwiGLUMLP


class ReceiptModel(nn.Module):
    """Remember the layer-0 write on a currency token and expose that memory at the READ fork."""
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(2):
            block = nn.Module()
            block.mlp = _ToySwiGLUMLP(2, 4)
            for parameter in block.parameters():
                nn.init.zeros_(parameter)
            self.layers.append(block)
        self.lm_head = nn.Linear(2, max(MODE_TOKEN_IDS_QWEN35.values()) + 1, bias=False)
        nn.init.zeros_(self.lm_head.weight)
        with torch.no_grad():
            self.lm_head.weight[MODE_TOKEN_IDS_QWEN35['Read'], 1] = 1

    def forward(self, input_ids, past_key_values=None, **kwargs):
        x = torch.stack((input_ids == ord(':'), input_ids == ord('$')), dim=-1).float()
        delta = self.layers[0].mlp(x) + self.layers[1].mlp(x)
        memory = delta.sum(dim=1, keepdim=True)
        if past_key_values is not None:
            memory = memory + past_key_values
        return SimpleNamespace(past_key_values=memory, logits=self.lm_head(memory))


def diode(width, axis, gain):
    direction = [float(axis == index) for index in range(2)]
    return dict(w_gate=[[2 * value for value in direction]] * width, w_up=[direction] * width,
                w_down=[[gain * value / width] * width for value in direction])


class TestV6Publication(unittest.TestCase):
    def test_cli_capacity_causal_scrub_and_static_publication(self):
        tokenizer = fixture_tokenizer()
        model_id = 'Qwen/Qwen3.5-9B'
        tapes = [read_tape(world, False, with_rows=True) for world in (0, 1, 3)]
        for index, tape in enumerate(tapes):
            tape.decision.update(warranted=True, router_row=index, positive_router_row=index, rule='R3')
        for case in ('passed', 'redundant_scrub', 'skip', 'fit_exception', 'held_out_parity', 'held_out_router', 'overflow'):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp, ExitStack() as mocks:
                root = Path(tmp)
                sidecar = root/'rows.safetensors'
                save_file({'activations.0': torch.zeros(6, 2),
                           'activations.1': torch.tensor([[1., 0.]] * 3 + [[0., 0.]] * 3)}, sidecar)
                digest = hashlib.sha256(sidecar.read_bytes()).hexdigest()
                plan = dict(aux_layer=0, target_layer=1, d_model=2,
                            turn_framing={'kind': 'post_think_direct'}, ribbon_bridge={}, orient_router={'min_guard_margin': 1.5})
                meta = dict(model_family=model_id, checkpoint_revision='fixture', lowered_circuit_plan=as_sql_plan(plan, family=model_id),
                            sidecar_bytes_sha256=digest,
                            activations_safetensors=sidecar.name, row_trajectory_ids=[0, 1, 3, 0, 1, 3],
                            capture_row_banks=['OrientTrunk'] * 3 + ['Base'] * 3, operational_tape={'schema_version': 2},
                            oracle_decisions=[t.decision for t in tapes], sibling_pairs={'records': []},
                            obligations=[dict(bank_name='OrientTrunk', obligation_id='R3', expected_mode='Read',
                                              layer=1, positive_prompt_indices=[0, 1, 2])])
                capture = root/'capture.json'
                capture.write_text(json.dumps(meta))
                args = ['compile-v6', '--tag', '9b', '--model', model_id, '--captures', str(capture),
                        '--plan-source', 'embedded', '--out-root', tmp]
                if case == 'skip':
                    args.append('--skip-static-fusion')
                mocks.enter_context(patch('sys.argv', args))
                mocks.enter_context(patch('transformers.utils.cached_file', return_value='fixture/config.json'))
                mocks.enter_context(patch.object(torch.cuda, 'is_available', return_value=False))
                model = ReceiptModel()
                width = 128 if case == 'overflow' else 126
                router = dict(diode(width, 0, .001), slot_lo=4, slot_hi=4+width, obligation_id='R3')
                scrub = dict(diode(2, 1, 0. if case == 'redundant_scrub' else 1.), slot_lo=4, slot_hi=6, guard_organ='toolobs_decay_scrub')
                core = dict(header={'model_family': model_id}, base_intermediate_size=4, widened_slots=128,
                            banks={'OrientTrunk': {'1': [router]}, 'Prefill:ToolObs': {'0': [scrub]}})
                fit = mocks.enter_context(patch.object(compiler, 'compile_fisher_cartridge_from_captures',
                    return_value=dict(manifest=core, diagnostics={}, coaxial_l15_metrics={}, guard_inputs={
                        'auxiliary_projection': ('0', '1', torch.ones(2), 1e-6),
                        'synthetic_guard_rows': {'negative_rows.Prefill:ToolObs.0.toolobs_decay_scrub': torch.zeros(1, 2)}})))
                s2 = dict(gqa_layer=1, rank_r=2, mean_matched_vs_decoy_margin_before=0., mean_matched_vs_decoy_margin_after=1.)
                binding = dict(pairs=0, mean_candidate=None, mean_upstream=None)
                for name, value in dict(load_qwen_for_mech_interp=(model, tokenizer, 'fixture'), result_contract={},
                        result_rows={}, calibration_audit=({}, {}), load_operational_tapes=tapes,
                        _extract_top_vocab_basis=torch.empty(0, 2), fit_laminar_transport_basis=SimpleNamespace(
                            src_layer=0, dst_layer=1, singular_gains=[], identity_cos_by_carrier=[], max_forb_leak=0.),
                        harvest_and_compile_full_select_relational_bridge=('0', [diode(2, 1, .001)], [], s2, None),
                        compile_machine1_cgs2_and_cardinality_organ=('0', [], [], [diode(2, 0, .001)], dict(mem_heads=[])),
                        recapture_machine1_grazing={}, _guard_binding_receipt={'by_entry': {'cold': binding, 'warm': binding}},
                        measure_interior_silence={}, measure_payload_shadow={}, render_payload_diagnostics=None, assess_rails=dict(status='passed', failures=[])).items():
                    mocks.enter_context(patch.object(compiler, name, return_value=value))

                # Inject each fault into the real fusion path independently. The tiny router writes let an
                # inverted gate clear the bf16 residual parity rail but fail native held-out router replay.
                fuse = compiler.fuse_v6_manifest_two_tier
                def candidate(*args, **kwargs):
                    if case == 'fit_exception':
                        raise ValueError('fixture fit exception')
                    result = fuse(*args, **kwargs)
                    if case.startswith('held_out'):
                        entry = result['static_manifest']['permanent_static']['1'][0]
                        if case == 'held_out_router':
                            entry['w_gate'] = [[-2., 0.]] * width
                        else:
                            entry['w_down'][0] = [1.] * width
                    return result
                fusion = mocks.enter_context(patch.object(compiler, 'fuse_v6_manifest_two_tier', side_effect=candidate))
                if case in ('skip', 'passed', 'redundant_scrub'):
                    compiler.main()
                else:
                    with self.assertRaisesRegex(RuntimeError, 'slot width 130' if case == 'overflow' else 'S4 static fusion failed'):
                        compiler.main()
                self.assertEqual(fit.call_args.kwargs['auxiliary_transport'].dst_layer, 1)
                self.assertEqual(fit.call_args.kwargs['max_target_orient_slots'], 126)
                self.assertNotIn('extra_widened_slots', fit.call_args.kwargs)
                files = sorted((root/'cartridges_v6').glob('*.json'))
                if case == 'overflow':
                    self.assertFalse(files)
                    fusion.assert_not_called()
                    continue
                summary = json.loads((root/'gate1_v6_9b/xray_summary.json').read_text())
                s3 = summary['s3_ablation']
                self.assertEqual(s3['native_router_replay_fixtures'], [tapes[0].fixture])
                self.assertEqual(s3['rows'][0]['organ_name'], 'toolobs_decay_scrub')
                if case == 'redundant_scrub':
                    self.assertEqual(s3['rows'][0]['verdict'], 'redundant_barnacle')
                    self.assertEqual(s3['pruned_columns'], s3['baseline_columns'] - 2)
                else:
                    self.assertEqual(s3['rows'][0]['verdict'], 'load_bearing')
                    self.assertLess(s3['rows'][0]['delta_min_q05_margin'], -1.)
                s4 = summary['s4_static_fusion']
                if case in ('skip', 'passed', 'redundant_scrub'):
                    self.assertEqual(summary['sidecar_sha256'], digest)
                    dynamic = json.loads(Path(summary['dynamic_cartridge_path']).read_text())
                    self.assertEqual(dynamic['widened_slots'], 128)
                    self.assertEqual(dynamic['banks']['OrientTrunk']['1'][-1]['slot_hi'] - 4, 128)
                    if case == 'skip':
                        fusion.assert_not_called()
                        self.assertEqual(s4['status'], 'skipped')
                        self.assertEqual(len(files), 1)
                    else:
                        self.assertEqual(s4['status'], 'passed')
                        self.assertEqual(len(files), 2)
                        static = Path(s4['static_cartridge_path'])
                        self.assertEqual(s4['candidate_sha256'], hashlib.sha256(static.read_bytes()).hexdigest())
                        self.assertTrue(s4['bf16_guard_receipt']['unhooked_forward_verified'])
                        self.assertEqual(s4['held_out']['world_ids'], [1, 3])
                        self.assertEqual(s4['held_out_router']['status'], 'passed')
                else:
                    self.assertEqual(s4['status'], 'failed')
                    self.assertEqual(summary['rails']['status'], 'failed')
                    self.assertIsNone(summary['dynamic_cartridge_path'])
                    self.assertFalse(files)
                    if case == 'held_out_router':
                        self.assertEqual(s4['held_out_router']['status'], 'failed')
                        self.assertLess(s4['held_out']['max_bisimulation_error_l2_bf16'], .10)
                    if case == 'held_out_parity':
                        self.assertIn('held-out static fusion exceeds tolerance', s4['failures'][0])
