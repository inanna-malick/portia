"""Structural budgets and patchable public namespaces for worker and lab packages."""
from collections import OrderedDict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


SCRIPTS = Path(__file__).resolve().parents[2]


class Intercepted(Exception):
    """Stop the real operation at its first external dependency."""


class PackageBoundaryTests(unittest.TestCase):
    def test_source_budgets(self):
        for directory in {path.parent for path in SCRIPTS.rglob('*.py')}:
            with self.subTest(directory=directory.relative_to(SCRIPTS)):
                self.assertLessEqual(len(list(directory.glob('*.py'))), 8)

        for package, file_limit in {
            'inkling_worker/batching/step_batcher': 7,
            'inkling_worker/engine': 6,
            'mech_interp/branch_tree_xray': 7,
            'mech_interp/fisher_compiler': 7,
            'mech_interp/scopes/latent_scope': 5,
            'mech_interp/scopes/deltanet_state_scope': 5,
            'mech_interp/workbench': 8,
        }.items():
            directory = SCRIPTS / package
            with self.subTest(package=package):
                self.assertTrue((directory / '__init__.py').is_file())
                self.assertLessEqual(len(list(directory.rglob('*.py'))), file_limit)
            for leaf in directory.rglob('*.py'):
                with self.subTest(leaf=leaf.relative_to(SCRIPTS)):
                    self.assertLessEqual(len(leaf.read_bytes().splitlines()), 700)

    def test_anchor_cache_and_lock_have_one_owner(self):
        from inkling_worker.batching import step_batcher
        from inkling_worker.batching.step_batcher import capture

        self.assertIs(step_batcher._STATES_SAFETENSORS_LOCK, capture._STATES_SAFETENSORS_LOCK)
        self.assertIs(step_batcher._STATES_SAFETENSORS_CACHE, capture._STATES_SAFETENSORS_CACHE)
        self.assertIs(step_batcher.flush_turn_anchor_states_safetensors, capture.flush_turn_anchor_states_safetensors)

    def test_rebinding_cache_cap_evicts_the_oldest_dirty_stream(self):
        import torch
        from inkling_worker.batching import step_batcher

        rows = [torch.zeros(1, 2)]
        with TemporaryDirectory() as tmp, patch.object(step_batcher, 'STATES_SAFETENSORS_CACHE_CAP', 1), \
                patch.object(step_batcher, '_STATES_SAFETENSORS_CACHE', OrderedDict()) as cache:
            first, second = (Path(tmp) / name for name in ('first.safetensors', 'second.safetensors'))
            for path in (first, second):
                step_batcher.append_turn_anchor_states_safetensors(path, rows, rows, [1], flush=False)
            self.assertEqual(list(cache), [second.resolve()])
            self.assertTrue(first.is_file())
            self.assertFalse(second.exists())

    def test_rebinding_sibling_limit_rejects_request_before_decode(self):
        from inkling_worker.batching import step_batcher

        batcher = step_batcher.ContinuousStepBatcher.__new__(step_batcher.ContinuousStepBatcher)
        with patch.object(step_batcher, 'MAX_DEFLATED_SIBLINGS', 1), self.assertRaisesRegex(ValueError, r'1\.\.=1'):
            batcher.generate_deflated_siblings({'k_siblings': 2, 'base_turn': {}})

    def test_engine_initialization_uses_package_checkpoint_loader(self):
        from inkling_worker import engine

        with TemporaryDirectory() as checkpoint, patch('inkling_worker.engine.load_inkling_text_checkpoint',
                                                       side_effect=Intercepted) as loader:
            with self.assertRaises(Intercepted):
                engine.LiveInkling2LoopEngine(checkpoint, device='cpu')
            loader.assert_called_once()
            self.assertEqual(loader.call_args.args, (checkpoint,))

    def test_fisher_solver_uses_package_capture_loader(self):
        from mech_interp import fisher_compiler

        path = Path(__file__)
        with patch.object(fisher_compiler, 'load_capture_bundle', side_effect=Intercepted) as loader:
            with self.assertRaises(Intercepted):
                fisher_compiler.compile_fisher_cartridge_from_captures(path)
            loader.assert_called_once_with(path)

    def test_branch_forward_uses_package_bank_mounter(self):
        import torch
        from mech_interp import branch_tree_xray as xray

        model = torch.nn.Linear(1, 1)
        with patch.object(xray, '_get_layers', return_value=[]), \
                patch.object(xray, '_get_unembedding_and_final_norm', return_value=(model.weight, model.bias)), \
                patch.object(xray, 'CartridgeBankMounter', side_effect=Intercepted) as mount:
            with self.assertRaises(Intercepted):
                xray._compute_branch_forward_and_span_atp(model, None, [], 0, 1, None)
            mount.assert_called_once_with(model, None)

    def test_deltanet_recurrence_uses_package_layer_resolver(self):
        from mech_interp.scopes import deltanet_state_scope as scope

        model = object()
        with patch.object(scope, '_get_layers', side_effect=Intercepted) as layers:
            with self.assertRaises(Intercepted):
                scope.DeltaNetStateScope(model, None)
            layers.assert_called_once_with(model)

    def test_latent_kinematics_uses_package_similarity(self):
        import torch
        from mech_interp.scopes import latent_scope as scope

        scorer = scope.LatentScorer.__new__(scope.LatentScorer)
        scorer.n_layers = 1
        with patch.object(scope, 'cosine_similarity', side_effect=Intercepted) as similarity:
            with self.assertRaises(Intercepted):
                scorer.analyze_step_kinematics('', [], hidden_states=[torch.ones(1, 1, 2)])
            similarity.assert_called_once()
            self.assertEqual(similarity.call_args.args[0].tolist(), [[1.0, 1.0]])

    def test_workbench_dispatch_uses_either_public_patch_path(self):
        import portia_mech_interp_workbench as entrypoint
        from mech_interp import workbench

        argv = ['wb', 'compile', '--captures', 'input', '--conic-cartridge', 'baseline',
                '--out-cartridge', 'out', '--out-dir', 'plots']
        for name, caller in [('portia_mech_interp_workbench', workbench), ('mech_interp.workbench', entrypoint)]:
            with self.subTest(name=name), patch.object(sys, 'argv', argv), patch(name + '.cmd_compile_and_xray') as cmd:
                caller.main()
                cmd.assert_called_once()
                self.assertEqual(cmd.call_args.args[0].captures, 'input')

    def test_attribution_reads_rebound_workbench_token_map(self):
        import torch
        import portia_mech_interp_workbench as wb

        with patch.object(wb, '_get_layers', return_value=[]), patch.object(wb, 'MODE_TOKEN_IDS_QWEN35', {}):
            with self.assertRaises(KeyError) as missing:
                wb.run_atp_and_deltanet_xray(torch.nn.Linear(1, 1), None, '', '', Path('.'))
            self.assertEqual(missing.exception.args, ('Write',))
