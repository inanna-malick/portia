"""Structural budgets and patchable public namespaces for worker and lab packages."""
from collections import OrderedDict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


class Intercepted(Exception):
    """Stop the real operation at its first external dependency."""


class PackageBoundaryTests(unittest.TestCase):
    def test_a4_package_sizes(self):
        for name in (
            'inkling_lab/bundle_io', 'inkling_lab/capture_runner', 'inkling_lab/patch_eval',
            'inkling_lab/trace_queries', 'inkling_worker/batching/http_daemon',
            'mech_interp/scopes/attribution_patching', 'mech_interp/scopes/head_and_patchscope',
            'qwen_worker/engine', 'worker_common/inkling_loop_pass', 'wsm_cavalry/bench_driver',
        ):
            directory = SCRIPTS / name
            with self.subTest(package=name):
                self.assertTrue((directory / '__init__.py').is_file())
            for leaf in directory.rglob('*.py'):
                with self.subTest(leaf=leaf.relative_to(SCRIPTS)):
                    self.assertLessEqual(len(leaf.read_bytes().splitlines()), 650)

    def test_rebound_lab_configuration(self):
        from inkling_lab import bundle_io, capture_runner, patch_eval

        with patch('inkling_lab.bundle_io.ANCHORS_FILENAME', 'test.parquet'):
            paths = bundle_io.BundlePaths.from_bundle_dir('bundle')
            self.assertEqual(paths.anchors_parquet, Path('bundle/test.parquet'))
        with patch('inkling_lab.capture_runner._EFFORT_PRESETS', {'test': 0.25}):
            self.assertEqual(capture_runner.parse_tml_effort('test'), 0.25)
        with patch('inkling_lab.patch_eval.VALID_ARMS', ('canary',)):
            self.assertEqual(patch_eval._canonical_bundle_arm('CANARY', ''), 'canary')

    def test_trace_mount_uses_patched_generation_resolver(self):
        from inkling_lab.trace_queries import mount_trace_views

        with patch('inkling_lab.trace_queries._pin_trace_parquet_paths', side_effect=Intercepted) as pin:
            with self.assertRaises(Intercepted):
                mount_trace_views(None, bundle_dir='bundle')
            pin.assert_called_once_with(None, None, None, bundle_dir='bundle')

    def test_patchscopes_use_package_analyzer_and_glosses(self):
        from mech_interp.scopes.attribution_patching import _clean_plot_token
        from mech_interp.scopes.head_and_patchscope import probe_gqa_source_span_competition

        with patch('mech_interp.scopes.attribution_patching._CJK_GLOSS_MAP', {'猫': 'cat'}):
            self.assertEqual(_clean_plot_token('猫'), 'cat')
        with patch('mech_interp.scopes.head_and_patchscope.HeadAndPatchscopeAnalyzer', side_effect=Intercepted) as make:
            with self.assertRaises(Intercepted):
                probe_gqa_source_span_competition(None, None, '', 1, 2, {})
            make.assert_called_once_with(model=None, tokenizer=None)

    def test_worker_leaves_use_package_resolvers(self):
        from inkling_worker.batching.http_daemon import _resolve_deflated_siblings_slot
        from qwen_worker.engine import LiveQwen35Engine
        from worker_common.inkling_loop_pass import unwrap_inkling_text_backbone

        with patch('inkling_worker.batching.http_daemon._resolve_deflated_siblings_slots', return_value=['probe']):
            self.assertEqual(_resolve_deflated_siblings_slot({}), 'probe')
        with patch('qwen_worker.engine.try_resolve_cached_snapshot_dir', return_value='/cache/model') as resolve:
            self.assertEqual(LiveQwen35Engine._resolve_model_path('model'), '/cache/model')
            resolve.assert_called_once_with('model')
        with patch('worker_common.inkling_loop_pass.unwrap_text_backbone', side_effect=Intercepted) as unwrap:
            model = object()
            with self.assertRaises(Intercepted):
                unwrap_inkling_text_backbone(model)
            unwrap.assert_called_once_with(model)

    def test_benchmark_jobs_use_package_suite_catalog(self):
        from wsm_cavalry.bench_driver import normalize_suite_name

        with patch('wsm_cavalry.bench_driver.WSM_SUITES', ('canary',)):
            self.assertEqual(normalize_suite_name('canary'), 'canary')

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
