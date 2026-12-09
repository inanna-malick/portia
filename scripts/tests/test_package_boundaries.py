"""Structural budgets and patchable public namespaces for worker and lab packages."""
import ast
from collections import OrderedDict, defaultdict
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


class Intercepted(Exception):
    """Stop the real operation at its first external dependency."""


def _tripwire_msg(subject: str, actual: int, ceiling: int, unit: str) -> str:
    return (
        f'{subject} has {actual} {unit} (ceiling {ceiling}); movable visibility tripwire: '
        'exists to make growth visible; bump with a 1-line rationale comment for '
        'intentional structural changes rather than golfing production code'
    )


class PackageBoundaryTests(unittest.TestCase):
    def test_buck_python_suites_partition_all_test_modules(self):
        tests = SCRIPTS / 'tests'
        suites = runpy.run_path(str(SCRIPTS.parent / 'build/rust/python_suites.bzl'))['PYTHON_SUITES']
        owners = defaultdict(list)
        for name, spec in suites.items():
            modules = {path for pattern in spec['modules'] for path in tests.glob(pattern)}
            excluded = {path for pattern in spec.get('exclude', []) for path in tests.glob(pattern)}
            self.assertTrue(modules - excluded, name)
            for path in sorted(modules - excluded):
                owners[path.relative_to(tests)].append(name)
        discovered = sorted(SCRIPTS.rglob('test_*.py'))
        self.assertEqual([p for p in discovered if not p.is_relative_to(tests)], [])
        expected = {path.relative_to(tests) for path in discovered}
        self.assertEqual(expected, set(owners))
        self.assertEqual({p: names for p, names in owners.items() if len(names) != 1}, {})

    def test_worker_import_and_subprocess_boundaries(self):
        packages = ('worker_common', 'inkling_worker', 'inkling_lab', 'qwen_worker', 'garak_lab')
        paths = list(SCRIPTS.glob('*.py'))
        for package in packages:
            paths.extend((SCRIPTS / package).rglob('*.py'))
        for path in sorted(paths):
            for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
                if isinstance(node, ast.List):
                    self.assertNotEqual([x.value for x in node.elts[:2] if isinstance(x, ast.Constant)],
                                        ['cargo', 'build'], str(path))
                if path.relative_to(SCRIPTS).parts[0] in ('worker_common', 'inkling_worker'):
                    names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                             else [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
                    for name in names:
                        self.assertNotEqual(name.split('.')[0], 'qwen_worker', str(path))

    def test_tensor_vm_and_qwen_package_layout(self):
        for package in ('qwen_worker/engine', 'qwen_worker/siblings/deflated'):
            self.assertTrue((SCRIPTS / package / '__init__.py').is_file(), package)
        # Movable visibility tripwires (~15-25% headroom over live 5, 7, 8 counts).
        for package, ceiling in [
            ('qwen_worker/siblings', 6),
            ('worker_common/tensor_vm', 8),
            ('tests/tensor_vm', 10),
        ]:
            actual = len(list((SCRIPTS / package).glob('*.py')))
            self.assertLessEqual(actual, ceiling, _tripwire_msg(package, actual, ceiling, '.py files'))

    def test_sub1k_source_budgets(self):
        split_packages = (
            'inkling_worker/sidecar_banks', 'inkling_worker/visit48_capture',
            'wsm_cavalry/fleet', 'wsm_cavalry/wind_tunnel', 'inkling_worker/batching/radix_siblings',
            'qwen_worker/siblings/deflated', 'worker_common/checkpoint', 'mech_interp/model_hooks',
        )
        for name in split_packages:
            self.assertTrue((SCRIPTS / name / '__init__.py').is_file(), name)
        for path in SCRIPTS.rglob('*.py'):
            relative = path.relative_to(SCRIPTS)
            if 'tests' not in relative.parts and not path.name.startswith('test_'):
                limit = 600 if any(Path(name) in relative.parents for name in split_packages) else 1000
                line_count = len(path.read_bytes().splitlines())
                self.assertLessEqual(
                    line_count, limit, _tripwire_msg(str(relative), line_count, limit, 'lines')
                )

    def test_checkpoint_cli_search_starts_at_repository(self):
        from worker_common import checkpoint

        with patch.dict('os.environ', PORTIA_CLI_BIN=''), \
                patch.object(checkpoint, 'candidate_cargo_target_dirs', side_effect=Intercepted) as candidates:
            with self.assertRaises(Intercepted):
                checkpoint.try_resolve_portia_cli_binary()
            candidates.assert_called_once_with(SCRIPTS.parent)

    def test_analysis_hooks_find_scripts_and_use_package_unwrapper(self):
        from mech_interp import model_hooks

        self.assertEqual(model_hooks._SCRIPTS_DIR, SCRIPTS)
        layers = object()
        with patch.object(model_hooks, 'unwrap_text_backbone', return_value=SimpleNamespace(layers=layers)):
            self.assertIs(model_hooks._get_layers(object()), layers)

    def test_fleet_lease_uses_package_session_names(self):
        from wsm_cavalry import fleet

        account = fleet.ColabAccountSlot()
        with patch.object(fleet, 'default_session_names', return_value=('offline',)) as names:
            self.assertEqual(account.resolved_session_names(), ('offline',))
            names.assert_called_once_with(account.max_concurrent_sessions, account.session_prefix)

    def test_wind_tunnel_uses_package_resolvers(self):
        from wsm_cavalry import wind_tunnel

        with patch.object(wind_tunnel, 'EVAL_SUITES', {'custom': ('custom_bank.json', None)}):
            parsed = wind_tunnel.EvalSuiteRunSpec.parse('custom')
            self.assertEqual(parsed.bank_file, 'custom_bank.json')
        with patch.object(wind_tunnel, '_snapshot_download', side_effect=Intercepted) as snap:
            with self.assertRaises(Intercepted):
                wind_tunnel.resolve_cached_hf_snapshot('Qwen/Qwen3.5-0.8B')
            snap.assert_called_once_with('Qwen/Qwen3.5-0.8B', local_files_only=True)

    def test_sidecar_manifest_uses_package_family_validator(self):
        from inkling_worker import sidecar_banks

        with patch.object(sidecar_banks, 'cartridge_family', side_effect=Intercepted) as family:
            with self.assertRaises(Intercepted):
                sidecar_banks.VisitStepSidecarBank.from_cartridge_manifest({}, d_model=1)
            family.assert_called_once_with({})

    def test_visit48_token_mask_uses_package_vocab_limit(self):
        from inkling_worker import visit48_capture

        with patch.object(visit48_capture, 'INKLING_NATURAL_VOCAB_LIMIT', 2):
            ids = [2, 1]
            mask, first = visit48_capture._compute_unforced_token_mask(None, [{'token_ids': ids}], ids, None)
            self.assertEqual((mask.tolist(), first), ([0, 1], 1))

    def test_radix_layer_visit_uses_package_executor(self):
        from inkling_worker.batching import radix_siblings

        cache = object.__new__(radix_siblings.SharedPrefixRadixBranchCache)
        ctx = object()
        with patch.object(radix_siblings, 'execute_visit_subblocks') as run:
            self.assertIs(cache.execute_layer_visit(ctx), run.return_value)
            run.assert_called_once_with(ctx, attn_and_post_conv_fn=cache._forward_attn_and_post_conv,
                                        post_mlp_conv_fn=cache._forward_post_mlp_conv)

    def test_qwen_sibling_request_uses_package_site_parser(self):
        from qwen_worker.siblings import deflated

        engine = SimpleNamespace(model=SimpleNamespace(layers=[None]), d_model=1, device='cpu')
        req = {'arm': 'stock_unperturbed', 'qwen_turn': {'prompt_token_ids': [1], 'stop_token_ids': [2]}}
        with patch.object(deflated, '_parse_intervention_site', side_effect=Intercepted) as site:
            with self.assertRaises(Intercepted):
                deflated.generate_deflated_siblings_qwen(engine, req)
            site.assert_called_once_with(None, default_stem_tokens=32, num_layers=1, req_hook_override=None)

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
                rel = leaf.relative_to(SCRIPTS)
                with self.subTest(leaf=rel):
                    line_count = len(leaf.read_bytes().splitlines())
                    self.assertLessEqual(line_count, 650, _tripwire_msg(str(rel), line_count, 650, 'lines'))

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
            rel_dir = directory.relative_to(SCRIPTS)
            with self.subTest(directory=rel_dir):
                actual = len(list(directory.glob('*.py')))
                self.assertLessEqual(actual, 8, _tripwire_msg(str(rel_dir), actual, 8, '.py files'))

        # Movable visibility tripwires (~15-30% headroom over live counts, including W2-C fisher headroom).
        for package, file_limit in {
            'inkling_worker/batching/step_batcher': 8,
            'inkling_worker/engine': 7,
            'mech_interp/branch_tree_xray': 8,
            'mech_interp/circuit_gpu_fitter/fisher': 8,
            'mech_interp/scopes/latent_scope': 6,
            'mech_interp/scopes/deltanet_state_scope': 5,
            'mech_interp/wire_friction': 10,
            'mech_interp/workbench': 10,
        }.items():
            directory = SCRIPTS / package
            with self.subTest(package=package):
                self.assertTrue((directory / '__init__.py').is_file())
                actual_files = len(list(directory.rglob('*.py')))
                self.assertLessEqual(
                    actual_files, file_limit, _tripwire_msg(package, actual_files, file_limit, '.py files')
                )
            for leaf in directory.rglob('*.py'):
                rel_leaf = leaf.relative_to(SCRIPTS)
                with self.subTest(leaf=rel_leaf):
                    line_count = len(leaf.read_bytes().splitlines())
                    # Bumped 700 -> 730 for adaptive long-context prefill chunking in inkling_worker/engine/decode.py.
                    self.assertLessEqual(
                        line_count, 730, _tripwire_msg(str(rel_leaf), line_count, 730, 'lines')
                    )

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

    def test_fitter_loads_the_rust_request_before_any_tensor_io(self):
        from mech_interp.circuit_gpu_fitter import worker

        path = Path(__file__).resolve()
        with patch.object(worker.FitRequest, 'open', side_effect=Intercepted) as loader:
            with self.assertRaises(Intercepted):
                worker.fit_request(path, path.parent / 'response.json')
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

        argv = ['wb', 'xray', '--captures', 'input', '--baseline-cartridge', 'baseline',
                '--cartridge', 'candidate', '--out-dir', 'plots']
        for name, caller in [('portia_mech_interp_workbench', workbench), ('mech_interp.workbench', entrypoint)]:
            with self.subTest(name=name), patch.object(sys, 'argv', argv), patch(name + '.cmd_xray') as cmd:
                caller.main()
                cmd.assert_called_once()
                self.assertEqual(cmd.call_args.args[0].captures, 'input')

    def test_attribution_requires_the_loaded_checkpoint_mode_piece(self):
        import torch
        import portia_mech_interp_workbench as wb

        tokenizer = object()
        with (patch.object(wb, '_get_layers', return_value=[]),
              patch.object(wb, '_get_unembedding_and_final_norm', return_value=(torch.zeros(8, 1), None)),
              patch.object(wb, 'require_mode_token_id', side_effect=ValueError('missing piece')) as resolve):
            with self.assertRaisesRegex(ValueError, 'missing piece'):
                wb.run_atp_and_deltanet_xray(torch.nn.Linear(1, 1), tokenizer, '', '', Path('.'))
            resolve.assert_called_once_with(tokenizer, 'Write', 8)
