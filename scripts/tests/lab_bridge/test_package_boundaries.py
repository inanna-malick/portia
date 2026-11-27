"""Structural budgets and single-owner state for the worker and lab packages."""
from pathlib import Path
import unittest


SCRIPTS = Path(__file__).resolve().parents[2]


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
