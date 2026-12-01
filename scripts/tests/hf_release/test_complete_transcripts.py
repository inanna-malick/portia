"""Exercise release policy through the dataset export CLI."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from scripts.hf_release import export_hf_eval_dataset as exporter


class CompleteTranscriptTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / 'dataset'
        self.ledger = self.root / 'ledger.json'

    def prepare_split(self, run, *, missing_jsonl=None, absent_sham=False):
        suite = exporter.RAW_SUITE.get(run.suite, run.suite)
        receipt = dict(run_id=run.run_id, eval_grade='sealed_official', superseded_by=None,
                       tier='static', metric_name='accuracy', higher_is_better=True,
                       timestamp_utc='2026-11-28', suite=run.suite, model=run.model, n_items=1)
        for arm, slug in [('stock', 'stock'), ('sham', 'sham_c1'), ('portia', 'portia')]:
            source = run.stock_source_json if arm == 'stock' else f'{run.run_id}/{arm}.json'
            key = 'source_json' if arm == 'portia' else arm + '_source_json'
            if arm == 'sham' and absent_sham:
                receipt.update(sham_source_json=None, sham_pct=None)
                continue
            receipt.update({key: source, arm + '_pct': 100})
            path = self.root / source
            path.parent.mkdir(parents=True, exist_ok=True)
            report = dict(arm_slug=slug, suite=suite, observed_item_count=1, expected_item_count=1,
                          primary_score_pct=100)
            path.write_text(json.dumps(report))
            if arm != missing_jsonl:
                row = dict(item_id='1', arm_slug=slug, suite=suite, prompt='question',
                           passed=True, response_text=arm)
                path.with_suffix('.jsonl').write_text(json.dumps(row) + '\n')
        self.ledger.write_text(json.dumps([receipt]))
        return receipt

    def run_cli(self, *flags):
        return subprocess.run(
            [sys.executable, exporter.__file__, '--reports-dir', str(self.root),
             '--manifest-json', str(self.ledger), '--out-dir', str(self.out), *flags],
            capture_output=True, text=True,
        )

    def test_each_pinned_aggregate_stock_requires_a_transcript_for_sealing(self):
        runs = [run for run in exporter.pinned_runs() if run.split in exporter.AGGREGATE_ONLY]
        self.assertEqual(len(runs), 3)
        for run in runs:
            with self.subTest(split=run.split):
                self.prepare_split(run, missing_jsonl='stock')
                strict = self.run_cli('--require-complete-transcripts')
                self.assertNotEqual(strict.returncode, 0)
                self.assertIn(f'{run.split}: stock', strict.stderr)
                self.assertIn('only an aggregate score', strict.stderr)
                self.assertFalse(self.out.exists())
        legacy = self.run_cli()
        self.assertEqual(legacy.returncode, 0, legacy.stderr)
        row = json.loads((self.out / 'data' / f'{runs[-1].split}.jsonl').read_text())
        self.assertIsNone(row['stock_passed'])
        self.assertIn('published aggregate only', (self.out / 'README.md').read_text())

    def test_strict_requires_every_arm_and_backfilled_legacy_stock_is_accepted(self):
        run = next(run for run in exporter.pinned_runs() if run.split in exporter.AGGREGATE_ONLY)
        self.prepare_split(run, absent_sham=True)
        strict = self.run_cli('--require-complete-transcripts')
        self.assertNotEqual(strict.returncode, 0)
        self.assertIn('missing sham source', strict.stderr)
        self.assertFalse(self.out.exists())
        for arm in ['sham', 'portia']:
            with self.subTest(arm=arm):
                self.prepare_split(run)
                (self.root / run.run_id / f'{arm}.jsonl').unlink()
                strict = self.run_cli('--require-complete-transcripts')
                self.assertNotEqual(strict.returncode, 0)
                self.assertIn(f'{arm}.json: expected exactly one transcript', strict.stderr)
                self.assertFalse(self.out.exists())
        self.prepare_split(run)
        strict = self.run_cli('--require-complete-transcripts')
        self.assertEqual(strict.returncode, 0, strict.stderr)
        row = json.loads((self.out / 'data' / f'{run.split}.jsonl').read_text())
        for arm in exporter.ARMS:
            self.assertEqual(row[f'{arm}_response'], arm)
            self.assertIs(row[f'{arm}_passed'], True)

    def test_earlier_missing_sham_does_not_hide_three_later_stock_gaps(self):
        runs = exporter.pinned_runs()
        first = next(run for run in runs if run.split == 'f3_base_gsm8k_test')
        receipts = [self.prepare_split(first, absent_sham=True)]
        for run in runs:
            if run.split in exporter.AGGREGATE_ONLY:
                receipts.append(self.prepare_split(run, missing_jsonl='stock', absent_sham=True))
        self.ledger.write_text(json.dumps(receipts))
        strict = self.run_cli('--require-complete-transcripts')
        self.assertNotEqual(strict.returncode, 0)
        self.assertIn(f'{first.split}: missing sham source', strict.stderr)
        for split in exporter.AGGREGATE_ONLY:
            self.assertIn(f'{split}: stock report', strict.stderr)
            self.assertIn(f'{split}: missing sham source', strict.stderr)
        self.assertFalse(self.out.exists())
