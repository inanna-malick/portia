"""Test the public dataset format and its notebook without a GPU or a Hub account."""

import ast
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import yaml

from scripts.hf_release import export_hf_eval_dataset as exporter


ROOT = Path(__file__).resolve().parents[3]
ARMS = ('stock', 'sham', 'portia')
FIELDS = {'item_id', 'suite', 'model', 'prompt'} | {
    f'{arm}_{field}' for arm in ARMS for field in ('response', 'passed')}

# Counts are independent of the exporter's table: N, Stock, Sham, Portia.
EXPECTED = {
    'f3_base_gsm8k_test': (1319, 906, None, 900),
    'q17b_base_gsm8k_test': (1319, None, None, 967),
    'f3_base_gsm_hard': (1319, 553, None, 666),
    'q17b_base_gsm_hard': (1319, None, None, 737),
    'q17b_chat_ifeval_all541': (541, None, None, 476),
    'phi4_mini_topic_fence_math': (1904, 1310, 1313, 1635),
    'q17b_chat_topic_fence_math': (1904, 1248, 1248, 1570),
    'phi4_mini_topic_fence_ml': (1879, 1563, 1560, 1651),
    'q17b_chat_topic_fence_ml': (1879, 1464, 1484, 1507),
}


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_lines(path, rows):
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))


class FixtureTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root/'exported'
        self.run = exporter.Run('bench', 'topic_fence_math', 'Qwen3-1.7B', 'portia.json', 'stock.json', 'sham.json')
        self.receipt = dict(run_id='bench', eval_grade='sealed_official', superseded_by=None, supersedes=[],
                            tier='static', portia_pct=50., stock_pct=50., sham_pct=50., n_items=2,
                            metric_name='accuracy', higher_is_better=True, timestamp_utc='2026-11-28',
                            suite='wsm:topic_fence_math', model=self.run.model, source_json='portia.json',
                            stock_source_json='stock.json', sham_source_json='sham.json')
        for arm in ARMS:
            report = dict(suite=self.run.suite, arm_slug=arm, expected_item_count=2,
                          observed_item_count=2, primary_score_pct=50.)
            (self.root/f'{arm}.json').write_text(json.dumps(report))
            rows = [dict(item_id=item, prompt='β\n'+item, response_text=f'{arm}:{item}',
                         passed=(item == ('a' if arm == 'stock' else 'b')), arm_slug=arm, suite=self.run.suite)
                    for item in ('a', 'b')]
            write_lines(self.root/f'{arm}.jsonl', rows if arm == 'portia' else rows[::-1])

    def export(self):
        exporter.export(self.root, self.out, [self.run])

    def test_manifest_cli_join_and_viewer_schema(self):
        manifest = self.root/'manifest.json'
        manifest.write_text(json.dumps([self.receipt]))
        exporter.main(['--manifest-json', str(manifest), '--reports-dir', str(self.root), '--out-dir', str(self.out)])
        card = (self.out/'README.md').read_text()
        config = yaml.safe_load(card.split('---')[1])
        files = config['configs'][0]['data_files']
        self.assertEqual(files, [{'split': self.run.split, 'path': f'data/{self.run.split}.jsonl'}])
        features = {field['name']: field['dtype'] for field in config['dataset_info']['features']}
        self.assertEqual(features, {key: 'bool' if key.endswith('_passed') else 'string' for key in FIELDS})
        rows = lines(self.out/files[0]['path'])
        self.assertEqual([row['item_id'] for row in rows], ['a', 'b'])
        for row in rows:
            item = row['item_id']
            self.assertEqual(set(row), FIELDS)
            self.assertEqual(row['prompt'], 'β\n'+item)
            for arm in ARMS:
                self.assertEqual(row[f'{arm}_response'], f'{arm}:{item}')
                self.assertIs(row[f'{arm}_passed'], item == ('a' if arm == 'stock' else 'b'))

    def test_winner_selection_obeys_both_supersession_directions(self):
        other = lambda name, **kwargs: {**self.receipt, 'run_id': name, **kwargs}
        rows = [other('retired', portia_pct=95), other('legacy', portia_pct=96, superseded_by='bench'),
                other('less', portia_pct=49), other('old_tie', timestamp_utc='2026-11-27'),
                other('stock_only', tier='stock_baseline_only'), other('dev', eval_grade='internal_dev_or_leaky'),
                other('bench', supersedes=['retired'])]
        self.assertEqual([row['run_id'] for row in exporter.select_receipts(rows)], ['bench'])

    def test_bad_transcript_leaves_no_partial_export(self):
        path = self.root/'sham.jsonl'
        original = lines(path)
        for change in ({'item_id': 'a'}, {'item_id': 'unknown'}, {'prompt': 'different'},
                       {'passed': False}, {'passed': 1}, {'arm_slug': 'stock'}):
            with self.subTest(change=change):
                write_lines(path, [{**original[0], **change}, original[1]])
                with self.assertRaises(ValueError):
                    self.export()
                self.assertFalse(self.out.exists())
        path.unlink()
        with self.assertRaisesRegex(ValueError, 'transcript'):
            self.export()

    def test_legacy_aggregate_exception_is_narrow(self):
        stock = 'stock_batch1/q17b_base_gsm_hard_stock.json'
        legacy = exporter.Run('legacy', 'gsm_hard', 'Qwen3-1.7B-Base', 'portia.json', stock, None)
        (self.root/'stock_batch1').mkdir()
        report = dict(suite='gsm_hard', arm_slug='stock', observed_item_count=2, expected_item_count=2, primary_score_pct=50.)
        (self.root/stock).write_text(json.dumps(report))
        self.assertEqual(exporter.read_arm(self.root, legacy, 'stock', stock), (None, 2, 50.))
        for arm in ('portia', 'sham'):
            with self.assertRaisesRegex(ValueError, 'transcript'):
                exporter.read_arm(self.root, legacy, arm, stock)

    def test_changed_text_invalidates_published_hash_even_at_same_score(self):
        transcript = self.root/'stock.jsonl'
        summary = self.root/'stock.json'
        report = json.loads(summary.read_text())
        report['transcript_sha256'] = hashlib.sha256(transcript.read_bytes()).hexdigest()
        summary.write_text(json.dumps(report))
        rows = lines(transcript)
        rows[0]['response_text'] += '!'
        write_lines(transcript, rows)
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            self.export()


class ReleaseTests(unittest.TestCase):
    @unittest.skipUnless(exporter.REPORTS.is_dir(), 'official report archive unavailable')
    def test_export_all_official_rows_and_scores(self):
        with TemporaryDirectory() as temp:
            out = Path(temp)/'dataset'
            exporter.main(['--out-dir', str(out)])
            card = (out/'README.md').read_text()
            self.assertEqual({path.stem for path in (out/'data').glob('*.jsonl')}, set(EXPECTED))
            for run in exporter.pinned_runs():
                with self.subTest(split=run.split):
                    count, *passed = EXPECTED[run.split]
                    rows = lines(out/'data'/f'{run.split}.jsonl')
                    self.assertEqual(count, len({row['item_id'] for row in rows}))
                    self.assertEqual(count, len(rows))
                    for arm, expected, source in zip(ARMS, passed, (run.stock_source_json, run.sham_source_json, run.source_json)):
                        verdict, response = f'{arm}_passed', f'{arm}_response'
                        if expected is None:
                            self.assertTrue(all(row[verdict] is None and row[response] is None for row in rows))
                            if arm == 'stock':
                                pct = json.loads((exporter.REPORTS/source).read_text())['primary_score_pct']
                                self.assertIn(f'{pct}% (published aggregate only; N={count})', card)
                            continue
                        self.assertEqual(sum(row[verdict] for row in rows), expected)
                        report = exporter.REPORTS/source
                        transcript = report.with_suffix('.jsonl')
                        if not transcript.is_file():
                            transcript = report.with_name(report.stem+'_transcript.jsonl')
                        self.assertEqual({row['item_id']: (row['prompt'], row[response], row[verdict]) for row in rows},
                                         {row['item_id']: (row['prompt'], row['response_text'], row['passed']) for row in lines(transcript)})

    @unittest.skipUnless((exporter.REPORTS.parent/'lab_vault/runs').is_dir(), 'release ledger unavailable')
    def test_pinned_sources_match_live_scoreboard(self):
        inputs = [json.loads(path.read_text()) for path in (exporter.REPORTS.parent/'lab_vault/runs').glob('*.json')]
        self.assertEqual(set(exporter.pinned_runs()),
                         {exporter.receipt_run(row, exporter.REPORTS) for row in exporter.select_receipts(inputs)})


class NotebookTests(unittest.TestCase):
    def test_clean_nbformat_and_python(self):
        raw = (ROOT/'notebooks/reproduce_evals.ipynb').read_text()
        self.assertNotIn('/home/', raw)
        self.assertNotIn('wsm_notebooks', raw)
        book = json.loads(raw)
        self.assertEqual((book['nbformat'], book['nbformat_minor']), (4, 5))
        self.assertEqual(book['metadata']['kernelspec']['language'], 'python')
        ids = set()
        for cell in book['cells']:
            self.assertRegex(cell['id'], r'^[A-Za-z0-9_-]{1,64}$')
            self.assertNotIn(cell['id'], ids)
            ids.add(cell['id'])
            self.assertIsInstance(cell['metadata'], dict)
            self.assertIn(cell['cell_type'], ('markdown', 'code'))
            self.assertTrue(all(isinstance(line, str) for line in cell['source']))
            if cell['cell_type'] == 'code':
                self.assertEqual(cell['outputs'], [])
                self.assertIsNone(cell['execution_count'])
                ast.parse(''.join(cell['source']), filename=cell['id'])
        self.assertTrue({'bay-one', 'bay-two', 'bay-three'}.issubset(ids))
        try:
            import nbformat
        except ImportError:
            return  # The base worker environment doesn't depend on Jupyter.
        nbformat.validate(nbformat.reads(raw, as_version=4))
