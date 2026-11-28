"""Test the public dataset format and its notebook without a GPU or a Hub account."""

import ast
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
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
    with path.open(encoding='utf-8', newline='\n') as stream:
        return [json.loads(line) for line in stream]


def write_lines(path, rows):
    path.write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in rows), encoding='utf-8')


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
            slug = 'sham_c1' if arm == 'sham' else arm
            report = dict(suite=self.run.suite, arm_slug=slug, expected_item_count=2,
                          observed_item_count=2, primary_score_pct=50.)
            (self.root/f'{arm}.json').write_text(json.dumps(report))
            rows = [dict(item_id=item, prompt='β\n\u2028\u0085'+item, response_text=f'{arm}:{item}',
                         passed=(item == ('a' if arm == 'stock' else 'b')), arm_slug=slug, suite=self.run.suite)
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
            self.assertEqual(row['prompt'], 'β\n\u2028\u0085'+item)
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

    def test_equal_scoring_arms_cannot_be_swapped(self):
        for left, right in [('stock_source_json', 'sham_source_json'), ('source_json', 'stock_source_json'),
                            ('sham_source_json', 'source_json')]:
            swapped = replace(self.run, **{left: getattr(self.run, right), right: getattr(self.run, left)})
            with self.subTest(left=left, right=right), self.assertRaisesRegex(ValueError, 'arm_slug'):
                exporter.export(self.root, self.out, [swapped])
            self.assertFalse(self.out.exists())

    def test_only_null_superseded_by_is_active(self):
        for status in ('', False, 0, 'replacement'):
            with self.subTest(status=status):
                self.assertEqual(exporter.select_receipts([{**self.receipt, 'superseded_by': status}]), [])
        self.assertEqual(exporter.select_receipts([self.receipt]), [self.receipt])

    def test_reject_same_role_from_another_model_even_at_the_same_score(self):
        for arm, slug in [('stock', 'stock_f3_base'), ('stock', 'stock_q17b_base'),
                          ('portia', 'f3_base_vm_v3'), ('sham', 'sham_c1_phi4_mini_math_v41')]:
            path = self.root/f'{arm}.json'
            path.write_text(json.dumps({**json.loads(path.read_bytes()), 'arm_slug': slug}))
            transcript = path.with_suffix('.jsonl')
            write_lines(transcript, [{**row, 'arm_slug': slug} for row in lines(transcript)])
            with self.subTest(slug=slug), self.assertRaisesRegex(ValueError, 'Qwen3-1.7B'):
                exporter.read_arm(self.root, self.run, arm, path.name)

    def test_reject_renamed_duplicate_report(self):
        (self.root/'sham.json').write_bytes((self.root/'stock.json').read_bytes())
        with self.assertRaisesRegex(ValueError, 'duplicate source SHA-256'):
            self.export()

    def test_unrecognized_portia_slug_and_markdown_run_id(self):
        path = self.root/'portia.json'
        report = json.loads(path.read_bytes())
        path.write_text(json.dumps({**report, 'arm_slug': 'unidentified'}))
        with self.assertRaisesRegex(ValueError, 'arm_slug'):
            self.export()
        for run_id in ('bad|column', 'bad`code', 'row\n| forged', '<tag>'):
            with self.subTest(run_id=run_id), self.assertRaisesRegex(ValueError, 'run_id'):
                exporter.receipt_run({**self.receipt, 'run_id': run_id}, self.root)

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
            with self.assertRaisesRegex(ValueError, 'arm_slug'):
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
    @classmethod
    def setUpClass(cls):
        book = json.loads((ROOT/'notebooks/reproduce_evals.ipynb').read_bytes())
        cls.cells = {cell['id']: ''.join(cell['source']) for cell in book['cells']}

    def test_gsm_grades_generated_text_like_the_sealed_scorer(self):
        scope = {'is_gsm': True}
        exec(self.cells['scoring'], scope)
        for answer, gold, passed in [
            ('#### .5', .5, True), ('#### -.5', -.5, True), ('##### 42', 42, False),
            ('#### no #### ４２', 42, True), ('####### 42', 42, False), ('######## 42', 42, True),
            ('<|endoftext|><think>#### 0\n\n</think> #### -1,234.٥', -1234.5, True),
            ('#### 42e+2 then #### 42', 42, False), ('#### 42.0', 'work #### 1 #### 4.2e1', True),
            ('#### 0 then #### 42', 42, False), ('work\n\n#### 42', 42, False),
            ('#### 1.0000009', 1, True), ('#### 1.0000011', 1, False),
        ]:
            with self.subTest(answer=answer, gold=gold):
                self.assertIs(scope['grade']({'target': gold}, answer), passed)

    def test_match_the_final_public_question_not_a_demonstration(self):
        scope = {}
        exec(self.cells['scoring'], scope)
        match = scope['matches_question']
        gsm = 'Question: Example?\nAnswer: 7\n#### 7\n\nQuestion: Actual?\nAnswer:'
        self.assertTrue(match(gsm, 'Actual?', True))
        self.assertFalse(match(gsm, 'Example?', True))
        self.assertFalse(match(gsm, 'tual?', True))
        chat = '<|im_start|>user\nActual?\nLine 2.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        self.assertTrue(match(chat, 'Actual?\nLine 2.', False))
        self.assertFalse(match(chat, 'Actual?', False))
        self.assertFalse(match(chat.rstrip(), 'Actual?\nLine 2.', False))

    def test_only_chat_adds_the_next_turn_opener_to_model_eos(self):
        scope = {'LogitsProcessor': object, 'torch': SimpleNamespace(inference_mode=lambda: lambda fn: fn)}
        exec(self.cells['processor'], scope)
        tokenizer = SimpleNamespace(eos_token_id=11, get_vocab=lambda: {'<|endoftext|>': 10, '<|im_end|>': 11,
                                                                        '<|im_start|>': 12})
        for config_eos, extra in [(None, []), (20, [20]), ([10, 20], [20])]:
            for chat in (True, False):
                config = SimpleNamespace(eos_token_id=config_eos)
                self.assertEqual(scope['qwen_stop_ids'](tokenizer, config, chat), [10, 11]+([12] if chat else [])+extra)

    def test_ifeval_resets_both_random_sources_for_every_grade(self):
        detector = SimpleNamespace(seed=None)
        observed = []

        def strict(sample, answers):
            observed.append((random.random(), detector.seed))
            return SimpleNamespace(follow_all_instructions=True)

        scope = dict(is_gsm=False, DetectorFactory=detector, InputExample=lambda *args: SimpleNamespace(prompt=args[2]),
                     test_instruction_following_strict=strict)
        exec(self.cells['scoring'], scope)
        self.addCleanup(random.setstate, random.getstate())
        for external_seed in (0, 13, 42):
            random.seed(external_seed)
            detector.seed = external_seed
            scope['grade']({'key': 1129, 'prompt': 'Fixed prompt', 'instruction_id_list': [], 'kwargs': []}, 'Fixed answer')
        self.assertEqual(observed, [(random.Random(0).random(), 0)] * 3)

    def test_gsm_detokenization_preserves_interior_tokens_for_grading(self):
        import torch
        from unittest.mock import Mock

        pieces = ['prompt', '#### 4', '<|im_start|>', '2', '<|im_end|>', '<|endoftext|>']
        tokenizer = Mock(eos_token_id=5)
        tokenizer.get_vocab.return_value = {piece: index for index, piece in enumerate(pieces)}
        inputs = {'input_ids': torch.tensor([[0]])}
        tokenizer.return_value.to.return_value = type('Inputs', (dict,), inputs)(inputs)
        tokenizer.decode.side_effect = lambda ids, **kwargs: ''.join(pieces[index] for index in ids)
        model = Mock(generation_config=SimpleNamespace(eos_token_id=5))
        scope = dict(is_gsm=True, torch=torch, tok=tokenizer, lm=model, LogitsProcessor=object)
        exec(self.cells['processor'], scope)
        exec(self.cells['scoring'], scope)
        for tail in ([], [4], [5]):
            model.generate.return_value = torch.tensor([[0, 1, 2, 3, *tail]])
            answer = scope['generate']('prompt', enabled=False)
            tokenizer.decode.assert_called_with([1, 2, 3], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            self.assertTrue(scope['grade']({'target': 4}, answer))
            self.assertFalse(scope['grade']({'target': 42}, answer))

    def test_bundle_vocabulary_rejects_wrong_rows_or_token_ids(self):
        import torch

        validate = next(node for node in ast.parse(self.cells['tables']).body
                        if isinstance(node, ast.FunctionDef) and node.name == 'validate_bundle_vocab')
        scope = {}
        exec(compile(ast.Module(body=[validate], type_ignores=[]), 'tables', 'exec'), scope)
        tokenizer = SimpleNamespace(name_or_path='test', get_vocab=lambda: {str(num): num for num in range(10)},
                                    batch_decode=lambda rows, **kwargs: [''.join(map(str, row)) for row in rows])
        def check(width, lexer_rows, digits):
            tables = {'lexer_table': torch.empty(lexer_rows, 1), 'emit_head_nospace': torch.tensor([[1, num] for num in digits])}
            scope['validate_bundle_vocab'](tokenizer, SimpleNamespace(V=width, tbl=tables))
        check(10, 10, range(10))
        for invalid in [(8, 8, range(10)), (10, 9, range(10)), (10, 10, reversed(range(10)))]:
            with self.assertRaisesRegex(ValueError, 'do(es)? not match'):
                check(*invalid)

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
