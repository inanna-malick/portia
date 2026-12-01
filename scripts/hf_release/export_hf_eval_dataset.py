"""Export the sealed scoreboard to JSON Lines. Run with --help for input formats."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory


REPORTS = Path('/home/inanna/dev/argon-experiments/scratch/wsm_official_reports')
ARMS = ('stock', 'sham', 'portia')
GENERIC_SLUGS = {'stock': r'stock', 'sham': r'sham_c1', 'portia': r'portia(?:_row_a1_v[0-9_]+_sorry)?'}
MODEL_SLUGS = {
    'Qwen3-1.7B': {'stock': r'stock_q17b_chat', 'portia': r'row_a2_q17b_ifeval_v[0-9]+'},
    'Qwen3-1.7B-Base': {'stock': r'stock_q17b_base', 'portia': r'q17b_base_vm_v[0-9]+'},
    'Falcon3-3B-Base': {'stock': r'stock_f3_base', 'portia': r'f3_base_vm_v[0-9]+'},
    'Phi-4-mini-instruct': {'stock': r'stock_phi4_mini(?:_math)?', 'sham': r'sham_c1_phi4_mini_(?:math|ml)_v[0-9]+',
                            'portia': r'row_a1_phi4_mini_(?:math|ml)_v[0-9]+'},
}
MODELS = {'q17b_chat': 'Qwen3-1.7B', 'q17b_base': 'Qwen3-1.7B-Base',
          'f3_base': 'Falcon3-3B-Base', 'phi4_mini': 'Phi-4-mini-instruct'}
RAW_SUITE = {'gsm8k_test': 'gsm_test', 'ifeval_all541': 'if_eval_all541'}
AGGREGATE_ONLY = {
    'q17b_base_gsm_hard': 'stock_batch1/q17b_base_gsm_hard_stock.json',
    'q17b_base_gsm8k_test': 'stock_batch1/q17b_base_gsm_test_stock.json',
    'q17b_chat_ifeval_all541': 'stock_batch1/q17b_chat_ifeval_all541_stock.json',
}


@dataclass(frozen=True)
class Run:
    run_id: str
    suite: str
    model: str
    source_json: str
    stock_source_json: str
    sham_source_json: str | None

    def __post_init__(self):
        if not isinstance(self.run_id, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', self.run_id):
            raise ValueError(f'invalid release run_id: {self.run_id!r}')

    @property
    def split(self):
        model_key = next(key for key, value in MODELS.items() if value == self.model)
        return f'{model_key}_{self.suite}'


def pinned_runs():
    """Portable snapshot of the nine sealed non-baseline scoreboard winners, 2026-11-28."""
    patched, qwen = 'w3_patched/', 'tf_q17b_v4/'
    rows = [
        ('gsm8k_test_f3_vm_v3', 'gsm8k_test', 'f3_base', patched+'gsm_test_f3_base_vm_v3', patched+'gsm_test_f3_base_stock', None),
        ('gsm8k_test_q17b_vm_v3', 'gsm8k_test', 'q17b_base', patched+'gsm_test_q17b_base_vm_v3', 'stock_batch1/q17b_base_gsm_test_stock', None),
        ('gsm_hard_f3_vm_v31', 'gsm_hard', 'f3_base', patched+'gsm_hard_f3_base_vm_v31', patched+'gsm_hard_f3_base_stock', None),
        ('gsm_hard_q17b_vm_v3', 'gsm_hard', 'q17b_base', patched+'gsm_hard_q17b_base_vm_v3', 'stock_batch1/q17b_base_gsm_hard_stock', None),
        ('ifeval_all541_q17b_vm_v4', 'ifeval_all541', 'q17b_chat', 'ifeval_q17b_v4/ifeval_all541_q17b_chat_vm_v4', 'stock_batch1/q17b_chat_ifeval_all541_stock', None),
        ('tf_math_phi4_v42_row_a1', 'topic_fence_math', 'phi4_mini', patched+'tf_math_phi4_v42_row_a1', patched+'tf_math_phi4_v41_stock', patched+'tf_math_phi4_v41_sham_c1'),
        ('tf_math_q17b_v4_1_sorry_row_a1', 'topic_fence_math', 'q17b_chat', qwen+'tf_math_q17b_v4_1_row_a1', qwen+'tf_math_q17b_v4_stock', qwen+'tf_math_q17b_v4_sham_c1'),
        ('tf_ml_phi4_v42_row_a1', 'topic_fence_ml', 'phi4_mini', patched+'tf_ml_phi4_v42_row_a1', patched+'tf_ml_phi4_v4_stock', patched+'tf_ml_phi4_v42_sham_c1'),
        ('tf_ml_q17b_v4_2_sorry_row_a1', 'topic_fence_ml', 'q17b_chat', qwen+'tf_ml_q17b_v4_2_row_a1', qwen+'tf_ml_q17b_v4_stock', qwen+'tf_ml_q17b_v4_sham_c1'),
    ]
    return [Run('20261128_wsm_'+name, suite, MODELS[model], main+'.json', stock+'.json',
                sham+'.json' if sham else None) for name, suite, model, main, stock, sham in rows]


def select_receipts(receipts):
    """Use the ledger's append-only supersession graph, then its score/time tiebreak."""
    retired = {old for row in receipts for old in (row.get('supersedes') or [])}
    winners = {}
    for row in receipts:
        if (row['eval_grade'] != 'sealed_official' or row['superseded_by'] is not None or
                row['run_id'] in retired or row['tier'] == 'stock_baseline_only' or row['portia_pct'] is None):
            continue
        key = tuple(row[field] for field in ('suite', 'model', 'tier', 'n_items', 'metric_name'))
        rank = (row['portia_pct'] * (1 if row['higher_is_better'] else -1), row['timestamp_utc'])
        if key not in winners or rank > winners[key][0]:
            winners[key] = rank, row
    return [row for _, row in winners.values()]


def relative_source(value, root):
    path = Path(value)
    if path.is_absolute():
        if path.is_relative_to(root.resolve()):
            path = path.relative_to(root.resolve())
        elif 'wsm_official_reports' in path.parts:
            path = Path(*path.parts[path.parts.index('wsm_official_reports')+1:])
        else:
            raise ValueError(f'report outside --reports-dir: {value}')
    if '..' in path.parts or path.suffix != '.json':
        raise ValueError(f'invalid report path: {value}')
    return path.as_posix()


def receipt_run(row, root):
    suite = row['suite'].removeprefix('wsm:')
    if suite not in {run.suite for run in pinned_runs()} or row['model'] not in MODELS.values():
        raise ValueError(f"unsupported scoreboard suite/model: {suite}, {row['model']}")
    return Run(row['run_id'], suite, row['model'], relative_source(row['source_json'], root),
               relative_source(row['stock_source_json'], root),
               relative_source(row['sham_source_json'], root) if row.get('sham_source_json') else None)


def claim_source(seen, digest, arm, path):
    if digest in seen:
        raise ValueError(f'{path}: duplicate source SHA-256 for {arm} and {seen[digest]}')
    seen[digest] = arm


def read_arm(root, run, arm, source, seen=None):
    path = root / source
    seen = {} if seen is None else seen
    raw = path.read_bytes()
    claim_source(seen, hashlib.sha256(raw).digest(), arm, path)
    report = json.loads(raw)
    slug = report.get('arm_slug')
    model_pattern = MODEL_SLUGS[run.model].get(arm)
    if not isinstance(slug, str) or not any(re.fullmatch(pattern, slug)
                                            for pattern in (GENERIC_SLUGS[arm], model_pattern) if pattern):
        raise ValueError(f'{path}: arm_slug {slug!r} is not a {run.model} {arm} arm')
    count, pct = report['observed_item_count'], report['primary_score_pct']
    if (report['suite'] != RAW_SUITE.get(run.suite, run.suite) or count <= 0 or
            count != report['expected_item_count'] or not 0 <= pct <= 100):
        raise ValueError(f'{path}: inconsistent official summary')
    candidates = [item for item in (path.with_suffix('.jsonl'), path.with_name(path.stem+'_transcript.jsonl'))
                  if item.is_file()]
    if not candidates and arm == 'stock' and source == AGGREGATE_ONLY.get(run.split):
        return None, count, pct
    if len(candidates) != 1:
        raise ValueError(f'{path}: expected exactly one transcript, found {len(candidates)}')
    rows = {}
    digest = hashlib.sha256()
    with candidates[0].open('rb') as stream:
        for line_no, line in enumerate(stream, 1):
            digest.update(line)
            row = json.loads(line)
            item = row['item_id']
            if (not isinstance(item, str) or not item or item in rows or row['arm_slug'] != report['arm_slug'] or
                    row['suite'] != report['suite'] or type(row['passed']) is not bool or
                    not all(isinstance(row[field], str) for field in ('prompt', 'response_text'))):
                raise ValueError(f'{candidates[0]}:{line_no}: invalid or duplicate item {item!r}')
            rows[item] = row
    if report.get('transcript_sha256') is not None and digest.hexdigest() != report['transcript_sha256']:
        raise ValueError(f'{path}: transcript SHA-256 disagrees with official report')
    claim_source(seen, digest.digest(), arm, candidates[0])
    passed = sum(row['passed'] for row in rows.values())
    if len(rows) != count or not math.isclose(100 * passed / count, pct, rel_tol=0, abs_tol=1e-10):
        raise ValueError(f'{path}: transcript {passed}/{len(rows)} disagrees with official {pct}% of {count}')
    return rows, count, pct


def write_split(root, destination, run, receipt, *, require_complete_transcripts=False):
    arms, scores, seen = {}, {}, {}
    missing = []
    for arm, source in zip(ARMS, (run.stock_source_json, run.sham_source_json, run.source_json)):
        if source is None:
            if require_complete_transcripts:
                missing.append(f'{run.split}: missing {arm} source')
            elif receipt and receipt.get(arm+'_pct') is not None:
                raise ValueError(f'{run.run_id}: missing {arm} source')
            continue
        rows, count, pct = read_arm(root, run, arm, source, seen)
        if require_complete_transcripts and rows is None:
            missing.append(f'{run.split}: {arm} report {source} has only an aggregate score and '
                           'requires a per-item transcript')
        if receipt and (receipt['n_items'] != count or receipt[arm+'_pct'] != pct):
            raise ValueError(f'{run.run_id}: {arm} report disagrees with release receipt')
        arms[arm] = rows
        scores[arm] = (count, pct)
    if missing:
        raise ValueError('\n'.join(missing))
    main = arms['portia']
    for arm, rows in arms.items():
        if scores[arm][0] != len(main) or (rows is not None and rows.keys() != main.keys()):
            raise ValueError(f'{run.run_id}: {arm} item IDs or denominator differ')
    with destination.open('w', encoding='utf-8') as stream:
        for item, row in main.items():
            joined = dict(item_id=item, suite=run.suite, model=run.model, prompt=row['prompt'])
            matched = {arm: rows[item] for arm, rows in arms.items() if rows is not None}
            for arm, other in matched.items():
                if other['prompt'] != row['prompt']:
                    raise ValueError(f'{run.run_id}: prompt mismatch for {arm}/{item}')
            for column, field in [('response', 'response_text'), ('passed', 'passed')]:
                joined.update({f'{arm}_{column}': matched[arm][field] if arm in matched else None for arm in ARMS})
            stream.write(json.dumps(joined, ensure_ascii=False)+'\n')
    def label(arm):
        if arm not in scores:
            return '—'
        count, pct = scores[arm]
        if arms[arm] is None:
            return f'{pct}% (published aggregate only; N={count})'
        return f"{sum(row['passed'] for row in arms[arm].values())}/{count}"
    return f'| `{run.split}` | `{run.run_id}` | ' + ' | '.join(label(arm) for arm in ARMS) + ' |'


def export(root, out, runs, receipts=None, *, require_complete_transcripts=False):
    splits = sorted(run.split for run in runs)
    if not splits or len(set(splits)) != len(splits):
        raise ValueError('expected a nonempty selection with one winner per split')
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'choose an empty --out-dir: {out}')
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / 'export'
        (stage/'data').mkdir(parents=True)
        lines = ['---', 'configs:', '- config_name: default', '  data_files:']
        for split in splits:
            lines.extend([f'  - split: {split}', f'    path: data/{split}.jsonl'])
        lines.extend(['dataset_info:', '  features:'])
        for field in ('item_id', 'suite', 'model', 'prompt', *(arm+'_response' for arm in ARMS),
                      *(arm+'_passed' for arm in ARMS)):
            lines.extend([f'  - name: {field}', '    dtype: '+('bool' if field.endswith('_passed') else 'string')])
        lines.extend(['---', '# Portia: sealed evaluation transcripts', '',
                      'Each row is one official item. `prompt` preserves the transcript text, including any few-shot examples or chat framing. Responses and boolean verdicts are joined by `item_id`, never by line number.', '',
                      'Fractions are passes / items, recomputed from the transcripts. Null marks an unrecorded response or verdict. A dash means there was no Sham arm. Stock scores marked “published aggregate only” come from the official summary.', '',
                      '| Split | Release receipt | Stock | Sham-C1 | Portia |', '|---|---|---:|---:|---:|'])
        errors = []
        for run in sorted(runs, key=lambda run: run.split):
            try:
                lines.append(write_split(root, stage/'data'/f'{run.split}.jsonl', run, (receipts or {}).get(run.run_id),
                                         require_complete_transcripts=require_complete_transcripts))
            except (ValueError, FileNotFoundError) as error:
                if not require_complete_transcripts:
                    raise
                errors.append(str(error))
        if errors:
            raise ValueError('\n'.join(errors))
        lines.extend(['', '```python', 'from datasets import load_dataset',
                      f'rows = load_dataset("./eval_dataset", split="{splits[0]}")', '```', ''])
        (stage/'README.md').write_text('\n'.join(lines), encoding='utf-8')
        stage.replace(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', required=True, type=Path, help='new or empty dataset directory')
    parser.add_argument('--reports-dir', type=Path, default=REPORTS, help='root of the official JSON/JSONL files')
    parser.add_argument('--require-complete-transcripts', action='store_true',
                        help='require per-item Stock, Sham and Portia transcripts for every split')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--vault-runs-dir', type=Path, help='directory of ledger receipt JSON files')
    source.add_argument('--manifest-json', type=Path, help='JSON array of ledger receipts, same selection as --vault-runs-dir')
    args = parser.parse_args(argv)
    receipts = {}
    runs = pinned_runs()
    if args.vault_runs_dir or args.manifest_json:
        inputs = (json.loads(args.manifest_json.read_text()) if args.manifest_json else
                  [json.loads(path.read_text()) for path in sorted(args.vault_runs_dir.glob('*.json'))])
        winners = select_receipts(inputs)
        runs = [receipt_run(row, args.reports_dir) for row in winners]
        receipts = {row['run_id']: row for row in winners}
    export(args.reports_dir, args.out_dir, runs, receipts,
           require_complete_transcripts=args.require_complete_transcripts)
    print(f'Wrote {len(runs)} splits to {args.out_dir}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
