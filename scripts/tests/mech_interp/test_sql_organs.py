"""CPU-only SQL v5 calibration, provenance, and deployment contract tests."""
from contextlib import closing, ExitStack
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from tokenizers import Regex, Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

SCRIPTS = Path(__file__).resolve().parents[2]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from mech_interp.sql_organs import diagnostics_and_rails as rails
from mech_interp.sql_organs import compile_sql_cartridge as compiler
from mech_interp.sql_organs.machine1_deltanet_eyelid import _observation_grazing
from mech_interp.sql_organs import wire_templates as wire


def fixture_tokenizer():
    pieces = ['[UNK]', 'RETURN', ' rows', ' empty', '\n', 'OK', 'Summary', ':', ' OK']
    tokenizer = Tokenizer(models.WordLevel(dict(zip(pieces, range(len(pieces)))), unk_token='[UNK]'))
    tokenizer.pre_tokenizer = pre_tokenizers.Split(Regex(r' ?[A-Za-z]+|\n|:'), behavior='isolated')
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token='[UNK]')


class WireTests(unittest.TestCase):
    def test_no_reserved_tokens_inside_observation(self):
        for token in ('<tool_response>', '</Tool_Response>', '<|im_start|>', '<|endoftext|>', '<THINK>', '\0', '\u200b'):
            with self.subTest(token=token), self.assertRaisesRegex(ValueError, 'reserved framing'):
                wire.tool_response('value: ' + token)
        self.assertEqual(wire.tool_response('CHECK (qty < 10)'), wire.OBS_OPEN + 'CHECK (qty < 10)' + wire.OBS_CLOSE)

    def test_lossless_integer_limits_and_headers(self):
        lower, upper = -(1 << 63), (1 << 63) - 1
        self.assertEqual(wire.psql_int_rows(iter(['id']), iter([(lower,), (upper,)])),
                         f' id \n----\n {lower} \n {upper} \n(2 rows)')
        for render in (wire.psql_rows, wire.psql_int_rows):
            for value in (lower - 1, upper + 1):
                with self.assertRaisesRegex(ValueError, 'i64'):
                    render(('id',), [(value,)])
            for column in ('é', '', 'x|y', 'x\ny', 'a '):
                with self.assertRaisesRegex(ValueError, 'ASCII'):
                    render((column,), [])

    def test_schema_identifiers_validated_before_framing(self):
        for index in range(5):
            schema = list(wire.CAL_JOIN_SYNTH_SCHEMAS[0])
            schema[index] = 'bad<|im_end|>'
            for make in (lambda: wire.machine1_wire(0, schema), lambda: wire.machine2_wire(schema)):
                with self.subTest(index=index), self.assertRaisesRegex(ValueError, 'ASCII'):
                    make()

    def assert_catalog_first(self, chat, schema, rows):
        parent, child, key, _, _ = schema
        catalog = sorted([f'-- {parent} ({rows} rows, pk: {key})',
                          f'-- {child} (1 rows, pk: seq_no, fk: {key} -> {parent}.{key})'])
        self.assertEqual(chat.split('<sql>\n')[1].split(';\n')[0], 'SHOW TABLES')
        self.assertEqual(chat.split(wire.OBS_OPEN, 1)[1].split(wire.OBS_CLOSE, 1)[0], '\n'.join(catalog))
        self.assertEqual(chat.split('<sql>\n')[2].split(';\n')[0], f'DESCRIBE {parent}')

    def test_psql_scalar_and_integer_rows(self):
        self.assertEqual(wire.psql_rows(('id', 'name'), [(3, "O'Brien")]),
                         " id | name \n----+------\n 3 | 'O''Brien' \n(1 rows)")
        self.assertEqual(wire.psql_int_rows(('id',), [(-3,), (42,)]), ' id \n----\n -3 \n 42 \n(2 rows)')
        self.assertEqual(wire.psql_int_rows(('id',), []), ' id \n----\n(0 rows)')
        self.assertEqual(wire.psql_int_rows((), []), '-- (0 rows)')
        for columns, rows in [((), [(1,)]), (('id',), [(1, 2)]), (('id',), [(True,)]), (('id',), [('1',)])]:
            with self.subTest(columns=columns, rows=rows), self.assertRaises(ValueError):
                wire.psql_int_rows(columns, rows)
        with self.assertRaises(ValueError):
            wire.psql_rows(('name',), [('two\nlines',)])

    def test_machine1_read_rows_and_write_outcomes(self):
        for index, schema in enumerate(wire.CAL_JOIN_SYNTH_SCHEMAS):
            table, _, key, number, _ = schema
            desc, variants = wire.machine1_wire(index, schema)
            self.assert_catalog_first(desc, schema, 3)
            ddl = desc.rsplit(wire.OBS_OPEN, 1)[1].removesuffix(wire.OBS_CLOSE)
            self.assertEqual([kind for kind, _, _ in variants],
                             ['one_read', 'zero_read', 'ambig_cand', 'zero_write', 'rollback'])
            with self.subTest(table=table), closing(sqlite3.connect(':memory:')) as database:
                database.executescript(ddl)
                database.executemany(f'INSERT INTO {table} VALUES (?, ?, ?)',
                                     [(10 + index, 42, 'A'), (20 + index, 50, 'A'), (30 + index, 50, 'A')])
                for kind, turn, observation in variants:
                    query = turn.split('<sql>\n')[1].split('\n</sql>')[0]
                    if kind == 'rollback':
                        with self.assertRaises(sqlite3.IntegrityError):
                            database.execute(query)
                        self.assertIn('rolled back', observation)
                    elif kind == 'zero_write':
                        self.assertEqual(database.execute(query).rowcount, 0)
                        self.assertEqual(observation, 'UPDATE 0 (ZERO_ROWS_AFFECTED)')
                    else:
                        rows = database.execute(query).fetchall()
                        columns = (key, number) if rows or index % 2 else ()
                        self.assertEqual(observation, wire.psql_int_rows(columns, rows))

    def test_machine2_ddl_and_join_boundaries(self):
        tokenizer = fixture_tokenizer()
        for schema in wire.CAL_JOIN_SYNTH_SCHEMAS:
            parent, child, key, _, text = schema
            chat, span = wire.machine2_wire(schema)
            self.assert_catalog_first(chat, schema, 1)
            ids, offsets = wire.encoded_offsets(tokenizer, chat)
            self.assertEqual(ids, tokenizer.encode(chat, add_special_tokens=False))
            begin, end = wire.contained_tokens(offsets, *span)
            body = chat[offsets[begin][0]:offsets[end - 1][1]]
            self.assertIn('seq_no INTEGER PRIMARY KEY', body)
            self.assertIn(f'FOREIGN KEY ({key}) REFERENCES {parent}({key})', body)
            self.assertNotIn('CREATE TABLE', body)
            self.assertNotIn('\n);', body)
            with self.subTest(child=child), closing(sqlite3.connect(':memory:')) as database:
                for observation in chat.split(wire.OBS_OPEN)[1:]:
                    database.executescript(observation.split(wire.OBS_CLOSE)[0])
                self.assertEqual(database.execute(f'PRAGMA foreign_key_list({child})').fetchone()[2:5],
                                 (parent, key, key))
                database.execute(f'INSERT INTO {parent} VALUES (1,42)')
                database.execute(f"INSERT INTO {child}(seq_no,{key},{text}) VALUES (2,1,'A')")
                query = chat.rsplit('<sql>\n', 1)[1].split('\n</sql>')[0]
                self.assertEqual(database.execute(query).fetchall(), [(1, 'A')])
                control, _ = wire.machine2_wire(schema, join=False)
                self.assert_catalog_first(control, schema, 1)
                control_sql = control.rsplit('<sql>\n', 1)[1].split('\n</sql>')[0]
                self.assertNotIn('JOIN', control_sql)
                self.assertEqual(database.execute(control_sql).fetchall(), [(42,)])

    def test_contained_tokens_excludes_straddling_and_empty_offsets(self):
        offsets = [(0, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 8)]
        self.assertEqual(wire.contained_tokens(offsets, 1, 7), (1, 5))
        for bad in (offsets[:4], offsets[:3] + [(4, 4)] + offsets[3:]):
            with self.assertRaisesRegex(ValueError, 'insufficient contiguous tokens'):
                wire.contained_tokens(bad, 1, 7)

    def test_result_fork_and_interior_alignment(self):
        tokenizer = fixture_tokenizer()
        for summary in ('OK', 'Summary: OK'):
            with self.subTest(summary=summary):
                rows, empty = (tokenizer.encode(f'RETURN {branch}\n{summary}', add_special_tokens=False)
                               for branch in ('rows', 'empty'))
                span = len(rows)
                self.assertEqual(span, 4 if summary == 'OK' else 6)
                fork = dict(promote_token_id=rows[1], suppress_token_ids=[empty[1]],
                            fork_token_offset=1, min_span_tokens=span)
                plan = {'payload_diodes': {'result_array_open_diode': fork}}
                fork = wire.result_contract(plan, tokenizer)
                self.assertEqual(fork['return_prefix_token_ids'], rows[:1])
                tokens = rows + empty
                meta = dict(capture_row_token_ids=tokens, capture_row_banks=['ModePayload:Result'] * len(tokens),
                            nonempty_result_pos2_indices=[1], empty_result_pos2_indices=[span + 1])
                worlds = [12] * span + [13] * len(empty)
                labels, interior = wire.result_rows(meta, worlds, fork)
                self.assertEqual(labels, {rows[1]: {1}, empty[1]: {span + 1}})
                self.assertEqual(interior, [index for index in range(len(tokens)) if index not in (1, span + 1)])
                for change in (dict(fork_token_offset=2), dict(min_span_tokens=2), dict(promote_token_id=0),
                               dict(fork_token_offset=True), dict(min_span_tokens=float(span)),
                               dict(promote_token_id=float(rows[1])), dict(suppress_token_ids=[float(empty[1])])):
                    with self.assertRaises(ValueError):
                        wire.result_contract({'payload_diodes': {'result_array_open_diode': fork | change}}, tokenizer)
                for changes, world_ids, spec in [({}, worlds[1:], fork), ({}, worlds, fork | dict(min_span_tokens=span + 1)),
                        (dict(empty_result_pos2_indices=[1, span + 1]), worlds, fork),
                        (dict(capture_row_token_ids=[True] + tokens[1:]), worlds, fork),
                        (dict(capture_row_token_ids=rows + [0] + empty[1:]), worlds, fork),
                        (dict(capture_row_token_ids=empty + rows), worlds, fork)]:
                    with self.assertRaises(ValueError):
                        wire.result_rows(meta | changes, world_ids, spec)
                for field, valid in [('empty_result_pos2_indices', span + 1), ('nonempty_result_pos2_indices', 1),
                                     ('positive_prompt_indices', 1), ('negative_prompt_indices', 1), ('background_prompt_indices', 1)]:
                    for invalid in (True, float(valid), str(valid), -1, len(tokens)):
                        record = {field: [invalid]}
                        changes = dict(obligations=[record]) if 'prompt' in field else record
                        with self.subTest(field=field, invalid=invalid), self.assertRaisesRegex(ValueError, field):
                            wire.result_rows(meta | changes, worlds, fork)

    def test_competitor_map_uses_json_row_keys_and_integer_token_ids(self):
        fork = dict(promote_token_id=2, suppress_token_ids=[3], fork_token_offset=1, min_span_tokens=4,
                    return_prefix_token_ids=[1])
        worlds = [0] * 4 + [1] * 4 + [2] * 4
        meta = dict(capture_row_token_ids=[1, 2, 4, 5, 1, 3, 4, 5] + [0] * 4,
                    capture_row_banks=['ModePayload:Result'] * 8 + ['Base'] * 4,
                    nonempty_result_pos2_indices=[1], empty_result_pos2_indices=[5])

        def validate(obligation):
            return wire.result_rows(dict(meta, obligations=[obligation]), worlds, fork)

        expected = validate({})
        valid = {'0': 0, '11': (1 << 32) - 1}
        for nested in (False, True):
            def obligation(mapping):
                if nested:
                    return dict(competitor_by_row=valid, readout_contrast=dict(competitor_by_row=mapping))
                return dict(competitor_by_row=mapping, readout_contrast=dict(competitor_by_row=valid))

            self.assertEqual(validate(obligation(valid)), expected)
            self.assertEqual(validate(obligation({})), expected)
            for key in ('', '00', '01', '+1', '-1', '1.0', ' 1', '1\n', '١', '12', '1000', True, 1, 1.0):
                with self.subTest(nested=nested, key=key), self.assertRaisesRegex(ValueError, 'canonical decimal key'):
                    validate(obligation({key: 3}))
            for token in (True, 3.0, '3', None, -1, 1 << 32):
                with self.subTest(nested=nested, token=token), self.assertRaisesRegex(ValueError, 'integer token ID'):
                    validate(obligation({'10': token}))
            with self.assertRaisesRegex(ValueError, 'JSON object'):
                validate(obligation([3]))


class GateTests(unittest.TestCase):
    def test_observation_grazing_checks_every_competing_class(self):
        classes = torch.eye(4).split(1)
        gates = (-4 * torch.ones(4, 4)).fill_diagonal_(0.0)
        interior = torch.full((1, 4), 2.0)
        self.assertEqual(_observation_grazing(classes, gates, interior), 0)
        for own in range(4):
            for other in range(4):
                if own != other:
                    gates[own, other] = -3.0
                    self.assertEqual(_observation_grazing(classes, gates, interior), 1)
                    gates[own, other] = -4.0

    def test_v5a_publication_gate_and_optional_legacy_control(self):
        tokenizer = fixture_tokenizer()
        spec = dict(promote_token_id=2, suppress_token_ids=[3], fork_token_offset=1, min_span_tokens=4)
        plan = dict(schema_version='portia-sql-circuit-plan-v1', ribbon_bridge={}, target_layer=1, aux_layer=0,
                    scale_tier='2b', payload_diodes=dict(result_array_open_diode=spec))
        meta = dict(model_family=compiler.MODELS['2b'], checkpoint_revision='test-rev', lowered_circuit_plan=plan,
                    _opened_sidecar_bytes_sha256='test-sidecar', obligations=[dict(layer=1)],
                    row_trajectory_ids=[world for world in range(12) for _ in range(4)],
                    capture_row_token_ids=[1, 2, 4, 5, 1, 3, 4, 5] * 6, capture_row_banks=['ModePayload:Result'] * 48,
                    nonempty_result_pos2_indices=list(range(1, 48, 8)), empty_result_pos2_indices=list(range(5, 48, 8)))
        tensors = {f'{name}.{layer}': torch.zeros(48, 2) for name in ('activations', 'residuals') for layer in (0, 1)}
        full = dict(banks={'OrientTrunk': {'1': [dict(slot_lo=4, slot_hi=6)]}})
        guard = dict(dtype='bfloat16', total_columns_checked=2, unhooked_forward_verified=True, recursive_hook_count_after=0)
        for legacy, failure in ((False, 'interior activation nonfinite'), (False, 'nonfinite bf16 guard metric'), (True, None)):
            interior = float('nan') if failure == 'interior activation nonfinite' else 0
            bank_max = float('inf') if failure == 'nonfinite bf16 guard metric' else 0
            guard['banks'] = {'OrientTrunk': {'1': dict(all_rows=dict(bf16_write_l2_max=bank_max))}}
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
                output = Path(directory)
                capture = output / 'capture.json'
                capture.write_text('{}')
                argv = ['compile', '--tag', '2b', '--out-root', directory, '--captures', str(capture), '--only-rungs', 'v5a']
                stack.enter_context(patch.object(sys, 'argv', argv + (['--include-legacy-json-controls'] if legacy else [])))
                stack.enter_context(patch('transformers.utils.cached_file', return_value=output / 'test-rev/config.json'))
                def stub(name, **kwargs):
                    return stack.enter_context(patch.object(compiler, name, **kwargs))

                stub('load_capture_bundle', return_value=(meta, tensors))
                stub('load_qwen_for_mech_interp', return_value=(object(), tokenizer, output))
                stub('calibration_audit', return_value=(dict(name='abstain', promote_token_id=7), {'abstain': dict(decoded_starter='x')}))
                stub('evaluate_existing_cartridge_on_split')
                stub('compile_fisher_cartridge_from_captures', side_effect=[dict(manifest={}, diagnostics={}), dict(
                    manifest=full, bf16_guard_receipt=guard, coaxial_l15_metrics=dict(aux=dict(bg_max_act=0.01)))])
                stub('render_fisher_vs_conic_diagnostics_figure')
                stub('compute_ribbon_crossfire_and_tail_margins', return_value={})
                silence = stub('v5_silence', return_value=dict(max_compiled_interior_act=interior))
                stub('v5_shadow', return_value=dict(probes=[float('inf'), -float('inf')]))
                stub('render_v5_card')
                xray = stub('run_repeated_turn_deltanet_and_gqa_xray')
                fig5 = stub('render_ribbon_crossfire_and_post_router_gqa_card')
                if failure is None:
                    compiler.main()
                else:
                    with self.assertRaisesRegex(RuntimeError, failure):
                        compiler.main()
                self.assertIs(silence.call_args.args[0], full)
                self.assertEqual((xray.call_count, fig5.call_count), (int(legacy), int(legacy)))
                report = json.loads((output / 'gate1_v5a_2b/xray_summary.json').read_text())
                self.assertEqual(report['shadowing']['probes'], ['Inf', '-Inf'])
                self.assertEqual(report['rails']['max_compiled_interior_act'], 'NaN' if interior != 0 else 0)
                self.assertEqual((output / 'cartridges_v5a/portia_v5a_unified_cartridge_2b_base.json').exists(), failure is None)

    def test_deployment_rails(self):
        manifest = {'banks': {'OrientTrunk': {'22': [dict(slot_lo=10, slot_hi=12)]}}}
        guard = dict(dtype='bfloat16', total_columns_checked=2, unhooked_forward_verified=True, recursive_hook_count_after=0,
                     banks={'OrientTrunk': {'22': dict(all_rows=dict(bf16_write_l2_max=0.1))}})
        machines = dict(machine1=dict(final_gqa_eyelid_active=True, off_target_boundary_grazing_count=0))
        def assess(*, interior=0.019, aux=0.019, receipt=guard, metrics=machines):
            return rails.assess_rails(manifest, receipt, {} if aux is None else {'R0': {'bg_max_act': aux}},
                                      dict(max_compiled_interior_act=interior), metrics)

        self.assertEqual(assess()['status'], 'passed')
        self.assertEqual(assess(metrics={})['status'], 'passed')  # v5a has no eyelid
        for value in (0.0199999, 0.02, 0.03, float('nan'), float('inf'), None):
            metrics = machines | {'machine2': dict(off_target_read_act_max=value, off_target_boundary_grazing_count=0)}
            self.assertEqual(assess(metrics=metrics)['status'], 'passed' if value == 0.0199999 else 'failed')
        for value in (float('nan'), float('inf'), -float('inf')):
            banks = {'OrientTrunk': {'22': {'neg_rows': {'bf16_write_l2_max': value}}}}
            self.assertIn('nonfinite bf16 guard metric: banks.OrientTrunk.22.neg_rows.bf16_write_l2_max',
                          assess(receipt=guard | dict(banks=banks))['failures'])
        for changes in [dict(aux=None), *(args for value in (float('nan'), 0.02, 1.0) for args in
                        (dict(aux=value), dict(interior=value))),
                        *(dict(receipt=guard | change) for change in (dict(total_columns_checked=1), dict(dtype='float32'),
                          dict(unhooked_forward_verified=False), dict(recursive_hook_count_after=1))),
                        dict(metrics=dict(machine2=dict(off_target_boundary_grazing_count=1))),
                        dict(metrics=dict(machine1=dict(off_target_boundary_grazing_count=0))),
                        dict(metrics=dict(machine1=dict(off_target_boundary_grazing_count=0, final_gqa_eyelid_active=False)))]:
            with self.subTest(changes=changes):
                report = assess(**changes)
                self.assertEqual(report['status'], 'failed')
                self.assertTrue(report['failures'])

    def test_grazing_includes_both_boundaries(self):
        self.assertEqual(rails._count_grazing(torch.tensor([-3.01, -3.0, 0.5, 0.51])), 2)
        for values in ([], [float('nan')]):
            with self.assertRaises(ValueError):
                rails._count_grazing(torch.tensor(values))

    def test_embedded_plan_never_silently_replaced(self):
        original = dict(schema_version='portia-sql-circuit-plan-v1', ribbon_bridge={}, target_layer=22)
        with tempfile.TemporaryDirectory() as directory, patch.object(rails, 'resolve_portia_cli_binary') as binary:
            output = Path(directory) / 'frozen.json'
            for _ in range(2):
                plan = rails.freeze_plan('embedded', None, dict(lowered_circuit_plan=original), output)
                self.assertEqual(plan, original)
            with self.assertRaisesRegex(ValueError, 'frozen plan differs'):
                rails.freeze_plan('embedded', None, dict(lowered_circuit_plan=original | dict(target_layer=30)), output)
            self.assertEqual(json.loads(output.read_bytes()), original)
            binary.assert_not_called()

    def test_cli_reserves_tag_before_writing_or_loading(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(compiler, '_compile_rungs') as compile_rungs:
            root = Path(directory)
            def run(tag):
                with patch.object(sys, 'argv', ['compile', '--tag', tag, '--out-root', directory, '--captures', 'unused']):
                    compiler.main()
            with compiler._reserve_tag(root, '2b'):
                with self.assertRaisesRegex(FileExistsError, 'active SQL compilation'):
                    run('2b')
                compile_rungs.assert_not_called()
                run('08b')
            run('2b')
            self.assertEqual([call.args[0].tag for call in compile_rungs.call_args_list], ['08b', '2b'])

    def test_module_help_from_repository_scripts(self):
        env = dict(os.environ, PYTHONPATH=str(SCRIPTS))
        env.pop('PORTIA_SCRIPTS', None)
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, '-m', 'mech_interp.sql_organs.compile_sql_cartridge', '--help'],
                                    cwd=directory, env=env, capture_output=True, text=True, check=True)
        for option in ('--captures', '--only-rungs', '--tag', '--out-root', '--plan-source', '--include-legacy-json-controls'):
            self.assertIn(option, result.stdout)
