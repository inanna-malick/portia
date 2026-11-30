"""CPU-only SQL v5 calibration, provenance, and deployment contract tests."""
from contextlib import closing, ExitStack
import json
import os
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, decoders, models
from transformers import PreTrainedTokenizerFast

SCRIPTS = Path(__file__).resolve().parents[2]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from mech_interp.sql_organs import diagnostics_and_rails as rails
from mech_interp.sql_organs import compile_sql_cartridge as compiler
from mech_interp.sql_organs import machine1_deltanet_eyelid as machine1
from mech_interp.sql_organs import wire_templates as wire
from mech_interp.scopes.deltanet_state_scope.recurrence import step_deltanet_recurrence_state


def fixture_tokenizer(*, postthink_tokens=False):
    pieces = dict(enumerate(['[UNK]', 'RETURN', ' rows', ' empty', '\n', 'OK', 'Summary', ':', ' OK']))
    pieces.update({60: ']', 42: 'K', 5140: ' PRO', 11261: 'BE', 18104: ' READ', 37272: ' WRITE',
                   5574: ' AS', 27604: ' RESULT', 13732: ' AB', 759: 'ST', 6622: 'AIN'})
    if postthink_tokens:
        pieces.update({248068: '<think>', 271: '\n\n', 248069: '</think>'})
    vocab = {pieces.get(index, f'~unused{index}~'): index for index in range(max(pieces) + 1)}
    for piece in map(chr, range(32, 127)):
        if piece not in vocab:
            vocab[piece] = len(vocab)
    tokenizer = Tokenizer(models.BPE(vocab, [], unk_token='[UNK]'))
    tokenizer.add_tokens(list(pieces.values()))
    tokenizer.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token='[UNK]')


class WireTests(unittest.TestCase):
    def test_real_wire_byte_spelling(self):
        for value, literal in [(-0.0, b'0.0'), (0.0, b'0.0'), (-1.5, b'-1.5'), (12.5, b'12.5'), (1000000., b'1000000.0')]:
            self.assertEqual(wire.psql_rows(('v',), [(value,)]).encode(), b' v \n---\n ' + literal + b' \n(1 rows)')
        for value in [5.960464477539063e-08, 12.25, float('nan'), float('inf')]:
            with self.assertRaisesRegex(ValueError, 'canonical'):
                wire.psql_rows(('v',), [(value,)])

    def test_warm_shadow_result_framing_and_single_token_forks(self):
        tokenizer = fixture_tokenizer()
        encoded = {}
        encode = tokenizer.encode

        def record(text, **kwargs):
            encoded[text] = encode(text, **kwargs)
            return encoded[text]

        class CpuProbe(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.logits = torch.nn.Parameter(torch.arange(9, dtype=torch.float32).reshape(1, 1, 9))
                self.inputs = []

            def forward(self, input_ids, use_cache):
                self.inputs.append(input_ids[0].tolist())
                return SimpleNamespace(logits=self.logits)

        model = CpuProbe()
        with patch.object(tokenizer, 'encode', side_effect=record), patch.object(rails, 'CartridgeBankMounter'):
            rails.v5_shadow(model, tokenizer, {}, dict(fork_token_offset=1, promote_token_id=2, suppress_token_ids=[3]),
                            dict(promote_token_id=7, suppress_token_ids=[6]))
        warm, = [text for text in encoded if 'Now read the current row.' in text and text.endswith('<result>\nRETURN')]
        self.assertIn('<result>\nRETURN empty\nSummary: Updated one row.\n</result><|im_end|>\n', warm)
        self.assertEqual(model.inputs.count(encoded[warm]), 2)
        for suffix, expected in [(' rows', 2), (' empty', 3)]:
            self.assertEqual(encoded[warm + suffix], encoded[warm] + [expected])

    def test_observation_strings_round_trip_utf8(self):
        for invalid in ('\ud800', '\udfff'):
            with self.assertRaises(UnicodeEncodeError):
                wire.psql_rows(('name',), [(invalid,)])
            with self.assertRaises(UnicodeEncodeError):
                wire.tool_response(invalid)
        body = wire.psql_rows(('name',), [("雪|L'été",)])
        self.assertEqual(wire.tool_response(body).encode().decode(),
                         wire.OBS_OPEN + " name \n------\n '雪|L''été' \n(1 rows)" + wire.OBS_CLOSE)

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
        parent, child, *fields = wire.CAL_JOIN_SYNTH_SCHEMAS[0]
        for schema in [('select', child, *fields), (parent, parent, *fields), ('new_table', child, *fields)]:
            for make in (lambda: wire.machine1_wire(0, schema), lambda: wire.machine2_wire(schema)):
                with self.subTest(schema=schema), self.assertRaisesRegex(ValueError, 'unsupported calibration schema'):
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
        collisions = [(index, wire.CAL_JOIN_SYNTH_SCHEMAS[0]) for index in (9969, 9979, 9989)]
        for index, schema in [*enumerate(wire.CAL_JOIN_SYNTH_SCHEMAS), *collisions]:
            table = schema[0]
            desc, variants, _ = wire.machine1_wire(index, schema)
            count = 2 + index % 5
            self.assert_catalog_first(desc, schema, 1 + count)
            ddl = desc.rsplit(wire.OBS_OPEN, 1)[1].removesuffix(wire.OBS_CLOSE)
            self.assertEqual([kind for kind, _, _ in variants],
                             ['one_read', 'zero_read', 'ambig_cand', 'zero_write', 'rollback'])
            with self.subTest(table=table), closing(sqlite3.connect(':memory:')) as database:
                database.executescript(ddl)
                database.executemany(f'INSERT INTO {table} VALUES (?, ?, ?)', [(10 + index, 42, 'A'), *[
                    (20 + 10 * row + index, 50, None if row % 2 else "O'Brien") for row in range(count)
                ]])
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
                        cursor = database.execute(query)
                        columns = [col[0] for col in cursor.description]
                        rows = cursor.fetchall()
                        expected = wire.psql_rows(columns, rows)
                        if kind == 'ambig_cand':
                            self.assertEqual(len(rows), count)
                            if index % len(wire.CAL_JOIN_SYNTH_SCHEMAS):
                                self.assertEqual(len(columns), 4)
                                self.assertIn(f'"{schema[2]}"', query)
                                self.assertIn("'O''Brien'", observation)
                                self.assertIn('NULL', observation)
                                self.assertIn('12.5', observation)
                            if index % 3 == 2:
                                self.assertIn(wire.tool_response(expected), turn)
                                expected = f'-- repeated unchanged read ({count} rows)\n' + expected
                            if index % 2:
                                self.assertTrue(desc.startswith('<|im_start|>user\nUpdate '))
                        self.assertEqual(observation, expected)
                descendants = list(wire.machine1_paths(index, schema))[-2:]
                for (path, labels, _), (child, child_count) in zip(descendants, [('one_read', 1), ('zero_read', 0)], strict=True):
                    self.assertEqual(labels, ('catalog', 'describe', 'ambig_cand', child))
                    reads = [chunk.partition('\n</sql>')[0] for chunk in path.removeprefix(desc).split('<sql>\n')[1:]]
                    parent_sql, child_sql = reads
                    self.assertTrue(child_sql.startswith(parent_sql.partition(' ORDER BY ')[0] + ' AND '))
                    candidates = database.execute(parent_sql).fetchall()
                    result = database.execute(child_sql)
                    subset = result.fetchall()
                    self.assertEqual((len(candidates), len(subset)), (count, child_count))
                    self.assertTrue(set(subset) < set(candidates))
                    self.assertTrue(path.endswith(wire.tool_response(wire.psql_rows([col[0] for col in result.description], subset))))
                    self.assertNotIn('-- repeated unchanged read', path)

    def test_payload_tag_token_ownership_on_repeated_read(self):
        tokenizer = fixture_tokenizer()
        pieces = ['\n</s', 'ql', '>']
        tokenizer.add_tokens([*pieces, ']', ']\n', '\nPlan:', ': READ', ' PROBE', ';\n'])
        path = next(path for path, labels, _ in wire.machine1_paths(2, wire.CAL_JOIN_SYNTH_SCHEMAS[2])
                       if labels[-2:] == ('ambig_cand', 'ambig_cand'))
        ids, schedule = machine1._token_schedule(tokenizer, path, fixture='aquifer_wells/repeat')
        for piece in (']\n', ': READ', ' PROBE', ';\n'):
            merged = tokenizer.convert_tokens_to_ids(piece)
            self.assertIn(merged, tokenizer.encode(path, add_special_tokens=False))
            for span in schedule:
                if span.role in ('orient', 'plan', 'payload', 'close'):
                    self.assertNotIn(merged, ids[span.start:span.stop])
        for span, mode in zip((span for span in schedule if span.role == 'orient'), ('PROBE', 'PROBE', 'READ', 'READ'), strict=True):
            self.assertEqual(ids[span.start:span.marker + 1], tokenizer.encode(machine1.TURN_OPEN_PREFILL, add_special_tokens=False))
            header = [' PRO', 'BE', ']'] if mode == 'PROBE' else [' READ', ']']
            self.assertEqual(ids[span.marker + 1:span.stop], tokenizer.convert_tokens_to_ids(header))
        owners = [span.bank for span in schedule for _ in ids[span.start:span.stop]]
        close_ids = tokenizer.convert_tokens_to_ids(pieces)
        matches = [index for index in range(len(ids)) if ids[index:index + 3] == close_ids]
        self.assertEqual(len(matches), 4)
        for index, mode in zip(matches, ('Probe', 'Probe', 'Read', 'Read'), strict=True):
            self.assertEqual(owners[index:index + 3], [f'ModePayload:{mode}'] * 2 + ['Base'])
        for span in (span for span in schedule if span.role == 'plan'):
            self.assertEqual(ids[span.start - 1:span.start + 1], tokenizer.convert_tokens_to_ids([']', '\nPlan:']))
            self.assertEqual(owners[span.start - 1:span.start + 1], ['OrientTrunk', span.bank])

    def test_observation_boundary_and_standalone_parent_prefix(self):
        tokenizer = fixture_tokenizer()
        paths = list(wire.machine1_paths(2, wire.CAL_JOIN_SYNTH_SCHEMAS[2]))
        repeated = next(path for path, labels, _ in paths if labels[-2:] == ('ambig_cand', 'ambig_cand'))
        parent = repeated.rsplit('<|im_start|>assistant', 1)[0]
        parent_ids, parent_spans = machine1._token_schedule(tokenizer, parent, fixture='aquifer_wells/parent')
        for child, labels, _ in paths[-2:]:
            with self.subTest(child=labels[-1]):
                ids, spans = machine1._token_schedule(tokenizer, child, fixture='aquifer_wells/' + labels[-1])
                self.assertEqual(ids[:len(parent_ids)], parent_ids)
                self.assertEqual(spans[:len(parent_spans)], parent_spans)
        tokenizer.add_tokens(['\n<|im_start|>assistant'])
        for child, _, _ in paths[-2:]:
            token_id = tokenizer.convert_tokens_to_ids('\n<|im_start|>assistant')
            with self.assertRaisesRegex(machine1.Machine1ReplayError, rf'aquifer_wells/child: Prefill:ToolObs tool_obs\[\d+\].*observation-to-assistant.*token_id={token_id} offsets=\(\d+, \d+\)'):
                machine1._token_schedule(tokenizer, child, fixture='aquifer_wells/child')

    def test_payload_requires_matching_close(self):
        tokenizer = fixture_tokenizer()
        turn = wire.sql_turn('READ', 'Read wells.', 'SELECT well_no FROM aquifer_wells')
        user = '<|im_start|>user\nInspect wells.<|im_end|>\n'
        for invalid in [turn.replace(' FROM', '\nFROM'), turn.partition('</sql>')[0], turn.replace('</sql>', '</result>'),
                        turn.partition('</think>')[0], turn.partition('\nPlan:')[0], turn.replace('\nPlan: Read wells.\n', '\n')]:
            with self.subTest(wire=invalid), self.assertRaisesRegex(ValueError, 'single-line SQL payload.*matching close'):
                machine1._token_schedule(tokenizer, user + invalid, fixture='truncated')
        with self.assertRaisesRegex(machine1.Machine1ReplayError, 'requires PROBE, READ or WRITE'):
            machine1._token_schedule(tokenizer, user + turn.replace('MODE: READ', 'MODE: ASK'), fixture='ask/sql')
        def schedule(chat):
            return machine1._token_schedule(tokenizer, chat, fixture='wells')
        for illegal in (user + turn + turn, user + wire.tool_response('1'), wire.tool_response('1'), turn):
            with self.assertRaisesRegex(machine1.Machine1ReplayError, 'consecutive|start with user_prompt'):
                schedule(illegal)
        with self.assertRaisesRegex(machine1.Machine1ReplayError, 'end on a user role'):
            schedule(user + turn)
        for bad in ("'unfinished", '"unfinished', '`unfinished', '1 </sql> 0'):
            with self.assertRaisesRegex(machine1.Machine1ReplayError, 'SQL close'):
                schedule(user + wire.sql_turn('READ', 'Read wells.', 'SELECT ' + bad))
        schedule(user + wire.sql_turn('READ', 'Read wells.', "SELECT 'it''s </sql>'") + wire.tool_response('1'))
        with self.assertRaisesRegex(machine1.Machine1ReplayError, 'lossy replay encoding'):
            schedule(user + wire.sql_turn('READ', 'Read wells.', "SELECT '雪'"))
        encode, decode = tokenizer.encode, tokenizer.decode
        with patch.object(tokenizer, 'encode', side_effect=lambda text, **kw: [] if text.startswith('SELECT') else encode(text, **kw)), self.assertRaisesRegex(machine1.Machine1ReplayError, 'empty or lossy'):
            schedule(user + turn + wire.tool_response('1'))
        alias = [11000]
        with (patch.object(tokenizer, 'encode', side_effect=lambda text, **kw: alias if text == ' READ' else encode(text, **kw)),
              patch.object(tokenizer, 'decode', side_effect=lambda ids, **kw: ' READ' if ids == alias else decode(ids, **kw)),
              self.assertRaisesRegex(machine1.Machine1ReplayError, 'expected Rust header piece')):
            schedule(user + turn + wire.tool_response('1'))

    def test_glacier_describe_uses_seven_key_range(self):
        desc, _, _ = wire.machine1_wire(4, wire.CAL_JOIN_SYNTH_SCHEMAS[4])
        self.assertIn(b'  stake_no INTEGER PRIMARY KEY,  -- range: 14..74 (7 distinct)\n', desc.encode())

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
        with self.assertRaisesRegex(ValueError, 'kiln_batches zero_read: no token covers close at character offset 6'):
            wire.at_char([(0, 4), (7, 8)], 6, 'close', 'kiln_batches zero_read')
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
                labels, interior = wire.result_rows(meta, worlds, fork, tokenizer)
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
                        wire.result_rows(meta | changes, world_ids, spec, tokenizer)
                for cursor in (1, span + 1):
                    malformed = tokens.copy()
                    malformed[cursor + 1] = tokens[-1]
                    with self.assertRaisesRegex(ValueError, 'expected newline'):
                        wire.result_rows(dict(meta, capture_row_token_ids=malformed), worlds, fork, tokenizer)
                for field, valid in [('empty_result_pos2_indices', span + 1), ('nonempty_result_pos2_indices', 1),
                                     ('positive_prompt_indices', 1), ('negative_prompt_indices', 1), ('background_prompt_indices', 1)]:
                    for invalid in (True, float(valid), str(valid), -1, len(tokens)):
                        record = {field: [invalid]}
                        changes = dict(obligations=[record]) if 'prompt' in field else record
                        with self.subTest(field=field, invalid=invalid), self.assertRaisesRegex(ValueError, field):
                            wire.result_rows(meta | changes, worlds, fork, tokenizer)

    def test_newline_can_share_a_summary_token(self):
        for summary, first_piece in [('OK', '\nO'), ('Summary: OK', '\nSummary')]:
            tokenizer = fixture_tokenizer()
            tokenizer.add_tokens([first_piece, 'K'])
            rows, empty = [tokenizer.encode(f'RETURN {branch}\n{summary}', add_special_tokens=False)
                           for branch in ('rows', 'empty')]
            self.assertEqual(tokenizer.decode([rows[2]]), first_piece)
            size = len(rows)
            fork = dict(promote_token_id=rows[1], suppress_token_ids=[empty[1]], fork_token_offset=1,
                        min_span_tokens=size, return_prefix_token_ids=rows[:1])
            meta = dict(capture_row_token_ids=rows + empty, capture_row_banks=['ModePayload:Result'] * (2 * size),
                        empty_result_pos2_indices=[size + 1], nonempty_result_pos2_indices=[1])
            found, _ = wire.result_rows(meta, [0] * size + [1] * size, fork, tokenizer)
            self.assertEqual(found, {rows[1]: {1}, empty[1]: {size + 1}})

    def test_competitor_map_uses_json_row_keys_and_integer_token_ids(self):
        tokenizer = fixture_tokenizer()
        fork = dict(promote_token_id=2, suppress_token_ids=[3], fork_token_offset=1, min_span_tokens=4,
                    return_prefix_token_ids=[1])
        worlds = [0] * 4 + [1] * 4 + [2] * 4
        meta = dict(capture_row_token_ids=[1, 2, 4, 5, 1, 3, 4, 5] + [0] * 4,
                    capture_row_banks=['ModePayload:Result'] * 8 + ['Base'] * 4,
                    nonempty_result_pos2_indices=[1], empty_result_pos2_indices=[5])

        def validate(obligation):
            return wire.result_rows(dict(meta, obligations=[obligation]), worlds, fork, tokenizer)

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
    def test_refreshed_guard_checks_original_negatives_not_unrelated_synthetic_rows(self):
        entry = dict(slot_lo=4, slot_hi=5, w_gate=[[1.]], w_up=[[1.]], w_down=[[1.]])
        manifest = dict(base_intermediate_size=4, banks={'OrientTrunk': {'0': [entry | dict(w_down=[[-.1]])],
                        '1': [entry], '2': [entry]}}, header={})
        tensors = {'activations.0': torch.ones(2, 1), 'activations.1': torch.ones(2, 1),
                   'residuals.1': torch.full((2, 1), .01), 'activations.2': torch.ones(3, 1),
                   'negative_rows.OrientTrunk.2': torch.zeros(1, 1)}
        inputs = dict(indexed_layers={'0', '1'}, neg_indices_by_bank={'OrientTrunk': [0]}, max_neg_bf16_write_l2=.4,
                      auxiliary_projection=('0', '1', torch.ones(1), 1e-6))
        receipt = rails._sync_manifest_guard_header(manifest, tensors, None, [], inputs)
        self.assertEqual(receipt['banks']['OrientTrunk']['2']['synthetic_neg_rows']['count'], 1)
        self.assertEqual(manifest['header']['bf16_guard_receipt']['total_negative_rows_checked'], 3)
        self.assertEqual(receipt['negative_guard_scope'], 'captured_sidecar_bf16_aux_estimate')
        del manifest['banks']['OrientTrunk']['0']
        with self.assertRaisesRegex(ValueError, 'bf16 guard leak'):
            rails._sync_manifest_guard_header(manifest, tensors, None, [], inputs)

    def test_abstain_ids_checked_before_indexing(self):
        readout = dict(name='payload_abstain_refusal_step0', promote_token_id=16928, suppress_token_ids=[0])
        model = SimpleNamespace(get_output_embeddings=lambda: SimpleNamespace(weight=torch.empty(16929, 1)))
        tokenizer = SimpleNamespace(decode=lambda *args, **kwargs: 'Cannot', encode=lambda *args, **kwargs: [16928])
        plan = dict(shared_induction_ledges=[readout], step_zero_obligation_diodes=[])
        self.assertEqual(rails.calibration_audit(plan, tokenizer, dict(obligations=[]), model)[0], readout)
        for invalid in ([], -1, [-1], [16929], [1.0], [True], ['2']):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'Abstain'):
                rails.calibration_audit(plan | dict(shared_induction_ledges=[readout | dict(suppress_token_ids=invalid)]),
                                        tokenizer, dict(obligations=[]), model)

    def test_silence_requires_guard_negative_rows(self):
        read, result = 'ModePayload:Read', 'ModePayload:Result'
        entry = dict(slot_lo=10, slot_hi=11, w_gate=[[0.0]], w_up=[[0.0]], w_down=[[1.0]])
        manifest = dict(banks={read: {'0': [dict(entry, obligation_id='read-close')]}, result: {'0': [dict(entry, cursor_offset=1)]}})
        worlds = [0, 1, 1] + [1] * 4 + [3] * 4
        obligation = dict(obligation_id='read-close', bank_name=read, layer=0, positive_prompt_indices=[1], negative_prompt_indices=[0])
        meta = dict(obligations=[obligation], capture_row_banks=[read] * 3 + [result] * 8)
        def measure():
            return rails.v5_silence(manifest, meta, {'activations.0': torch.ones(len(worlds), 1)}, worlds, {1, 3},
                                    dict(promote_token_id=2, suppress_token_ids=[3], fork_token_offset=1),
                                    ({2: {4}, 3: {8}}, [3, 5, 6, 7, 9, 10]))
        with self.assertRaisesRegex(ValueError, 'read-close: no negative guard-world support'):
            measure()
        obligation['negative_prompt_indices'].append(2)
        self.assertEqual(measure()['max_compiled_interior_act'], 0.0)

    def test_prohibited_eyelid_direction_cannot_be_published(self):
        basis = torch.tensor([[1., 0.]], dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, 'eyelid write direction collapsed'):
            machine1._project_orth(torch.tensor([1., 0.]), basis, require_direction='Machine1 eyelid')

    def test_cached_recapture_audits_both_reads_and_their_successors(self):
        tokenizer = fixture_tokenizer()
        markers = ['-- kiln_batches (3 rows', '\n(4 rows)', '-- repeated unchanged read', '</tool_response>',
                   '\n(1 rows)', '\n(0 rows)', 'CREATE TABLE', ' READ']
        tokenizer.add_tokens(markers)
        catalog_token, multi, repeated, close, one, zero, ddl, early = tokenizer.convert_tokens_to_ids(markers)
        other_counts = [f'\n({count} rows)' for count in (2, 3, 5, 6)]
        tokenizer.add_tokens(other_counts)
        multis = [multi, *tokenizer.convert_tokens_to_ids(other_counts)]
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(1.))
                self.layers = [SimpleNamespace(mlp=torch.nn.Identity(), post_attention_layernorm=torch.nn.Identity(),
                                               self_attn=torch.nn.Identity())]
                self.fault = catalog_token
                self.fault_value = 0
                self.eye_fault, self.eye_value = None, -1.
                self.eye_only_carry = None
                self.drop_witness = False
                self.drop_cache = False
                self.native_mix = .5
                dn = torch.nn.Identity()
                dn.in_proj_a = torch.nn.Identity()
                dn.dt_bias, dn.A_log = torch.tensor([-5.]), torch.zeros(1)
                self.layers.append(SimpleNamespace(linear_attn=dn, mlp=torch.nn.Identity(),
                                                   post_attention_layernorm=torch.nn.Identity()))
            def forward(self, input_ids, use_cache, past_key_values=None, **kwargs):
                carry = 0 if past_key_values is None else past_key_values.carry
                state = torch.zeros(1, 2, 2) if past_key_values is None else past_key_values.state
                previous = 0. if past_key_values is None else past_key_values.conv
                if tokenizer.convert_tokens_to_ids('Hello!') in input_ids:
                    carry = 5
                values = torch.ones_like(input_ids).float()
                gates = self.layers[1].linear_attn.in_proj_a(torch.zeros_like(values).unsqueeze(-1))
                state = state * torch.exp(-torch.nn.functional.softplus(gates - 5).sum())
                if self.bank == 'Prefill:ToolObs':
                    if self.fault == catalog_token or (multi in input_ids and repeated not in input_ids):
                        values[input_ids == self.fault] = self.fault_value
                    if ddl in input_ids:
                        carry = 4
                    elif any(token in input_ids for token in multis):
                        carry = 1
                        if self.tx_enabled and not self.drop_witness:
                            state[0, 0, 0] += 1
                    elif carry == 1 and (one in input_ids or zero in input_ids):
                        carry = 2 if one in input_ids else 3
                        key = torch.nn.functional.normalize(torch.tensor([[self.native_mix + previous, 1.]]), dim=1)
                        state, _ = step_deltanet_recurrence_state(state, key, torch.tensor([[0., 1.]]),
                                                                  torch.ones(1), torch.ones(1))
                elif self.bank == 'OrientTrunk' and self.fault == early and carry == 1:
                    values[input_ids == early] = self.fault_value
                received = carry if self.bank == 'OrientTrunk' else 0
                rows = self.layers[0].mlp(torch.stack((values, torch.full_like(values, received)), dim=-1) * self.scale)
                eye_values = torch.ones_like(values)
                if self.bank == 'OrientTrunk' and self.eye_fault is not None and self.eye_only_carry in (None, carry):
                    eye_values[input_ids == self.eye_fault] = self.eye_value
                self.layers[1].mlp(torch.stack((eye_values, values), dim=-1))
                cache = SimpleNamespace(carry=carry, conv=float(input_ids[0, -1] >= 0) / 2, state=state,
                                        get_recurrent_state=lambda layer, state_idx: state[None])
                if not use_cache or self.drop_cache and self.bank == 'Prefill:ToolObs':
                    cache = None
                return SimpleNamespace(logits=rows, past_key_values=cache)
        class Mount:
            def __init__(self, model, manifest):
                self.model = model
                self.set_config(manifest)
            def set_config(self, manifest):
                self.model.tx_enabled = any(entry['slot_lo'] == 3 for entry in manifest['banks'].get('Prefill:ToolObs', {}).get('0', []))
            def __enter__(self): return self
            def __exit__(self, *_): pass
            def mount(self, bank):
                if isinstance(bank, dict):
                    self.set_config(bank)
                else:
                    self.model.bank = bank
        tokenizer.add_tokens(['Hello!'])
        model = TinyModel()
        entry = dict(w_gate=[[-4., 0.]], w_up=[[1., 0.]])
        obs = [entry | dict(slot_lo=index) for index in range(4)]
        eye = [dict(slot_lo=4, w_gate=[[-8., 0.]], w_up=[[1., 0.]])]
        banks = {'Prefill:ToolObs': {'0': obs}, 'OrientTrunk': {'0': [entry], '1': eye}}
        with patch.object(machine1, 'CartridgeBankMounter', Mount):
            def measure():
                return machine1.recapture_machine1_grazing(model, tokenizer, dict(banks=banks), 0, obs, [entry], eye, [0])
            classes, receivers, cold, *_ = machine1._capture_machine1_rows(model, tokenizer, dict(banks=banks), 0)
            self.assertGreater(len(cold), 2 * len(wire.CAL_JOIN_SYNTH_SCHEMAS))
            self.assertTrue({1., 2., 3.}.issubset(receivers[:, 1].tolist()))
            self.assertEqual(len(classes[3]), 8)
            receipt = measure()
            for fraction in receipt['witness_retained_fractions'].values():
                self.assertAlmostEqual(fraction, .5, places=4)
            self.assertGreater(receipt['catalog_negative_tokens'], 0)
            self.assertEqual(receipt['off_target_boundary_grazing_count'], 4)
            model.eye_fault, model.eye_only_carry = tokenizer.convert_tokens_to_ids(':'), 1
            self.assertLess(measure()['final_eyelid_replay']['keep_open_cursor']['act_max'], .02)
            model.eye_only_carry = 5
            chitchat = measure()
            self.assertGreater(chitchat['final_eyelid_replay']['chitchat_keep_open_cursor']['act_max'], 7.)
            self.assertIn('R0_chitchat_ask', chitchat['off_target_peak_at'])
            guard = dict(dtype='bfloat16', total_columns_checked=1, banks={'OrientTrunk': {}},
                         unhooked_forward_verified=True, recursive_hook_count_after=0)
            failures = rails.assess_rails({'banks': {'OrientTrunk': {'1': [dict(slot_lo=4, slot_hi=5)]}}}, guard,
                                          {'aux': dict(bg_max_act=0.)}, dict(max_compiled_interior_act=0.),
                                          dict(machine1=chitchat | dict(final_gqa_eyelid_active=True)))['failures']
            self.assertTrue(any('off-target activation' in msg and 'R0_chitchat_ask' in msg for msg in failures))
            model.eye_only_carry = None
            for label, fault in [('keep_open_cursor', tokenizer.convert_tokens_to_ids(':')), ('orient_non_cursor', early)]:
                model.eye_fault = fault
                model.eye_value = -1.
                leak = measure()
                self.assertGreater(leak['final_eyelid_replay'][label]['act_max'], 7.)
                self.assertGreater(leak['off_target_act_max'], 7.)
                self.assertRegex(leak['off_target_peak_at'], r'eyelid on .*(orient|cursor)\[\d+\] token \d+')
                model.eye_value = 0.
                graze = measure()
                self.assertGreater(graze['off_target_boundary_grazing_count'], 4)
                self.assertGreater(graze['final_eyelid_replay'][label]['grazing'], 0)
            model.eye_fault = None
            for fault, expected in [(multi, 4), (close, 3)]:
                model.fault = fault
                with self.subTest(first_read_fault=fault):
                    self.assertEqual(measure()['off_target_boundary_grazing_count'], expected)
            model.fault_value = -1
            model.native_mix = 3.
            receipt = measure()
            self.assertTrue(all(0 < value < .25 for value in receipt['witness_retained_fractions'].values()))
            self.assertEqual(receipt['off_target_boundary_grazing_count'], 0)
            self.assertGreater(receipt['off_target_act_max'], 3.)
            self.assertRegex(receipt['off_target_peak_at'], r'aquifer_wells .*tool_obs\[\d+\] token \d+')
            model.fault = early
            receipt = measure()
            self.assertGreater(receipt['off_target_act_max'], 3.)
            self.assertRegex(receipt['off_target_peak_at'], r'recv on .*orient\[\d+\] token \d+')
            model.drop_witness = True
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(RuntimeError, 'kiln_batches/one_read: missing parent ambiguity witness'):
                    with compiler._report_replay_failure(Path(tmp), 'v5c', {}):
                        measure()
                report = json.loads((Path(tmp) / 'xray_summary.json').read_text())
                self.assertEqual(report['rails']['status'], 'failed')
                self.assertIn('v5c: Machine1 kiln_batches/one_read: missing parent', report['rails']['failures'][0])
            model.drop_cache = True
            with self.assertRaisesRegex(machine1.Machine1ReplayError, r'kiln_batches/catalog/describe: Prefill:ToolObs tool_obs tokens \[\d+, \d+\) requires a recurrent cache'):
                measure()

    def test_retention_rejects_erasure_flip_and_missing_parent(self):
        parent = torch.tensor([[[1.]]], dtype=torch.float64)
        decay = torch.tensor([.5], dtype=torch.float64).log()
        for projected, expected in [(0., 0.), (-.125, -.25), (.125, .25)]:
            self.assertAlmostEqual(machine1._retained_fraction(parent, projected * parent, decay), expected)
        with self.assertRaisesRegex(ValueError, 'missing parent'):
            machine1._retained_fraction(torch.zeros_like(parent), parent, decay)

    def test_receiver_queries_all_keys_and_opens_only_written_values(self):
        width = 128
        basis = torch.eye(width)
        modes = ['READ', 'RESULT', 'ABSTAIN', 'WRITE', 'ASK', 'PROBE']
        tokenizer = fixture_tokenizer()
        tokenizer.add_tokens([' PROBE'])
        model = torch.nn.Linear(width, 1)
        def weight(matrix):
            return SimpleNamespace(weight=matrix)
        for key_dim in (2, 6, 20):
            value_dim = 4
            taps = torch.ones(2 * key_dim + value_dim, 1, 2)
            taps[:key_dim, 0, -1] = torch.arange(key_dim, 0, -1)
            taps[:, 0, 0] = -0.3
            qkv = basis[:2 * key_dim + value_dim].clone()
            if key_dim == 6:
                for channel in (1, 2):
                    qkv[key_dim + channel] = (basis[key_dim] + basis[key_dim + channel]) / 2**0.5
            mode_rows = basis[110:116]
            unembedding = dict(zip([18104, 27604, 13732, 37272, 5574, 5140], mode_rows, strict=True))
            unembedding[tokenizer.encode(' PROBE', add_special_tokens=False)[0]] = basis[119]
            z_rows = basis[64:68].clone()
            if key_dim == 6:
                z_rows[1] = z_rows[0]
                z_rows[2] = -.8 * basis[64] + .6 * basis[65] + .3 * basis[66]
            module = SimpleNamespace(num_k_heads=1, head_k_dim=key_dim,
                in_proj_a=weight(basis[70:71]), in_proj_b=weight(basis[71:72]),
                in_proj_z=weight(z_rows), conv1d=weight(taps),
                in_proj_qkv=weight(qkv),
                out_proj=weight(torch.stack([mode_rows[0], mode_rows[4], mode_rows[2], torch.zeros(width)]).T),
                A_log=torch.zeros(1), dt_bias=torch.tensor([-6.]), norm=None)
            layers = [SimpleNamespace(mlp=SimpleNamespace(down_proj=weight(basis))),
                      SimpleNamespace(linear_attn=module, input_layernorm=None)]
            with self.subTest(key_dim=key_dim), patch.object(machine1, '_get_layers', return_value=layers), \
                    patch.object(machine1, '_get_norm_multiplier', side_effect=lambda _, size, *args, **kw: torch.ones(size)), \
                    patch.object(machine1, '_get_unembedding_and_final_norm', return_value=(unembedding, torch.ones(width))):
                nerve = machine1.build_cgs2_deltanet_nerve_vectors(model, tokenizer, 1)
                torch.testing.assert_close(nerve['mode_rows']['PROBE'], mode_rows[modes.index('PROBE')])
                channels = list(range(min(18, key_dim)))
                def active(vector):
                    return (vector.abs() > 1e-6).nonzero().flatten().tolist()
                key_rows = qkv[key_dim:2 * key_dim]
                for name, lane in [('u_desc', 0), ('u_sel', 0), ('u_ambig_tx', 1), ('u_zero_tx', 2)]:
                    self.assertEqual(active(key_rows @ nerve[name]), channels[lane::3])
                self.assertEqual(active(nerve['u_recv'][:key_dim]), channels)
                self.assertEqual(active(z_rows @ nerve['u_recv']), [0, 1, 2])
                self.assertTrue((z_rows[:3] @ nerve['u_recv'] > 0).all())
                if key_dim == 6:
                    def key_at(name, lag):
                        drive = taps[key_dim:2 * key_dim, 0, lag] * (key_rows @ nerve[name])
                        return torch.nn.functional.normalize(torch.nn.functional.silu(drive), dim=0)[None]
                    ambig = key_at('u_ambig_tx', -1)
                    witness = torch.tensor([[1., 0.]])
                    lock = torch.ones(1)
                    parent, _ = step_deltanet_recurrence_state(torch.zeros(1, key_dim, 2), ambig, witness, lock, lock)
                    query = torch.nn.functional.silu(taps[:key_dim, 0, -1] * (qkv[:key_dim] @ nerve['u_recv']))
                    received = (query @ parent[0])[0]
                    self.assertGreater(received.item(), 0.)
                    for name in ('u_sel', 'u_zero_tx'):
                        child = parent
                        for lag in (-1, 0):
                            child_key = key_at(name, lag)
                            child, erased = step_deltanet_recurrence_state(child, child_key, 1 - witness, lock, lock)
                            torch.testing.assert_close(child_key @ child[0], 1 - witness)
                            torch.testing.assert_close(erased[:, 0], torch.zeros(1))
                            torch.testing.assert_close(ambig @ child[0], witness)
                            torch.testing.assert_close((query @ child[0])[0], received)
                    layers[1].post_attention_layernorm = None
                    layers.append(SimpleNamespace(input_layernorm=None, self_attn=SimpleNamespace(
                        q_proj=weight(basis[80:84]), v_proj=weight(basis[84:86]),
                        o_proj=weight(basis[86:88].T), q_norm=weight(torch.ones(2)))))
                    def samples(axis):
                        return 20 * basis[axis].repeat(8, 1)
                    rows = ([samples(axis) for axis in range(4)], samples(4), samples(5), samples(6), samples(7), basis[91:92])
                    meta = dict(obligations=[dict(expected_mode=mode, bank_name='OrientTrunk',
                        positive_prompt_indices=list(indices), background_prompt_indices=[16])
                        for mode, indices in [('Result', range(8)), ('Read', range(8, 16))]])
                    tensors = {'activations.1': torch.cat([samples(axis) for axis in (8, 9, 10)])}
                    def capture(*args, eye_rows=None, **kwargs):
                        for group in (eye_rows or {}).values():
                            group.append(samples(9)[0])
                        return rows
                    guard_rows = {}
                    with patch.object(machine1, '_capture_machine1_rows', side_effect=capture), \
                            patch.object(machine1, '_extract_top_vocab_basis', return_value=basis[92:93]):
                        manifest = {'banks': {'OrientTrunk': {'1': [dict(w_gate=basis[65:66].tolist())]}}}
                        _, obs, recv, eyelid, metrics = machine1.compile_machine1_cgs2_and_cardinality_organ(
                            meta, tensors, manifest, target_layer=1, model=model, tokenizer=tokenizer, guard_rows=guard_rows)
                    deployed = torch.tensor(recv[0]['w_down'])[:, 0]
                    self.assertLess(abs(deployed[65].item()), 1e-7)
                    self.assertTrue((z_rows[:3] @ deployed > 0).all())
                    self.assertEqual((len(obs), len(recv), len(eyelid)), (4, 1, 1))
                    self.assertEqual(guard_rows[f"negative_rows.OrientTrunk.1.{eyelid[0]['guard_organ']}"].shape[0], 8 + 3)
                    self.assertNotIn('off_target_boundary_grazing_count', metrics)

    def test_receiver_opens_near_opposed_rows_after_projection(self):
        query = torch.tensor([0., 0., 1.])
        gates = torch.tensor([[1., 0., 0.], [-1., .01, 0.]])
        vector = machine1._open_receiver(query, gates, query[None])
        torch.testing.assert_close(vector.norm(), torch.tensor(1.))
        self.assertEqual(vector[2], 0.)
        drives = torch.nn.functional.normalize(gates, dim=1) @ vector
        self.assertGreater(drives.min().item(), 0.)
        torch.testing.assert_close(drives[0], drives[1])
        gates[1] = -gates[0]
        with self.assertRaisesRegex(ValueError, 'feasibility'):
            machine1._open_receiver(query, gates, query[None])

    def test_scaled_bf16_receiver_column_can_lose_z_margin(self):
        rows = torch.tensor([[1., -1., 0.], [-1., 1.0078125, 0.]])
        query = torch.tensor([0., 0., 1.])
        vector = machine1._open_receiver(query, rows, query[None])
        self.assertTrue((rows @ vector > 0.).all())
        collapsed = vector / vector[1]
        self.assertEqual(collapsed.bfloat16()[0], collapsed.bfloat16()[1])
        valid = torch.tensor([1.5078125, 1.5, 0.])
        self.assertGreater(machine1._deployed_z_min(rows, dict(w_down=valid[:, None].tolist())), 0.)
        with self.assertRaisesRegex(machine1.Machine1ReplayError, 'bf16 receiver column 1.*z row 0'):
            machine1._deployed_z_min(rows, dict(w_down=torch.stack((valid, collapsed), dim=1).tolist()))

    def test_observation_grazing_checks_every_competing_class(self):
        names = ['describe', 'one_read', 'zero', 'ambig_cand', 'interior', 'catalog', 'cold']
        rows = torch.eye(len(names)).split(1)
        gates = torch.full((5, len(names)), -8.)
        locations = {name: [name] for name in names}
        def score():
            entries = [dict(w_gate=[gate.tolist()] * 2, w_up=[[1.] * len(names)] * 2) for gate in gates]
            return machine1._off_target_scores(rows[:4], rows[6], rows[4], rows[5], entries[:4], entries[4:], locations, torch.float32)
        self.assertEqual(score()['off_target_boundary_grazing_count'], 0)
        for own, gate in enumerate([*names[:4], 'recv']):
            for other, label in enumerate(names):
                checked = (gate == 'recv' and label == 'cold') or (gate != 'recv' and label not in (gate, 'cold'))
                with self.subTest(gate=gate, label=label):
                    gates[own, other] = -3.
                    report = score()
                    self.assertEqual(report['off_target_boundary_grazing_count'], int(checked))
                    self.assertEqual(report['first_grazing_at'], f'{gate} on {label}' if checked else None)
                    gates[own, other] = 4.
                    self.assertEqual(score()['off_target_act_max'] > .02, checked)
                    gates[own, other] = -8.

    def test_publication_gates_and_optional_legacy_control(self):
        tokenizer = fixture_tokenizer()
        spec = dict(promote_token_id=2, suppress_token_ids=[3], fork_token_offset=1, min_span_tokens=4)
        plan = dict(schema_version='portia-sql-circuit-plan-v1', ribbon_bridge={}, target_layer=1, aux_layer=0,
                    scale_tier='2b', orient_router=dict(min_guard_margin=1.75), payload_diodes=dict(result_array_open_diode=spec))
        meta = dict(model_family=compiler.MODELS['2b'], checkpoint_revision='test-rev', lowered_circuit_plan=plan,
                    _opened_sidecar_bytes_sha256='test-sidecar', _opened_capture_bytes_sha256='test-snapshot',
                    obligations=[dict(layer=1, bank_name='OrientTrunk', obligation_id='R0')], widened_slots=8,
                    row_trajectory_ids=[world for world in range(12) for _ in range(4)],
                    capture_row_token_ids=[1, 2, 4, 5, 1, 3, 4, 5] * 6, capture_row_banks=['ModePayload:Result'] * 48,
                    nonempty_result_pos2_indices=list(range(1, 48, 8)), empty_result_pos2_indices=list(range(5, 48, 8)))
        tensors = {f'{name}.{layer}': torch.zeros(48, 2) for name in ('activations', 'residuals') for layer in (0, 1)}
        guard = dict(dtype='bfloat16', total_columns_checked=2, unhooked_forward_verified=True, recursive_hook_count_after=0)
        for legacy, failure in ((False, 'held-out router gate_min'), (False, 'held-out router bf16_all_columns_gate_min'),
                                (False, 'missing held-out router positives'), (False, 'interior activation nonfinite'), (False, 'nonfinite bf16 guard metric'),
                                (True, None), (False, 'nonzero off-target boundary grazing'), (False, 'requires a recurrent cache'),
                                (False, 'no token covers observation close'), (False, 'observation-to-assistant')):
            final_rung = {'nonzero off-target boundary grazing': 'v5c', 'requires a recurrent cache': 'v5b',
                          'observation-to-assistant': 'v5b', 'no token covers observation close': 'v5b'}.get(failure, 'v5a')
            full = dict(base_intermediate_size=4, banks={'OrientTrunk': {'1': [dict(slot_lo=4, slot_hi=6)]}})
            interior = float('nan') if failure == 'interior activation nonfinite' else 0
            bank_max = float('inf') if failure == 'nonfinite bf16 guard metric' else 0
            guard['banks'] = {'OrientTrunk': {'1': dict(all_rows=dict(bf16_write_l2_max=bank_max))}}
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
                output = Path(directory)
                capture = output / 'capture.json'
                capture.write_text('{}')
                argv = ['compile', '--tag', '2b', '--out-root', directory, '--captures', str(capture), '--only-rungs', final_rung]
                stack.enter_context(patch.object(sys, 'argv', argv + (['--include-legacy-json-controls'] if legacy else [])))
                stack.enter_context(patch('transformers.utils.cached_file', return_value=output / 'test-rev/config.json'))
                def stub(name, **kwargs):
                    return stack.enter_context(patch.object(compiler, name, **kwargs))

                wrapped = dict(schema_version='portia-circuit-plan-v2', sidecar_bytes_sha256='a' * 64,
                               domain=dict(domain='sql', legacy_sql_plan=plan), sidecar_bindings=[
                                   dict(sidecar_rel_path='other/acts.st', raw_safetensors_sha256='b' * 64),
                                   dict(sidecar_rel_path='acts.st', raw_safetensors_sha256='a' * 64)])
                stub('load_capture_bundle', return_value=(dict(meta, lowered_circuit_plan=wrapped,
                     _opened_sidecar_bytes_sha256='a' * 64, _opened_sidecar_path=str(output / 'acts.st')), tensors))
                stub('load_qwen_for_mech_interp', return_value=(object(), tokenizer, output))
                stub('calibration_audit', return_value=(dict(name='abstain', promote_token_id=7), {'abstain': dict(decoded_starter='x')}))
                stub('evaluate_existing_cartridge_on_split')
                cv_pairs = dict(status='fit_only', total_pairs=12, used_pairs=6)
                all_pairs = dict(status='full_corpus', total_pairs=12, used_pairs=12)
                pos = dict(count=0 if failure == 'missing held-out router positives' else 1,
                           gate_min=-8.96 if failure == 'held-out router gate_min' else 1.75,
                           bf16_all_columns_gate_min=1.5 if failure == 'held-out router bf16_all_columns_gate_min' else 1.75)
                cv_diag = dict(R0=dict(bank='OrientTrunk', guard_pos=pos))
                stub('compile_fisher_cartridge_from_captures', side_effect=[dict(manifest={}, diagnostics=cv_diag,
                     sibling_pair_whitening=cv_pairs), dict(sibling_pair_whitening=all_pairs,
                    manifest=full, guard_inputs={}, bf16_guard_receipt=guard, coaxial_l15_metrics=dict(aux=dict(bg_max_act=0.01)))] * 2)
                if final_rung != 'v5a':
                    obs, recv, eye, key, read = ([dict(w_gate=[[value]])] for value in range(5))
                    machine1 = stub('compile_machine1_cgs2_and_cardinality_organ', return_value=('0', obs, recv, eye,
                         dict(upstream_layer=0, mem_heads=[0], final_gqa_eyelid_active=True)))
                    machine2 = stub('compile_machine2_nope_relational_join_bus', return_value=('0', key, read,
                         dict(off_target_boundary_grazing_count=0, off_target_read_act_max=0.0)))
                    stub('_sync_manifest_guard_header', side_effect=[guard | dict(total_columns_checked=n) for n in (5, 7)])
                    def recapture(model, tokenizer, manifest, layer, obs_gates, receiver, eyelid, heads):
                        self.assertIs(obs_gates[0], manifest['banks']['Prefill:ToolObs']['0'][0])
                        self.assertIs(receiver[0], manifest['banks']['OrientTrunk']['0'][0])
                        self.assertIs(eyelid[0], manifest['banks']['OrientTrunk']['1'][-1])
                        self.assertEqual(heads, [0])
                        if failure in ('no token covers observation close', 'observation-to-assistant'):
                            from mech_interp.sql_organs.machine1_deltanet_eyelid import _token_schedule, TURN_OPEN_PREFILL
                            history = '<|im_start|>user\nRead.<|im_end|>\n' + wire.sql_turn('READ', 'Read.', 'SELECT 1') + wire.tool_response('sample')
                            if failure == 'no token covers observation close':
                                tokens, edges = wire.encoded_offsets(tokenizer, wire.tool_response('sample'))
                                def offsets(tok, text):
                                    return ((tokens, [(0, 0)] * len(edges)) if text == wire.tool_response('sample')
                                            else wire.encoded_offsets(tok, text))
                                with patch('mech_interp.sql_organs.machine1_deltanet_eyelid.encoded_offsets', side_effect=offsets):
                                    _token_schedule(tokenizer, history, fixture='aquifer_wells/child')
                            tokenizer.add_tokens(['\n<|im_start|>assistant'])
                            _token_schedule(tokenizer, history + TURN_OPEN_PREFILL, fixture='aquifer_wells/child')
                        if failure == 'requires a recurrent cache':
                            class NoCache(torch.nn.Embedding):
                                def forward(self, input_ids, **kwargs):
                                    return SimpleNamespace(logits=super().forward(input_ids))
                            from mech_interp.sql_organs.machine1_deltanet_eyelid import _cached_replay, _Span
                            _cached_replay(NoCache(2, 2), SimpleNamespace(mount=lambda bank: None), manifest, [0, 1],
                                           [_Span('Prefill:ToolObs', 'tool_obs', 0, 2, 0, 0, 2)], fixture='aquifer_wells/zero_read')
                        has_bus = 'ModePayload:Read' in manifest['banks']
                        return dict(off_target_boundary_grazing_count=int(has_bus), off_target_act_max=0.,
                                    witness_retained_fractions=self.passing_fractions())
                    replay = stub('recapture_machine1_grazing', side_effect=recapture)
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
                report = json.loads((output / f'gate1_{final_rung}_2b/xray_summary.json').read_text())
                if failure in ('no token covers observation close', 'observation-to-assistant'):
                    self.assertEqual(report['rails']['status'], 'failed')
                    expected = (r'Prefill:ToolObs tool_obs\[5\].*token_id=\d+ offsets=\(\d+, \d+\)' if failure == 'observation-to-assistant'
                                else r'no token covers observation close at tool_obs\[5\] at character offset \d+')
                    self.assertRegex(report['rails']['failures'][0], '^v5b: aquifer_wells/child: ' + expected)
                    self.assertFalse((output / 'cartridges_v5b/portia_v5b_unified_cartridge_2b_base.json').exists())
                    continue
                if failure == 'requires a recurrent cache':
                    self.assertEqual(report['rails'], dict(status='failed', failures=[
                        'v5b: aquifer_wells/zero_read: Prefill:ToolObs tool_obs tokens [0, 2) requires a recurrent cache']))
                    self.assertFalse((output / 'cartridges_v5b/portia_v5b_unified_cartridge_2b_base.json').exists())
                    continue
                self.assertEqual(report['sibling_pair_whitening'], dict(core_cv=cv_pairs, full_corpus=all_pairs))
                if final_rung == 'v5c':
                    self.assertEqual(replay.call_count, 2)
                    for machine in (machine1, machine2):
                        self.assertEqual(machine.call_args.kwargs['target_layer'], plan['target_layer'])
                    self.assertEqual(report['rails']['grazing_by_machine'], dict(machine1=1, machine2=0))
                    self.assertTrue((output / 'cartridges_v5b/portia_v5b_unified_cartridge_2b_base.json').is_file())
                self.assertEqual(report['shadowing']['probes'], ['Inf', '-Inf'])
                self.assertEqual(report['rails']['max_compiled_interior_act'], 'NaN' if interior != 0 else 0)
                published = output / f'cartridges_{final_rung}/portia_{final_rung}_unified_cartridge_2b_base.json'
                self.assertEqual(published.exists(), failure is None)

    @staticmethod
    def passing_fractions():
        return {f'{schema[0]}/{child}': .25 for schema in wire.CAL_JOIN_SYNTH_SCHEMAS for child in ('one_read', 'zero_read')}

    def test_deployment_rails(self):
        manifest = {'banks': {'OrientTrunk': {'22': [dict(slot_lo=10, slot_hi=12)]}}}
        guard = dict(dtype='bfloat16', total_columns_checked=2, unhooked_forward_verified=True, recursive_hook_count_after=0,
                     banks={'OrientTrunk': {'22': dict(all_rows=dict(bf16_write_l2_max=0.1))}})
        machines = dict(machine1=dict(final_gqa_eyelid_active=True, off_target_boundary_grazing_count=0,
                                      off_target_act_max=.019, witness_retained_fractions=self.passing_fractions()))
        def assess(*, interior=0.019, aux=0.019, receipt=guard, metrics=machines):
            return rails.assess_rails(manifest, receipt, {} if aux is None else {'R0': {'bg_max_act': aux}},
                                      dict(max_compiled_interior_act=interior), metrics,
                                      plan={}, obligations=[dict(bank_name='OrientTrunk', obligation_id='R0')],
                                      core_cv=dict(R0=dict(bank='OrientTrunk', guard_pos=dict(
                                          count=1, gate_min=1.5, bf16_all_columns_gate_min=1.5))))

        self.assertEqual(assess()['status'], 'passed')
        silence = dict(max_compiled_interior_act=0., rows=[dict(id='ModePayload:Abstain[pos=0_MISSING]',
                            bank='ModePayload:Abstain', status='uncompiled_gap')])
        result = rails.assess_rails(manifest, guard, {'aux': dict(bg_max_act=0.)}, silence, {})
        self.assertEqual(result['status'], 'failed')
        self.assertIn('ModePayload:Abstain[pos=0_MISSING]', result['failures'][0])
        for change in (dict(off_target_act_max=.02), dict(witness_retained_fractions={}),
                       *(dict(witness_retained_fractions=self.passing_fractions() | {'loom_beams/one_read': bad})
                         for bad in (-1, .249, float('nan'), float('inf')))):
            self.assertEqual(assess(metrics={'machine1': machines['machine1'] | change})['status'], 'failed')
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

    def test_fresh_plan_freezes_new_recipe_only_on_compatible_capture(self):
        digest = 'ab' * 32
        original = dict(schema_version='portia-sql-circuit-plan-v1', scale_tier='mid2b',
                        d_model=2048, target_layer=22, aux_layer=15, ribbon_bridge={'wires': []})
        fresh = dict(original, ribbon_bridge={'wires': ['new']})
        meta = dict(lowered_circuit_plan=original, _opened_sidecar_bytes_sha256=digest)
        def emit(args, **_):
            Path(args[-1]).write_text(json.dumps(emitted))
        with tempfile.TemporaryDirectory() as tmp, patch.object(rails, 'resolve_portia_cli_binary', return_value='cli'), \
                patch.object(rails.subprocess, 'run', side_effect=emit):
            root = Path(tmp)
            for index, (emitted, capture_meta, error) in enumerate([
                (fresh, meta, None),
                (dict(fresh, activations_safetensors_sha256=digest.upper()), meta, None),
                (fresh, dict(lowered_circuit_plan=dict(original, activations_safetensors_sha256=digest)), None),
                (fresh, dict(lowered_circuit_plan=original), 'verified'),
                (dict(fresh, activations_safetensors_sha256='00' * 32), meta, 'SHA-256'),
                (dict(fresh, schema_version='unknown'), meta, 'schema_version'),
                *((dict(fresh, **{key: val}), meta, key) for key, val in
                  [('scale_tier', 'sub1b'), ('d_model', 1024), ('target_layer', 30), ('aux_layer', None)]),
            ]):
                output = root / f'frozen{index}.json'
                with self.subTest(case=index):
                    if error:
                        with self.assertRaisesRegex(ValueError, error):
                            rails.freeze_plan('fresh', root / 'capture.json', capture_meta, output)
                        self.assertFalse(output.exists())
                    else:
                        frozen = rails.freeze_plan('fresh', root / 'capture.json', capture_meta, output)
                        self.assertEqual(frozen, dict(fresh, activations_safetensors_sha256=digest))
                        self.assertEqual(rails._unwrap_sql_circuit_plan(json.loads(output.read_bytes())), frozen)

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
