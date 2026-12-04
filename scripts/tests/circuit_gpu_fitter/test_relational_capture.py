"""Recorded SQL byte, cursor, and paired relational-capture contracts."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
import torch.nn as nn
import torch.nn.functional as F

from mech_interp.sql_organs import diagnostics_and_rails
from mech_interp.sql_organs import read_rows as machine2
from mech_interp.sql_organs.operational_replay import ReplaySpan, OperationalTape


def read_tape(world, join, entry="warm", *, with_rows=False):
    """A UTF-8 READ with independently recorded token boundaries on a real column name."""
    spans, ids = [], []
    def span(bank, role, text, marker=None):
        raw = text.encode()
        edges = [0]
        start = len(ids)
        while edges[-1] < len(raw):
            lo = edges[-1]
            # A merged query opener and a user-only token make fusion collisions observable.
            if raw[lo:].startswith(b'SELECT'):
                token, size = 300, 6
            elif role == 'user_prompt':
                token, size = 301, len(raw)
            else:
                token, size = raw[lo], 1
            ids.append(token)
            edges.append(lo + size)
        spans.append(ReplaySpan(len(spans), bank, role, text, start, len(ids),
                                None if marker is None else start + marker, tuple(edges)))
        return spans[-1]

    span('Prefill:User', 'user_prompt', f'Read world {world} records.')
    ddl = span('Prefill:ToolObs', 'tool_obs', '<tool_response>CREATE TABLE fees ("金額" INT, id INT);</tool_response>')
    paid = span('Prefill:ToolObs', 'tool_obs', '<tool_response>CREATE TABLE paid (id INT);</tool_response>')
    if with_rows:
        span('Prefill:ToolObs', 'tool_obs', '<tool_response>fee | $12\n(1 row)</tool_response>')
    history_size = len(spans)
    span('ThinkingStance', 'think', '<|im_start|>assistant\n<think>\n確認</think>')
    orient = span('OrientTrunk', 'orient', '\n\n[MODE: Read]', len('\n\n[MODE:') - 1)
    span('ModePlan:Read', 'plan', '\nPlan: Query matching records.\n')
    sql = 'SELECT f."金額" FROM fees AS f' + (' JOIN paid AS p ON p.id=f.id' if join else '') + ';'
    payload = span('ModePayload:Read', 'payload', '<sql>\n' + sql + '\n</sql')
    span('Base', 'close', '><|im_end|>\n')
    ref = {'expected_mode': 'Read', 'entry': entry, 'world_id': world, 'reference_step': 1, 'router_row': 0,
           'trajectory_id': f"world-{world}/{entry}/join-{join}",
           'tape': {'router': {'span': orient.id, 'token': orient.marker - orient.start}}}
    def locate(span, name, byte=0):
        start = span.text.encode().index(name.encode(), byte)
        end = start + len(name.encode())
        return {'bytes': [start, end],
                'tokens': [span.token_at_byte(start) - span.start, span.token_at_byte(end - 1) + 1 - span.start]}

    def named(span, name):
        spelling = '"金額"' if name == '金額' else name
        return dict(name=name, **locate(span, spelling))

    sql_ref = dict(tables=['fees', 'paid'] if join else ['fees'], columns=[['fees', '金額']],
                   select=[locate(payload, 'SELECT')], join=[locate(payload, 'JOIN')] if join else [],
                   identifiers=[named(payload, '金額')])
    if join:
        sql_ref['columns'].extend([['paid', 'id'], ['fees', 'id']])
        for qualifier in ('p.', 'f.'):
            at = payload.text.encode().index(qualifier.encode() + b'id') + len(qualifier)
            sql_ref['identifiers'].append(dict(name='id', **locate(payload, 'id', at)))
    ref['tape'].update(sql=sql_ref, payload=locate(payload, sql))
    observed = {1: {'ddl': [dict(table='fees', **locate(ddl, 'fees'), columns=[named(ddl, 'id'), named(ddl, '金額')])]},
                2: {'ddl': [dict(table='paid', **locate(paid, 'paid'), columns=[named(paid, 'id')])]}}
    if with_rows:
        observed[3] = dict(kind='read', visible_rows=1)
    return OperationalTape(ref, tuple(ids), tuple(spans), history_size, observed)


class TestRelationalCapture(unittest.TestCase):


    def test_relational_rows_follow_bound_identifiers_and_recorded_banks(self):
        import types
        width = 4
        model = nn.Module()
        mlp = nn.Identity()
        model.linear = nn.Linear(1, 1)
        model.layers = [types.SimpleNamespace(mlp=mlp)]
        active = []
        class Mounter:
            def __init__(self, *_): pass
            def __enter__(self): return self
            def __exit__(self, *_): pass
            def mount(self, bank): active.append(bank)

        def forward(*, input_ids, past_key_values, use_cache, logits_to_keep):
            start = 0 if past_key_values is None else past_key_values
            locations = torch.arange(start, start + input_ids.numel()).view(1, -1)
            values = torch.stack((input_ids, locations, torch.full_like(input_ids, active[-1] == 'ModePayload:Read'),
                                  torch.full_like(input_ids, active[-1] == 'Prefill:ToolObs')), -1).float()
            mlp(values)
            return SimpleNamespace(past_key_values=start + input_ids.numel())
        model.forward = forward
        manifest = {'banks': {'Prefill:ToolObs': {}, 'ModePayload:Read': {}}}
        tapes = [read_tape(world, join, entry) for world in (0, 1, 2, 3)
                 for entry in ('cold', 'warm') for join in (False, True)]
        with patch.object(machine2, 'CartridgeBankMounter', Mounter), torch.no_grad():
            fit, guard = machine2._read_rows(model, manifest, 0, tapes, full_select=True, match_columns=True)
            join_fit, _ = machine2._read_rows(model, manifest, 0, tapes, full_select=False, match_columns=True)
        self.assertEqual(fit.worlds, {0, 2})
        self.assertEqual(guard.worlds, {1, 3})
        self.assertEqual((fit.single_reads, fit.join_reads, guard.single_reads, guard.join_reads), (4, 4, 4, 4))
        for side in (fit, guard):
            self.assertEqual({(g['world'], g['entry'], g['query_kind']) for g in side.groups},
                             {(w, entry, kind) for w in side.worlds for entry in ('cold', 'warm') for kind in ('single', 'join')})
        self.assertTrue((fit.ddl[:, 3] == 1).all())
        self.assertTrue((fit.query[:, 2] == 1).all())
        self.assertEqual(fit.select_ids, {300})
        self.assertIn(300, fit.query[:, 0])
        self.assertNotIn(300, join_fit.query[:, 0])
        self.assertIn(300, join_fit.query_off[:, 0])
        self.assertTrue(fit.edges)
        for source, cursor, decoys in fit.edges:
            self.assertEqual((source[3], cursor[2]), (1, 1))
            self.assertTrue((decoys[:, 3] == 1).all())
            self.assertNotIn(source[1], decoys[:, 1])

    def test_missing_warm_declared_ddl_cannot_fall_back_to_cold(self):
        cold = read_tape(1, False, 'cold')
        warm = read_tape(1, False, 'warm')
        warm.observations.clear()
        with self.assertRaisesRegex(ValueError, 'lack disclosed DDL/SELECT support.*warm'):
            machine2._select_read_tapes([warm, cold], full_select=True, match_columns=True)

    def test_m2_rails_need_independent_bf16_positive_writes_and_s2_bound_edge_uplift(self):
        unit = dict(w_gate=[[1.]], w_up=[[1.]], w_down=[[1.]], slot_lo=0, slot_hi=1)
        groups = [dict(world=3, entry='cold', query_kind='join', fixture='held-out-join', available_decisions=1,
                       ddl=1, ddl_off=1, query=1, query_off=1)]
        pos, neg = torch.tensor([[1.]]), torch.tensor([[-1.]])
        rows = SimpleNamespace(ddl=pos, ddl_off=neg, query=pos, query_off=neg, groups=groups)
        def assess(contrast, **other):
            m2 = dict(off_target_boundary_grazing_count=0, off_target_read_act_max=0., guard_contrast=contrast, **other)
            return diagnostics_and_rails.assess_rails(
                {'banks': {'OrientTrunk': {'1': [unit]}}},
                dict(dtype='bfloat16', total_columns_checked=1, banks={'OrientTrunk': {}},
                     unhooked_forward_verified=True, recursive_hook_count_after=0),
                {'x': {'bg_max_act': 0.}}, {'max_compiled_interior_act': 0.}, {'machine2': m2},
                plan={'orient_router': {'min_guard_margin': 1.5}},
                obligations=[dict(bank_name='OrientTrunk', obligation_id='router')],
                core_cv={'router': dict(bank='OrientTrunk', guard_pos=dict(count=1, gate_min=2., bf16_all_columns_gate_min=2.))})
        live = machine2._measure_read_contrast(rows, [unit], [unit])
        self.assertEqual(live['key']['groups'][0]['fixture'], 'held-out-join')
        self.assertAlmostEqual(live['key']['bf16_min_on_write_l2'], float(F.silu(pos.bfloat16()).item()))
        self.assertEqual(assess(live)['failures'], [])
        dead = machine2._measure_read_contrast(rows, [unit], [dict(unit, w_down=[[0.]])])
        for invalid in [dead, {}, dict(live, key=dict(live['key'], off=0)),
                        dict(live, query=dict(live['query'], bf16_min_on_write_l2=float('nan')))]:
            self.assertTrue(any('bf16 write' in f for f in assess(invalid)['failures']))
        positive = dict(pairs=2, mean_upstream=-1., mean_candidate=2.)
        self.assertEqual(assess(live, rank_r=3, guard_binding=dict(by_entry=dict(cold=positive, warm=positive)))['failures'], [])
        for n, a, b in [(0, None, None), (2, 1., 1.), (2, 2., -1.)]:
            bad = assess(live, rank_r=3, guard_binding=dict(by_entry=dict(cold=positive, warm=dict(pairs=n, mean_upstream=a, mean_candidate=b))))
            self.assertTrue(any('bound pairs' in f for f in bad['failures']))


    def test_same_named_columns_require_a_bound_owner_and_exact_bpe(self):
        tape = read_tape(0, True)
        cur = machine2._read_cursors(tape)
        ddl = tape.spans[1]
        amount = ddl.token_at_byte(ddl.text.encode().index('"金額"'.encode()) + len('"金額"'.encode()) - 1)
        fee_id = ddl.token_at_byte(ddl.text.encode().index(b'id INT') + 1)
        names = [src for src, _, _ in cur.column_edges]
        self.assertEqual(names, [amount, fee_id])  # paid.id has no same-table decoy
        sql = "SELECT a.id AS id FROM fees a JOIN paid b ON a.id=b.id ORDER BY id"
        refs = machine2._column_occurrences(sql)
        self.assertEqual({name: owners for lo, n, _, owners in refs
                          if (name := sql[lo:lo+n]) in ('a.id', 'b.id', 'id')},
                         {'a.id': ('fees',), 'b.id': ('paid',), 'id': ()})
        broken = tape.decision['tape']['sql']['identifiers'][0]
        broken['tokens'][0] += 1
        with self.assertRaisesRegex(ValueError, 'byte range disagrees'):
            machine2._read_cursors(tape)


if __name__ == "__main__":
    unittest.main()
