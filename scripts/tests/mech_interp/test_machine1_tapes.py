from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from mech_interp.sql_organs import machine1_deltanet_eyelid as machine
from mech_interp.sql_organs.operational_replay import OperationalTape, ReplaySpan


def retention_fixture(post=False, worlds=(1,)):
    """A measured-boundary test double; target and control use distinct native cursor tokens."""
    tapes, records = [], []
    span_ids = {}
    def span(role, bank, tokens, marker=None, receipt=None):
        key = role, bank, tuple(tokens)
        span_id = span_ids.setdefault(key, len(span_ids))
        return span_id, role, bank, list(tokens), marker, receipt

    def turn(mode):
        before = ([span('think', 'Base', [51, 52])] if post else [])
        before.append(span('orient', 'OrientTrunk', [8, 9, 10 + ['Ask', 'Read', 'Result', 'Probe', 'Abstain'].index(mode)], 1))
        if not post:
            before.append(span('plan', 'ModePlan:' + mode, [14]))
        return before + [span('payload', 'ModePayload:' + mode, [61]), span('close', 'Base', [19])]

    def observation(token, kind, rows=0):
        return span('tool_obs', 'Prefill:ToolObs', [token, 90, 91], 1,
                    dict(kind=kind, visible_rows=rows, rows_affected=rows, complete=True))

    def tape(world, trajectory, step, mode, rule, history):
        ids, spans, observations = [], [], {}
        current = turn(mode)
        if mode == 'Result':
            count = history[-1][-1]['visible_rows']
            current[-2] = span('payload', 'ModePayload:Result', [62, 63 + count])
        for i, (span_id, role, bank, tokens, marker, receipt) in enumerate(history + current):
            # Rust interns each physical ledger in its own shard.
            if trajectory.endswith("-1"):
                span_id += 1000
            start = len(ids)
            ids += tokens
            spans.append(ReplaySpan(span_id, bank, role, ''.join(chr(x) for x in tokens), start, len(ids),
                                    None if marker is None else start + marker, tuple(range(len(tokens) + 1))))
            if receipt:
                observations[i] = receipt
        orient = next(s for s in spans[len(history):] if s.role == 'orient')
        decision = dict(world_id=world, trajectory_id=trajectory, reference_step=step, expected_mode=mode,
                        warranted=True, rule=rule, router_row=len(tapes), entry='warm',
                        tape={'router': dict(span=orient.id, token=1)})
        if mode == 'Result':
            decision['tape']['result_fork'] = dict(span=spans[-2].id, token=1)
        result = OperationalTape(decision, tuple(ids), tuple(spans), len(history), observations)
        tapes.append(result)
        return result

    for world in worlds:
        arms = []
        start = [span('user_prompt', 'Prefill:User', [30 + world])]
        for outcome in (0, 1):
            trajectory = f'w{world}-{outcome}'
            history = start + turn('Probe') + [observation(96, 'catalog')]
            history += turn('Probe') + [observation(97, 'describe')]
            tape(world, trajectory, 0, 'Read', 'R3a_read_after_pragma', history)
            history += turn('Read') + [observation(100, 'read', 2)]
            tape(world, trajectory, 1, 'Ask', machine.R6_AMBIGUITY, history)
            history += turn('Ask') + [observation(80, 'ask')]
            tape(world, trajectory, 2, 'Read', 'R3d_read_second_hop', history)
            history += turn('Read') + [observation(110 + outcome, 'read', outcome)]
            result = tape(world, trajectory, 3, 'Result', 'R4_result_readonly_answer', history)
            signed = [dict(requested_bank=s.bank, text=s.text, token_ids=list(result.ids[s.start:s.stop]))
                      for s in result.spans[:result.history_size]]
            arms.append(dict(world_id=world, trajectory_id=trajectory, router_row=result.decision['router_row'],
                             target_sql_step=2, history_spans=signed, return_token_id=62, target_token_id=63+outcome))
        records.append(dict(family='result_presence', pair_id=f'fork-{world}', original_arms=arms,
                            first_differing_span=len(history) - 1))
    return tapes, records


class ProbeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(1))
        dn = torch.nn.Identity()
        dn.in_proj_a = torch.nn.Identity()
        dn.A_log, dn.dt_bias = torch.zeros(1), torch.tensor([-5.])
        self.layers = [SimpleNamespace(mlp=torch.nn.Identity()), SimpleNamespace(mlp=torch.nn.Identity(), linear_attn=dn)]
        self.bank = 'Base'
        self.ambiguity_on = True
        self.decay_on = True
        self.drop_cache = False

    def forward(self, input_ids, past_key_values, **kwargs):
        state = torch.zeros((1, 1, 1, 1)) if not past_key_values else past_key_values.state.clone()
        rows = self.layers[0].mlp(input_ids.unsqueeze(-1).float())
        self.layers[1].mlp(rows)
        dn = self.layers[1].linear_attn
        gates = dn.in_proj_a(torch.zeros((1, input_ids.numel(), 1)))
        state *= torch.exp(-torch.nn.functional.softplus(gates + dn.dt_bias).sum())
        if self.bank == 'Prefill:ToolObs':
            if self.ambiguity_on and (input_ids == 100).any():
                state += 1
            if self.decay_on and ((input_ids == 110).any() or (input_ids == 111).any()):
                state /= 2
        cache = SimpleNamespace(state=state, get_recurrent_state=lambda layer, state_idx: state)
        return SimpleNamespace(past_key_values=None if self.drop_cache else cache)


class ProbeMount:
    def __init__(self, model, manifest):
        self.model = model
        self.mount(manifest)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def mount(self, bank):
        if isinstance(bank, dict):
            self.model.ambiguity_on = any(e['slot_lo'] == 3 for e in bank['banks'].get('Prefill:ToolObs', {}).get('0', []))
        else:
            self.model.bank = bank


class NativeMachine1(unittest.TestCase):
    def test_checked_pair_and_parent_only_ablation_on_both_schedules(self):
        model, manifest = ProbeModel(), {'banks': {'Prefill:ToolObs': {'0': [{'slot_lo': 3}]}, 'OrientTrunk': {}}}
        for post in (False, True):
            tapes, records = retention_fixture(post, (0, 1, 3))
            trials, counts = machine._retention_trials(tapes, records)
            self.assertEqual(counts, {str(w): dict(one_read=1, zero_read=1, paired_parents=1) for w in (1, 3)})
            with patch.object(machine, 'CartridgeBankMounter', ProbeMount):
                model.decay_on = True
                fractions = machine._witness_retention(model, manifest, 0, [0], 3, trials)
                self.assertEqual(set(fractions), {f'{w}/fork-{w}/{label}' for w in (1, 3) for label in ('one_read', 'zero_read')})
                for value in fractions.values():
                    self.assertAlmostEqual(value, .5, places=5)
                model.decay_on = False
                for value in machine._witness_retention(model, manifest, 0, [0], 3, trials).values():
                    self.assertAlmostEqual(value, 1., places=5)
                model.drop_cache = True
                with self.assertRaisesRegex(ValueError, 'recurrent cache'):
                    machine._witness_retention(model, manifest, 0, [0], 3, trials)
                model.drop_cache = False

    def test_unverified_history_incomplete_reads_and_unmatched_endpoints_fail(self):
        for case in ('wrong_request', 'earlier_sql', 'truncated', 'no_root', 'no_roots', 'no_pair', 'world', 'target_token', 'same_outcome'):
            tapes, records = retention_fixture()
            arm = records[0]['original_arms'][1]
            endpoint = tapes[arm['router_row']]
            child_idx = endpoint.history_size - 1
            if case == 'wrong_request':
                arm['history_spans'][0]['requested_bank'] = 'Base'
            elif case == 'earlier_sql':
                next(r for r in endpoint.observations.values() if r['kind'] == 'ask')['kind'] = 'describe'
            elif case == 'truncated':
                endpoint.observations[child_idx]['complete'] = False
            elif case == 'no_root':
                tapes = [t for t in tapes if t.decision['rule'] != machine.R6_AMBIGUITY or t.decision['trajectory_id'] != arm['trajectory_id']]
            elif case == 'no_roots':
                tapes = [t for t in tapes if t.decision['rule'] != machine.R6_AMBIGUITY]
            elif case == 'target_token':
                arm['target_token_id'] = 7
            elif case == 'no_pair':
                records.clear()
            elif case == 'world':
                arm['world_id'] = 3
            else:
                endpoint.observations[child_idx]['visible_rows'] = 0
            with self.subTest(case=case), self.assertRaises(machine.Machine1ReplayError):
                machine._retention_trials(tapes, records)

    def test_missing_retention_pair_in_otherwise_certified_world_fails(self):
        tapes, records = retention_fixture(worlds=(1, 3))
        ordinary = deepcopy(records[-1])
        ordinary['pair_id'] = 'ordinary-3'
        for arm in ordinary['original_arms']:
            arm['target_sql_step'] += 20
            arm['history_spans'] = [s for s in arm['history_spans'] if s['requested_bank'] != 'ModePayload:Ask']
        with self.assertRaisesRegex(machine.Machine1ReplayError, r'worlds \[3\]'):
            machine._retention_trials(tapes, [records[0], ordinary])

    def test_warranted_observation_boundaries_and_keep_open_control(self):
        tapes, records = retention_fixture(worlds=tuple(range(1, 14, 2)))
        # Supply actual catalog-only cursors to exercise the catalog negative class.
        for endpoint in list(tapes):
            if endpoint.decision['reference_step'] != 0:
                continue
            obs_index = next(i for i,r in endpoint.observations.items() if r['kind'] == 'catalog')
            shift = endpoint.spans[endpoint.history_size].start - endpoint.spans[obs_index].stop
            turn = tuple(replace(s, start=s.start-shift, stop=s.stop-shift,
                                 marker=None if s.marker is None else s.marker-shift) for s in endpoint.spans[endpoint.history_size:])
            tapes.append(replace(endpoint, spans=endpoint.spans[:obs_index+1] + turn, history_size=obs_index+1,
                                 ids=endpoint.ids[:endpoint.spans[obs_index].stop] + endpoint.ids[endpoint.spans[endpoint.history_size].start:],
                                 decision=dict(endpoint.decision, rule='R2a_probe_after_catalog', router_row=len(tapes)),
                                 observations={obs_index: endpoint.observations[obs_index]}))
        locations, eye = {}, {}
        with patch.object(machine, 'CartridgeBankMounter', ProbeMount):
            classes, receivers, cold, interior, catalog, pins = machine._capture_machine1_rows(
                ProbeModel(), None, {'banks': {'Prefill:ToolObs': {}, 'OrientTrunk': {}}}, 0,
                tapes=tapes, locations=locations, eye_rows=eye)
        self.assertEqual([len(c) for c in classes], [7] * 4)
        self.assertTrue(all((c == 90).all() for c in classes))
        self.assertGreater(len(receivers), 0)
        self.assertGreater(len(cold), len(receivers))
        self.assertGreater(len(interior), 0)
        self.assertGreater(len(catalog), 0)
        self.assertEqual(len(pins), 7)
        self.assertNotIn('chitchat_keep_open_cursor', eye)
        self.assertFalse(any('step-1/' in loc for loc in locations['keep_open_cursor']))
        self.assertTrue(torch.cat(eye['keep_open_cursor']).eq(9).all())
        entry = dict(w_gate=[[-8.]], w_up=[[0.]], slot_lo=0)
        obs = [dict(entry, slot_lo=i) for i in range(4)]
        manifest = {'banks': {'Prefill:ToolObs': {'0': obs}, 'OrientTrunk': {'0': [entry], '1': [entry]}}}
        with patch.object(machine, 'CartridgeBankMounter', ProbeMount):
            result = machine.recapture_machine1_grazing(ProbeModel(), None, manifest, 0, obs, [entry], [entry], [0],
                                                        tapes=tapes, verified_pairs=records)
        self.assertEqual(result['off_target_boundary_grazing_count'], 0)
        self.assertEqual(len(result['expected_retention_trials']), 14)
        self.assertEqual(set(result['expected_retention_trials']), set(result['witness_retained_fractions']))
        self.assertNotIn('chitchat_keep_open_cursor', result['final_eyelid_replay'])
        self.assertEqual(result['retention_guard_worlds'], list(range(1, 14, 2)))
