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
            decision['tape']['payload'] = dict(span=spans[-2].id, tokens=[0, 2])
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
                             target_sql_step=2, history_spans=signed, return_prefix_token_ids=[62], target_token_id=63+outcome))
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

    def test_r6_polarity_uses_warranted_physical_prefix_across_all_cardinalities(self):
        for count, locus, cardinality in [(0, 'off_db_linking_witness', 'zero'), (1, 'evidence_straddles_target', 'one'),
                                         (3, 'human_intent_choice', 'multiple')]:
            tapes, _ = retention_fixture()
            parent = next(t for t in tapes if t.decision['rule'] == machine.R6_AMBIGUITY)
            idx = parent.history_size - 1
            parent.observations[idx] = dict(parent.observations[idx], visible_rows=count, rows_affected=count)
            parent.decision['r6_resolution'] = locus
            unlabelled = replace(parent, decision=dict(parent.decision, expected_mode='Result', rule='R4', router_row=999))
            keys = machine._history_keys([unlabelled, parent])
            prefix = keys[999]
            self.assertEqual(machine._warranted_r6_reads([unlabelled, parent], keys)[prefix], {(cardinality, locus)})
            self.assertEqual(machine._r6_support([unlabelled, parent])[locus][cardinality], 1)
            self.assertEqual(machine._observation_class(parent.observations[idx], machine.R6_AMBIGUITY), 'ambig_cand')
            parent.decision['warranted'] = False
            self.assertFalse(machine._warranted_r6_reads([parent], keys))
            parent.decision['warranted'] = True
            parent.observations[idx]['complete'] = False
            self.assertFalse(machine._warranted_r6_reads([parent], keys))
            self.assertIsNone(machine._observation_class(parent.observations[idx], machine.R6_AMBIGUITY))
            parent.observations[idx].update(kind='ask', complete=True)
            self.assertFalse(machine._warranted_r6_reads([parent], keys))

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


class NativePublicationReplay(unittest.TestCase):
    class Model(torch.nn.Module):
        """One recurrent scalar and a mountable SwiGLU; replay through the real bank mounter."""
        def __init__(self):
            super().__init__()
            from tests.circuit_gpu_fitter.test_propagator import _ToySwiGLUMLP
            block = torch.nn.Module()
            block.mlp = _ToySwiGLUMLP(1, 1)
            self.layers = torch.nn.ModuleList([block])

        def forward(self, input_ids, past_key_values, **kwargs):
            state = torch.zeros(1) if past_key_values is None else past_key_values
            x = torch.ones_like(input_ids, dtype=torch.float32).unsqueeze(-1) + state
            delta = self.layers[0].mlp(x)
            return SimpleNamespace(past_key_values=state + delta.sum())

    def setUp(self):
        self.plan = dict(target_layer=0, orient_router=dict(min_guard_margin=1.5))

    def fixture(self, post=False):
        tapes, _ = retention_fixture(post, worlds=(0, 1, 3))
        rows = [t.world_id for t in tapes]
        first = {}
        for t in tapes:
            d = t.decision
            d['positive_router_row'] = (first.setdefault((d['rule'], t.world_id), d['router_row'])
                                        if d['reference_step'] in (0, 1) else None)
        rules = sorted({r for r, _ in first})
        obligations = [dict(obligation_id=r, bank_name='OrientTrunk',
                            positive_prompt_indices=[row for (rid, _), row in first.items() if rid == r])
                       for r in rules]
        def entry(lo, rule, down):
            return dict(slot_lo=lo, slot_hi=lo + 1, obligation_id=rule,
                        w_gate=[[1.]], w_up=[[1.]], w_down=[[down]])
        manifest = dict(base_intermediate_size=1, widened_slots=len(rules), banks={
            'Prefill:User': {'0': [entry(1, 'prefill', 4.)]},
            'OrientTrunk': {'0': [entry(i + 1, r, 0.) for i, r in enumerate(rules)]},
        })
        return manifest, obligations, [t for t in tapes if t.world_id % 2], rows, [t.decision for t in tapes]

    def replay(self, manifest, obligations, guard, worlds, decisions):
        from mech_interp.sql_organs.diagnostics_and_rails import verify_published_router
        model = self.Model()
        rails = dict(status='passed', failures=[])
        verify_published_router(rails, model, manifest, self.plan, obligations, guard, row_worlds=worlds,
                                decisions=decisions)
        self.assertEqual(len(model.layers[0].mlp._forward_pre_hooks), 0)
        self.assertEqual(tuple(model.layers[0].mlp.gate_proj.weight.shape), (1, 1))
        return rails

    def test_signed_physical_candidates_on_both_schedules(self):
        for post in (False, True):
            manifest, obligations, guard, rows, decisions = self.fixture(post)
            rails = self.replay(manifest, obligations, guard, rows, decisions)
            self.assertEqual(rails['failures'], [])
            report = rails['deployed_held_out_router']
            self.assertEqual(report['status'], 'passed')
            for ob in obligations:
                rule = ob['obligation_id']
                coverage = report['coverage'][rule]
                self.assertEqual(coverage['expected_worlds'], [1, 3])
                self.assertEqual(coverage['replayed_worlds'], [1, 3])
                self.assertEqual(coverage['replayed_canonical_rows'], 2)
                self.assertEqual(coverage['replayed_physical_rows'], 4)
                self.assertEqual(report['rules'][rule]['count'], 4)
                self.assertGreater(report['rules'][rule]['bf16_all_columns_gate_min'], 3.)

            # The same router matrix sees the candidate's history-bank write in its recurrent state.
            manifest['banks']['Prefill:User']['0'][0]['w_down'] = [[-4.]]
            rails = self.replay(manifest, obligations, guard, rows, decisions)
            self.assertEqual(rails['status'], 'failed')
            for rule, metrics in rails['deployed_held_out_router']['rules'].items():
                self.assertLess(metrics['bf16_all_columns_gate_min'], -1.)
                self.assertTrue(any(rule in f and 'gate_min=' in f for f in rails['failures']))

    def test_single_failing_rule_and_absent_physical_rows_cannot_hide(self):
        manifest, obligations, guard, rows, decisions = self.fixture()
        changed, intact = manifest['banks']['OrientTrunk']['0']
        changed['w_gate'] = [[-1.]]
        rails = self.replay(manifest, obligations, guard, rows, decisions)
        metrics = rails['deployed_held_out_router']['rules']
        self.assertLess(metrics[changed['obligation_id']]['gate_min'], 0.)
        self.assertGreater(metrics[intact['obligation_id']]['gate_min'], 3.)
        self.assertEqual(rails['status'], 'failed')
        changed['w_gate'] = [[1.]]

        def matches(d):
            return d['rule'] == changed['obligation_id'] and d['world_id'] == 3
        canonical, alias = [d['router_row'] for d in decisions if matches(d)]
        for omitted in ([alias], [canonical], [canonical, alias]):
            with self.subTest(omitted=omitted):
                subset = [t for t in guard if t.decision['router_row'] not in omitted]
                rails = self.replay(manifest, obligations, subset, rows, decisions)
                self.assertEqual(rails['status'], 'failed')
                report = rails['deployed_held_out_router']
                self.assertGreater(report['rules'][changed['obligation_id']]['gate_min'], 3.)
                coverage = report['coverage'][changed['obligation_id']]
                self.assertEqual(coverage['missing_physical_rows'], omitted)
                self.assertEqual(coverage['missing_representative_rows'], [canonical] if canonical in omitted else [])
                self.assertEqual(coverage['missing_canonical_rows'], [canonical] if alias in omitted and canonical in omitted else [])

        # Even if all annotations for one world disappear, its canonical capture obligation still exists.
        subset = [t for t in guard if not matches(t.decision)]
        dropped_decisions = [d for d in decisions if not matches(d)]
        rails = self.replay(manifest, obligations, subset, rows, dropped_decisions)
        self.assertEqual(rails['status'], 'failed')
        self.assertEqual(rails['deployed_held_out_router']['coverage'][changed['obligation_id']]['missing_canonical_rows'],
                         [canonical])

    def test_guard_inventory_identity_and_world_provenance(self):
        manifest, obligations, guard, rows, decisions = self.fixture()
        tape = next(t for t in guard if t.decision['positive_router_row'] is not None)
        forged = replace(tape, decision=dict(tape.decision, trajectory_id='other-physical-history'))
        with self.assertRaisesRegex(ValueError, 'signed physical guard row'):
            self.replay(manifest, obligations, [forged], rows, decisions)
        with self.assertRaisesRegex(ValueError, 'signed physical guard row'):
            self.replay(manifest, obligations, [*guard, tape], rows, decisions)
        wrong_worlds = rows.copy()
        wrong_worlds[tape.decision['router_row']] = 0
        with self.assertRaisesRegex(ValueError, 'inconsistent capture row'):
            self.replay(manifest, obligations, guard, wrong_worlds, decisions)
        rails = self.replay(manifest, obligations, guard, rows, None)
        self.assertEqual(rails['status'], 'failed')
        self.assertEqual(rails['deployed_held_out_router']['status'], 'missing_capture_inventory')


class NativePhysicalChronologyTests(unittest.TestCase):
    def fixture(self, post):
        from hashlib import sha256
        from tests.mech_interp.test_operational_replay import native_capture
        meta = native_capture(post)
        raw = meta['operational_tape']
        raw['driver_replies'] = {}
        first = meta['oracle_decisions'][0]
        first.update(tree_id='tree', expected_mode='Ask')
        turn = first['tape']['turn']
        terminal = deepcopy([raw['spans'][i] for i in turn])
        for i in turn:
            span = raw['spans'][i]
            span['requested_bank'] = span['requested_bank'].replace('Abstain', 'Ask')
            span['text'] = span['text'].replace('ABSTAIN', 'ASK').replace('不明', 'Who?')
            span['token_ids'] = list(span['text'].encode())
        text = '<|im_start|>user\n<tool_response>Operator reply</tool_response><|im_end|>\n'
        digest = sha256(text.encode()).hexdigest()
        reply = dict(kind='ask', visible_rows=0, rows_affected=1, wire_sha256=digest)
        raw['driver_replies'][digest] = text
        first['tape'].update(capture_positions={}, driver_reply=reply)

        def intern(span):
            i = len(raw['spans'])
            raw['spans'].append(span)
            return i
        def push(span, receipt=None):
            i = len(raw['prefixes'])
            raw['prefixes'].append(dict(parent=i - 1, span=span, observation=receipt))
            return i
        obs = intern(dict(kind={'ToolObservation': dict(turn_index=0, event_id='', route='ToInquirer')},
                          requested_bank='Prefill:ToolObs', resolved_bank='Base', pen='HarnessPen',
                          text=text, token_ids=list(text.encode())))
        for n in (0, 1):  # Reference step 1 ran in the driver without producing an activation row.
            for i in turn:
                cloned = deepcopy(raw['spans'][i])
                cloned['kind']['AssistantCollapsedSpan']['turn_index'] = 20 + n
                push(intern(cloned))
            history = push(obs, deepcopy(reply))
        later = deepcopy(first)
        later.update(reference_step=2, router_row=8, expected_mode='Abstain')
        later['tape'].update(history=history, turn=[intern(s) for s in terminal], driver_reply=None)
        for i in later['tape']['turn']:
            push(i)
        warm = deepcopy(later)
        warm.update(trajectory_id='followup', entry='warm', reference_step=0, router_row=12)
        warm['tape']['history'] = push(0)
        meta['oracle_decisions'] = [first, later, warm]
        return meta

    @staticmethod
    def verify(meta):
        from mech_interp.sql_organs.operational_replay import _verify_native_chronology, _decode_spans
        from tests.mech_interp.test_operational_replay import ByteTokenizer
        raw = meta['operational_tape']
        paths = []
        for node in raw['prefixes']:
            prior = () if node['parent'] is None else paths[node['parent']]
            paths.append(prior + ((node['span'], node.get('observation')),))
        _verify_native_chronology(raw, _decode_spans(raw['spans'], ByteTokenizer()), paths, meta['oracle_decisions'])

    def test_exact_bpe_prior_turns_allow_reinterning_and_uncaptured_driver_steps(self):
        for post in (False, True):
            with self.subTest(post=post):
                self.verify(self.fixture(post))

    def test_deleted_history_swapped_actors_and_foreign_ancestor_cannot_replay(self):
        for post in (False, True):
            for change, error in [('empty', 'nonempty'), ('gap', 'reference step'), ('actor', 'contradicts physical'),
                                  ('digest', 'contradicts physical'), ('typed_reply', 'contradicts physical'),
                                  ('dropped', 'missing physical reply'),
                                  ('world', 'physical ancestor'), ('root', 'room entry'), ('positions', 'capture_positions')]:
                with self.subTest(post=post, change=change):
                    data = self.fixture(post)
                    raw = data['operational_tape']
                    first, later, warm = data['oracle_decisions']
                    if change == 'empty':
                        later['tape']['history'] = None
                    elif change == 'gap':
                        later['reference_step'] -= 1
                    elif change == 'actor':
                        span = raw['spans'][raw['prefixes'][3]['span']]
                        span['text'] += '!'
                        span['token_ids'] = list(span['text'].encode())
                    elif change == 'dropped':
                        # Link the second turn directly to its predecessor's close, skipping the actual reply.
                        raw['prefixes'][6]['parent'] = 4
                    elif change == 'digest':
                        first['tape']['driver_reply']['wire_sha256'] = '0' * 64
                    elif change == 'typed_reply':
                        first['tape']['driver_reply']['rows_affected'] += 1
                    elif change == 'world':
                        warm['world_id'] += 1
                    elif change == 'root':
                        warm['tape']['history'] = 0
                    elif change == 'positions':
                        del later['tape']['capture_positions']
                    with self.assertRaisesRegex(ValueError, error):
                        self.verify(data)
