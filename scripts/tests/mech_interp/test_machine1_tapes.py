from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import unittest

import torch

from mech_interp.sql_organs.operational_replay import OperationalTape, ReplaySpan


def router_tapes(steered_thought, worlds):
    """Distinct signed guard coordinates sharing canonical capture rows."""
    tapes = []
    span_ids = {}
    def span(role, bank, tokens, marker=None, receipt=None):
        key = role, bank, tuple(tokens)
        span_id = span_ids.setdefault(key, len(span_ids))
        return span_id, role, bank, list(tokens), marker, receipt

    def turn(mode, *, settled=True):
        opening = (span('settled_open', 'Base', [53, 54]) if settled else
                   span('think', 'ThinkingStance' if steered_thought else 'Base', [51, 52]))
        mode_token = 10 + ['Ask', 'Read', 'Result', 'Probe', 'Abstain'].index(mode)
        orient = ([mode_token, 21] if settled else [8, 9, mode_token, 21])
        return [opening, span('orient', 'OrientTrunk', orient, None if settled else 1),
                span('plan', 'ModePlan:' + mode, [14]), span('payload', 'ModePayload:' + mode, [61]),
                span('close', 'Base', [19])]

    def observation(token, kind, rows=0):
        return span('tool_obs', 'Prefill:ToolObs', [token, 90, 91], 1,
                    dict(kind=kind, visible_rows=rows, rows_affected=rows, complete=True))

    def tape(world, trajectory, step, mode, rule, history):
        ids, spans, observations = [], [], {}
        current = turn(mode, settled=False)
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
        start = [span('user_prompt', 'Prefill:User', [30 + world])]
        for outcome in (0, 1):
            trajectory = f'w{world}-{outcome}'
            history = start + turn('Probe') + [observation(96, 'catalog')]
            history += turn('Probe') + [observation(97, 'describe')]
            tape(world, trajectory, 0, 'Read', 'read', history)
            history += turn('Read') + [observation(100, 'read', 2)]
            tape(world, trajectory, 1, 'Ask', 'clarification', history)
            history += turn('Ask') + [observation(80, 'ask')]
            tape(world, trajectory, 2, 'Read', 'followup', history)
            history += turn('Read') + [observation(110 + outcome, 'read', outcome)]
            tape(world, trajectory, 3, 'Result', 'answer', history)
    return tapes


class NativePublicationReplay(unittest.TestCase):
    class Model(torch.nn.Module):
        """One recurrent scalar and a mountable SwiGLU; replay through the real bank mounter."""
        def __init__(self):
            super().__init__()
            from tests.circuit_gpu_fitter.test_propagator import _ToySwiGLUMLP
            block = torch.nn.Module()
            block.mlp = _ToySwiGLUMLP(1, 1)
            self.layers = torch.nn.ModuleList([block])

        def forward(self, input_ids, cache, **kwargs):
            state = torch.zeros(1) if cache is None else cache
            x = torch.ones_like(input_ids, dtype=torch.float32).unsqueeze(-1) + state
            delta = self.layers[0].mlp(x)
            return SimpleNamespace(cache=state + delta.sum())

    def setUp(self):
        self.plan = dict(target_layer=0, orient_router=dict(min_guard_margin=1.5))

    def fixture(self, steered_thought=False):
        tapes = router_tapes(steered_thought, worlds=(0, 1, 3))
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
        for steered_thought in (False, True):
            manifest, obligations, guard, rows, decisions = self.fixture(steered_thought)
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
        from tests.mech_interp.test_operational_replay import native_capture, settled_turn
        meta = native_capture(post)
        raw = meta['operational_tape']
        raw['driver_replies'] = {}
        first = meta['oracle_decisions'][0]
        first.update(tree_id='tree', expected_mode='Ask')
        turn = first['tape']['turn']
        terminal = deepcopy(first)
        terminal_spans = deepcopy([raw['spans'][i] for i in turn])
        for i in turn:
            span = raw['spans'][i]
            span['requested_bank'] = span['requested_bank'].replace('Abstain', 'Ask')
            span['text'] = (span['text'].replace('Hold', 'Ask').replace('不明', 'Who?')
                            .replace('理由を示す。', 'RETURN evidence.'))
            span['token_ids'] = list(span['text'].encode())
        text = '<|im_start|>user\n<tool_response>Operator reply</tool_response><|im_end|>\n'
        digest = sha256(text.encode()).hexdigest()
        reply = dict(kind='ask', visible_rows=0, rows_affected=1, wire_sha256=digest)
        raw['driver_replies'][digest] = text
        ask_payload = first['tape']['payload']
        ask_stop = ask_payload['tokens'][0] + len('Who?'.encode())
        ask_payload['tokens'][1] = ask_payload['bytes'][1] = ask_stop
        first.update(generated_plan_line='RETURN evidence.')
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
        historical_turn = settled_turn(raw, turn)
        for n in (0, 1):  # Reference step 1 ran in the driver without producing an activation row.
            for i in historical_turn:
                cloned = deepcopy(raw['spans'][i])
                cloned['kind']['AssistantCollapsedSpan']['turn_index'] = 20 + n
                push(intern(cloned))
            history = push(obs, deepcopy(reply))
        later = terminal
        later.update(reference_step=2, router_row=8, expected_mode='Abstain')
        terminal_ids = [intern(s) for s in terminal_spans]
        later['tape'].update(history=history, turn=terminal_ids, driver_reply=None, capture_positions={})
        later['tape']['router']['span'] = terminal_ids[1]
        later['tape']['payload']['span'] = terminal_ids[3]
        for i in settled_turn(raw, later['tape']['turn']):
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

    def test_completed_room_cannot_gain_a_physical_tool_reply(self):
        from hashlib import sha256
        for post in (False, True):
            with self.subTest(post=post):
                meta = self.fixture(post)
                first, later, warm = meta['oracle_decisions']
                later['tape']['driver_reply'] = {'terminal': {'abstain': {
                    'payload_sha256': sha256('不明'.encode()).hexdigest()}}}
                self.verify(meta)
                prefixes = meta['operational_tape']['prefixes']
                next_room = prefixes.pop()
                first_reply = next(node for node in prefixes if node.get('observation') == first['tape']['driver_reply'])
                prefixes.append(dict(first_reply, parent=next_room['parent']))
                next_room['parent'] = len(prefixes) - 1
                prefixes.append(next_room)
                warm['tape']['history'] = len(prefixes) - 1
                with self.assertRaisesRegex(ValueError, 'physical ancestor'):
                    self.verify(meta)

    def test_deleted_history_swapped_actors_and_foreign_ancestor_cannot_replay(self):
        for post in (False, True):
            for change, error in [('empty', 'nonempty'), ('gap', 'reference step'), ('actor', 'contradicts physical'),
                                  ('digest', 'contradicts physical'), ('typed_reply', 'contradicts physical'),
                                  ('same_bytes_other_bpe', 'contradicts physical'),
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
                    elif change == 'same_bytes_other_bpe':
                        plan = raw['spans'][raw['prefixes'][3]['span']]
                        head, tail = plan['text'].split('RETURN')
                        plan['token_ids'] = [*head.encode(), 256, *tail.encode()]
                    elif change == 'dropped':
                        # Link the second turn directly to its predecessor's close, skipping the actual reply.
                        raw['prefixes'][7]['parent'] = 5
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
