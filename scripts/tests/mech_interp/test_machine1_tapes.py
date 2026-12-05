from copy import deepcopy
import unittest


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
