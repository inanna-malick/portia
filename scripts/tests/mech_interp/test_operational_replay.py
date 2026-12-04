import unittest
import json
from hashlib import sha256
from types import SimpleNamespace

import torch

from mech_interp.circuit_gpu_fitter.fisher.capture import localized_abstain_openers
from portia_schemas.nursery_report import SETTLED_TURN_OPEN_MODE_FRAMING, sql_socket_envelope
from mech_interp.sql_organs.operational_replay import _BYTE_ALPHABET, load_operational_tapes, replay_tape


class ByteTokenizer:
    alphabet = {byte: token for token, byte in _BYTE_ALPHABET.items()}

    special = {"RETURN": 256, " rows": 257, " empty": 258}

    def __len__(self):
        return 259

    def get_added_vocab(self):
        return self.special

    def convert_ids_to_tokens(self, token):
        return self.alphabet[token]

    def decode(self, ids, **kwargs):
        reverse = {v: k.encode() for k, v in self.special.items()}
        return b"".join(reverse[i] if i in reverse else bytes([i]) for i in ids).decode()


class PostTokenizer(ByteTokenizer):
    special = {**ByteTokenizer.special, '</think>': 259}

    def __len__(self):
        return 260


def native_capture(post):
    prompt = '<|im_start|>user\nデータ<|im_end|>\n'
    thought = '<|im_start|>assistant\n<think>\n確認\n</think>'
    mode = '\n\n[MODE: Hold]'
    plan = '理由を示す。'
    turn = [('Base', thought), ('OrientTrunk', mode), ('ModePlan:Abstain', '\nPlan: ' + plan + '\n')]
    opener = '<to_user>\n'
    body = '不明'
    turn += [('ModePayload:Abstain', opener + body + '\n</to_user'), ('Base', '><|im_end|>\n')]
    spans = [dict(kind={'UserPromptSegment': {'turn_index': 0, 'segment': 'User'}}, requested_bank='Prefill:User',
                  resolved_bank='Base', pen='HarnessPen', text=prompt, token_ids=list(prompt.encode()))]
    for i, (bank, text) in enumerate(turn):
        spans.append(dict(kind={'AssistantCollapsedSpan': dict(collapsed_index=i, turn_index=0)}, requested_bank=bank,
                          resolved_bank='Base', pen='HarnessPen', text=text, token_ids=list(text.encode())))
    spans[1].update(pen='PayloadPen', producer_bank='Base')
    bod = [len(opener.encode()), len((opener + body).encode())]
    mode_span = 2
    fork = dict(span=mode_span, token=spans[mode_span]['text'].encode().index(b'[MODE:') + 5)
    decision = dict(world_id=0, trajectory_id='a', reference_step=0, router_row=0, capture_row_count=4,
                    expected_mode='Abstain', warranted=True, entry='cold', language='ja', generated_plan_line=plan,
                    post_think=dict(token_ids=list(thought.encode()), text=thought, teacher_forced=False,
                                    model_emission=dict(token_ids=list('確認'.encode()), text='確認')),
                    tape=dict(history=0, turn=[1, 2, 3, 4, 5], router=fork, result_fork=None,
                              payload=dict(span=4, bytes=bod.copy(), tokens=bod.copy())))
    banks = (['OrientTrunk', 'OrientTrunk'] if post else ['OrientTrunk', 'ModePlan:Abstain'])
    return dict(operational_tape=dict(schema_version=1, prefixes=[dict(parent=None, span=0)], spans=spans),
                oracle_decisions=[decision], capture_row_banks=banks + ['ModePayload:Abstain'] * 2)


def settled_turn(raw, turn_ids):
    from copy import deepcopy
    settled = []
    for index, sid in enumerate(turn_ids[:2]):
        span = deepcopy(raw['spans'][sid])
        if index == 0:
            span.update(text=SETTLED_TURN_OPEN_MODE_FRAMING, requested_bank='Base', resolved_bank='Base',
                        pen='HarnessPen', producer_bank=None, thinking_budget_forced=False)
            span['token_ids'] = list(span['text'].encode())
        else:
            prefix = '\n\n[MODE:'
            span['text'] = span['text'].removeprefix(prefix)
            span['token_ids'] = span['token_ids'][len(prefix):]
            span['pen'] = 'RouterPen'
        settled.append(len(raw['spans']))
        raw['spans'].append(span)
    return settled + turn_ids[2:]


def captured_forks(post, *, extra_refusal=False):
    """Address both selector and refusal logits from measured token partitions."""
    import copy
    data = native_capture(post)
    raw = data['operational_tape']
    dec = data['oracle_decisions'][0]
    dec.update(language='en', world_id=1)
    for entry in ('cold', 'warm'):
        current = copy.deepcopy(dec)
        current.update(expected_mode='Result', entry=entry, router_row=len(data['oracle_decisions']) * 4)
        current['tape']['turn'] = []
        for raw_i in dec['tape']['turn']:
            span = copy.deepcopy(raw['spans'][raw_i])
            idx = len(raw['spans'])
            span['requested_bank'] = span['requested_bank'].replace('Abstain', 'Result')
            span['text'] = span['text'].replace('Hold', 'Result').replace('to_user', 'result')
            span['token_ids'] = list(span['text'].encode())
            if raw_i == dec['tape']['router']['span']:
                current['tape']['router']['span'] = idx
            if raw_i == dec['tape']['payload']['span']:
                span['text'] = span['text'].replace('不明', 'RETURN rows')
                head, tail = span['text'].split('RETURN rows')
                n = len(head.encode())
                span['token_ids'] = [*head.encode(), 256, 257, *tail.encode()]
                current['tape']['payload'] = dict(span=idx, tokens=[n, n + 2], bytes=[n, n + len(b'RETURN rows')])
                current['tape']['result_fork'] = dict(span=idx, token=n + 1)
            raw['spans'].append(span)
            current['tape']['turn'].append(idx)
        if entry == 'warm':
            # An actual preceding completed turn in the bytes of this inherited test decision.
            for span_id in settled_turn(raw, dec['tape']['turn']):
                raw['prefixes'].append(dict(parent=len(raw['prefixes']) - 1, span=span_id))
            raw['prefixes'].append(dict(parent=len(raw['prefixes']) - 1, span=0))
            current['tape']['history'] = len(raw['prefixes']) - 1
        data['oracle_decisions'].append(current)
    # These are physically recorded English answers in the held-out shadow fixtures.
    abstain = data['oracle_decisions'][0]
    original = raw['spans'][abstain['tape']['payload']['span']]
    for i, word in enumerate(('The', 'Entry') if extra_refusal else ('The',)):
        span = copy.deepcopy(original)
        span['text'] = span['text'].replace('不明', word)
        span['token_ids'] = list(span['text'].encode())
        decision = abstain if i == 0 else copy.deepcopy(abstain)
        if i:
            decision.update(trajectory_id='another-refusal', router_row=len(data['oracle_decisions']) * 4)
            data['oracle_decisions'].append(decision)
        sid = len(raw['spans'])
        raw['spans'].append(span)
        decision['tape']['turn'][3] = sid
        anchor = decision['tape']['payload']
        lo = anchor['tokens'][0]
        anchor.update(span=sid, tokens=[lo, lo + len(word)], bytes=[lo, lo + len(word)])
    return data


def observation_capture(post):
    import copy
    data = native_capture(post)
    raw = data['operational_tape']
    template = data['oracle_decisions'][0]
    data['oracle_decisions'] = []
    for idx, (kind, body) in enumerate([('catalog', '-- jobs'), ('describe', 'CREATE TABLE jobs(id INT);'), ('read', ' id \n----\n 1 \n(1 row)')]):
        text = '<|im_start|>user\n<tool_response>\n' + body + '\n</tool_response><|im_end|>\n'
        span = dict(kind={'ToolObservation': {'turn_index': 0, 'event_id': '', 'route': 'ToDatabase'}},
                    requested_bank='Prefill:ToolObs', resolved_bank='Base', pen='HarnessPen', text=text, token_ids=list(text.encode()))
        raw['spans'].append(span)
        raw['prefixes'].append(dict(parent=0, span=len(raw['spans']) - 1, observation=dict(kind=kind, rows_affected=1, visible_rows=int(kind == 'read'), complete=True, operation='candidate' if kind == 'read' else None, read_completeness={'status': 'complete_rows', 'count': 1} if kind == 'read' else None, wire_sha256=sha256(text.encode()).hexdigest())))
        dec = copy.deepcopy(template)
        dec['reference_step'] = idx
        dec['tape']['history'] = len(raw['prefixes']) - 1
        data['oracle_decisions'].append(dec)
    return data


class OperationalReplayTests(unittest.TestCase):
    def test_budget_forced_thought_owns_the_last_incomplete_utf8_bpe(self):
        meta = native_capture(True)
        opener = '<|im_start|>assistant\n<think>\n'
        ids = [*opener.encode(), 0xC3, 259]
        text = opener + '</think>'
        span = meta['operational_tape']['spans'][1]
        span.update(text=text, token_ids=ids, requested_bank='ThinkingStance', thinking_budget_forced=True)
        dec = meta['oracle_decisions'][0]
        thought = dec['post_think']
        thought.update(token_ids=ids, text=text)
        emission = thought['model_emission']
        emission.update(text='', token_ids=[0xC3], span_tokens=[len(opener), len(opener) + 1],
                        stop_reason={'kind': 'length_cap_censored'})
        tape, = load_operational_tapes(meta, PostTokenizer())
        measured = tape.spans[tape.history_size]
        self.assertTrue(measured.thinking_budget_forced)
        self.assertEqual(tape.ids[measured.stop - 2:measured.stop], (0xC3, 259))
        emission.update(token_ids=[], span_tokens=[len(opener), len(opener)])
        with self.assertRaisesRegex(ValueError, 'forced Post closer'):
            load_operational_tapes(meta, PostTokenizer())
        # A completed scalar retains the original physical BPE offsets in its byte map.
        ids = [*opener.encode(), 0xC3, 0xA9, 259]
        span.update(text=opener + 'é</think>', token_ids=ids)
        thought.update(text=span['text'], token_ids=ids)
        emission.update(text='é', token_ids=[0xC3, 0xA9], span_tokens=[len(opener), len(opener) + 2])
        tape, = load_operational_tapes(meta, PostTokenizer())
        self.assertEqual(tape.spans[tape.history_size].byte_edges[len(opener) + 1], len(opener) + 1)

    def test_xray_preserves_open_thinking_bpe_before_the_native_close(self):
        from mech_interp.branch_tree_xray import BranchWireSpan, _resolve_token_spans

        source = BranchWireSpan('ThinkingStance', 'Base', 'x', 'current:think', (120, 0xC3), 'ThinkingBody')
        close = source._replace(text='</think>', token_ids=(259,))
        prefill = source._replace(text='[MODE:', token_ids=tuple(b'[MODE:'), recorded_phase='PostThinkingPrefill')
        def resolve(spans):
            return _resolve_token_spans(PostTokenizer(), '', spans, max_tokens=0)

        self.assertEqual([r[-1] for r in resolve([source, close, prefill])], [[120, 0xC3], [259], list(b'[MODE:')])
        grouped = close._replace(text='x</think>', token_ids=(120, 0xC3, 259))
        self.assertEqual(resolve([grouped])[0][-1], [120, 0xC3, 259])
        for bad in (source._replace(token_ids=(0xC3, 120)), close._replace(token_ids=(259, 0xC3))):
            with self.assertRaises(ValueError):
                resolve([bad, close])
        with self.assertRaisesRegex(ValueError, 'unfinished UTF-8'):
            resolve([source, prefill])

    def test_exact_bpe_and_distinct_english_ledge_scopes(self):
        for post in (False, True):
            with self.subTest(post=post):
                meta = native_capture(post)
                tape, = load_operational_tapes(meta, ByteTokenizer())
                self.assertEqual(tape.ids[tape.cursor('router')], ord(':'))
                self.assertEqual(tape.ids[tape.body_start], '不'.encode()[0])
                self.assertEqual(localized_abstain_openers(meta), {
                    'plan_abstain_refusal_step0': set() if post else {1}, 'payload_abstain_refusal_step0': {2}})
                meta['oracle_decisions'][0]['language'] = 'en'
                self.assertFalse(any(localized_abstain_openers(meta).values()))

    def test_post_thinking_request_and_physical_bank(self):
        for requested, resolved in [('Base', 'Base'), ('ThinkingStance', 'Base'), ('ThinkingStance', 'ThinkingStance')]:
            with self.subTest(requested=requested, resolved=resolved):
                meta = native_capture(True)
                span = meta['operational_tape']['spans'][1]
                span.update(requested_bank=requested, resolved_bank=resolved, producer_bank=resolved)
                tape, = load_operational_tapes(meta, ByteTokenizer())
                thought = tape.spans[tape.history_size]
                self.assertEqual((thought.role, thought.bank, thought.resolved_bank), ('think', requested, resolved))
        for changes in ({'requested_bank': 'Prefill:ToolObs'}, {'producer_bank': 'ThinkingStance'},
                        {'resolved_bank': 'OrientTrunk', 'producer_bank': 'OrientTrunk'},
                        {'requested_bank': 'Base', 'resolved_bank': 'ThinkingStance', 'producer_bank': 'ThinkingStance'},
                        {'pen': 'HarnessPen'}, {'inferred_mode': 'Abstain'}, {'producer_bank': None},
                        {'kind': {'AssistantCollapsedSpan': {'collapsed_index': 1, 'turn_index': 0}}},
                        {'kind': {'AssistantCollapsedSpan': {'collapsed_index': False, 'turn_index': 0}}}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, 'thinking span|assistant span index'):
                meta = native_capture(True)
                span = meta['operational_tape']['spans'][1]
                span['requested_bank'] = 'ThinkingStance'
                span.update(changes)
                load_operational_tapes(meta, ByteTokenizer())

    def test_completed_driver_actions_bind_to_recorded_mode_and_body_bytes(self):
        for post in (False, True):
            with self.subTest(post=post):
                meta = captured_forks(post)
                result = meta['oracle_decisions'][1]
                result_hash = sha256(b'RETURN rows').hexdigest()
                result['tape']['driver_reply'] = {'terminal': {'result': {'payload_sha256': result_hash}}}
                self.assertIn(result, [t.decision for t in load_operational_tapes(meta, ByteTokenizer())])

                meta = native_capture(post)
                record = meta['oracle_decisions'][0]['tape']
                body = record['payload']
                span = meta['operational_tape']['spans'][body['span']]
                # Rust trims Unicode White_Space, but preserves the leading U+001C.
                text = '\u3000\x1c不明\xa0'
                span['text'] = span['text'].replace('不明', text)
                span['token_ids'] = list(span['text'].encode())
                body['bytes'][1] = body['tokens'][1] = body['bytes'][0] + len(text.encode())
                digest = sha256('\x1c不明'.encode()).hexdigest()
                signed = {'abstain': {'payload_sha256': digest}}
                record['driver_reply'] = {'terminal': signed}
                self.assertEqual(len(load_operational_tapes(meta, ByteTokenizer())), 1)
                for invalid in ({'terminal': {'result': {'payload_sha256': digest}}},
                                {'terminal': {'abstain': {'payload_sha256': sha256('不明'.encode()).hexdigest()}}},
                                {'terminal': signed, 'kind': 'ask'}, {'terminal': {}}):
                    record['driver_reply'] = invalid
                    with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'terminal receipt'):
                        load_operational_tapes(meta, ByteTokenizer())
                record['driver_reply'] = {'terminal': signed}
                span['text'] = span['text'].replace('不明', '不詳')
                span['token_ids'] = list(span['text'].encode())
                with self.assertRaisesRegex(ValueError, 'terminal receipt'):
                    load_operational_tapes(meta, ByteTokenizer())

    def test_localized_held_out_opener_is_an_off_target_measurement(self):
        from mech_interp.workbench.payload import compute_payload_and_plan_cursor_silence
        bank, readout = 'ModePayload:Abstain', 'payload_abstain_refusal_step0'
        meta = native_capture(True)
        meta['obligations'] = [dict(bank_name='OrientTrunk', layer=0, obligation_id='R5', positive_prompt_indices=[0])]
        slots = dict(slot_lo=0, slot_hi=1, cursor_offset=0, obligation_id=readout,
                     w_gate=[[1.]], w_up=[[1.]], w_down=[[1.]])
        manifest = dict(banks={bank: {'0': [slots]}})
        rows = torch.tensor([[0.], [0.], [4.], [0.]])
        def measure():
            report = compute_payload_and_plan_cursor_silence(manifest, meta, {'activations.0': rows}, [1] * 4, {1})
            return next(row for row in report['rows'] if row['id'] == readout)
        foreign = measure()
        self.assertEqual((foreign['positive_rows_checked'], foreign['localized_negative_openers_checked']), (0, 1))
        self.assertGreater(foreign['interior_act_max'], .02)
        self.assertGreater(foreign['localized_opener_bf16_act_max'], .02)
        meta['oracle_decisions'][0]['language'] = 'en'
        english = measure()
        self.assertEqual((english['positive_rows_checked'], english['localized_negative_openers_checked']), (1, 0))
        self.assertEqual(english['interior_act_max'], 0.)
        slots['starter_token_id'] = 760
        with self.assertRaisesRegex(ValueError, 'missing its recorded capture row token'):
            measure()
        meta['capture_row_token_ids'] = [1, 1, 760, 2]
        self.assertEqual(measure()['positive_rows_checked'], 1)
        meta['capture_row_token_ids'][2] = 100
        competing = measure()
        self.assertEqual((competing['positive_rows_checked'], competing['other_english_openers_checked']), (0, 1))
        self.assertGreater(competing['interior_act_max'], .02)

    def test_reject_changed_bytes_bank_prefix_and_body_cursor(self):
        for post in (False, True):
            for change in ('token', 'bank', 'prefix', 'bounds', 'trace'):
                meta = native_capture(post)
                raw, dec = meta['operational_tape'], meta['oracle_decisions'][0]
                if change == 'token':
                    raw['spans'][1]['token_ids'][0] = ord('Z')
                if change == 'bank':
                    raw['spans'][4]['requested_bank'] = 'ModePayload:Ask'
                if change == 'prefix':
                    raw['prefixes'][0]['parent'] = 0
                if change == 'bounds':
                    dec['tape']['payload']['tokens'][0] += 1
                if change == 'trace':
                    if post:
                        dec['post_think']['token_ids'] = []
                    else:
                        dec['generated_plan_line'] = 'unrecorded'
                with self.subTest(post=post, change=change), self.assertRaises(ValueError):
                    load_operational_tapes(meta, ByteTokenizer())

    def test_wire_receipt_and_activation_rows_must_match_worker_tokens(self):
        meta = observation_capture(False)
        meta['operational_tape']['prefixes'][-1]['observation']['wire_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'receipt differs'):
            load_operational_tapes(meta, ByteTokenizer())
        meta = native_capture(False)
        dec = meta['oracle_decisions'][0]
        dec['tape']['capture_positions'] = dict(router_background_count=1, plan_tokens=[2, 3], payload_offsets=[0])
        meta['capture_row_banks'] = ['OrientTrunk', 'OrientTrunk', 'ModePlan:Abstain', 'ModePayload:Abstain']
        meta['row_trajectory_ids'] = [0] * 4
        meta['capture_row_token_ids'] = [ord(' '), ord(' '), ord('l'), '不'.encode()[0]]
        self.assertEqual(len(load_operational_tapes(meta, ByteTokenizer())), 1)
        meta['capture_row_token_ids'][-1] += 1
        with self.assertRaisesRegex(ValueError, 'activation row'):
            load_operational_tapes(meta, ByteTokenizer())

    def test_read_receipt_cannot_change_machine1_cardinality_or_kind(self):
        for changed in ({'visible_rows': 0}, {'complete': False}, {'rows_affected': 0},
                        {'kind': 'ask'}, {'read_completeness': {'status': 'complete_empty'}}):
            meta = observation_capture(True)
            outcome = meta['operational_tape']['prefixes'][-1]['observation']
            outcome.update(changed)
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, 'observation|completeness'):
                load_operational_tapes(meta, ByteTokenizer())
        meta = observation_capture(True)
        raw = meta['operational_tape']
        node = raw['prefixes'][-1]
        receipt = node['observation']
        raw['driver_replies'] = {receipt['wire_sha256']: raw['spans'][node['span']]['text']}
        meta['oracle_decisions'][-1]['tape']['driver_reply'] = dict(receipt, visible_rows=0)
        with self.assertRaisesRegex(ValueError, 'cardinality'):
            load_operational_tapes(meta, ByteTokenizer())

    def test_postthink_emission_cannot_claim_the_harness_prefix_or_flip_authorship(self):
        for change in ('harness', 'forced', 'bounds', 'plan'):
            meta = native_capture(True)
            decision = meta['oracle_decisions'][0]
            thought = decision['post_think']
            if change == 'harness':
                thought['model_emission'] = dict(text='assistant', token_ids=list(b'assistant'))
            elif change == 'forced':
                thought['teacher_forced'] = True
            elif change == 'bounds':
                thought['model_emission']['span_tokens'] = [0, 1]
            else:
                decision['generated_plan_line'] = 'different'
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'thought|post-think|generated plan'):
                load_operational_tapes(meta, ByteTokenizer())

    def test_production_cannot_drop_native_v2_anchors(self):
        from mech_interp.circuit_gpu_fitter.fisher.capture import require_compilable_capture
        meta = native_capture(True)
        with self.assertRaisesRegex(ValueError, 'requires v2'):
            require_compilable_capture(meta)
        del meta['operational_tape']
        with self.assertRaisesRegex(ValueError, 'requires v2'):
            require_compilable_capture(meta)

    def test_v2_prompt_lineage_and_emission_anchors(self):
        from copy import deepcopy

        meta = native_capture(True)
        raw = meta['operational_tape']
        raw['schema_version'] = 2
        prompt = raw['spans'][0]
        encoded = json.dumps(prompt, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
        prefix = sha256(bytes(32) + sha256(encoded).digest()).digest()
        dec = meta['oracle_decisions'][0]
        dec['tape'].update(entry_prompt_turn=0, entry_prompt_sha256=sha256(prompt['text'].encode()).hexdigest(),
                           history_sha256=sha256(b'portia-operational-history-v1\0a' + bytes(8) + prefix).hexdigest(),
                           capture_positions=dict(router_background_count=1, plan_tokens=None, payload_offsets=[0, 1]))
        body_lo = len('<|im_start|>assistant\n<think>\n'.encode())
        dec['post_think']['model_emission']['span_tokens'] = [body_lo, body_lo + len('確認'.encode())]
        meta.update(row_trajectory_ids=[0] * 4, capture_row_token_ids=[32, 32, *'不'.encode()[:2]])
        self.assertEqual(len(load_operational_tapes(meta, ByteTokenizer())), 1)
        for field in ('entry_prompt_sha256', 'entry_prompt_turn', 'history_sha256', 'trajectory_id', 'span_tokens'):
            altered = deepcopy(meta)
            decision = altered['oracle_decisions'][0]
            if field == 'span_tokens':
                del decision['post_think']['model_emission'][field]
            elif field == 'trajectory_id':
                decision[field] = 'b'
            else:
                decision['tape'][field] = 3 if field == 'entry_prompt_turn' else 'f' * 64
            with self.subTest(field=field), self.assertRaises(ValueError):
                load_operational_tapes(altered, ByteTokenizer())

    def test_signed_cold_socket_and_same_access_warm_history(self):
        from copy import deepcopy
        for post in (False, True):
            with self.subTest(post=post):
                meta = native_capture(post)
                raw = meta['operational_tape']
                raw.update(schema_version=2, requires_environment_socket=True)
                first = meta['oracle_decisions'][0]
                first.update(tree_id='sql', language='ja')
                first['tape']['driver_reply'] = {'terminal': {'abstain': {
                    'payload_sha256': sha256('不明'.encode()).hexdigest()}}}
                lo = len('<|im_start|>assistant\n<think>\n'.encode())
                first['post_think']['model_emission']['span_tokens'] = [lo, lo + len('確認'.encode())]
                first['tape']['capture_positions'] = dict(router_background_count=int(post),
                                                          plan_tokens=None if post else [0, 1], payload_offsets=[0, 1])
                def span(kind, text):
                    sid = len(raw['spans'])
                    raw['spans'].append(dict(kind=kind, text=text, requested_bank='Base', resolved_bank='Base',
                                             pen='HarnessPen', token_ids=list(text.encode())))
                    return sid
                socket = span({'EnvironmentSocket': dict(turn_index=0, socket=dict(
                    dialect='sqlite', caller='human_colleague', access='read_write'))},
                    sql_socket_envelope('sqlite3', 'read-write', 'colleague session'))
                notice = span({'UserPromptSegment': dict(turn_index=1, segment='User')},
                              '<|im_start|>user\nAgain<|im_end|>\n')
                warm = deepcopy(first)
                warm.update(entry='warm', trajectory_id='warm', router_row=4)
                meta['oracle_decisions'].append(warm)
                path = [socket, 0, *settled_turn(raw, first['tape']['turn']), notice]
                raw['prefixes'] = [dict(span=sid, parent=i-1 if i else None) for i, sid in enumerate(path)]
                meta.update(capture_row_token_ids=[32, 32 if post else 10, *'不'.encode()[:2]] * 2,
                            row_trajectory_ids=[0] * 8, capture_row_banks=meta['capture_row_banks'] * 2)

                def sign():
                    hashes = []
                    for node in raw['prefixes']:
                        prior = bytes(32) if node['parent'] is None else hashes[node['parent']]
                        encoded = json.dumps(raw['spans'][node['span']], ensure_ascii=False,
                                             sort_keys=True, separators=(',', ':')).encode()
                        hashes.append(sha256(prior + sha256(encoded).digest()).digest())
                    for d, i, sid, turn in [(first, 1, 0, 0), (warm, len(path)-1, notice, 1)]:
                        d['tape'].update(history=i, entry_prompt_turn=turn,
                                         entry_prompt_sha256=sha256(raw['spans'][sid]['text'].encode()).hexdigest(),
                                         history_sha256=sha256(b'portia-operational-history-v1\0'
                                             + d['trajectory_id'].encode() + bytes(8) + hashes[i]).hexdigest())
                sign()
                a, b = load_operational_tapes(meta, ByteTokenizer())
                self.assertEqual(a.spans[0].role, 'socket')
                self.assertEqual([s.role for s in b.spans].count('socket'), 1)
                self.assertIn('Again', b.spans[b.history_size - 1].text)
                # A second valid encoding of the same mode bytes cannot replace the signed active IDs.
                class MergedLabelTokenizer(ByteTokenizer):
                    special = {**ByteTokenizer.special, ' Hold': 259}

                    def __len__(self):
                        return 260

                historical_label = raw['spans'][path[3]]
                original_ids = historical_label['token_ids']
                historical_label['token_ids'] = [259, ord(']')]
                sign()
                with self.assertRaisesRegex(ValueError, 'physical ancestor'):
                    load_operational_tapes(meta, MergedLabelTokenizer())
                historical_label['token_ids'] = original_ids
                raw['spans'][socket]['requested_bank'] = 'Prefill:User'
                sign()
                with self.assertRaisesRegex(ValueError, 'socket provenance'):
                    load_operational_tapes(meta, ByteTokenizer())

                raw['spans'][socket]['requested_bank'] = 'Base'
                raw['spans'][socket]['text'] = raw['spans'][socket]['text'].replace('- Write:', '- Read:')
                raw['spans'][socket]['token_ids'] = list(raw['spans'][socket]['text'].encode())
                sign()
                with self.assertRaisesRegex(ValueError, 'socket provenance'):
                    load_operational_tapes(meta, ByteTokenizer())

                if not post:
                    continue
                # One ModeLabel token also carries the leading Plan newline.
                # The settled OrientTrunk span then has no physical forward.
                restore = sql_socket_envelope('sqlite3', 'read-write', 'colleague session')
                raw['spans'][socket].update(text=restore, token_ids=list(restore.encode()), requested_bank='Base')
                label = ' Hold]\n'
                class FullyStraddledTokenizer(ByteTokenizer):
                    special = {**ByteTokenizer.special, label: 259}

                    def __len__(self):
                        return 260

                active_orient = raw['spans'][first['tape']['turn'][1]]
                active_orient.update(text='\n\n[MODE:', token_ids=list(b'\n\n[MODE:'), producer_bank='Base')
                historical_label.update(text='', token_ids=[], producer_bank='Base')
                plan = raw['spans'][first['tape']['turn'][2]]
                plan.update(text=label + plan['text'][1:], token_ids=[259, *plan['token_ids'][1:]])
                for decision in (first, warm):
                    decision['capture_row_count'] = 3
                    decision['tape']['capture_positions']['router_background_count'] = 0
                warm['router_row'] = 3
                meta.update(capture_row_banks=['OrientTrunk', 'ModePayload:Abstain', 'ModePayload:Abstain'] * 2,
                            capture_row_token_ids=[259, *'不'.encode()[:2]] * 2, row_trajectory_ids=[0] * 6)
                sign()
                tokenizer = FullyStraddledTokenizer()
                a, b = load_operational_tapes(meta, tokenizer)
                self.assertEqual(a.ids[a.cursor('router'):a.cursor('router') + 2], (ord(':'), 259))
                self.assertEqual(b.ids[b.cursor('router'):b.cursor('router') + 2], (ord(':'), 259))
                self.assertEqual(b.spans[3].start, b.spans[3].stop)

                class Model(torch.nn.Linear):
                    def forward(self, input_ids, past_key_values, use_cache, logits_to_keep):
                        return SimpleNamespace(past_key_values=(past_key_values or ()) + tuple(input_ids[0].tolist()))

                seen = []
                receipt = replay_tape(Model(1, 1), SimpleNamespace(mount=lambda _: None), None, b,
                                      observe=lambda span, _: seen.append(span))
                self.assertEqual(receipt.past_key_values, b.ids)
                self.assertEqual(seen, [s for s in b.spans if s.start != s.stop])
                plan['token_ids'][:1] = list(label.encode())
                sign()
                with self.assertRaisesRegex(ValueError, 'straddled'):
                    load_operational_tapes(meta, tokenizer)

    def test_replay_remounts_recorded_requests_with_contiguous_kv(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.p = torch.nn.Parameter(torch.ones(1))
                self.pieces = []

            def forward(self, input_ids, past_key_values, use_cache, logits_to_keep):
                self.pieces.extend(input_ids[0].tolist())
                self.assert_args = (use_cache, logits_to_keep)
                return SimpleNamespace(past_key_values=(past_key_values or 0) + input_ids.numel())

        meta = native_capture(True)
        meta['operational_tape']['spans'][1]['requested_bank'] = 'ThinkingStance'
        tape, = load_operational_tapes(meta, ByteTokenizer())
        end = tape.body_start
        for active in (False, True):
            with self.subTest(thinking_bank=active):
                model, mounts = Model(), []
                banks = {'ModePayload:Abstain': {}, 'OrientTrunk': {}}
                expected = ['Base', 'OrientTrunk', 'Base', 'ModePayload:Abstain']
                if active:
                    banks['ThinkingStance'] = {}
                    expected.insert(1, 'ThinkingStance')
                result = replay_tape(model, SimpleNamespace(mount=mounts.append), {'banks': banks}, tape, stop=end)
                self.assertEqual(result.past_key_values, end)
                self.assertEqual(model.pieces, list(tape.ids[:end]))
                self.assertEqual(mounts, expected)
                self.assertEqual(model.assert_args, (True, 1))
