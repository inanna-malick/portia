import unittest
from hashlib import sha256
from types import SimpleNamespace

import torch

from mech_interp.fisher_compiler.capture import localized_abstain_openers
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


def native_capture(post):
    prompt = '<|im_start|>user\nデータ<|im_end|>\n'
    thought = '<|im_start|>assistant\n<think>\n確認\n</think>'
    mode = '\n[MODE: ABSTAIN]'
    plan = '確認'
    turn = ([('Base', thought), ('OrientTrunk', mode)] if post else [
        ('OrientTrunk', '<|im_start|>assistant\n<think>' + mode), ('ModePlan:Abstain', '\nPlan: ' + plan + '\n')])
    opener = ('' if post else '</think>') + '\n<to_user>\n'
    body = '不明'
    turn += [('ModePayload:Abstain', opener + body + '\n</to_user'), ('Base', '><|im_end|>\n')]
    spans = [dict(kind={'UserPromptSegment': {'turn_index': 0, 'segment': 'User'}}, requested_bank='Prefill:User',
                  resolved_bank='Base', pen='HarnessPen', text=prompt, token_ids=list(prompt.encode()))]
    for i, (bank, text) in enumerate(turn):
        spans.append(dict(kind={'AssistantCollapsedSpan': dict(collapsed_index=i, turn_index=0)}, requested_bank=bank,
                          resolved_bank='Base', pen='HarnessPen', text=text, token_ids=list(text.encode())))
    bod = [len(opener.encode()), len((opener + body).encode())]
    mode_span = 2 if post else 1
    fork = dict(span=mode_span, token=spans[mode_span]['text'].encode().index(b'[MODE:') + 5)
    decision = dict(world_id=0, trajectory_id='a', reference_step=0, router_row=0, capture_row_count=4,
                    expected_mode='Abstain', warranted=True, entry='cold', language='ja', generated_plan_line=plan,
                    post_think=dict(token_ids=list(thought.encode()), text=thought) if post else None,
                    tape=dict(history=0, turn=[1, 2, 3, 4], router=fork, result_fork=None,
                              payload=dict(span=3, bytes=bod.copy(), tokens=bod.copy())))
    banks = (['OrientTrunk', 'OrientTrunk'] if post else ['OrientTrunk', 'ModePlan:Abstain'])
    return dict(operational_tape=dict(schema_version=1, prefixes=[dict(parent=None, span=0)], spans=spans),
                oracle_decisions=[decision], capture_row_banks=banks + ['ModePayload:Abstain'] * 2)


def captured_forks(post):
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
            span['text'] = span['text'].replace('ABSTAIN', 'RESULT').replace('to_user', 'result')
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
            for span_id in dec['tape']['turn']:
                raw['prefixes'].append(dict(parent=len(raw['prefixes']) - 1, span=span_id))
            raw['prefixes'].append(dict(parent=len(raw['prefixes']) - 1, span=0))
            current['tape']['history'] = len(raw['prefixes']) - 1
        data['oracle_decisions'].append(current)
    return data


def observation_capture(post):
    import copy
    data = native_capture(post)
    raw = data['operational_tape']
    template = data['oracle_decisions'][0]
    data['oracle_decisions'] = []
    for idx, (kind, body) in enumerate([('catalog', '-- jobs'), ('describe', 'CREATE TABLE jobs(id INT);'), ('read', '1')]):
        text = '<|im_start|>user\n<tool_response>\n' + body + '\n</tool_response><|im_end|>\n'
        span = dict(kind={'ToolObservation': {'turn_index': 0, 'event_id': '', 'route': 'ToDatabase'}},
                    requested_bank='Prefill:ToolObs', resolved_bank='Base', pen='HarnessPen', text=text, token_ids=list(text.encode()))
        raw['spans'].append(span)
        raw['prefixes'].append(dict(parent=0, span=len(raw['spans']) - 1, observation=dict(kind=kind, visible_rows=1, complete=True, wire_sha256=sha256(text.encode()).hexdigest())))
        dec = copy.deepcopy(template)
        dec['reference_step'] = idx
        dec['tape']['history'] = len(raw['prefixes']) - 1
        data['oracle_decisions'].append(dec)
    return data


class OperationalReplayTests(unittest.TestCase):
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

    def test_reject_changed_bytes_bank_prefix_and_body_cursor(self):
        for post in (False, True):
            for change in ('token', 'bank', 'prefix', 'bounds', 'trace'):
                meta = native_capture(post)
                raw, dec = meta['operational_tape'], meta['oracle_decisions'][0]
                if change == 'token':
                    raw['spans'][1]['token_ids'][0] = ord('Z')
                if change == 'bank':
                    raw['spans'][3]['requested_bank'] = 'ModePayload:Ask'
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

        tape, = load_operational_tapes(native_capture(True), ByteTokenizer())
        model, mounts = Model(), []
        end = tape.body_start
        result = replay_tape(model, SimpleNamespace(mount=mounts.append),
                             {'banks': {'ModePayload:Abstain': {}, 'OrientTrunk': {}}}, tape, stop=end)
        self.assertEqual(result.past_key_values, end)
        self.assertEqual(model.pieces, list(tape.ids[:end]))
        self.assertEqual(mounts, ['Base', 'OrientTrunk', 'ModePayload:Abstain'])
        self.assertEqual(model.assert_args, (True, 1))
