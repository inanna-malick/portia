"""Read Rust's interned worker spans and replay their measured token and bank boundaries."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, replace
from functools import lru_cache

import torch

from mech_interp.branch_tree_xray.span_forward import _mount_bank_grad_safe


def _index(number, length, label):
    if type(number) is not int or not 0 <= number < length:
        raise ValueError(f'{label}: index {number!r} outside [0,{length})')
    return number


def _byte_alphabet():
    # Hugging Face ByteLevel represents these bytes literally and the rest above U+00FF.
    literal = [*range(33, 127), *range(161, 173), *range(174, 256)]
    alphabet = {chr(b): b for b in literal}
    for n, b in enumerate(b for b in range(256) if b not in literal):
        alphabet[chr(256 + n)] = b
    return alphabet


_BYTE_ALPHABET = _byte_alphabet()


@dataclass(frozen=True, slots=True)
class ReplaySpan:
    id: int
    bank: str
    role: str
    text: str
    start: int
    stop: int
    marker: int | None
    byte_edges: tuple[int, ...]

    def token_at_byte(self, offset):
        _index(offset, self.byte_edges[-1], 'byte offset in recorded span')
        return self.start + bisect_right(self.byte_edges, offset) - 1


@dataclass(frozen=True, slots=True)
class OperationalTape:
    decision: dict
    ids: tuple[int, ...]
    spans: tuple[ReplaySpan, ...]
    history_size: int
    observations: dict[int, dict]

    @property
    def world_id(self):
        return self.decision['world_id']

    @property
    def fixture(self):
        return f"{self.decision['trajectory_id']}/step-{self.decision['reference_step']}/row-{self.decision['router_row']}"

    def cursor(self, name):
        anchor = self.decision['tape'][name]
        span, = (s for s in self.spans[self.history_size:] if s.id == anchor['span'])
        return span.start + _index(anchor['token'], span.stop - span.start, name)

    @property
    def body_start(self):
        payload = self.decision['tape']['payload']
        return self.spans[self.history_size + 2].start + payload['tokens'][0]


def _span_role(raw):
    kind, = raw['kind']
    if kind == 'ToolObservation':
        return 'tool_obs'
    if kind == 'UserPromptSegment':
        return 'user_prompt'
    if kind != 'AssistantCollapsedSpan':
        raise ValueError(f'unsupported calibration span kind {kind!r}')
    index = raw['kind'][kind]['collapsed_index']
    bank = raw['requested_bank']
    if bank == 'OrientTrunk' and index in (0, 1):
        return 'orient'
    if index == 0 and bank == 'Base':
        return 'think'
    if index == 1 and bank.startswith('ModePlan:'):
        return 'plan'
    if index == 2 and bank.startswith('ModePayload:'):
        return 'payload'
    if index == 3 and bank == 'Base':
        return 'close'
    raise ValueError(f'invalid assistant span index {index} for {bank}')


def _decode_spans(raw_spans, tokenizer):
    added = tokenizer.get_added_vocab()
    added_ids = {i: token.encode() for token, i in added.items()}

    @lru_cache(maxsize=None)
    def piece(token):
        if token in added_ids:
            return added_ids[token]
        value = tokenizer.convert_ids_to_tokens(token)
        if isinstance(value, str) and all(ch in _BYTE_ALPHABET for ch in value):
            return bytes(_BYTE_ALPHABET[ch] for ch in value)
        return tokenizer.decode([token], skip_special_tokens=False, clean_up_tokenization_spaces=False).encode()

    decoded = []
    for index, raw in enumerate(raw_spans):
        ids, text = tuple(raw['token_ids']), raw['text']
        if not ids or any(type(i) is not int or i < 0 or i >= len(tokenizer) for i in ids):
            raise ValueError(f'span {index} has missing or invalid worker token IDs')
        parts = [piece(i) for i in ids]
        if any(not b for b in parts) or b''.join(parts) != text.encode() or tokenizer.decode(
                list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False) != text:
            raise ValueError(f'span {index} checkpoint token bytes differ from recorded worker text')
        edges = [0]
        for b in parts:
            edges.append(edges[-1] + len(b))
        role = _span_role(raw)
        if not raw.get('requested_bank') or not raw.get('resolved_bank') or not raw.get('pen'):
            raise ValueError(f'span {index} lacks worker bank or pen provenance')
        span = ReplaySpan(index, raw['requested_bank'], role, text, 0, len(ids), None, tuple(edges))
        marker = None
        if role == 'orient':
            colon = text.encode().rindex(b'[MODE:') + len(b'[MODE:') - 1
            marker = span.token_at_byte(colon)
        elif role == 'tool_obs':
            close = text.encode().rindex(b'</tool_response>')
            marker = span.token_at_byte(close)
        decoded.append((replace(span, marker=marker), ids))
    return decoded


def load_operational_tapes(meta, tokenizer):
    raw = meta.get('operational_tape')
    if not isinstance(raw, dict) or raw.get('schema_version') != 1:
        raise ValueError('SQL organ fitting requires operational_tape v1; recapture the operational calibration bank')
    decoded = _decode_spans(raw['spans'], tokenizer)
    paths = []
    for index, node in enumerate(raw['prefixes']):
        parent = node['parent']
        prior = () if parent is None else paths[_index(parent, index, 'prefix parent')]
        span_id = _index(node['span'], len(decoded), 'prefix span')
        paths.append(prior + ((span_id, node.get('observation')),))

    tapes = []
    for decision in meta['oracle_decisions']:
        record = decision['tape']
        history = record['history']
        path = () if history is None else paths[_index(history, len(paths), 'decision history')]
        history_size = len(path)
        turn = record['turn']
        if len(turn) != 4:
            raise ValueError('operational decision must preserve the four worker turn spans')
        path += tuple((_index(idx, len(decoded), 'decision turn span'), None) for idx in turn)
        ids, spans, observations = [], [], {}
        for index, (span_id, observation) in enumerate(path):
            span, tokens = decoded[span_id]
            start = len(ids)
            spans.append(replace(span, start=start, stop=start + len(tokens),
                                 marker=None if span.marker is None else start + span.marker))
            if observation is not None:
                if span.role != 'tool_obs':
                    raise ValueError('observation evidence belongs on a tool observation prefix')
                observations[index] = observation
            ids.extend(tokens)
        tape = OperationalTape(decision, tuple(ids), tuple(spans), history_size, observations)
        current = spans[history_size:]
        thought = decision['post_think']
        roles = ['think', 'orient', 'payload', 'close'] if thought is not None else ['orient', 'plan', 'payload', 'close']
        if [s.role for s in current] != roles or current[2].bank != f"ModePayload:{decision['expected_mode']}":
            raise ValueError(f'{tape.fixture}: turn schedule disagrees with decision framing')
        if thought is not None:
            if thought['text'] != current[0].text or tuple(thought['token_ids']) != tuple(ids[current[0].start:current[0].stop]):
                raise ValueError(f'{tape.fixture}: framed post-think trace disagrees with worker span')
        elif current[1].text.removeprefix('\nPlan:').strip() != decision['generated_plan_line'].strip():
            raise ValueError(f'{tape.fixture}: generated plan disagrees with worker span')
        if tape.cursor('router') != next(s.marker for s in current if s.role == 'orient'):
            raise ValueError(f'{tape.fixture}: wrong recorded router fork')
        body = record['payload']
        span = current[2]
        lo, hi = body['tokens']
        if body['span'] != span.id or not 0 <= lo < hi <= len(span.byte_edges) - 1 or list(span.byte_edges[i] for i in (lo, hi)) != body['bytes']:
            raise ValueError(f'{tape.fixture}: payload byte and token boundaries disagree')
        if decision['warranted']:
            tapes.append(tape)
    if not tapes:
        raise ValueError('capture contains no warranted operational replay tapes')
    return tuple(tapes)


@torch.no_grad()
def replay_tape(model, mounter, manifest, tape, *, stop=None, observe=None):
    """Replay through exclusive absolute token stop, maintaining the candidate's KV and banks."""
    end = len(tape.ids) if stop is None else stop
    if not 0 < end <= len(tape.ids):
        raise ValueError(f'{tape.fixture}: invalid replay stop {end}')
    past, active = None, None
    device = next(model.parameters()).device
    for span in tape.spans:
        active = _mount_bank_grad_safe(mounter, manifest, span.bank, active)
        upto = min(span.stop, end)
        tokens = torch.tensor([tape.ids[span.start:upto]], dtype=torch.long, device=device)
        out = model(input_ids=tokens, past_key_values=past, use_cache=True, logits_to_keep=1)
        past = out.past_key_values
        if past is None:
            raise ValueError(f'{tape.fixture}: checkpoint returned no recurrent cache on {span.bank}')
        if observe is not None:
            observe(span, out)
        if upto == end:
            return out
    raise ValueError(f'{tape.fixture}: replay truncated before token {end}')
