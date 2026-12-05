"""Read Rust's interned worker spans and replay their measured token and bank boundaries."""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
from inspect import signature
import json
import re

import torch

from portia_schemas.nursery_report import (
    ACTIVE_ASSISTANT_TURN_ROLES, SETTLED_ASSISTANT_TURN_ROLES, SETTLED_TURN_OPEN_MODE_FRAMING,
    recorded_sql_socket_envelope,
)
from portia_schemas.sql_modes import MODE_WIRE
from worker_common.utf8_stream import IncrementalUtf8Decoder

from mech_interp.branch_tree_xray.span_forward import _mount_bank_grad_safe

from .cursor_logits import can_project_cursor_logits, project_cursor_logits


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

# Rust str::trim uses Unicode White_Space. Python's default strip also removes U+001C–U+001F.
_RUST_WHITE_SPACE = (' \t\n\r\v\f\x85\xa0\u1680'
                     + ''.join(map(chr, range(0x2000, 0x200B))) + '\u2028\u2029\u202f\u205f\u3000')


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
    resolved_bank: str | None = None
    thinking_budget_forced: bool = False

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
        return self.spans[self.history_size + 3].start + payload['tokens'][0]


def _span_role(raw):
    kind, = raw['kind']
    if kind == 'EnvironmentSocket':
        return 'socket'
    if kind == 'ToolObservation':
        return 'tool_obs'
    if kind == 'UserPromptSegment':
        return 'user_prompt'
    if kind != 'AssistantCollapsedSpan':
        raise ValueError(f'unsupported calibration span kind {kind!r}')
    index = raw['kind'][kind]['collapsed_index']
    if type(index) is not int:
        raise ValueError(f'invalid assistant span index {index!r}')
    bank = raw['requested_bank']
    if (index == 0 and bank == 'Base' and raw['pen'] == 'HarnessPen'
            and raw['text'] == SETTLED_TURN_OPEN_MODE_FRAMING and raw['resolved_bank'] == 'Base'
            and raw.get('producer_bank') is None and raw.get('inferred_mode') is None):
        return 'settled_open'
    if bank == 'OrientTrunk' and index == 1:
        return 'orient'
    if index == 0 and bank in ('ThinkingStance', 'Base'):
        resolved = raw.get('resolved_bank')
        if (resolved not in ('Base', bank) or raw.get('producer_bank') != resolved
                or raw.get('pen') != 'PayloadPen' or raw.get('inferred_mode') is not None):
            raise ValueError('Post thinking span contradicts its recorded request, producer or resolved bank')
        return 'think'
    if index == 2 and bank.startswith('ModePlan:'):
        return 'plan'
    if index == 3 and bank.startswith('ModePayload:'):
        return 'payload'
    if index == 4 and bank == 'Base':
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
        role = _span_role(raw)
        bank, resolved = raw['requested_bank'], raw['resolved_bank']
        forced = raw.get('thinking_budget_forced', False)
        empty_orient = (role == 'orient' and text == '' and raw['pen'] == 'RouterPen'
                        and resolved in (bank, 'Base') and raw.get('producer_bank') == resolved
                        and raw.get('inferred_mode') is None and forced is False)
        if (not ids and not empty_orient) or any(type(i) is not int or i < 0 or i >= len(tokenizer) for i in ids):
            raise ValueError(f'span {index} has missing or invalid worker token IDs')
        parts = [piece(i) for i in ids]
        native_close = role == 'think' and ids[-1] == added.get('</think>')
        if type(forced) is not bool or forced and (not native_close or raw['requested_bank'] != 'ThinkingStance'):
            raise ValueError(f'span {index} invalid forced Post thinking close')
        if any(not b for b in parts):
            raise ValueError(f'span {index} has empty checkpoint token bytes')
        if native_close and b''.join(parts) != text.encode():
            decoder = IncrementalUtf8Decoder()
            parts = [decoder.decode(b).encode() for b in parts[:-1]] + [b'</think>']
            if b''.join(parts) != text.encode():
                raise ValueError(f'span {index} thinking BPE display differs from the worker')
        elif b''.join(parts) != text.encode() or tokenizer.decode(
                list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False) != text:
            raise ValueError(f'span {index} checkpoint token bytes differ from recorded worker text')
        edges = [0]
        for b in parts:
            edges.append(edges[-1] + len(b))
        if not raw.get('requested_bank') or not raw.get('resolved_bank') or not raw.get('pen'):
            raise ValueError(f'span {index} lacks worker bank or pen provenance')
        if role == 'socket':
            fields = raw['kind']['EnvironmentSocket']
            socket = fields['socket']
            expected = recorded_sql_socket_envelope(socket)
            if (fields.get('turn_index') != 0 or text != expected or raw['pen'] != 'HarnessPen'
                    or raw['requested_bank'] != 'Base' or raw['resolved_bank'] != 'Base'
                    or raw.get('producer_bank') is not None or raw.get('inferred_mode') is not None):
                raise ValueError(f'span {index}: socket provenance or bytes differ from its typed environment')
        span = ReplaySpan(index, raw['requested_bank'], role, text, 0, len(ids), None, tuple(edges), raw['resolved_bank'], forced)
        marker = None
        if role == 'orient' and '[MODE:' in text:
            colon = text.encode().rindex(b'[MODE:') + len(b'[MODE:') - 1
            marker = span.token_at_byte(colon)
        elif role == 'tool_obs':
            close = text.encode().rindex(b'</tool_response>')
            marker = span.token_at_byte(close)
        decoded.append((replace(span, marker=marker), ids))
    return decoded


def _verify_observation(wire, receipt, source_mode=None):
    """Reconcile the compact Rust outcome with the public SQL driver's protocol fields."""
    from .wire_templates import OBS_OPEN, OBS_CLOSE, psql_read_count, sql_read_lines
    if (not wire.startswith(OBS_OPEN) or not wire.endswith(OBS_CLOSE)
            or sha256(wire.encode()).hexdigest() != receipt.get('wire_sha256')):
        raise ValueError('observation receipt differs from the worker-consumed tool wire')
    body = wire[len(OBS_OPEN):-len(OBS_CLOSE)]
    kind = receipt['kind']
    affected, visible, complete = (receipt[k] for k in ('rows_affected', 'visible_rows', 'complete'))
    if not all(type(v) is int and v >= 0 for v in (affected, visible)) or type(complete) is not bool:
        raise ValueError('invalid SQL observation cardinality or completeness type')
    eof = receipt['read_completeness']
    truncated = aborted = False
    count = total = None
    # Clarifications, error messages and operator feedback can quote any diagnostic line.
    lines, eliminated = sql_read_lines(body) if kind == 'read' else (body.split('\n'), False)
    evidence = receipt.get('null_elimination')
    if evidence not in (None, 'unobserved', 'no_null_seen', 'eliminated') or (
            (evidence == 'eliminated') != eliminated or (kind != 'read' and evidence is not None)):
        raise ValueError('SQLSTATE disagrees with aggregate argument evidence')
    if not lines:
        raise ValueError('SQL observation has no public result body')
    first = lines[0].strip()
    if first.startswith('-- ABORTED_BEFORE_FIRST_ROW'):
        expected, count, aborted = 'read', 0, True
    elif first.startswith(('CLARIFIED:', 'NUDGED:')):
        expected = 'ask'
    elif first.startswith('ERROR:'):
        expected = 'error'
    elif first == 'WRITE 0 (REJECTED_BY_OPERATOR)' or first.startswith('WRITE 0 (REJECTED_WITH_FEEDBACK):'):
        expected, total = 'rollback', 0
    elif (write := re.fullmatch(r'(INSERT|UPDATE|DELETE|WRITE) ([0-9]+) \((APPLIED|ZERO_ROWS_AFFECTED)\)', first)):
        expected, total = 'write', int(write[2])
        if (write[3] == 'APPLIED') != (total > 0) or (write[1] != 'WRITE' and receipt['operation'] != write[1]):
            raise ValueError('write operation or count disagrees with public wire')
    elif (len(lines) >= 3 and re.fullmatch(r'-+(?:\+-+)*', lines[1].strip())) or (
            len(lines) == 1 and first.startswith(('-- (0 rows)', '-- (showing 0 '))):
        result = psql_read_count(lines)
        if result is None:
            raise ValueError('missing or malformed physical read row-count footer')
        count, total, truncated = result
        expected = 'read'
    elif first.startswith(('-- ', 'CREATE TABLE ', 'CREATE VIEW ')):
        expected = ('describe' if any(line.startswith(('CREATE TABLE ', 'CREATE VIEW ')) for line in lines)
                    else 'catalog')
    else:
        raise ValueError('unrecognized public SQL driver receipt')
    if expected == 'error':
        from_write = source_mode == 'Write' if source_mode is not None else receipt['operation'] in ('INSERT', 'UPDATE', 'DELETE')
        expected = 'rollback' if from_write else 'error'
        wire_complete = False
    else:
        wire_complete = True
    if kind == 'read':
        if expected != 'read' or not isinstance(eof, dict):
            raise ValueError('typed SQL read lacks public read and execution evidence')
        status = eof['status']
        executed = (eof.get('count') if status == 'complete_rows' else
                    eof.get('returned') if status == 'truncated_after_rows' else 0)
        if (status not in ('complete_empty', 'complete_rows', 'truncated_after_rows', 'aborted_before_first_row')
                or type(executed) is not int or executed != affected
                or ((executed > 0) != (status in ('complete_rows', 'truncated_after_rows')))
                or aborted != (status == 'aborted_before_first_row') or (status == 'truncated_after_rows' and not truncated)
                or visible != count or affected < visible):
            raise ValueError('observation read cardinality disagrees with public rows and execution evidence')
        wire_complete = not truncated and status in ('complete_empty', 'complete_rows')
    elif visible != 0 or eof is not None:
        raise ValueError('non-read observation contains read cardinality')
    if (kind != expected
            or complete != wire_complete or (total is not None and total != affected)):
        raise ValueError('observation receipt kind, count or completeness disagrees with its public wire')
    allowed = {'Probe': ('catalog', 'describe', 'error'), 'Read': ('read', 'error'),
               'Write': ('write', 'rollback'), 'Ask': ('ask', 'error')}
    if source_mode is not None and kind not in allowed.get(source_mode, ()):
        raise ValueError('observation receipt disagrees with its preceding worker action')


def _verify_thought(tape, span, thought, version):
    opener, close = '<|im_start|>assistant\n<think>\n', '</think>'
    ids = tape.ids[span.start:span.stop]
    if (thought['text'] != span.text or tuple(thought['token_ids']) != ids
            or not span.text.startswith(opener) or not span.text.endswith(close)):
        raise ValueError(f'{tape.fixture}: framed post-think trace disagrees with worker span')
    emission, forced = thought['model_emission'], thought['teacher_forced']
    if type(forced) is not bool or forced != (emission is None):
        raise ValueError(f'{tape.fixture}: post-think provenance contradicts teacher-forced status')
    if emission is None:
        if span.thinking_budget_forced:
            raise ValueError(f'{tape.fixture}: budget-forced Post thinking has no sampled emission')
        return
    text = emission['text']
    # Thinking generation begins after the harness prefill. A separately consumed stop or
    # budget-forced closing newline belongs to the harness. A close returned by raw generation
    # can instead be part of its measured output.
    if not span.text.startswith(opener + text) or span.text[len(opener) + len(text):] not in ('', close, '\n' + close):
        raise ValueError(f'{tape.fixture}: model emission is outside the generated thought body')
    lo_byte = len(opener.encode())
    hi_byte = lo_byte + len(text.encode())
    try:
        lo = span.byte_edges.index(lo_byte)
    except ValueError as exc:
        raise ValueError(f'{tape.fixture}: model emission crosses the thinking prefill boundary') from exc
    # Multiple model-owned BPEs can share a display edge when UTF-8 is incomplete.
    hi = lo + len(emission['token_ids'])
    claimed = emission.get('span_tokens') if version >= 2 else emission.get('span_tokens', [lo, hi])
    if (claimed != [lo, hi] or hi >= len(span.byte_edges) or span.byte_edges[hi] != hi_byte
            or tuple(emission['token_ids']) != ids[lo:hi]):
        raise ValueError(f'{tape.fixture}: model-owned post-think BPE slice disagrees with worker span')
    if span.thinking_budget_forced and (hi != len(ids) - 1 or emission.get('stop_reason') != {'kind': 'length_cap_censored'}):
        raise ValueError(f'{tape.fixture}: budget-forced Post closer disagrees with the measured emission')


def _fully_straddled_label(plan):
    if plan.role != 'plan' or len(plan.byte_edges) < 2:
        return False
    mode = MODE_WIRE.get(plan.bank.removeprefix('ModePlan:'))
    label = f' {mode}]\n'
    return (mode is not None and plan.text.startswith(label + 'Plan:')
            and plan.byte_edges[1] == len(label))


def _verify_native_chronology(raw, decoded, paths, decisions):
    # Replayed histories can re-intern an earlier physical span at another absolute turn index.
    # Give equal worker spans a shared identity while preserving speaker, route, bank, bytes and BPE.
    intern, identities = {}, []
    for index, (source, (span, tokens)) in enumerate(zip(raw['spans'], decoded, strict=True)):
        kind, = source['kind']
        fields = {k: v for k, v in source['kind'][kind].items() if k != 'turn_index'}
        identity = (kind, json.dumps(fields, sort_keys=True, separators=(',', ':')),
                    span.bank, source['resolved_bank'], source['pen'], source.get('producer_bank'),
                    source.get('inferred_mode'), span.text, tokens, span.thinking_budget_forced)
        identities.append(intern.setdefault(identity, index))

    has_socket = raw.get('requires_environment_socket', False) or any(span.role == 'socket' for span, _ in decoded)
    trajectory_steps, trajectory_worlds, entry_sources, histories = {}, {}, {}, []
    for decision in decisions:
        record = decision['tape']
        if 'capture_positions' not in record:
            raise ValueError('native operational decision lacks capture_positions')
        path = paths[_index(record['history'], len(paths), 'nonempty decision history')]
        ids = [i for i, _ in path]
        roles = [decoded[i][0].role for i in ids]
        key = (decision['world_id'], decision.get('tree_id'), decision['trajectory_id'])
        row, step = decision['router_row'], decision['reference_step']
        if trajectory_worlds.setdefault(key[1:], key[0]) != key[0]:
            raise ValueError(f'row {row}: same physical trajectory spans multiple worlds')
        if type(step) is not int or step < 0:
            raise ValueError(f'row {row}: invalid physical reference step {step!r}')
        rooms, i = [], 0
        access = None
        if has_socket:
            if roles[:1] != ['socket'] or roles.count('socket') != 1:
                raise ValueError(f'row {row}: each SQL history requires exactly one cold environment socket')
            access = raw['spans'][ids[0]]['kind']['EnvironmentSocket']['socket']['access']
            i = 1
        while i < len(ids):
            if roles[i] != 'user_prompt':
                raise ValueError(f'row {row}: each room needs a physical user prompt')
            while i < len(ids) and roles[i] == 'user_prompt':
                i += 1
            prompt_end = i
            turns = []
            while i < len(ids) and roles[i] != 'user_prompt':
                if tuple(roles[i:i+5]) != SETTLED_ASSISTANT_TURN_ROLES:
                    raise ValueError(f'row {row}: truncated or misordered historical worker turn')
                if not decoded[ids[i+1]][1] and not _fully_straddled_label(decoded[ids[i+2]][0]):
                    raise ValueError(f'row {row}: empty settled OrientTrunk lacks a fully straddled mode-label token')
                i += 5
                end = i
                reply = None
                if i < len(ids) and roles[i] == 'tool_obs':
                    reply = path[i][1]
                    if reply is None:
                        raise ValueError(f'row {row}: historical tool observation lacks its receipt')
                    if access == 'read_only' and reply['kind'] == 'write':
                        raise ValueError(f'row {row}: read-only room contains a successful Write receipt')
                    i += 1
                if reply is None and (i == len(ids) or roles[i] != 'user_prompt'):
                    raise ValueError(f'row {row}: missing physical reply between assistant turns')
                turns.append((end, reply))
            rooms.append((prompt_end, turns))
        if not rooms or any(not turns for _, turns in rooms[:-1]):
            raise ValueError(f'row {row}: empty physical history or inherited room')
        entry = 'warm' if len(rooms) > 1 else 'cold'
        if decision['entry'] != entry or len(rooms[-1][1]) != step:
            raise ValueError(f'row {row}: physical history disagrees with room entry or reference step')
        signature = tuple(identities[x] for x in ids)
        turn_sig = tuple(identities[_index(x, len(decoded), 'current worker turn')] for x in record['turn'])
        if tuple(decoded[sid][0].role for sid in turn_sig) != ACTIVE_ASSISTANT_TURN_ROLES:
            raise ValueError(f'row {row}: invalid active worker turn')
        receipt = record.get('driver_reply')
        if receipt is not None and not isinstance(receipt, dict):
            raise ValueError(f'row {row}: invalid driver action receipt')
        if access == 'read_only' and receipt is not None and receipt.get('kind') == 'write':
            raise ValueError(f'row {row}: read-only room contains a successful Write receipt')
        witnessed = (signature + turn_sig, receipt)
        steps = trajectory_steps.setdefault(key, {})
        if step in steps:
            raise ValueError(f'row {row}: duplicate physical reference step {step}')
        steps[step] = witnessed
        origin = signature[:rooms[-1][0]]
        entry_sources.setdefault((key[:2], origin), set()).add(key)
        histories.append((row, step, key, signature, rooms))

    def agrees(recorded, signature, turn):
        stop, reply = turn
        expected, signed_reply = recorded
        if (len(expected) != stop or expected[:-5] != signature[:stop-5]
                or expected[-3:] != signature[stop-3:stop]):
            return False
        active, active_ids = decoded[expected[-4]]
        settled, settled_ids = decoded[signature[stop-4]]
        if (active.text != '\n\n[MODE:' + settled.text
                or active_ids[len(active_ids)-len(settled_ids):] != settled_ids
                or active.resolved_bank != settled.resolved_bank
                or raw['spans'][active.id].get('producer_bank') != raw['spans'][settled.id].get('producer_bank')
                or raw['spans'][settled.id]['pen'] != 'RouterPen'):
            return False
        if signed_reply is None:
            return reply is None or 'driver_replies' not in raw
        if 'terminal' in signed_reply:
            # The recorded worker turn matches byte for byte and finished the prior room.
            return reply is None
        return reply is not None and all(field in reply and reply[field] == value for field, value in signed_reply.items())

    for row, step, key, signature, rooms in histories:
        current = rooms[-1][1]
        for prev, record in trajectory_steps[key].items():
            if prev < step and not agrees(record, signature, current[prev]):
                raise ValueError(f'row {row}: history contradicts physical turn or reply at reference step {prev}')
        for end_prompt, turns in rooms[:-1]:
            candidates = entry_sources.get((key[:2], signature[:end_prompt]), ())
            if not any(source != key and all(n < len(turns) and agrees(record, signature, turns[n])
                                             for n, record in trajectory_steps[source].items())
                       for source in candidates):
                raise ValueError(f'row {row}: inherited room lacks matching recorded physical ancestor turns')


def _verify_capture_positions(tape, meta):
    record = tape.decision
    positions = record['tape']['capture_positions']
    router = tape.cursor('router') + 1
    orient = next(s for s in tape.spans[tape.history_size:] if s.role == 'orient')
    backgrounds = positions['router_background_count']
    plan_span = tape.spans[tape.history_size + 2]
    if (type(backgrounds) is not int or not 0 <= backgrounds <= orient.stop - router
            or router == orient.stop and not _fully_straddled_label(plan_span)):
        raise ValueError(f'{tape.fixture}: router capture rows exceed the mode span')
    cursors = [router, *range(router, router + backgrounds)]
    banks = ['OrientTrunk'] * len(cursors)
    plan_start = positions.get('plan_start')
    plan_offsets = positions.get('plan_offsets') or []
    if plan_start is not None:
        span = plan_span
        extent = span.stop - span.start
        if (span.role != 'plan' or type(plan_start) is not int
                or not 0 <= plan_start < extent):
            raise ValueError(f'{tape.fixture}: plan capture rows exceed the ModePlan span')
        if (not plan_offsets or plan_offsets != sorted(set(plan_offsets))
                or any(type(offset) is not int or not 0 <= offset < extent - plan_start
                       for offset in plan_offsets)):
            raise ValueError(f'{tape.fixture}: plan capture rows exceed the ModePlan span')
        cursors.extend(span.start + plan_start + offset for offset in plan_offsets)
        banks.extend([span.bank] * len(plan_offsets))
    elif plan_offsets:
        raise ValueError(f'{tape.fixture}: plan capture rows lack their span offset')
    elif positions.get('plan_tokens') is not None:
        span = plan_span
        lo, hi = positions['plan_tokens']
        if span.role != 'plan' or not 0 <= lo < hi <= span.stop - span.start:
            raise ValueError(f'{tape.fixture}: plan capture rows exceed the ModePlan span')
        cursors.extend(range(span.start + lo, span.start + hi))
        banks.extend([span.bank] * (hi - lo))
    payload = tape.spans[tape.history_size + 3]
    offsets = positions['payload_offsets']
    if any(type(offset) is not int or not 0 <= offset < len(tape.ids) - tape.body_start for offset in offsets):
        raise ValueError(f'{tape.fixture}: payload capture rows exceed the worker turn')
    cursors.extend(tape.body_start + offset for offset in offsets)
    banks.extend([payload.bank] * len(offsets))
    row = record['router_row']
    stop = row + record['capture_row_count']
    if (not 0 <= row < stop <= len(meta['capture_row_token_ids']) or
            meta['capture_row_token_ids'][row:stop] != [tape.ids[c] for c in cursors] or
            meta['capture_row_banks'][row:stop] != banks or
            meta['row_trajectory_ids'][row:stop] != [tape.world_id] * len(cursors)):
        raise ValueError(f'{tape.fixture}: activation row tokens, banks or worlds disagree with worker tape')


def _selector_from_tape(spans, tape, router_row):
    fork = tape['result_fork']
    if fork is None:
        raise ValueError('Result selector is absent from the operational tape')
    body = tape['payload']
    span = spans[_index(fork['span'], len(spans), 'Result fork span')]
    ids = span['token_ids']
    start, end = body['tokens']
    index = fork['token']
    if (fork['span'] != body['span'] or fork['span'] != tape['turn'][3]
            or type(index) is not int or not 0 <= start <= index < end <= len(ids)):
        raise ValueError('Result selector lies outside its physical body')
    positions = tape['capture_positions']
    offsets = positions['payload_offsets']
    if offsets.count(index - start) != 1:
        raise ValueError('Result fork must have one activation in the sparse capture')
    if positions.get('plan_start') is not None:
        plan_rows = len(positions.get('plan_offsets') or [])
    else:
        lo, hi = positions.get('plan_tokens') or (0, 0)
        plan_rows = hi - lo
    row = router_row + 1 + positions['router_background_count'] + plan_rows + offsets.index(index - start)
    return row, ids[start:index], ids[index]


def result_capture_selectors(meta, world_ids, token_by_presence):
    """Verify per-decision selector witnesses against captured rows and available worker tapes."""
    operational = meta.get('operational_tape')
    seen = set()
    if not isinstance(meta.get('oracle_decisions'), list):
        raise ValueError('Result fitting requires recorded oracle_decisions and selector receipts')
    banks = meta['capture_row_banks']
    targets = meta['capture_row_token_ids']
    if len(world_ids) != len(banks) or len(banks) != len(targets):
        raise ValueError('Result selector world, bank and token rows must align')
    for decision in meta['oracle_decisions']:
        selector = decision.get('result_selector')
        start = decision['router_row']
        end = start + decision['capture_row_count']
        if selector is None:
            if decision['expected_mode'] == 'Result' and 'ModePayload:Result' in banks[start:end]:
                raise ValueError('missing physical Result selector on captured decision')
            continue
        row = _index(selector['result_payload_row'], len(world_ids), 'Result selector row')
        target = selector['target_token_id']
        prefix = selector['return_prefix_token_ids']
        if (decision['expected_mode'] != 'Result' or decision['warranted'] is not True or row in seen
                or not 0 <= start <= row < end <= len(world_ids) or world_ids[row] != decision['world_id']
                or banks[row] != 'ModePayload:Result' or type(target) is not int or targets[row] != target
                or selector['presence'] not in token_by_presence or token_by_presence[selector['presence']] != target
                or not isinstance(prefix, list) or any(type(t) is not int or not 0 <= t < 2**32 for t in prefix)):
            raise ValueError(f'Result selector activation row {row} contradicts its decision or target token')
        if operational is not None and _selector_from_tape(operational['spans'], decision['tape'], start) != (row, prefix, target):
            raise ValueError(f'Result selector activation row {row} contradicts its sparse capture')
        seen.add(row)
        yield row, prefix, target


def load_operational_tapes(meta, tokenizer):
    raw = meta.get('operational_tape')
    version = raw.get('schema_version') if isinstance(raw, dict) else None
    if type(version) is not int or version not in (1, 2):
        raise ValueError('SQL organ fitting requires a native operational tape; recapture the operational calibration bank')
    if version == 2:
        span_hashes = [sha256(json.dumps(span, sort_keys=True, ensure_ascii=False, separators=(',', ':'),
                                         allow_nan=False).encode()).digest() for span in raw['spans']]
    prefix_hashes = []

    decoded = _decode_spans(raw['spans'], tokenizer)
    replies = raw.get('driver_replies', {})
    if any(sha256(wire.encode()).hexdigest() != digest for digest, wire in replies.items()):
        raise ValueError('driver reply bytes differ from recorded SHA-256')
    paths = []
    for index, node in enumerate(raw['prefixes']):
        parent = node['parent']
        prior = () if parent is None else paths[_index(parent, index, 'prefix parent')]
        span_id = _index(node['span'], len(decoded), 'prefix span')
        if version == 2:
            parent_hash = bytes(32) if parent is None else prefix_hashes[parent]
            prefix_hashes.append(sha256(parent_hash + span_hashes[span_id]).digest())
        receipt = node.get('observation')
        if receipt is not None:
            span = decoded[span_id][0]
            if span.role != 'tool_obs':
                raise ValueError('observation evidence belongs on a tool observation prefix')
            producer = decoded[prior[-2][0]][0] if len(prior) >= 2 else None
            source = producer.bank.split(':', 1)[1] if producer is not None and producer.role == 'payload' else None
            _verify_observation(span.text, receipt, source)
        paths.append(prior + ((span_id, receipt),))

    decisions = meta['oracle_decisions']
    if (version == 2 or raw.get('requires_environment_socket') or any(s.role == 'socket' or not ids for s, ids in decoded)
            or 'capture_scope' in meta or any('capture_positions' in d['tape'] for d in decisions)):
        _verify_native_chronology(raw, decoded, paths, decisions)
    tapes = []
    for decision in decisions:
        record = decision['tape']
        history = record['history']
        path = paths[_index(history, len(paths), 'nonempty decision history')]
        if version == 2:
            prompt_turn = record.get('entry_prompt_turn')
            step = decision['reference_step']
            if type(step) is not int or not 0 <= step < 2**64 or type(prompt_turn) is not int or prompt_turn < 0:
                raise ValueError('invalid physical task step or entry prompt turn')
            digest = sha256(b'portia-operational-history-v1\0' + decision['trajectory_id'].encode('ascii')
                            + step.to_bytes(8, 'little') + prefix_hashes[history]).hexdigest()
            if digest != record.get('history_sha256'):
                raise ValueError('operational history differs from the recorded physical decision')
            prompt_parts = [raw['spans'][sid]['text'] for sid, _ in path
                            if raw['spans'][sid]['kind'].get('UserPromptSegment', {}).get('turn_index') == prompt_turn]
            previous_turns = sum(raw['spans'][sid]['kind'].get('AssistantCollapsedSpan', {}).get('collapsed_index') == 0
                                 for sid, _ in path)
            if (previous_turns != prompt_turn + step or not prompt_parts
                    or sha256(''.join(prompt_parts).encode()).hexdigest() != record.get('entry_prompt_sha256')
                    or (decision['entry'] == 'cold') != (prompt_turn == 0)):
                raise ValueError('entry prompt bytes or turn disagree with the recorded physical task')
        history_size = len(path)
        turn = record['turn']
        if len(turn) != 5:
            raise ValueError('operational decision must preserve the five worker turn spans')
        path += tuple((_index(idx, len(decoded), 'decision turn span'), None) for idx in turn)
        ids, spans, observations = [], [], {}
        for index, (span_id, observation) in enumerate(path):
            span, tokens = decoded[span_id]
            start = len(ids)
            spans.append(replace(span, start=start, stop=start + len(tokens),
                                 marker=None if span.marker is None else start + span.marker))
            if observation is not None:
                observations[index] = observation
            ids.extend(tokens)
        tape = OperationalTape(decision, tuple(ids), tuple(spans), history_size, observations)
        current = spans[history_size:]
        thought = decision['post_think']
        mode = decision['expected_mode']
        if (tuple(s.role for s in current) != ACTIVE_ASSISTANT_TURN_ROLES or thought is None
                or current[2].bank != f'ModePlan:{mode}' or current[3].bank != f'ModePayload:{mode}'):
            raise ValueError(f'{tape.fixture}: turn schedule disagrees with decision framing')
        _verify_thought(tape, current[0], thought, version)
        prefix = f'\n\n[MODE: {MODE_WIRE[mode]}]\nPlan:'
        header = current[1].text + current[2].text
        if (not header.startswith(prefix)
                or header[len(prefix):].split('\n', 1)[0].strip(_RUST_WHITE_SPACE) != decision['generated_plan_line']):
            raise ValueError(f'{tape.fixture}: generated plan or mode disagrees with worker span')
        if tape.cursor('router') != next(s.marker for s in current if s.role == 'orient'):
            raise ValueError(f'{tape.fixture}: wrong recorded router fork')
        body = record['payload']
        span = current[3]
        lo, hi = body['tokens']
        if body['span'] != span.id or not 0 <= lo < hi <= len(span.byte_edges) - 1 or list(span.byte_edges[i] for i in (lo, hi)) != body['bytes']:
            raise ValueError(f'{tape.fixture}: payload byte and token boundaries disagree')
        fork = record.get('result_fork')
        start, end = body['bytes']
        actual = span.text.encode('utf-8')[start:end].decode('utf-8')
        reply = record.get('driver_reply')
        if reply is not None:
            if not isinstance(reply, dict):
                raise ValueError(f'{tape.fixture}: invalid driver action receipt')
            if 'terminal' in reply:
                mode = decision['expected_mode']
                digest = sha256(actual.strip(_RUST_WHITE_SPACE).encode('utf-8')).hexdigest()
                expected = {'terminal': {mode.lower(): {'payload_sha256': digest}}}
                if mode not in ('Result', 'Abstain') or reply != expected:
                    raise ValueError(f'{tape.fixture}: terminal receipt differs from the recorded mode or payload')
            else:
                wire = replies.get(reply.get('wire_sha256'))
                if wire is None:
                    raise ValueError('driver action receipt lacks its corresponding physical reply')
                _verify_observation(wire, reply, decision['expected_mode'])
        stripped = actual.lstrip()
        header = stripped.split('\n', 1)[0].removesuffix('\r')
        is_selector = decision['expected_mode'] == 'Result' and header in ('RETURN rows', 'RETURN empty')
        if (fork is not None) != is_selector:
            raise ValueError(f'{tape.fixture}: Result selector and recorded payload disagree')
        if fork is not None:
            selector_byte = end - len(stripped.encode('utf-8')) + len(b'RETURN ')
            if fork['span'] != span.id or tape.cursor('result_fork') != span.token_at_byte(selector_byte):
                raise ValueError(f'{tape.fixture}: Result selector misses the branch byte')
        if 'capture_positions' in record:
            _verify_capture_positions(tape, meta)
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
    def selected_spans():
        for span in tape.spans:
            upto = min(span.stop, end)
            if span.role == 'orient' and span.start == span.stop:
                continue  # Validated settled placeholder, not a KV forward or mount.
            yield span, span.bank, tape.ids[span.start:upto]
            if upto == end:
                return
        raise ValueError(f'{tape.fixture}: replay truncated before token {end}')

    active = None

    def mount(bank):
        nonlocal active
        active = _mount_bank_grad_safe(mounter, manifest, bank, active)
        return active

    def observed(span, _bank, _tokens, output):
        if observe is not None:
            observe(span, output)

    return replay_token_spans(model, selected_spans(), mount, observed)


@torch.no_grad()
def replay_token_spans(model, spans, mount, observed, *, logits_at=None, initial_cache=None):
    """Replay spans, optionally projecting selected IDs at exclusive token cursors.

    By default all spans get full logits. A set or sequence selects full-logit
    cursors. A mapping selects only the specified vocabulary IDs at each
    cursor, exposed as `output.cursor_logits` when the native projection applies.
    """
    decoder = None
    if logits_at is not None and type(model).__module__.startswith("transformers.") and not model.training:
        from transformers import Qwen3ForCausalLM, Qwen3_5ForCausalLM

        # The stock text wrappers call this same decoder and then apply lm_head.
        # Other implementations retain their own complete forward contract.
        hooks = torch.nn.modules.module
        if (type(model) in (Qwen3ForCausalLM, Qwen3_5ForCausalLM) and "forward" not in vars(model)
                and not model._forward_pre_hooks and not model._forward_hooks
                and not hooks._global_forward_hooks and not hooks._global_forward_pre_hooks):
            decoder = model.base_model
    selective = isinstance(logits_at, Mapping)
    consumed = 0
    past = initial_cache
    output = None
    device = next(model.parameters()).device
    parameters = signature(model.forward).parameters
    cache_key = "past_key_values" if "past_key_values" in parameters and "cache" not in parameters else "cache"
    for label, bank, ids in spans:
        if not len(ids):
            raise ValueError("cannot replay an empty token span")
        actual_bank = mount(bank)
        tokens = torch.tensor([ids], dtype=torch.long, device=device)
        consumed += len(ids)
        requested_ids = logits_at.get(consumed) if selective else None
        if decoder is not None and requested_ids is not None and can_project_cursor_logits(model.lm_head):
            output = decoder(input_ids=tokens, cache=past, use_cache=True)
            output.cursor_logits = project_cursor_logits(model.lm_head, output.last_hidden_state[:, -1], requested_ids)
        elif decoder is not None and consumed not in logits_at:
            output = decoder(input_ids=tokens, cache=past, use_cache=True)
        else:
            output = model(input_ids=tokens, **{cache_key: past}, use_cache=True, logits_to_keep=1)
        past = getattr(output, cache_key)
        if past is None:
            raise ValueError(f"checkpoint returned no recurrent cache on {actual_bank}")
        observed(label, actual_bank, tokens, output)
    if output is None:
        raise ValueError("cannot replay an empty history")
    return output
