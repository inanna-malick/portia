"""Capture wire styles, token alignment and the frozen SQL Result fork."""
from itertools import groupby
import re

from portia_schemas.capture_and_plan import is_post_think_capture


PRE_THINK_WIRE_STYLE = "pre_think_with_plan"
POST_THINK_WIRE_STYLE = "post_think_direct"
QWEN_STOP_MARKERS = ('<|im_start|>', '<|im_end|>', '<|endoftext|>')

OBS_OPEN = "<|im_start|>user\n<tool_response>\n"
OBS_CLOSE = "\n</tool_response><|im_end|>\n"


def resolve_qwen_wire_style(*, wire_style=None, model_id=None, meta=None):
    if wire_style is not None:
        norm = str(wire_style).strip().lower()
        if norm in (PRE_THINK_WIRE_STYLE, POST_THINK_WIRE_STYLE):
            return norm
        raise ValueError(f"unsupported Qwen wire_style: {wire_style!r}")
    if is_post_think_capture(meta, model_id=model_id):
        return POST_THINK_WIRE_STYLE
    return PRE_THINK_WIRE_STYLE


def valid_warm_thought(text):
    return isinstance(text, str) and bool(text.strip()) and not any(
        marker in text.lower() for marker in (*QWEN_STOP_MARKERS, '<think', '</think', '\0'))


def encoded_offsets(tokenizer, wire):
    encoded = tokenizer(wire, add_special_tokens=False, return_offsets_mapping=True)
    return encoded['input_ids'], encoded['offset_mapping']


def at_char(offsets, pos, anchor, fixture):
    for index, (start, end) in enumerate(offsets):
        if start <= pos < end:
            return index
    raise ValueError(f'{fixture}: no token covers {anchor} at character offset {pos}')


def _check_fork(spec, prefix):
    offset = spec['fork_token_offset']
    minimum = spec['min_span_tokens']
    if type(offset) is not int or type(minimum) is not int or not 0 <= offset == len(prefix) or minimum <= offset + 1:
        raise ValueError(f"invalid RETURN fork offset/minimum span: {spec}")
    rows_id = spec['promote_token_id']
    empty_id, = spec['suppress_token_ids']
    if rows_id == empty_id or any(type(token) is not int or token < 0 for token in (*prefix, rows_id, empty_id)):
        raise ValueError('invalid RETURN fork token IDs')
    return rows_id, empty_id


def result_contract(plan, tokenizer):
    spec = plan['payload_diodes']['result_array_open_diode']
    prefixes = []
    for branch, target in [('rows', spec['promote_token_id']), ('empty', spec['suppress_token_ids'][0])]:
        wire = 'RETURN ' + branch
        ids, offsets = encoded_offsets(tokenizer, wire)
        cursor = at_char(offsets, len('RETURN '), branch, 'Result selector')
        if ids[cursor] != target:
            raise ValueError(f"plan token {target} disagrees with checkpoint at the {branch!r} fork")
        prefixes.append(ids[:cursor])
    if prefixes[0] != prefixes[1]:
        raise ValueError('Result alternatives lack a shared token prefix at the selector')
    prefix = prefixes[0]
    _check_fork(spec, prefix)
    return {**spec, 'return_prefix_token_ids': prefix}


def _check_competitor_rows(mapping, row_count):
    """Validate the JSON encoding of the Rust row-index-to-TokenId map."""
    if not isinstance(mapping, dict):
        raise ValueError('competitor_by_row must be a JSON object')
    max_digits = len(str(row_count))
    for key, token in mapping.items():
        if (not isinstance(key, str) or len(key) > max_digits or not re.fullmatch(r'0|[1-9][0-9]*', key)
                or int(key) >= row_count):
            raise ValueError(f'competitor_by_row: expected a canonical decimal key in [0, {row_count})')
        if type(token) is not int or not 0 <= token < (1 << 32):
            raise ValueError(f'competitor_by_row[{key}]: expected an unsigned 32-bit integer token ID')


def result_rows(meta, world_ids, fork, tokenizer):
    """Label only the RETURN fork; all line-two tokens (including `Summary: `) are interior."""
    banks = meta['capture_row_banks']
    tokens = meta['capture_row_token_ids']
    if not len(world_ids) == len(banks) == len(tokens):
        raise ValueError('capture bank, target token and world rows must align')
    row_count = len(banks)
    if any(type(token) is not int or token < 0 for token in tokens):
        raise ValueError('invalid capture row token IDs')

    def checked_indices(record, field):
        indices = record[field]
        if not isinstance(indices, list) or any(type(index) is not int or not 0 <= index < row_count for index in indices):
            raise ValueError(f'{field}: expected integer capture indices in [0, {row_count})')
        return indices

    for obligation in meta.get('obligations', []):
        for field in ('positive_prompt_indices', 'negative_prompt_indices', 'background_prompt_indices'):
            if field in obligation:
                checked_indices(obligation, field)
        for record in (obligation, obligation.get('readout_contrast') or {}):
            if 'competitor_by_row' in record:
                _check_competitor_rows(record['competitor_by_row'], row_count)
    rows_id, empty_id = _check_fork(fork, fork['return_prefix_token_ids'])
    labels = {rows_id: set(checked_indices(meta, 'nonempty_result_fork_rows')),
              empty_id: set(checked_indices(meta, 'empty_result_fork_rows'))}
    if meta.get('operational_tape') is not None:
        from .operational_replay import result_capture_selectors
        found = {key: set() for key in labels}
        for row, prefix, target in result_capture_selectors(meta, world_ids):
            if tuple(prefix) != tuple(fork['return_prefix_token_ids']) or target not in labels:
                raise ValueError(f'Result row {row}: physical selector differs from the calibrated fork')
            found[target].add(row)
        if found != labels or not all(found.values()):
            raise ValueError('missing, stale, or overlapping capture Result fork labels')
        selectors = set.union(*found.values())
        interior = [i for i, bank in enumerate(banks) if bank == 'ModePayload:Result' and i not in selectors]
        return found, interior
    found = {key: set() for key in labels}
    interior = []
    for (_, bank), run in groupby(range(len(banks)), key=lambda i: (world_ids[i], banks[i])):
        if bank != 'ModePayload:Result':
            continue
        indices = list(run)
        if len(indices) < fork['min_span_tokens']:
            raise ValueError(f"short Result capture span at {indices[0]}")
        cursor = indices[fork['fork_token_offset']]
        if tokens[indices[0]:cursor] != fork['return_prefix_token_ids']:
            raise ValueError(f"Result row {indices[0]}: wrong token prefix before RETURN fork")
        target = tokens[cursor]
        if target not in labels or cursor not in labels[target]:
            raise ValueError(f"Result row {cursor}: wrong token/label for v5 RETURN fork ({target})")
        following = tokenizer.decode([tokens[cursor + 1]], clean_up_tokenization_spaces=False)
        if not following.startswith('\n'):
            raise ValueError(f'Result row {cursor + 1}: expected newline after RETURN branch')
        found[target].add(cursor)
        interior.extend(i for i in indices if i != cursor)
    if found != labels or not all(found.values()):
        raise ValueError('missing, stale, or overlapping capture Result fork labels')
    return found, interior
