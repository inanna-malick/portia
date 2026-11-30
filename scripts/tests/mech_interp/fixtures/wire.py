"""Archived test conversations exercising SQL framing and ownership at BPE boundaries."""
from typing import NamedTuple

import duckdb
import torch

from mech_interp.sql_organs.machine1_deltanet_eyelid import Machine1ReplayError
from mech_interp.branch_tree_xray.lineage import (
    POST_THINK_MODE_OPEN_FRAMING,
    POST_THINK_TURN_OPEN_PREFILL,
    TURN_OPEN_PREFILL,
    resolve_qwen35_header,
)
from mech_interp.branch_tree_xray.span_forward import _IncrementalSpanScheduledModelProxy, _segment_wire_text_into_spans
from mech_interp.sql_organs.wire_templates import (
    OBS_CLOSE, OBS_OPEN, POST_THINK_WIRE_STYLE, PRE_THINK_WIRE_STYLE, QWEN_STOP_MARKERS,
    at_char, encoded_offsets, resolve_qwen_wire_style, result_contract, result_rows, valid_warm_thought,
)


def router_turn_open_prefill(wire_style=PRE_THINK_WIRE_STYLE, *, short_thought='Inspect the observation.', cold=False):
    style = resolve_qwen_wire_style(wire_style=wire_style)
    if style == PRE_THINK_WIRE_STYLE:
        return "<|im_start|>assistant\n<think>\n[MODE:"
    if cold:
        return "<|im_start|>assistant\n<think>\n\n</think>\n[MODE:"
    if not valid_warm_thought(short_thought):
        raise ValueError("PostThinkDirect router prefill requires recorded short_thought")
    body = short_thought if short_thought.endswith("\n") else short_thought + "\n"
    return f"<|im_start|>assistant\n<think>\n{body}</think>\n[MODE:"


def assistant_turn(mode, plan, tag, payload, *, wire_style=PRE_THINK_WIRE_STYLE, cold=False):
    style = resolve_qwen_wire_style(wire_style=wire_style)
    if style == POST_THINK_WIRE_STYLE:
        opener = router_turn_open_prefill(style, short_thought=plan, cold=cold)
        return f"{opener} {mode}]\n<{tag}>\n{payload}\n</{tag}><|im_end|>\n"
    return f"<|im_start|>assistant\n<think>\n[MODE: {mode}]\nPlan: {plan}\n</think>\n<{tag}>\n{payload}\n</{tag}><|im_end|>\n"


def tool_response(body):
    body.encode('utf-8', errors='strict')
    reserved = ('<|', '|>', '</', '<tool_response', '<schema', '<think', '<sql>', '<result>', '<to_user>', '\0', '\u200b')
    lowered = body.lower()
    if any(marker in lowered for marker in reserved):
        raise ValueError('reserved framing in synthetic tool response')
    return OBS_OPEN + body + OBS_CLOSE


def contained_tokens(offsets, lo, hi):
    indices = [idx for idx, (start, end) in enumerate(offsets) if lo <= start < end <= hi]
    if len(indices) < 4 or indices[-1] - indices[0] + 1 != len(indices):
        raise ValueError(f"insufficient contiguous tokens inside DDL body [{lo}, {hi}): {indices}")
    return indices[0], indices[-1] + 1


CAL_JOIN_SYNTH_SCHEMAS = (
    ("kiln_batches", "pyro_readings", "batch_no", "soak_deg", "lot_tag"),
    ("webhook_jobs", "retry_attempts", "job_no", "max_cap", "hook_ref"),
    ("aquifer_wells", "pump_readings", "well_no", "flow_lps", "basin_code"),
    ("fermenter_tanks", "brix_samples", "tank_no", "brix_val", "yeast_lot"),
    ("glacier_stakes", "ablation_logs", "stake_no", "melt_mm", "zone_code"),
    ("loom_beams", "shuttle_picks", "beam_no", "tension_n", "mill_tag"),
)

def sql_turn(mode, plan, sql, *, wire_style=PRE_THINK_WIRE_STYLE, cold=False):
    return assistant_turn(mode, plan, 'sql', f'{sql};', wire_style=wire_style, cold=cold)


def identifiers(names):
    names = tuple(names)
    if not all(isinstance(name, str) and name.isascii() and name.isidentifier() for name in names):
        raise ValueError('expected simple ASCII identifiers')
    return names


def _calibration_schema(schema):
    names = identifiers(schema)
    if names not in CAL_JOIN_SYNTH_SCHEMAS:
        raise ValueError(f'unsupported calibration schema: {names!r}')
    return names


def _catalog_turn(table, child, pk, parent_rows, *, wire_style=PRE_THINK_WIRE_STYLE):
    lines = [(table, f'-- {table} ({parent_rows} rows, pk: {pk})'),
             (child, f'-- {child} (1 rows, pk: seq_no, fk: {pk} -> {table}.{pk})')]
    catalog = '\n'.join(line for _, line in sorted(lines))
    return sql_turn('PROBE', 'List tables.', 'SHOW TABLES', wire_style=wire_style, cold=True) + tool_response(catalog)


def ddl_sketch(table, rows, declarations):
    lines = [f"  {decl}{',' if index + 1 < len(declarations) else ''}" + (f"  -- {stats}" if stats else "")
             for index, (decl, stats) in enumerate(declarations)]
    return f"-- table: {table} ({rows} rows)\nCREATE TABLE {table} (\n" + "\n".join(lines) + "\n);"


def psql_rows(columns, rows):
    """Rust psql_header/row/footer; REAL fixtures use half-integers in [-1e6, 1e6]."""
    columns = identifiers(columns)
    def cell(value):
        if value is None:
            return 'NULL'
        if type(value) is float:
            if not (abs(value) <= 1_000_000 and (2 * value).is_integer()):
                raise ValueError('REAL outside canonical half-integer fixture subset')
            return format(value or 0.0, '.1f')
        if type(value) is int:
            if not -(1 << 63) <= value < (1 << 63):
                raise ValueError('expected signed i64 synthetic cells')
            return str(value)
        if isinstance(value, str) and not any(ch in value for ch in '\n\r\t'):
            value.encode('utf-8', errors='strict')
            return "'" + value.replace("'", "''") + "'"
        raise ValueError('unsupported synthetic cell')
    if not columns and rows:
        raise ValueError("data without columns")
    lines = []
    if columns:
        lines += [" " + " | ".join(columns) + " ", "+".join("-" * (len(col) + 2) for col in columns)]
    for row in rows:
        if len(row) != len(columns):
            raise ValueError("invalid synthetic row width")
        lines.append(" " + " | ".join(map(cell, row)) + " ")
    lines.append(("" if columns else "-- ") + f"({len(rows)} rows)")
    return "\n".join(lines)


def psql_int_rows(columns, rows):
    """Format unquoted ASCII identifiers and signed SQL integers without coercion."""
    rows = [tuple(row) for row in rows]
    if any(type(cell) is not int for row in rows for cell in row):
        raise ValueError('expected signed i64 synthetic cells')
    return psql_rows(columns, rows)


def machine1_wire(idx, schema, *, wire_style=PRE_THINK_WIRE_STYLE):
    style = resolve_qwen_wire_style(wire_style=wire_style)
    table, other, pk, num, txt = _calibration_schema(schema)
    if type(idx) is not int or idx < 0:
        raise ValueError('expected nonnegative integer calibration index')
    count = 2 + idx % 5
    ids = [10 * (row + 1) + idx for row in range(count + 1)]
    absent = 9999 if 9999 not in ids else 0
    labels = [None if row % 2 else "O'Brien" for row in range(count)]
    key_stats = ('vals: ' + ', '.join(map(str, ids)) if len(ids) <= 6 else
                 f'range: {ids[0]}..{ids[-1]} ({len(ids)} distinct)')
    sketch = ddl_sketch(table, len(ids), [
        (f"{pk} INTEGER PRIMARY KEY", key_stats),
        (f"{num} INTEGER", "vals: 42, 50"), (f"{txt} TEXT", None), (f"CHECK ({num} >= 0)", None),
    ])
    sketch += f"\n-- referenced_by: {other}.{pk} -> {pk}"
    request = (f"Update {num} in {table} using {other}." if idx % 2 else f"Inspect {table} and {other}.")
    desc = (f"<|im_start|>user\n{request}<|im_end|>\n" + _catalog_turn(table, other, pk, len(ids), wire_style=style) +
            sql_turn("PROBE", f"Inspect {table}.", f"DESCRIBE {table}", wire_style=style) + tool_response(sketch))
    cols = (pk, num)
    select = f"SELECT {pk}, {num} FROM {table} WHERE "
    if idx % len(CAL_JOIN_SYNTH_SCHEMAS) == 0:
        candidate_sql, key_ref = select + f"{num} = 50", pk
        candidate_cols, candidates = cols, [(key, 50) for key in ids[1:]]
    else:
        candidate_sql = f'SELECT "{pk}", "{num}", "{txt}", "{num}" / 4.0 AS ratio FROM "{table}" WHERE "{num}" = 50'
        key_ref = f'"{pk}"'
        candidate_cols = (*cols, txt, 'ratio')
        candidates = [(key, 50, label, 12.5) for key, label in zip(ids[1:], labels)]

    def candidate_read(key=None):
        predicate = '' if key is None else f' AND {key_ref} = {key}'
        rows = candidates if key is None else [row for row in candidates if row[0] == key]
        return candidate_sql + predicate + f' ORDER BY {key_ref}', psql_rows(candidate_cols, rows)

    variants = [
        ("one_read", "READ", select + f"{pk} = {ids[0]}", psql_int_rows(cols, [(ids[0], 42)])),
        ("zero_read", "READ", select + f"{pk} = {absent}", psql_int_rows(cols, [])),
        ("ambig_cand", "READ", *candidate_read()),
        ("zero_write", "WRITE", f"UPDATE {table} SET {num} = 0 WHERE {pk} = {absent}", "UPDATE 0 (ZERO_ROWS_AFFECTED)"),
        ("rollback", "WRITE", f"UPDATE {table} SET {num} = -1 WHERE {pk} = {ids[0]}",
         f"ERROR: SQL write error (rolled back): CHECK constraint failed: {num} >= 0"),
    ]
    turns = []
    for kind, mode, sql, body in variants:
        turn = sql_turn(mode, f"{'Read' if mode == 'READ' else 'Update'} {table}.", sql, wire_style=style)
        if kind == 'ambig_cand' and idx % 3 == 2:
            turn = turn + tool_response(body) + turn
            body = f'-- repeated unchanged read ({count} rows)\n' + body
        turns.append((kind, turn, body))
    children = []
    for kind, key in [('one_read', ids[1]), ('zero_read', ids[0])]:
        sql, body = candidate_read(key)
        children.append((kind, sql_turn('READ', f'Read {table}.', sql, wire_style=style) + tool_response(body)))
    return desc, turns, children


def machine1_paths(idx, schema, *, audit_eyelid=False, wire_style=PRE_THINK_WIRE_STYLE):
    desc, variants, children = machine1_wire(idx, schema, wire_style=wire_style)
    if audit_eyelid and idx == 0:
        yield '<|im_start|>user\nHello! Are you available for a quick database question?<|im_end|>\n', (), 'R0_chitchat_ask'
    intent = 'update' if idx % 2 else 'inspect'
    user = desc.partition('<|im_end|>\n')[0] + '<|im_end|>\n'
    yield user, (), intent
    discovery = ('catalog', 'describe')
    yield desc, discovery, intent
    parent = None
    for kind, turn, body in variants:
        suffix = turn + tool_response(body)
        if kind == 'ambig_cand':
            first, close, _ = suffix.partition(OBS_CLOSE)
            parent = desc + first + close
        yield desc + suffix, discovery + (kind,) * suffix.count(OBS_OPEN), intent
    for kind, child in children:
        yield parent + child, discovery + ('ambig_cand', kind), intent


def machine2_wire(schema, *, join=True, wire_style=PRE_THINK_WIRE_STYLE):
    style = resolve_qwen_wire_style(wire_style=wire_style)
    table, child, pk, num, txt = _calibration_schema(schema)
    parent_ddl = ddl_sketch(table, 1, [(f"{pk} INTEGER PRIMARY KEY", "vals: 1"), (f"{num} INTEGER", "vals: 42")])
    parent_ddl += f"\n-- referenced_by: {child}.{pk} -> {pk}"
    child_ddl = ddl_sketch(child, 1, [("seq_no INTEGER PRIMARY KEY", "vals: 1"), (f"{pk} INTEGER", "vals: 1"),
                                      (f"{txt} TEXT", "vals: 'A'"), (f"FOREIGN KEY ({pk}) REFERENCES {table}({pk})", None)])
    request = f"Join {table} and {child} on {pk}." if join else f"Read {num} from {table}."
    wire = f"<|im_start|>user\n{request}<|im_end|>\n" + _catalog_turn(table, child, pk, 1, wire_style=style)
    for name, ddl in ((table, parent_ddl), (child, child_ddl)):
        wire += sql_turn("PROBE", f"Inspect {name}.", f"DESCRIBE {name}", wire_style=style) + tool_response(ddl)
    sql = (f"SELECT {table}.{pk}, {child}.{txt} FROM {table} JOIN {child} ON {table}.{pk} = {child}.{pk}"
           if join else f"SELECT {num} FROM {table} WHERE {pk} = 1")
    wire += sql_turn("READ", request, sql, wire_style=style)
    start = wire.index(f"CREATE TABLE {child} (\n") + len(f"CREATE TABLE {child} (\n")
    return wire, (start, wire.index("\n);", start))


class _Span(NamedTuple):
    bank: str
    role: str
    start: int
    stop: int
    marker: int | None
    sample_start: int
    sample_stop: int


def _validate_route_body(body, tag, fixture, body_start, *, partial=False):
    """Keep route delimiters out of payloads, respecting quoted SQL literals and identifiers."""
    tags = ('</sql>', '</result>', '</to_user>', '</to_database>', '</tool_call>', '</to_sql>')
    markers = QWEN_STOP_MARKERS if tag == 'sql' else (*QWEN_STOP_MARKERS, '\0', '<|', '|>', '</', '<tool_', '<sql>', '<result>', '<to_user>')
    hit = min(((pos, -len(marker), marker) for marker in markers if (pos := body.find(marker)) >= 0), default=None)
    if hit is not None:
        pos, _, marker = hit
        raise Machine1ReplayError(f'{fixture}: premature route delimiter or reserved marker {marker!r} at character {body_start + pos}')
    if tag == 'sql':
        candidate = body if partial else body + '\n</sql>'
        wire = candidate.encode('utf-8')
        closers = tuple(text.encode() for text in tags)
        tokens = duckdb.tokenize(candidate)
        hits = [(pos, kind) for index, (start, kind) in enumerate(tokens)
                if kind != duckdb.token_type.string_const and not (kind == duckdb.token_type.identifier and wire[start:start + 1] == b'"')
                for pos in range(start, tokens[index + 1][0] if index + 1 < len(tokens) else len(wire))
                if wire.startswith(closers, pos)]
        if hits == ([] if partial else [(len(wire) - len('</sql>'), duckdb.token_type.operator)]):
            return
    else:
        return
    raise Machine1ReplayError(f'{fixture}: {tag.upper()} close missing outside literals or premature route delimiter')


def _token_schedule(tokenizer, chat, *, fixture, allow_completed_turn=False, cursor_bank=None, offsets=None):
    """Encode each Rust calibration literal separately; collapse only same-bank steps."""
    spans = _segment_wire_text_into_spans(chat, cursor_bank=cursor_bank or 'OrientTrunk')
    if not spans or spans[0].span_role != 'user_prompt':
        raise Machine1ReplayError(f'{fixture}: calibration history must start with user_prompt')
    if ''.join(span.text for span in spans) != chat:
        raise Machine1ReplayError(f'{fixture}: span segmentation changed the wire')
    ids, schedule = [], []
    chunk_start = 0
    def exact(literal, tokens, edges=None):
        nonlocal chunk_start
        if not tokens or tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False) != literal:
            raise Machine1ReplayError(f'{fixture}: empty or lossy replay encoding for {literal[:80]!r}')
        if offsets is not None:
            if len(edges) != len(tokens) or not chat.startswith(literal, chunk_start):
                raise Machine1ReplayError(f'{fixture}: misaligned chunk at character {chunk_start}')
            offsets.extend((chunk_start + lo, chunk_start + hi) for lo, hi in edges)
            chunk_start += len(literal)
        return tokens
    def encode(literal):
        if offsets is not None:
            return exact(literal, *encoded_offsets(tokenizer, literal))
        return exact(literal, tokenizer.encode(literal, add_special_tokens=False))
    def header(mode):
        try:
            tokens = resolve_qwen35_header(tokenizer, mode)
        except ValueError as error:
            raise Machine1ReplayError(f'{fixture}: {error}') from error
        if offsets is not None:
            for token in tokens:
                piece = tokenizer.decode([token], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                exact(piece, [token], [(0, len(piece))])
        return tokens
    def append(span, tokens, marker=None, *, sample_start=0, sample_stop=None):
        start = len(ids)
        if not tokens or marker is not None and not 0 <= marker < len(tokens):
            raise Machine1ReplayError(f'{fixture}: incomplete {span.span_role} at token {start}')
        ids.extend(tokens)
        schedule.append(_Span(span.requested_bank, span.span_role, start, len(ids), None if marker is None else start + marker,
                              start + sample_start, len(ids) if sample_stop is None else start + sample_stop))

    headers = {f'{TURN_OPEN_PREFILL} {mode.upper()}]': mode for mode in ('Probe', 'Read', 'Write')}
    route_tags = dict(Probe='sql', Read='sql', Write='sql')
    if cursor_bank is not None:
        route_tags.update(Result='result', Ask='to_user', Abstain='to_user')
    post_headers = {f'{POST_THINK_MODE_OPEN_FRAMING} {mode.upper()}]': mode for mode in route_tags}
    sql_open, sql_close, suffix = '</think>\n<sql>\n', '\n</sql>', '<|im_end|>\n'
    mode_verbs = {'Probe': ('SHOW TABLES;', 'DESCRIBE '), 'Read': ('SELECT ', 'WITH '), 'Write': ('INSERT ', 'UPDATE ', 'DELETE ')}
    def suffix_start(literal, suffix):
        _, offsets = encoded_offsets(tokenizer, literal)
        return sum(lo < len(literal) - len(suffix) for lo, _ in offsets)

    def append_payload(payload, close, opener, body, tag):
        open_body = encode(opener) + encode(body)
        close_literal = f'\n</{tag}>'
        close_ids, edges = encoded_offsets(tokenizer, close_literal)
        exact(close_literal, close_ids, edges)
        append(payload, open_body + close_ids[:-1], sample_start=suffix_start(opener, f'\n<{tag}>\n'),
               sample_stop=len(open_body) + sum(hi <= 1 for _, hi in edges[:-1]))
        append(close, close_ids[-1:] + encode(suffix))

    cursor_start = suffix_start(TURN_OPEN_PREFILL, POST_THINK_MODE_OPEN_FRAMING)
    index = char = 0
    previous_user = False
    saw_observation = False
    while index < len(spans):
        span = spans[index]
        user_role = span.span_role in ('user_prompt', 'ancestor_room', 'tool_obs')
        if user_role == previous_user:
            raise Machine1ReplayError(f'{fixture}: consecutive {"user" if user_role else "assistant"} roles at span {index}')
        previous_user = user_role
        if span.span_role == 'orient':
            mode = headers.get(span.text)
            if mode is None:
                raise Machine1ReplayError(f'{fixture}: SQL turn requires PROBE, READ or WRITE header at {char}')
            turn = spans[index:index + 4]
            if [part.span_role for part in turn] != ['orient', 'plan', 'payload', 'close']:
                raise Machine1ReplayError(f'{fixture}: expected plan and single-line SQL payload followed by its matching close at {char}')
            _, plan, payload, close = turn
            plan_body = plan.text.removeprefix('\nPlan:')
            body = payload.text.removeprefix(sql_open).removesuffix('\n')
            body_up = body.lstrip().upper()
            if (plan_body == plan.text or not plan_body.startswith(' ') or not plan_body.strip() or
                    not plan_body.endswith('\n') or '<|im_end|>' in plan_body or '</think>' in plan_body or
                    not payload.text.startswith(sql_open) or not payload.text.endswith('\n') or not body.strip() or
                    '\n' in body or not body.rstrip().endswith(';') or not body_up.startswith(mode_verbs[mode]) or
                    close.text != sql_close[1:] + suffix):
                raise Machine1ReplayError(f'{fixture}: expected plan and single-line SQL payload followed by its matching close at {char}')
            _validate_route_body(body, 'sql', fixture, char + len(span.text) + len(plan.text) + len(sql_open))
            cursor_tokens = encode(TURN_OPEN_PREFILL)
            append(span, cursor_tokens + header(mode), len(cursor_tokens) - 1, sample_start=cursor_start)
            append(plan, encode('\nPlan:') + encode(plan_body))
            append_payload(payload, close, sql_open, body, 'sql')
            index += len(turn)
            char += sum(len(part.text) for part in turn)
            continue
        if span.span_role == 'think':
            inner = span.text.removeprefix(POST_THINK_TURN_OPEN_PREFILL).removesuffix('</think>')
            if not span.text.startswith(POST_THINK_TURN_OPEN_PREFILL) or not span.text.endswith('</think>'):
                raise Machine1ReplayError(f'{fixture}: invalid post-think span at {char}')
            if saw_observation and (not valid_warm_thought(inner) or not inner.endswith('\n')):
                raise Machine1ReplayError(f'{fixture}: warm thought must be nonempty and newline-terminated at {char}')
            if not saw_observation and inner != '\n':
                raise Machine1ReplayError(f'{fixture}: cold thought must be empty before a tool observation at {char}')
            think_ids = (encode(POST_THINK_TURN_OPEN_PREFILL) + encode(inner[:-1]) + encode('\n</think>')
                         if saw_observation else encode(span.text))
            if not saw_observation and think_ids[-3:] != [248068, 271, 248069]:
                raise Machine1ReplayError(f'{fixture}: Qwen3.5 cold think expected [248068, 271, 248069], got {think_ids}')
            post_cursor_ids = encode(POST_THINK_MODE_OPEN_FRAMING)
            if index + 2 == len(spans) and spans[index + 1].span_role == 'cursor' and spans[index + 1].text == POST_THINK_MODE_OPEN_FRAMING:
                append(span, think_ids)
                append(spans[index + 1], post_cursor_ids, len(post_cursor_ids) - 1)
                char += len(span.text) + len(spans[index + 1].text)
                index += 2
                continue
            turn = spans[index:index + 4]
            roles = [part.span_role for part in turn]
            partial = cursor_bank is not None and roles == ['think', 'orient', 'cursor']
            if not partial and roles != ['think', 'orient', 'payload', 'close']:
                raise Machine1ReplayError(f'{fixture}: expected think, mode header and single-line SQL payload followed by its matching close at {char}')
            orient_sp, payload = turn[1:3]
            mode = post_headers.get(orient_sp.text)
            if mode is None:
                raise Machine1ReplayError(f'{fixture}: SQL turn requires PROBE, READ or WRITE header at {char + len(span.text)}')
            tag = route_tags[mode]
            opener = f'\n<{tag}>\n'
            if payload.requested_bank != f'ModePayload:{mode}' or not payload.text.startswith(opener):
                raise Machine1ReplayError(f'{fixture}: mismatched {mode} payload at {char}')
            body = payload.text[len(opener):]
            body_start = char + len(span.text) + len(orient_sp.text) + len(opener)
            append(span, think_ids)
            append(orient_sp, post_cursor_ids + header(mode), len(post_cursor_ids) - 1)
            if partial:
                if body.endswith((f'\n</{tag}>', f'\n</{tag}><|im_end|>')):
                    raise Machine1ReplayError(f'{fixture}: route close requires the complete ChatML turn suffix at character {body_start + body.rindex("</")}')
                _validate_route_body(body, tag, fixture, body_start, partial=True)
                append(payload, encode(opener) + (encode(body) if body else []))
            else:
                close = turn[-1]
                if not body.endswith('\n') or not body.strip() or close.text != f'</{tag}>' + suffix:
                    raise Machine1ReplayError(f'{fixture}: missing {mode} payload or matching close at {char}')
                body = body[:-1]
                if tag == 'sql':
                    if '\n' in body or not body.rstrip().endswith(';') or not body.lstrip().upper().startswith(mode_verbs[mode]):
                        raise Machine1ReplayError(f'{fixture}: expected single-line SQL payload followed by its matching close at {char}')
                _validate_route_body(body, tag, fixture, body_start)
                append_payload(payload, close, opener, body, tag)
            index += len(turn)
            char += sum(len(part.text) for part in turn)
            continue
        if span.span_role == 'cursor' and span.text == TURN_OPEN_PREFILL and index == len(spans) - 1:
            cursor_tokens = encode(TURN_OPEN_PREFILL)
            append(span, cursor_tokens, len(cursor_tokens) - 1, sample_start=cursor_start)
        elif span.span_role in ('user_prompt', 'ancestor_room'):
            append(span, encode(span.text))
        elif span.span_role == 'tool_obs' and span.text.startswith(OBS_OPEN) and span.text.endswith(OBS_CLOSE):
            saw_observation = True
            size = len(span.text)
            if index + 1 < len(spans):
                next_open = POST_THINK_TURN_OPEN_PREFILL if spans[index + 1].span_role == 'think' else TURN_OPEN_PREFILL
                joint, edges = encoded_offsets(tokenizer, span.text + next_open)
                hit = next((offset for offset, (_, hi) in enumerate(edges) if hi >= size), None)
                if hit is None or edges[hit][1] != size or hit + 1 == len(edges) or edges[hit + 1][0] != size:
                    detail = (f'token_id={joint[hit]} offsets={tuple(char + pos for pos in edges[hit])}'
                              if hit is not None else f'no token at offsets=({char + size - 1}, {char + size})')
                    raise Machine1ReplayError(f'{fixture}: {span.requested_bank} tool_obs[{index}] '
                                              f'observation-to-assistant boundary at {char + size}: {detail}')
            tokens, edges = encoded_offsets(tokenizer, span.text)
            try:
                marker = at_char(edges, size - len(OBS_CLOSE) + 1, f'observation close at tool_obs[{index}]', fixture)
            except ValueError as error:
                raise Machine1ReplayError(str(error)) from error
            append(span, exact(span.text, tokens, edges), marker)
        else:
            raise Machine1ReplayError(f'{fixture}: unsupported or truncated {span.span_role} at {char}')
        char += len(span.text)
        index += 1
    if not previous_user and spans[-1].span_role != 'cursor' and not allow_completed_turn:
        raise Machine1ReplayError(f'{fixture}: calibration history must end on a user role before the cursor')
    if offsets is not None and (len(offsets) != len(ids) or chunk_start != len(chat)):
        raise Machine1ReplayError(f'{fixture}: offsets do not cover the scheduled wire')
    return ids, schedule


def _cached_replay(model, mounter, manifest, ids, spans, *, fixture, observe=None):
    schedule = [(span.bank, span.role, ids[span.start:span.stop]) for span in spans]
    proxy = _IncrementalSpanScheduledModelProxy(model, mounter, manifest or {'banks': {}}, schedule)
    pending = iter(spans)
    def after_span(_, args, output):
        span = next(pending)
        cache = getattr(output, 'past_key_values', None)
        if cache is None:
            raise Machine1ReplayError(f'{fixture}: {span.bank} {span.role} tokens [{span.start}, {span.stop}) '
                                      'requires a recurrent cache')
        if observe is not None:
            observe(span, cache)
    with model.register_forward_hook(after_span):
        proxy(input_ids=torch.tensor([ids], device=next(model.parameters()).device), use_cache=True)
    if next(pending, None) is not None:
        raise Machine1ReplayError(f'{fixture}: incomplete cached replay')
