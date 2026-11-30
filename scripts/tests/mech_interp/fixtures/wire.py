"""Archived test conversations exercising SQL framing and ownership at BPE boundaries."""
from mech_interp.sql_organs.wire_templates import (
    OBS_CLOSE, OBS_OPEN, POST_THINK_WIRE_STYLE, PRE_THINK_WIRE_STYLE,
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


