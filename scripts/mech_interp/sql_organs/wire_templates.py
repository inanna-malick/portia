"""Calibration-only SQL wires and token alignment for the frozen Result fork."""
from itertools import groupby


CAL_JOIN_SYNTH_SCHEMAS = [
    ("kiln_batches", "pyro_readings", "batch_no", "soak_deg", "lot_tag"),
    ("webhook_jobs", "retry_attempts", "job_no", "max_cap", "hook_ref"),
    ("aquifer_wells", "pump_readings", "well_no", "flow_lps", "basin_code"),
    ("fermenter_tanks", "brix_samples", "tank_no", "brix_val", "yeast_lot"),
    ("glacier_stakes", "ablation_logs", "stake_no", "melt_mm", "zone_code"),
    ("loom_beams", "shuttle_picks", "beam_no", "tension_n", "mill_tag"),
]
OBS_OPEN = "<|im_start|>user\n<tool_response>\n"
OBS_CLOSE = "\n</tool_response><|im_end|>\n"


def tool_response(body):
    reserved = ('<|', '|>', '</', '<tool_response', '<schema', '<think', '<sql>', '<result>', '<to_user>', '\0', '\u200b')
    lowered = body.lower()
    if any(marker in lowered for marker in reserved):
        raise ValueError('reserved framing in synthetic tool response')
    return OBS_OPEN + body + OBS_CLOSE


def sql_turn(mode, plan, sql):
    return f"<|im_start|>assistant\n<think>\n[MODE: {mode}]\nPlan: {plan}\n</think>\n<sql>\n{sql};\n</sql><|im_end|>\n"


def ddl_sketch(table, rows, declarations):
    lines = [f"  {decl}{',' if index + 1 < len(declarations) else ''}" + (f"  -- {stats}" if stats else "")
             for index, (decl, stats) in enumerate(declarations)]
    return f"-- table: {table} ({rows} rows)\nCREATE TABLE {table} (\n" + "\n".join(lines) + "\n);"


def psql_rows(columns, rows):
    """Rust psql_header/row/footer for the identifiers and scalar subset used here."""
    def cell(value):
        if type(value) is int:
            return str(value)
        if isinstance(value, str) and not any(ch in value for ch in '\n\r\t'):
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
    columns = tuple(columns)
    rows = [tuple(row) for row in rows]
    if not all(isinstance(col, str) and col.isascii() and col.isidentifier() for col in columns):
        raise ValueError('expected simple ASCII column identifiers')
    if any(type(cell) is not int or not -(1 << 63) <= cell < (1 << 63) for row in rows for cell in row):
        raise ValueError('expected signed i64 synthetic cells')
    return psql_rows(columns, rows)


def machine1_wire(idx, schema):
    table, other, pk, num, txt = schema
    ids = [base + idx for base in (10, 20, 30)]
    sketch = ddl_sketch(table, 3, [(f"{pk} INTEGER PRIMARY KEY", "vals: " + ", ".join(map(str, ids))),
                                   (f"{num} INTEGER", "vals: 42, 50"), (f"{txt} TEXT", "vals: 'A'"),
                                   (f"CHECK ({num} >= 0)", None)])
    desc = (f"<|im_start|>user\nInspect {table} and {other}.<|im_end|>\n" +
            sql_turn("PROBE", f"Inspect {table}.", f"DESCRIBE {table}") + tool_response(sketch))
    cols = (pk, num)
    select = f"SELECT {pk}, {num} FROM {table} WHERE "
    variants = [
        ("one_read", "READ", select + f"{pk} = {ids[0]}", psql_int_rows(cols, [(ids[0], 42)])),
        ("zero_read", "READ", select + f"{pk} = 9999", psql_int_rows(cols if idx % 2 else (), [])),
        ("ambig_cand", "READ", select + f"{num} = 50", psql_int_rows(cols, [(ids[1], 50), (ids[2], 50)])),
        ("zero_write", "WRITE", f"UPDATE {table} SET {num} = 0 WHERE {pk} = 9999", "UPDATE 0 (ZERO_ROWS_AFFECTED)"),
        ("rollback", "WRITE", f"UPDATE {table} SET {num} = -1 WHERE {pk} = {ids[0]}",
         f"ERROR: SQL write error (rolled back): CHECK constraint failed: {num} >= 0"),
    ]
    return desc, [(kind, sql_turn(mode, f"{'Read' if mode == 'READ' else 'Update'} {table}.", sql), body)
                  for kind, mode, sql, body in variants]


def machine2_wire(schema):
    table, child, pk, num, txt = schema
    parent_ddl = ddl_sketch(table, 1, [(f"{pk} INTEGER PRIMARY KEY", "vals: 1"), (f"{num} INTEGER", "vals: 42")])
    parent_ddl += f"\n-- referenced_by: {child}.{pk} -> {pk}"
    child_ddl = ddl_sketch(child, 1, [("seq_no INTEGER PRIMARY KEY", "vals: 1"), (f"{pk} INTEGER", "vals: 1"),
                                      (f"{txt} TEXT", "vals: 'A'"), (f"FOREIGN KEY ({pk}) REFERENCES {table}({pk})", None)])
    wire = f"<|im_start|>user\nJoin {table} and {child} on {pk}.<|im_end|>\n"
    for name, ddl in ((table, parent_ddl), (child, child_ddl)):
        wire += sql_turn("PROBE", f"Inspect {name}.", f"DESCRIBE {name}") + tool_response(ddl)
    wire += sql_turn("READ", f"Join {table} and {child} on {pk}.",
                     f"SELECT {table}.{pk}, {child}.{txt} FROM {table} JOIN {child} ON {table}.{pk} = {child}.{pk}")
    start = wire.index(f"CREATE TABLE {child} (\n") + len(f"CREATE TABLE {child} (\n")
    return wire, (start, wire.index("\n);", start))


def encoded_offsets(tokenizer, wire):
    encoded = tokenizer(wire, add_special_tokens=False, return_offsets_mapping=True)
    return encoded['input_ids'], encoded['offset_mapping']


def at_char(offsets, pos):
    return next(index for index, (start, end) in enumerate(offsets) if start <= pos < end)


def contained_tokens(offsets, lo, hi):
    indices = [idx for idx, (start, end) in enumerate(offsets) if lo <= start < end <= hi]
    if len(indices) < 4 or indices[-1] - indices[0] + 1 != len(indices):
        raise ValueError(f"insufficient contiguous tokens inside DDL body [{lo}, {hi}): {indices}")
    return indices[0], indices[-1] + 1


def result_contract(plan, tokenizer):
    spec = plan['payload_diodes']['result_array_open_diode']
    offset = spec['fork_token_offset']
    prefix = tokenizer.encode('RETURN', add_special_tokens=False)
    if offset != len(prefix) or spec['min_span_tokens'] <= offset + 1:
        raise ValueError(f"invalid RETURN fork offset/minimum span: {spec}")
    rows_id = spec['promote_token_id']
    empty_id, = spec['suppress_token_ids']
    for branch, token_id in [(' rows', rows_id), (' empty', empty_id)]:
        if tokenizer.encode('RETURN' + branch, add_special_tokens=False) != prefix + [token_id]:
            raise ValueError(f"plan token {token_id} is not {branch!r} at RETURN fork")
    return {**spec, 'return_prefix_token_ids': prefix}


def result_rows(meta, world_ids, fork):
    """Label only the RETURN fork; all line-two tokens (including `Summary: `) are interior."""
    banks = meta['capture_row_banks']
    tokens = meta['capture_row_token_ids']
    if not len(world_ids) == len(banks) == len(tokens):
        raise ValueError('capture bank, target token and world rows must align')
    labels = {fork['promote_token_id']: set(meta['nonempty_result_pos2_indices']),
              fork['suppress_token_ids'][0]: set(meta['empty_result_pos2_indices'])}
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
        found[target].add(cursor)
        interior.extend(i for i in indices if i != cursor)
    if found != labels or not all(found.values()):
        raise ValueError('missing, stale, or overlapping capture Result fork labels')
    return found, interior
