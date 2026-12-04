"""Capture READ cursors, fit rows and exact deployed NoPE writes from recorded SQL tapes."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from string import ascii_lowercase, ascii_uppercase
import json

import duckdb
import torch
import torch.nn.functional as F

from mech_interp import CartridgeBankMounter
from mech_interp.model_hooks import _get_layers

from .operational_replay import replay_tape


@dataclass(frozen=True)
class ReadCursors:
    """Absolute positions on a captured READ tape, including its preceding DESCRIBE results."""

    ddl_tokens: tuple[int, ...]
    column_edges: tuple[tuple[int, int, tuple[int, ...]], ...]
    select: int
    join: int | None
    end: int
    payload_span: int


_SQLITE_NAME_CASE = str.maketrans(ascii_uppercase, ascii_lowercase)


def _name(value):
    return value.translate(_SQLITE_NAME_CASE)


@lru_cache(maxsize=512)
def _column_occurrences(sql):
    """Locate column expressions in their own SELECT scope. Unresolved names supply no training edge."""
    serialized = duckdb.sql("SELECT json_serialize_sql(?)", params=[sql]).fetchall()[0][0]
    ast = json.loads(serialized)
    if ast["error"]:
        # Rust's SQLite binder remains authoritative. Keep only occurrences whose location is corroborated.
        return ()
    found = []

    def visit(node, aliases, ctes, output_aliases):
        if isinstance(node, list):
            for child in node:
                visit(child, aliases, ctes, output_aliases)
            return
        if not isinstance(node, dict):
            return
        if node.get("type") == "SELECT_NODE":
            aliases = {}
            ctes = ctes | {_name(item['key']) for item in node['cte_map']['map']}
            output_aliases = {_name(expr['alias']) for expr in node['select_list'] if expr.get('alias')}

            def sources(source):
                if source.get('type') == 'BASE_TABLE':
                    table = _name(source['table_name'])
                    if table not in ctes:
                        aliases[_name(source.get('alias') or table)] = table
                elif source.get('type') == 'JOIN':
                    sources(source['left'])
                    sources(source['right'])

            sources(node.get('from_table') or {})
        if node.get("class") == "COLUMN_REF":
            parts = [_name(part) for part in node["column_names"]]
            if len(parts) == 1:
                tables = () if parts[0] in output_aliases else tuple(aliases.values())
            else:
                owner = aliases.get(parts[-2])
                tables = (owner,) if owner is not None else ()
            found.append((node["query_location"], node["query_location_length"], parts[-1], tables))
        for child in node.values():
            visit(child, aliases, ctes, output_aliases)

    visit(ast["statements"], {}, set(), set())
    return tuple(found)


def _recorded_range(span, record, name):
    lo, hi = record['bytes']
    if type(lo) is not int or type(hi) is not int or lo >= hi:
        raise ValueError("invalid byte range on recorded SQL lexeme")
    start, end = span.token_at_byte(lo), span.token_at_byte(hi - 1) + 1
    if [start - span.start, end - span.start] != record['tokens']:
        raise ValueError("SQL lexeme byte range disagrees with recorded token IDs")
    spelling = span.text.encode()[lo:hi].decode()
    if spelling[0] in ('"', "`", '['):
        closer = ']' if spelling[0] == '[' else spelling[0]
        if spelling[-1] != closer:
            raise ValueError("unterminated quoted SQL lexeme in native capture")
        spelling = spelling[1:-1].replace(closer * 2, closer)
    if _name(spelling) != _name(name):
        raise ValueError(f"native SQL lexeme {name!r} disagrees with its recorded bytes {spelling!r}")
    return start, end


def _read_cursors(tape, *, match_columns=True):
    record = tape.decision['tape']
    sql = record.get('sql')
    if sql is None:
        raise ValueError(f'{tape.fixture}: READ decision lacks native SQL bindings')
    p = tape.history_size + 3
    span = tape.spans[p]
    body_lo, body_hi = record['payload']['bytes']
    raw = span.text.encode()[body_lo:body_hi]
    select = [_recorded_range(span, loc, 'SELECT')[0] for loc in sql['select']]
    join = [_recorded_range(span, loc, 'JOIN')[0] for loc in sql['join']]
    if not select:
        return None
    trimmed = raw.rstrip()
    if trimmed.endswith(b';'):
        end = span.token_at_byte(body_lo + len(trimmed) - 1)
    else:
        end = span.token_at_byte(body_lo + len(trimmed) - 1) + 1
    start = min(select)
    if end <= start or any(not start < j < end for j in join):
        raise ValueError(f'{tape.fixture}: invalid READ cursor range')

    ddl_positions, columns = set(), {}
    for index, obs in tape.observations.items():
        for table in obs.get('ddl', ()):
            _recorded_range(tape.spans[index], table, table['table'])
            for col in table['columns']:
                first, final = _recorded_range(tape.spans[index], col, col['name'])
                ddl_positions.update(range(first, final))
                columns[(_name(table['table']), _name(col['name']))] = final - 1
    if not columns:
        return None
    edges = []
    if match_columns:
        bound = {(_name(t), _name(col)) for t, col in sql['columns'] if col is not None}
        lexemes = {(ident['bytes'][1] - body_lo, _name(ident['name'])): _recorded_range(span, ident, ident['name'])
                   for ident in sql['identifiers']}
        for offset, length, name, tables in _column_occurrences(raw.decode()):
            owners = {(table, name) for table in tables} & bound
            token_range = lexemes.get((offset + length, name))
            if len(owners) != 1 or token_range is None:
                continue
            owner, = owners
            source = columns.get(owner)
            # For induction the READ receiver must precede the first byte/token of the identifier.
            cursor = token_range[0] - 1
            decoys = tuple(value for (table, col), value in columns.items() if table == owner[0] and col != name)
            if source is not None and decoys and cursor >= start:
                edges.append((source, cursor, decoys))
    return ReadCursors(tuple(sorted(ddl_positions)), tuple(edges), start, min(join, default=None), end, p)


@dataclass
class ReadRows:
    ddl: torch.Tensor
    ddl_off: torch.Tensor
    query: torch.Tensor
    query_off: torch.Tensor
    edges: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    identifier_ids: set[int]
    select_ids: set[int]
    worlds: set[int]
    join_reads: int
    single_reads: int
    groups: list[dict]


def _select_read_tapes(tapes, *, full_select, match_columns):
    """Retain a witnessed context for every observed world, entry condition and query kind."""
    selected = {}
    counts = Counter()
    for tape in sorted(tapes, key=lambda t: (len(t.ids), t.fixture)):
        if tape.decision['expected_mode'] != 'Read':
            continue
        entry = tape.decision['entry']
        if entry not in ('cold', 'warm'):
            raise ValueError(f'{tape.fixture}: unrecognized relational entry {entry!r}')
        cursors = _read_cursors(tape, match_columns=match_columns)
        group = (tape.world_id, entry, bool(tape.decision['tape']['sql']['join']))
        counts[group] += 1
        if cursors is None:
            continue
        start = cursors.select if full_select else cursors.join
        eligible_edges = sum(start is not None and start <= cursor < cursors.end
                             for _, cursor, _ in cursors.column_edges)
        # Also preserve authentic controls without uniquely bound edges (e.g. COUNT(*)).
        # When the group has a productive column occurrence, prefer its shortest real tape.
        if group not in selected or (eligible_edges and not selected[group][2]):
            selected[group] = (tape, cursors, eligible_edges)
    missing = counts.keys() - selected.keys()
    if missing:
        raise ValueError(f"physical READ groups lack disclosed DDL/SELECT support (world, entry, join): {sorted(missing)}")
    return [(group, tape, cursors, counts[group])
            for group, (tape, cursors, _) in sorted(selected.items())]


def _replay_read_rows(model, manifest, layer, selected, *, full_select):
    ddl, ddl_off, query, query_off, edges = [], [], [], [], []
    identifier_ids, select_ids, worlds, groups = set(), set(), set(), []
    join_reads = single_reads = 0
    captured = []
    with CartridgeBankMounter(model, manifest) as mounter, _get_layers(model)[layer].mlp.register_forward_pre_hook(
            lambda _, inp: captured.append(inp[0][0].detach().float().cpu())):
        for (world, entry, is_join), tape, cur, candidate_count in selected:
            captured.clear()
            replay_tape(model, mounter, manifest, tape)
            x = torch.cat(captured)
            if len(x) != len(tape.ids):
                raise ValueError(f"{tape.fixture}: READ activations and captured token IDs differ in length")
            ddl.append(x[list(cur.ddl_tokens)])
            identifier_ids.update(tape.ids[pos] for pos in cur.ddl_tokens)
            select_ids.add(tape.ids[cur.select])
            marked = set(cur.ddl_tokens)
            off = [pos for span in tape.spans[:cur.payload_span] if span.bank == 'Prefill:ToolObs'
                   for pos in range(span.start, span.stop) if pos not in marked]
            ddl_off.append(x[off])
            span = tape.spans[cur.payload_span]
            start = cur.select if full_select else cur.join
            if start is None:
                query.append(x[:0].clone())
                query_off.append(x[span.start:span.stop].clone())
            else:
                query.append(x[start:cur.end].clone())
                query_off.append(torch.cat((x[span.start:start], x[cur.end:span.stop])))
                edges.extend((x[src].clone(), x[dest].clone(), x[list(decoys)])
                             for src, dest, decoys in cur.column_edges if start <= dest < cur.end)
            groups.append(dict(world=world, entry=entry, query_kind='join' if is_join else 'single',
                               fixture=tape.fixture, available_decisions=candidate_count,
                               ddl=len(ddl[-1]), ddl_off=len(off), query=len(query[-1]), query_off=len(query_off[-1])))
            worlds.add(world)
            join_reads += int(is_join)
            single_reads += int(not is_join)
    expected = {(entry, kind) for entry in ('cold', 'warm') for kind in ('join', 'single')}
    supported = {(group['entry'], group['query_kind']) for group in groups if group['ddl_off'] and group['query_off']}
    if missing := expected - supported:
        raise ValueError(f"relational split lacks operational cold/warm READ and off-cursor support: {sorted(missing)}")
    return ReadRows(torch.cat(ddl), torch.cat(ddl_off), torch.cat(query), torch.cat(query_off),
                    edges, identifier_ids, select_ids, worlds, join_reads, single_reads, groups)


def _read_rows(model, manifest, layer, tapes, *, full_select, match_columns):
    sources = _select_read_tapes(tapes, full_select=full_select, match_columns=match_columns)
    return tuple(_replay_read_rows(model, manifest, layer, [row for row in sources if row[0][0] % 2 == parity],
                                   full_select=full_select) for parity in (0, 1))


def _measure_writes(rows, entries):
    wg, wu = (torch.cat([torch.as_tensor(e[k], dtype=torch.bfloat16) for e in entries])
              for k in ('w_gate', 'w_up'))
    wd = torch.cat([torch.as_tensor(e['w_down'], dtype=torch.bfloat16) for e in entries], dim=1)
    norms = []
    for x in rows.split(512):
        x = x.to(torch.bfloat16)
        delta = F.linear(F.silu(F.linear(x, wg)) * F.linear(x, wu), wd)
        norms.append(delta.float().norm(dim=-1))
    return torch.cat(norms)


def _measure_read_contrast(rows, key_entries, query_entries):
    """Check the emitted bf16 writes on the exact positive and off-cursor positions in each tape."""
    result = {}
    for name, on_name, off_name, entries in (('key', 'ddl', 'ddl_off', key_entries),
                                             ('query', 'query', 'query_off', query_entries)):
        on = _measure_writes(getattr(rows, on_name), entries)
        off = _measure_writes(getattr(rows, off_name), entries)
        on_parts = on.split([group[on_name] for group in rows.groups])
        off_parts = off.split([group[off_name] for group in rows.groups])
        result[name] = dict(on=len(on), off=len(off), bf16_min_on_write_l2=float(on.min()),
                            bf16_max_off_write_l2=float(off.max()), groups=[
            dict(world=group['world'], entry=group['entry'], query_kind=group['query_kind'],
                 fixture=group['fixture'], available_decisions=group['available_decisions'], on=len(pos), off=len(neg),
                 bf16_min_on_write_l2=float(pos.min()) if len(pos) else None, bf16_max_off_write_l2=float(neg.max()))
            for group, pos, neg in zip(rows.groups, on_parts, off_parts, strict=True)])
    return result


def _fit_rows(tensors, meta, layer, kind):
    values = tensors.get(f'{kind}.{layer}')
    if values is None:
        return None
    return values[[idx for idx, world in enumerate(meta['row_trajectory_ids']) if world % 2 == 0]].float()
