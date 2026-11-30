"""Machine 2: the factored NoPE relational JOIN bus and OV copy-head opener."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from string import ascii_lowercase, ascii_uppercase
import json
from typing import Any

import duckdb
import torch
import torch.nn as nn
import torch.nn.functional as F

from mech_interp import CartridgeBankMounter
from mech_interp.fisher_compiler import _extract_top_vocab_basis, solve_fisher_reverse_bias_slot_pair
from mech_interp.model_hooks import _get_layers, _get_norm_multiplier, _get_unembedding_and_final_norm

from . import _project_orth
from .diagnostics_and_rails import _count_grazing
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
    p = tape.history_size + 2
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


@torch.no_grad()
def compile_machine2_nope_relational_join_bus(
    meta: dict[str, Any],
    tensors: dict[str, torch.Tensor],
    v5b_manifest: dict[str, Any],
    *,
    target_layer: int,
    model: nn.Module,
    guard_rows: dict,
    tapes,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Fit the NoPE[64:256] factored JOIN bus with the upstream v5b banks mounted.

    Project away the leading right singular vectors of the value, vocabulary and
    downstream read-gate constraints. The d - 32 rank cap leaves at least 32
    dimensions available; discarded constraint directions can retain leakage.
    """
    layers = _get_layers(model)
    n_layers = len(layers)
    gqa_layers = [li for li in range(n_layers) if hasattr(layers[li], "self_attn")]
    gqa_l = gqa_layers[-2] if len(gqa_layers) >= 2 else gqa_layers[-1]
    if gqa_l - 1 == target_layer and len(gqa_layers) >= 3:
        gqa_l = gqa_layers[-3]
    up_l = gqa_l - 1
    attn = layers[gqa_l].self_attn
    d = int(layers[up_l].mlp.down_proj.weight.shape[0])
    dev = next(model.parameters()).device

    wq = attn.q_proj.weight.detach().float().cpu()
    wk = attn.k_proj.weight.detach().float().cpu()
    wv = attn.v_proj.weight.detach().float().cpu()
    wo = attn.o_proj.weight.detach().float().cpu()
    gamma_in = _get_norm_multiplier(layers[gqa_l].input_layernorm, d, dev, model=model).float().cpu()
    q_norm_w = _get_norm_multiplier(attn.q_norm, int(attn.q_norm.weight.shape[0]), dev, model=model).float().cpu()
    k_norm_w = _get_norm_multiplier(attn.k_norm, int(attn.k_norm.weight.shape[0]), dev, model=model).float().cpu()
    hd = int(q_norm_w.shape[0])
    config = getattr(model.config, 'text_config', model.config)
    rope = getattr(config, 'rope_parameters', None) or {}
    factor = rope.get('partial_rotary_factor', getattr(config, 'partial_rotary_factor', None))
    if factor is None:
        raise ValueError('Machine2 requires checkpoint partial_rotary_factor')
    rot_d = int(hd * factor)
    pass_d = hd - rot_d
    if (rot_d, hd) != (64, 256):
        raise ValueError(f'unsupported NoPE head geometry: {rot_d}:{hd}')
    num_q_h = int(wo.shape[1]) // hd
    num_kv_h = int(wk.shape[0]) // hd
    grp = max(1, num_q_h // max(1, num_kv_h))

    wv_scaled = (wv * gamma_in.unsqueeze(0)).double()
    V_top = _extract_top_vocab_basis(meta, tensors, d, top_k=96, model=model).double()
    read_dn_ents = (v5b_manifest.get("banks") or {}).get("ModePayload:Read", {}).get(str(target_layer), [])
    forb_list = [wv_scaled, V_top] if V_top.shape[0] > 0 else [wv_scaled]
    if read_dn_ents:
        gamma_post_t = _get_norm_multiplier(layers[target_layer].post_attention_layernorm, d, dev, model=model).float().cpu()
        wg_rd_mat = (torch.cat([torch.tensor(e["w_gate"], dtype=torch.float32) for e in read_dn_ents], dim=0) * gamma_post_t.unsqueeze(0)).double()
        forb_list.append(wg_rd_mat)
    forb_mat = torch.cat(forb_list, dim=0)
    _, S_f, Vh_f = torch.linalg.svd(forb_mat, full_matrices=False)
    Q_wv_wu = Vh_f[: min(int((S_f > 1e-5 * float(S_f[0].item())).sum().item()), d - 32)]

    fit, guard = _read_rows(model, v5b_manifest, up_l, tapes, full_select=False, match_columns=False)
    w_u, gamma_f = _get_unembedding_and_final_norm(model)
    # These IDs are the checkpoint tokens actually consumed at the disclosed identifiers.
    # Materialize only these vocabulary rows, including each context-dependent SELECT spelling.
    def effective_rows(ids):
        indices = torch.tensor(sorted(ids), device=w_u.device)
        return w_u.index_select(0, indices).detach().float().cpu() * gamma_f.detach().float().cpu()

    id_rows = effective_rows(fit.identifier_ids)
    decoy = effective_rows(fit.select_ids).mean(dim=0)
    head_ov_scores = []
    for h in range(num_q_h):
        kv_h = h // grp
        wo_h = wo[:, h * hd : (h + 1) * hd]
        wv_g = wv[kv_h * hd : (kv_h + 1) * hd] * gamma_in.unsqueeze(0)
        copied = (F.normalize(id_rows, dim=1) @ wv_g.T) @ wo_h.T
        head_ov_scores.append((float(((id_rows - decoy) * copied).sum()), h))
    head_ov_scores.sort(reverse=True)
    copy_heads = [h for _, h in head_ov_scores[: min(3, num_q_h)]]
    active_kv_heads = sorted({h // grp for h in copy_heads})

    # Explicit 3-Axis Factored `(PK/FK_Edge[64] × TableSlot[32] × ColType[96])` code in `NoPE[64..256)`:
    g_code = torch.Generator().manual_seed(64256)
    pk_fk_edge_code = F.normalize(torch.randn(64, generator=g_code), dim=0)
    table_slot_b_code = F.normalize(torch.randn(32, generator=g_code), dim=0)
    col_type_code = F.normalize(torch.randn(max(16, pass_d - 96), generator=g_code), dim=0)
    code_pass = torch.cat([0.80 * pk_fk_edge_code, 0.55 * table_slot_b_code, 0.45 * col_type_code], dim=0)[:pass_d]

    key_raw = sum((wk[kv_h * hd + rot_d : kv_h * hd + hd].T @ (code_pass * k_norm_w[rot_d:])) * gamma_in for kv_h in active_kv_heads)
    u_key_stamp = _project_orth(key_raw, Q_wv_wu)

    query_raw = torch.zeros(d, dtype=torch.float32)
    has_interleaved_gate = int(wq.shape[0]) == 2 * int(wo.shape[1])
    for h in copy_heads:
        q_r0 = (h * 2 * hd if has_interleaved_gate else h * hd) + rot_d
        query_raw = query_raw + (wq[q_r0 : q_r0 + pass_d].T @ (code_pass * q_norm_w[rot_d:])) * gamma_in
        if has_interleaved_gate:
            gate_open_dir = wq[h * 2 * hd + hd : h * 2 * hd + 2 * hd].mean(dim=0) * gamma_in
            query_raw = query_raw + 0.45 * F.normalize(gate_open_dir, dim=0) * float(query_raw.norm().item() + 1.0)
    u_query_read = _project_orth(query_raw, Q_wv_wu)

    wv_leak_key = float((wv_scaled.float() @ u_key_stamp).norm().item())
    wv_leak_qry = float((wv_scaled.float() @ u_query_read).norm().item())

    Xp_ddl, Xn_ddl, Xp_jq, Xn_jq = fit.ddl, fit.ddl_off, fit.query, fit.query_off
    guard_rows[f'negative_rows.Prefill:ToolObs.{up_l}'] = guard.ddl_off
    guard_rows[f'negative_rows.ModePayload:Read.{up_l}'] = guard.query_off
    background = _fit_rows(tensors, meta, up_l, 'activations')
    background = Xn_ddl if background is None else background
    Xb_all = background[::max(1, len(background) // 768)][:768]
    guard_rows.setdefault(f'activations.{up_l}', torch.cat((guard.ddl, guard.query, guard.query_off)))

    wg_k, wu_k = solve_fisher_reverse_bias_slot_pair(
        Xp_ddl, [Xn_ddl], Xb_all, [Xp_ddl, Xn_ddl],
        pos_weight=220.0, neg_weight=280.0, bg_weight=240.0, within_weight=35.0, pair_weight=0.0,
        lam=50.0, g_pos=4.6, g_neg=-9.8, u_pos=1.0, irls_steps=7, irls_neg_thresh=-5.4, irls_neg_mult=3.5, irls_bg_thresh=-8.0,
    )
    wg_q, wu_q = solve_fisher_reverse_bias_slot_pair(
        Xp_jq, [Xn_jq], Xb_all, [Xp_jq, Xn_jq],
        pos_weight=220.0, neg_weight=300.0, bg_weight=270.0, within_weight=35.0, pair_weight=0.0,
        lam=52.0, g_pos=4.5, g_neg=-9.8, u_pos=1.0, irls_steps=7, irls_neg_thresh=-5.4, irls_neg_mult=3.5, irls_bg_thresh=-8.2,
    )
    fit_residuals = _fit_rows(tensors, meta, target_layer, 'residuals')
    r_t_med = (fit_residuals if fit_residuals is not None else Xp_jq).norm(dim=-1).median().item()
    width_scale = max(float((d / 1024.0) ** 0.5), r_t_med / 15.0)
    act_k = max(0.5, float((F.silu(Xp_ddl @ wg_k) * (Xp_ddl @ wu_k)).mean().item()))
    act_q = max(0.5, float((F.silu(Xp_jq @ wg_q) * (Xp_jq @ wu_q)).mean().item()))
    wd_k = ((2.6 * width_scale) / act_k) * u_key_stamp
    wd_q = ((2.4 * width_scale) / act_q) * u_query_read

    toolobs_entry = {
        "w_gate": torch.stack([wg_k, wg_k], dim=0).tolist(),
        "w_up": torch.stack([wu_k, wu_k], dim=0).tolist(),
        "w_down": torch.stack([0.5 * wd_k, 0.5 * wd_k], dim=1).tolist(),
    }
    read_payload_entry = {
        "w_gate": torch.stack([wg_q, wg_q], dim=0).tolist(),
        "w_up": torch.stack([wu_q, wu_q], dim=0).tolist(),
        "w_down": torch.stack([0.5 * wd_q, 0.5 * wd_q], dim=1).tolist(),
    }
    off_target_read = guard.query_off
    off_target_gate = off_target_read @ wg_q
    metrics = {
        "gqa_layer": int(gqa_l),
        "upstream_layer": int(up_l),
        "nope_slice": [int(rot_d), int(hd)],
        "ddl_positive_tokens": len(fit.ddl),
        "join_positive_tokens": len(fit.query),
        "background_source": "capture" if f"activations.{up_l}" in tensors else "operational_replay",
        "factored_axes": {"pk_fk_edge_dims": 64, "table_slot_dims": 32, "col_type_dims": int(pass_d - 96)},
        "copy_heads": [int(h) for h in copy_heads],
        "wv_linear_leakage_key": round(wv_leak_key, 7),
        "wv_linear_leakage_query": round(wv_leak_qry, 7),
        "fit_worlds": sorted(fit.worlds),
        "guard_worlds": sorted(guard.worlds),
        "fit_single_reads": fit.single_reads,
        "guard_single_reads": guard.single_reads,
        "fit_join_reads": fit.join_reads,
        "guard_join_reads": guard.join_reads,
        "fit_contrast": _measure_read_contrast(fit, [toolobs_entry], [read_payload_entry]),
        "guard_contrast": _measure_read_contrast(guard, [toolobs_entry], [read_payload_entry]),
        "off_target_read_act_max": (F.silu(off_target_gate) * (off_target_read @ wu_q)).abs().max().item(),
        "off_target_boundary_grazing_count": _count_grazing(off_target_gate) + _count_grazing(guard.ddl_off @ wg_k),
        "close_and_bg_gate_max": round(float(max((Xn_jq @ wg_q).max().item(), (Xb_all @ wg_q).max().item())), 2),
    }
    return str(up_l), [toolobs_entry], [read_payload_entry], metrics
