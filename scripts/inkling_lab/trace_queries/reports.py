from __future__ import annotations

from .. import trace_queries as _pkg
from . import Any, MountedTraceFlags, Path, Sequence, duckdb, html, os


def _fmt_val(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def _build_payload(
    columns: Sequence[str],
    raw_rows: Sequence[Sequence[Any]],
    *,
    banner: str | None = None,
    max_keep: int = 16,
) -> dict[str, Any]:
    total = len(raw_rows)
    sliced = raw_rows[:max_keep]
    rows = [[_pkg._fmt_val(c) for c in r] for r in sliced]
    return {
        "banner": banner,
        "columns": list(columns),
        "rows": rows,
        "total_rows": total,
    }


def render_trace_html_report(
    con: duckdb.DuckDBPyConnection,
    flags: MountedTraceFlags,
    out_html: Path,
    task_filter: str = "",
) -> dict[str, Any]:
    """Render a standalone, zero-CDN, XSS-safe interactive SVG/HTML supervision & turn-flare timeline."""
    esc = lambda s: html.escape(str(s if s is not None else "-"), quote=True)
    where_ep = "WHERE episode_id = ? OR task_id = ?" if task_filter else ""
    params_ep = [task_filter, task_filter] if task_filter else []
    ep_rows = con.execute(
        f"SELECT episode_id, task_id, group_key, passed, turns_count, bounced_count, final_posture FROM episodes_v {where_ep} ORDER BY episode_id",
        params_ep,
    ).fetchall()

    where_t = (
        "WHERE episode_id = ? OR episode_id IN (SELECT episode_id FROM episodes_v WHERE task_id = ?)"
        if task_filter
        else ""
    )
    turn_rows = con.execute(
        f"""
        SELECT episode_id, global_step, actor_id, COALESCE(parent_actor_id, ''), turn_id,
               role_stance, channel, posture_after, outcome_ok,
               v41_whitened_max_lag4_cos, min_clause_mass, prev_clause_mass
        FROM _turns_merged_v
        {where_t}
        ORDER BY episode_id, global_step, turn_id
        """,
        params_ep,
    ).fetchall()

    flare_count = 0
    svg_bars: list[str] = []
    bar_w = 18
    gap = 4
    total_bars = max(1, len(turn_rows))
    svg_w = max(480, total_bars * (bar_w + gap) + 40)
    svg_h = 150

    turn_tr_html: list[str] = []
    for idx, r in enumerate(turn_rows):
        eid, gstep, actor, parent_a, tid, role, chan, posture, ok_b, v41, c_mass, prev_m = r
        is_rut = v41 is not None and float(v41) >= 0.98
        is_drop = c_mass is not None and (
            float(c_mass) < 0.05
            or (
                prev_m is not None
                and (float(prev_m) - float(c_mass) >= 0.15 or float(c_mass) <= 0.45 * float(prev_m))
            )
        )
        is_unver = str(posture) in ("unverified_merge", "integration_unverified") or (
            str(chan) == "respond" and not bool(ok_b)
        )
        if is_rut or is_drop or is_unver:
            flare_count += 1
        color = "#d9480f" if is_rut else ("#e67700" if is_drop else ("#c92a2a" if not ok_b or is_unver else "#2b8a3e"))
        cos_h = int(round(min(1.0, max(0.08, float(v41) if v41 is not None else 0.18)) * 96))
        x = 24 + idx * (bar_w + gap)
        y = 118 - cos_h
        tip = esc(
            f"{eid} step={gstep} actor={actor} t={tid} op={chan} posture={posture} "
            f"v41={_pkg._fmt_val(v41)} clause={_pkg._fmt_val(c_mass)}"
        )
        svg_bars.append(
            f'<rect x="{x}" y="{y}" width="{bar_w}" height="{cos_h}" rx="2" fill="{color}">'
            f"<title>{tip}</title></rect>"
        )
        badges = []
        if is_rut:
            badges.append('<span class="badge rut">v41_rut</span>')
        if is_drop:
            badges.append('<span class="badge drop">l23_drop</span>')
        if is_unver:
            badges.append('<span class="badge unver">unverified</span>')
        badge_html = " ".join(badges) if badges else "-"
        turn_tr_html.append(
            "<tr>"
            f"<td>{esc(eid)}</td><td>{int(gstep)}</td><td>{esc(actor)}</td>"
            f"<td>{esc(parent_a or '-')}</td><td>{int(tid)}</td><td>{esc(role)}</td>"
            f"<td>{esc(chan)}</td><td>{esc(posture)}</td><td>{'OK' if ok_b else 'BOUNCE'}</td>"
            f"<td>{esc(_pkg._fmt_val(v41))}</td><td>{esc(_pkg._fmt_val(c_mass))}</td><td>{badge_html}</td>"
            "</tr>"
        )

    ep_tr_html = [
        "<tr>"
        f"<td>{esc(e[0])}</td><td>{esc(e[1])}</td><td>{esc(e[2])}</td>"
        f"<td>{'UNGRADED' if e[3] is None else 'PASS' if e[3] else 'FAIL'}</td><td>{int(e[4])}</td>"
        f"<td>{int(e[5])}</td><td>{esc(e[6])}</td>"
        "</tr>"
        for e in ep_rows
    ]

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Portia Flight &amp; Trace Supervision Timeline ({esc(flags.source_label())})</title>
<style>
body {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background: #0f1419; color: #e6edf3; margin: 20px; }}
h1, h2 {{ color: #f0f6fc; margin-bottom: 8px; }}
.meta {{ color: #8b949e; margin-bottom: 16px; }}
.panel {{ background: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 14px; margin-bottom: 18px; overflow-x: auto; }}
table {{ border-collapse: collapse; width: 100%; font-size: 12px; }}
th, td {{ border-bottom: 1px solid #21262d; padding: 6px 8px; text-align: left; white-space: nowrap; }}
th {{ color: #79c0ff; background: #0d1117; }}
.badge {{ padding: 1px 6px; border-radius: 4px; font-size: 11px; font-weight: 600; }}
.rut {{ background: #5c1f0c; color: #ffa94d; }}
.drop {{ background: #5c3c00; color: #ffd43b; }}
.unver {{ background: #5c1414; color: #ff8787; }}
input {{ background: #0d1117; color: #e6edf3; border: 1px solid #30363d; border-radius: 4px; padding: 5px 8px; width: 280px; margin-bottom: 10px; }}
</style>
</head>
<body>
<h1>Portia Flight &amp; Trace Supervision Timeline</h1>
<div class="meta">sources={esc(flags.source_label())} &middot; episodes={len(ep_rows)} &middot; turns={len(turn_rows)} &middot; flare_turns={flare_count}</div>
<div class="panel">
<h2>Episodes</h2>
<table>
<thead><tr><th>episode_id</th><th>task_id</th><th>arm</th><th>verdict</th><th>turns</th><th>bounced</th><th>final_posture</th></tr></thead>
<tbody>{''.join(ep_tr_html) or '<tr><td colspan="7">(0 episodes)</td></tr>'}</tbody>
</table>
</div>
<div class="panel">
<h2>Turn Activation &amp; Flare Strip (hover bars for Visit-41 &amp; L23 Clause Mass)</h2>
<svg width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}" xmlns="http://www.w3.org/2000/svg">
<line x1="20" y1="118" x2="{svg_w - 12}" y2="118" stroke="#30363d" stroke-width="1"/>
<line x1="20" y1="24" x2="{svg_w - 12}" y2="24" stroke="#5c1f0c" stroke-dasharray="4,4" stroke-width="1"/>
{''.join(svg_bars)}
</svg>
</div>
<div class="panel">
<h2>Actor Turn Ledger</h2>
<input id="turnFilter" type="text" placeholder="Filter by actor, channel, posture, or flare..." oninput="(function(q){{var ql=q.toLowerCase();document.querySelectorAll('#turnBody tr').forEach(function(r){{r.style.display=r.textContent.toLowerCase().indexOf(ql)>=0?'':'none';}});}})(this.value)">
<table>
<thead><tr><th>episode</th><th>step</th><th>actor</th><th>parent</th><th>turn</th><th>role</th><th>op</th><th>posture</th><th>status</th><th>v41_cos</th><th>clause_min</th><th>flares</th></tr></thead>
<tbody id="turnBody">{''.join(turn_tr_html) or '<tr><td colspan="12">(0 turns)</td></tr>'}</tbody>
</table>
</div>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    tmp_html = out_html.with_name(f".{out_html.name}.tmp.{os.getpid()}")
    tmp_html.write_text(doc, encoding="utf-8")
    os.replace(tmp_html, out_html)
    size_b = out_html.stat().st_size
    return _pkg._build_payload(
        ["html_path", "episodes", "turns", "flares", "bytes"],
        [[str(out_html), len(ep_rows), len(turn_rows), flare_count, size_b]],
        banner=f"[trace html: {flags.source_label()}]",
        max_keep=4,
    )
