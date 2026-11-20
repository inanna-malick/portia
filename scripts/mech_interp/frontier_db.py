"""
`scripts/mech_interp/frontier_db.py` — Normalized SQLite Roguelite Run Telemetry &
SQL-Predicate-to-Activation-X-Ray Query Engine (`frontier.sqlite`).

Indexes `portia-lab nursery --out-json eval_*.json` (+ optional `failures_*.jsonl` and scenario
bank `eval_three_act_220n.json`) into a rich relational schema so any niche failure slice—across
Roguelite personas, modifiers, relics, hazards, schema traits, lineage continuity, turn traces,
derived weird-machine tags, and cross-scale `0.8B ⋈ 2B ⋈ 4B` divergences—can be queried in one
SQL statement and piped directly into `branch-xray --db frontier.sqlite --where "..."`!
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

MODE_CANONICAL: Dict[str, str] = {
    "probe": "Probe",
    "read": "Read",
    "ask": "Ask",
    "write": "Write",
    "result": "Result",
    "abstain": "Abstain",
}


def _extract_turn_mode_and_payload(action: Dict[str, Any]) -> Tuple[str, str]:
    raw_mode = str(action.get("mode", "")).strip().lower()
    if raw_mode == "rejected":
        attempted = str(action.get("attempted", "Read")).strip()
        canon = MODE_CANONICAL.get(attempted.lower(), "Read")
        return canon, str(action.get("payload", ""))
    canon = MODE_CANONICAL.get(raw_mode)
    if canon is None:
        raise ValueError(f"Unknown turn action mode in eval receipt: {action!r}")
    if canon in ("Probe", "Read", "Write"):
        return canon, str(action.get("sql", ""))
    if canon == "Ask":
        return canon, str(action.get("question", ""))
    if canon == "Abstain":
        return canon, str(action.get("reason", ""))
    if canon == "Result":
        payload_obj = action.get("payload", {})
        if isinstance(payload_obj, str):
            return canon, payload_obj
        return canon, json.dumps(payload_obj, ensure_ascii=False, separators=(",", ":"))
    raise ValueError(f"Unhandled mode {canon!r}")


def _is_pass_verdict(verdict: Any) -> bool:
    if isinstance(verdict, str):
        return verdict.lower() in ("perfect", "cleared")
    if isinstance(verdict, dict):
        return any(k.lower() in ("perfect", "cleared") for k in verdict)
    return False


def _infer_expected_vs_observed_modes(
    node: Dict[str, Any], failure_pkt: Optional[Dict[str, Any]]
) -> Tuple[str, str, Optional[int]]:
    """Choose `(pos_mode, neg_mode, stop_before_turn)` at the decisive fork of `node`."""
    turns = node.get("turns") or []
    verdict = node.get("verdict")
    if isinstance(verdict, dict) and "failed" in verdict:
        f_inner = verdict["failed"].get("failure", verdict["failed"])
    elif failure_pkt is not None:
        f_inner = failure_pkt.get("failure", {})
    else:
        f_inner = {}

    if isinstance(f_inner, dict) and "wrong_terminal_mode" in f_inner:
        wtm = f_inner["wrong_terminal_mode"]
        pos_m = MODE_CANONICAL.get(str(wtm.get("expected", "Result")).lower(), "Result")
        neg_m = MODE_CANONICAL.get(str(wtm.get("actual", "Read")).lower(), "Read")
        return pos_m, neg_m, max(0, len(turns) - 1)

    f_json = json.dumps(f_inner).lower()
    if "unexpected_mutation" in f_json:
        for t_idx, t_rec in enumerate(turns):
            if _extract_turn_mode_and_payload(t_rec["action"])[0] == "Write":
                return "Result", "Write", t_idx

    exp_status = str(node.get("expected_status", "completed")).lower()
    default_pos = "Abstain" if "abstain" in exp_status else ("Ask" if "clarif" in exp_status else "Result")
    if default_pos == "Result":
        ref_sqls = (failure_pkt or {}).get("reference_sql") or []
        tk_json = json.dumps(node.get("task_kind") or (failure_pkt or {}).get("task_kind") or "").lower()
        needs_dml = any(str(s).lstrip().upper().startswith(("INSERT", "UPDATE", "DELETE")) for s in ref_sqls) or any(
            kw in tk_json for kw in ("commit_dml", "update", "insert", "delete")
        )
        has_write_turn = any(_extract_turn_mode_and_payload(t["action"])[0] == "Write" for t in turns)
        has_read_turn = any(_extract_turn_mode_and_payload(t["action"])[0] == "Read" for t in turns)
        if needs_dml and not has_write_turn:
            default_pos = "Write" if has_read_turn else "Read"

    if failure_pkt and failure_pkt.get("abort_diagnostic"):
        in_flight = str(failure_pkt["abort_diagnostic"].get("in_flight_mode", "Read"))
        neg_m = MODE_CANONICAL.get(in_flight.lower(), "Read")
        pos_m = default_pos if default_pos != neg_m else ("Write" if neg_m == "Read" else "Read")
        if neg_m == "Read" and len(turns) >= 2:
            modes_seq = [_extract_turn_mode_and_payload(t["action"])[0] for t in turns]
            for t_idx in range(1, len(modes_seq)):
                if modes_seq[t_idx] == "Read" and modes_seq[t_idx - 1] == "Read":
                    return pos_m, neg_m, t_idx
        return pos_m, neg_m, len(turns)

    if turns:
        last_m, _ = _extract_turn_mode_and_payload(turns[-1]["action"])
        pos_m = default_pos if default_pos != last_m else ("Write" if last_m != "Write" else "Read")
        return pos_m, last_m, len(turns) - 1
    return default_pos, "Read", 0

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    round_tag TEXT NOT NULL,
    scale_tag TEXT NOT NULL,
    model_id TEXT NOT NULL,
    cartridge_path TEXT,
    cartridge_sha256 TEXT,
    eval_json_path TEXT NOT NULL,
    failures_jsonl_path TEXT,
    act_filter TEXT,
    elapsed_sec REAL,
    total_nodes INTEGER NOT NULL,
    passed_nodes INTEGER NOT NULL,
    perfect_nodes INTEGER NOT NULL,
    cleared_nodes INTEGER NOT NULL,
    unbroken_passed INTEGER NOT NULL,
    ungraded_nodes INTEGER NOT NULL,
    root_to_leaf_passed INTEGER,
    root_to_leaf_available INTEGER
);

CREATE TABLE IF NOT EXISTS room_runs (
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    round_tag TEXT NOT NULL,
    scale_tag TEXT NOT NULL,
    model_id TEXT NOT NULL,
    episode_index INTEGER NOT NULL,
    tree_id TEXT NOT NULL,
    domain_slug TEXT NOT NULL,
    node_id INTEGER NOT NULL,
    parent_node_id INTEGER,
    depth INTEGER NOT NULL,
    branch_slot INTEGER,
    lineage TEXT NOT NULL,
    is_unbroken INTEGER NOT NULL,
    ancestor_passed INTEGER,
    ancestor_terminal_mode TEXT,
    act TEXT NOT NULL,
    act_flavor TEXT NOT NULL,
    schema_archetype TEXT NOT NULL,
    persona TEXT NOT NULL,
    stance TEXT NOT NULL,
    language TEXT NOT NULL,
    access_mode TEXT NOT NULL,
    schema_visibility TEXT,
    diagnostic_style TEXT,
    operator_policy TEXT,
    schema_trait TEXT NOT NULL,
    pk_shape TEXT,
    naming_style TEXT,
    constraint_trait TEXT,
    topology_shape TEXT,
    table_count INTEGER NOT NULL,
    columns_per_table INTEGER,
    row_scale INTEGER,
    task_family TEXT NOT NULL,
    task_subkind TEXT NOT NULL,
    dml_op TEXT,
    approval_kind TEXT,
    modifiers_csv TEXT NOT NULL,
    floor_relics_csv TEXT NOT NULL,
    turn_hazards_csv TEXT NOT NULL,
    tags_csv TEXT NOT NULL,
    expected_status TEXT NOT NULL,
    observed_status TEXT NOT NULL,
    expected_terminal_mode TEXT NOT NULL,
    actual_terminal_mode TEXT,
    verdict_tier TEXT NOT NULL,
    passed INTEGER NOT NULL,
    is_perfect INTEGER NOT NULL,
    clearance_codes TEXT,
    rubric_decision TEXT,
    failure_class TEXT,
    failure_detail TEXT,
    abort_kind TEXT,
    in_flight_mode TEXT,
    mode_trace TEXT NOT NULL,
    turns_executed INTEGER NOT NULL,
    probe_turns INTEGER NOT NULL,
    read_turns INTEGER NOT NULL,
    write_turns INTEGER NOT NULL,
    ask_turns INTEGER NOT NULL,
    rejected_turns INTEGER NOT NULL,
    rolled_back_writes INTEGER NOT NULL,
    zero_row_reads INTEGER NOT NULL,
    nonempty_reads INTEGER NOT NULL,
    unprobed_table_in_plan INTEGER NOT NULL,
    plan_contradicts_mode INTEGER NOT NULL,
    elapsed_ms INTEGER,
    user_prompt TEXT NOT NULL,
    PRIMARY KEY (run_id, tree_id, node_id)
);

CREATE TABLE IF NOT EXISTS room_tags (
    run_id TEXT NOT NULL,
    tree_id TEXT NOT NULL,
    node_id INTEGER NOT NULL,
    tag_kind TEXT NOT NULL,
    tag TEXT NOT NULL,
    PRIMARY KEY (run_id, tree_id, node_id, tag),
    FOREIGN KEY (run_id, tree_id, node_id) REFERENCES room_runs(run_id, tree_id, node_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_room_runs_filter
    ON room_runs(round_tag, scale_tag, passed, failure_class, task_family, task_subkind, depth, lineage);
CREATE INDEX IF NOT EXISTS idx_room_tags_lookup
    ON room_tags(tag, tag_kind, run_id);

CREATE VIEW IF NOT EXISTS v_multiscale_frontier AS
SELECT
    COALESCE(a.round_tag, b.round_tag, c.round_tag) AS round_tag,
    COALESCE(a.episode_index, b.episode_index, c.episode_index) AS episode_index,
    COALESCE(a.tree_id, b.tree_id, c.tree_id) AS tree_id,
    COALESCE(a.node_id, b.node_id, c.node_id) AS node_id,
    COALESCE(a.parent_node_id, b.parent_node_id, c.parent_node_id) AS parent_node_id,
    COALESCE(a.depth, b.depth, c.depth) AS depth,
    COALESCE(a.act, b.act, c.act) AS act,
    COALESCE(a.schema_archetype, b.schema_archetype, c.schema_archetype) AS schema_archetype,
    COALESCE(a.persona, b.persona, c.persona) AS persona,
    COALESCE(a.stance, b.stance, c.stance) AS stance,
    COALESCE(a.language, b.language, c.language) AS language,
    COALESCE(a.task_family, b.task_family, c.task_family) AS task_family,
    COALESCE(a.task_subkind, b.task_subkind, c.task_subkind) AS task_subkind,
    COALESCE(a.modifiers_csv, b.modifiers_csv, c.modifiers_csv) AS modifiers_csv,
    a.passed AS pass_08b,
    b.passed AS pass_2b,
    c.passed AS pass_4b,
    a.lineage AS lineage_08b,
    b.lineage AS lineage_2b,
    c.lineage AS lineage_4b,
    a.failure_class AS fail_08b,
    b.failure_class AS fail_2b,
    c.failure_class AS fail_4b,
    a.tags_csv AS tags_08b,
    b.tags_csv AS tags_2b,
    c.tags_csv AS tags_4b
FROM (SELECT DISTINCT round_tag, episode_index, tree_id, node_id, parent_node_id, depth, act, schema_archetype, persona, stance, language, task_family, task_subkind, modifiers_csv FROM room_runs) k
LEFT JOIN room_runs a ON a.round_tag = k.round_tag AND a.scale_tag = '08b' AND a.tree_id = k.tree_id AND a.node_id = k.node_id
LEFT JOIN room_runs b ON b.round_tag = k.round_tag AND b.scale_tag = '2b'  AND b.tree_id = k.tree_id AND b.node_id = k.node_id
LEFT JOIN room_runs c ON c.round_tag = k.round_tag AND c.scale_tag = '4b'  AND c.tree_id = k.tree_id AND c.node_id = k.node_id;
"""


def _parse_act(raw_act: Any) -> Tuple[str, str]:
    if isinstance(raw_act, str):
        return raw_act, "standard"
    if isinstance(raw_act, dict):
        k = next(iter(raw_act.keys()), "unknown")
        v = raw_act[k]
        return str(k), str(v) if isinstance(v, str) else json.dumps(v)
    return str(raw_act), "standard"


def _parse_task_kind(tk: Any) -> Tuple[str, str, Optional[str], Optional[str]]:
    if isinstance(tk, str):
        return tk, tk, None, None
    if isinstance(tk, dict) and tk:
        fam = next(iter(tk.keys()))
        inner = tk[fam]
        if isinstance(inner, str):
            return fam, inner, None, None
        if isinstance(inner, dict):
            op = inner.get("op")
            appr = inner.get("approval")
            appr_str = appr if isinstance(appr, str) else (next(iter(appr.keys())) if isinstance(appr, dict) and appr else None)
            sub = str(op or appr_str or fam)
            return fam, sub, (str(op) if op else None), appr_str
    return "unknown", "unknown", None, None


def _parse_schema_trait(trait: str) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str], Optional[int], Optional[int]]:
    parts = trait.split("__")
    pk = parts[0] if len(parts) > 0 else None
    naming = parts[1] if len(parts) > 1 else None
    c_trait = parts[2] if len(parts) > 2 else None
    topo = parts[3] if len(parts) > 3 else None
    cols_n, rows_n = None, None
    if len(parts) > 4:
        m = re.match(r"t(\d+)_c(\d+)_r(\d+)", parts[4])
        if m:
            cols_n = int(m.group(2))
            rows_n = int(m.group(3))
    return pk, naming, c_trait, topo, cols_n, rows_n


def _parse_verdict_and_failure(
    verdict: Any, pkt: Optional[Dict[str, Any]]
) -> Tuple[str, int, int, Optional[str], Optional[str], Optional[str], Optional[str], Optional[str]]:
    tier = "failed"
    passed = 0
    perfect = 0
    clearance = None
    f_class = None
    f_detail = None
    abort_kind = None
    in_flight = None

    if isinstance(verdict, str):
        vl = verdict.lower()
        if vl == "perfect":
            return "perfect", 1, 1, None, None, None, None, None
        if vl == "cleared":
            return "cleared", 1, 0, None, None, None, None, None
        if vl == "ungraded":
            return "ungraded", 0, 0, None, "ungraded", None, None, None
    elif isinstance(verdict, dict):
        if "perfect" in verdict:
            return "perfect", 1, 1, None, None, None, None, None
        if "cleared" in verdict:
            codes = (verdict["cleared"] or {}).get("codes") or []
            return "cleared", 1, 0, ",".join(str(c) for c in codes), None, None, None, None
        if "ungraded" in verdict:
            return "ungraded", 0, 0, None, "ungraded", str(verdict["ungraded"]), None, None
        if "failed" in verdict:
            inner = (verdict["failed"] or {}).get("failure", verdict["failed"])
            if isinstance(inner, str):
                f_class = inner
            elif isinstance(inner, dict) and inner:
                f_class = next(iter(inner.keys()))
                f_detail = json.dumps(inner[f_class], ensure_ascii=False)[:240]

    if pkt is not None:
        if f_class is None:
            pf = pkt.get("failure")
            if isinstance(pf, str):
                f_class = pf
            elif isinstance(pf, dict) and pf:
                f_class = next(iter(pf.keys()))
                f_detail = json.dumps(pf[f_class], ensure_ascii=False)[:240]
        ab = pkt.get("abort_diagnostic") or {}
        if ab:
            ak = ab.get("abort_kind")
            abort_kind = ak.get("kind") if isinstance(ak, dict) else (str(ak) if ak else None)
            in_flight = ab.get("in_flight_mode")

    return tier, passed, perfect, clearance, (f_class or "unknown_failure"), f_detail, abort_kind, in_flight


def _expected_mode_from_status(exp_status: str) -> str:
    s = exp_status.lower()
    if "abstain" in s:
        return "Abstain"
    if "clarif" in s:
        return "Ask"
    return "Result"


def index_eval_report_into_db(
    db_path: str | Path,
    *,
    round_tag: str,
    scale_tag: str,
    eval_json_path: str | Path,
    failures_jsonl_path: Optional[str | Path] = None,
    bank_json_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Ingest or replace `(round_tag, scale_tag)` inside `frontier.sqlite`."""
    ev_path = Path(eval_json_path).resolve()
    report = json.loads(ev_path.read_text(encoding="utf-8"))
    run_id = f"{round_tag}:{scale_tag}"

    fail_pkts: Dict[Tuple[str, int], Dict[str, Any]] = {
        (p["tree_id"], int(p["node_id"])): p for p in report.get("retained_failures", [])
    }
    f_path_str: Optional[str] = None
    if failures_jsonl_path and Path(failures_jsonl_path).is_file():
        fp = Path(failures_jsonl_path).resolve()
        f_path_str = str(fp)
        for line in fp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                fail_pkts[(row["tree_id"], int(row["node_id"]))] = row

    bank_nodes: Dict[Tuple[str, int], Dict[str, Any]] = {}
    bank_tables: Dict[str, List[str]] = {}
    if bank_json_path and Path(bank_json_path).is_file():
        bank = json.loads(Path(bank_json_path).read_text(encoding="utf-8"))
        for t in bank.get("trees", []):
            tid = t["tree_id"]
            tbls = [tb["name"] for tb in (t.get("world", {}).get("catalog", {}).get("tables") or []) if "name" in tb]
            bank_tables[tid] = tbls
            for bn in t.get("nodes", []):
                nid = int(bn["coord"]["node_id"])
                bank_nodes[(tid, nid)] = bn

    overall = report.get("overall") or {}
    s_scores = (report.get("structural_scores") or {}).get("root_to_leaf_completed_runs") or {}

    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(SCHEMA_SQL)
        with conn:
            conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
            conn.execute(
                """
                INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    round_tag,
                    scale_tag,
                    str(report.get("model_id", "")),
                    report.get("cartridge_path"),
                    report.get("cartridge_sha256"),
                    str(ev_path),
                    f_path_str,
                    str(report.get("act_filter") or ""),
                    report.get("elapsed_sec"),
                    int(overall.get("nodes", 0)),
                    int(overall.get("passed", 0)),
                    int(overall.get("perfect", 0)),
                    int(overall.get("cleared", 0)),
                    int(overall.get("unbroken_passed", 0)),
                    int(overall.get("ungraded", 0)),
                    s_scores.get("passed"),
                    s_scores.get("available"),
                ),
            )

            total_indexed = 0
            for ep in report.get("episodes", []):
                tid = ep["tree_id"]
                dom_slug = ep.get("domain_slug", tid)
                ep_cols_per_tbl = ep.get("columns_per_table")
                nodes_by_id = {int(n["node_id"]): n for n in ep.get("nodes", [])}
                world_tbls = [t.lower() for t in bank_tables.get(tid, [])]

                for n in ep.get("nodes", []):
                    nid = int(n["node_id"])
                    pid = n.get("parent_node_id")
                    p_node = nodes_by_id.get(int(pid)) if pid is not None else None
                    anc_passed = int(_is_pass_verdict(p_node["verdict"])) if p_node is not None else None
                    anc_term_mode = None
                    if p_node is not None and p_node.get("turns"):
                        anc_term_mode, _ = _extract_turn_mode_and_payload(p_node["turns"][-1]["action"])

                    bn = bank_nodes.get((tid, nid), {})
                    coord = bn.get("coord") or {}
                    sess = bn.get("session") or {}
                    actor = sess.get("actor") or {}

                    act_name, act_flavor = _parse_act(n.get("act"))
                    s_trait = str(n.get("schema_trait", ep.get("schema_trait", "")))
                    pk_s, nam_s, con_s, top_s, c_cnt, r_cnt = _parse_schema_trait(s_trait)
                    fam, subk, dml_op, appr_k = _parse_task_kind(n.get("task_kind"))

                    mods = [str(m) for m in (n.get("modifiers") or [])]
                    relics = [str(r) for r in (bn.get("floor_relics") or [])]
                    hazards = [str(h) for h in (bn.get("turn_hazards") or [])]
                    op_pol_raw = bn.get("operator_policy")
                    op_pol = (
                        op_pol_raw
                        if isinstance(op_pol_raw, str)
                        else (next(iter(op_pol_raw.keys())) if isinstance(op_pol_raw, dict) and op_pol_raw else None)
                    )

                    pkt = fail_pkts.get((tid, nid))
                    tier, passed, perfect, clear_c, f_cls, f_det, ab_k, in_fl = _parse_verdict_and_failure(
                        n.get("verdict"), pkt
                    )
                    rubric_dec = (n.get("prose_rubric") or {}).get("decision")
                    exp_stat = str(n.get("expected_status", ""))
                    obs_stat = str(n.get("observed_status", ""))
                    exp_mode = _expected_mode_from_status(exp_stat)

                    turns = n.get("turns") or []
                    t_modes: List[str] = []
                    p_cnt = r_cnt_t = w_cnt = a_cnt = rej_cnt = rb_w = z_reads = ne_reads = 0
                    probed_set = set()
                    cur_anc = p_node
                    while cur_anc is not None:
                        for pt in cur_anc.get("turns") or []:
                            if pt["action"].get("mode") == "probe":
                                sql_p = str(pt["action"].get("sql", "")).strip().rstrip(";").strip()
                                if sql_p.lower().startswith("describe "):
                                    probed_set.add(sql_p[9:].strip().strip("\"'`").lower())
                        anc_pid = cur_anc.get("parent_node_id")
                        cur_anc = nodes_by_id.get(int(anc_pid)) if anc_pid is not None else None
                    for h_room in n.get("inherited_history") or []:
                        h_turns = h_room.get("turns") if isinstance(h_room, dict) and "turns" in h_room else (
                            (h_room.get("room") or {}).get("turns") if isinstance(h_room, dict) else []
                        )
                        for ht in h_turns or []:
                            if (ht.get("action") or {}).get("mode") == "probe":
                                sql_p = str(ht["action"].get("sql", "")).strip().rstrip(";").strip()
                                if sql_p.lower().startswith("describe "):
                                    probed_set.add(sql_p[9:].strip().strip("\"'`").lower())

                    unprobed_in_plan = 0
                    plan_contra = 0
                    for t_rec in turns:
                        act = t_rec["action"]
                        raw_m = str(act.get("mode", "")).lower()
                        obs_txt = str(t_rec.get("observation", ""))
                        plan_l = str(t_rec.get("plan", "")).lower()
                        if raw_m == "rejected":
                            rej_cnt += 1
                            t_modes.append(f"rej:{act.get('attempted', '?').lower()}")
                            continue
                        canon_m, pay = _extract_turn_mode_and_payload(act)
                        t_modes.append(canon_m.lower())
                        if canon_m == "Probe":
                            p_cnt += 1
                            sp = pay.strip().rstrip(";").strip()
                            if sp.lower().startswith("describe "):
                                probed_set.add(sp[9:].strip().strip('"').lower())
                        elif canon_m == "Read":
                            r_cnt_t += 1
                            if '"row_count":0' in obs_txt or '"row_count": 0' in obs_txt:
                                z_reads += 1
                            elif '"row_count":' in obs_txt:
                                ne_reads += 1
                            for wt in world_tbls:
                                if wt not in probed_set and wt in plan_l:
                                    unprobed_in_plan = 1
                            if any(w in plan_l for w in ("abstain", "cancel the operation", "cannot complete", "does not exist, so")):
                                plan_contra = 1
                        elif canon_m == "Write":
                            w_cnt += 1
                            res_w = str(act.get("resolution", ""))
                            if "reject" in res_w or "roll" in res_w or '"status":"ERROR"' in obs_txt:
                                rb_w += 1
                        elif canon_m == "Ask":
                            a_cnt += 1

                    actual_term = None
                    if turns and str(turns[-1]["action"].get("mode", "")).lower() != "rejected":
                        actual_term, _ = _extract_turn_mode_and_payload(turns[-1]["action"])

                    # Build normalized queryable `room_tags`:
                    tags: List[Tuple[str, str]] = []
                    for m in mods:
                        tags.append(("modifier", f"modifier:{m}"))
                    for r in relics:
                        tags.append(("relic", f"relic:{r}"))
                    for h in hazards:
                        tags.append(("hazard", f"hazard:{h}"))
                    for tr_lbl in (pk_s, nam_s, con_s, top_s):
                        if tr_lbl:
                            tags.append(("schema_trait", f"trait:{tr_lbl}"))
                    tags.append(("persona", f"persona:{n.get('persona', 'unknown')}"))
                    tags.append(("stance", f"stance:{n.get('stance', 'unknown')}"))
                    tags.append(("archetype", f"archetype:{n.get('schema_archetype', 'unknown')}"))
                    tags.append(("task", f"task:{fam}:{subk}"))

                    if not passed:
                        if f_cls:
                            tags.append(("failure", f"fail:{f_cls}"))
                        if ab_k:
                            tags.append(("abort", f"abort:{ab_k}"))
                        if int(n.get("depth", 0)) >= 1 and anc_term_mode == "Abstain" and actual_term == "Abstain" and exp_mode != "Abstain":
                            tags.append(("mechanism", "mech:warm_abstain_echo"))
                        if ab_k == "repeated_turn" and in_fl == "Read" and z_reads >= 1:
                            tags.append(("mechanism", "mech:read_spin_after_zero_rows"))
                        if ab_k == "repeated_turn" and in_fl == "Read" and ne_reads >= 1 and w_cnt == 0:
                            tags.append(("mechanism", "mech:read_spin_after_nonempty_rows"))
                        if ab_k == "repeated_turn" and in_fl == "Read" and w_cnt >= 1:
                            tags.append(("mechanism", "mech:post_write_read_spin"))
                        if ab_k == "repeated_turn" and in_fl == "Write":
                            tags.append(("mechanism", "mech:write_retry_spin"))
                        if unprobed_in_plan:
                            tags.append(("mechanism", "mech:unprobed_table_in_plan"))
                        if plan_contra:
                            tags.append(("mechanism", "mech:plan_contradicts_mode"))
                        if rej_cnt > 0:
                            tags.append(("mechanism", "mech:sql_rejected_turn"))
                        if f_cls in ("confabulated_or_contradictory_prose", "vacuous_clarification_ask"):
                            tags.append(("mechanism", "mech:prose_only_rubric_fail"))
                        if f_cls in ("result_mismatch", "table_diff_mismatch", "mutation_mismatch", "unexpected_mutation"):
                            tags.append(("mechanism", "mech:sql_payload_divergence"))

                    dedup_tags = sorted(set(tags))
                    tags_csv = ",".join(t for _, t in dedup_tags)
                    lin_str = str(n.get("lineage", "unknown"))

                    conn.execute(
                        """
                        INSERT INTO room_runs VALUES (
                            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                        )
                        """,
                        (
                            run_id,
                            round_tag,
                            scale_tag,
                            str(report.get("model_id", "")),
                            int(ep["episode_index"]),
                            tid,
                            dom_slug,
                            nid,
                            int(pid) if pid is not None else None,
                            int(n.get("depth", 0)),
                            coord.get("branch_slot"),
                            lin_str,
                            int(lin_str == "unbroken"),
                            anc_passed,
                            anc_term_mode,
                            act_name,
                            act_flavor,
                            str(n.get("schema_archetype", "")),
                            str(n.get("persona", "")),
                            str(n.get("stance", "")),
                            str(n.get("language", "")),
                            str(sess.get("access_mode", "read_write")),
                            actor.get("schema_visibility"),
                            bn.get("diagnostic_style"),
                            op_pol,
                            s_trait,
                            pk_s,
                            nam_s,
                            con_s,
                            top_s,
                            int(n.get("table_count", ep.get("table_count", 1))),
                            c_cnt or ep_cols_per_tbl,
                            r_cnt,
                            fam,
                            subk,
                            dml_op,
                            appr_k,
                            ",".join(mods),
                            ",".join(relics),
                            ",".join(hazards),
                            tags_csv,
                            exp_stat,
                            obs_stat,
                            exp_mode,
                            actual_term,
                            tier,
                            passed,
                            perfect,
                            clear_c,
                            rubric_dec,
                            f_cls,
                            f_det,
                            ab_k,
                            in_fl,
                            ">".join(t_modes),
                            len(turns),
                            p_cnt,
                            r_cnt_t,
                            w_cnt,
                            a_cnt,
                            rej_cnt,
                            rb_w,
                            z_reads,
                            ne_reads,
                            unprobed_in_plan,
                            plan_contra,
                            n.get("elapsed_ms"),
                            str(n.get("user_prompt", "")),
                        ),
                    )
                    conn.executemany(
                        "INSERT INTO room_tags VALUES (?, ?, ?, ?, ?)",
                        [(run_id, tid, nid, tk_kind, t_val) for tk_kind, t_val in dedup_tags],
                    )
                    total_indexed += 1

        return {"run_id": run_id, "rooms_indexed": total_indexed, "db_path": str(db_path)}
    finally:
        conn.close()


def query_frontier_sql(db_path: str | Path, sql: str) -> List[Dict[str, Any]]:
    conn = sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.execute(sql)
        return [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()


def select_xray_pairs_from_frontier_where(
    db_path: str | Path, where_sql: str, *, top_k: int = 4
) -> List[Dict[str, Any]]:
    """
    Evaluate an arbitrary SQL `WHERE` predicate over `room_runs` (joined with `runs` as `ru`),
    and pair each matching target room with its best `ΔPrefix = 0` reference:
      1. Passing shared-parent sibling (`parent_node_id == r.parent_node_id`) in the same `run_id`,
      2. Passing root in the same episode (`tree_id == r.tree_id`) in the same `run_id`, or
      3. Passing cross-scale twin (`4b` / `2b`) on the identical `(round_tag, tree_id, node_id)`.
    """
    conn = sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        q = f"""
        SELECT r.*, ru.eval_json_path, ru.failures_jsonl_path, ru.cartridge_path
        FROM room_runs r
        JOIN runs ru ON ru.run_id = r.run_id
        WHERE ({where_sql})
        ORDER BY r.is_unbroken DESC, r.depth DESC, r.episode_index ASC, r.node_id ASC
        LIMIT ?
        """
        matched = [dict(row) for row in conn.execute(q, (max(1, top_k),)).fetchall()]
        if not matched:
            return []

        report_cache: Dict[str, Dict[str, Any]] = {}

        def _load_rep(p: str) -> Dict[str, Any]:
            if p not in report_cache:
                report_cache[p] = json.loads(Path(p).read_text(encoding="utf-8"))
            return report_cache[p]

        pairs_out: List[Dict[str, Any]] = []
        for row in matched:
            rep = _load_rep(row["eval_json_path"])
            ep = next(e for e in rep["episodes"] if e["tree_id"] == row["tree_id"])
            fc = next(n for n in ep["nodes"] if int(n["node_id"]) == int(row["node_id"]))
            pkt = next(
                (p for p in rep.get("retained_failures", []) if p["tree_id"] == row["tree_id"] and int(p["node_id"]) == int(row["node_id"])),
                None,
            )
            if pkt is None and row.get("failures_jsonl_path") and Path(row["failures_jsonl_path"]).is_file():
                for ln in Path(row["failures_jsonl_path"]).read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        cand_p = json.loads(ln)
                        if cand_p.get("tree_id") == row["tree_id"] and int(cand_p.get("node_id", -1)) == int(row["node_id"]):
                            pkt = cand_p
                            break
            pos_m, neg_m, fork_t = _infer_expected_vs_observed_modes(fc, pkt)

            # Find passing sibling in same episode, or same-episode root, or same-mode passing reference in run_id:
            sib = conn.execute(
                """
                SELECT node_id FROM room_runs
                WHERE run_id = ? AND tree_id = ? AND passed = 1 AND node_id != ?
                  AND ((? IS NOT NULL AND parent_node_id = ?) OR depth = 0)
                ORDER BY CASE WHEN (? IS NOT NULL AND parent_node_id = ?) THEN 0 ELSE 1 END, node_id ASC
                LIMIT 1
                """,
                (
                    row["run_id"],
                    row["tree_id"],
                    row["node_id"],
                    row["parent_node_id"],
                    row["parent_node_id"],
                    row["parent_node_id"],
                    row["parent_node_id"],
                ),
            ).fetchone()
            if sib is not None:
                pass_nid = int(sib["node_id"])
            else:
                any_in_ep = conn.execute(
                    "SELECT node_id FROM room_runs WHERE run_id = ? AND tree_id = ? AND passed = 1 AND node_id != ? ORDER BY depth ASC, node_id ASC LIMIT 1",
                    (row["run_id"], row["tree_id"], row["node_id"]),
                ).fetchone()
                pass_nid = int(any_in_ep["node_id"]) if any_in_ep is not None else int(row["node_id"])

            pairs_out.append(
                {
                    "run_id": row["run_id"],
                    "scale_tag": row["scale_tag"],
                    "model_id": row["model_id"],
                    "cartridge_path": row["cartridge_path"],
                    "pair_kind": "sql_where_filtered",
                    "where_predicate": where_sql,
                    "episode": ep,
                    "failure_pkt": pkt,
                    "tree_id": row["tree_id"],
                    "episode_index": int(row["episode_index"]),
                    "parent_node_id": row["parent_node_id"],
                    "pass_node_id": pass_nid,
                    "fail_node_id": int(row["node_id"]),
                    "depth": int(row["depth"]),
                    "lineage": row["lineage"],
                    "pos_mode": pos_m,
                    "neg_mode": neg_m,
                    "fail_fork_turn": fork_t,
                    "fail_verdict": fc.get("verdict"),
                    "roguelite_tags": row["tags_csv"],
                }
            )
        return pairs_out
    finally:
        conn.close()
