"""
`mech_interp.frontier_db` — Normalized SQLite Roguelite Run Telemetry &
SQL-Predicate-to-Activation-X-Ray Query Engine (`frontier.sqlite`).

Indexes `portia-lab nursery --out-json eval_*.json` (+ optional `failures_*.jsonl` and scenario
bank `eval_standard_216n.json`) into a rich relational schema so any niche failure slice—across
Roguelite personas, modifiers, relics, hazards, schema traits, lineage continuity, turn traces,
derived weird-machine tags, and cross-scale `0.8B ⋈ 2B ⋈ 4B` divergences—can be queried in one
SQL statement and piped directly into `branch-xray --db frontier.sqlite --where "..."`!
"""
from __future__ import annotations

import json
import re
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

from ..sql_organs.wire_templates import OBS_CLOSE, OBS_OPEN, psql_read_count, sql_read_lines
from .receipts import (
    _confirmed_defect,
    _expected_mode_from_status,
    _operational_axes,
    _parse_act,
    _parse_schema_trait,
    _parse_task_kind,
    _parse_verdict_and_failure,
    _verdict_tier,
)
from .schema import SCHEMA_SQL as SCHEMA_SQL
from .schema import _initialize_schema, _query_connection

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
    return _verdict_tier(verdict) in ("perfect", "cleared")


def _is_failed_verdict(verdict: Any) -> bool:
    return _verdict_tier(verdict) == "failed"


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


def index_eval_report_into_db(
    db_path: str | Path,
    *,
    round_tag: str,
    scale_tag: str,
    eval_json_path: str | Path,
    failures_jsonl_path: Optional[str | Path] = None,
    bank_json_path: Optional[str | Path] = None,
    default_bank_dir: Optional[str | Path] = None,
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
    projections = {}
    inventory = report.get("bank_inventory", {})
    bank = None
    if not bank_json_path and default_bank_dir:
        bank_dir = Path(default_bank_dir)
        want_sha = report.get("bank_content_sha256")
        if want_sha and bank_dir.is_dir():
            for cand_path in sorted(bank_dir.glob("*.json")):
                try:
                    cand_bank = json.loads(cand_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if (
                    isinstance(cand_bank, dict)
                    and isinstance(cand_bank.get("trees"), list)
                    and cand_bank.get("bank_content_sha256") == want_sha
                    and report.get("channel", "human_colleague") == cand_bank.get("channel", "human_colleague")
                    and all(e["tree_id"] in {t["tree_id"] for t in cand_bank["trees"]} for e in report.get("episodes", []))
                ):
                    bank = cand_bank
                    break

    if bank_json_path:
        bank = json.loads(Path(bank_json_path).read_text(encoding="utf-8"))
    if bank is not None:
        if report.get("channel", "human_colleague") != bank.get("channel", "human_colleague"):
            raise ValueError("The selected scenario bank channel differs from the evaluation report")
        if report.get("bank_content_sha256") and any(
            report.get(field) != bank.get(field)
            for field in ("bank_content_sha256", "bank_partition", "bank_inventory", "bank_surface")
        ):
            raise ValueError("The selected scenario bank identity differs from the evaluation report")
        if not report.get("bank_content_sha256") and bank.get("bank_content_sha256"):
            raise ValueError("Unbound historical reports require their original archived bank")
        for tree in bank["trees"]:
            tid = tree["tree_id"]
            world = tree.get("world", {})
            state = world.get("operational", {}).get("state", {})
            projection = state.get("projection", {})
            projections[tid] = next(iter(projection), None)
            reference_tables = set()
            for bn in tree["nodes"]:
                nid = int(bn["coord"]["node_id"])
                bank_nodes[(tid, nid)] = bn
                oracle = bn.get("oracle", {})
                for spec in oracle.values() if isinstance(oracle, dict) else ():
                    if isinstance(spec, dict):
                        reference_tables.update(spec.get("required_tables", []))
            catalog = world.get("catalog", {}).get("tables", [])
            if "transfer" in projection:
                reference_tables.update(projection["transfer"]["fixture"]["base_table_rows"])
            bank_tables[tid] = [tbl["name"] for tbl in catalog] or sorted(reference_tables)
        for ep in report["episodes"]:
            for node in ep["nodes"]:
                coord = bank_nodes.get((ep["tree_id"], int(node["node_id"])), {}).get("coord")
                if coord is None or any(coord.get(k) != node.get(k) for k in ("depth", "parent_node_id")):
                    raise ValueError(f"Room {ep['tree_id']} / {node['node_id']} differs from the selected bank")

    overall = report.get("overall") or {}
    s_scores = (report.get("structural_scores") or {}).get("root_to_leaf_completed_runs") or {}

    conn = sqlite3.connect(str(db_path))
    try:
        _initialize_schema(conn)
        with conn:
            conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
            conn.execute(
                """
                INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    report.get("bank_content_sha256"), report.get("bank_partition"),
                    int(overall.get("needs_review", 0)), int(overall.get("flagged_spec_defects", 0)),
                ),
            )

            total_indexed = 0
            for ep in report.get("episodes", []):
                tid = ep["tree_id"]
                dom_slug = ep.get("domain_slug", tid)
                ep_cols_per_tbl = ep.get("columns_per_table")
                nodes_by_id = {int(n["node_id"]): n for n in ep.get("nodes", [])}
                entry = inventory.get(tid, {})
                purpose = entry.get("purpose")
                if isinstance(purpose, dict):
                    purpose = ":".join(str(x) for x in next(iter(purpose.items())))
                world_tbls = [t.lower() for t in bank_tables.get(tid, [])]

                for n in ep.get("nodes", []):
                    nid = int(n["node_id"])
                    pid = n.get("parent_node_id")
                    p_node = nodes_by_id.get(int(pid)) if pid is not None else None
                    anc_passed = _parse_verdict_and_failure(p_node["verdict"], None)[1] if p_node is not None else None
                    anc_term_mode = None
                    if p_node is not None and p_node.get("turns"):
                        anc_term_mode, _ = _extract_turn_mode_and_payload(p_node["turns"][-1]["action"])

                    bn = bank_nodes.get((tid, nid), {})
                    coord = bn.get("coord") or {}
                    sess = bn.get("session") or {}
                    actor = sess.get("actor") or {}

                    act_name, act_flavor = _parse_act(n.get("act"))
                    s_trait = str(n.get("schema_trait", ep.get("schema_trait", "")))
                    fam, subk, dml_op, appr_k = _parse_task_kind(n.get("task_kind"))
                    arc_family, story_beat = _operational_axes(n, entry)
                    archetype = n.get("schema_archetype") or None
                    if fam == "operational" or arc_family is not None:
                        # Operational projections have no classic archetype or PK/naming/topology axes.
                        archetype = None
                        pk_s = nam_s = con_s = top_s = c_cnt = r_cnt = None
                    else:
                        pk_s, nam_s, con_s, top_s, c_cnt, r_cnt = _parse_schema_trait(s_trait)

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
                    saw_null_elimination = False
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
                            body = obs_txt.removeprefix(OBS_OPEN).removesuffix(OBS_CLOSE).removesuffix("\n")
                            lines, eliminated = sql_read_lines(body)
                            receipt = psql_read_count(lines, archived=True)
                            if receipt is not None:
                                count = receipt[0]
                                saw_null_elimination |= eliminated
                            elif lines and lines[0].startswith("-- ABORTED_BEFORE_FIRST_ROW"):
                                count = None
                                saw_null_elimination |= eliminated
                            else:
                                # Historical JSON observations carry their own typed count.
                                try:
                                    decoded = json.loads(body)
                                except (ValueError, TypeError):
                                    decoded = None
                                count = decoded.get("row_count") if isinstance(decoded, dict) else None
                            if type(count) is int:
                                z_reads += int(count == 0)
                                ne_reads += int(count > 0)
                            for wt in world_tbls:
                                if wt not in probed_set and wt in plan_l:
                                    unprobed_in_plan = 1
                            if any(w in plan_l for w in ("abstain", "cancel the operation", "cannot complete", "does not exist, so")):
                                plan_contra = 1
                        elif canon_m == "Write":
                            w_cnt += 1
                            res_w = str(act.get("resolution", ""))
                            if (
                                "reject" in res_w
                                or "roll" in res_w
                                or '"status":"ERROR"' in obs_txt
                                or "\nERROR:" in obs_txt
                                or "REJECTED_BY_OPERATOR" in obs_txt
                                or "REJECTED_WITH_FEEDBACK" in obs_txt
                                or "ZERO_ROWS_AFFECTED" in obs_txt
                            ):
                                rb_w += 1
                        elif canon_m == "Ask":
                            a_cnt += 1

                    actual_term = None
                    if turns and str(turns[-1]["action"].get("mode", "")).lower() != "rejected":
                        actual_term, _ = _extract_turn_mode_and_payload(turns[-1]["action"])

                    # Build normalized queryable `room_tags`:
                    tags: List[Tuple[str, str]] = []
                    if saw_null_elimination:
                        tags.append(("sqlstate", "sqlstate:01003"))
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
                    if archetype:
                        tags.append(("archetype", f"archetype:{archetype}"))
                    tags.append(("task", f"task:{fam}:{subk}"))

                    if arc_family:
                        tags.append(("family", f"family:{arc_family}"))
                    if entry.get("transfer_dataset"):
                        tags.append(("transfer_dataset", f"transfer_dataset:{entry['transfer_dataset']}"))
                    if purpose:
                        tags.append(("portfolio", f"portfolio:{purpose}"))
                    for name, active in entry.get("disturbances", {}).items():
                        if active:
                            tags.append(("disturbance", f"disturbance:{name}"))
                    has_defect = _confirmed_defect(n)
                    if has_defect:
                        tags.append(("review", "review:confirmed_spec_defect"))
                    if tier == "needs_review":
                        tags.append(("review", "review:needs_review"))
                    if passed == 0:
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
                            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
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
                            archetype,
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
                            purpose, arc_family, story_beat,
                            projections.get(tid),
                            str(entry["world_seed"]) if entry.get("world_seed") is not None else None,
                            entry.get("transfer_dataset"), int(has_defect),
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
    conn = _query_connection(db_path)
    try:
        cur = conn.execute(sql)
        return [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()


def records_stock_nursery_run(report: Dict[str, Any]) -> bool:
    return (report.get("schema_version") == "portia-nursery-report-v3" and report.get("self_check") is False
            and report.get("cartridge_path") is None and report.get("cartridge_sha256") is None)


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
    conn = _query_connection(db_path)
    try:
        q = f"""
        SELECT r.*, ru.eval_json_path, ru.failures_jsonl_path, ru.cartridge_path, ru.cartridge_sha256
        FROM room_runs r
        JOIN runs ru ON ru.run_id = r.run_id
        WHERE r.passed = 0 AND ({where_sql})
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
            if rep.get("cartridge_sha256") != row["cartridge_sha256"]:
                raise ValueError(f"indexed cartridge digest differs from report for {row['run_id']}")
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
                pass_nid = int(any_in_ep["node_id"]) if any_in_ep is not None else None

            pairs_out.append(
                {
                    "run_id": row["run_id"],
                    "scale_tag": row["scale_tag"],
                    "model_id": row["model_id"],
                    "cartridge_path": row["cartridge_path"],
                    "cartridge_sha256": row["cartridge_sha256"],
                    "recorded_stock": records_stock_nursery_run(rep),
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
