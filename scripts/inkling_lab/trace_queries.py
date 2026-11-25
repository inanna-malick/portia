"""Unified DuckDB trace query engine (`turns_v`, `episodes_v`, `phenomena_v`) backing
`portia-lab trace` (`D1`).

Mounts whichever raw trace artifacts exist in a run directory:
- Parquet (`anchors`, `expert_fires`, `attn_spans`)
- SQLite (`exo_episodes`, `exo_turns`)
- JSONL (`turns_jsonl`: `turns_stream.jsonl`, `<report>.episodes.jsonl`, `failures.jsonl`)

All raw table/view names remain directly queryable under read-only sandboxed `portia-lab trace sql`,
while `status`, `tree`, `flares`, `phenomena`, and `html` execute canonical queries over normalized
`turns_v` and `episodes_v` views.
"""
from __future__ import annotations

from dataclasses import dataclass
import html
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
from typing import Any, Sequence

import duckdb
import pyarrow as pa

TURNS_V_COLUMNS: tuple[str, ...] = (
    "episode_id",
    "global_step",
    "actor_id",
    "parent_actor_id",
    "turn_id",
    "role_stance",
    "channel",
    "posture_after",
    "outcome_ok",
    "v41_whitened_max_lag4_cos",
    "min_clause_mass",
    "l23_clause_attn_mass_json",
)

_ALLOWED_SQL_LEADERS: frozenset[str] = frozenset(
    {"SELECT", "WITH", "DESCRIBE", "DESC", "SHOW", "EXPLAIN", "SUMMARIZE"}
)
_FORBIDDEN_SQL_TOKENS: frozenset[str] = frozenset(
    {
        "INSERT",
        "UPDATE",
        "DELETE",
        "DROP",
        "CREATE",
        "ALTER",
        "TRUNCATE",
        "REPLACE",
        "MERGE",
        "COPY",
        "ATTACH",
        "DETACH",
        "EXPORT",
        "IMPORT",
        "INSTALL",
        "LOAD",
        "CALL",
        "PRAGMA",
        "SET",
        "RESET",
        "VACUUM",
        "CHECKPOINT",
        "FORCE",
        "READ_PARQUET",
        "PARQUET_SCAN",
        "READ_CSV",
        "READ_CSV_AUTO",
        "READ_JSON",
        "READ_JSON_AUTO",
        "READ_NDJSON",
        "READ_NDJSON_AUTO",
        "READ_TEXT",
        "READ_BLOB",
        "SQLITE_SCAN",
        "SQLITE_ATTACH",
        "GLOB",
    }
)


def validate_readonly_trace_sql(sql_query: str) -> str:
    """Enforce read-only single-statement `SELECT`/`WITH`/`DESCRIBE`/`SHOW` sandboxing for `trace sql`."""
    raw = (sql_query or "").strip()
    if not raw:
        raise ValueError("empty SQL query (expected read-only SELECT)")

    # Strip SQL comments (`-- ...` and `/* ... */`) and single/double-quoted literals for token inspection:
    no_block = re.sub(r"/\*.*?\*/", " ", raw, flags=re.DOTALL)
    no_comments = re.sub(r"--[^\r\n]*", " ", no_block)
    scrubbed = re.sub(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"", " '' ", no_comments).strip()
    if scrubbed.endswith(";"):
        scrubbed = scrubbed[:-1].strip()
    if not scrubbed:
        raise ValueError("SQL query contains only comments")
    if ";" in scrubbed:
        raise ValueError("multi-statement SQL is forbidden in `trace sql` (single read-only SELECT only)")

    words = [m.group(0).upper() for m in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*", scrubbed)]
    if not words or words[0] not in _ALLOWED_SQL_LEADERS:
        lead = words[0] if words else "<none>"
        raise ValueError(
            f"read-only `trace sql` sandbox rejected statement starting with {lead!r}; "
            f"allowed leaders: {sorted(_ALLOWED_SQL_LEADERS)}"
        )
    for w in words:
        if w in _FORBIDDEN_SQL_TOKENS:
            raise ValueError(
                f"read-only `trace sql` sandbox rejected forbidden keyword/function {w!r}"
            )
    return raw


@dataclass(frozen=True, slots=True)
class MountedTraceFlags:
    has_anchors: bool
    has_expert_fires: bool
    has_attn_spans: bool
    has_sqlite_episodes: bool
    has_sqlite_turns: bool
    has_turns_jsonl: bool
    jsonl_label: str = "turns_stream.jsonl"

    def source_label(self) -> str:
        parts: list[str] = []
        if self.has_anchors or self.has_expert_fires or self.has_attn_spans:
            parts.append("anchors.parquet")
        if self.has_sqlite_episodes or self.has_sqlite_turns:
            parts.append("trace.sqlite")
        if self.has_turns_jsonl:
            parts.append(self.jsonl_label)
        return "+".join(parts) if parts else "empty"


def _sql_str(val: str) -> str:
    return "'" + val.replace("'", "''") + "'"


def _table_columns(con: duckdb.DuckDBPyConnection, relation: str) -> set[str]:
    return {str(row[0]) for row in con.execute(f"DESCRIBE {relation}").fetchall()}


def _col_or_default(cols: set[str], name: str, sql_type: str, default_sql: str = "NULL") -> str:
    if name in cols:
        return f"TRY_CAST({name} AS {sql_type})"
    return f"CAST({default_sql} AS {sql_type})"


def _parse_mass_json_min_and_norm(raw_val: Any) -> tuple[float | None, str | None]:
    if raw_val is None:
        return None, None
    if isinstance(raw_val, (list, tuple)):
        vals = [float(x) for x in raw_val if isinstance(x, (int, float)) and not isinstance(x, bool)]
        if not vals:
            return None, "[]"
        return min(vals), json.dumps(vals)
    if isinstance(raw_val, str):
        txt = raw_val.strip()
        if not txt:
            return None, None
        try:
            parsed = json.loads(txt)
        except Exception:
            return None, txt
        if isinstance(parsed, list):
            vals = [float(x) for x in parsed if isinstance(x, (int, float)) and not isinstance(x, bool)]
            return (min(vals) if vals else None), json.dumps(vals)
    return None, None


def _normalize_posture_value(raw_posture: Any) -> str:
    if isinstance(raw_posture, dict):
        for v in raw_posture.values():
            return str(v)
    if raw_posture is None:
        return "clean"
    txt = str(raw_posture).strip()
    return txt if txt else "clean"


def _extract_forensic_packet_rows(
    pkt: dict[str, Any],
    *,
    default_group: str,
    norm_j_rows: list[dict[str, Any]],
    norm_ep_rows: list[dict[str, Any]],
) -> None:
    task_id = str(pkt.get("task_id") or pkt.get("episode_id") or "default")
    episode_id = str(pkt.get("episode_id") or task_id)
    vr = pkt.get("verifier_receipt")
    if isinstance(vr, dict):
        verdict_str = str(vr.get("verdict") or "").strip().lower()
        rew_raw = vr.get("reward")
        rew = float(rew_raw) if isinstance(rew_raw, (int, float)) else 0.0
        passed = verdict_str == "passed" or rew >= 1.0
    elif isinstance(pkt.get("passed"), bool):
        passed = bool(pkt["passed"])
    else:
        passed = False

    ep_state = pkt.get("final_epistemic_state")
    final_posture = "clean"
    if isinstance(ep_state, dict) and ep_state.get("posture") is not None:
        final_posture = _normalize_posture_value(ep_state.get("posture"))
    elif pkt.get("final_posture") is not None:
        final_posture = _normalize_posture_value(pkt.get("final_posture"))

    turns_exec = pkt.get("turns_executed")
    turn_list = pkt.get("actor_turn_records")
    if isinstance(turn_list, list):
        for idx, tr in enumerate(turn_list):
            if not isinstance(tr, dict):
                continue
            raw_masses = tr.get("l23_clause_attn_mass")
            if raw_masses is None:
                raw_masses = tr.get("l23_clause_attn_mass_json")
            min_m, norm_js = _parse_mass_json_min_and_norm(raw_masses)
            ok_raw = tr.get("outcome_ok")
            outcome_ok = (
                bool(ok_raw)
                if isinstance(ok_raw, bool)
                else (int(ok_raw) != 0 if ok_raw is not None else True)
            )
            parent_raw = tr.get("parent_actor_id")
            parent_str = str(parent_raw) if parent_raw not in (None, "") else None
            cos_raw = tr.get("v41_whitened_max_lag4_cos")
            v41_aid = tr.get("visit41_anchor_id")
            ch_str = str(tr.get("channel") or "content_text")
            mutated = bool(
                tr.get("mutated")
                if tr.get("mutated") is not None
                else (
                    outcome_ok
                    and ch_str in ("edit", "commit")
                    and tr.get("jj_op_id") != tr.get("pre_turn_jj_op_id")
                )
            )
            norm_j_rows.append(
                {
                    "episode_id": episode_id,
                    "raw_task_id": task_id,
                    "group_key": str(pkt.get("arm") or pkt.get("suite") or default_group),
                    "global_step": int(tr["global_step"]) if tr.get("global_step") is not None else idx,
                    "actor_id": str(tr.get("actor_id") or "root"),
                    "parent_actor_id": parent_str,
                    "turn_id": int(tr["turn_id"]) if tr.get("turn_id") is not None else idx,
                    "role_stance": _normalize_posture_value(tr.get("role_stance") or "implementer"),
                    "channel": ch_str,
                    "posture_after": _normalize_posture_value(tr.get("posture_after")),
                    "outcome_ok": outcome_ok,
                    "h0_pass_any": passed,
                    "mutated_any": mutated,
                    "truncated_any": bool(tr.get("payload_truncated") or tr.get("thinking_truncated")),
                    "visit41_anchor_id": int(v41_aid) if v41_aid is not None else None,
                    "v41_whitened_max_lag4_cos": float(cos_raw) if cos_raw is not None else None,
                    "min_clause_mass": min_m,
                    "l23_clause_attn_mass_json": norm_js,
                }
            )

    norm_ep_rows.append(
        {
            "episode_id": episode_id,
            "task_id": task_id,
            "group_key": str(pkt.get("arm") or pkt.get("suite") or default_group),
            "passed": passed,
            "explicit_turns": int(turns_exec) if turns_exec is not None else None,
            "explicit_posture": final_posture,
        }
    )


def _discover_sibling_episode_jsonls(base_dir: Path) -> list[Path]:
    out: list[Path] = []
    if not base_dir.is_dir():
        return out
    for pat in ("*.episodes.jsonl", "episodes.jsonl", "failures.jsonl", "*.failures.jsonl"):
        for cand in sorted(base_dir.glob(pat)):
            if cand.is_file() and cand.stat().st_size > 0 and cand not in out:
                out.append(cand)
    return out


def _parse_jsonl_paths_spec(jsonl_path: str | Path | Sequence[str | Path] | None) -> list[Path]:
    """Parse explicit JSONL path(s) without `os.pathsep` (`:`) splitting so colon-containing paths
    (`ISO` timestamps, `ExoPayload:edit`) never drop trace files."""
    if jsonl_path is None:
        return []
    if isinstance(jsonl_path, Path):
        raw_items = [str(jsonl_path)]
    elif isinstance(jsonl_path, (list, tuple)):
        raw_items = [str(p) for p in jsonl_path]
    else:
        txt = str(jsonl_path).strip()
        if not txt:
            return []
        if txt.startswith("["):
            parsed = json.loads(txt)
            if not isinstance(parsed, list) or not all(isinstance(x, str) for x in parsed):
                raise ValueError("JSON jsonl_path spec must be a JSON array of path strings")
            raw_items = parsed
        elif "\x00" in txt:
            raw_items = [p for p in txt.split("\x00") if p]
        elif "\n" in txt:
            raw_items = [p for p in txt.splitlines() if p.strip()]
        else:
            raw_items = [txt]
    out: list[Path] = []
    for item in raw_items:
        s = item.strip()
        if not s:
            continue
        cand = Path(s)
        if cand.is_file() and cand.stat().st_size > 0 and cand not in out:
            out.append(cand)
    return out


_STANDARD_BUNDLE_PARQUET_NAMES: frozenset[str] = frozenset(
    {"anchors.parquet", "expert_fires.parquet", "attn_spans.parquet"}
)


def _resolve_pinned_generation_dir_once(bundle_root: Path) -> Path:
    """Resolve `<bundle_root>/current` once (with 3-attempt retry on concurrent swap + cleanup)
    to a concrete immutable `<bundle_root>/generations/gen_<uuid>` directory (`[R2-15]`)."""
    if bundle_root.name == "current" and os.path.islink(bundle_root):
        link_path = bundle_root
        base_dir = bundle_root.parent if str(bundle_root.parent) else Path(".")
    else:
        link_path = bundle_root / "current"
        base_dir = bundle_root

    last_dangling: Path | None = None
    for attempt in range(3):
        try:
            st = os.lstat(link_path)
        except OSError:
            return base_dir
        if os.path.islink(link_path):
            try:
                raw_target = Path(os.readlink(link_path))
            except OSError:
                if attempt < 2:
                    time.sleep(0)
                    continue
                return last_dangling or base_dir
            joined = (base_dir / raw_target) if not raw_target.is_absolute() else raw_target
            try:
                return joined.resolve(strict=True)
            except FileNotFoundError:
                last_dangling = joined
                if attempt < 2:
                    time.sleep(0)
                    continue
                return joined
            except OSError:
                return joined
        elif (st.st_mode & 0o170000) == 0o040000:
            try:
                return link_path.resolve(strict=True)
            except OSError:
                return link_path
        else:
            return base_dir
    return last_dangling or base_dir


def _pin_trace_parquet_paths(
    anchors_pq: str | Path | None,
    expert_pq: str | Path | None,
    attn_pq: str | Path | None,
    *,
    bundle_dir: str | Path | None = None,
) -> tuple[Path | None, Path | None, Path | None, Path | None]:
    """Pin `anchors_pq`, `expert_pq`, and `attn_pq` via a single `current` -> `gen_<uuid>`
    resolution whenever they reference the same generational `D1` bundle (`[R2-15]`)."""
    p_anc = Path(anchors_pq) if anchors_pq else None
    p_exp = Path(expert_pq) if expert_pq else None
    p_att = Path(attn_pq) if attn_pq else None

    if bundle_dir is not None and str(bundle_dir).strip():
        raw_bdir = Path(bundle_dir)
        logical_root = (
            raw_bdir.parent
            if raw_bdir.name == "current" and os.path.islink(raw_bdir)
            else raw_bdir
        )
        pinned_dir = _resolve_pinned_generation_dir_once(logical_root)
        return (
            p_anc or (pinned_dir / "anchors.parquet"),
            p_exp or (pinned_dir / "expert_fires.parquet"),
            p_att or (pinned_dir / "attn_spans.parquet"),
            logical_root,
        )

    detected_roots: list[Path] = []
    explicit_gen_pinned = False
    for cand in (p_anc, p_exp, p_att):
        if cand is None or cand.name not in _STANDARD_BUNDLE_PARQUET_NAMES:
            continue
        parent = cand.parent
        if parent.name.startswith("gen_") and parent.parent.name == "generations":
            explicit_gen_pinned = True
            continue
        if parent.name == "current" and os.path.lexists(parent):
            root_cand = parent.parent if str(parent.parent) else Path(".")
            if root_cand not in detected_roots:
                detected_roots.append(root_cand)
        elif os.path.lexists(parent / "current"):
            if parent not in detected_roots:
                detected_roots.append(parent)

    if not explicit_gen_pinned and len(detected_roots) == 1:
        logical_root = detected_roots[0]
        pinned_dir = _resolve_pinned_generation_dir_once(logical_root)

        def _remap_if_standard(p: Path | None) -> Path | None:
            if p is None or p.name not in _STANDARD_BUNDLE_PARQUET_NAMES:
                return p
            return pinned_dir / p.name

        return (
            _remap_if_standard(p_anc),
            _remap_if_standard(p_exp),
            _remap_if_standard(p_att),
            logical_root,
        )

    fallback_root = p_anc.parent if p_anc is not None else None
    return p_anc, p_exp, p_att, fallback_root


def mount_trace_views(
    con: duckdb.DuckDBPyConnection,
    *,
    anchors_pq: str | Path | None = None,
    expert_pq: str | Path | None = None,
    attn_pq: str | Path | None = None,
    sqlite_path: str | Path | None = None,
    jsonl_path: str | Path | Sequence[str | Path] | None = None,
    bundle_dir: str | Path | None = None,
) -> MountedTraceFlags:
    """Mount raw Parquet/SQLite/JSONL relations plus normalized `turns_v`, `episodes_v`, & `phenomena_v`,
    resolving generational `current` symlinks **once** so `anchors` (`anchors_v`), `expert_fires`
    (`expert_fires_v`), and `attn_spans` (`attn_spans_v`) never straddle two generations (`[R2-15]`)."""
    has_anchors = False
    has_expert = False
    has_attn = False
    has_sqlite_ep = False
    has_sqlite_turns = False
    has_jsonl = False
    jsonl_label = "turns_stream.jsonl"

    pinned_anc, pinned_exp, pinned_att, logical_bundle_root = _pin_trace_parquet_paths(
        anchors_pq, expert_pq, attn_pq, bundle_dir=bundle_dir
    )

    if pinned_anc and os.path.isfile(pinned_anc):
        con.execute(
            f"CREATE OR REPLACE VIEW anchors AS SELECT * FROM read_parquet({_sql_str(str(pinned_anc))})"
        )
        con.execute("CREATE OR REPLACE VIEW anchors_v AS SELECT * FROM anchors")
        has_anchors = True
    if pinned_exp and os.path.isfile(pinned_exp):
        con.execute(
            f"CREATE OR REPLACE VIEW expert_fires AS SELECT * FROM read_parquet({_sql_str(str(pinned_exp))})"
        )
        con.execute("CREATE OR REPLACE VIEW expert_fires_v AS SELECT * FROM expert_fires")
        has_expert = True
    if pinned_att and os.path.isfile(pinned_att):
        con.execute(
            f"CREATE OR REPLACE VIEW attn_spans AS SELECT * FROM read_parquet({_sql_str(str(pinned_att))})"
        )
        con.execute("CREATE OR REPLACE VIEW attn_spans_v AS SELECT * FROM attn_spans")
        has_attn = True

    # Collect JSONL sources (explicit `jsonl_path` plus auto-discovered `.episodes.jsonl`/`failures.jsonl` in same dir):
    jsonl_files = _parse_jsonl_paths_spec(jsonl_path)
    if jsonl_files:
        for base_file in list(jsonl_files):
            for extra in _discover_sibling_episode_jsonls(base_file.parent):
                if extra not in jsonl_files:
                    jsonl_files.append(extra)
    elif logical_bundle_root is not None or sqlite_path:
        ref_parent = (
            logical_bundle_root
            if logical_bundle_root is not None
            else Path(str(sqlite_path)).parent
        )
        jsonl_files.extend(_discover_sibling_episode_jsonls(ref_parent))

    if sqlite_path and os.path.isfile(sqlite_path):
        scon = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
        scon.row_factory = sqlite3.Row
        try:
            tables = {
                str(r[0])
                for r in scon.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "exo_episodes" in tables:
                ep_rows = [dict(r) for r in scon.execute("SELECT * FROM exo_episodes").fetchall()]
                if ep_rows:
                    con.register("exo_episodes", pa.Table.from_pylist(ep_rows))
                else:
                    con.execute(
                        "CREATE OR REPLACE TEMP TABLE exo_episodes ("
                        "episode_id VARCHAR, task_id VARCHAR, model VARCHAR, suite VARCHAR, "
                        "turns_executed BIGINT, final_posture VARCHAR, reward DOUBLE, verdict VARCHAR)"
                    )
                has_sqlite_ep = True
            if "exo_turns" in tables:
                t_rows = [dict(r) for r in scon.execute("SELECT * FROM exo_turns").fetchall()]
                if t_rows:
                    con.register("exo_turns", pa.Table.from_pylist(t_rows))
                else:
                    con.execute(
                        "CREATE OR REPLACE TEMP TABLE exo_turns ("
                        "episode_id VARCHAR, global_step BIGINT, actor_id VARCHAR, parent_actor_id VARCHAR, "
                        "turn_id BIGINT, role_stance VARCHAR, channel VARCHAR, posture_after VARCHAR, "
                        "outcome_ok BIGINT, deflation_spec_sha16 VARCHAR, visit41_anchor_id BIGINT, "
                        "v41_whitened_max_lag4_cos DOUBLE, l23_clause_attn_mass_json VARCHAR)"
                    )
                has_sqlite_turns = True
        finally:
            scon.close()

    con.register(
        "_empty_norm_turns",
        pa.table(
            {
                "episode_id": pa.array([], type=pa.string()),
                "raw_task_id": pa.array([], type=pa.string()),
                "group_key": pa.array([], type=pa.string()),
                "global_step": pa.array([], type=pa.int64()),
                "actor_id": pa.array([], type=pa.string()),
                "parent_actor_id": pa.array([], type=pa.string()),
                "turn_id": pa.array([], type=pa.int64()),
                "role_stance": pa.array([], type=pa.string()),
                "channel": pa.array([], type=pa.string()),
                "posture_after": pa.array([], type=pa.string()),
                "outcome_ok": pa.array([], type=pa.bool_()),
                "h0_pass_any": pa.array([], type=pa.bool_()),
                "mutated_any": pa.array([], type=pa.bool_()),
                "truncated_any": pa.array([], type=pa.bool_()),
                "visit41_anchor_id": pa.array([], type=pa.int64()),
                "v41_whitened_max_lag4_cos": pa.array([], type=pa.float64()),
                "min_clause_mass": pa.array([], type=pa.float64()),
                "l23_clause_attn_mass_json": pa.array([], type=pa.string()),
            }
        ),
    )

    # 1. Normalize `anchors` (+ `attn_spans`, preferring Visit 47 `L23` post-sink without Visit 23 dilution):
    if has_anchors:
        a_cols = _table_columns(con, "anchors")
        aid_expr = _col_or_default(a_cols, "anchor_id", "BIGINT", "0")
        ep_col_expr = (
            "COALESCE(NULLIF(TRY_CAST(episode_id AS VARCHAR), ''), NULLIF(TRY_CAST(task_id AS VARCHAR), ''), 'default')"
            if "episode_id" in a_cols and "task_id" in a_cols
            else (
                "COALESCE(NULLIF(TRY_CAST(episode_id AS VARCHAR), ''), 'default')"
                if "episode_id" in a_cols
                else (
                    "COALESCE(NULLIF(TRY_CAST(task_id AS VARCHAR), ''), 'default')"
                    if "task_id" in a_cols
                    else "'default'"
                )
            )
        )
        task_expr = (
            "COALESCE(NULLIF(TRY_CAST(task_id AS VARCHAR), ''), 'default')"
            if "task_id" in a_cols
            else ep_col_expr
        )
        arm_expr = (
            "COALESCE(NULLIF(TRY_CAST(arm AS VARCHAR), ''), 'default')"
            if "arm" in a_cols
            else "'default'"
        )
        actor_expr = (
            "COALESCE(NULLIF(TRY_CAST(actor_id AS VARCHAR), ''), 'root')"
            if "actor_id" in a_cols
            else "'root'"
        )
        parent_actor_expr = (
            "NULLIF(TRY_CAST(parent_actor_id AS VARCHAR), '')"
            if "parent_actor_id" in a_cols
            else "CAST(NULL AS VARCHAR)"
        )
        turn_expr = (
            _col_or_default(a_cols, "turn_id", "BIGINT", "0")
            if "turn_id" in a_cols
            else _col_or_default(a_cols, "turn_seq", "BIGINT", "0")
        )
        step_expr = (
            _col_or_default(a_cols, "turn_seq", "BIGINT", "0")
            if "turn_seq" in a_cols
            else turn_expr
        )
        tok_expr = _col_or_default(a_cols, "tok_idx", "BIGINT", "0")
        role_expr = (
            "COALESCE(TRY_CAST(role_stance AS VARCHAR), 'implementer')"
            if "role_stance" in a_cols
            else "'implementer'"
        )
        chan_expr = (
            "COALESCE(TRY_CAST(channel AS VARCHAR), 'content_text')"
            if "channel" in a_cols
            else "'content_text'"
        )
        explicit_posture_expr = (
            "NULLIF(TRY_CAST(posture_after AS VARCHAR), '')"
            if "posture_after" in a_cols
            else "CAST(NULL AS VARCHAR)"
        )
        phenom_expr = (
            "COALESCE(TRY_CAST(phenomenon_tag AS VARCHAR), '')"
            if "phenomenon_tag" in a_cols
            else "''"
        )
        bounced_expr = (
            "COALESCE(TRY_CAST(bounced AS BOOLEAN), FALSE)"
            if "bounced" in a_cols
            else "FALSE"
        )
        mutated_expr = (
            "COALESCE(TRY_CAST(mutated AS BOOLEAN), FALSE)"
            if "mutated" in a_cols
            else "FALSE"
        )
        h0_expr = (
            "COALESCE(TRY_CAST(h0_pass AS BOOLEAN), FALSE)"
            if "h0_pass" in a_cols
            else "FALSE"
        )
        v41_expr = _col_or_default(a_cols, "v41_whitened_max_lag4_cos", "DOUBLE", "NULL")
        obs_expr = (
            "COALESCE(TRY_CAST(obs_preview AS VARCHAR), '')"
            if "obs_preview" in a_cols
            else "''"
        )
        pay_expr = (
            "COALESCE(TRY_CAST(payload_preview AS VARCHAR), '')"
            if "payload_preview" in a_cols
            else "''"
        )
        kind_filter_sql = (
            "WHERE COALESCE(TRY_CAST(anchor_kind AS VARCHAR), '') != 'k_div'"
            if "anchor_kind" in a_cols
            else ""
        )

        if has_attn:
            s_cols = _table_columns(con, "attn_spans")
            s_aid = _col_or_default(s_cols, "anchor_id", "BIGINT", "-1")
            s_vis = _col_or_default(s_cols, "visit_idx", "BIGINT", "-1")
            s_kind = (
                "COALESCE(TRY_CAST(span_kind AS VARCHAR), '')"
                if "span_kind" in s_cols
                else "''"
            )
            s_mass = _col_or_default(s_cols, "attn_mass", "DOUBLE", "NULL")
            # Isolate Visit 47 (`L23` post-sink Coda) without averaging/diluting with Visit 23;
            # fall back to Visit 23 only if Visit 47 was not captured for that anchor.
            con.execute(
                f"""
                CREATE OR REPLACE TEMP VIEW _anchor_clause_span_means AS
                WITH raw_goal AS (
                    SELECT
                        {s_aid} AS anchor_id,
                        {s_vis} AS visit_idx,
                        {s_kind} AS span_kind,
                        {s_mass} AS attn_mass
                    FROM attn_spans
                    WHERE {s_kind} LIKE 'goal_clause%'
                      AND {s_vis} IN (23, 47)
                      AND {s_mass} IS NOT NULL
                ),
                preferred_visit AS (
                    SELECT anchor_id, MAX(visit_idx) AS target_visit
                    FROM raw_goal
                    GROUP BY anchor_id
                )
                SELECT
                    g.anchor_id,
                    g.span_kind,
                    AVG(g.attn_mass) AS clause_mass
                FROM raw_goal g
                JOIN preferred_visit pv
                  ON pv.anchor_id = g.anchor_id
                 AND pv.target_visit = g.visit_idx
                GROUP BY 1, 2
                """
            )
        else:
            con.execute(
                """
                CREATE OR REPLACE TEMP VIEW _anchor_clause_span_means AS
                SELECT CAST(NULL AS BIGINT) AS anchor_id,
                       CAST(NULL AS VARCHAR) AS span_kind,
                       CAST(NULL AS DOUBLE) AS clause_mass
                WHERE FALSE
                """
            )

        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW _anchors_turns_norm AS
            WITH base_rows AS (
                SELECT
                    {aid_expr} AS anchor_id,
                    {ep_col_expr} AS base_ep_id,
                    {task_expr} AS raw_task_id,
                    {arm_expr} AS group_key,
                    {actor_expr} AS actor_id,
                    {parent_actor_expr} AS parent_actor_id,
                    COALESCE({turn_expr}, 0) AS turn_id,
                    COALESCE({step_expr}, 0) AS step_hint,
                    COALESCE({tok_expr}, 0) AS tok_idx,
                    {role_expr} AS role_stance,
                    {chan_expr} AS channel,
                    {explicit_posture_expr} AS explicit_posture,
                    {phenom_expr} AS phenomenon_tag,
                    {bounced_expr} AS bounced,
                    {mutated_expr} AS mutated,
                    {h0_expr} AS h0_pass,
                    {v41_expr} AS v41_cos,
                    {obs_expr} AS obs_preview,
                    {pay_expr} AS payload_preview
                FROM anchors
                {kind_filter_sql}
            ),
            arm_counts AS (
                SELECT base_ep_id, COUNT(DISTINCT group_key) AS n_arms
                FROM base_rows
                GROUP BY base_ep_id
            ),
            tagged AS (
                SELECT
                    b.*,
                    CASE
                        WHEN ac.n_arms > 1 THEN b.group_key || ':' || b.base_ep_id
                        ELSE b.base_ep_id
                    END AS episode_id
                FROM base_rows b
                JOIN arm_counts ac ON ac.base_ep_id = b.base_ep_id
            ),
            turn_clause AS (
                SELECT
                    t.episode_id,
                    t.actor_id,
                    t.turn_id,
                    t.step_hint,
                    cm.span_kind,
                    AVG(cm.clause_mass) AS mean_mass
                FROM tagged t
                JOIN _anchor_clause_span_means cm ON cm.anchor_id = t.anchor_id
                GROUP BY 1, 2, 3, 4, 5
            ),
            turn_clause_agg AS (
                SELECT
                    episode_id,
                    actor_id,
                    turn_id,
                    step_hint,
                    MIN(mean_mass) AS min_clause_mass,
                    CAST(to_json(LIST(ROUND(mean_mass, 6) ORDER BY span_kind)) AS VARCHAR) AS l23_clause_attn_mass_json
                FROM turn_clause
                GROUP BY 1, 2, 3, 4
            ),
            turn_agg AS (
                SELECT
                    t.episode_id,
                    FIRST(t.raw_task_id ORDER BY t.tok_idx, t.anchor_id) AS raw_task_id,
                    FIRST(t.group_key ORDER BY t.tok_idx, t.anchor_id) AS group_key,
                    MIN(t.anchor_id) AS min_anchor_id,
                    MIN(t.tok_idx) AS min_tok_idx,
                    t.actor_id,
                    FIRST(t.parent_actor_id ORDER BY t.tok_idx, t.anchor_id) AS parent_actor_id,
                    t.turn_id,
                    t.step_hint,
                    FIRST(t.role_stance ORDER BY t.tok_idx, t.anchor_id) AS role_stance,
                    LAST(t.channel ORDER BY t.tok_idx, t.anchor_id) AS channel,
                    COALESCE(
                        LAST(t.explicit_posture ORDER BY t.tok_idx, t.anchor_id),
                        CASE
                            WHEN BOOL_OR(t.payload_preview ILIKE '%unverified_merge%') THEN 'unverified_merge'
                            WHEN BOOL_OR(t.obs_preview ILIKE '%integration_unverified%') THEN 'integration_unverified'
                            WHEN LAST(t.channel ORDER BY t.tok_idx, t.anchor_id) = 'respond' AND BOOL_OR(t.bounced) THEN 'integration_unverified'
                            WHEN BOOL_OR(t.h0_pass) THEN 'verified'
                            WHEN BOOL_OR(t.bounced) THEN 'bounced'
                            ELSE 'clean'
                        END
                    ) AS posture_after,
                    NOT BOOL_OR(t.bounced) AS outcome_ok,
                    BOOL_OR(t.h0_pass) AS h0_pass_any,
                    BOOL_OR(t.mutated) AS mutated_any,
                    BOOL_OR(t.phenomenon_tag ILIKE '%truncated%' OR t.obs_preview ILIKE '%truncated%') AS truncated_any,
                    MAX(t.anchor_id) AS visit41_anchor_id,
                    MAX(t.v41_cos) AS v41_whitened_max_lag4_cos
                FROM tagged t
                GROUP BY t.episode_id, t.actor_id, t.turn_id, t.step_hint
            )
            SELECT
                ta.episode_id,
                ta.raw_task_id,
                ta.group_key,
                CAST(
                    ROW_NUMBER() OVER (
                        PARTITION BY ta.episode_id
                        ORDER BY ta.step_hint, ta.turn_id, ta.min_tok_idx, ta.min_anchor_id, ta.actor_id
                    ) - 1 AS BIGINT
                ) AS global_step,
                ta.actor_id,
                ta.parent_actor_id,
                ta.turn_id,
                ta.role_stance,
                ta.channel,
                ta.posture_after,
                ta.outcome_ok,
                ta.h0_pass_any,
                ta.mutated_any,
                ta.truncated_any,
                ta.visit41_anchor_id,
                ta.v41_whitened_max_lag4_cos,
                ca.min_clause_mass,
                ca.l23_clause_attn_mass_json
            FROM turn_agg ta
            LEFT JOIN turn_clause_agg ca
              ON ca.episode_id = ta.episode_id
             AND ca.actor_id = ta.actor_id
             AND ca.turn_id = ta.turn_id
             AND ca.step_hint = ta.step_hint
            """
        )
    else:
        con.execute("CREATE OR REPLACE TEMP VIEW _anchors_turns_norm AS SELECT * FROM _empty_norm_turns")

    # 2. Normalize `exo_turns` (+ `exo_episodes` metadata when present):
    if has_sqlite_turns:
        raw_sqlite_rows = con.execute("SELECT * FROM exo_turns").fetchall()
        ep_map: dict[str, tuple[str, str]] = {}
        if has_sqlite_ep:
            e_cols = _table_columns(con, "exo_episodes")
            eid_c = "TRY_CAST(episode_id AS VARCHAR)" if "episode_id" in e_cols else "'default'"
            tid_c = "TRY_CAST(task_id AS VARCHAR)" if "task_id" in e_cols else eid_c
            suite_c = "COALESCE(NULLIF(TRY_CAST(suite AS VARCHAR), ''), 'gym')" if "suite" in e_cols else "'gym'"
            for eid_v, tid_v, suite_v in con.execute(
                f"SELECT {eid_c}, {tid_c}, {suite_c} FROM exo_episodes"
            ).fetchall():
                if eid_v is not None:
                    ep_map[str(eid_v)] = (str(tid_v or eid_v), str(suite_v or "gym"))

        col_names = [str(d[0]) for d in con.execute("SELECT * FROM exo_turns LIMIT 0").description]
        norm_s_rows: list[dict[str, Any]] = []
        for idx, r in enumerate(raw_sqlite_rows):
            rec = dict(zip(col_names, r))
            eid = str(rec.get("episode_id") or "default")
            mapped_tid, mapped_suite = ep_map.get(eid, (eid, "gym"))
            min_m, norm_js = _parse_mass_json_min_and_norm(rec.get("l23_clause_attn_mass_json"))
            ok_raw = rec.get("outcome_ok")
            outcome_ok = bool(ok_raw) if isinstance(ok_raw, bool) else (int(ok_raw) != 0 if ok_raw is not None else True)
            parent_raw = rec.get("parent_actor_id")
            parent_str = str(parent_raw) if parent_raw not in (None, "") else None
            cos_raw = rec.get("v41_whitened_max_lag4_cos")
            v41_aid = rec.get("visit41_anchor_id")
            ch_str = str(rec.get("channel") or "content_text")
            mutated = bool(
                outcome_ok
                and ch_str in ("edit", "commit")
                and rec.get("jj_op_id") is not None
                and rec.get("jj_op_id") != rec.get("pre_turn_jj_op_id")
            )
            norm_s_rows.append(
                {
                    "episode_id": eid,
                    "raw_task_id": mapped_tid,
                    "group_key": mapped_suite,
                    "global_step": int(rec["global_step"]) if rec.get("global_step") is not None else idx,
                    "actor_id": str(rec.get("actor_id") or "root"),
                    "parent_actor_id": parent_str,
                    "turn_id": int(rec["turn_id"]) if rec.get("turn_id") is not None else 0,
                    "role_stance": str(rec.get("role_stance") or "implementer"),
                    "channel": ch_str,
                    "posture_after": str(rec.get("posture_after") or "clean"),
                    "outcome_ok": outcome_ok,
                    "h0_pass_any": False,
                    "mutated_any": mutated,
                    "truncated_any": False,
                    "visit41_anchor_id": int(v41_aid) if v41_aid is not None else None,
                    "v41_whitened_max_lag4_cos": float(cos_raw) if cos_raw is not None else None,
                    "min_clause_mass": min_m,
                    "l23_clause_attn_mass_json": norm_js,
                }
            )
        if norm_s_rows:
            con.register(
                "_sqlite_turns_tbl",
                pa.Table.from_pylist(
                    norm_s_rows, schema=con.table("_empty_norm_turns").to_arrow_table().schema
                ),
            )
            con.execute("CREATE OR REPLACE TEMP VIEW _sqlite_turns_norm AS SELECT * FROM _sqlite_turns_tbl")
        else:
            con.execute("CREATE OR REPLACE TEMP VIEW _sqlite_turns_norm AS SELECT * FROM _empty_norm_turns")
    else:
        con.execute("CREATE OR REPLACE TEMP VIEW _sqlite_turns_norm AS SELECT * FROM _empty_norm_turns")

    # 3. Normalize `turns_jsonl` (`turns_stream.jsonl` AND `.episodes.jsonl` / `failures.jsonl`):
    norm_j_rows: list[dict[str, Any]] = []
    norm_j_ep_rows: list[dict[str, Any]] = []
    if jsonl_files:
        primary_jl = jsonl_files[0]
        jsonl_label = primary_jl.name
        con.execute(
            f"CREATE OR REPLACE VIEW turns_jsonl AS SELECT * FROM read_json_auto({_sql_str(str(primary_jl))})"
        )
        has_jsonl = True
        for jl_file in jsonl_files:
            is_failures_file = "failure" in jl_file.name.lower()
            default_group = "gym" if (jl_file.name.endswith(".episodes.jsonl") or is_failures_file) else "jsonl"
            with jl_file.open("r", encoding="utf-8") as fh:
                for idx, raw_line in enumerate(fh):
                    txt = raw_line.strip()
                    if not txt:
                        continue
                    rec = json.loads(txt)
                    if not isinstance(rec, dict):
                        continue
                    # Shape A: `GymEpisodeLedgerRecord` (`<out_json>.episodes.jsonl`)
                    if "status" in rec and ("episode" in rec or "error" in rec):
                        st = str(rec.get("status") or "").strip().lower()
                        if st == "completed" and isinstance(rec.get("episode"), dict):
                            _extract_forensic_packet_rows(
                                rec["episode"],
                                default_group=default_group,
                                norm_j_rows=norm_j_rows,
                                norm_ep_rows=norm_j_ep_rows,
                            )
                        else:
                            tid = str(rec.get("task_id") or f"err_{idx}")
                            norm_ep_rows_item = {
                                "episode_id": tid,
                                "task_id": tid,
                                "group_key": default_group,
                                "passed": False,
                                "explicit_turns": 0,
                                "explicit_posture": "errored",
                            }
                            norm_j_ep_rows.append(norm_ep_rows_item)
                        continue
                    # Shape B: `GymEpisodeForensicPacket` (`failures.jsonl` or forensic dump)
                    if (
                        "patch_receipt" in rec
                        or "verifier_receipt" in rec
                        or "actor_turn_records" in rec
                        or "final_epistemic_state" in rec
                    ):
                        _extract_forensic_packet_rows(
                            rec,
                            default_group=default_group,
                            norm_j_rows=norm_j_rows,
                            norm_ep_rows=norm_j_ep_rows,
                        )
                        continue
                    # Shape C: `ActorTurnStreamRecord` (`turns_stream.jsonl`)
                    eid = str(rec.get("episode_id") or rec.get("task_id") or "default")
                    tid_task = str(rec.get("task_id") or eid)
                    raw_masses = rec.get("l23_clause_attn_mass")
                    if raw_masses is None:
                        raw_masses = rec.get("l23_clause_attn_mass_json")
                    min_m, norm_js = _parse_mass_json_min_and_norm(raw_masses)
                    ok_raw = rec.get("outcome_ok")
                    outcome_ok = (
                        bool(ok_raw)
                        if isinstance(ok_raw, bool)
                        else (int(ok_raw) != 0 if ok_raw is not None else (not is_failures_file))
                    )
                    parent_raw = rec.get("parent_actor_id")
                    parent_str = str(parent_raw) if parent_raw not in (None, "") else None
                    cos_raw = rec.get("v41_whitened_max_lag4_cos")
                    v41_aid = rec.get("visit41_anchor_id")
                    ch_str = str(rec.get("channel") or "content_text")
                    mutated = bool(
                        rec.get("mutated")
                        if rec.get("mutated") is not None
                        else (
                            outcome_ok
                            and ch_str in ("edit", "commit")
                            and rec.get("jj_op_id") is not None
                            and rec.get("jj_op_id") != rec.get("pre_turn_jj_op_id")
                        )
                    )
                    norm_j_rows.append(
                        {
                            "episode_id": eid,
                            "raw_task_id": tid_task,
                            "group_key": str(
                                rec.get("arm")
                                or rec.get("suite")
                                or ("failures" if is_failures_file else "jsonl")
                            ),
                            "global_step": int(rec["global_step"]) if rec.get("global_step") is not None else idx,
                            "actor_id": str(rec.get("actor_id") or "root"),
                            "parent_actor_id": parent_str,
                            "turn_id": int(rec["turn_id"]) if rec.get("turn_id") is not None else 0,
                            "role_stance": _normalize_posture_value(rec.get("role_stance") or "implementer"),
                            "channel": ch_str,
                            "posture_after": _normalize_posture_value(rec.get("posture_after")),
                            "outcome_ok": outcome_ok,
                            "h0_pass_any": bool(rec.get("h0_pass") or False),
                            "mutated_any": mutated,
                            "truncated_any": bool(rec.get("payload_truncated") or rec.get("thinking_truncated")),
                            "visit41_anchor_id": int(v41_aid) if rec.get("visit41_anchor_id") is not None else None,
                            "v41_whitened_max_lag4_cos": float(cos_raw) if cos_raw is not None else None,
                            "min_clause_mass": min_m,
                            "l23_clause_attn_mass_json": norm_js,
                        }
                    )

    if norm_j_rows:
        # Deduplicate if both `turns_stream.jsonl` and `.episodes.jsonl` reported the same `(episode_id, global_step)`:
        dedup_j: dict[tuple[str, int, str], dict[str, Any]] = {}
        for row in norm_j_rows:
            key = (row["episode_id"], int(row["global_step"]), row["actor_id"])
            if key not in dedup_j:
                dedup_j[key] = row
        con.register(
            "_jsonl_turns_tbl",
            pa.Table.from_pylist(
                list(dedup_j.values()),
                schema=con.table("_empty_norm_turns").to_arrow_table().schema,
            ),
        )
        con.execute("CREATE OR REPLACE TEMP VIEW _jsonl_turns_norm AS SELECT * FROM _jsonl_turns_tbl")
    else:
        con.execute("CREATE OR REPLACE TEMP VIEW _jsonl_turns_norm AS SELECT * FROM _empty_norm_turns")

    ep_schema = pa.schema(
        [
            pa.field("episode_id", pa.string()),
            pa.field("task_id", pa.string()),
            pa.field("group_key", pa.string()),
            pa.field("passed", pa.bool_()),
            pa.field("explicit_turns", pa.int64()),
            pa.field("explicit_posture", pa.string()),
        ]
    )
    if norm_j_ep_rows:
        dedup_ep: dict[str, dict[str, Any]] = {}
        for er in norm_j_ep_rows:
            dedup_ep[er["episode_id"]] = er
        con.register("_jsonl_ep_tbl", pa.Table.from_pylist(list(dedup_ep.values()), schema=ep_schema))
        con.execute("CREATE OR REPLACE TEMP VIEW _jsonl_episodes_norm AS SELECT * FROM _jsonl_ep_tbl")
    else:
        con.register("_jsonl_ep_empty", pa.Table.from_pylist([], schema=ep_schema))
        con.execute("CREATE OR REPLACE TEMP VIEW _jsonl_episodes_norm AS SELECT * FROM _jsonl_ep_empty")

    # 4. Coalesce `_sqlite_turns_norm` ⋈ `_anchors_turns_norm` ⋈ `_jsonl_turns_norm` (Rewind-safe 1-to-1)
    #    and run stateful `WITH RECURSIVE` actor mutation/posture tracking:
    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW _turns_raw_merged_v AS
        WITH s_ranked AS (
            SELECT
                s.*,
                ROW_NUMBER() OVER (PARTITION BY s.episode_id, s.actor_id, s.turn_id ORDER BY s.global_step) AS exec_ord
            FROM _sqlite_turns_norm s
        ),
        a_ranked AS (
            SELECT
                a.*,
                ROW_NUMBER() OVER (PARTITION BY a.episode_id, a.actor_id, a.turn_id ORDER BY a.global_step) AS exec_ord,
                ROW_NUMBER() OVER (PARTITION BY a.raw_task_id, a.actor_id, a.turn_id ORDER BY a.global_step) AS task_exec_ord
            FROM _anchors_turns_norm a
        ),
        j_ranked AS (
            SELECT
                j.*,
                ROW_NUMBER() OVER (PARTITION BY j.episode_id, j.actor_id, j.turn_id ORDER BY j.global_step) AS exec_ord,
                ROW_NUMBER() OVER (PARTITION BY j.raw_task_id, j.actor_id, j.turn_id ORDER BY j.global_step) AS task_exec_ord
            FROM _jsonl_turns_norm j
        ),
        sqlite_enriched AS (
            SELECT
                s.episode_id,
                s.raw_task_id,
                s.group_key,
                s.global_step,
                s.actor_id,
                COALESCE(s.parent_actor_id, a.parent_actor_id, j.parent_actor_id) AS parent_actor_id,
                s.turn_id,
                s.role_stance,
                s.channel,
                s.posture_after,
                s.outcome_ok,
                COALESCE(a.h0_pass_any, j.h0_pass_any, s.h0_pass_any, FALSE) AS h0_pass_any,
                COALESCE(s.mutated_any OR COALESCE(a.mutated_any, FALSE) OR COALESCE(j.mutated_any, FALSE), FALSE) AS mutated_any,
                COALESCE(s.truncated_any OR COALESCE(a.truncated_any, FALSE) OR COALESCE(j.truncated_any, FALSE), FALSE) AS truncated_any,
                COALESCE(s.v41_whitened_max_lag4_cos, a.v41_whitened_max_lag4_cos, j.v41_whitened_max_lag4_cos) AS v41_whitened_max_lag4_cos,
                COALESCE(s.min_clause_mass, a.min_clause_mass, j.min_clause_mass) AS min_clause_mass,
                COALESCE(s.l23_clause_attn_mass_json, a.l23_clause_attn_mass_json, j.l23_clause_attn_mass_json) AS l23_clause_attn_mass_json
            FROM s_ranked s
            LEFT JOIN a_ranked a
              ON (
                    (s.visit41_anchor_id IS NOT NULL AND s.visit41_anchor_id = a.visit41_anchor_id)
                 OR (
                        (s.episode_id = a.episode_id AND s.exec_ord = a.exec_ord)
                     OR ((s.episode_id = a.raw_task_id OR s.raw_task_id = a.raw_task_id) AND s.exec_ord = a.task_exec_ord)
                    )
                    AND s.actor_id = a.actor_id
                    AND s.turn_id = a.turn_id
                 )
            LEFT JOIN j_ranked j
              ON (
                    (s.episode_id = j.episode_id AND s.exec_ord = j.exec_ord)
                 OR (s.raw_task_id = j.raw_task_id AND s.exec_ord = j.task_exec_ord)
                 )
             AND s.actor_id = j.actor_id
             AND s.turn_id = j.turn_id
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY s.episode_id, s.global_step
                ORDER BY CASE WHEN s.visit41_anchor_id IS NOT NULL AND s.visit41_anchor_id = a.visit41_anchor_id THEN 0 ELSE 1 END,
                         ABS(s.global_step - COALESCE(a.global_step, s.global_step))
            ) = 1
        ),
        anchors_only AS (
            SELECT
                a.episode_id,
                a.raw_task_id,
                a.group_key,
                a.global_step,
                a.actor_id,
                COALESCE(a.parent_actor_id, j.parent_actor_id) AS parent_actor_id,
                a.turn_id,
                a.role_stance,
                a.channel,
                a.posture_after,
                a.outcome_ok,
                COALESCE(a.h0_pass_any, j.h0_pass_any, FALSE) AS h0_pass_any,
                COALESCE(a.mutated_any OR COALESCE(j.mutated_any, FALSE), FALSE) AS mutated_any,
                COALESCE(a.truncated_any OR COALESCE(j.truncated_any, FALSE), FALSE) AS truncated_any,
                COALESCE(a.v41_whitened_max_lag4_cos, j.v41_whitened_max_lag4_cos) AS v41_whitened_max_lag4_cos,
                COALESCE(a.min_clause_mass, j.min_clause_mass) AS min_clause_mass,
                COALESCE(a.l23_clause_attn_mass_json, j.l23_clause_attn_mass_json) AS l23_clause_attn_mass_json
            FROM a_ranked a
            LEFT JOIN j_ranked j
              ON (
                    (a.episode_id = j.episode_id AND a.exec_ord = j.exec_ord)
                 OR (a.raw_task_id = j.raw_task_id AND a.task_exec_ord = j.task_exec_ord)
                 )
             AND a.actor_id = j.actor_id
             AND a.turn_id = j.turn_id
            WHERE NOT EXISTS (
                SELECT 1
                FROM s_ranked s
                WHERE (s.visit41_anchor_id IS NOT NULL AND s.visit41_anchor_id = a.visit41_anchor_id)
                   OR (
                        (s.episode_id = a.episode_id OR s.episode_id = a.raw_task_id OR s.raw_task_id = a.raw_task_id)
                    AND s.actor_id = a.actor_id
                    AND s.turn_id = a.turn_id
                   )
            )
            QUALIFY ROW_NUMBER() OVER (PARTITION BY a.episode_id, a.global_step ORDER BY COALESCE(j.global_step, a.global_step)) = 1
        ),
        jsonl_only AS (
            SELECT
                j.episode_id,
                j.raw_task_id,
                j.group_key,
                j.global_step,
                j.actor_id,
                j.parent_actor_id,
                j.turn_id,
                j.role_stance,
                j.channel,
                j.posture_after,
                j.outcome_ok,
                j.h0_pass_any,
                j.mutated_any,
                j.truncated_any,
                j.v41_whitened_max_lag4_cos,
                j.min_clause_mass,
                j.l23_clause_attn_mass_json
            FROM j_ranked j
            WHERE NOT EXISTS (
                SELECT 1
                FROM s_ranked s
                WHERE (s.episode_id = j.episode_id OR s.raw_task_id = j.raw_task_id)
                  AND s.actor_id = j.actor_id
                  AND s.turn_id = j.turn_id
            )
              AND NOT EXISTS (
                SELECT 1
                FROM a_ranked a
                WHERE (a.episode_id = j.episode_id OR a.raw_task_id = j.raw_task_id)
                  AND a.actor_id = j.actor_id
                  AND a.turn_id = j.turn_id
            )
        )
        SELECT * FROM sqlite_enriched
        UNION ALL
        SELECT * FROM anchors_only
        UNION ALL
        SELECT * FROM jsonl_only
        """
    )

    # Stateful `WITH RECURSIVE` per-actor mutation & verification posture propagation + lag clause mass:
    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW _turns_merged_v AS
        WITH RECURSIVE actor_seq AS (
            SELECT
                m.*,
                ROW_NUMBER() OVER (PARTITION BY m.episode_id, m.actor_id ORDER BY m.global_step, m.turn_id) AS actor_seq_idx,
                LAG(m.min_clause_mass) OVER (PARTITION BY m.episode_id, m.actor_id ORDER BY m.global_step, m.turn_id) AS prev_clause_mass
            FROM _turns_raw_merged_v m
        ),
        state_walk AS (
            SELECT
                s.*,
                (
                    (s.mutated_any OR (s.channel IN ('edit', 'commit') AND s.outcome_ok))
                    AND s.posture_after NOT IN ('verified', 'verified_diff')
                    AND NOT s.h0_pass_any
                ) AS dirty_unverified
            FROM actor_seq s
            WHERE s.actor_seq_idx = 1
            UNION ALL
            SELECT
                nxt.*,
                CASE
                    WHEN nxt.posture_after IN ('verified', 'verified_diff') OR nxt.h0_pass_any THEN FALSE
                    WHEN nxt.channel = 'rewind' AND nxt.outcome_ok THEN FALSE
                    WHEN nxt.mutated_any OR (nxt.channel IN ('edit', 'commit') AND nxt.outcome_ok) THEN TRUE
                    ELSE prev.dirty_unverified
                END AS dirty_unverified
            FROM actor_seq nxt
            JOIN state_walk prev
              ON nxt.episode_id = prev.episode_id
             AND nxt.actor_id = prev.actor_id
             AND nxt.actor_seq_idx = prev.actor_seq_idx + 1
        )
        SELECT
            episode_id,
            raw_task_id,
            group_key,
            global_step,
            actor_id,
            parent_actor_id,
            turn_id,
            role_stance,
            channel,
            CASE
                WHEN posture_after = 'clean'
                     AND dirty_unverified
                     AND channel IN ('fold', 'octomerge', 'merge')
                THEN 'unverified_merge'
                ELSE posture_after
            END AS posture_after,
            outcome_ok,
            h0_pass_any,
            mutated_any,
            truncated_any,
            dirty_unverified,
            v41_whitened_max_lag4_cos,
            min_clause_mass,
            prev_clause_mass,
            l23_clause_attn_mass_json
        FROM state_walk
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW turns_v AS
        SELECT
            episode_id,
            global_step,
            actor_id,
            parent_actor_id,
            turn_id,
            role_stance,
            channel,
            posture_after,
            outcome_ok,
            v41_whitened_max_lag4_cos,
            min_clause_mass,
            l23_clause_attn_mass_json
        FROM _turns_merged_v
        """
    )

    # 5. Build canonical normalized `episodes_v` (combining SQLite `exo_episodes`, JSONL forensic/ledger packets, and turn rollups):
    if has_sqlite_ep:
        e_cols = _table_columns(con, "exo_episodes")
        e_eid = "COALESCE(TRY_CAST(episode_id AS VARCHAR), 'default')" if "episode_id" in e_cols else "'default'"
        e_tid = "COALESCE(TRY_CAST(task_id AS VARCHAR), " + e_eid + ")" if "task_id" in e_cols else e_eid
        e_suite = "COALESCE(NULLIF(TRY_CAST(suite AS VARCHAR), ''), 'gym')" if "suite" in e_cols else "'gym'"
        e_turns = _col_or_default(e_cols, "turns_executed", "BIGINT", "NULL")
        e_posture = "NULLIF(TRY_CAST(final_posture AS VARCHAR), '')" if "final_posture" in e_cols else "CAST(NULL AS VARCHAR)"
        e_verdict = "COALESCE(TRY_CAST(verdict AS VARCHAR), '')" if "verdict" in e_cols else "''"
        e_reward = _col_or_default(e_cols, "reward", "DOUBLE", "0.0")
        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW _sqlite_episodes_norm AS
            SELECT
                {e_eid} AS episode_id,
                {e_tid} AS task_id,
                {e_suite} AS group_key,
                ({e_verdict} = 'passed' OR COALESCE({e_reward}, 0.0) >= 1.0) AS passed,
                {e_turns} AS explicit_turns,
                {e_posture} AS explicit_posture
            FROM exo_episodes
            """
        )
    else:
        con.execute("CREATE OR REPLACE TEMP VIEW _sqlite_episodes_norm AS SELECT * FROM _jsonl_episodes_norm WHERE FALSE")

    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW _explicit_episodes_norm AS
        SELECT * FROM _sqlite_episodes_norm
        UNION ALL
        SELECT j.*
        FROM _jsonl_episodes_norm j
        WHERE NOT EXISTS (
            SELECT 1 FROM _sqlite_episodes_norm s
            WHERE s.episode_id = j.episode_id OR s.task_id = j.task_id
        )
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW episodes_v AS
        WITH turn_rollups AS (
            SELECT
                episode_id,
                FIRST(raw_task_id ORDER BY global_step, turn_id) AS task_id,
                FIRST(group_key ORDER BY global_step, turn_id) AS group_key,
                COUNT(*) AS turn_rows,
                COUNT(DISTINCT turn_id) AS distinct_turns,
                SUM(CASE WHEN NOT outcome_ok THEN 1 ELSE 0 END) AS bounced_count,
                BOOL_OR(h0_pass_any) AS any_h0_pass,
                BOOL_AND(outcome_ok) AS all_turns_ok,
                LAST(posture_after ORDER BY global_step, turn_id) FILTER (WHERE actor_id = 'root') AS root_final_posture,
                LAST(posture_after ORDER BY global_step, turn_id) AS any_final_posture
            FROM _turns_merged_v
            GROUP BY episode_id
        ),
        from_explicit AS (
            SELECT
                se.episode_id,
                se.task_id,
                se.group_key,
                se.passed,
                COALESCE(se.explicit_turns, tr.turn_rows, 0) AS turns_count,
                COALESCE(tr.bounced_count, 0) AS bounced_count,
                COALESCE(se.explicit_posture, tr.root_final_posture, tr.any_final_posture, 'clean') AS final_posture
            FROM _explicit_episodes_norm se
            LEFT JOIN turn_rollups tr
              ON tr.episode_id = se.episode_id OR tr.task_id = se.task_id
        ),
        from_turns_only AS (
            SELECT
                tr.episode_id,
                tr.task_id,
                tr.group_key,
                CASE
                    WHEN tr.any_h0_pass THEN TRUE
                    WHEN tr.group_key = 'failures' THEN FALSE
                    WHEN tr.group_key = 'jsonl'
                         AND COALESCE(tr.root_final_posture, tr.any_final_posture, 'clean') NOT IN ('integration_unverified', 'unverified_merge', 'bounced', 'errored')
                    THEN tr.all_turns_ok
                    WHEN tr.group_key = 'jsonl'
                         AND COALESCE(tr.root_final_posture, tr.any_final_posture, 'clean') = 'integration_unverified'
                    THEN tr.all_turns_ok
                    ELSE FALSE
                END AS passed,
                tr.turn_rows AS turns_count,
                tr.bounced_count,
                COALESCE(tr.root_final_posture, tr.any_final_posture, 'clean') AS final_posture
            FROM turn_rollups tr
            WHERE NOT EXISTS (
                SELECT 1
                FROM _explicit_episodes_norm se
                WHERE se.episode_id = tr.episode_id OR se.task_id = tr.task_id
            )
        )
        SELECT * FROM from_explicit
        UNION ALL
        SELECT * FROM from_turns_only
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW phenomena_v AS
        SELECT
            'v41_rut' AS bucket,
            episode_id,
            actor_id,
            turn_id,
            v41_whitened_max_lag4_cos AS metric
        FROM _turns_merged_v
        WHERE v41_whitened_max_lag4_cos IS NOT NULL AND v41_whitened_max_lag4_cos >= 0.85
        UNION ALL
        SELECT
            'l23_clause_drop' AS bucket,
            episode_id,
            actor_id,
            turn_id,
            min_clause_mass AS metric
        FROM _turns_merged_v
        WHERE min_clause_mass IS NOT NULL
          AND (
              min_clause_mass < 0.05
              OR (prev_clause_mass IS NOT NULL AND (prev_clause_mass - min_clause_mass >= 0.15 OR min_clause_mass <= 0.45 * prev_clause_mass))
          )
        UNION ALL
        SELECT
            'premature_respond_bounce' AS bucket,
            episode_id,
            actor_id,
            turn_id,
            1.0 AS metric
        FROM _turns_merged_v
        WHERE channel = 'respond' AND NOT outcome_ok
        UNION ALL
        SELECT
            'subagent_merge_unverified' AS bucket,
            episode_id,
            actor_id,
            turn_id,
            1.0 AS metric
        FROM _turns_merged_v
        WHERE posture_after IN ('unverified_merge', 'integration_unverified')
        UNION ALL
        SELECT
            'tool_bounce_or_miss' AS bucket,
            episode_id,
            actor_id,
            turn_id,
            1.0 AS metric
        FROM _turns_merged_v
        WHERE NOT outcome_ok AND channel != 'respond'
        UNION ALL
        SELECT
            'truncated_turn' AS bucket,
            episode_id,
            actor_id,
            turn_id,
            1.0 AS metric
        FROM _turns_merged_v
        WHERE truncated_any
        """
    )

    return MountedTraceFlags(
        has_anchors=has_anchors,
        has_expert_fires=has_expert,
        has_attn_spans=has_attn,
        has_sqlite_episodes=has_sqlite_ep,
        has_sqlite_turns=has_sqlite_turns,
        has_turns_jsonl=has_jsonl,
        jsonl_label=jsonl_label,
    )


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
    rows = [[_fmt_val(c) for c in r] for r in sliced]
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
            f"v41={_fmt_val(v41)} clause={_fmt_val(c_mass)}"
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
            f"<td>{esc(_fmt_val(v41))}</td><td>{esc(_fmt_val(c_mass))}</td><td>{badge_html}</td>"
            "</tr>"
        )

    ep_tr_html = [
        "<tr>"
        f"<td>{esc(e[0])}</td><td>{esc(e[1])}</td><td>{esc(e[2])}</td>"
        f"<td>{'PASS' if e[3] else 'FAIL'}</td><td>{int(e[4])}</td>"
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
    return _build_payload(
        ["html_path", "episodes", "turns", "flares", "bytes"],
        [[str(out_html), len(ep_rows), len(turn_rows), flare_count, size_b]],
        banner=f"[trace html: {flags.source_label()}]",
        max_keep=4,
    )


def execute_trace_query(
    con: duckdb.DuckDBPyConnection,
    flags: MountedTraceFlags,
    mode: str,
    arg1: str = "",
    arg2: str = "",
) -> dict[str, Any]:
    """Execute `status`, `tree`, `flares`, `phenomena`, `html`, or read-only `sql`."""
    if mode == "status":
        cur = con.execute(
            """
            SELECT
                group_key AS arm,
                COUNT(*) AS tasks,
                SUM(CASE WHEN passed THEN 1 ELSE 0 END) AS passed,
                ROUND(100.0 * SUM(CASE WHEN passed THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 1) AS pass_pct,
                SUM(turns_count) AS turns,
                ROUND(AVG(turns_count), 1) AS avg_t,
                SUM(bounced_count) AS bounced
            FROM episodes_v
            GROUP BY group_key
            ORDER BY group_key
            """
        )
        cols = [str(d[0]) for d in cur.description]
        return _build_payload(cols, cur.fetchall(), banner=f"[trace status: {flags.source_label()}]")

    if mode == "tree":
        target_task = arg1
        cur = con.execute(
            """
            WITH RECURSIVE matched_turns AS (
                SELECT t.*
                FROM turns_v t
                WHERE t.episode_id = ?
                   OR t.episode_id IN (
                       SELECT e.episode_id
                       FROM episodes_v e
                       WHERE e.episode_id = ? OR e.task_id = ?
                   )
            ),
            actor_agg AS (
                SELECT
                    actor_id,
                    FIRST(NULLIF(parent_actor_id, '') ORDER BY global_step, turn_id) AS explicit_parent,
                    FIRST(role_stance ORDER BY global_step, turn_id) AS role,
                    COUNT(*) AS turns,
                    SUM(CASE WHEN outcome_ok THEN 1 ELSE 0 END) AS ok_t,
                    LAST(channel ORDER BY global_step, turn_id) AS last_op,
                    LAST(posture_after ORDER BY global_step, turn_id) AS posture
                FROM matched_turns
                GROUP BY actor_id
            ),
            derived AS (
                SELECT
                    actor_id,
                    COALESCE(
                        explicit_parent,
                        CASE
                            WHEN actor_id = 'root' THEN NULL
                            WHEN strpos(actor_id, '/') > 0
                                 AND regexp_replace(actor_id, '/[^/]+$', '') IN (SELECT actor_id FROM actor_agg)
                            THEN regexp_replace(actor_id, '/[^/]+$', '')
                            ELSE 'root'
                        END
                    ) AS parent_id,
                    role,
                    turns,
                    ok_t,
                    last_op,
                    posture
                FROM actor_agg
            ),
            tree_cte AS (
                SELECT actor_id, parent_id, role, turns, ok_t, last_op, posture, 0 AS depth, actor_id AS sort_key
                FROM derived
                WHERE parent_id IS NULL OR parent_id NOT IN (SELECT actor_id FROM derived)
                UNION ALL
                SELECT
                    c.actor_id,
                    c.parent_id,
                    c.role,
                    c.turns,
                    c.ok_t,
                    c.last_op,
                    c.posture,
                    p.depth + 1,
                    p.sort_key || '>' || c.actor_id
                FROM derived c
                JOIN tree_cte p ON c.parent_id = p.actor_id
                WHERE p.depth < 8
            )
            SELECT
                CASE WHEN depth = 0 THEN actor_id ELSE repeat('  ', depth - 1) || '+- ' || actor_id END AS actor,
                role,
                turns,
                ok_t,
                last_op,
                posture
            FROM tree_cte
            ORDER BY sort_key
            """,
            [target_task, target_task, target_task],
        )
        cols = [str(d[0]) for d in cur.description]
        return _build_payload(cols, cur.fetchall(), banner=f"[trace tree: task={target_task}]")

    if mode == "flares":
        rut_thresh = float(arg1) if arg1 else 0.98
        attn_floor = float(arg2) if arg2 else 0.05
        cur = con.execute(
            """
            WITH ruts AS (
                SELECT
                    1 AS bucket_ord,
                    'v41_rut' AS kind,
                    episode_id AS task,
                    actor_id AS actor,
                    turn_id AS turn,
                    printf('%.3f', v41_whitened_max_lag4_cos) AS val,
                    channel AS detail,
                    -v41_whitened_max_lag4_cos AS sort_metric
                FROM _turns_merged_v
                WHERE v41_whitened_max_lag4_cos IS NOT NULL
                  AND v41_whitened_max_lag4_cos >= ?
            ),
            drops AS (
                SELECT
                    2 AS bucket_ord,
                    'l23_drop' AS kind,
                    episode_id AS task,
                    actor_id AS actor,
                    turn_id AS turn,
                    printf('%.3f', min_clause_mass) AS val,
                    channel AS detail,
                    min_clause_mass AS sort_metric
                FROM _turns_merged_v
                WHERE min_clause_mass IS NOT NULL
                  AND (
                      min_clause_mass < ?
                      OR (
                          prev_clause_mass IS NOT NULL
                          AND (
                              prev_clause_mass - min_clause_mass >= 0.15
                              OR min_clause_mass <= 0.45 * prev_clause_mass
                          )
                      )
                  )
            ),
            root_last AS (
                SELECT
                    episode_id,
                    LAST(turn_id ORDER BY global_step, turn_id) AS last_turn_id,
                    LAST(channel ORDER BY global_step, turn_id) AS last_channel,
                    LAST(outcome_ok ORDER BY global_step, turn_id) AS last_ok
                FROM turns_v
                WHERE actor_id = 'root'
                GROUP BY episode_id
            ),
            unver AS (
                SELECT
                    3 AS bucket_ord,
                    'unverified_merge' AS kind,
                    t.episode_id AS task,
                    t.actor_id AS actor,
                    t.turn_id AS turn,
                    t.posture_after AS val,
                    CASE
                        WHEN t.channel = 'respond' AND NOT t.outcome_ok THEN 'respond_blocked'
                        ELSE t.channel
                    END AS detail,
                    CAST(t.turn_id AS DOUBLE) AS sort_metric
                FROM turns_v t
                WHERE (t.channel = 'respond' AND NOT t.outcome_ok)
                   OR t.posture_after = 'unverified_merge'
                UNION ALL
                SELECT
                    3 AS bucket_ord,
                    'unverified_merge' AS kind,
                    e.episode_id AS task,
                    'root' AS actor,
                    COALESCE(r.last_turn_id, 0) AS turn,
                    e.final_posture AS val,
                    'end_unverified' AS detail,
                    CAST(COALESCE(r.last_turn_id, 0) AS DOUBLE) AS sort_metric
                FROM episodes_v e
                LEFT JOIN root_last r ON r.episode_id = e.episode_id
                WHERE e.final_posture = 'integration_unverified'
                  AND NOT (
                      COALESCE(r.last_channel, '') = 'respond'
                      AND NOT COALESCE(r.last_ok, TRUE)
                  )
                  AND NOT EXISTS (
                      SELECT 1 FROM turns_v tv
                      WHERE tv.episode_id = e.episode_id
                        AND tv.posture_after = 'unverified_merge'
                  )
            )
            SELECT kind, task, actor, turn, val, detail
            FROM (
                SELECT * FROM ruts
                UNION ALL
                SELECT * FROM drops
                UNION ALL
                SELECT * FROM unver
            ) all_flares
            ORDER BY bucket_ord, sort_metric ASC, task ASC, turn ASC
            """,
            [rut_thresh, attn_floor],
        )
        all_rows = cur.fetchall()
        rut_n = sum(1 for r in all_rows if r[0] == "v41_rut")
        attn_n = sum(1 for r in all_rows if r[0] == "l23_drop")
        unver_n = sum(1 for r in all_rows if r[0] == "unverified_merge")
        banner = f"[flares: v41_rut={rut_n} l23_drop={attn_n} unverified_merge={unver_n}]"
        return _build_payload(
            ["kind", "task", "actor", "turn", "val", "detail"],
            all_rows,
            banner=banner,
            max_keep=10,
        )

    if mode == "phenomena":
        cur = con.execute(
            """
            SELECT
                bucket,
                COUNT(DISTINCT episode_id) AS episodes,
                COUNT(*) AS turns,
                FIRST(episode_id ORDER BY metric DESC, turn_id ASC) AS sample_ep,
                FIRST(actor_id ORDER BY metric DESC, turn_id ASC) AS sample_actor,
                MAX(metric) AS peak_val
            FROM phenomena_v
            GROUP BY bucket
            ORDER BY turns DESC, bucket ASC
            """
        )
        cols = [str(d[0]) for d in cur.description]
        rows = cur.fetchall()
        return _build_payload(
            cols,
            rows,
            banner=f"[phenomena: {flags.source_label()} buckets={len(rows)}]",
            max_keep=10,
        )

    if mode == "html":
        out_html = Path(arg1 or "trace_timeline.html")
        return render_trace_html_report(con, flags, out_html, task_filter=arg2)

    if mode == "sql":
        safe_sql = validate_readonly_trace_sql(arg1)
        max_rows = max(1, int(arg2) if arg2 else 16)
        cur = con.execute(safe_sql)
        cols = [str(d[0]) for d in cur.description] if cur.description else ["ok"]
        rows = cur.fetchall() if cur.description else [[1]]
        return _build_payload(cols, rows, banner=None, max_keep=max_rows)

    raise ValueError(f"unknown trace mode: {mode}")


def run_trace_cli_bridge(
    *,
    mode: str,
    anchors_pq: str = "",
    expert_pq: str = "",
    attn_pq: str = "",
    sqlite_path: str = "",
    jsonl_path: str = "",
    arg1: str = "",
    arg2: str = "",
) -> dict[str, Any]:
    """Open an in-memory DuckDB session, mount views, and execute one `portia-lab trace` mode."""
    con = duckdb.connect(":memory:", config={"threads": 2})
    try:
        flags = mount_trace_views(
            con,
            anchors_pq=anchors_pq or None,
            expert_pq=expert_pq or None,
            attn_pq=attn_pq or None,
            sqlite_path=sqlite_path or None,
            jsonl_path=jsonl_path or None,
        )
        return execute_trace_query(con, flags, mode, arg1=arg1, arg2=arg2)
    finally:
        con.close()


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 6:
        raise SystemExit(
            "usage: trace_queries.py <mode> <anchors_pq> <expert_pq> <attn_pq> <sqlite_path> <jsonl_path> [arg1] [arg2]"
        )
    payload = run_trace_cli_bridge(
        mode=args[0],
        anchors_pq=args[1],
        expert_pq=args[2],
        attn_pq=args[3],
        sqlite_path=args[4],
        jsonl_path=args[5],
        arg1=args[6] if len(args) > 6 else "",
        arg2=args[7] if len(args) > 7 else "",
    )
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
