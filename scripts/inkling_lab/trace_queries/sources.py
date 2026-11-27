from __future__ import annotations

from .. import trace_queries as _pkg
from . import Any, Path, Sequence, dataclass, duckdb, json, os, re, sys, time


TURNS_V_COLUMNS: tuple[str, ...] = (
    "episode_id",
    "global_step",
    "actor_id",
    "parent_actor_id",
    "turn_id",
    "role_stance",
    "channel",
    "posture_before",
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
    if not words or words[0] not in _pkg._ALLOWED_SQL_LEADERS:
        lead = words[0] if words else "<none>"
        raise ValueError(
            f"read-only `trace sql` sandbox rejected statement starting with {lead!r}; "
            f"allowed leaders: {sorted(_pkg._ALLOWED_SQL_LEADERS)}"
        )
    for w in words:
        if w in _pkg._FORBIDDEN_SQL_TOKENS:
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


def _normalize_posture_value(raw_posture: Any) -> str | None:
    if isinstance(raw_posture, dict):
        for v in raw_posture.values():
            return str(v)
    if raw_posture is None:
        return None
    return str(raw_posture).strip() or None


def _extract_forensic_packet_rows(
    pkt: dict[str, Any],
    *,
    default_group: str,
    fallback_id: str,
    norm_j_rows: list[dict[str, Any]],
    norm_ep_rows: list[dict[str, Any]],
) -> None:
    task_id = str(pkt.get("task_id") or pkt.get("episode_id") or "default")
    episode_id = str(pkt.get("attempt_id") or pkt.get("episode_id") or pkt.get("run_id") or fallback_id)
    vr = pkt.get("verifier_receipt")
    passed = None
    if isinstance(vr, dict):
        verdict = vr.get("verdict")
        reward = vr.get("reward")
        if verdict in ("passed", "failed"):
            passed = verdict == "passed"
        elif isinstance(reward, (int, float)) and not isinstance(reward, bool) and 0 <= reward <= 1:
            passed = reward == 1
    elif isinstance(pkt.get("passed"), bool):
        passed = pkt["passed"]

    ep_state = pkt.get("final_epistemic_state")
    final_posture = None
    if isinstance(ep_state, dict) and ep_state.get("posture") is not None:
        final_posture = _pkg._normalize_posture_value(ep_state.get("posture"))
    elif pkt.get("final_posture") is not None:
        final_posture = _pkg._normalize_posture_value(pkt.get("final_posture"))

    turns_exec = pkt.get("turns_executed")
    turn_list = pkt.get("actor_turn_records")
    if isinstance(turn_list, list):
        for idx, tr in enumerate(turn_list):
            if not isinstance(tr, dict):
                continue
            raw_masses = tr.get("l23_clause_attn_mass")
            if raw_masses is None:
                raw_masses = tr.get("l23_clause_attn_mass_json")
            min_m, norm_js = _pkg._parse_mass_json_min_and_norm(raw_masses)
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
                    "role_stance": _pkg._normalize_posture_value(tr.get("role_stance") or "implementer"),
                    "channel": ch_str,
                    "posture_after": _pkg._normalize_posture_value(tr.get("posture_after")),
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


def _legacy_packet_episode_ids(
    task_id: str, packet_ids: set[str], episode_ids: set[str], claimed_ids: set[str],
) -> dict[str, str]:
    # The old gym emitter used the same sequence in the container and SQLite IDs.
    slug = re.sub(r"[^a-zA-Z0-9-]", "-", task_id)[:36]
    container_id = re.compile(rf"portia-exo-task-{re.escape(slug)}-[0-9]+-([0-9]+)")
    by_episode: dict[str, list[str]] = {}
    unknown_packets: list[str] = []
    for packet_id in packet_ids - claimed_ids:
        match = container_id.fullmatch(packet_id)
        if match:
            by_episode.setdefault(f"{task_id}-{match[1]}", []).append(packet_id)
        else:
            unknown_packets.append(packet_id)
    available = episode_ids - claimed_ids
    mapping = {
        ids[0]: episode_id
        for episode_id, ids in by_episode.items()
        if len(ids) == 1 and episode_id in available
    }
    # A report with no sequence is usable only if neither side has another candidate.
    remaining = available - by_episode.keys()
    if len(unknown_packets) == len(remaining) == 1:
        episode_id = next(iter(remaining))
        if re.fullmatch(rf"{re.escape(task_id)}-[0-9]+", episode_id):
            mapping[unknown_packets[0]] = episode_id
    return mapping


def _parse_jsonl_paths_spec(jsonl_path: str | Path | Sequence[str | Path] | None) -> list[Path]:
    """Parse explicit JSONL path(s) without `os.pathsep` (`:`) splitting so colon-containing paths
    (`ISO` timestamps, `ExoPayload:edit`) never drop trace files."""
    if jsonl_path is None:
        return []
    if isinstance(jsonl_path, _pkg.Path):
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
        cand = _pkg.Path(s)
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
        base_dir = bundle_root.parent if str(bundle_root.parent) else _pkg.Path(".")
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
                raw_target = _pkg.Path(os.readlink(link_path))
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
    resolution AND verify `generation_manifest.json` member SHA-256 digests + 4-file completeness
    before DuckDB opens any Parquet member (`[R2-15]`, `B11`)."""
    scripts_root = str(_pkg.Path(__file__).resolve().parents[2])
    if scripts_root not in sys.path:
        sys.path.insert(0, scripts_root)
    from ..bundle_io import (
        GENERATION_MANIFEST_FILENAME,
        resolve_and_verify_bundle_generation,
        verify_generation_manifest,
    )

    p_anc = _pkg.Path(anchors_pq) if anchors_pq else None
    p_exp = _pkg.Path(expert_pq) if expert_pq else None
    p_att = _pkg.Path(attn_pq) if attn_pq else None

    if bundle_dir is not None and str(bundle_dir).strip():
        raw_bdir = _pkg.Path(bundle_dir)
        is_gen = (
            (raw_bdir.name == "current" and os.path.lexists(raw_bdir))
            or os.path.lexists(raw_bdir / "current")
            or (raw_bdir.name.startswith("gen_") and raw_bdir.parent.name == "generations")
            or os.path.lexists(raw_bdir / GENERATION_MANIFEST_FILENAME)
        )
        if is_gen:
            verified = resolve_and_verify_bundle_generation(
                raw_bdir, allow_large_file_stat_cache=True
            )
            pinned_dir = verified.pinned_dir
            logical_root = verified.logical_bundle_dir
        else:
            logical_root = raw_bdir
            pinned_dir = _pkg._resolve_pinned_generation_dir_once(logical_root)
        return (
            (pinned_dir / "anchors.parquet") if (p_anc is None or p_anc.name == "anchors.parquet") else p_anc,
            (pinned_dir / "expert_fires.parquet") if (p_exp is None or p_exp.name == "expert_fires.parquet") else p_exp,
            (pinned_dir / "attn_spans.parquet") if (p_att is None or p_att.name == "attn_spans.parquet") else p_att,
            logical_root,
        )

    detected_roots: list[Path] = []
    explicit_gen_dirs: list[Path] = []
    manifest_dirs: list[Path] = []
    for cand in (p_anc, p_exp, p_att):
        if cand is None or cand.name not in _pkg._STANDARD_BUNDLE_PARQUET_NAMES:
            continue
        parent = cand.parent
        if parent.name.startswith("gen_") and parent.parent.name == "generations":
            resolved_gen = parent.resolve()
            if resolved_gen not in explicit_gen_dirs:
                explicit_gen_dirs.append(resolved_gen)
            continue
        if parent.name == "current" and os.path.lexists(parent):
            root_cand = parent.parent if str(parent.parent) else _pkg.Path(".")
            if root_cand not in detected_roots:
                detected_roots.append(root_cand)
        elif os.path.lexists(parent / "current"):
            if parent not in detected_roots:
                detected_roots.append(parent)
        elif os.path.lexists(parent / GENERATION_MANIFEST_FILENAME):
            if parent not in manifest_dirs:
                manifest_dirs.append(parent)

    if len(explicit_gen_dirs) > 1 or (explicit_gen_dirs and detected_roots):
        raise ValueError(
            "Conflicting D1 bundle generations passed to mount_trace_views; pin a single generation"
        )

    if len(explicit_gen_dirs) == 1:
        pinned_dir = explicit_gen_dirs[0]
        verify_generation_manifest(pinned_dir, allow_large_file_stat_cache=True)
        logical_root = pinned_dir.parent.parent
        return (
            (pinned_dir / "anchors.parquet") if p_anc is not None else None,
            (pinned_dir / "expert_fires.parquet") if p_exp is not None else None,
            (pinned_dir / "attn_spans.parquet") if p_att is not None else None,
            logical_root,
        )

    if len(detected_roots) == 1:
        logical_root = detected_roots[0]
        verified = resolve_and_verify_bundle_generation(
            logical_root, allow_large_file_stat_cache=True
        )
        pinned_dir = verified.pinned_dir

        def _remap_if_standard(p: Path | None) -> Path | None:
            if p is None or p.name not in _pkg._STANDARD_BUNDLE_PARQUET_NAMES:
                return p
            return pinned_dir / p.name

        return (
            _remap_if_standard(p_anc),
            _remap_if_standard(p_exp),
            _remap_if_standard(p_att),
            logical_root,
        )

    if len(manifest_dirs) == 1:
        pinned_dir = manifest_dirs[0]
        verify_generation_manifest(pinned_dir, allow_large_file_stat_cache=True)
        return p_anc, p_exp, p_att, pinned_dir

    fallback_root = p_anc.parent if p_anc is not None else None
    return p_anc, p_exp, p_att, fallback_root
