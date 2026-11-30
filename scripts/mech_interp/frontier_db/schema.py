"""SQLite schema, cache migrations and read-only connections for the frontier ledger."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3

from .receipts import _confirmed_defect, _operational_axes, _verdict_tier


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
    root_to_leaf_available INTEGER,
    bank_content_sha256 TEXT,
    bank_partition TEXT,
    needs_review_nodes INTEGER NOT NULL DEFAULT 0,
    flagged_spec_defects INTEGER NOT NULL DEFAULT 0,
    graded_nodes INTEGER GENERATED ALWAYS AS (max(0, total_nodes - ungraded_nodes)) VIRTUAL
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
    schema_archetype TEXT,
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
    passed INTEGER CHECK (passed IN (0, 1)),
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
    portfolio TEXT,
    arc_family TEXT,
    story_beat TEXT,
    projection TEXT,
    world_seed TEXT,
    transfer_dataset TEXT,
    flagged_spec_defect INTEGER NOT NULL DEFAULT 0,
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
    c.tags_csv AS tags_4b,
    COALESCE(a.arc_family, b.arc_family, c.arc_family) AS arc_family
FROM (SELECT DISTINCT round_tag, tree_id, node_id FROM room_runs) k
LEFT JOIN room_runs a ON a.round_tag = k.round_tag AND a.scale_tag = '08b' AND a.tree_id = k.tree_id AND a.node_id = k.node_id
LEFT JOIN room_runs b ON b.round_tag = k.round_tag AND b.scale_tag = '2b'  AND b.tree_id = k.tree_id AND b.node_id = k.node_id
LEFT JOIN room_runs c ON c.round_tag = k.round_tag AND c.scale_tag = '4b'  AND c.tree_id = k.tree_id AND c.node_id = k.node_id;
"""


def _legacy_room_constraints(conn: sqlite3.Connection) -> set[str]:
    return {c[1] for c in conn.execute("PRAGMA table_info(room_runs)")
            if c[1] in ("passed", "schema_archetype") and c[3]}


def _migrate_outcomes(conn: sqlite3.Connection) -> None:
    for column in ("bank_content_sha256 TEXT", "bank_partition TEXT", "needs_review_nodes INTEGER NOT NULL DEFAULT 0",
                   "flagged_spec_defects INTEGER NOT NULL DEFAULT 0",
                   "graded_nodes INTEGER GENERATED ALWAYS AS (max(0,total_nodes-ungraded_nodes)) VIRTUAL"):
        conn.execute("ALTER TABLE runs ADD COLUMN " + column)
    for run_id, ev_path in conn.execute("SELECT run_id, eval_json_path FROM runs"):
        if not Path(ev_path).is_file():
            # The original reader wrote unknown_failure for NeedsReview. Without the
            # source, an ambiguous record cannot serve as a negative training example.
            conn.execute("UPDATE room_runs SET verdict_tier='unclassified', passed=NULL, failure_class=NULL "
                         "WHERE run_id=? AND failure_class='unknown_failure'", (run_id,))
            continue
        report = json.loads(Path(ev_path).read_text(encoding="utf-8"))
        overall = report.get("overall", {})
        conn.execute("UPDATE runs SET bank_content_sha256=?, bank_partition=?, needs_review_nodes=?, "
                     "flagged_spec_defects=? WHERE run_id=?", (report.get("bank_content_sha256"),
                     report.get("bank_partition"), overall.get("needs_review", 0),
                     overall.get("flagged_spec_defects", 0), run_id))
        for episode in report.get("episodes", []):
            for node in episode["nodes"]:
                tier = _verdict_tier(node["verdict"])
                key = (run_id, episode["tree_id"], node["node_id"])
                if tier in ("needs_review", "ungraded"):
                    conn.execute("UPDATE room_runs SET verdict_tier=?, passed=NULL, failure_class=NULL "
                                 "WHERE run_id=? AND tree_id=? AND node_id=?", (tier, *key))
                if tier == "needs_review":
                    conn.execute("INSERT OR IGNORE INTO room_tags VALUES (?,?,?,'review','review:needs_review')", key)
                if _confirmed_defect(node):
                    conn.execute("UPDATE room_runs SET flagged_spec_defect=1 WHERE run_id=? AND tree_id=? AND node_id=?", key)
                    conn.execute("INSERT OR IGNORE INTO room_tags VALUES (?,?,?,'review','review:confirmed_spec_defect')", key)
    conn.execute("UPDATE room_runs SET passed=NULL, failure_class=NULL WHERE verdict_tier IN ('ungraded', 'needs_review')")
    conn.execute("DELETE FROM room_tags WHERE tag_kind IN ('mechanism','failure','abort') AND EXISTS "
                 "(SELECT 1 FROM room_runs r WHERE r.run_id=room_tags.run_id AND r.tree_id=room_tags.tree_id "
                 "AND r.node_id=room_tags.node_id AND r.passed IS NULL)")
    conn.execute("UPDATE room_runs AS child SET ancestor_passed=(SELECT p.passed FROM room_runs p "
                 "WHERE p.run_id=child.run_id AND p.tree_id=child.tree_id AND p.node_id=child.parent_node_id)")


def _migrate_world_axes(conn: sqlite3.Connection) -> None:
    # Recover missing families from the reported inventory or a room's typed task.
    for run_id, path, digest in conn.execute(
        "SELECT run_id, eval_json_path, bank_content_sha256 FROM runs WHERE EXISTS "
        "(SELECT 1 FROM room_runs r WHERE r.run_id=runs.run_id AND r.task_family='operational' AND r.arc_family IS NULL)"
    ):
        if not Path(path).is_file():
            continue
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        if digest and report.get("bank_content_sha256") != digest:
            continue
        inventory = report.get("bank_inventory", {})
        for episode in report.get("episodes", []):
            tree_id = episode["tree_id"]
            for node in episode["nodes"]:
                family, _ = _operational_axes(node, inventory.get(tree_id, {}))
                if family:
                    conn.execute("UPDATE room_runs SET arc_family=? WHERE run_id=? AND tree_id=? AND node_id=? "
                                 "AND arc_family IS NULL", (family, run_id, tree_id, node["node_id"]))
    conn.execute("UPDATE room_runs SET schema_archetype=NULL, pk_shape=NULL, naming_style=NULL, constraint_trait=NULL, "
                 "topology_shape=NULL, row_scale=NULL WHERE task_family='operational' OR arc_family IS NOT NULL")
    conn.execute("UPDATE room_runs SET schema_archetype=NULL WHERE schema_archetype IN ('', 'None', 'unknown')")
    conn.execute("DELETE FROM room_tags WHERE tag_kind='schema_trait' AND EXISTS "
                 "(SELECT 1 FROM room_runs r WHERE r.run_id=room_tags.run_id AND r.tree_id=room_tags.tree_id "
                 "AND r.node_id=room_tags.node_id AND (r.task_family='operational' OR r.arc_family IS NOT NULL))")
    conn.execute("DELETE FROM room_tags WHERE tag_kind='archetype' AND EXISTS "
                 "(SELECT 1 FROM room_runs r WHERE r.run_id=room_tags.run_id AND r.tree_id=room_tags.tree_id "
                 "AND r.node_id=room_tags.node_id AND r.schema_archetype IS NULL)")
    conn.execute("INSERT OR IGNORE INTO room_tags SELECT run_id, tree_id, node_id, 'family', 'family:' || arc_family "
                 "FROM room_runs WHERE arc_family IS NOT NULL")
    conn.execute("UPDATE room_runs SET tags_csv=coalesce((SELECT group_concat(tag) FROM "
                 "(SELECT tag FROM room_tags t WHERE t.run_id=room_runs.run_id AND t.tree_id=room_runs.tree_id "
                 "AND t.node_id=room_runs.node_id ORDER BY tag_kind, tag)), '') "
                 "WHERE schema_archetype IS NULL OR passed IS NULL OR flagged_spec_defect=1")


def _initialize_schema(conn: sqlite3.Connection) -> None:
    if _legacy_room_constraints(conn):
        # SQLite requires foreign keys off outside the transaction to replace a parent table.
        conn.execute("PRAGMA foreign_keys = OFF")
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            # Another indexer may have upgraded the ledger while we waited for its write lock.
            legacy = _legacy_room_constraints(conn)
            if legacy:
                conn.execute("DROP VIEW IF EXISTS v_multiscale_frontier")
                table_sql = SCHEMA_SQL.split("CREATE TABLE IF NOT EXISTS room_runs (", 1)[1].split(");", 1)[0]
                conn.execute("CREATE TABLE room_runs_new (" + table_sql + ")")
                columns = ", ".join(col[1] for col in conn.execute("PRAGMA table_info(room_runs)"))
                conn.execute(f"INSERT INTO room_runs_new ({columns}) SELECT {columns} FROM room_runs")
                conn.execute("DROP TABLE room_runs")
                conn.execute("ALTER TABLE room_runs_new RENAME TO room_runs")
                if "passed" in legacy:
                    _migrate_outcomes(conn)
                _migrate_world_axes(conn)
                conn.execute(SCHEMA_SQL[SCHEMA_SQL.index("CREATE VIEW IF NOT EXISTS v_multiscale_frontier"):])
        conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA_SQL)


def _query_connection(db_path: str | Path) -> sqlite3.Connection:
    source = sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True)
    if _legacy_room_constraints(source):
        # A read-only historical ledger can be queried directly. Apply the same migration
        # to a private temporary SQLite copy so the archived index remains byte-identical.
        copy = sqlite3.connect("")
        try:
            source.backup(copy)
            _initialize_schema(copy)
            copy.execute("PRAGMA query_only = ON")
        except BaseException:
            copy.close()
            raise
        finally:
            source.close()
        source = copy
    source.row_factory = sqlite3.Row
    return source
