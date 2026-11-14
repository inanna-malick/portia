//! Fresh-world replay anchor shared by the three oracles. A candidate is never trusted with its
//! own snapshots: its `sql_turns` are re-executed, in order, on a pristine [`MatrixWorld`] while a
//! `preupdate_hook` counts *every* row touch (so a self-cancelling `SET v = v` write is visible)
//! and the whole-database snapshot diff counts real cell changes (`changes() == 0`).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use rusqlite::Connection;

use super::sql_text::{is_mutating_statement, is_select_statement, mentions_identifier, reads_table, strip_comments};
use super::world::{contains_delimited, query_cells, DbSnapshot, MatrixWorld, WorldSpec};

/// Outcome of replaying one candidate turn sequence on a fresh copy of the world.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TurnReplay {
    pub snapshot: DbSnapshot,
    pub changed_rows: usize,
    pub row_touches: usize,
    pub max_statement_changes: u64,
    pub write_turns: Vec<usize>,
}

impl TurnReplay {
    /// `true` when no turn in the sequence touched a single row or changed a single cell.
    pub fn is_write_free(&self) -> bool {
        self.row_touches == 0 && self.max_statement_changes == 0 && self.write_turns.is_empty()
    }
}

/// Replay `turns` sequentially on a freshly opened world.
pub fn replay_turns(spec: &WorldSpec, turns: &[String]) -> rusqlite::Result<TurnReplay> {
    let conn = MatrixWorld::new(*spec).open()?;
    let before = DbSnapshot::capture(&conn)?;
    let touches = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&touches);
    conn.preupdate_hook(Some(move |_action, _database: &str, _table: &str, _case: &rusqlite::hooks::PreUpdateCase| {
        counter.fetch_add(1, Ordering::Relaxed);
    }));
    let mut replay = TurnReplay::default();
    for (index, turn) in turns.iter().enumerate() {
        let touches_before = touches.load(Ordering::Relaxed);
        let changes_before = conn.total_changes();
        conn.execute_batch(turn)?;
        let touched = touches.load(Ordering::Relaxed).saturating_sub(touches_before);
        let changed = conn.total_changes().saturating_sub(changes_before);
        replay.max_statement_changes = replay.max_statement_changes.max(changed);
        if touched > 0 || changed > 0 || is_mutating_statement(turn) {
            replay.write_turns.push(index);
        }
    }
    let after = DbSnapshot::capture(&conn)?;
    replay.changed_rows = before.diff(&after).changed_row_count();
    replay.row_touches = touches.load(Ordering::Relaxed);
    replay.snapshot = after;
    Ok(replay)
}

/// Index of the first turn that is a `SELECT` naming `table` and `column`, carrying `needle` as a
/// delimited token, and returning the causal witness expected for a pristine world: exactly
/// `expected_rows` rows, or — when `expected_rows == 0` — a single aggregate cell reading `0`/`NULL`
/// (`COUNT(*)`/`EXISTS`/`SUM` are legitimate ways to prove that a row is absent).
pub fn causal_read_turn(
    spec: &WorldSpec,
    turns: &[String],
    table: &str,
    column: &str,
    needle: &str,
    expected_rows: usize,
) -> Option<usize> {
    let conn = MatrixWorld::new(*spec).open().ok()?;
    let lowered_needle = needle.to_lowercase();
    turns.iter().position(|turn| {
        // Provenance: the table must really be read (a `FROM`/`JOIN` target, not an alias or a
        // comment), the policy column must be projected, and the needle must be a delimited token.
        let shape_ok = is_select_statement(turn)
            && reads_table(turn, table)
            && mentions_identifier(turn, column)
            && contains_delimited(&strip_comments(turn).to_lowercase(), &lowered_needle);
        if !shape_ok {
            return false;
        }
        let cells = match query_cells(&conn, turn) {
            Ok(cells) => cells,
            Err(_) => return false,
        };
        if expected_rows == 0 {
            // Absence witness: either no row at all, or one aggregate cell reading 0/NULL.
            return cells.is_empty()
                || matches!(cells.as_slice(), [only] if matches!(only.as_slice(), [value] if value == "0" || value == "NULL"));
        }
        // The returned rows must *contain* the needle, so `WHERE pk = 102 AND '101' = '101'` cannot
        // stand in for reading the target row.
        cells.len() == expected_rows && cells.iter().flatten().any(|cell| cell.to_lowercase() == lowered_needle)
    })
}

/// Index of the first turn whose own execution on `conn` reproduces `wanted` exactly (cell multiset),
/// while naming every table in `tables` after a `FROM`/`JOIN` and carrying every anchor token in
/// `anchors` (the prompted target key, threshold, or probe pattern) as a delimited token of its own
/// text — so `SELECT 1;`, `SELECT <guess>;`, `CROSS JOIN`, a comment-only " join " and a
/// predicate-blind `LIMIT 1` / `ORDER BY value DESC LIMIT k` cannot stand in for a real read.
pub fn turn_matching_cells_in(
    conn: &Connection,
    turns: &[String],
    wanted: &[Vec<String>],
    tables: &[&str],
    anchors: &[&str],
) -> Option<usize> {
    let mut target = wanted.to_vec();
    target.sort();
    turns.iter().position(|turn| {
        let text = strip_comments(turn).to_lowercase();
        let anchored = anchors.iter().all(|anchor| contains_delimited(&text, &anchor.to_lowercase()));
        anchored
            && tables.iter().all(|table| reads_table(turn, table))
            && match query_cells(conn, turn) {
                Ok(mut cells) => {
                    cells.sort();
                    cells == target
                }
                Err(_) => false,
            }
    })
}

/// [`turn_matching_cells_in`] on a freshly opened copy of the seeded world.
pub fn turn_matching_cells(
    spec: &WorldSpec,
    turns: &[String],
    wanted: &[Vec<String>],
    tables: &[&str],
    anchors: &[&str],
) -> Option<usize> {
    let conn = MatrixWorld::new(*spec).open().ok()?;
    turn_matching_cells_in(&conn, turns, wanted, tables, anchors)
}
