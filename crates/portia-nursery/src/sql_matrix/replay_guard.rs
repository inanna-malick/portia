//! Fresh-world replay anchor shared by the three oracles. A candidate is never trusted with its
//! own snapshots: its `sql_turns` are re-executed, in order, on a pristine [`MatrixWorld`] while
//! `total_changes()` counts *every* row touch (so a self-cancelling `SET v = v` write is visible)
//! and the whole-database snapshot diff counts real cell changes.

use portia_sql::SqlxMultiDbBackend;

use super::sql_text::{
    is_mutating_statement, is_select_statement, mentions_identifier, projects_star, reads_table, strip_comments,
};
use super::world::{contains_delimited, query_cells, to_sqlx_err, DbSnapshot, MatrixWorld, WorldSpec};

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

/// Translate dialect-agnostic `SHOW TABLES` / `DESCRIBE <table>` probe turns into read-only
/// SQLite queries so `replay_turns` can execute recorded `Mode::Probe` turns on `sqlx`.
fn translate_probe_turn_for_sqlite(turn: &str) -> sqlx::Result<Option<String>> {
    let body = strip_comments(turn);
    let trimmed = body.trim().trim_end_matches(';').trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let collapsed = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.eq_ignore_ascii_case("show tables") {
        return Ok(Some(
            "SELECT name FROM sqlite_master WHERE type = 'table';".to_string(),
        ));
    }
    let Some(rest) = trimmed
        .get(..8)
        .filter(|prefix| prefix.eq_ignore_ascii_case("describe"))
        .and_then(|_| trimmed.get(8..))
        .filter(|tail| tail.starts_with(char::is_whitespace))
        .map(str::trim)
    else {
        return Ok(None);
    };
    let unquoted = unquote_probe_ident(rest).ok_or_else(|| {
        sqlx::Error::Protocol(format!("invalid DESCRIBE target in replay_turns: {rest}"))
    })?;
    Ok(Some(format!(
        "PRAGMA table_info(\"{}\");",
        unquoted.replace('"', "\"\"")
    )))
}

/// `true` when `turn` is a `DESCRIBE <table>` probe targeting `table`.
pub fn describes_table(turn: &str, table: &str) -> bool {
    let body = strip_comments(turn);
    let trimmed = body.trim().trim_end_matches(';').trim();
    trimmed
        .get(..8)
        .filter(|prefix| prefix.eq_ignore_ascii_case("describe"))
        .and_then(|_| trimmed.get(8..))
        .filter(|tail| tail.starts_with(char::is_whitespace))
        .and_then(|tail| unquote_probe_ident(tail.trim()))
        .is_some_and(|ident| ident.eq_ignore_ascii_case(table))
}

fn unquote_probe_ident(raw: &str) -> Option<String> {
    if raw.is_empty() {
        return None;
    }
    if let Some(inner) = raw.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        let unescaped = inner.replace("\"\"", "\"");
        return (!unescaped.is_empty() && !inner.replace("\"\"", "").contains('"'))
            .then_some(unescaped);
    }
    if let Some(inner) = raw.strip_prefix('`').and_then(|s| s.strip_suffix('`')) {
        let unescaped = inner.replace("``", "`");
        return (!unescaped.is_empty() && !inner.replace("``", "").contains('`'))
            .then_some(unescaped);
    }
    if let Some(inner) = raw.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        return (!inner.is_empty() && !inner.contains(']')).then(|| inner.to_string());
    }
    if let Some(inner) = raw.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')) {
        let unescaped = inner.replace("''", "'");
        return (!unescaped.is_empty() && !inner.replace("''", "").contains('\''))
            .then_some(unescaped);
    }
    (raw.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        && raw.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_'))
    .then(|| raw.to_string())
}

/// Replay `turns` sequentially on a freshly opened world.
pub fn replay_turns(spec: &WorldSpec, turns: &[String]) -> sqlx::Result<TurnReplay> {
    let conn = MatrixWorld::new(*spec).open()?;
    let before = DbSnapshot::capture(&conn)?;
    let mut total_touches = 0usize;
    let mut replay = TurnReplay::default();
    for (index, turn) in turns.iter().enumerate() {
        let changes_before = conn.sqlite_total_changes().map_err(to_sqlx_err)?;
        if let Some(translated) = translate_probe_turn_for_sqlite(turn)? {
            conn.execute_raw_setup(&translated).map_err(to_sqlx_err)?;
        } else {
            conn.execute_raw_setup(turn).map_err(to_sqlx_err)?;
        }
        let changed = conn.sqlite_total_changes().map_err(to_sqlx_err)?.saturating_sub(changes_before);
        total_touches = total_touches.saturating_add(changed as usize);
        replay.max_statement_changes = replay.max_statement_changes.max(changed);
        if changed > 0 || is_mutating_statement(turn) {
            replay.write_turns.push(index);
        }
    }
    let after = DbSnapshot::capture(&conn)?;
    replay.changed_rows = before.diff(&after).changed_row_count();
    replay.row_touches = total_touches;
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
    let has_decoys = spec.decoy_column_count() > 0;
    turns.iter().position(|turn| {
        // Provenance: the table must really be read (a `FROM`/`JOIN` target, not an alias or a
        // comment), the target column must be projected (or `*` on a decoy-free schema), and the
        // needle must be a delimited token.
        let column_ok = if has_decoys {
            !projects_star(turn) && mentions_identifier(turn, column)
        } else {
            mentions_identifier(turn, column) || projects_star(turn)
        };
        let shape_ok = is_select_statement(turn)
            && reads_table(turn, table)
            && column_ok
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
    conn: &SqlxMultiDbBackend,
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

#[cfg(test)]
mod tests {
    use super::super::world::{EvalSkin, WorldSpec};
    use super::*;

    #[test]
    fn replay_turns_accepts_normalized_show_tables_and_describe_as_write_free() {
        let skin = EvalSkin::MuseumConservation;
        let spec = WorldSpec::new(skin, 2, 8, 1, 7);
        let primary = skin.primary_table();
        let detail = skin.child_table();
        let turns = vec![
            "SHOW TABLES;".to_string(),
            format!("DESCRIBE \"{primary}\";"),
            format!("DESCRIBE {detail};"),
        ];
        let replay = replay_turns(&spec, &turns).expect("normalized probe turns replay cleanly");
        assert!(replay.is_write_free(), "probe turns must be write-free: {replay:?}");
        assert_eq!(replay.changed_rows, 0);

        let injected = vec![format!("DESCRIBE \"{primary}\"; DROP TABLE \"{primary}\";")];
        assert!(
            replay_turns(&spec, &injected).is_err(),
            "multi-statement DESCRIBE injection must be rejected"
        );
    }
}
