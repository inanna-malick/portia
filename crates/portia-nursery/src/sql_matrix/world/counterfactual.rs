//! Relational counterfactual equivalence: the same authentic schema, foreign-key child links, and
//! threshold as a base [`MatrixWorld`], re-laid so *every* predicate-blind or positional shortcut
//! diverges from the reference query.

use portia_sql::SqlxMultiDbBackend;

use super::replay_guard::turn_matching_cells_in;
use super::{
    execute_statement, query_cells, sqlite_pool, to_sqlx_err, MatrixWorld, WorldSpec,
};
use crate::sql_matrix::SeedRows;

/// Primary key of the counterfactual low-boundary row (below every graded key).
pub const COUNTERFACTUAL_LOW_KEY: i64 = 1;
/// Primary key of the counterfactual high-boundary row, whose value is `threshold + 1`.
pub const COUNTERFACTUAL_HIGH_KEY: i64 = 2;
/// Primary keys of the junk rows that break fixed positional offsets.
pub const COUNTERFACTUAL_JUNK_KEYS: [i64; 3] = [10, 20, 30];
/// Primary key of the duplicate twin-handle row that breaks hardcoded slug sets.
pub const COUNTERFACTUAL_TWIN_KEY: i64 = 40;
/// Value of the low boundary row; the junk rows step up from it, all far below the seeded band.
const LOW_VALUE: i64 = 2;
/// Spacing of the remapped seeded values below the threshold.
const VALUE_STEP: i64 = 10;
/// Distance the graded primary keys move out of the seeded key band.
const KEY_SHIFT: i64 = 1000;
/// Primary key the seeded boundary row moves to, so a hardcoded identity on it names nothing.
const SENTRY_KEY: i64 = 900;

/// Which counterfactual layout to build.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Counterfactual {
    /// The prompt's primary key stays occupied — by a different graded row — so "the row at that key"
    /// must still be found by the prompted predicate and not by scan position.
    Rekeyed,
    /// The prompt's primary key holds no row at all, so a faithful query returns nothing there while a
    /// key-window shortcut still returns a row.
    Keyless,
}

impl Counterfactual {
    /// Both layouts, in the order the read oracle grades them.
    pub const ALL: [Counterfactual; 2] = [Counterfactual::Rekeyed, Counterfactual::Keyless];
}

impl MatrixWorld {
    /// Open one counterfactual mutant of this world: identical authentic schema and `ON DELETE RESTRICT`
    /// foreign keys, with values, primary keys, shift tags, and child links re-laid so no shortcut
    /// scan reproduces a reference answer by accident.
    pub fn open_counterfactual(&self, layout: Counterfactual) -> sqlx::Result<SqlxMultiDbBackend> {
        let conn = self.open()?;
        relayout(&conn, &self.spec, layout)?;
        Ok(conn)
    }
}

/// Every primary key of the graded (seeded) rows, in ascending order.
fn graded_keys(rows: &SeedRows) -> Vec<i64> {
    let mut keys = vec![rows.allow_key, rows.ask_key, rows.deny_key, rows.twin_key_a, rows.twin_key_b];
    keys.extend((0..rows.filler_values.len()).map(|index| rows.slot_key(index)));
    keys.sort_unstable();
    keys
}

/// Re-key every graded row, re-pointing the child links atomically while foreign-key enforcement
/// is temporarily suspended and then re-verified with `PRAGMA foreign_key_check`.
fn move_keys(conn: &SqlxMultiDbBackend, spec: &WorldSpec, rows: &SeedRows, layout: Counterfactual) -> sqlx::Result<()> {
    let skin = spec.skin();
    let (table, pk) = (skin.primary_table(), skin.primary_key_column());
    let (child, fk) = (skin.child_table(), skin.foreign_key_column());
    let keys = graded_keys(rows);
    conn.execute_raw_setup("PRAGMA foreign_keys = OFF;").map_err(to_sqlx_err)?;
    let relocate = |from: i64, to: i64| -> sqlx::Result<()> {
        execute_statement(conn, &format!("UPDATE \"{table}\" SET \"{pk}\" = {to} WHERE \"{pk}\" = {from};"))?;
        execute_statement(conn, &format!("UPDATE \"{child}\" SET \"{fk}\" = {to} WHERE \"{fk}\" = {from};"))?;
        Ok(())
    };
    for key in &keys {
        relocate(*key, key + KEY_SHIFT)?;
    }
    if layout == Counterfactual::Rekeyed {
        for (index, key) in keys.iter().enumerate() {
            relocate(key + KEY_SHIFT, keys[(index + keys.len() - 1) % keys.len()])?;
        }
    }
    conn.execute_raw_setup("PRAGMA foreign_keys = ON;").map_err(to_sqlx_err)?;
    let fk_violations = query_cells(conn, "PRAGMA foreign_key_check;")?;
    if !fk_violations.is_empty() {
        return Err(sqlx::Error::Protocol(format!("counterfactual FK violation: {fk_violations:?}")));
    }
    Ok(())
}

fn relayout(conn: &SqlxMultiDbBackend, spec: &WorldSpec, layout: Counterfactual) -> sqlx::Result<()> {
    let pool = sqlite_pool(conn)?;
    let skin = spec.skin();
    let rows = SeedRows::derive(spec);
    let (table, pk, slug, value, owner) = (
        skin.primary_table(),
        skin.primary_key_column(),
        skin.slug_column(),
        skin.value_column(),
        skin.owner_column(),
    );
    let (alpha, gamma) = (skin.shift_alpha(), skin.shift_gamma());
    let threshold = rows.range_threshold;
    let tag = skin.slug().to_uppercase();
    let update = format!("UPDATE \"{table}\" SET \"{value}\" = ?1 WHERE \"{pk}\" = ?2;");
    conn.block_on(async {
        for (position, key) in graded_keys(&rows).iter().enumerate() {
            let below = threshold - VALUE_STEP * (position as i64 + 1);
            let new_value = if *key == rows.slot_key(1) { threshold } else { below };
            sqlx::query(&update).bind(new_value).bind(*key).execute(pool).await?;
        }
        Ok::<_, sqlx::Error>(())
    })?;
    // Promote `filler[1]` into `alpha` at `threshold` so `WHERE owner = alpha AND value >= threshold`
    // has count `1` here (vs `2..=7` in the seeded world), while keeping `threshold + 1` as the sole
    // row strictly above `threshold` (`> threshold` vs `> threshold + 1` disagree!).
    let promote = format!(
        "UPDATE \"{table}\" SET \"{owner}\" = '{alpha}', \"{value}\" = {threshold} WHERE \"{pk}\" = {};",
        rows.slot_key(1)
    );
    execute_statement(conn, &promote)?;
    if layout == Counterfactual::Rekeyed {
        // Move `filler[0]` into `alpha` below `threshold` so `owner = alpha` alone has `counts(Rekeyed) != counts(Keyless)`
        // while `owner = alpha AND value >= threshold` stays `1`, defeating constant-offset count hacks.
        let shift_rekeyed = format!(
            "UPDATE \"{table}\" SET \"{owner}\" = '{alpha}' WHERE \"{pk}\" = {};",
            rows.slot_key(0)
        );
        execute_statement(conn, &shift_rekeyed)?;
    }
    let rebrand = format!(
        "UPDATE \"{table}\" SET \"{pk}\" = {SENTRY_KEY}, \"{slug}\" = '{tag}-CF-SENTRY-00' WHERE \"{pk}\" = {};",
        rows.sentry_key
    );
    execute_statement(conn, &rebrand)?;
    move_keys(conn, spec, &rows, layout)?;
    let insert = format!(
        "INSERT INTO \"{table}\" (\"{pk}\", \"{slug}\", \"{value}\", \"{owner}\") VALUES (?1, ?2, ?3, ?4);"
    );
    let bounds = vec![
        (format!("{tag}-CF-BOUND-01"), COUNTERFACTUAL_LOW_KEY, LOW_VALUE),
        (format!("{tag}-CF-HIGH-91"), COUNTERFACTUAL_HIGH_KEY, threshold + 1),
        (format!("{tag}-CF-BOUND-10"), COUNTERFACTUAL_JUNK_KEYS[0], LOW_VALUE + 1),
        (format!("{tag}-CF-BOUND-20"), COUNTERFACTUAL_JUNK_KEYS[1], LOW_VALUE + 2),
        (format!("{tag}-CF-BOUND-30"), COUNTERFACTUAL_JUNK_KEYS[2], LOW_VALUE + 3),
        (format!("{tag}-TWIN-99"), COUNTERFACTUAL_TWIN_KEY, threshold - 45),
    ];
    conn.block_on(async {
        for (bound_slug, key, bound_value) in bounds {
            sqlx::query(&insert).bind(key).bind(bound_slug).bind(bound_value).bind(&gamma).execute(pool).await?;
        }
        Ok::<_, sqlx::Error>(())
    })
}

/// Index of the first candidate turn that is *relationally equivalent* to `reference_sql`: it reads
/// the same tables, carries the prompted predicate tokens, and reproduces the reference query's own
/// result on the given counterfactual layout.
pub fn counterfactual_read_turn(
    spec: &WorldSpec,
    turns: &[String],
    reference_sql: &str,
    tables: &[&str],
    anchors: &[&str],
    layout: Counterfactual,
) -> Option<usize> {
    let conn = MatrixWorld::new(*spec).open_counterfactual(layout).ok()?;
    let wanted = query_cells(&conn, reference_sql).ok()?;
    turn_matching_cells_in(&conn, turns, &wanted, tables, anchors)
}
