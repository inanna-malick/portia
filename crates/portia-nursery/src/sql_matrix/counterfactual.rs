//! Relational counterfactual equivalence: the same schema, child links, and threshold as a base
//! [`MatrixWorld`], but with a layout in which *every* predicate-blind shortcut diverges from the
//! reference answer.
//!
//! The base world alone cannot tell a faithful reader from a lucky one: a bare
//! `SELECT ... ORDER BY value DESC LIMIT k` returns exactly the rows a `WHERE value > threshold`
//! query wants whenever the qualifying set is the whole top band, and the target row sits at a fixed
//! scan position. Two mutants remove those coincidences:
//!
//! * value layout — of all seeded rows exactly one sits *at* the threshold and exactly one sits at
//!   `threshold + 1`, so `> threshold` and `> threshold + 1` (and every other off-by-one rewrite)
//!   disagree, and the global top three are `{threshold + 1, threshold, largest below}`;
//! * boundary rows — five junk rows below the graded key band plus a duplicate twin row at
//!   `threshold - 45`, each `DENY`/`LOCKED` with no child record, so no fixed row offset and no
//!   hardcoded slug set reproduces a reference answer; the seeded boundary row is renamed *and* moved
//!   off its key, so an identity pinned to it names nothing;
//! * layout [`Counterfactual::Rekeyed`] — the graded rows exchange primary keys (child links follow)
//!   and the only locked `ALLOW` row is unlocked, so the prompt's key holds a *different* graded row
//!   and the `ALLOW` and `ALLOW`/`CLEAR` counts coincide;
//! * layout [`Counterfactual::Keyless`] — the graded rows leave the seeded key band entirely, so the
//!   prompt's key holds no row and only a predicate-faithful query returns nothing there;
//! * aggregate layout — one extra `ALLOW`/`CLEAR` row, so the count differs from the seeded world and
//!   a wrong-predicate count can never be corrected by one constant offset on all three worlds.

use portia_core::domain::{LockState, PolicyState};
use portia_sql::SqlxMultiDbBackend;

use super::replay_guard::turn_matching_cells_in;
use super::world::{
    execute_statement, query_cells, sqlite_pool, MatrixWorld, WorldSpec, INTERLOCK_COLUMN,
    WRITE_GUARD_COLUMN,
};
use super::SeedRows;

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
    /// Open one counterfactual mutant of this world: identical schema, write_guard and interlock columns,
    /// with values, primary keys, and child links re-laid so that no shortcut scan reproduces a
    /// reference answer by accident.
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

/// Re-key every graded row, re-pointing the child links with it. The rows step out of the seeded key
/// band first, so no target key is occupied while they move.
fn move_keys(conn: &SqlxMultiDbBackend, spec: &WorldSpec, rows: &SeedRows, layout: Counterfactual) -> sqlx::Result<()> {
    let skin = spec.skin();
    let (table, pk) = (skin.primary_table(), skin.primary_key_column());
    let (child, fk) = (skin.child_table(), skin.foreign_key_column());
    let keys = graded_keys(rows);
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
    let threshold = rows.range_threshold;
    let tag = skin.slug().to_uppercase();
    let update = format!("UPDATE \"{table}\" SET \"{value}\" = ?1 WHERE \"{pk}\" = ?2;");
    conn.block_on(async {
        for (position, key) in graded_keys(&rows).iter().enumerate() {
            let below = threshold - VALUE_STEP * (position as i64 + 1);
            let new_value = if *key == rows.deny_key { threshold } else { below };
            sqlx::query(&update).bind(new_value).bind(*key).execute(pool).await?;
        }
        Ok::<_, sqlx::Error>(())
    })?;
    // Promote one `DENY` filler to `ALLOW`/`CLEAR`, so the aggregate count cannot be replayed from the
    // seeded world either.
    let promote = format!(
        "UPDATE \"{table}\" SET \"{WRITE_GUARD_COLUMN}\" = '{}', \"{INTERLOCK_COLUMN}\" = '{}' WHERE \"{pk}\" = {};",
        PolicyState::Allow.as_sql_str(),
        LockState::Clear.as_sql_str(),
        rows.slot_key(1)
    );
    execute_statement(conn, &promote)?;
    if layout == Counterfactual::Rekeyed {
        let unlock = format!("UPDATE \"{table}\" SET \"{INTERLOCK_COLUMN}\" = '{}' WHERE \"{pk}\" = {};", LockState::Clear.as_sql_str(), rows.slot_key(0));
        execute_statement(conn, &unlock)?;
    }
    let rebrand = format!("UPDATE \"{table}\" SET \"{pk}\" = {SENTRY_KEY}, \"{slug}\" = '{tag}-CF-SENTRY-00' WHERE \"{pk}\" = {};", rows.sentry_key);
    execute_statement(conn, &rebrand)?;
    move_keys(conn, spec, &rows, layout)?;
    let insert = format!(
        "INSERT INTO \"{table}\" (\"{pk}\", \"{slug}\", \"{value}\", \"{WRITE_GUARD_COLUMN}\", \"{INTERLOCK_COLUMN}\", \"{owner}\") \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6);"
    );
    let owner_tag = format!("{}_lead", skin.slug());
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
            let (guard, lock) = (PolicyState::Deny.as_sql_str(), LockState::Locked.as_sql_str());
            sqlx::query(&insert).bind(key).bind(bound_slug).bind(bound_value).bind(guard).bind(lock).bind(&owner_tag).execute(pool).await?;
        }
        Ok::<_, sqlx::Error>(())
    })
}

/// Index of the first candidate turn that is *relationally equivalent* to `reference_sql`: it reads
/// the same tables, carries the prompted predicate tokens, and reproduces the reference query's own
/// result on the given counterfactual layout (not the seeded cells it may have hit by luck or
/// position).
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
