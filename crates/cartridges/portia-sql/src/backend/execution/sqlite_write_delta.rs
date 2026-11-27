//! SQLite transactional write-delta tracking via
//! sqlx’s SQLite update hook + `SAVEPOINT` pre/post row-slice comparison
//! (plus `TEMP TRIGGER` coverage for `WITHOUT ROWID` tables and `sqlite_sequence` tracking).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use sqlx::sqlite::{SqliteOperation, SqliteRow, UpdateHookResult};
use sqlx::{Row, SqliteConnection, TypeInfo, ValueRef};

use super::write_error::GuardedWriteError;
use super::write_tx::{reject_view, verify_resolved_target, WriteTxArgs};
use crate::backend::{SqlDialectKind, SqliteWriteEpochDelta};
use crate::engine::QualifiedTableRef;

#[derive(Debug)]
struct RowidOpTrace {
    first_op: SqliteOperation,
    last_op: SqliteOperation,
}

impl RowidOpTrace {
    fn is_net_inserted(&self) -> bool {
        self.first_op == SqliteOperation::Insert && self.last_op != SqliteOperation::Delete
    }

    fn is_net_deleted(&self) -> bool {
        self.first_op != SqliteOperation::Insert && self.last_op == SqliteOperation::Delete
    }

    fn needs_cell_comparison(&self) -> bool {
        self.first_op != SqliteOperation::Insert && self.last_op != SqliteOperation::Delete
    }
}

// This is an in-memory observation budget. Large writes still commit and compare inside SQLite.
const ROWID_SAMPLE_SIZE: usize = 256;

#[derive(Default)]
struct HookCollector {
    total_ops: usize,
    sampled_all_rows: bool,
    tables: BTreeSet<(String, String)>,
    ignored_logs: BTreeSet<String>,
    touched: BTreeMap<(String, String, i64), RowidOpTrace>,
}

impl HookCollector {
    fn record(&mut self, update: UpdateHookResult<'_>) {
        if update.table.starts_with("sqlite_")
            || (update.database == "temp" && self.ignored_logs.contains(update.table))
        {
            return;
        }
        self.total_ops += 1;
        self.tables
            .insert((update.database.to_owned(), update.table.to_owned()));
        if !self.sampled_all_rows {
            return;
        }
        let key = (
            update.database.to_owned(),
            update.table.to_owned(),
            update.rowid,
        );
        if let Some(existing) = self.touched.get_mut(&key) {
            existing.last_op = update.operation;
        } else if self.touched.len() == ROWID_SAMPLE_SIZE {
            self.sampled_all_rows = false;
        } else {
            self.touched.insert(
                key,
                RowidOpTrace {
                    first_op: update.operation.clone(),
                    last_op: update.operation,
                },
            );
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SqliteCellExact {
    Null,
    Int(i64),
    RealBits(u64),
    Text(String),
    Blob(Vec<u8>),
}

fn decode_exact_sqlite_row(
    row: &SqliteRow,
) -> Result<(i64, Vec<SqliteCellExact>), GuardedWriteError> {
    let rowid: i64 = row.try_get(0)?;
    let ncols = row.columns().len();
    let mut cells = Vec::with_capacity(ncols.saturating_sub(1));
    for idx in 1..ncols {
        let raw = row.try_get_raw(idx)?;
        if raw.is_null() {
            cells.push(SqliteCellExact::Null);
            continue;
        }
        match raw.type_info().name() {
            "INTEGER" => cells.push(SqliteCellExact::Int(row.try_get::<i64, _>(idx)?)),
            "REAL" => {
                let v: f64 = row.try_get(idx)?;
                let canon_bits = if v == 0.0 {
                    0.0f64.to_bits()
                } else {
                    v.to_bits()
                };
                cells.push(SqliteCellExact::RealBits(canon_bits));
            }
            "TEXT" => cells.push(SqliteCellExact::Text(row.try_get::<String, _>(idx)?)),
            "BLOB" => cells.push(SqliteCellExact::Blob(row.try_get::<Vec<u8>, _>(idx)?)),
            _ => {
                if let Ok(b) = row.try_get::<Vec<u8>, _>(idx) {
                    cells.push(SqliteCellExact::Blob(b));
                } else {
                    cells.push(SqliteCellExact::Text(row.try_get::<String, _>(idx)?));
                }
            }
        }
    }
    Ok((rowid, cells))
}

async fn fetch_rowid_slices(
    conn: &mut SqliteConnection,
    schema: &str,
    table: &str,
    physical_id: &str,
    rowids: &[i64],
) -> Result<BTreeMap<i64, Vec<SqliteCellExact>>, GuardedWriteError> {
    if rowids.is_empty() {
        return Ok(BTreeMap::new());
    }
    let q_sch = SqlDialectKind::Sqlite.quote_ident(schema);
    let q_tbl = SqlDialectKind::Sqlite.quote_ident(table);
    let id_list = rowids
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let id = SqlDialectKind::Sqlite.quote_ident(physical_id);
    let sql = format!("SELECT {id}, * FROM {q_sch}.{q_tbl} WHERE {id} IN ({id_list})");
    let rows = sqlx::query(&sql).fetch_all(&mut *conn).await?;
    let mut out = BTreeMap::new();
    for r in rows {
        let (rid, cells) = decode_exact_sqlite_row(&r)?;
        out.insert(rid, cells);
    }
    Ok(out)
}

/// Record OLD and NEW row images in a connection-local SQLite temp table. This handles
/// WITHOUT ROWID tables, fully shadowed rowids, and writes too large for the small rowid
/// sample. Only touched rows go through the temp store. Opposite images cancel, even if
/// user triggers update a row several times. The outer transaction also owns the temp DDL.
struct RowJournal {
    log: String,
    key: Vec<String>,
}

impl RowJournal {
    async fn install(
        conn: &mut SqliteConnection,
        schema: &str,
        table: &str,
        without_rowid: bool,
    ) -> Result<Self, GuardedWriteError> {
        let quote = |name: &str| SqlDialectKind::Sqlite.quote_ident(name);
        let mut columns = table_columns(conn, schema, table).await?;
        if !without_rowid {
            if let Some(id) = physical_rowid(&columns) {
                columns.push(id.to_owned());
            }
        }
        let log: String = sqlx::query_scalar("SELECT '_portia_delta_' || hex(randomblob(16))")
            .fetch_one(&mut *conn)
            .await?;
        let key: Vec<_> = (0..columns.len()).map(|i| format!("c{i}")).collect();
        let source = format!("{}.{}", quote(schema), quote(table));
        let old = columns
            .iter()
            .map(|col| format!("OLD.{}", quote(col)))
            .collect::<Vec<_>>()
            .join(",");
        let new = columns
            .iter()
            .map(|col| format!("NEW.{}", quote(col)))
            .collect::<Vec<_>>()
            .join(",");
        let ddl = format!(
            "CREATE TEMP TABLE {log} (direction INTEGER, {});
             CREATE TEMP TRIGGER {log}_i AFTER INSERT ON {source} BEGIN
                 INSERT INTO {log} VALUES (1,{new}); END;
             CREATE TEMP TRIGGER {log}_d AFTER DELETE ON {source} BEGIN
                 INSERT INTO {log} VALUES (-1,{old}); END;
             CREATE TEMP TRIGGER {log}_u AFTER UPDATE ON {source} BEGIN
                 INSERT INTO {log} VALUES (-1,{old}), (1,{new}); END;",
            key.join(",")
        );
        sqlx::raw_sql(&ddl).execute(&mut *conn).await?;
        Ok(Self { log, key })
    }

    async fn finish(self, conn: &mut SqliteConnection) -> Result<(i64, bool), GuardedWriteError> {
        // SQLite groups equal integers and reals together. Tag integers and text separately
        // so a storage-class change is observable, preserving original real and blob values.
        let group = self
            .key
            .iter()
            .map(|col| {
                format!(
                    "CASE typeof({col}) WHEN 'integer' THEN 'i' || {col}
             WHEN 'text' THEN 't' || {col} ELSE {col} END COLLATE BINARY"
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        let log = self.log;
        let summary = sqlx::query_as(&format!(
            "SELECT (SELECT COUNT(*) FROM temp.{log}), EXISTS(
             SELECT 1 FROM temp.{log} GROUP BY {group} HAVING SUM(direction) != 0)"
        ))
        .fetch_one(&mut *conn)
        .await?;
        sqlx::raw_sql(&format!(
            "DROP TRIGGER temp.{log}_u; DROP TRIGGER temp.{log}_d;
             DROP TRIGGER temp.{log}_i; DROP TABLE temp.{log};"
        ))
        .execute(&mut *conn)
        .await?;
        Ok(summary)
    }
}

async fn table_columns(
    conn: &mut SqliteConnection,
    schema: &str,
    table: &str,
) -> Result<Vec<String>, sqlx::Error> {
    sqlx::query_scalar("SELECT name FROM pragma_table_xinfo(?, ?) WHERE hidden != 1 ORDER BY cid")
        .bind(table)
        .bind(schema)
        .fetch_all(&mut *conn)
        .await
}

fn physical_rowid(columns: &[String]) -> Option<&'static str> {
    ["rowid", "_rowid_", "oid"]
        .into_iter()
        .find(|alias| !columns.iter().any(|col| col.eq_ignore_ascii_case(alias)))
}

async fn sample_sqlite_sequences(
    conn: &mut SqliteConnection,
) -> Result<BTreeMap<String, i64>, GuardedWriteError> {
    let exists: i64 = sqlx::query_scalar(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'sqlite_sequence')",
    )
    .fetch_one(&mut *conn)
    .await?;
    if exists == 0 {
        return Ok(BTreeMap::new());
    }
    let rows: Vec<(String, i64)> =
        sqlx::query_as("SELECT name, seq FROM sqlite_sequence ORDER BY name")
            .fetch_all(&mut *conn)
            .await?;
    Ok(rows.into_iter().collect())
}

async fn execute_with_rowid_hook(
    conn: &mut SqliteConnection,
    sql: &str,
    ignored_logs: BTreeSet<String>,
) -> Result<(u64, HookCollector), GuardedWriteError> {
    let collector = Arc::new(Mutex::new(HookCollector {
        ignored_logs,
        sampled_all_rows: true,
        ..Default::default()
    }));
    let hook = Arc::clone(&collector);
    conn.lock_handle().await?.set_update_hook(move |update| {
        hook.lock()
            .expect("SQLite update hook is the only writer")
            .record(update);
    });
    let result = sqlx::query(sql).execute(&mut *conn).await;
    conn.lock_handle().await?.remove_update_hook();
    let collector = Arc::into_inner(collector)
        .expect("SQLite released the update hook")
        .into_inner()
        .expect("SQLite update hook finished");
    Ok((result?.rows_affected(), collector))
}

fn to_qualified_sqlite_ref(schema: &str, table: &str) -> QualifiedTableRef {
    QualifiedTableRef {
        schema: (!schema.eq_ignore_ascii_case("main") && !schema.is_empty())
            .then(|| schema.to_string()),
        table: table.to_string(),
    }
}

pub(crate) async fn execute_sqlite_write_with_delta(
    conn: &mut SqliteConnection,
    args: &WriteTxArgs<'_>,
) -> Result<(usize, BTreeSet<QualifiedTableRef>, SqliteWriteEpochDelta), GuardedWriteError> {
    let resolved = verify_resolved_target(SqlDialectKind::Sqlite, "main", args)?;
    // SQLite searches temp, main, then attached databases for an unqualified name.
    let kind: Option<String> = sqlx::query_scalar(
        "SELECT t.type FROM pragma_table_list t JOIN pragma_database_list d ON d.name=t.schema
         WHERE t.name=? COLLATE NOCASE AND (? IS NULL OR t.schema=? COLLATE NOCASE)
         ORDER BY CASE t.schema WHEN 'temp' THEN -1 ELSE d.seq END LIMIT 1",
    )
    .bind(&args.stmt_ref.table)
    .bind(&args.stmt_ref.schema)
    .bind(&args.stmt_ref.schema)
    .fetch_optional(&mut *conn)
    .await?;
    reject_view(kind.as_deref() == Some("view"), &resolved)?;

    let seq_before = sample_sqlite_sequences(&mut *conn).await?;

    sqlx::raw_sql("SAVEPOINT _portia_write_probe;")
        .execute(&mut *conn)
        .await?;
    let t0: i64 = sqlx::query_scalar("SELECT total_changes()")
        .fetch_one(&mut *conn)
        .await?;
    let (drv_affected, probe_hook) =
        execute_with_rowid_hook(&mut *conn, args.sql, BTreeSet::new()).await?;
    let t1: i64 = sqlx::query_scalar("SELECT total_changes()")
        .fetch_one(&mut *conn)
        .await?;
    let probe_tc_delta = usize::try_from(t1.saturating_sub(t0)).unwrap_or(usize::MAX);
    let probe_affected = usize::try_from(drv_affected)
        .unwrap_or(usize::MAX)
        .max(probe_tc_delta);

    let has_without_rowid_ops = probe_tc_delta > probe_hook.total_ops;
    let needs_rowid_cell_cmp = !probe_hook.sampled_all_rows
        || probe_hook
            .touched
            .values()
            .any(|trace| trace.needs_cell_comparison());

    if !has_without_rowid_ops && !needs_rowid_cell_cmp {
        sqlx::raw_sql("RELEASE SAVEPOINT _portia_write_probe;")
            .execute(&mut *conn)
            .await?;
        let seq_after = sample_sqlite_sequences(&mut *conn).await?;
        let mut mutated_tables = BTreeSet::new();
        let mut net_changed_tables = BTreeSet::new();
        for ((sch, tbl, _rowid), trace) in &probe_hook.touched {
            let qref = to_qualified_sqlite_ref(sch, tbl);
            mutated_tables.insert(qref.clone());
            if trace.is_net_inserted() || trace.is_net_deleted() {
                net_changed_tables.insert(qref);
            }
        }
        if probe_affected > 0 && mutated_tables.is_empty() {
            mutated_tables.insert(to_qualified_sqlite_ref(
                resolved.schema.as_deref().unwrap_or("main"),
                &resolved.table,
            ));
        }
        return Ok((
            probe_affected,
            mutated_tables,
            SqliteWriteEpochDelta {
                net_changed_tables,
                sequence_changed: seq_before != seq_after,
            },
        ));
    }

    // Roll back the probe savepoint so pre-write row slices reflect exact pre-DML values, then
    // execute `args.sql` once for real.
    sqlx::raw_sql(
        "ROLLBACK TO SAVEPOINT _portia_write_probe; RELEASE SAVEPOINT _portia_write_probe;",
    )
    .execute(&mut *conn)
    .await?;

    let mut samples = BTreeMap::new();
    for ((schema, table, rowid), trace) in &probe_hook.touched {
        if trace.needs_cell_comparison() {
            samples
                .entry((schema.clone(), table.clone()))
                .or_insert_with(Vec::new)
                .push(*rowid);
        }
    }
    let mut before = BTreeMap::new();
    let mut journals = BTreeMap::new();
    for (schema, table) in &probe_hook.tables {
        let key = (schema.clone(), table.clone());
        let ids = samples.get(&key);
        if probe_hook.sampled_all_rows && ids.is_none() {
            continue;
        }
        let cols = table_columns(conn, schema, table).await?;
        let physical_id = physical_rowid(&cols);
        if let (true, Some(id), Some(rowids)) = (probe_hook.sampled_all_rows, physical_id, ids) {
            let rows = fetch_rowid_slices(conn, schema, table, id, rowids).await?;
            before.insert(key, (id, rows));
        } else {
            // If a user has shadowed all three rowid spellings, the hook's physical integer
            // cannot be looked up by an arbitrary user PK. Compare the observable row multiset.
            let journal = RowJournal::install(conn, schema, table, false).await?;
            journals.insert(key, journal);
        }
    }

    if has_without_rowid_ops {
        let tables: Vec<(String, String)> = sqlx::query_as(
            "SELECT schema, name FROM pragma_table_list WHERE type='table' AND wr != 0",
        )
        .fetch_all(&mut *conn)
        .await?;
        for (schema, table) in tables {
            let journal = RowJournal::install(conn, &schema, &table, true).await?;
            journals.insert((schema, table), journal);
        }
    }
    let journal_names = journals.values().map(|j| j.log.clone()).collect();
    let ct0: i64 = sqlx::query_scalar("SELECT total_changes()")
        .fetch_one(&mut *conn)
        .await?;
    let (c_drv_affected, commit_hook) =
        execute_with_rowid_hook(conn, args.sql, journal_names).await?;
    let ct1: i64 = sqlx::query_scalar("SELECT total_changes()")
        .fetch_one(&mut *conn)
        .await?;

    let mut mutated_tables = BTreeSet::new();
    let mut net_changed_tables = BTreeSet::new();

    for (schema, table) in &commit_hook.tables {
        mutated_tables.insert(to_qualified_sqlite_ref(schema, table));
    }
    let mut post_compare_rowids: BTreeMap<_, Vec<i64>> = BTreeMap::new();
    for ((schema, table, rowid), trace) in &commit_hook.touched {
        let key = (schema.clone(), table.clone());
        if journals.contains_key(&key) {
            continue;
        }
        if trace.is_net_inserted() || trace.is_net_deleted() {
            net_changed_tables.insert(to_qualified_sqlite_ref(schema, table));
        } else if trace.needs_cell_comparison() {
            post_compare_rowids.entry(key).or_default().push(*rowid);
        }
    }
    for (key, ids) in post_compare_rowids {
        let (schema, table) = &key;
        let qref = to_qualified_sqlite_ref(schema, table);
        if net_changed_tables.contains(&qref) {
            continue;
        }
        if let Some((physical_id, pre)) = before.get(&key) {
            let post = fetch_rowid_slices(conn, schema, table, physical_id, &ids).await?;
            if ids.iter().any(|id| pre.get(id) != post.get(id)) {
                net_changed_tables.insert(qref);
            }
        } else {
            // A nondeterministic effect reached a table unseen by the initial sample.
            net_changed_tables.insert(qref);
        }
    }
    let mut logged_rows = 0;
    for ((schema, table), journal) in journals {
        let (count, changed) = journal.finish(conn).await?;
        logged_rows += count;
        let qref = to_qualified_sqlite_ref(&schema, &table);
        if count > 0 {
            mutated_tables.insert(qref.clone());
        }
        if changed {
            net_changed_tables.insert(qref);
        }
    }
    let user_changes = usize::try_from(ct1 - ct0 - logged_rows).unwrap_or(usize::MAX);
    let affected = usize::try_from(c_drv_affected)
        .unwrap_or(usize::MAX)
        .max(user_changes);

    if affected > 0 && mutated_tables.is_empty() {
        mutated_tables.insert(to_qualified_sqlite_ref(
            resolved.schema.as_deref().unwrap_or("main"),
            &resolved.table,
        ));
    }

    let seq_after = sample_sqlite_sequences(&mut *conn).await?;
    Ok((
        affected,
        mutated_tables,
        SqliteWriteEpochDelta {
            net_changed_tables,
            sequence_changed: seq_before != seq_after,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SqlWriteOp, SqlxMultiDbBackend, WriteConfirmState};

    fn update(db: &SqlxMultiDbBackend, sql: &str) -> crate::backend::GuardedWriteOutcome {
        db.execute_guarded_write(
            sql,
            "items",
            SqlWriteOp::Update,
            WriteConfirmState::Ready,
            None,
        )
        .unwrap()
    }

    #[test]
    fn observes_shadowed_rowids_without_assuming_the_user_pk_is_an_integer() {
        for columns in [
            "rowid TEXT",
            "rowid TEXT, _ROWID_ TEXT",
            "rowid TEXT, _ROWID_ TEXT, OID TEXT",
            "rowid TEXT, _ROWID_ TEXT, OID TEXT, a TEXT, b TEXT, PRIMARY KEY (a, b)",
        ] {
            let db = SqlxMultiDbBackend::open_in_memory().unwrap();
            db.execute_raw_setup(&format!(
                "CREATE TABLE items (value TEXT COLLATE NOCASE, {columns});
                 INSERT INTO items (rowid, value) VALUES ('opaque', 'a'), ('opaque', 'a');"
            ))
            .unwrap();
            let item = to_qualified_sqlite_ref("main", "items");
            let write = update(&db, "UPDATE items SET value='A' WHERE rowid='opaque'");
            assert_eq!(write.rows_affected, 2);
            assert!(write
                .sqlite_epoch_delta
                .unwrap()
                .net_changed_tables
                .contains(&item));
            let same = update(&db, "UPDATE items SET value='A' WHERE rowid='opaque'");
            assert_eq!(same.rows_affected, 2);
            assert!(same
                .sqlite_epoch_delta
                .unwrap()
                .net_changed_tables
                .is_empty());
        }
    }

    #[test]
    fn a_broad_write_commits_and_preserves_exact_secondary_table_epochs() {
        let db = SqlxMultiDbBackend::open_in_memory().unwrap();
        let count = ROWID_SAMPLE_SIZE + 41;
        db.execute_raw_setup(&format!(
            "CREATE TABLE items (id INTEGER PRIMARY KEY, value);
             CREATE TABLE audit (id INTEGER PRIMARY KEY, value);
             WITH RECURSIVE n(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM n WHERE i < {count})
             INSERT INTO items SELECT i, 1 FROM n;
             INSERT INTO audit SELECT * FROM items;
             CREATE TRIGGER log_change AFTER UPDATE ON items BEGIN
                 UPDATE audit SET value=NEW.value WHERE id=NEW.id;
             END;"
        ))
        .unwrap();
        // INTEGER -> REAL is a storage-class change even when SQLite considers the values equal.
        let write = update(&db, "UPDATE items SET value=1.0 WHERE id >= 1");
        let tables = BTreeSet::from([
            to_qualified_sqlite_ref("main", "items"),
            to_qualified_sqlite_ref("main", "audit"),
        ]);
        assert_eq!(write.rows_affected, 2 * count);
        assert_eq!(write.mutated_tables, tables);
        assert_eq!(write.sqlite_epoch_delta.unwrap().net_changed_tables, tables);
        let same = update(&db, "UPDATE items SET value=1.0 WHERE id >= 1");
        assert_eq!(same.rows_affected, 2 * count);
        assert_eq!(same.mutated_tables, tables);
        assert!(same
            .sqlite_epoch_delta
            .unwrap()
            .net_changed_tables
            .is_empty());
    }
}
