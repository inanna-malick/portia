//! Bounded `O(max_write_rows)` SQLite transactional write-delta tracking via
//! `libsqlite3_sys::sqlite3_update_hook` + `SAVEPOINT` pre/post row-slice comparison
//! (plus `TEMP TRIGGER` coverage for `WITHOUT ROWID` tables and `sqlite_sequence` tracking).

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_char, c_int, c_void, CStr};

use libsqlite3_sys as sqlite;
use sqlx::sqlite::SqliteRow;
use sqlx::{Row, SqliteConnection, TypeInfo, ValueRef};

use super::write_error::GuardedWriteError;
use super::write_tx::{finish_write_checks, reject_view, verify_resolved_target, WriteTxArgs};
use crate::backend::{SqlDialectKind, SqliteWriteEpochDelta};
use crate::engine::QualifiedTableRef;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RowidOpTrace {
    first_op: c_int,
    last_op: c_int,
}

impl RowidOpTrace {
    const fn record(mut self, op: c_int) -> Self {
        self.last_op = op;
        self
    }

    const fn is_net_inserted(self) -> bool {
        self.first_op == sqlite::SQLITE_INSERT && self.last_op != sqlite::SQLITE_DELETE
    }

    const fn is_net_deleted(self) -> bool {
        self.first_op != sqlite::SQLITE_INSERT && self.last_op == sqlite::SQLITE_DELETE
    }

    const fn needs_cell_comparison(self) -> bool {
        self.first_op != sqlite::SQLITE_INSERT && self.last_op != sqlite::SQLITE_DELETE
    }
}

#[derive(Default)]
struct HookCollector {
    max_keys: usize,
    total_ops: usize,
    overflowed: bool,
    touched: BTreeMap<(String, String, i64), RowidOpTrace>,
}

unsafe extern "C" fn sqlite_update_hook_trampoline(
    ctx: *mut c_void,
    op: c_int,
    db_name: *const c_char,
    tbl_name: *const c_char,
    rowid: sqlite::sqlite3_int64,
) {
    if ctx.is_null() || db_name.is_null() || tbl_name.is_null() {
        return;
    }
    // SAFETY: `ctx` points to a pinned `HookCollector` alive for the duration of `execute` while
    // the connection is exclusively borrowed; `db_name` and `tbl_name` are valid C strings owned
    // by SQLite for the callback invocation.
    let collector = unsafe { &mut *(ctx as *mut HookCollector) };
    let db = unsafe { CStr::from_ptr(db_name) }
        .to_string_lossy()
        .into_owned();
    let tbl = unsafe { CStr::from_ptr(tbl_name) }
        .to_string_lossy()
        .into_owned();
    if tbl.starts_with("sqlite_") || tbl.starts_with("_portia_wr_") {
        return;
    }
    collector.total_ops = collector.total_ops.saturating_add(1);
    let key = (db, tbl, rowid);
    if let Some(existing) = collector.touched.get_mut(&key) {
        *existing = existing.record(op);
        return;
    }
    if collector.touched.len() >= collector.max_keys {
        collector.overflowed = true;
        return;
    }
    collector.touched.insert(
        key,
        RowidOpTrace {
            first_op: op,
            last_op: op,
        },
    );
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SqliteCellExact {
    Null,
    Int(i64),
    RealBits(u64),
    Text(String),
    Blob(Vec<u8>),
}

fn decode_exact_sqlite_row(row: &SqliteRow) -> Result<(i64, Vec<SqliteCellExact>), GuardedWriteError> {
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
                let canon_bits = if v == 0.0 { 0.0f64.to_bits() } else { v.to_bits() };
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
    let sql = format!("SELECT \"rowid\", * FROM {q_sch}.{q_tbl} WHERE \"rowid\" IN ({id_list})");
    let rows = sqlx::query(&sql).fetch_all(&mut *conn).await?;
    let mut out = BTreeMap::new();
    for r in rows {
        let (rid, cells) = decode_exact_sqlite_row(&r)?;
        out.insert(rid, cells);
    }
    Ok(out)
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

async fn list_main_without_rowid_tables(
    conn: &mut SqliteConnection,
) -> Result<Vec<String>, GuardedWriteError> {
    let rows = sqlx::query("PRAGMA table_list").fetch_all(&mut *conn).await?;
    let mut out = Vec::new();
    for r in rows {
        let schema: String = r.try_get(0)?;
        let name: String = r.try_get(1)?;
        let kind: String = r.try_get(2)?;
        let wr: i64 = r.try_get(4)?;
        if schema.eq_ignore_ascii_case("main")
            && kind.eq_ignore_ascii_case("table")
            && !name.starts_with("sqlite_")
            && wr != 0
        {
            out.push(name);
        }
    }
    out.sort();
    Ok(out)
}

async fn execute_with_rowid_hook(
    conn: &mut SqliteConnection,
    sql: &str,
    max_write_rows: usize,
) -> Result<(u64, HookCollector), GuardedWriteError> {
    let mut collector = Box::new(HookCollector {
        max_keys: max_write_rows.saturating_add(1),
        total_ops: 0,
        overflowed: false,
        touched: BTreeMap::new(),
    });
    let collector_ptr: *mut HookCollector = &mut *collector;
    {
        let mut handle = conn.lock_handle().await?;
        let raw = handle.as_raw_handle().as_ptr();
        // SAFETY: `raw` is locked via `lock_handle()`, and `collector_ptr` remains valid on the
        // heap until we unconditionally clear `sqlite3_update_hook` below before dropping `collector`.
        unsafe {
            sqlite::sqlite3_update_hook(
                raw,
                Some(sqlite_update_hook_trampoline),
                collector_ptr as *mut c_void,
            );
        }
    }
    let exec_res = sqlx::query(sql).execute(&mut *conn).await;
    if let Ok(mut handle) = conn.lock_handle().await {
        let raw = handle.as_raw_handle().as_ptr();
        // SAFETY: Clears the temporary update hook before `collector` leaves scope.
        unsafe {
            sqlite::sqlite3_update_hook(raw, None, std::ptr::null_mut());
        }
    }
    let done = exec_res?;
    Ok((done.rows_affected(), *collector))
}

fn to_qualified_sqlite_ref(schema: &str, table: &str) -> QualifiedTableRef {
    QualifiedTableRef {
        schema: (!schema.eq_ignore_ascii_case("main") && !schema.is_empty())
            .then(|| schema.to_string()),
        table: table.to_string(),
    }
}

async fn install_without_rowid_temp_triggers(
    conn: &mut SqliteConnection,
    wr_tables: &[String],
) -> Result<Vec<String>, GuardedWriteError> {
    sqlx::raw_sql(
        "DROP TABLE IF EXISTS temp._portia_wr_delta; \
         CREATE TEMP TABLE _portia_wr_delta (tbl TEXT NOT NULL, changed INTEGER NOT NULL);",
    )
    .execute(&mut *conn)
    .await?;

    let mut trigger_names = Vec::with_capacity(wr_tables.len() * 3);
    for (idx, tbl) in wr_tables.iter().enumerate() {
        let q_tbl = SqlDialectKind::Sqlite.quote_ident(tbl);
        let col_rows = sqlx::query(&format!("PRAGMA main.table_xinfo({q_tbl})"))
            .fetch_all(&mut *conn)
            .await?;
        let mut cols = Vec::new();
        for r in col_rows {
            let hidden: i64 = r.try_get(6)?;
            if hidden == 0 {
                cols.push(r.try_get::<String, _>(1)?);
            }
        }
        let eq_conjuncts = if cols.is_empty() {
            "1".to_string()
        } else {
            cols.iter()
                .map(|c| {
                    let qc = SqlDialectKind::Sqlite.quote_ident(c);
                    format!("(typeof(OLD.{qc}) = typeof(NEW.{qc}) AND OLD.{qc} IS NEW.{qc})")
                })
                .collect::<Vec<_>>()
                .join(" AND ")
        };
        let escaped_tbl = tbl.replace('\'', "''");
        let t_ins = format!("_portia_wr_t_{idx}_i");
        let t_del = format!("_portia_wr_t_{idx}_d");
        let t_upd = format!("_portia_wr_t_{idx}_u");
        let ddl = format!(
            "CREATE TEMP TRIGGER {t_ins} AFTER INSERT ON main.{q_tbl} BEGIN \
                 INSERT INTO _portia_wr_delta VALUES ('{escaped_tbl}', 1); \
             END; \
             CREATE TEMP TRIGGER {t_del} AFTER DELETE ON main.{q_tbl} BEGIN \
                 INSERT INTO _portia_wr_delta VALUES ('{escaped_tbl}', 1); \
             END; \
             CREATE TEMP TRIGGER {t_upd} AFTER UPDATE ON main.{q_tbl} BEGIN \
                 INSERT INTO _portia_wr_delta VALUES ('{escaped_tbl}', NOT ({eq_conjuncts})); \
             END;"
        );
        sqlx::raw_sql(&ddl).execute(&mut *conn).await?;
        trigger_names.extend([t_ins, t_del, t_upd]);
    }
    Ok(trigger_names)
}

async fn cleanup_without_rowid_temp_triggers(conn: &mut SqliteConnection, trigger_names: &[String]) {
    for t in trigger_names {
        let _ = sqlx::raw_sql(&format!("DROP TRIGGER IF EXISTS temp.{t};"))
            .execute(&mut *conn)
            .await;
    }
    let _ = sqlx::raw_sql("DROP TABLE IF EXISTS temp._portia_wr_delta;")
        .execute(&mut *conn)
        .await;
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
        execute_with_rowid_hook(&mut *conn, args.sql, args.max_write_rows).await?;
    let t1: i64 = sqlx::query_scalar("SELECT total_changes()")
        .fetch_one(&mut *conn)
        .await?;
    let probe_tc_delta = usize::try_from(t1.saturating_sub(t0)).unwrap_or(usize::MAX);
    let probe_affected = usize::try_from(drv_affected)
        .unwrap_or(usize::MAX)
        .max(probe_tc_delta);
    finish_write_checks(probe_affected, args)?;

    let has_without_rowid_ops = probe_tc_delta > probe_hook.total_ops;
    let needs_rowid_cell_cmp = probe_hook.overflowed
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
    sqlx::raw_sql("ROLLBACK TO SAVEPOINT _portia_write_probe; RELEASE SAVEPOINT _portia_write_probe;")
        .execute(&mut *conn)
        .await?;

    let mut rowids_by_table: BTreeMap<(String, String), Vec<i64>> = BTreeMap::new();
    for ((sch, tbl, rowid), trace) in &probe_hook.touched {
        if trace.needs_cell_comparison() {
            rowids_by_table
                .entry((sch.clone(), tbl.clone()))
                .or_default()
                .push(*rowid);
        }
    }
    let mut pre_slices: BTreeMap<(String, String), BTreeMap<i64, Vec<SqliteCellExact>>> =
        BTreeMap::new();
    for ((sch, tbl), rids) in &rowids_by_table {
        pre_slices.insert(
            (sch.clone(), tbl.clone()),
            fetch_rowid_slices(&mut *conn, sch, tbl, rids).await?,
        );
    }

    let wr_triggers = if has_without_rowid_ops {
        let wr_tables = list_main_without_rowid_tables(&mut *conn).await?;
        install_without_rowid_temp_triggers(&mut *conn, &wr_tables).await?
    } else {
        Vec::new()
    };

    struct SqliteCommitStep {
        affected: usize,
        hook: HookCollector,
        wr_rows: Vec<(String, i64)>,
    }

    let commit_step: Result<SqliteCommitStep, GuardedWriteError> =
        async {
            let ct0: i64 = sqlx::query_scalar("SELECT total_changes()")
                .fetch_one(&mut *conn)
                .await?;
            let (c_drv_affected, c_hook) =
                execute_with_rowid_hook(&mut *conn, args.sql, args.max_write_rows).await?;
            let ct1: i64 = sqlx::query_scalar("SELECT total_changes()")
                .fetch_one(&mut *conn)
                .await?;
            let wr_rows: Vec<(String, i64)> = if !wr_triggers.is_empty() {
                sqlx::query_as("SELECT tbl, changed FROM temp._portia_wr_delta")
                    .fetch_all(&mut *conn)
                    .await?
            } else {
                Vec::new()
            };
            let raw_tc_delta = usize::try_from(ct1.saturating_sub(ct0)).unwrap_or(usize::MAX);
            let user_tc_delta = raw_tc_delta.saturating_sub(wr_rows.len());
            let affected = usize::try_from(c_drv_affected)
                .unwrap_or(usize::MAX)
                .max(user_tc_delta);
            finish_write_checks(affected, args)?;
            Ok(SqliteCommitStep {
                affected,
                hook: c_hook,
                wr_rows,
            })
        }
        .await;

    if !wr_triggers.is_empty() {
        cleanup_without_rowid_temp_triggers(&mut *conn, &wr_triggers).await;
    }
    let SqliteCommitStep {
        affected,
        hook: commit_hook,
        wr_rows,
    } = commit_step?;

    let mut mutated_tables = BTreeSet::new();
    let mut net_changed_tables = BTreeSet::new();

    let mut post_compare_rowids: BTreeMap<(String, String), Vec<i64>> = BTreeMap::new();
    for ((sch, tbl, rowid), trace) in &commit_hook.touched {
        let qref = to_qualified_sqlite_ref(sch, tbl);
        mutated_tables.insert(qref.clone());
        if trace.is_net_inserted() || trace.is_net_deleted() {
            net_changed_tables.insert(qref);
        } else if trace.needs_cell_comparison() {
            post_compare_rowids
                .entry((sch.clone(), tbl.clone()))
                .or_default()
                .push(*rowid);
        }
    }

    for ((sch, tbl), rids) in post_compare_rowids {
        let qref = to_qualified_sqlite_ref(&sch, &tbl);
        if net_changed_tables.contains(&qref) {
            continue;
        }
        let post_map = fetch_rowid_slices(&mut *conn, &sch, &tbl, &rids).await?;
        let pre_map = pre_slices.get(&(sch, tbl));
        let any_diff = rids
            .iter()
            .any(|rid| pre_map.and_then(|m| m.get(rid)) != post_map.get(rid));
        if any_diff {
            net_changed_tables.insert(qref);
        }
    }

    for (wr_tbl, changed) in wr_rows {
        let qref = to_qualified_sqlite_ref("main", &wr_tbl);
        mutated_tables.insert(qref.clone());
        if changed != 0 {
            net_changed_tables.insert(qref);
        }
    }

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
