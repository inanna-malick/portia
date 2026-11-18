//! Transaction-level write execution, schema-qualified target verification, and
//! cascade-/trigger-aware `max_write_rows` row-cap enforcement ().

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};

use sqlx::{MySqlConnection, PgConnection, SqliteConnection};

use crate::engine::QualifiedTableRef;

use crate::backend::SqlDialectKind;
use super::write_error::GuardedWriteError;

pub(crate) struct WriteTxArgs<'a> {
    pub sql: &'a str,
    pub stmt_ref: &'a QualifiedTableRef,
    pub expected_ref: &'a QualifiedTableRef,
    pub max_write_rows: usize,
    pub cancel_flag: Option<&'a AtomicBool>,
}

pub(crate) fn verify_resolved_target(
    dialect: SqlDialectKind,
    active_schema: &str,
    args: &WriteTxArgs<'_>,
) -> std::result::Result<QualifiedTableRef, GuardedWriteError> {
    let (stmt_sch, exp_sch) = (
        args.stmt_ref.schema.as_deref().unwrap_or(active_schema),
        args.expected_ref.schema.as_deref().unwrap_or(active_schema),
    );
    let same = match dialect {
        SqlDialectKind::Sqlite => {
            stmt_sch.eq_ignore_ascii_case(exp_sch)
                && args
                    .stmt_ref
                    .table
                    .eq_ignore_ascii_case(&args.expected_ref.table)
        }
        SqlDialectKind::Postgres | SqlDialectKind::MySql => {
            stmt_sch == exp_sch && args.stmt_ref.table == args.expected_ref.table
        }
    };
    if !same {
        return Err(GuardedWriteError::InvalidWriteSql(format!(
            "statement targets {}.{}, expected {}.{}",
            stmt_sch, args.stmt_ref.table, exp_sch, args.expected_ref.table
        )));
    }
    Ok(QualifiedTableRef {
        schema: (!stmt_sch.is_empty()).then(|| stmt_sch.to_string()),
        table: args.stmt_ref.table.clone(),
    })
}

fn reject_view(is_view: bool, target: &QualifiedTableRef) -> Result<(), GuardedWriteError> {
    if is_view {
        return Err(GuardedWriteError::InvalidWriteSql(
            crate::SqlBindError::ReadOnlyView(target.to_wire_target()).to_string(),
        ));
    }
    Ok(())
}

fn finish_write_checks(
    affected: usize,
    args: &WriteTxArgs<'_>,
) -> std::result::Result<usize, GuardedWriteError> {
    if affected > args.max_write_rows {
        return Err(GuardedWriteError::WriteRowCapExceeded {
            affected,
            max_write_rows: args.max_write_rows,
        });
    }
    if args.cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
        return Err(GuardedWriteError::QueryCancelled);
    }
    Ok(affected)
}

pub(crate) async fn run_sqlite_write(
    conn: &mut SqliteConnection,
    args: &WriteTxArgs<'_>,
) -> std::result::Result<usize, GuardedWriteError> {
    let resolved = verify_resolved_target(SqlDialectKind::Sqlite, "main", args)?;
    // SQLite searches temp, main, then attached databases for an unqualified name.
    let kind: Option<String> = sqlx::query_scalar(
        "SELECT t.type FROM pragma_table_list t JOIN pragma_database_list d ON d.name=t.schema
         WHERE t.name=? COLLATE NOCASE AND (? IS NULL OR t.schema=? COLLATE NOCASE)
         ORDER BY CASE t.schema WHEN 'temp' THEN -1 ELSE d.seq END LIMIT 1",
    ).bind(&args.stmt_ref.table).bind(&args.stmt_ref.schema).bind(&args.stmt_ref.schema)
        .fetch_optional(&mut *conn).await?;
    reject_view(kind.as_deref() == Some("view"), &resolved)?;
    let t0: i64 = sqlx::query_scalar("SELECT total_changes()")
        .fetch_one(&mut *conn)
        .await
        .unwrap_or(0);
    let done = sqlx::query(args.sql).execute(&mut *conn).await?;
    let t1: i64 = sqlx::query_scalar("SELECT total_changes()")
        .fetch_one(&mut *conn)
        .await
        .unwrap_or(t0);
    let affected = usize::try_from(done.rows_affected())
        .unwrap_or(usize::MAX)
        .max(t1.saturating_sub(t0) as usize);
    finish_write_checks(affected, args)
}

pub(crate) fn summarize_pg_xact_table_deltas(
    active_schema: &str,
    stmt_ref: &QualifiedTableRef,
    before_rows: &[(String, String, i64)],
    after_rows: &[(String, String, i64)],
    driver_rows_affected: u64,
) -> (usize, BTreeSet<QualifiedTableRef>) {
    let before_map: BTreeMap<(&str, &str), i64> = before_rows
        .iter()
        .map(|(s, t, n)| ((s.as_str(), t.as_str()), *n))
        .collect();
    let (mut xact_delta_sum, mut mutated) = (0u64, BTreeSet::new());
    for (sch, rel, after_n) in after_rows {
        let delta = after_n.saturating_sub(
            before_map
                .get(&(sch.as_str(), rel.as_str()))
                .copied()
                .unwrap_or(0),
        );
        if delta > 0 {
            xact_delta_sum = xact_delta_sum.saturating_add(delta as u64);
            mutated.insert(QualifiedTableRef {
                schema: (sch != active_schema).then(|| sch.clone()),
                table: rel.clone(),
            });
        }
    }
    let affected = usize::try_from(driver_rows_affected)
        .unwrap_or(usize::MAX)
        .max(usize::try_from(xact_delta_sum).unwrap_or(usize::MAX));
    if affected > 0 {
        mutated.insert(QualifiedTableRef {
            schema: stmt_ref
                .schema
                .as_deref()
                .filter(|s| *s != active_schema)
                .map(str::to_owned),
            table: stmt_ref.table.clone(),
        });
    }
    (affected, mutated)
}

pub(crate) async fn run_postgres_write(
    conn: &mut PgConnection,
    args: &WriteTxArgs<'_>,
) -> std::result::Result<(usize, BTreeSet<QualifiedTableRef>), GuardedWriteError> {
    let active: String = sqlx::query_scalar("SELECT COALESCE(current_schema(), 'public')")
        .fetch_one(&mut *conn)
        .await?;
    let resolved = verify_resolved_target(SqlDialectKind::Postgres, &active, args)?;
    let is_view: bool = sqlx::query_scalar(
        "SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_class
         WHERE oid=pg_catalog.to_regclass($1) AND relkind IN ('v','m'))",
    ).bind(args.stmt_ref.quoted(SqlDialectKind::Postgres)).fetch_one(&mut *conn).await?;
    reject_view(is_view, &resolved)?;
    const PG_XACT_TUP_SQL: &str = "SELECT schemaname, relname, (n_tup_ins + n_tup_upd + n_tup_del)::bigint FROM pg_stat_xact_user_tables WHERE (n_tup_ins + n_tup_upd + n_tup_del) > 0";
    let pg0: Vec<(String, String, i64)> = sqlx::query_as(PG_XACT_TUP_SQL)
        .fetch_all(&mut *conn)
        .await
        .unwrap_or_default();
    let done = sqlx::query(args.sql).execute(&mut *conn).await?;
    let pg1: Vec<(String, String, i64)> = sqlx::query_as(PG_XACT_TUP_SQL)
        .fetch_all(&mut *conn)
        .await
        .unwrap_or_default();
    let (affected, mutated_tables) = summarize_pg_xact_table_deltas(
        &active,
        args.stmt_ref,
        &pg0,
        &pg1,
        done.rows_affected(),
    );
    finish_write_checks(affected, args)?;
    Ok((affected, mutated_tables))
}

pub(crate) async fn run_mysql_write(
    conn: &mut MySqlConnection,
    args: &WriteTxArgs<'_>,
) -> std::result::Result<(usize, BTreeSet<QualifiedTableRef>), GuardedWriteError> {
    let active: String = sqlx::query_scalar("SELECT COALESCE(DATABASE(), '')")
        .fetch_one(&mut *conn)
        .await?;
    let resolved = verify_resolved_target(SqlDialectKind::MySql, &active, args)?;
    let kind: Option<String> = sqlx::query_scalar(
        "SELECT TABLE_TYPE FROM information_schema.TABLES WHERE TABLE_SCHEMA=? AND TABLE_NAME=?",
    ).bind(resolved.schema.as_deref().unwrap_or(&active)).bind(&resolved.table)
        .fetch_optional(&mut *conn).await?;
    reject_view(kind.as_deref() == Some("VIEW"), &resolved)?;
    const MY_TUP_SQL: &str = "SELECT CAST(COALESCE(SUM(CAST(VARIABLE_VALUE AS UNSIGNED)), 0) AS SIGNED) FROM performance_schema.session_status WHERE VARIABLE_NAME IN ('Handler_write', 'Handler_update', 'Handler_delete')";
    let my0: i64 = sqlx::query_scalar(MY_TUP_SQL)
        .fetch_one(&mut *conn)
        .await
        .unwrap_or(0);
    let done = sqlx::query(args.sql).execute(&mut *conn).await?;
    let my1: i64 = sqlx::query_scalar(MY_TUP_SQL)
        .fetch_one(&mut *conn)
        .await
        .unwrap_or(my0);
    let affected = usize::try_from(done.rows_affected())
        .unwrap_or(usize::MAX)
        .max(my1.saturating_sub(my0) as usize);
    let n = finish_write_checks(affected, args)?;
    let mutated_tables = (n > 0)
        .then(|| QualifiedTableRef {
            schema: args
                .stmt_ref
                .schema
                .as_deref()
                .filter(|s| *s != active)
                .map(str::to_owned),
            table: args.stmt_ref.table.clone(),
        })
        .into_iter()
        .collect();
    Ok((n, mutated_tables))
}
