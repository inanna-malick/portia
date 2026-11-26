//! Transactional DML execution, direct target verification, and database-reported changes.

use std::collections::{BTreeMap, BTreeSet};

use sqlx::{MySqlConnection, PgConnection, SqliteConnection};

use super::sqlite_write_delta::execute_sqlite_write_with_delta;
use super::write_error::GuardedWriteError;
use crate::backend::{SqlDialectKind, SqliteWriteEpochDelta};
use crate::engine::QualifiedTableRef;

pub(crate) struct WriteTxArgs<'a> {
    pub sql: &'a str,
    pub stmt_ref: &'a QualifiedTableRef,
    pub expected_ref: &'a QualifiedTableRef,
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

pub(crate) fn reject_view(is_view: bool, target: &QualifiedTableRef) -> Result<(), GuardedWriteError> {
    if is_view {
        return Err(GuardedWriteError::InvalidWriteSql(
            crate::SqlBindError::ReadOnlyView(target.to_wire_target()).to_string(),
        ));
    }
    Ok(())
}

pub(crate) async fn run_sqlite_write(
    conn: &mut SqliteConnection,
    args: &WriteTxArgs<'_>,
) -> std::result::Result<
    (usize, BTreeSet<QualifiedTableRef>, SqliteWriteEpochDelta),
    GuardedWriteError,
> {
    execute_sqlite_write_with_delta(conn, args).await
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
    let kind: Option<String> = sqlx::query_scalar(
        "SELECT relkind::text FROM pg_catalog.pg_class WHERE oid = pg_catalog.to_regclass($1)",
    )
    .bind(args.stmt_ref.quoted(SqlDialectKind::Postgres))
    .fetch_optional(&mut *conn)
    .await?;
    reject_view(matches!(kind.as_deref(), Some("v" | "m")), &resolved)?;

    const PG_XACT_TUP_SQL: &str = "SELECT schemaname, relname, (n_tup_ins + n_tup_upd + n_tup_del)::bigint FROM pg_stat_xact_user_tables WHERE (n_tup_ins + n_tup_upd + n_tup_del) > 0";
    let pg0: Vec<(String, String, i64)> = sqlx::query_as(PG_XACT_TUP_SQL)
        .fetch_all(&mut *conn)
        .await?;
    let done = sqlx::query(args.sql).execute(&mut *conn).await?;
    // Include deferred trigger effects in the receipt before committing.
    sqlx::raw_sql("SET CONSTRAINTS ALL IMMEDIATE")
        .execute(&mut *conn)
        .await?;
    let pg1: Vec<(String, String, i64)> = sqlx::query_as(PG_XACT_TUP_SQL)
        .fetch_all(&mut *conn)
        .await?;
    Ok(summarize_pg_xact_table_deltas(
        &active,
        args.stmt_ref,
        &pg0,
        &pg1,
        done.rows_affected(),
    ))
}

pub(crate) async fn run_mysql_write(
    conn: &mut MySqlConnection,
    args: &WriteTxArgs<'_>,
) -> std::result::Result<(usize, BTreeSet<QualifiedTableRef>), GuardedWriteError> {
    let active: String = sqlx::query_scalar("SELECT COALESCE(DATABASE(), '')")
        .fetch_one(&mut *conn)
        .await?;
    let resolved = verify_resolved_target(SqlDialectKind::MySql, &active, args)?;
    let schema = resolved.schema.as_deref().unwrap_or(&active);
    let target: Option<(String, Option<String>)> = sqlx::query_as(
        "SELECT TABLE_TYPE, ENGINE FROM information_schema.TABLES WHERE TABLE_SCHEMA=? AND TABLE_NAME=?",
    )
    .bind(schema)
    .bind(&resolved.table)
    .fetch_optional(&mut *conn)
    .await?;
    let Some((kind, engine)) = target else {
        return Err(GuardedWriteError::InvalidWriteSql(format!(
            "unknown direct target {}", resolved.to_wire_target()
        )));
    };
    reject_view(kind == "VIEW", &resolved)?;
    if !engine.is_some_and(|engine| engine.eq_ignore_ascii_case("InnoDB")) {
        return Err(GuardedWriteError::InvalidWriteSql(format!(
            "direct target {} must use InnoDB for transactional writes", resolved.to_wire_target()
        )));
    }

    // MySQL reports the direct statement count. Its native reply does not identify
    // additional rows or tables changed by triggers and cascades.
    let done = sqlx::query(args.sql).execute(&mut *conn).await?;
    let affected = usize::try_from(done.rows_affected()).unwrap_or(usize::MAX);
    let mut mutated = BTreeSet::new();
    if affected > 0 {
        mutated.insert(QualifiedTableRef {
            schema: resolved.schema.filter(|s| s != &active),
            table: resolved.table,
        });
    }
    Ok((affected, mutated))
}
