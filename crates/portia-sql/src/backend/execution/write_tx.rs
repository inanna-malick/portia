//! Transaction-level write execution, schema-qualified target verification, and
//! cascade-/trigger-aware `max_write_rows` row-cap enforcement across SQLite, PostgreSQL, and MySQL.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};

use sqlx::{MySqlConnection, PgConnection, SqliteConnection};

use super::mysql_closure::{
    discover_and_verify_mysql_write_closure, query_mysql_innodb_row_counter_sum,
    snapshot_mysql_secondary_closure_digests,
};
use super::sqlite_write_delta::execute_sqlite_write_with_delta;
use super::write_error::GuardedWriteError;
use crate::backend::{SqlDialectKind, SqliteWriteEpochDelta};
use crate::engine::QualifiedTableRef;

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

pub(crate) fn reject_view(is_view: bool, target: &QualifiedTableRef) -> Result<(), GuardedWriteError> {
    if is_view {
        return Err(GuardedWriteError::InvalidWriteSql(
            crate::SqlBindError::ReadOnlyView(target.to_wire_target()).to_string(),
        ));
    }
    Ok(())
}

pub(crate) fn finish_write_checks(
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
    let is_view: bool = sqlx::query_scalar(
        "SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_class
         WHERE oid=pg_catalog.to_regclass($1) AND relkind IN ('v','m'))",
    )
    .bind(args.stmt_ref.quoted(SqlDialectKind::Postgres))
    .fetch_one(&mut *conn)
    .await?;
    reject_view(is_view, &resolved)?;

    let track_counts: String = sqlx::query_scalar("SELECT current_setting('track_counts')")
        .fetch_one(&mut *conn)
        .await?;
    if !track_counts.eq_ignore_ascii_case("on") {
        return Err(GuardedWriteError::Internal(format!(
            "PostgreSQL `track_counts` must be `on` for transactional row-cap and cascade verification (got `{track_counts}`)"
        )));
    }

    const PG_XACT_TUP_SQL: &str = "SELECT schemaname, relname, (n_tup_ins + n_tup_upd + n_tup_del)::bigint FROM pg_stat_xact_user_tables WHERE (n_tup_ins + n_tup_upd + n_tup_del) > 0";
    let pg0: Vec<(String, String, i64)> = sqlx::query_as(PG_XACT_TUP_SQL)
        .fetch_all(&mut *conn)
        .await?;
    let done = sqlx::query(args.sql).execute(&mut *conn).await?;
    let pg1: Vec<(String, String, i64)> = sqlx::query_as(PG_XACT_TUP_SQL)
        .fetch_all(&mut *conn)
        .await?;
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
    let root_schema = resolved
        .schema
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or(&active)
        .to_string();
    let kind: Option<String> = sqlx::query_scalar(
        "SELECT TABLE_TYPE FROM information_schema.TABLES WHERE TABLE_SCHEMA=? AND TABLE_NAME=?",
    )
    .bind(&root_schema)
    .bind(&resolved.table)
    .fetch_optional(&mut *conn)
    .await?;
    reject_view(kind.as_deref() == Some("VIEW"), &resolved)?;

    // Enforce transactional `InnoDB` across the entire write-reachability closure `T_reach(target)`
    // BEFORE executing `args.sql` so a `MyISAM`/`MEMORY`/`CSV` child or trigger table can never
    // leave irreversible non-transactional writes behind on rollback.
    let closure = discover_and_verify_mysql_write_closure(&mut *conn, &active, &resolved).await?;
    let root_pair = (root_schema, resolved.table.clone());
    let pre_secondary = if closure.len() > 1 {
        snapshot_mysql_secondary_closure_digests(&mut *conn, &root_pair, &closure).await?
    } else {
        BTreeMap::new()
    };

    let my0 = query_mysql_innodb_row_counter_sum(&mut *conn).await?;
    let done = sqlx::query(args.sql).execute(&mut *conn).await?;
    let my1 = query_mysql_innodb_row_counter_sum(&mut *conn).await?;

    let innodb_delta = usize::try_from(my1.saturating_sub(my0)).unwrap_or(usize::MAX);
    let drv_affected = usize::try_from(done.rows_affected()).unwrap_or(usize::MAX);
    let affected = drv_affected.max(innodb_delta);
    let n = finish_write_checks(affected, args)?;

    let mut mutated_tables = BTreeSet::new();
    if n > 0 {
        mutated_tables.insert(QualifiedTableRef {
            schema: args
                .stmt_ref
                .schema
                .as_deref()
                .filter(|s| *s != active)
                .map(str::to_owned),
            table: args.stmt_ref.table.clone(),
        });
    }
    if closure.len() > 1 {
        let post_secondary =
            snapshot_mysql_secondary_closure_digests(&mut *conn, &root_pair, &closure).await?;
        for ((sch, tbl), post_digest) in post_secondary {
            if pre_secondary.get(&(sch.clone(), tbl.clone())) != Some(&post_digest) {
                mutated_tables.insert(QualifiedTableRef {
                    schema: (sch != active).then_some(sch),
                    table: tbl,
                });
            }
        }
    }

    Ok((n, mutated_tables))
}
