use crate::backend::connection::target::validate_readonly_sql;
use crate::backend::execution::aggregate_inputs::server::ServerAggregate;
use crate::backend::{
    collect_bounded_stream, NullElimination, ReadonlyQueryError, ReadonlyQueryOutcome,
    SqlCancellation, SqlDialectKind, SqlQueryBudget, SqlStreamLimitHit,
};
use sqlx::{Column, Connection, Executor, PgConnection, Statement};
use std::{collections::BTreeSet, time::Instant};

/// Read the caller's uncommitted data. Rolling back the read's savepoint restores
/// the statement timeout and recovers the transaction after a statement error.
pub async fn query_postgres_readonly_in_transaction(
    conn: &mut PgConnection,
    sql: &str,
    budget: SqlQueryBudget,
    cancel_flag: Option<&dyn SqlCancellation>,
) -> Result<ReadonlyQueryOutcome, ReadonlyQueryError> {
    if cancel_flag.is_some_and(SqlCancellation::is_cancelled) {
        return Err(ReadonlyQueryError::QueryCancelled);
    }
    let referenced_tables = validate_readonly_sql(SqlDialectKind::Postgres, sql)?;
    let mut savepoint = conn.begin().await?;
    let result = read(&mut savepoint, sql, referenced_tables, budget, cancel_flag).await;
    savepoint.rollback().await?;
    result
}

fn statement_timed_out(err: &sqlx::Error) -> bool {
    matches!(err, sqlx::Error::Database(db) if db.code().as_deref() == Some("57014"))
}

pub(super) async fn read(
    conn: &mut PgConnection,
    sql: &str,
    referenced_tables: BTreeSet<String>,
    budget: SqlQueryBudget,
    cancel_flag: Option<&dyn SqlCancellation>,
) -> Result<ReadonlyQueryOutcome, ReadonlyQueryError> {
    let timeout_ms = budget.max_elapsed.as_millis().clamp(1, 3_600_000) as u64;
    sqlx::raw_sql(&format!("SET LOCAL statement_timeout = '{timeout_ms}ms'"))
        .execute(&mut *conn)
        .await?;
    let started = Instant::now();
    let elapsed_limit = || SqlStreamLimitHit::MaxElapsed {
        limit_ms: timeout_ms,
        elapsed_ms: started.elapsed().as_millis() as u64,
    };
    let mut outcome = ReadonlyQueryOutcome {
        null_elimination: NullElimination::Unobserved,
        columns: Vec::new(),
        rows: Vec::new(),
        referenced_tables,
        limit_hit: None,
    };
    let statement = match conn.prepare(sql).await {
        Ok(statement) => statement,
        Err(_) if cancel_flag.is_some_and(SqlCancellation::is_cancelled) => {
            return Err(ReadonlyQueryError::QueryCancelled);
        }
        Err(err) if statement_timed_out(&err) => {
            outcome.limit_hit = Some(elapsed_limit());
            return Ok(outcome);
        }
        Err(err) => return Err(err.into()),
    };
    outcome.columns = statement
        .columns()
        .iter()
        .map(|column| column.name().to_owned())
        .collect();
    let result_type = match statement.columns() {
        [column] => Some(column.type_info().clone()),
        _ => None,
    };
    drop(statement);
    let gauge = match result_type {
        Some(ty) => match tokio::time::timeout(
            budget.max_elapsed.saturating_sub(started.elapsed()),
            ServerAggregate::postgres(conn, sql, &ty),
        )
        .await
        {
            Ok(gauge) => gauge,
            Err(_) => {
                outcome.limit_hit = Some(elapsed_limit());
                return Ok(outcome);
            }
        },
        None => None,
    };
    (outcome.columns, outcome.rows, outcome.limit_hit) = collect_bounded_stream(
        outcome.columns,
        sqlx::raw_sql(ServerAggregate::sql(gauge.as_ref(), sql)).fetch(&mut *conn),
        (budget, started),
        cancel_flag,
        None,
        statement_timed_out,
        |row| ServerAggregate::postgres_row(gauge.as_ref(), row),
    )
    .await?;
    outcome.null_elimination = ServerAggregate::finish(gauge.as_ref(), outcome.limit_hit.is_none());
    Ok(outcome)
}
