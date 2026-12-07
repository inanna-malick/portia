//! Transactional DML execution, direct target verification, and database-reported changes.

use std::collections::{BTreeMap, BTreeSet};

use sqlx::{MySqlConnection, PgConnection};

use super::write_error::GuardedWriteError;
use crate::backend::SqlDialectKind;
use crate::engine::QualifiedTableRef;

pub(crate) struct WriteTxArgs<'a> {
    pub sql: &'a str,
    pub stmt_ref: &'a QualifiedTableRef,
    pub expected_ref: &'a QualifiedTableRef,
}

fn verify_target_schemas(
    dialect: SqlDialectKind,
    stmt_sch: &str,
    exp_sch: &str,
    args: &WriteTxArgs<'_>,
) -> std::result::Result<QualifiedTableRef, GuardedWriteError> {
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

pub(crate) fn verify_resolved_target(
    dialect: SqlDialectKind,
    active_schema: &str,
    args: &WriteTxArgs<'_>,
) -> std::result::Result<QualifiedTableRef, GuardedWriteError> {
    let (stmt_sch, exp_sch) = (
        args.stmt_ref.schema.as_deref().unwrap_or(active_schema),
        args.expected_ref.schema.as_deref().unwrap_or(active_schema),
    );
    verify_target_schemas(dialect, stmt_sch, exp_sch, args)
}

pub(crate) fn verify_postgres_resolved_target(
    active_schema: &str,
    stmt_regclass_schema: Option<&str>,
    expected_search_schema: Option<&str>,
    args: &WriteTxArgs<'_>,
) -> std::result::Result<QualifiedTableRef, GuardedWriteError> {
    let stmt_sch = args
        .stmt_ref
        .schema
        .as_deref()
        .or(stmt_regclass_schema)
        .unwrap_or(active_schema);
    let exp_sch = args
        .expected_ref
        .schema
        .as_deref()
        .or(expected_search_schema)
        .unwrap_or(active_schema);
    verify_target_schemas(SqlDialectKind::Postgres, stmt_sch, exp_sch, args)
}

pub(crate) fn reject_view(is_view: bool, target: &QualifiedTableRef) -> Result<(), GuardedWriteError> {
    if is_view {
        return Err(GuardedWriteError::InvalidWriteSql(
            crate::SqlBindError::ReadOnlyView(target.to_wire_target()).to_string(),
        ));
    }
    Ok(())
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
            mutated.insert(
                QualifiedTableRef {
                    schema: Some(sch.clone()),
                    table: rel.clone(),
                }
                .relative_to(active_schema),
            );
        }
    }
    let affected = usize::try_from(driver_rows_affected)
        .unwrap_or(usize::MAX)
        .max(usize::try_from(xact_delta_sum).unwrap_or(usize::MAX));
    if affected > 0 {
        mutated.insert(stmt_ref.relative_to(active_schema));
    }
    (affected, mutated)
}

pub(crate) async fn run_postgres_write(
    conn: &mut PgConnection,
    args: &WriteTxArgs<'_>,
) -> std::result::Result<(usize, BTreeSet<QualifiedTableRef>), GuardedWriteError> {
    let (active, stmt_nsp, kind, exp_nsp): (
        String,
        Option<String>,
        Option<String>,
        Option<String>,
    ) = sqlx::query_as(
        "SELECT
             COALESCE(current_schema(), 'public'),
             s_ns.nspname::text,
             s_cls.relkind::text,
             (
                 SELECT e_ns.nspname::text
                 FROM unnest(pg_catalog.current_schemas(false)) WITH ORDINALITY AS sp(nspname, ord)
                 JOIN pg_catalog.pg_namespace AS e_ns ON e_ns.nspname = sp.nspname
                 JOIN pg_catalog.pg_class AS e_cls
                     ON e_cls.relnamespace = e_ns.oid AND e_cls.relname = $2
                 ORDER BY sp.ord
                 LIMIT 1
             )
         FROM (SELECT 1) AS _one
         LEFT JOIN pg_catalog.pg_class AS s_cls
             ON s_cls.oid = pg_catalog.to_regclass($1)
         LEFT JOIN pg_catalog.pg_namespace AS s_ns
             ON s_ns.oid = s_cls.relnamespace",
    )
    .bind(args.stmt_ref.quoted(SqlDialectKind::Postgres))
    .bind(&args.expected_ref.table)
    .fetch_one(&mut *conn)
    .await?;
    let resolved = verify_postgres_resolved_target(
        &active,
        stmt_nsp.as_deref(),
        exp_nsp.as_deref(),
        args,
    )?;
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
        &resolved,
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
        mutated.insert(resolved.relative_to(&active));
    }
    Ok((affected, mutated))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn postgres_target_verification_follows_search_path_and_rejects_pg_temp_shadowing() {
        let unqual = QualifiedTableRef {
            schema: None,
            table: "orders".to_string(),
        };
        let qual_public = QualifiedTableRef {
            schema: Some("public".to_string()),
            table: "orders".to_string(),
        };

        // search_path = "$user", public where "$user" ("alice") exists (`current_schema() == "alice"`)
        // and `orders` lives only in `public`.
        for (stmt_ref, expected_ref) in [
            (&unqual, &qual_public),
            (&qual_public, &unqual),
            (&unqual, &unqual),
        ] {
            let args = WriteTxArgs {
                sql: "UPDATE orders SET total = 1",
                stmt_ref,
                expected_ref,
            };
            let resolved = verify_postgres_resolved_target(
                "alice",
                Some("public"),
                Some("public"),
                &args,
            )
            .expect("search_path resolution to public.orders must succeed");
            assert_eq!(resolved, qual_public);
        }

        // Temp-table shadowing (`pg_temp_3.orders` shadows `public.orders`) must be rejected
        // whether `expected_ref` is `public.orders` or unqualified `orders`.
        for expected_ref in [&qual_public, &unqual] {
            let args = WriteTxArgs {
                sql: "UPDATE orders SET total = 1",
                stmt_ref: &unqual,
                expected_ref,
            };
            let err = verify_postgres_resolved_target(
                "public",
                Some("pg_temp_3"),
                Some("public"),
                &args,
            )
            .expect_err("pg_temp shadowing must be rejected");
            assert!(
                err.to_string()
                    .contains("statement targets pg_temp_3.orders, expected public.orders"),
                "unexpected error: {err}"
            );
        }
    }
}
