//! Transaction-level write execution, schema-qualified target verification, PostgreSQL deferred
//! constraint trigger / foreign-table guards, MySQL privilege-verified `InnoDB` closure, and
//! cascade-/trigger-aware `max_write_rows` row-cap enforcement across SQLite, PostgreSQL, and MySQL.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, Ordering};

use sqlparser::ast::{
    Delete, FromTable, ObjectName, Statement, TableFactor, TableWithJoins, TruncateTableTarget,
    Visit, Visitor,
};
use sqlparser::dialect::PostgreSqlDialect;
use sqlparser::parser::Parser;
use sqlparser::tokenizer::{Token, Tokenizer, Word};
use sqlx::{MySqlConnection, PgConnection, SqliteConnection};

use super::mysql_closure::{
    discover_and_verify_mysql_write_closure, evaluate_mysql_post_write_deltas,
    query_mysql_session_grants, snapshot_mysql_pre_write_probes,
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

fn resolve_pg_obj_name(
    default_schema: &str,
    name: &ObjectName,
) -> Result<(String, String), GuardedWriteError> {
    let qref = QualifiedTableRef::from_object_name_checked(name, SqlDialectKind::Postgres)?;
    let schema = qref
        .schema
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| default_schema.to_string());
    Ok((schema, qref.table))
}

fn collect_pg_tables_from_factor(
    default_schema: &str,
    factor: &TableFactor,
    out: &mut Vec<(String, String)>,
) -> Result<(), GuardedWriteError> {
    match factor {
        TableFactor::Table { name, .. } => {
            out.push(resolve_pg_obj_name(default_schema, name)?);
        }
        TableFactor::NestedJoin {
            table_with_joins, ..
        } => {
            collect_pg_tables_from_twj(default_schema, table_with_joins, out)?;
        }
        TableFactor::Pivot { table, .. }
        | TableFactor::Unpivot { table, .. }
        | TableFactor::MatchRecognize { table, .. } => {
            collect_pg_tables_from_factor(default_schema, table, out)?;
        }
        TableFactor::Derived { .. }
        | TableFactor::TableFunction { .. }
        | TableFactor::Function { .. }
        | TableFactor::UNNEST { .. }
        | TableFactor::JsonTable { .. } => {}
    }
    Ok(())
}

fn collect_pg_tables_from_twj(
    default_schema: &str,
    twj: &TableWithJoins,
    out: &mut Vec<(String, String)>,
) -> Result<(), GuardedWriteError> {
    collect_pg_tables_from_factor(default_schema, &twj.relation, out)?;
    for join in &twj.joins {
        collect_pg_tables_from_factor(default_schema, &join.relation, out)?;
    }
    Ok(())
}

struct PgTriggerDmlVisitor<'a> {
    default_schema: &'a str,
    wire_trigger: &'a str,
    targets: Vec<(String, String)>,
}

impl Visitor for PgTriggerDmlVisitor<'_> {
    type Break = GuardedWriteError;

    fn pre_visit_statement(&mut self, stmt: &Statement) -> ControlFlow<Self::Break> {
        let res: Result<(), GuardedWriteError> = (|| {
            match stmt {
                Statement::Insert(ins) => {
                    self.targets
                        .push(resolve_pg_obj_name(self.default_schema, &ins.table_name)?);
                }
                Statement::Update { table, .. } => {
                    collect_pg_tables_from_twj(self.default_schema, table, &mut self.targets)?;
                }
                Statement::Delete(Delete { tables, from, .. }) => {
                    if !tables.is_empty() {
                        for obj in tables {
                            self.targets
                                .push(resolve_pg_obj_name(self.default_schema, obj)?);
                        }
                    } else {
                        let (FromTable::WithFromKeyword(list) | FromTable::WithoutKeyword(list)) =
                            from;
                        for twj in list {
                            collect_pg_tables_from_twj(self.default_schema, twj, &mut self.targets)?;
                        }
                    }
                }
                Statement::Truncate { table_names, .. } => {
                    for TruncateTableTarget { name, .. } in table_names {
                        self.targets
                            .push(resolve_pg_obj_name(self.default_schema, name)?);
                    }
                }
                Statement::Call(_) | Statement::Execute { .. } => {
                    return Err(GuardedWriteError::UnverifiableWriteClosure {
                        table: self.wire_trigger.to_string(),
                        detail: "PostgreSQL trigger executes CALL/EXECUTE dynamic SQL; cannot verify absence of foreign/temp table mutations"
                            .to_string(),
                    });
                }
                _ => {}
            }
            Ok(())
        })();
        match res {
            Ok(()) => ControlFlow::Continue(()),
            Err(err) => ControlFlow::Break(err),
        }
    }
}

/// Extract DML target relations `(schema, table)` from a PostgreSQL SQL or PL/pgSQL trigger body,
/// failing closed if dynamic `EXECUTE` or `CALL` is invoked.
pub(crate) fn extract_pg_trigger_dml_targets(
    default_schema: &str,
    wire_table: &str,
    lanname: &str,
    prosrc: &str,
) -> Result<Vec<(String, String)>, GuardedWriteError> {
    if !matches!(lanname.trim().to_ascii_lowercase().as_str(), "plpgsql" | "sql") {
        return Err(GuardedWriteError::UnverifiableWriteClosure {
            table: wire_table.to_string(),
            detail: format!(
                "PostgreSQL trigger function uses non-inspectable language `{lanname}`"
            ),
        });
    }
    let trimmed = prosrc.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let dialect = PostgreSqlDialect {};
    if let Ok(stmts) = Parser::parse_sql(&dialect, trimmed) {
        let mut visitor = PgTriggerDmlVisitor {
            default_schema,
            wire_trigger: wire_table,
            targets: Vec::new(),
        };
        if let ControlFlow::Break(err) = stmts.visit(&mut visitor) {
            return Err(err);
        }
        return Ok(visitor.targets);
    }

    let tokens = Tokenizer::new(&dialect, trimmed).tokenize().map_err(|e| {
        GuardedWriteError::UnverifiableWriteClosure {
            table: wire_table.to_string(),
            detail: format!("failed to tokenize PostgreSQL trigger function body: {e}"),
        }
    })?;
    let significant: Vec<&Token> = tokens
        .iter()
        .filter(|tok| !matches!(tok, Token::Whitespace(_)))
        .collect();

    let mut targets = Vec::new();
    let mut at_stmt_head = true;
    let mut idx = 0usize;
    while idx < significant.len() {
        let tok = significant[idx];
        match tok {
            Token::SemiColon => {
                at_stmt_head = true;
                idx += 1;
            }
            Token::Word(Word {
                value,
                quote_style: None,
                ..
            }) if at_stmt_head => {
                let kw = value.to_ascii_uppercase();
                match kw.as_str() {
                    "BEGIN" | "THEN" | "ELSE" | "LOOP" => {
                        at_stmt_head = true;
                        idx += 1;
                    }
                    "EXECUTE" | "CALL" | "CREATE" | "ALTER" | "DROP" => {
                        return Err(GuardedWriteError::UnverifiableWriteClosure {
                            table: wire_table.to_string(),
                            detail: format!(
                                "PostgreSQL trigger function contains `{kw}` statement; cannot verify absence of foreign/temp table mutations"
                            ),
                        });
                    }
                    "INSERT" | "UPDATE" | "DELETE" | "TRUNCATE" => {
                        let start = idx;
                        while idx < significant.len() && !matches!(significant[idx], Token::SemiColon)
                        {
                            idx += 1;
                        }
                        let sub_sql = significant[start..idx]
                            .iter()
                            .map(ToString::to_string)
                            .collect::<Vec<_>>()
                            .join(" ");
                        let stmts = Parser::parse_sql(&dialect, &sub_sql).map_err(|e| {
                            GuardedWriteError::UnverifiableWriteClosure {
                                table: wire_table.to_string(),
                                detail: format!(
                                    "failed to parse DML statement inside PostgreSQL trigger (`{sub_sql}`): {e}"
                                ),
                            }
                        })?;
                        let mut visitor = PgTriggerDmlVisitor {
                            default_schema,
                            wire_trigger: wire_table,
                            targets: Vec::new(),
                        };
                        if let ControlFlow::Break(err) = stmts.visit(&mut visitor) {
                            return Err(err);
                        }
                        targets.extend(visitor.targets);
                        at_stmt_head = true;
                    }
                    _ => {
                        at_stmt_head = false;
                        idx += 1;
                    }
                }
            }
            Token::Word(Word {
                value,
                quote_style: None,
                ..
            }) => {
                if matches!(
                    value.to_ascii_uppercase().as_str(),
                    "BEGIN" | "THEN" | "ELSE" | "LOOP"
                ) {
                    at_stmt_head = true;
                }
                idx += 1;
            }
            _ => {
                at_stmt_head = false;
                idx += 1;
            }
        }
    }
    Ok(targets)
}

async fn verify_postgres_write_closure(
    conn: &mut PgConnection,
    active_schema: &str,
    resolved: &QualifiedTableRef,
) -> Result<(), GuardedWriteError> {
    let trig_rows: Vec<(String, String, String, String)> = sqlx::query_as(
        "SELECT n.nspname::text, c.relname::text, l.lanname::text, p.prosrc::text \
         FROM pg_catalog.pg_trigger t \
         JOIN pg_catalog.pg_class c ON c.oid = t.tgrelid \
         JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace \
         JOIN pg_catalog.pg_proc p ON p.oid = t.tgfoid \
         JOIN pg_catalog.pg_language l ON l.oid = p.prolang \
         WHERE NOT t.tgisinternal AND t.tgenabled <> 'D' \
           AND n.nspname NOT IN ('pg_catalog', 'information_schema') \
           AND n.nspname NOT LIKE 'pg_toast%'",
    )
    .fetch_all(&mut *conn)
    .await?;

    let fk_rows: Vec<(String, String, String, String)> = sqlx::query_as(
        "SELECT pn.nspname::text, pc.relname::text, cn.nspname::text, cc.relname::text \
         FROM pg_catalog.pg_constraint fk \
         JOIN pg_catalog.pg_class pc ON pc.oid = fk.confrelid \
         JOIN pg_catalog.pg_namespace pn ON pn.oid = pc.relnamespace \
         JOIN pg_catalog.pg_class cc ON cc.oid = fk.conrelid \
         JOIN pg_catalog.pg_namespace cn ON cn.oid = cc.relnamespace \
         WHERE fk.contype = 'f' \
           AND (fk.confupdtype IN ('c', 'n', 'd') OR fk.confdeltype IN ('c', 'n', 'd'))",
    )
    .fetch_all(&mut *conn)
    .await?;

    if trig_rows.is_empty() && fk_rows.is_empty() {
        return Ok(());
    }

    let rel_rows: Vec<(String, String, String, String, bool)> = sqlx::query_as(
        "SELECT n.nspname::text, c.relname::text, c.relkind::text, c.relpersistence::text, \
                (n.oid = pg_catalog.pg_my_temp_schema()) \
         FROM pg_catalog.pg_class c \
         JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace \
         WHERE n.nspname NOT IN ('pg_catalog', 'information_schema') \
           AND n.nspname NOT LIKE 'pg_toast%' \
           AND c.relkind IN ('r', 'p', 'v', 'm', 'f')",
    )
    .fetch_all(&mut *conn)
    .await?;

    let mut rel_meta: BTreeMap<(String, String), (String, String)> = BTreeMap::new();
    let mut temp_rel_meta: BTreeMap<String, (String, String)> = BTreeMap::new();
    for (nsp, rel, kind, persist, is_my_temp) in rel_rows {
        if is_my_temp {
            temp_rel_meta.insert(rel.clone(), (kind.clone(), persist.clone()));
        }
        rel_meta.insert((nsp, rel), (kind, persist));
    }

    let root_schema = resolved
        .schema
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or(active_schema)
        .to_string();
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert((root_schema.clone(), resolved.table.clone()));
    queue.push_back((root_schema, resolved.table.clone()));

    while let Some((sch, tbl)) = queue.pop_front() {
        let wire_tbl = if sch == active_schema {
            tbl.clone()
        } else {
            format!("{sch}.{tbl}")
        };
        if sch == "pg_temp" || sch.starts_with("pg_temp_") {
            return Err(GuardedWriteError::UnverifiableWriteClosure {
                table: wire_tbl,
                detail: "reachable PostgreSQL temporary relation (`pg_temp`) may carry ON COMMIT DELETE ROWS / DROP actions outside pre-commit row accounting"
                    .to_string(),
            });
        }

        // In PostgreSQL, an unqualified name inside `active_schema` resolves to `pg_temp` first if a
        // session-local temporary relation with the same `relname` shadows `active_schema`!
        let meta_opt = if sch == active_schema && temp_rel_meta.contains_key(&tbl) {
            temp_rel_meta.get(&tbl)
        } else {
            rel_meta.get(&(sch.clone(), tbl.clone()))
        };
        if let Some((rk, persist)) = meta_opt {
            if rk == "f" {
                return Err(GuardedWriteError::UnverifiableWriteClosure {
                    table: wire_tbl,
                    detail: "reachable PostgreSQL foreign table (`relkind = 'f'`) cannot guarantee transactional rollback or pg_stat_xact_user_tables row accounting"
                        .to_string(),
                });
            }
            if persist == "t" {
                return Err(GuardedWriteError::UnverifiableWriteClosure {
                    table: wire_tbl,
                    detail: "reachable PostgreSQL temporary relation (`relpersistence = 't'`) may carry ON COMMIT DELETE ROWS / DROP actions outside pre-commit row accounting"
                        .to_string(),
                });
            }
        }

        for (ps, pt, cs, ct) in &fk_rows {
            if ps == &sch && pt == &tbl && visited.insert((cs.clone(), ct.clone())) {
                queue.push_back((cs.clone(), ct.clone()));
            }
        }
        for (ts, tt, lan, prosrc) in &trig_rows {
            if ts == &sch && tt == &tbl {
                for (ns, nt) in extract_pg_trigger_dml_targets(active_schema, &wire_tbl, lan, prosrc)?
                {
                    if visited.insert((ns.clone(), nt.clone())) {
                        queue.push_back((ns, nt));
                    }
                }
            }
        }
    }

    Ok(())
}

pub(crate) async fn run_postgres_write(
    conn: &mut PgConnection,
    args: &WriteTxArgs<'_>,
) -> std::result::Result<(usize, BTreeSet<QualifiedTableRef>), GuardedWriteError> {
    let active: String = sqlx::query_scalar("SELECT COALESCE(current_schema(), 'public')")
        .fetch_one(&mut *conn)
        .await?;
    let resolved = verify_resolved_target(SqlDialectKind::Postgres, &active, args)?;
    if resolved
        .schema
        .as_deref()
        .is_some_and(|s| s == "pg_temp" || s.starts_with("pg_temp_"))
    {
        return Err(GuardedWriteError::UnverifiableWriteClosure {
            table: resolved.to_wire_target(),
            detail: "temporary relation (`pg_temp`) may carry ON COMMIT DELETE ROWS / DROP actions outside pre-commit row accounting"
                .to_string(),
        });
    }
    let target_meta: Option<(String, String)> = sqlx::query_as(
        "SELECT relkind::text, relpersistence::text FROM pg_catalog.pg_class WHERE oid = pg_catalog.to_regclass($1)",
    )
    .bind(args.stmt_ref.quoted(SqlDialectKind::Postgres))
    .fetch_optional(&mut *conn)
    .await?;
    if let Some((ref rk, ref persist)) = target_meta {
        reject_view(rk == "v" || rk == "m", &resolved)?;
        let wire_target = if resolved.schema.as_deref() == Some(active.as_str()) {
            resolved.table.clone()
        } else {
            resolved.to_wire_target()
        };
        if rk == "f" {
            return Err(GuardedWriteError::UnverifiableWriteClosure {
                table: wire_target,
                detail: "foreign table (`relkind = 'f'`) cannot guarantee transactional rollback or pg_stat_xact_user_tables row accounting"
                    .to_string(),
            });
        }
        if persist == "t" {
            return Err(GuardedWriteError::UnverifiableWriteClosure {
                table: wire_target,
                detail: "temporary relation (`relpersistence = 't'`) may carry ON COMMIT DELETE ROWS / DROP actions outside pre-commit row accounting"
                    .to_string(),
            });
        }
    }

    verify_postgres_write_closure(&mut *conn, &active, &resolved).await?;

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
    // Fire all queued `DEFERRABLE INITIALLY DEFERRED` constraint triggers and deferred FK/unique
    // checks inside the transaction strictly BEFORE sampling `pg1` and checking `max_write_rows`!
    sqlx::raw_sql("SET CONSTRAINTS ALL IMMEDIATE")
        .execute(&mut *conn)
        .await?;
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

    // Prove metadata-visibility privileges (`SHOW GRANTS`) and enforce transactional `InnoDB`
    // across the entire write-reachability closure `T_reach(target)` (expanding any trigger-targeted
    // views into their backing base tables) BEFORE executing `args.sql`.
    let grants = query_mysql_session_grants(&mut *conn, &active).await?;
    let closure =
        discover_and_verify_mysql_write_closure(&mut *conn, &active, &resolved, &grants).await?;
    let root_pair = (root_schema, resolved.table.clone());
    let pre_probes = if !closure.cascade_or_trigger_targets.is_empty() {
        snapshot_mysql_pre_write_probes(
            &mut *conn,
            &active,
            &closure.cascade_or_trigger_targets,
            args.max_write_rows,
        )
        .await?
    } else {
        Vec::new()
    };

    let done = sqlx::query(args.sql).execute(&mut *conn).await?;
    let drv_affected = usize::try_from(done.rows_affected()).unwrap_or(usize::MAX);
    let (total_affected, mut mutated_tables) = if !pre_probes.is_empty() {
        evaluate_mysql_post_write_deltas(
            &mut *conn,
            &active,
            &root_pair,
            drv_affected,
            &pre_probes,
            args.max_write_rows,
        )
        .await?
    } else {
        (drv_affected, BTreeSet::new())
    };
    let n = finish_write_checks(total_affected, args)?;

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

    Ok((n, mutated_tables))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pg_trigger_dml_extractor_parses_plpgsql_blocks_and_rejects_dynamic_execute() {
        let targets = extract_pg_trigger_dml_targets(
            "public",
            "orders",
            "plpgsql",
            "BEGIN IF NEW.id > 0 THEN INSERT INTO audit_log(id) VALUES (NEW.id); UPDATE archive.rollup SET n = n + 1; END IF; RETURN NEW; END;",
        )
        .unwrap();
        assert_eq!(
            targets,
            vec![
                ("public".to_string(), "audit_log".to_string()),
                ("archive".to_string(), "rollup".to_string()),
            ]
        );

        let dyn_err = extract_pg_trigger_dml_targets(
            "public",
            "orders",
            "plpgsql",
            "BEGIN EXECUTE 'INSERT INTO ext_fdw VALUES (1)'; RETURN NEW; END;",
        )
        .unwrap_err();
        assert!(matches!(
            dyn_err,
            GuardedWriteError::UnverifiableWriteClosure { .. }
        ));
    }
}
