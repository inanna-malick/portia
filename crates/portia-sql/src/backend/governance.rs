//! Steward protected-row multiset digests (`O(1)` memory across all governed tables),
//! schema-qualified target verification, and cascade-/trigger-aware write row accounting.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};

use futures::TryStreamExt;
use portia_core::domain::PolicyState;
use portia_core::StewardAuthState;
use sqlx::{MySqlConnection, PgConnection, Row, SqliteConnection};

use crate::engine::QualifiedTableRef;
use crate::relational_ast::SqlColumnRef;

use super::row_decode::{
    fold_mysql_protected_row, fold_postgres_protected_row, fold_sqlite_protected_row,
};
use super::target::SqlDialectKind;
use super::{
    build_steward_tier_count_sql, enforce_steward_tier_counts, policy_sql_in_list,
    GuardedWriteError, ProtectedRowMultisetDigest, WriteScopeProbe,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GovernedTableSpec {
    pub dialect: SqlDialectKind,
    pub schema: String,
    pub table: String,
    pub all_cols: Vec<String>,
    pub policy_cols: Vec<String>,
}

impl GovernedTableSpec {
    #[must_use]
    pub fn qref(&self) -> QualifiedTableRef {
        QualifiedTableRef {
            schema: (!self.schema.is_empty()).then(|| self.schema.clone()),
            table: self.table.clone(),
        }
    }

    #[must_use]
    pub fn snapshot_key(&self) -> (String, String) {
        match self.dialect {
            SqlDialectKind::Sqlite => (
                self.schema.to_ascii_lowercase(),
                self.table.to_ascii_lowercase(),
            ),
            SqlDialectKind::Postgres | SqlDialectKind::MySql => {
                (self.schema.clone(), self.table.clone())
            }
        }
    }

    #[must_use]
    pub fn matches_resolved(&self, resolved: &QualifiedTableRef) -> bool {
        match self.dialect {
            SqlDialectKind::Sqlite => {
                self.table.eq_ignore_ascii_case(&resolved.table)
                    && resolved
                        .schema
                        .as_deref()
                        .is_none_or(|s| self.schema.eq_ignore_ascii_case(s))
            }
            SqlDialectKind::Postgres | SqlDialectKind::MySql => {
                self.table == resolved.table
                    && resolved.schema.as_deref().is_none_or(|s| self.schema == s)
            }
        }
    }

    #[must_use]
    pub fn display(&self) -> String {
        if self.schema.is_empty()
            || (self.dialect == SqlDialectKind::Sqlite
                && self.schema.eq_ignore_ascii_case("main"))
        {
            self.table.clone()
        } else {
            format!("{}.{}", self.schema, self.table)
        }
    }

    #[must_use]
    fn protected_rows_select_sql(&self) -> String {
        let (cast_txt, cast_int) = (
            self.dialect.text_cast_type(),
            self.dialect.bigint_cast_type(),
        );
        let (deny_in, ask_in) = (
            policy_sql_in_list(PolicyState::DENY_SQL_LITERALS),
            policy_sql_in_list(PolicyState::ASK_SQL_LITERALS),
        );
        let (mut deny_preds, mut ask_preds) = (Vec::new(), Vec::new());
        for col in &self.policy_cols {
            let norm = format!("UPPER(TRIM(CAST({} AS {cast_txt})))", self.dialect.quote_ident(col));
            deny_preds.push(format!("{norm} IN ({deny_in})"));
            ask_preds.push(format!("{norm} IN ({ask_in})"));
        }
        let (deny_or, ask_or) = (deny_preds.join(" OR "), ask_preds.join(" OR "));
        let mut proj = vec![format!(
            "CAST(CASE WHEN ({deny_or}) THEN 2 ELSE 1 END AS {cast_int})"
        )];
        if self.dialect == SqlDialectKind::Postgres {
            proj.push("ctid::text".to_string());
        }
        proj.extend(self.all_cols.iter().map(|c| self.dialect.quote_ident(c)));
        format!(
            "SELECT {} FROM {} WHERE ({deny_or}) OR ({ask_or})",
            proj.join(", "),
            self.qref().quoted(self.dialect)
        )
    }
}

pub(crate) type SnapshotMap = BTreeMap<
    (String, String),
    (
        GovernedTableSpec,
        ProtectedRowMultisetDigest,
        ProtectedRowMultisetDigest,
    ),
>;

pub(crate) struct WriteTxArgs<'a> {
    pub sql: &'a str,
    pub stmt_ref: &'a QualifiedTableRef,
    pub expected_ref: &'a QualifiedTableRef,
    pub scope_probe: &'a WriteScopeProbe,
    pub max_write_rows: usize,
    pub policy_cols: &'a [String],
    pub auth: StewardAuthState,
    pub cancel_flag: Option<&'a AtomicBool>,
}

pub(crate) fn build_governed_specs(
    dialect: SqlDialectKind,
    grouped: BTreeMap<(String, String), Vec<String>>,
    specs: &[String],
) -> Vec<GovernedTableSpec> {
    let parsed_specs: Vec<SqlColumnRef> = specs
        .iter()
        .filter_map(|spec| SqlColumnRef::parse_policy_column_spec(spec))
        .collect();
    if parsed_specs.is_empty() {
        return Vec::new();
    }
    grouped
        .into_iter()
        .filter_map(|((schema, table), all_cols)| {
            let policy_cols: Vec<String> = all_cols
                .iter()
                .filter(|col| {
                    parsed_specs
                        .iter()
                        .any(|cref| cref.matches_table_and_column_for_dialect(&table, col, dialect))
                })
                .cloned()
                .collect();
            (!policy_cols.is_empty()).then_some(GovernedTableSpec {
                dialect,
                schema,
                table,
                all_cols,
                policy_cols,
            })
        })
        .collect()
}

pub(crate) fn verify_resolved_target_and_scope(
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
    let resolved = QualifiedTableRef {
        schema: (!stmt_sch.is_empty()).then(|| stmt_sch.to_string()),
        table: args.stmt_ref.table.clone(),
    };
    if !args.policy_cols.is_empty()
        && matches!(args.scope_probe, WriteScopeProbe::JoinedOrFromClause)
    {
        return Err(GuardedWriteError::StewardUnsupportedMultiTableWrite {
            table: resolved.to_string(),
        });
    }
    Ok(resolved)
}

pub(crate) fn find_target_spec<'a>(
    specs: &'a [GovernedTableSpec],
    resolved: &QualifiedTableRef,
) -> Option<&'a GovernedTableSpec> {
    specs.iter().find(|s| s.matches_resolved(resolved))
}

pub(crate) fn verify_protected_snapshots(
    before: &SnapshotMap,
    after: &SnapshotMap,
    auth: StewardAuthState,
) -> std::result::Result<(), GuardedWriteError> {
    let keys: BTreeSet<(String, String)> = before.keys().chain(after.keys()).cloned().collect();
    for k in &keys {
        let (b, a) = (before.get(k), after.get(k));
        let Some(spec) = a.or(b).map(|(s, _, _)| s) else {
            continue;
        };
        if a.map_or_else(ProtectedRowMultisetDigest::default, |(_, d, _)| *d)
            != b.map_or_else(ProtectedRowMultisetDigest::default, |(_, d, _)| *d)
        {
            return Err(GuardedWriteError::StewardRowDenied {
                table: spec.display(),
            });
        }
    }
    if !auth.is_granted() {
        for k in &keys {
            let (b, a) = (before.get(k), after.get(k));
            let Some(spec) = a.or(b).map(|(s, _, _)| s) else {
                continue;
            };
            if a.map_or_else(ProtectedRowMultisetDigest::default, |(_, _, d)| *d)
                != b.map_or_else(ProtectedRowMultisetDigest::default, |(_, _, d)| *d)
            {
                return Err(GuardedWriteError::StewardApprovalRequired {
                    table: spec.display(),
                    auth,
                });
            }
        }
    }
    Ok(())
}

async fn snapshot_sqlite(
    conn: &mut SqliteConnection,
    pcols: &[String],
) -> std::result::Result<(Vec<GovernedTableSpec>, SnapshotMap), GuardedWriteError> {
    let names: Vec<String> = sqlx::query_scalar(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name",
    )
    .fetch_all(&mut *conn)
    .await?;
    let mut grouped = BTreeMap::new();
    for n in names {
        let cols: Vec<String> = sqlx::query(&format!(
            "PRAGMA table_info({})",
            SqlDialectKind::Sqlite.quote_ident(&n)
        ))
        .fetch_all(&mut *conn)
        .await?
        .into_iter()
        .filter_map(|r| r.try_get(1).ok())
        .collect();
        grouped.insert(("main".to_string(), n), cols);
    }
    let (specs, mut snaps) = (
        build_governed_specs(SqlDialectKind::Sqlite, grouped, pcols),
        BTreeMap::new(),
    );
    for spec in &specs {
        let (mut deny, mut ask, sql) = (
            ProtectedRowMultisetDigest::default(),
            ProtectedRowMultisetDigest::default(),
            spec.protected_rows_select_sql(),
        );
        {
            let mut st = sqlx::query(&sql).fetch(&mut *conn);
            while let Some(row) = st.try_next().await? {
                fold_sqlite_protected_row(&row, &mut deny, &mut ask)?;
            }
        }
        snaps.insert(spec.snapshot_key(), (spec.clone(), deny, ask));
    }
    Ok((specs, snaps))
}

async fn snapshot_postgres(
    conn: &mut PgConnection,
    pcols: &[String],
) -> std::result::Result<(Vec<GovernedTableSpec>, SnapshotMap), GuardedWriteError> {
    let rows: Vec<(String, String, String)> = sqlx::query_as(
        "SELECT t.table_schema, c.table_name, c.column_name \
         FROM information_schema.tables t \
         JOIN information_schema.columns c ON t.table_schema = c.table_schema AND t.table_name = c.table_name \
         WHERE t.table_type = 'BASE TABLE' \
           AND t.table_schema NOT IN ('pg_catalog', 'information_schema') \
           AND t.table_schema NOT LIKE 'pg_toast%' \
         ORDER BY t.table_schema, c.table_name, c.ordinal_position",
    )
    .fetch_all(&mut *conn)
    .await?;
    let mut grouped: BTreeMap<(String, String), Vec<String>> = BTreeMap::new();
    for (s, t, c) in rows {
        grouped.entry((s, t)).or_default().push(c);
    }
    let (specs, mut snaps) = (
        build_governed_specs(SqlDialectKind::Postgres, grouped, pcols),
        BTreeMap::new(),
    );
    for spec in &specs {
        let (mut deny, mut ask, sql) = (
            ProtectedRowMultisetDigest::default(),
            ProtectedRowMultisetDigest::default(),
            spec.protected_rows_select_sql(),
        );
        {
            let mut st = sqlx::query(&sql).fetch(&mut *conn);
            while let Some(row) = st.try_next().await? {
                fold_postgres_protected_row(&row, &mut deny, &mut ask)?;
            }
        }
        snaps.insert(spec.snapshot_key(), (spec.clone(), deny, ask));
    }
    Ok((specs, snaps))
}

async fn snapshot_mysql(
    conn: &mut MySqlConnection,
    pcols: &[String],
) -> std::result::Result<(Vec<GovernedTableSpec>, SnapshotMap), GuardedWriteError> {
    let rows: Vec<(String, String, String)> = sqlx::query_as(
        "SELECT t.TABLE_SCHEMA, c.TABLE_NAME, c.COLUMN_NAME \
         FROM information_schema.tables t \
         JOIN information_schema.columns c ON t.TABLE_SCHEMA = c.TABLE_SCHEMA AND t.TABLE_NAME = c.TABLE_NAME \
         WHERE t.TABLE_TYPE = 'BASE TABLE' \
           AND t.TABLE_SCHEMA = DATABASE() \
         ORDER BY t.TABLE_SCHEMA, c.TABLE_NAME, c.ORDINAL_POSITION",
    )
    .fetch_all(&mut *conn)
    .await?;
    let mut grouped: BTreeMap<(String, String), Vec<String>> = BTreeMap::new();
    for (s, t, c) in rows {
        grouped.entry((s, t)).or_default().push(c);
    }
    let (specs, mut snaps) = (
        build_governed_specs(SqlDialectKind::MySql, grouped, pcols),
        BTreeMap::new(),
    );
    for spec in &specs {
        let (mut deny, mut ask, sql) = (
            ProtectedRowMultisetDigest::default(),
            ProtectedRowMultisetDigest::default(),
            spec.protected_rows_select_sql(),
        );
        {
            let mut st = sqlx::query(&sql).fetch(&mut *conn);
            while let Some(row) = st.try_next().await? {
                fold_mysql_protected_row(&row, &mut deny, &mut ask)?;
            }
        }
        snaps.insert(spec.snapshot_key(), (spec.clone(), deny, ask));
    }
    Ok((specs, snaps))
}

fn scoped_pre_sql_and_display(
    dialect: SqlDialectKind,
    specs: &[GovernedTableSpec],
    resolved: &QualifiedTableRef,
    probe: &WriteScopeProbe,
) -> Option<(String, String)> {
    let (tspec, WriteScopeProbe::SingleTableWhere { alias, where_sql }) =
        (find_target_spec(specs, resolved)?, probe)
    else {
        return None;
    };
    Some((
        build_steward_tier_count_sql(
            dialect,
            &tspec.qref(),
            &tspec.policy_cols,
            alias.as_deref(),
            where_sql.as_deref(),
        ),
        tspec.display(),
    ))
}

fn finish_write_checks(
    affected: usize,
    args: &WriteTxArgs<'_>,
    before_snaps: Option<&SnapshotMap>,
    after_snaps: Option<&SnapshotMap>,
) -> std::result::Result<usize, GuardedWriteError> {
    if let (Some(b), Some(a)) = (before_snaps, after_snaps) {
        verify_protected_snapshots(b, a, args.auth)?;
    }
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
    let resolved = verify_resolved_target_and_scope(SqlDialectKind::Sqlite, "main", args)?;
    let mut before = None;
    if !args.policy_cols.is_empty() {
        let (specs, snaps) = snapshot_sqlite(conn, args.policy_cols).await?;
        if let Some((pre_sql, disp)) =
            scoped_pre_sql_and_display(SqlDialectKind::Sqlite, &specs, &resolved, args.scope_probe)
        {
            let (d, a): (i64, i64) = sqlx::query_as(&pre_sql).fetch_one(&mut *conn).await?;
            enforce_steward_tier_counts(d, a, &disp, args.auth)?;
        }
        before = Some(snaps);
    }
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
    let after = if before.is_some() {
        Some(snapshot_sqlite(conn, args.policy_cols).await?.1)
    } else {
        None
    };
    finish_write_checks(affected, args, before.as_ref(), after.as_ref())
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
    let resolved = verify_resolved_target_and_scope(SqlDialectKind::Postgres, &active, args)?;
    let mut before = None;
    if !args.policy_cols.is_empty() {
        let (specs, snaps) = snapshot_postgres(conn, args.policy_cols).await?;
        if let Some((pre_sql, disp)) = scoped_pre_sql_and_display(
            SqlDialectKind::Postgres,
            &specs,
            &resolved,
            args.scope_probe,
        ) {
            let (d, a): (i64, i64) = sqlx::query_as(&pre_sql).fetch_one(&mut *conn).await?;
            enforce_steward_tier_counts(d, a, &disp, args.auth)?;
        }
        before = Some(snaps);
    }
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
    let after = if before.is_some() {
        Some(snapshot_postgres(conn, args.policy_cols).await?.1)
    } else {
        None
    };
    finish_write_checks(affected, args, before.as_ref(), after.as_ref())?;
    Ok((affected, mutated_tables))
}

pub(crate) async fn run_mysql_write(
    conn: &mut MySqlConnection,
    args: &WriteTxArgs<'_>,
) -> std::result::Result<(usize, BTreeSet<QualifiedTableRef>), GuardedWriteError> {
    let active: String = sqlx::query_scalar("SELECT COALESCE(DATABASE(), '')")
        .fetch_one(&mut *conn)
        .await?;
    let resolved = verify_resolved_target_and_scope(SqlDialectKind::MySql, &active, args)?;
    let mut before = None;
    if !args.policy_cols.is_empty() {
        let (specs, snaps) = snapshot_mysql(conn, args.policy_cols).await?;
        if let Some((pre_sql, disp)) =
            scoped_pre_sql_and_display(SqlDialectKind::MySql, &specs, &resolved, args.scope_probe)
        {
            let (d, a): (i64, i64) = sqlx::query_as(&pre_sql).fetch_one(&mut *conn).await?;
            enforce_steward_tier_counts(d, a, &disp, args.auth)?;
        }
        before = Some(snaps);
    }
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
    let after = if before.is_some() {
        Some(snapshot_mysql(conn, args.policy_cols).await?.1)
    } else {
        None
    };
    let n = finish_write_checks(affected, args, before.as_ref(), after.as_ref())?;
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
