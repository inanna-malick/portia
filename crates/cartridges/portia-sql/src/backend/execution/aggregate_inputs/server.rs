//! Single-pass witness for an ordinary scalar aggregate on PostgreSQL and MySQL.
//! Materialization gives the native aggregate and the hidden NULL counter the very same value,
//! including when the user's operand is volatile. Only the original columns enter output budgets.
use crate::{NullElimination, SqlDialectKind};
mod shape;

use sqlx::{Column, Connection, Executor, MySqlConnection, PgConnection, Row, Statement as _};
use std::cell::Cell;

pub(in crate::backend::execution) struct ServerAggregate {
    sql: String,
    functions: Vec<String>,
    operators: Vec<String>,
    relations: Vec<sqlparser::ast::ObjectName>,
    observed: Cell<Option<bool>>,
}

impl ServerAggregate {
    pub async fn postgres(
        conn: &mut PgConnection,
        original: &str,
        ty: &sqlx::postgres::PgTypeInfo,
    ) -> Option<Self> {
        let plan = Self::plan(original, SqlDialectKind::Postgres)?;
        // A failed optional Describe must not poison the user's read-only transaction.
        let mut probe = conn.begin().await.ok()?;
        let valid = async {
            // PostgreSQL permits overloads of both functions and operators in search_path.
            // Preserve the original statement if a user-defined implementation could win.
            let shadowed: bool = sqlx::query_scalar(
                "SELECT EXISTS (
                    SELECT FROM pg_catalog.pg_proc p JOIN pg_catalog.pg_namespace n ON p.pronamespace=n.oid
                    WHERE p.proname::text=ANY($1) AND p.oid >= 16384 AND n.nspname=ANY(pg_catalog.current_schemas(true))
                 ) OR EXISTS (
                    SELECT FROM pg_catalog.pg_operator o JOIN pg_catalog.pg_namespace n ON o.oprnamespace=n.oid
                    WHERE o.oprname::text=ANY($2) AND o.oid >= 16384 AND n.nspname=ANY(pg_catalog.current_schemas(true))
                 )",
            ).bind(&plan.functions).bind(&plan.operators).fetch_one(&mut *probe).await?;
            if shadowed {
                return Ok(false);
            }
            for relation in &plan.relations {
                // A view, row policy, foreign scan or generated expression can observe its
                // enclosing statement. Retain the original execution on such inputs.
                // Existing SELECT privileges suffice. Opening the relation in this transaction
                // holds the access-share lock without executing user code in a view.
                sqlx::raw_sql(&format!("LOCK TABLE ONLY {relation} IN ACCESS SHARE MODE")).execute(&mut *probe).await?;
                let plain: bool = sqlx::query_scalar(
                    "SELECT EXISTS (
                        SELECT FROM pg_catalog.pg_class c
                        JOIN pg_catalog.pg_namespace n ON c.relnamespace=n.oid
                        WHERE c.oid=pg_catalog.to_regclass($1) AND c.relkind='r'
                        AND n.nspname NOT IN ('pg_catalog','information_schema')
                        AND NOT c.relrowsecurity AND NOT c.relhassubclass
                        AND NOT EXISTS (SELECT FROM pg_catalog.pg_attribute a WHERE a.attrelid=c.oid
                            AND a.attnum>0 AND NOT a.attisdropped
                            AND (a.atttypid >= 16384 OR a.attgenerated NOT IN ('','s')))
                     )",
                ).bind(relation.to_string()).fetch_one(&mut *probe).await?;
                if !plain {
                    return Ok(false);
                }
            }
            let description = probe.prepare(&plan.sql).await?;
            Ok::<_,sqlx::Error>(description.columns().len()==2 && description.columns()[0].type_info()==ty)
        }.await;
        if valid.unwrap_or(false) {
            probe.commit().await.ok()?;
            Some(plan)
        } else {
            probe.rollback().await.ok()?;
            None
        }
    }

    /// Run before the regular connection-id and timeout statements: even a fallback view can
    /// read ROW_COUNT()/FOUND_ROWS(), and must see the driver's usual session diagnostics.
    pub async fn mysql_inputs(conn: &mut MySqlConnection, original: &str) -> Option<Self> {
        let plan = Self::plan(original, SqlDialectKind::MySql)?;
        for relation in &plan.relations {
            // information_schema does not uniquely identify a temporary table shadowing a
            // permanent namesake. SHOW CREATE resolves the same connection-local relation
            // as the user's statement and describes a view without invoking its expressions.
            let definition = sqlx::raw_sql(&format!("SHOW CREATE TABLE {relation}"))
                .fetch_one(&mut *conn)
                .await
                .ok()?;
            let ddl: String = definition.try_get("Create Table").ok()?;
            if !Self::is_persistent_mysql_table(&ddl) {
                return None;
            }
            sqlx::raw_sql(&format!("SELECT 1 FROM {relation} LIMIT 0"))
                .execute(&mut *conn)
                .await
                .ok()?;
            let (schema, name) = match relation.0.as_slice() {
                [name] => (None, &name.value),
                [schema, name] => (Some(&schema.value), &name.value),
                _ => return None,
            };
            let plain: i64 = sqlx::query_scalar(
                "SELECT CAST(EXISTS (
                    SELECT 1 FROM information_schema.tables t
                    WHERE BINARY t.table_schema=BINARY COALESCE(?, DATABASE()) AND BINARY t.table_name=BINARY ?
                    AND t.table_type='BASE TABLE'
                    AND t.engine IN ('InnoDB','MyISAM','Aria','MEMORY')
                    AND NOT EXISTS (SELECT 1 FROM information_schema.columns c
                        WHERE c.table_schema=t.table_schema AND c.table_name=t.table_name
                        AND (c.extra LIKE '%VIRTUAL%' OR c.data_type NOT IN (
                            'tinyint','smallint','mediumint','int','bigint','decimal','float','double',
                            'char','varchar','tinytext','text','mediumtext','longtext')) )
                ) AS SIGNED)",
            )
            .bind(schema)
            .bind(name)
            .fetch_one(&mut *conn)
            .await
            .ok()?;
            if plain != 1 {
                return None;
            }
        }
        Some(plan)
    }

    pub async fn mysql_result(
        self,
        conn: &mut MySqlConnection,
        ty: &sqlx::mysql::MySqlTypeInfo,
    ) -> Option<Self> {
        let description = conn.prepare(&self.sql).await.ok()?;
        (description.columns().len() == 2 && description.columns()[0].type_info() == ty)
            .then_some(self)
    }

    pub fn sql<'a>(plan: Option<&'a Self>, original: &'a str) -> &'a str {
        plan.map_or(original, |p| p.sql.as_str())
    }
    pub fn postgres_row(
        plan: Option<&Self>,
        row: sqlx::postgres::PgRow,
    ) -> anyhow::Result<(Vec<serde_json::Value>, usize)> {
        if let Some(plan) = plan {
            plan.observed.set(Some(row.try_get::<bool, _>(1)?));
            super::super::row_decode::decode_postgres_prefix(&row, 1)
        } else {
            super::super::row_decode::decode_postgres_row_cells(&row)
        }
    }
    pub fn mysql_row(
        plan: Option<&Self>,
        row: sqlx::mysql::MySqlRow,
    ) -> anyhow::Result<(Vec<serde_json::Value>, usize)> {
        if let Some(plan) = plan {
            plan.observed
                .set(Some(row.try_get_unchecked::<i64, _>(1)? != 0));
            super::super::row_decode::decode_mysql_prefix(&row, 1)
        } else {
            super::super::row_decode::decode_mysql_row_cells(&row)
        }
    }
    pub fn finish(plan: Option<&Self>, complete: bool) -> NullElimination {
        match plan.and_then(|p| p.observed.get()).filter(|_| complete) {
            Some(true) => NullElimination::Eliminated,
            Some(false) => NullElimination::NoNullSeen,
            None => NullElimination::Unobserved,
        }
    }
}
