//! Project authored bank SQL onto its native execution dialect.

use std::{collections::BTreeMap, ops::ControlFlow};

use anyhow::{Context, Result};
use portia_sql::{
    parse_normalized_probe_command_typed_for_dialect, NormalizedProbeCommand, SqlDialectKind,
    TableSchema,
};
use sqlparser::{
    ast::{
        AssignmentTarget, DataType, Expr, Ident, ObjectName, Statement, TableFactor, Value,
        VisitMut, VisitorMut,
    },
    parser::Parser,
};

use super::ProceduralSqlWorld;
use crate::procedural_sql::{
    qi, schema::causal::domains::rollup, DbProjectionOp, ExternalTransferFixture,
};

impl ProceduralSqlWorld {
    /// Render SQL from the authored bank for its execution dialect. Submitted SQL goes
    /// directly to the dialect's binder, which enforces PostgreSQL identifier folding.
    pub fn reference_sql_for_dialect(&self, sql: &str, dialect: SqlDialectKind) -> Result<String> {
        match (dialect, self.causal_state().projection) {
            (
                SqlDialectKind::Postgres,
                DbProjectionOp::Transfer {
                    fixture: ExternalTransferFixture::Chinook,
                    ..
                },
            ) => postgres_chinook_sql(sql, self.operational_schemas()),
            (SqlDialectKind::Postgres, DbProjectionOp::Rollup { .. }) => {
                let [period, _, _, _, closed] = rollup::names(self.operational()).period;
                postgres_period_close_sql(sql, period, closed)
            }
            _ => Ok(sql.to_owned()),
        }
    }
}

/// A CASE whose arms are bare string literals and NULL resolves to TEXT in PostgreSQL.
/// Give the rollup mutant's date literal the physical type of the closing-date column.
fn postgres_period_close_sql(sql: &str, period: &str, closed: &str) -> Result<String> {
    if parse_normalized_probe_command_typed_for_dialect(sql, SqlDialectKind::Postgres)?.is_some() {
        return Ok(sql.to_owned());
    }
    project_statements(sql, |statements| {
        let mut changed = false;
        for statement in statements {
            let Statement::Update {
                table, assignments, ..
            } = statement
            else {
                continue;
            };
            let TableFactor::Table { name, .. } = &table.relation else {
                continue;
            };
            if name.0.last().is_none_or(|ident| ident.value != period) {
                continue;
            }
            for assignment in assignments {
                let AssignmentTarget::ColumnName(column) = &assignment.target else {
                    continue;
                };
                let Expr::Case { results, .. } = &mut assignment.value else {
                    continue;
                };
                if column.0.last().is_some_and(|ident| ident.value == closed) {
                    for result in results {
                        if let Expr::Value(Value::SingleQuotedString(value)) = result {
                            *result = Expr::TypedString {
                                data_type: DataType::Date,
                                value: std::mem::take(value),
                            };
                            changed = true;
                        }
                    }
                }
            }
        }
        changed
    })
}

fn postgres_chinook_sql(sql: &str, schemas: &[TableSchema]) -> Result<String> {
    let dialect = SqlDialectKind::Postgres;
    if let Some(probe) = parse_normalized_probe_command_typed_for_dialect(sql, dialect)? {
        if let NormalizedProbeCommand::DescribeTables(targets) = probe {
            if !targets
                .iter()
                .all(|name| schemas.iter().any(|s| &s.table_name == name))
            {
                let names = targets
                    .iter()
                    .map(|name| {
                        let table = schemas
                            .iter()
                            .find(|s| s.table_name.eq_ignore_ascii_case(name))
                            .with_context(|| {
                                format!("unknown authored Chinook probe target {name}")
                            })?;
                        Ok(qi(&table.table_name))
                    })
                    .collect::<Result<Vec<_>>>()?;
                return Ok(format!("DESCRIBE {};", names.join(", ")));
            }
        }
        return Ok(sql.to_owned());
    }

    let names = schemas
        .iter()
        .flat_map(|s| std::iter::once(&s.table_name).chain(s.columns.iter().map(|c| &c.name)))
        .map(|name| (name.to_ascii_lowercase(), name.as_str()))
        .collect();
    let mut catalog = ChinookNames {
        names,
        changed: false,
    };
    project_statements(sql, |statements| {
        for statement in statements {
            let _ = statement.visit(&mut catalog);
        }
        catalog.changed
    })
}

fn project_statements(sql: &str, project: impl FnOnce(&mut [Statement]) -> bool) -> Result<String> {
    let mut statements = Parser::parse_sql(SqlDialectKind::Sqlite.sqlparser_dialect(), sql)
        .context("parse authored nursery reference SQL")?;
    if !project(&mut statements) {
        return Ok(sql.to_owned());
    }
    Ok(statements
        .iter()
        .map(|stmt| format!("{stmt};"))
        .collect::<Vec<_>>()
        .join(" "))
}

struct ChinookNames<'a> {
    names: BTreeMap<String, &'a str>,
    changed: bool,
}

impl ChinookNames<'_> {
    fn quote(&mut self, ident: &mut Ident) {
        if let Some(&physical) = self.names.get(&ident.value.to_ascii_lowercase()) {
            if ident.value != physical || ident.quote_style != Some('"') {
                *ident = Ident::with_quote('"', physical);
                self.changed = true;
            }
        }
    }

    fn quote_path(&mut self, name: &mut ObjectName) {
        for ident in &mut name.0 {
            self.quote(ident);
        }
    }
}

impl VisitorMut for ChinookNames<'_> {
    type Break = ();

    fn pre_visit_relation(&mut self, name: &mut ObjectName) -> ControlFlow<()> {
        self.quote_path(name);
        ControlFlow::Continue(())
    }

    fn pre_visit_expr(&mut self, expr: &mut Expr) -> ControlFlow<()> {
        match expr {
            Expr::Identifier(ident) => self.quote(ident),
            Expr::CompoundIdentifier(parts) => {
                for part in parts {
                    self.quote(part);
                }
            }
            _ => {}
        }
        ControlFlow::Continue(())
    }

    fn pre_visit_statement(&mut self, statement: &mut Statement) -> ControlFlow<()> {
        match statement {
            Statement::Update { assignments, .. } => {
                for assignment in assignments {
                    match &mut assignment.target {
                        AssignmentTarget::ColumnName(name) => self.quote_path(name),
                        AssignmentTarget::Tuple(names) => {
                            for name in names {
                                self.quote_path(name);
                            }
                        }
                    }
                }
            }
            Statement::Insert(insert) => {
                for column in &mut insert.columns {
                    self.quote(column);
                }
            }
            _ => {}
        }
        ControlFlow::Continue(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use portia_sql::{ColumnConstraint, ColumnSchema};

    #[test]
    fn postgres_rollup_gives_only_the_date_assignment_a_typed_case_result() -> Result<()> {
        let sql =
            "UPDATE periods SET closed=CASE WHEN closed IS NULL THEN '2026-11-03' ELSE NULL END;";
        let typed = postgres_period_close_sql(sql, "periods", "closed")?;
        assert!(typed.contains("THEN DATE '2026-11-03' ELSE NULL END"));
        assert_eq!(postgres_period_close_sql(sql, "periods", "label")?, sql);
        Ok(())
    }

    #[test]
    fn postgres_chinook_reference_preserves_strings_and_native_quoted_queries() -> Result<()> {
        let columns = ["TrackId", "Name"]
            .map(|name| ColumnSchema::new(name, "TEXT", ColumnConstraint::default()));
        let schemas = [TableSchema::new("Track", columns.to_vec())];
        let native = r#"SELECT   "Name" FROM "Track" WHERE "TrackId"=7;"#;
        assert_eq!(postgres_chinook_sql(native, &schemas)?, native);
        assert_eq!(
            postgres_chinook_sql("DESCRIBE track;", &schemas)?,
            r#"DESCRIBE "Track";"#
        );
        let edit =
            "UPDATE Track SET Name='Track''s Name' WHERE TrackId=(SELECT MIN(TrackId) FROM Track);";
        assert_eq!(
            postgres_chinook_sql(edit, &schemas)?,
            r#"UPDATE "Track" SET "Name" = 'Track''s Name' WHERE "TrackId" = (SELECT MIN("TrackId") FROM "Track");"#
        );
        Ok(())
    }
}
