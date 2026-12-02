//! Lower the canonical world seed into one transactional PostgreSQL template.
//! Reading the materialized source handles recursive date generators, SQLite storage
//! affinity and the pinned external slices identically to signed bank generation.
use anyhow::{bail, ensure, Context, Result};
use portia_sql::{LiveSqlxPool, SqlScalar, SqlxMultiDbBackend};
use sqlparser::ast::{
    ColumnOption, ColumnOptionDef, DataType, GeneratedAs, GeneratedExpressionMode, Statement,
    TimezoneInfo,
};
use sqlparser::{dialect::SQLiteDialect, keywords::Keyword, parser::Parser};

use super::{causal, with_sqlite, ProceduralSqlWorld};
use crate::procedural_sql::{qi, query_sqlite_relation, sql_str};

const ALIGN_IDENTITIES: &str = r#"DO $portia$
DECLARE col record; maximum bigint;
BEGIN
  FOR col IN SELECT table_name, column_name FROM information_schema.columns
             WHERE table_schema = current_schema() AND is_identity = 'YES'
             ORDER BY table_name, column_name LOOP
    EXECUTE format('SELECT max(%I) FROM %I', col.column_name, col.table_name) INTO maximum;
    IF maximum >= 1 THEN
      PERFORM setval(pg_get_serial_sequence(quote_ident(col.table_name), col.column_name), maximum, true);
    END IF;
  END LOOP;
END
$portia$;"#;

impl ProceduralSqlWorld {
    /// Ordered native SQL batches used both by template creation and the physical bank seal.
    pub fn postgres_materialization_sql(&self) -> Result<Vec<String>> {
        with_sqlite(|| {
            let sqlite = self.open_in_memory()?;
            let LiveSqlxPool::Sqlite(pool) = sqlite.pool() else {
                bail!("canonical world seed requires a SQLite database");
            };
            // rowid preserves the authored dependency order. Implicit indexes (sql IS NULL)
            // are reproduced by their constraints. User triggers are lowered by their family.
            let objects: Vec<(String, String, String)> = sqlite.block_on(sqlx::query_as(
                "SELECT type, name, sql FROM sqlite_schema WHERE sql IS NOT NULL
                 AND name NOT GLOB 'sqlite_*' AND type IN ('table','index','view') ORDER BY rowid"
            ).fetch_all(pool))?;
            let mut batches = vec![
                "SET LOCAL standard_conforming_strings = on; SET LOCAL TIME ZONE 'UTC';".to_owned()
            ];
            let after_seed = match self.operational().transfer_dataset() {
                Some(fixture) => {
                    let (ddl, constraints_and_triggers) = fixture.postgres_ddl();
                    batches.push(ddl.to_owned());
                    constraints_and_triggers.to_owned()
                }
                None => {
                    for (_, name, sql) in &objects {
                        batches.push(lower_ddl(sql).with_context(|| format!("lower catalog object {name}"))?);
                    }
                    causal::postgres_triggers(self.operational())
                }
            };
            for (kind, table, _) in objects {
                if kind != "table" { continue; }
                // Generated facets derive from their key on the target server.
                let columns: Vec<String> = sqlite.block_on(sqlx::query_scalar(
                    "SELECT name FROM pragma_table_xinfo(?) WHERE hidden=0 ORDER BY cid"
                ).bind(&table).fetch_all(pool))?;
                let select = columns.iter().map(|name| qi(name)).collect::<Vec<_>>().join(",");
                let table = qi(&table);
                let mut rows = query_sqlite_relation(&sqlite, &format!("SELECT {select} FROM {table}"))?.rows;
                rows.sort();
                for chunk in rows.chunks(256) {
                    let mut values = Vec::with_capacity(chunk.len());
                    for row in chunk {
                        let cells = row.iter().map(seed_literal).collect::<Result<Vec<_>>>()?;
                        values.push(format!("({})", cells.join(",")));
                    }
                    batches.push(format!("INSERT INTO {table} ({select}) VALUES {};", values.join(",\n")));
                }
            }
            if !after_seed.is_empty() { batches.push(after_seed); }
            batches.push(ALIGN_IDENTITIES.to_owned());
            Ok(batches)
        })
    }

    /// Populate the caller's fresh database atomically, before it becomes a clone source.
    pub fn materialize_postgres(&self, db: &SqlxMultiDbBackend) -> Result<()> {
        let LiveSqlxPool::Postgres(pool) = db.pool() else {
            bail!("PostgreSQL world materialization requires a PostgreSQL database");
        };
        let batches = self.postgres_materialization_sql()?;
        db.block_on(async {
            let mut tx = pool.begin().await?;
            for (index, batch) in batches.iter().enumerate() {
                sqlx::raw_sql(batch).execute(&mut *tx).await
                    .with_context(|| format!("materialize {} batch {}", self.domain_slug(), index + 1))?;
            }
            tx.commit().await?;
            Ok(())
        })
    }
}

fn lower_ddl(sql: &str) -> Result<String> {
    let statements = Parser::parse_sql(&SQLiteDialect {}, sql)?;
    let [mut statement]: [Statement; 1] = statements.try_into()
        .map_err(|_| anyhow::anyhow!("expected exactly one catalog definition"))?;
    match &mut statement {
        Statement::CreateTable(table) => {
            for column in &mut table.columns {
                // SQLite INTEGER is signed 64-bit. Held-out keys routinely exceed i32::MAX.
                if let DataType::Integer(None) = column.data_type {
                    column.data_type = DataType::BigInt(None);
                    if column.options.iter().any(|option| matches!(option.option,
                        ColumnOption::Unique { is_primary: true, .. })) {
                        column.options.push(ColumnOptionDef {
                            name: None,
                            option: ColumnOption::Generated {
                                generated_as: GeneratedAs::ByDefault, sequence_options: None,
                                generation_expr: None, generation_expr_mode: None,
                                generated_keyword: true,
                            },
                        });
                    }
                } else if let DataType::Datetime(precision) = column.data_type {
                    column.data_type = DataType::Timestamp(precision, TimezoneInfo::WithTimeZone);
                }
                for opt in &mut column.options {
                    if let ColumnOption::Generated { generation_expr: Some(_), generation_expr_mode, .. } = &mut opt.option {
                        *generation_expr_mode = Some(GeneratedExpressionMode::Stored);
                    }
                    if let ColumnOption::OnConflict(keyword) = opt.option {
                        ensure!(keyword == Keyword::IGNORE, "unsupported column conflict policy {keyword:?}");
                    }
                }
                // The movements projection installs a native retry trigger on these two keys.
                column.options.retain(|opt| !matches!(opt.option, ColumnOption::OnConflict(_)));
            }
        }
        Statement::CreateView { .. } | Statement::CreateIndex(_) => {}
        other => bail!("unsupported world catalog definition {other}"),
    }
    Ok(format!("{statement};"))
}

fn seed_literal(value: &SqlScalar) -> Result<String> {
    Ok(match value {
        SqlScalar::Null => "NULL".to_owned(),
        SqlScalar::Bool(value) => value.to_string(),
        SqlScalar::Int(value) => value.to_string(),
        SqlScalar::UInt(value) => value.to_string(),
        SqlScalar::Real(value) => {
            ensure!(value.get().is_finite(), "non-finite seed decimal");
            value.get().to_string()
        }
        SqlScalar::Text(value) => {
            ensure!(!value.contains('\0'), "PostgreSQL text cannot store a NUL byte");
            sql_str(value)
        }
        SqlScalar::Blob(bytes) => format!("'\\x{}'::bytea", hex::encode(bytes)),
    })
}
