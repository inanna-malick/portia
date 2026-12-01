//! Match read results shown on the model wire to physical primary-key tuples.
mod counterfactual;
pub(crate) use origins::server_read_base_tables;
pub use counterfactual::{probe_mutation, candidate_removal_matches, CandidateRemovalEffect};
mod origins;
pub use origins::{
    computed_context_column, declared_view_projection_column, projected_origins,
    with_context_columns,
};
use std::collections::{BTreeMap, BTreeSet};

use portia_sql_types::SqlScalar;

use crate::schema::TableSchema;
use sqlparser::ast::{
    Expr, FunctionArg, FunctionArgExpr, FunctionArguments, GroupByExpr, SelectItem, SetExpr,
    Statement, TableFactor,
};
use sqlparser::parser::Parser;

use super::{clone_backend_to_temp, EngineError};
use crate::{
    bind_sql_for_dialect, BoundSqlStatement, SqlDialectKind, SqlxMultiDbBackend, TableName,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CandidateObservation {
    Unseen,
    HandleSeen,
    Distinguished,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RowProvenanceReport {
    /// Case-folded physical columns this read directly projects from the target table.
    pub projected_columns: BTreeSet<String>,
    pub surfaced: BTreeMap<Vec<SqlScalar>, CandidateObservation>,
    pub multiplicity_counted: bool,
    pub missing_key_witnesses: BTreeSet<Vec<SqlScalar>>,
}

fn key_literal(cell: &SqlScalar) -> Result<String, EngineError> {
    Ok(match cell {
        SqlScalar::Text(s) if !s.contains('\0') => format!("'{}'", s.replace('\'', "''")),
        SqlScalar::Int(n) => n.to_string(),
        SqlScalar::UInt(n) if i64::try_from(*n).is_ok() => n.to_string(),
        SqlScalar::Bool(b) => i32::from(*b).to_string(),
        SqlScalar::Real(r) if r.get().is_finite() => r.get().to_string(),
        SqlScalar::Blob(bytes) => {
            let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
            format!("X'{hex}'")
        }
        SqlScalar::Null | SqlScalar::UInt(_) | SqlScalar::Text(_) | SqlScalar::Real(_) => {
            return Err(EngineError::Backend(
                "unsupported SQLite primary-key value".into(),
            ))
        }
    })
}

/// Re-execute an empty read after adding one candidate on a disposable copy. A failed
/// constraint is inconclusive. Never mutate the live database or discard other rows.
fn missing_key_witness(
    db: &SqlxMultiDbBackend,
    schema: &TableSchema,
    sql: &str,
    pk: &[String],
    literals: &[String],
) -> Result<bool, EngineError> {
    let shadow = clone_backend_to_temp(db)?;
    let baseline = shadow.query_readonly(sql, Default::default(), None)?;
    if !baseline.rows.is_empty() || baseline.limit_hit.is_some() {
        return Ok(false);
    }
    let qi = SqlDialectKind::quote_ansi_ident;
    let table = qi(&schema.table_name);
    let predicate = pk
        .iter()
        .zip(literals)
        .map(|(name, val)| format!("{} = {val}", qi(name)))
        .collect::<Vec<_>>()
        .join(" AND ");
    if !shadow
        .query_readonly(
            &format!("SELECT 1 FROM {table} WHERE {predicate}"),
            Default::default(),
            None,
        )?
        .rows
        .is_empty()
    {
        return Ok(false);
    }
    let keys = pk.iter().map(|s| qi(s)).collect::<Vec<_>>().join(", ");
    let vals = literals.join(", ");
    let insert = format!("INSERT INTO {table} ({keys}) VALUES ({vals})");
    let after = if let Some(result) = counterfactual::probe_mutation(&shadow, &schema.table_name, &insert, sql)? {
        result
    } else {
        let cols = schema
            .columns
            .iter()
            .map(|c| qi(&c.name))
            .collect::<Vec<_>>()
            .join(", ");
        let copied = schema
            .columns
            .iter()
            .map(|c| {
                pk.iter()
                    .position(|n| n == &c.name)
                    .map_or_else(|| qi(&c.name), |i| literals[i].clone())
            })
            .collect::<Vec<_>>()
            .join(", ");
        let copy = format!("INSERT INTO {table} ({cols}) SELECT {copied} FROM {table} LIMIT 1");
        let Some(result) = counterfactual::probe_mutation(&shadow, &schema.table_name, &copy, sql)? else {
            return Ok(false);
        };
        result
    };
    Ok(after.limit_hit.is_none() && !after.rows.is_empty())
}

fn count_star(expr: &Expr) -> bool {
    let Expr::Function(f) = expr else {
        return false;
    };
    let FunctionArguments::List(args) = &f.args else {
        return false;
    };
    f.name.0.len() == 1
        && f.name.0[0].value.eq_ignore_ascii_case("count")
        && f.over.is_none()
        && f.filter.is_none()
        && args.duplicate_treatment.is_none()
        && args.clauses.is_empty()
        && matches!(
            &args.args[..],
            [FunctionArg::Unnamed(FunctionArgExpr::Wildcard)]
        )
}

/// Attribute a wire-visible prefix of a successful SQLite read. Keys are in catalog
/// primary-column order. Unsupported projections yield no affirmative row evidence.
pub fn inspect_row_provenance(
    db: &SqlxMultiDbBackend,
    table_schema: &TableSchema,
    sql: &str,
    visible_rows: &[Vec<SqlScalar>],
    target_keys: &[Vec<SqlScalar>],
    distinguishing_columns: &[String],
) -> Result<RowProvenanceReport, EngineError> {
    let handles = table_schema
        .columns
        .iter()
        .map(|c| c.name.clone())
        .collect::<Vec<_>>();
    inspect_row_provenance_with_handles(
        db,
        table_schema,
        sql,
        visible_rows,
        target_keys,
        distinguishing_columns,
        &handles,
    )
}

/// Require a projected handle for weak sightings. A projected full key or distinguishing
/// attribute provides strong evidence independently of a handle.
pub fn inspect_row_provenance_with_handles(
    db: &SqlxMultiDbBackend,
    table_schema: &TableSchema,
    sql: &str,
    visible_rows: &[Vec<SqlScalar>],
    target_keys: &[Vec<SqlScalar>],
    distinguishing_columns: &[String],
    handle_columns: &[String],
) -> Result<RowProvenanceReport, EngineError> {
    let mut report = RowProvenanceReport::default();
    let dialect = db.dialect();
    if dialect != SqlDialectKind::Sqlite {
        return Err(EngineError::Backend(
            "row witnesses currently require SQLite".into(),
        ));
    }
    let pk: Vec<_> = table_schema
        .columns
        .iter()
        .filter(|c| c.is_primary_key())
        .map(|c| c.name.clone())
        .collect();
    let keys: BTreeSet<_> = target_keys.iter().collect();
    if (!keys.is_empty() && pk.is_empty()) || keys.iter().any(|k| k.len() != pk.len()) {
        return Err(EngineError::Backend(
            "candidate primary-key arity mismatch".into(),
        ));
    }
    let schemas = db.discover_schemas_metadata()?;
    let Ok(BoundSqlStatement::Read(bound)) = bind_sql_for_dialect(sql, dialect, Some(&schemas))
    else {
        return Ok(report);
    };
    let target_name = TableName::for_dialect(&table_schema.table_name, dialect);
    if !bound.referenced_tables.contains(&target_name)
        && !db.sqlite_vdbe_read_tables(sql)?.contains(&target_name.as_str().to_lowercase())
    {
        return Ok(report);
    }
    let origins = origins::projected_origins(db, sql, &table_schema.table_name)?;
    report
        .projected_columns
        .extend(origins.iter().flatten().cloned());
    if keys.is_empty() {
        return Ok(report);
    }
    let real = db.query_readonly(sql, Default::default(), None)?;
    if visible_rows.is_empty() {
        if real.rows.is_empty() && real.limit_hit.is_none() {
            for key in keys {
                let literals = key.iter().map(key_literal).collect::<Result<Vec<_>, _>>()?;
                if missing_key_witness(db, table_schema, sql, &pk, &literals)? {
                    report.missing_key_witnesses.insert(key.clone());
                }
            }
        }
        return Ok(report);
    }
    let obs = crate::DriverObservation::ok_read(
        "",
        0,
        Default::default(),
        real.columns,
        real.rows,
        None,
        Default::default(),
    );
    let wire = crate::session::wire_visible_read_rows(&obs);
    let mut statements = Parser::parse_sql(dialect.sqlparser_dialect(), sql)
        .map_err(|e| EngineError::Backend(e.to_string()))?;
    let [Statement::Query(query)] = statements.as_mut_slice() else {
        return Ok(report);
    };
    let strong = pk
        .iter()
        .all(|c| report.projected_columns.contains(&c.to_ascii_lowercase()))
        || distinguishing_columns
            .iter()
            .any(|c| report.projected_columns.contains(&c.to_ascii_lowercase()));
    let weak = handle_columns
        .iter()
        .any(|c| report.projected_columns.contains(&c.to_ascii_lowercase()));
    // The public scalar may come through a CTE, derived table or set expression. Test a
    // possible count against each individual candidate on rollback-only copies.
    let scalar_count = matches!(visible_rows, [row] if matches!(row.as_slice(), [cell]
        if cell.to_wire_value().as_u64() == Some(keys.len() as u64)));
    let counterfactual = |report: &mut RowProvenanceReport,
                          count: bool,
                          count_index: Option<usize>|
     -> Result<(), EngineError> {
        if strong || weak || count || count_index.is_some() {
            counterfactual::witness(
                db,
                table_schema,
                sql,
                &pk,
                &keys,
                &origins,
                visible_rows,
                &wire,
                strong,
                count,
                count_index,
                report,
            )?;
        }
        Ok(())
    };
    let SetExpr::Select(sel) = query.body.as_mut() else {
        counterfactual(&mut report, scalar_count, None)?;
        return Ok(report);
    };
    let count_index = (sel.projection.len() == origins.len())
        .then(|| {
            sel.projection.iter().position(|item| {
                matches!(item,
            SelectItem::UnnamedExpr(e) | SelectItem::ExprWithAlias { expr: e, .. } if count_star(e))
            })
        })
        .flatten();
    let count = count_index.is_some();
    if keys.len() > 128
        || sel.distinct.is_some()
        || sel.having.is_some()
        || !matches!(&sel.group_by, GroupByExpr::Expressions(g, _) if g.is_empty())
    {
        counterfactual(&mut report, scalar_count, count_index)?;
        return Ok(report);
    }
    let relations: Vec<_> = sel
        .from
        .iter()
        .flat_map(|source| {
            std::iter::once(&source.relation).chain(source.joins.iter().map(|j| &j.relation))
        })
        .collect();
    let mut names = relations.iter().filter_map(|tf| {
        let TableFactor::Table {
            name,
            alias,
            args: None,
            ..
        } = tf
        else {
            return None;
        };
        let leaf = name.0.last()?;
        let shadowed = name.0.len() == 1
            && query.with.as_ref().is_some_and(|w| {
                w.cte_tables
                    .iter()
                    .any(|c| c.alias.name.value.eq_ignore_ascii_case(&leaf.value))
            });
        (leaf.value.eq_ignore_ascii_case(&table_schema.table_name) && !shadowed)
            .then(|| alias.as_ref().map_or(&leaf.value, |a| &a.name.value))
    });
    let Some(binding) = names.next() else {
        counterfactual(&mut report, scalar_count, count_index)?;
        return Ok(report);
    };
    if names.next().is_some() {
        counterfactual(&mut report, scalar_count, count_index)?;
        return Ok(report);
    }

    if !count && !strong && !weak {
        counterfactual(&mut report, scalar_count, count_index)?;
        return Ok(report);
    }
    if (!count
        && sel.projection.iter().any(|item| {
            matches!(item,
        SelectItem::UnnamedExpr(e) | SelectItem::ExprWithAlias { expr: e,.. }
            if !matches!(e, Expr::Identifier(_) | Expr::CompoundIdentifier(_)))
        }))
        || (count && sel.projection.len() > 1)
    {
        counterfactual(&mut report, scalar_count, count_index)?;
        return Ok(report);
    }
    let qi = SqlDialectKind::quote_ansi_ident;
    for key in &keys {
        let mut terms = Vec::new();
        for (name, cell) in pk.iter().zip(key.iter()) {
            terms.push(format!(
                "{}.{} = {}",
                qi(binding),
                qi(name),
                key_literal(cell)?
            ));
        }
        let predicate = terms.join(" AND ");
        let marker = if count_index.is_some() {
            format!("SUM(CASE WHEN {predicate} THEN 1 ELSE 0 END) = 1")
        } else {
            predicate
        };
        let expr = Parser::new(dialect.sqlparser_dialect())
            .try_with_sql(&marker)
            .and_then(|mut p| p.parse_expr())
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        sel.projection.push(SelectItem::UnnamedExpr(expr));
    }
    let annotated = db.query_readonly(&query.to_string(), Default::default(), None)?;
    for ((visible, original), row) in visible_rows.iter().zip(wire).zip(annotated.rows) {
        if !visible
            .iter()
            .map(SqlScalar::to_wire_value)
            .eq(original.iter().cloned())
            || row.len() != original.len() + keys.len()
        {
            continue;
        }
        let (prefix, markers) = row.split_at(original.len());
        if !prefix
            .iter()
            .map(portia_runtime::truncate_wire_cell_value)
            .eq(original.iter().cloned())
        {
            continue;
        }
        if let Some(index) = count_index {
            report.multiplicity_counted |= visible[index].to_wire_value().as_u64()
                == Some(keys.len() as u64)
                && markers.iter().all(|m| m.as_i64() == Some(1));
        } else {
            let fully_visible = |name: &str| {
                origins
                    .iter()
                    .zip(prefix)
                    .zip(&original)
                    .any(|((origin, raw), displayed)| {
                        origin
                            .as_ref()
                            .is_some_and(|c| c.eq_ignore_ascii_case(name))
                            && raw == displayed
                    })
            };
            let distinguished = pk.iter().all(|c| fully_visible(c))
                || distinguishing_columns.iter().any(|c| fully_visible(c));
            if !distinguished && !handle_columns.iter().any(|c| fully_visible(c)) {
                continue;
            }
            for (key, marker) in keys.iter().zip(markers) {
                if marker.as_i64() == Some(1) {
                    report.surfaced.insert(
                        (**key).clone(),
                        if distinguished {
                            CandidateObservation::Distinguished
                        } else {
                            CandidateObservation::HandleSeen
                        },
                    );
                }
            }
        }
    }
    Ok(report)
}
