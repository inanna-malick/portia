//! Semantic checks for nested queries whose target keys are hidden by a projection.
use super::*;

/// Observable result expected after removing all candidate primary keys.
pub enum CandidateRemovalEffect {
    Empty,
    EmptyOrFalse,
}

fn has_triggers(db: &SqlxMultiDbBackend, table: &str) -> Result<bool, EngineError> {
    let name = key_literal(&SqlScalar::Text(table.to_owned()))?;
    Ok(!db
        .query_readonly(
            &format!("SELECT 1 FROM sqlite_master WHERE type='trigger' AND tbl_name={name}"),
            Default::default(),
            None,
        )?
        .rows
        .is_empty())
}

fn key_predicate(pk: &[String], key: &[SqlScalar]) -> Result<String, EngineError> {
    if pk.is_empty() || pk.len() != key.len() {
        return Err(EngineError::Backend(
            "candidate primary-key arity mismatch".into(),
        ));
    }
    pk.iter()
        .zip(key)
        .map(|(col, val)| {
            Ok(format!(
                "{}={}",
                SqlDialectKind::quote_ansi_ident(col),
                key_literal(val)?
            ))
        })
        .collect::<Result<Vec<_>, EngineError>>()
        .map(|terms| terms.join(" AND "))
}

/// Replay a read on an isolated SQLite copy after deleting exactly the supplied keys.
pub fn candidate_removal_matches(
    db: &SqlxMultiDbBackend,
    schema: &TableSchema,
    keys: &[Vec<SqlScalar>],
    sql: &str,
    effect: CandidateRemovalEffect,
) -> Result<bool, EngineError> {
    if keys.is_empty() {
        return Ok(false);
    }
    let shadow = clone_backend_to_temp(db)?;
    if has_triggers(&shadow, &schema.table_name)? {
        return Ok(false);
    }
    let pk = schema
        .columns
        .iter()
        .filter(|col| col.is_primary_key())
        .map(|col| col.name.clone())
        .collect::<Vec<_>>();
    let table = SqlDialectKind::quote_ansi_ident(&schema.table_name);
    let mut deletion = String::from("PRAGMA foreign_keys=OFF;");
    for key in keys {
        let predicate = key_predicate(&pk, key)?;
        deletion.push_str(&format!(" DELETE FROM {table} WHERE {predicate};"));
    }
    shadow.execute_raw_setup(&deletion)?;
    let after = shadow.query_readonly(sql, Default::default(), None)?;
    if after.limit_hit.is_some() {
        return Ok(false);
    }
    Ok(after.rows.is_empty()
        || matches!(effect, CandidateRemovalEffect::EmptyOrFalse)
            && matches!(after.rows.as_slice(), [row] if matches!(row.as_slice(), [cell]
            if SqlScalar::try_from(cell.clone()).is_ok_and(|v| v == SqlScalar::Bool(false) || v.key_eq(&SqlScalar::Int(0))))))
}

/// Deleting one candidate in isolation must remove a matching visible projected tuple.
/// The original query and the comparison query retain all grouping, pagination and joins.
#[allow(clippy::too_many_arguments)]
pub(super) fn witness(
    db: &SqlxMultiDbBackend,
    schema: &TableSchema,
    sql: &str,
    pk: &[String],
    keys: &BTreeSet<&Vec<SqlScalar>>,
    origins: &[Option<String>],
    visible: &[Vec<SqlScalar>],
    wire: &[Vec<serde_json::Value>],
    strong: bool,
    count: bool,
    report: &mut RowProvenanceReport,
) -> Result<(), EngineError> {
    let qi = SqlDialectKind::quote_ansi_ident;
    let table = qi(&schema.table_name);
    let cols: Vec<_> = origins
        .iter()
        .enumerate()
        .filter_map(|(i, c)| c.as_ref().map(|c| (i, c)))
        .collect();
    let visible: Vec<_> = visible
        .iter()
        .map(|row| row.iter().map(SqlScalar::to_wire_value).collect::<Vec<_>>())
        .zip(wire)
        .take_while(|(row, actual)| row == *actual)
        .map(|(row, _)| row)
        .collect();
    let count_baseline = visible
        .first()
        .and_then(|r| r.first())
        .and_then(|c| c.as_u64())
        == Some(keys.len() as u64);
    if visible.is_empty() || (count && !count_baseline) || (!count && cols.is_empty()) {
        return Ok(());
    }
    let mut matched_counts = 0;
    for key in keys {
        let shadow = clone_backend_to_temp(db)?;
        if has_triggers(&shadow, &schema.table_name)? {
            return Ok(());
        }
        let predicate = key_predicate(pk, key)?;
        let select_cols = if count {
            "1".to_owned()
        } else {
            cols.iter()
                .map(|(_, c)| qi(c))
                .collect::<Vec<_>>()
                .join(",")
        };
        let target = shadow.query_readonly(
            &format!("SELECT {select_cols} FROM {table} WHERE {predicate}"),
            Default::default(),
            None,
        )?;
        let [target] = &target.rows[..] else {
            continue;
        };
        shadow.execute_raw_setup(&format!(
            "PRAGMA foreign_keys=OFF; DELETE FROM {table} WHERE {predicate}"
        ))?;
        let after = shadow.query_readonly(sql, Default::default(), None)?;
        if after.limit_hit.is_some() {
            continue;
        }
        if count {
            if matches!(after.rows.as_slice(), [row] if row.len()==1 && row[0].as_u64()==Some(keys.len() as u64-1))
            {
                matched_counts += 1;
            }
            continue;
        }
        for row in &visible {
            if !cols
                .iter()
                .zip(target)
                .all(|((i, _), val)| row.get(*i) == Some(val))
            {
                continue;
            }
            let seen = visible.iter().filter(|r| *r == row).count();
            let remaining = after
                .rows
                .iter()
                .filter(|r| {
                    r.iter()
                        .map(portia_runtime::truncate_wire_cell_value)
                        .eq(row.iter().cloned())
                })
                .count();
            if seen > remaining {
                report.surfaced.insert(
                    (**key).clone(),
                    if strong {
                        CandidateObservation::Distinguished
                    } else {
                        CandidateObservation::HandleSeen
                    },
                );
                break;
            }
        }
    }
    report.multiplicity_counted |= count && matched_counts == keys.len();
    Ok(())
}
