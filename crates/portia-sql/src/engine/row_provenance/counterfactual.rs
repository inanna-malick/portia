//! Semantic checks for nested queries whose target keys are hidden by a projection.
use super::*;

/// Observable result expected after removing all candidate primary keys.
pub enum CandidateRemovalEffect {
    Empty,
    EmptyOrFalse,
}

/// Re-evaluate a bound read under a single hypothetical mutation on a disposable SQLite
/// snapshot. The nested sqlx transaction is a SAVEPOINT. Both the successful and failed
/// paths roll it back before the connection returns to the pool.
pub fn probe_mutation(
    shadow: &SqlxMultiDbBackend,
    target_table: &str,
    mutation: &str,
    sql: &str,
) -> Result<Option<crate::ReadonlyQueryOutcome>, EngineError> {
    use crate::backend::{
        connection::target::validate_readonly_sql, execution::sqlite_read::read_in_transaction,
    };
    use sqlx::Connection;

    let referenced_tables = validate_readonly_sql(shadow.dialect(), sql)?;
    let crate::LiveSqlxPool::Sqlite(pool) = shadow.pool() else {
        return Err(EngineError::Backend("row witnesses require SQLite".into()));
    };
    shadow.block_on(async {
        let mut conn = pool.acquire().await?;
        // Prevent FK cascades from changing other rows in this one-row experiment.
        sqlx::query("PRAGMA foreign_keys = OFF")
            .execute(&mut *conn)
            .await?;
        let attempt = async {
            let mut tx = conn.begin().await?;
            let mut savepoint = tx.begin().await?;
            let result = async {
                // An isolated intervention changes just the candidate row. A trigger could
                // otherwise manufacture the same observation by changing a different table.
                let triggers: Vec<String> = sqlx::query_scalar(
                    "SELECT name FROM sqlite_schema WHERE type='trigger' AND tbl_name=? COLLATE NOCASE",
                )
                .bind(target_table)
                .fetch_all(&mut *savepoint)
                .await?;
                for trigger in triggers {
                    let name = SqlDialectKind::quote_ansi_ident(&trigger);
                    sqlx::query(&format!("DROP TRIGGER main.{name}"))
                        .execute(&mut *savepoint)
                        .await?;
                }
                match sqlx::query(mutation).execute(&mut *savepoint).await {
                    Ok(receipt) if receipt.rows_affected() == 0 => return Ok(None),
                    Ok(_) => {}
                    Err(sqlx::Error::Database(err))
                        if err
                            .code()
                            .and_then(|c| c.parse::<i32>().ok())
                            .is_some_and(|n| n & 0xff == libsqlite3_sys::SQLITE_CONSTRAINT) =>
                    {
                        return Ok(None)
                    }
                    Err(err) => return Err(EngineError::from(err)),
                }
                let (columns, rows, limit_hit) =
                    read_in_transaction(&mut savepoint, sql, Default::default(), None).await?;
                Ok(Some(crate::ReadonlyQueryOutcome {
                    columns,
                    rows,
                    referenced_tables,
                    limit_hit,
                }))
            }
            .await;
            savepoint.rollback().await?;
            tx.rollback().await?;
            result
        }
        .await;
        sqlx::query("PRAGMA foreign_keys = ON")
            .execute(&mut *conn)
            .await?;
        attempt
    })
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
    let pk = schema
        .columns
        .iter()
        .filter(|col| col.is_primary_key())
        .map(|col| col.name.clone())
        .collect::<Vec<_>>();
    let table = SqlDialectKind::quote_ansi_ident(&schema.table_name);
    let predicates = keys
        .iter()
        .map(|key| key_predicate(&pk, key))
        .collect::<Result<Vec<_>, _>>()?;
    let deletion = format!("DELETE FROM {table} WHERE {}", predicates.join(" OR "));
    let Some(after) = probe_mutation(&shadow, &schema.table_name, &deletion, sql)? else {
        return Ok(false);
    };
    if after.limit_hit.is_some() {
        return Ok(false);
    }
    Ok(after.rows.is_empty()
        || matches!(effect, CandidateRemovalEffect::EmptyOrFalse)
            && matches!(after.rows.as_slice(), [row] if !row.is_empty() && row.iter().all(|cell| {
                SqlScalar::try_from(cell.clone()).is_ok_and(|v| {
                    matches!(v, SqlScalar::Null | SqlScalar::Bool(false))
                        || v.key_eq(&SqlScalar::Int(0))
                })
            })))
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
    count_index: Option<usize>,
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
    let count_col = if let Some(idx) = count_index {
        (visible.len() == 1
            && visible[0].get(idx).and_then(|c| c.as_u64()) == Some(keys.len() as u64))
        .then_some(idx)
    } else if count
        && matches!(visible.as_slice(), [row] if row.len() == 1 && row[0].as_u64() == Some(keys.len() as u64))
    {
        Some(0)
    } else {
        None
    };
    if visible.is_empty() || (cols.is_empty() && count_col.is_none()) {
        return Ok(());
    }
    let mut matched_counts = 0;
    let shadow = clone_backend_to_temp(db)?;
    for key in keys {
        let predicate = key_predicate(pk, key)?;
        let select_cols = if cols.is_empty() {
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
        let deletion = format!("DELETE FROM {table} WHERE {predicate}");
        let Some(after) = probe_mutation(&shadow, &schema.table_name, &deletion, sql)? else {
            continue;
        };
        if after.limit_hit.is_some() {
            continue;
        }
        if let Some(c_idx) = count_col {
            let expected_rem = keys.len() as u64 - 1;
            let count_decremented = (expected_rem == 0 && after.rows.is_empty())
                || matches!(
                    after.rows.as_slice(),
                    [row] if row.get(c_idx).and_then(|v| v.as_u64()) == Some(expected_rem)
                );
            if count_decremented {
                matched_counts += 1;
            }
        }
        if cols.is_empty() {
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
    report.multiplicity_counted |= count_col.is_some() && matched_counts == keys.len();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counterfactual_read_rolls_back_on_success_constraint_and_query_error() {
        let db = SqlxMultiDbBackend::open_in_memory().unwrap();
        db.execute_raw_setup(
            "CREATE TABLE crews(id INTEGER PRIMARY KEY);
             CREATE TABLE assignments(crew INTEGER REFERENCES crews(id) ON DELETE CASCADE);
             CREATE TRIGGER audit_crew AFTER DELETE ON crews BEGIN
                 DELETE FROM assignments WHERE crew=OLD.id;
             END;
             INSERT INTO crews VALUES (1), (2); INSERT INTO assignments VALUES (1);",
        )
        .unwrap();
        let shadow = clone_backend_to_temp(&db).unwrap();
        let read = "SELECT id FROM crews ORDER BY id";
        let baseline = shadow
            .query_readonly(read, Default::default(), None)
            .unwrap();
        let delete = "DELETE FROM crews WHERE id = 1";
        let removed = probe_mutation(&shadow, "crews", delete, read).unwrap().unwrap();
        assert_eq!(removed.rows, vec![vec![serde_json::json!(2)]]);
        let unchanged = probe_mutation(&shadow, "crews", delete, "SELECT crew FROM assignments")
            .unwrap()
            .unwrap();
        assert_eq!(unchanged.rows, vec![vec![serde_json::json!(1)]]);
        assert!(
            probe_mutation(&shadow, "crews", "INSERT INTO crews VALUES (2)", read)
                .unwrap()
                .is_none()
        );
        assert!(probe_mutation(&shadow, "crews", delete, "SELECT missing_column FROM crews").is_err());
        let trigger = shadow.query_readonly(
            "SELECT name FROM sqlite_schema WHERE type='trigger'", Default::default(), None,
        ).unwrap();
        assert_eq!(trigger.rows, vec![vec![serde_json::json!("audit_crew")]]);
        assert_eq!(
            shadow
                .query_readonly(read, Default::default(), None)
                .unwrap(),
            baseline
        );
        assert_eq!(
            db.query_readonly(read, Default::default(), None).unwrap(),
            baseline
        );
    }
}
