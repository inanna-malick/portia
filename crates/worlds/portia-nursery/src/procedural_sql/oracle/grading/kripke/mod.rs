//! Kripke possible-worlds counterfactual witnesses executed inside rolled-back SQLite
//! `SAVEPOINT`s (`PRAGMA defer_foreign_keys = ON`).
pub(super) mod fiber;
mod post_write_verify;

pub(super) use post_write_verify::witness_post_write_verification;

use super::super::snapshot::query_wire_page_in_savepoint;
use super::*;
use crate::procedural_sql::schema::{qi, sql_str};
use sqlx::Connection;

pub(super) fn scalar_sql_literal(val: &SqlScalar) -> Result<String, F> {
    Ok(match val {
        SqlScalar::Null => "NULL".to_string(),
        SqlScalar::Bool(b) => i32::from(*b).to_string(),
        SqlScalar::Int(n) => n.to_string(),
        SqlScalar::UInt(n) => n.to_string(),
        SqlScalar::Real(r) if r.get().is_finite() => format!("{:?}", r.get()),
        SqlScalar::Text(s) => sql_str(s),
        SqlScalar::Blob(bytes) => {
            let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
            format!("X'{hex}'")
        }
        SqlScalar::Real(_) => {
            return Err(F::Evaluation(
                "non-finite REAL key in Kripke counterfactual".into(),
            ))
        }
    })
}

fn cols_where_eq(cols: &[&str], vals: &[SqlScalar]) -> Result<String, F> {
    if cols.is_empty() || cols.len() != vals.len() {
        return Err(F::Evaluation("key column/value arity mismatch".into()));
    }
    Ok(cols
        .iter()
        .zip(vals)
        .map(|(col, val)| Ok(format!("{} IS {}", qi(col), scalar_sql_literal(val)?)))
        .collect::<Result<Vec<_>, F>>()?
        .join(" AND "))
}

fn cols_set_eq(cols: &[&str], vals: &[SqlScalar]) -> Result<String, F> {
    if cols.is_empty() || cols.len() != vals.len() {
        return Err(F::Evaluation("key column/value arity mismatch".into()));
    }
    Ok(cols
        .iter()
        .zip(vals)
        .map(|(col, val)| Ok(format!("{} = {}", qi(col), scalar_sql_literal(val)?)))
        .collect::<Result<Vec<_>, F>>()?
        .join(", "))
}

/// Isolate a physical counterfactual from database triggers and immediate FK checks.
async fn prepare_kripke_savepoint(
    sp: &mut sqlx::Transaction<'_, sqlx::Sqlite>,
    triggers: &[String],
) -> Result<(), F> {
    sqlx::raw_sql("PRAGMA defer_foreign_keys = ON;")
        .execute(&mut **sp)
        .await
        .map_err(|e| F::Evaluation(e.to_string()))?;
    for trig in triggers {
        sqlx::query(&format!("DROP TRIGGER IF EXISTS main.{}", qi(trig)))
            .execute(&mut **sp)
            .await
            .map_err(|e| F::Evaluation(e.to_string()))?;
    }
    Ok(())
}

struct SavepointWorldEval {
    ref_page: Option<WireVisiblePage>,
    read_pages: Vec<WireVisiblePage>,
}

async fn eval_savepoint_pages(
    outer_tx: &mut sqlx::Transaction<'_, sqlx::Sqlite>,
    triggers: &[String],
    dmls: &[String],
    reads: &[(&str, &WireVisiblePage)],
    reference_sql: Option<&str>,
) -> Result<Option<SavepointWorldEval>, F> {
    let mut sp = outer_tx
        .begin()
        .await
        .map_err(|e| F::Evaluation(e.to_string()))?;
    let step: Result<Option<SavepointWorldEval>, F> = async {
        prepare_kripke_savepoint(&mut sp, triggers).await?;
        for dml in dmls {
            if sqlx::query(dml).execute(&mut *sp).await.is_err() {
                return Ok(None);
            }
        }
        let ref_page = match reference_sql {
            Some(ref_sql) => Some(query_wire_page_in_savepoint(&mut sp, ref_sql).await?),
            None => None,
        };
        let mut read_pages = Vec::with_capacity(reads.len());
        for &(sql, observed) in reads {
            read_pages.push(query_wire_page_in_savepoint(&mut sp, sql).await?.within_observation(observed));
        }
        Ok(Some(SavepointWorldEval {
            ref_page,
            read_pages,
        }))
    }
    .await;
    sp.rollback()
        .await
        .map_err(|e| F::Evaluation(e.to_string()))?;
    step
}
