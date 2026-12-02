//! Rollback-only physical counterfactuals on the same dialect as the room.
pub(super) mod fiber;
mod post_write_verify;
mod transaction;
pub(super) use transaction::FiberTransaction;

pub(super) use post_write_verify::witness_post_write_verification;

use super::*;
use crate::procedural_sql::schema::{qi, sql_str};
use portia_sql::SqlDialectKind;

pub(super) fn scalar_sql_literal(val: &SqlScalar, dialect: SqlDialectKind) -> Result<String, F> {
    Ok(match val {
        SqlScalar::Null => "NULL".to_string(),
        SqlScalar::Bool(b) => b.to_string(),
        // The logical snapshot normalizes BOOL and integral NUMERIC to integers.
        // PostgreSQL resolves an unknown literal against the target column's native type.
        SqlScalar::Int(n) if dialect == SqlDialectKind::Postgres => format!("'{n}'"),
        SqlScalar::Int(n) => n.to_string(),
        SqlScalar::UInt(n) => n.to_string(),
        SqlScalar::Real(r) if r.get().is_finite() => format!("{:?}", r.get()),
        SqlScalar::Text(s) => sql_str(s),
        SqlScalar::Blob(bytes) => {
            let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
            match dialect {
                SqlDialectKind::Sqlite | SqlDialectKind::MySql => format!("X'{hex}'"),
                SqlDialectKind::Postgres => format!("decode('{hex}', 'hex')"),
            }
        }
        SqlScalar::Real(_) => {
            return Err(F::Evaluation(
                "non-finite REAL key in Kripke counterfactual".into(),
            ))
        }
    })
}

fn cols_where_eq(cols: &[&str], vals: &[SqlScalar], dialect: SqlDialectKind) -> Result<String, F> {
    if cols.is_empty() || cols.len() != vals.len() {
        return Err(F::Evaluation("key column/value arity mismatch".into()));
    }
    Ok(cols
        .iter()
        .zip(vals)
        .map(|(col, val)| Ok(format!("{} IS NOT DISTINCT FROM {}", qi(col), scalar_sql_literal(val, dialect)?)))
        .collect::<Result<Vec<_>, F>>()?
        .join(" AND "))
}

fn cols_set_eq(cols: &[&str], vals: &[SqlScalar], dialect: SqlDialectKind) -> Result<String, F> {
    if cols.is_empty() || cols.len() != vals.len() {
        return Err(F::Evaluation("key column/value arity mismatch".into()));
    }
    Ok(cols
        .iter()
        .zip(vals)
        .map(|(col, val)| Ok(format!("{} = {}", qi(col), scalar_sql_literal(val, dialect)?)))
        .collect::<Result<Vec<_>, F>>()?
        .join(", "))
}

struct SavepointWorldEval {
    ref_page: Option<WireVisiblePage>,
    read_pages: Vec<WireVisiblePage>,
}

async fn eval_savepoint_pages(
    outer_tx: &mut FiberTransaction<'_>,
    dmls: &[String],
    reads: &[(&str, &WireVisiblePage)],
    reference_sql: Option<&str>,
) -> Result<Option<SavepointWorldEval>, F> {
    let mut sp = outer_tx
        .begin()
        .await
        .map_err(|e| F::Evaluation(e.to_string()))?;
    let step: Result<Option<SavepointWorldEval>, F> = async {
        for dml in dmls {
            if sp.execute(dml).await.is_err() {
                return Ok(None);
            }
        }
        let ref_page = match reference_sql {
            Some(ref_sql) => Some(sp.wire_page(ref_sql).await?),
            None => None,
        };
        let mut read_pages = Vec::with_capacity(reads.len());
        for &(sql, observed) in reads {
            read_pages.push(sp.wire_page(sql).await?.within_observation(observed));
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
