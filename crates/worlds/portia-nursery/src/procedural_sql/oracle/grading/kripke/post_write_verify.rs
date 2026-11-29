//! Kripke counterfactual post-write verification witness over `post_commit_reads`
//! (`step_idx > last_commit_idx`), enforced across `INSERT`, `UPDATE`, and `DELETE`
//! (including deleted-row re-insertion + same-cardinality rekeying when `Result.rows` is empty).

use std::collections::BTreeMap;

use portia_sql::schema::{CanonicalSqlType, ColumnGenerationPolicy, TableSchema};
use sqlx::Connection;

use super::super::super::snapshot::{query_wire_page_in_savepoint, sqlite_pool, TypedDbDiff};
use super::super::*;
use super::{cols_set_eq, cols_where_eq, eval_savepoint_pages, scalar_sql_literal};
use crate::procedural_sql::schema::qi;

fn pk_indices_for_table<'a>(schema: &TableSchema, col_names: &'a [String]) -> (Vec<usize>, Vec<&'a str>) {
    let mut idxs = Vec::new();
    let mut names = Vec::new();
    for (idx, col_name) in col_names.iter().enumerate() {
        if schema
            .columns
            .iter()
            .any(|c| c.name.eq_ignore_ascii_case(col_name) && c.is_primary_key())
        {
            idxs.push(idx);
            names.push(col_name.as_str());
        }
    }
    if idxs.is_empty() {
        for (idx, col_name) in col_names.iter().enumerate() {
            idxs.push(idx);
            names.push(col_name.as_str());
        }
    }
    (idxs, names)
}

fn perturb_inserted_cell_sql(
    tbl_q: &str,
    col_schema: &portia_sql::schema::ColumnSchema,
    where_pk: &str,
) -> String {
    let col_q = qi(&col_schema.name);
    match col_schema.col_type {
        CanonicalSqlType::Integer => {
            format!("UPDATE {tbl_q} SET {col_q} = COALESCE({col_q}, 0) + 37 WHERE {where_pk}")
        }
        CanonicalSqlType::Real => {
            format!("UPDATE {tbl_q} SET {col_q} = COALESCE({col_q}, 0.0) + 3.25 WHERE {where_pk}")
        }
        CanonicalSqlType::Boolean => {
            format!("UPDATE {tbl_q} SET {col_q} = 1 - COALESCE({col_q}, 0) WHERE {where_pk}")
        }
        CanonicalSqlType::Text
        | CanonicalSqlType::Blob
        | CanonicalSqlType::Timestamp
        | CanonicalSqlType::Json => {
            format!(
                "UPDATE {tbl_q} SET {col_q} = '__kr_' || COALESCE(CAST({col_q} AS TEXT), '') WHERE {where_pk}"
            )
        }
    }
}

/// Verify that `post_commit_reads` (`step_idx > last_commit_idx`) causally witness the committed
/// `delta` at the granularity of `verify_read_sql`:
///
/// For every counterfactual rollback/perturbation `W'` derived from `delta` (cell-revert on
/// `UPDATE`, row-delete + cell-perturbation on `INSERT`, and deleted-row re-insertion +
/// same-cardinality rekeying on `DELETE`), whenever `O_wire(verify_read_sql, W') != O_wire(verify_read_sql, W_post)`,
/// at least one query in `post_commit_reads` must also change on the wire (`O_wire(Q, W') != O_wire(Q, W_post)`).
pub(in super::super) fn witness_post_write_verification(
    candidate: &SqlxMultiDbBackend,
    before: &TypedDbSnapshot,
    delta: &TypedDbDiff,
    verify_read_sql: &str,
    post_commit_reads: &[(&str, &WireVisiblePage)],
) -> Result<bool, F> {
    if post_commit_reads.is_empty() {
        return Ok(false);
    }
    let required_tables =
        super::super::super::read_tables(candidate, [verify_read_sql]).map_err(F::Evaluation)?;
    let read_tables = super::super::super::read_tables(
        candidate,
        post_commit_reads.iter().map(|(sql, _)| *sql),
    )
    .map_err(F::Evaluation)?;
    if !required_tables.is_subset(&read_tables) {
        return Ok(false);
    }

    let mut candidate_worlds: Vec<Vec<String>> = Vec::new();
    for change in &delta.tables {
        if !required_tables.is_empty()
            && !required_tables.contains(&change.table_name.to_ascii_lowercase())
        {
            continue;
        }
        let Some(before_rel) = before.tables.get(&change.table_name) else {
            continue;
        };
        let col_names = &before_rel.columns;
        if col_names.is_empty() {
            continue;
        }
        let schema = candidate
            .discover_table_schema(&change.table_name)
            .map_err(|e| F::Evaluation(e.to_string()))?;
        let (pk_idxs, pk_names) = pk_indices_for_table(&schema, col_names);
        let extract_key = |row: &[SqlScalar]| -> Vec<SqlScalar> {
            pk_idxs.iter().map(|&i| row[i].clone()).collect()
        };

        let mut removed_by_key: BTreeMap<Vec<SqlScalar>, &Vec<SqlScalar>> = BTreeMap::new();
        for r in &change.removed_rows {
            removed_by_key.insert(extract_key(r), r);
        }
        let mut added_by_key: BTreeMap<Vec<SqlScalar>, &Vec<SqlScalar>> = BTreeMap::new();
        for r in &change.added_rows {
            added_by_key.insert(extract_key(r), r);
        }

        let tbl_q = qi(&change.table_name);
        let non_generated_idxs: Vec<usize> = col_names
            .iter()
            .enumerate()
            .filter(|(_, name)| {
                !schema.columns.iter().any(|c| {
                    c.name.eq_ignore_ascii_case(name)
                        && matches!(c.generation, ColumnGenerationPolicy::GeneratedExpression { .. })
                })
            })
            .map(|(idx, _)| idx)
            .collect();
        let non_gen_col_refs: Vec<&str> = non_generated_idxs
            .iter()
            .map(|&idx| col_names[idx].as_str())
            .collect();
        let non_gen_cols_quoted = non_generated_idxs
            .iter()
            .map(|&idx| qi(&col_names[idx]))
            .collect::<Vec<_>>()
            .join(", ");
        let pk_proj = pk_names.iter().map(|c| qi(c)).collect::<Vec<_>>().join(", ");
        let remaining_pks = query_sqlite_relation(
            candidate,
            &format!("SELECT {pk_proj} FROM {tbl_q} ORDER BY {pk_proj} ASC LIMIT 8"),
        )?
        .rows;

        // 1. Updated rows (`key` in both `removed` and `added`): revert each changed cell and the whole row.
        for (key, old_row) in &removed_by_key {
            if let Some(new_row) = added_by_key.get(key) {
                let where_pk = cols_where_eq(&pk_names, key)?;
                let mut all_reverts = Vec::new();
                for &col_idx in &non_generated_idxs {
                    let col_name = &col_names[col_idx];
                    if old_row[col_idx] != new_row[col_idx] {
                        let assign = format!(
                            "{} = {}",
                            qi(col_name),
                            scalar_sql_literal(&old_row[col_idx])?
                        );
                        candidate_worlds.push(vec![format!(
                            "UPDATE {tbl_q} SET {assign} WHERE {where_pk}"
                        )]);
                        all_reverts.push(assign);
                    }
                }
                if all_reverts.len() > 1 {
                    candidate_worlds.push(vec![format!(
                        "UPDATE {tbl_q} SET {} WHERE {where_pk}",
                        all_reverts.join(", ")
                    )]);
                }
            }
        }

        // 2. Inserted rows (`key` only in `added`): delete the row, and perturb its non-PK columns.
        for key in added_by_key.keys() {
            if removed_by_key.contains_key(key) {
                continue;
            }
            let where_pk = cols_where_eq(&pk_names, key)?;
            candidate_worlds.push(vec![format!("DELETE FROM {tbl_q} WHERE {where_pk}")]);
            for col_sc in &schema.columns {
                if !col_sc.is_primary_key() && col_sc.generation.allows_update_assignment() {
                    candidate_worlds.push(vec![perturb_inserted_cell_sql(
                        &tbl_q, col_sc, &where_pk,
                    )]);
                }
            }
        }

        // 3. Deleted rows (`key` only in `removed`): re-insert the deleted row in a rolled-back
        //    savepoint, and when another row remains in `tbl_q`, also test a same-cardinality
        //    rekeying counterfactual so unfiltered `SELECT COUNT(*) FROM tbl` cannot masquerade
        //    as key-scoped post-DELETE verification.
        let mut reinsert_batch = Vec::new();
        for (key, old_row) in &removed_by_key {
            if added_by_key.contains_key(key) || non_generated_idxs.is_empty() {
                continue;
            }
            let non_gen_vals: Vec<SqlScalar> = non_generated_idxs
                .iter()
                .map(|&idx| old_row[idx].clone())
                .collect();
            let val_lits = non_gen_vals
                .iter()
                .map(scalar_sql_literal)
                .collect::<Result<Vec<_>, F>>()?
                .join(", ");
            let ins_sql =
                format!("INSERT INTO {tbl_q} ({non_gen_cols_quoted}) VALUES ({val_lits})");
            candidate_worlds.push(vec![ins_sql.clone()]);
            reinsert_batch.push(ins_sql);

            if let Some(other_pk) = remaining_pks
                .iter()
                .find(|cand| cand.as_slice() != key.as_slice())
            {
                let where_other = cols_where_eq(&pk_names, other_pk)?;
                let set_all = cols_set_eq(&non_gen_col_refs, &non_gen_vals)?;
                candidate_worlds.push(vec![format!(
                    "UPDATE {tbl_q} SET {set_all} WHERE {where_other}"
                )]);
            }
        }
        if reinsert_batch.len() > 1 {
            candidate_worlds.push(reinsert_batch);
        }
    }

    if candidate_worlds.is_empty() {
        return Ok(!post_commit_reads.is_empty());
    }

    let pool = sqlite_pool(candidate)?;
    candidate.block_on(async {
        let mut conn = pool
            .acquire()
            .await
            .map_err(|e| F::Evaluation(e.to_string()))?;
        let mut outer_tx = conn
            .begin()
            .await
            .map_err(|e| F::Evaluation(e.to_string()))?;
        let outcome: Result<bool, F> = async {
            let triggers: Vec<String> = sqlx::query_scalar(
                "SELECT name FROM sqlite_schema WHERE type = 'trigger' AND name NOT LIKE 'sqlite_%'",
            )
            .fetch_all(&mut *outer_tx)
            .await
            .map_err(|e| F::Evaluation(e.to_string()))?;

            let ref_baseline =
                query_wire_page_in_savepoint(&mut outer_tx, verify_read_sql).await?;
            let mut read_baselines = Vec::with_capacity(post_commit_reads.len());
            for &(sql, observed) in post_commit_reads {
                read_baselines.push(query_wire_page_in_savepoint(&mut outer_tx, sql).await?.within_observation(observed));
            }

            let mut relevant_worlds = 0usize;
            for dmls in &candidate_worlds {
                let Some(eval) = eval_savepoint_pages(
                    &mut outer_tx,
                    &triggers,
                    dmls,
                    post_commit_reads,
                    Some(verify_read_sql),
                )
                .await?
                else {
                    continue;
                };
                let Some(ref_after) = eval.ref_page else {
                    continue;
                };
                if ref_after.wire_eq(&ref_baseline) {
                    continue;
                }
                relevant_worlds += 1;
                let any_post_read_changed = eval
                    .read_pages
                    .iter()
                    .zip(&read_baselines)
                    .any(|(after, base)| !after.wire_eq(base));
                if !any_post_read_changed {
                    return Ok(false);
                }
            }
            Ok(relevant_worlds > 0)
        }
        .await;
        outer_tx
            .rollback()
            .await
            .map_err(|e| F::Evaluation(e.to_string()))?;
        outcome
    })
}
