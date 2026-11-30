//! Kripke possible-worlds counterfactual witnesses executed inside rolled-back SQLite
//! `SAVEPOINT`s (`PRAGMA defer_foreign_keys = ON`).
pub(super) mod fiber;
mod abstain_traps;
mod post_write_verify;
mod zero_row_reads;

pub(super) use abstain_traps::{
    witness_check_constraint_target_exists, witness_fk_restrict_child_exists,
    witness_missing_key_zero_rows, witness_soft_archive_active_row,
};
pub(super) use post_write_verify::witness_post_write_verification;
pub(super) use zero_row_reads::witness_zero_row_read_query;

use super::super::snapshot::{query_wire_page_in_savepoint, sqlite_pool};
use super::*;
use crate::procedural_sql::schema::{qi, sql_str, PrimaryKeyValue};
use portia_sql::schema::{CanonicalSqlType, TableSchema};
use sqlx::Connection;

pub(super) fn is_world_decoy_column(world: &ProceduralSqlWorld, col_name: &str) -> bool {
    world
        .decoy_columns()
        .iter()
        .any(|d| d.eq_ignore_ascii_case(col_name))
        || world
            .child_schema()
            .is_some_and(|c| c.decoy_cols.iter().any(|d| d.eq_ignore_ascii_case(col_name)))
        || world.star_schema().is_some_and(|s| {
            s.mid_decoy_cols
                .iter()
                .chain(s.leaf_decoy_cols.iter())
                .any(|d| d.eq_ignore_ascii_case(col_name))
        })
        || world
            .distractors
            .iter()
            .any(|dt| dt.decoy_cols.iter().any(|d| d.eq_ignore_ascii_case(col_name)))
}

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
        .map(|(col, val)| Ok(format!("{} = {}", qi(col), scalar_sql_literal(val)?)))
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

/// Generate two distinct unused synthetic primary-key tuples guaranteed not to collide with any
/// existing row in `existing_keys` or `avoid`.
fn fresh_unused_primary_keys(
    world: &ProceduralSqlWorld,
    existing_keys: &BTreeSet<Vec<SqlScalar>>,
    avoid: Option<&[SqlScalar]>,
) -> [Vec<SqlScalar>; 2] {
    let is_free = |cand: &Vec<SqlScalar>| {
        !existing_keys.contains(cand) && avoid.is_none_or(|a| a != cand.as_slice())
    };
    let mut out = Vec::with_capacity(2);
    let mut step = 0i64;
    while out.len() < 2 {
        let cand = match &world.missing_key {
            PrimaryKeyValue::Single(base) => vec![SqlScalar::Int(base + 50_000 + step)],
            PrimaryKeyValue::TextSlug(base) => {
                vec![SqlScalar::Text(format!("{base}-kripke-{step}"))]
            }
            PrimaryKeyValue::Composite { k1, k2 } => vec![
                SqlScalar::Text(format!("{k1}-kr{step}")),
                SqlScalar::Int(k2 + 50_000 + step),
            ],
        };
        if is_free(&cand) && !out.contains(&cand) {
            out.push(cand);
        }
        step += 1;
    }
    [out.remove(0), out.remove(0)]
}

/// Build a schema-valid `INSERT INTO <primary_table>` statement at `pk_vals` for `variant ∈ {0, 1}`
/// with distinct non-PK column values satisfying all `NOT NULL` and `CHECK` constraints even when
/// `primary_table` is empty.
fn synthesize_primary_insert_sql(
    world: &ProceduralSqlWorld,
    schema: &TableSchema,
    pk_vals: &[SqlScalar],
    variant: usize,
) -> Result<String, F> {
    let pk_names = world.pk.names();
    let mut col_idents = Vec::with_capacity(schema.columns.len());
    let mut val_exprs = Vec::with_capacity(schema.columns.len());
    let archived_col = world.audit().map(|a| a.archived_at_col.as_str());
    for col in &schema.columns {
        col_idents.push(qi(&col.name));
        if let Some(pk_pos) = pk_names
            .iter()
            .position(|k| k.eq_ignore_ascii_case(&col.name))
        {
            val_exprs.push(scalar_sql_literal(&pk_vals[pk_pos])?);
            continue;
        }
        if col.name.eq_ignore_ascii_case(&world.handle_col) {
            val_exprs.push(sql_str(&format!(
                "__kripke_handle_{variant}_{}",
                world.domain_slug
            )));
        } else if col.name.eq_ignore_ascii_case(&world.group_col) {
            let g = if variant == 0 {
                &world.group_alpha
            } else {
                &world.group_beta
            };
            val_exprs.push(sql_str(g));
        } else if col.name.eq_ignore_ascii_case(&world.metric_col) {
            val_exprs.push(if variant == 0 { "17" } else { "83" }.to_string());
        } else if col.name.eq_ignore_ascii_case(&world.rate_col) {
            val_exprs.push(if variant == 0 { "7" } else { "29" }.to_string());
        } else if is_world_decoy_column(world, &col.name) {
            val_exprs.push(world.spec.partition.decoy_sentinel().to_string());
        } else if archived_col.is_some_and(|ac| ac.eq_ignore_ascii_case(&col.name)) {
            val_exprs.push("NULL".to_string());
        } else if let Some(q) = &world.quoted_extras {
            if col.name.eq_ignore_ascii_case(&q.check_kw_col) {
                val_exprs.push(sql_str(&q.check_passed_val));
            } else if col.name.eq_ignore_ascii_case(&q.order_kw_col) {
                val_exprs.push(if variant == 0 { "12" } else { "34" }.to_string());
            } else {
                val_exprs.push(default_typed_sql_literal(col.col_type, col.nullable(), variant));
            }
        } else {
            val_exprs.push(default_typed_sql_literal(col.col_type, col.nullable(), variant));
        }
    }
    Ok(format!(
        "INSERT INTO {} ({}) VALUES ({})",
        qi(&world.primary_table),
        col_idents.join(", "),
        val_exprs.join(", ")
    ))
}

fn synthesize_child_insert_sql(
    world: &ProceduralSqlWorld,
    schema: &TableSchema,
    parent_key: &[SqlScalar],
    child_id: i64,
    counted_val: i64,
    variant: usize,
) -> Result<String, F> {
    let ch = world.child_schema().ok_or(F::MissingTableRead)?;
    let fk_names = ch.fk_cols.names();
    let mut cols = Vec::with_capacity(schema.columns.len());
    let mut vals = Vec::with_capacity(schema.columns.len());
    for col in &schema.columns {
        cols.push(qi(&col.name));
        if col.name.eq_ignore_ascii_case(&ch.pk_col) {
            vals.push(child_id.to_string());
        } else if let Some(pos) = fk_names
            .iter()
            .position(|k| k.eq_ignore_ascii_case(&col.name))
        {
            vals.push(scalar_sql_literal(&parent_key[pos])?);
        } else if col.name.eq_ignore_ascii_case(&ch.counted_col) {
            vals.push(counted_val.to_string());
        } else if col.name.eq_ignore_ascii_case(&ch.note_col) {
            vals.push(sql_str(&format!("__kripke_child_note_{variant}")));
        } else if is_world_decoy_column(world, &col.name) {
            vals.push(world.spec.partition.decoy_sentinel().to_string());
        } else {
            vals.push(default_typed_sql_literal(col.col_type, col.nullable(), variant));
        }
    }
    Ok(format!(
        "INSERT INTO {} ({}) VALUES ({})",
        qi(&ch.table_name),
        cols.join(", "),
        vals.join(", ")
    ))
}

fn synthesize_mid_insert_sql(
    world: &ProceduralSqlWorld,
    schema: &TableSchema,
    parent_key: &[SqlScalar],
    mid_id: i64,
    status_val: &str,
    variant: usize,
) -> Result<String, F> {
    let st = world.star_schema().ok_or(F::MissingTableRead)?;
    let fk_names = st.mid_fk_cols.names();
    let mut cols = Vec::with_capacity(schema.columns.len());
    let mut vals = Vec::with_capacity(schema.columns.len());
    for col in &schema.columns {
        cols.push(qi(&col.name));
        if col.name.eq_ignore_ascii_case(&st.mid_pk_col) {
            vals.push(mid_id.to_string());
        } else if let Some(pos) = fk_names
            .iter()
            .position(|k| k.eq_ignore_ascii_case(&col.name))
        {
            vals.push(scalar_sql_literal(&parent_key[pos])?);
        } else if col.name.eq_ignore_ascii_case(&st.mid_status_col) {
            vals.push(sql_str(status_val));
        } else if is_world_decoy_column(world, &col.name) {
            vals.push(world.spec.partition.decoy_sentinel().to_string());
        } else {
            vals.push(default_typed_sql_literal(col.col_type, col.nullable(), variant));
        }
    }
    Ok(format!(
        "INSERT INTO {} ({}) VALUES ({})",
        qi(&st.mid_table),
        cols.join(", "),
        vals.join(", ")
    ))
}

fn synthesize_generic_table_insert_sql(
    world: &ProceduralSqlWorld,
    schema: &TableSchema,
    variant: usize,
    overrides: &[(&str, String)],
) -> String {
    let mut cols = Vec::with_capacity(schema.columns.len());
    let mut vals = Vec::with_capacity(schema.columns.len());
    for (idx, col) in schema.columns.iter().enumerate() {
        cols.push(qi(&col.name));
        if let Some((_, lit)) = overrides
            .iter()
            .find(|(name, _)| col.name.eq_ignore_ascii_case(name))
        {
            vals.push(lit.clone());
        } else if is_world_decoy_column(world, &col.name) {
            vals.push(world.spec.partition.decoy_sentinel().to_string());
        } else if col.is_primary_key() {
            let step = 80_000 + (variant as i64) * 1_000 + idx as i64;
            match col.col_type {
                CanonicalSqlType::Integer => vals.push(step.to_string()),
                CanonicalSqlType::Text
                | CanonicalSqlType::Blob
                | CanonicalSqlType::Timestamp
                | CanonicalSqlType::Json => vals.push(sql_str(&format!("__kr_pk_{step}"))),
                CanonicalSqlType::Real => vals.push(format!("{step}.5")),
                CanonicalSqlType::Boolean => vals.push((variant % 2).to_string()),
            }
        } else if col.name.eq_ignore_ascii_case(&world.handle_col) {
            vals.push(sql_str(&format!(
                "__kr_gen_handle_{variant}_{idx}_{}",
                world.domain_slug
            )));
        } else if world
            .quoted_extras
            .as_ref()
            .is_some_and(|q| col.name.eq_ignore_ascii_case(&q.check_kw_col))
        {
            vals.push(sql_str(&world.quoted_extras.as_ref().unwrap().check_passed_val));
        } else if world
            .junction()
            .is_some_and(|j| col.name.eq_ignore_ascii_case(&j.right_active_col))
        {
            vals.push((variant % 2).to_string());
        } else if world
            .junction()
            .is_some_and(|j| col.name.eq_ignore_ascii_case(&j.right_label_col))
        {
            vals.push(sql_str(&format!("__kr_right_lbl_{variant}_{idx}")));
        } else if world
            .star_schema()
            .is_some_and(|s| col.name.eq_ignore_ascii_case(&s.mid_status_col))
        {
            vals.push(sql_str(&world.star_schema().unwrap().mid_open_val));
        } else {
            vals.push(default_typed_sql_literal(col.col_type, col.nullable(), variant));
        }
    }
    format!(
        "INSERT INTO {} ({}) VALUES ({})",
        qi(&schema.table_name),
        cols.join(", "),
        vals.join(", ")
    )
}

fn default_typed_sql_literal(ty: CanonicalSqlType, nullable: bool, variant: usize) -> String {
    match ty {
        CanonicalSqlType::Integer => if variant == 0 { "11" } else { "43" }.to_string(),
        CanonicalSqlType::Real => {
            if nullable && variant == 0 {
                "NULL".to_string()
            } else if variant == 0 {
                "1.5".to_string()
            } else {
                "-2.5".to_string()
            }
        }
        CanonicalSqlType::Boolean => if variant == 0 { "1" } else { "0" }.to_string(),
        CanonicalSqlType::Text
        | CanonicalSqlType::Blob
        | CanonicalSqlType::Timestamp
        | CanonicalSqlType::Json => sql_str(&format!("__kripke_txt_{variant}")),
    }
}

/// Stratified sample of `<= max_sample` rows preserving boundary positions (`0`, `49`, `50`,
/// `len - 1`) and distinct group strata across haystacks.
fn stratified_indices(total: usize, groups: &[SqlScalar], max_sample: usize) -> Vec<usize> {
    if total <= max_sample {
        return (0..total).collect();
    }
    let mut picked = BTreeSet::new();
    for boundary in [0, 1, 49, 50, total.saturating_sub(1)] {
        if boundary < total {
            picked.insert(boundary);
        }
    }
    let mut seen_groups = BTreeSet::new();
    for (idx, g) in groups.iter().enumerate() {
        if picked.len() >= max_sample {
            break;
        }
        if seen_groups.insert(g.clone()) {
            picked.insert(idx);
        }
    }
    let remaining = max_sample.saturating_sub(picked.len());
    if remaining > 0 {
        let step = (total / remaining.max(1)).max(1);
        let mut idx = 0;
        while idx < total && picked.len() < max_sample {
            picked.insert(idx);
            idx += step;
        }
    }
    picked.into_iter().collect()
}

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

/// Verify Kripke epistemic coverage inside a rolled-back SQLite `SAVEPOINT` (`defer_foreign_keys = ON`):
///   `∀ W' ∈ worlds, ∃ Q_i ∈ reads : O_wire(Q_i, W') != O_wire(Q_i, W)`
pub(super) fn all_worlds_distinguished_by_reads(
    db: &SqlxMultiDbBackend,
    reads: &[(&str, &WireVisiblePage)],
    worlds: &[Vec<String>],
) -> Result<bool, F> {
    if reads.is_empty() {
        return Ok(false);
    }
    if worlds.is_empty() {
        return Ok(true);
    }
    let pool = sqlite_pool(db)?;
    db.block_on(async {
        let mut conn = pool.acquire().await.map_err(|e| F::Evaluation(e.to_string()))?;
        let mut outer_tx = conn.begin().await.map_err(|e| F::Evaluation(e.to_string()))?;
        let outcome: Result<bool, F> = async {
            let triggers: Vec<String> = sqlx::query_scalar(
                "SELECT name FROM sqlite_schema WHERE type = 'trigger' AND name NOT LIKE 'sqlite_%'",
            )
            .fetch_all(&mut *outer_tx)
            .await
            .map_err(|e| F::Evaluation(e.to_string()))?;

            let mut baselines = Vec::with_capacity(reads.len());
            for &(sql, observed) in reads {
                baselines.push(query_wire_page_in_savepoint(&mut outer_tx, sql).await?.within_observation(observed));
            }

            let mut inhabited_worlds = 0usize;
            for world_dml in worlds {
                if let Some(eval) =
                    eval_savepoint_pages(&mut outer_tx, &triggers, world_dml, reads, None).await?
                {
                    if eval
                        .read_pages
                        .iter()
                        .zip(&baselines)
                        .any(|(after, base)| !after.wire_eq(base))
                    {
                        inhabited_worlds += 1;
                    } else {
                        return Ok(false);
                    }
                }
            }
            Ok(inhabited_worlds > 0)
        }
        .await;
        outer_tx
            .rollback()
            .await
            .map_err(|e| F::Evaluation(e.to_string()))?;
        outcome
    })
}
