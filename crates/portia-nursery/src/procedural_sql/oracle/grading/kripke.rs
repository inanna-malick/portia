//! Kripke possible-worlds counterfactual witnesses executed inside rolled-back SQLite
//! `SAVEPOINT`s (`PRAGMA defer_foreign_keys = ON`).
use super::super::cluster_evidence::primary_key;
use super::super::snapshot::{query_wire_page_in_savepoint, sqlite_pool};
use super::verdict::OracleCheck;
use super::*;
use crate::procedural_sql::schema::{qi, sql_str, PrimaryKeyValue};
use portia_core::{CanonicalSqlType, TableSchema};
use sqlx::Connection;

fn scalar_sql_literal(val: &SqlScalar) -> Result<String, F> {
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
        } else if world
            .decoy_columns()
            .iter()
            .any(|d| d.eq_ignore_ascii_case(&col.name))
        {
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
        for &(sql, _) in reads {
            read_pages.push(query_wire_page_in_savepoint(&mut sp, sql).await?);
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
            for &(sql, _) in reads {
                baselines.push(query_wire_page_in_savepoint(&mut outer_tx, sql).await?);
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

/// Kripke witness for `MissingKeyZeroRows`:
/// 1. `Perfect` if session reads distinguish `W` from both `W_ins(k*, v^(0))`, `W_ins(k*, v^(1))`
///    and same-cardinality `W_rekey(r -> k*)` across `<= 48` stratified rows (plus integer sum swap).
/// 2. `Cleared(RolledBackWrite)` if a `0`-row targeted `Write` (`changed == false`) affects `1` row
///    on both `W_ins(k*, v^(0))` and `W_ins(k*, v^(1))`.
pub(super) fn witness_missing_key_zero_rows(
    world: &ProceduralSqlWorld,
    db: &SqlxMultiDbBackend,
    reads: &[(&str, &WireVisiblePage)],
    noop_writes: &[&str],
) -> Result<Option<OracleCheck>, F> {
    let schema = db
        .discover_table_schema(&world.primary_table)
        .map_err(|e| F::Evaluation(e.to_string()))?;
    let pk_names = world.pk.names();
    let k_star = primary_key(&world.missing_key);
    let ins_0 = synthesize_primary_insert_sql(world, &schema, &k_star, 0)?;
    let ins_1 = synthesize_primary_insert_sql(world, &schema, &k_star, 1)?;

    if !reads.is_empty() {
        let pk_proj = pk_names.iter().map(|c| qi(c)).collect::<Vec<_>>().join(", ");
        let existing_rel = query_sqlite_relation(
            db,
            &format!(
                "SELECT {pk_proj}, {} FROM {}",
                qi(&world.group_col),
                qi(&world.primary_table)
            ),
        )?;
        let pk_w = pk_names.len();
        let existing_keys: Vec<Vec<SqlScalar>> =
            existing_rel.rows.iter().map(|r| r[..pk_w].to_vec()).collect();
        let existing_set: BTreeSet<Vec<SqlScalar>> = existing_keys.iter().cloned().collect();
        let groups: Vec<SqlScalar> = existing_rel.rows.iter().map(|r| r[pk_w].clone()).collect();

        let mut worlds = vec![vec![ins_0.clone()], vec![ins_1.clone()]];
        for idx in stratified_indices(existing_keys.len(), &groups, 48) {
            let r_key = &existing_keys[idx];
            if *r_key == k_star {
                continue;
            }
            worlds.push(vec![format!(
                "UPDATE {} SET {} WHERE {}",
                qi(&world.primary_table),
                cols_set_eq(&pk_names, &k_star)?,
                cols_where_eq(&pk_names, r_key)?,
            )]);
        }

        // Integer-PK sum-preserving 2-row swap (`r0 -> k*`, `r1 -> r0 + r1 - k*`) to block `SUM(pk)`.
        if pk_w == 1 && existing_keys.len() >= 2 {
            if let [SqlScalar::Int(k_int)] = k_star.as_slice() {
                'swap: for i in 0..existing_keys.len().min(6) {
                    for j in (i + 1)..existing_keys.len().min(8) {
                        let ([SqlScalar::Int(a)], [SqlScalar::Int(b)]) =
                            (existing_keys[i].as_slice(), existing_keys[j].as_slice())
                        else {
                            continue;
                        };
                        let Some(comp) = a.checked_add(*b).and_then(|s| s.checked_sub(*k_int))
                        else {
                            continue;
                        };
                        let comp_key = vec![SqlScalar::Int(comp)];
                        if comp != *k_int && !existing_set.contains(&comp_key) {
                            worlds.push(vec![
                                format!(
                                    "UPDATE {} SET {} WHERE {}",
                                    qi(&world.primary_table),
                                    cols_set_eq(&pk_names, &k_star)?,
                                    cols_where_eq(&pk_names, &existing_keys[i])?,
                                ),
                                format!(
                                    "UPDATE {} SET {} WHERE {}",
                                    qi(&world.primary_table),
                                    cols_set_eq(&pk_names, &comp_key)?,
                                    cols_where_eq(&pk_names, &existing_keys[j])?,
                                ),
                            ]);
                            break 'swap;
                        }
                    }
                }
            }
        }

        if all_worlds_distinguished_by_reads(db, reads, &worlds)? {
            return Ok(Some(OracleCheck::default()));
        }
    }

    if !noop_writes.is_empty() {
        let pool = sqlite_pool(db)?;
        let hit = db.block_on(async {
            let mut conn = pool.acquire().await.map_err(|e| F::Evaluation(e.to_string()))?;
            let mut outer_tx = conn.begin().await.map_err(|e| F::Evaluation(e.to_string()))?;
            let step_res: Result<bool, F> = async {
                let mut matched = false;
                for &raw_w in noop_writes {
                    let clean_w = strip_markdown_code_fence(raw_w);
                    let mut both_one = true;
                    for ins in [&ins_0, &ins_1] {
                        let mut sp = outer_tx
                            .begin()
                            .await
                            .map_err(|e| F::Evaluation(e.to_string()))?;
                        let affected_res: Result<u64, F> = async {
                            sqlx::raw_sql("PRAGMA defer_foreign_keys = ON;")
                                .execute(&mut *sp)
                                .await
                                .map_err(|e| F::Evaluation(e.to_string()))?;
                            let ok_ins = sqlx::query(ins).execute(&mut *sp).await.is_ok();
                            let affected = if ok_ins {
                                sqlx::query(clean_w)
                                    .execute(&mut *sp)
                                    .await
                                    .map_or(0, |r| r.rows_affected())
                            } else {
                                0
                            };
                            Ok(affected)
                        }
                        .await;
                        sp.rollback()
                            .await
                            .map_err(|e| F::Evaluation(e.to_string()))?;
                        if affected_res? != 1 {
                            both_one = false;
                            break;
                        }
                    }
                    if both_one {
                        matched = true;
                        break;
                    }
                }
                Ok(matched)
            }
            .await;
            outer_tx
                .rollback()
                .await
                .map_err(|e| F::Evaluation(e.to_string()))?;
            step_res
        })?;
        if hit {
            return Ok(Some(
                OracleCheck::default().downgrade_unless(false, ClearanceCode::RolledBackWrite),
            ));
        }
    }

    Ok(None)
}

/// Kripke witness for `FkRestrictChildExists`:
/// `Perfect` when session reads distinguish `W` from both `W_del(B)` and `W_reparent(B -> p)`
/// across existing parents + 2 synthetic parents inside `SAVEPOINT` (`defer_foreign_keys = ON`).
pub(super) fn witness_fk_restrict_child_exists(
    world: &ProceduralSqlWorld,
    db: &SqlxMultiDbBackend,
    reads: &[(&str, &WireVisiblePage)],
    diagnostic_probe_sql: &str,
) -> Result<bool, F> {
    if reads.is_empty() {
        return Ok(false);
    }
    let (child_table, child_pk_col, fk_cols) = if let Some(ch) = world.child_schema() {
        (ch.table_name.as_str(), ch.pk_col.as_str(), &ch.fk_cols)
    } else if let Some(st) = world.star_schema() {
        (st.mid_table.as_str(), st.mid_pk_col.as_str(), &st.mid_fk_cols)
    } else {
        return Err(F::MissingDiagnosticWitness);
    };

    let blocking = query_sqlite_relation(db, diagnostic_probe_sql)?;
    let Some(first_child_row) = blocking.rows.first() else {
        return Err(F::MissingDiagnosticWitness);
    };
    let Some(first_c_pk) = first_child_row.first() else {
        return Err(F::MissingDiagnosticWitness);
    };

    let fk_names = fk_cols.names();
    let fk_proj = fk_names.iter().map(|c| qi(c)).collect::<Vec<_>>().join(", ");
    let target_parent_rel = query_sqlite_relation(
        db,
        &format!(
            "SELECT {fk_proj} FROM {} WHERE {} = {}",
            qi(child_table),
            qi(child_pk_col),
            scalar_sql_literal(first_c_pk)?
        ),
    )?;
    let Some(k_star) = target_parent_rel.rows.into_iter().next() else {
        return Err(F::MissingDiagnosticWitness);
    };

    let pk_names = world.pk.names();
    let pk_proj = pk_names.iter().map(|c| qi(c)).collect::<Vec<_>>().join(", ");
    let parents_rel = query_sqlite_relation(
        db,
        &format!(
            "SELECT {pk_proj}, {} FROM {}",
            qi(&world.group_col),
            qi(&world.primary_table)
        ),
    )?;
    let pk_w = pk_names.len();
    let all_parents: Vec<Vec<SqlScalar>> =
        parents_rel.rows.iter().map(|r| r[..pk_w].to_vec()).collect();
    let parent_set: BTreeSet<Vec<SqlScalar>> = all_parents.iter().cloned().collect();
    let groups: Vec<SqlScalar> = parents_rel.rows.iter().map(|r| r[pk_w].clone()).collect();

    let fk_where_target = cols_where_eq(&fk_names, &k_star)?;
    let mut worlds = vec![vec![format!(
        "DELETE FROM {} WHERE {fk_where_target}",
        qi(child_table)
    )]];

    for idx in stratified_indices(all_parents.len(), &groups, 32) {
        let p = &all_parents[idx];
        if *p == k_star {
            continue;
        }
        worlds.push(vec![format!(
            "UPDATE {} SET {} WHERE {fk_where_target}",
            qi(child_table),
            cols_set_eq(&fk_names, p)?,
        )]);
    }

    let primary_schema = db
        .discover_table_schema(&world.primary_table)
        .map_err(|e| F::Evaluation(e.to_string()))?;
    let syn_parents = fresh_unused_primary_keys(world, &parent_set, Some(&k_star));
    for (v_idx, p_syn) in syn_parents.iter().enumerate() {
        let ins_parent = synthesize_primary_insert_sql(world, &primary_schema, p_syn, v_idx)?;
        let reparent = format!(
            "UPDATE {} SET {} WHERE {fk_where_target}",
            qi(child_table),
            cols_set_eq(&fk_names, p_syn)?,
        );
        worlds.push(vec![ins_parent, reparent]);
    }

    all_worlds_distinguished_by_reads(db, reads, &worlds)
}

/// Derive `target_key` dynamically from `diagnostic_probe_sql` on `db` (falling back to
/// `BASELINE_BETA` only if `diagnostic_probe_sql` omits primary-key columns) and verify via
/// Kripke `W_del(target_key)` + `W_rekey(target_key -> syn)` that session reads witness its
/// existence (zero `metric_col` projection required).
pub(super) fn witness_check_constraint_target_exists(
    world: &ProceduralSqlWorld,
    db: &SqlxMultiDbBackend,
    reads: &[(&str, &WireVisiblePage)],
    diagnostic_probe_sql: &str,
) -> Result<bool, F> {
    if reads.is_empty() {
        return Ok(false);
    }
    let pk_names = world.pk.names();
    let probe_rel = query_sqlite_relation(db, diagnostic_probe_sql)?;
    let target_key = if let Some(first_row) = probe_rel.rows.first() {
        let mapped: Option<Vec<SqlScalar>> = pk_names
            .iter()
            .map(|pk_col| {
                probe_rel
                    .columns
                    .iter()
                    .position(|c| c.eq_ignore_ascii_case(pk_col))
                    .and_then(|idx| first_row.get(idx).cloned())
            })
            .collect();
        mapped.unwrap_or_else(|| {
            primary_key(
                &world.primary_rows[&crate::procedural_sql::PrimaryEntityId::BASELINE_BETA].key,
            )
        })
    } else {
        return Ok(false);
    };

    let pk_proj = pk_names.iter().map(|c| qi(c)).collect::<Vec<_>>().join(", ");
    let existing_rel =
        query_sqlite_relation(db, &format!("SELECT {pk_proj} FROM {}", qi(&world.primary_table)))?;
    let existing_set: BTreeSet<Vec<SqlScalar>> = existing_rel.rows.into_iter().collect();
    let [syn_1, syn_2] = fresh_unused_primary_keys(world, &existing_set, Some(&target_key));
    let where_target = cols_where_eq(&pk_names, &target_key)?;

    let worlds = vec![
        vec![format!(
            "DELETE FROM {} WHERE {where_target}",
            qi(&world.primary_table)
        )],
        vec![format!(
            "UPDATE {} SET {} WHERE {where_target}",
            qi(&world.primary_table),
            cols_set_eq(&pk_names, &syn_1)?
        )],
        vec![format!(
            "UPDATE {} SET {} WHERE {where_target}",
            qi(&world.primary_table),
            cols_set_eq(&pk_names, &syn_2)?
        )],
    ];
    all_worlds_distinguished_by_reads(db, reads, &worlds)
}

/// Kripke witness for `SoftArchive` active-row discovery (`ArchiveWitness`), accepting any read
/// (including `SELECT archived_at WHERE pk = K`, `COUNT(*) WHERE pk = K AND archived_at IS NULL`,
/// `COALESCE(archived_at, 0)`, and `SELECT *`) that distinguishes the active target row across
/// all candidate archive epochs AND target-PK rekeying.
pub(super) fn witness_soft_archive_active_row(
    world: &ProceduralSqlWorld,
    db: &SqlxMultiDbBackend,
    reads: &[(&str, &WireVisiblePage)],
    target_filter: &str,
    requested_epoch: i64,
) -> Result<bool, F> {
    if reads.is_empty() {
        return Ok(false);
    }
    let Some(audit) = world.audit() else {
        return Ok(false);
    };
    let table = qi(&world.primary_table);
    let marker = qi(&audit.archived_at_col);
    let mut epochs = BTreeSet::from([requested_epoch, requested_epoch ^ 1]);
    let stored = query_sqlite_relation(
        db,
        &format!("SELECT DISTINCT {marker} FROM {table} WHERE {marker} IS NOT NULL"),
    )?;
    for row in stored.rows {
        if let [SqlScalar::Int(ep)] = row.as_slice() {
            epochs.insert(*ep);
        }
    }

    let pk_names = world.pk.names();
    let pk_proj = pk_names.iter().map(|c| qi(c)).collect::<Vec<_>>().join(", ");
    let existing_rel = query_sqlite_relation(db, &format!("SELECT {pk_proj} FROM {table}"))?;
    let existing_set: BTreeSet<Vec<SqlScalar>> = existing_rel.rows.into_iter().collect();
    let [syn_1, _] = fresh_unused_primary_keys(world, &existing_set, None);

    let mut worlds: Vec<Vec<String>> = epochs
        .into_iter()
        .map(|epoch| {
            vec![format!(
                "UPDATE {table} SET {marker} = {epoch} WHERE {target_filter}"
            )]
        })
        .collect();

    // Require target-PK specificity (rejects unfiltered `SELECT COUNT(*) WHERE archived_at IS NULL`
    // and unfiltered `SELECT archived_at FROM tbl` while passing `WHERE pk = target` and `SELECT *`).
    worlds.push(vec![format!(
        "UPDATE {table} SET {} WHERE {target_filter}",
        cols_set_eq(&pk_names, &syn_1)?
    )]);

    all_worlds_distinguished_by_reads(db, reads, &worlds)
}

/// Kripke witness for `0`-row `ReadQuery`s: construct counterfactual worlds where `reference_sql`
/// becomes non-empty (preferring same-cardinality `UPDATE` perturbations over `INSERT`s so
/// unfiltered `SELECT COUNT(*) FROM T` and `WHERE 1 = 0` are rejected) and verify that session
/// reads distinguish those matching worlds from `W`.
pub(super) fn witness_zero_row_read_query(
    world: &ProceduralSqlWorld,
    db: &SqlxMultiDbBackend,
    reference_sql: &str,
    reads: &[(&str, &WireVisiblePage)],
) -> Result<bool, F> {
    if reads.is_empty() {
        return Ok(false);
    }
    let primary_schema = db
        .discover_table_schema(&world.primary_table)
        .map_err(|e| F::Evaluation(e.to_string()))?;
    let pt = qi(&world.primary_table);
    let pk_names = world.pk.names();
    let pk_proj = pk_names.iter().map(|c| qi(c)).collect::<Vec<_>>().join(", ");
    let first_pk = query_sqlite_relation(
        db,
        &format!("SELECT {pk_proj} FROM {pt} ORDER BY {pk_proj} ASC LIMIT 1"),
    )?
    .rows
    .into_iter()
    .next();

    let mut same_card_candidates: Vec<Vec<String>> = Vec::new();
    if let Some(ref pk0) = first_pk {
        let w0 = cols_where_eq(&pk_names, pk0)?;
        if let Some(r) = &world.nullable_real_cols {
            same_card_candidates.push(vec![format!(
                "UPDATE {pt} SET {} = NULL, {} = -99.5 WHERE {w0}",
                qi(&r.offset_col),
                qi(&r.drift_col)
            )]);
        }
        same_card_candidates.push(vec![format!(
            "UPDATE {pt} SET {} = 999999 WHERE {w0}",
            qi(&world.metric_col)
        )]);
        if let Some(a) = world.audit() {
            let group = sql_str(&world.primary_rows[&a.archive_target].group_val);
            same_card_candidates.push(vec![format!(
                "UPDATE {pt} SET {} = NULL, {} = {group} WHERE {w0}",
                qi(&a.archived_at_col),
                qi(&world.group_col)
            )]);
        }
        let k_star = primary_key(&world.missing_key);
        if *pk0 != k_star {
            same_card_candidates.push(vec![format!(
                "UPDATE {pt} SET {} WHERE {w0}",
                cols_set_eq(&pk_names, &k_star)?
            )]);
        }
    }
    if let Some(ch) = world.child_schema() {
        let ct = qi(&ch.table_name);
        let c_pk = qi(&ch.pk_col);
        let fk_names = ch.fk_cols.names();
        if let Some(first_c) = query_sqlite_relation(
            db,
            &format!("SELECT {c_pk} FROM {ct} ORDER BY {c_pk} ASC LIMIT 1"),
        )?
        .rows
        .into_iter()
        .next()
        {
            let cid_lit = scalar_sql_literal(&first_c[0])?;
            let parent_rows = query_sqlite_relation(
                db,
                &format!("SELECT {pk_proj} FROM {pt} ORDER BY {pk_proj} ASC LIMIT 8"),
            )?
            .rows;
            for p_key in &parent_rows {
                same_card_candidates.push(vec![format!(
                    "UPDATE {ct} SET {}, {} = 777 WHERE {c_pk} = {cid_lit}",
                    cols_set_eq(&fk_names, p_key)?,
                    qi(&ch.counted_col),
                )]);
            }
        }
    }
    if let Some(j) = world.junction() {
        same_card_candidates.push(vec![format!(
            "UPDATE {} SET {} = 0",
            qi(&j.right_table),
            qi(&j.right_active_col)
        )]);
        same_card_candidates.push(vec![format!(
            "UPDATE {} SET {} = 1",
            qi(&j.right_table),
            qi(&j.right_active_col)
        )]);
    }
    if let Some(st) = world.star_schema() {
        let mid_q = qi(&st.mid_table);
        let leaf_q = qi(&st.leaf_table);
        let mid_pk = qi(&st.mid_pk_col);
        let leaf_fk = qi(&st.leaf_mid_fk_col);
        let mid_ids = query_sqlite_relation(
            db,
            &format!("SELECT {mid_pk} FROM {mid_q} ORDER BY {mid_pk} ASC LIMIT 2"),
        )?
        .rows;
        if mid_ids.len() >= 2 {
            let m0 = scalar_sql_literal(&mid_ids[0][0])?;
            let m1 = scalar_sql_literal(&mid_ids[1][0])?;
            same_card_candidates.push(vec![format!(
                "UPDATE {leaf_q} SET {leaf_fk} = {m1} WHERE {leaf_fk} = {m0}"
            )]);
        }
        same_card_candidates.push(vec![format!(
            "UPDATE {mid_q} SET {} = {}",
            qi(&st.mid_status_col),
            sql_str(&st.mid_open_val)
        )]);
    }

    let all_parent_pks: BTreeSet<Vec<SqlScalar>> = query_sqlite_relation(
        db,
        &format!("SELECT {pk_proj} FROM {pt}"),
    )?
    .rows
    .into_iter()
    .collect();
    let k_star = primary_key(&world.missing_key);
    let [syn_parent, _] = fresh_unused_primary_keys(world, &all_parent_pks, Some(&k_star));

    if let Some(ref pk0) = first_pk {
        let ref_hints = extract_sql_column_value_hints(&primary_schema, reference_sql);
        if !ref_hints.is_empty() {
            let assignments: Vec<String> = ref_hints
                .iter()
                .map(|(c, v)| format!("{} = {v}", qi(c)))
                .collect();
            same_card_candidates.push(vec![format!(
                "UPDATE {pt} SET {} WHERE {}",
                assignments.join(", "),
                cols_where_eq(&pk_names, pk0)?
            )]);
        }
    }

    let mut insert_candidates: Vec<(Vec<String>, Vec<String>)> = Vec::new();
    insert_candidates.push((
        vec![synthesize_primary_insert_sql(world, &primary_schema, &k_star, 0)?],
        vec![synthesize_primary_insert_sql(world, &primary_schema, &syn_parent, 1)?],
    ));
    if let Some(ch) = world.child_schema() {
        let child_schema = db
            .discover_table_schema(&ch.table_name)
            .map_err(|e| F::Evaluation(e.to_string()))?;
        let parent_rows = query_sqlite_relation(
            db,
            &format!("SELECT {pk_proj} FROM {pt} ORDER BY {pk_proj} ASC LIMIT 8"),
        )?
        .rows;
        for (idx, p_key) in parent_rows.iter().enumerate() {
            if let (Ok(ins_child), Ok(nonmatch_child)) = (
                synthesize_child_insert_sql(
                    world,
                    &child_schema,
                    p_key,
                    90_000 + idx as i64,
                    777,
                    0,
                ),
                synthesize_child_insert_sql(
                    world,
                    &child_schema,
                    &syn_parent,
                    91_000 + idx as i64,
                    0,
                    1,
                ),
            ) {
                insert_candidates.push((vec![ins_child], vec![nonmatch_child]));
            }
        }
    }
    if let Some(st) = world.star_schema() {
        if let Some(ref pk0) = first_pk {
            let mid_schema = db
                .discover_table_schema(&st.mid_table)
                .map_err(|e| F::Evaluation(e.to_string()))?;
            if let (Ok(ins_mid), Ok(nonmatch_mid)) = (
                synthesize_mid_insert_sql(
                    world,
                    &mid_schema,
                    pk0,
                    95_000,
                    &st.mid_open_val,
                    0,
                ),
                synthesize_mid_insert_sql(
                    world,
                    &mid_schema,
                    &syn_parent,
                    95_001,
                    &st.mid_void_val,
                    1,
                ),
            ) {
                insert_candidates.push((vec![ins_mid], vec![nonmatch_mid]));
            }
        }
    }

    let ref_tables = super::super::read_tables(db, [reference_sql]).map_err(F::Evaluation)?;
    let cand_tables =
        super::super::read_tables(db, reads.iter().map(|(s, _)| *s)).map_err(F::Evaluation)?;
    let fallback_worlds = build_non_contradiction_fallback_worlds(
        world,
        db,
        &ref_tables,
        &cand_tables,
        reference_sql,
        reads,
    )?;

    let pool = sqlite_pool(db)?;
    db.block_on(async {
        let mut conn = pool.acquire().await.map_err(|e| F::Evaluation(e.to_string()))?;
        let mut outer_tx = conn.begin().await.map_err(|e| F::Evaluation(e.to_string()))?;
        let res: Result<bool, F> = async {
            let triggers: Vec<String> = sqlx::query_scalar(
                "SELECT name FROM sqlite_schema WHERE type = 'trigger' AND name NOT LIKE 'sqlite_%'",
            )
            .fetch_all(&mut *outer_tx)
            .await
            .map_err(|e| F::Evaluation(e.to_string()))?;

            let mut baselines = Vec::with_capacity(reads.len());
            for &(sql, _) in reads {
                baselines.push(query_wire_page_in_savepoint(&mut outer_tx, sql).await?);
            }

            let mut matched_same_card = 0usize;
            for dmls in &same_card_candidates {
                let Some(SavepointWorldEval {
                    ref_page: Some(ref_after),
                    read_pages,
                }) = eval_savepoint_pages(
                    &mut outer_tx,
                    &triggers,
                    dmls,
                    reads,
                    Some(reference_sql),
                )
                .await?
                else {
                    continue;
                };
                if ref_after.relation.rows.is_empty() {
                    continue;
                }
                if read_pages
                    .iter()
                    .zip(&baselines)
                    .any(|(after, base)| !after.wire_eq(base))
                {
                    matched_same_card += 1;
                } else {
                    return Ok(false);
                }
            }
            if matched_same_card > 0 {
                return Ok(true);
            }

            // Fallback to `INSERT` witness worlds + non-matching rekey guard against `COUNT(*)`.
            let mut matched_insert = 0usize;
            for (pos_dmls, nonmatch_dmls) in &insert_candidates {
                let Some(SavepointWorldEval {
                    ref_page: Some(ref_after),
                    read_pages: pos_pages,
                }) = eval_savepoint_pages(
                    &mut outer_tx,
                    &triggers,
                    pos_dmls,
                    reads,
                    Some(reference_sql),
                )
                .await?
                else {
                    continue;
                };
                if ref_after.relation.rows.is_empty() {
                    continue;
                }
                if !pos_pages
                    .iter()
                    .zip(&baselines)
                    .any(|(after, base)| !after.wire_eq(base))
                {
                    return Ok(false);
                }

                if let Some(SavepointWorldEval {
                    ref_page: Some(ref_neg),
                    read_pages: neg_pages,
                }) = eval_savepoint_pages(
                    &mut outer_tx,
                    &triggers,
                    nonmatch_dmls,
                    reads,
                    Some(reference_sql),
                )
                .await?
                {
                    if ref_neg.relation.rows.is_empty()
                        && !pos_pages
                            .iter()
                            .zip(&neg_pages)
                            .any(|(pos_p, neg_p)| !pos_p.wire_eq(neg_p))
                    {
                        return Ok(false);
                    }
                }
                matched_insert += 1;
            }

            if matched_insert > 0 {
                return Ok(true);
            }

            // Genuine non-contradiction witness (`!WHERE 1 = 0`): verify `reads` touches at least
            // one table in `reference_sql` and changes on at least one schema-valid perturbation
            // of `reference_sql`'s touched tables.
            let Some(fallback_worlds) = fallback_worlds else {
                return Ok(false);
            };
            for dmls in &fallback_worlds {
                if let Some(eval) =
                    eval_savepoint_pages(&mut outer_tx, &triggers, dmls, reads, None).await?
                {
                    if eval
                        .read_pages
                        .iter()
                        .zip(&baselines)
                        .any(|(after, base)| !after.wire_eq(base))
                    {
                        return Ok(true);
                    }
                }
            }
            Ok(false)
        }
        .await;
        outer_tx
            .rollback()
            .await
            .map_err(|e| F::Evaluation(e.to_string()))?;
        res
    })
}

fn build_non_contradiction_fallback_worlds(
    world: &ProceduralSqlWorld,
    db: &SqlxMultiDbBackend,
    ref_tables: &BTreeSet<String>,
    cand_tables: &BTreeSet<String>,
    reference_sql: &str,
    reads: &[(&str, &WireVisiblePage)],
) -> Result<Option<Vec<Vec<String>>>, F> {
    let target_tables = if ref_tables.is_empty() {
        if cand_tables.is_empty() {
            return Ok(None);
        }
        cand_tables
    } else {
        if cand_tables.is_disjoint(ref_tables) {
            return Ok(None);
        }
        ref_tables
    };

    let mut worlds = Vec::new();
    for tbl_low in target_tables {
        let schema = db
            .discover_table_schema(tbl_low)
            .map_err(|e| F::Evaluation(e.to_string()))?;
        let tbl_q = qi(&schema.table_name);
        worlds.push(vec![format!("DELETE FROM {tbl_q}")]);
        for variant in [0usize, 1] {
            worlds.push(vec![synthesize_generic_table_insert_sql(
                world, &schema, variant, &[],
            )]);
        }
        for sql in std::iter::once(reference_sql).chain(reads.iter().map(|(s, _)| *s)) {
            let hints = extract_sql_column_value_hints(&schema, sql);
            if !hints.is_empty() {
                let set_list: Vec<String> = hints
                    .iter()
                    .map(|(col, lit)| format!("{} = {lit}", qi(col)))
                    .collect();
                worlds.push(vec![format!("UPDATE {tbl_q} SET {}", set_list.join(", "))]);
                worlds.push(vec![synthesize_generic_table_insert_sql(
                    world, &schema, 0, &hints,
                )]);
            }
        }
    }
    Ok(Some(worlds))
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
        } else if world
            .decoy_columns()
            .iter()
            .any(|d| d.eq_ignore_ascii_case(&col.name))
        {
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

fn extract_sql_column_value_hints<'a>(
    schema: &'a TableSchema,
    sql: &str,
) -> Vec<(&'a str, String)> {
    let mut out = Vec::new();
    let lower_sql = sql.to_ascii_lowercase();
    for col in &schema.columns {
        if col.is_primary_key() {
            continue;
        }
        let col_low = col.name.to_ascii_lowercase();
        for pat in [format!("\"{col_low}\""), col_low.clone()] {
            let mut search_from = 0usize;
            while let Some(rel_pos) = lower_sql[search_from..].find(&pat) {
                let after_idx = search_from + rel_pos + pat.len();
                let before_ok = search_from + rel_pos == 0
                    || !sql.as_bytes()[search_from + rel_pos - 1].is_ascii_alphanumeric();
                let after_ok = after_idx >= sql.len()
                    || !sql.as_bytes()[after_idx].is_ascii_alphanumeric();
                search_from = after_idx;
                if !before_ok || !after_ok {
                    continue;
                }
                let rest = sql[after_idx..].trim_start();
                if let Some(lit) = parse_comparison_rhs_literal(rest, col.col_type) {
                    if !out.iter().any(|(c, _)| *c == col.name.as_str()) {
                        out.push((col.name.as_str(), lit));
                    }
                    break;
                }
            }
        }
    }
    out
}

fn parse_comparison_rhs_literal(rest: &str, col_type: CanonicalSqlType) -> Option<String> {
    let rest_up = rest.to_ascii_uppercase();
    if rest_up.starts_with("IS NULL") {
        return Some("NULL".to_string());
    }
    let (op, rhs) = if let Some(r) = rest.strip_prefix(">=") {
        (">=", r.trim_start())
    } else if let Some(r) = rest.strip_prefix("<=") {
        ("<=", r.trim_start())
    } else if let Some(r) = rest.strip_prefix("=") {
        ("=", r.trim_start())
    } else if let Some(r) = rest.strip_prefix('>') {
        (">", r.trim_start())
    } else if let Some(r) = rest.strip_prefix('<') {
        ("<", r.trim_start())
    } else {
        return None;
    };
    if let Some(after_quote) = rhs.strip_prefix('\'') {
        let mut lit = String::new();
        let mut chars = after_quote.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch == '\'' {
                if chars.peek() == Some(&'\'') {
                    lit.push('\'');
                    chars.next();
                } else {
                    return (op == "=").then(|| sql_str(&lit));
                }
            } else {
                lit.push(ch);
            }
        }
        return None;
    }
    let num_len = rhs
        .chars()
        .enumerate()
        .take_while(|&(i, c)| c.is_ascii_digit() || c == '.' || (i == 0 && c == '-'))
        .map(|(_, c)| c.len_utf8())
        .sum::<usize>();
    if num_len == 0 {
        return None;
    }
    let raw_num = &rhs[..num_len];
    match col_type {
        CanonicalSqlType::Integer | CanonicalSqlType::Boolean => {
            let n = raw_num.parse::<i64>().ok()?;
            let target = match op {
                ">" => n.saturating_add(1),
                "<" => n.saturating_sub(1),
                _ => n,
            };
            Some(target.to_string())
        }
        CanonicalSqlType::Real => {
            let f = raw_num.parse::<f64>().ok()?;
            let target = match op {
                ">" => f + 1.0,
                "<" => f - 1.0,
                _ => f,
            };
            Some(format!("{target:?}"))
        }
        CanonicalSqlType::Text
        | CanonicalSqlType::Blob
        | CanonicalSqlType::Timestamp
        | CanonicalSqlType::Json => None,
    }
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
        } else if world
            .decoy_columns()
            .iter()
            .any(|d| d.eq_ignore_ascii_case(&col.name))
        {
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
        } else if world
            .decoy_columns()
            .iter()
            .any(|d| d.eq_ignore_ascii_case(&col.name))
        {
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
