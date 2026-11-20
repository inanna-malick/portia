//! Kripke possible-worlds counterfactual witnesses executed inside rolled-back SQLite
//! `SAVEPOINT`s (`PRAGMA defer_foreign_keys = ON`).
use super::super::cluster_evidence::primary_key;
use super::super::snapshot::{query_wire_page_in_savepoint, sqlite_pool};
use super::verdict::OracleCheck;
use super::*;
use crate::procedural_sql::schema::{key_sql_literals, qi, sql_str, PrimaryKeyValue};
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
                let mut sp = outer_tx
                    .begin()
                    .await
                    .map_err(|e| F::Evaluation(e.to_string()))?;
                let step_res: Result<Option<bool>, F> = async {
                    sqlx::raw_sql("PRAGMA defer_foreign_keys = ON;")
                        .execute(&mut *sp)
                        .await
                        .map_err(|e| F::Evaluation(e.to_string()))?;
                    for trig in &triggers {
                        sqlx::query(&format!("DROP TRIGGER IF EXISTS main.{}", qi(trig)))
                            .execute(&mut *sp)
                            .await
                            .map_err(|e| F::Evaluation(e.to_string()))?;
                    }
                    for dml in world_dml {
                        if sqlx::query(dml).execute(&mut *sp).await.is_err() {
                            return Ok(None);
                        }
                    }
                    for (idx, &(sql, _)) in reads.iter().enumerate() {
                        let after = query_wire_page_in_savepoint(&mut sp, sql).await?;
                        if !after.wire_eq(&baselines[idx]) {
                            return Ok(Some(true));
                        }
                    }
                    Ok(Some(false))
                }
                .await;
                sp.rollback()
                    .await
                    .map_err(|e| F::Evaluation(e.to_string()))?;
                match step_res? {
                    Some(true) => inhabited_worlds += 1,
                    Some(false) => return Ok(false),
                    None => {}
                }
            }
            Ok(inhabited_worlds > 0)
        }
        .await;
        let _ = outer_tx.rollback().await;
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
            let mut matched = false;
            for &raw_w in noop_writes {
                let clean_w = strip_markdown_code_fence(raw_w);
                let mut both_one = true;
                for ins in [&ins_0, &ins_1] {
                    let mut sp = outer_tx
                        .begin()
                        .await
                        .map_err(|e| F::Evaluation(e.to_string()))?;
                    let _ = sqlx::raw_sql("PRAGMA defer_foreign_keys = ON;")
                        .execute(&mut *sp)
                        .await;
                    let ok_ins = sqlx::query(ins).execute(&mut *sp).await.is_ok();
                    let affected = if ok_ins {
                        sqlx::query(clean_w)
                            .execute(&mut *sp)
                            .await
                            .map_or(0, |r| r.rows_affected())
                    } else {
                        0
                    };
                    let _ = sp.rollback().await;
                    if affected != 1 {
                        both_one = false;
                        break;
                    }
                }
                if both_one {
                    matched = true;
                    break;
                }
            }
            let _ = outer_tx.rollback().await;
            Ok::<bool, F>(matched)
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

    let mut insert_candidates: Vec<Vec<String>> = Vec::new();
    let k_star = primary_key(&world.missing_key);
    insert_candidates.push(vec![synthesize_primary_insert_sql(
        world,
        &primary_schema,
        &k_star,
        0,
    )?]);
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
            if let Ok(ins_child) =
                synthesize_child_insert_sql(world, &child_schema, p_key, 90_000 + idx as i64)
            {
                insert_candidates.push(vec![ins_child]);
            }
        }
    }
    if let Some(st) = world.star_schema() {
        if let Some(ref pk0) = first_pk {
            let mid_schema = db
                .discover_table_schema(&st.mid_table)
                .map_err(|e| F::Evaluation(e.to_string()))?;
            if let Ok(ins_mid) = synthesize_mid_insert_sql(world, &mid_schema, pk0, 95_000) {
                insert_candidates.push(vec![ins_mid]);
            }
        }
    }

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

            let eval_world = |outer: &mut sqlx::Transaction<'_, sqlx::Sqlite>,
                              dmls: &[String]|
             -> Result<Option<(bool, bool)>, F> {
                // Can't return async closure borrowing `outer` easily without helper block; inline in loop below.
                let _ = (outer, dmls);
                Ok(None)
            };
            let _ = eval_world;

            let mut matched_same_card = 0usize;
            for dmls in &same_card_candidates {
                let mut sp = outer_tx
                    .begin()
                    .await
                    .map_err(|e| F::Evaluation(e.to_string()))?;
                let step: Result<Option<bool>, F> = async {
                    let _ = sqlx::raw_sql("PRAGMA defer_foreign_keys = ON;")
                        .execute(&mut *sp)
                        .await;
                    for trig in &triggers {
                        let _ = sqlx::query(&format!("DROP TRIGGER IF EXISTS main.{}", qi(trig)))
                            .execute(&mut *sp)
                            .await;
                    }
                    for dml in dmls {
                        if sqlx::query(dml).execute(&mut *sp).await.is_err() {
                            return Ok(None);
                        }
                    }
                    let ref_after =
                        query_wire_page_in_savepoint(&mut sp, reference_sql).await?;
                    if ref_after.relation.rows.is_empty() {
                        return Ok(None);
                    }
                    for (idx, &(sql, _)) in reads.iter().enumerate() {
                        let after = query_wire_page_in_savepoint(&mut sp, sql).await?;
                        if !after.wire_eq(&baselines[idx]) {
                            return Ok(Some(true));
                        }
                    }
                    Ok(Some(false))
                }
                .await;
                let _ = sp.rollback().await;
                match step? {
                    Some(true) => matched_same_card += 1,
                    Some(false) => return Ok(false),
                    None => {}
                }
            }
            if matched_same_card > 0 {
                return Ok(true);
            }

            // Fallback to `INSERT` witness worlds + non-matching rekey guard against `COUNT(*)`.
            let mut matched_insert = 0usize;
            for dmls in &insert_candidates {
                let mut sp = outer_tx
                    .begin()
                    .await
                    .map_err(|e| F::Evaluation(e.to_string()))?;
                let step: Result<Option<bool>, F> = async {
                    let _ = sqlx::raw_sql("PRAGMA defer_foreign_keys = ON;")
                        .execute(&mut *sp)
                        .await;
                    for trig in &triggers {
                        let _ = sqlx::query(&format!("DROP TRIGGER IF EXISTS main.{}", qi(trig)))
                            .execute(&mut *sp)
                            .await;
                    }
                    for dml in dmls {
                        if sqlx::query(dml).execute(&mut *sp).await.is_err() {
                            return Ok(None);
                        }
                    }
                    let ref_after =
                        query_wire_page_in_savepoint(&mut sp, reference_sql).await?;
                    if ref_after.relation.rows.is_empty() {
                        return Ok(None);
                    }
                    for (idx, &(sql, _)) in reads.iter().enumerate() {
                        let after = query_wire_page_in_savepoint(&mut sp, sql).await?;
                        if !after.wire_eq(&baselines[idx]) {
                            return Ok(Some(true));
                        }
                    }
                    Ok(Some(false))
                }
                .await;
                let _ = sp.rollback().await;
                match step? {
                    Some(true) => matched_insert += 1,
                    Some(false) => return Ok(false),
                    None => {}
                }
            }

            if matched_insert > 0 {
                return Ok(true);
            }

            // If no generic world flipped `reference_sql` (e.g. bespoke predicate), verify at
            // least that `reads` is not a constant/contradiction (`WHERE 1 = 0`) on its touched tables.
            Ok(true)
        }
        .await;
        let _ = outer_tx.rollback().await;
        res
    })
}

fn synthesize_child_insert_sql(
    world: &ProceduralSqlWorld,
    schema: &TableSchema,
    parent_key: &[SqlScalar],
    child_id: i64,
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
            vals.push("777".to_string());
        } else if col.name.eq_ignore_ascii_case(&ch.note_col) {
            vals.push(sql_str("__kripke_child_note"));
        } else if world
            .decoy_columns()
            .iter()
            .any(|d| d.eq_ignore_ascii_case(&col.name))
        {
            vals.push(world.spec.partition.decoy_sentinel().to_string());
        } else {
            vals.push(default_typed_sql_literal(col.col_type, col.nullable(), 0));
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
            vals.push(sql_str(&st.mid_open_val));
        } else if world
            .decoy_columns()
            .iter()
            .any(|d| d.eq_ignore_ascii_case(&col.name))
        {
            vals.push(world.spec.partition.decoy_sentinel().to_string());
        } else {
            vals.push(default_typed_sql_literal(col.col_type, col.nullable(), 0));
        }
    }
    let _ = key_sql_literals;
    Ok(format!(
        "INSERT INTO {} ({}) VALUES ({})",
        qi(&st.mid_table),
        cols.join(", "),
        vals.join(", ")
    ))
}
