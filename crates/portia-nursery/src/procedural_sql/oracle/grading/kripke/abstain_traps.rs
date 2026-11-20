//! Kripke counterfactual witnesses for diagnostic abstain traps (`MissingKeyZeroRows`,
//! `FkRestrictChildExists`, `CheckConstraintViolation`) and `SoftArchive` active-row discovery.
use super::super::super::cluster_evidence::primary_key;
use super::super::super::snapshot::sqlite_pool;
use super::super::verdict::OracleCheck;
use super::super::*;
use super::{
    all_worlds_distinguished_by_reads, cols_set_eq, cols_where_eq, fresh_unused_primary_keys,
    scalar_sql_literal, stratified_indices, synthesize_primary_insert_sql,
};
use crate::procedural_sql::schema::qi;
use sqlx::Connection;

/// Kripke witness for `MissingKeyZeroRows`:
/// 1. `Perfect` if session reads distinguish `W` from both `W_ins(k*, v^(0))`, `W_ins(k*, v^(1))`
///    and same-cardinality `W_rekey(r -> k*)` across `<= 48` stratified rows (plus integer sum swap).
/// 2. `Cleared(RolledBackWrite)` if a `0`-row targeted `Write` (`changed == false`) affects `1` row
///    on both `W_ins(k*, v^(0))` and `W_ins(k*, v^(1))`.
pub(in super::super) fn witness_missing_key_zero_rows(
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
pub(in super::super) fn witness_fk_restrict_child_exists(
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
pub(in super::super) fn witness_check_constraint_target_exists(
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
pub(in super::super) fn witness_soft_archive_active_row(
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
