//! Kripke counterfactual post-write verification witness over `post_commit_reads`
//! (`step_idx > last_commit_idx`), enforced across `INSERT`, `UPDATE`, and `DELETE`
//! (including deleted-row re-insertion + same-cardinality rekeying when `Result.rows` is empty).

use std::collections::BTreeMap;

use portia_sql::schema::{CanonicalSqlType, ColumnGenerationPolicy, TableSchema};

use super::super::super::snapshot::TypedDbDiff;
use super::super::*;
use super::{FiberTransaction, cols_set_eq, cols_where_eq, eval_savepoint_pages, scalar_sql_literal};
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
    dialect: portia_sql::SqlDialectKind,
) -> String {
    let col_q = qi(&col_schema.name);
    use CanonicalSqlType::*;
    let value = match (col_schema.col_type, dialect) {
        (Boolean, portia_sql::SqlDialectKind::Postgres) => format!("NOT COALESCE({col_q}, FALSE)"),
        (Blob, portia_sql::SqlDialectKind::Postgres) => format!("COALESCE({col_q}, ''::bytea) || decode('01', 'hex')"),
        (Timestamp, portia_sql::SqlDialectKind::Postgres) => format!("COALESCE({col_q} + INTERVAL '1 day 1 second', '2001-01-01')"),
        (Json, portia_sql::SqlDialectKind::Postgres) => format!("json_build_array({col_q})"),
        (Integer, _) => format!("COALESCE({col_q}, 0) + 37"),
        (Real, _) => format!("COALESCE({col_q}, 0.0) + 3.25"),
        (Boolean, _) => format!("1 - COALESCE({col_q}, 0)"),
        (Text | Blob | Timestamp | Json, _) => format!("'__kr_' || COALESCE(CAST({col_q} AS TEXT), '')"),
    };
    format!("UPDATE {tbl_q} SET {col_q} = {value} WHERE {where_pk}")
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

    let dialect = candidate.dialect();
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
        let remaining_pks = crate::procedural_sql::query_native_relation(
            candidate,
            &format!("SELECT {pk_proj} FROM {tbl_q} ORDER BY {pk_proj} ASC LIMIT 8"),
        )?
        .rows;

        // 1. Updated rows (`key` in both `removed` and `added`): revert each changed cell and the whole row.
        for (key, old_row) in &removed_by_key {
            if let Some(new_row) = added_by_key.get(key) {
                let where_pk = cols_where_eq(&pk_names, key, dialect)?;
                let mut all_reverts = Vec::new();
                for &col_idx in &non_generated_idxs {
                    let col_name = &col_names[col_idx];
                    if old_row[col_idx] != new_row[col_idx] {
                        let assign = format!(
                            "{} = {}",
                            qi(col_name),
                            scalar_sql_literal(&old_row[col_idx], dialect)?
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
            let where_pk = cols_where_eq(&pk_names, key, dialect)?;
            candidate_worlds.push(vec![format!("DELETE FROM {tbl_q} WHERE {where_pk}")]);
            for col_sc in &schema.columns {
                if !col_sc.is_primary_key() && col_sc.generation.allows_update_assignment() {
                    candidate_worlds.push(vec![perturb_inserted_cell_sql(
                        &tbl_q, col_sc, &where_pk, dialect,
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
                .map(|value| scalar_sql_literal(value, dialect))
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
                let where_other = cols_where_eq(&pk_names, other_pk, dialect)?;
                let set_all = cols_set_eq(&non_gen_col_refs, &non_gen_vals, dialect)?;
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

    candidate.block_on(async {
        let mut outer_tx = FiberTransaction::open(candidate).await?;
        let outcome: Result<bool, F> = async {
            let ref_baseline =
                outer_tx.wire_page(verify_read_sql).await?;
            let mut read_baselines = Vec::with_capacity(post_commit_reads.len());
            for &(sql, observed) in post_commit_reads {
                read_baselines.push(outer_tx.wire_page(sql).await?.within_observation(observed));
            }

            outer_tx.isolate_write_effects().await?;
            let mut relevant_worlds = 0usize;
            for dmls in &candidate_worlds {
                let Some(eval) = eval_savepoint_pages(
                    &mut outer_tx,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn postgres_fibers_preserve_sibling_state_and_require_a_causal_post_write_read() -> anyhow::Result<()> {
        use crate::procedural_sql::{
            CausalWorldState, DbProjectionOp, NurseryDatabaseSweep, NurseryDialect, ProceduralSqlWorld, WorldPartition,
        };
        let sweep = NurseryDatabaseSweep::start(NurseryDialect::Postgres)?;
        let world = ProceduralSqlWorld::try_from_causal(
            WorldPartition::HeldOutEval,
            72,
            CausalWorldState::new(
                DbProjectionOp::Cohort {
                    unfinished_jobs: true,
                },
                160u16.try_into()?,
                Default::default(),
            ),
        )?;
        let db = sweep.world(&world)?.fork()?.open()?;
        db.execute_raw_setup("CREATE TABLE fiber_counter(id INTEGER PRIMARY KEY, n INTEGER);
            INSERT INTO fiber_counter VALUES (1,3),(2,NULL)")?;
        let before = TypedDbSnapshot::capture(&db)?;
        db.execute_raw_setup("UPDATE fiber_counter SET n=7 WHERE id=1")?;
        let after = TypedDbSnapshot::capture(&db)?;
        let delta = before.diff(&after);
        let reference = "SELECT SUM(n) AS total FROM fiber_counter";
        let decoy = "SELECT COUNT(*) AS total FROM fiber_counter";
        let visible = |sql| super::super::super::ledger::visible_page(&db, sql);
        let observed = visible(reference)?;
        assert_eq!(observed.null_elimination, portia_sql::NullElimination::Eliminated);
        assert!(witness_post_write_verification(&db, &before, &delta, reference, &[(reference, &observed)])?);
        assert!(!witness_post_write_verification(&db, &before, &delta, reference, &[(decoy, &visible(decoy)?)])?);

        db.block_on(async {
            let mut root = FiberTransaction::open(&db).await?;
            let mut child = root.begin().await?;
            child.execute("UPDATE fiber_counter SET n=11 WHERE id=2").await?;
            assert!(child.relation("SELECT no_such_column FROM fiber_counter").await.is_err());
            let amounts = child.measure("SELECT 7.00::numeric, '7.00'::text, 7.000000000000000001::numeric").await?;
            assert_eq!(amounts.wire.rows[0][0], SqlScalar::Text("7.00".into()));
            assert_eq!(amounts.into_quantities().rows[0], [
                SqlScalar::Int(7), SqlScalar::Text("7.00".into()), SqlScalar::Text("7.000000000000000001".into()),
            ]);
            let changed = child.wire_page(reference).await?;
            assert_ne!(changed.null_elimination, observed.null_elimination);
            assert!(!changed.wire_eq(&observed));
            child.rollback().await?;
            assert!(root.wire_page(reference).await?.wire_eq(&observed));
            root.rollback().await
        })?;
        assert_eq!(TypedDbSnapshot::capture(&db)?, after);
        Ok(())
    }

    #[test]
    fn post_write_evidence_tracks_both_parts_of_the_key_and_rolls_back_trigger_effects() {
        let reference = "SELECT value FROM item WHERE region='west' AND id=7";
        let peer = "SELECT value FROM item WHERE region='east' AND id=7";
        for (seed, operation, insufficient_read) in [
            ("", "INSERT INTO item VALUES('west',7,36)", "SELECT id FROM item WHERE region='west' AND id=7"),
            ("INSERT INTO item VALUES('west',7,19);", "UPDATE item SET value=36 WHERE region='west' AND id=7", "SELECT id FROM item WHERE region='west' AND id=7"),
            ("INSERT INTO item VALUES('west',7,19);", "DELETE FROM item WHERE region='west' AND id=7", "SELECT COUNT(*) FROM item"),
        ] {
            let db = SqlxMultiDbBackend::open_in_memory().unwrap();
            db.execute_raw_setup(
                "CREATE TABLE item(region TEXT NOT NULL,id INTEGER NOT NULL,value INTEGER NOT NULL, PRIMARY KEY(region,id)) WITHOUT ROWID;
                 CREATE TABLE audit(n INTEGER NOT NULL);
                 INSERT INTO audit VALUES(0);
                 CREATE TRIGGER record_update AFTER UPDATE ON item BEGIN UPDATE audit SET n=n+1; END;
                 INSERT INTO item VALUES('east',7,19),('west',8,19);"
            ).unwrap();
            if !seed.is_empty() { db.execute_raw_setup(seed).unwrap(); }
            let before = TypedDbSnapshot::capture(&db).unwrap();
            db.execute_raw_setup(operation).unwrap();
            let after = TypedDbSnapshot::capture(&db).unwrap();
            let delta = before.diff(&after);
            for (query, expected) in [(reference, true), (peer, false), (insufficient_read, false),
                ("SELECT value FROM item WHERE id=7 AND 1=0", false)] {
                let page = super::super::super::ledger::visible_page(&db, query).unwrap();
                assert_eq!(witness_post_write_verification(&db, &before, &delta, reference, &[(query, &page)]).unwrap(), expected, "{operation}: {query}");
                assert_eq!(TypedDbSnapshot::capture(&db).unwrap(), after);
            }
        }
    }
    #[test]
    fn nullable_primary_key_and_payload_require_an_observation_of_the_changed_cell() {
        // SQLite rowid tables permit a NULL in a primary key other than INTEGER PRIMARY KEY.
        let db = SqlxMultiDbBackend::open_in_memory().unwrap();
        db.execute_raw_setup(
            "CREATE TABLE record(code TEXT PRIMARY KEY, note TEXT);
             CREATE TABLE audit(n INTEGER NOT NULL);
             INSERT INTO audit VALUES(0);
             CREATE TRIGGER count_change AFTER UPDATE ON record BEGIN UPDATE audit SET n=n+1; END;
             INSERT INTO record VALUES(NULL,NULL),('peer',NULL);"
        ).unwrap();
        let before = TypedDbSnapshot::capture(&db).unwrap();
        db.execute_raw_setup("UPDATE record SET note='reviewed' WHERE code IS NULL;").unwrap();
        let after = TypedDbSnapshot::capture(&db).unwrap();
        let delta = before.diff(&after);
        let reference = "SELECT note FROM record WHERE code IS NULL";
        for (query, expected) in [
            (reference, true),
            ("SELECT note FROM record WHERE code='peer'", false),
            ("SELECT code FROM record WHERE code IS NULL", false),
            ("SELECT n FROM audit JOIN record ON record.code IS NULL", false),
        ] {
            let page = super::super::super::ledger::visible_page(&db, query).unwrap();
            assert_eq!(witness_post_write_verification(&db, &before, &delta, reference, &[(query, &page)]).unwrap(), expected, "{query}");
            assert_eq!(TypedDbSnapshot::capture(&db).unwrap(), after);
        }
    }

    #[test]
    fn operational_archive_requires_a_public_read_before_reporting_trigger_generated_rows() {
        use crate::procedural_sql::{
            evaluate_node_submission_with_ancestry, replay_lineage_on_live_driver,
            tree::try_operational_tree, CausalWorldState, DbProjectionOp, InteractionChannel,
            NodeEvalVerdict, NodeSubmission, OracleFailure, ProceduralSqlWorld, TraceSteps,
            WorldPartition,
        };
        let world = ProceduralSqlWorld::from_causal(
            WorldPartition::HeldOutEval,
            77,
            CausalWorldState::new(
                DbProjectionOp::Workspace {
                    open_invoice: false,
                    staging_failure: false,
                },
                std::num::NonZeroU16::new(160).unwrap(),
                Default::default(),
            ),
        );
        let mut tree = try_operational_tree(world, InteractionChannel::HumanColleague, 0).unwrap();
        let names = crate::procedural_sql::schema::causal::domains::workspace::names(tree.world.operational());
        let account = qi(names.account[0]);
        let archived = qi(names.account[5]);
        let room = 2;
        tree.nodes[room].scenario.before_turn_sql.extend([
            "CREATE TABLE archive_receipt(audit_stamp TEXT NOT NULL);".into(),
            format!("CREATE TRIGGER archive_written AFTER UPDATE OF {archived} ON {account} BEGIN INSERT INTO archive_receipt VALUES('archived'); END;"),
        ]);
        // Installing the trigger changes the SQLite schema version. Rediscover the
        // relevant tables before running the original resolution and its audit read.
        let tables = [names.account[0], names.hook[0], names.bill[0], "archive_receipt"].map(str::to_owned);
        let (discovery, _) = crate::procedural_sql::tasks::build_probe_steps(
            &mut crate::procedural_sql::NodeWorldState::default(), &tables, false,
        );
        tree.nodes[room].reference_steps.splice(0..0, discovery);
        // The live driver tracks both sides of the trigger. Count its rows to discharge
        // the audit-table verification without revealing the value of the generated stamp.
        let steps = &mut tree.nodes[room].reference_steps;
        let mut count = steps.iter().rev().find(|s| s.mode == portia_core::Mode::Read).unwrap().clone();
        count.payload = "SELECT COUNT(*) AS receipts FROM archive_receipt;".into();
        let verify_index = steps.iter().rposition(|s| s.mode == portia_core::Mode::Read).unwrap();
        steps.insert(verify_index, count);
        let grade = |attempt: &crate::procedural_sql::ScenarioBranchTree| {
            let replay = replay_lineage_on_live_driver(attempt, room).unwrap();
            evaluate_node_submission_with_ancestry(&tree.world, &tree.nodes[room], NodeSubmission::TurnTrace {
                steps: TraceSteps::Recorded(&replay.observed_steps), inherited_history: &replay.inherited_history,
                pre_state: None, post_state: None,
            }, &tree.ancestors_of(room).unwrap())
        };
        let baseline = grade(&tree);
        assert!(baseline.is_pass(), "{baseline:?}");
        let mut attempted = tree.clone();
        let steps = &mut attempted.nodes[room].reference_steps;
        let final_step = steps.iter().rposition(|s| s.mode == portia_core::Mode::Result).unwrap();
        steps[final_step].payload = r#"{"rows":[{"audit_stamp":"archived"}],"summary":"The account was retired and an archive receipt was written."}"#.into();
        assert_eq!(grade(&attempted), NodeEvalVerdict::Failed { failure: OracleFailure::UngroundedWriteRows });
        let steps = &mut attempted.nodes[room].reference_steps;
        let mut read_receipt = steps.iter().rev().find(|s| s.mode == portia_core::Mode::Read).unwrap().clone();
        read_receipt.payload = "SELECT audit_stamp FROM archive_receipt;".into();
        steps.insert(final_step, read_receipt);
        let witnessed = grade(&attempted);
        assert!(witnessed.is_pass(), "{witnessed:?}");
    }

}
