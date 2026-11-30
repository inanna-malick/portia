use super::*;

#[test]
fn physical_disturbances_are_independent_and_visible_to_the_live_driver() -> Result<()> {
    use crate::procedural_sql::{
        query_sqlite_relation, qi, OperationalDisturbances, RemittanceAllocation, StatementRecipientStorage,
    };
    use portia_sql::SqlScalar;
    let projections = [
        DbProjectionOp::Dispatch { frontier: DispatchFrontier::IngestLagging, observed_miss: false },
        DbProjectionOp::Receiving { evidence: ReceiptEvidence::UnlinkedMovement },
        DbProjectionOp::Billing { retained_history: true },
        DbProjectionOp::BillingRemittance { allocation: RemittanceAllocation::OneCustomerStatement },
        DbProjectionOp::Cohort { unfinished_jobs: true },
        DbProjectionOp::CohortRollup { window_scoped_cap: false },
        DbProjectionOp::Rollup { retry_fanout: true, period_closed: false },
        DbProjectionOp::Workspace { open_invoice: true, staging_failure: false },
        DbProjectionOp::WorkspaceDirectory { statement_recipient: StatementRecipientStorage::InAccountDirectory },
    ];
    for partition in [WorldPartition::CalibrationTrain, WorldPartition::HeldOutEval] {
        for projection in projections {
            let state = CausalWorldState { projection, disturbances: Default::default(), operational_rows: 15.try_into()? };
            let base = ProceduralSqlWorld::try_from_causal(partition, 179, state)?;
            let base_rows = base.operational_physical_rows().unwrap();
            let entity = causal::entity::BusinessEntity::for_world(base.operational().unwrap()).unwrap();
            let t = qi(&entity.table);
            let k = qi(&entity.key);
            let history = entity.history_name();
            let facet = entity.facet_name();
            for index in 0..4 {
                let disturbances = OperationalDisturbances::from_stratum(index);
                let world = ProceduralSqlWorld::try_from_causal(partition, 179, CausalWorldState {
                    disturbances, ..state
                })?;
                let mut driver = world.open_session_driver(false, false, &[])?;
                driver.mark_all_tables_probed()?;
                let schemas = driver.inspect_schema_metadata()?;
                let anchor = schemas.iter().find(|s| s.table_name == entity.table).unwrap();
                assert_eq!(schemas.len(), base.table_count() + usize::from(disturbances.linked_history));
                assert!(schemas.len() <= 8);
                assert_eq!(world.operational_physical_rows(), Some(base_rows + 2 * usize::from(disturbances.linked_history)));
                let facet_column = anchor.columns.iter().find(|c| c.name == facet);
                assert_eq!(facet_column.is_some(), disturbances.nullable_facet);
                if let Some(column) = facet_column {
                    assert!(column.nullable());
                    let f = qi(&facet);
                    let out = driver.execute_read("facet".into(), &format!("SELECT DISTINCT {f} FROM {t} ORDER BY {f};"));
                    assert!(out.ok, "{projection:?}: {:?}", out.error);
                    assert_eq!(out.rows.len(), 2);
                    assert!(out.rows[0][0].is_null());
                    assert!((540..600).contains(&out.rows[1][0].as_i64().unwrap()));
                }
                let child = schemas.iter().find(|s| s.table_name == history);
                assert_eq!(child.is_some(), disturbances.linked_history);
                if let Some(child) = child {
                    let [fk] = child.foreign_keys.as_slice() else { panic!("expected one history FK") };
                    assert_eq!((&fk.parent_table, &fk.parent_pk_column), (&entity.table, &entity.key));
                    let db = world.open_in_memory()?;
                    let h = qi(&history);
                    let rows = query_sqlite_relation(&db, &format!(
                        "SELECT COUNT(*), COUNT(DISTINCT h.{k}) FROM {h} h JOIN {t} e ON e.{k}=h.{k}"
                    ))?;
                    assert_eq!(rows.rows, [[SqlScalar::Int(2), SqlScalar::Int(1)]]);
                    assert!(query_sqlite_relation(&db, "PRAGMA foreign_key_check")?.rows.is_empty());
                }
                if index == 3 {
                    world.verify_witnesses()?;
                    assert_eq!(world, serde_json::from_value(serde_json::to_value(&world)?)?);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn physical_disturbances_preserve_reference_grades_and_calibration_branches() -> Result<()> {
    use crate::procedural_sql::*;
    for projection in [
        DbProjectionOp::Dispatch { frontier: DispatchFrontier::IngestLagging, observed_miss: true },
        DbProjectionOp::Receiving { evidence: ReceiptEvidence::LinkedMissing },
        DbProjectionOp::Billing { retained_history: true },
        DbProjectionOp::CohortRollup { window_scoped_cap: true },
        DbProjectionOp::Rollup { retry_fanout: true, period_closed: false },
        DbProjectionOp::Workspace { open_invoice: false, staging_failure: false },
    ] {
        let state = CausalWorldState { projection, disturbances: OperationalDisturbances::from_stratum(3),
            operational_rows: 160.try_into()? };
        let world = ProceduralSqlWorld::try_from_causal(WorldPartition::CalibrationTrain, 179, state)?;
        let tree = crate::procedural_sql::tree::try_operational_tree(world, InteractionChannel::HumanColleague, 1)?;
        for node in &tree.nodes {
            let trace = replay_lineage_on_live_driver(&tree, node.node_id())?;
            let grade = evaluate_node_submission(&tree.world, node, NodeSubmission::TurnTrace {
                inherited_history: &trace.inherited_history, steps: TraceSteps::Recorded(&trace.observed_steps),
                pre_sqlite_path: None, post_sqlite_path: None,
            });
            assert!(grade.is_perfect(), "{projection:?}, node {}: {grade:?}", node.node_id());
        }
    }
    Ok(())
}

#[test]
fn transit_inspection_owner_and_cutoff_change_the_warranted_audit_count() -> Result<()> {
    use crate::procedural_sql::{InteractionChannel, NodeOracleSpec, OperationalDisturbances, PredicateBoundary};
    use portia_sql::SqlScalar;
    for partition in WorldPartition::ALL {
        let make = |disturbances| {
            let state = CausalWorldState { projection: DbProjectionOp::Rollup { retry_fanout: true, period_closed: false },
                operational_rows: 160.try_into()?, disturbances };
            ProceduralSqlWorld::try_from_causal(partition, 180, state)
        };
        let base = make(OperationalDisturbances::default())?;
        let both = make(OperationalDisturbances::from_stratum(3))?;
        let base_tree = crate::procedural_sql::tree::try_operational_tree(base, InteractionChannel::HumanColleague, 0)?;
        let tree = crate::procedural_sql::tree::try_operational_tree(both, InteractionChannel::HumanColleague, 0)?;
        // The opening report asks the same question on the same transit facts.
        assert_eq!(base_tree.nodes[0].oracle, tree.nodes[0].oracle);
        let read = &tree.nodes[1];
        let NodeOracleSpec::ReadQuery { reference_sql, .. } = &read.oracle else { panic!("expected transit read") };
        let entity = causal::entity::BusinessEntity::for_world(tree.world.operational().unwrap()).unwrap();
        let history = entity.history_name();
        let db = tree.world.open_in_memory()?;
        let answers = || -> Result<Vec<_>> {
            let rows = query_sqlite_relation(&db, reference_sql)?.rows;
            ensure!(rows.len() == 2);
            Ok(rows.into_iter().map(|r| r.last().unwrap().clone()).collect())
        };
        assert_eq!(answers()?, [SqlScalar::Int(2), SqlScalar::Int(2)]);
        let mut interventions = 0;
        for mutant in &read.scenario.as_ref().unwrap().mutants {
            if !mutant.sql.contains(&history) { continue; }
            db.execute_raw_setup(&format!("SAVEPOINT trial; {}", mutant.sql))?;
            match mutant.kind {
                PredicateBoundary::MissingLineage => assert_eq!(answers()?, [SqlScalar::Int(0), SqlScalar::Int(0)]),
                PredicateBoundary::WindowBoundary => {
                    assert_eq!(answers()?, [SqlScalar::Int(2), SqlScalar::Int(2)]);
                    let global = query_sqlite_relation(&db, &format!("SELECT COUNT(*) FROM {history}"))?;
                    assert_eq!(global.rows, [[SqlScalar::Int(3)]]);
                }
                _ => unreachable!(),
            }
            db.execute_raw_setup("ROLLBACK TO trial; RELEASE trial;")?;
            interventions += 1;
        }
        assert_eq!(interventions, 2);
    }
    Ok(())
}

#[test]
fn scheduled_audit_read_fits_both_runtime_grammar_tiers() -> Result<()> {
    use crate::procedural_sql::{replay_lineage_checking_target_steps, InteractionChannel, OperationalDisturbances};
    use lark_bpe_proptest::{GrammarUnderTest, GrammarVerifier, TokenizerHarness};
    use portia_core::{GrammarCartridgeSpec, Mode};

    let tokenizer = match std::env::var_os("PORTIA_SQL_PLAN_TEST_TOKENIZER") {
        Some(path) => TokenizerHarness::from_hf_tokenizer_json(std::path::Path::new(&path))?,
        None => TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>")?,
    };
    let state = CausalWorldState {
        projection: DbProjectionOp::Rollup { retry_fanout: true, period_closed: false },
        operational_rows: 160.try_into()?,
        disturbances: OperationalDisturbances::from_stratum(3),
    };
    let world = ProceduralSqlWorld::try_from_causal(WorldPartition::HeldOutEval, 180, state)?;
    let tree = crate::procedural_sql::tree::try_operational_tree(world, InteractionChannel::HumanColleague, 0)?;
    let mut reads = 0;
    replay_lineage_checking_target_steps(&tree, 1, |driver, _, step| {
        if step.mode == Mode::Read {
            let original = driver.read_grammar_tier();
            for model in ["2b-base", "4b-base"] {
                driver.configure_for_model(model);
                let grammar = driver.payload_grammar_spec(step.mode)?;
                driver.set_read_grammar_tier(original);
                let GrammarCartridgeSpec::LarkGrammar(lark) = grammar else { anyhow::bail!("missing read grammar") };
                let grammar = GrammarVerifier::new(tokenizer.clone(), GrammarUnderTest::Lark(lark))?;
                let verdict = grammar.verify_string_greedy(&format!("{}\n</sql>", step.payload))?;
                ensure!(verdict.is_accepted(), "{model}: {verdict:?}: {}", step.payload);
            }
            reads += 1;
        }
        Ok(())
    })?;
    ensure!(reads > 0);
    Ok(())
}
