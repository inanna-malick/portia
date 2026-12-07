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
            let state = CausalWorldState::new(projection, 15.try_into()?, Default::default());
            let base = ProceduralSqlWorld::try_from_causal(partition, 179, state)?;
            let base_rows = base.operational_physical_rows();
            let entity = causal::entity::BusinessEntity::for_world(base.operational()).unwrap();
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
                assert_eq!(world.operational_physical_rows(), base_rows + 2 * usize::from(disturbances.linked_history));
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
        let state = CausalWorldState::new(
            projection,
            160.try_into()?,
            OperationalDisturbances::from_stratum(3),
        );
        let world = ProceduralSqlWorld::try_from_causal(WorldPartition::CalibrationTrain, 179, state)?;
        let tree = crate::procedural_sql::tree::try_operational_tree(world, InteractionChannel::HumanColleague, 1)?;
        for node in &tree.nodes {
            let trace = replay_lineage_on_live_driver(&tree, node.node_id())?;
            let grade = evaluate_node_submission(&tree.world, node, NodeSubmission::TurnTrace {
                inherited_history: &trace.inherited_history, steps: TraceSteps::Recorded(&trace.observed_steps),
                pre_state: None, post_state: None,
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
            let state = CausalWorldState::new(
                DbProjectionOp::Rollup {
                    retry_fanout: true,
                    period_closed: false,
                },
                160.try_into()?,
                disturbances,
            );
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
        let entity = causal::entity::BusinessEntity::for_world(tree.world.operational()).unwrap();
        let history = entity.history_name();
        let db = tree.world.open_in_memory()?;
        let answers = || -> Result<Vec<_>> {
            let rows = query_sqlite_relation(&db, reference_sql)?.rows;
            ensure!(rows.len() == 2);
            Ok(rows.into_iter().map(|r| r.last().unwrap().clone()).collect())
        };
        assert_eq!(answers()?, [SqlScalar::Int(2), SqlScalar::Int(2)]);
        let mut interventions = 0;
        for mutant in &read.scenario.mutants {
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
fn scheduled_audit_read_fits_the_live_grammar() -> Result<()> {
    check_modified_reference_grammar(DbProjectionOp::Rollup { retry_fanout: true, period_closed: false }, &[1])
}

#[test]
fn posted_billing_reads_fit_the_live_grammar() -> Result<()> {
    for retained_history in [true, false] {
        check_modified_reference_grammar(DbProjectionOp::Billing { retained_history }, &[0, 1, 2])?;
    }
    Ok(())
}

fn check_modified_reference_grammar(projection: DbProjectionOp, nodes: &[usize]) -> Result<()> {
    use crate::procedural_sql::{replay_lineage_checking_target_steps, InteractionChannel, OperationalDisturbances};
    use lark_bpe_proptest::{GrammarUnderTest, GrammarVerifier, TokenizerHarness};
    use portia_core::{GrammarCartridgeSpec, Mode};

    let tokenizer = match std::env::var_os("PORTIA_SQL_PLAN_TEST_TOKENIZER") {
        Some(path) => TokenizerHarness::from_hf_tokenizer_json(std::path::Path::new(&path))?,
        None => TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>")?,
    };
    let mut disturbances = OperationalDisturbances::from_stratum(3);
    if matches!(projection, DbProjectionOp::Billing { .. }) {
        disturbances.three_valued_null_exclusion = true;
        disturbances.join_fanout = true;
    }
    let state = CausalWorldState::new(projection, 160.try_into()?, disturbances);
    let world = ProceduralSqlWorld::try_from_causal(WorldPartition::HeldOutEval, 180, state)?;
    let tree = crate::procedural_sql::tree::try_operational_tree(world, InteractionChannel::HumanColleague, 0)?;
    let mut reads = 0;
    for &node in nodes {
        replay_lineage_checking_target_steps(&tree, node, |driver, _, step| {
            if step.mode == Mode::Read {
                let grammar = driver.payload_grammar_spec(step.mode)?;
                let GrammarCartridgeSpec::LarkGrammar(lark) = grammar else {
                    anyhow::bail!("missing read grammar")
                };
                let grammar = GrammarVerifier::with_limits(
                    tokenizer.clone(),
                    GrammarUnderTest::Lark(std::sync::Arc::unwrap_or_clone(lark)),
                    lark_bpe_proptest::worker_parser_limits(),
                )?;
                let verdict = grammar.verify_string_greedy(&format!("{}\n</sql>", step.payload))?;
                ensure!(verdict.is_accepted(), "{verdict:?}: {}", step.payload);
                reads += 1;
            }
            Ok(())
        })?;
    }
    ensure!(reads > 0);
    Ok(())
}

#[test]
fn answer_modifiers_change_live_grades_in_two_families_each() -> Result<()> {
    use crate::procedural_sql::{
        evaluate_node_submission, open_node_pre_state_backend, replay_lineage_on_live_driver,
        tree::try_operational_tree, InteractionChannel, NodeOracleSpec, NodeSubmission,
        OperationalAnswerModifier::*, OperationalDisturbances, ScenarioBranchTree, TraceSteps,
    };
    let billing = DbProjectionOp::Billing { retained_history: true };
    let rollup = DbProjectionOp::Rollup { retry_fanout: false, period_closed: false };
    let dispatch = DbProjectionOp::Dispatch { frontier: DispatchFrontier::IngestLagging, observed_miss: false };
    let jobs = DbProjectionOp::Cohort { unfinished_jobs: true };
    let workspace = DbProjectionOp::Workspace { open_invoice: true, staging_failure: false };
    for (modifier, projection, id) in [
        (ThreeValuedNullExclusion, billing, 0), (ThreeValuedNullExclusion, rollup, 0),
        (JoinFanout, billing, 0), (JoinFanout, rollup, 0),
        (LaggingFrontier, dispatch, 1), (LaggingFrontier, jobs, 1),
        (BetweenTurnDrift, workspace, 2), (BetweenTurnDrift, rollup, 1),
    ] {
        let make = |enabled| -> Result<ScenarioBranchTree> {
            let mut disturbances = OperationalDisturbances::default();
            modifier.set(&mut disturbances, enabled);
            let w = ProceduralSqlWorld::try_from_causal(
                WorldPartition::HeldOutEval,
                180_077,
                CausalWorldState::new(projection, 155.try_into()?, disturbances),
            )?;
            try_operational_tree(w, InteractionChannel::HumanColleague, 0)
        };
        let (old, new) = (make(false)?, make(true)?);
        let room = &new.nodes[id];
        let current = replay_lineage_on_live_driver(&new, id)?;
        let stale = replay_lineage_on_live_driver(&old, id)?;
        let grade = |steps: &[_]| evaluate_node_submission(&new.world, room, NodeSubmission::TurnTrace {
            inherited_history: &current.inherited_history, steps: TraceSteps::Recorded(steps),
            pre_state: None, post_state: None,
        });
        let good = grade(&current.observed_steps);
        let bad = grade(&stale.observed_steps);
        assert!(good.is_perfect(), "{modifier:?}/{projection:?} valid: {good:?}");
        assert!(!bad.is_pass(), "{modifier:?}/{projection:?} stale: {bad:?}");
        if projection == rollup && id == 0 {
            let b = causal::domains::rollup::names(new.world.operational());
            let [item, id_column, _, _, status, ..] = b.item;
            let [attempt, _, outcome] = b.attempt;
            let NodeOracleSpec::ReadQuery {reference_sql, ..} = &room.oracle else {unreachable!()};
            let naive = if modifier == ThreeValuedNullExclusion {
                reference_sql.replace(&format!("COALESCE({item}.{status},'')"), &format!("{item}.{status}"))
            } else {
                let matched = format!("{attempt}.{id_column}={item}.{id_column} AND {attempt}.{outcome}='{}'", b.accepted);
                reference_sql.replace(&format!("FROM {item} JOIN"), &format!("FROM {item} JOIN {attempt} ON {matched} JOIN"))
                    .replace(&format!(" AND EXISTS (SELECT 1 FROM {attempt} WHERE {matched})"), "")
            };
            let db = new.world.open_in_memory()?;
            assert_ne!(query_sqlite_relation(&db,&naive)?.rows, query_sqlite_relation(&db,reference_sql)?.rows);
            assert!(!evaluate_node_submission(&new.world,room,NodeSubmission::SingleSql(&naive)).is_pass());
        }
        let outcome = |tree: &ScenarioBranchTree| -> Result<_> {
            let room = &tree.nodes[id];
            let sql = match &room.oracle {
                NodeOracleSpec::ReadQuery {reference_sql, ..} if projection != dispatch => reference_sql,
                NodeOracleSpec::PolicyHold {evidence_sql, ..} => evidence_sql,
                _ => &room.scenario.evidence_sql[0],
            };
            Ok(query_sqlite_relation(&open_node_pre_state_backend(&tree.world, room)?, sql)?.rows)
        };
        assert_ne!(outcome(&new)?, outcome(&old)?, "{modifier:?}/{projection:?}");
        eprintln!("{modifier:?}/{projection:?}: valid={good:?}; stale={bad:?}");
    }
    Ok(())
}

#[test]
fn two_posting_modifiers_compose_and_reject_naive_sums_on_sqlite() -> Result<()> {
    use crate::procedural_sql::{evaluate_node_submission, tree::try_operational_tree, InteractionChannel, NodeOracleSpec, NodeSubmission};
    use crate::procedural_sql::schema::causal::domains::billing;
    for (nullable,fanout,expected) in [(false,false,5),(true,false,12),(false,true,9),(true,true,16)] {
        let mut state = state(DbProjectionOp::Billing {retained_history:true});
        state.disturbances.three_valued_null_exclusion = nullable;
        state.disturbances.join_fanout = fanout;
        let world = ProceduralSqlWorld::try_from_causal(WorldPartition::HeldOutEval, 77, state)?;
        let tree = try_operational_tree(world, InteractionChannel::HumanColleague, 0)?;
        let room = &tree.nodes[0];
        let NodeOracleSpec::ReadQuery {reference_sql, ..} = &room.oracle else { unreachable!() };
        let db = tree.world.open_in_memory()?;
        let rows = query_sqlite_relation(&db, reference_sql)?.rows;
        assert_eq!(rows[0][0], portia_sql::SqlScalar::Int(expected));
        if nullable && fanout {
            let world = tree.world.operational();
            let b = billing::names(world);
            let [bill,id,day,_,qty,cents] = b.bill;
            let [_,account,..] = b.account;
            let [journal,_,exception] = billing::posting_columns(world).unwrap();
            let naive = format!("SELECT SUM({bill}.{qty}),SUM({bill}.{cents}) FROM {bill} JOIN {journal} ON {journal}.{id}={bill}.{id} WHERE {bill}.{account}={} AND {bill}.{day}='2026-10-31' AND COALESCE({journal}.{exception},'')<>'void';", b.key);
            let null_wrong = reference_sql.replace(&format!("({journal}.{exception} IS NULL OR {journal}.{exception}<>'void')"), &format!("{journal}.{exception}<>'void'"));
            for wrong in [naive, null_wrong] {
                assert_ne!(query_sqlite_relation(&db,&wrong)?.rows, rows);
                assert!(!evaluate_node_submission(&tree.world,room,NodeSubmission::SingleSql(&wrong)).is_pass());
            }
        }
    }
    Ok(())
}

#[test]
fn archived_v4_modifier_omission_preserves_signed_materialization() -> Result<()> {
    use sha2::{Digest, Sha256};
    let bank: serde_json::Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"), "/../../../artifacts/nursery_bank/eval_standard_216n.json"
    )))?;
    let mut seen = std::collections::BTreeSet::new();
    for tree in bank["trees"].as_array().unwrap() {
        let recipe = &tree["world"];
        let op = &recipe["operational"]["state"]["projection"];
        let family = op.as_object().unwrap().keys().next().unwrap();
        if !seen.insert(family) { continue; }
        let world: ProceduralSqlWorld = serde_json::from_value(recipe.clone())?;
        assert_eq!(&serde_json::to_value(&world)?, recipe);
        let mut hash = Sha256::new();
        serde_json::to_writer(&mut hash, &(world.ddl_sql(), world.seed_sql()))?;
        let id = tree["tree_id"].as_str().unwrap();
        assert_eq!(format!("{:x}", hash.finalize()), bank["materialized_sql_sha256_by_tree"][id].as_str().unwrap(), "{id}");
    }
    assert_eq!(seen.len(), 7);
    Ok(())
}


#[test]
fn freight_posting_statuses_are_partition_disjoint_and_replay_v1_records() -> Result<()> {
    let mut state = state(DbProjectionOp::Billing { retained_history: false });
    state.disturbances.three_valued_null_exclusion = true;
    state.disturbances.join_fanout = true;
    let train = ProceduralSqlWorld::try_from_causal(WorldPartition::CalibrationTrain, 77, state)?;
    let eval = ProceduralSqlWorld::try_from_causal(WorldPartition::HeldOutEval, 77, state)?;
    let train_slugs = train.identifier_inventory().slugs_lower;
    let eval_slugs = eval.identifier_inventory().slugs_lower;
    assert!(train_slugs.contains("freight posted") && train_slugs.contains("freight voided"));
    assert!(eval_slugs.contains("posted") && eval_slugs.contains("void"));
    assert!(train_slugs.is_disjoint(&eval_slugs));
    let mut legacy = serde_json::to_value(&train)?;
    legacy["operational"]["public_labels"] = serde_json::json!("business_names_v1");
    let restored: ProceduralSqlWorld = serde_json::from_value(legacy)?;
    let restored_slugs = restored.identifier_inventory().slugs_lower;
    assert!(restored_slugs.contains("posted") && restored_slugs.contains("void"));
    assert!(!restored_slugs.contains("freight posted"));
    Ok(())
}

#[test]
fn anodyne_fixture_names_are_alpha_only_partition_disjoint_and_serde_clean() -> Result<()> {
    use crate::procedural_sql::{
        EntityNameStyle, ExternalTransferCase, ExternalTransferFixture, OperationalWorldPurpose,
        RemittanceAllocation, StatementRecipientStorage,
    };

    assert!(EntityNameStyle::AnodyneFixture < EntityNameStyle::RealisticCorporate);
    assert_eq!(EntityNameStyle::default(), EntityNameStyle::RealisticCorporate);
    assert_eq!("anodyne-fixture".parse::<EntityNameStyle>().unwrap(), EntityNameStyle::AnodyneFixture);
    assert_eq!("anodyne".parse::<EntityNameStyle>().unwrap(), EntityNameStyle::AnodyneFixture);
    assert_eq!("realistic-corporate".parse::<EntityNameStyle>().unwrap(), EntityNameStyle::RealisticCorporate);
    assert_eq!(EntityNameStyle::AnodyneFixture.to_string(), "anodyne-fixture");

    let domain_projections = [
        DbProjectionOp::Billing { retained_history: true },
        DbProjectionOp::BillingRemittance { allocation: RemittanceAllocation::OneCustomerStatement },
        DbProjectionOp::Cohort { unfinished_jobs: true },
        DbProjectionOp::CohortRollup { window_scoped_cap: false },
        DbProjectionOp::Rollup { retry_fanout: true, period_closed: false },
        DbProjectionOp::Workspace { open_invoice: true, staging_failure: false },
        DbProjectionOp::WorkspaceDirectory {
            statement_recipient: StatementRecipientStorage::InAccountDirectory,
        },
    ];

    for projection in domain_projections {
        assert!(projection.uses_entity_names());
        let realistic_state = CausalWorldState::new(projection, 24.try_into()?, Default::default());
        let anodyne_state = realistic_state.with_entity_names(EntityNameStyle::AnodyneFixture);
        assert!(serde_json::to_value(realistic_state)?.get("entity_names").is_none());
        assert_eq!(serde_json::to_value(anodyne_state)?["entity_names"], "anodyne_fixture");

        let train = ProceduralSqlWorld::try_from_causal(WorldPartition::CalibrationTrain, 841, anodyne_state)?;
        let eval = ProceduralSqlWorld::try_from_causal(WorldPartition::HeldOutEval, 841, anodyne_state)?;
        let corp = ProceduralSqlWorld::try_from_causal(WorldPartition::HeldOutEval, 841, realistic_state)?;
        assert!(train.seed_sql().contains("fixture_") && eval.seed_sql().contains("fixture_"));
        assert!(!eval.seed_sql().contains("Limebank"));

        let train_slugs = train.identifier_inventory().slugs_lower;
        let eval_slugs = eval.identifier_inventory().slugs_lower;
        let corp_slugs = corp.identifier_inventory().slugs_lower;
        assert!(train_slugs.is_disjoint(&eval_slugs), "{projection:?} train/eval overlap");
        for slug in train_slugs.iter().chain(&eval_slugs).filter(|s| s.starts_with("fixture_")) {
            assert!(!slug.bytes().any(|b| b.is_ascii_digit()), "digit in anodyne slug {slug}");
            assert!(!corp_slugs.contains(slug), "corporate slug collision on {slug}");
        }
    }

    assert!(!DbProjectionOp::Dispatch {
        frontier: DispatchFrontier::ShiftComplete,
        observed_miss: false,
    }
    .uses_entity_names());
    assert!(!DbProjectionOp::Receiving {
        evidence: ReceiptEvidence::LinkedPosted,
    }
    .uses_entity_names());

    let bad_transfer = CausalWorldState::new(
        DbProjectionOp::Transfer {
            fixture: ExternalTransferFixture::Chinook,
            case: ExternalTransferCase::TimingA,
        },
        ExternalTransferFixture::Chinook.rows().try_into()?,
        Default::default(),
    )
    .with_entity_names(EntityNameStyle::AnodyneFixture);
    assert!(ProceduralSqlWorld::for_purpose(
        OperationalWorldPurpose::Transfer,
        ExternalTransferFixture::Chinook.seed(),
        bad_transfer,
    )
    .is_err());
    Ok(())
}
