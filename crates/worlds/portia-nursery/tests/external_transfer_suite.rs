use anyhow::{ensure, Context, Result};
use lark_bpe_proptest::{GrammarUnderTest, GrammarVerifier, TokenizerHarness};
use portia_core::{GrammarCartridgeSpec, Mode};
use portia_nursery::procedural_sql::*;
use std::collections::{BTreeMap, BTreeSet};

#[test]
fn external_source_versions_and_partition_are_enforced() {
    let fixture = ExternalTransferFixture::Chinook;
    let state = CausalWorldState {
        projection: DbProjectionOp::Transfer {
            fixture,
            case: ExternalTransferCase::CatalogA,
        },
        operational_rows: 196.try_into().unwrap(),
    };
    for purpose in [
        OperationalWorldPurpose::Calibration,
        OperationalWorldPurpose::Development,
        OperationalWorldPurpose::Standard,
    ] {
        assert!(ProceduralSqlWorld::for_purpose(purpose, fixture.seed(), state).is_err());
    }
    let w =
        ProceduralSqlWorld::for_purpose(OperationalWorldPurpose::Transfer, fixture.seed(), state)
            .unwrap();
    let restored: ProceduralSqlWorld =
        serde_json::from_value(serde_json::to_value(&w).unwrap()).unwrap();
    assert_eq!(w, restored);
    let mut json = serde_json::to_value(&w).unwrap();
    json["operational"]["state"]["projection"]["transfer"]["fixture"]["files"]["rows.sql"] =
        "forged".into();
    assert!(serde_json::from_value::<ProceduralSqlWorld>(json).is_err());
}

#[test]
fn all_external_commissions_replay_grade_and_fit_both_deployed_grammars() -> Result<()> {
    let trees = build_transfer_eval_portfolio_for_channel(InteractionChannel::HumanColleague, 99);
    let tokenize = TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>")?;
    let mut grammars = BTreeMap::new();
    let mut datasets = BTreeSet::new();
    let mut coverage = BTreeSet::new();
    let mut failures = Vec::new();
    ensure!(trees.len() == 12);
    for tree in &trees {
        let db = tree
            .world
            .operational()
            .context("external source missing")?;
        let DbProjectionOp::Transfer { fixture, case } = db.state.projection else {
            anyhow::bail!("non-transfer scenario")
        };
        ensure!(
            db.purpose == OperationalWorldPurpose::Transfer
                && db.partition == WorldPartition::HeldOutEval
        );
        datasets.insert(fixture.slug());
        ensure!(tree.nodes.len() == 3);
        for node in &tree.nodes {
            let context = format!("{} {case:?} beat {}", fixture.slug(), node.node_id());
            if let NodeOracleSpec::ReadQuery { reference_sql, .. } = &node.oracle {
                let original = open_node_pre_state_backend(&tree.world, node)?;
                let answer = query_sqlite_relation(&original, reference_sql)?;
                let mut distinguishes_constant = false;
                for mutant in &node.scenario.as_ref().unwrap().mutants {
                    let changed = open_node_pre_state_backend(&tree.world, node)?;
                    changed.execute_raw_setup(&mutant.sql)?;
                    if query_sqlite_relation(&changed, reference_sql)? != answer {
                        distinguishes_constant = true;
                        break;
                    }
                }
                if !distinguishes_constant {
                    failures.push(format!(
                        "{context}: a constant relation survives every physical variation"
                    ));
                }
            }
            let replay =
                replay_lineage_checking_target_steps(tree, node.node_id(), |driver, _, step| {
                    if !matches!(step.mode, Mode::Read | Mode::Write) {
                        return Ok(());
                    }
                    let original = driver.read_grammar_tier();
                    for model in ["2b-base", "4b-base"] {
                        driver.configure_for_model(model);
                        let selected = driver.payload_grammar_spec(step.mode);
                        driver.set_read_grammar_tier(original);
                        let GrammarCartridgeSpec::LarkGrammar(lark) = selected? else {
                            anyhow::bail!("missing grammar")
                        };
                        let (verifier, accepted) = match grammars.entry(lark) {
                            std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                            std::collections::btree_map::Entry::Vacant(entry) => {
                                let verifier = GrammarVerifier::new(
                                    tokenize.clone(),
                                    GrammarUnderTest::Lark(entry.key().clone()),
                                )?;
                                entry.insert((verifier, BTreeSet::new()))
                            }
                        };
                        if accepted.insert(step.payload.clone()) {
                            let v = verifier
                                .verify_string_greedy(&format!("{}\n</sql>", step.payload))?;
                            if !v.is_accepted() {
                                failures
                                    .push(format!("{context} {model}: {v:?}: {}", step.payload));
                            }
                        }
                    }
                    Ok(())
                })
                .with_context(|| context.clone())?;
            let grade = evaluate_node_submission(
                &tree.world,
                node,
                NodeSubmission::TurnTrace {
                    inherited_history: &replay.inherited_history,
                    steps: TraceSteps::Recorded(&replay.observed_steps),
                    pre_sqlite_path: None,
                    post_sqlite_path: None,
                },
            );
            if !grade.is_perfect() {
                failures.push(format!("{context}: {grade:?}"));
            }
            coverage.insert((tree.episode_index, node.node_id()));
        }
    }
    ensure!(coverage.len() == 36 && datasets.len() == 2);
    ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[test]
fn first_three_catalog_tracks_require_both_membership_and_requested_order() {
    let fixture = ExternalTransferFixture::Chinook;
    let world = ProceduralSqlWorld::for_purpose(
        OperationalWorldPurpose::Transfer,
        fixture.seed(),
        CausalWorldState {
            projection: DbProjectionOp::Transfer {
                fixture,
                case: ExternalTransferCase::CatalogA,
            },
            operational_rows: 196.try_into().unwrap(),
        },
    )
    .unwrap();
    let tree = tree::try_operational_tree(world, InteractionChannel::HumanColleague, 0).unwrap();
    let node = &tree.nodes[1];
    let NodeOracleSpec::ReadQuery {
        reference_sql,
        ordered,
        ..
    } = &node.oracle
    else {
        panic!("expected three track names")
    };
    assert!(ordered, "{}", node.user_prompt);
    let with_ids = reference_sql.trim_end_matches(';').replacen(
        r#"SELECT "Track"."Name""#,
        r#"SELECT "Track"."TrackId", "Track"."Name""#,
        1,
    );
    let same_tracks_reversed =
        format!(r#"SELECT "Name" FROM ({with_ids}) ORDER BY "TrackId" DESC;"#);
    let two_tracks = reference_sql.replace("LIMIT 3", "LIMIT 2");
    let last_three = reference_sql.replace(" LIMIT 3", " DESC LIMIT 3");
    let all_tracks = reference_sql.replace(" LIMIT 3", "");
    let db = tree.world.open_in_memory().unwrap();
    let rows = |sql: &str| query_sqlite_relation(&db, sql).unwrap().rows;
    let expected = rows(reference_sql);
    assert_eq!(expected.len(), 3);
    assert_eq!(
        rows(&same_tracks_reversed),
        expected.into_iter().rev().collect::<Vec<_>>()
    );
    assert_eq!(rows(&two_tracks).len(), 2);
    assert_eq!(rows(&last_three).len(), 3);
    assert_ne!(
        rows(&last_three).into_iter().collect::<BTreeSet<_>>(),
        rows(reference_sql).into_iter().collect::<BTreeSet<_>>()
    );
    assert!(rows(&all_tracks).len() > 3);
    let grade = |sql| evaluate_node_submission(&tree.world, node, NodeSubmission::SingleSql(sql));
    assert!(grade(reference_sql).is_perfect());
    for candidate in [&same_tracks_reversed, &last_three, &two_tracks, &all_tracks] {
        assert!(!grade(candidate).is_pass(), "{candidate}");
    }
}
