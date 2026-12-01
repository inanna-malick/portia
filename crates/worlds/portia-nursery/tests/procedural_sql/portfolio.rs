use portia_core::Mode;
use portia_nursery::procedural_sql::ObservedTurnStep;
use super::*;

#[test]
fn twinned_held_out_portfolios_preserve_every_task_tier_and_sql_oracle() {
    let (human, ipc) = portia_nursery::build_twinned_eval_portfolio(0x2026_1120, true).unwrap();
    assert_eq!(human.len(), 72);
    assert_eq!(human.len(),ipc.len());
    for (source,twin) in human.iter().zip(ipc) {
        assert_eq!(source.world,twin.world);
        for (a,b) in source.nodes.iter().zip(twin.nodes) {
            assert_eq!(a.coord,b.coord);
            assert_eq!(a.oracle,b.oracle);
            assert_eq!(a.transition,b.transition);
            assert_eq!(a.scenario.as_ref().unwrap().evidence_sql,b.scenario.as_ref().unwrap().evidence_sql);
            assert!(b.session.actor.actor_traits.is_empty());
            assert_eq!(b.session.channel,InteractionChannel::SubagentIpc);
            assert_eq!(b.language(),ScenarioLanguage::English);
        }
    }
}

#[test]
fn roguelite_stress_vector_haystack_swarm_opaque_gibberish_scale_bands_verify() {
    // 1. Scale bands (`SweetSpot`, `DeepDungeon`, `BossFloor`) & flexible CLI parser.
    assert_eq!(
        parse_scale_band_flexible("sweet-spot"),
        Some(BiasedScaleBand::TacticalSweetSpot)
    );
    assert_eq!(
        parse_scale_band_flexible("deep"),
        Some(BiasedScaleBand::DeepDungeon)
    );
    assert_eq!(
        parse_scale_band_flexible("boss_floor"),
        Some(BiasedScaleBand::ExtremeBossFloor)
    );
    // Exercise near-colliding compound keys in a physical SQLite statement on every locus.
    for locus in CollisionLocus::ALL {
        let swarm = portia_nursery::generate_identifier_swarm("inc-7f3a-01a", 32, locus, 42);
        let db = SqlxMultiDbBackend::open(portia_sql::DbTarget::SqliteMemory).unwrap();
        db.execute_raw_setup("CREATE TABLE observations(site INTEGER, name TEXT, PRIMARY KEY(site, name))").unwrap();
        for id in &swarm.identifiers {
            let value = portia_nursery::procedural_sql::sql_str(id);
            db.execute_raw_setup(&format!("INSERT INTO observations VALUES (1,{value}), (2,{value})")).unwrap();
        }
        let needle = portia_nursery::procedural_sql::sql_str(&swarm.target_identifier);
        let exact = query_sqlite_cells(&db, &format!("SELECT site,name FROM observations WHERE site=2 AND name={needle}")).unwrap();
        assert_eq!(exact, vec![vec!["2".to_owned(), swarm.target_identifier]]);
    }
}

proptest! {
    #[test]
    fn prop_train_and_eval_worlds_never_intersect_identifiers_or_slugs(
        train_world in arb_procedural_sql_world(WorldPartition::CalibrationTrain),
        eval_world in arb_procedural_sql_world(WorldPartition::HeldOutEval),
    ) {
        let t_inv = train_world.identifier_inventory();
        let e_inv = eval_world.identifier_inventory();
        prop_assert!(t_inv.all_identifiers_lower().is_disjoint(&e_inv.all_identifiers_lower()));
        prop_assert!(t_inv.slugs_lower.is_disjoint(&e_inv.slugs_lower));

        // Verify both worlds materialize cleanly in SQLite with PRAGMA foreign_key_check == empty.
        let t_conn = train_world.open_in_memory().expect("open train world");
        let e_conn = eval_world.open_in_memory().expect("open eval world");
        prop_assert!(query_sqlite_cells(&t_conn, "PRAGMA foreign_key_check;").unwrap().is_empty());
        prop_assert!(query_sqlite_cells(&e_conn, "PRAGMA foreign_key_check;").unwrap().is_empty());
    }

    #[test]
    fn prop_scenario_branch_trees_pass_reference_and_reject_all_flaws(
        tree in prop_oneof![
            arb_scenario_branch_tree(WorldPartition::CalibrationTrain),
            arb_scenario_branch_tree(WorldPartition::HeldOutEval),
        ]
    ) {
        prop_assert!(!tree.nodes.is_empty());
        for node in &tree.nodes {
            let receipt = replay_lineage_on_live_driver(&tree, node.node_id())
                .map_err(|e| TestCaseError::fail(format!("driver replay failed on {}: {e:#}", node.node_id())))?;
            let pass_verdict = evaluate_node_submission(
                &tree.world,
                node,
                NodeSubmission::TurnTrace {
                    inherited_history: &receipt.inherited_history,
                    steps: TraceSteps::Recorded(&receipt.observed_steps),
                    pre_sqlite_path: None,
                    post_sqlite_path: None,
                },
            );
            prop_assert!(
                pass_verdict.is_pass(),
                "reference trace failed on {} ({}): {:?}",
                node.node_id(),
                node.task_kind.slug(),
                pass_verdict.failure_reason()
            );

            for flaw_sql in &node.flawed_sql_candidates {
                let bad_verdict = evaluate_node_submission(
                    &tree.world,
                    node,
                    NodeSubmission::SingleSql(flaw_sql),
                );
                prop_assert!(
                    !bad_verdict.is_pass(),
                    "flawed SQL passed on {} ({}): {}",
                    node.node_id(),
                    node.task_kind.slug(),
                    flaw_sql
                );
            }

            // Also verify wrong terminal mode is always rejected.
            let wrong_mode = if node.task_kind.expected_terminal_mode() == Mode::Result {
                Mode::Abstain
            } else {
                Mode::Result
            };
            let wrong_terminal = evaluate_node_submission(
                &tree.world,
                node,
                NodeSubmission::TurnTrace {
                    inherited_history: &[],
                    steps: TraceSteps::Synthetic(vec![ObservedTurnStep::accepted(wrong_mode, "Wrong terminal mode.".to_string())]),
                    pre_sqlite_path: None,
                    post_sqlite_path: None,
                },
            );
            prop_assert!(!wrong_terminal.is_pass());
        }
    }

}
