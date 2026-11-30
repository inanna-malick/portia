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
    for ep in 0..4 {
        let sweet = stratified_world_spec_for_band(
            WorldPartition::HeldOutEval,
            Some(BiasedScaleBand::TacticalSweetSpot),
            ep,
            0x5EED_0001,
        );
        assert!((1..=3).contains(&sweet.table_count));
        assert!((5..=8).contains(&sweet.columns_per_table));
        assert!((6..=15).contains(&sweet.haystack_row_count));

        let deep = stratified_world_spec_for_band(
            WorldPartition::HeldOutEval,
            Some(BiasedScaleBand::DeepDungeon),
            ep,
            0x5EED_0002,
        );
        assert!((7..=15).contains(&deep.table_count));
        assert!((21..=36).contains(&deep.columns_per_table));
        assert!((55..=140).contains(&deep.haystack_row_count));

        let boss = stratified_world_spec_for_band(
            WorldPartition::HeldOutEval,
            Some(BiasedScaleBand::ExtremeBossFloor),
            ep,
            0x5EED_0003,
        );
        assert!((16..=30).contains(&boss.table_count));
        assert!((51..=75).contains(&boss.columns_per_table));
        assert!((260..=450).contains(&boss.haystack_row_count));
    }

    // 2. IdentifierSwarm Hamming-distance haystack + NeedleDepth physical scan positions + PrimaryKeyIsomorphism.
    let mut needle_positions = Vec::new();
    for depth in NeedleDepth::ALL {
        let mut sv = RogueliteStressVector::sweet_spot_baseline();
        sv.row_haystack_size = 56;
        sv.needle_depth = depth;
        sv.identifier_swarm_collision = 16;
        sv.collision_locus = CollisionLocus::FinalCharDiff;
        sv.fk_chain_depth = 2;
        sv.schema_graph_topology = 3;
        let spec = ProceduralWorldSpec::from_stress_vector(
            WorldPartition::HeldOutEval,
            2,
            sv,
            PkStorageKind::SingleIntegerPk,
            QuotingStyle::CleanSnakeCase,
            true,
            0xABCD_7777,
        )
        .with_primary_key_iso(&PrimaryKeyIsomorphism::SwarmUuidSlugPrimaryKey);
        assert_eq!(spec.pk_storage, PkStorageKind::SwarmUuidSlug);

        let world = ProceduralSqlWorld::new(spec);
        assert_eq!(world.haystack_rows.len() + world.primary_rows.len(), 56);
        assert!(world
            .identifier_swarm
            .verify_exact_target_match(&world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].handle));
        assert!(
            char_hamming_distance(&world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].handle, &world.haystack_rows[0].handle)
                <= 2
        );

        let conn = world.open_in_memory().expect("open haystack world");
        let scanned = query_sqlite_cells(
            &conn,
            &format!(
                "SELECT \"{}\" FROM \"{}\";",
                world.handle_col, world.primary_table
            ),
        )
        .expect("scan primary handles");
        assert_eq!(scanned.len(), 56);
        let pos = scanned
            .iter()
            .position(|r| r[0] == world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].handle)
            .expect("needle handle present");
        needle_positions.push(pos);
    }
    assert!(
        needle_positions[0] < needle_positions[1] && needle_positions[1] < needle_positions[2],
        "expected Top10Pct < Mid50Pct < Bot90Pct scan order, got {needle_positions:?}"
    );

    // 3. OpaqueGibberish FK graph recovery + llguidance grammar ambiguity across same-type gibberish columns.
    let opaque_world = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
        WorldPartition::HeldOutEval,
        1,
        2,
        9,
        2,
        PkStorageKind::SingleIntegerPk,
        QuotingStyle::OpaqueGibberish,
        false,
        RelationalTopology::ParentChildOneToMany,
        0x0FA0_2026,
    ));
    assert!(opaque_world.primary_table.starts_with("tx_"));
    let child = opaque_world.child_schema().expect("child schema");
    assert!(child.table_name.starts_with("tx_"));
    let conn = opaque_world.open_in_memory().expect("open opaque world");
    let schema_graph = RelationalSchemaGraph::inspect_from_connection(&conn).unwrap();
    assert_eq!(schema_graph.foreign_keys.len(), 1);
    let edge = &schema_graph.foreign_keys[0];
    assert_eq!(edge.parent_table, opaque_world.primary_table);
    assert_eq!(edge.child_table, child.table_name);
    let tables: Vec<TableSchema> = schema_graph.tables.values().cloned().collect();
    if let GrammarCartridgeSpec::LarkGrammar(lark) =
        compile_sqlite_lark_grammar_for_schemas(&tables, Mode::Read)
    {
        let harness = TokenizerHarness::synthetic_byte_bpe(&[b" = ".to_vec()], b"<eos>").unwrap();
        let verifier = GrammarVerifier::new(harness, GrammarUnderTest::Lark(lark)).unwrap();
        let true_join = format!(
            "SELECT SUM({0}.{1}) FROM {0} JOIN {2} ON {0}.{3} = {2}.{4};",
            opaque_world.primary_table,
            opaque_world.metric_col,
            child.table_name,
            edge.parent_col,
            edge.child_col,
        );
        let decoy_col = &child.decoy_cols[0];
        let decoy_join = format!(
            "SELECT SUM({0}.{1}) FROM {0} JOIN {2} ON {0}.{3} = {2}.{decoy_col};",
            opaque_world.primary_table,
            opaque_world.metric_col,
            child.table_name,
            edge.parent_col,
        );
        let hallucinated_join = format!(
            "SELECT SUM({0}.{1}) FROM {0} JOIN {2} ON {0}.{3} = {2}.cx_nonexistent;",
            opaque_world.primary_table,
            opaque_world.metric_col,
            child.table_name,
            edge.parent_col,
        );
        assert!(verifier.verify_string_greedy(&true_join).unwrap().is_accepted());
        assert!(verifier.verify_string_greedy(&decoy_join).unwrap().is_accepted());
        assert!(!verifier
            .verify_string_greedy(&hallucinated_join)
            .unwrap()
            .is_accepted());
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
