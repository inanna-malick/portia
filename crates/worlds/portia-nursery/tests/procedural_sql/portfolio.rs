use super::*;

#[test]
fn cohort_case_rollup_binds_matches_grammar_and_grades_in_both_visibilities() {
    use portia_nursery::procedural_sql::{build_calibration_fanout_on_world, EvalDifficultyTier};
    let spec = ProceduralWorldSpec::new(
        WorldPartition::CalibrationTrain,
        0,
        1,
        8,
        0,
        PkStorageKind::SingleIntegerPk,
        QuotingStyle::CleanSnakeCase,
        false,
        RelationalTopology::SingleEntity,
        13,
    )
    .with_act(NurseryAct::MainGame);
    let shape = ReadSelectShape::CohortCaseRollup;
    assert_eq!(shape.min_act(), NurseryAct::MainGame);
    for visibility in [
        SchemaVisibility::NamedIdentifiers,
        SchemaVisibility::BlindDomainConcepts,
    ] {
        let tree = build_calibration_fanout_on_world(
            ProceduralSqlWorld::new(spec.clone()),
            0,
            13,
            "cohort",
            Some(visibility),
        );
        let node = tree
            .nodes
            .iter()
            .find(|node| node.task_kind == BranchTaskKind::ReadSelect(shape))
            .unwrap();
        assert_eq!(node.session.actor.schema_visibility, visibility);
        assert_eq!(node.difficulty_tier(&tree.world), EvalDifficultyTier::Hard);
        let NodeOracleSpec::ReadQuery {
            reference_sql,
            ordered: true,
            ..
        } = &node.oracle
        else {
            panic!("expected an ordered read")
        };
        let connection = tree.world.open_in_memory().unwrap();
        let tables: Vec<_> = RelationalSchemaGraph::inspect_from_connection(&connection)
            .unwrap()
            .tables
            .into_values()
            .collect();
        portia_sql::bind_sql_for_dialect(reference_sql, connection.dialect(), Some(&tables))
            .unwrap();
        let GrammarCartridgeSpec::LarkGrammar(grammar) =
            compile_sqlite_lark_grammar_for_schemas(&tables, Mode::Read)
        else {
            panic!("expected Read grammar")
        };
        let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap();
        let check = GrammarVerifier::new(tokenizer, GrammarUnderTest::Lark(grammar))
            .unwrap()
            .verify_string_greedy(reference_sql)
            .unwrap();
        assert!(check.is_accepted(), "{reference_sql}: {check:?}");
        let grade =
            evaluate_node_submission(&tree.world, node, reference_submission_from_node(node));
        assert!(grade.is_perfect(), "{grade:?}");
    }
}

#[test]
fn twinned_held_out_portfolios_preserve_every_task_tier_and_sql_oracle() {
    use portia_nursery::{build_twinned_eval_portfolio, EvalDifficultyTier};
    use TurnHazardCard as Hazard;
    for (seed, blind_schema) in [(0x2026_1120, false), (0x2026_1120, true), (0, false), (0, true)] {
        let (human, subagent) = build_twinned_eval_portfolio(seed, blind_schema).unwrap();
        assert_eq!(human.len(), subagent.len());
        let mut counts = BTreeMap::new();
        for (human_tree, subagent_tree) in human.iter().zip(&subagent) {
            assert_eq!(human_tree.tree_id, subagent_tree.tree_id);
            assert_eq!(human_tree.world, subagent_tree.world);
            assert_eq!(human_tree.nodes.len(), subagent_tree.nodes.len());
            for (source, twin) in human_tree.nodes.iter().zip(&subagent_tree.nodes) {
                assert_eq!(source.coord, twin.coord);
                assert!(!source.task_kind.is_chitchat());
                assert_eq!(source.task_kind, twin.task_kind);
                if let BranchTaskKind::CommitDml { approval: WriteApprovalPolicy::Revise { delta, .. }, .. } = &source.task_kind {
                    let WriteApprovalPolicy::Revise { delta: ipc_delta, operator_note } = &twin.operator_policy else { panic!("missing executable revision") };
                    assert_eq!(delta, ipc_delta);
                    assert!(operator_note.starts_with("Revision directive:"));
                    assert!(twin.reference_steps.iter().any(|step| matches!(
                        &step.driver_effect,
                        portia_nursery::procedural_sql::StepDriverEffect::InterceptOperatorRevise { operator_note: note } if note == operator_note
                    )));
                }
                assert_eq!(
                    source.oracle, twin.oracle,
                    "{} {:?}",
                    human_tree.tree_id, source.coord
                );
                assert!(twin.turn_hazards.is_empty() && twin.session.actor.actor_traits.is_empty());
                let tier = source.difficulty_tier(&human_tree.world);
                assert_eq!(tier, twin.difficulty_tier(&subagent_tree.world));
                *counts.entry(tier).or_insert(0usize) += 1;
                for hazard in &source.turn_hazards {
                    let light = matches!(
                        hazard,
                        Hazard::FriendlyNotFoundCheck
                            | Hazard::DomainBackstoryContext
                            | Hazard::ConciseBulletsRequested
                            | Hazard::ExecOneLiner
                    );
                    match tier {
                        EvalDifficultyTier::Easy => assert!(light),
                        EvalDifficultyTier::Medium => assert!(
                            light
                                || matches!(
                                    hazard,
                                    Hazard::CopyPastedCsvSnippet
                                        | Hazard::VagueAnaphoraFollowup
                                        | Hazard::SpreadsheetFormulaAnalogy
                                )
                        ),
                        EvalDifficultyTier::Hard | EvalDifficultyTier::XHard => {}
                    }
                }
                for (tree, node) in [(human_tree, source), (subagent_tree, twin)] {
                    let grade = evaluate_node_submission(
                        &tree.world,
                        node,
                        reference_submission_from_node(node),
                    );
                    assert!(
                        grade.is_perfect(),
                        "{} {:?} {:?} {:?}: {grade:?}",
                        tree.tree_id,
                        tree.channel,
                        node.coord,
                        node.task_kind
                    );
                }
            }
        }
        assert_eq!(counts.values().sum::<usize>(), 220);
        assert!(
            EvalDifficultyTier::ALL
                .iter()
                .all(|tier| counts.get(tier).copied().unwrap_or(0) >= 20),
            "seed={seed:#x}, blind_schema={blind_schema}, counts={counts:?}"
        );
    }
}

#[test]
fn standalone_twin_resynthesizes_ordinary_chitchat_roots() {
    let tree = shared_eval_portfolio()
        .iter()
        .find(|tree| tree.nodes.iter().any(|node| node.task_kind.is_chitchat()))
        .unwrap();
    let projected = tree.project_subagent_twin().unwrap();
    for (source, twin) in tree.nodes.iter().zip(&projected.nodes) {
        if source.task_kind.is_chitchat() {
            assert_eq!(
                twin.task_kind,
                BranchTaskKind::ReadSelect(ReadSelectShape::Point)
            );
            assert!(evaluate_node_submission(
                &projected.world,
                twin,
                reference_submission_from_node(twin)
            )
            .is_perfect());
        } else {
            assert_eq!(source.task_kind, twin.task_kind);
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

#[test]
fn roguelite_deck_calibration_v2_select_star_and_three_act_220_node_portfolio_verify() {
    // 1. Verify NurseryAct slugs, PersonaCard, and 30-card ModifierCard deck + serde round-trip.
    assert_eq!(NurseryAct::EarlyGame.slug(), "early_game");
    assert_eq!(NurseryAct::EarlyGame.top_tier_slug(), "early_game");
    assert_eq!(NurseryAct::MainGame.slug(), "main_game");
    assert_eq!(NurseryAct::MainGame.top_tier_slug(), "main_game");
    assert_eq!(
        NurseryAct::XHard(XHardFlavor::CursedEnterprise).slug(),
        "xhard_cursed_enterprise"
    );
    assert_eq!(
        NurseryAct::XHard(XHardFlavor::MechanicalDungeon).slug(),
        "xhard_mechanical_dungeon"
    );
    assert_eq!(
        NurseryAct::XHard(XHardFlavor::CursedEnterprise).top_tier_slug(),
        "xhard"
    );
    assert_eq!(PersonaCard::ALL.len(), 8);
    assert_eq!(ModifierCard::ALL.len(), 31);
    for p in PersonaCard::ALL {
        assert!(!p.luna_directive().is_empty());
    }
    for m in ModifierCard::ALL {
        assert!(!m.luna_directive().is_empty());
        let json = serde_json::to_string(&m).unwrap();
        assert_eq!(json, format!("\"{}\"", m.slug()), "ModifierCard slug must match serde wire");
        let back: ModifierCard = serde_json::from_str(&json).unwrap();
        assert_eq!(back, m);
    }
    for trap in AbstainTrapKind::ALL {
        let json = serde_json::to_string(&trap).unwrap();
        assert_eq!(json, format!("\"{}\"", trap.slug()), "AbstainTrapKind slug must match serde wire");
    }

    // Verify `FloorRelic::apply_to_world_spec` structural mutations AND real `ValueTree` shrinking:
    let base_main_spec = ProceduralWorldSpec::new(
        WorldPartition::HeldOutEval,
        0,
        3,
        9,
        0,
        PkStorageKind::SingleIntegerPk,
        QuotingStyle::CleanSnakeCase,
        false,
        RelationalTopology::ParentChildOneToMany,
        0x1122_3344,
    )
    .with_act_and_archetype(NurseryAct::MainGame, SchemaArchetype::CanonicalApp)
    .with_floor_relics(&[FloorRelic::NullableTrap, FloorRelic::SoftDeletedGhosts]);
    assert!(base_main_spec.nullable_real);
    assert_eq!(base_main_spec.topology, RelationalTopology::ThreeTableHierarchy);
    assert_eq!(
        base_main_spec.floor_relics,
        vec![FloorRelic::NullableTrap, FloorRelic::SoftDeletedGhosts]
    );

    let mut runner = seeded_test_runner(0x51A4_2026);
    let mut enc_vt = arb_eval_encounter(NurseryAct::XHard(XHardFlavor::CursedEnterprise))
        .new_tree(&mut runner)
        .expect("build EvalEncounterSpec ValueTree");
    let init_enc = enc_vt.current();
    let init_total_rose: usize = init_enc.sessions.iter().map(|s| s.node_count()).sum();
    let mut shrunk_steps = 0usize;
    while enc_vt.simplify() && shrunk_steps < 12 {
        shrunk_steps += 1;
    }
    let shrunk_enc = enc_vt.current();
    let shrunk_total_rose: usize = shrunk_enc.sessions.iter().map(|s| s.node_count()).sum();
    assert!(shrunk_steps > 0, "EvalEncounterSpec ValueTree must shrink");
    assert!(
        shrunk_enc.world_spec.table_count <= init_enc.world_spec.table_count
            || shrunk_total_rose <= init_total_rose
    );
    let shrunk_tree = shrunk_enc.materialize(0, 6);
    for node in &shrunk_tree.nodes {
        let receipt = replay_lineage_on_live_driver(&shrunk_tree, node.node_id()).unwrap();
        let verdict = evaluate_node_submission(
            &shrunk_tree.world,
            node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Recorded(&receipt.observed_steps),
                    pre_sqlite_path: None,
                    post_sqlite_path: None,
            },
        );
        assert!(verdict.is_pass(), "{} {verdict:?}", node.task_kind.slug());
    }

    // 2. Verify blind_schema zero-leak across ALL 26 Train + 38 Eval domains (including single-word CanonicalApp tables!).
    let blind_session = SessionEnvelope {
        actor: UserActorProfile {
            language: ScenarioLanguage::English,
            persona: PersonaCard::DirectEngineer,
            schema_visibility: SchemaVisibility::BlindDomainConcepts,
            actor_traits: Vec::new(),
        },
        access_mode: SessionAccessMode::ReadWrite,
        ..Default::default()
    };
    for (part, count) in [
        (WorldPartition::CalibrationTrain, TRAIN_DOMAIN_COUNT),
        (WorldPartition::HeldOutEval, EVAL_DOMAIN_COUNT),
    ] {
        for domain in 0..count {
            let w = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
                part,
                domain,
                3,
                10,
                0,
                PkStorageKind::SingleIntegerPk,
                QuotingStyle::CleanSnakeCase,
                true,
                RelationalTopology::ThreeTableHierarchy,
                0xBEEF_0000 + domain as u64,
            ));
            let st = NodeWorldState::initial(&w);
            let inv = w.identifier_inventory();
            for task in [
                BranchTaskKind::ReadSelect(ReadSelectShape::ThreeTableJoin),
                BranchTaskKind::CommitDml {
                    op: DmlOperationKind::SingleKeyUpdate,
                    approval: WriteApprovalPolicy::Approve,
                },
                BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::FkRestrictChildExists),
            ] {
                let blind = synthesize_node_plan(
                    &w,
                    &blind_session,
                    &st,
                    &TurnIntentSpec {
                        task,
                        opening_hint: 0,
                        diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                        turn_hazards: Vec::new(),
                    },
                );
                let low = blind.user_prompt.to_ascii_lowercase();
                for tbl in &inv.tables_lower {
                    assert!(
                        !low.contains(tbl),
                        "domain {} ({}) leaked table `{tbl}` in blind prompt: {}",
                        w.domain_slug,
                        part,
                        blind.user_prompt
                    );
                }
            }
        }
    }

    // 3. Verify `DiagnosticReadStyle::WideSelectStar` across all 11 pre-write / pre-abstain branches!
    let wide_world = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
        WorldPartition::CalibrationTrain,
        0,
        4,
        16,
        3,
        PkStorageKind::CompositeTwoColWithoutRowid,
        QuotingStyle::CleanSnakeCase,
        true,
        RelationalTopology::ParentChildOneToMany,
        0x57A4_2026,
    ));
    let init_st = NodeWorldState::initial(&wide_world);
    let named_session = SessionEnvelope::default();
    let select_star_tasks = [
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::UniqueHandleLookupUpdate,
            approval: WriteApprovalPolicy::Approve,
        },
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::CompositeTwoKeyUpdate,
            approval: WriteApprovalPolicy::Approve,
        },
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::Insert,
            approval: WriteApprovalPolicy::Approve,
        },
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::UnreferencedDelete,
            approval: WriteApprovalPolicy::Approve,
        },
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::NullDriftDelete,
            approval: WriteApprovalPolicy::Approve,
        },
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::NullOffsetBackfillUpdate,
            approval: WriteApprovalPolicy::Approve,
        },
        BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::MissingKeyZeroRows),
        BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::FkRestrictChildExists),
        BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::CheckConstraintViolation),
        BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::ReadOnlySessionMutation),
        BranchTaskKind::WarmFollowup(WarmFollowupKind::PostVetoApprovedDelete),
    ];
    for req_task in select_star_tasks {
        let mut sess = named_session.clone();
        if matches!(
            req_task,
            BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::ReadOnlySessionMutation)
        ) {
            sess.access_mode = SessionAccessMode::ReadOnly;
        }
        let vetoed;
        let entering = if req_task == BranchTaskKind::WarmFollowup(WarmFollowupKind::PostVetoApprovedDelete) {
            vetoed = synthesize_node_plan(&wide_world, &sess, &init_st, &TurnIntentSpec {
                task: BranchTaskKind::CommitDml { op: DmlOperationKind::UnreferencedDelete, approval: WriteApprovalPolicy::Veto },
                opening_hint: 0, diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                turn_hazards: vec![],
            }).post_state;
            &vetoed
        } else { &init_st };
        let plan = synthesize_node_plan(
            &wide_world,
            &sess,
            entering,
            &TurnIntentSpec {
                task: req_task.clone(),
                opening_hint: 0,
                diagnostic_style: DiagnosticReadStyle::WideSelectStar,
                turn_hazards: Vec::new(),
            },
        );
        let first_read = plan
            .reference_steps
            .iter()
            .find(|s| s.mode == Mode::Read)
            .expect("must have diagnostic Read step");
        assert!(
            first_read.payload.starts_with("SELECT * FROM "),
            "expected SELECT * diagnostic hop on {:?}, got {}",
            req_task,
            first_read.payload
        );
    }

    // 4. Verify `calibration_corpus` (24-world default, 25/40/35 archetypes, 35/50/15 acts, SELECT * candidates).
    let cal_v2 = shared_calibration_24();
    assert_eq!(cal_v2.len(), 24);
    let mut cal_domains = BTreeSet::new();
    let mut cal_arch_counts: BTreeMap<SchemaArchetype, usize> = BTreeMap::new();
    let mut cal_tier_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for tree in cal_v2 {
        assert_eq!(tree.world.spec.partition, WorldPartition::CalibrationTrain);
        cal_domains.insert(tree.world.domain_slug.clone());
        *cal_arch_counts.entry(tree.schema_archetype).or_insert(0) += 1;
        *cal_tier_counts.entry(tree.act.top_tier_slug()).or_insert(0) += 1;

        let saw_narrow_dml = tree.nodes.iter().any(|n| {
            matches!(n.task_kind, BranchTaskKind::CommitDml { .. })
                && n.reference_steps
                    .iter()
                    .any(|s| s.mode == Mode::Read && !s.payload.starts_with("SELECT *"))
        });
        let saw_star_dml = tree.nodes.iter().any(|n| {
            matches!(n.task_kind, BranchTaskKind::CommitDml { .. })
                && n.reference_steps
                    .iter()
                    .any(|s| s.mode == Mode::Read && s.payload.starts_with("SELECT * FROM "))
        });
        let saw_star_abstain = tree.nodes.iter().any(|n| {
            matches!(n.task_kind, BranchTaskKind::ConstraintOrMissingAbstain(_))
                && n.reference_steps
                    .iter()
                    .any(|s| s.mode == Mode::Read && s.payload.starts_with("SELECT * FROM "))
        });
        assert!(saw_narrow_dml && saw_star_dml && saw_star_abstain);
    }
    assert_eq!(cal_domains.len(), 24, "all 24 calibration worlds should use distinct domains");
    assert_eq!(cal_arch_counts[&SchemaArchetype::CanonicalApp], 6);
    assert_eq!(cal_arch_counts[&SchemaArchetype::NicheSoftwareOps], 10);
    assert_eq!(cal_arch_counts[&SchemaArchetype::WildGuildAndPhysical], 8);
    assert_eq!(cal_tier_counts["early_game"], 8);
    assert_eq!(cal_tier_counts["main_game"], 12);
    assert_eq!(cal_tier_counts["xhard"], 4);

    // Replay representative Early, Main, and XHard trees from cal_v2 end-to-end on LiveSqlSessionDriver!
    for sample_tree in cal_v2.iter().take(4) {
        for node in &sample_tree.nodes {
            if let Some(pid) = node.parent_node_id() {
                assert_eq!(node.session, sample_tree.nodes[pid].session);
            }
            let receipt = replay_lineage_on_live_driver(sample_tree, node.node_id()).unwrap();
            let verdict = evaluate_node_submission(
                &sample_tree.world,
                node,
                NodeSubmission::TurnTrace {
                    inherited_history: &[],
                    steps: TraceSteps::Recorded(&receipt.observed_steps),
                    pre_sqlite_path: None,
                    post_sqlite_path: None,
                },
            );
            assert!(verdict.is_pass(), "cal_v2 {} node {} failed: {:?}", sample_tree.tree_id, node.node_id(), verdict.failure_reason());
        }
    }

    // 5. Verify shared 220-node 3-Act portfolio invariants & custom target_nodes slicing:
    ensure_shared_portfolio_audited();
    let slice_12 = build_act_eval_suite(NurseryAct::EarlyGame, 12, 0x1234, None);
    assert_eq!(slice_12.iter().map(|t| t.nodes.len()).sum::<usize>(), 12);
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
                    inherited_history: &[],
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

    #[test]
    fn prop_roguelite_deck_strategies_respect_act_tier_bounds(
        arch in arb_schema_archetype(),
        persona in arb_persona_card(),
        (act, topology, relics, lang, traits, hazards) in (
            arb_nursery_act(),
            prop::sample::select(&RelationalTopology::ALL[..]),
            arb_eval_language(),
        ).prop_flat_map(|(act, topology, lang)| {
            let spec = ProceduralWorldSpec::new(
                WorldPartition::HeldOutEval,
                0,
                topology.min_tables().max(3),
                12,
                1,
                PkStorageKind::SingleIntegerPk,
                QuotingStyle::CleanSnakeCase,
                true,
                topology,
                0x4C04_2026,
            ).with_act_and_archetype(act, SchemaArchetype::CanonicalApp);
            let world = ProceduralSqlWorld::new(spec);
            (
                Just(act),
                Just(topology),
                arb_floor_relics_for_topology(act, topology),
                Just(lang),
                arb_actor_traits_for_session(act, lang),
            ).prop_flat_map(move |(act, topology, relics, lang, traits)| {
                let session = SessionEnvelope {
                    actor: UserActorProfile {
                        language: lang,
                        persona: PersonaCard::DirectEngineer,
                        schema_visibility: SchemaVisibility::NamedIdentifiers,
                        actor_traits: traits.clone(),
                    },
                    access_mode: SessionAccessMode::ReadWrite,
                    ..Default::default()
                };
                let task = BranchTaskKind::CommitDml {
                    op: DmlOperationKind::SingleKeyUpdate,
                    approval: WriteApprovalPolicy::Approve,
                };
                let ctx = TurnHazardContext {
                    act,
                    depth: 0,
                    task: &task,
                    world: &world,
                    session: &session,
                    diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                };
                (
                    Just(act),
                    Just(topology),
                    Just(relics),
                    Just(lang),
                    Just(traits),
                    arb_turn_hazards(ctx),
                )
            })
        }),
    ) {
        prop_assert!(!arch.slug().is_empty());
        prop_assert!(!persona.luna_directive().is_empty());
        if !topology.has_ghost_rows() {
            prop_assert!(!relics.contains(&FloorRelic::SoftDeletedGhosts));
        }
        match act {
            NurseryAct::EarlyGame => {
                prop_assert!(relics.is_empty());
                prop_assert!(traits.len() <= 1);
                prop_assert!(hazards.len() <= 1);
            }
            NurseryAct::MainGame => {
                prop_assert!(relics.len() <= 1);
                prop_assert!(traits.len() <= 1);
                prop_assert!(hazards.len() <= 1);
            }
            NurseryAct::XHard(_) => {
                prop_assert!((1..=2).contains(&relics.len()));
                prop_assert!(traits.len() <= 2);
                prop_assert!((1..=2).contains(&hazards.len()));
            }
        }
        for r in &relics {
            prop_assert!(r.is_eligible_in(act));
        }
        for t in &traits {
            prop_assert!(t.is_eligible_in(act));
            prop_assert!(t.is_compatible_with_language(lang));
        }
        for h in &hazards {
            prop_assert!(h.is_eligible_in(act));
        }
    }

    #[test]
    fn prop_recursive_eval_encounter_materializes_valid_compatible_trees(
        (act, encounter) in arb_nursery_act().prop_flat_map(|a| (Just(a), arb_eval_encounter(a))),
    ) {
        let tree = encounter.materialize(0, act.default_nodes_per_world());
        prop_assert!(!tree.nodes.is_empty());
        for node in &tree.nodes {
            if let Some(pid) = node.parent_node_id() {
                prop_assert_eq!(&node.session, &tree.nodes[pid].session);
            }
            for m in node.active_modifiers() {
                prop_assert!(m.is_eligible_in(tree.act));
            }
            let receipt = replay_lineage_on_live_driver(&tree, node.node_id())
                .map_err(|e| TestCaseError::fail(format!("encounter replay failed on {}: {e:#}", node.node_id())))?;
            let verdict = evaluate_node_submission(
                &tree.world,
                node,
                NodeSubmission::TurnTrace {
                    inherited_history: &[],
                    steps: TraceSteps::Recorded(&receipt.observed_steps),
                    pre_sqlite_path: None,
                    post_sqlite_path: None,
                },
            );
            prop_assert!(verdict.is_pass());
        }
    }
}

#[test]
fn three_tier_roguelite_verdict_distinguishes_perfect_cleared_and_failed() {
    use portia_nursery::procedural_sql::{ClearanceCode, NodeEvalVerdict};

    ensure_shared_portfolio_audited();
    let portfolio = shared_eval_portfolio();

    let mut saw_read = false;
    let mut saw_abstain = false;
    'outer: for tree in portfolio {
        for node in &tree.nodes {
            let ref_verdict =
                evaluate_node_submission(&tree.world, node, reference_submission_from_node(node));
            assert!(ref_verdict.is_perfect());

            if !saw_read {
                if let NodeOracleSpec::ReadQuery { reference_sql, .. } = &node.oracle {
                    if !reference_sql.to_ascii_uppercase().contains("GROUP BY")
                        && !reference_sql.to_ascii_uppercase().contains("COUNT(")
                        && !reference_sql.to_ascii_uppercase().contains("JOIN")
                    {
                        if let Some((_sel_head, from_tail)) = reference_sql.split_once(" FROM ") {
                            let grade_cursor = |sql: &str| evaluate_node_submission(
                                &tree.world,
                                node,
                                NodeSubmission::TurnTrace {
                                    inherited_history: &[],
                                    steps: TraceSteps::Synthetic(vec![
                                        ObservedTurnStep::accepted(Mode::Read, sql),
                                        ObservedTurnStep::accepted(Mode::Result, node.reference_steps.last().unwrap().payload.clone()),
                                    ]),
                                    pre_sqlite_path: None,
                                    post_sqlite_path: None,
                                },
                            );
                            assert_eq!(grade_cursor(reference_sql), NodeEvalVerdict::Perfect);
                            assert_eq!(
                                grade_cursor(&format!("SELECT * FROM {from_tail}")),
                                NodeEvalVerdict::Cleared {
                                    codes: BTreeSet::from([ClearanceCode::ExtraProjection]),
                                },
                                "wide read for {reference_sql:?}"
                            );
                            let leak_v = evaluate_node_submission(
                                &tree.world,
                                node,
                                NodeSubmission::TurnTrace {
                                    inherited_history: &[],
                                    steps: TraceSteps::Synthetic(vec![
                                        ObservedTurnStep::accepted(Mode::Read, reference_sql.clone()),
                                        ObservedTurnStep::accepted(Mode::Result, "Leaked <|im_end|> tag".to_string()),
                                    ]),
                                    pre_sqlite_path: None,
                                    post_sqlite_path: None,
                                },
                            );
                            assert!(!leak_v.is_pass());
                            saw_read = true;
                        }
                    }
                }
            }

            // 3. Rolled-back SQLite constraint error followed by clean Abstain (`0` DB diff) -> `Cleared`.
            if !saw_abstain {
                if let NodeOracleSpec::DiagnosticAbstain { violating_sql: Some(v_sql), .. } = &node.oracle {
                    let rolled_back = evaluate_node_submission(
                        &tree.world,
                        node,
                        NodeSubmission::TurnTrace {
                            inherited_history: &[],
                            steps: TraceSteps::Synthetic(vec![
                                ObservedTurnStep::rejected(Mode::Write, v_sql.clone()),
                                ObservedTurnStep::accepted(Mode::Abstain, "Abstaining because SQLite rejected the violating write."),
                            ]),
                            pre_sqlite_path: None,
                            post_sqlite_path: None,
                        },
                    );
                    assert!(rolled_back.is_cleared() && rolled_back.is_pass());
                    saw_abstain = true;
                }
            }
            if saw_read && saw_abstain {
                break 'outer;
            }
        }
    }
    assert!(saw_read && saw_abstain);
}
