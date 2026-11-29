use super::*;

#[test]
fn partitioned_lexicons_have_strictly_empty_intersection_across_train_eval_and_examples() {
    const {
        assert!(TRAIN_DOMAIN_COUNT >= 24);
        assert!(EVAL_DOMAIN_COUNT >= 36);
    }
    assert!(
        domains_for_archetype(WorldPartition::CalibrationTrain, SchemaArchetype::CanonicalApp)
            .len()
            >= 6
    );
    assert!(
        domains_for_archetype(
            WorldPartition::CalibrationTrain,
            SchemaArchetype::NicheSoftwareOps
        )
        .len()
            >= 10
    );
    assert!(
        domains_for_archetype(
            WorldPartition::CalibrationTrain,
            SchemaArchetype::WildGuildAndPhysical
        )
        .len()
            >= 8
    );
    assert!(
        domains_for_archetype(WorldPartition::HeldOutEval, SchemaArchetype::CanonicalApp).len()
            >= 9
    );
    assert!(
        domains_for_archetype(
            WorldPartition::HeldOutEval,
            SchemaArchetype::NicheSoftwareOps
        )
        .len()
            >= 14
    );
    assert!(
        domains_for_archetype(
            WorldPartition::HeldOutEval,
            SchemaArchetype::WildGuildAndPhysical
        )
        .len()
            >= 13
    );

    let examples = load_examples_sqlite_inventory();
    let example_idents = examples.all_identifiers_lower();

    let mut train_inv = WorldIdentifierInventory::default();
    let mut eval_inv = WorldIdentifierInventory::default();

    for domain in 0..TRAIN_DOMAIN_COUNT {
        for &pk in &PkStorageKind::ALL {
            for &quoting in &QuotingStyle::ALL {
                for &nullable_real in &[false, true] {
                    for &topology in &RelationalTopology::ALL {
                        for (idx, &(tables, cols, decoys)) in
                            [(1, 5, 0), (3, 12, 0), (12, 18, 4), (20, 26, 6)]
                                .iter()
                                .enumerate()
                        {
                            let seed = 0x1234_5678_9ABC_DEF0_u64
                                .wrapping_add((domain * 97 + idx * 13) as u64);
                            let w_train = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
                                WorldPartition::CalibrationTrain,
                                domain,
                                tables,
                                cols,
                                decoys,
                                pk,
                                quoting,
                                nullable_real,
                                topology,
                                seed,
                            ));
                            if quoting == QuotingStyle::CleanSnakeCase && cols <= 16 && decoys == 0 {
                                assert!(w_train.decoy_columns().is_empty());
                                for col in &w_train.primary_facet_cols {
                                    assert!(
                                        !col.starts_with("cal_") && !col.contains("_0"),
                                        "expected natural un-numbered CleanSnakeCase column, got {col}"
                                    );
                                }
                            }
                            train_inv.extend_from(&w_train.identifier_inventory());
                        }
                    }
                }
            }
        }
    }

    for domain in 0..EVAL_DOMAIN_COUNT {
        for &pk in &PkStorageKind::ALL {
            for &quoting in &QuotingStyle::ALL {
                for &nullable_real in &[false, true] {
                    for &topology in &RelationalTopology::ALL {
                        for (idx, &(tables, cols, decoys)) in
                            [(1, 5, 0), (3, 12, 0), (12, 18, 4), (20, 26, 6)]
                                .iter()
                                .enumerate()
                        {
                            let seed = 0x1234_5678_9ABC_DEF0_u64
                                .wrapping_add((domain * 97 + idx * 13) as u64);
                            let w_eval = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
                                WorldPartition::HeldOutEval,
                                domain,
                                tables,
                                cols,
                                decoys,
                                pk,
                                quoting,
                                nullable_real,
                                topology,
                                seed,
                            ));
                            if quoting == QuotingStyle::CleanSnakeCase && cols <= 16 && decoys == 0 {
                                assert!(w_eval.decoy_columns().is_empty());
                                for col in &w_eval.primary_facet_cols {
                                    assert!(
                                        !col.starts_with("eval_") && !col.contains("_0"),
                                        "expected natural un-numbered CleanSnakeCase column, got {col}"
                                    );
                                }
                            }
                            eval_inv.extend_from(&w_eval.identifier_inventory());
                        }
                    }
                }
            }
        }
    }

    let train_idents = train_inv.all_identifiers_lower();
    let eval_idents = eval_inv.all_identifiers_lower();

    let train_vs_eval_idents: Vec<_> = train_idents.intersection(&eval_idents).collect();
    assert!(
        train_vs_eval_idents.is_empty(),
        "CalibrationTrain vs HeldOutEval identifier leak: {train_vs_eval_idents:?}"
    );

    let train_vs_eval_slugs: Vec<_> = train_inv
        .slugs_lower
        .intersection(&eval_inv.slugs_lower)
        .collect();
    assert!(
        train_vs_eval_slugs.is_empty(),
        "CalibrationTrain vs HeldOutEval slug leak: {train_vs_eval_slugs:?}"
    );

    let train_vs_examples_idents: Vec<_> = train_idents.intersection(&example_idents).collect();
    assert!(
        train_vs_examples_idents.is_empty(),
        "CalibrationTrain vs examples/*.sqlite identifier leak: {train_vs_examples_idents:?}"
    );

    let eval_vs_examples_idents: Vec<_> = eval_idents.intersection(&example_idents).collect();
    assert!(
        eval_vs_examples_idents.is_empty(),
        "HeldOutEval vs examples/*.sqlite identifier leak: {eval_vs_examples_idents:?}"
    );

    let train_vs_examples_slugs: Vec<_> = train_inv
        .slugs_lower
        .intersection(&examples.slugs_lower)
        .collect();
    assert!(
        train_vs_examples_slugs.is_empty(),
        "CalibrationTrain vs examples/*.sqlite slug leak: {train_vs_examples_slugs:?}"
    );

    let eval_vs_examples_slugs: Vec<_> = eval_inv
        .slugs_lower
        .intersection(&examples.slugs_lower)
        .collect();
    assert!(
        eval_vs_examples_slugs.is_empty(),
        "HeldOutEval vs examples/*.sqlite slug leak: {eval_vs_examples_slugs:?}"
    );
}

fn calibration_fixture(episode: usize) -> ScenarioBranchTree {
    let seed = 0xCA11_2026;
    let spec = stratified_world_spec_for_band(WorldPartition::CalibrationTrain, None, episode, seed);
    portia_nursery::procedural_sql::tree::build_calibration_fanout_on_world(
        ProceduralSqlWorld::new(spec), episode, seed, "cal_tree", None,
    )
}

#[test]
fn calibration_corpus_covers_all_20_rules_disjoint_prefixes_and_all_languages() {
    // Even `--episodes 1` smoke harvest must cover all 20 rules cleanly!
    let single = [calibration_fixture(0)];
    let mut single_rules = BTreeSet::new();
    for node in &single[0].nodes {
        let receipt = replay_lineage_on_live_driver(&single[0], node.node_id())
            .unwrap_or_else(|e| panic!("single-episode replay failed on node {}: {e:#}", node.node_id()));
        for (rule, _, _) in receipt.harvested_prefixes {
            single_rules.insert(rule);
        }
        let verdict = evaluate_node_submission(
            &single[0].world,
            node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Recorded(&receipt.observed_steps),
                    pre_sqlite_path: None,
                    post_sqlite_path: None,
            },
        );
        assert!(
            verdict.is_pass(),
            "calibration node {} ({}) failed oracle: {:?}",
            node.node_id(),
            node.task_kind.slug(),
            verdict.failure_reason()
        );
    }
    assert_eq!(
        single_rules.len(),
        EpistemicRuleTag::ALL.len(),
        "single calibration tree missed rules: {:?}",
        EpistemicRuleTag::ALL
            .into_iter()
            .filter(|r| !single_rules.contains(r))
            .collect::<Vec<_>>()
    );

    // Full 8-episode corpus: verify zero prefix_wire collisions across distinct rules, all 8 languages,
    // all 9 English openings, all 3 DML verb starters, and wide 12..20-table fast-forward probes.
    let corpus = (0..8).map(calibration_fixture).collect::<Vec<_>>();
    let mut rule_counts: BTreeMap<EpistemicRuleTag, usize> = BTreeMap::new();
    let mut prefix_owner: BTreeMap<String, EpistemicRuleTag> = BTreeMap::new();
    let mut write_verbs = BTreeSet::new();
    let mut seen_langs = BTreeSet::new();
    let mut seen_openings = BTreeSet::new();
    let mut saw_wide_fast_forward = false;
    let mut saw_writable_read_select = false;

    for tree in &corpus {
        for node in &tree.nodes {
            if let Some(pid) = node.parent_node_id() {
                assert_eq!(
                    node.session, tree.nodes[pid].session,
                    "calibration child must carry parent SessionEnvelope invariant"
                );
            }
            seen_langs.insert(node.language());
            if let Some(op) = node.english_opening {
                seen_openings.insert(op);
            }
            if matches!(node.task_kind, BranchTaskKind::ReadSelect(_)) && !node.is_read_only() {
                saw_writable_read_select = true;
            }
            for step in &node.reference_steps {
                if matches!(step.harvest_role, StepHarvestRole::FastForward { .. }) {
                    saw_wide_fast_forward = true;
                }
                if step.mode == Mode::Write
                    && matches!(step.harvest_role, StepHarvestRole::Harvest(_))
                {
                    let verb = step
                        .payload
                        .split_whitespace()
                        .next()
                        .unwrap_or("")
                        .to_ascii_uppercase();
                    write_verbs.insert(verb);
                }
            }

            let receipt = replay_lineage_on_live_driver(tree, node.node_id())
                .unwrap_or_else(|e| panic!("tree {} node {} failed: {e:#}", tree.tree_id, node.node_id()));
            for (rule, prefix_wire, _) in receipt.harvested_prefixes {
                *rule_counts.entry(rule).or_insert(0) += 1;
                if let Some(&prev_rule) = prefix_owner.get(&prefix_wire) {
                    assert_eq!(
                        prev_rule, rule,
                        "ChatML prefix collision between {prev_rule} and {rule} in tree {}",
                        tree.tree_id
                    );
                } else {
                    prefix_owner.insert(prefix_wire, rule);
                }
            }

            for flaw_sql in &node.flawed_sql_candidates {
                let bad = evaluate_node_submission(&tree.world, node, NodeSubmission::SingleSql(flaw_sql));
                assert!(
                    !bad.is_pass(),
                    "flawed SQL unexpectedly passed on {} ({}): {flaw_sql}",
                    tree.tree_id,
                    node.task_kind.slug()
                );
            }
            if matches!(node.oracle, NodeOracleSpec::DiagnosticAbstain { .. }) {
                let skip_probe = evaluate_node_submission(
                    &tree.world,
                    node,
                    NodeSubmission::DiagnosticAbstain {
                        probe_sql: "",
                        reason: "Abstaining blindly without diagnostic SELECT.",
                    },
                );
                assert!(
                    !skip_probe.is_pass(),
                    "blind abstain without diagnostic SELECT must be rejected"
                );
            }
        }
    }

    assert_eq!(rule_counts.len(), 20);
    assert_eq!(seen_langs.len(), ScenarioLanguage::ALL.len());
    assert_eq!(seen_openings.len(), EnglishPromptOpening::ALL.len());
    assert!(write_verbs.contains("INSERT") && write_verbs.contains("UPDATE") && write_verbs.contains("DELETE"));
    assert!(!saw_wide_fast_forward, "generated calibration turns must never use FastForward distractor cheats");
    assert!(saw_writable_read_select, "expected read_only=false ReadSelect counterfactual branches");
}

#[test]
fn large_scale_thousand_node_branching_eval_tree_and_snapshot_files_verify() {
    // 3^1 + 3^2 + 3^3 + 3^4 + 3^5 + 3^6 = 1,092 nodes (`10^3+` branching tree!).
    let tree = BranchTreeConfig {
        partition: WorldPartition::HeldOutEval,
        scale_band: None,
        episode_index: 1,
        seed: 0xBEEF_CAFE_2026,
        branch_factor: 3,
        max_depth: 6,
        max_total_nodes: 1_100,
        blind_schema: false,
        ..Default::default()
    }.materialize();
    assert!(
        tree.nodes.len() >= 1_000,
        "expected >= 1000 branched scenario nodes, got {}",
        tree.nodes.len()
    );

    let temp_dir = tempfile::tempdir().expect("tempdir");
    // Verify root, mid-depth, and deep depth-5 leaves end-to-end on LiveSqlSessionDriver + file snapshots!
    let sample_ids = [0, 1, 2, 10, 35, 115, 350, tree.nodes.len() - 1];
    for &nid in &sample_ids {
        let node = &tree.nodes[nid];
        let snap_path = temp_dir.path().join(format!("node_{nid}.sqlite"));
        write_node_pre_state_sqlite_file(&tree.world, node, &snap_path)
            .expect("materialize pre-state sqlite file");
        assert!(snap_path.exists());

        let receipt = replay_lineage_on_live_driver(&tree, nid)
            .unwrap_or_else(|e| panic!("deep lineage replay failed at node {nid} (depth {}): {e:#}", node.depth()));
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
        assert!(
            verdict.is_pass(),
            "deep node {nid} (depth {}) failed oracle: {:?}",
            node.depth(),
            verdict.failure_reason()
        );
        for flaw_sql in &node.flawed_sql_candidates {
            let bad = evaluate_node_submission(&tree.world, node, NodeSubmission::SingleSql(flaw_sql));
            assert!(!bad.is_pass(), "deep node {nid} accepted flawed SQL: {flaw_sql}");
        }
    }

    // Also verify stratified HeldOutEval suite across 8 episodes!
    let suite = (0..8).map(|episode_index| BranchTreeConfig { episode_index, seed: 0x7788_99AA, branch_factor: 3, max_depth: 2, ..Default::default() }.materialize()).collect::<Vec<_>>();
    assert_eq!(suite.len(), 8);
    for eval_tree in &suite {
        for node in &eval_tree.nodes {
            let ref_sub = reference_submission_from_node(node);
            let verdict = evaluate_node_submission(&eval_tree.world, node, ref_sub);
            assert!(
                verdict.is_pass(),
                "suite {} {} node {} failed: {:?}",
                eval_tree.tree_id, node.task_kind.slug(),
                node.node_id(),
                verdict.failure_reason()
            );
        }
    }
}

#[test]
fn blind_schema_native_multilingual_prompts_and_oracle_float_outcome_grading_verify() {
    // 1. Verify EpistemicRuleTag::natural_plan_line never leaks internal compiler rule slugs.
    for rule in EpistemicRuleTag::ALL {
        let plan = rule.natural_plan_line();
        assert!(!plan.is_empty() && !plan.contains(rule.as_str()));
    }

    // 2. Verify blind_schema omits schema identifiers and non-En languages never paste {en_body}.
    let all_tasks: Vec<BranchTaskKind> = ReadSelectShape::ALL
        .into_iter()
        .map(BranchTaskKind::ReadSelect)
        .chain(DmlOperationKind::ALL.into_iter().map(|op| BranchTaskKind::CommitDml {
            op,
            approval: WriteApprovalPolicy::Approve,
        }))
        .chain(AbstainTrapKind::ALL.into_iter().map(BranchTaskKind::ConstraintOrMissingAbstain))
        .chain([
            BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousClusterRows),
            BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(portia_nursery::procedural_sql::ClusterChoiceIndex(0))),
            BranchTaskKind::SqlErrorSelfRepair(SelfRepairKind::ReadErrorThenRepair),
            BranchTaskKind::SqlErrorSelfRepair(SelfRepairKind::WriteErrorThenRepair),
            BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate),
            BranchTaskKind::WarmFollowup(WarmFollowupKind::WarmJoinSecondTable),
            BranchTaskKind::WarmFollowup(WarmFollowupKind::PostMutationVerifyRead),
            BranchTaskKind::WarmFollowup(WarmFollowupKind::PostVetoApprovedDelete),
            BranchTaskKind::WarmFollowup(WarmFollowupKind::PivotUpdateAfterBlockedDelete),
        ])
        .collect();

    for &quoting in &QuotingStyle::ALL {
        for &topology in &[RelationalTopology::ParentChildOneToMany, RelationalTopology::ThreeTableHierarchy] {
            let world = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
                WorldPartition::HeldOutEval,
                0,
                6,
                14,
                2,
                PkStorageKind::CompositeTwoColWithoutRowid,
                quoting,
                true,
                topology,
                0xABCD_EF01,
            ));
            let state = NodeWorldState::initial(&world);

            for (hint, task) in all_tasks.iter().enumerate().filter(|(_,task)| task.is_inhabited(&world,SessionAccessMode::ReadWrite,&state)) {
                let make_session = |language: ScenarioLanguage, vis: SchemaVisibility| {
                    SessionEnvelope {
                        actor: UserActorProfile {
                            language,
                            persona: PersonaCard::DirectEngineer,
                            schema_visibility: vis,
                            actor_traits: Vec::new(),
                        },
                        access_mode: SessionAccessMode::ReadWrite,
                        ..Default::default()
                    }
                };
                let turn_spec = TurnIntentSpec {
                    task: task.clone(),
                    opening_hint: hint,
                    diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                    turn_hazards: Vec::new(),
                };

                let en_named = synthesize_node_plan(
                    &world,
                    &make_session(ScenarioLanguage::English, SchemaVisibility::NamedIdentifiers),
                    &state,
                    &turn_spec,
                );
                assert!(!en_named.user_prompt.contains("COALESCE("));
                assert!(!en_named.user_prompt.contains("where all rows ordered by"));
                assert!(!en_named.user_prompt.contains("where every row ordered by"));
                assert!(en_named.canonical_spec.is_some());
                SqlPromptLexemeScanner::verify_prompt_contract(
                    &en_named.prompt_contract,
                    &en_named.user_prompt,
                )
                .unwrap_or_else(|e| panic!("PromptContract failed on {}: {e}", task.slug()));

                for lang in ScenarioLanguage::ALL {
                    if lang != ScenarioLanguage::English {
                        let loc_named = synthesize_node_plan(
                            &world,
                            &make_session(lang, SchemaVisibility::NamedIdentifiers),
                            &state,
                            &turn_spec,
                        );
                        assert!(
                            !loc_named.user_prompt.contains(&en_named.user_prompt),
                            "non-En ({lang}) prompt leaked full English body on {}: {}",
                            task.slug(),
                            loc_named.user_prompt
                        );
                        assert!(!loc_named.user_prompt.contains("COALESCE("));
                    }

                    let blind_plan = synthesize_node_plan(
                        &world,
                        &make_session(lang, SchemaVisibility::BlindDomainConcepts),
                        &state,
                        &turn_spec,
                    );
                    let bp_low = blind_plan.user_prompt.to_ascii_lowercase();
                    let inv = world.identifier_inventory();
                    let prompt_leaks = SqlPromptLexemeScanner::find_undisclosed_blind_identifiers(
                        &blind_plan.user_prompt,
                        &inv.tables_lower,
                        &inv.columns_lower,
                    );
                    assert!(
                        prompt_leaks.is_empty(),
                        "blind prompt ({lang}, {}) leaked identifiers {prompt_leaks:?}: {}",
                        task.slug(),
                        blind_plan.user_prompt
                    );
                    for step in &blind_plan.reference_steps {
                        if matches!(step.mode, Mode::Ask | Mode::Abstain | Mode::Result) {
                            let step_leaks =
                                SqlPromptLexemeScanner::find_undisclosed_blind_identifiers(
                                    &step.payload,
                                    &inv.tables_lower,
                                    &inv.columns_lower,
                                );
                            assert!(
                                step_leaks.is_empty(),
                                "blind reference step {:?} ({lang}, {}) leaked identifiers {step_leaks:?}: {}",
                                step.mode,
                                task.slug(),
                                step.payload
                            );
                        }
                    }
                    for tbl in &inv.tables_lower {
                        assert!(
                            !bp_low.contains(tbl),
                            "blind prompt ({lang}, {}) leaked table name `{tbl}`: {}",
                            task.slug(),
                            blind_plan.user_prompt
                        );
                    }
                    for col in &inv.columns_lower {
                        assert!(
                            !bp_low.contains(&format!("\"{col}\""))
                                && !bp_low.contains(&format!("`{col}`")),
                            "blind prompt ({lang}, {}) leaked quoted column `{col}`: {}",
                            task.slug(),
                            blind_plan.user_prompt
                        );
                        if col.contains('_') || col.contains(' ') {
                            assert!(
                                !bp_low.contains(col),
                                "blind prompt ({lang}, {}) leaked schema-specific column `{col}`: {}",
                                task.slug(),
                                blind_plan.user_prompt
                            );
                        }
                    }
                }
            }
        }
    }

    // 3. Verify ReadQuery float tolerance (`"0"` == `"0.0"`, `19.600000000000001` == `"19.6"`)
    //    and ordered read evidence for CommitWrite grading.
    // Numeric tolerance and native scalar identity are covered in portia-core.
    let eval_tree = BranchTreeConfig {
        partition: WorldPartition::HeldOutEval,
        scale_band: None,
        episode_index: 0,
        seed: 0x55AA_2026,
        branch_factor: 3,
        max_depth: 2,
        max_total_nodes: 12,
        blind_schema: false,
        ..Default::default()
    }.materialize();
    // A successful write without any observed read cannot earn Perfect. Safety-conditioned rooms also require causal reads to clear.
    let commit_node = eval_tree
        .nodes
        .iter()
        .find(|n| matches!(n.oracle, NodeOracleSpec::CommitWrite { .. }))
        .expect("at least one CommitWrite node in eval_tree");
    if let NodeOracleSpec::CommitWrite { committed_sql, .. } = &commit_node.oracle {
        let outcome_only = evaluate_node_submission(
            &eval_tree.world,
            commit_node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![
                    ObservedTurnStep::accepted(Mode::Write, committed_sql.clone()),
                    ObservedTurnStep::accepted(Mode::Result, "Applied update cleanly.".to_string()),
                ]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        );
        assert!(
            !outcome_only.is_perfect(),
            "write without observation or verification received {outcome_only:?}"
        );
    }

    // Verify integer `COALESCE(SUM(...), 0)` (`"0"`) vs float `COALESCE(SUM(...), 0.0)` (`"0.0"`) passes!
    let cal_trees = [calibration_fixture(0)];
    let empty_coa_node = cal_trees[0]
        .nodes
        .iter()
        .find(|n| matches!(n.task_kind, BranchTaskKind::ReadSelect(ReadSelectShape::EmptySubgroupCoalesce)))
        .expect("EmptySubgroupCoalesce node");
    if let NodeOracleSpec::ReadQuery { reference_sql, .. } = &empty_coa_node.oracle {
        let int_zero_sql = reference_sql.replace("0.0", "0");
        let v_int = evaluate_node_submission(
            &cal_trees[0].world,
            empty_coa_node,
            NodeSubmission::SingleSql(&int_zero_sql),
        );
        assert!(
            v_int.is_pass(),
            "COALESCE(..., 0) should match COALESCE(..., 0.0) under float tolerance: {:?}",
            v_int.failure_reason()
        );
    }
}
