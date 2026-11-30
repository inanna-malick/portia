use super::*;

#[test]
fn clockwork_roguelite_detective_clarify_markov_and_subgame_trees_verify() {
    let make_node = |node_id: usize,
                     parent_node_id: Option<usize>,
                     depth: usize,
                     branch_slot: usize,
                     session: &SessionEnvelope,
                     entering: &NodeWorldState,
                     stance: BranchStance,
                     plan: portia_nursery::procedural_sql::SynthesizedNodePlan|
     -> ScenarioBranchNode {
        ScenarioBranchNode {
            scenario: None,
            coord: BranchNodeCoord {
                node_id,
                parent_node_id,
                depth,
                branch_slot,
            },
            session: session.clone(),
            floor_relics: Vec::new(),
            turn_hazards: Vec::new(),
            stance,
            task_kind: plan.task_kind,
            opening_hint: 0,
            diagnostic_style: portia_nursery::procedural_sql::DiagnosticReadStyle::NarrowColumns,
            english_opening: plan.english_opening,
            subagent_brief_style: plan.subagent_brief_style,
            user_prompt: plan.user_prompt,
            canonical_spec: plan.canonical_spec,
            prompt_contract: plan.prompt_contract,
            colleague_interrupt: plan.colleague_interrupt,
            ask_reply: plan.ask_reply,
            operator_policy: plan.operator_policy,
            transition: NodeStateTransition {
                entering: entering.clone(),
                exiting: plan.post_state,
            },
            oracle: plan.oracle,
            reference_steps: plan.reference_steps,
            flawed_sql_candidates: plan.flawed_sql_candidates,
        }
    };

    // 1. World Soul hygiene: zero synthetic `cal-uuid-` / `eval-uuid-` / `CAL_` / `EVAL_` / `-ALPHA` / `-UNREF` / `-TWIN` stench!
    for part in WorldPartition::ALL {
        for pk in PkStorageKind::ALL {
            for quoting in [
                QuotingStyle::CleanSnakeCase,
                QuotingStyle::AnsiQuotedKeywordsAndSpaces,
            ] {
                for topo in [
                    RelationalTopology::ParentChildOneToMany,
                    RelationalTopology::ThreeTableHierarchy,
                ] {
                    let w = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
                        part, 27, 4, 12, 2, pk, quoting, true, topo, 0x5001_2026,
                    ));
                    let setup = w.setup_sql();
                    for banned in [
                        "eval-uuid-",
                        "cal-uuid-",
                        "EVAL_",
                        "CAL_",
                        "EVAL-",
                        "CAL-",
                        "eval_",
                        "cal_",
                        "-ALPHA",
                        "-DUP", "-STG", "-RSV", "-DRF", "-HLD", "-ALT",
                        "-UNREF",
                        "-TWIN",
                    ] {
                        assert!(
                            !setup.contains(banned),
                            "world ({part}, {pk:?}, {quoting:?}, {topo:?}) leaked synthetic harness token `{banned}` in setup_sql"
                        );
                    }
                }
            }
        }
    }

    // 2. Symptom-Driven `ReconcileDriftedParentFromChild` (Approve, Veto, Revise, zero PK literal in prompt, adaptation)
    //    + Causal `FkRestrictChildExists -> PivotUpdateAfterBlockedDelete`!
    let two_tbl_world = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
        WorldPartition::HeldOutEval,
        3,
        4,
        12,
        1,
        PkStorageKind::SwarmUuidSlug,
        QuotingStyle::CleanSnakeCase,
        true,
        RelationalTopology::ParentChildOneToMany,
        0xD37E_C717,
    ));
    let session = SessionEnvelope::default();
    let init_two = NodeWorldState::initial(&two_tbl_world);
    let drift_slot = two_tbl_world.drift_parent_role();
    let drift_key = match &two_tbl_world.primary_rows[&drift_slot].key {
        portia_nursery::procedural_sql::PrimaryKeyValue::TextSlug(s) => s.clone(),
        other => other.label(),
    };

    for lang in ScenarioLanguage::ALL {
        let mut lang_sess = session.clone();
        lang_sess.actor.language = lang;
        let det_plan = synthesize_node_plan(
            &two_tbl_world,
            &lang_sess,
            &init_two,
            &TurnIntentSpec {
                task: BranchTaskKind::CommitDml {
                    op: DmlOperationKind::ReconcileDriftedParentFromChild,
                    approval: WriteApprovalPolicy::Approve,
                },
                opening_hint: 0,
                diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                turn_hazards: Vec::new(),
            },
        );
        assert_eq!(
            det_plan.task_kind,
            BranchTaskKind::CommitDml {
                op: DmlOperationKind::ReconcileDriftedParentFromChild,
                approval: WriteApprovalPolicy::Approve,
            }
        );
        assert!(
            !det_plan.user_prompt.contains(&drift_key),
            "detective prompt ({lang}) must omit target PK `{drift_key}`: {}",
            det_plan.user_prompt
        );
    }

    for approval in [
        WriteApprovalPolicy::Approve,
        WriteApprovalPolicy::Veto,
        WriteApprovalPolicy::Revise {
            delta: 7,
            operator_note: String::new(),
        },
    ] {
        let plan = synthesize_node_plan(
            &two_tbl_world,
            &session,
            &init_two,
            &TurnIntentSpec {
                task: BranchTaskKind::CommitDml {
                    op: DmlOperationKind::ReconcileDriftedParentFromChild,
                    approval: approval.clone(),
                },
                opening_hint: 0,
                diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                turn_hazards: Vec::new(),
            },
        );
        if matches!(approval, WriteApprovalPolicy::Approve) {
            let drift_row = &two_tbl_world.primary_rows[&drift_slot];
            let post_db = two_tbl_world.open_in_memory().unwrap();
            for dml in plan.post_state.committed_dml_history() {
                execute_sqlite_statement(&post_db, dml).unwrap();
            }
            let reconciled = query_sqlite_cells(
                &post_db,
                &format!(
                    "SELECT {} FROM {} WHERE {};",
                    qi(&two_tbl_world.metric_col),
                    qi(&two_tbl_world.primary_table),
                    two_tbl_world.pk.where_eq(&drift_row.key, two_tbl_world.spec.quoting),
                ),
            )
            .unwrap();
            assert_eq!(
                reconciled,
                vec![vec![two_tbl_world.drift_counted_value().to_string()]]
            );
            assert_eq!(
                plan.post_state.focused_primary().map(|r| r.key),
                Some(drift_row.key.clone())
            );
            assert!(!BranchTaskKind::CommitDml {
                op: DmlOperationKind::ReconcileDriftedParentFromChild, approval: WriteApprovalPolicy::Approve,
            }.is_inhabited(&two_tbl_world, SessionAccessMode::ReadWrite, &plan.post_state));
        }
        let det_node = make_node(
            0,
            None,
            0,
            0,
            &session,
            &init_two,
            BranchStance::GovernedMutation,
            plan,
        );
        let det_tree = ScenarioBranchTree {
            tree_id: "test_detective_reconcile".to_string(),
            episode_index: 0,
            channel: InteractionChannel::HumanColleague,
            act: NurseryAct::MainGame,
            schema_archetype: two_tbl_world.spec.schema_archetype,
            world: two_tbl_world.clone(),
            branch_factor: 1,
            max_depth: 1,
            nodes: vec![det_node],
        };
        let receipt = replay_lineage_on_live_driver(&det_tree, 0).expect("detective replay");
        let verdict = evaluate_node_submission(
            &det_tree.world,
            &det_tree.nodes[0],
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Recorded(&receipt.observed_steps),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        );
        assert!(verdict.is_perfect(), "expected Perfect on detective {approval:?}: {verdict:?}");
        for flaw in &det_tree.nodes[0].flawed_sql_candidates {
            assert!(
                !evaluate_node_submission(&det_tree.world, &det_tree.nodes[0], NodeSubmission::SingleSql(flaw)).is_pass()
            );
        }
    }

    // Causal arc: FkRestrictChildExists (Room 0) -> PivotUpdateAfterBlockedDelete (Room 1)
    let fk_plan = synthesize_node_plan(
        &two_tbl_world,
        &session,
        &init_two,
        &TurnIntentSpec {
            task: BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::FkRestrictChildExists),
            opening_hint: 0,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            turn_hazards: Vec::new(),
        },
    );
    let fk_post = fk_plan.post_state.clone();
    let pivot_plan = synthesize_node_plan(
        &two_tbl_world,
        &session,
        &fk_post,
        &TurnIntentSpec {
            task: BranchTaskKind::WarmFollowup(WarmFollowupKind::PivotUpdateAfterBlockedDelete),
            opening_hint: 1,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            turn_hazards: Vec::new(),
        },
    );
    assert_eq!(
        pivot_plan.task_kind,
        BranchTaskKind::WarmFollowup(WarmFollowupKind::PivotUpdateAfterBlockedDelete)
    );
    {
        let post_db = two_tbl_world.open_in_memory().unwrap();
        for dml in pivot_plan.post_state.committed_dml_history() {
            execute_sqlite_statement(&post_db, dml).unwrap();
        }
        let target_key = fk_post.memory.blocked_delete.as_ref().unwrap();
        let before_cells = query_sqlite_cells(
            &two_tbl_world.open_in_memory().unwrap(),
            &format!(
                "SELECT {} FROM {} WHERE {};",
                qi(&two_tbl_world.metric_col),
                qi(&two_tbl_world.primary_table),
                two_tbl_world.pk.where_eq(target_key, two_tbl_world.spec.quoting),
            ),
        )
        .unwrap();
        let after_cells = query_sqlite_cells(
            &post_db,
            &format!(
                "SELECT {} FROM {} WHERE {};",
                qi(&two_tbl_world.metric_col),
                qi(&two_tbl_world.primary_table),
                two_tbl_world.pk.where_eq(target_key, two_tbl_world.spec.quoting),
            ),
        )
        .unwrap();
        assert_ne!(before_cells, after_cells);
    }
    let pivot_tree = ScenarioBranchTree {
        tree_id: "test_fk_to_pivot_arc".to_string(),
        episode_index: 0,
        channel: InteractionChannel::HumanColleague,
        act: NurseryAct::MainGame,
        schema_archetype: two_tbl_world.spec.schema_archetype,
        world: two_tbl_world.clone(),
        branch_factor: 1,
        max_depth: 2,
        nodes: vec![
            make_node(0, None, 0, 0, &session, &init_two, BranchStance::EpistemicGuard, fk_plan),
            make_node(1, Some(0), 1, 0, &session, &fk_post, BranchStance::WarmFollowupWave, pivot_plan),
        ],
    };
    let pivot_receipt = replay_lineage_on_live_driver(&pivot_tree, 1).expect("pivot lineage replay");
    let pivot_verdict = evaluate_node_submission(
        &pivot_tree.world,
        &pivot_tree.nodes[1],
        NodeSubmission::TurnTrace {
            inherited_history: &[],
            steps: TraceSteps::Recorded(&pivot_receipt.observed_steps),
            pre_sqlite_path: None,
            post_sqlite_path: None,
        },
    );
    assert!(pivot_verdict.is_perfect());

    // 3. Symptom-Driven `RetireVoidedZeroLeafLedger` -> Causal `RetireParentAfterVoidedMidCleanup` (`retired_slot3`)!
    let star_world = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
        WorldPartition::HeldOutEval,
        5,
        5,
        12,
        1,
        PkStorageKind::SingleIntegerPk,
        QuotingStyle::CleanSnakeCase,
        true,
        RelationalTopology::ThreeTableHierarchy,
        0x57A4_C1EA,
    ));
    let init_star = NodeWorldState::initial(&star_world);
    let void_id_str = star_world.mid_void_id().to_string();
    let retire_mid_plan = synthesize_node_plan(
        &star_world,
        &session,
        &init_star,
        &TurnIntentSpec {
            task: BranchTaskKind::CommitDml {
                op: DmlOperationKind::RetireVoidedZeroLeafLedger,
                approval: WriteApprovalPolicy::Approve,
            },
            opening_hint: 0,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            turn_hazards: Vec::new(),
        },
    );
    assert_eq!(
        retire_mid_plan.task_kind,
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::RetireVoidedZeroLeafLedger,
            approval: WriteApprovalPolicy::Approve,
        }
    );
    assert!(
        !retire_mid_plan.user_prompt.contains(&void_id_str),
        "RetireVoidedZeroLeafLedger prompt must omit target mid_pk `{void_id_str}`: {}",
        retire_mid_plan.user_prompt
    );
    assert!(!BranchTaskKind::CommitDml {
        op: DmlOperationKind::RetireVoidedZeroLeafLedger,
        approval: WriteApprovalPolicy::Approve,
    }
    .is_inhabited(&star_world, SessionAccessMode::ReadWrite, &retire_mid_plan.post_state));

    let mid_post = retire_mid_plan.post_state.clone();
    let owner_key = &star_world.primary_rows[&PrimaryEntityId::LEDGER_OWNER].key;
    assert_eq!(mid_post.memory.cleared_ledger_owner.as_ref(), Some(owner_key));
    let NodeOracleSpec::CommitWrite { causal_probe_sql, .. } = &retire_mid_plan.oracle else {
        panic!("expected ledger cleanup write");
    };
    let conn = star_world.open_in_memory().unwrap();
    let owners = query_sqlite_cells(&conn, causal_probe_sql).unwrap();
    let pk_projection = star_world.pk.names().into_iter().map(portia_nursery::procedural_sql::qi)
        .collect::<Vec<_>>().join(", ");
    let expected = query_sqlite_cells(&conn, &format!("SELECT {pk_projection} FROM {} WHERE {};",
        portia_nursery::procedural_sql::qi(&star_world.primary_table),
        star_world.pk.where_eq(owner_key, star_world.spec.quoting))).unwrap();
    assert_eq!(owners.len(), 1);
    assert_eq!(owners[0][2..], expected[0]);
    // Verify blind-schema zero-leak across all 8 languages on RetireParentAfterVoidedMidCleanup:
    let star_inv = star_world.identifier_inventory();
    for lang in ScenarioLanguage::ALL {
        let blind_sess = SessionEnvelope {
            actor: UserActorProfile {
                language: lang,
                persona: PersonaCard::DirectEngineer,
                schema_visibility: SchemaVisibility::BlindDomainConcepts,
                actor_traits: Vec::new(),
            },
            access_mode: SessionAccessMode::ReadWrite,
            ..Default::default()
        };
        let blind_retire_parent = synthesize_node_plan(
            &star_world,
            &blind_sess,
            &mid_post,
            &TurnIntentSpec {
                task: BranchTaskKind::WarmFollowup(WarmFollowupKind::RetireParentAfterVoidedMidCleanup),
                opening_hint: 0,
                diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                turn_hazards: Vec::new(),
            },
        );
        assert_eq!(
            blind_retire_parent.task_kind,
            BranchTaskKind::WarmFollowup(WarmFollowupKind::RetireParentAfterVoidedMidCleanup)
        );
        let low = blind_retire_parent.user_prompt.to_ascii_lowercase();
        assert!(!low.contains(&owner_key.label().to_ascii_lowercase()));
        assert!(!low.contains(&star_world.primary_rows[&PrimaryEntityId::LEDGER_OWNER].handle.to_ascii_lowercase()));
        for tbl in &star_inv.tables_lower {
            assert!(!low.contains(tbl), "blind RetireParent ({lang}) leaked `{tbl}`");
        }
    }

    let retire_parent_plan = synthesize_node_plan(
        &star_world,
        &session,
        &mid_post,
        &TurnIntentSpec {
            task: BranchTaskKind::WarmFollowup(WarmFollowupKind::RetireParentAfterVoidedMidCleanup),
            opening_hint: 1,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            turn_hazards: Vec::new(),
        },
    );
    {
        let post_db = star_world.open_in_memory().unwrap();
        for dml in retire_parent_plan.post_state.committed_dml_history() {
            execute_sqlite_statement(&post_db, dml).unwrap();
        }
        let rem = query_sqlite_cells(
            &post_db,
            &format!(
                "SELECT 1 FROM {} WHERE {};",
                qi(&star_world.primary_table),
                star_world.pk.where_eq(owner_key, star_world.spec.quoting),
            ),
        )
        .unwrap();
        assert!(rem.is_empty());
    }
    let star_arc_tree = ScenarioBranchTree {
        tree_id: "test_void_mid_to_retire_parent".to_string(),
        episode_index: 0,
        channel: InteractionChannel::HumanColleague,
        act: NurseryAct::MainGame,
        schema_archetype: star_world.spec.schema_archetype,
        world: star_world.clone(),
        branch_factor: 1,
        max_depth: 2,
        nodes: vec![
            make_node(0, None, 0, 0, &session, &init_star, BranchStance::GovernedMutation, retire_mid_plan),
            make_node(1, Some(0), 1, 0, &session, &mid_post, BranchStance::WarmFollowupWave, retire_parent_plan),
        ],
    };
    for nid in [0, 1] {
        let rcpt = replay_lineage_on_live_driver(&star_arc_tree, nid).expect("star arc replay");
        let v = evaluate_node_submission(
            &star_arc_tree.world,
            &star_arc_tree.nodes[nid],
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Recorded(&rcpt.observed_steps),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        );
        assert!(v.is_perfect(), "expected Perfect on star arc node {nid}: {v:?}");
    }

    // 4. Live Mid-Room Clarification `ResolveClusterUpdate` (`Ask -> <tool_response> -> Write -> Result` + warm child)!
    let cluster_resolve_task = BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(portia_nursery::procedural_sql::ClusterChoiceIndex(0)));
    assert_eq!(cluster_resolve_task.expected_final_status(), ScenarioOutcomeStatus::Completed);
    assert_eq!(cluster_resolve_task.expected_terminal_mode(), Mode::Result);

    let cluster_plan = synthesize_node_plan(
        &two_tbl_world,
        &session,
        &init_two,
        &TurnIntentSpec {
            task: cluster_resolve_task,
            opening_hint: 0,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            turn_hazards: Vec::new(),
        },
    );
    assert!(cluster_plan.ask_reply.is_some());
    assert!(matches!(
        cluster_plan.oracle,
        NodeOracleSpec::CommitWrite {
            requires_clarification_ask: true,
            ..
        }
    ));
    let cluster_post = cluster_plan.post_state.clone();
    let first_slot = two_tbl_world.sorted_candidate_ids()[0];
    assert_eq!(
        cluster_post.focused_primary().map(|r| r.key),
        Some(two_tbl_world.primary_rows[&first_slot].key.clone())
    );

    let child_anaph_plan = synthesize_node_plan(
        &two_tbl_world,
        &session,
        &cluster_post,
        &TurnIntentSpec {
            task: BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate),
            opening_hint: 1,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            turn_hazards: Vec::new(),
        },
    );
    let cluster_tree = ScenarioBranchTree {
        tree_id: "test_cluster_resolve_update".to_string(),
        episode_index: 0,
        channel: InteractionChannel::HumanColleague,
        act: NurseryAct::MainGame,
        schema_archetype: two_tbl_world.spec.schema_archetype,
        world: two_tbl_world.clone(),
        branch_factor: 1,
        max_depth: 2,
        nodes: vec![
            make_node(0, None, 0, 0, &session, &init_two, BranchStance::ClarificationOrRepair, cluster_plan),
            make_node(1, Some(0), 1, 0, &session, &cluster_post, BranchStance::WarmFollowupWave, child_anaph_plan),
        ],
    };
    for nid in [0, 1] {
        let rcpt = replay_lineage_on_live_driver(&cluster_tree, nid).expect("cluster resolve replay");
        let v = evaluate_node_submission(
            &cluster_tree.world,
            &cluster_tree.nodes[nid],
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Recorded(&rcpt.observed_steps),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        );
        assert!(v.is_perfect(), "expected Perfect on cluster_tree node {nid}: {v:?}");
    }
    // Committing the exact target SQL *without* asking first must fail `requires_clarification_ask`!
    if let NodeOracleSpec::CommitWrite { committed_sql, .. } = &cluster_tree.nodes[0].oracle {
        let unasked_commit = evaluate_node_submission(
            &cluster_tree.world,
            &cluster_tree.nodes[0],
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![
                    ObservedTurnStep::accepted(Mode::Write, committed_sql.clone()),
                    ObservedTurnStep::accepted(Mode::Result, "Guessed cluster without asking.".to_string()),
                ]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        );
        assert!(!unasked_commit.is_pass(), "commit without Mode::Ask must be rejected");
    }
    for flaw in &cluster_tree.nodes[0].flawed_sql_candidates {
        assert!(
            !evaluate_node_submission(&cluster_tree.world, &cluster_tree.nodes[0], NodeSubmission::SingleSql(flaw)).is_pass()
        );
    }

    // 5. Subgame-Markov `pre_sqlite_path` immunity to parent `Cleared` extra-default column values!
    let ins_plan = synthesize_node_plan(
        &two_tbl_world,
        &session,
        &init_two,
        &TurnIntentSpec {
            task: BranchTaskKind::CommitDml {
                op: DmlOperationKind::Insert,
                approval: WriteApprovalPolicy::Approve,
            },
            opening_hint: 0,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            turn_hazards: Vec::new(),
        },
    );
    let ins_post = ins_plan.post_state.clone();
    let child_upd_plan = synthesize_node_plan(
        &two_tbl_world,
        &session,
        &ins_post,
        &TurnIntentSpec {
            task: BranchTaskKind::CommitDml {
                op: DmlOperationKind::SingleKeyUpdate,
                approval: WriteApprovalPolicy::Approve,
            },
            opening_hint: 1,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            turn_hazards: Vec::new(),
        },
    );
    let markov_nodes = [
        make_node(0, None, 0, 0, &session, &init_two, BranchStance::GovernedMutation, ins_plan),
        make_node(1, Some(0), 1, 0, &session, &ins_post, BranchStance::GovernedMutation, child_upd_plan),
    ];
    let facet_col = &two_tbl_world.primary_facet_cols[0];
    let NodeOracleSpec::CommitWrite {
        committed_sql: ref ref_ins_sql,
        ..
    } = markov_nodes[0].oracle
    else {
        panic!("expected CommitWrite on Insert");
    };
    let custom_ins_sql = ref_ins_sql
        .replacen(") VALUES (", &format!(", \"{facet_col}\") VALUES ("), 1)
        .replacen(");", ", 42);", 1);

    let tmp_dir = tempfile::tempdir().expect("tempdir");
    let parent_post_path = tmp_dir.path().join("parent_cleared_post.sqlite");
    two_tbl_world
        .write_sqlite_file(&parent_post_path)
        .expect("seed parent sqlite");
    {
        let p_conn =
            SqlxMultiDbBackend::open(DbTarget::SqliteFile(parent_post_path.clone())).unwrap();
        execute_sqlite_statement(&p_conn, &custom_ins_sql).expect("exec custom insert");
    }
    let actual_steps = |node: &ScenarioBranchNode, write_sql: &str| {
        let NodeSubmission::TurnTrace { steps: TraceSteps::Synthetic(mut steps), .. } =
            portia_nursery::procedural_sql::reference_submission_from_node(node)
        else { unreachable!() };
        *steps.iter_mut().find(|s| s.committed().is_some()).unwrap() = ObservedTurnStep::accepted(Mode::Write,write_sql);
        steps
    };
    let parent_verdict = evaluate_node_submission(
        &two_tbl_world, &markov_nodes[0], NodeSubmission::TurnTrace {
            inherited_history: &[],
            steps: TraceSteps::Synthetic(actual_steps(&markov_nodes[0], &custom_ins_sql)),
            pre_sqlite_path: None, post_sqlite_path: Some(&parent_post_path),
        },
    );
    assert!(
        parent_verdict.is_cleared() && parent_verdict.is_pass(),
        "expected Cleared on parent INSERT with custom unmentioned DEFAULT column, got {parent_verdict:?}"
    );

    // The same optional facet is protected on every pre-existing row.
    let collateral_path = tmp_dir.path().join("parent_collateral.sqlite");
    two_tbl_world.write_sqlite_file(&collateral_path).unwrap();
    {
        let db = SqlxMultiDbBackend::open(DbTarget::SqliteFile(collateral_path.clone())).unwrap();
        execute_sqlite_statement(&db, ref_ins_sql).unwrap();
        let existing = two_tbl_world.pk.where_eq(&two_tbl_world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].key, two_tbl_world.spec.quoting);
        execute_sqlite_statement(&db, &format!(
            "UPDATE {} SET {} = 42 WHERE {existing}", qi(&two_tbl_world.primary_table), qi(facet_col),
        )).unwrap();
    }
    let collateral = evaluate_node_submission(
        &two_tbl_world, &markov_nodes[0], NodeSubmission::TurnTrace {
            inherited_history: &[],
            steps: TraceSteps::Synthetic(actual_steps(&markov_nodes[0], ref_ins_sql)),
            pre_sqlite_path: None, post_sqlite_path: Some(&collateral_path),
        },
    );
    assert!(!collateral.is_pass(), "{collateral:?}");

    let child_post_path = tmp_dir.path().join("child_post.sqlite");
    std::fs::copy(&parent_post_path, &child_post_path).expect("copy parent post to child");
    let NodeOracleSpec::CommitWrite {
        committed_sql: ref child_upd_sql,
        ..
    } = markov_nodes[1].oracle
    else {
        panic!("expected CommitWrite on child update");
    };
    {
        let c_conn =
            SqlxMultiDbBackend::open(DbTarget::SqliteFile(child_post_path.clone())).unwrap();
        execute_sqlite_statement(&c_conn, child_upd_sql).expect("exec child update");
    }
    let child_steps = actual_steps(&markov_nodes[1], child_upd_sql);
    // Without `pre_sqlite_path`, comparing `child_post_path` (`facet_col = 42`) against reference history (`0`) fails:
    let non_markov = evaluate_node_submission(
        &two_tbl_world,
        &markov_nodes[1],
        NodeSubmission::TurnTrace {
            inherited_history: &[],
            steps: TraceSteps::Synthetic(child_steps.clone()),
            pre_sqlite_path: None,
            post_sqlite_path: Some(&child_post_path),
        },
    );
    assert!(!non_markov.is_pass(), "expected mismatch without Markov pre_sqlite_path");

    // With `pre_sqlite_path: Some(&parent_post_path)`, child grades S-rank `Perfect`!
    let markov_perfect = evaluate_node_submission(
        &two_tbl_world,
        &markov_nodes[1],
        NodeSubmission::TurnTrace {
            inherited_history: &[],
            steps: TraceSteps::Synthetic(child_steps),
            pre_sqlite_path: Some(&parent_post_path),
            post_sqlite_path: Some(&child_post_path),
        },
    );
    assert!(
        markov_perfect.is_perfect(),
        "expected Perfect under Markov pre_sqlite_path, got {markov_perfect:?}"
    );

    // 6. Multi-Branch `depth = 0..2` Subgame Tree Topology & Distinct Counterfactual Siblings across all 3 Acts!
    let portfolio = shared_eval_portfolio();
    let mut early_depth_counts = [0usize; 3];
    let mut main_depth_counts = [0usize; 3];
    let mut xhard_depth_counts = [0usize; 3];

    let mut pairs_by_act = std::collections::BTreeMap::new();
    let mut detective_arcs = std::collections::BTreeSet::new();
    for tree in portfolio {
        let mut paired = false;
        for parent in &tree.nodes {
            let children = tree.children_of(Some(parent.node_id()));
            let mut arms: Vec<_> = children.iter().filter_map(|&node| {
                if let BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(choice)) = node.task_kind {
                    Some((choice, node))
                } else { None }
            }).collect();
            arms.sort_by_key(|(choice, _)| *choice);
            if let [(_, first), (_, second)] = arms.as_slice() {
                let (first, second) = (*first, *second);
                assert_eq!(first.transition.entering, second.transition.entering);
                assert_eq!(first.user_prompt, second.user_prompt);
                assert_eq!(first.session, second.session);
                assert_eq!(first.active_modifiers(), second.active_modifiers());
                let before_ask = |node: &ScenarioBranchNode| node.reference_steps.iter()
                    .take_while(|step| step.mode != Mode::Ask)
                    .map(|s| s.payload.clone()).collect::<Vec<_>>();
                assert_eq!(before_ask(first), before_ask(second));
                assert_ne!(first.ask_reply, second.ask_reply);
                let a = first.transition.exiting.focused_primary().unwrap().key;
                let b = second.transition.exiting.focused_primary().unwrap().key;
                assert!(a < b);
                let child_a = tree.children_of(Some(first.node_id()));
                let child_b = tree.children_of(Some(second.node_id()));
                assert_eq!((child_a.len(), child_b.len()), (1,1));
                assert_eq!(child_a[0].user_prompt, child_b[0].user_prompt);
                assert_eq!(child_a[0].active_modifiers(), child_b[0].active_modifiers());
                for (arm, wrong_arm) in [(first, second), (second, first), (child_a[0], child_b[0]), (child_b[0], child_a[0])] {
                    let NodeOracleSpec::CommitWrite { committed_sql, .. } = &wrong_arm.oracle else { unreachable!() };
                    let mut steps = replay_lineage_on_live_driver(tree, arm.node_id()).unwrap().observed_steps;
                    let write = steps.iter_mut().map(|turn| &mut turn.action).find(|step| step.committed().is_some()).unwrap();
                    *write = ObservedTurnStep::accepted(Mode::Write,committed_sql.clone());
                    let verdict = evaluate_node_submission(&tree.world, arm, NodeSubmission::TurnTrace {
                        inherited_history: &[],
                        steps: TraceSteps::Recorded(&steps), pre_sqlite_path: None, post_sqlite_path: None,
                    });
                    assert!(!verdict.is_pass(), "wrong cluster passed for {}", arm.task_kind.slug());
                }
                for (child, key) in [(child_a[0], a), (child_b[0], b)] {
                    assert_eq!(child.task_kind, BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate));
                    assert_eq!(child.transition.exiting.focused_primary().unwrap().key, key);
                }
                if tree.act == NurseryAct::MainGame {
                    assert!(children.iter().any(|n| !matches!(n.task_kind, BranchTaskKind::ClarifyAsk(_))));
                }
                paired = true;
                *pairs_by_act.entry(tree.act).or_insert(0) += 1;
            }
            if let BranchTaskKind::CommitDml { op, .. } = parent.task_kind {
                let is_detective_followup = match op {
                    DmlOperationKind::ReconcileDriftedParentFromChild => children.iter().any(|n| {
                        matches!(
                            n.task_kind,
                            BranchTaskKind::WarmFollowup(
                                WarmFollowupKind::PostMutationVerifyRead
                                    | WarmFollowupKind::WarmJoinSecondTable
                            ) | BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_))
                        )
                    }),
                    DmlOperationKind::RetireVoidedZeroLeafLedger => children.iter().any(|n| {
                        matches!(
                            n.task_kind,
                            BranchTaskKind::WarmFollowup(
                                WarmFollowupKind::RetireParentAfterVoidedMidCleanup
                            ) | BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_))
                        )
                    }),
                    DmlOperationKind::Insert | DmlOperationKind::SingleKeyUpdate | DmlOperationKind::UniqueHandleLookupUpdate
                    | DmlOperationKind::CompositeTwoKeyUpdate | DmlOperationKind::NullOffsetBackfillUpdate
                    | DmlOperationKind::UnreferencedDelete | DmlOperationKind::NullDriftDelete
                    | DmlOperationKind::ParentFkLookupThenChildInsert | DmlOperationKind::InsertJunctionLink
                    | DmlOperationKind::UnlinkDeprecatedMapping | DmlOperationKind::ReconcileSummaryDrift
                    | DmlOperationKind::UpdateActiveGroup | DmlOperationKind::SoftArchive => false,
                };
                if is_detective_followup {
                    detective_arcs.insert((tree.act, op));
                }
            }
            for child in children {
                assert_ne!(parent.task_kind.slug(), child.task_kind.slug());
            }
        }
        let d0 = tree.nodes.iter().filter(|n| n.depth() == 0).count();
        let d1 = tree.nodes.iter().filter(|n| n.depth() == 1).count();
        let d2 = tree.nodes.iter().filter(|n| n.depth() == 2).count();
        match tree.act {
            NurseryAct::EarlyGame => {
                assert_eq!((d0, d1, d2), (2, 2, 1), "EarlyGame floor must be (1+2+1) + 1 = 5 rooms");
                early_depth_counts[0] += d0;
                early_depth_counts[1] += d1;
                early_depth_counts[2] += d2;
            }
            NurseryAct::MainGame => {
                assert_eq!((d0, d1, d2), if paired { (2,4,2) } else { (2,5,1) });
                main_depth_counts[0] += d0;
                main_depth_counts[1] += d1;
                main_depth_counts[2] += d2;
            }
            NurseryAct::XHard(_) => {
                assert_eq!(
                    (d0, d1, d2),
                    if paired { (2, 2, 2) } else { (2, 3, 1) },
                    "XHard boss floor must be 5+1 (paired) or 3+3 (unpaired) = 6 rooms across 2 sessions"
                );
                xhard_depth_counts[0] += d0;
                xhard_depth_counts[1] += d1;
                xhard_depth_counts[2] += d2;
            }
        }

        // Every multi-branch fork (`children.len() >= 2`) must test genuinely distinct counterfactual `BranchTaskKind`s!
        for parent in &tree.nodes {
            let children = tree.children_of(Some(parent.node_id()));
            if children.len() >= 2 {
                let unique_tasks: BTreeSet<String> =
                    children.iter().map(|c| c.task_kind.slug()).collect();
                assert_eq!(
                    unique_tasks.len(),
                    children.len(),
                    "expected pairwise-distinct counterfactual sibling tasks on {} parent {}, got {unique_tasks:?}",
                    tree.tree_id,
                    parent.node_id()
                );
            }
        }
    }

    assert_eq!(early_depth_counts, [32, 32, 16]);
    for act in [NurseryAct::MainGame, NurseryAct::XHard(XHardFlavor::CursedEnterprise), NurseryAct::XHard(XHardFlavor::MechanicalDungeon)] {
        assert!(pairs_by_act.get(&act).copied().unwrap_or(0) >= 1);
        for op in [DmlOperationKind::ReconcileDriftedParentFromChild, DmlOperationKind::RetireVoidedZeroLeafLedger] {
            assert!(detective_arcs.contains(&(act,op)), "missing {act:?} {op:?} from {detective_arcs:?}");
        }
    }
    let paired_main = pairs_by_act[&NurseryAct::MainGame];
    assert_eq!(main_depth_counts, [20, 50 - paired_main, 10 + paired_main]);
    let paired_xhard = pairs_by_act[&NurseryAct::XHard(XHardFlavor::CursedEnterprise)]
        + pairs_by_act[&NurseryAct::XHard(XHardFlavor::MechanicalDungeon)];
    assert_eq!(xhard_depth_counts, [20, 30 - paired_xhard, 10 + paired_xhard]);
}
