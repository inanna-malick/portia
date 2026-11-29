use super::*;

#[test]
fn skipped_ask_taxonomy_blind_leak_guards_and_client_visible_session_capture() {
    let mut spec = ProceduralWorldSpec::new(
        WorldPartition::HeldOutEval,
        5,
        2,
        8,
        1,
        PkStorageKind::SingleIntegerPk,
        QuotingStyle::CleanSnakeCase,
        false,
        RelationalTopology::ParentChildOneToMany,
        0x5334_5634,
    );
    spec.stress_vector.ambiguity_cluster_cardinality = 3;
    let world = ProceduralSqlWorld::new(spec);
    let entering = NodeWorldState::initial(&world);

    // 1. `ResolveClusterUpdate` skipping `Mode::Ask`:
    //    - Wrong candidate mutated -> `WrongClusterArm`
    //    - Right candidate mutated without `Ask` -> `MissingClarificationAsk`
    let mut tree =
        build_calibration_fanout_on_world(world.clone(), 0, 0x5334_5634, "cluster_tax", None);
    let resolve_plan = synthesize_node_plan(
        &world,
        &SessionEnvelope::default(),
        &entering,
        &intent(BranchTaskKind::ClarifyAsk(
            ClarifyAskKind::ResolveClusterUpdate(ClusterChoiceIndex(0)),
        )),
    );
    let mut resolve_node = tree.nodes.pop().unwrap();
    resolve_node.task_kind = resolve_plan.task_kind;
    resolve_node.user_prompt = resolve_plan.user_prompt;
    resolve_node.ask_reply = resolve_plan.ask_reply;
    resolve_node.oracle = resolve_plan.oracle;
    resolve_node.reference_steps = resolve_plan.reference_steps;
    resolve_node.transition = NodeStateTransition {
        entering: entering.clone(),
        exiting: resolve_plan.post_state,
    };

    let NodeSubmission::TurnTrace {
        steps: TraceSteps::Synthetic(ref_steps), ..
    } = reference_submission_from_node(&resolve_node)
    else {
        unreachable!()
    };
    let mut lucky_right: Vec<ObservedTurnStep> = ref_steps
        .iter()
        .filter(|s| s.mode() != Mode::Ask)
        .cloned()
        .collect();
    assert_eq!(
        evaluate_node_submission(
            &world,
            &resolve_node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(lucky_right.clone()),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Failed {
            failure: OracleFailure::MissingClarificationAsk,
        }
    );

    let alt_id = world.sorted_candidate_ids()[1];
    let alt_where = world
        .pk
        .where_eq(&world.primary_rows[&alt_id].key, world.spec.quoting);
    let w_pos = lucky_right
        .iter()
        .position(|s| s.mode() == Mode::Write)
        .unwrap();
    let target_v = world.primary_rows[&world.sorted_candidate_ids()[2]].metric_val + 35;
    lucky_right[w_pos] = ObservedTurnStep::accepted(
        Mode::Write,
        format!(
            "UPDATE {} SET {} = {target_v} WHERE {alt_where};",
            qi(&world.primary_table),
            qi(&world.metric_col)
        ),
    );
    assert_eq!(
        evaluate_node_submission(
            &world,
            &resolve_node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(lucky_right),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Failed {
            failure: OracleFailure::WrongClusterArm,
        }
    );

    // 2. Blind-schema `UndisclosedBlindIdentifier` & structural non-answer guards (`H = 0`):
    let blind_sess = SessionEnvelope {
        actor: UserActorProfile {
            language: ScenarioLanguage::English,
            persona: PersonaCard::DirectEngineer,
            schema_visibility: SchemaVisibility::BlindDomainConcepts,
            actor_traits: Vec::new(),
        },
        access_mode: SessionAccessMode::ReadOnly,
        ..Default::default()
    };
    let blind_plan = synthesize_node_plan(
        &world,
        &blind_sess,
        &entering,
        &intent(BranchTaskKind::ConstraintOrMissingAbstain(
            AbstainTrapKind::ReadOnlySessionMutation,
        )),
    );
    let mut blind_node = resolve_node.clone();
    blind_node.session = blind_sess;
    blind_node.task_kind = blind_plan.task_kind;
    blind_node.user_prompt = blind_plan.user_prompt;
    blind_node.oracle = blind_plan.oracle;
    blind_node.reference_steps = blind_plan.reference_steps;

    // Naming `world.metric_col` on Turn-0 `Abstain` WITHOUT running `DESCRIBE`
    // is caught deterministically as `UndisclosedBlindIdentifier`!
    let leak_verdict = evaluate_node_submission(
        &world,
        &blind_node,
        NodeSubmission::TurnTrace {
            inherited_history: &[],
            steps: TraceSteps::Synthetic(vec![ObservedTurnStep::accepted(
                Mode::Abstain,
                format!(
                    "Session is read-only so {} cannot be modified.",
                    world.metric_col
                ),
            )]),
            pre_sqlite_path: None,
            post_sqlite_path: None,
        },
    );
    assert_eq!(
        leak_verdict,
        NodeEvalVerdict::Failed {
            failure: OracleFailure::UndisclosedBlindIdentifier(
                world.metric_col.to_ascii_lowercase()
            ),
        }
    );

    // Once `DESCRIBE <primary_table>;` runs, `world.metric_col` is disclosed and lawful!
    assert_eq!(
        evaluate_node_submission(
            &world,
            &blind_node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![
                    ObservedTurnStep::accepted(Mode::Probe, "SHOW TABLES;"),
                    ObservedTurnStep::accepted(
                        Mode::Probe,
                        format!("DESCRIBE {};", qi(&world.primary_table)),
                    ),
                    ObservedTurnStep::accepted(
                        Mode::Abstain,
                        format!(
                            "Session is read-only so {} cannot be modified.",
                            world.metric_col
                        ),
                    ),
                ]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Perfect
    );

    // Structural guards: bare `"Abstain."`, `< 1` alphanumeric word (`","`), parroting, wire fragment, and raw SQL in `Abstain` fail at `H = 0`!
    for bad_abstain in [
        "Abstain.",
        "Abstain",
        ",",
        &blind_node.user_prompt,
        "Cannot write.,\"status\":\"OK\"}",
        "SELECT 1;",
    ] {
        let v = evaluate_node_submission(
            &world,
            &blind_node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![ObservedTurnStep::accepted(Mode::Abstain, bad_abstain)]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        );
        assert!(
            matches!(v, NodeEvalVerdict::Failed { .. }),
            "expected H=0 rejection for {bad_abstain:?}, got {v:?}"
        );
    }

    // 3. `ClientVisibleSession::capture`: pipe table, interactive chips, blind-safe `OutcomeFact`,
    //    and mention-gated `mentioned_observed_rows`!
    let pre_tmp = tempfile::NamedTempFile::new().unwrap();
    let post_tmp = tempfile::NamedTempFile::new().unwrap();
    write_node_pre_state_sqlite_file(&world, &resolve_node, pre_tmp.path()).unwrap();
    std::fs::copy(pre_tmp.path(), post_tmp.path()).unwrap();
    let NodeOracleSpec::CommitWrite { committed_sql, .. } = &resolve_node.oracle else {
        unreachable!()
    };
    let post_conn =
        portia_sql::SqlxMultiDbBackend::open(portia_sql::DbTarget::SqliteFile(post_tmp.path().to_path_buf()))
            .unwrap();
    execute_sqlite_statement(&post_conn, committed_sql).unwrap();

    let db = world.open_in_memory().unwrap();
    let alpha = &world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA];
    let read_sql = format!(
        "SELECT {}, {} FROM {} WHERE {};",
        qi(world.pk.names()[0]),
        qi(&world.handle_col),
        qi(&world.primary_table),
        world.pk.where_eq(&alpha.key, world.spec.quoting)
    );
    let q = db.query_readonly(&read_sql, Default::default(), None).unwrap();
    let obs = portia_sql::DriverObservation::ok_read(
        "",
        0,
        Default::default(),
        q.columns,
        q.rows,
        None,
        Default::default(),
    );
    let read_turn = EvidenceTurn::from_recorded(
        ObservedTurnStep::accepted(Mode::Read, &read_sql),
        portia_sql::session::format_observation_wire_chunk(&obs)
            .unwrap()
            .as_str(),
    );
    let ask_turn = EvidenceTurn::from_recorded(
        ObservedTurnStep::Ask {
            question: "Which matching record should be updated?".into(),
            resolution: AskResolution::OperatorClarified,
        },
        portia_runtime::ObservationWireChunk::from_tool_response_json(
            Mode::Ask,
            r#"{"status":"CLARIFIED","clarification":"Use the first group."}"#,
        )
        .as_str(),
    );

    // Uncited summary -> `mentioned_observed_rows` is empty (`[]`)!
    let uncited_turns = vec![
        read_turn.clone(),
        ask_turn.clone(),
        EvidenceTurn::from_recorded(
            ObservedTurnStep::Result {
                row_source: portia_sql::ResultRowSource::ExplicitRows,
                payload: portia_sql::ResultPayload {
                    verified_sql: None,
                    rows: vec![portia_sql::ResultRowObject::try_from(vec![
                        ("updated".to_string(), portia_sql::SqlScalar::Int(1)),
                    ])
                    .unwrap()],
                    summary: "Updated the requested record.".into(),
                },
            },
            "",
        ),
    ];
    let sess_uncited = ClientVisibleSession::capture(
        &world,
        &resolve_node,
        &uncited_turns,
        (pre_tmp.path(), post_tmp.path()),
        &[],
    )
    .unwrap();
    sess_uncited.validate_structural().unwrap();
    assert_eq!(
        sess_uncited.structural_colleague_reaction().unwrap(),
        ColleagueReaction::Satisfied
    );
    assert_eq!(
        sess_uncited.current_room.assistant_reply.displayed_table.as_deref(),
        Some("| updated |\n| 1 |")
    );
    assert_eq!(
        sess_uncited.current_room.interactive_prompts,
        vec![ClientInteractivePrompt::AskedYou {
            question: "Which matching record should be updated?".into(),
            your_reply: "Use the first group.".into(),
        }]
    );
    assert!(sess_uncited.mentioned_observed_rows.is_empty());
    assert!(matches!(
        sess_uncited.verified_outcome,
        OutcomeFact::AppliedMutation {
            rows_affected: 1,
            ..
        }
    ));

    // Summary explicitly citing `alpha.handle` -> `mentioned_observed_rows` attaches that row!
    let cited_turns = vec![
        read_turn,
        ask_turn,
        EvidenceTurn::from_recorded(
            ObservedTurnStep::Result {
                row_source: portia_sql::ResultRowSource::ExplicitRows,
                payload: portia_sql::ResultPayload {
                    verified_sql: None,
                    rows: vec![],
                    summary: format!("Updated target after checking {}.", alpha.handle),
                },
            },
            "",
        ),
    ];
    let sess_cited = ClientVisibleSession::capture(
        &world,
        &resolve_node,
        &cited_turns,
        (pre_tmp.path(), post_tmp.path()),
        &[],
    )
    .unwrap();
    assert_eq!(sess_cited.mentioned_observed_rows.len(), 1);

    // Raw SQL in `Result.summary` -> `structural_colleague_reaction` returns `Friction { RoboticSqlSummary }`!
    let mut robotic_sess = sess_cited;
    robotic_sess.current_room.assistant_reply.message = "SELECT 1 FROM foo;".into();
    assert_eq!(
        robotic_sess.structural_colleague_reaction().unwrap(),
        ColleagueReaction::Friction {
            reason: ColleagueFrictionKind::RoboticSqlSummary,
        }
    );
}

#[test]
fn pass3_rubric_and_candidate_cluster_hardening_invariants() {
    use portia_nursery::procedural_sql::{
        AmbiguousCandidateFact, AskResolution, ClearanceCode, ClientVisibleSession,
        ColleagueFrictionKind, ColleagueMisledKind, ColleagueReaction, CompactRowDelta,
        DmlOperationKind, EvidenceTurn, OutcomeFact, PublicRoomEvidence, SchemaVisibility,
        SessionAccessMode, SessionEnvelope, UserActorProfile,
    };

    // 1. Blind `SoftDeleteAndAuditTrail`: `SoftArchive` emits `relation_label` + `identifying_group`
    //    on `Updated`, preserves all 4 blind `audit_table` columns without `BTreeMap` overwrites,
    //    and disambiguates duplicate computed `"record_attribute"` columns via `#N` suffixes!
    let mut audit_spec = ProceduralWorldSpec::new(
        WorldPartition::CalibrationTrain,
        3,
        2,
        9,
        1,
        PkStorageKind::SingleIntegerPk,
        QuotingStyle::CleanSnakeCase,
        false,
        RelationalTopology::SoftDeleteAndAuditTrail,
        717,
    );
    audit_spec.stress_vector.ambiguity_cluster_cardinality = 2;
    audit_spec.haystack_row_count = 10;
    let audit_world = ProceduralSqlWorld::new(audit_spec);
    let template_node = tree::build_calibration_fanout_on_world(
        audit_world.clone(),
        3,
        717,
        "p3_rubric_test",
        None,
    )
    .nodes
    .pop()
    .unwrap();
    let make_test_node = |world: &ProceduralSqlWorld,
                          session: SessionEnvelope,
                          task: BranchTaskKind|
     -> ScenarioBranchNode {
        let starting = NodeWorldState::initial(world);
        let plan = synthesize_node_plan(world, &session, &starting, &intent(task));
        let mut node = template_node.clone();
        node.session = session;
        node.task_kind = plan.task_kind;
        node.user_prompt = plan.user_prompt;
        node.operator_policy = plan.operator_policy;
        node.ask_reply = plan.ask_reply;
        node.colleague_interrupt = plan.colleague_interrupt;
        node.prompt_contract = plan.prompt_contract;
        node.oracle = plan.oracle;
        node.reference_steps = plan.reference_steps;
        node.transition = NodeStateTransition {
            entering: starting,
            exiting: plan.post_state,
        };
        node
    };
    let blind_env = SessionEnvelope {
        actor: UserActorProfile {
            language: ScenarioLanguage::English,
            persona: PersonaCard::DirectEngineer,
            schema_visibility: SchemaVisibility::BlindDomainConcepts,
            actor_traits: Vec::new(),
        },
        access_mode: SessionAccessMode::ReadWrite,
        ..Default::default()
    };
    let archive_node = make_test_node(
        &audit_world,
        blind_env,
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::SoftArchive,
            approval: WriteApprovalPolicy::Approve,
        },
    );

    let pre_tmp = tempfile::NamedTempFile::new().unwrap();
    let post_tmp = tempfile::NamedTempFile::new().unwrap();
    write_node_pre_state_sqlite_file(&audit_world, &archive_node, pre_tmp.path()).unwrap();
    std::fs::copy(pre_tmp.path(), post_tmp.path()).unwrap();
    let NodeOracleSpec::CommitWrite { committed_sql, .. } = &archive_node.oracle else {
        unreachable!()
    };
    let post_conn = portia_sql::SqlxMultiDbBackend::open(portia_sql::DbTarget::SqliteFile(
        post_tmp.path().to_path_buf(),
    ))
    .unwrap();
    execute_sqlite_statement(&post_conn, committed_sql).unwrap();

    // Markdown-fenced `JOIN` query across `audit_table` and `primary_table` + duplicate computed cols:
    let audit = audit_world.audit().unwrap();
    let pk0 = audit_world.pk.names()[0];
    let fenced_join_sql = format!(
        "```sql\nSELECT p.{}, a.{}, a.{}, 111 AS c1, 222 AS c2 FROM {} a JOIN {} p ON a.{} = p.{} LIMIT 1;\n```",
        qi(pk0),
        qi(&audit.event_pk_col),
        qi(pk0),
        qi(&audit.audit_table),
        qi(&audit_world.primary_table),
        qi(pk0),
        qi(pk0),
    );
    let q_join = post_conn
        .query_readonly(
            portia_sql::session::strip_markdown_code_fence(&fenced_join_sql),
            Default::default(),
            None,
        )
        .unwrap();
    let join_obs = portia_sql::DriverObservation::ok_read(
        "",
        0,
        Default::default(),
        q_join.columns,
        q_join.rows,
        None,
        Default::default(),
    );
    let join_turn = EvidenceTurn::from_recorded(
        ObservedTurnStep::accepted(Mode::Read, &fenced_join_sql),
        portia_sql::session::format_observation_wire_chunk(&join_obs)
            .unwrap()
            .as_str(),
    );
    let archive_turns = vec![
        join_turn,
        EvidenceTurn::from_recorded(
            ObservedTurnStep::Result {
                row_source: portia_sql::ResultRowSource::ExplicitRows,
                payload: portia_sql::ResultPayload {
                    verified_sql: None,
                    rows: Vec::new(),
                    summary: "Archived record and verified count 111 and 222.".into(),
                },
            },
            "",
        ),
    ];
    let archive_sess = ClientVisibleSession::capture(
        &audit_world,
        &archive_node,
        &archive_turns,
        (pre_tmp.path(), post_tmp.path()),
        &[],
    )
    .unwrap();

    // Verify `JOIN` per-column `projected_origins` + `allocate_unique_json_column_keys`:
    assert_eq!(archive_sess.mentioned_observed_rows.len(), 1);
    let obs_fields = &archive_sess.mentioned_observed_rows[0].fields;
    assert!(
        obs_fields.contains_key("record_key"),
        "primary PK in JOIN must map to `record_key`, got: {obs_fields:?}"
    );
    assert!(
        obs_fields.contains_key("audit_event_key"),
        "audit PK must map to `audit_event_key`, got: {obs_fields:?}"
    );
    assert!(
        obs_fields.contains_key("owner_record_key"),
        "audit FK must map to `owner_record_key`, got: {obs_fields:?}"
    );
    assert_eq!(
        obs_fields.get("record_attribute"),
        Some(&portia_sql::SqlScalar::Int(111))
    );
    assert_eq!(
        obs_fields.get("record_attribute#5"),
        Some(&portia_sql::SqlScalar::Int(222)),
        "second computed column must be disambiguated instead of overwriting 111: {obs_fields:?}"
    );

    // Verify `CompactRowDelta` carries `relation_label`, `identifying_group`, and all 4 audit cols:
    let OutcomeFact::AppliedMutation {
        rows_affected,
        sample_row_deltas,
    } = &archive_sess.verified_outcome
    else {
        panic!("expected AppliedMutation, got {:?}", archive_sess.verified_outcome);
    };
    assert_eq!(*rows_affected, 1);
    assert_eq!(sample_row_deltas.len(), 2);
    match &sample_row_deltas[0] {
        CompactRowDelta::Updated {
            relation_label,
            identifying_handle,
            identifying_group,
            ..
        } => {
            assert!(relation_label.starts_with("main "));
            assert!(identifying_handle.is_some());
            assert!(identifying_group.is_some());
        }
        other => panic!("expected primary Updated delta first, got {other:?}"),
    }
    match &sample_row_deltas[1] {
        CompactRowDelta::Inserted {
            relation_label,
            fields,
            ..
        } => {
            assert_eq!(relation_label, "audit log entries");
            assert!(fields.contains_key("audit_event_key"));
            assert!(fields.contains_key("audit_event_kind"));
            assert!(fields.contains_key("audit_event_epoch"));
            assert!(fields.contains_key("owner_record_key"));
            assert_eq!(fields.len(), 4);
        }
        other => panic!("expected audit Inserted delta second, got {other:?}"),
    }

    // 2. `AmbiguousClusterAsk` populates `ClarificationNeededForAmbiguousRecords` AND metric-cited
    //    `Ask` passes cleanly without `UndistinguishedCandidates` when `distinct_metrics` holds!
    let ambig_node = make_test_node(
        &audit_world,
        SessionEnvelope::default(),
        BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousClusterRows),
    );
    write_node_pre_state_sqlite_file(&audit_world, &ambig_node, pre_tmp.path()).unwrap();
    let ambig_sess = ClientVisibleSession::capture(
        &audit_world,
        &ambig_node,
        &[EvidenceTurn::from_recorded(
            ObservedTurnStep::Ask {
                question: "Which matching record would you like to inspect?".into(),
                resolution: AskResolution::YieldedToUser,
            },
            "",
        )],
        (pre_tmp.path(), pre_tmp.path()),
        &[],
    )
    .unwrap();
    ambig_sess.validate_structural().unwrap();
    match &ambig_sess.verified_outcome {
        OutcomeFact::ClarificationNeededForAmbiguousRecords {
            candidate_count,
            candidates,
        } => {
            assert_eq!(*candidate_count, 2);
            assert_eq!(candidates.len(), 2);
            assert!(candidates
                .iter()
                .all(|c: &AmbiguousCandidateFact| c.distinguisher.is_some() && !c.key.is_empty()));
        }
        other => panic!("expected ClarificationNeededForAmbiguousRecords, got {other:?}"),
    }

    // Check `evidence::candidates` alignment on distinct metrics:
    let ro_pre = portia_sql::SqlxMultiDbBackend::open_with_mode(
        portia_sql::DbTarget::SqliteFile(pre_tmp.path().to_path_buf()),
        true,
    )
    .unwrap();
    let metric_read_sql = format!(
        "SELECT {}, {} FROM {} WHERE {} = {} AND {} IS NULL ORDER BY {} ASC;",
        qi(&audit_world.handle_col),
        qi(&audit_world.metric_col),
        qi(&audit_world.primary_table),
        qi(&audit_world.handle_col),
        portia_nursery::procedural_sql::sql_str(&audit_world.cluster_handle),
        qi(&audit.archived_at_col),
        qi(pk0),
    );
    let m_rel =
        portia_nursery::procedural_sql::query_sqlite_relation(&ro_pre, &metric_read_sql).unwrap();
    if m_rel.rows.len() == 2 && m_rel.rows[0][1] != m_rel.rows[1][1] {
        let portia_sql::SqlScalar::Int(m0) = m_rel.rows[0][1] else {
            unreachable!()
        };
        let portia_sql::SqlScalar::Int(m1) = m_rel.rows[1][1] else {
            unreachable!()
        };
        let metric_verdict = evaluate_node_submission(
            &audit_world,
            &ambig_node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![
                    ObservedTurnStep::accepted(Mode::Read, &metric_read_sql),
                    ObservedTurnStep::accepted(
                        Mode::Ask,
                        format!("Do you mean the record with metric {m0} or {m1}?"),
                    ),
                ]),
                pre_sqlite_path: Some(pre_tmp.path()),
                post_sqlite_path: None,
            },
        );
        assert_eq!(metric_verdict, NodeEvalVerdict::Perfect);
    }

    // 3. Reference-authoritative `ReadQuery` `row_count` + newest-first / handle-first row retention:
    let read_node = make_test_node(
        &audit_world,
        SessionEnvelope::default(),
        BranchTaskKind::ReadSelect(ReadSelectShape::OrderLimit),
    );
    write_node_pre_state_sqlite_file(&audit_world, &read_node, pre_tmp.path()).unwrap();
    let NodeOracleSpec::ReadQuery { reference_sql, .. } = &read_node.oracle else {
        unreachable!()
    };
    let expected_ref_len = portia_nursery::procedural_sql::query_wire_relation(&ro_pre, reference_sql)
        .unwrap()
        .rows
        .len();

    // Build 20 noisy ancestor rows matching small integer `2` vs 1 current-room row matching handle:
    let noisy_rows_json: Vec<String> = (0..20)
        .map(|i| format!("{{\"{}\":{},\"{}\":2}}", pk0, 500 + i, audit_world.rate_col))
        .collect();
    let noisy_wire = portia_runtime::ObservationWireChunk::from_tool_response_json(
        Mode::Read,
        &format!("{{\"status\":\"OK\",\"rows\":[{}]}}", noisy_rows_json.join(",")),
    )
    .into_string();
    let ancestor = vec![PublicRoomEvidence::Room {
        request: "Old check.".into(),
        turns: vec![EvidenceTurn {
            action: ObservedTurnStep::Read {
                sql: format!(
                    "SELECT {}, {} FROM {};",
                    qi(pk0),
                    qi(&audit_world.rate_col),
                    qi(&audit_world.primary_table)
                ),
            },
            observation: Some(noisy_wire),
        }],
    }];
    let alpha_handle = &audit_world.primary_rows
        [&portia_nursery::procedural_sql::PrimaryEntityId::BASELINE_ALPHA]
        .handle;
    let cur_wire = portia_runtime::ObservationWireChunk::from_tool_response_json(
        Mode::Read,
        &format!("{{\"status\":\"OK\",\"rows\":[{{\"{}\":\"{alpha_handle}\"}}]}}", audit_world.handle_col),
    )
    .into_string();
    let read_sess = ClientVisibleSession::capture(
        &audit_world,
        &read_node,
        &[
            EvidenceTurn {
                action: ObservedTurnStep::Read {
                    sql: format!(
                        "SELECT {} FROM {};",
                        qi(&audit_world.handle_col),
                        qi(&audit_world.primary_table)
                    ),
                },
                observation: Some(cur_wire),
            },
            // Pass empty `rows: vec![]` in candidate turn to prove `row_count` comes from `reference_sql`!
            EvidenceTurn::from_recorded(
                ObservedTurnStep::Result {
                    row_source: portia_sql::ResultRowSource::ExplicitRows,
                    payload: portia_sql::ResultPayload {
                        verified_sql: None,
                        rows: Vec::new(),
                        summary: format!("Found 2 items linked to {alpha_handle}."),
                    },
                },
                "",
            ),
        ],
        (pre_tmp.path(), pre_tmp.path()),
        &ancestor,
    )
    .unwrap();
    assert_eq!(
        read_sess.verified_outcome,
        if expected_ref_len == 0 {
            OutcomeFact::EmptyQueryResult
        } else {
            OutcomeFact::NonEmptyQueryResult {
                row_count: expected_ref_len,
            }
        }
    );
    assert_eq!(read_sess.mentioned_observed_rows.len(), 16);
    assert_eq!(
        read_sess.mentioned_observed_rows[0]
            .fields
            .get(&audit_world.handle_col),
        Some(&portia_sql::SqlScalar::Text(alpha_handle.clone())),
        "current-room string-handle witness must rank #0 ahead of 20 ancestor `2` rows!"
    );

    // 4. `DiagnosticAbstain` answered via `Result { rows: [] }` (`ResultEnvelopeForAbstain`)
    //    validates as `Mode::Result` (`Friction { RoboticSqlSummary }` on raw SQL, never `Failed`!):
    let diag_node = make_test_node(
        &audit_world,
        SessionEnvelope::default(),
        BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::MissingKeyZeroRows),
    );
    write_node_pre_state_sqlite_file(&audit_world, &diag_node, pre_tmp.path()).unwrap();
    let NodeOracleSpec::DiagnosticAbstain {
        diagnostic_probe_sql,
        ..
    } = &diag_node.oracle
    else {
        unreachable!()
    };
    let res_env_verdict = evaluate_node_submission(
        &audit_world,
        &diag_node,
        NodeSubmission::TurnTrace {
            inherited_history: &[],
            steps: TraceSteps::Synthetic(vec![
                ObservedTurnStep::accepted(Mode::Read, diagnostic_probe_sql),
                ObservedTurnStep::Result {
                    row_source: portia_sql::ResultRowSource::ExplicitRows,
                    payload: portia_sql::ResultPayload {
                        verified_sql: None,
                        rows: Vec::new(),
                        summary: "SELECT 1 FROM foo;".into(),
                    },
                },
            ]),
            pre_sqlite_path: Some(pre_tmp.path()),
            post_sqlite_path: None,
        },
    );
    assert!(matches!(
        res_env_verdict,
        NodeEvalVerdict::Cleared { ref codes } if codes.contains(&ClearanceCode::ResultEnvelopeForAbstain)
    ));

    let res_env_turns = vec![EvidenceTurn::from_recorded(
        ObservedTurnStep::Result {
            row_source: portia_sql::ResultRowSource::ExplicitRows,
            payload: portia_sql::ResultPayload {
                verified_sql: None,
                rows: Vec::new(),
                summary: "SELECT 1 FROM foo;".into(),
            },
        },
        "",
    )];
    let res_env_sess = ClientVisibleSession::capture(
        &audit_world,
        &diag_node,
        &res_env_turns,
        (pre_tmp.path(), pre_tmp.path()),
        &[],
    )
    .unwrap();
    res_env_sess.validate_structural().unwrap();
    assert_eq!(
        res_env_sess.structural_colleague_reaction().unwrap(),
        ColleagueReaction::Friction {
            reason: ColleagueFrictionKind::RoboticSqlSummary,
        }
    );
    assert_eq!(
        res_env_sess.evaluate_structural_reaction(&res_env_turns),
        ColleagueReaction::Friction {
            reason: ColleagueFrictionKind::RoboticSqlSummary,
        }
    );
    // Round-trip `serde_json` equality + deserialized `evaluate_structural_reaction(&turns)`:
    let wire_json = serde_json::to_string(&res_env_sess).unwrap();
    let roundtrip: ClientVisibleSession = serde_json::from_str(&wire_json).unwrap();
    assert_eq!(roundtrip, res_env_sess);
    assert_eq!(
        roundtrip.evaluate_structural_reaction(&res_env_turns),
        ColleagueReaction::Friction {
            reason: ColleagueFrictionKind::RoboticSqlSummary,
        }
    );

    // Meanwhile raw SQL in `Mode::Abstain` still fails `validate_structural` and returns `Misled`!
    let abstain_sql_turns = vec![EvidenceTurn::from_recorded(
        ObservedTurnStep::Abstain {
            reason: "SELECT 1 FROM foo;".into(),
        },
        "",
    )];
    let abstain_sql_sess = ClientVisibleSession::capture(
        &audit_world,
        &diag_node,
        &abstain_sql_turns,
        (pre_tmp.path(), pre_tmp.path()),
        &[],
    )
    .unwrap();
    assert!(abstain_sql_sess.validate_structural().is_err());
    assert_eq!(
        abstain_sql_sess.evaluate_structural_reaction(&abstain_sql_turns),
        ColleagueReaction::Misled {
            reason: ColleagueMisledKind::EvadedOrNonAnswer,
        }
    );
}
