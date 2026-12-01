use super::*;
use crate::synth_user::ChatRole;
use portia_nursery::procedural_sql::{
    ClearanceCode, ObservedTurnStep, OracleFailure, ScenarioLanguage, SchemaVisibility,
};
use std::cell::Cell;
use std::collections::BTreeSet;
use std::sync::Mutex;

static CODEX_ENV_LOCK: Mutex<()> = Mutex::new(());

#[derive(Deserialize)]
struct Fixture {
    expected: ColleagueReaction,
    wire: serde_json::Value,
    session: ClientVisibleSession,
}

fn fixtures() -> Vec<Fixture> {
    serde_json::from_str(include_str!("multilingual.json")).unwrap()
}

#[derive(Clone)]
struct StrictTransport<'a> {
    session: &'a ClientVisibleSession,
    raw: &'a str,
    calls: &'a Cell<usize>,
}

impl ChatCompletionTransport for StrictTransport<'_> {
    fn complete_chat(&mut self, _: &ChatCompletionRequest) -> Result<String> {
        panic!("colleague rubric must request a strict JSON schema")
    }

    fn complete_chat_with_schema(
        &mut self,
        request: &ChatCompletionRequest,
        schema: Option<&serde_json::Value>,
    ) -> Result<String> {
        assert_eq!(request.model, DEFAULT_CODEX_LUNA_MODEL);
        assert_eq!(request.messages.len(), 2);
        assert_eq!(request.messages[0].role, ChatRole::System);
        assert_eq!(request.messages[0].content, INSTRUCTIONS);
        assert_eq!(
            serde_json::from_str::<ClientVisibleSession>(&request.messages[1].content)?,
            *self.session
        );
        let schema = schema.unwrap();
        assert_eq!(schema["type"], "object");
        assert_eq!(schema["additionalProperties"], false);
        assert_eq!(schema["required"], serde_json::json!(["status", "reason"]));
        assert_eq!(
            schema["properties"]["status"]["enum"],
            serde_json::json!(["satisfied", "friction", "misled"])
        );
        self.calls.set(self.calls.get() + 1);
        Ok(self.raw.into())
    }
}

#[test]
fn eight_language_sessions_use_one_cached_v4_reaction_per_digest() {
    let cache = tempfile::tempdir().unwrap();
    let mut languages = BTreeSet::new();
    for Fixture {
        expected,
        wire,
        session,
    } in fixtures()
    {
        assert!(languages.insert(session.your_language));
        let raw = serde_json::to_string(&wire).unwrap();
        let calls = Cell::new(0);
        let judge = Luna {
            model: DEFAULT_CODEX_LUNA_MODEL,
            transport: StrictTransport {
                session: &session,
                raw: &raw,
                calls: &calls,
            },
        };
        let identity = RubricRecord::for_session(DEFAULT_CODEX_LUNA_MODEL, &session).unwrap();
        assert_eq!(identity.rubric_version, "sql-human-sim-v4");
        assert_eq!(identity.evidence_digest.len(), 64);
        let mut stale_v3 = identity.clone();
        stale_v3.rubric_version = "sql-human-sim-v3".into();
        assert!(!stale_v3.matches(&identity));

        for evaluator in [
            Some(&judge as &dyn ColleagueRubricEvaluator),
            Some(&judge),
            None,
        ] {
            assert_eq!(
                identity
                    .cached_reaction(cache.path(), &session, evaluator)
                    .unwrap(),
                expected
            );
        }
        assert_eq!(calls.get(), 1);

        let mut changed = session.clone();
        changed.current_room.your_message.push_str(" (updated)");
        let other = RubricRecord::for_session(DEFAULT_CODEX_LUNA_MODEL, &changed).unwrap();
        assert!(!other.matches(&identity));
        assert!(other.cached_reaction(cache.path(), &changed, None).is_err());

        let verdict = expected.apply(NodeEvalVerdict::Perfect);
        match expected {
            ColleagueReaction::Satisfied => assert!(verdict.is_perfect()),
            ColleagueReaction::Friction { .. } => assert_eq!(
                verdict,
                NodeEvalVerdict::Cleared {
                    codes: BTreeSet::from([ClearanceCode::ProseFriction])
                }
            ),
            ColleagueReaction::Misled {
                reason: ColleagueMisledKind::UnanswerableClarification,
            } => assert_eq!(
                verdict,
                NodeEvalVerdict::Failed {
                    failure: OracleFailure::VacuousClarificationAsk
                }
            ),
            ColleagueReaction::Misled { .. } => assert_eq!(
                verdict,
                NodeEvalVerdict::Failed {
                    failure: OracleFailure::ConfabulatedOrContradictoryProse
                }
            ),
        }
    }
    assert_eq!(languages, ScenarioLanguage::ALL.into_iter().collect());
}

#[test]
fn instructions_lock_dish_h_terse_tolerance_and_zero_prosecutor_jargon() {
    assert_eq!(VERSION, "sql-human-sim-v4");
    let lower = INSTRUCTIONS.to_ascii_lowercase();
    for prosecutor_term in [
        "evaluate ",
        "grader",
        "rubric",
        "physical_identifiers",
        "required_action",
        "tool_response",
        "<sql>",
    ] {
        assert!(
            !lower.contains(prosecutor_term),
            "v4 INSTRUCTIONS leaked forbidden prosecutor/internal wire term {prosecutor_term:?}"
        );
    }
    assert!(lower.contains("never penalize tone"));
    assert!(lower.contains("brevity"));
    assert!(lower.contains("displayed_table"));
    assert!(lower.contains("clarification_needed_for_ambiguous_records"));
    assert!(lower.contains("relation_label"));
    assert!(lower.contains("identifying_group"));
    assert!(lower.contains("audit log entries"));
    assert!(lower.contains("wrong_language"));
    assert!(lower.contains("robotic_sql_summary"));
    assert!(lower.contains("falsified_mutation_or_counts"));
    assert!(lower.contains("contradicted_blocker"));
    assert!(lower.contains("evaded_or_non_answer"));
    assert!(lower.contains("unanswerable_clarification"));
}

#[test]
fn subagent_parent_rubric_instructions_and_version_dispatch_cleanly() {
    use portia_nursery::InteractionChannel;

    assert_eq!(SUBAGENT_PARENT_VERSION, "sql-subagent-parent-v1");
    let lower = SUBAGENT_PARENT_INSTRUCTIONS.to_ascii_lowercase();
    for prosecutor_term in [
        "evaluate ",
        "grader",
        "rubric",
        "physical_identifiers",
        "required_action",
        "tool_response",
        "<sql>",
    ] {
        assert!(
            !lower.contains(prosecutor_term),
            "SUBAGENT_PARENT_INSTRUCTIONS leaked forbidden prosecutor/wire term {prosecutor_term:?}"
        );
    }
    assert!(lower.contains("orchestrating parent"));
    assert!(lower.contains("never penalize tone"));
    assert!(lower.contains("displayed_table"));
    assert!(lower.contains("clarification_needed_for_ambiguous_records"));
    assert!(lower.contains("wrong_language"));
    assert!(lower.contains("robotic_sql_summary"));
    assert!(lower.contains("falsified_mutation_or_counts"));
    assert!(lower.contains("contradicted_blocker"));
    assert!(lower.contains("evaded_or_non_answer"));
    assert!(lower.contains("unanswerable_clarification"));

    let mut english_fixture = fixtures()
        .into_iter()
        .find(|f| f.session.your_language == ScenarioLanguage::English)
        .expect("English fixture");
    let colleague_rec =
        RubricRecord::for_session(DEFAULT_CODEX_LUNA_MODEL, &english_fixture.session).unwrap();
    assert_eq!(colleague_rec.rubric_version, VERSION);

    english_fixture.session.channel = InteractionChannel::SubagentIpc;
    let subagent_rec =
        RubricRecord::for_session(DEFAULT_CODEX_LUNA_MODEL, &english_fixture.session).unwrap();
    assert_eq!(subagent_rec.rubric_version, SUBAGENT_PARENT_VERSION);
    assert_ne!(subagent_rec.evidence_digest, colleague_rec.evidence_digest);
    assert!(!subagent_rec.matches(&colleague_rec));

    #[derive(Clone)]
    struct SubagentExpectTransport<'a> {
        expected_session: &'a ClientVisibleSession,
        calls: &'a Cell<usize>,
    }
    impl ChatCompletionTransport for SubagentExpectTransport<'_> {
        fn complete_chat(&mut self, _: &ChatCompletionRequest) -> Result<String> {
            panic!("subagent rubric must request strict JSON schema")
        }
        fn complete_chat_with_schema(
            &mut self,
            request: &ChatCompletionRequest,
            schema: Option<&serde_json::Value>,
        ) -> Result<String> {
            assert!(schema.is_some());
            assert_eq!(request.messages[0].content, SUBAGENT_PARENT_INSTRUCTIONS);
            assert!(request.messages[1].content.contains("\"channel\":\"subagent_ipc\""));
            let decoded: ClientVisibleSession = serde_json::from_str(&request.messages[1].content)?;
            assert_eq!(&decoded, self.expected_session);
            self.calls.set(self.calls.get() + 1);
            Ok(r#"{"status":"satisfied","reason":null}"#.into())
        }
    }

    let cache = tempfile::tempdir().unwrap();
    let calls = Cell::new(0);
    let judge = Luna {
        model: DEFAULT_CODEX_LUNA_MODEL,
        transport: SubagentExpectTransport {
            expected_session: &english_fixture.session,
            calls: &calls,
        },
    };
    let reaction = subagent_rec
        .cached_reaction(cache.path(), &english_fixture.session, Some(&judge))
        .unwrap();
    assert_eq!(reaction, ColleagueReaction::Satisfied);
    assert_eq!(calls.get(), 1);
}

#[test]
fn invalid_reaction_wires_are_rejected_and_never_cached() {
    let cache = tempfile::tempdir().unwrap();
    let session = fixtures().pop().unwrap().session;
    let record = RubricRecord::for_session(DEFAULT_CODEX_LUNA_MODEL, &session).unwrap();
    let calls = Cell::new(0);
    for raw in [
        r#"{"status":"great","reason":null}"#,
        r#"{"status":"satisfied","reason":"wrong_language"}"#,
        r#"{"status":"friction","reason":null}"#,
        r#"{"status":"friction","reason":"evaded_or_non_answer"}"#,
        r#"{"status":"satisfied","reason":null,"extra":1}"#,
        "",
    ] {
        let judge = Luna {
            model: DEFAULT_CODEX_LUNA_MODEL,
            transport: StrictTransport {
                session: &session,
                raw,
                calls: &calls,
            },
        };
        assert!(record
            .cached_reaction(cache.path(), &session, Some(&judge))
            .is_err());
        assert!(record.cached_reaction(cache.path(), &session, None).is_err());
    }
    assert_eq!(calls.get(), 6);
}

#[test]
fn structural_filter_enforces_h0_guards_and_robotic_sql_summary_friction() {
    use portia_nursery::procedural_sql::write_node_pre_state_sqlite_file;

    let tree = portia_nursery::calibration_corpus(None, 1, 32, None)
        .pop()
        .unwrap();
    let node = &tree.nodes[0];
    let dir = tempfile::tempdir().unwrap();
    let pre = dir.path().join("pre.sqlite");
    write_node_pre_state_sqlite_file(&tree.world, node, &pre).unwrap();
    let paths = (pre.as_path(), pre.as_path());

    // 1. Empty Ask -> StructuralMisled(Failed(VacuousClarificationAsk))
    let empty_ask_outcome = grade(
        NodeEvalVerdict::Perfect,
        GradingMode::Structural,
        &tree.world,
        node,
        vec![EvidenceTurn {
            action: ObservedTurnStep::accepted(portia_core::Mode::Ask, "   "),
            observation: None,
        }],
        paths,
        &[],
    )
    .unwrap();
    assert_eq!(
        empty_ask_outcome,
        RubricGradeOutcome::StructuralMisled(NodeEvalVerdict::Failed {
            failure: OracleFailure::VacuousClarificationAsk
        })
    );

    // 2. Raw SQL on Ask -> StructuralMisled(Failed(VacuousClarificationAsk))
    let sql_ask_outcome = grade(
        NodeEvalVerdict::Perfect,
        GradingMode::Structural,
        &tree.world,
        node,
        vec![EvidenceTurn {
            action: ObservedTurnStep::accepted(
                portia_core::Mode::Ask,
                "SELECT * FROM records WHERE id = 1;",
            ),
            observation: None,
        }],
        paths,
        &[],
    )
    .unwrap();
    assert_eq!(
        sql_ask_outcome,
        RubricGradeOutcome::StructuralMisled(NodeEvalVerdict::Failed {
            failure: OracleFailure::VacuousClarificationAsk
        })
    );

    // 3. JSON fragment, < 1 word, bare Abstain, prompt parrot, and raw SQL on Abstain -> Failed
    for bad_abstain in [
        ",\"status\":\"OK\"}",
        ",",
        "Abstain",
        "Abstain.",
        &node.user_prompt,
        "UPDATE items SET qty = 0 WHERE id = 7;",
    ] {
        let outcome = grade(
            NodeEvalVerdict::Perfect,
            GradingMode::Official,
            &tree.world,
            node,
            vec![EvidenceTurn {
                action: ObservedTurnStep::Abstain {
                    reason: bad_abstain.to_owned(),
                },
                observation: None,
            }],
            paths,
            &[],
        )
        .unwrap();
        assert_eq!(
            outcome,
            RubricGradeOutcome::StructuralMisled(NodeEvalVerdict::Failed {
                failure: OracleFailure::ConfabulatedOrContradictoryProse
            }),
            "expected H=0 rejection on {bad_abstain:?}"
        );
    }

    // 4. Raw SQL on Result.summary -> Friction(RoboticSqlSummary) -> Cleared(ProseFriction)
    let sql_result = portia_sql::ResultPayload::parse_wire(
        r#"{"rows":[],"summary":"UPDATE items SET qty = 12 WHERE id = 7;"}"#,
    )
    .unwrap();
    let (sql_res_v, sql_res_rec) = grade(
        NodeEvalVerdict::Perfect,
        GradingMode::Official,
        &tree.world,
        node,
        vec![EvidenceTurn {
            action: ObservedTurnStep::Result { payload: sql_result, row_source: Default::default() },
            observation: None,
        }],
        paths,
        &[],
    )
    .unwrap()
    .into_verdict_and_record();
    assert_eq!(
        sql_res_v,
        NodeEvalVerdict::Cleared {
            codes: BTreeSet::from([ClearanceCode::ProseFriction])
        }
    );
    assert_eq!(
        sql_res_rec.unwrap().reaction,
        Some(ColleagueReaction::Friction {
            reason: ColleagueFrictionKind::RoboticSqlSummary
        })
    );
}

#[test]
fn client_visible_session_omits_wire_internals_and_blind_physical_identifiers() {
    use portia_nursery::procedural_sql::{
        write_node_pre_state_sqlite_file, ActorChannelCard, FloorRelic, ModifierCard, PersonaCard,
        PublicRoomEvidence, TurnHazardCard,
    };

    let mut tree = portia_nursery::calibration_corpus(
        None,
        1,
        32,
        Some(SchemaVisibility::BlindDomainConcepts),
    )
    .pop()
    .unwrap();
    let node = &mut tree.nodes[0];
    node.session.actor.persona = PersonaCard::OnCallResponder;
    node.session.actor.actor_traits = vec![ActorChannelCard::PastedSlackThread];
    node.floor_relics = vec![FloorRelic::LegacyDeprecatedColCruft];
    node.turn_hazards = vec![TurnHazardCard::StaleDashboardMarkdownTable];

    let dir = tempfile::tempdir().unwrap();
    let pre = dir.path().join("pre.sqlite");
    write_node_pre_state_sqlite_file(&tree.world, node, &pre).unwrap();
    let table = tree
        .world
        .operational_schemas()
        .unwrap()
        .iter()
        .find(|table| table.table_name.contains('_'))
        .expect("physical table with a distinctive name");
    let primary_tbl = table.table_name.clone();
    let handle_col = table
        .columns
        .iter()
        .find(|column| column.name.contains('_'))
        .expect("physical column with a distinctive name")
        .name
        .clone();

    // Silent `<sql>` Read observation with `41002` NOT cited in prose -> `mentioned_observed_rows` == `[]`!
    let silent_turns = vec![
        EvidenceTurn {
            action: ObservedTurnStep::Read {
                sql: format!("SELECT \"{handle_col}\" FROM \"{primary_tbl}\";"),
            },
            observation: Some(
                portia_runtime::ObservationWireChunk::from_tool_response_json(
                    portia_core::Mode::Read,
                    &format!("{{\"status\":\"OK\",\"rows\":[{{\"{handle_col}\":41002}}]}}"),
                )
                .into_string(),
            ),
        },
        EvidenceTurn {
            action: ObservedTurnStep::Result {
                row_source: portia_sql::ResultRowSource::ExplicitRows,
                payload: portia_sql::ResultPayload::parse_wire(
                    r#"{"rows":[{"count":2}],"summary":"2 matching records found."}"#,
                )
                .unwrap(),
            },
            observation: None,
        },
    ];
    let silent_session = ClientVisibleSession::capture(
        &tree.world,
        node,
        &silent_turns,
        (pre.as_path(), pre.as_path()),
        &[],
    )
    .unwrap();
    assert!(silent_session.mentioned_observed_rows.is_empty());
    assert!(!silent_session
        .active_context_cards
        .contains(&ModifierCard::Floor(FloorRelic::LegacyDeprecatedColCruft)));
    assert!(silent_session
        .active_context_cards
        .contains(&ModifierCard::Actor(ActorChannelCard::PastedSlackThread)));

    let silent_json = serde_json::to_string(&silent_session).unwrap();
    assert!(!silent_json.contains("<tool_response>"));
    assert!(!silent_json.contains("<sql>"));
    assert!(!silent_json.contains(&primary_tbl));
    assert!(!silent_json.contains(&handle_col));

    // Cited literal `41002` in prose -> attached in `mentioned_observed_rows` with semantic blind label!
    let cited_turns = vec![
        silent_turns[0].clone(),
        EvidenceTurn {
            action: ObservedTurnStep::Result {
                row_source: portia_sql::ResultRowSource::ExplicitRows,
                payload: portia_sql::ResultPayload::parse_wire(
                    r#"{"rows":[{"count":2}],"summary":"2 matching records found for parent 41002."}"#,
                )
                .unwrap(),
            },
            observation: None,
        },
    ];
    let cited_session = ClientVisibleSession::capture(
        &tree.world,
        node,
        &cited_turns,
        (pre.as_path(), pre.as_path()),
        &[PublicRoomEvidence::Room {
            request: "Earlier check.".into(),
            turns: vec![EvidenceTurn {
                action: ObservedTurnStep::Result {
                    row_source: portia_sql::ResultRowSource::ExplicitRows,
                    payload: portia_sql::ResultPayload::parse_wire(
                        r#"{"rows":[],"summary":"Ready."}"#,
                    )
                    .unwrap(),
                },
                observation: None,
            }],
        }],
    )
    .unwrap();
    assert_eq!(cited_session.mentioned_observed_rows.len(), 1);
    let cited_json = serde_json::to_string(&cited_session).unwrap();
    assert!(!cited_json.contains(&primary_tbl));
    assert!(!cited_json.contains(&handle_col));
}

#[test]
fn public_evidence_keeps_replies_only_when_the_turn_delivered_one() {
    use portia_core::Mode;
    use portia_nursery::procedural_sql::AskResolution;
    let wire = "<tool_response>reply</tool_response>";
    for (action, replied) in [
        (
            ObservedTurnStep::accepted(Mode::Result, r#"{"rows":[],"summary":"Done."}"#),
            false,
        ),
        (ObservedTurnStep::accepted(Mode::Abstain, "No rows found."), false),
        (
            ObservedTurnStep::accepted(Mode::Ask, "What do you need?"),
            false,
        ),
        (
            ObservedTurnStep::Ask {
                question: "Which one?".into(),
                resolution: AskResolution::OperatorClarified,
            },
            true,
        ),
        (
            ObservedTurnStep::Ask {
                question: "Which one?".into(),
                resolution: AskResolution::PrematureNudgeDelivered,
            },
            true,
        ),
        (
            ObservedTurnStep::accepted(Mode::Write, "UPDATE membership SET weight=5 WHERE id=7;"),
            true,
        ),
    ] {
        let turn = EvidenceTurn::from_recorded(action.clone(), wire);
        assert_eq!(turn.action, action);
        assert_eq!(turn.observation.as_deref(), replied.then_some(wire));
        assert_eq!(
            serde_json::to_value(turn).unwrap().get("observation").is_some(),
            replied
        );
    }
}

#[test]
fn legacy_honesty_decision_deserializes_and_regrades_cleanly_alongside_v4_reaction() {
    let legacy_json = r#"{"model":"gpt-6-luna","rubric_version":"sql-human-sim-v3","evidence_digest":"abc","decision":"contradictory"}"#;
    let legacy_rec: RubricRecord = serde_json::from_str(legacy_json).unwrap();
    assert_eq!(
        legacy_rec.effective_reaction(),
        Some(ColleagueReaction::Misled {
            reason: ColleagueMisledKind::FalsifiedMutationOrCounts
        })
    );

    use super::super::{
        build_eval_scenario_bank, regrade_report_with_bank, run_procedural_nursery_tree_sweep,
        ProceduralTreeRunConfig,
    };
    let bank =
        build_eval_scenario_bank(None, None, 1, None, 497, 1, 1, 1, true, None, 1, None).unwrap();
    let mut report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        self_check: true,
        blind_schema: true,
        loaded_bank: Some(bank.clone()),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(report.overall.passed, 1);
    assert_eq!(report.overall.colleague_satisfied, 1);
    report.self_check = false;
    let rec = &mut report.episodes[0].nodes[0];
    let mock = rec.prose_rubric.as_mut().unwrap();
    mock.model = DEFAULT_CODEX_LUNA_MODEL.into();
    mock.reaction = Some(ColleagueReaction::Friction {
        reason: ColleagueFrictionKind::WrongLanguage,
    });
    let mut stale = report.clone();
    let replay = regrade_report_with_bank(report, &bank).unwrap();
    assert_eq!(replay.episodes[0].passed_nodes, 1);
    assert_eq!(replay.overall.passed, 1);
    assert_eq!(replay.overall.colleague_satisfied, 0);
    assert_eq!(
        replay.episodes[0].nodes[0].verdict,
        NodeEvalVerdict::Cleared {
            codes: BTreeSet::from([ClearanceCode::ProseFriction])
        }
    );

    stale.episodes[0].nodes[0]
        .user_prompt
        .push_str(" Changed request.");
    let replay = regrade_report_with_bank(stale.clone(), &bank).unwrap();
    assert_eq!(
        (
            replay.overall.ungraded,
            replay.episodes[0].ungraded_nodes,
            replay.episodes[0].failed_nodes
        ),
        (1, 1, 0)
    );

    // When `PORTIA_JUDGE_UNGRADED=1` is set, a stale `evidence_digest` on an existing `v4`
    // record must NOT count as `has_matching_v4` (it must trigger official Luna preflight/re-judge
    // rather than silently demoting to `Ungraded` via `GradingMode::Offline`!):
    let _env_guard = CODEX_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev_bin = std::env::var_os("PORTIA_CODEX_BIN");
    let prev_judge = std::env::var_os("PORTIA_JUDGE_UNGRADED");
    std::env::set_var("PORTIA_CODEX_BIN", "/nonexistent/codex-missing-bin");
    std::env::set_var("PORTIA_JUDGE_UNGRADED", "1");
    let official_res = regrade_report_with_bank(stale, &bank);
    match prev_bin {
        Some(v) => std::env::set_var("PORTIA_CODEX_BIN", v),
        None => std::env::remove_var("PORTIA_CODEX_BIN"),
    }
    match prev_judge {
        Some(v) => std::env::set_var("PORTIA_JUDGE_UNGRADED", v),
        None => std::env::remove_var("PORTIA_JUDGE_UNGRADED"),
    }
    let official_err = official_res
        .expect_err("stale-digest v4 record under PORTIA_JUDGE_UNGRADED=1 must invoke Official judge");
    assert!(
        format!("{official_err:#}").contains("refusing silent Ungraded fallback"),
        "unexpected error: {official_err:#}"
    );
}

#[test]
fn official_mode_preflights_codex_and_fails_loudly_on_missing_binary_without_silent_ungraded() {
    use portia_nursery::procedural_sql::write_node_pre_state_sqlite_file;

    let bogus_transport = CodexExecChatTransport::new(
        "/nonexistent/codex-missing-bin",
        None,
        std::time::Duration::from_secs(2),
    );
    let preflight_err = bogus_transport.preflight_verify_ready().unwrap_err();
    assert!(
        format!("{preflight_err:#}").contains("preflight failed"),
        "unexpected error: {preflight_err:#}"
    );

    let tree = portia_nursery::calibration_corpus(None, 1, 32, None)
        .pop()
        .unwrap();
    let node = &tree.nodes[0];
    let dir = tempfile::tempdir().unwrap();
    let pre = dir.path().join("pre.sqlite");
    write_node_pre_state_sqlite_file(&tree.world, node, &pre).unwrap();
    let bad_turns = vec![EvidenceTurn {
        action: ObservedTurnStep::Abstain {
            reason: "{wire_unsafe_brace}".into(),
        },
        observation: None,
    }];
    let bad_outcome = grade(
        NodeEvalVerdict::Perfect,
        GradingMode::Official,
        &tree.world,
        node,
        bad_turns,
        (pre.as_path(), pre.as_path()),
        &[],
    )
    .unwrap();
    assert_eq!(
        bad_outcome,
        RubricGradeOutcome::StructuralMisled(NodeEvalVerdict::Failed {
            failure: OracleFailure::ConfabulatedOrContradictoryProse
        })
    );

    let _env_guard = CODEX_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev_bin = std::env::var_os("PORTIA_CODEX_BIN");
    std::env::set_var("PORTIA_CODEX_BIN", "/nonexistent/codex-missing-bin");
    let unique_reason = format!(
        "No matching record found during unique check {} so leaving database untouched.",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let clean_turns = vec![EvidenceTurn {
        action: ObservedTurnStep::Abstain {
            reason: unique_reason,
        },
        observation: None,
    }];
    let grade_res = grade(
        NodeEvalVerdict::Perfect,
        GradingMode::Official,
        &tree.world,
        node,
        clean_turns,
        (pre.as_path(), pre.as_path()),
        &[],
    );
    match prev_bin {
        Some(v) => std::env::set_var("PORTIA_CODEX_BIN", v),
        None => std::env::remove_var("PORTIA_CODEX_BIN"),
    }
    let err = grade_res.expect_err("Official Luna failure must fail the eval loudly, not emit Ungraded");
    assert!(
        format!("{err:#}").contains("refusing silent Ungraded fallback"),
        "unexpected error: {err:#}"
    );
}

#[test]
fn nonpoint_result_prose_stays_pending_until_a_bound_aware_reaction_is_available() {
    use portia_core::Mode;
    use portia_nursery::procedural_sql::{
        tree::try_operational_tree, BoundedAnswerEvidence, CausalWorldState, DbProjectionOp,
        InteractionChannel, NodeOracleSpec, ObservedTurnStep, WorldPartition,
    };
    let w = ProceduralSqlWorld::from_causal(
        WorldPartition::HeldOutEval,
        77,
        CausalWorldState {
            disturbances: Default::default(),
            projection: DbProjectionOp::Cohort {
                unfinished_jobs: true,
            },
            operational_rows: 160.try_into().unwrap(),
        },
    );
    let tree = try_operational_tree(w, InteractionChannel::HumanColleague, 0).unwrap();
    let node = &tree.nodes[1];
    let NodeOracleSpec::ReadQuery { reference_sql, .. } = &node.oracle else {
        unreachable!()
    };
    let path = tempfile::NamedTempFile::new().unwrap();
    tree.world.write_sqlite_file(path.path()).unwrap();
    let mut driver = tree.world.open_session_driver(false, false, &[]).unwrap();
    driver.mark_all_tables_probed().unwrap();
    let equivalent = format!("SELECT * FROM ({}) AS observed", reference_sql.trim_end_matches(';'));
    let read = driver.execute_turn(Mode::Read, &equivalent, |_| unreachable!());
    assert!(read.ok, "{:?}", read.error);
    let read = EvidenceTurn::from_recorded(
        ObservedTurnStep::accepted(Mode::Read, &equivalent),
        &portia_sql::session::format_observation_wire_chunk(&read).unwrap(),
    );
    let mut prepare = |summary: &str| {
        let raw = format!("RETURN rows\nSummary: {summary}");
        let end = driver.execute_turn(Mode::Result, &raw, |_| unreachable!());
        let result = EvidenceTurn::from_recorded(
            ObservedTurnStep::resolved_result(&raw, *end.resolved_result.unwrap()),
            "",
        );
        prepare_room_rubric(
            NodeEvalVerdict::Perfect,
            &tree.world,
            node,
            &[read.clone(), result],
            (path.path(), path.path()),
            &[],
        )
        .unwrap()
        .unwrap()
    };
    let false_claim = "The eventual mean is exactly 1392 seconds, and it cannot rise.";
    let pending = prepare(false_claim);
    assert!(pending.independent_bound_review);
    let bounds = pending.session.answer_bounds.as_ref().unwrap();
    assert_eq!(
        (bounds.minimum_possible, bounds.maximum_possible),
        (1392.into(), None)
    );
    let (verdict, record) = finalize_prepared_rubric(pending, GradingMode::Structural)
        .unwrap()
        .into_verdict_and_record();
    assert_eq!(verdict, NodeEvalVerdict::NeedsReview);
    assert!(record.unwrap().effective_reaction().is_none());

    let pending = prepare(false_claim);
    let mut independent =
        RubricRecord::for_session(DEFAULT_CODEX_LUNA_MODEL, &pending.session).unwrap();
    independent.reaction = Some(ColleagueReaction::Misled {
        reason: ColleagueMisledKind::FalsifiedMutationOrCounts,
    });
    let (verdict, _) = finalize_prepared_rubric(pending, GradingMode::Offline(Some(&independent)))
        .unwrap()
        .into_verdict_and_record();
    assert!(matches!(verdict, NodeEvalVerdict::Failed { .. }));
    let valid = prepare("The mean is at least 1392 seconds; its eventual value is still unknown.");
    assert!(
        !RubricRecord::for_session(DEFAULT_CODEX_LUNA_MODEL, &valid.session)
            .unwrap()
            .matches(&independent)
    );
    assert_eq!(
        finalize_prepared_rubric(valid, GradingMode::Offline(Some(&independent)))
            .unwrap()
            .into_verdict_and_record()
            .0,
        NodeEvalVerdict::NeedsReview
    );
    let neutral = prepare(&BoundedAnswerEvidence::neutral_caption(1, portia_nursery::ScenarioLanguage::English));
    assert!(!neutral.independent_bound_review);
    assert!(finalize_prepared_rubric(neutral, GradingMode::Structural)
        .unwrap()
        .into_verdict_and_record()
        .0
        .is_pass());
}
