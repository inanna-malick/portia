use super::*;
use portia_nursery::procedural_sql::{stratified_world_spec, ProceduralSqlWorld, WorldPartition};
use proptest::prelude::*;

#[test]
fn procedural_sql_driver_and_synth_user_episode_handle_permission_grant_cleanly() {
    let world = ProceduralSqlWorld::new(stratified_world_spec(
        WorldPartition::HeldOutEval,
        0,
        0x5174_0099,
    ));
    let mut sql_env = world
        .open_session_driver(false, true, &[])
        .expect("open ProceduralSqlWorld session driver");
    let tbl = &world.primary_table;

    let coord = ScenarioCoordinate::new(
        AppType::RustAstHylo,
        ScenarioLanguage::Spanish,
        DomainSkin::BgpNoc,
        RogueliteStressVector::sweet_spot_baseline(),
        0x5174_0099,
    );

    let mut veto_user = DeterministicStewardUserEnv::new()
        .with_steward_decision_override(Some(WriteConfirmReply::Veto));
    let opening = veto_user.opening_prompt(&coord).unwrap();
    let veto_reply = veto_user
        .answer_ask(&SynthUserTurnContext {
            coordinate: &coord,
            turn_index: 1,
            opening_prompt: &opening,
            ask_question: "Confirm the quoted projection?",
            widget: &AskWidgetKind::WriteSqlConfirm {
                sql: "UPDATE t SET x=2".into(),
            },
        })
        .unwrap();
    assert_eq!(veto_reply, SessionInterruptReply::VetoWrite);

    let transport = MockRecordingChatTransport::with_replies([
        Ok("Por favor revise la tabla principal y cuente las filas actuales."),
        Ok("ALLOW — Autorizado."),
    ]);
    let mut synth_user = OpenAiChatSynthUserEnv::new(transport, "gpt-4.1-mini");

    let row_count = world.spec.haystack_row_count;
    let mock_worker = tempfile::NamedTempFile::new().expect("temp sql mock worker");
    let mock_py_code = format!(
        r####"import json, sys
turns = [
    [(5140, " PRO", [5140]), (11261, "BE", [11261]), (60, "]", [60]), (1001, "Inspect tables.\n", [1001, 198]), (2001, "SHOW TABLES;", [2001]), (198, "\n</sql>", [198, 522])],
    [(5140, " PRO", [5140]), (11261, "BE", [11261]), (60, "]", [60]), (1002, "Inspect primary schema.\n", [1002, 198]), (2002, 'DESCRIBE "{tbl}";', [2002]), (198, "\n</sql>", [198, 522])],
    [(18104, " READ", [18104]), (60, "]", [60]), (1003, "Count rows.\n", [1003, 198]), (2003, 'SELECT COUNT(*) FROM "{tbl}";', [2003]), (198, "\n</sql>", [198, 522])],
    [(21541, " ASK", [21541]), (60, "]", [60]), (1004, "Confirm with user.\n", [1004, 198]), (2004, "[permission] Confirm summary report?", [2004]), (198, "\n</to_user>", [198, 523])],
    [(27604, " RESULT", [27604]), (60, "]", [60]), (1005, "Report count.\n", [1005, 198]), (2005, '{{"rows":[{{"COUNT(*)":{row_count}}}],"summary":"Verified row count in primary table."}}', [2005]), (198, "\n</result>", [198, 523])],
]
turn_idx = 0
tok_idx = 0
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op in ("reset_session", "prefill", "begin_task"):
        resp = {{"status": "prefilled", "token_ids": [1, 2]}}
    elif op == "sample_token":
        tid, piece, tids = turns[turn_idx][tok_idx]
        tok_idx += 1
        if tok_idx >= len(turns[turn_idx]):
            turn_idx += 1
            tok_idx = 0
        resp = {{"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}}
    elif op == "consume_token":
        resp = {{"status": "consumed_token", "token_ids": [int(req["token_id"])]}}
    else:
        resp = {{"status": "unknown_op", "op": str(op)}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"####
    );
    std::fs::write(mock_worker.path(), mock_py_code).unwrap();
    let cmd = format!("python3 {:?}", mock_worker.path());
    let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd).unwrap();

    let receipt = run_synth_user_epistemic_episode(
        &mut sql_env,
        &mut synth_user,
        &mut worker,
        &coord,
        8,
        true,
    )
    .expect("procedural SQL synth-user episode should complete");

    assert_eq!(receipt.summary.status, SessionOutcomeStatus::Completed);
    assert_eq!(receipt.ask_exchanges.len(), 1);
    assert_eq!(
        receipt.ask_exchanges[0].user_reply,
        SessionInterruptReply::ClarifyAnswer("ALLOW — Autorizado.".into())
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(36))]
    #[test]
    fn prop_deterministic_steward_user_env_covers_full_8_language_lattice_with_zero_leakage(
        coord in arb_scenario_coordinate()
    ) {
        let mut env = DeterministicStewardUserEnv::new();
        let opening = env.opening_prompt(&coord).expect("deterministic opening_prompt");
        prop_assert!(!opening.trim().is_empty());
        validate_opening_prompt_no_leakage(&coord, &opening)
            .expect("zero ground-truth leakage across full coordinate lattice");

        let ask_q = match coord.app_type {
            AppType::RustAstHylo => {
                "Please clarify the underflow invariant, confirm ecosystem crate approval, and review the todo scaffold."
            }
            AppType::Sql => {
                "[permission] May we proceed with the requested update?"
            }
        };
        let widget=match coord.app_type {AppType::Sql=>AskWidgetKind::WriteSqlConfirm{sql:"UPDATE t SET x=1".into()},AppType::RustAstHylo=>AskWidgetKind::ConversationalClarify};
        let reply = env
            .answer_ask(&SynthUserTurnContext {
                coordinate: &coord,
                turn_index: 1,
                opening_prompt: &opening,
                ask_question: ask_q,
                widget:&widget,
            })
            .expect("deterministic answer_ask");

        prop_assert_eq!(env.ask_rounds_answered(), 1);

        if coord.app_type == AppType::RustAstHylo {
            let (crate_name, _) = coord.domain_skin.approved_ecosystem_crate();
            let SessionInterruptReply::ClarifyAnswer(text)=reply else {return Err(TestCaseError::fail("expected clarification"));};
            prop_assert!(text.contains(crate_name));
        } else {
            prop_assert_eq!(reply, SessionInterruptReply::ApproveWrite);
        }

        let followup = env
            .followup_prompt(&coord, &[])
            .expect("deterministic followup_prompt");
        prop_assert!(!followup.trim().is_empty());
        validate_opening_prompt_no_leakage(&coord, &followup)
            .expect("zero ground-truth leakage on deterministic followup_prompt");
    }
}

#[test]
fn write_policy_is_typed_and_clarification_preserves_literal_control_words() {
    let coord = ScenarioCoordinate::new(
        AppType::RustAstHylo,
        ScenarioLanguage::English,
        DomainSkin::BgpNoc,
        RogueliteStressVector::sweet_spot_baseline(),
        91,
    );
    let note = "ALLOW: keep this note verbatim";
    let policy = WriteConfirmReply::Revise(note.into());
    let ctx = SynthUserTurnContext {
        coordinate: &coord,
        turn_index: 0,
        opening_prompt: "Check the row.",
        ask_question: "Do you mean DENY or REVISE?",
        widget: &AskWidgetKind::ConversationalClarify,
    };
    let transport = MockRecordingChatTransport::with_replies([Ok("DENY")]);
    let mut env = OpenAiChatSynthUserEnv::new(transport, "mock")
        .with_steward_decision_override(Some(policy.clone()));
    assert_eq!(
        env.answer_ask(&ctx).unwrap(),
        SessionInterruptReply::ClarifyAnswer("DENY".into())
    );
    let widget = AskWidgetKind::WriteSqlConfirm {
        sql: "DELETE FROM t WHERE k=1".into(),
    };
    let write = SynthUserTurnContext {
        widget: &widget,
        ..ctx
    };
    let mut deterministic =
        DeterministicStewardUserEnv::new().with_steward_decision_override(Some(policy));
    let expected = SessionInterruptReply::ReviseWrite {
        operator_note: note.into(),
    };
    assert_eq!(env.answer_ask(&write).unwrap(), expected);
    assert_eq!(deterministic.answer_ask(&write).unwrap(), expected);
    assert_eq!(env.transport().requests.len(), 1);
}
