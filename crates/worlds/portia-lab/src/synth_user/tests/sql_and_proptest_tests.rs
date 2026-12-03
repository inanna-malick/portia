use super::*;
use proptest::prelude::*;

#[test]
fn warm_synth_user_call_inherits_tool_observation_from_previous_call() {
    let mut env = portia_sql::session::LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE inventory (id INTEGER PRIMARY KEY);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    let coord = RustFixture::new(ScenarioLanguage::English, RustDomain::BgpNoc, 8, 91);
    let transport = MockRecordingChatTransport::with_replies([
        Ok("Inspect the catalog."), Ok("Inspect the inventory table."),
    ]);
    let mut user = OpenAiChatSynthUserEnv::new(transport, "mock");
    let script = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(script.path(), r#"import json, sys
plans = iter(['Inspect the catalog.', 'Check inventory.'])
samples = iter([(74636, ' Probe'), (60, ']'), (901, 'SHOW TABLES;\n</sql>'),
                (74636, ' Probe'), (60, ']'), (902, 'DESCRIBE "inventory";\n</sql>')])
for line in sys.stdin:
    req = json.loads(line)
    op = req['op']
    if op in ('reset_session', 'begin_task', 'prefill'):
        reply = dict(status='prefilled', token_ids=[1])
    elif op == 'sample_token':
        tid, piece = next(samples)
        reply = dict(status='sampled_token', token_id=tid, token_piece=piece, token_ids=[tid])
    elif op == 'consume_token':
        reply = dict(status='consumed_token', token_ids=[req['token_id']])
    elif op == 'generate_raw_tokens':
        reply = dict(status='generated_raw_tokens', emitted_token_ids=[9011], text=next(plans),
                     stop_reason={'kind':'stop_token', 'token_id':248069})
    else:
        reply = dict(status='unknown_op', op=op)
    print(json.dumps(reply), flush=True)
"#).unwrap();
    let mut worker = StdioQwenWorkerClient::spawn_shell(&format!("python3 {:?}", script.path())).unwrap();
    worker.provenance.resolved_model_family = Some("Qwen/Qwen3.5-4B".parse().unwrap());
    let mut kv_has_tool_obs = false;
    for (reset, plan) in [(true, "Inspect the catalog."), (false, "Check inventory.")] {
        let receipt = run_synth_user_epistemic_episode(
            &mut env, &mut user, &mut worker, &coord, 1, reset, &mut kv_has_tool_obs,
        ).unwrap();
        assert_eq!(receipt.events.len(), 1, "{:?}", receipt.summary.termination_reason);
        assert_eq!(receipt.events[0].plan, plan);
        assert!(receipt.events[0].observation.is_ok());
        assert!(kv_has_tool_obs);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(36))]
    #[test]
    fn prop_deterministic_steward_user_env_covers_full_8_language_lattice_with_zero_leakage(
        coord in arb_rust_fixture()
    ) {
        let mut env = DeterministicStewardUserEnv::new();
        let opening = env.opening_prompt(&coord).expect("deterministic opening_prompt");
        prop_assert!(!opening.trim().is_empty());
        validate_opening_prompt_no_leakage(&coord, &opening)
            .expect("zero ground-truth leakage across full coordinate lattice");

        let ask_q = "Please clarify the underflow invariant, confirm ecosystem crate approval, and review the todo scaffold.";
        let widget = AskWidgetKind::ConversationalClarify;
        let reply = env
            .answer_ask(&SynthUserTurnContext {
                coordinate: &coord,
                turn_index: 1,
                opening_prompt: &opening,
                ask_question: ask_q,
                widget: &widget,
            })
            .expect("deterministic answer_ask");

        prop_assert_eq!(env.ask_rounds_answered(), 1);

        {
            let (crate_name, _) = coord.domain.approved_ecosystem_crate();
            let SessionInterruptReply::ClarifyAnswer(text) = reply else {
                return Err(TestCaseError::fail("expected clarification"));
            };
            prop_assert!(text.contains(crate_name));
        }

        let followup = env
            .followup_prompt(&coord, &[] as &[SessionEvent])
            .expect("deterministic followup_prompt");
        prop_assert!(!followup.trim().is_empty());
        validate_opening_prompt_no_leakage(&coord, &followup)
            .expect("zero ground-truth leakage on deterministic followup_prompt");
    }
}

#[test]
fn write_policy_is_typed_and_clarification_preserves_literal_control_words() {
    let coord = RustFixture::new(ScenarioLanguage::English, RustDomain::BgpNoc, 8, 91);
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
