use super::*;
use proptest::prelude::*;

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
