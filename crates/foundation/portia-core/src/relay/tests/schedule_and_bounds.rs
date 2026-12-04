use crate::bpe::TOKEN_CLOSE_BRACKET;
use crate::proptest_support::qwen_token_fixtures::{TOKEN_SPACE_READ, TOKEN_SPACE_WRITE};
use crate::relay::*;
use crate::{CartridgeBank, Mode, PenOwner};

#[test]
fn sealed_mode_is_rejected_at_the_mode_boundary_with_zero_panic() {
    struct SealedWriteGrammar;
    impl PayloadGrammarAutomaton for SealedWriteGrammar {
        fn legal_modes(&self) -> Vec<Mode> {
            vec![Mode::Read, Mode::Abstain]
        }
        fn grammar_cartridge_spec(&self, mode: Mode) -> GrammarCartridgeSpec {
            panic!("payload grammar queried for sealed mode {mode:?}");
        }
    }

    let grammar = SealedWriteGrammar;
    let mut relay = RelayMachine::new(portia_sql_types::lexer::sql_has_unclosed_quote);
    relay.flush_harness_prefill(|_| vec![1]).unwrap();
    super::advance_to_mode(&mut relay);
    assert_eq!(relay.phase(), RelayPhase::ModeLabel);
    assert_eq!(
        relay.active_span_cartridge(&grammar),
        SpanCartridge::new(
            CartridgeBank::OrientTrunk,
            GrammarCartridgeSpec::LiteralSet(NonEmptyLiterals::from_nonempty(
                " Read]".to_string(),
                [" Read]\n", " Hold]", " Hold]\n"].map(str::to_owned)
            )),
        )
    );

    let mut denied = relay.clone();
    denied.step_trunk_token_under_grammar(TOKEN_SPACE_WRITE, " Write", &grammar).unwrap();
    assert_eq!(denied.selected_mode(), None);
    let err = denied
        .step_trunk_token_under_grammar(TOKEN_CLOSE_BRACKET, "]", &grammar)
        .unwrap_err();
    match err {
        crate::CoreProtocolError::IllegalModeForState { mode, legal } => {
            assert_eq!(mode, Mode::Write);
            assert_eq!(legal, vec![Mode::Read, Mode::Abstain]);
        }
        other => panic!("expected IllegalModeForState, got {other:?}"),
    }
    assert_eq!(denied.phase(), RelayPhase::ModeLabel);
    assert_eq!(denied.selected_mode(), None);
    assert_eq!(denied.payload_buf(), "");
    assert_eq!(denied.active_pen(), PenOwner::RouterPen);

    relay.step_trunk_token_under_grammar(TOKEN_SPACE_READ, " Read", &grammar).unwrap();
    relay.step_trunk_token_under_grammar(TOKEN_CLOSE_BRACKET, "]", &grammar).unwrap();
    assert_eq!(relay.selected_mode(), Some(Mode::Read));
}

#[test]
fn unbound_relay_machine_keeps_lexical_mode_acceptance() {
    struct SealedWriteGrammar;
    impl PayloadGrammarAutomaton for SealedWriteGrammar {
        fn legal_modes(&self) -> Vec<Mode> {
            vec![Mode::Read]
        }
    }
    let mut relay = RelayMachine::new(portia_sql_types::lexer::sql_has_unclosed_quote);
    relay.flush_harness_prefill(|_| vec![1]).unwrap();
    super::advance_to_mode(&mut relay);
    assert_eq!(relay.bound_legal_modes(), None);
    relay.step_trunk_token(TOKEN_SPACE_WRITE, " Write").unwrap();
    relay.step_trunk_token(TOKEN_CLOSE_BRACKET, "]").unwrap();
    assert_eq!(relay.selected_mode(), Some(Mode::Write));
    relay.bind_legal_modes(&SealedWriteGrammar);
    assert_eq!(relay.bound_legal_modes(), Some(&[Mode::Read][..]));
}

#[test]
fn relay_machine_bank_resolution_policy_and_stateful_schedule_verifier_enforce_mode_and_phase_dfa()
{
    use std::collections::BTreeSet;

    let mut full_relay =
        RelayMachine::with_bank_resolution(BankResolutionPolicy::AllRequestedMounted, portia_sql_types::lexer::sql_has_unclosed_quote);
    full_relay.flush_harness_prefill(|_| vec![1]).unwrap();
    super::advance_to_mode(&mut full_relay);
    let m_step = full_relay
        .plan_sampled_trunk_token(TOKEN_SPACE_READ, " Read")
        .unwrap();
    assert_eq!(m_step.requested_producer_bank, CartridgeBank::OrientTrunk);
    assert_eq!(m_step.producer_bank, CartridgeBank::OrientTrunk);
    assert_eq!(full_relay.phase(), RelayPhase::ModeLabel);
    full_relay.step_trunk_token(TOKEN_CLOSE_BRACKET, "]").unwrap();
    assert_eq!(full_relay.phase(), RelayPhase::PostModePrefill);
    assert_eq!(
        full_relay.active_requested_cartridge_bank(),
        CartridgeBank::ModePlan(Mode::Read)
    );
    assert_eq!(
        full_relay.active_cartridge_bank(),
        CartridgeBank::ModePlan(Mode::Read)
    );
    let post_mode = full_relay
        .flush_harness_prefill(|_| vec![198, 19860, 25])
        .unwrap()
        .unwrap();
    assert_eq!(post_mode.consumer_bank, CartridgeBank::ModePlan(Mode::Read));
    assert_eq!(
        post_mode.requested_consumer_bank(Mode::Read, crate::QwenTurnWireStyle::PostThinkDirect, portia_sql_types::lexer::sql_has_unclosed_quote),
        CartridgeBank::ModePlan(Mode::Read)
    );

    let plan_step = full_relay
        .plan_sampled_trunk_token(1001, " Inspect candidate rows.\n")
        .unwrap();
    assert_eq!(
        plan_step.requested_producer_bank,
        CartridgeBank::ModePlan(Mode::Read)
    );
    assert_eq!(plan_step.producer_bank, CartridgeBank::ModePlan(Mode::Read));
    assert_eq!(
        plan_step.requested_consume_bank,
        CartridgeBank::ModePlan(Mode::Read)
    );
    assert_eq!(plan_step.consume_bank, CartridgeBank::ModePlan(Mode::Read));
    full_relay.flush_harness_prefill(|_| vec![2, 3]).unwrap();
    let pay_step = full_relay
        .plan_sampled_trunk_token(2001, "SELECT 1;\n</sql>")
        .unwrap();
    assert_eq!(
        pay_step.requested_producer_bank,
        CartridgeBank::ModePayload(Mode::Read)
    );
    assert_eq!(
        pay_step.producer_bank,
        CartridgeBank::ModePayload(Mode::Read)
    );
    assert_eq!(pay_step.requested_consume_bank, CartridgeBank::Base);
    assert_eq!(pay_step.consume_bank, CartridgeBank::Base);
    let completed_full = full_relay.into_completed_turn(|_| vec![4, 5]).unwrap();
    verify_single_pen_schedule(&completed_full.spans, portia_sql_types::lexer::sql_has_unclosed_quote).unwrap();
    verify_single_pen_schedule(&completed_full.spans[..completed_full.spans.len() - 1], portia_sql_types::lexer::sql_has_unclosed_quote).unwrap();

    let policy =
        BankResolutionPolicy::from_manifest_wire_keys(["ModePlan:Probe", "Prefill:Schema"]);
    assert_eq!(
        policy.resolve(CartridgeBank::ModePlan(Mode::Probe)),
        CartridgeBank::ModePlan(Mode::Probe)
    );
    assert_eq!(
        policy.resolve(CartridgeBank::ModePlan(Mode::Read)),
        CartridgeBank::Base
    );
    let mounted_set: BTreeSet<CartridgeBank> = [
        CartridgeBank::OrientTrunk,
        CartridgeBank::ModePayload(Mode::Read),
    ]
    .into_iter()
    .collect();
    assert_eq!(
        CartridgeBank::ModePlan(Mode::Write).resolve_runtime_bank(&mounted_set),
        CartridgeBank::Base
    );
    assert_eq!(
        CartridgeBank::ModePlan(Mode::Read).resolve_runtime_bank(&mounted_set),
        CartridgeBank::Base
    );

    let mut unpatched =
        RelayMachine::with_bank_resolution(BankResolutionPolicy::UnpatchedBaseTrunk, portia_sql_types::lexer::sql_has_unclosed_quote);
    unpatched.flush_harness_prefill(|_| vec![1]).unwrap();
    super::advance_to_mode(&mut unpatched);
    unpatched.step_trunk_token(TOKEN_SPACE_READ, " Read").unwrap();
    unpatched.step_trunk_token(TOKEN_CLOSE_BRACKET, "]").unwrap();
    assert_eq!(
        unpatched.active_requested_cartridge_bank(),
        CartridgeBank::ModePlan(Mode::Read)
    );
    assert_eq!(unpatched.active_cartridge_bank(), CartridgeBank::Base);
    unpatched.flush_harness_prefill(|_| vec![2]).unwrap();
    unpatched
        .step_trunk_token(100, " Plan on base.\n")
        .unwrap();
    unpatched.flush_harness_prefill(|_| vec![3]).unwrap();
    unpatched
        .step_trunk_token(200, "SELECT 1;\n</sql>")
        .unwrap();
    let completed_unpatched = unpatched.into_completed_turn(|_| vec![4]).unwrap();
    for s in &completed_unpatched.spans {
        assert_eq!(s.consumer_bank, CartridgeBank::Base);
        if let Some(prod) = s.producer_bank {
            assert_eq!(prod, CartridgeBank::Base);
        }
    }
    verify_single_pen_schedule(&completed_unpatched.spans, portia_sql_types::lexer::sql_has_unclosed_quote).unwrap();

    let index = |phase| completed_full.spans.iter().position(|span| span.phase == phase).unwrap();
    let post_mode_index = index(RelayPhase::PostModePrefill);
    let plan_index = index(RelayPhase::PlanBody);
    let post_plan_index = index(RelayPhase::PostPlanPrefill);
    let payload_index = index(RelayPhase::PayloadBody);

    for prefix_len in 1..=payload_index {
        let truncated = &completed_full.spans[..prefix_len];
        assert!(verify_single_pen_schedule(truncated, portia_sql_types::lexer::sql_has_unclosed_quote).is_err());
    }

    let mut skipped_post_mode = completed_full.spans.clone();
    skipped_post_mode.remove(post_mode_index);
    for (i, s) in skipped_post_mode.iter_mut().enumerate() {
        s.step_index = i;
    }
    assert!(verify_single_pen_schedule(&skipped_post_mode, portia_sql_types::lexer::sql_has_unclosed_quote).is_err());

    let mut skipped_post_plan = completed_full.spans.clone();
    skipped_post_plan.remove(post_plan_index);
    for (i, s) in skipped_post_plan.iter_mut().enumerate() {
        s.step_index = i;
    }
    assert!(verify_single_pen_schedule(&skipped_post_plan, portia_sql_types::lexer::sql_has_unclosed_quote).is_err());

    let mut swapped_plan_and_payload = completed_full.spans.clone();
    swapped_plan_and_payload.swap(plan_index, payload_index);
    for (i, s) in swapped_plan_and_payload.iter_mut().enumerate() {
        s.step_index = i;
    }
    assert!(verify_single_pen_schedule(&swapped_plan_and_payload, portia_sql_types::lexer::sql_has_unclosed_quote).is_err());

    let mut mismatched_payload_mode = completed_full.spans.clone();
    mismatched_payload_mode[post_plan_index].consumer_bank = CartridgeBank::ModePayload(Mode::Write);
    mismatched_payload_mode[payload_index].producer_bank = Some(CartridgeBank::ModePayload(Mode::Write));
    assert!(verify_single_pen_schedule(&mismatched_payload_mode, portia_sql_types::lexer::sql_has_unclosed_quote).is_err());

    let mut mismatched_plan_mode = completed_full.spans.clone();
    mismatched_plan_mode[post_mode_index].consumer_bank = CartridgeBank::ModePlan(Mode::Write);
    mismatched_plan_mode[plan_index].producer_bank = Some(CartridgeBank::ModePlan(Mode::Write));
    mismatched_plan_mode[plan_index].consumer_bank = CartridgeBank::ModePlan(Mode::Write);
    assert!(verify_single_pen_schedule(&mismatched_plan_mode, portia_sql_types::lexer::sql_has_unclosed_quote).is_err());

    let mut mismatched_plan_prod_cons = completed_full.spans.clone();
    mismatched_plan_prod_cons[plan_index].consumer_bank = CartridgeBank::Base;
    assert!(verify_single_pen_schedule(&mismatched_plan_prod_cons, portia_sql_types::lexer::sql_has_unclosed_quote).is_err());

    let mut unclosed_payload = completed_full.spans[..completed_full.spans.len() - 1].to_vec();
    unclosed_payload.last_mut().unwrap().text = "SELECT 1;".to_string();
    assert!(verify_single_pen_schedule(&unclosed_payload, portia_sql_types::lexer::sql_has_unclosed_quote).is_err());
}

#[test]
fn close_tag_scanner_follows_prose_vs_json_payload_syntax_for_result_abstain_and_ask() {
    let result_prose = "Rack width is 24\" in bay 3.\n</to_user>";
    assert!(!has_completed_close_tag_outside_literals(
        result_prose,
        Mode::Result, portia_sql_types::lexer::sql_has_unclosed_quote
    ));
    assert!(has_completed_close_tag_outside_literals(
        result_prose,
        Mode::Abstain, portia_sql_types::lexer::sql_has_unclosed_quote
    ));

    let mut m_result = RelayMachine::new(portia_sql_types::lexer::sql_has_unclosed_quote);
    m_result.flush_harness_prefill(|_| vec![1]).unwrap();
    super::advance_to_mode(&mut m_result);
    m_result.step_trunk_token(10, " Result]").unwrap();
    m_result.flush_harness_prefill(|_| vec![2]).unwrap();
    m_result
        .step_trunk_token(11, " Answer directly.\n")
        .unwrap();
    m_result.flush_harness_prefill(|_| vec![3]).unwrap();
    m_result
        .step_trunk_token(12, "Rack width is 24 inches in bay 3.\n</result>")
        .unwrap();
    assert_eq!(m_result.phase(), RelayPhase::TurnComplete);
    assert!(m_result.into_completed_turn(|_| vec![4]).is_err());

    let ask_json_unclosed =
        "{\"select\":\"Ignore </to_user> literal?\",\"options\":[\"ALLOW\",\"DENY\"]}";
    assert!(!has_completed_close_tag_outside_literals(
        ask_json_unclosed,
        Mode::Ask, portia_sql_types::lexer::sql_has_unclosed_quote
    ));
    let ask_json_closed =
        "{\"select\":\"Ignore </to_user> literal?\",\"options\":[\"ALLOW\",\"DENY\"]}\n</to_user>";
    assert!(has_completed_close_tag_outside_literals(
        ask_json_closed,
        Mode::Ask, portia_sql_types::lexer::sql_has_unclosed_quote
    ));

    let mut m_ask = RelayMachine::new(portia_sql_types::lexer::sql_has_unclosed_quote);
    m_ask.flush_harness_prefill(|_| vec![1]).unwrap();
    super::advance_to_mode(&mut m_ask);
    m_ask.step_trunk_token(20, " Ask]").unwrap();
    m_ask.flush_harness_prefill(|_| vec![2]).unwrap();
    m_ask
        .step_trunk_token(21, " Request operator clarification.\n")
        .unwrap();
    m_ask.flush_harness_prefill(|_| vec![3]).unwrap();
    m_ask
        .step_trunk_token(22, "{\"select\":\"Ignore </to_user> literal?\",")
        .unwrap();
    assert_eq!(m_ask.phase(), RelayPhase::PayloadBody);
    m_ask
        .step_trunk_token(23, "\"options\":[\"ALLOW\",\"DENY\"]}\n</to_user>")
        .unwrap();
    assert_eq!(m_ask.phase(), RelayPhase::TurnComplete);
    let done_ask = m_ask.into_completed_turn(|_| vec![4]).unwrap();
    assert_eq!(done_ask.mode, Mode::Ask);
    assert_eq!(
        done_ask.payload,
        "{\"select\":\"Ignore </to_user> literal?\",\"options\":[\"ALLOW\",\"DENY\"]}"
    );
}
