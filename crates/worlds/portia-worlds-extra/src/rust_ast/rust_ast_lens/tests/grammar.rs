use crate::rust_ast::rust_ast_lens::scenario::AnsweredAffordance;
use crate::rust_ast::rust_ast_lens::*;
use crate::rust_ast::spec::{
    arb_domain, arb_scenario_language, DialogicCodingAffordance, RustDomain, RustFixture,
    ScenarioLanguage,
};
use portia_core::relay::{GrammarCartridgeSpec, PayloadGrammarAutomaton};
use portia_core::Mode;
use proptest::prelude::*;

#[test]
fn rust_ast_hole_grammar_cartridge_and_active_span_cartridge_constrain_payload_body() {
    use portia_core::relay::{RelayMachine, RelayPhase, SpanCartridge};
    use portia_core::CartridgeBank;

    let coord = RustFixture::new(
        ScenarioLanguage::English,
        RustDomain::OrbitalConstellation,
        8,
        0x5500_0001,
    );
    let spec = coord.build_cleanroom_rust_hylo_spec();
    let (crate_name, _) = RustDomain::OrbitalConstellation.approved_ecosystem_crate();
    let cartridge = RustAstHoleGrammarCartridge::from_rust_source(
        &spec.ast_valid_token_zero_skeleton,
        Some(crate_name.to_string()),
    )
    .expect("cartridge from skeleton");
    assert_eq!(cartridge.hole_fn_names.len(), spec.todo_holes.len());
    let first_fn = &cartridge.hole_fn_names[0];

    let probe_spec = cartridge.grammar_cartridge_spec(Mode::Probe);
    assert!(
        matches!(probe_spec, GrammarCartridgeSpec::LarkGrammar(ref s) if s.contains("outline"))
    );

    let read_spec = cartridge.grammar_cartridge_spec(Mode::Read);
    assert!(matches!(read_spec, GrammarCartridgeSpec::LarkGrammar(ref s) if s.contains(first_fn)));

    let write_spec = cartridge.grammar_cartridge_spec(Mode::Write);
    assert!(matches!(
        write_spec,
        GrammarCartridgeSpec::LarkGrammar(ref s)
            if s.contains("hole_fn_name \" => \" hole_body")
                && s.contains(first_fn)
                && s.contains("approved_crate::")
    ));

    assert_eq!(
        cartridge.grammar_cartridge_spec(Mode::Result),
        GrammarCartridgeSpec::JsonSchema(portia_sql_types::ResultPayload::json_schema())
    );
    for free_mode in [Mode::Ask, Mode::Abstain] {
        assert_eq!(
            cartridge.grammar_cartridge_spec(free_mode),
            GrammarCartridgeSpec::Unconstrained
        );
    }

    let mut relay = RelayMachine::new(portia_sql_types::lexer::sql_has_unclosed_quote);
    assert_eq!(
        relay.active_span_cartridge(&cartridge),
        SpanCartridge::unconstrained(CartridgeBank::Base)
    );
    relay.flush_harness_prefill(|_| vec![1]).unwrap();
    assert_eq!(relay.phase(), RelayPhase::ThinkingBody);
    relay.force_thinking_close().unwrap();
    relay.flush_harness_prefill(|_| vec![4]).unwrap();
    assert_eq!(relay.phase(), RelayPhase::ModeLabel);
    assert_eq!(
        relay.active_span_cartridge(&cartridge),
        SpanCartridge::new(
            CartridgeBank::OrientTrunk,
            GrammarCartridgeSpec::LiteralSet(portia_core::NonEmptyLiterals::try_new(
                Mode::ALL.iter().flat_map(|m| [format!(" {}]", m.as_str()), format!(" {}]\n", m.as_str())]).collect(),
            ).unwrap()),
        )
    );
    relay.step_trunk_token(10, " Write]").unwrap();
    relay.flush_harness_prefill(|_| vec![2]).unwrap();
    assert_eq!(relay.phase(), RelayPhase::PlanBody);
    assert_eq!(
        relay.active_span_cartridge(&cartridge),
        SpanCartridge::new(
            CartridgeBank::Base,
            GrammarCartridgeSpec::lark(
                portia_core::relay::PLAN_BODY_SINGLE_LINE_LARK
            ),
        )
    );
    relay
        .step_trunk_token(20, " Fill the first hole.\n")
        .unwrap();
    relay.flush_harness_prefill(|_| vec![3]).unwrap();
    assert_eq!(relay.phase(), RelayPhase::PayloadBody);
    assert_eq!(
        relay.active_span_cartridge(&cartridge),
        SpanCartridge::new(
            CartridgeBank::ModePayload(Mode::Write),
            cartridge.grammar_cartridge_spec(Mode::Write),
        )
    );
}

#[test]
fn record_live_user_clarification_and_step_turn_never_invent_blanket_simulated_answers() {
    let coord = RustFixture::new(
        ScenarioLanguage::English,
        RustDomain::OrbitalConstellation,
        8,
        0x6600_0001,
    );
    let spec = coord.build_cleanroom_rust_hylo_spec();
    let (crate_name, _) = RustDomain::OrbitalConstellation.approved_ecosystem_crate();

    let mut nursery_session = UnifiedRustAstScenarioSession::new(spec.clone()).unwrap();
    let unrelated = nursery_session.step_turn(Mode::Ask, "What time is the deployment window?");
    assert!(unrelated.is_ok());
    assert_eq!(unrelated.tool_response, None);
    assert!(!nursery_session
        .answered
        .contains(&AnsweredAffordance::Clarification));
    assert!(!nursery_session
        .answered
        .contains(&AnsweredAffordance::CrateRequest));
    assert!(!nursery_session
        .answered
        .contains(&AnsweredAffordance::ScaffoldReview));
    assert!(nursery_session.approved_crates.is_empty());

    let partial =
        nursery_session.simulate_nursery_operator_ask("Could you clarify the underflow behavior?");
    assert!(partial.is_ok());
    assert!(partial
        .tool_response
        .as_deref()
        .unwrap_or_default()
        .contains("[CLARIFIED"));
    assert!(nursery_session
        .answered
        .contains(&AnsweredAffordance::Clarification));
    assert!(!nursery_session
        .answered
        .contains(&AnsweredAffordance::CrateRequest));
    assert!(!nursery_session
        .answered
        .contains(&AnsweredAffordance::ScaffoldReview));
    assert!(nursery_session.approved_crates.is_empty());

    let mut live_spec = spec.clone();
    live_spec.dialogic_affordances = vec![DialogicCodingAffordance::ReviewScaffoldBeforeFanout {
        todo_hole_names: spec.todo_holes.iter().map(|h| h.fn_name.clone()).collect(),
    }];
    let mut live_session = UnifiedRustAstScenarioSession::new(live_spec).unwrap();
    let live_out = live_session
        .record_live_user_clarification("Which error message should empty input return?");
    assert!(live_out.is_ok());
    assert_eq!(live_out.tool_response, None);
    assert_eq!(live_out.response_bytes, 0);
    assert!(live_session
        .answered
        .contains(&AnsweredAffordance::Clarification));
    assert!(!live_session
        .answered
        .contains(&AnsweredAffordance::CrateRequest));
    assert!(!live_session
        .answered
        .contains(&AnsweredAffordance::ScaffoldReview));
    assert!(!live_session.approved_crates.contains(crate_name));

    let live_scaf =
        live_session.record_live_user_clarification("May we review the scaffold before fanout?");
    assert_eq!(live_scaf.tool_response, None);
    assert!(live_session
        .answered
        .contains(&AnsweredAffordance::ScaffoldReview));
    assert!(!live_session
        .answered
        .contains(&AnsweredAffordance::CrateRequest));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    #[test]
    fn prop_unified_rust_ast_scenario_session_clears_across_languages_and_domains(
        lang in arb_scenario_language(),
        skin in arb_domain(),
        hole_count in 3usize..=10,
        seed in any::<u64>(),
    ) {
        let stress = hole_count;
        let coord = RustFixture::new(lang, skin, stress, seed);
        let spec = coord.build_cleanroom_rust_hylo_spec();

        let mut session = UnifiedRustAstScenarioSession::new(spec.clone()).unwrap();
        let init_cart = session.hole_grammar_cartridge();
        prop_assert_eq!(init_cart.hole_fn_names.len(), hole_count);
        prop_assert!(init_cart.grammar_cartridge_spec(Mode::Write).is_constrained());
        prop_assert!(init_cart.grammar_cartridge_spec(Mode::Result).is_constrained());

        let p_out = session.step_turn(Mode::Probe, "outline");
        prop_assert!(p_out.is_ok());
        prop_assert_eq!(p_out.remaining_todo_holes, hole_count);

        let (crate_name, _) = skin.approved_ecosystem_crate();
        let ask_out = session.step_turn(
            Mode::Ask,
            &format!("Clarify underflow invariant and request crate {crate_name}"),
        );
        prop_assert!(ask_out.is_ok());

        for (idx, hole) in spec.todo_holes.iter().enumerate() {
            let r_out = session.step_turn(Mode::Read, &hole.fn_name);
            prop_assert!(r_out.is_ok());
            let w_out = session.step_turn(
                Mode::Write,
                &format!(
                    "{} => approved_crate::eval_domain_step(input_metric, guard_clause, {idx}usize)",
                    hole.fn_name
                ),
            );
            prop_assert!(w_out.is_ok());
            prop_assert_eq!(w_out.remaining_todo_holes, hole_count - (idx + 1));
        }

        let final_cart = session.hole_grammar_cartridge();
        prop_assert_eq!(final_cart.grammar_cartridge_spec(Mode::Result), init_cart.grammar_cartridge_spec(Mode::Result));
        let invalid = session.clone().step_turn(Mode::Result, r#"{"status":"OK"}"#);
        prop_assert!(!invalid.is_ok());
        prop_assert!(!invalid.episode_summary.unwrap().cleared);
        let cursor = session.clone().step_turn(Mode::Result, "RETURN rows\nSummary: All holes filled.");
        prop_assert!(!cursor.is_ok());
        prop_assert!(!cursor.episode_summary.unwrap().cleared);
        let fin = session.step_turn(Mode::Result, r#"{"rows":[],"summary":"Filled all holes."}"#);
        prop_assert!(fin.is_ok());
        prop_assert!(fin.episode_summary.unwrap().cleared);
    }
}

#[test]
fn cst_extract_classifies_test_attributes_via_syn_path_segments() {
    let src = r#"
#[doc = "latest specification"]
#[allow(dead_code, clippy::contest_name)]
pub fn prod_fn() -> u32 {
    todo!("implement prod_fn")
}

#[tokio::test]
async fn async_suite_fn() {
    assert_eq!(1, 1);
}

#[test_case(1 ; "base")]
fn parameterized_fn(x: u32) {
    let _ = x;
}
"#;
    let outline = format_rust_ast_outline("attr_mod", src).expect("outline must parse");
    assert!(
        outline.contains("[Fn `prod_fn`"),
        "prod_fn was misclassified as TestFn: {outline}"
    );
    assert!(
        outline.contains("[TestFn `async_suite_fn`"),
        "missing TestFn on #[tokio::test]: {outline}"
    );
    assert!(
        outline.contains("[TestFn `parameterized_fn`"),
        "missing TestFn on #[test_case]: {outline}"
    );
}
