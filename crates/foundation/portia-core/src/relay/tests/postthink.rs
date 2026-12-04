use crate::bpe::{QWEN3_IM_END, QWEN3_THINK_CLOSE, TOKEN_CLOSE_BRACKET, TOKEN_IM_END, TOKEN_NEWLINE, TOKEN_THINK_CLOSE};
use crate::proptest_support::qwen_token_fixtures::{TOKEN_SPACE_PROBE, TOKEN_SPACE_READ};
use crate::machine::{
    ConsumeTokenReply, IndexedContinuation, PrefillReply, SampleTokenReply, TurnCoalgebraStep,
};
use crate::relay::protocol::{QwenChatMlProtocol, QwenTurnGrammarSpec, WireProtocol};
use crate::relay::*;
use crate::{CartridgeBank, CoreProtocolError, LayerMap, Mode, PenOwner, RouteTag, SiteMap};
use proptest::prelude::*;
use std::collections::BTreeMap;

fn split_utf8_chunks(s: &str, cuts: &[usize]) -> Vec<String> {
    let char_offsets: Vec<usize> = s.char_indices().map(|(i, _)| i).collect();
    if char_offsets.is_empty() {
        return Vec::new();
    }
    let mut split_bytes: Vec<usize> = cuts
        .iter()
        .map(|&c| char_offsets[c % char_offsets.len()])
        .filter(|&b| b > 0 && b < s.len())
        .collect();
    split_bytes.sort_unstable();
    split_bytes.dedup();
    let mut out = Vec::with_capacity(split_bytes.len() + 1);
    let mut prev = 0;
    for b in split_bytes {
        out.push(s[prev..b].to_string());
        prev = b;
    }
    out.push(s[prev..].to_string());
    out
}

#[test]
fn post_think_direct_full_turn_dfa_locks_banks_and_preserves_exact_think_bytes() {
    let mut relay = RelayMachine::with_wire_style(
        BankResolutionPolicy::AllRequestedMounted,
        QwenTurnWireStyle::PostThinkDirect, portia_sql_types::lexer::sql_has_unclosed_quote
    );
    assert_eq!(relay.wire_style(), QwenTurnWireStyle::PostThinkDirect);
    assert_eq!(relay.phase(), RelayPhase::TurnOpenPrefill);
    assert_eq!(relay.active_pen(), PenOwner::HarnessPen);
    assert_eq!(relay.active_requested_cartridge_bank(), CartridgeBank::ThinkingStance);
    assert_eq!(
        relay.active_span_cartridge(&UnconstrainedGrammarCartridge),
        SpanCartridge::unconstrained(CartridgeBank::ThinkingStance)
    );

    let open_span = relay
        .flush_harness_prefill(|_| vec![248045, 74455, 198, 248068, 198])
        .unwrap()
        .unwrap();
    assert_eq!(open_span.text, POST_THINK_TURN_OPEN_PREFILL);
    assert_eq!(open_span.consumer_bank, CartridgeBank::ThinkingStance);
    assert_eq!(
        open_span.requested_consumer_bank(Mode::Read, QwenTurnWireStyle::PostThinkDirect, portia_sql_types::lexer::sql_has_unclosed_quote),
        CartridgeBank::ThinkingStance
    );
    assert_eq!(relay.phase(), RelayPhase::ThinkingBody);
    assert_eq!(relay.active_pen(), PenOwner::PayloadPen);
    assert_eq!(relay.active_requested_cartridge_bank(), CartridgeBank::ThinkingStance);
    assert_eq!(
        relay.active_span_cartridge(&UnconstrainedGrammarCartridge),
        SpanCartridge::unconstrained(CartridgeBank::ThinkingStance)
    );

    let t1 = relay
        .plan_sampled_trunk_token(101, "Inspect schema first.\nSecond line with ] and Plan:.\n")
        .unwrap();
    assert_eq!(t1.requested_producer_bank, CartridgeBank::ThinkingStance);
    assert_eq!(t1.producer_bank, CartridgeBank::ThinkingStance);
    assert_eq!(t1.requested_consume_bank, CartridgeBank::ThinkingStance);
    assert_eq!(t1.consume_bank, CartridgeBank::ThinkingStance);
    assert_eq!(t1.phase_after, RelayPhase::ThinkingBody);

    let t2 = relay
        .plan_sampled_trunk_token(TOKEN_THINK_CLOSE, "</think>")
        .unwrap();
    assert_eq!(t2.requested_producer_bank, CartridgeBank::ThinkingStance);
    assert_eq!(t2.requested_consume_bank, CartridgeBank::ThinkingStance);
    assert_eq!(t2.phase_after, RelayPhase::PostThinkingPrefill);
    assert_eq!(
        t2.span.requested_producer_bank(Mode::Read),
        Some(CartridgeBank::ThinkingStance)
    );
    assert_eq!(
        t2.span.requested_consumer_bank(Mode::Read, QwenTurnWireStyle::PostThinkDirect, portia_sql_types::lexer::sql_has_unclosed_quote),
        CartridgeBank::ThinkingStance
    );

    assert_eq!(relay.active_pen(), PenOwner::HarnessPen);
    assert_eq!(
        relay.active_requested_cartridge_bank(),
        CartridgeBank::OrientTrunk
    );
    let post_think = relay
        .flush_harness_prefill(|_| vec![198, 58, 22098, 25])
        .unwrap()
        .unwrap();
    assert_eq!(post_think.text, POST_THINK_MODE_OPEN_FRAMING);
    assert_eq!(post_think.consumer_bank, CartridgeBank::OrientTrunk);
    assert_eq!(relay.phase(), RelayPhase::ModeLabel);

    let m1 = relay
        .plan_sampled_trunk_token(TOKEN_SPACE_READ, " Read")
        .unwrap();
    assert_eq!(m1.phase_after, RelayPhase::ModeLabel);
    let m2 = relay
        .plan_sampled_trunk_token(TOKEN_CLOSE_BRACKET, "]")
        .unwrap();
    assert_eq!(m2.phase_after, RelayPhase::PostModePrefill);
    assert_eq!(relay.selected_mode(), Some(Mode::Read));
    assert_eq!(
        relay.active_requested_cartridge_bank(),
        CartridgeBank::ModePlan(Mode::Read)
    );
    let post_mode = relay.flush_harness_prefill(|text| {
        assert_eq!(text, "\nPlan:");
        vec![10, 80, 108, 97, 110, 58]
    }).unwrap().unwrap();
    assert_eq!(post_mode.token_ids, [10, 80, 108, 97, 110, 58]);
    assert_eq!(post_mode.consumer_bank, CartridgeBank::ModePlan(Mode::Read));
    assert_eq!(relay.phase(), RelayPhase::PlanBody);
    assert_eq!(relay.plan_buf(), "");
    relay.step_trunk_token(110, " Inspect item IDs.").unwrap();
    relay.step_trunk_token(TOKEN_NEWLINE, "\n").unwrap();
    assert_eq!(relay.phase(), RelayPhase::PostPlanPrefill);

    let post_plan = relay
        .flush_harness_prefill(|_| vec![248058, 198])
        .unwrap()
        .unwrap();
    assert_eq!(post_plan.text, "<sql>\n");
    assert_eq!(
        post_plan.consumer_bank,
        CartridgeBank::ModePayload(Mode::Read)
    );
    assert_eq!(relay.phase(), RelayPhase::PayloadBody);

    let p_step = relay
        .plan_sampled_trunk_token(501, "SELECT id FROM items;\n</sql>")
        .unwrap();
    assert_eq!(
        p_step.producer_bank,
        CartridgeBank::ModePayload(Mode::Read)
    );
    assert_eq!(p_step.consume_bank, CartridgeBank::Base);
    assert_eq!(relay.phase(), RelayPhase::TurnComplete);

    let completed = relay.into_completed_turn(|_| vec![248046, 198]).unwrap();
    assert_eq!(completed.mode, Mode::Read);
    assert_eq!(completed.route, RouteTag::ToDatabase);
    assert_eq!(
        completed.thinking,
        "Inspect schema first.\nSecond line with ] and Plan:.\n"
    );
    assert_eq!(completed.plan, "Inspect item IDs.");
    assert_eq!(completed.full_wire_text.matches("</think>").count(), 1);
    assert_eq!(completed.payload, "SELECT id FROM items;");
    assert_eq!(
        completed.full_wire_text,
        "<|im_start|>assistant\n<think>\nInspect schema first.\nSecond line with ] and Plan:.\n</think>\n\n[MODE: Read]\nPlan: Inspect item IDs.\n<sql>\nSELECT id FROM items;\n</sql><|im_end|>\n"
    );
    verify_single_pen_schedule(&completed.spans, portia_sql_types::lexer::sql_has_unclosed_quote).unwrap();
    verify_single_pen_schedule(&completed.spans[..completed.spans.len() - 1], portia_sql_types::lexer::sql_has_unclosed_quote).unwrap();
}

#[test]
fn batched_step_thinking_body_span_and_stop_token_rejection_hold() {
    let mut batched = RelayMachine::with_wire_style(
        BankResolutionPolicy::UnpatchedBaseTrunk,
        QwenTurnWireStyle::PostThinkDirect, portia_sql_types::lexer::sql_has_unclosed_quote
    );
    batched.flush_harness_prefill(|_| vec![1, 2]).unwrap();
    for (ids, text, close_id, piece) in [
        (vec![11], "note", Some(TOKEN_NEWLINE), "</think>"),
        (vec![11], "note", Some(QWEN3_THINK_CLOSE), "</think>"),
        (vec![11], "note", Some(TOKEN_THINK_CLOSE), "note"),
        (vec![11], "note", None, "</think>"),
        (vec![TOKEN_THINK_CLOSE], "note</think>", None, ""),
        (vec![TOKEN_THINK_CLOSE], "note", Some(TOKEN_THINK_CLOSE), "</think>"),
    ] {
        assert!(matches!(batched.step_thinking_body_span(ids, text, close_id, piece),
            Err(CoreProtocolError::BoundaryViolation(_))));
        assert_eq!(batched.phase(), RelayPhase::ThinkingBody);
    }
    let span = batched
        .step_thinking_body_span(
            vec![11, 12],
            "Reason over joins.\n",
            Some(TOKEN_THINK_CLOSE),
            "</think>",
        )
        .unwrap();
    assert_eq!(span.phase, RelayPhase::ThinkingBody);
    assert_eq!(span.producer_bank, Some(CartridgeBank::Base));
    assert_eq!(span.consumer_bank, CartridgeBank::Base);
    assert_eq!(span.token_ids, vec![11, 12, TOKEN_THINK_CLOSE]);
    assert_eq!(batched.phase(), RelayPhase::PostThinkingPrefill);
    batched.flush_harness_prefill(|_| vec![3]).unwrap();
    batched
        .step_trunk_token(TOKEN_SPACE_PROBE, " Probe")
        .unwrap();
    batched.step_trunk_token(TOKEN_CLOSE_BRACKET, "]").unwrap();
    batched.flush_harness_prefill(|_| vec![4]).unwrap();
    batched.step_trunk_token(56, " Inspect table names.\n").unwrap();
    batched.flush_harness_prefill(|_| vec![7]).unwrap();
    for tail in [" ", "\n", "\t", "<|im_end|>"] {
        assert!(matches!(batched.step_trunk_token(55, &format!("SHOW TABLES;\n</sql>{tail}")),
            Err(CoreProtocolError::BoundaryViolation(_))));
        assert_eq!(batched.phase(), RelayPhase::PayloadBody);
    }
    batched
        .step_trunk_token(55, "SHOW TABLES;\n</sql>")
        .unwrap();
    let done = batched.into_completed_turn(|_| vec![5]).unwrap();
    assert_eq!(done.thinking, "Reason over joins.\n");
    assert_eq!(done.plan, "Inspect table names.");
    verify_single_pen_schedule(&done.spans, portia_sql_types::lexer::sql_has_unclosed_quote).unwrap();

    // Unclosed <think> hitting <|im_end|> fails closed cleanly with BoundaryViolation.
    for (bad_tid, bad_piece) in [
        (TOKEN_IM_END, "<|im_end|>"),
        (QWEN3_IM_END, "<|im_end|>"),
        (999, "partial <|im_end|>"),
    ] {
        let mut r = RelayMachine::with_wire_style(
            BankResolutionPolicy::AllRequestedMounted,
            QwenTurnWireStyle::PostThinkDirect, portia_sql_types::lexer::sql_has_unclosed_quote
        );
        r.flush_harness_prefill(|_| vec![1]).unwrap();
        let err = r.step_trunk_token(bad_tid, bad_piece).unwrap_err();
        assert!(matches!(err, CoreProtocolError::BoundaryViolation(_)));
    }

    let mut r_batch_bad = RelayMachine::with_wire_style(
        BankResolutionPolicy::AllRequestedMounted,
        QwenTurnWireStyle::PostThinkDirect, portia_sql_types::lexer::sql_has_unclosed_quote
    );
    r_batch_bad.flush_harness_prefill(|_| vec![1]).unwrap();
    assert!(matches!(
        r_batch_bad.step_thinking_body_span(
            vec![TOKEN_IM_END],
            "oops",
            Some(TOKEN_THINK_CLOSE),
            "</think>"
        ),
        Err(CoreProtocolError::BoundaryViolation(_))
    ));
}

#[test]
fn verify_single_pen_schedule_rejects_malformed_ooda_turns() {
    let mut post_relay = RelayMachine::with_wire_style(
        BankResolutionPolicy::AllRequestedMounted,
        QwenTurnWireStyle::PostThinkDirect, portia_sql_types::lexer::sql_has_unclosed_quote
    );
    post_relay.flush_harness_prefill(|_| vec![1]).unwrap();
    post_relay
        .step_thinking_body_span(vec![2], "Think.\n", Some(TOKEN_THINK_CLOSE), "</think>")
        .unwrap();
    post_relay.flush_harness_prefill(|_| vec![3]).unwrap();
    post_relay
        .step_trunk_token(TOKEN_SPACE_READ, " Read")
        .unwrap();
    post_relay.step_trunk_token(TOKEN_CLOSE_BRACKET, "]").unwrap();
    post_relay.flush_harness_prefill(|_| vec![4]).unwrap();
    post_relay.step_trunk_token(98, " Check rows.\n").unwrap();
    post_relay.flush_harness_prefill(|_| vec![99]).unwrap();
    post_relay
        .step_trunk_token(5, "SELECT 1;\n</sql>")
        .unwrap();
    let post_done = post_relay.into_completed_turn(|_| vec![6]).unwrap();
    verify_single_pen_schedule(&post_done.spans, portia_sql_types::lexer::sql_has_unclosed_quote).unwrap();
    let mut trailing_payload_bytes = post_done.spans.clone();
    trailing_payload_bytes.iter_mut()
        .find(|span| span.phase == RelayPhase::PayloadBody)
        .unwrap()
        .text.push('\n');
    assert!(verify_single_pen_schedule(&trailing_payload_bytes, portia_sql_types::lexer::sql_has_unclosed_quote).is_err());
    let mut extra = post_done.spans.clone();
    extra.insert(2, extra[1].clone());
    extra[2].text.clear();
    extra[2].token_ids = vec![77];
    for (index, span) in extra.iter_mut().enumerate() {
        span.step_index = index;
    }
    assert!(verify_single_pen_schedule(&extra, portia_sql_types::lexer::sql_has_unclosed_quote).unwrap_err().to_string().contains("after exact </think>"));

    // 1. TurnOpenPrefill under OrientTrunk followed by ThinkingBody must fail.
    let mut bad_open_bank = post_done.spans.clone();
    bad_open_bank[0].consumer_bank = CartridgeBank::OrientTrunk;
    assert!(verify_single_pen_schedule(&bad_open_bank, portia_sql_types::lexer::sql_has_unclosed_quote).is_err());

    // 2. POST_THINK_TURN_OPEN_PREFILL jumping straight to ModeLabel without ThinkingBody must fail.
    let mut skipped_thinking = post_done.spans.clone();
    skipped_thinking.drain(1..=2);
    for (idx, s) in skipped_thinking.iter_mut().enumerate() {
        s.step_index = idx;
    }
    assert!(verify_single_pen_schedule(&skipped_thinking, portia_sql_types::lexer::sql_has_unclosed_quote).is_err());

    // 3. A duplicate PostModePrefill + PlanBody before the genuine plan must fail.
    let mut hybrid_with_plan = post_done.spans.clone();
    hybrid_with_plan.insert(
        5,
        PenSpanRecord {
            thinking_budget_forced: false,
            step_index: 5,
            phase: RelayPhase::PostModePrefill,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: CartridgeBank::ModePlan(Mode::Read),
            text: "\nPlan:".to_string(),
            token_ids: vec![198],
        },
    );
    hybrid_with_plan.insert(
        6,
        PenSpanRecord {
            thinking_budget_forced: false,
            step_index: 6,
            phase: RelayPhase::PlanBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(CartridgeBank::ModePlan(Mode::Read)),
            consumer_bank: CartridgeBank::ModePlan(Mode::Read),
            text: " Extra plan.\n".to_string(),
            token_ids: vec![199],
        },
    );
    for (idx, s) in hybrid_with_plan.iter_mut().enumerate() {
        s.step_index = idx;
    }
    assert!(verify_single_pen_schedule(&hybrid_with_plan, portia_sql_types::lexer::sql_has_unclosed_quote).is_err());

    // 4. ThinkingBody on OrientTrunk rather than ThinkingStance must fail.
    let mut wrong_think_bank = post_done.spans.clone();
    wrong_think_bank[1].producer_bank = Some(CartridgeBank::OrientTrunk);
    wrong_think_bank[1].consumer_bank = CartridgeBank::OrientTrunk;
    assert!(verify_single_pen_schedule(&wrong_think_bank, portia_sql_types::lexer::sql_has_unclosed_quote).is_err());

    // 5. ThinkingBody without closing </think> must fail.
    let mut unclosed_think = post_done.spans.clone();
    unclosed_think[1].text = "Think without closing tag".to_string();
    assert!(verify_single_pen_schedule(&unclosed_think, portia_sql_types::lexer::sql_has_unclosed_quote).is_err());
}

#[test]
fn qwen_turn_grammar_spec_and_coalgebra_support_post_think_and_verbatim_scanners() {
    for verbatim in [
        POST_THINK_MODE_OPEN_FRAMING,
        "\n<sql>\n",
        "\n<to_user>\n",
        "\n<result>\n",
    ] {
        assert_eq!(normalize_wire_chunk(verbatim, Some(Mode::Read)), verbatim);
        assert_eq!(
            NormalizedWireChunk::normalize(verbatim, Some(Mode::Read)).as_str(),
            verbatim
        );
    }

    let mut grammars = BTreeMap::new();
    grammars.insert(Mode::Probe, GrammarCartridgeSpec::Unconstrained);
    let default_spec =
        QwenTurnGrammarSpec::try_new(LegalModeSet::new([Mode::Probe]), grammars.clone()).unwrap();
    assert_eq!(default_spec.wire_style(None), QwenTurnWireStyle::PostThinkDirect);
    let default_json = serde_json::to_value(&default_spec).unwrap();
    assert!(default_json.get("wire_style").is_none());

    let post_spec = default_spec
        .clone()
        .with_wire_style(QwenTurnWireStyle::PostThinkDirect);
    let post_json = serde_json::to_string(&post_spec).unwrap();
    let decoded_post: QwenTurnGrammarSpec = serde_json::from_str(&post_json).unwrap();
    assert_eq!(decoded_post.wire_style(None), QwenTurnWireStyle::PostThinkDirect);

    // Pure coalgebra step-through under PostThinkDirect:
    let step0 = QwenChatMlProtocol::begin_turn_coalgebra(
        BankResolutionPolicy::AllRequestedMounted,
        &post_spec,
        None, portia_sql_types::lexer::sql_has_unclosed_quote
    );
    let TurnCoalgebraStep::Prefill { req: r0, cont: c0 } = step0 else {
        panic!("expected TurnOpenPrefill");
    };
    assert_eq!(r0.requested_bank, CartridgeBank::ThinkingStance);
    assert_eq!(r0.chunk.as_str(), POST_THINK_TURN_OPEN_PREFILL);

    let step1 = c0
        .resume(PrefillReply {
            qwen_thinking_tokens: None,
            model_family: None,
            token_ids: vec![1, 2],
            captured_layers: LayerMap::new(),
            captured_sites: SiteMap::new(),
        })
        .unwrap();
    let TurnCoalgebraStep::SampleToken { req: r1, cont: c1 } = step1 else {
        panic!("expected ThinkingBody SampleToken");
    };
    assert_eq!(r1.phase, RelayPhase::ThinkingBody);
    assert_eq!(r1.requested_bank, CartridgeBank::ThinkingStance);
    assert_eq!(r1.grammar_spec, Some(GrammarCartridgeSpec::Unconstrained));

    let step2 = c1
        .resume(SampleTokenReply {
            token_id: TOKEN_THINK_CLOSE,
            token_piece: "</think>".to_string(),
            token_ids: vec![TOKEN_THINK_CLOSE],
        })
        .unwrap();
    let TurnCoalgebraStep::ConsumeToken { req: r2, cont: c2 } = step2 else {
        panic!("expected ThinkingBody ConsumeToken");
    };
    assert_eq!(r2.requested_bank, CartridgeBank::ThinkingStance);
    let step3 = c2
        .resume(ConsumeTokenReply {
            token_ids: vec![TOKEN_THINK_CLOSE],
            captured_layers: LayerMap::new(),
            captured_sites: SiteMap::new(),
        })
        .unwrap();
    let TurnCoalgebraStep::Prefill { req: r3, cont: c3 } = step3 else {
        panic!("expected PostThinkingPrefill");
    };
    assert_eq!(r3.requested_bank, CartridgeBank::OrientTrunk);
    assert_eq!(r3.chunk.as_str(), POST_THINK_MODE_OPEN_FRAMING);

    let step4 = c3
        .resume(PrefillReply {
            qwen_thinking_tokens: None,
            model_family: None,
            token_ids: vec![271, 58, 22098, 25],
            captured_layers: LayerMap::new(),
            captured_sites: SiteMap::new(),
        })
        .unwrap();
    let TurnCoalgebraStep::SampleToken { req: r4, cont: c4 } = step4 else {
        panic!("expected ModeLabel SampleToken");
    };
    assert_eq!(r4.phase, RelayPhase::ModeLabel);
    let step5 = c4
        .resume(SampleTokenReply {
            token_id: TOKEN_SPACE_PROBE,
            token_piece: " Probe".to_string(),
            token_ids: vec![TOKEN_SPACE_PROBE],
        })
        .unwrap();
    let TurnCoalgebraStep::ConsumeToken { cont: c5, .. } = step5 else {
        panic!("expected ModeLabel ConsumeToken");
    };
    let step6 = c5
        .resume(ConsumeTokenReply {
            token_ids: vec![TOKEN_SPACE_PROBE],
            captured_layers: LayerMap::new(),
            captured_sites: SiteMap::new(),
        })
        .unwrap();
    let TurnCoalgebraStep::SampleToken { req: r6, cont: c6 } = step6 else {
        panic!("expected closing-bracket sample after the single mode token");
    };
    assert_eq!(r6.phase, RelayPhase::ModeLabel);
    assert_eq!(r6.requested_bank, CartridgeBank::OrientTrunk);
    let step7 = c6
        .resume(SampleTokenReply {
            token_id: TOKEN_CLOSE_BRACKET,
            token_piece: "]".to_string(),
            token_ids: vec![TOKEN_CLOSE_BRACKET],
        })
        .unwrap();
    let TurnCoalgebraStep::ConsumeToken { cont: c7, .. } = step7 else {
        panic!("expected closing-bracket consumption");
    };
    let step8 = c7
        .resume(ConsumeTokenReply {
            token_ids: vec![TOKEN_CLOSE_BRACKET],
            captured_layers: LayerMap::new(),
            captured_sites: SiteMap::new(),
        })
        .unwrap();
    let TurnCoalgebraStep::Prefill { req: r8, .. } = step8 else {
        panic!("expected PostModePrefill directly after ModeLabel");
    };
    assert_eq!(r8.requested_bank, CartridgeBank::ModePlan(Mode::Probe));
    assert_eq!(r8.chunk.as_str(), "\nPlan:");
}

proptest! {
    #[test]
    fn prop_post_think_direct_chunk_homomorphism_and_schedule_invariants(
        mode_idx in 0usize..6usize,
        use_leading_space in any::<bool>(),
        straddle_think_nl in any::<bool>(),
        straddle_mode_nl in any::<bool>(),
        straddle_plan_route in any::<bool>(),
        think_body in prop_oneof![
            Just(String::new()),
            Just("Single line without trailing newline.".to_string()),
            Just("Multi-line reasoning.\nCheck [MODE: Write] and Plan: fake.\n".to_string()),
            "[A-Za-z0-9_ \\[\\]:.\\n]{1,48}",
        ],
        think_cuts in proptest::collection::vec(0usize..64, 0..8),
        sql_col in "[a-z_]{2,10}",
    ) {
        let mode = Mode::ALL[mode_idx];
        let mut relay = RelayMachine::with_wire_style(
            BankResolutionPolicy::AllRequestedMounted,
            QwenTurnWireStyle::PostThinkDirect, portia_sql_types::lexer::sql_has_unclosed_quote
        );
        relay.flush_harness_prefill(|_| vec![1]).unwrap();

        for (i, ch) in split_utf8_chunks(&think_body, &think_cuts).into_iter().enumerate() {
            relay.step_trunk_token(100 + i as u32, &ch).unwrap();
            prop_assert_eq!(relay.phase(), RelayPhase::ThinkingBody);
        }
        if straddle_think_nl {
            for crossing in ["</think>\n", "</think>\n[MODE:"] {
                prop_assert!(relay.step_trunk_token(TOKEN_THINK_CLOSE, crossing).is_err());
                prop_assert_eq!(relay.phase(), RelayPhase::ThinkingBody);
            }
        }
        relay.step_trunk_token(TOKEN_THINK_CLOSE, "</think>").unwrap();
        prop_assert_eq!(relay.phase(), RelayPhase::PostThinkingPrefill);
        let post_think = relay.flush_harness_prefill(|_| vec![2]).unwrap().unwrap();
        prop_assert_eq!(post_think.text.as_str(), POST_THINK_MODE_OPEN_FRAMING);

        let lead = if use_leading_space { " " } else { "" };
        let trail = if straddle_mode_nl { "\n" } else { "" };
        let mode_emit = format!("{lead}{}]{trail}", mode.as_str());
        let routed = relay.plan_sampled_trunk_token(100, &mode_emit).unwrap();
        prop_assert_eq!(routed.producer_bank, CartridgeBank::OrientTrunk);
        let (expected_mode_bank, remaining_mode_frame) = if straddle_mode_nl {
            (CartridgeBank::ModePlan(mode), "Plan:")
        } else {
            (CartridgeBank::OrientTrunk, "\nPlan:")
        };
        prop_assert_eq!(routed.consume_bank, expected_mode_bank);
        prop_assert_eq!(relay.phase(), RelayPhase::PostModePrefill);
        let post_mode = relay.flush_harness_prefill(|_| vec![3]).unwrap().unwrap();
        prop_assert_eq!(post_mode.text.as_str(), remaining_mode_frame);
        prop_assert_eq!(post_mode.consumer_bank, CartridgeBank::ModePlan(mode));

        let route_open = mode.route_tag().open_tag();
        let plan_piece = if straddle_plan_route {
            " Verify the selection.\n<"
        } else {
            " Verify the selection.\n"
        };
        let plan = relay.plan_sampled_trunk_token(101, plan_piece).unwrap();
        prop_assert_eq!(plan.span.token_ids.as_slice(), &[101]);
        prop_assert_eq!(plan.producer_bank, CartridgeBank::ModePlan(mode));
        prop_assert_eq!(plan.consume_bank, CartridgeBank::ModePlan(mode));
        let post_plan = relay.flush_harness_prefill(|_| vec![4]).unwrap().unwrap();
        let remaining_route_open = if straddle_plan_route { &route_open[1..] } else { route_open };
        prop_assert_eq!(post_plan.text, format!("{remaining_route_open}\n"));

        let payload_body = match mode {
            Mode::Probe | Mode::Read | Mode::Write => format!("SELECT {sql_col} FROM items;"),
            Mode::Ask => format!("Clarify {sql_col}?"),
            Mode::Result => serde_json::json!({"rows": [], "summary": sql_col}).to_string(),
            Mode::Abstain => format!("{{\"field\": \"{sql_col}\"}}"),
        };
        let close_tag = mode.route_tag().close_tag();
        relay.step_trunk_token(400, &format!("{payload_body}\n{close_tag}")).unwrap();
        let completed = relay.into_completed_turn(|_| vec![248046, 198]).unwrap();

        prop_assert_eq!(completed.mode, mode);
        prop_assert_eq!(completed.thinking, think_body);
        prop_assert_eq!(completed.plan, "Verify the selection.");
        prop_assert_eq!(completed.payload, payload_body);
        verify_single_pen_schedule(&completed.spans, portia_sql_types::lexer::sql_has_unclosed_quote).unwrap();
    }
}

#[test]
fn plan_close_preserves_the_sampled_checkpoint_token() {
    for (checkpoint, sampled, piece) in [
        ("Qwen/Qwen3.5-0.8B-Base", 271, "\n\n"),
        ("Qwen/Qwen3.5-0.8B-Base", 4558, " \n\n"),
        ("Qwen/Qwen3.5-0.8B-Base", 1358, "\n\n\n"),
        ("Qwen/Qwen3-0.6B-Base", 4710, " \n\n"),
        ("Qwen/Qwen3-0.6B-Base", 382, ".\n\n"),
        ("Qwen/Qwen3-0.6B-Base", 1406, "\n\n\n"),
    ] {
        let family = checkpoint.parse().unwrap();
        let mut r = RelayMachine::for_qwen_turn(
            BankResolutionPolicy::AllRequestedMounted, QwenTurnWireStyle::PostThinkDirect,
            crate::bpe::QwenThinkingTokens::for_family(Some(&family)), portia_sql_types::lexer::sql_has_unclosed_quote
        );
        r.flush_harness_prefill(|_| vec![1]).unwrap();
        let close = crate::bpe::QwenThinkingTokens::for_family(Some(&family)).think_close;
        r.step_trunk_token(close, "</think>").unwrap();
        r.flush_harness_prefill(|_| vec![271, 58, 22098, 25]).unwrap();
        r.step_trunk_token(10, " Read").unwrap();
        r.step_trunk_token(60, "]").unwrap();
        r.flush_harness_prefill(|_| vec![2]).unwrap();
        r.step_trunk_token(11, " Check.").unwrap();
        let step = r.plan_sampled_trunk_token(sampled, piece).unwrap();
        assert_eq!(step.span.token_ids, [sampled]);
        assert_eq!(step.span.text, piece);
        let route = r.flush_harness_prefill(|_| vec![248058, 198]).unwrap().unwrap();
        assert_eq!(route.text, "<sql>\n");
        assert_eq!(route.consumer_bank, CartridgeBank::ModePayload(Mode::Read));
    }
}
