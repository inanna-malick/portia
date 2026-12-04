use crate::relay::*;
use crate::{CartridgeBank, Mode};
use proptest::prelude::*;

proptest! {
    #[test]
    fn prop_relay_single_pen_schedule_holds_across_all_modes_and_space_variants(
        mode_idx in 0usize..6usize,
        use_leading_space in any::<bool>(),
        use_leading_plan_space in any::<bool>(),
        use_double_newline in any::<bool>(),
        plan_word in "[A-Za-z0-9_][A-Za-z0-9_ ]{2,23}",
        sql_col in "[a-z_]{2,10}",
    ) {
        let mode = Mode::ALL[mode_idx];
        let mut relay = RelayMachine::new(portia_sql_types::lexer::sql_has_unclosed_quote);
        relay.flush_harness_prefill(|_| vec![58, 22098, 25]).unwrap();
        super::advance_to_mode(&mut relay);

        let mode_str = if use_leading_space {
            format!(" {}]", mode.as_str())
        } else {
            format!("{}]", mode.as_str())
        };
        let m_span = relay.step_trunk_token(100, &mode_str).unwrap();
        prop_assert_eq!(m_span.consumer_bank, CartridgeBank::OrientTrunk);

        let post_mode = relay.flush_harness_prefill(|_| vec![198, 19860, 25]).unwrap().unwrap();
        prop_assert_eq!(post_mode.consumer_bank, CartridgeBank::Base);
        prop_assert_eq!(post_mode.text, "\nPlan:");

        let plan_prefix = if use_leading_plan_space { " " } else { "" };
        relay.step_trunk_token(1000, &format!("{}{}", plan_prefix, plan_word.trim())).unwrap();
        let (id, newline) = if use_double_newline { (271, "\n\n") } else { (198, "\n") };
        relay.step_trunk_token(id, newline).unwrap();
        let post_plan = relay.flush_harness_prefill(|_| vec![248069, 198]).unwrap().unwrap();
        prop_assert_eq!(post_plan.text, format!("{}\n", mode.route_tag().open_tag()));

        let close_tag = mode.route_tag().close_tag();
        let payload_body = match mode {
            Mode::Probe | Mode::Read | Mode::Write => format!("SELECT {} FROM items;", sql_col),
            Mode::Ask => format!("May we inspect {}?", sql_col),
            Mode::Result => serde_json::json!({"rows": [], "summary": sql_col}).to_string(),
            Mode::Abstain => format!("{{\"field\": \"{}\"}}", sql_col),
        };
        relay.step_trunk_token(2000, &format!("{}\n{}", payload_body, close_tag)).unwrap();
        let completed = relay.into_completed_turn(|_| vec![248046, 198]).unwrap();
        prop_assert_eq!(completed.mode, mode);
        prop_assert_eq!(completed.plan, plan_word.trim());
        prop_assert_eq!(completed.payload, payload_body);
        prop_assert_eq!(completed.spans.last().unwrap().text.as_str(), "<|im_end|>\n");
    }

    #[test]
    fn prop_sql_and_json_scanners_and_wire_normalizer_invariants(
        prefix_ident in "[a-z_]{2,10}",
        quoted_mid in "[a-zA-Z0-9_ ]{1,12}",
        val_a in 0i64..1000i64,
        val_z in 0i64..1000i64,
    ) {
        let s_single = format!("SELECT '{quoted_mid};WHERE)</sql>' FROM {prefix_ident}");
        prop_assert!(!portia_sql_types::lexer::sql_has_unclosed_quote(&s_single));
        prop_assert!(!has_completed_close_tag_outside_literals(&s_single, Mode::Read, portia_sql_types::lexer::sql_has_unclosed_quote));

        let s_with_semi_and_where = format!("{s_single} WHERE {prefix_ident} = 1;\n</sql>");
        prop_assert!(has_completed_close_tag_outside_literals(&s_with_semi_and_where, Mode::Read, portia_sql_types::lexer::sql_has_unclosed_quote));

        let json_unclosed = format!("{{\"k\": \"{quoted_mid}</result>");
        prop_assert!(json_has_unclosed_string(&json_unclosed));
        prop_assert!(!has_completed_close_tag_outside_literals(&json_unclosed, Mode::Result, portia_sql_types::lexer::sql_has_unclosed_quote));

        let json_closed = format!("{json_unclosed}\"}}\n</result>");
        prop_assert!(!json_has_unclosed_string(&json_closed));
        prop_assert!(has_completed_close_tag_outside_literals(&json_closed, Mode::Result, portia_sql_types::lexer::sql_has_unclosed_quote));

        let raw_tr = format!(
            "<|im_start|>user\n<tool_response>\n{{\"z_key\": {val_z}, \"a_key\": {val_a}}}\n</tool_response><|im_end|>\n"
        );
        let norm_tr = normalize_wire_chunk(&raw_tr, None);
        let expected_tr = format!(
            "<|im_start|>user\n<tool_response>\n{{\"z_key\":{val_z},\"a_key\":{val_a}}}\n</tool_response><|im_end|>\n"
        );
        prop_assert_eq!(norm_tr, expected_tr);
    }

    #[test]
    fn prop_normalized_wire_chunk_is_idempotent_for_arbitrary_strings(
        raw in any::<String>(),
        mode_choice in 0usize..7usize,
    ) {
        let selected_mode = if mode_choice < 6 {
            Some(Mode::ALL[mode_choice])
        } else {
            None
        };
        let once = NormalizedWireChunk::normalize(&raw, selected_mode);
        let twice = NormalizedWireChunk::normalize(once.as_str(), selected_mode);
        prop_assert_eq!(twice.as_str(), once.as_str());
        prop_assert_eq!(
            serde_json::to_value(&once).unwrap(),
            serde_json::Value::String(once.as_str().to_string())
        );
        let raw_json = serde_json::to_string(&raw).unwrap();
        let via_serde: NormalizedWireChunk = serde_json::from_str(&raw_json).unwrap();
        prop_assert_eq!(via_serde, once);
    }

    #[test]
    fn prop_plan_sampled_trunk_token_handoff_across_split_tags_and_quoted_literals(
        mode_idx in 0usize..6usize,
        split_mode_bracket in any::<bool>(),
        split_plan_newline in any::<bool>(),
        plan_stem in "[A-Za-z0-9_]{3,16}",
        unicode_mid in "[α-ωΑ-Ωデータ🚀]{1,6}",
        close_split_1 in 1usize..4usize,
        close_split_2 in 4usize..6usize,
    ) {
        let mode = Mode::ALL[mode_idx];
        let payload_bank = CartridgeBank::ModePayload(mode);
        let mut relay = RelayMachine::new(portia_sql_types::lexer::sql_has_unclosed_quote);
        relay.flush_harness_prefill(|_| vec![1]).unwrap();
        super::advance_to_mode(&mut relay);

        if split_mode_bracket {
            let s1 = relay
                .plan_sampled_trunk_token(10, &format!(" {}", mode.as_str()))
                .unwrap();
            prop_assert_eq!(s1.producer_bank, CartridgeBank::OrientTrunk);
            prop_assert_eq!(s1.consume_bank, CartridgeBank::OrientTrunk);
            prop_assert_eq!(s1.phase_after, RelayPhase::ModeLabel);

            let s2 = relay.plan_sampled_trunk_token(60, "]").unwrap();
            prop_assert_eq!(s2.producer_bank, CartridgeBank::OrientTrunk);
            prop_assert_eq!(s2.consume_bank, CartridgeBank::OrientTrunk);
            prop_assert_eq!(s2.phase_after, RelayPhase::PostModePrefill);
        } else {
            let s = relay
                .plan_sampled_trunk_token(10, &format!(" {}]", mode.as_str()))
                .unwrap();
            prop_assert_eq!(s.producer_bank, CartridgeBank::OrientTrunk);
            prop_assert_eq!(s.consume_bank, CartridgeBank::OrientTrunk);
            prop_assert_eq!(s.phase_after, RelayPhase::PostModePrefill);
        }

        let post_mode = relay.flush_harness_prefill(|_| vec![198, 19860, 25]).unwrap().unwrap();
        prop_assert_eq!(post_mode.consumer_bank, CartridgeBank::Base);

        if split_plan_newline {
            let p1 = relay
                .plan_sampled_trunk_token(20, &format!(" {plan_stem} {unicode_mid}"))
                .unwrap();
            prop_assert_eq!(p1.producer_bank, CartridgeBank::Base);
            prop_assert_eq!(p1.consume_bank, CartridgeBank::Base);
            prop_assert_eq!(p1.phase_after, RelayPhase::PlanBody);

            let p2 = relay.plan_sampled_trunk_token(198, "\n").unwrap();
            prop_assert_eq!(p2.producer_bank, CartridgeBank::Base);
            prop_assert_eq!(p2.consume_bank, CartridgeBank::Base);
            prop_assert_eq!(p2.phase_after, RelayPhase::PostPlanPrefill);
        } else {
            let p = relay
                .plan_sampled_trunk_token(20, &format!(" {plan_stem} {unicode_mid}\n"))
                .unwrap();
            prop_assert_eq!(p.producer_bank, CartridgeBank::Base);
            prop_assert_eq!(p.consume_bank, CartridgeBank::Base);
            prop_assert_eq!(p.phase_after, RelayPhase::PostPlanPrefill);
        }

        relay.flush_harness_prefill(|_| vec![248069, 198]).unwrap();

        let close_tag = mode.route_tag().close_tag();
        let c1 = close_split_1.min(close_tag.len() - 2);
        let c2 = close_split_2.clamp(c1 + 1, close_tag.len() - 1);
        let tag_p1 = &close_tag[..c1];
        let tag_p2 = &close_tag[c1..c2];
        let tag_p3 = &close_tag[c2..];

        let body_tokens: Vec<String> = match mode {
            Mode::Probe | Mode::Read | Mode::Write => vec![
                "SELECT '".to_string(),
                tag_p1.to_string(),
                format!("{tag_p2}{tag_p3}"),
                format!(" {unicode_mid}' FROM {plan_stem};\n"),
                tag_p1.to_string(),
                tag_p2.to_string(),
            ],
            Mode::Result | Mode::Abstain => vec![
                "{\"rows\":[{\"lit\": \"".to_string(),
                tag_p1.to_string(),
                format!("{tag_p2}{tag_p3}"),
                format!(" {unicode_mid}\"}}],\"summary\":\"Verified.\"}}\n"),
                tag_p1.to_string(),
                tag_p2.to_string(),
            ],
            Mode::Ask => vec![
                format!("Clarify {plan_stem} ({unicode_mid})?\n"),
                tag_p1.to_string(),
                tag_p2.to_string(),
            ],
        };

        for (idx, piece) in body_tokens.iter().enumerate() {
            let step = relay.plan_sampled_trunk_token(100 + idx as u32, piece).unwrap();
            prop_assert_eq!(step.producer_bank, payload_bank);
            prop_assert_eq!(step.consume_bank, payload_bank);
            prop_assert_eq!(step.phase_after, RelayPhase::PayloadBody);
        }

        let final_step = relay.plan_sampled_trunk_token(199, tag_p3).unwrap();
        prop_assert_eq!(final_step.producer_bank, payload_bank);
        prop_assert_eq!(final_step.consume_bank, CartridgeBank::Base);
        prop_assert_eq!(final_step.phase_after, RelayPhase::TurnComplete);

        let completed = relay.into_completed_turn(|_| vec![248046, 198]).unwrap();
        prop_assert_eq!(completed.mode, mode);
    }

    #[test]
    fn prop_normalized_wire_chunk_is_idempotent_on_adversarial_tag_and_json_mixes(
        fragments in proptest::collection::vec(
            prop_oneof![
                Just("\n<|im_end|>\n".to_string()),
                Just("\nPlan: ".to_string()),
                Just("<|im_start|>assistant\n".to_string()),
                Just("<|im_start|>user\n".to_string()),
                Just("<sql>".to_string()),
                Just("</sql>".to_string()),
                Just("<to_user>".to_string()),
                Just("</to_user>".to_string()),
                Just("<to_database>".to_string()),
                Just("<to_inquirer>".to_string()),
                Just("<tool_response>\n{\"z\":1,\"\\u003cto_database\\u003e\":2,\"<t\":3}\n</tool_response>".to_string()),
                Just("<tool_response>\n\"\\u003cto_inquirer\\u003e\"\n</tool_response>".to_string()),
                "[A-Za-z0-9_{}:,\"'<>\\n ]{0,24}",
            ],
            0..8
        ),
        mode_choice in 0usize..7usize,
    ) {
        let selected_mode = if mode_choice < 6 {
            Some(Mode::ALL[mode_choice])
        } else {
            None
        };
        let raw = fragments.concat();
        let once = NormalizedWireChunk::normalize(&raw, selected_mode);
        let twice = NormalizedWireChunk::normalize(once.as_str(), selected_mode);
        prop_assert_eq!(&twice, &once);
        let raw_json = serde_json::to_string(&raw).unwrap();
        let via_serde: NormalizedWireChunk = serde_json::from_str(&raw_json).unwrap();
        prop_assert_eq!(via_serde, once);
    }
    #[test]
    fn prop_active_and_settled_formatters_agree_after_thinking(
        mode_idx in 0usize..6,
        thinking in "[A-Za-z .\\r\\n]{0,40}",
        plan_text in "[a-z][a-z ]{2,30}",
        with_leading_space in any::<bool>(),
        line_ending in prop::sample::select(vec!["", "\n", "\r\n", "\r"]),
        payload in "[A-Za-z0-9 .\\n]{1,30}",
    ) {
        let mode = Mode::ALL[mode_idx];
        let route = mode.route_tag();
        let plan = format!("{}{plan_text}{line_ending}", if with_leading_space { " " } else { "" });
        let (active, active_close) = format_assistant_turn_payload_framing("prior", mode, &thinking, &plan);
        let settled = format_settled_assistant_turn_spec(mode, &plan, &payload);
        let expected_plan = format!("\nPlan: {plan_text}\n");
        prop_assert_eq!(&settled.settled_open, "<|im_start|>assistant\n[MODE:");
        prop_assert_eq!(&settled.plan_span, &expected_plan);
        let expected_active = format!(
            "prior<|im_start|>assistant\n<think>\n{thinking}</think>\n\n[MODE:{}{expected_plan}{}\n",
            settled.mode_label, route.open_tag(),
        );
        prop_assert_eq!(active, expected_active);
        prop_assert_eq!(
            format!("{active_close}<|im_end|>\n"),
            format!("\n{}", settled.close_span),
        );
        prop_assert_eq!(settled.payload_span, format!("{}\n{payload}\n", route.open_tag()));
    }

}
