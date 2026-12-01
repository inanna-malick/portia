use crate::bpe::{TOKEN_CLOSE_BRACKET};
use crate::proptest_support::qwen_token_fixtures::{TOKEN_SPACE_READ};
use crate::relay::*;
use crate::{CartridgeBank, Mode};

#[test]
fn sql_and_json_scanners_and_wire_normalizer_handle_quoted_literals_and_tags() {
    assert!(!has_completed_close_tag_outside_literals(
        "SELECT '</sql>' FROM t",
        Mode::Read, portia_sql_types::lexer::sql_has_unclosed_quote
    ));
    assert!(has_completed_close_tag_outside_literals(
        "SELECT '</sql>' FROM t;\n</sql>",
        Mode::Read, portia_sql_types::lexer::sql_has_unclosed_quote
    ));
    assert!(has_completed_close_tag_outside_literals(
        "{\"note\": \"</result>\"}\n</result>",
        Mode::Result, portia_sql_types::lexer::sql_has_unclosed_quote
    ));
    assert!(!has_completed_close_tag_outside_literals(
        "{\"note\": \"</result>",
        Mode::Result, portia_sql_types::lexer::sql_has_unclosed_quote
    ));

    assert!(portia_sql_types::lexer::sql_has_unclosed_quote("SELECT 'unclosed"));
    assert!(!portia_sql_types::lexer::sql_has_unclosed_quote("SELECT 'escaped '' quote'"));
    assert!(portia_sql_types::lexer::sql_has_unclosed_quote("SELECT \"unclosed"));
    assert!(!portia_sql_types::lexer::sql_has_unclosed_quote("SELECT \"escaped \"\" quote\""));
    assert!(json_has_unclosed_string("{\"k\": \"unclosed"));
    assert!(json_has_unclosed_string(
        "{\"k\": \"escaped \\\" still open"
    ));
    assert!(!json_has_unclosed_string(
        "{\"k\": \"escaped \\\" closed\"}"
    ));

    assert_eq!(
        normalize_wire_chunk("<|im_end|>\n", Some(Mode::Read)),
        "<|im_end|>\n"
    );
    assert_eq!(
        normalize_wire_chunk("\nPlan:", Some(Mode::Read)),
        "\nPlan:"
    );
    assert_eq!(
        normalize_wire_chunk("</think>\n<sql>\n", Some(Mode::Probe)),
        "</think>\n<sql>\n"
    );
    assert_eq!(
        normalize_wire_chunk("</think>\n<to_user>\n", Some(Mode::Abstain)),
        "</think>\n<to_user>\n"
    );
    assert_eq!(
        normalize_wire_chunk("\n<|im_end|>\n", Some(Mode::Read)),
        "<|im_end|>\n"
    );
    assert_eq!(
        normalize_wire_chunk("\nPlan: ", Some(Mode::Read)),
        "\nPlan:"
    );
    assert_eq!(
        normalize_wire_chunk("SELECT 1;\n</sql>", Some(Mode::Read)),
        "SELECT 1;\n</sql>"
    );
    assert_eq!(
        normalize_wire_chunk("{\"ok\":true}\n</result>", Some(Mode::Result)),
        "{\"ok\":true}\n</result>"
    );
    assert_eq!(
        normalize_wire_chunk("Cannot modify.\n</to_user>", Some(Mode::Abstain)),
        "Cannot modify.\n</to_user>"
    );
    let unsorted_tr =
        "<|im_start|>user\n<tool_response>\n{\"z\": 1, \"a\": 2, \"m\": 3}\n</tool_response><|im_end|>\n";
    assert_eq!(
        normalize_wire_chunk(unsorted_tr, None),
        "<|im_start|>user\n<tool_response>\n{\"z\":1,\"a\":2,\"m\":3}\n</tool_response><|im_end|>\n"
    );
    let surrounded_tr =
        "prefix <to_database>\n<tool_response>\n{\"b\":2,\"a\":1}\n</tool_response>\nsuffix <to_inquirer>";
    assert_eq!(
        normalize_wire_chunk(surrounded_tr, None),
        "prefix <to_database>\n<tool_response>\n{\"b\":2,\"a\":1}\n</tool_response>\nsuffix <to_inquirer>"
    );

    assert!(has_completed_close_tag_outside_literals(
        "SELECT id FROM incidents -- don't include archived rows\nWHERE status = 'OPEN';\n</sql>",
        Mode::Read, portia_sql_types::lexer::sql_has_unclosed_quote
    ));
    assert!(!has_completed_close_tag_outside_literals(
        "SELECT id FROM incidents -- </sql>",
        Mode::Read, portia_sql_types::lexer::sql_has_unclosed_quote
    ));
    assert!(has_completed_close_tag_outside_literals(
        "SELECT id /* don't </sql> */ FROM incidents;\n</sql>",
        Mode::Read, portia_sql_types::lexer::sql_has_unclosed_quote
    ));
    assert!(has_completed_close_tag_outside_literals(
        "SELECT $$ it's </sql> $$ FROM incidents;\n</sql>",
        Mode::Read, portia_sql_types::lexer::sql_has_unclosed_quote
    ));
    assert!(!has_completed_close_tag_outside_literals(
        "Legacy logs used </report> and </tool_call> tags.",
        Mode::Result, portia_sql_types::lexer::sql_has_unclosed_quote
    ));
    assert!(has_completed_close_tag_outside_literals(
        "Legacy logs used </report> and </tool_call> tags.\n</result>",
        Mode::Result, portia_sql_types::lexer::sql_has_unclosed_quote
    ));
}

#[test]
fn normalized_wire_chunk_preserves_user_prompt_envelopes_and_canonical_wire_strings() {
    let user_prompt =
        "<|im_start|>user\nWhy did legacy code emit <to_database> and \nPlan: ?<|im_end|>\n";
    let wrapped = NormalizedWireChunk::from_user_prompt_envelope(user_prompt);
    assert_eq!(wrapped.as_str(), user_prompt);
    assert_eq!(
        NormalizedWireChunk::normalize(user_prompt, None).as_str(),
        user_prompt
    );
    let encoded_prompt = serde_json::to_string(&wrapped).unwrap();
    let roundtripped_prompt: NormalizedWireChunk =
        serde_json::from_str(&encoded_prompt).unwrap();
    assert_eq!(roundtripped_prompt.as_str(), user_prompt);

    let user_prompt_with_quoted_tr = "<|im_start|>user\nExplain this log:\n<tool_response>\n{\"z\": 1, \"a\": 2}\n</tool_response>\nand <to_inquirer><|im_end|>\n";
    let wrapped_tr_prompt =
        NormalizedWireChunk::from_user_prompt_envelope(user_prompt_with_quoted_tr);
    let encoded_tr_prompt = serde_json::to_string(&wrapped_tr_prompt).unwrap();
    let roundtripped_tr_prompt: NormalizedWireChunk =
        serde_json::from_str(&encoded_tr_prompt).unwrap();
    assert_eq!(roundtripped_tr_prompt.as_str(), user_prompt_with_quoted_tr);
    assert_eq!(
        NormalizedWireChunk::normalize(user_prompt_with_quoted_tr, None).as_str(),
        user_prompt_with_quoted_tr
    );

    let canonical_turn = "<|im_start|>assistant\n<think>\n[MODE: READ]\nPlan: x\n</think>\n<sql>\nSELECT 1;\n</sql><|im_end|>\n";
    let canonical_json = serde_json::to_string(canonical_turn).unwrap();
    let deserialized: NormalizedWireChunk = serde_json::from_str(&canonical_json).unwrap();
    assert_eq!(deserialized.as_str(), canonical_turn);
    assert_eq!(
        deserialized,
        NormalizedWireChunk::normalize(canonical_turn, None)
    );

    for raw in [
        "\nPlan: ",
        "\n<|im_end|>\n",
        "<|im_start|>assistant\n<think>\n[MODE: ASK]\nPlan: ask\n</think>\n<to_user>\nProceed?\n</to_user><|im_end|>\n",
        "<|im_start|>user\n<tool_response>\n{\"z\": 9, \"a\": 1}\n</tool_response><|im_end|>\n",
    ] {
        let encoded = serde_json::to_string(raw).unwrap();
        let decoded: NormalizedWireChunk = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, NormalizedWireChunk::normalize(raw, None));
    }
}

#[test]
fn plan_sampled_trunk_token_tracks_two_phase_banks_across_split_close_tags_and_utf8_literals() {
    let mut relay = RelayMachine::new(portia_sql_types::lexer::sql_has_unclosed_quote);
    relay.flush_harness_prefill(|_| vec![1, 2, 3]).unwrap();

    let p_pro = relay.plan_sampled_trunk_token(5140, " PRO").unwrap();
    assert_eq!(p_pro.producer_bank, CartridgeBank::OrientTrunk);
    assert_eq!(p_pro.consume_bank, CartridgeBank::OrientTrunk);
    assert_eq!(p_pro.phase_after, RelayPhase::ModeLabel);

    let p_be = relay.plan_sampled_trunk_token(11261, "BE").unwrap();
    assert_eq!(p_be.producer_bank, CartridgeBank::OrientTrunk);
    assert_eq!(p_be.consume_bank, CartridgeBank::OrientTrunk);
    assert_eq!(p_be.phase_after, RelayPhase::ModeLabel);

    let p_close_bracket = relay.plan_sampled_trunk_token(60, "]").unwrap();
    assert_eq!(p_close_bracket.producer_bank, CartridgeBank::OrientTrunk);
    assert_eq!(p_close_bracket.consume_bank, CartridgeBank::OrientTrunk);
    assert_eq!(p_close_bracket.phase_after, RelayPhase::PostModePrefill);

    let post_mode = relay
        .flush_harness_prefill(|_| vec![198, 19860, 25])
        .unwrap()
        .unwrap();
    assert_eq!(post_mode.consumer_bank, CartridgeBank::Base);
    assert_eq!(post_mode.text, "\nPlan:");

    let p_plan_1 = relay.plan_sampled_trunk_token(300, " Prüfen ").unwrap();
    assert_eq!(p_plan_1.producer_bank, CartridgeBank::Base);
    assert_eq!(p_plan_1.consume_bank, CartridgeBank::Base);
    assert_eq!(p_plan_1.phase_after, RelayPhase::PlanBody);

    let p_plan_2 = relay.plan_sampled_trunk_token(301, "α-β catalog").unwrap();
    assert_eq!(p_plan_2.producer_bank, CartridgeBank::Base);
    assert_eq!(p_plan_2.consume_bank, CartridgeBank::Base);
    assert_eq!(p_plan_2.phase_after, RelayPhase::PlanBody);

    let p_plan_nl = relay.plan_sampled_trunk_token(198, "\n").unwrap();
    assert_eq!(p_plan_nl.producer_bank, CartridgeBank::Base);
    assert_eq!(p_plan_nl.consume_bank, CartridgeBank::Base);
    assert_eq!(p_plan_nl.phase_after, RelayPhase::PostPlanPrefill);

    relay.flush_harness_prefill(|_| vec![248069, 198]).unwrap();

    let mut read_relay = RelayMachine::new(portia_sql_types::lexer::sql_has_unclosed_quote);
    read_relay.flush_harness_prefill(|_| vec![1]).unwrap();
    let m_read = read_relay
        .plan_sampled_trunk_token(TOKEN_SPACE_READ, " READ")
        .unwrap();
    assert_eq!(m_read.consume_bank, CartridgeBank::OrientTrunk);
    let m_br = read_relay
        .plan_sampled_trunk_token(TOKEN_CLOSE_BRACKET, "]")
        .unwrap();
    assert_eq!(m_br.producer_bank, CartridgeBank::OrientTrunk);
    assert_eq!(m_br.consume_bank, CartridgeBank::OrientTrunk);
    assert_eq!(m_br.phase_after, RelayPhase::PostModePrefill);

    read_relay.flush_harness_prefill(|_| vec![2]).unwrap();
    let pl_step = read_relay
        .plan_sampled_trunk_token(400, " Inspect literal </sql> safely.\n")
        .unwrap();
    assert_eq!(pl_step.producer_bank, CartridgeBank::Base);
    assert_eq!(pl_step.consume_bank, CartridgeBank::Base);
    assert_eq!(pl_step.phase_after, RelayPhase::PostPlanPrefill);
    read_relay.flush_harness_prefill(|_| vec![3]).unwrap();

    let body_pieces = [
        "SELECT '",
        "</",
        "sql",
        ">' AS tag_lit, 'λ🚀' AS utf8_lit;\n",
        "</",
        "sql",
    ];
    for (i, piece) in body_pieces.iter().enumerate() {
        let step = read_relay
            .plan_sampled_trunk_token(500 + i as u32, piece)
            .unwrap();
        assert_eq!(step.producer_bank, CartridgeBank::ModePayload(Mode::Read));
        assert_eq!(step.consume_bank, CartridgeBank::ModePayload(Mode::Read));
        assert_eq!(step.phase_after, RelayPhase::PayloadBody);
    }

    let close_step = read_relay.plan_sampled_trunk_token(599, ">").unwrap();
    assert_eq!(
        close_step.producer_bank,
        CartridgeBank::ModePayload(Mode::Read)
    );
    assert_eq!(close_step.consume_bank, CartridgeBank::Base);
    assert_eq!(close_step.phase_after, RelayPhase::TurnComplete);

    let completed = read_relay
        .into_completed_turn(|_| vec![248046, 198])
        .unwrap();
    assert_eq!(
        completed.payload,
        "SELECT '</sql>' AS tag_lit, 'λ🚀' AS utf8_lit;"
    );
}

#[test]
fn span_cartridge_and_grammar_source_preserve_two_stage_spine_invariants() {
    let orient = SpanCartridge::orient_trunk(GrammarCartridgeSpec::Unconstrained);
    assert_eq!(orient.weight_bank, CartridgeBank::OrientTrunk);
    assert_eq!(
        orient.mount_policy(),
        crate::MountPolicy::DynamicBank(CartridgeBank::OrientTrunk)
    );
    assert!(!orient.is_constrained());
    assert!(!SpanGrammarSource::TurnStatefulAutomaton.embeds_in_manifest());
    assert!(SpanGrammarSource::StaticEmbeddedManifest.embeds_in_manifest());

    let lark = GrammarCartridgeSpec::LarkGrammar("start: \"SELECT 1;\"".to_string());
    let payload = SpanCartridge::mode_payload(Mode::Read, lark);
    assert_eq!(payload.weight_bank, CartridgeBank::ModePayload(Mode::Read));
    assert!(payload.is_constrained());
}
