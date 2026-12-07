use super::*;
use portia_core::exo::{
    ExoIsaBranchSpec, ExoSamplingParams, TmlReasoningEffort, TOK_CONTENT_THINKING,
    TOK_MESSAGE_MODEL, TOK_MODEL_END_SAMPLING,
};
use portia_core::{ExoRoleStance, PenOwner};

#[test]
fn legacy_and_witnessed_action_replies_decode_numeric_map_keys_directly() {
    type Tape = EpisodeReplayTape<BTreeMap<u32, String>, BTreeMap<u32, String>>;
    let legacy = r#"[{"effect":"exec_action","reply":{"env_state":{"7":"state"},"observation":{"9":"obs"}}}]"#;
    let mut tape: Tape = serde_json::from_str(legacy).unwrap();
    let [RecordedEffectReply::ExecAction {
        witness,
        env_state,
        observation,
    }] = tape.0.as_mut_slice()
    else {
        panic!("expected an action reply");
    };
    assert_eq!(env_state[&7], "state");
    assert_eq!(observation[&9], "obs");
    assert!(witness.is_none());
    *witness = Some(ActionWitness {
        ui_turn_index: 3,
        mode: "read".into(),
        action: "SELECT 1".into(),
        interrupt_reply: None,
    });
    assert_eq!(
        serde_json::from_str::<Tape>(&serde_json::to_string(&tape).unwrap()).unwrap(),
        tape
    );
}

#[test]
fn reconstruct_span_reply_uses_sampled_tokens_and_executed_plan_budget() {
    let role_bank = CartridgeBank::ExoRole(ExoRoleStance::Implementer);
    let mut req = GenerateSpanDemand {
        role_stance_bank: role_bank,
        orient_bank: CartridgeBank::OrientTrunk,
        thinking_budget_policy: portia_core::ThinkingBudgetPolicy::ForceCloseAtBudget,
        wire_profile: portia_core::exo::ExoWireProfile::LegacyJson,
        effort: TmlReasoningEffort::XHigh099,
        max_orient_thinking_tokens: 2,
        branches: vec![ExoIsaBranchSpec {
            channel: ExoChannel::Respond,
            plan_gear_shift: None,
            payload_bank: CartridgeBank::ExoPayload(ExoChannel::Respond),
            payload_grammar: GrammarCartridgeSpec::Unconstrained,
            max_payload_tokens: 64,
            prefill_hud_text: None,
        }],
        visit41_deflator: None,
        turn_actuation: None,
        sampling: ExoSamplingParams::default(),
        kv_slot: None,
        save_pre_turn_snapshot: None,
        save_post_turn_snapshot: None,
        capture_sites: Vec::new(),
        capture_residual: false,
        clause_token_spans: Vec::new(),
        capture_anchor_kinds: Vec::new(),
        states_safetensors_out: None,
        emit_states_blob: false,
    };

    let mk_span = |idx: usize,
                   phase: RelayPhase,
                   pen: PenOwner,
                   prod: Option<CartridgeBank>,
                   cons: CartridgeBank,
                   text: &str,
                   tids: Vec<u32>| EpisodeWireSpan {
        thinking_budget_forced: false,
        kind: EpisodeSpanKind::AssistantRelaySpan {
            turn_index: 0,
            span_index: idx,
            phase,
        },
        pen,
        requested_bank: cons,
        resolved_bank: cons,
        producer_bank: prod,
        inferred_mode: None,
        text: text.to_string(),
        token_ids: tids,
        captured_layers: BTreeMap::new(),
        captured_sites: BTreeMap::new(),
    };

    let turn_spans = vec![
        mk_span(
            0,
            RelayPhase::TurnOpenPrefill,
            PenOwner::HarnessPen,
            None,
            role_bank,
            "<|message_model|><|content_thinking|>",
            vec![TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING],
        ),
        mk_span(
            1,
            RelayPhase::ThinkingBody,
            PenOwner::PayloadPen,
            Some(role_bank),
            role_bank,
            "truncated cot",
            vec![101, 102],
        ),
        mk_span(
            2,
            RelayPhase::PostThinkingPrefill,
            PenOwner::HarnessPen,
            None,
            CartridgeBank::OrientTrunk,
            "<|end_message|><|message_model|>",
            vec![TOK_END_MESSAGE, TOK_MESSAGE_MODEL],
        ),
        mk_span(
            3,
            RelayPhase::ModeLabel,
            PenOwner::RouterPen,
            Some(CartridgeBank::OrientTrunk),
            CartridgeBank::OrientTrunk,
            ExoChannel::Respond.token_str(),
            vec![ExoChannel::Respond.token_id()],
        ),
        mk_span(
            4,
            RelayPhase::PayloadBody,
            PenOwner::PayloadPen,
            Some(CartridgeBank::ExoPayload(ExoChannel::Respond)),
            CartridgeBank::Base,
            r#"{"summary":"done"}<|end_message|>"#,
            vec![201, TOK_END_MESSAGE],
        ),
        mk_span(
            5,
            RelayPhase::TurnComplete,
            PenOwner::HarnessPen,
            None,
            CartridgeBank::Base,
            "<|content_model_end_sampling|>",
            vec![TOK_MODEL_END_SAMPLING],
        ),
    ];

    let reply = reconstruct_span_reply_from_wire(&req, &turn_spans).expect("reconstruct");
    assert_eq!(reply.channel, ExoChannel::Respond);
    assert_eq!(reply.raw_payload, r#"{"summary":"done"}"#);
    assert!(reply.thinking_truncated);
    req.max_orient_thinking_tokens = 3;
    assert!(
        !reconstruct_span_reply_from_wire(&req, &turn_spans)
            .unwrap()
            .thinking_truncated
    );

    // Edit planned on an unmounted bank before the final Respond opcode was chosen.
    let mut edit = req.branches[0].clone();
    edit.channel = ExoChannel::Edit;
    edit.plan_gear_shift = Some(portia_core::exo::ExoPlanGearShiftSpec {
        plan_bank: CartridgeBank::ExoPlan(ExoChannel::Edit),
        section_header_markdown: "## Edit Plan\n".to_string(),
        max_plan_tokens: 2,
        arm_visit41_deflator: false,
    });
    req.branches[0].plan_gear_shift = Some(portia_core::exo::ExoPlanGearShiftSpec {
        plan_bank: CartridgeBank::ExoPlan(ExoChannel::Respond),
        section_header_markdown: "## Respond Plan\n".to_string(),
        max_plan_tokens: 5,
        arm_visit41_deflator: false,
    });
    req.branches.push(edit);
    let mut pivot = turn_spans;
    let mut header = mk_span(
        2,
        RelayPhase::PostModePrefill,
        PenOwner::HarnessPen,
        None,
        CartridgeBank::Base,
        "## Edit Plan\n",
        vec![301, 302, 303],
    );
    let mut body = mk_span(
        3,
        RelayPhase::PlanBody,
        PenOwner::PayloadPen,
        Some(CartridgeBank::Base),
        CartridgeBank::Base,
        "plan",
        vec![401],
    );
    let recorded_request = CartridgeBank::ExoPlan(ExoChannel::Respond);
    header.requested_bank = recorded_request;
    body.requested_bank = recorded_request;
    pivot.splice(2..2, [header, body]);
    for (idx, span) in pivot.iter_mut().enumerate() {
        if let EpisodeSpanKind::AssistantRelaySpan { span_index, .. } = &mut span.kind {
            *span_index = idx;
        }
    }
    let reply = reconstruct_span_reply_from_wire(&req, &pivot).unwrap();
    assert_eq!(reply.pre_plan_channel, Some(ExoChannel::Edit));
    assert!(!reply.thinking_truncated);
    pivot[3].token_ids.push(402);
    assert!(
        reconstruct_span_reply_from_wire(&req, &pivot)
            .unwrap()
            .thinking_truncated
    );
    pivot[3].token_ids.push(TOK_END_MESSAGE);
    pivot[3].text.push_str("<|end_message|>");
    assert!(
        !reconstruct_span_reply_from_wire(&req, &pivot)
            .unwrap()
            .thinking_truncated
    );

    req.branches[0]
        .plan_gear_shift
        .as_mut()
        .unwrap()
        .section_header_markdown = "## Edit Plan\n".to_string();
    assert!(reconstruct_span_reply_from_wire(&req, &pivot).is_err());
}
