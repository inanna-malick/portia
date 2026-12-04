use crate::transcript::sql_highlight::highlight_sql_mixed_lines;
use crate::{
    coalesce_cartridge_epochs, render_two_pane_tui_frame, summarize_loaded_cartridge_rack,
    ContextSpanKind, InteractionItem, PenScheduleVerification, SidebarMode, TwoPaneTuiState,
};
use portia_core::bpe::TOKEN_IM_START;
use portia_core::relay::{
    CompletedRelayTurn, PenSpanRecord, RelayPhase, RelayStreamEvent, TypedTurnAction,
};
use portia_core::{CartridgeBank, Mode, PenOwner, PrefillSegmentKind};
use serde_json::json;

#[test]
fn streaming_turn_starts_pending_transitions_on_finalize_and_rollback_clears_kv_spans() {
    let mut state = TwoPaneTuiState::new(
        "/srv/data/treasury.sqlite",
        "Qwen/Qwen3.5-0.8B-Base",
        "none",
        vec![],
    );
    state.record_user_prompt_envelope(
        0,
        "",
        "Inspect ledger",
        "<|im_start|>user\nInspect ledger<|im_end|>\n",
        vec![TOKEN_IM_START, 872],
    );

    state.begin_streaming_assistant_turn(0);
    match state.interactions.last() {
        Some(InteractionItem::AssistantTurn {
            single_pen_verified,
            ..
        }) => assert_eq!(*single_pen_verified, PenScheduleVerification::Pending),
        other => panic!("expected AssistantTurn, got {other:?}"),
    }

    state.apply_relay_stream_event(
        0,
        &RelayStreamEvent::TrunkTokenStepped {
            phase_after: RelayPhase::ThinkingBody,
            selected_mode: None,
            piece: "Transient deliberation".to_string(),
            span: PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 0,
                phase: RelayPhase::ThinkingBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(CartridgeBank::ThinkingStance),
                consumer_bank: CartridgeBank::ThinkingStance,
                text: "Transient deliberation".to_string(),
                token_ids: vec![123],
            },
            thinking_so_far: "Transient deliberation".to_string(),
            plan_so_far: String::new(),
            payload_so_far: String::new(),
        },
    );
    assert!(matches!(
        state.interactions.last(),
        Some(InteractionItem::AssistantTurn { thinking, plan, .. })
            if thinking == "Transient deliberation" && plan.is_empty()
    ));
    let frame = render_two_pane_tui_frame(&state, 132, 44, false);
    assert!(frame.contains("Transient deliberation"), "{frame}");
    assert!(!frame.contains("[Read]"), "{frame}");
    state.sidebar_mode = SidebarMode::RawTokenTrace;
    let frame = render_two_pane_tui_frame(&state, 132, 44, false);
    assert!(!frame.contains("[OODA: DECIDE]"), "{frame}");
    state.sidebar_mode = SidebarMode::Hidden;

    let partial_span = PenSpanRecord {
        thinking_budget_forced: false,
        step_index: 1,
        phase: RelayPhase::PlanBody,
        pen: PenOwner::PayloadPen,
        producer_bank: Some(CartridgeBank::ModePlan(Mode::Read)),
        consumer_bank: CartridgeBank::ModePlan(Mode::Read),
        text: " Partial plan".to_string(),
        token_ids: vec![456],
    };
    state.apply_relay_stream_event(
        0,
        &RelayStreamEvent::TrunkTokenStepped {
            phase_after: RelayPhase::PlanBody,
            selected_mode: Some(Mode::Read),
            piece: " Partial plan".to_string(),
            span: partial_span.clone(),
            thinking_so_far: "Transient deliberation".to_string(),
            plan_so_far: "Partial plan".to_string(),
            payload_so_far: String::new(),
        },
    );
    assert!(state
        .context_spans
        .iter()
        .any(|s| matches!(s.kind, ContextSpanKind::RelayPenSpan { turn_index: 0, .. })));

    assert!(matches!(
        state.interactions.last(),
        Some(InteractionItem::AssistantTurn { thinking, plan, .. })
            if thinking == "Transient deliberation" && plan == "Partial plan"
    ));
    let frame = render_two_pane_tui_frame(&state, 132, 44, false);
    assert!(frame.contains("[Read] Plan: Partial plan"), "{frame}");

    state.rollback_streaming_turn();
    assert!(!state.is_streaming);
    assert!(state.context_spans.is_empty());
    assert_eq!(state.total_context_tokens, 0);
    assert!(!state
        .interactions
        .iter()
        .any(|it| matches!(it, InteractionItem::AssistantTurn { .. })));

    state.begin_streaming_assistant_turn(1);
    let invalid_completed = CompletedRelayTurn {
        mode: Mode::Read,
        route: Mode::Read.route_tag(),
        thinking: String::new(),
        plan: "Plan".to_string(),
        payload: "SELECT 1;".to_string(),
        action: TypedTurnAction::ReadQuery {
            sql: "SELECT 1;".to_string(),
        },
        full_wire_text: String::new(),
        spans: vec![partial_span],
    };
    state.finalize_streaming_assistant_turn(1, &invalid_completed);
    match state.interactions.last() {
        Some(InteractionItem::AssistantTurn {
            single_pen_verified,
            ..
        }) => assert_eq!(*single_pen_verified, PenScheduleVerification::Failed),
        other => panic!("expected AssistantTurn, got {other:?}"),
    }

    let valid_spans = vec![
        PenSpanRecord {
            thinking_budget_forced: false,
            step_index: 0,
            phase: RelayPhase::TurnOpenPrefill,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: CartridgeBank::ThinkingStance,
            text: "<|im_start|>assistant\n<think>\n".to_string(),
            token_ids: vec![1],
        },
        PenSpanRecord {
            thinking_budget_forced: false,
            step_index: 1,
            phase: RelayPhase::ThinkingBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(CartridgeBank::ThinkingStance),
            consumer_bank: CartridgeBank::ThinkingStance,
            text: "Transient reasoning</think>".to_string(),
            token_ids: vec![123, portia_core::bpe::TOKEN_THINK_CLOSE],
        },
        PenSpanRecord {
            thinking_budget_forced: false,
            step_index: 2,
            phase: RelayPhase::PostThinkingPrefill,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: CartridgeBank::OrientTrunk,
            text: "\n\n[MODE:".to_string(),
            token_ids: vec![900],
        },
        PenSpanRecord {
            thinking_budget_forced: false,
            step_index: 3,
            phase: RelayPhase::ModeLabel,
            pen: PenOwner::RouterPen,
            producer_bank: Some(CartridgeBank::OrientTrunk),
            consumer_bank: CartridgeBank::OrientTrunk,
            text: " Read]".to_string(),
            token_ids: vec![2],
        },
        PenSpanRecord {
            thinking_budget_forced: false,
            step_index: 4,
            phase: RelayPhase::PostModePrefill,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: CartridgeBank::Base,
            text: "\nPlan:".to_string(),
            token_ids: vec![3],
        },
        PenSpanRecord {
            thinking_budget_forced: false,
            step_index: 5,
            phase: RelayPhase::PlanBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(CartridgeBank::Base),
            consumer_bank: CartridgeBank::Base,
            text: " Read.\n".to_string(),
            token_ids: vec![4],
        },
        PenSpanRecord {
            thinking_budget_forced: false,
            step_index: 6,
            phase: RelayPhase::PostPlanPrefill,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: CartridgeBank::ModePayload(Mode::Read),
            text: "<sql>\n".to_string(),
            token_ids: vec![5],
        },
        PenSpanRecord {
            thinking_budget_forced: false,
            step_index: 7,
            phase: RelayPhase::PayloadBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(CartridgeBank::ModePayload(Mode::Read)),
            consumer_bank: CartridgeBank::ModePayload(Mode::Read),
            text: "SELECT 1;".to_string(),
            token_ids: vec![6],
        },
        PenSpanRecord {
            thinking_budget_forced: false,
            step_index: 8,
            phase: RelayPhase::PayloadBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(CartridgeBank::ModePayload(Mode::Read)),
            consumer_bank: CartridgeBank::Base,
            text: "\n</sql>".to_string(),
            token_ids: vec![7],
        },
        PenSpanRecord {
            thinking_budget_forced: false,
            step_index: 9,
            phase: RelayPhase::TurnComplete,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: CartridgeBank::Base,
            text: "<|im_end|>\n".to_string(),
            token_ids: vec![8],
        },
    ];
    state.begin_streaming_assistant_turn(2);
    let valid_completed = CompletedRelayTurn {
        mode: Mode::Read,
        route: Mode::Read.route_tag(),
        thinking: "Transient reasoning".to_string(),
        plan: "Read.".to_string(),
        payload: "SELECT 1;".to_string(),
        action: TypedTurnAction::ReadQuery {
            sql: "SELECT 1;".to_string(),
        },
        full_wire_text: String::new(),
        spans: valid_spans,
    };
    state.finalize_streaming_assistant_turn(2, &valid_completed);
    match state.interactions.last() {
        Some(InteractionItem::AssistantTurn {
            single_pen_verified,
            ..
        }) => assert_eq!(*single_pen_verified, PenScheduleVerification::Verified),
        other => panic!("expected AssistantTurn, got {other:?}"),
    }
}

#[test]
fn reset_clears_preview_rows_and_trace_drawer_records_prefill_and_mode_plan_banks() {
    let mut state = TwoPaneTuiState::new(
        "/srv/data/treasury.sqlite",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b_base.json",
        vec![],
    )
    .with_session_preview_rows(vec![vec![json!(1), json!("seed")]]);
    assert_eq!(state.session_preview_rows.len(), 1);
    state.reset_conversation_context();
    assert!(state.session_preview_rows.is_empty());

    state.record_user_prompt_segments(
        0,
        "",
        "Inspect",
        vec![
            (
                CartridgeBank::PrefillSegment(PrefillSegmentKind::User),
                "<|im_start|>user\n".to_string(),
                vec![248045, 872, 198],
            ),
            (
                CartridgeBank::PrefillSegment(PrefillSegmentKind::Schema),
                "<schema>CREATE TABLE t(id INT);</schema>".to_string(),
                vec![10, 11],
            ),
        ],
    );
    state.push_context_span(
        ContextSpanKind::RelayPenSpan {
            turn_index: 0,
            span_index: 2,
            phase: RelayPhase::PostModePrefill,
        },
        PenOwner::HarnessPen,
        None,
        CartridgeBank::ModePlan(Mode::Read),
        "\nPlan:".to_string(),
        vec![198, 2500],
    );
    let epochs = coalesce_cartridge_epochs(&state.context_spans);
    assert_eq!(epochs.len(), 3);
    assert!(epochs[0].mount_reason.contains("Prefill:User"));
    assert!(epochs[1].mount_reason.contains("Prefill:Schema"));
    assert!(epochs[2].mount_reason.contains("ModePlan(Read)"));
    let cards = summarize_loaded_cartridge_rack(&state);
    assert!(cards[2].is_currently_mounted);

    let sql_lines = highlight_sql_mixed_lines(
        "/* multi-line SELECT\n   UPDATE comment */ SELECT \"SELECT\", `FROM` FROM t;",
        false,
    );
    assert_eq!(sql_lines.len(), 2);
}
