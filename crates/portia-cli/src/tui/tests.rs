use super::{
    render_two_pane_tui_frame, ContextSpanKind, InteractionItem, PenScheduleVerification,
    PortiaTuiApp, SidebarMode, TwoPaneTuiState, UiLocalMutation, UiToWorkerMsg,
};
use crate::driver::ObservationOperation;
use crate::{DriverObservation, TableSchemaInfo};
use futures::stream::{self, StreamExt};
use iocraft::prelude::*;
use portia_core::bpe::TOKEN_IM_START;
use portia_core::domain::{
    CanonicalSqlType, ColumnConstraint, ColumnSchema, ForeignKeyDeleteRule, ForeignKeyEdge,
};
use portia_core::relay::RelayPhase;
use portia_core::{CartridgeBank, Mode, PenOwner, StewardAuthState};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use unicode_width::UnicodeWidthStr;

fn simulate_iocraft_keys_and_render(
    state: &mut TwoPaneTuiState,
    keys: &[(KeyCode, KeyModifiers)],
    width: usize,
    height: usize,
) -> String {
    let (cmd_tx, cmd_rx) = smol::channel::unbounded::<UiToWorkerMsg>();
    let mut events: Vec<TerminalEvent> = keys
        .iter()
        .map(|&(code, modifiers)| {
            let mut ev = KeyEvent::new(KeyEventKind::Press, code);
            ev.modifiers = modifiers;
            TerminalEvent::Key(ev)
        })
        .collect();
    let mut exit_ev = KeyEvent::new(KeyEventKind::Press, KeyCode::Char('q'));
    exit_ev.modifiers = KeyModifiers::CONTROL;
    events.push(TerminalEvent::Key(exit_ev));

    let init = state.clone();
    let canvases: Vec<String> = smol::block_on(async move {
        element! {
            PortiaTuiApp(
                initial_state: init,
                cmd_tx: Some(cmd_tx),
                fixed_size: Some((width as u16, height as u16)),
            )
        }
        .mock_terminal_render_loop(MockTerminalConfig::with_events(stream::iter(events)))
        .map(|c| c.to_string())
        .collect()
        .await
    });

    while let Ok(msg) = cmd_rx.try_recv() {
        if let UiToWorkerMsg::UiMutation(m) = msg {
            match m {
                UiLocalMutation::SetSidebarMode(mode) => state.set_sidebar_mode(mode),
                UiLocalMutation::ToggleRawTokenTrace => state.toggle_raw_token_trace(),
                UiLocalMutation::ToggleInlineTokens => {
                    state.show_inline_token_ids = !state.show_inline_token_ids;
                }
            }
        }
    }

    canvases
        .last()
        .cloned()
        .unwrap_or_else(|| render_two_pane_tui_frame(state, width, height, false))
}

fn sample_schema() -> Vec<TableSchemaInfo> {
    let campaigns = TableSchemaInfo::new(
        "campaigns",
        vec![
            ColumnSchema::with_cid(
                0,
                "campaign_id",
                CanonicalSqlType::Integer,
                ColumnConstraint::PrimaryKey,
            ),
            ColumnSchema::with_cid(1, "slug", CanonicalSqlType::Text, ColumnConstraint::NotNull),
        ],
    )
    .with_row_count(3);

    let ledger = TableSchemaInfo::new(
        "ledger_entries",
        vec![
            ColumnSchema::with_cid(
                0,
                "entry_id",
                CanonicalSqlType::Integer,
                ColumnConstraint::PrimaryKey,
            ),
            ColumnSchema::with_cid(
                1,
                "campaign_id",
                CanonicalSqlType::Integer,
                ColumnConstraint::NotNull,
            ),
            ColumnSchema::with_cid(
                2,
                "amount_cents",
                CanonicalSqlType::Integer,
                ColumnConstraint::NotNull,
            ),
            ColumnSchema::with_cid(
                3,
                "policy_decision",
                CanonicalSqlType::Text,
                ColumnConstraint::NotNull,
            ),
            ColumnSchema::with_cid(
                4,
                "lock_state",
                CanonicalSqlType::Text,
                ColumnConstraint::NotNull,
            ),
        ],
    )
    .with_row_count(42)
    .with_foreign_keys(vec![ForeignKeyEdge {
        child_table: "ledger_entries".to_string(),
        child_fk_column: "campaign_id".to_string(),
        parent_table: "campaigns".to_string(),
        parent_pk_column: "campaign_id".to_string(),
        on_delete: ForeignKeyDeleteRule::Cascade,
    }]);

    vec![campaigns, ledger]
}

fn new_test_state(db: &str, tables: Vec<TableSchemaInfo>) -> TwoPaneTuiState {
    TwoPaneTuiState::new(
        db,
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        tables,
    )
}

fn attach_sample_bpe_spans(state: &mut TwoPaneTuiState) {
    state.record_user_prompt_envelope(
        0,
        "",
        "Inspect ledger_entries",
        "<|im_start|>user\nInspect ledger_entries\n",
        vec![TOKEN_IM_START, 872, 198],
    );
    state.push_context_span(
        ContextSpanKind::RelayPenSpan {
            turn_index: 0,
            span_index: 0,
            phase: RelayPhase::ModeLabel,
        },
        PenOwner::RouterPen,
        Some(CartridgeBank::OrientTrunk),
        CartridgeBank::OrientTrunk,
        "READ".to_string(),
        vec![18104],
    );
}

#[allow(clippy::too_many_arguments)]
fn make_obs(
    mode: Mode,
    db_version: u64,
    table_versions: BTreeMap<String, u64>,
    columns: Vec<String>,
    rows: Vec<Vec<Value>>,
    rows_affected: usize,
    op: &str,
    steward_auth: StewardAuthState,
) -> DriverObservation {
    let tv: BTreeMap<crate::driver::TableName, u64> = table_versions
        .into_iter()
        .map(|(k, v)| (crate::driver::TableName::from(k), v))
        .collect();
    let operation = ObservationOperation::from_wire_str(op);
    match mode {
        Mode::Probe => DriverObservation::ok_probe("ev-test", db_version, tv, columns, rows, steward_auth)
            .with_operation(operation)
            .with_rows_affected(rows_affected),
        Mode::Read => DriverObservation::ok_read("ev-test", db_version, tv, columns, rows, operation, steward_auth)
            .with_rows_affected(rows_affected),
        Mode::Write => DriverObservation::ok_write("ev-test", db_version, tv, rows_affected, operation, steward_auth)
            .with_columns_and_rows(columns, rows),
        Mode::Ask => DriverObservation::ok_ask(
            "ev-test",
            db_version,
            tv,
            columns,
            rows,
            rows_affected,
            None,
            None,
            steward_auth,
        )
        .with_operation(operation),
        Mode::Result | Mode::Abstain => {
            DriverObservation::ok_terminal("ev-test", mode, db_version, tv, None, steward_auth)
                .with_columns_and_rows(columns, rows)
                .with_rows_affected(rows_affected)
                .with_operation(operation)
        }
    }
}

#[test]
fn default_workspace_launches_in_full_width_hidden_mode_without_bpe_or_schema_drawer_clutter() {
    let empty_state = new_test_state("/var/db/empty.sqlite", vec![]);
    assert!(!empty_state.sidebar_mode.is_visible());
    assert_eq!(empty_state.effective_sidebar_mode(), SidebarMode::Hidden);
    let empty_frame = render_two_pane_tui_frame(&empty_state, 120, 28, false);
    assert!(empty_frame.contains("Workspace · empty.sqlite"));
    assert!(empty_frame.contains("Enter: send · Ctrl+T: trace · Ctrl+D: exit"));
    assert!(!empty_frame.contains("Tab:"));
    assert!(!empty_frame.contains("Esc: quit"));
    assert!(!empty_frame.contains("Schema ("));
    assert!(!empty_frame.contains("PANE 2: CONTEXT WINDOW"));

    let mut populated = new_test_state("/srv/data/treasury.sqlite", sample_schema())
        .with_steward_policy_columns(["policy_decision"])
        .with_read_only(true);
    let welcome_frame = render_two_pane_tui_frame(&populated, 148, 36, false);
    assert!(welcome_frame.contains("campaigns (3), ledger_entries (42)"));

    attach_sample_bpe_spans(&mut populated);

    assert!(!populated.sidebar_mode.is_visible());
    assert_eq!(populated.effective_sidebar_mode(), SidebarMode::Hidden);

    let frame = render_two_pane_tui_frame(&populated, 148, 36, false);
    for expected in [
        "treasury.sqlite",
        "2 tables",
        "0.8B-Base",
        "(L22)",
        "READ-ONLY",
        "[View: Full-Width]",
        "Workspace · treasury.sqlite",
        "Inspect ledger_entries",
    ] {
        assert!(frame.contains(expected), "missing {expected}");
    }
    assert!(!frame.contains("Schema (2 tables)"));
    assert!(!frame.contains("Tab:"));
    assert!(!frame.contains("248045"));
    assert!(!frame.contains("PANE 2: CONTEXT WINDOW"));
}

#[test]
fn aligned_box_drawing_sql_result_table_and_steward_badges() {
    let mut state = new_test_state("/srv/data/treasury.sqlite", sample_schema())
        .with_steward_policy_columns(["policy_decision"]);

    state.interactions.push(InteractionItem::UserPrompt {
        turn_index: 0,
        schema_header: String::new(),
        user_text: "List ledger entries requiring review".to_string(),
    });
    state.interactions.push(InteractionItem::AssistantTurn {
        turn_index: 0,
        mode: Mode::Read,
        route: Mode::Read.route_tag(),
        plan: "Query ledger entries with governance status.".to_string(),
        payload:
            "SELECT entry_id, region, amount_cents, policy_decision, notes FROM ledger_entries;"
                .to_string(),
        single_pen_verified: PenScheduleVerification::Verified,
    });
    state.interactions.push(InteractionItem::Observation {
        turn_index: 0,
        observation: make_obs(
            Mode::Read,
            2,
            BTreeMap::new(),
            [
                "entry_id",
                "region",
                "amount_cents",
                "policy_decision",
                "notes",
            ]
            .into_iter()
            .map(str::to_string)
            .collect(),
            vec![
                vec![
                    json!(7),
                    json!("東京-NRT"),
                    json!(450),
                    json!("ASK"),
                    json!("Requires human steward sign-off before settlement window closes"),
                ],
                vec![
                    json!(108),
                    json!("chamonix"),
                    json!(129900),
                    json!("ALLOW"),
                    json!("Cleared"),
                ],
            ],
            0,
            "read_only",
            StewardAuthState::NotRequired,
        ),
    });

    let width = 128usize;
    let frame = render_two_pane_tui_frame(&state, width, 26, false);
    if std::env::var_os("PORTIA_PRINT_TUI_PREVIEW").is_some() {
        println!("{frame}");
    }
    for glyph in [
        "┌",
        "┬",
        "├",
        "┼",
        "└",
        "┴",
        "東京-NRT",
        "129900 │",
        "2 rows",
        "…",
    ] {
        assert!(frame.contains(glyph), "missing {glyph}");
    }
    assert!(frame.contains("       7 │") || frame.contains("  7 │"));
    assert!(!frame.contains("\"chamonix\""));

    for (idx, row) in frame.lines().enumerate() {
        assert_eq!(
            UnicodeWidthStr::width(row),
            width,
            "row {idx} width mismatch: {row:?}"
        );
    }
}

#[test]
fn assistant_turns_render_clean_pills_sql_steward_cards_and_strip_xml_tags() {
    let mut state = new_test_state("/srv/data/treasury.sqlite", vec![]);
    state.interactions.push(InteractionItem::UserPrompt {
        turn_index: 0,
        schema_header: String::new(),
        user_text: "Settle entry 7 after steward approval".to_string(),
    });
    for (idx, mode, plan, payload) in [
        (
            0,
            Mode::Probe,
            "Check invariants.",
            "<sql>PRAGMA foreign_key_check;</sql>",
        ),
        (
            0,
            Mode::Read,
            "Inspect entry 7.",
            "<sql>SELECT entry_id FROM ledger_entries WHERE entry_id = 7;</sql>",
        ),
        (
            0,
            Mode::Ask,
            "Request approval.",
            "<to_user>Approve entry 7?</to_user>",
        ),
        (
            1,
            Mode::Write,
            "Apply settlement update.",
            "<sql>UPDATE ledger_entries SET amount_cents = 0 WHERE entry_id = 7;</sql>",
        ),
    ] {
        state.interactions.push(InteractionItem::AssistantTurn {
            turn_index: idx,
            mode,
            route: mode.route_tag(),
            plan: plan.to_string(),
            payload: payload.to_string(),
            single_pen_verified: PenScheduleVerification::Verified,
        });
    }
    let mut tv = BTreeMap::new();
    tv.insert("ledger_entries".to_string(), 5);
    state.interactions.push(InteractionItem::Observation {
        turn_index: 1,
        observation: make_obs(
            Mode::Write,
            5,
            tv,
            vec![],
            vec![],
            1,
            "UPDATE",
            StewardAuthState::Granted,
        ),
    });
    state.interactions.push(InteractionItem::AssistantTurn {
        turn_index: 1,
        mode: Mode::Result,
        route: Mode::Result.route_tag(),
        plan: "Summarize completed settlement.".to_string(),
        payload: "<to_user>Entry 7 settled cleanly after Steward authorization.</to_user>"
            .to_string(),
        single_pen_verified: PenScheduleVerification::Verified,
    });

    let frame = render_two_pane_tui_frame(&state, 132, 44, false);
    for expected in [
        "[PROBE]",
        "[READ]",
        "[ASK]",
        "[WRITE]",
        "[RESULT]",
        "Plan: Apply settlement update.",
        "UPDATE ledger_entries SET amount_cents = 0",
        "STEWARD: GRANTED",
        "db v5",
        "Entry 7 settled cleanly after Steward authorization.",
    ] {
        assert!(frame.contains(expected), "missing {expected}");
    }
    for raw_tag in ["<sql>", "</sql>", "<to_user>", "</to_user>"] {
        assert!(!frame.contains(raw_tag), "leaked raw wire tag {raw_tag}");
    }
}

#[test]
fn keyboard_shortcuts_ignore_tab_ctrl_b_and_ctrl_t_toggles_raw_token_trace() {
    let mut state = new_test_state("/srv/data/treasury.sqlite", sample_schema())
        .with_steward_policy_columns(["policy_decision"]);
    attach_sample_bpe_spans(&mut state);

    let initial = simulate_iocraft_keys_and_render(&mut state, &[], 144, 32);
    assert_eq!(state.effective_sidebar_mode(), SidebarMode::Hidden);
    assert!(initial.contains("[View: Full-Width]"));
    assert!(!initial.contains("248045"));

    let after_tab_and_ctrl_b = simulate_iocraft_keys_and_render(
        &mut state,
        &[
            (KeyCode::Tab, KeyModifiers::NONE),
            (KeyCode::Char('b'), KeyModifiers::CONTROL),
        ],
        144,
        32,
    );
    assert_eq!(state.effective_sidebar_mode(), SidebarMode::Hidden);
    assert!(after_tab_and_ctrl_b.contains("[View: Full-Width]"));
    assert!(!after_tab_and_ctrl_b.contains("248045"));

    let after_ctrl_t = simulate_iocraft_keys_and_render(
        &mut state,
        &[(KeyCode::Char('t'), KeyModifiers::CONTROL)],
        160,
        36,
    );
    assert!(
        state.sidebar_mode.is_visible()
            && state.effective_sidebar_mode() == SidebarMode::RawTokenTrace
    );
    for trace_marker in [
        "PANE 2: CONTEXT WINDOW & CARTRIDGE BOUNDARIES",
        "248045",
        "OrientTrunk",
    ] {
        assert!(
            after_ctrl_t.contains(trace_marker),
            "missing {trace_marker}"
        );
    }

    let back_to_hidden = simulate_iocraft_keys_and_render(
        &mut state,
        &[(KeyCode::Char('t'), KeyModifiers::CONTROL)],
        144,
        32,
    );
    assert!(
        !state.sidebar_mode.is_visible() && state.effective_sidebar_mode() == SidebarMode::Hidden
    );
    assert!(back_to_hidden.contains("[View: Full-Width]") && !back_to_hidden.contains("248045"));
}

#[test]
fn streaming_turn_starts_pending_transitions_on_finalize_and_rollback_clears_kv_spans() {
    use portia_core::relay::{CompletedRelayTurn, PenSpanRecord, RelayStreamEvent, TypedTurnAction};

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

    // 1. Streaming turn begins in `PenScheduleVerification::Pending` (never prematurely `Verified`):
    state.begin_streaming_assistant_turn(0);
    match state.interactions.last() {
        Some(InteractionItem::AssistantTurn {
            single_pen_verified,
            ..
        }) => assert_eq!(*single_pen_verified, PenScheduleVerification::Pending),
        other => panic!("expected AssistantTurn, got {other:?}"),
    }

    let partial_span = PenSpanRecord {
        step_index: 0,
        phase: RelayPhase::ModeLabel,
        pen: PenOwner::RouterPen,
        producer_bank: Some(CartridgeBank::OrientTrunk),
        consumer_bank: CartridgeBank::OrientTrunk,
        text: " READ]".to_string(),
        token_ids: vec![18104, 60],
    };
    state.apply_relay_stream_event(
        0,
        &RelayStreamEvent::TrunkTokenStepped {
            phase_after: RelayPhase::PostModePrefill,
            selected_mode: Some(Mode::Read),
            piece: " READ]".to_string(),
            span: partial_span.clone(),
            plan_so_far: "Partial plan".to_string(),
            payload_so_far: "SELECT 1".to_string(),
        },
    );
    assert!(state.context_spans.iter().any(|s| matches!(
        s.kind,
        ContextSpanKind::RelayPenSpan { turn_index: 0, .. }
    )));

    // 2. `rollback_streaming_turn` pops the incomplete `Pending` turn (even with non-empty partial
    //    plan/payload) AND clears `context_spans` so UI KV state matches a reset worker:
    state.rollback_streaming_turn();
    assert!(!state.is_streaming);
    assert!(state.context_spans.is_empty());
    assert_eq!(state.total_context_tokens, 0);
    assert!(!state
        .interactions
        .iter()
        .any(|it| matches!(it, InteractionItem::AssistantTurn { .. })));

    // 3. Finalizing with an invalid span schedule sets `PenScheduleVerification::Failed`, whereas
    //    a valid 7-phase Single-Pen schedule sets `PenScheduleVerification::Verified`:
    state.begin_streaming_assistant_turn(1);
    let invalid_completed = CompletedRelayTurn {
        mode: Mode::Read,
        route: Mode::Read.route_tag(),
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
            step_index: 0,
            phase: RelayPhase::TurnOpenPrefill,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: CartridgeBank::OrientTrunk,
            text: "<|im_start|>assistant\n<think>\n[MODE:".to_string(),
            token_ids: vec![1],
        },
        PenSpanRecord {
            step_index: 1,
            phase: RelayPhase::ModeLabel,
            pen: PenOwner::RouterPen,
            producer_bank: Some(CartridgeBank::OrientTrunk),
            consumer_bank: CartridgeBank::OrientTrunk,
            text: " READ]".to_string(),
            token_ids: vec![2],
        },
        PenSpanRecord {
            step_index: 2,
            phase: RelayPhase::PostModePrefill,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: CartridgeBank::Base,
            text: "\nPlan:".to_string(),
            token_ids: vec![3],
        },
        PenSpanRecord {
            step_index: 3,
            phase: RelayPhase::PlanBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(CartridgeBank::Base),
            consumer_bank: CartridgeBank::Base,
            text: " Read.\n".to_string(),
            token_ids: vec![4],
        },
        PenSpanRecord {
            step_index: 4,
            phase: RelayPhase::PostPlanPrefill,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: CartridgeBank::ModePayload(Mode::Read),
            text: "</think>\n<sql>\n".to_string(),
            token_ids: vec![5],
        },
        PenSpanRecord {
            step_index: 5,
            phase: RelayPhase::PayloadBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(CartridgeBank::ModePayload(Mode::Read)),
            consumer_bank: CartridgeBank::ModePayload(Mode::Read),
            text: "SELECT 1;".to_string(),
            token_ids: vec![6],
        },
        PenSpanRecord {
            step_index: 6,
            phase: RelayPhase::PayloadBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(CartridgeBank::ModePayload(Mode::Read)),
            consumer_bank: CartridgeBank::Base,
            text: "\n</sql>".to_string(),
            token_ids: vec![7],
        },
        PenSpanRecord {
            step_index: 7,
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
    use super::sql_highlight::highlight_sql_mixed_lines;
    use super::state::ContextSpanKind;
    use super::trace_drawer::{coalesce_cartridge_epochs, summarize_loaded_cartridge_rack};
    use portia_core::PrefillSegmentKind;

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
    assert!(epochs[2].mount_reason.contains("ModePlan(READ)"));
    let cards = summarize_loaded_cartridge_rack(&state);
    assert!(cards[2].is_currently_mounted);

    let sql_lines = highlight_sql_mixed_lines(
        "/* multi-line SELECT\n   UPDATE comment */ SELECT \"SELECT\", `FROM` FROM t;",
        false,
    );
    assert_eq!(sql_lines.len(), 2);
}
