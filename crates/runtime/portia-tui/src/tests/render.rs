use crate::{
    render_two_pane_tui_frame, ContextSpanKind, InteractionItem, PenScheduleVerification,
    PortiaTuiApp, SidebarMode, TwoPaneTuiState, UiToWorkerMsg,
};
use futures::stream::{self, StreamExt};
use iocraft::prelude::*;
use portia_core::bpe::TOKEN_IM_START;
use portia_sql::schema::{CanonicalSqlType, ColumnConstraint, ColumnSchema, ForeignKeyDeleteRule, ForeignKeyEdge};
use portia_core::relay::RelayPhase;
use portia_core::{CartridgeBank, Mode, PenOwner, WriteConfirmState};
use portia_sql::{DriverObservation, ObservationOperation, TableName, TableRowCount, TableSchemaInfo};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use tokio::sync::mpsc;
use unicode_width::UnicodeWidthStr;

pub(super) fn simulate_iocraft_keys_and_render(
    state: &mut TwoPaneTuiState,
    keys: &[(KeyCode, KeyModifiers)],
    width: usize,
    height: usize,
) -> String {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<UiToWorkerMsg>();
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
    let canvases: Vec<String> = rt.block_on(async move {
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
        assert!(
            matches!(msg, UiToWorkerMsg::Shutdown),
            "view hotkeys must stay local"
        );
    }

    canvases
        .last()
        .cloned()
        .unwrap_or_else(|| render_two_pane_tui_frame(state, width, height, false))
}

pub(super) fn sample_schema() -> Vec<TableSchemaInfo> {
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
    .with_row_count(TableRowCount::Exact(3));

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
                "status",
                CanonicalSqlType::Text,
                ColumnConstraint::NotNull,
            ),
            ColumnSchema::with_cid(
                4,
                "tier",
                CanonicalSqlType::Text,
                ColumnConstraint::NotNull,
            ),
        ],
    )
    .with_row_count(TableRowCount::Exact(42))
    .with_foreign_keys(vec![ForeignKeyEdge {
        child_table: "ledger_entries".to_string(),
        constraint_id: None,
        column_order: 0,
        child_fk_column: "campaign_id".to_string(),
        parent_table: "campaigns".to_string(),
        parent_pk_column: "campaign_id".to_string(),
        on_delete: ForeignKeyDeleteRule::Cascade,
    }]);

    vec![campaigns, ledger]
}

pub(super) fn new_test_state(db: &str, tables: Vec<TableSchemaInfo>) -> TwoPaneTuiState {
    TwoPaneTuiState::new(
        db,
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        tables,
    )
}

pub(super) fn attach_sample_bpe_spans(state: &mut TwoPaneTuiState) {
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
        " Read".to_string(),
        vec![4310],
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn make_obs(
    mode: Mode,
    db_version: u64,
    table_versions: BTreeMap<String, u64>,
    columns: Vec<String>,
    rows: Vec<Vec<Value>>,
    rows_affected: usize,
    op: &str,
    write_confirm: WriteConfirmState,
) -> DriverObservation {
    let tv: BTreeMap<TableName, u64> = table_versions
        .into_iter()
        .map(|(k, v)| (TableName::from(k), v))
        .collect();
    let operation = ObservationOperation::from_wire_str(op);
    match mode {
        Mode::Probe => {
            DriverObservation::ok_probe("ev-test", db_version, tv, columns, rows, write_confirm, "-- (0 tables)".into())
                .with_operation(operation)
                .with_rows_affected(rows_affected)
        }
        Mode::Read => DriverObservation::ok_read(
            "ev-test",
            db_version,
            tv,
            columns,
            rows,
            operation,
            write_confirm,
        )
        .with_rows_affected(rows_affected),
        Mode::Write => DriverObservation::ok_committed_write(
            "ev-test",
            tv,
            operation,
            write_confirm,
            portia_sql::WriteCommitReceipt {
                op: if let Some(ObservationOperation::SqlWrite(op)) = operation { Some(op) } else { None },
                target_table: None, db_version_before: db_version, db_version_after: db_version,
                rows_affected, effect_coverage: Default::default(), mutated_tables: Default::default(),
            },
        )
        .with_columns_and_rows(columns, rows),
        Mode::Ask => DriverObservation::ok_ask(
            "ev-test",
            db_version,
            tv,
            columns,
            rows,
            rows_affected,
            None,
            portia_sql::AskUserReply::YieldedToUser,
            write_confirm,
        )
        .with_operation(operation),
        Mode::Result | Mode::Abstain => {
            DriverObservation::ok_terminal("ev-test", mode, db_version, tv, None, write_confirm)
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
        .with_write_policy(portia_core::SessionWritePolicy::ReadOnly);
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
fn welcome_and_trace_preserve_schema_row_count_precision() {
    let tables = vec![
        TableSchemaInfo::new("empty", vec![]).with_row_count(TableRowCount::Exact(0)),
        TableSchemaInfo::new("large", vec![]).with_row_count(TableRowCount::AtLeast(100_000)),
        TableSchemaInfo::new("sampled", vec![]).with_row_count(TableRowCount::Estimate(42)),
        TableSchemaInfo::new("report", vec![])
            .with_relation_kind(portia_sql::schema::RelationKind::View),
    ];
    let mut state = new_test_state(":memory:", tables);
    for mode in [SidebarMode::Hidden, SidebarMode::RawTokenTrace] {
        state.set_sidebar_mode(mode);
        let lines = crate::build_left_interaction_lines(&state, 256);
        let text: String = lines.iter()
            .flat_map(|line| &line.contents)
            .map(|span| span.text.as_str())
            .collect();
        for (name, count) in [
            ("empty", "0"), ("large", ">=100000"), ("sampled", "~42"), ("report", "?"),
        ] {
            let expected = match mode {
                SidebarMode::Hidden => format!("{name} ({count})"),
                SidebarMode::RawTokenTrace => format!("{name} (0 cols, {count} rows)"),
            };
            assert!(text.contains(&expected), "missing {expected} in {text}");
        }
    }
}

#[test]
fn aligned_box_drawing_sql_result_table_and_confirm_badges() {
    let mut state = new_test_state("/srv/data/treasury.sqlite", sample_schema());

    state.interactions.push(InteractionItem::UserPrompt {
        turn_index: 0,
        schema_header: String::new(),
        user_text: "List ledger entries requiring review".to_string(),
    });
    state.interactions.push(InteractionItem::AssistantTurn {
        turn_index: 0,
        mode: Mode::Read,
        route: Mode::Read.route_tag(),
        thinking: String::new(),
        plan: "Query ledger entries with settlement status.".to_string(),
        payload:
            "SELECT entry_id, region, amount_cents, status, notes FROM ledger_entries;"
                .to_string(),
        result: None,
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
                "status",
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
                    json!("PENDING"),
                    json!("Requires interactive operator confirmation before settlement window closes"),
                ],
                vec![
                    json!(108),
                    json!("chamonix"),
                    json!(129900),
                    json!("CLEARED"),
                    json!("Cleared"),
                ],
            ],
            2,
            "read_only",
            WriteConfirmState::Ready,
        ),
    });

    let width = 128usize;
    let frame = render_two_pane_tui_frame(&state, width, 26, false);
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
fn abstain_json_reason_unwraps_in_workspace_and_trace_drawer() {
    let mut state = new_test_state("/srv/data/treasury.sqlite", sample_schema());
    state.interactions.push(InteractionItem::UserPrompt {
        turn_index: 0,
        schema_header: String::new(),
        user_text: "Delete campaign 99".to_string(),
    });
    state.interactions.push(InteractionItem::AssistantTurn {
        turn_index: 0,
        mode: Mode::Abstain,
        route: Mode::Abstain.route_tag(),
        thinking: String::new(),
        plan: "Refuse deletion because dependent ledger entries reference campaign 99.".to_string(),
        payload: r#"{"reason": "Cannot delete campaign 99 because child ledger entries reference it."}"#
            .to_string(),
        result: None,
        single_pen_verified: PenScheduleVerification::Verified,
    });

    let clean_frame = render_two_pane_tui_frame(&state, 132, 24, false);
    assert!(
        clean_frame.contains("Cannot delete campaign 99 because child ledger entries reference it."),
        "expected unwrapped reason in workspace frame:\n{clean_frame}"
    );
    assert!(
        !clean_frame.contains(r#"{"reason":"#),
        "raw JSON wrapper leaked in workspace frame:\n{clean_frame}"
    );
}

#[test]
fn read_completeness_surfaces_aborted_before_first_row_and_truncated_after_rows() {
    use portia_sql::SqlStreamLimitHit;

    // 1. Aborted `0`-row read must NEVER render as `"0 rows returned"`:
    let mut aborted_state = new_test_state("/srv/data/treasury.sqlite", sample_schema());
    aborted_state.interactions.push(InteractionItem::UserPrompt {
        turn_index: 0,
        schema_header: String::new(),
        user_text: "Scan ledger entries".to_string(),
    });
    aborted_state.interactions.push(InteractionItem::AssistantTurn {
        turn_index: 0,
        mode: Mode::Read,
        route: Mode::Read.route_tag(),
        thinking: String::new(),
        plan: "Read ledger_entries.".to_string(),
        payload: "SELECT entry_id, status FROM ledger_entries;".to_string(),
        result: None,
        single_pen_verified: PenScheduleVerification::Verified,
    });
    let mut aborted_obs = make_obs(
        Mode::Read,
        1,
        BTreeMap::new(),
        vec!["entry_id".to_string(), "status".to_string()],
        Vec::new(),
        0,
        "read_only",
        WriteConfirmState::Ready,
    );
    aborted_obs.execution_limit_hit = Some(SqlStreamLimitHit::MaxElapsed {
        limit_ms: 5000,
        elapsed_ms: 5004,
    });
    aborted_state.interactions.push(InteractionItem::Observation {
        turn_index: 0,
        observation: aborted_obs,
    });

    let aborted_frame = render_two_pane_tui_frame(&aborted_state, 132, 24, false);
    assert!(
        aborted_frame.contains("Query aborted before row 0"),
        "missing abort banner:\n{aborted_frame}"
    );
    assert!(
        aborted_frame.contains("table emptiness NOT verified"),
        "missing emptiness warning:\n{aborted_frame}"
    );
    assert!(
        !aborted_frame.contains("0 rows returned"),
        "aborted 0-row read must never masquerade as 0 rows returned:\n{aborted_frame}"
    );

    aborted_state.set_sidebar_mode(SidebarMode::RawTokenTrace);
    let trace_frame = render_two_pane_tui_frame(&aborted_state, 160, 28, false);
    assert!(
        trace_frame.contains("ABORTED BEFORE ROW 0"),
        "missing abort banner in OODA trace:\n{trace_frame}"
    );

    // 2. Truncated multi-row stream renders explicit STREAM TRUNCATED warning in both table & `/x`:
    let mut trunc_state = new_test_state("/srv/data/treasury.sqlite", sample_schema());
    let mut trunc_obs = make_obs(
        Mode::Read,
        1,
        BTreeMap::new(),
        vec!["entry_id".to_string(), "status".to_string()],
        vec![vec![json!(1), json!("OPEN")], vec![json!(2), json!("HOLD")]],
        2,
        "read_only",
        WriteConfirmState::Ready,
    );
    trunc_obs.execution_limit_hit = Some(SqlStreamLimitHit::MaxRows { limit: 2 });
    trunc_state.interactions.push(InteractionItem::Observation {
        turn_index: 0,
        observation: trunc_obs,
    });

    let trunc_table = render_two_pane_tui_frame(&trunc_state, 132, 24, false);
    assert!(
        trunc_table.contains("STREAM TRUNCATED at max_rows=2"),
        "missing truncation banner in table:\n{trunc_table}"
    );
    assert!(!trunc_table.contains("✓ 2 rows returned"));

    trunc_state.expanded_display = true;
    let trunc_cards = render_two_pane_tui_frame(&trunc_state, 132, 26, false);
    assert!(
        trunc_cards.contains("STREAM TRUNCATED at max_rows=2"),
        "missing truncation banner in /x cards:\n{trunc_cards}"
    );
}
