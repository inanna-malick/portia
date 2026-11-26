use crate::{
    delete_prev_word, delete_to_line_start, export_observation_to_path, format_observation_csv,
    parse_repl_command, parse_row_display_limit_arg, render_two_pane_tui_frame, ComposerBuffer,
    ExportFormat, InteractionItem, PortiaTuiApp, PromptHistory, ReplCommand, SidebarMode,
    TwoPaneTuiState, UiToWorkerMsg, WorkerToUiEvent,
};
use futures::stream::{self, StreamExt};
use iocraft::prelude::*;
use portia_core::domain::{CanonicalSqlType, ColumnConstraint, ColumnSchema};
use portia_core::WriteConfirmState;
use portia_sql::{AskInteractionMode, DriverObservation, ObservationOperation, TableSchemaInfo};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::PathBuf;
use tokio::sync::mpsc;

pub(super) fn press_key(code: KeyCode, modifiers: KeyModifiers) -> TerminalEvent {
    let mut ev = KeyEvent::new(KeyEventKind::Press, code);
    ev.modifiers = modifiers;
    TerminalEvent::Key(ev)
}

fn type_ascii(text: &str) -> Vec<TerminalEvent> {
    text.chars()
        .map(|ch| press_key(KeyCode::Char(ch), KeyModifiers::NONE))
        .collect()
}

pub(super) fn temp_test_path(stem: &str, ext: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "portia_iocraft_{stem}_{}_{nanos}.{ext}",
        std::process::id()
    ))
}

#[test]
fn non_lethal_esc_hierarchy_clears_draft_closes_drawer_and_never_exits_tui() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let tables = vec![TableSchemaInfo::new(
        "campaigns",
        vec![ColumnSchema::with_cid(
            0,
            "id",
            CanonicalSqlType::Integer,
            ColumnConstraint::PrimaryKey,
        )],
    )
    .with_row_count(5)];
    let initial = TwoPaneTuiState::new(
        "/srv/data/campaigns.sqlite",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        tables,
    )
    .with_sidebar_mode(SidebarMode::RawTokenTrace);
    assert_eq!(
        initial.effective_sidebar_mode(),
        SidebarMode::RawTokenTrace
    );

    let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<UiToWorkerMsg>();
    let mut events = Vec::new();
    events.extend(type_ascii("draft question"));
    events.push(press_key(KeyCode::Esc, KeyModifiers::NONE));
    events.push(press_key(KeyCode::Esc, KeyModifiers::NONE));
    events.push(press_key(KeyCode::Esc, KeyModifiers::NONE));
    events.extend(type_ascii("Count active campaigns"));
    events.push(press_key(KeyCode::Enter, KeyModifiers::NONE));
    events.push(press_key(KeyCode::Char('d'), KeyModifiers::CONTROL));

    let frames: Vec<String> = rt.block_on(async move {
        let paced = stream::unfold(events.into_iter(), |mut iter| async move {
            tokio::task::yield_now().await;
            iter.next().map(|ev| (ev, iter))
        });
        element! {
            PortiaTuiApp(
                initial_state: initial,
                cmd_tx: Some(cmd_tx),
                fixed_size: Some((136, 30)),
            )
        }
        .mock_terminal_render_loop(MockTerminalConfig::with_events(paced))
        .map(|c| c.to_string())
        .collect()
        .await
    });

    assert!(
        frames
            .iter()
            .any(|f| f.contains("Esc never exits — use /quit or Ctrl+D on empty input")),
        "expected non-lethal Esc hint in frames"
    );

    let mut submitted = Vec::new();
    let mut saw_shutdown = false;
    while let Ok(msg) = cmd_rx.try_recv() {
        match msg {
            UiToWorkerMsg::SubmitInput(line) => submitted.push(line),
            UiToWorkerMsg::Shutdown => saw_shutdown = true,
        }
    }
    assert_eq!(submitted, vec!["Count active campaigns".to_string()]);
    assert!(saw_shutdown, "Ctrl+D on empty input should emit Shutdown");
}

#[test]
fn prompt_history_preserves_in_progress_draft_and_ctrl_u_ctrl_w_edit_cleanly() {
    let mut hist = PromptHistory::new();
    hist.push("Show top 5 suppliers");
    hist.push("/rows 25");

    assert_eq!(
        hist.prev("half-written query"),
        Some("/rows 25".to_string())
    );
    assert_eq!(
        hist.prev("/rows 25"),
        Some("Show top 5 suppliers".to_string())
    );
    assert_eq!(hist.prev("Show top 5 suppliers"), None);

    assert_eq!(hist.next_entry(), Some("/rows 25".to_string()));
    assert_eq!(hist.next_entry(), Some("half-written query".to_string()));
    assert_eq!(hist.next_entry(), None);

    let sample_w = "Inspect 東京_ledger   now";
    let cursor_before_now = sample_w.find("now").unwrap();
    let (after_w, cur_w) = delete_prev_word(sample_w, cursor_before_now);
    assert_eq!(after_w, "Inspect now");
    assert_eq!(cur_w, "Inspect ".len());

    let (after_u, cur_u) = delete_to_line_start("prefix keep_tail", 7);
    assert_eq!(after_u, "keep_tail");
    assert_eq!(cur_u, 0);

    let zwj_family = "👨‍👩‍👧‍👦";
    let decomposed_e_acute = "e\u{0301}";
    let flag_jp = "🇯🇵";
    let mut buf = ComposerBuffer::new();
    buf.set_text_at_end(format!("A{zwj_family}{decomposed_e_acute}{flag_jp}Z"));
    buf.move_left();
    assert_eq!(&buf.text[buf.cursor..], "Z");
    buf.move_left();
    assert_eq!(&buf.text[buf.cursor..], format!("{flag_jp}Z"));
    buf.move_left();
    assert_eq!(
        &buf.text[buf.cursor..],
        format!("{decomposed_e_acute}{flag_jp}Z")
    );
    buf.delete_forward();
    assert_eq!(buf.text, format!("A{zwj_family}{flag_jp}Z"));
    buf.backspace();
    assert_eq!(buf.text, format!("A{flag_jp}Z"));
    assert_eq!(buf.cursor, 1);
    buf.move_right();
    assert_eq!(&buf.text[buf.cursor..], "Z");

    assert_eq!(parse_repl_command("/x"), ReplCommand::ToggleExpandedDisplay);
    assert_eq!(
        parse_repl_command("/rows 25"),
        ReplCommand::SetRowLimit("25".to_string())
    );
    assert_eq!(
        parse_repl_command("/export /tmp/out.csv"),
        ReplCommand::ExportResults(PathBuf::from("/tmp/out.csv"))
    );
    for passthrough in [
        "/model 2b-base",
        "/schema",
        "/undo",
        "undo",
        "SELECT * FROM ledger;",
    ] {
        assert_eq!(
            parse_repl_command(passthrough),
            ReplCommand::TaskPrompt(passthrough.to_string())
        );
    }
}

#[test]
fn expanded_vertical_record_cards_row_caps_and_csv_json_export_work_end_to_end() {
    assert_eq!(parse_row_display_limit_arg("all").unwrap(), None);
    assert_eq!(parse_row_display_limit_arg("5").unwrap(), Some(5));
    assert!(parse_row_display_limit_arg("0").is_err());

    let mut state = TwoPaneTuiState::new(
        "/srv/data/incidents.sqlite",
        "Qwen/Qwen3.5-2B-Base",
        "portia_v3_unified_cartridge_2b_base.json",
        vec![],
    );
    let long_note =
        "BGP session flap on peer AS64512 with full untruncated diagnostic payload TAIL_MARKER_991";
    let obs = DriverObservation::ok_read(
        "ev-1",
        1,
        BTreeMap::new(),
        vec![
            "incident_id".to_string(),
            "pop_code".to_string(),
            "notes".to_string(),
        ],
        vec![
            vec![json!(101), json!("NRT-TOKYO, \"East\""), json!(long_note)],
            vec![json!(102), json!("FRA-DECIX-02"), json!("Nominal")],
        ],
        ObservationOperation::from_wire_str("SELECT"),
        WriteConfirmState::Ready,
    )
    .with_rows_affected(0);
    state.interactions.push(InteractionItem::Observation {
        turn_index: 0,
        observation: obs,
    });

    state.expanded_display = true;
    state.row_display_limit = Some(1);
    let frame = render_two_pane_tui_frame(&state, 120, 32, false);
    assert!(frame.contains("RECORD 1"));
    assert!(frame.contains("TAIL_MARKER_991"));
    assert!(frame.contains("1 additional row(s) hidden") && frame.contains("/rows all"));

    let csv_path = temp_test_path("incidents_export", "csv");
    let json_path = temp_test_path("incidents_export", "json");
    let latest = state.latest_tabular_observation().expect("latest obs");

    let (fmt_csv, r_csv, c_csv) = export_observation_to_path(latest, &csv_path).unwrap();
    assert_eq!((fmt_csv, r_csv, c_csv), (ExportFormat::Csv, 2, 3));
    let csv_body = std::fs::read_to_string(&csv_path).unwrap();
    assert!(csv_body.starts_with("incident_id,pop_code,notes\n"));
    assert!(csv_body.contains("\"NRT-TOKYO, \"\"East\"\"\""));

    let (fmt_json, r_json, c_json) = export_observation_to_path(latest, &json_path).unwrap();
    assert_eq!((fmt_json, r_json, c_json), (ExportFormat::Json, 2, 3));
    let parsed_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json_path).unwrap()).unwrap();
    assert_eq!(parsed_json.as_array().unwrap().len(), 2);
    assert_eq!(parsed_json[0]["incident_id"], json!(101));

    let _ = std::fs::remove_file(csv_path);
    let _ = std::fs::remove_file(json_path);

    let anon_obs = DriverObservation::ok_read(
        "ev-anon",
        1,
        BTreeMap::new(),
        Vec::new(),
        vec![vec![serde_json::Value::Null, json!("a\nb")]],
        ObservationOperation::from_wire_str("read_only"),
        WriteConfirmState::Ready,
    )
    .with_rows_affected(0);
    assert_eq!(
        format_observation_csv(&anon_obs),
        "col_1,col_2\n,\"a\nb\"\n"
    );
}

#[test]
fn interactive_confirm_dock_keyboard_navigation_resolves_write_confirm_deny_and_revise() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let initial = TwoPaneTuiState::new(
        "/srv/data/treasury.sqlite",
        "Qwen/Qwen3.5-0.8B-Base",
        "none",
        vec![],
    );
    let (event_tx, event_rx) = mpsc::unbounded_channel::<WorkerToUiEvent>();
    let (deny_reply_tx, mut deny_reply_rx) =
        mpsc::channel::<Option<portia_core::SessionInterruptReply>>(1);

    event_tx
        .send(WorkerToUiEvent::AskRequested {
            question: "UPDATE ledger_entries SET amount_cents = 0 WHERE entry_id = 7;".to_string(),
            ask_mode: AskInteractionMode::WriteSqlConfirm {
                sql: "UPDATE ledger_entries SET amount_cents = 0 WHERE entry_id = 7;".to_string(),
            },
            reply_tx: deny_reply_tx,
        })
        .unwrap();

    let events = vec![
        press_key(KeyCode::Down, KeyModifiers::NONE),
        press_key(KeyCode::Enter, KeyModifiers::NONE),
        press_key(KeyCode::Char('q'), KeyModifiers::CONTROL),
    ];

    let initial_first = initial.clone();
    let frames: Vec<String> = rt.block_on(async move {
        let paced = stream::unfold(events.into_iter(), |mut iter| async move {
            tokio::task::yield_now().await;
            iter.next().map(|ev| (ev, iter))
        });
        element! {
            PortiaTuiApp(
                initial_state: initial_first,
                event_rx: Some(event_rx),
                fixed_size: Some((132, 30)),
            )
        }
        .mock_terminal_render_loop(MockTerminalConfig::with_events(paced))
        .map(|c| c.to_string())
        .collect()
        .await
    });

    assert!(frames
        .iter()
        .any(|f| f.contains("Confirmation Breakpoint")));
    assert!(frames
        .iter()
        .any(|f| f.contains("UPDATE ledger_entries SET amount_cents = 0")));
    assert_eq!(
        deny_reply_rx.try_recv().unwrap(),
        Some(portia_core::SessionInterruptReply::VetoWrite)
    );

    let (rev_event_tx, rev_event_rx) = mpsc::unbounded_channel::<WorkerToUiEvent>();
    let (rev_reply_tx, mut rev_reply_rx) =
        mpsc::channel::<Option<portia_core::SessionInterruptReply>>(1);
    rev_event_tx
        .send(WorkerToUiEvent::AskRequested {
            question: "DELETE FROM ledger_entries;".to_string(),
            ask_mode: AskInteractionMode::WriteSqlConfirm {
                sql: "DELETE FROM ledger_entries;".to_string(),
            },
            reply_tx: rev_reply_tx,
        })
        .unwrap();

    let mut rev_events = vec![
        press_key(KeyCode::Down, KeyModifiers::NONE),
        press_key(KeyCode::Down, KeyModifiers::NONE),
        press_key(KeyCode::Enter, KeyModifiers::NONE),
    ];
    rev_events.extend(type_ascii("Scope DELETE to entry_id = 7"));
    rev_events.push(press_key(KeyCode::Enter, KeyModifiers::NONE));
    rev_events.push(press_key(KeyCode::Char('q'), KeyModifiers::CONTROL));

    let rev_frames: Vec<String> = rt.block_on(async move {
        let paced = stream::unfold(rev_events.into_iter(), |mut iter| async move {
            tokio::task::yield_now().await;
            iter.next().map(|ev| (ev, iter))
        });
        element! {
            PortiaTuiApp(
                initial_state: initial,
                event_rx: Some(rev_event_rx),
                fixed_size: Some((132, 30)),
            )
        }
        .mock_terminal_render_loop(MockTerminalConfig::with_events(paced))
        .map(|c| c.to_string())
        .collect()
        .await
    });

    assert!(rev_frames
        .iter()
        .any(|f| f.contains("SQL Write Revision Note")));
    assert_eq!(
        rev_reply_rx.try_recv().unwrap(),
        Some(portia_core::SessionInterruptReply::ReviseWrite {
            operator_note: "Scope DELETE to entry_id = 7".to_string(),
        })
    );
}

#[test]
fn queued_snapshots_coalesce_between_control_events_and_preserve_display_settings() {
    let mut view = TwoPaneTuiState::new("db", "2b-base", "none", vec![]);
    let frame = |count| {
        let mut snapshot = view.session.clone();
        snapshot.total_context_tokens = count;
        WorkerToUiEvent::StateSnapshot(Box::new(snapshot))
    };
    let (tx, mut rx) = mpsc::unbounded_channel();
    let (reply_tx, _reply_rx) = mpsc::channel(1);
    for event in [
        frame(1),
        frame(2),
        WorkerToUiEvent::AskRequested {
            question: "Approve?".into(),
            ask_mode: AskInteractionMode::WriteSqlConfirm {
                sql: "UPDATE t SET x=1".into(),
            },
            reply_tx,
        },
        frame(3),
        frame(4),
        WorkerToUiEvent::InlineTurnCompleted("receipt".into()),
        frame(5),
        WorkerToUiEvent::ExitRequested,
    ] {
        tx.send(event).unwrap();
    }
    drop(tx);
    for command in ["/trace", "/x", "/tokens", "/rows 7"] {
        assert!(view
            .apply_display_command(&parse_repl_command(command))
            .is_some());
    }
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let mut pending = None;
    let mut events = Vec::new();
    rt.block_on(async {
        while let Some(event) = crate::runtime::next_ui_event(&mut rx, &mut pending).await {
            match event {
                WorkerToUiEvent::StateSnapshot(snap) => {
                    view.session = *snap;
                    events.push(view.total_context_tokens.to_string());
                }
                WorkerToUiEvent::AskRequested { question, .. } => events.push(question),
                WorkerToUiEvent::InlineTurnCompleted(receipt) => events.push(receipt),
                WorkerToUiEvent::ExitRequested => events.push("exit".into()),
            }
        }
    });
    assert_eq!(events, ["2", "Approve?", "4", "receipt", "5", "exit"]);
    assert_eq!(view.effective_sidebar_mode(), SidebarMode::RawTokenTrace);
    assert!(view.expanded_display && !view.show_inline_token_ids);
    assert_eq!(view.row_display_limit, Some(7));
    assert!(view
        .apply_display_command(&ReplCommand::Status)
        .unwrap()
        .contains("expanded=true, rows=7"));
}
