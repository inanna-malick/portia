//! Adversarial `256`-case property-based test suites for `portia-tui`:
//! 1. Extended-grapheme-cluster (`ZWJ` emoji, combining marks, CJK, RTL, control chars) editing
//!    in [`ComposerBuffer`] + [`PromptHistory`] (`0` mid-grapheme cursor splits, `0` C0/DEL/C1 leaks).
//! 2. Hostile terminal escape neutralization (`OSC-52`, `CSI`, `Fe`, `C0`, `DEL`, `C1`), literal
//!    `'«'` / `'»'` guillemet BPE badge disambiguation, and PostgreSQL `$$...$$` / `$tag$...$tag$` +
//!    `[ident]` SQL highlighting across `format_human_readable_session_events` and TUI snapshots.

use iocraft::prelude::MixedTextContent;
use portia_core::bpe::TOKEN_IM_START;
use portia_core::relay::{RelayPhase, TypedTurnAction};
use portia_core::{CartridgeBank, Mode, PenOwner, WriteConfirmState};
use portia_sql::{DriverObservation, ObservationOperation, TableName};
use portia_tui::{
    build_left_interaction_lines, build_right_context_window_lines, extract_control_token_badges,
    format_human_readable_session_events, highlight_sql_mixed_lines, is_grapheme_boundary,
    render_two_pane_tui_frame, AnnotatedContextSpan, ComposerBuffer, ContextSpanKind,
    InteractionItem, PenScheduleVerification, PromptHistory, SessionEvent, SidebarMode,
    TranscriptLine, TwoPaneTuiState,
};
use proptest::prelude::*;
use serde_json::json;
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
enum ComposerEditOp {
    InsertChar(char),
    InsertPasted(String),
    Backspace,
    DeleteForward,
    MoveLeft,
    MoveRight,
    MoveHome,
    MoveEnd,
    CtrlU,
    CtrlW,
    CorruptCursor(usize),
    HistoryPush(String),
    HistoryUp,
    HistoryDown,
}

fn arb_tricky_char() -> impl Strategy<Value = char> {
    prop_oneof![
        Just('a'),
        Just(' '),
        Just('\u{200d}'), // ZWJ
        Just('\u{fe0f}'), // VS16
        Just('\u{0301}'), // combining acute accent
        Just('👨'),
        Just('👩'),
        Just('🔬'),
        Just('🦀'),
        Just('表'),
        Just('«'),
        Just('»'),
        Just('\x1b'),
        Just('\x07'),
        Just('\x7f'),
        Just('\u{009b}'), // C1 CSI
        Just('\n'),
        Just('\t'),
    ]
}

fn arb_tricky_text() -> impl Strategy<Value = String> {
    prop::collection::vec(
        prop_oneof![
            Just("👨‍👩‍👧‍👦".to_string()),
            Just("👩‍🔬".to_string()),
            Just("e\u{0301}\u{0327}".to_string()),
            Just("🏳️‍🌈".to_string()),
            Just("\x1b]52;c;SGVsbG8=\x07".to_string()),
            Just("\x1b]52;c;SGVsbG8=\x1b\\".to_string()),
            Just("\x1b[2J\x1b[31mRED\x1b[0m".to_string()),
            Just("\u{009b}31mC1CSI".to_string()),
            Just("«user_guillemet»".to_string()),
            Just("$$dollar\nbody$$".to_string()),
            Just("$tag$inner$other$body$tag$".to_string()),
            Just("[bracket_col]".to_string()),
            "[a-zA-Z0-9_ 表🦀]{1,8}",
        ],
        0..=6,
    )
    .prop_map(|parts| parts.concat())
}

fn arb_composer_op() -> impl Strategy<Value = ComposerEditOp> {
    prop_oneof![
        arb_tricky_char().prop_map(ComposerEditOp::InsertChar),
        arb_tricky_text().prop_map(ComposerEditOp::InsertPasted),
        Just(ComposerEditOp::Backspace),
        Just(ComposerEditOp::DeleteForward),
        Just(ComposerEditOp::MoveLeft),
        Just(ComposerEditOp::MoveRight),
        Just(ComposerEditOp::MoveHome),
        Just(ComposerEditOp::MoveEnd),
        Just(ComposerEditOp::CtrlU),
        Just(ComposerEditOp::CtrlW),
        (0usize..64).prop_map(ComposerEditOp::CorruptCursor),
        arb_tricky_text().prop_map(ComposerEditOp::HistoryPush),
        Just(ComposerEditOp::HistoryUp),
        Just(ComposerEditOp::HistoryDown),
    ]
}

fn assert_zero_hostile_controls(rendered: &str, allow_newlines: bool) {
    assert!(
        !rendered.contains("\x1b]52;"),
        "OSC-52 clipboard sequence leaked into rendered output: {rendered:?}"
    );
    for ch in rendered.chars() {
        if allow_newlines && ch == '\n' {
            continue;
        }
        assert!(
            (ch as u32) >= 0x20 && ch != '\x7f' && !('\u{0080}'..='\u{009f}').contains(&ch),
            "hostile control character U+{:04X} leaked into rendered output: {rendered:?}",
            ch as u32
        );
    }
}

fn flatten_mixed_lines(lines: &[Vec<MixedTextContent>]) -> String {
    let mut out = String::new();
    for line in lines {
        for seg in line {
            out.push_str(&seg.text);
        }
        out.push('\n');
    }
    out
}

fn flatten_transcript_lines(lines: &[TranscriptLine]) -> String {
    let mut out = String::new();
    for line in lines {
        for seg in &line.contents {
            out.push_str(&seg.text);
        }
        out.push('\n');
    }
    out
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, failure_persistence: None, .. ProptestConfig::default() })]

    #[test]
    fn composer_buffer_and_history_preserve_extended_grapheme_boundaries_and_strip_controls(
        ops in prop::collection::vec(arb_composer_op(), 1..=48),
    ) {
        let mut buf = ComposerBuffer::new();
        let mut hist = PromptHistory::new();

        for op in ops {
            match op {
                ComposerEditOp::InsertChar(ch) => buf.insert_char(ch),
                ComposerEditOp::InsertPasted(s) => buf.insert_pasted(&s),
                ComposerEditOp::Backspace => buf.backspace(),
                ComposerEditOp::DeleteForward => buf.delete_forward(),
                ComposerEditOp::MoveLeft => buf.move_left(),
                ComposerEditOp::MoveRight => buf.move_right(),
                ComposerEditOp::MoveHome => buf.move_home(),
                ComposerEditOp::MoveEnd => buf.move_end(),
                ComposerEditOp::CtrlU => buf.delete_to_start(),
                ComposerEditOp::CtrlW => buf.delete_word_back(),
                ComposerEditOp::CorruptCursor(raw_idx) => {
                    buf.cursor = raw_idx;
                    buf.move_left();
                }
                ComposerEditOp::HistoryPush(entry) => hist.push(&entry),
                ComposerEditOp::HistoryUp => {
                    let cur = buf.text.clone();
                    if let Some(prev) = hist.prev(&cur) {
                        buf.set_text_at_end(prev);
                    }
                }
                ComposerEditOp::HistoryDown => {
                    if let Some(next) = hist.next_entry() {
                        buf.set_text_at_end(next);
                    }
                }
            }

            prop_assert!(
                buf.cursor <= buf.text.len() && buf.text.is_char_boundary(buf.cursor),
                "cursor {} not on UTF-8 char boundary of {:?}",
                buf.cursor,
                buf.text
            );
            prop_assert!(
                is_grapheme_boundary(&buf.text, buf.cursor),
                "cursor {} split an extended grapheme cluster in {:?}",
                buf.cursor,
                buf.text
            );
            assert_zero_hostile_controls(&buf.text, false);
        }
    }

    #[test]
    fn hostile_ansi_osc52_guillemets_and_pg_dollar_sql_never_leak_or_drop_text(
        col_name in arb_tricky_text(),
        cell_text in arb_tricky_text(),
        err_text in arb_tricky_text(),
        plan_text in arb_tricky_text(),
        guillemet_suffix in "[a-zA-Z0-9_]{3,10}",
        width in 72usize..=148usize,
    ) {
        let bracket_tok = format!("[bracket_{}]", guillemet_suffix);
        let unmatched_marker = format!("unmatched_user_open_{}", guillemet_suffix);
        let hostile_col = format!("col_{}\x1b]52;c;ZXhmaWw=\x07", col_name);
        let hostile_cell = format!("{}\x1b[2J\x1b[31m\u{009b}99m«literal_{}", cell_text, guillemet_suffix);
        let hostile_err = format!("db_err: {}\x1bM\x07\x7f", err_text);
        let sql_payload = format!(
            "SELECT {}, $$line1\n{}\nline2$$, $tag$body$inner$end$tag$ FROM tbl;",
            bracket_tok, cell_text
        );

        let flattened_sql = flatten_mixed_lines(&highlight_sql_mixed_lines(&sql_payload, false));
        assert_zero_hostile_controls(&flattened_sql, true);
        prop_assert!(flattened_sql.contains(&bracket_tok));

        let mut tv = BTreeMap::new();
        tv.insert(TableName::from(format!("tbl\x1b[31m_{}", col_name)), 3);
        let obs_ok = DriverObservation::ok_read(
            "ev-1",
            3,
            tv.clone(),
            vec![hostile_col],
            vec![vec![json!(hostile_cell)]],
            ObservationOperation::from_wire_str("select"),
            WriteConfirmState::Ready,
        )
        .with_rows_affected(1);
        let obs_err = DriverObservation::domain_err(
            "ev-2",
            Mode::Write,
            3,
            tv,
            hostile_err,
            ObservationOperation::from_wire_str("delete"),
            WriteConfirmState::default(),
        );

        let events = vec![
            SessionEvent {
                mode: Mode::Read,
                route: Mode::Read.route_tag(),
                thinking: "Think safely\x1b[2K".into(),
                plan: format!("Plan {}\x1b[2K", plan_text),
                payload: sql_payload.clone(),
                action: TypedTurnAction::ReadQuery { sql: sql_payload.clone() },
                observation: obs_ok.clone(),
                ask_widget: None,
            },
            SessionEvent {
                mode: Mode::Write,
                route: Mode::Write.route_tag(),
                thinking: "Think safely\x1b[2K".into(),
                plan: "Attempt write".into(),
                payload: "DELETE FROM tbl".into(),
                action: TypedTurnAction::WriteMutation { sql: "DELETE FROM tbl".into() },
                observation: obs_err.clone(),
                ask_widget: None,
            },
        ];

        let human = format_human_readable_session_events(&events);
        assert_zero_hostile_controls(&human, true);
        prop_assert!(human.contains("OBSERVE <- DB"));
        prop_assert!(!human.contains("OBSERVE <- SQLite"));

        let span_kind = ContextSpanKind::RelayPenSpan {
            turn_index: 0,
            span_index: 0,
            phase: RelayPhase::PayloadBody,
        };
        let raw_span_text = format!(
            "<|im_start|>user\n«{} and «pair» plus {}",
            unmatched_marker, hostile_cell
        );
        let badges = extract_control_token_badges(portia_rpc::ArchitectureProfileKind::Qwen35Hybrid, &raw_span_text, &[TOKEN_IM_START], span_kind.clone());
        let mut state = TwoPaneTuiState::new(
            format!("/tmp/db_{}.sqlite", col_name),
            "0.8b-base",
            format!("cart_{}", cell_text),
            vec![],
        );
        state.show_inline_token_ids = true;
        state.set_sidebar_mode(SidebarMode::RawTokenTrace);
        state.interactions.push(InteractionItem::UserPrompt {
            turn_index: 0,
            schema_header: String::new(),
            user_text: hostile_cell,
        });
        state.interactions.push(InteractionItem::AssistantTurn {
            turn_index: 0,
            mode: Mode::Read,
            route: Mode::Read.route_tag(),
            thinking: "Think safely\x1b[2K".into(),
            plan: format!("Plan {}", plan_text),
            payload: sql_payload,
            result: None,
            single_pen_verified: PenScheduleVerification::Verified,
        });
        state.interactions.push(InteractionItem::Observation { turn_index: 0, observation: obs_ok });
        state.interactions.push(InteractionItem::Observation { turn_index: 1, observation: obs_err });
        state.context_spans.push(AnnotatedContextSpan {
            global_span_index: 0,
            kind: span_kind,
            pen: PenOwner::RouterPen,
            producer_bank: Some(CartridgeBank::OrientTrunk),
            consumer_bank: CartridgeBank::OrientTrunk,
            cartridge_transition: None,
            token_start: 0,
            token_end: 4,
            token_ids: vec![TOKEN_IM_START, 42, 43, 44],
            raw_text: raw_span_text,
            control_badges: badges,
        });

        let left_txt = flatten_transcript_lines(&build_left_interaction_lines(&state, width));
        assert_zero_hostile_controls(&left_txt, true);

        let right_txt = flatten_mixed_lines(&build_right_context_window_lines(&state, width));
        assert_zero_hostile_controls(&right_txt, true);
        prop_assert!(
            right_txt.contains(&unmatched_marker),
            "literal user '«' must never swallow trailing span text: {:?}",
            right_txt
        );
        prop_assert!(right_txt.contains(&TOKEN_IM_START.to_string()));

        let snapshot_plain = render_two_pane_tui_frame(&state, width, 28, false);
        assert_zero_hostile_controls(&snapshot_plain, true);
    }
}
