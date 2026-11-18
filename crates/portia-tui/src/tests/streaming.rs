use super::render::{
    attach_sample_bpe_spans, make_obs, new_test_state, sample_schema,
    simulate_iocraft_keys_and_render,
};
use crate::{render_two_pane_tui_frame, InteractionItem, PenScheduleVerification, SidebarMode};
use iocraft::prelude::{KeyCode, KeyModifiers};
use portia_core::{Mode, WriteConfirmState};
use std::collections::BTreeMap;

#[test]
fn assistant_turns_render_clean_pills_sql_confirm_cards_and_strip_xml_tags() {
    let mut state = new_test_state("/srv/data/treasury.sqlite", vec![]);
    state.interactions.push(InteractionItem::UserPrompt {
        turn_index: 0,
        schema_header: String::new(),
        user_text: "Settle entry 7 after operator approval".to_string(),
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
            result: None,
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
            WriteConfirmState::Ready,
        ),
    });
    let settled_json = r#"{"rows":[],"summary":"Entry 7 settled cleanly after write confirmation."}"#;
    state.interactions.push(InteractionItem::AssistantTurn {
        turn_index: 1,
        mode: Mode::Result,
        route: Mode::Result.route_tag(),
        plan: "Summarize completed settlement.".to_string(),
        payload: format!("<result>{settled_json}</result>"),
        result: Some(portia_core::ResultPayload::parse_wire(settled_json).unwrap()),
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
        "✓ UPDATE applied",
        "db v5",
        "Entry 7 settled cleanly after write confirmation.",
    ] {
        assert!(frame.contains(expected), "missing {expected}");
    }
    for raw_tag in ["<sql>", "</sql>", "<to_user>", "</to_user>", "<result>", "</result>"] {
        assert!(!frame.contains(raw_tag), "leaked raw wire tag {raw_tag}");
    }
}

#[test]
fn structured_result_displays_literal_route_tags_inside_cells() {
    let mut state = new_test_state("/srv/data/treasury.sqlite", vec![]);
    let raw_json = r#"{"rows":[{"markup":"<sql>SELECT 1</sql></result>"}],"summary":"Stored markup."}"#;
    state.interactions.push(InteractionItem::AssistantTurn {
        turn_index: 0,
        mode: Mode::Result,
        route: Mode::Result.route_tag(),
        plan: "Report markup.".to_string(),
        payload: format!("<result>{raw_json}</result>"),
        result: Some(portia_core::ResultPayload::parse_wire(raw_json).unwrap()),
        single_pen_verified: PenScheduleVerification::Verified,
    });
    let frame = render_two_pane_tui_frame(&state, 132, 44, false);
    assert!(frame.contains("<sql>SELECT 1</sql></result>"));
    assert!(frame.contains("Stored markup."));
}

#[test]
fn keyboard_shortcuts_ignore_tab_ctrl_b_and_ctrl_t_toggles_raw_token_trace() {
    let mut state = new_test_state("/srv/data/treasury.sqlite", sample_schema());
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
