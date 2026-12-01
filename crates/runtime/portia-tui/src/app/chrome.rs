//! `iocraft` workspace chrome: multi-scale `HeaderStatusBar`, pane titles, layout percentages,
//! and pure natural-language composer bar hints.

use crate::state::{InteractionItem, SidebarMode, TwoPaneTuiState};
use iocraft::prelude::*;
use portia_core::{CartridgeBank, Mode};
use std::path::Path;

/// Default placeholder shown when the natural-language prompt composer is empty.
pub const COMPOSER_PLACEHOLDER: &str =
    "Ask a question or give a task in English, or type /help (/x, /rows, /export, /status, /trace)...";

/// Extract a compact human-readable database or module basename for header/title chrome.
#[must_use]
pub fn db_basename(db_path: &str) -> &str {
    let trimmed = db_path.trim();
    if trimmed.is_empty() || trimmed == ":memory:" {
        return ":memory:";
    }
    Path::new(trimmed)
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(trimmed)
}

/// Return horizontal `(left_pct, right_pct)` Flexbox split percentages for `mode`, or `None` when full-width.
#[must_use]
pub const fn sidebar_split_percentages(mode: SidebarMode) -> Option<(f32, f32)> {
    match mode {
        SidebarMode::Hidden => None,
        SidebarMode::RawTokenTrace => Some((46.0, 54.0)),
    }
}

/// Resolve the active `(turn_count, latest_mode)` indicator for the header bar.
#[must_use]
pub fn active_turn_mode_status(state: &TwoPaneTuiState) -> (usize, Option<Mode>) {
    let mut turn_count = 0usize;
    let mut latest_mode = None;
    for item in &state.interactions {
        if let InteractionItem::AssistantTurn {
            turn_index, mode, ..
        } = item
        {
            turn_count = (*turn_index + 1).max(turn_count + 1);
            latest_mode = Some(*mode);
        }
    }
    (turn_count, latest_mode)
}

/// Resolve the session write-confirmation / `--yolo` / read-only status label and badge color.
#[must_use]
pub fn confirm_status_badge(state: &TwoPaneTuiState) -> (String, Color) {
    match state.write_policy {
        portia_core::SessionWritePolicy::ReadOnly => ("READ-ONLY".to_string(), Color::Cyan),
        portia_core::SessionWritePolicy::ConfirmWrites
        | portia_core::SessionWritePolicy::YoloWrites
            if state.latest_write_confirm_state().is_vetoed() =>
        {
            ("WRITE: VETOED".to_string(), Color::Red)
        }
        portia_core::SessionWritePolicy::YoloWrites => {
            ("WRITE: YOLO".to_string(), Color::Yellow)
        }
        portia_core::SessionWritePolicy::ConfirmWrites => {
            ("WRITE: CONFIRM".to_string(), Color::Green)
        }
    }
}

/// Build the dynamic header title for the Left Interaction Pane.
#[must_use]
pub fn build_left_pane_title(state: &TwoPaneTuiState) -> String {
    match state.effective_sidebar_mode() {
        SidebarMode::RawTokenTrace => "PANE 1: INTERACTION & SQLITE ENGINE".to_string(),
        SidebarMode::Hidden => {
            let base = portia_rpc::sanitize_terminal_single_line(db_basename(&state.db_path));
            format!("Workspace · {base}")
        }
    }
}

/// Build the dynamic header title and border color for the Right Drawer.
#[must_use]
pub fn build_right_pane_title(state: &TwoPaneTuiState) -> (String, Color) {
    match state.effective_sidebar_mode() {
        SidebarMode::RawTokenTrace => (
            "PANE 2: CONTEXT WINDOW & CARTRIDGE BOUNDARIES".to_string(),
            Color::Magenta,
        ),
        SidebarMode::Hidden => (String::new(), Color::Grey),
    }
}

/// Build the 1-line title / keybinding hint bar on the composer dock.
#[must_use]
pub fn build_prompt_bar_title(state: &TwoPaneTuiState, active_label: Option<&str>) -> String {
    let safe_label = active_label.map(portia_rpc::sanitize_terminal_single_line);
    let prefix = safe_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(if state.is_streaming {
            "[streaming...]"
        } else {
            "portia>"
        });
    let trace_hint = match state.effective_sidebar_mode() {
        SidebarMode::RawTokenTrace => "Ctrl+T: hide trace",
        SidebarMode::Hidden => "Ctrl+T: trace",
    };
    let esc_hint = if state.is_streaming {
        "Esc/Ctrl+C: cancel turn"
    } else {
        "Ctrl+D: exit"
    };
    format!("{prefix} · Enter: send · {trace_hint} · {esc_hint}")
}

/// Props for [`HeaderStatusBar`].
#[derive(Default, Props)]
pub struct HeaderStatusBarProps {
    pub state: TwoPaneTuiState,
}

/// Top status bar rendering active DB, multi-scale `Qwen3.5` badge, write-confirmation status, and `/x`.
#[component]
pub fn HeaderStatusBar(props: &HeaderStatusBarProps) -> impl Into<AnyElement<'static>> {
    let state = &props.state;
    let mode = state.effective_sidebar_mode();
    let base = portia_rpc::sanitize_terminal_single_line(db_basename(&state.db_path));
    let scale = state.model_scale_spec();
    let tbl_count = state.tables.len();
    let tbl_noun = if tbl_count == 1 { "table" } else { "tables" };
    let (guard_label, guard_color) = confirm_status_badge(state);
    let (turn_count, latest_mode) = active_turn_mode_status(state);

    let mode_indicator = if state.is_streaming {
        match latest_mode {
            Some(m) => format!("STREAMING · {}", m.as_str()),
            None => "STREAMING".to_string(),
        }
    } else {
        match latest_mode {
            Some(m) => format!("Turn {turn_count} · {}", m.as_str()),
            None => "READY".to_string(),
        }
    };

    let mut left_spans = vec![
        MixedTextContent::new("[portia]")
            .color(Color::Cyan)
            .weight(Weight::Bold),
        MixedTextContent::new(format!(" {base} "))
            .color(Color::White)
            .weight(Weight::Bold),
        MixedTextContent::new(format!("({tbl_count} {tbl_noun}) │ ")).color(Color::Grey),
        MixedTextContent::new(format!("{} ", scale.scale_badge))
            .color(Color::Magenta)
            .weight(Weight::Bold),
        MixedTextContent::new(scale.orient_site_coord.map_or_else(
            || "│ ".to_string(),
            |_| format!("(L{}) │ ", scale.router_layer),
        ))
        .color(Color::Grey),
        MixedTextContent::new(format!("{guard_label} "))
            .color(guard_color)
            .weight(Weight::Bold),
    ];

    if state.expanded_display {
        left_spans.push(MixedTextContent::new("│ /x ").color(Color::Cyan));
    }

    let (right_text, right_color) = match mode {
        SidebarMode::RawTokenTrace => {
            let bank_str = match state.last_mounted_bank {
                Some(CartridgeBank::ThinkingStance) => "ThinkingStance",
                Some(CartridgeBank::OrientTrunk) => "OrientTrunk",
                Some(CartridgeBank::ModePayload(m)) => m.as_str(),
                Some(
                    bank @ (CartridgeBank::ModePlan(_)
                    | CartridgeBank::ExoRole(_)
                    | CartridgeBank::ExoPlan(_)
                    | CartridgeBank::ExoPayload(_)
                    | CartridgeBank::PrefillSegment(_)),
                ) => {
                    bank.wire_key()
                }
                Some(CartridgeBank::Base) | None => "Base W_0",
            };
            (
                format!(
                    "[{mode_indicator}] │ TRACE: {bank_str} · {} tok · {} swaps",
                    state.total_context_tokens, state.cartridge_switch_count
                ),
                Color::Magenta,
            )
        }
        SidebarMode::Hidden => (
            format!("[{mode_indicator}] │ [View: Full-Width]"),
            Color::Grey,
        ),
    };

    element! {
        View(
            width: 100pct,
            height: 1,
            flex_direction: FlexDirection::Row,
            justify_content: JustifyContent::SpaceBetween,
        ) {
            View(flex_shrink: 1.0_f32, overflow: Overflow::Hidden) {
                MixedText(wrap: TextWrap::NoWrap, contents: left_spans)
            }
            View(flex_shrink: 0.0_f32) {
                Text(
                    content: right_text,
                    color: right_color,
                    wrap: TextWrap::NoWrap,
                    weight: if state.is_streaming { Weight::Bold } else { Weight::Normal },
                )
            }
        }
    }
}
