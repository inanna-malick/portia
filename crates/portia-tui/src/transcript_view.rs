//! `iocraft` Left Interaction & Transcript Pane (`Workspace` mode ⋈ power-user `RawTokenTrace` OODA mode).

use super::sql_highlight::strip_wire_route_tags;
use super::theme_chrome::build_left_pane_title;
use super::transcript_ooda::build_ooda_trace_lines;
use super::transcript_workspace::build_clean_workspace_lines;
use super::{SidebarMode, TwoPaneTuiState};
use iocraft::prelude::*;

/// Styled line entry for `LeftTranscriptPane`, specifying whether `iocraft` should word-wrap it.
#[derive(Clone, Default)]
pub struct TranscriptLine {
    pub contents: Vec<MixedTextContent>,
    pub wrap: bool,
}

impl TranscriptLine {
    pub(super) fn wrapped(contents: Vec<MixedTextContent>) -> Self {
        Self {
            contents,
            wrap: true,
        }
    }

    pub(super) fn no_wrap(contents: Vec<MixedTextContent>) -> Self {
        Self {
            contents,
            wrap: false,
        }
    }

    pub(super) fn blank() -> Self {
        Self {
            contents: Vec::new(),
            wrap: false,
        }
    }
}

pub(super) fn normalize_plan_text(plan: &str) -> String {
    let cleaned = portia_rpc::sanitize_terminal_text(&strip_wire_route_tags(plan));
    if cleaned.trim().is_empty() {
        return "…".to_string();
    }
    let parts: Vec<&str> = cleaned
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if parts.is_empty() {
        "…".to_string()
    } else {
        parts.join(" ")
    }
}

/// Build left-pane [`TranscriptLine`]s (`Workspace` mode by default, `OODA Trace` in `RawTokenTrace`).
#[must_use]
pub fn build_left_interaction_lines(
    state: &TwoPaneTuiState,
    inner_width: usize,
) -> Vec<TranscriptLine> {
    match state.effective_sidebar_mode() {
        SidebarMode::RawTokenTrace => build_ooda_trace_lines(state, inner_width),
        SidebarMode::Hidden => build_clean_workspace_lines(state, inner_width),
    }
}

/// Props for [`LeftTranscriptPane`].
#[derive(Default, Props)]
pub struct LeftTranscriptPaneProps {
    pub state: TwoPaneTuiState,
    pub inner_width: usize,
    pub scroll_handle: Option<Ref<ScrollViewHandle>>,
}

/// Left-hand `iocraft` conversation, SQL observation, and confirmation transcript pane.
#[component]
pub fn LeftTranscriptPane(props: &LeftTranscriptPaneProps) -> impl Into<AnyElement<'static>> {
    let title = build_left_pane_title(&props.state);
    let lines = build_left_interaction_lines(&props.state, props.inner_width);
    let auto_scroll = props.state.left_viewport.follow_tail;

    element! {
        View(
            width: 100pct,
            height: 100pct,
            flex_direction: FlexDirection::Column,
            border_style: BorderStyle::Round,
            border_color: Color::Cyan,
        ) {
            View(width: 100pct, padding_left: 1, padding_right: 1) {
                Text(content: title, color: Color::Cyan, weight: Weight::Bold, wrap: TextWrap::NoWrap)
            }
            View(flex_grow: 1.0_f32, width: 100pct, overflow: Overflow::Hidden, padding_left: 1, padding_right: 1) {
                ScrollView(
                    auto_scroll: auto_scroll,
                    keyboard_scroll: Some(false),
                    scrollbar: Some(true),
                    handle: props.scroll_handle,
                ) {
                    View(width: 100pct, flex_direction: FlexDirection::Column) {
                        #(lines.into_iter().map(|line| {
                            if line.contents.is_empty()
                                || (line.contents.len() == 1 && line.contents[0].text.is_empty())
                            {
                                element! { View(height: 1) }.into_any()
                            } else {
                                let wrap = if line.wrap {
                                    TextWrap::Wrap
                                } else {
                                    TextWrap::NoWrap
                                };
                                element! {
                                    MixedText(wrap: wrap, contents: line.contents)
                                }.into_any()
                            }
                        }))
                    }
                }
            }
        }
    }
}
