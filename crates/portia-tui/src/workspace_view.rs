//! Declarative two-pane workspace snapshot component (`PortiaWorkspaceSnapshot`) and composer
//! grapheme-cursor span builder.

use super::drawer_view::RightDrawerPane;
use super::history::{clamp_grapheme_boundary, next_grapheme_boundary, ComposerBuffer};
use super::steward_dock::{ActiveAskSession, StewardDock};
use super::theme_chrome::{
    build_prompt_bar_title, sidebar_split_percentages, HeaderStatusBar, COMPOSER_PLACEHOLDER,
};
use super::transcript_view::LeftTranscriptPane;
use super::{SidebarMode, TwoPaneTuiState};
use iocraft::prelude::*;

/// Compute exact `(left_cols, Option<right_cols>)` integer widths for `total_width`.
#[must_use]
pub fn compute_pane_column_widths(mode: SidebarMode, total_width: usize) -> (usize, Option<usize>) {
    let w = total_width.max(72);
    match sidebar_split_percentages(mode) {
        None => (w, None),
        Some((_left_pct, right_pct)) => {
            let right_w = ((w as f32 * (right_pct / 100.0)).round() as usize).clamp(24, w - 36);
            let left_w = w - right_w;
            (left_w, Some(right_w))
        }
    }
}

pub(super) fn build_composer_spans(buf: &ComposerBuffer, has_focus: bool) -> Vec<MixedTextContent> {
    if buf.text.is_empty() {
        if has_focus {
            let mut chars = COMPOSER_PLACEHOLDER.chars();
            let first = chars.next().unwrap_or(' ');
            let rest: String = chars.collect();
            return vec![
                MixedTextContent::new(first.to_string())
                    .color(Color::Cyan)
                    .invert(),
                MixedTextContent::new(rest).color(Color::DarkGrey),
            ];
        }
        return vec![MixedTextContent::new(COMPOSER_PLACEHOLDER).color(Color::DarkGrey)];
    }

    if !has_focus {
        return vec![MixedTextContent::new(buf.text.clone()).color(Color::White)];
    }

    let pos = clamp_grapheme_boundary(&buf.text, buf.cursor);
    let head = &buf.text[..pos];
    let mut out = Vec::with_capacity(3);
    if !head.is_empty() {
        out.push(MixedTextContent::new(head.to_string()).color(Color::White));
    }
    if pos < buf.text.len() {
        let next = next_grapheme_boundary(&buf.text, pos);
        let cur_grapheme = &buf.text[pos..next];
        let rest = &buf.text[next..];
        out.push(
            MixedTextContent::new(cur_grapheme.to_string())
                .color(Color::Cyan)
                .invert()
                .weight(Weight::Bold),
        );
        if !rest.is_empty() {
            out.push(MixedTextContent::new(rest.to_string()).color(Color::White));
        }
    } else {
        out.push(MixedTextContent::new(" ").color(Color::Cyan).invert());
    }
    out
}

/// Props for [`PortiaWorkspaceSnapshot`].
#[derive(Default, Props)]
pub struct PortiaWorkspaceSnapshotProps {
    pub state: TwoPaneTuiState,
    pub total_width: usize,
    pub total_height: usize,
    pub composer: ComposerBuffer,
    pub composer_has_focus: bool,
    pub left_scroll_handle: Option<Ref<ScrollViewHandle>>,
    pub right_scroll_handle: Option<Ref<ScrollViewHandle>>,
    pub active_ask: Option<ActiveAskSession>,
    pub on_select_permission: Handler<usize>,
    pub on_toggle_multi: Handler<usize>,
    pub on_submit_multi: Handler<()>,
    pub status_hint: Option<String>,
}

/// Fullscreen / headless two-pane workspace view (`HeaderStatusBar` + `LeftTranscriptPane` +
/// optional `RightDrawerPane` + optional `StewardDock` + `ComposerDock`).
#[component]
pub fn PortiaWorkspaceSnapshot(
    props: &mut PortiaWorkspaceSnapshotProps,
) -> impl Into<AnyElement<'static>> {
    let total_w = props.total_width.max(72);
    let total_h = props.total_height.max(16);
    let mode = props.state.effective_sidebar_mode();
    let (left_cols, right_cols_opt) = compute_pane_column_widths(mode, total_w);
    let left_inner_w = left_cols.saturating_sub(4).max(20);

    let prompt_title = build_prompt_bar_title(&props.state, props.status_hint.as_deref());
    let composer_border_color = if props.active_ask.is_some() {
        Color::Yellow
    } else if props.state.is_streaming {
        Color::Magenta
    } else {
        Color::Cyan
    };
    let composer_spans = build_composer_spans(&props.composer, props.composer_has_focus);

    element! {
        View(
            width: total_w as u32,
            height: total_h as u32,
            flex_direction: FlexDirection::Column,
        ) {
            HeaderStatusBar(state: props.state.clone())

            View(
                flex_grow: 1.0_f32,
                width: 100pct,
                flex_direction: FlexDirection::Row,
                overflow: Overflow::Hidden,
            ) {
                View(flex_grow: 1.0_f32, height: 100pct) {
                    LeftTranscriptPane(
                        state: props.state.clone(),
                        inner_width: left_inner_w,
                        scroll_handle: props.left_scroll_handle,
                    )
                }
                #(right_cols_opt.map(|right_cols| {
                    let right_inner_w = right_cols.saturating_sub(4).max(16);
                    element! {
                        View(width: right_cols as u32, height: 100pct) {
                            RightDrawerPane(
                                state: props.state.clone(),
                                inner_width: right_inner_w,
                                scroll_handle: props.right_scroll_handle,
                            )
                        }
                    }
                }))
            }

            StewardDock(
                ask: props.active_ask.clone(),
                on_select_permission: props.on_select_permission.clone(),
                on_toggle_multi: props.on_toggle_multi.clone(),
                on_submit_multi: props.on_submit_multi.clone(),
            )

            View(
                width: 100pct,
                flex_direction: FlexDirection::Column,
                border_style: BorderStyle::Round,
                border_color: composer_border_color,
                padding_left: 1,
                padding_right: 1,
            ) {
                Text(
                    content: prompt_title,
                    color: composer_border_color,
                    weight: Weight::Bold,
                    wrap: TextWrap::NoWrap,
                )
                View(width: 100pct, flex_direction: FlexDirection::Row, overflow: Overflow::Hidden) {
                    Text(content: "❯ ", color: Color::Cyan, weight: Weight::Bold, wrap: TextWrap::NoWrap)
                    View(flex_grow: 1.0_f32, overflow: Overflow::Hidden) {
                        MixedText(
                            wrap: if props.composer.is_empty() { TextWrap::NoWrap } else { TextWrap::Wrap },
                            contents: composer_spans,
                        )
                    }
                }
            }
        }
    }
}
