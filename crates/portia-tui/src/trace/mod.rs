//! Right-hand Context Window & `CartridgeBank` Inspector (`SidebarMode::RawTokenTrace`, `Ctrl+T`).

pub mod drawer;
pub mod epochs;
pub mod tokens;

pub use drawer::build_right_context_window_lines;
pub use epochs::{
    coalesce_cartridge_epochs, coalesce_cartridge_epochs_for_scale,
    summarize_loaded_cartridge_rack, CartridgeEpoch, LoadedCartridgeBankCard,
};
pub use tokens::{
    annotate_raw_text_with_control_tokens, extract_control_token_badges, ControlTokenBadge,
    ControlTokenRole,
};

use crate::app::chrome::build_right_pane_title;
use crate::state::{SidebarMode, TwoPaneTuiState};
use iocraft::prelude::*;

/// Build styled [`MixedTextContent`] lines for whichever right-hand drawer mode is active.
#[must_use]
pub fn build_right_drawer_lines(
    state: &TwoPaneTuiState,
    inner_width: usize,
) -> Vec<Vec<MixedTextContent>> {
    match state.effective_sidebar_mode() {
        SidebarMode::RawTokenTrace => build_right_context_window_lines(state, inner_width),
        SidebarMode::Hidden => Vec::new(),
    }
}

/// Props for [`RightDrawerPane`].
#[derive(Default, Props)]
pub struct RightDrawerPaneProps {
    pub state: TwoPaneTuiState,
    pub inner_width: usize,
    pub scroll_handle: Option<Ref<ScrollViewHandle>>,
}

/// Right-hand `iocraft` drawer component (`RawTokenTrace`).
#[component]
pub fn RightDrawerPane(props: &RightDrawerPaneProps) -> impl Into<AnyElement<'static>> {
    let (title, border_color) = build_right_pane_title(&props.state);
    let lines = build_right_drawer_lines(&props.state, props.inner_width);
    let auto_scroll = match props.state.effective_sidebar_mode() {
        SidebarMode::RawTokenTrace => true,
        SidebarMode::Hidden => false,
    };

    element! {
        View(
            width: 100pct,
            height: 100pct,
            flex_direction: FlexDirection::Column,
            border_style: BorderStyle::Round,
            border_color: border_color,
        ) {
            View(width: 100pct, padding_left: 1, padding_right: 1) {
                Text(content: title, color: border_color, weight: Weight::Bold, wrap: TextWrap::NoWrap)
            }
            View(flex_grow: 1.0_f32, width: 100pct, overflow: Overflow::Hidden, padding_left: 1, padding_right: 1) {
                ScrollView(
                    auto_scroll: auto_scroll,
                    keyboard_scroll: Some(false),
                    scrollbar: Some(true),
                    handle: props.scroll_handle,
                ) {
                    View(width: 100pct, flex_direction: FlexDirection::Column) {
                        #(lines.into_iter().map(|contents| {
                            if contents.len() == 1 && contents[0].text.is_empty() {
                                element! { View(height: 1) }.into_any()
                            } else {
                                element! {
                                    MixedText(wrap: TextWrap::Wrap, contents: contents)
                                }.into_any()
                            }
                        }))
                    }
                }
            }
        }
    }
}
