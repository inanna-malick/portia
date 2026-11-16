//! Interactive `iocraft` out-of-context `[MODE: WRITE]` SQL confirmation (`Button` + revision note)
//! and `[MODE: ASK]` clarification dock.

pub use super::ask_session::{ActiveAskKind, ActiveAskSession, WRITE_CONFIRM_OPTIONS};
use crate::transcript::sql_highlight::highlight_sql_mixed_lines;
use iocraft::prelude::*;
use portia_rpc::sanitize_terminal_single_line;

/// Props for [`ConfirmDock`].
#[derive(Default, Props)]
pub struct ConfirmDockProps {
    pub ask: Option<ActiveAskSession>,
    pub on_select_write_option: Handler<usize>,
}

/// Interactive `iocraft` `[MODE: WRITE]` SQL Confirmation & `[MODE: ASK]` Clarification dock.
#[component]
pub fn ConfirmDock(props: &ConfirmDockProps) -> impl Into<AnyElement<'static>> {
    let Some(ask) = props.ask.clone() else {
        return element! { View() }.into_any();
    };

    let banner = match &ask.kind {
        ActiveAskKind::WriteConfirm {
            revise_mode: true, ..
        } => {
            "⛨ SQL Write Revision Note (type operator feedback below and press Enter, or Esc to go back)"
        }
        ActiveAskKind::WriteConfirm {
            revise_mode: false, ..
        } => {
            "⛨ Confirmation Breakpoint · [MODE: WRITE] (Up/Down + Enter, click Button, or Esc to cancel)"
        }
        ActiveAskKind::Clarify => {
            "▸ Assistant Question (type reply below and press Enter, or Esc to cancel)"
        }
    };

    let body = match &ask.kind {
        ActiveAskKind::WriteConfirm {
            sql,
            cursor,
            revise_mode,
        } => {
            let sql_lines = highlight_sql_mixed_lines(sql, true);
            let controls = if *revise_mode {
                custom_text_hint_element(
                    "  Type your SQL revision note in the input box below and press Enter (Esc returns to ALLOW/DENY).",
                )
            } else {
                let cur = *cursor;
                let base_cb = props.on_select_write_option.clone();
                let items: Vec<_> = WRITE_CONFIRM_OPTIONS.iter().copied().enumerate().collect();
                element! {
                    View(flex_direction: FlexDirection::Column, margin_top: 1) {
                        #(items.into_iter().map(|(idx, choice)| {
                            let is_sel = idx == cur;
                            let cb = base_cb.clone();
                            let prefix = if is_sel { "❯ " } else { "  " };
                            let fg = if is_sel {
                                Color::Yellow
                            } else if idx == 2 {
                                Color::Grey
                            } else {
                                Color::Cyan
                            };
                            element! {
                                Button(
                                    has_focus: false,
                                    handler: move |_| cb(idx),
                                ) {
                                    View(width: 100pct) {
                                        Text(
                                            content: format!("{prefix}{choice}"),
                                            color: fg,
                                            weight: if is_sel { Weight::Bold } else { Weight::Normal },
                                        )
                                    }
                                }
                            }
                        }))
                    }
                }
                .into_any()
            };

            element! {
                View(flex_direction: FlexDirection::Column) {
                    #(sql_lines.into_iter().map(|line| {
                        element! {
                            MixedText(wrap: TextWrap::Wrap, contents: line)
                        }
                    }))
                    #(controls)
                }
            }
            .into_any()
        }
        ActiveAskKind::Clarify => custom_text_hint_element(
            "  Type your answer in the input box below and press Enter.",
        ),
    };

    element! {
        View(
            width: 100pct,
            flex_direction: FlexDirection::Column,
            border_style: BorderStyle::Round,
            border_color: Color::Yellow,
            padding_left: 1,
            padding_right: 1,
        ) {
            Text(content: banner, color: Color::Yellow, weight: Weight::Bold)
            Text(
                content: format!("  {}", sanitize_terminal_single_line(&ask.question)),
                color: Color::White,
                weight: Weight::Bold,
            )
            #(body)
        }
    }
    .into_any()
}

fn custom_text_hint_element(hint: &'static str) -> AnyElement<'static> {
    element! {
        Text(
            content: hint,
            color: Color::Grey,
            italic: true,
        )
    }
    .into_any()
}
