//! Interactive `iocraft` write-confirmation (`Button`) & multi-row candidate disambiguation
//! (`Checkbox`) dock for `[MODE: ASK]`.

pub use super::ask_session::{is_escape_choice, ActiveAskKind, ActiveAskSession};
use iocraft::prelude::*;
use portia_rpc::sanitize_terminal_single_line;

/// Props for [`ConfirmDock`].
#[derive(Default, Props)]
pub struct ConfirmDockProps {
    pub ask: Option<ActiveAskSession>,
    pub on_select_permission: Handler<usize>,
    pub on_toggle_multi: Handler<usize>,
    pub on_submit_multi: Handler<()>,
}

/// Interactive `iocraft` Confirmation Breakpoint / Candidate Disambiguation dock (`Button` & `Checkbox`).
#[component]
pub fn ConfirmDock(props: &ConfirmDockProps) -> impl Into<AnyElement<'static>> {
    let Some(ask) = props.ask.clone() else {
        return element! { View() }.into_any();
    };

    let banner = match &ask.kind {
        ActiveAskKind::Permission { .. } => {
            "⛨ Confirmation Breakpoint (Up/Down + Enter, click Button, or Esc to cancel)"
        }
        ActiveAskKind::MultiSelect { .. } => {
            "▸ Candidate Row Disambiguation (Up/Down + Space to toggle, Enter to submit, Esc to cancel)"
        }
        ActiveAskKind::Clarify => {
            "▸ Assistant Question (type reply below and press Enter, or Esc to cancel)"
        }
    };

    let body = match &ask.kind {
        ActiveAskKind::Permission {
            choices,
            cursor,
            custom_text_mode,
        } => {
            if *custom_text_mode {
                custom_text_hint_element()
            } else {
                let cur = *cursor;
                let items: Vec<_> = choices.iter().cloned().enumerate().collect();
                let base_cb = props.on_select_permission.clone();
                element! {
                    View(flex_direction: FlexDirection::Column, margin_top: 1) {
                        #(items.into_iter().map(|(idx, choice)| {
                            let safe_choice = sanitize_terminal_single_line(&choice);
                            let is_sel = idx == cur;
                            let cb = base_cb.clone();
                            let prefix = if is_sel { "❯ " } else { "  " };
                            let fg = if is_sel {
                                Color::Yellow
                            } else if is_escape_choice(&safe_choice) {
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
                                            content: format!("{prefix}{safe_choice}"),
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
            }
        }
        ActiveAskKind::MultiSelect {
            choices,
            checked,
            cursor,
            custom_text_mode,
        } => {
            if *custom_text_mode {
                custom_text_hint_element()
            } else {
                let cur = *cursor;
                let rows: Vec<_> = choices
                    .iter()
                    .cloned()
                    .zip(checked.iter().copied())
                    .enumerate()
                    .collect();
                let toggle_base = props.on_toggle_multi.clone();
                let submit_cb = props.on_submit_multi.clone();
                element! {
                    View(flex_direction: FlexDirection::Column, margin_top: 1) {
                        #(rows.into_iter().map(|(idx, (choice, is_on))| {
                            let safe_choice = sanitize_terminal_single_line(&choice);
                            let is_sel = idx == cur;
                            let toggle_cb = toggle_base.clone();
                            let fg = if is_sel { Color::Yellow } else { Color::Cyan };
                            element! {
                                View(flex_direction: FlexDirection::Row) {
                                    Text(
                                        content: if is_sel { "❯ " } else { "  " },
                                        color: Color::Yellow,
                                        weight: Weight::Bold,
                                    )
                                    Checkbox(
                                        checked: is_on,
                                        has_focus: false,
                                        on_change: move |_| toggle_cb(idx),
                                    ) {
                                        Text(
                                            content: safe_choice,
                                            color: fg,
                                            weight: if is_sel { Weight::Bold } else { Weight::Normal },
                                        )
                                    }
                                }
                            }
                        }))
                        Button(has_focus: false, handler: move |_| submit_cb(())) {
                            View(margin_top: 1) {
                                Text(
                                    content: "  [Submit Selected Row(s) ↵]",
                                    color: Color::Green,
                                    weight: Weight::Bold,
                                )
                            }
                        }
                    }
                }
                .into_any()
            }
        }
        ActiveAskKind::Clarify => custom_text_hint_element(),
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
            #(ask.context_hint.map(|ctx| element! {
                Text(
                    content: format!("  Context: {}", sanitize_terminal_single_line(&ctx)),
                    color: Color::Grey,
                )
            }))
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

fn custom_text_hint_element() -> AnyElement<'static> {
    element! {
        Text(
            content: "  Type your custom answer in the input box below and press Enter.",
            color: Color::Grey,
            italic: true,
        )
    }
    .into_any()
}
