//! Power-user BPE token & `CartridgeBank` boundary inspector (`SidebarMode::RawTokenTrace`, `Ctrl+T` / `/trace`).

pub use super::trace_epochs::{
    coalesce_cartridge_epochs, coalesce_cartridge_epochs_for_scale,
    summarize_loaded_cartridge_rack, CartridgeEpoch, LoadedCartridgeBankCard,
};
use super::{annotate_raw_text_with_control_tokens, ContextSpanKind, TwoPaneTuiState};
use iocraft::prelude::{Color, MixedTextContent, Weight};
use portia_core::relay::RelayPhase;
use portia_core::{CartridgeBank, Mode};

fn style_control_token_spans(text: &str) -> Vec<MixedTextContent> {
    let (mut spans, mut rest) = (Vec::new(), text);
    while let Some(open_idx) = rest.find('«') {
        if open_idx > 0 {
            spans.push(MixedTextContent::new(&rest[..open_idx]));
        }
        let after_open = &rest[open_idx..];
        let Some(close_rel) = after_open.find('»') else {
            spans.push(MixedTextContent::new(after_open));
            return spans;
        };
        let badge_end = close_rel + '»'.len_utf8();
        spans.push(MixedTextContent::new(&after_open[..badge_end]).color(Color::Cyan));
        rest = &after_open[badge_end..];
    }
    if !rest.is_empty() || spans.is_empty() {
        spans.push(MixedTextContent::new(rest));
    }
    spans
}

/// Build styled [`MixedTextContent`] lines for `SidebarMode::RawTokenTrace` (`PANE 2: CONTEXT WINDOW`).
#[must_use]
pub fn build_right_context_window_lines(
    state: &TwoPaneTuiState,
    inner_width: usize,
) -> Vec<Vec<MixedTextContent>> {
    let scale = state.model_scale_spec();
    let sep_w = inner_width.saturating_sub(2).max(20);

    let mut lines = vec![
        vec![
            MixedTextContent::new(format!("Scale: {} ", scale.scale_badge))
                .color(Color::Magenta)
                .weight(Weight::Bold),
            MixedTextContent::new(format!(
                "({}) | Tokens: {} | Swaps: {}",
                scale.format_architecture_summary(),
                state.total_context_tokens,
                state.cartridge_switch_count
            ))
            .color(Color::White),
        ],
        vec![MixedTextContent::new(format!(
            "Rack: OrientTrunk {} · ModePayload {} · Bundle: {}",
            scale.format_orient_slots(),
            scale.format_payload_slots(),
            state.cartridge_label
        ))
        .color(Color::Grey)],
        vec![MixedTextContent::new("─".repeat(sep_w)).color(Color::Grey)],
    ];

    if state.context_spans.is_empty() {
        lines.push(vec![MixedTextContent::new(
            "Context window is empty (0 tokens).",
        )
        .color(Color::Grey)]);
        return lines;
    }

    for ep in &coalesce_cartridge_epochs_for_scale(&state.context_spans, &scale) {
        let banner = match (ep.previous_bank, ep.bank) {
            (None, CartridgeBank::Base) => format!(
                "──[>> LOADED Base W_0 ({} SwiGLU + {} DeltaNet + {} GQA) @ tok {:04}: {}]──",
                scale.base_intermediate_size,
                scale.deltanet_layers,
                scale.gqa_layers,
                ep.token_start,
                ep.mount_reason
            ),
            (Some(from), CartridgeBank::OrientTrunk) => format!(
                "──[>> SWAPPED {from:?} ──> OrientTrunk ({}) @ tok {:04}: {}]──",
                scale.format_orient_slots(),
                ep.token_start,
                ep.mount_reason
            ),
            (Some(from), CartridgeBank::ModePlan(m)) => format!(
                "──[>> SWAPPED {from:?} ──> ModePlan({}) ({}) @ tok {:04}: {}]──",
                m.as_str(),
                scale.format_payload_slots(),
                ep.token_start,
                ep.mount_reason
            ),
            (Some(from), CartridgeBank::ModePayload(m)) => format!(
                "──[>> SWAPPED {from:?} ──> ModePayload({}) ({}) @ tok {:04}: {}]──",
                m.as_str(),
                scale.format_payload_slots(),
                ep.token_start,
                ep.mount_reason
            ),
            (Some(from), CartridgeBank::PrefillSegment(seg)) => format!(
                "──[>> SWAPPED {from:?} ──> {} (ASID Prefill) @ tok {:04}: {}]──",
                seg.wire_key(),
                ep.token_start,
                ep.mount_reason
            ),
            (Some(from), CartridgeBank::Base) => format!(
                "──[<< DETACHED {from:?} ──> Base W_0 @ tok {:04}: {}]──",
                ep.token_start, ep.mount_reason
            ),
            (None, other) => format!(
                "──[>> LOADED {other:?} @ tok {:04}: {}]──",
                ep.token_start, ep.mount_reason
            ),
        };
        lines.push(vec![MixedTextContent::new(banner)
            .color(Color::Yellow)
            .weight(Weight::Bold)]);

        let (mut epoch_text, mut router_note) = (String::new(), None);
        for span in &ep.spans {
            if matches!(
                span.kind,
                ContextSpanKind::RelayPenSpan {
                    phase: RelayPhase::ModeLabel,
                    ..
                }
            ) {
                if let Some(m) = Mode::parse_flexible(span.raw_text.trim().trim_end_matches(']')) {
                    router_note = Some(format!(
                        "  <-- (RouterPen: first_tok={} | ']'=60)",
                        m.qwen35_first_token_id()
                    ));
                }
            }
            epoch_text.push_str(&span.raw_text);
        }
        let rendered =
            annotate_raw_text_with_control_tokens(&epoch_text, state.show_inline_token_ids);
        for (line_idx, raw_line) in rendered.lines().filter(|l| !l.is_empty()).enumerate() {
            let indented = format!("  {raw_line}");
            let mut spans = if state.show_inline_token_ids {
                style_control_token_spans(&indented)
            } else {
                vec![MixedTextContent::new(indented)]
            };
            if line_idx == 0 {
                if let Some(note) = &router_note {
                    spans.push(
                        MixedTextContent::new(note.clone())
                            .color(Color::Magenta)
                            .weight(Weight::Bold),
                    );
                }
            }
            lines.push(spans);
        }
    }
    lines
}
