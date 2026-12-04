//! Power-user BPE token & `CartridgeBank` boundary inspector (`SidebarMode::RawTokenTrace`, `Ctrl+T` / `/trace`).

use super::epochs::coalesce_cartridge_epochs_for_scale;
use crate::state::{ContextSpanKind, TwoPaneTuiState};
use iocraft::prelude::{Color, MixedTextContent, Weight};
use portia_core::relay::RelayPhase;
use portia_core::CartridgeBank;
use portia_rpc::{sanitize_terminal_single_line, sanitize_terminal_text};

/// Build styled [`MixedTextContent`] lines for `SidebarMode::RawTokenTrace` (`PANE 2: CONTEXT WINDOW`).
#[must_use]
pub fn build_right_context_window_lines(
    state: &TwoPaneTuiState,
    inner_width: usize,
) -> Vec<Vec<MixedTextContent>> {
    let scale = state.model_scale_spec();
    let qwen35 = scale.architecture_profile == portia_rpc::ArchitectureProfileKind::Qwen35Hybrid;
    let sep_w = inner_width.saturating_sub(2).max(20);
    let safe_bundle = sanitize_terminal_single_line(&state.cartridge_label);

    let mut lines = vec![
        vec![
            MixedTextContent::new(format!("Scale: {} ", scale.scale_badge))
                .color(Color::Magenta)
                .weight(Weight::Bold),
            MixedTextContent::new(format!(
                "({}) | Trace tokens: {} | Swaps: {}",
                scale.format_architecture_summary(),
                state.total_context_tokens,
                state.cartridge_switch_count
            ))
            .color(Color::White),
        ],
        vec![MixedTextContent::new(format!(
            "Rack: OrientTrunk {} · ModePayload {} · Bundle: {safe_bundle}",
            scale.format_orient_slots(),
            scale.format_payload_slots(),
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

    for ep in &coalesce_cartridge_epochs_for_scale(&state.context_spans, scale) {
        let safe_reason = sanitize_terminal_single_line(&ep.mount_reason);
        let banner = match (ep.previous_bank, ep.bank) {
            (None, CartridgeBank::Base) => format!(
                "──[>> LOADED Base W_0 ({}) @ tok {:04}: {safe_reason}]──",
                scale.format_base_trunk_descriptor(false),
                ep.token_start,
            ),
            (Some(from), CartridgeBank::ThinkingStance) => format!(
                "──[>> SWAPPED {from:?} ──> ThinkingStance @ tok {:04}: {safe_reason}]──", ep.token_start
            ),
            (Some(from), CartridgeBank::OrientTrunk) => format!(
                "──[>> SWAPPED {from:?} ──> OrientTrunk ({}) @ tok {:04}: {safe_reason}]──",
                scale.format_orient_slots(),
                ep.token_start,
            ),
            (Some(from), CartridgeBank::ModePlan(m)) => format!(
                "──[>> SWAPPED {from:?} ──> ModePlan({}) ({}) @ tok {:04}: {safe_reason}]──",
                m.as_str(),
                scale.format_payload_slots(),
                ep.token_start,
            ),
            (Some(from), CartridgeBank::ModePayload(m)) => format!(
                "──[>> SWAPPED {from:?} ──> ModePayload({}) ({}) @ tok {:04}: {safe_reason}]──",
                m.as_str(),
                scale.format_payload_slots(),
                ep.token_start,
            ),
            (Some(from), CartridgeBank::ExoRole(role)) => format!(
                "──[>> SWAPPED {from:?} ──> {} @ tok {:04}: {safe_reason}]──",
                role.wire_key(),
                ep.token_start,
            ),
            (Some(from), CartridgeBank::ExoPlan(ch)) => format!(
                "──[>> SWAPPED {from:?} ──> ExoPlan({}) @ tok {:04}: {safe_reason}]──",
                ch.as_str(),
                ep.token_start,
            ),
            (Some(from), CartridgeBank::ExoPayload(ch)) => format!(
                "──[>> SWAPPED {from:?} ──> ExoPayload({}) @ tok {:04}: {safe_reason}]──",
                ch.as_str(),
                ep.token_start,
            ),
            (Some(from), CartridgeBank::PrefillSegment(seg)) => format!(
                "──[>> SWAPPED {from:?} ──> {} (ASID Prefill) @ tok {:04}: {safe_reason}]──",
                seg.wire_key(),
                ep.token_start,
            ),
            (Some(from), CartridgeBank::Base) => format!(
                "──[<< DETACHED {from:?} ──> Base W_0 @ tok {:04}: {safe_reason}]──",
                ep.token_start,
            ),
            (None, other) => format!(
                "──[>> LOADED {other:?} @ tok {:04}: {safe_reason}]──",
                ep.token_start,
            ),
        };
        lines.push(vec![MixedTextContent::new(banner)
            .color(Color::Yellow)
            .weight(Weight::Bold)]);

        let (mut epoch_text, mut router_note) = (String::new(), None);
        for span in &ep.spans {
            if qwen35 && matches!(
                span.kind,
                ContextSpanKind::RelayPenSpan {
                    phase: RelayPhase::ModeLabel,
                    ..
                }
            ) {
                if let Some(tid) = span.token_ids.first().filter(|_| router_note.is_none()) {
                    router_note = Some(format!(
                        "  <-- (RouterPen: first recorded token {tid})"
                    ));
                }
            }
            epoch_text.push_str(&span.raw_text);
        }
        let sanitized_epoch = sanitize_terminal_text(&epoch_text);
        let mut emitted = 0usize;
        for chunk in sanitized_epoch.split_inclusive('\n') {
            let has_nl = chunk.ends_with('\n');
            let raw_line = chunk.strip_suffix('\n').unwrap_or(chunk);
            if raw_line.is_empty() && !has_nl {
                continue;
            }
            if raw_line.is_empty() && !state.show_inline_token_ids {
                continue;
            }
            let mut spans = vec![MixedTextContent::new(format!("  {raw_line}"))];
            if emitted == 0 {
                if let Some(note) = &router_note {
                    spans.push(
                        MixedTextContent::new(note.clone())
                            .color(Color::Magenta)
                            .weight(Weight::Bold),
                    );
                }
            }
            emitted += 1;
            lines.push(spans);
        }
        if state.show_inline_token_ids {
            for span in &ep.spans {
                if !span.control_badges.is_empty() {
                    let mut badges = vec![MixedTextContent::new(format!(
                        "  span {} controls ", span.global_span_index
                    ))];
                    for badge in &span.control_badges {
                        let piece = sanitize_terminal_single_line(&badge.raw_piece);
                        badges.push(MixedTextContent::new(format!(
                            "«{} {piece}» ", badge.token_id
                        )).color(Color::Cyan));
                    }
                    lines.push(badges);
                }
            }
        }
    }
    lines
}
