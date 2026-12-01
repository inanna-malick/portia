//! `Qwen3.5` BPE control-token badge extraction and inline raw-trace annotations (`Ctrl+T`).

use crate::state::ContextSpanKind;
use iocraft::prelude::{Color, MixedTextContent};
use portia_core::bpe::{
    TOKEN_IM_END, TOKEN_IM_START, TOKEN_THINK_CLOSE, TOKEN_THINK_OPEN, TURN_PREFIX_MODE_OPEN_IDS,
};
use portia_core::relay::RelayPhase;
use serde::{Deserialize, Serialize};

/// Known `Qwen3.5` control / structural token annotation for the right-hand Context Window pane.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControlTokenBadge {
    pub token_id: u32,
    pub raw_piece: String,
    pub label: String,
    pub role: ControlTokenRole,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ControlTokenRole {
    ChatMlBoundary,
    ThinkDelimiter,
    ModeHeaderFraming,
    ModeDecisionToken,
    ModeContinuation,
    RouteDelimiter,
    NewlineAnchor,
    HealedMergedDelimiter,
}

pub(crate) fn estimate_token_count(text: &str) -> usize {
    if text.is_empty() {
        0
    } else {
        (text.len().div_ceil(4)).max(1)
    }
}

/// Extract known `Qwen3.5` BPE control tokens and mode decision registers from a context span.
#[must_use]
pub fn extract_control_token_badges(
    profile: portia_rpc::ArchitectureProfileKind,
    raw_text: &str,
    token_ids: &[u32],
    kind: ContextSpanKind,
) -> Vec<ControlTokenBadge> {
    if profile != portia_rpc::ArchitectureProfileKind::Qwen35Hybrid {
        return Vec::new();
    }
    let mut badges = Vec::new();

    let mode_header = matches!(kind, ContextSpanKind::RelayPenSpan { phase: RelayPhase::ModeLabel, .. });
    for (index, &tid) in token_ids.iter().enumerate() {
        match tid {
            TOKEN_IM_START => badges.push(ControlTokenBadge {
                token_id: TOKEN_IM_START,
                raw_piece: "<|im_start|>".to_string(),
                label: "ChatML Turn Open".to_string(),
                role: ControlTokenRole::ChatMlBoundary,
            }),
            TOKEN_IM_END => badges.push(ControlTokenBadge {
                token_id: TOKEN_IM_END,
                raw_piece: "<|im_end|>".to_string(),
                label: "ChatML Turn Close".to_string(),
                role: ControlTokenRole::ChatMlBoundary,
            }),
            TOKEN_THINK_OPEN => badges.push(ControlTokenBadge {
                token_id: TOKEN_THINK_OPEN,
                raw_piece: "<think>".to_string(),
                label: "CoT Think Open".to_string(),
                role: ControlTokenRole::ThinkDelimiter,
            }),
            TOKEN_THINK_CLOSE => badges.push(ControlTokenBadge {
                token_id: TOKEN_THINK_CLOSE,
                raw_piece: "</think>".to_string(),
                label: "CoT Think Close".to_string(),
                role: ControlTokenRole::ThinkDelimiter,
            }),
            60 if matches!(
                kind,
                ContextSpanKind::RelayPenSpan {
                    phase: RelayPhase::ModeLabel,
                    ..
                }
            ) =>
            {
                badges.push(ControlTokenBadge {
                    token_id: 60,
                    raw_piece: "]".to_string(),
                    label: "Mode Header Close Bracket".to_string(),
                    role: ControlTokenRole::ModeHeaderFraming,
                })
            }
            271 => badges.push(ControlTokenBadge {
                token_id: 271,
                raw_piece: "\\n\\n".to_string(),
                label: "Merged Double-LF (BPE Healed -> 198)".to_string(),
                role: ControlTokenRole::HealedMergedDelimiter,
            }),
            _ if mode_header => badges.push(ControlTokenBadge {
                token_id: tid,
                raw_piece: if token_ids.len() == 1 { raw_text.to_owned() } else { String::new() },
                label: format!("Mode label token {tid}"),
                role: if index == 0 { ControlTokenRole::ModeDecisionToken } else { ControlTokenRole::ModeContinuation },
            }),
            _ => {}
        }
    }

    if badges.is_empty() {
        fallback_text_control_badges(raw_text, &mut badges);
    }

    badges
}

fn fallback_text_control_badges(
    raw_text: &str,
    badges: &mut Vec<ControlTokenBadge>,
) {
    if raw_text.contains("<|im_start|>") {
        badges.push(ControlTokenBadge {
            token_id: TOKEN_IM_START,
            raw_piece: "<|im_start|>".to_string(),
            label: "ChatML Turn Open".to_string(),
            role: ControlTokenRole::ChatMlBoundary,
        });
    }
    if raw_text.contains("<think>") {
        badges.push(ControlTokenBadge {
            token_id: TOKEN_THINK_OPEN,
            raw_piece: "<think>".to_string(),
            label: "CoT Think Open".to_string(),
            role: ControlTokenRole::ThinkDelimiter,
        });
    }
    if raw_text.contains("[MODE:") {
        badges.push(ControlTokenBadge {
            token_id: TURN_PREFIX_MODE_OPEN_IDS[1],
            raw_piece: format!(
                "[MODE: ({}, {}, {})",
                TURN_PREFIX_MODE_OPEN_IDS[0],
                TURN_PREFIX_MODE_OPEN_IDS[1],
                TURN_PREFIX_MODE_OPEN_IDS[2]
            ),
            label: "HarnessPen H=0 Mode Anchor".to_string(),
            role: ControlTokenRole::ModeHeaderFraming,
        });
    }
    if raw_text.starts_with("\nPlan:") {
        badges.push(ControlTokenBadge {
            token_id: 198,
            raw_piece: "\\nPlan: (198, 19860, 25)".to_string(),
            label: "Cartridge-Switch Newline + Plan Anchor".to_string(),
            role: ControlTokenRole::NewlineAnchor,
        });
    }
    if raw_text.contains("</think>") {
        badges.push(ControlTokenBadge {
            token_id: TOKEN_THINK_CLOSE,
            raw_piece: "</think>".to_string(),
            label: "CoT Think Close".to_string(),
            role: ControlTokenRole::ThinkDelimiter,
        });
    }
    if raw_text.contains("<|im_end|>") {
        badges.push(ControlTokenBadge {
            token_id: TOKEN_IM_END,
            raw_piece: "<|im_end|>".to_string(),
            label: "ChatML Turn Close (Base Bank)".to_string(),
            role: ControlTokenRole::ChatMlBoundary,
        });
    }
}

/// Build collision-free styled spans for one raw line in `RawTokenTrace`, keeping literal user
/// `'«'` / `'»'` characters unstyled while highlighting genuine BPE control-token badges in cyan.
pub(crate) fn build_inline_control_token_line_spans(
    indent: &str,
    raw_line: &str,
    has_trailing_newline: bool,
) -> Vec<MixedTextContent> {
    let mode_word_tid = TURN_PREFIX_MODE_OPEN_IDS[1];
    let patterns: [(&str, String); 6] = [
        ("<|im_start|>", format!("«{TOKEN_IM_START}:<|im_start|>»")),
        ("<|im_end|>", format!("«{TOKEN_IM_END}:<|im_end|>»")),
        ("<think>", format!("«{TOKEN_THINK_OPEN}:<think>»")),
        ("</think>", format!("«{TOKEN_THINK_CLOSE}:</think>»")),
        ("[MODE:", format!("«58:[»«{mode_word_tid}:MODE»«25::»")),
        ("Plan:", "«19860:Plan»«25::»".to_string()),
    ];
    let mut spans = Vec::new();
    let mut plain_buf = String::from(indent);
    let mut rest = raw_line;
    while !rest.is_empty() {
        let earliest = patterns
            .iter()
            .enumerate()
            .filter_map(|(p_idx, (pat, _))| rest.find(pat).map(|pos| (pos, p_idx)))
            .min_by_key(|&(pos, _)| pos);
        let Some((pos, p_idx)) = earliest else {
            plain_buf.push_str(rest);
            break;
        };
        if pos > 0 {
            plain_buf.push_str(&rest[..pos]);
        }
        if !plain_buf.is_empty() {
            spans.push(MixedTextContent::new(std::mem::take(&mut plain_buf)));
        }
        let (pat, badge) = &patterns[p_idx];
        spans.push(MixedTextContent::new(badge.clone()).color(Color::Cyan));
        rest = &rest[pos + pat.len()..];
    }
    if !plain_buf.is_empty() {
        spans.push(MixedTextContent::new(plain_buf));
    }
    if has_trailing_newline {
        spans.push(MixedTextContent::new("«198:\\n»").color(Color::Cyan));
    }
    if spans.is_empty() {
        spans.push(MixedTextContent::new(indent));
    }
    spans
}
