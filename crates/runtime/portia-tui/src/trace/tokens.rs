//! `Qwen3.5` BPE control-token badge extraction and inline raw-trace annotations (`Ctrl+T`).

use crate::state::ContextSpanKind;
use portia_core::bpe::{
    TOKEN_IM_END, TOKEN_IM_START, TOKEN_THINK_CLOSE, TOKEN_THINK_OPEN,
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
    Newline,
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
            60 if mode_header => {
                badges.push(ControlTokenBadge {
                    token_id: 60,
                    raw_piece: "]".to_string(),
                    label: "Mode Header Close Bracket".to_string(),
                    role: ControlTokenRole::ModeHeaderFraming,
                })
            }
            198 | 271 => badges.push(ControlTokenBadge {
                token_id: tid,
                raw_piece: if tid == 271 { "\\n\\n" } else { "\\n" }.to_owned(),
                label: "Recorded newline".to_owned(),
                role: ControlTokenRole::Newline,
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

    badges
}
