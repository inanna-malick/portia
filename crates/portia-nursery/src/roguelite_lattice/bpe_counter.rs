//! Combat-strategy risk enums (`DeltaNetWashoutRisk`, `GqaCollisionRisk`), assessment structs,
//! and empirical Qwen3.5 BPE subword counters for `<tool_response>` JSON/SQL payloads.

use portia_core::domain::CombatStrategyClass;
use serde::{Deserialize, Serialize};

/// Whether `RawTanking` exceeds the effective linear-attention retention budget (`|Type| == 2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeltaNetWashoutRisk {
    WithinRetentionBudget,
    WashoutUnderTanking,
}

impl DeltaNetWashoutRisk {
    #[inline]
    #[must_use]
    pub const fn is_at_risk(self) -> bool {
        matches!(self, Self::WashoutUnderTanking)
    }
}

/// Whether final-character identifier collisions stress GQA induction heads (`|Type| == 2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GqaCollisionRisk {
    DistinctIdentifiers,
    FinalCharSwarmCollision,
}

impl GqaCollisionRisk {
    #[inline]
    #[must_use]
    pub const fn is_at_risk(self) -> bool {
        matches!(self, Self::FinalCharSwarmCollision)
    }
}

/// Diagnosis of how a model's context/attention state behaves at a given [`super::RogueliteStressVector`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CombatStrategyAssessment {
    pub recommended_strategy: CombatStrategyClass,
    pub raw_tanking_bpe_tokens: usize,
    pub finesse_surgical_bpe_tokens: usize,
    pub context_compression_ratio_x100: usize,
    pub deltanet_washout_risk: DeltaNetWashoutRisk,
    pub gqa_collision_risk: GqaCollisionRisk,
    pub tactical_prescription: String,
}

/// Deterministic Qwen3.5 BPE subword token counter for serialized `<tool_response>` JSON and SQL strings.
pub fn count_empirical_json_bpe_tokens(payload: &str) -> usize {
    let trimmed = payload.trim();
    if trimmed.is_empty() {
        return 0;
    }

    const SPECIAL_TAGS: [&str; 8] = [
        "<|im_start|>",
        "<|im_end|>",
        "<tool_response>",
        "</tool_response>",
        "<tool_call>",
        "</tool_call>",
        "<think>",
        "</think>",
    ];

    let mut token_count = 0usize;
    let mut alnum_run_bytes = 0usize;
    let mut rest = trimmed;

    while !rest.is_empty() {
        if rest.starts_with('<') {
            if let Some(tag) = SPECIAL_TAGS.iter().copied().find(|t| rest.starts_with(t)) {
                if alnum_run_bytes > 0 {
                    token_count += alnum_run_bytes.div_ceil(4);
                    alnum_run_bytes = 0;
                }
                token_count += 1;
                rest = &rest[tag.len()..];
                continue;
            }
        }
        let Some(ch) = rest.chars().next() else {
            break;
        };
        rest = &rest[ch.len_utf8()..];
        if ch.is_ascii_alphanumeric() {
            alnum_run_bytes += 1;
        } else {
            if alnum_run_bytes > 0 {
                token_count += alnum_run_bytes.div_ceil(4);
                alnum_run_bytes = 0;
            }
            if !ch.is_whitespace() {
                token_count += 1;
            }
        }
    }
    if alnum_run_bytes > 0 {
        token_count += alnum_run_bytes.div_ceil(4);
    }

    token_count.max(1)
}
