//! Shared `Qwen` + `Inkling` sibling deflation wire envelopes, `k_div` divergence cursors,
//! raw unframed Qwen token generation, and teacher-forced `bf16` layer inspection (`ADR-06`, `WSM`).

use super::{ExoDeflatedSiblingsReply, ExoDeflatedSiblingsRequest};
use crate::coords::{keyed_by_layer, CapturedLayerState, LayerMap};
use crate::exo::{is_valid_lowercase_sha256_hex, KvSlotId};
use crate::{CartridgeBank, CoreProtocolError};
use serde::{de, Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Maximum generated-token stem span (`c_hi - c_lo <= 256`) for Qwen sibling deflation.
pub const MAX_QWEN_DEFLATION_STEM_SPAN: usize = 256;

const fn default_one_f64() -> f64 {
    1.0
}

const fn default_base_bank() -> CartridgeBank {
    CartridgeBank::Base
}

const fn default_top_k_logits_16() -> usize {
    16
}

const fn is_false(b: &bool) -> bool {
    !*b
}

/// Experimental arm for Qwen `GenerateDeflatedSiblings` (`gamma == 0.0` allowed on `Random`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QwenDeflationArm {
    #[default]
    Deflated,
    Random,
    ShamDeflate,
}

impl QwenDeflationArm {
    #[inline]
    #[must_use]
    pub const fn allows_zero_gamma(self) -> bool {
        matches!(self, Self::Random)
    }
}

/// Sublayer activation hook site inside a decoder layer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerHookPoint {
    #[default]
    PreMlpNormalized,
    ResidPre,
    ResidPost,
}

/// Layer and `[stem_lo, stem_hi)` generated-token window for Qwen sibling intervention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QwenInterventionSiteSpec {
    pub layer: usize,
    #[serde(alias = "c_lo")]
    pub stem_lo: usize,
    #[serde(alias = "c_hi")]
    pub stem_hi: usize,
    #[serde(default)]
    pub hook_point: LayerHookPoint,
}

impl QwenInterventionSiteSpec {
    pub fn validate(&self, context: &str) -> Result<(), CoreProtocolError> {
        if self.stem_lo >= self.stem_hi {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "{context}: stem_lo ({}) must be strictly < stem_hi ({})",
                self.stem_lo, self.stem_hi
            )));
        }
        let span = self.stem_hi - self.stem_lo;
        if span > MAX_QWEN_DEFLATION_STEM_SPAN {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "{context}: stem span ({span}) exceeds MAX_QWEN_DEFLATION_STEM_SPAN ({MAX_QWEN_DEFLATION_STEM_SPAN})"
            )));
        }
        Ok(())
    }
}

/// Digest-bound `.safetensors` reference to a whitening / inverse-whitening transform
/// (`mean`, `w_whiten`, `w_dewhiten`, `prior_basis`, `retained_axes`).
///
/// Never expanded into inline float arrays over stdio pipes (`R2-19` / `WSM` §2.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WhitenerArtifactRef {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safetensors_path: Option<PathBuf>,
    pub sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blob_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canonical_model_family: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_split_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank_cutoff_tau: Option<f64>,
}

impl WhitenerArtifactRef {
    pub fn validate(&self, context: &str) -> Result<(), CoreProtocolError> {
        if !is_valid_lowercase_sha256_hex(&self.sha256) {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "{context}.sha256 ({:?}) must be a 64-char lowercase hex SHA-256 digest",
                self.sha256
            )));
        }
        if let Some(ref blob_sha) = self.blob_sha256 {
            if !is_valid_lowercase_sha256_hex(blob_sha) {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "{context}.blob_sha256 ({blob_sha:?}) must be a 64-char lowercase hex SHA-256 digest"
                )));
            }
        }
        if self.safetensors_path.is_none() && self.blob_sha256.is_none() {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "{context} must carry either safetensors_path or blob_sha256"
            )));
        }
        if let Some(tau) = self.rank_cutoff_tau {
            if !tau.is_finite() || tau < 0.0 {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "{context}.rank_cutoff_tau ({tau}) must be finite and >= 0.0"
                )));
            }
        }
        Ok(())
    }
}

/// Per-lane Qwen turn specification for `GenerateDeflatedSiblings`.
///
/// `prompt_token_ids[..len - 1]` shares immutable prefix KV across lanes, while
/// `prompt_token_ids[len - 1]` executes per-lane under the branch intervention before sampling token `0`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QwenSiblingTurnSpec {
    pub prompt_token_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_kv_slot: Option<KvSlotId>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prefix_spans: Vec<QwenPrefixSpanSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub persist_lane_kv_slots: Vec<Option<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase: Option<crate::relay::RelayPhase>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grammar_spec: Option<crate::GrammarCartridgeSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pin_subspace: Option<QwenPinSubspaceSpec>,
    pub max_new_tokens: usize,
    #[serde(default)]
    pub temperature: f64,
    #[serde(default = "default_one_f64")]
    pub top_p: f64,
    #[serde(default)]
    pub min_p: f64,
    #[serde(default, alias = "seed_base")]
    pub seed: u64,
    pub stop_token_ids: Vec<u32>,
    #[serde(default = "default_base_bank")]
    pub bank: CartridgeBank,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_slot: Option<KvSlotId>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capture_layers: Vec<usize>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub capture_residual: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub record_post_eos_final_forward: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sidecar_safetensors_out: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub emit_sidecar_blob: bool,
}

impl Default for QwenSiblingTurnSpec {
    fn default() -> Self {
        Self {
            prompt_token_ids: Vec::new(),
            prefix_kv_slot: None,
            prefix_spans: Vec::new(),
            persist_lane_kv_slots: Vec::new(),
            phase: None,
            grammar_spec: None,
            pin_subspace: None,
            max_new_tokens: 1,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 0,
            stop_token_ids: Vec::new(),
            bank: CartridgeBank::Base,
            kv_slot: None,
            capture_layers: Vec::new(),
            capture_residual: false,
            record_post_eos_final_forward: false,
            sidecar_safetensors_out: None,
            emit_sidecar_blob: false,
        }
    }
}

impl QwenSiblingTurnSpec {
    pub fn validate(&self, context: &str) -> Result<(), CoreProtocolError> {
        if self.prompt_token_ids.is_empty() {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "{context}.prompt_token_ids must not be empty"
            )));
        }
        for (idx, sp) in self.prefix_spans.iter().enumerate() {
            sp.validate(&format!("{context}.prefix_spans[{idx}]"))?;
        }
        if let Some(ref pin) = self.pin_subspace {
            pin.validate(&format!("{context}.pin_subspace"))?;
        }
        if let Some(ref p_slot) = self.prefix_kv_slot {
            let trimmed_prefix = p_slot.as_str().trim();
            if trimmed_prefix.is_empty() {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "{context}.prefix_kv_slot must not be whitespace-only"
                )));
            }
            for dst in self.persist_lane_kv_slots.iter().flatten() {
                if dst.trim() == trimmed_prefix {
                    return Err(CoreProtocolError::BoundaryViolation(format!(
                        "{context}.persist_lane_kv_slots cannot overwrite prefix_kv_slot {trimmed_prefix:?}"
                    )));
                }
            }
        }
        if self.max_new_tokens == 0 {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "{context}.max_new_tokens must be >= 1"
            )));
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "{context}.temperature ({}) must be finite and >= 0.0",
                self.temperature
            )));
        }
        if !self.top_p.is_finite() || !(0.0..=1.0).contains(&self.top_p) || self.top_p == 0.0 {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "{context}.top_p ({}) must be finite and in (0.0, 1.0]",
                self.top_p
            )));
        }
        if !self.min_p.is_finite() || !(0.0..=1.0).contains(&self.min_p) {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "{context}.min_p ({}) must be finite and in 0.0..=1.0",
                self.min_p
            )));
        }
        Ok(())
    }
}

/// Qwen `GenerateDeflatedSiblings` request (`"qwen_turn"` wire branch).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QwenDeflatedSiblingsRequest {
    pub qwen_turn: QwenSiblingTurnSpec,
    #[serde(alias = "num_siblings")]
    pub k_siblings: usize,
    #[serde(default, skip_serializing_if = "is_false")]
    pub include_unperturbed_reference: bool,
    #[serde(default)]
    pub arm: QwenDeflationArm,
    pub gamma: f64,
    pub intervention_site: QwenInterventionSiteSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub whitener_ref: Option<WhitenerArtifactRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis_safetensors_out: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub emit_basis_blob: bool,
}

impl QwenDeflatedSiblingsRequest {
    pub fn validate(&self) -> Result<(), CoreProtocolError> {
        if !(1..=super::MAX_DEFLATED_SIBLINGS).contains(&self.k_siblings) {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "QwenDeflatedSiblingsRequest.k_siblings ({}) must be in 1..={}",
                self.k_siblings,
                super::MAX_DEFLATED_SIBLINGS
            )));
        }
        self.qwen_turn.validate("QwenDeflatedSiblingsRequest.qwen_turn")?;
        self.intervention_site
            .validate("QwenDeflatedSiblingsRequest.intervention_site")?;
        if !self.gamma.is_finite() || self.gamma < 0.0 {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "QwenDeflatedSiblingsRequest.gamma ({}) must be finite and >= 0.0",
                self.gamma
            )));
        }
        if self.gamma == 0.0 && !self.arm.allows_zero_gamma() {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "QwenDeflatedSiblingsRequest.gamma == 0.0 is only valid when arm == Random (got {:?})",
                self.arm
            )));
        }
        if let Some(ref wr) = self.whitener_ref {
            wr.validate("QwenDeflatedSiblingsRequest.whitener_ref")?;
        }
        if !self.qwen_turn.persist_lane_kv_slots.is_empty()
            && self.qwen_turn.persist_lane_kv_slots.len() != self.expected_lane_count()
        {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "QwenDeflatedSiblingsRequest.qwen_turn.persist_lane_kv_slots len ({}) != expected_lane_count ({})",
                self.qwen_turn.persist_lane_kv_slots.len(),
                self.expected_lane_count()
            )));
        }
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn expected_lane_count(&self) -> usize {
        self.k_siblings + (self.include_unperturbed_reference as usize)
    }
}

/// Why generation ended on the loaded checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum GenerationStopReason {
    StopToken { token_id: u32 },
    StopDelimiter,
    LengthCapCensored,
}

impl GenerationStopReason {
    #[must_use]
    pub const fn token_id(self) -> Option<u32> {
        match self {
            Self::StopToken { token_id } => Some(token_id),
            Self::StopDelimiter | Self::LengthCapCensored => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_censored(self) -> bool {
        matches!(self, Self::LengthCapCensored)
    }
}

/// Which position supplied a [`PreDivergenceCursor`]'s hidden state (`k_div == 0` vs `k_div - 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "snake_case")]
pub enum PreDivergenceCursorSource {
    PromptEndAtZero,
    AfterConsumedEmittedToken { emitted_index: usize },
}

/// Exact pre-divergence observation at `k_div = lcp(tokens_a, tokens_b)`, storing both lanes'
/// actual hidden states (`lane_a_layers`, `lane_b_layers`) because intervened prefixes can diverge in state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreDivergenceCursor {
    pub k_div: usize,
    pub cursor_source: PreDivergenceCursorSource,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shared_emitted_prefix_tokens: Vec<u32>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty", with = "keyed_by_layer")]
    pub lane_a_layers: LayerMap<CapturedLayerState>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty", with = "keyed_by_layer")]
    pub lane_b_layers: LayerMap<CapturedLayerState>,
}

/// Post-divergence branch suffix from `k_div` onward (`empty` suffixes cannot supply a two-mean midpoint).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PostDivergenceBranchSpan {
    pub lane_index: usize,
    pub start_emitted_offset: usize,
    pub token_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub absolute_positions: Vec<usize>,
    pub stop_reason: GenerationStopReason,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty", with = "keyed_by_layer")]
    pub mean_feature_by_layer: LayerMap<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_eos_final_layers: Option<LayerMap<CapturedLayerState>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sidecar_row_range: Option<(usize, usize)>,
}

impl PostDivergenceBranchSpan {
    #[inline]
    #[must_use]
    pub fn has_nonempty_suffix(&self) -> bool {
        !self.token_ids.is_empty()
    }
}

/// Pairwise lexical divergence classification (`0/K` and identical completions stay in denominators).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SiblingPairVerdictKind {
    Diverged,
    StrictPrefix,
    IdenticalNoDivergence,
}

/// Rich algebraic sum type classifying two sibling token sequences at their Longest Common Prefix (`k_div`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum SiblingDivergenceVerdict {
    Diverged {
        cursor: PreDivergenceCursor,
        branch_a: PostDivergenceBranchSpan,
        branch_b: PostDivergenceBranchSpan,
    },
    StrictPrefix {
        cursor: PreDivergenceCursor,
        shorter_lane: usize,
        branch_a: PostDivergenceBranchSpan,
        branch_b: PostDivergenceBranchSpan,
    },
    IdenticalNoDivergence {
        shared_emitted_tokens: Vec<u32>,
        stop_reason_a: GenerationStopReason,
        stop_reason_b: GenerationStopReason,
    },
}

/// Wire record summarizing pairwise `k_div` divergence between two Qwen sibling lanes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QwenPairwiseCursorRecord {
    pub lane_a: usize,
    pub lane_b: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_div: Option<usize>,
    pub verdict: SiblingPairVerdictKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_divergence_cursor: Option<PreDivergenceCursor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_divergence_span: Option<PostDivergenceBranchSpan>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_divergence_span_b: Option<PostDivergenceBranchSpan>,
}

/// Partition two sibling lane outputs `(lane_a, lane_b)` at their first unequal token `k_div`.
#[must_use]
pub fn partition_qwen_sibling_tokens(
    prompt_len: usize,
    lane_a: &QwenSiblingLaneOutput,
    lane_b: &QwenSiblingLaneOutput,
) -> SiblingDivergenceVerdict {
    let tokens_a = lane_a.emitted_token_ids.as_slice();
    let tokens_b = lane_b.emitted_token_ids.as_slice();
    if tokens_a == tokens_b {
        return SiblingDivergenceVerdict::IdenticalNoDivergence {
            shared_emitted_tokens: tokens_a.to_vec(),
            stop_reason_a: lane_a.stop_reason,
            stop_reason_b: lane_b.stop_reason,
        };
    }
    let k_div = tokens_a
        .iter()
        .zip(tokens_b.iter())
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| tokens_a.len().min(tokens_b.len()));
    let cursor_source = match k_div.checked_sub(1) {
        None => PreDivergenceCursorSource::PromptEndAtZero,
        Some(emitted_index) => PreDivergenceCursorSource::AfterConsumedEmittedToken { emitted_index },
    };
    let cursor = PreDivergenceCursor {
        k_div,
        cursor_source,
        shared_emitted_prefix_tokens: tokens_a[..k_div].to_vec(),
        lane_a_layers: LayerMap::new(),
        lane_b_layers: LayerMap::new(),
    };
    let suffix_a = tokens_a[k_div..].to_vec();
    let suffix_b = tokens_b[k_div..].to_vec();
    let branch_a = PostDivergenceBranchSpan {
        lane_index: lane_a.lane_index,
        start_emitted_offset: k_div,
        absolute_positions: (prompt_len + k_div..prompt_len + tokens_a.len()).collect(),
        token_ids: suffix_a,
        stop_reason: lane_a.stop_reason,
        mean_feature_by_layer: LayerMap::new(),
        post_eos_final_layers: None,
        sidecar_row_range: None,
    };
    let branch_b = PostDivergenceBranchSpan {
        lane_index: lane_b.lane_index,
        start_emitted_offset: k_div,
        absolute_positions: (prompt_len + k_div..prompt_len + tokens_b.len()).collect(),
        token_ids: suffix_b,
        stop_reason: lane_b.stop_reason,
        mean_feature_by_layer: LayerMap::new(),
        post_eos_final_layers: None,
        sidecar_row_range: None,
    };
    if branch_a.token_ids.is_empty() || branch_b.token_ids.is_empty() {
        let shorter_lane = if branch_a.token_ids.is_empty() {
            lane_a.lane_index
        } else {
            lane_b.lane_index
        };
        SiblingDivergenceVerdict::StrictPrefix {
            cursor,
            shorter_lane,
            branch_a,
            branch_b,
        }
    } else {
        SiblingDivergenceVerdict::Diverged {
            cursor,
            branch_a,
            branch_b,
        }
    }
}

/// Completed per-lane output in a `QwenDeflatedSiblingsReply`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QwenSiblingLaneOutput {
    #[serde(default)]
    pub lane_index: usize,
    #[serde(default, skip_serializing_if = "is_false")]
    pub is_unperturbed_reference: bool,
    pub emitted_token_ids: Vec<u32>,
    #[serde(default)]
    pub text: String,
    pub stop_reason: GenerationStopReason,
    #[serde(default)]
    pub stem_token_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persisted_kv_slot: Option<String>,
}

/// Worker reply payload for Qwen `GenerateDeflatedSiblings` (`"qwen_siblings"` wire branch).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QwenDeflatedSiblingsReply {
    pub qwen_siblings: Vec<QwenSiblingLaneOutput>,
    #[serde(default)]
    pub rank_valid_mask: Vec<bool>,
    #[serde(default)]
    pub basis_rank: usize,
    #[serde(default)]
    pub shared_prefix_seq_len: usize,
    #[serde(default)]
    pub max_pairwise_whitened_abs_cos: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pin_subspace_rank: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pin_token_indices: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_pin_basis_abs_cos: Option<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub persisted_kv_slots: Vec<Option<String>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pairwise_cursors: Vec<QwenPairwiseCursorRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sidecar_safetensors_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sidecar_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sidecar_blob_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis_safetensors_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis_blob_sha256: Option<String>,
}

impl QwenDeflatedSiblingsReply {
    pub fn validate_against(&self, req: &QwenDeflatedSiblingsRequest) -> Result<(), CoreProtocolError> {
        req.validate()?;
        let exp_lanes = req.expected_lane_count();
        if self.qwen_siblings.len() != exp_lanes {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "QwenDeflatedSiblingsReply.qwen_siblings.len() ({}) != expected ({exp_lanes})",
                self.qwen_siblings.len()
            )));
        }
        if !self.rank_valid_mask.is_empty() && self.rank_valid_mask.len() != req.k_siblings {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "QwenDeflatedSiblingsReply.rank_valid_mask.len() ({}) != k_siblings ({})",
                self.rank_valid_mask.len(),
                req.k_siblings
            )));
        }
        if self.basis_rank > req.k_siblings {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "QwenDeflatedSiblingsReply.basis_rank ({}) exceeds k_siblings ({})",
                self.basis_rank, req.k_siblings
            )));
        }
        if !self.max_pairwise_whitened_abs_cos.is_finite() {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "QwenDeflatedSiblingsReply.max_pairwise_whitened_abs_cos ({}) must be finite",
                self.max_pairwise_whitened_abs_cos
            )));
        }
        for (field, opt_sha) in [
            ("sidecar_sha256", &self.sidecar_sha256),
            ("sidecar_blob_sha256", &self.sidecar_blob_sha256),
            ("basis_sha256", &self.basis_sha256),
            ("basis_blob_sha256", &self.basis_blob_sha256),
        ] {
            if let Some(ref sha) = opt_sha {
                if !is_valid_lowercase_sha256_hex(sha) {
                    return Err(CoreProtocolError::BoundaryViolation(format!(
                        "QwenDeflatedSiblingsReply.{field} ({sha:?}) must be a 64-char lowercase hex SHA-256 digest"
                    )));
                }
            }
        }
        if self.qwen_siblings.iter().enumerate().any(|(i, lane)| lane.lane_index != i) {
            return Err(CoreProtocolError::BoundaryViolation(
                "sibling lane_index must identify its physical output lane".into(),
            ));
        }
        if self.qwen_siblings.iter().enumerate().any(|(i, lane)| {
            lane.is_unperturbed_reference != (req.include_unperturbed_reference && i == 0)
        }) {
            return Err(CoreProtocolError::BoundaryViolation(
                "sibling reference marker must match the requested unperturbed lane".into(),
            ));
        }
        if !self.persisted_kv_slots.is_empty() && self.persisted_kv_slots.len() != exp_lanes {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "QwenDeflatedSiblingsReply.persisted_kv_slots.len() ({}) != expected ({exp_lanes})",
                self.persisted_kv_slots.len()
            )));
        }
        if let Some(pin_cos) = self.max_pin_basis_abs_cos {
            if !pin_cos.is_finite() || pin_cos < 0.0 {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "QwenDeflatedSiblingsReply.max_pin_basis_abs_cos ({pin_cos}) must be finite and >= 0.0"
                )));
            }
        }
        if self.pairwise_cursors.is_empty() {
            return Ok(());
        }
        let effective_prompt_len = if req.qwen_turn.prefix_kv_slot.is_some()
            || !req.qwen_turn.prefix_spans.is_empty()
        {
            self.shared_prefix_seq_len.saturating_add(1)
        } else {
            req.qwen_turn.prompt_token_ids.len()
        };
        // The sidecar packs pre-decision rows in this order, skipping identical
        // lanes. Dropping or swapping a pair would donate another pair's states.
        let mut records = self.pairwise_cursors.iter();
        let mut next_mean_row = 0;
        for (i, lane_a) in self.qwen_siblings.iter().enumerate() {
            for lane_b in &self.qwen_siblings[i + 1..] {
                let record = records.next().ok_or_else(|| CoreProtocolError::BoundaryViolation(
                    "incomplete pairwise cursor inventory".into(),
                ))?;
                if (record.lane_a, record.lane_b) != (i, lane_b.lane_index) {
                    return Err(CoreProtocolError::BoundaryViolation(format!(
                        "expected pairwise cursor for lanes ({i}, {}), found ({}, {})",
                        lane_b.lane_index, record.lane_a, record.lane_b
                    )));
                }
                record.validate_partition(
                    partition_qwen_sibling_tokens(effective_prompt_len, lane_a, lane_b),
                    &mut next_mean_row,
                )?;
            }
        }
        if records.next().is_some() {
            return Err(CoreProtocolError::BoundaryViolation("extra pairwise cursor records".into()));
        }
        Ok(())
    }
}

impl QwenPairwiseCursorRecord {
    fn validate_partition(
        &self,
        partition: SiblingDivergenceVerdict,
        next_mean_row: &mut usize,
    ) -> Result<(), CoreProtocolError> {
        let invalid = |detail| CoreProtocolError::BoundaryViolation(format!(
            "pairwise cursor ({}, {}): {detail}", self.lane_a, self.lane_b
        ));
        let (verdict, cursor, branch_a, branch_b) = match partition {
            SiblingDivergenceVerdict::Diverged { cursor, branch_a, branch_b } =>
                (SiblingPairVerdictKind::Diverged, cursor, branch_a, branch_b),
            SiblingDivergenceVerdict::StrictPrefix { cursor, branch_a, branch_b, .. } =>
                (SiblingPairVerdictKind::StrictPrefix, cursor, branch_a, branch_b),
            SiblingDivergenceVerdict::IdenticalNoDivergence { .. } => {
                if self.verdict != SiblingPairVerdictKind::IdenticalNoDivergence
                    || self.k_div.is_some() || self.pre_divergence_cursor.is_some()
                    || self.post_divergence_span.is_some() || self.post_divergence_span_b.is_some()
                {
                    return Err(invalid("identical emitted lanes cannot carry divergence evidence"));
                }
                return Ok(());
            }
        };
        if self.verdict != verdict || self.k_div != Some(cursor.k_div) {
            return Err(invalid("verdict or divergence offset contradicts emitted tokens"));
        }
        if let Some(pre) = &self.pre_divergence_cursor {
            if pre.k_div != cursor.k_div || pre.cursor_source != cursor.cursor_source
                || (!pre.shared_emitted_prefix_tokens.is_empty()
                    && pre.shared_emitted_prefix_tokens != cursor.shared_emitted_prefix_tokens)
            {
                return Err(invalid("pre-decision cursor contradicts emitted prefix"));
            }
        }
        for (span, expected) in [
            (self.post_divergence_span.as_ref(), branch_a),
            (self.post_divergence_span_b.as_ref(), branch_b),
        ] {
            let Some(span) = span else { continue };
            if span.lane_index != expected.lane_index || span.start_emitted_offset != cursor.k_div
                || span.token_ids != expected.token_ids || span.stop_reason != expected.stop_reason
                || (!span.absolute_positions.is_empty() && span.absolute_positions != expected.absolute_positions)
            {
                return Err(invalid("post-divergence span contradicts emitted lane or positions"));
            }
            if span.token_ids.is_empty() && (!span.mean_feature_by_layer.is_empty() || span.sidecar_row_range.is_some()) {
                return Err(invalid("empty suffix cannot donate a post-divergence mean"));
            }
            if let Some(range) = span.sidecar_row_range {
                if range != (*next_mean_row, *next_mean_row + 1) {
                    return Err(invalid("post-divergence sidecar row is outside native pair/lane order"));
                }
                *next_mean_row += 1;
            }
        }
        Ok(())
    }
}

mod causal_swap;
pub use causal_swap::{
    CausalSwapArmWireResult, DirectionalDonorSwapWireSummary, QwenPinSubspaceSpec,
    QwenPrefixSpanSpec, VerifyCausalForkSwapReply, VerifyCausalForkSwapRequest,
};
mod envelope;
pub use envelope::{
    BranchlessBankMuxWireSpec, DeflatedSiblingsWireReply, DeflatedSiblingsWireRequest, ReloadCartridgeReply,
    ReloadCartridgeRequest,
};
mod generation;
pub use generation::{
    Bf16LayerForwardInspection, GenerateRawTokensBatchReply, GenerateRawTokensBatchRequest,
    GenerateRawTokensReply, GenerateRawTokensRequest, InspectBf16ForwardReply, InspectBf16ForwardRequest,
    RawKvPersistence, TopTokenLogit,
};
#[cfg(test)]
mod tests;
