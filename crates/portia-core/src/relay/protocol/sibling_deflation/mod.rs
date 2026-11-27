//! Shared `Qwen` + `Inkling` sibling deflation wire envelopes, `k_div` divergence cursors,
//! raw unframed Qwen token generation, and teacher-forced `bf16` layer inspection (`ADR-06`, `WSM`).

use super::{ExoDeflatedSiblingsReply, ExoDeflatedSiblingsRequest};
use crate::bpe::{QWEN3_EOS_ENDOFTEXT, QWEN3_IM_END, QWEN3_IM_START};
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

fn default_qwen3_stop_token_ids() -> Vec<u32> {
    vec![QWEN3_IM_END, QWEN3_EOS_ENDOFTEXT]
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
    pub max_new_tokens: usize,
    #[serde(default)]
    pub temperature: f64,
    #[serde(default = "default_one_f64")]
    pub top_p: f64,
    #[serde(default)]
    pub min_p: f64,
    #[serde(default, alias = "seed_base")]
    pub seed: u64,
    #[serde(default = "default_qwen3_stop_token_ids")]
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

impl QwenSiblingTurnSpec {
    pub fn validate(&self, context: &str) -> Result<(), CoreProtocolError> {
        if self.prompt_token_ids.is_empty() {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "{context}.prompt_token_ids must not be empty"
            )));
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
        self.qwen_turn
            .validate("QwenDeflatedSiblingsRequest.qwen_turn")?;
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
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn expected_lane_count(&self) -> usize {
        self.k_siblings + (self.include_unperturbed_reference as usize)
    }
}

/// Disambiguated Qwen generation termination reason (`151645` vs `151643` vs `151644` vs cap censorship).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum QwenStopReason {
    #[serde(rename = "im_end_151645")]
    ImEnd151645,
    #[serde(rename = "endoftext_151643")]
    EndOfText151643,
    #[serde(rename = "im_start_151644")]
    ImStart151644,
    #[serde(rename = "other_stop_token")]
    OtherStopToken,
    #[serde(rename = "length_cap_censored")]
    LengthCapCensored,
}

impl QwenStopReason {
    #[must_use]
    pub const fn from_raw_stop_token(raw_stop_token_id: Option<u32>) -> Self {
        match raw_stop_token_id {
            Some(QWEN3_IM_END) => Self::ImEnd151645,
            Some(QWEN3_EOS_ENDOFTEXT) => Self::EndOfText151643,
            Some(QWEN3_IM_START) => Self::ImStart151644,
            Some(_) => Self::OtherStopToken,
            None => Self::LengthCapCensored,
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
    pub stop_reason: QwenStopReason,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_stop_token_id: Option<u32>,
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
        stop_reason_a: QwenStopReason,
        stop_reason_b: QwenStopReason,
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
        raw_stop_token_id: lane_a.raw_stop_token_id,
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
        raw_stop_token_id: lane_b.raw_stop_token_id,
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
    pub stop_reason: QwenStopReason,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_stop_token_id: Option<u32>,
    #[serde(default)]
    pub stem_token_count: usize,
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
    pub fn validate_against(
        &self,
        req: &QwenDeflatedSiblingsRequest,
    ) -> Result<(), CoreProtocolError> {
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
        for rec in &self.pairwise_cursors {
            for span in [&rec.post_divergence_span, &rec.post_divergence_span_b]
                .into_iter()
                .flatten()
            {
                if span.token_ids.is_empty() && !span.mean_feature_by_layer.is_empty() {
                    return Err(CoreProtocolError::BoundaryViolation(
                        "empty post_divergence_span cannot supply mean_feature_by_layer".to_string(),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Protocol-preserving wire union for `"op": "generate_deflated_siblings"`:
/// - `"base_turn"` dispatches to [`ExoDeflatedSiblingsRequest`] (`Inkling`, 100% byte-identical),
/// - `"qwen_turn"` dispatches to [`QwenDeflatedSiblingsRequest`] (`Qwen`).
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
pub enum DeflatedSiblingsWireRequest {
    Inkling(ExoDeflatedSiblingsRequest),
    Qwen(QwenDeflatedSiblingsRequest),
}

impl DeflatedSiblingsWireRequest {
    pub fn validate(&self) -> Result<(), CoreProtocolError> {
        match self {
            Self::Inkling(req) => req.validate(),
            Self::Qwen(req) => req.validate(),
        }
    }

    #[must_use]
    pub fn explicit_kv_slot(&self) -> Option<&KvSlotId> {
        match self {
            Self::Inkling(req) => req.base_turn.kv_slot.as_ref(),
            Self::Qwen(req) => req.qwen_turn.kv_slot.as_ref(),
        }
    }
}

impl Serialize for DeflatedSiblingsWireRequest {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Inkling(req) => req.serialize(serializer),
            Self::Qwen(req) => req.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for DeflatedSiblingsWireRequest {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let val = Value::deserialize(deserializer)?;
        let Some(obj) = val.as_object() else {
            return Err(de::Error::custom(
                "generate_deflated_siblings payload must be a JSON object",
            ));
        };
        if obj.contains_key("qwen_turn") {
            serde_json::from_value::<QwenDeflatedSiblingsRequest>(val)
                .map(Self::Qwen)
                .map_err(de::Error::custom)
        } else {
            serde_json::from_value::<ExoDeflatedSiblingsRequest>(val)
                .map(Self::Inkling)
                .map_err(de::Error::custom)
        }
    }
}

/// Protocol-preserving wire union for `"status": "generated_deflated_siblings"`:
/// - `"qwen_siblings"` dispatches to [`QwenDeflatedSiblingsReply`],
/// - `"siblings"` dispatches to [`ExoDeflatedSiblingsReply`].
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
pub enum DeflatedSiblingsWireReply {
    Inkling(ExoDeflatedSiblingsReply),
    Qwen(QwenDeflatedSiblingsReply),
}

impl Serialize for DeflatedSiblingsWireReply {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Inkling(rep) => rep.serialize(serializer),
            Self::Qwen(rep) => rep.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for DeflatedSiblingsWireReply {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let val = Value::deserialize(deserializer)?;
        let Some(obj) = val.as_object() else {
            return Err(de::Error::custom(
                "generated_deflated_siblings reply must be a JSON object",
            ));
        };
        if obj.contains_key("qwen_siblings") {
            serde_json::from_value::<QwenDeflatedSiblingsReply>(val)
                .map(Self::Qwen)
                .map_err(de::Error::custom)
        } else {
            serde_json::from_value::<ExoDeflatedSiblingsReply>(val)
                .map(Self::Inkling)
                .map_err(de::Error::custom)
        }
    }
}

/// Wire-serializable specification for branchless register-gated runtime weight-bank
/// multiplexing inside `generate_raw_tokens` (`Row A2`, `0` host string branching).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BranchlessBankMuxWireSpec {
    pub num_states: usize,
    pub bank_names: Vec<String>,
    pub vocab_size: usize,
    pub num_token_classes: usize,
    /// Sparse non-zero `token_id -> token_class` map (all omitted IDs in `0..vocab_size` map to class `0`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sparse_token_classes: BTreeMap<u32, u16>,
    /// Optional dense `[vocab_size]` class table (when non-empty, overrides `sparse_token_classes`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dense_token_class_of_vocab: Vec<u16>,
    /// Flattened `[num_states, num_token_classes]` next-state index table.
    pub transition_table: Vec<usize>,
    /// Flattened `[num_states, bank_names.len()]` binary `0/1` bank-enable matrix.
    pub state_bank_enable: Vec<u8>,
    #[serde(default)]
    pub initial_state: usize,
}

impl BranchlessBankMuxWireSpec {
    pub fn validate(&self) -> Result<(), CoreProtocolError> {
        if self.num_states == 0 || self.num_token_classes == 0 || self.vocab_size == 0 {
            return Err(CoreProtocolError::BoundaryViolation(
                "BranchlessBankMuxWireSpec requires num_states, num_token_classes, and vocab_size >= 1"
                    .to_string(),
            ));
        }
        if self.bank_names.is_empty() || self.bank_names.iter().any(|b| b.trim().is_empty()) {
            return Err(CoreProtocolError::BoundaryViolation(
                "BranchlessBankMuxWireSpec requires non-empty bank_names".to_string(),
            ));
        }
        if !self.dense_token_class_of_vocab.is_empty()
            && self.dense_token_class_of_vocab.len() != self.vocab_size
        {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "BranchlessBankMuxWireSpec.dense_token_class_of_vocab len ({}) != vocab_size ({})",
                self.dense_token_class_of_vocab.len(),
                self.vocab_size
            )));
        }
        for (&tok, &cls) in &self.sparse_token_classes {
            if usize::try_from(tok).map_or(true, |t| t >= self.vocab_size)
                || usize::from(cls) >= self.num_token_classes
            {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "BranchlessBankMuxWireSpec sparse entry ({tok} -> {cls}) out of bounds"
                )));
            }
        }
        for &cls in &self.dense_token_class_of_vocab {
            if usize::from(cls) >= self.num_token_classes {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "BranchlessBankMuxWireSpec dense token class {cls} >= num_token_classes ({})",
                    self.num_token_classes
                )));
            }
        }
        let expected_trans = self
            .num_states
            .checked_mul(self.num_token_classes)
            .ok_or_else(|| {
                CoreProtocolError::BoundaryViolation(
                    "BranchlessBankMuxWireSpec transition_table size overflow".to_string(),
                )
            })?;
        if self.transition_table.len() != expected_trans
            || self.transition_table.iter().any(|&ns| ns >= self.num_states)
        {
            return Err(CoreProtocolError::BoundaryViolation(
                "BranchlessBankMuxWireSpec invalid transition_table dimensions or state index"
                    .to_string(),
            ));
        }
        let expected_enables = self
            .num_states
            .checked_mul(self.bank_names.len())
            .ok_or_else(|| {
                CoreProtocolError::BoundaryViolation(
                    "BranchlessBankMuxWireSpec state_bank_enable size overflow".to_string(),
                )
            })?;
        if self.state_bank_enable.len() != expected_enables
            || self.state_bank_enable.iter().any(|&en| en > 1)
        {
            return Err(CoreProtocolError::BoundaryViolation(
                "BranchlessBankMuxWireSpec invalid state_bank_enable dimensions or non-binary flag"
                    .to_string(),
            ));
        }
        if self.initial_state >= self.num_states {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "BranchlessBankMuxWireSpec.initial_state ({}) >= num_states ({})",
                self.initial_state, self.num_states
            )));
        }
        Ok(())
    }
}

/// In-place warm cartridge hot-reload request (`"op": "reload_cartridge"`), preserving the live
/// worker PID and base-model GPU VRAM allocation across streaming epochs.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReloadCartridgeRequest {
    /// Path to the new `WireCartridgeManifestJson` file, or `None` to unmount to stock `Base`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cartridge_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_sha256: Option<String>,
}

/// Reply payload for `"op": "reload_cartridge"` (`"status": "reloaded_cartridge"`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReloadCartridgeReply {
    pub worker_pid: u32,
    pub cartridge_mounted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cartridge_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mounted_banks_sha256: Option<String>,
    #[serde(default)]
    pub available_banks: Vec<String>,
    #[serde(default)]
    pub has_permanent_static: bool,
}

/// Raw unframed Qwen generation request (`"op": "generate_raw_tokens"` — zero `<think>\n[MODE:` framing,
/// zero `.lark` grammar mask). Supports either fresh `prompt_token_ids` or incremental `prefix_slot_id` + `append_token_ids`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerateRawTokensRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prompt_token_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_slot_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub append_token_ids: Vec<u32>,
    pub max_new_tokens: usize,
    #[serde(default)]
    pub temperature: f64,
    #[serde(default = "default_one_f64")]
    pub top_p: f64,
    #[serde(default)]
    pub min_p: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop_token_ids: Vec<u32>,
    #[serde(default = "default_base_bank")]
    pub bank: CartridgeBank,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub register_mux: Option<BranchlessBankMuxWireSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensor_vm_bundle_dir: Option<PathBuf>,
}

impl Default for GenerateRawTokensRequest {
    fn default() -> Self {
        Self {
            slot_id: None,
            prompt_token_ids: Vec::new(),
            prefix_slot_id: None,
            append_token_ids: Vec::new(),
            max_new_tokens: 1,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            seed: None,
            stop_token_ids: Vec::new(),
            bank: CartridgeBank::Base,
            register_mux: None,
            tensor_vm_bundle_dir: None,
        }
    }
}

impl GenerateRawTokensRequest {
    pub fn validate(&self) -> Result<(), CoreProtocolError> {
        let has_prompt = !self.prompt_token_ids.is_empty();
        let has_prefix = self
            .prefix_slot_id
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());
        if !has_prompt && !has_prefix {
            return Err(CoreProtocolError::BoundaryViolation(
                "GenerateRawTokensRequest requires non-empty prompt_token_ids or prefix_slot_id"
                    .to_string(),
            ));
        }
        if has_prompt && has_prefix {
            return Err(CoreProtocolError::BoundaryViolation(
                "GenerateRawTokensRequest cannot specify both prompt_token_ids and prefix_slot_id"
                    .to_string(),
            ));
        }
        if self.max_new_tokens == 0 {
            return Err(CoreProtocolError::BoundaryViolation(
                "GenerateRawTokensRequest.max_new_tokens must be >= 1".to_string(),
            ));
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "GenerateRawTokensRequest.temperature ({}) must be finite and >= 0.0",
                self.temperature
            )));
        }
        if !self.top_p.is_finite() || !(0.0..=1.0).contains(&self.top_p) || self.top_p == 0.0 {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "GenerateRawTokensRequest.top_p ({}) must be finite and in (0.0, 1.0]",
                self.top_p
            )));
        }
        if !self.min_p.is_finite() || !(0.0..=1.0).contains(&self.min_p) {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "GenerateRawTokensRequest.min_p ({}) must be finite and in 0.0..=1.0",
                self.min_p
            )));
        }
        if let Some(ref mux) = self.register_mux {
            mux.validate()?;
        }
        if let Some(ref p) = self.tensor_vm_bundle_dir {
            if p.to_string_lossy().trim().is_empty() {
                return Err(CoreProtocolError::BoundaryViolation(
                    "GenerateRawTokensRequest.tensor_vm_bundle_dir must not be empty or whitespace-only"
                        .to_string(),
                ));
            }
        }
        Ok(())
    }
}

/// Reply payload for `"op": "generate_raw_tokens"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerateRawTokensReply {
    pub emitted_token_ids: Vec<u32>,
    #[serde(default)]
    pub text: String,
    pub stop_reason: QwenStopReason,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_stop_token_id: Option<u32>,
    #[serde(default)]
    pub seq_len_after: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_mux_state: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensor_vm_any_active: Option<bool>,
}

/// Batched `[B, ...]` unframed raw generation request (`"op": "generate_raw_tokens_batch"` —
/// left-padded RoPE-exact prefill, lockstep `[B]` `TorchTensorVm`, and `[B, T, num_banks]` `register_mux`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerateRawTokensBatchRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompts_token_ids: Option<Vec<Vec<u32>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompts_text: Option<Vec<String>>,
    pub max_new_tokens: usize,
    #[serde(default)]
    pub temperature: f64,
    #[serde(default = "default_one_f64")]
    pub top_p: f64,
    #[serde(default)]
    pub min_p: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop_token_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop_text_delimiters: Vec<String>,
    #[serde(default = "default_base_bank")]
    pub bank: CartridgeBank,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub register_mux: Option<BranchlessBankMuxWireSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensor_vm_bundle_dir: Option<PathBuf>,
}

impl Default for GenerateRawTokensBatchRequest {
    fn default() -> Self {
        Self {
            prompts_token_ids: None,
            prompts_text: None,
            max_new_tokens: 1,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            seed: None,
            stop_token_ids: Vec::new(),
            stop_text_delimiters: Vec::new(),
            bank: CartridgeBank::Base,
            register_mux: None,
            tensor_vm_bundle_dir: None,
        }
    }
}

impl GenerateRawTokensBatchRequest {
    /// Return the validated batch cardinality `B >= 1` (`prompts_token_ids` XOR `prompts_text`).
    pub fn expected_batch_len(&self) -> Result<usize, CoreProtocolError> {
        match (&self.prompts_token_ids, &self.prompts_text) {
            (Some(_), Some(_)) => Err(CoreProtocolError::BoundaryViolation(
                "GenerateRawTokensBatchRequest cannot specify both prompts_token_ids and prompts_text"
                    .to_string(),
            )),
            (None, None) => Err(CoreProtocolError::BoundaryViolation(
                "GenerateRawTokensBatchRequest requires non-empty prompts_token_ids or prompts_text"
                    .to_string(),
            )),
            (Some(rows), None) => {
                if rows.is_empty() {
                    return Err(CoreProtocolError::BoundaryViolation(
                        "GenerateRawTokensBatchRequest.prompts_token_ids must not be empty"
                            .to_string(),
                    ));
                }
                for (idx, row) in rows.iter().enumerate() {
                    if row.is_empty() {
                        return Err(CoreProtocolError::BoundaryViolation(format!(
                            "GenerateRawTokensBatchRequest.prompts_token_ids[{idx}] must not be empty"
                        )));
                    }
                }
                Ok(rows.len())
            }
            (None, Some(texts)) => {
                if texts.is_empty() {
                    return Err(CoreProtocolError::BoundaryViolation(
                        "GenerateRawTokensBatchRequest.prompts_text must not be empty".to_string(),
                    ));
                }
                for (idx, text) in texts.iter().enumerate() {
                    if text.is_empty() {
                        return Err(CoreProtocolError::BoundaryViolation(format!(
                            "GenerateRawTokensBatchRequest.prompts_text[{idx}] must not be empty"
                        )));
                    }
                }
                Ok(texts.len())
            }
        }
    }

    pub fn validate(&self) -> Result<(), CoreProtocolError> {
        let _ = self.expected_batch_len()?;
        if self.max_new_tokens == 0 {
            return Err(CoreProtocolError::BoundaryViolation(
                "GenerateRawTokensBatchRequest.max_new_tokens must be >= 1".to_string(),
            ));
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "GenerateRawTokensBatchRequest.temperature ({}) must be finite and >= 0.0",
                self.temperature
            )));
        }
        if !self.top_p.is_finite() || !(0.0..=1.0).contains(&self.top_p) || self.top_p == 0.0 {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "GenerateRawTokensBatchRequest.top_p ({}) must be finite and in (0.0, 1.0]",
                self.top_p
            )));
        }
        if !self.min_p.is_finite() || !(0.0..=1.0).contains(&self.min_p) {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "GenerateRawTokensBatchRequest.min_p ({}) must be finite and in 0.0..=1.0",
                self.min_p
            )));
        }
        for (idx, delim) in self.stop_text_delimiters.iter().enumerate() {
            if delim.is_empty() {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "GenerateRawTokensBatchRequest.stop_text_delimiters[{idx}] must not be empty"
                )));
            }
        }
        if let Some(ref mux) = self.register_mux {
            mux.validate()?;
        }
        if let Some(ref p) = self.tensor_vm_bundle_dir {
            if p.to_string_lossy().trim().is_empty() {
                return Err(CoreProtocolError::BoundaryViolation(
                    "GenerateRawTokensBatchRequest.tensor_vm_bundle_dir must not be empty or whitespace-only"
                        .to_string(),
                ));
            }
        }
        Ok(())
    }
}

/// Reply payload for `"op": "generate_raw_tokens_batch"` (`"status": "generated_raw_tokens_batch"`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerateRawTokensBatchReply {
    pub items: Vec<GenerateRawTokensReply>,
}

impl GenerateRawTokensBatchReply {
    pub fn validate_against(
        &self,
        req: &GenerateRawTokensBatchRequest,
    ) -> Result<(), CoreProtocolError> {
        let expected_len = req.expected_batch_len()?;
        req.validate()?;
        if self.items.len() != expected_len {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "GenerateRawTokensBatchReply.items.len() ({}) != expected batch size ({expected_len})",
                self.items.len()
            )));
        }
        Ok(())
    }
}

/// Teacher-forced real-kernel `bf16` forward inspection request (`"op": "inspect_bf16_forward"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InspectBf16ForwardRequest {
    pub token_ids: Vec<u32>,
    pub inspect_layers: Vec<usize>,
    #[serde(default = "default_base_bank")]
    pub bank: CartridgeBank,
    /// Optional per-layer `[seq_len, hidden_size]` stock inputs to restore at selected layers so
    /// callers can isolate direct weight effect `Delta x_0` from upstream drift `W_1(x_1 - x_0)`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty", with = "keyed_by_layer")]
    pub restore_layer_inputs: LayerMap<Vec<Vec<f32>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restore_sidecar_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record_sidecar_out: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub return_layer_inputs_inline: bool,
    #[serde(default = "default_top_k_logits_16")]
    pub top_k_logits: usize,
}

impl InspectBf16ForwardRequest {
    pub fn validate(&self) -> Result<(), CoreProtocolError> {
        if self.token_ids.is_empty() {
            return Err(CoreProtocolError::BoundaryViolation(
                "InspectBf16ForwardRequest.token_ids must not be empty".to_string(),
            ));
        }
        for (lk, mat) in &self.restore_layer_inputs {
            if mat.len() != self.token_ids.len() {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "InspectBf16ForwardRequest.restore_layer_inputs[{lk}] row count ({}) != token_ids.len() ({})",
                    mat.len(),
                    self.token_ids.len()
                )));
            }
            if mat.iter().flat_map(|r| r.iter()).any(|v| !v.is_finite()) {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "InspectBf16ForwardRequest.restore_layer_inputs[{lk}] contains non-finite float"
                )));
            }
        }
        Ok(())
    }
}

/// Real-kernel `bf16` SwiGLU telemetry recorded on a single decoder layer during `inspect_bf16_forward`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bf16LayerForwardInspection {
    pub gate_max: f64,
    pub gate_min: f64,
    pub up_l2: f64,
    pub down_write_l2: f64,
    pub exact_zero_fraction: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signed_neg_zero_fraction: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub appended_slot_gate_max: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub appended_slot_down_write_l2: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layer_inputs_f32: Vec<Vec<f32>>,
}

/// Single `(token_id, logit)` entry in `InspectBf16ForwardReply::next_token_top_logits`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TopTokenLogit {
    pub token_id: u32,
    pub logit: f64,
}

/// Reply payload for `"op": "inspect_bf16_forward"`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InspectBf16ForwardReply {
    #[serde(default, with = "keyed_by_layer")]
    pub layers: LayerMap<Bf16LayerForwardInspection>,
    #[serde(default)]
    pub next_token_top_logits: Vec<TopTokenLogit>,
    #[serde(default, alias = "logits_sha256")]
    pub full_logits_sha256: String,
    #[serde(default, alias = "logit_linf")]
    pub full_logits_linf: f64,
    #[serde(default)]
    pub argmax_token_id: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compute_dtype: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_bf16_supported: Option<bool>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coords::LayerIndex;
    use crate::provenance::{
        ComputeDtype, LayerAttentionKind, MeasuredWorkerHello, OutputHeadBinding, QueryLayout,
        RmsNormWeightConvention,
    };
    use proptest::prelude::*;
    use std::collections::BTreeSet;

    fn sample_qwen_request(arm: QwenDeflationArm, gamma: f64) -> QwenDeflatedSiblingsRequest {
        QwenDeflatedSiblingsRequest {
            qwen_turn: QwenSiblingTurnSpec {
                prompt_token_ids: vec![151_644, 872, 198, 791, 151_645, 198, 151_644, 77091, 198],
                max_new_tokens: 32,
                temperature: 0.7,
                top_p: 0.95,
                min_p: 0.0,
                seed: 42,
                stop_token_ids: vec![QWEN3_IM_END, QWEN3_EOS_ENDOFTEXT],
                bank: CartridgeBank::Base,
                kv_slot: Some(KvSlotId::new("slot-main")),
                capture_layers: vec![12, 18],
                capture_residual: true,
                record_post_eos_final_forward: false,
                sidecar_safetensors_out: None,
                emit_sidecar_blob: false,
            },
            k_siblings: 4,
            include_unperturbed_reference: true,
            arm,
            gamma,
            intervention_site: QwenInterventionSiteSpec {
                layer: 18,
                stem_lo: 0,
                stem_hi: 16,
                hook_point: LayerHookPoint::PreMlpNormalized,
            },
            whitener_ref: Some(WhitenerArtifactRef {
                safetensors_path: Some(PathBuf::from("/tmp/whitener_l18.safetensors")),
                sha256: "a".repeat(64),
                blob_sha256: None,
                canonical_model_family: Some("Qwen/Qwen3-0.6B-Base".into()),
                fit_split_id: Some("calib_v1".into()),
                rank_cutoff_tau: Some(1e-4),
            }),
            basis_safetensors_out: None,
            emit_basis_blob: false,
        }
    }

    #[test]
    fn qwen_deflation_wire_roundtrip_and_zero_gamma_arm_gate() {
        let random_zero = sample_qwen_request(QwenDeflationArm::Random, 0.0);
        random_zero.validate().unwrap();

        let deflated_zero = sample_qwen_request(QwenDeflationArm::Deflated, 0.0);
        assert!(deflated_zero.validate().is_err());

        let sham_zero = sample_qwen_request(QwenDeflationArm::ShamDeflate, 0.0);
        assert!(sham_zero.validate().is_err());

        let wire = DeflatedSiblingsWireRequest::Qwen(sample_qwen_request(
            QwenDeflationArm::Deflated,
            1.25,
        ));
        let json = serde_json::to_string(&wire).unwrap();
        assert!(json.contains("\"qwen_turn\""));
        assert!(json.contains("\"whitener_ref\""));
        let decoded: DeflatedSiblingsWireRequest = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, wire);

        let reply = QwenDeflatedSiblingsReply {
            qwen_siblings: (0..5)
                .map(|idx| QwenSiblingLaneOutput {
                    lane_index: idx,
                    is_unperturbed_reference: idx == 0,
                    emitted_token_ids: vec![100 + idx as u32, 200],
                    text: format!("lane-{idx}"),
                    stop_reason: QwenStopReason::ImEnd151645,
                    raw_stop_token_id: Some(QWEN3_IM_END),
                    stem_token_count: 2,
                })
                .collect(),
            rank_valid_mask: vec![true, true, true, false],
            basis_rank: 3,
            shared_prefix_seq_len: 8,
            max_pairwise_whitened_abs_cos: 1e-6,
            pairwise_cursors: Vec::new(),
            sidecar_safetensors_path: Some(PathBuf::from("/tmp/sidecar.safetensors")),
            sidecar_sha256: Some("b".repeat(64)),
            sidecar_blob_sha256: None,
            basis_safetensors_path: None,
            basis_sha256: None,
            basis_blob_sha256: None,
        };
        if let DeflatedSiblingsWireRequest::Qwen(ref qreq) = wire {
            reply.validate_against(qreq).unwrap();
        }
        let wire_reply = DeflatedSiblingsWireReply::Qwen(reply);
        let reply_json = serde_json::to_string(&wire_reply).unwrap();
        let reply_back: DeflatedSiblingsWireReply = serde_json::from_str(&reply_json).unwrap();
        assert_eq!(reply_back, wire_reply);
    }

    #[test]
    fn raw_tokens_and_bf16_forward_inspection_validation_and_serde() {
        assert_eq!(
            GenerateRawTokensRequest::default().tensor_vm_bundle_dir,
            None
        );
        let mut bad = GenerateRawTokensRequest {
            slot_id: Some("raw-0".into()),
            prompt_token_ids: Vec::new(),
            prefix_slot_id: None,
            append_token_ids: Vec::new(),
            max_new_tokens: 16,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            seed: Some(7),
            stop_token_ids: vec![QWEN3_IM_END],
            bank: CartridgeBank::Base,
            register_mux: None,
            tensor_vm_bundle_dir: None,
        };
        assert!(bad.validate().is_err());
        bad.prompt_token_ids = vec![1, 2, 3];
        bad.validate().unwrap();
        let none_json = serde_json::to_string(&bad).unwrap();
        assert!(!none_json.contains("tensor_vm_bundle_dir"));
        let none_back: GenerateRawTokensRequest = serde_json::from_str(&none_json).unwrap();
        assert_eq!(none_back, bad);

        for empty_dir in ["", "   ", "\t\n "] {
            bad.tensor_vm_bundle_dir = Some(PathBuf::from(empty_dir));
            assert!(matches!(
                bad.validate(),
                Err(CoreProtocolError::BoundaryViolation(_))
            ));
        }
        bad.tensor_vm_bundle_dir = Some(PathBuf::from("/tmp/tensor_vm_bundle"));
        bad.validate().unwrap();
        let some_json = serde_json::to_string(&bad).unwrap();
        assert!(some_json.contains("tensor_vm_bundle_dir"));
        let some_back: GenerateRawTokensRequest = serde_json::from_str(&some_json).unwrap();
        assert_eq!(some_back, bad);
        bad.tensor_vm_bundle_dir = None;

        bad.prefix_slot_id = Some("parent-slot".into());
        assert!(bad.validate().is_err());

        let mut raw_reply = GenerateRawTokensReply {
            emitted_token_ids: vec![42],
            text: "ok".into(),
            stop_reason: QwenStopReason::ImEnd151645,
            raw_stop_token_id: Some(QWEN3_IM_END),
            seq_len_after: 4,
            final_mux_state: None,
            tensor_vm_any_active: None,
        };
        let reply_none_json = serde_json::to_string(&raw_reply).unwrap();
        assert!(!reply_none_json.contains("tensor_vm_any_active"));
        let reply_none_back: GenerateRawTokensReply =
            serde_json::from_str(&reply_none_json).unwrap();
        assert_eq!(reply_none_back, raw_reply);

        raw_reply.tensor_vm_any_active = Some(true);
        let reply_some_json = serde_json::to_string(&raw_reply).unwrap();
        assert!(reply_some_json.contains("\"tensor_vm_any_active\":true"));
        let reply_some_back: GenerateRawTokensReply =
            serde_json::from_str(&reply_some_json).unwrap();
        assert_eq!(reply_some_back, raw_reply);

        let mut layers = LayerMap::new();
        layers.insert(
            LayerIndex::new(0),
            vec![vec![0.25_f32, -0.5_f32], vec![1.0_f32, 2.0_f32]],
        );
        let inspect = InspectBf16ForwardRequest {
            token_ids: vec![10, 20],
            inspect_layers: vec![0, 12],
            bank: CartridgeBank::Base,
            restore_layer_inputs: layers,
            restore_sidecar_path: None,
            record_sidecar_out: None,
            return_layer_inputs_inline: false,
            top_k_logits: 8,
        };
        inspect.validate().unwrap();
        let json = serde_json::to_string(&inspect).unwrap();
        let back: InspectBf16ForwardRequest = serde_json::from_str(&json).unwrap();
        assert_eq!(back, inspect);

        let mut batch_req = GenerateRawTokensBatchRequest {
            prompts_token_ids: Some(vec![vec![1, 2, 3], vec![4, 5]]),
            prompts_text: None,
            max_new_tokens: 320,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            seed: Some(20261126),
            stop_token_ids: vec![11],
            stop_text_delimiters: Vec::new(),
            bank: CartridgeBank::Base,
            register_mux: None,
            tensor_vm_bundle_dir: None,
        };
        batch_req.validate().unwrap();
        assert_eq!(batch_req.expected_batch_len().unwrap(), 2);
        let batch_tok_json = serde_json::to_string(&batch_req).unwrap();
        assert!(batch_tok_json.contains("\"prompts_token_ids\""));
        assert!(!batch_tok_json.contains("\"prompts_text\""));
        assert!(!batch_tok_json.contains("\"stop_text_delimiters\""));
        let batch_tok_back: GenerateRawTokensBatchRequest =
            serde_json::from_str(&batch_tok_json).unwrap();
        assert_eq!(batch_tok_back, batch_req);

        // Mutual exclusion & non-empty validation on `prompts_token_ids` XOR `prompts_text`:
        batch_req.prompts_text = Some(vec!["Q: 2+2?\nA:".to_owned()]);
        assert!(batch_req.validate().is_err());
        batch_req.prompts_token_ids = None;
        batch_req.stop_text_delimiters = vec!["\n\nQ".to_owned()];
        batch_req.validate().unwrap();
        let batch_txt_json = serde_json::to_string(&batch_req).unwrap();
        assert!(batch_txt_json.contains("\"prompts_text\""));
        assert!(!batch_txt_json.contains("\"prompts_token_ids\""));
        assert!(batch_txt_json.contains("\"stop_text_delimiters\":[\"\\n\\nQ\"]"));
        let batch_txt_back: GenerateRawTokensBatchRequest =
            serde_json::from_str(&batch_txt_json).unwrap();
        assert_eq!(batch_txt_back, batch_req);

        batch_req.stop_text_delimiters = vec![String::new()];
        assert!(batch_req.validate().is_err());
        batch_req.stop_text_delimiters.clear();

        let batch_reply = GenerateRawTokensBatchReply {
            items: vec![raw_reply],
        };
        batch_reply.validate_against(&batch_req).unwrap();
        let batch_reply_json = serde_json::to_string(&batch_reply).unwrap();
        let batch_reply_back: GenerateRawTokensBatchReply =
            serde_json::from_str(&batch_reply_json).unwrap();
        assert_eq!(batch_reply_back, batch_reply);
        assert!(GenerateRawTokensBatchReply::default()
            .validate_against(&batch_req)
            .is_err());
    }

    #[test]
    fn measured_worker_hello_and_geometry_enums_validate() {
        assert_eq!(
            QueryLayout::Plain.expected_q_proj_rows(16, 128),
            Some(2048)
        );
        assert_eq!(
            QueryLayout::Plain.expected_q_proj_rows(32, 128),
            Some(4096)
        );
        assert_eq!(
            QueryLayout::InterleavedOutputGate.expected_q_proj_rows(16, 256),
            Some(8192)
        );
        assert_eq!(
            RmsNormWeightConvention::DirectWeight.effective_gain(0.75),
            0.75
        );
        assert_eq!(
            RmsNormWeightConvention::OnePlusOffset.effective_gain(0.75),
            1.75
        );
        assert_eq!(
            LayerAttentionKind::from_config_str("full_attention"),
            Some(LayerAttentionKind::FullGqa)
        );
        assert!(OutputHeadBinding::TiedToEmbed.is_tied());
        assert!(!OutputHeadBinding::Untied.is_tied());

        let mut hello = MeasuredWorkerHello {
            canonical_model_family: "Qwen/Qwen3-0.6B-Base".into(),
            config_sha256: "1".repeat(64),
            tokenizer_sha256: "2".repeat(64),
            compute_dtype: ComputeDtype::Bfloat16,
            rmsnorm_convention: RmsNormWeightConvention::DirectWeight,
            rms_norm_eps: 1e-6,
            query_layout: QueryLayout::Plain,
            tie_word_embeddings: true,
            hidden_size: 1024,
            intermediate_size: 3072,
            num_hidden_layers: 28,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            head_dim: 128,
            vocab_size: 151_936,
            mounted_banks_sha256: None,
            eos_token_ids: vec![QWEN3_IM_END, QWEN3_EOS_ENDOFTEXT],
            capabilities: BTreeSet::from(["generate_raw_tokens".into()]),
        };
        hello.validate().unwrap();
        let s = serde_json::to_string(&hello).unwrap();
        let back: MeasuredWorkerHello = serde_json::from_str(&s).unwrap();
        assert_eq!(back, hello);

        hello.num_key_value_heads = 7;
        assert!(hello.validate().is_err());
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 128, failure_persistence: None, ..ProptestConfig::default() })]
        #[test]
        fn prop_partition_qwen_sibling_tokens_exact_lcp(
            prompt_len in 1usize..64,
            toks_a in prop::collection::vec(0u32..500, 0..24),
            toks_b in prop::collection::vec(0u32..500, 0..24),
        ) {
            let lane_a = QwenSiblingLaneOutput {
                lane_index: 0,
                is_unperturbed_reference: false,
                emitted_token_ids: toks_a.clone(),
                text: String::new(),
                stop_reason: QwenStopReason::ImEnd151645,
                raw_stop_token_id: Some(QWEN3_IM_END),
                stem_token_count: toks_a.len(),
            };
            let lane_b = QwenSiblingLaneOutput {
                lane_index: 1,
                is_unperturbed_reference: false,
                emitted_token_ids: toks_b.clone(),
                text: String::new(),
                stop_reason: QwenStopReason::EndOfText151643,
                raw_stop_token_id: Some(QWEN3_EOS_ENDOFTEXT),
                stem_token_count: toks_b.len(),
            };
            let verdict = partition_qwen_sibling_tokens(prompt_len, &lane_a, &lane_b);
            match verdict {
                SiblingDivergenceVerdict::IdenticalNoDivergence { shared_emitted_tokens, .. } => {
                    prop_assert_eq!(&toks_a, &toks_b);
                    prop_assert_eq!(&shared_emitted_tokens, &toks_a);
                }
                SiblingDivergenceVerdict::StrictPrefix { cursor, shorter_lane, branch_a, branch_b } => {
                    prop_assert_ne!(&toks_a, &toks_b);
                    prop_assert_eq!(cursor.k_div, toks_a.len().min(toks_b.len()));
                    let mut recon_a = cursor.shared_emitted_prefix_tokens.clone();
                    recon_a.extend_from_slice(&branch_a.token_ids);
                    let mut recon_b = cursor.shared_emitted_prefix_tokens;
                    recon_b.extend_from_slice(&branch_b.token_ids);
                    prop_assert_eq!(&recon_a, &toks_a);
                    prop_assert_eq!(&recon_b, &toks_b);
                    if toks_a.len() < toks_b.len() {
                        prop_assert_eq!(shorter_lane, 0);
                        prop_assert!(!branch_a.has_nonempty_suffix());
                        prop_assert!(branch_b.has_nonempty_suffix());
                    } else {
                        prop_assert_eq!(shorter_lane, 1);
                        prop_assert!(branch_a.has_nonempty_suffix());
                        prop_assert!(!branch_b.has_nonempty_suffix());
                    }
                }
                SiblingDivergenceVerdict::Diverged { cursor, branch_a, branch_b } => {
                    prop_assert!(cursor.k_div < toks_a.len() && cursor.k_div < toks_b.len());
                    prop_assert_ne!(toks_a[cursor.k_div], toks_b[cursor.k_div]);
                    prop_assert_eq!(&toks_a[..cursor.k_div], &toks_b[..cursor.k_div]);
                    prop_assert_eq!(branch_a.absolute_positions.first().copied(), Some(prompt_len + cursor.k_div));
                    prop_assert_eq!(branch_b.absolute_positions.first().copied(), Some(prompt_len + cursor.k_div));
                    if cursor.k_div == 0 {
                        prop_assert_eq!(cursor.cursor_source, PreDivergenceCursorSource::PromptEndAtZero);
                    } else {
                        prop_assert_eq!(
                            cursor.cursor_source,
                            PreDivergenceCursorSource::AfterConsumedEmittedToken { emitted_index: cursor.k_div - 1 }
                        );
                    }
                }
            }
        }
    }
}
