//! `InklingExoIsaProtocol` — Option C (`2`-token lookahead + intra-CoT `## {Op} Plan` gear-shift)
//! `15`-token Special-Token ISA `WireProtocol`.

use super::{RelayDispatchStyle, WireProtocol};
use crate::coords::{CapturedLayerState, LoopSiteCoord, SiteMap};
pub use crate::exo::tml_v0::DEFAULT_DEFLATED_SIBLING_STEM_TOKENS;
use crate::exo::{
    is_valid_lowercase_sha256_hex, validate_framed_wire, ExoAnchorKind,
    ExoChannel, ExoIsaBranchSpec, ExoPlanGearShiftSpec, ExoSamplingParams, ExoWireProfile,
    KvSlotId, ReplaySuffixSpan, SnapshotId, TmlBashAssistantBlock, TmlReasoningEffort,
    Visit41DeflationWireSpec, DEFAULT_EXO_MAX_TURN_TOKENS, INKLING_NATURAL_VOCAB_LIMIT,
    INKLING_UNPADDED_VOCAB_SIZE, TOK_CONTENT_TEXT, TOK_CONTENT_THINKING, TOK_END_MESSAGE,
    TOK_IMAGE_PLACEHOLDER, TOK_INVOKE_TOOL_JSON, TOK_MESSAGE_MODEL, TOK_MODEL_END_SAMPLING,
};
use crate::machine::{GenerateSpanReply, TurnCoalgebraStep, TurnSpanCont};
use crate::relay::{BankResolutionPolicy, CompletedRelayTurn, PenSpanRecord, RelayPhase};
use crate::{CartridgeBank, CoreProtocolError, ExoRoleStance, PenOwner, RouteTag};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write as _};
use std::path::PathBuf;

const fn default_orient_bank() -> CartridgeBank {
    CartridgeBank::OrientTrunk
}

const fn default_max_orient_thinking_tokens() -> usize {
    DEFAULT_EXO_MAX_TURN_TOKENS
}

/// Semantic action completed at the end of an `InklingExoIsaProtocol` turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExoIsaTurnAction {
    pub channel: ExoChannel,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_section_md: Option<String>,
    pub raw_payload: String,
    #[serde(default, skip_serializing_if = "is_false")]
    pub payload_truncated: bool,
}

const fn is_false(b: &bool) -> bool {
    !*b
}

/// Per-turn Option C specification passed to `InklingExoIsaProtocol` and `WorkerRequest::GenerateSpan`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExoIsaTurnRequestSpec {
    pub role_stance_bank: CartridgeBank,
    #[serde(default = "default_orient_bank")]
    pub orient_bank: CartridgeBank,
    pub effort: TmlReasoningEffort,
    #[serde(default)]
    pub thinking_budget_policy: crate::ThinkingBudgetPolicy,
    #[serde(default)]
    pub wire_profile: crate::exo::ExoWireProfile,
    #[serde(default = "default_max_orient_thinking_tokens")]
    pub max_orient_thinking_tokens: usize,
    pub branches: Vec<ExoIsaBranchSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visit41_deflator: Option<Visit41DeflationWireSpec>,
    #[serde(default)]
    pub sampling: ExoSamplingParams,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_slot: Option<KvSlotId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub save_pre_turn_snapshot: Option<SnapshotId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub save_post_turn_snapshot: Option<SnapshotId>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capture_sites: Vec<LoopSiteCoord>,
    #[serde(default)]
    pub capture_residual: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub clause_token_spans: Vec<(usize, usize)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capture_anchor_kinds: Vec<ExoAnchorKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub states_safetensors_out: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub emit_states_blob: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_actuation: Option<crate::exo::ExoTurnActuationWire>,
}

impl Default for ExoIsaTurnRequestSpec {
    fn default() -> Self {
        Self {
            role_stance_bank: CartridgeBank::ExoRole(ExoRoleStance::Implementer),
            orient_bank: default_orient_bank(),
            effort: TmlReasoningEffort::XHigh099,
            thinking_budget_policy: crate::ThinkingBudgetPolicy::AbortOnBudget,
            wire_profile: crate::exo::ExoWireProfile::LegacyJson,
            max_orient_thinking_tokens: default_max_orient_thinking_tokens(),
            branches: Vec::new(),
            visit41_deflator: None,
            sampling: ExoSamplingParams::default(),
            kv_slot: None,
            save_pre_turn_snapshot: None,
            save_post_turn_snapshot: None,
            capture_sites: Vec::new(),
            capture_residual: false,
            clause_token_spans: Vec::new(),
            capture_anchor_kinds: Vec::new(),
            states_safetensors_out: None,
            emit_states_blob: false,
            turn_actuation: None,
        }
    }
}

/// Stage-A counterfactual sibling discovery arm (`"deflated" | "random" | "sham_deflate"`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InklingDiscoveryArm {
    #[default]
    #[serde(alias = "active")]
    Deflated,
    Random,
    #[serde(alias = "sham")]
    ShamDeflate,
}

impl InklingDiscoveryArm {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Deflated => "deflated",
            Self::Random => "random",
            Self::ShamDeflate => "sham_deflate",
        }
    }

    #[inline]
    #[must_use]
    pub const fn allows_zero_gamma(self) -> bool {
        matches!(self, Self::Random | Self::ShamDeflate)
    }

    #[inline]
    #[must_use]
    pub const fn is_default(&self) -> bool {
        matches!(self, Self::Deflated)
    }
}

impl fmt::Display for InklingDiscoveryArm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for InklingDiscoveryArm {
    type Err = CoreProtocolError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "deflated" | "active" => Ok(Self::Deflated),
            "random" => Ok(Self::Random),
            "sham_deflate" | "sham" => Ok(Self::ShamDeflate),
            _ => Err(CoreProtocolError::BoundaryViolation(format!(
                "invalid InklingDiscoveryArm {raw:?}; expected deflated/active, random, or sham_deflate/sham"
            ))),
        }
    }
}

/// Compute a canonical lowercase 64-character SHA-256 hex digest over row-major `f32` basis vectors
/// (normalizing `-0.0` to `+0.0` for bit-identical Rust/Python agreement).
#[must_use]
pub fn compute_lane_basis_sha256(rows: &[Vec<f32>]) -> String {
    let n_rows = rows.len() as u64;
    let width = rows.first().map_or(0usize, Vec::len) as u64;
    let mut hasher = Sha256::new();
    hasher.update(n_rows.to_le_bytes());
    hasher.update(width.to_le_bytes());
    for row in rows {
        for &val in row {
            let clean = if val == 0.0 { 0.0_f32 } else { val };
            hasher.update(clean.to_le_bytes());
        }
    }
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Per-visit top-8 MoE router telemetry row emitted by the Inkling worker for a captured `ExoAnchorKind`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExoWireExpertFireRow {
    pub anchor_id: i64,
    pub anchor_kind: ExoAnchorKind,
    pub visit_idx: u8,
    pub layer: u8,
    pub top8_ids: [u8; 8],
    pub top8_weights: [f32; 8],
}

/// Per-head `Global-GQA` post-sink attention mass row emitted by the Inkling worker for a captured `ExoAnchorKind`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExoWireAttnSpanRow {
    pub anchor_id: i64,
    pub anchor_kind: ExoAnchorKind,
    pub visit_idx: u8,
    pub head_id: u8,
    pub span_kind: String,
    pub attn_mass: f32,
}

/// Exact token-coordinate `[n_sites]` `mlp_in` + `resid_post` capture at a measured turn offset
/// (`k_div - 1` for `k_div_pre_cursor` and `k_div` for `k_div`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExoCursorSiteCapture {
    pub turn_token_offset: usize,
    pub token_id: u32,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "crate::coords::keyed_by_site"
    )]
    pub captured_sites: SiteMap<CapturedLayerState>,
}

/// Exact per-lane `Visit-41` (`17@2` `resid_post`) Stage-A intervention witness persisted with a
/// deflated turn so cold replay reproduces identical post-turn KV, `ShortConv`, and next-token logits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExoDeflatedTurnInterventionSpec {
    #[serde(default)]
    pub arm: InklingDiscoveryArm,
    pub lane_index: usize,
    pub effective_seed: u64,
    pub gamma: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub active_token_windows: Vec<(usize, usize)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lane_basis_vectors: Vec<Vec<f32>>,
    pub lane_basis_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub whitener_spec: Option<Visit41DeflationWireSpec>,
}

impl ExoDeflatedTurnInterventionSpec {
    pub fn validate(&self, context: &str) -> Result<(), CoreProtocolError> {
        if !self.gamma.is_finite()
            || (self.arm.allows_zero_gamma() && self.gamma < 0.0)
            || (!self.arm.allows_zero_gamma() && self.gamma <= 0.0)
        {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "{context}.gamma ({}) invalid for arm {:?}",
                self.gamma, self.arm
            )));
        }
        let width = self.lane_basis_vectors.first().map_or(0, Vec::len);
        for (idx, row) in self.lane_basis_vectors.iter().enumerate() {
            if row.len() != width {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "{context}.lane_basis_vectors[{idx}] len ({}) != {width}",
                    row.len()
                )));
            }
            if row.iter().any(|v| !v.is_finite()) {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "{context}.lane_basis_vectors[{idx}] contains non-finite float"
                )));
            }
        }
        if !is_valid_lowercase_sha256_hex(&self.lane_basis_sha256) {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "{context}.lane_basis_sha256 ({:?}) must be a 64-char lowercase hex SHA-256 digest",
                self.lane_basis_sha256
            )));
        }
        let expected_sha = compute_lane_basis_sha256(&self.lane_basis_vectors);
        if self.lane_basis_sha256 != expected_sha {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "{context}.lane_basis_sha256 ({}) != computed lane_basis_vectors SHA-256 ({expected_sha})",
                self.lane_basis_sha256
            )));
        }
        for &(lo, hi) in &self.active_token_windows {
            if hi <= lo {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "{context}.active_token_windows invalid empty/reversed window ({lo}, {hi})"
                )));
            }
        }
        if let Some(ref ws) = self.whitener_spec {
            ws.validate(&format!("{context}.whitener_spec"))?;
        }
        Ok(())
    }
}

/// Worker reply payload returned on completion of an `InklingExoIsaProtocol` Option C turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExoIsaTurnOutput {
    pub channel: ExoChannel,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_plan_channel: Option<ExoChannel>,
    #[serde(default)]
    pub orient_thinking_md: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_section_md: Option<String>,
    pub raw_payload: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub injected_hud: Option<String>,
    #[serde(default)]
    pub thinking_truncated: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub thinking_budget_forced: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub payload_truncated: bool,
    #[serde(default)]
    pub spans: Vec<PenSpanRecord>,
    #[serde(default)]
    pub seq_len_after: usize,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "crate::coords::keyed_by_site"
    )]
    pub captured_sites: SiteMap<CapturedLayerState>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub l23_clause_attn_mass: Vec<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v41_whitened_max_lag4_cos: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visit41_anchor_id: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub states_blob_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub opcode_logits_13: BTreeMap<ExoChannel, f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opcode_margin_logits: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visit41_valid: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub captured_anchor_kinds: Vec<ExoAnchorKind>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub anchor_valid_mask: Vec<bool>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub anchor_mask: BTreeMap<ExoAnchorKind, bool>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub anchor_ids_by_kind: BTreeMap<ExoAnchorKind, i64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub anchor_token_indices: BTreeMap<ExoAnchorKind, usize>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub anchor_emitted_token_ids: BTreeMap<ExoAnchorKind, u32>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub anchor_opcode_margins: BTreeMap<ExoAnchorKind, Option<f32>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top8_expert_fires: Vec<ExoWireExpertFireRow>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attn_spans: Vec<ExoWireAttnSpanRow>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discovery_arm: Option<InklingDiscoveryArm>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub committed_kv_slot: Option<KvSlotId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deflated_intervention: Option<ExoDeflatedTurnInterventionSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_div_offset: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_div_pre_cursor: Option<ExoCursorSiteCapture>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_div_post_cursor: Option<ExoCursorSiteCapture>,
    #[serde(
        default,
        skip_serializing_if = "crate::exo::ExoTurnOrigin::is_stock_ref"
    )]
    pub turn_origin: crate::exo::ExoTurnOrigin,
}

impl Default for ExoIsaTurnOutput {
    fn default() -> Self {
        Self {
            channel: ExoChannel::Read,
            pre_plan_channel: None,
            orient_thinking_md: String::new(),
            plan_section_md: None,
            raw_payload: String::new(),
            injected_hud: None,
            thinking_truncated: false,
            thinking_budget_forced: false,
            payload_truncated: false,
            spans: Vec::new(),
            seq_len_after: 0,
            captured_sites: BTreeMap::new(),
            l23_clause_attn_mass: Vec::new(),
            v41_whitened_max_lag4_cos: None,
            visit41_anchor_id: None,
            states_blob_sha256: None,
            opcode_logits_13: BTreeMap::new(),
            opcode_margin_logits: None,
            visit41_valid: None,
            captured_anchor_kinds: Vec::new(),
            anchor_valid_mask: Vec::new(),
            anchor_mask: BTreeMap::new(),
            anchor_ids_by_kind: BTreeMap::new(),
            anchor_token_indices: BTreeMap::new(),
            anchor_emitted_token_ids: BTreeMap::new(),
            anchor_opcode_margins: BTreeMap::new(),
            top8_expert_fires: Vec::new(),
            attn_spans: Vec::new(),
            effective_seed: None,
            discovery_arm: None,
            committed_kv_slot: None,
            deflated_intervention: None,
            k_div_offset: None,
            k_div_pre_cursor: None,
            k_div_post_cursor: None,
            turn_origin: crate::exo::ExoTurnOrigin::Stock,
        }
    }
}

mod siblings;
pub use siblings::{
    ExoDeflatedSiblingsReply, ExoDeflatedSiblingsRequest, DEFAULT_DEFLATED_SIBLING_GAMMA,
    MAX_DEFLATED_SIBLINGS, MAX_DEFLATED_SIBLING_STEM_TOKENS,
};
mod spans;
use spans::{check_all_plain_tokens, check_no_forbidden_tokens, span_violation};
pub use spans::{InklingExoIsaProtocol, InklingExoRelayState, OptionCPlanSpanInput, OptionCSpanEndings};
mod protocol;
