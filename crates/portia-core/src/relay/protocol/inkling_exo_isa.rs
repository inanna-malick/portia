//! `InklingExoIsaProtocol` — Option C (`2`-token lookahead + intra-CoT `## {Op} Plan` gear-shift)
//! `15`-token Special-Token ISA `WireProtocol`.

use super::{RelayDispatchStyle, WireProtocol};
use crate::coords::{CapturedLayerState, LoopSiteCoord, SiteMap};
pub use crate::exo::tml_v0::DEFAULT_DEFLATED_SIBLING_STEM_TOKENS;
use crate::exo::{
    decode_strict_json_object, is_valid_lowercase_sha256_hex, validate_framed_wire, ExoAnchorKind,
    ExoChannel, ExoIsaBranchSpec, ExoPlanGearShiftSpec, ExoSamplingParams, KvSlotId, SnapshotId,
    TmlReasoningEffort, Visit41DeflationWireSpec, DEFAULT_EXO_MAX_TURN_TOKENS,
    INKLING_NATURAL_VOCAB_LIMIT, INKLING_UNPADDED_VOCAB_SIZE, TOK_CONTENT_TEXT,
    TOK_CONTENT_THINKING, TOK_END_MESSAGE, TOK_IMAGE_PLACEHOLDER, TOK_MESSAGE_MODEL,
    TOK_MODEL_END_SAMPLING,
};
use crate::machine::{GenerateSpanReply, TurnCoalgebraStep, TurnSpanCont};
use crate::relay::{BankResolutionPolicy, CompletedRelayTurn, PenSpanRecord, RelayPhase};
use crate::{CartridgeBank, CoreProtocolError, ExoRoleStance, PenOwner, RouteTag};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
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
    #[serde(default)]
    pub effort: TmlReasoningEffort,
    #[serde(default = "default_max_orient_thinking_tokens")]
    pub max_orient_thinking_tokens: usize,
    #[serde(default)]
    pub strip_completed_thinking_from_kv: bool,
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
}

impl Default for ExoIsaTurnRequestSpec {
    fn default() -> Self {
        Self {
            role_stance_bank: CartridgeBank::ExoRole(ExoRoleStance::Implementer),
            orient_bank: default_orient_bank(),
            effort: TmlReasoningEffort::XHigh099,
            max_orient_thinking_tokens: default_max_orient_thinking_tokens(),
            strip_completed_thinking_from_kv: false,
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
        }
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
}

/// Hard upper bound (`1..=8`) on deflated sibling branches generated per `GenerateDeflatedSiblings` call.
pub const MAX_DEFLATED_SIBLINGS: usize = 8;

/// Hard upper bound (`1..=256`) on `<|content_thinking|>` commitment stem tokens harvested at `Visit-41`.
pub const MAX_DEFLATED_SIBLING_STEM_TOKENS: usize = 256;

/// Default `SymmetricQrDeflator` projection strength (`1.0`) for two-stage sibling deflation.
pub const DEFAULT_DEFLATED_SIBLING_GAMMA: f64 = 1.0;

const fn default_deflated_sibling_stem_tokens() -> usize {
    DEFAULT_DEFLATED_SIBLING_STEM_TOKENS
}

const fn default_deflated_sibling_gamma() -> f64 {
    DEFAULT_DEFLATED_SIBLING_GAMMA
}

/// Two-stage `GenerateDeflatedSiblings` worker request harvesting orthogonal `Visit-41` (`17@2`
/// `resid_post`) `<|content_thinking|>` stems (`0..stem_tokens`) and completing full Option C turns.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExoDeflatedSiblingsRequest {
    pub base_turn: ExoIsaTurnRequestSpec,
    pub k_siblings: usize,
    #[serde(default = "default_deflated_sibling_stem_tokens")]
    pub stem_tokens: usize,
    #[serde(default = "default_deflated_sibling_gamma")]
    pub gamma: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub whitener_spec: Option<Visit41DeflationWireSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis_safetensors_out: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub emit_basis_blob: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed_base: Option<u64>,
}

impl ExoDeflatedSiblingsRequest {
    /// Validate `k_siblings` (`1..=8`), `stem_tokens` (`1..=256`), finite positive `gamma`,
    /// `base_turn` branch/sampling invariants, and optional `whitener_spec`.
    pub fn validate(&self) -> Result<(), CoreProtocolError> {
        if !(1..=MAX_DEFLATED_SIBLINGS).contains(&self.k_siblings) {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "ExoDeflatedSiblingsRequest.k_siblings ({}) must be in 1..={MAX_DEFLATED_SIBLINGS}",
                self.k_siblings
            )));
        }
        if !(1..=MAX_DEFLATED_SIBLING_STEM_TOKENS).contains(&self.stem_tokens) {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "ExoDeflatedSiblingsRequest.stem_tokens ({}) must be in 1..={MAX_DEFLATED_SIBLING_STEM_TOKENS}",
                self.stem_tokens
            )));
        }
        if !self.gamma.is_finite() || self.gamma <= 0.0 {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "ExoDeflatedSiblingsRequest.gamma ({}) must be finite and > 0.0",
                self.gamma
            )));
        }
        if !self.base_turn.sampling.temperature.is_finite()
            || self.base_turn.sampling.temperature < 0.0
        {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "ExoDeflatedSiblingsRequest.base_turn.sampling.temperature ({}) must be finite and >= 0.0",
                self.base_turn.sampling.temperature
            )));
        }
        if !self.base_turn.sampling.min_p.is_finite()
            || !(0.0..=1.0).contains(&self.base_turn.sampling.min_p)
        {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "ExoDeflatedSiblingsRequest.base_turn.sampling.min_p ({}) must be finite and in 0.0..=1.0",
                self.base_turn.sampling.min_p
            )));
        }
        let mut seen_channels = BTreeSet::new();
        for branch in &self.base_turn.branches {
            if !seen_channels.insert(branch.channel) {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "duplicate ExoChannel {:?} in ExoDeflatedSiblingsRequest.base_turn.branches",
                    branch.channel
                )));
            }
        }
        if let Some(def) = &self.base_turn.visit41_deflator {
            def.validate("ExoDeflatedSiblingsRequest.base_turn.visit41_deflator")?;
        }
        if let Some(ws) = &self.whitener_spec {
            ws.validate("ExoDeflatedSiblingsRequest.whitener_spec")?;
        }
        Ok(())
    }
}

/// Two-stage `GenerateDeflatedSiblings` worker reply carrying `k_siblings` completed Option C turns,
/// realized stem token counts, orthonormal QR basis rank, and pairwise whitened cosine diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExoDeflatedSiblingsReply {
    pub siblings: Vec<ExoIsaTurnOutput>,
    pub stem_token_counts: Vec<usize>,
    pub basis_rank: usize,
    pub shared_prefix_seq_len: usize,
    pub max_pairwise_whitened_abs_cos: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis_safetensors_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub basis_vectors: Vec<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis_blob_sha256: Option<String>,
}

impl ExoDeflatedSiblingsReply {
    /// Validate reply cardinalities, `basis_rank <= req.k_siblings`, finite whitened cosine bound,
    /// inline `basis_vectors` invariants when present, and every populated sibling's Option C
    /// single-pen schedule against `req`.
    pub fn validate_against(
        &self,
        req: &ExoDeflatedSiblingsRequest,
    ) -> Result<(), CoreProtocolError> {
        req.validate()?;
        if self.siblings.len() != req.k_siblings {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "ExoDeflatedSiblingsReply.siblings.len() ({}) != req.k_siblings ({})",
                self.siblings.len(),
                req.k_siblings
            )));
        }
        if self.stem_token_counts.len() != req.k_siblings {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "ExoDeflatedSiblingsReply.stem_token_counts.len() ({}) != req.k_siblings ({})",
                self.stem_token_counts.len(),
                req.k_siblings
            )));
        }
        if self.basis_rank > req.k_siblings {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "ExoDeflatedSiblingsReply.basis_rank ({}) exceeds req.k_siblings ({})",
                self.basis_rank, req.k_siblings
            )));
        }
        if !self.max_pairwise_whitened_abs_cos.is_finite() {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "ExoDeflatedSiblingsReply.max_pairwise_whitened_abs_cos ({}) must be finite",
                self.max_pairwise_whitened_abs_cos
            )));
        }
        if !self.basis_vectors.is_empty() {
            if self.basis_vectors.len() != self.basis_rank {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "ExoDeflatedSiblingsReply.basis_vectors.len() ({}) != basis_rank ({})",
                    self.basis_vectors.len(),
                    self.basis_rank
                )));
            }
            if self
                .basis_vectors
                .iter()
                .flat_map(|row| row.iter())
                .any(|v| !v.is_finite())
            {
                return Err(CoreProtocolError::BoundaryViolation(
                    "ExoDeflatedSiblingsReply.basis_vectors contains non-finite float".to_string(),
                ));
            }
        }
        if let Some(ref sha) = self.basis_blob_sha256 {
            if !is_valid_lowercase_sha256_hex(sha) {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "ExoDeflatedSiblingsReply.basis_blob_sha256 ({sha:?}) must be a 64-char lowercase hex SHA-256 digest"
                )));
            }
        }
        for sibling in &self.siblings {
            if let Some(ref sha) = sibling.states_blob_sha256 {
                if !is_valid_lowercase_sha256_hex(sha) {
                    return Err(CoreProtocolError::BoundaryViolation(format!(
                        "ExoIsaTurnOutput.states_blob_sha256 ({sha:?}) must be a 64-char lowercase hex SHA-256 digest"
                    )));
                }
            }
            if !sibling.spans.is_empty() {
                InklingExoIsaProtocol::verify_pen_schedule(&sibling.spans)?;
            }
        }
        Ok(())
    }
}

/// Internal turn state owned by `RelayMachine<InklingExoIsaProtocol>`.
#[derive(Debug, Clone, PartialEq)]
pub struct InklingExoRelayState {
    pub bank_resolution: BankResolutionPolicy,
    pub spec: Option<ExoIsaTurnRequestSpec>,
    pub spans: Vec<PenSpanRecord>,
}

fn span_violation(step: usize, detail: impl Into<String>) -> CoreProtocolError {
    CoreProtocolError::SinglePenViolation {
        step,
        detail: detail.into(),
    }
}

const fn is_legal_assistant_control_token(tok: u32) -> bool {
    matches!(
        tok,
        TOK_MESSAGE_MODEL
            | TOK_CONTENT_TEXT
            | TOK_MODEL_END_SAMPLING
            | TOK_CONTENT_THINKING
            | TOK_END_MESSAGE
    ) || ExoChannel::from_token_id(tok).is_some()
}

fn check_no_forbidden_tokens(
    tokens: &[u32],
    step: usize,
    label: &str,
) -> Result<(), CoreProtocolError> {
    for (pos, &tok) in tokens.iter().enumerate() {
        if tok == TOK_IMAGE_PLACEHOLDER || tok >= INKLING_UNPADDED_VOCAB_SIZE as u32 {
            return Err(span_violation(
                step,
                format!("forbidden or out-of-vocab token {tok} in {label}[{pos}]"),
            ));
        }
        if tok >= INKLING_NATURAL_VOCAB_LIMIT && !is_legal_assistant_control_token(tok) {
            return Err(span_violation(
                step,
                format!("reserved/unused control token {tok} in {label}[{pos}]"),
            ));
        }
    }
    Ok(())
}

fn check_all_plain_tokens(
    tokens: &[u32],
    step: usize,
    label: &str,
) -> Result<(), CoreProtocolError> {
    for (pos, &tok) in tokens.iter().enumerate() {
        if tok >= INKLING_NATURAL_VOCAB_LIMIT {
            return Err(span_violation(
                step,
                format!(
                    "expected plain BPE token (< {INKLING_NATURAL_VOCAB_LIMIT}) in {label}[{pos}], got {tok}"
                ),
            ));
        }
    }
    Ok(())
}

fn bank_matches_resolution(
    observed: CartridgeBank,
    requested: CartridgeBank,
    policy: &BankResolutionPolicy,
) -> bool {
    let resolved = policy.resolve(requested);
    match policy {
        BankResolutionPolicy::UnpatchedBaseTrunk => observed == CartridgeBank::Base,
        BankResolutionPolicy::ManifestMounted(_) => observed == resolved,
        BankResolutionPolicy::AllRequestedMounted => {
            observed == resolved || observed == CartridgeBank::Base
        }
    }
}

/// Option C (`2`-Token Lookahead + Intra-CoT `## {Op} Plan` Gear-Shift) `15`-Token ISA `WireProtocol`.
///
/// ### Canonical `PenSpanRecord` Schedule Verified by `verify_pen_schedule`
/// 1. Retained thinking (`strip_completed_thinking_from_kv == false`, default):
///    - `TurnOpenPrefill` (`HarnessPen`, `None -> ExoRole(_) | OrientTrunk | Base`): `[200_001, 200_008]`
///    - `ThinkingBody` (`PayloadPen`, `Some(role_bank) -> role_bank`): Orient Markdown deliberation
///    - Optional intra-CoT gear-shift (`plan_gear_shift`):
///      * `PostModePrefill` (`HarnessPen`, `None -> ExoPlan(op) | Base`): `## {Op} Plan\n` header
///      * `PlanBody` (`PayloadPen`, `Some(ExoPlan(op)) -> ExoPlan(op)`): opcode-specific plan anchor
///    - `PostThinkingPrefill` (`HarnessPen`, `None -> OrientTrunk | Base`): `[200_010, 200_001]`
/// 2. Stripped or absent thinking:
///    - `TurnOpenPrefill` (`HarnessPen`, `None -> OrientTrunk | Base`): `[200_001]`
/// 3. Single-token `ExoChannel` opcode + payload:
///    - `ModeLabel` (`RouterPen`, `Some(OrientTrunk | Base)`): `[channel.token_id()]` (`200_039..200_057`)
///    - Optional `PostPlanPrefill` (`HarnessPen`, `None -> ExoPayload(op) | Base`): `prefill_hud_text`
///    - `PayloadBody` (`PayloadPen`, `Some(ExoPayload(op) | Base)`, detaching `consumer_bank -> Base` on `200_010`)
///    - `TurnComplete` (`HarnessPen`, `None -> Base`): `[200_006]`
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct InklingExoIsaProtocol;

/// Intra-CoT `## {Op} Plan` span input for [`InklingExoIsaProtocol::build_option_c_spans`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptionCPlanSpanInput<'a> {
    pub plan_bank: CartridgeBank,
    pub header_text: &'a str,
    pub header_tokens: &'a [u32],
    pub body_text: &'a str,
    pub body_tokens: &'a [u32],
}

impl InklingExoIsaProtocol {
    /// Construct canonical Option C `4`-beat `PenSpanRecord`s across both paths:
    /// - **Workhorse fast-path (`plan_section == None`):**
    ///   `<|message_model|><|content_thinking|>{orient_thinking_md}<|end_message|>` (`role_bank`)
    ///   `-> <|message_model|><|content_invoke_tool_{op}|>` (`orient_bank`, `RouterPen`)
    ///   `-> {injected_hud?}{raw_payload}` (`payload_bank`, `PayloadPen`)
    ///   `+ <|end_message|><|content_model_end_sampling|>` (`HarnessPen` -> `Base`).
    /// - **Intra-CoT Gear-Shift path (`plan_section == Some(...)`):**
    ///   Single `<|content_thinking|>` envelope split across `ThinkingBody` (`role_bank`) and
    ///   `PostModePrefill` + `PlanBody` (`plan_bank`) before closing `<|end_message|>`.
    #[allow(clippy::too_many_arguments)]
    pub fn build_option_c_spans(
        role_bank: CartridgeBank,
        orient_bank: CartridgeBank,
        channel: ExoChannel,
        payload_bank: CartridgeBank,
        orient_thinking_md: &str,
        orient_thinking_tokens: &[u32],
        plan_section: Option<OptionCPlanSpanInput<'_>>,
        injected_hud: Option<(&str, &[u32])>,
        raw_payload: &str,
        payload_plain_tokens: &[u32],
        harness_detach_end_message: bool,
    ) -> Result<Vec<PenSpanRecord>, CoreProtocolError> {
        let mut spans = Vec::with_capacity(9);
        spans.push(PenSpanRecord {
            step_index: spans.len(),
            phase: RelayPhase::TurnOpenPrefill,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: role_bank,
            text: "<|message_model|><|content_thinking|>".to_string(),
            token_ids: vec![TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING],
        });
        if !orient_thinking_tokens.is_empty() {
            spans.push(PenSpanRecord {
                step_index: spans.len(),
                phase: RelayPhase::ThinkingBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(role_bank),
                consumer_bank: role_bank,
                text: orient_thinking_md.to_string(),
                token_ids: orient_thinking_tokens.to_vec(),
            });
        }
        if let Some(plan) = plan_section {
            spans.push(PenSpanRecord {
                step_index: spans.len(),
                phase: RelayPhase::PostModePrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: plan.plan_bank,
                text: plan.header_text.to_string(),
                token_ids: plan.header_tokens.to_vec(),
            });
            if !plan.body_tokens.is_empty() {
                spans.push(PenSpanRecord {
                    step_index: spans.len(),
                    phase: RelayPhase::PlanBody,
                    pen: PenOwner::PayloadPen,
                    producer_bank: Some(plan.plan_bank),
                    consumer_bank: plan.plan_bank,
                    text: plan.body_text.to_string(),
                    token_ids: plan.body_tokens.to_vec(),
                });
            }
        }
        spans.push(PenSpanRecord {
            step_index: spans.len(),
            phase: RelayPhase::PostThinkingPrefill,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: orient_bank,
            text: "<|end_message|><|message_model|>".to_string(),
            token_ids: vec![TOK_END_MESSAGE, TOK_MESSAGE_MODEL],
        });
        spans.push(PenSpanRecord {
            step_index: spans.len(),
            phase: RelayPhase::ModeLabel,
            pen: PenOwner::RouterPen,
            producer_bank: Some(orient_bank),
            consumer_bank: orient_bank,
            text: channel.token_str().to_string(),
            token_ids: vec![channel.token_id()],
        });
        if let Some((hud_text, hud_tokens)) = injected_hud {
            if !hud_tokens.is_empty() {
                spans.push(PenSpanRecord {
                    step_index: spans.len(),
                    phase: RelayPhase::PostPlanPrefill,
                    pen: PenOwner::HarnessPen,
                    producer_bank: None,
                    consumer_bank: payload_bank,
                    text: hud_text.to_string(),
                    token_ids: hud_tokens.to_vec(),
                });
            }
        }
        if harness_detach_end_message {
            spans.push(PenSpanRecord {
                step_index: spans.len(),
                phase: RelayPhase::PayloadBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(payload_bank),
                consumer_bank: payload_bank,
                text: raw_payload.to_string(),
                token_ids: payload_plain_tokens.to_vec(),
            });
            spans.push(PenSpanRecord {
                step_index: spans.len(),
                phase: RelayPhase::TurnComplete,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: CartridgeBank::Base,
                text: "<|end_message|><|content_model_end_sampling|>".to_string(),
                token_ids: vec![TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING],
            });
        } else {
            let mut combined_ids = Vec::with_capacity(payload_plain_tokens.len() + 1);
            combined_ids.extend_from_slice(payload_plain_tokens);
            combined_ids.push(TOK_END_MESSAGE);
            spans.push(PenSpanRecord {
                step_index: spans.len(),
                phase: RelayPhase::PayloadBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(payload_bank),
                consumer_bank: CartridgeBank::Base,
                text: format!("{raw_payload}<|end_message|>"),
                token_ids: combined_ids,
            });
            spans.push(PenSpanRecord {
                step_index: spans.len(),
                phase: RelayPhase::TurnComplete,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: CartridgeBank::Base,
                text: "<|content_model_end_sampling|>".to_string(),
                token_ids: vec![TOK_MODEL_END_SAMPLING],
            });
        }
        Self::verify_pen_schedule(&spans)?;
        Ok(spans)
    }

    /// Strip completed `<|content_thinking|>...<|end_message|>` spans when explicitly requested
    /// (`strip_completed_thinking_from_kv == true`), collapsing `TurnOpenPrefill` to `[200_001]`.
    #[must_use]
    pub fn strip_completed_thinking_spans(
        spans: &[PenSpanRecord],
        resolved_orient_bank: CartridgeBank,
    ) -> Vec<PenSpanRecord> {
        let has_thinking = spans.iter().any(|s| {
            matches!(
                s.phase,
                RelayPhase::ThinkingBody
                    | RelayPhase::PostModePrefill
                    | RelayPhase::PlanBody
                    | RelayPhase::PostThinkingPrefill
            )
        });
        if !has_thinking {
            return spans.to_vec();
        }
        let mut out = Vec::with_capacity(spans.len());
        for span in spans {
            match span.phase {
                RelayPhase::TurnOpenPrefill => {
                    out.push(PenSpanRecord {
                        step_index: out.len(),
                        phase: RelayPhase::TurnOpenPrefill,
                        pen: PenOwner::HarnessPen,
                        producer_bank: None,
                        consumer_bank: resolved_orient_bank,
                        text: "<|message_model|>".to_string(),
                        token_ids: vec![TOK_MESSAGE_MODEL],
                    });
                }
                RelayPhase::ThinkingBody
                | RelayPhase::PostModePrefill
                | RelayPhase::PlanBody
                | RelayPhase::PostThinkingPrefill => {}
                RelayPhase::ModeLabel
                | RelayPhase::PostPlanPrefill
                | RelayPhase::PayloadBody
                | RelayPhase::TurnComplete => {
                    let mut cloned = span.clone();
                    cloned.step_index = out.len();
                    out.push(cloned);
                }
            }
        }
        out
    }

    /// Validate and lower a worker `ExoIsaTurnOutput` into a `CompletedRelayTurn<Self>`.
    pub fn finalize_span_output(
        bank_resolution: &BankResolutionPolicy,
        spec: &ExoIsaTurnRequestSpec,
        mut output: ExoIsaTurnOutput,
    ) -> Result<CompletedRelayTurn<Self>, CoreProtocolError> {
        if let Some(def) = &spec.visit41_deflator {
            def.validate("ExoIsaTurnRequestSpec.visit41_deflator")?;
        }
        if let Some(ref sha) = output.states_blob_sha256 {
            if !is_valid_lowercase_sha256_hex(sha) {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "ExoIsaTurnOutput.states_blob_sha256 ({sha:?}) must be a 64-char lowercase hex SHA-256 digest"
                )));
            }
        }
        let mut seen_channels = BTreeSet::new();
        for b in &spec.branches {
            if !seen_channels.insert(b.channel) {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "duplicate ExoChannel {:?} in ExoIsaTurnRequestSpec branches",
                    b.channel
                )));
            }
        }
        let branch = spec
            .branches
            .iter()
            .find(|b| b.channel == output.channel)
            .ok_or_else(|| {
                CoreProtocolError::BoundaryViolation(format!(
                    "selected ExoChannel {:?} is not present in ExoIsaTurnRequestSpec branches",
                    output.channel
                ))
            })?;
        let plan_channel = output.pre_plan_channel.unwrap_or(output.channel);
        let plan_branch = spec
            .branches
            .iter()
            .find(|b| b.channel == plan_channel)
            .ok_or_else(|| {
                CoreProtocolError::BoundaryViolation(format!(
                    "pre_plan_channel {:?} is not present in ExoIsaTurnRequestSpec branches",
                    plan_channel
                ))
            })?;

        // Verify the raw span schedule BEFORE any optional thinking rollback.
        Self::verify_pen_schedule(&output.spans)?;

        // Cross-check ThinkingBody, PlanBody, ModeLabel, and PayloadBody banks + token budgets.
        let mut orient_cot_tokens = 0usize;
        let mut plan_cot_tokens = 0usize;
        let mut payload_plain_tokens = 0usize;
        let mut observed_channel: Option<ExoChannel> = None;

        for (idx, span) in output.spans.iter().enumerate() {
            match span.phase {
                RelayPhase::ThinkingBody => {
                    let plain_n = match span.token_ids.last().copied() {
                        Some(TOK_END_MESSAGE) => span.token_ids.len() - 1,
                        _ => span.token_ids.len(),
                    };
                    orient_cot_tokens += plain_n;
                    let expected_valid = if span.token_ids.last().copied() == Some(TOK_END_MESSAGE)
                    {
                        span.producer_bank.is_some_and(|prod| {
                            bank_matches_resolution(prod, spec.role_stance_bank, bank_resolution)
                        })
                    } else {
                        bank_matches_resolution(
                            span.consumer_bank,
                            spec.role_stance_bank,
                            bank_resolution,
                        )
                    };
                    if !expected_valid {
                        return Err(span_violation(
                            idx,
                            format!(
                                "ThinkingBody bank {:?} incompatible with requested {:?}",
                                span.consumer_bank, spec.role_stance_bank
                            ),
                        ));
                    }
                }
                RelayPhase::PostModePrefill => {
                    let Some(gear) = &plan_branch.plan_gear_shift else {
                        return Err(span_violation(
                            idx,
                            "PostModePrefill span emitted when plan_branch.plan_gear_shift is None",
                        ));
                    };
                    if !bank_matches_resolution(
                        span.consumer_bank,
                        gear.plan_bank,
                        bank_resolution,
                    ) {
                        return Err(span_violation(
                            idx,
                            format!(
                                "PostModePrefill bank {:?} incompatible with gear.plan_bank {:?}",
                                span.consumer_bank, gear.plan_bank
                            ),
                        ));
                    }
                }
                RelayPhase::PlanBody => {
                    let plain_n = match span.token_ids.last().copied() {
                        Some(TOK_END_MESSAGE) => span.token_ids.len() - 1,
                        _ => span.token_ids.len(),
                    };
                    plan_cot_tokens += plain_n;
                    let Some(gear) = &plan_branch.plan_gear_shift else {
                        return Err(span_violation(
                            idx,
                            "PlanBody span emitted when plan_branch.plan_gear_shift is None",
                        ));
                    };
                    let expected_valid = if span.token_ids.last().copied() == Some(TOK_END_MESSAGE)
                    {
                        span.producer_bank.is_some_and(|prod| {
                            bank_matches_resolution(prod, gear.plan_bank, bank_resolution)
                        })
                    } else {
                        bank_matches_resolution(
                            span.consumer_bank,
                            gear.plan_bank,
                            bank_resolution,
                        )
                    };
                    if !expected_valid {
                        return Err(span_violation(
                            idx,
                            format!(
                                "PlanBody bank {:?} incompatible with gear.plan_bank {:?}",
                                span.consumer_bank, gear.plan_bank
                            ),
                        ));
                    }
                }
                RelayPhase::PostPlanPrefill => {
                    if !bank_matches_resolution(
                        span.consumer_bank,
                        branch.payload_bank,
                        bank_resolution,
                    ) {
                        return Err(span_violation(
                            idx,
                            format!(
                                "PostPlanPrefill bank {:?} incompatible with branch {:?}",
                                span.consumer_bank, branch.payload_bank
                            ),
                        ));
                    }
                }
                RelayPhase::ModeLabel => {
                    let Some(prod) = span.producer_bank else {
                        return Err(span_violation(idx, "ModeLabel missing producer_bank"));
                    };
                    if !bank_matches_resolution(prod, spec.orient_bank, bank_resolution) {
                        return Err(span_violation(
                            idx,
                            format!(
                                "ModeLabel producer_bank {:?} incompatible with requested {:?}",
                                prod, spec.orient_bank
                            ),
                        ));
                    }
                    let [tid] = span.token_ids.as_slice() else {
                        return Err(span_violation(
                            idx,
                            "ModeLabel must contain exactly 1 ExoChannel token",
                        ));
                    };
                    let Some(ch) = ExoChannel::from_token_id(*tid) else {
                        return Err(span_violation(
                            idx,
                            format!("ModeLabel token {tid} is not an ExoChannel opcode"),
                        ));
                    };
                    observed_channel = Some(ch);
                }
                RelayPhase::PayloadBody => {
                    let Some(prod) = span.producer_bank else {
                        return Err(span_violation(idx, "PayloadBody missing producer_bank"));
                    };
                    if !bank_matches_resolution(prod, branch.payload_bank, bank_resolution) {
                        return Err(span_violation(
                            idx,
                            format!(
                                "PayloadBody producer_bank {:?} incompatible with branch {:?}",
                                prod, branch.payload_bank
                            ),
                        ));
                    }
                    let plain_n = match span.token_ids.last().copied() {
                        Some(TOK_END_MESSAGE) => span.token_ids.len() - 1,
                        _ => span.token_ids.len(),
                    };
                    payload_plain_tokens += plain_n;
                }
                RelayPhase::TurnOpenPrefill
                | RelayPhase::PostThinkingPrefill
                | RelayPhase::TurnComplete => {}
            }
        }

        if plan_branch.plan_gear_shift.is_none()
            && output
                .plan_section_md
                .as_deref()
                .is_some_and(|s| !s.is_empty())
        {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "non-empty plan_section_md returned for workhorse fast-path channel {:?} (`plan_gear_shift == None`)",
                plan_channel
            )));
        }

        if spec.max_orient_thinking_tokens > 0
            && orient_cot_tokens > spec.max_orient_thinking_tokens
        {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "ThinkingBody token count {orient_cot_tokens} exceeds max_orient_thinking_tokens {}",
                spec.max_orient_thinking_tokens
            )));
        }
        if let Some(gear) = &plan_branch.plan_gear_shift {
            if gear.max_plan_tokens > 0 && plan_cot_tokens > gear.max_plan_tokens {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "PlanBody token count {plan_cot_tokens} exceeds max_plan_tokens {}",
                    gear.max_plan_tokens
                )));
            }
        }
        if branch.max_payload_tokens > 0 && payload_plain_tokens > branch.max_payload_tokens {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "PayloadBody token count {payload_plain_tokens} exceeds max_payload_tokens {}",
                branch.max_payload_tokens
            )));
        }
        if observed_channel != Some(output.channel) {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "ModeLabel opcode {:?} does not match output.channel {:?}",
                observed_channel, output.channel
            )));
        }

        if spec.strip_completed_thinking_from_kv && !output.thinking_truncated {
            let resolved_orient = bank_resolution.resolve(spec.orient_bank);
            output.spans = Self::strip_completed_thinking_spans(&output.spans, resolved_orient);
            Self::verify_pen_schedule(&output.spans)?;
        }

        let effective_payload = match &output.injected_hud {
            Some(hud) if !hud.is_empty() && output.raw_payload.starts_with(hud.as_str()) => {
                &output.raw_payload[hud.len()..]
            }
            _ => output.raw_payload.as_str(),
        };

        if !output.payload_truncated {
            if output.channel.uses_json_payload() {
                let _ = decode_strict_json_object(effective_payload)?;
            } else if effective_payload.trim().is_empty() {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "empty text payload on ExoChannel {:?}",
                    output.channel
                )));
            }
        }

        let combined_plan = match &output.plan_section_md {
            Some(plan_sec) if !plan_sec.is_empty() => {
                if output.orient_thinking_md.is_empty() {
                    plan_sec.clone()
                } else {
                    format!("{}\n{}", output.orient_thinking_md, plan_sec)
                }
            }
            _ => output.orient_thinking_md.clone(),
        };
        let full_wire_text: String = output.spans.iter().map(|s| s.text.as_str()).collect();

        Ok(CompletedRelayTurn {
            mode: output.channel,
            route: output.channel,
            plan: combined_plan,
            payload: output.raw_payload.clone(),
            action: ExoIsaTurnAction {
                channel: output.channel,
                plan_section_md: output.plan_section_md,
                raw_payload: output.raw_payload,
                payload_truncated: output.payload_truncated,
            },
            full_wire_text,
            spans: output.spans,
        })
    }
}

impl WireProtocol for InklingExoIsaProtocol {
    type ModeId = ExoChannel;
    type Route = ExoChannel;
    type Action = ExoIsaTurnAction;
    type TurnSpec = ExoIsaTurnRequestSpec;
    type State = InklingExoRelayState;

    const DISPATCH_STYLE: RelayDispatchStyle = RelayDispatchStyle::SpanRpcRelay;

    fn initial_state(bank_resolution: BankResolutionPolicy) -> Self::State {
        InklingExoRelayState {
            bank_resolution,
            spec: None,
            spans: Vec::new(),
        }
    }

    fn begin_turn_coalgebra(
        bank_resolution: BankResolutionPolicy,
        spec: &Self::TurnSpec,
    ) -> TurnCoalgebraStep<Self> {
        let resolved_spec = ExoIsaTurnRequestSpec {
            role_stance_bank: bank_resolution.resolve(spec.role_stance_bank),
            orient_bank: bank_resolution.resolve(spec.orient_bank),
            branches: spec
                .branches
                .iter()
                .map(|b| ExoIsaBranchSpec {
                    plan_gear_shift: b.plan_gear_shift.as_ref().map(|g| ExoPlanGearShiftSpec {
                        plan_bank: bank_resolution.resolve(g.plan_bank),
                        ..g.clone()
                    }),
                    payload_bank: bank_resolution.resolve(b.payload_bank),
                    ..b.clone()
                })
                .collect(),
            ..spec.clone()
        };
        let state = InklingExoRelayState {
            bank_resolution,
            spec: Some(spec.clone()),
            spans: Vec::new(),
        };
        TurnCoalgebraStep::GenerateSpan {
            req: resolved_spec,
            cont: TurnSpanCont {
                state,
                spec: spec.clone(),
            },
        }
    }

    fn verify_pen_schedule(spans: &[PenSpanRecord]) -> Result<(), CoreProtocolError> {
        if spans.is_empty() {
            return Err(span_violation(0, "empty InklingExoIsaProtocol span schedule"));
        }

        let mut prev_phase: Option<RelayPhase> = None;
        let mut opened_thinking = false;
        let mut closed_thinking = false;
        let mut thinking_bank_locked: Option<CartridgeBank> = None;
        let mut plan_bank_locked: Option<CartridgeBank> = None;
        let mut payload_producer_locked: Option<CartridgeBank> = None;
        let mut payload_detached_to_base = false;
        let mut mode_label_tokens: Vec<u32> = Vec::new();
        let mut all_tokens: Vec<u32> = Vec::new();

        for (idx, span) in spans.iter().enumerate() {
            if span.step_index != idx {
                return Err(span_violation(
                    idx,
                    format!("non-contiguous step_index {} at step {idx}", span.step_index),
                ));
            }
            check_no_forbidden_tokens(&span.token_ids, idx, "span.token_ids")?;

            let legal_transition = matches!(
                (prev_phase, span.phase),
                (None, RelayPhase::TurnOpenPrefill)
                    | (
                        Some(RelayPhase::TurnOpenPrefill),
                        RelayPhase::ThinkingBody
                            | RelayPhase::PostModePrefill
                            | RelayPhase::PostThinkingPrefill
                            | RelayPhase::ModeLabel
                    )
                    | (
                        Some(RelayPhase::ThinkingBody),
                        RelayPhase::ThinkingBody
                            | RelayPhase::PostModePrefill
                            | RelayPhase::PlanBody
                            | RelayPhase::PostThinkingPrefill
                    )
                    | (
                        Some(RelayPhase::PostModePrefill),
                        RelayPhase::PlanBody | RelayPhase::PostThinkingPrefill
                    )
                    | (
                        Some(RelayPhase::PlanBody),
                        RelayPhase::PlanBody | RelayPhase::PostThinkingPrefill
                    )
                    | (Some(RelayPhase::PostThinkingPrefill), RelayPhase::ModeLabel)
                    | (
                        Some(RelayPhase::ModeLabel),
                        RelayPhase::PostPlanPrefill | RelayPhase::PayloadBody
                    )
                    | (Some(RelayPhase::PostPlanPrefill), RelayPhase::PayloadBody)
                    | (
                        Some(RelayPhase::PayloadBody),
                        RelayPhase::PayloadBody | RelayPhase::TurnComplete
                    )
            );
            if !legal_transition {
                return Err(span_violation(
                    idx,
                    format!(
                        "illegal InklingExoIsaProtocol phase transition {:?} -> {:?} at step {idx}",
                        prev_phase, span.phase
                    ),
                ));
            }

            match span.phase {
                RelayPhase::TurnOpenPrefill => {
                    if span.pen != PenOwner::HarnessPen || span.producer_bank.is_some() {
                        return Err(span_violation(
                            idx,
                            format!("invalid TurnOpenPrefill span: {span:?}"),
                        ));
                    }
                    match span.token_ids.as_slice() {
                        [TOK_MESSAGE_MODEL] => {
                            if !matches!(
                                span.consumer_bank,
                                CartridgeBank::OrientTrunk | CartridgeBank::Base
                            ) {
                                return Err(span_violation(
                                    idx,
                                    format!(
                                        "invalid TurnOpenPrefill consumer_bank {:?} for non-thinking open",
                                        span.consumer_bank
                                    ),
                                ));
                            }
                            opened_thinking = false;
                        }
                        [TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING, rest @ ..] => {
                            check_all_plain_tokens(rest, idx, "TurnOpenPrefill")?;
                            if !matches!(
                                span.consumer_bank,
                                CartridgeBank::ExoRole(_)
                                    | CartridgeBank::ExoPlan(_)
                                    | CartridgeBank::OrientTrunk
                                    | CartridgeBank::Base
                            ) {
                                return Err(span_violation(
                                    idx,
                                    format!(
                                        "invalid TurnOpenPrefill consumer_bank {:?} for thinking open",
                                        span.consumer_bank
                                    ),
                                ));
                            }
                            if matches!(
                                span.consumer_bank,
                                CartridgeBank::ExoRole(_) | CartridgeBank::ExoPlan(_)
                            ) {
                                thinking_bank_locked = Some(span.consumer_bank);
                            }
                            opened_thinking = true;
                        }
                        other => {
                            return Err(span_violation(
                                idx,
                                format!("invalid TurnOpenPrefill token_ids {other:?}"),
                            ));
                        }
                    }
                }
                RelayPhase::ThinkingBody => {
                    if !opened_thinking || closed_thinking {
                        return Err(span_violation(
                            idx,
                            "ThinkingBody emitted when <|content_thinking|> is not open",
                        ));
                    }
                    if span.pen != PenOwner::PayloadPen || span.token_ids.is_empty() {
                        return Err(span_violation(
                            idx,
                            format!("invalid ThinkingBody span: {span:?}"),
                        ));
                    }
                    let Some(prod) = span.producer_bank else {
                        return Err(span_violation(idx, "ThinkingBody missing producer_bank"));
                    };
                    if !matches!(
                        prod,
                        CartridgeBank::ExoRole(_)
                            | CartridgeBank::OrientTrunk
                            | CartridgeBank::Base
                    ) {
                        return Err(span_violation(
                            idx,
                            format!("invalid ThinkingBody producer_bank {prod:?}"),
                        ));
                    }
                    if let Some(prev_tb) = thinking_bank_locked {
                        if prod != prev_tb {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "inconsistent ThinkingBody bank: expected {prev_tb:?}, got {prod:?}"
                                ),
                            ));
                        }
                    } else {
                        thinking_bank_locked = Some(prod);
                    }
                    if span.token_ids.last().copied() == Some(TOK_END_MESSAGE) {
                        check_all_plain_tokens(
                            &span.token_ids[..span.token_ids.len() - 1],
                            idx,
                            "ThinkingBody",
                        )?;
                        if !matches!(
                            span.consumer_bank,
                            CartridgeBank::OrientTrunk | CartridgeBank::Base
                        ) {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "ThinkingBody closing TOK_END_MESSAGE must detach consumer_bank to OrientTrunk or Base, got {:?}",
                                    span.consumer_bank
                                ),
                            ));
                        }
                        closed_thinking = true;
                    } else {
                        if span.consumer_bank != prod {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "non-closing ThinkingBody span must keep consumer_bank == producer_bank ({prod:?}), got {:?}",
                                    span.consumer_bank
                                ),
                            ));
                        }
                        check_all_plain_tokens(&span.token_ids, idx, "ThinkingBody")?;
                    }
                }
                RelayPhase::PostModePrefill => {
                    if !opened_thinking
                        || closed_thinking
                        || span.pen != PenOwner::HarnessPen
                        || span.producer_bank.is_some()
                        || span.token_ids.is_empty()
                        || !matches!(
                            span.consumer_bank,
                            CartridgeBank::ExoPlan(_) | CartridgeBank::Base
                        )
                    {
                        return Err(span_violation(
                            idx,
                            format!("invalid intra-CoT PostModePrefill span: {span:?}"),
                        ));
                    }
                    plan_bank_locked = Some(span.consumer_bank);
                    check_all_plain_tokens(&span.token_ids, idx, "PostModePrefill")?;
                }
                RelayPhase::PlanBody => {
                    if !opened_thinking
                        || closed_thinking
                        || span.pen != PenOwner::PayloadPen
                        || span.token_ids.is_empty()
                    {
                        return Err(span_violation(
                            idx,
                            format!("invalid PlanBody span: {span:?}"),
                        ));
                    }
                    let Some(prod) = span.producer_bank else {
                        return Err(span_violation(idx, "PlanBody missing producer_bank"));
                    };
                    if !matches!(prod, CartridgeBank::ExoPlan(_) | CartridgeBank::Base) {
                        return Err(span_violation(
                            idx,
                            format!("invalid PlanBody producer_bank {prod:?}"),
                        ));
                    }
                    if let Some(prev_pb) = plan_bank_locked {
                        if prod != prev_pb {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "inconsistent PlanBody bank: expected {prev_pb:?}, got {prod:?}"
                                ),
                            ));
                        }
                    } else {
                        plan_bank_locked = Some(prod);
                    }
                    if span.token_ids.last().copied() == Some(TOK_END_MESSAGE) {
                        check_all_plain_tokens(
                            &span.token_ids[..span.token_ids.len() - 1],
                            idx,
                            "PlanBody",
                        )?;
                        if !matches!(
                            span.consumer_bank,
                            CartridgeBank::OrientTrunk | CartridgeBank::Base
                        ) {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "PlanBody closing TOK_END_MESSAGE must detach consumer_bank to OrientTrunk or Base, got {:?}",
                                    span.consumer_bank
                                ),
                            ));
                        }
                        closed_thinking = true;
                    } else {
                        if span.consumer_bank != prod {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "non-closing PlanBody span must keep consumer_bank == producer_bank ({prod:?}), got {:?}",
                                    span.consumer_bank
                                ),
                            ));
                        }
                        check_all_plain_tokens(&span.token_ids, idx, "PlanBody")?;
                    }
                }
                RelayPhase::PostThinkingPrefill => {
                    if !opened_thinking {
                        return Err(span_violation(
                            idx,
                            "PostThinkingPrefill emitted without retained thinking open",
                        ));
                    }
                    if span.pen != PenOwner::HarnessPen
                        || span.producer_bank.is_some()
                        || !matches!(
                            span.consumer_bank,
                            CartridgeBank::OrientTrunk | CartridgeBank::Base
                        )
                    {
                        return Err(span_violation(
                            idx,
                            format!("invalid PostThinkingPrefill span: {span:?}"),
                        ));
                    }
                    if closed_thinking {
                        if span.token_ids.as_slice() != [TOK_MESSAGE_MODEL] {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "invalid PostThinkingPrefill token_ids {:?} after closed thinking (expected [200001])",
                                    span.token_ids
                                ),
                            ));
                        }
                    } else {
                        if !matches!(
                            span.token_ids.as_slice(),
                            [TOK_END_MESSAGE, TOK_MESSAGE_MODEL] | [TOK_END_MESSAGE]
                        ) {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "invalid PostThinkingPrefill token_ids {:?} (expected [200010, 200001] or [200010])",
                                    span.token_ids
                                ),
                            ));
                        }
                        closed_thinking = true;
                    }
                }
                RelayPhase::ModeLabel => {
                    if opened_thinking && !closed_thinking {
                        return Err(span_violation(
                            idx,
                            "ModeLabel reached before PostThinkingPrefill closed <|content_thinking|>",
                        ));
                    }
                    if span.pen != PenOwner::RouterPen
                        || !matches!(
                            span.producer_bank,
                            Some(CartridgeBank::OrientTrunk | CartridgeBank::Base)
                        )
                        || !matches!(
                            span.consumer_bank,
                            CartridgeBank::OrientTrunk
                                | CartridgeBank::ExoPayload(_)
                                | CartridgeBank::Base
                        )
                        || span.token_ids.len() != 1
                    {
                        return Err(span_violation(
                            idx,
                            format!("invalid ModeLabel span: {span:?}"),
                        ));
                    }
                    mode_label_tokens.extend_from_slice(&span.token_ids);
                }
                RelayPhase::PostPlanPrefill => {
                    if span.pen != PenOwner::HarnessPen
                        || span.producer_bank.is_some()
                        || span.token_ids.is_empty()
                        || !matches!(
                            span.consumer_bank,
                            CartridgeBank::ExoPayload(_) | CartridgeBank::Base
                        )
                    {
                        return Err(span_violation(
                            idx,
                            format!("invalid PostPlanPrefill HUD span: {span:?}"),
                        ));
                    }
                    check_all_plain_tokens(&span.token_ids, idx, "PostPlanPrefill")?;
                }
                RelayPhase::PayloadBody => {
                    if payload_detached_to_base {
                        return Err(span_violation(
                            idx,
                            "PayloadBody span emitted after consumer_bank already detached to Base on TOK_END_MESSAGE",
                        ));
                    }
                    if span.pen != PenOwner::PayloadPen || span.token_ids.is_empty() {
                        return Err(span_violation(
                            idx,
                            format!("invalid PayloadBody span: {span:?}"),
                        ));
                    }
                    let Some(prod) = span.producer_bank else {
                        return Err(span_violation(
                            idx,
                            "PayloadBody span missing producer_bank",
                        ));
                    };
                    if !matches!(prod, CartridgeBank::ExoPayload(_) | CartridgeBank::Base) {
                        return Err(span_violation(
                            idx,
                            format!("invalid PayloadBody producer_bank {prod:?}"),
                        ));
                    }
                    if let Some(prev_prod) = payload_producer_locked {
                        if prod != prev_prod {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "inconsistent PayloadBody producer_bank: expected {prev_prod:?}, got {prod:?}"
                                ),
                            ));
                        }
                    } else {
                        payload_producer_locked = Some(prod);
                    }

                    let last_tok = *span
                        .token_ids
                        .last()
                        .expect("checked non-empty above");
                    let body_prefix = &span.token_ids[..span.token_ids.len() - 1];
                    check_all_plain_tokens(body_prefix, idx, "PayloadBody")?;

                    if last_tok == TOK_END_MESSAGE {
                        if span.consumer_bank != CartridgeBank::Base {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "PayloadBody closing TOK_END_MESSAGE (200010) must detach consumer_bank to Base, got {:?}",
                                    span.consumer_bank
                                ),
                            ));
                        }
                        payload_detached_to_base = true;
                    } else {
                        if last_tok >= INKLING_NATURAL_VOCAB_LIMIT {
                            return Err(span_violation(
                                idx,
                                format!("unexpected control token {last_tok} inside PayloadBody"),
                            ));
                        }
                        if span.consumer_bank != prod {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "non-closing PayloadBody span must keep consumer_bank == producer_bank ({prod:?}), got {:?}",
                                    span.consumer_bank
                                ),
                            ));
                        }
                    }
                }
                RelayPhase::TurnComplete => {
                    if span.pen != PenOwner::HarnessPen
                        || span.producer_bank.is_some()
                        || span.consumer_bank != CartridgeBank::Base
                    {
                        return Err(span_violation(
                            idx,
                            format!(
                                "invalid TurnComplete span (expected HarnessPen -> Base): {span:?}"
                            ),
                        ));
                    }
                    if payload_detached_to_base {
                        if span.token_ids.as_slice() != [TOK_MODEL_END_SAMPLING] {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "invalid TurnComplete token_ids {:?} after PayloadBody TOK_END_MESSAGE (expected [200006])",
                                    span.token_ids
                                ),
                            ));
                        }
                    } else if span.token_ids.as_slice()
                        == [TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING]
                    {
                        payload_detached_to_base = true;
                    } else {
                        return Err(span_violation(
                            idx,
                            format!(
                                "TurnComplete must either follow PayloadBody TOK_END_MESSAGE -> Base with [200006] or detach HarnessPen with [200010, 200006], got {:?}",
                                span.token_ids
                            ),
                        ));
                    }
                }
            }

            all_tokens.extend_from_slice(&span.token_ids);
            prev_phase = Some(span.phase);
        }

        if prev_phase != Some(RelayPhase::TurnComplete) {
            return Err(span_violation(
                spans.len() - 1,
                format!(
                    "InklingExoIsaProtocol span schedule must terminate in TurnComplete, ended in {prev_phase:?}"
                ),
            ));
        }

        let [opcode_tok] = mode_label_tokens.as_slice() else {
            return Err(span_violation(
                0,
                format!(
                    "ModeLabel must contain exactly 1 ExoChannel opcode token, got {mode_label_tokens:?}"
                ),
            ));
        };
        if ExoChannel::from_token_id(*opcode_tok).is_none() {
            return Err(span_violation(
                0,
                format!("ModeLabel token {opcode_tok} is not a valid 13-opcode ExoChannel"),
            ));
        }

        validate_framed_wire(&all_tokens)
            .map_err(|err| span_violation(spans.len() - 1, err.to_string()))?;

        Ok(())
    }

    fn resume_span_coalgebra(
        state: Self::State,
        spec: Self::TurnSpec,
        reply: GenerateSpanReply,
    ) -> Result<TurnCoalgebraStep<Self>, CoreProtocolError> {
        let completed = Self::finalize_span_output(&state.bank_resolution, &spec, reply)?;
        Ok(TurnCoalgebraStep::Complete(completed))
    }

    fn current_span_count(state: &Self::State) -> usize {
        state.spans.len()
    }

    fn route_as_span_route(route: Self::Route) -> RouteTag {
        match route {
            ExoChannel::Respond | ExoChannel::Escalate | ExoChannel::MsgParent => {
                RouteTag::ToInquirer
            }
            ExoChannel::Fork
            | ExoChannel::Bash
            | ExoChannel::Rewind
            | ExoChannel::MsgSubagent
            | ExoChannel::Read
            | ExoChannel::Rg
            | ExoChannel::Edit
            | ExoChannel::Commit
            | ExoChannel::Fold
            | ExoChannel::Python => RouteTag::ToDatabase,
        }
    }
}
