//! Qwen multi-bank prefix spans, fibered `V_pin^perp` zero-amnesia pin subspace specs,
//! and bidirectional 5-arm causal fork donor-swap wire contracts (`verify_causal_fork_swap`).

use super::*;

const fn default_one_usize() -> usize {
    1
}

const fn default_sixteen_usize() -> usize {
    16
}

/// Ordered `(bank, token_ids)` prefix segment replayed onto the shared sibling KV cache before
/// the per-lane `prompt_token_ids` opener.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QwenPrefixSpanSpec {
    pub bank: CartridgeBank,
    pub token_ids: Vec<u32>,
}

impl QwenPrefixSpanSpec {
    pub fn validate(&self, context: &str) -> Result<(), CoreProtocolError> {
        if self.token_ids.is_empty() {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "{context}.token_ids must not be empty"
            )));
        }
        Ok(())
    }
}

/// Fibered `V_pin^perp` task-anchor quotient specification (`WILD_THEORIES_SHELF.md #11`).
///
/// Projects every candidate `CGS2` rut direction orthogonal to the task-anchor subspace `V_pin`
/// (`d_tilde = normalize((I - P_{V_pin}) d)`) before appending to `basis_q`, keeping opening
/// user-prompt constraints at eigenvalue `1.0` across all `K` deflated siblings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum QwenPinSubspaceSpec {
    Disabled,
    SqlUserPrompt {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_rank: Option<usize>,
    },
    ExplicitIndices {
        token_indices: Vec<i64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_rank: Option<usize>,
    },
}

impl QwenPinSubspaceSpec {
    pub fn validate(&self, context: &str) -> Result<(), CoreProtocolError> {
        match self {
            Self::Disabled => Ok(()),
            Self::SqlUserPrompt { max_rank } => {
                if max_rank == &Some(0) {
                    return Err(CoreProtocolError::BoundaryViolation(format!(
                        "{context}.max_rank must be >= 1 when mode == sql_user_prompt"
                    )));
                }
                Ok(())
            }
            Self::ExplicitIndices {
                token_indices,
                max_rank,
            } => {
                if token_indices.is_empty() {
                    return Err(CoreProtocolError::BoundaryViolation(format!(
                        "{context}.token_indices must not be empty when mode == explicit_indices"
                    )));
                }
                if max_rank == &Some(0) {
                    return Err(CoreProtocolError::BoundaryViolation(format!(
                        "{context}.max_rank must be >= 1 when mode == explicit_indices"
                    )));
                }
                Ok(())
            }
        }
    }
}

/// Bidirectional 5-arm donor activation swap request (`"op": "verify_causal_fork_swap"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerifyCausalForkSwapRequest {
    pub layer_idx: usize,
    pub prefix_a_ids: Vec<u32>,
    pub prefix_b_ids: Vec<u32>,
    pub same_as_a_donor_ids: Vec<u32>,
    pub same_as_b_donor_ids: Vec<u32>,
    pub action_a_token_ids: Vec<u32>,
    pub action_b_token_ids: Vec<u32>,
    #[serde(default = "default_one_usize")]
    pub action_window_len: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filler_window_positions_a: Option<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filler_window_positions_b: Option<Vec<usize>>,
    #[serde(default = "default_sixteen_usize")]
    pub max_continuation_tokens: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop_token_ids: Vec<u32>,
    #[serde(default)]
    pub temperature: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default = "default_one_f64")]
    pub alpha: f64,
    #[serde(default = "default_base_bank")]
    pub bank: CartridgeBank,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub donor_bank: Option<CartridgeBank>,
}

impl VerifyCausalForkSwapRequest {
    pub fn validate(&self) -> Result<(), CoreProtocolError> {
        for (name, seq) in [
            ("prefix_a_ids", &self.prefix_a_ids),
            ("prefix_b_ids", &self.prefix_b_ids),
            ("same_as_a_donor_ids", &self.same_as_a_donor_ids),
            ("same_as_b_donor_ids", &self.same_as_b_donor_ids),
            ("action_a_token_ids", &self.action_a_token_ids),
            ("action_b_token_ids", &self.action_b_token_ids),
        ] {
            if seq.is_empty() {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "VerifyCausalForkSwapRequest.{name} must not be empty"
                )));
            }
        }
        if self.action_window_len == 0 {
            return Err(CoreProtocolError::BoundaryViolation(
                "VerifyCausalForkSwapRequest.action_window_len must be >= 1".to_string(),
            ));
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "VerifyCausalForkSwapRequest.temperature ({}) must be finite and >= 0.0",
                self.temperature
            )));
        }
        if !self.alpha.is_finite() {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "VerifyCausalForkSwapRequest.alpha ({}) must be finite",
                self.alpha
            )));
        }
        Ok(())
    }
}

/// Single arm outcome inside [`DirectionalDonorSwapWireSummary`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CausalSwapArmWireResult {
    pub arm_name: String,
    pub next_action_margin: f64,
    pub margin_shift_vs_stock: f64,
    pub next_action_argmax_id: u32,
    pub perturbation_l2_norm: f64,
    #[serde(default)]
    pub emitted_token_ids: Vec<u32>,
    pub stop_reason: GenerationStopReason,
    #[serde(default)]
    pub forced_first_action_tail_ids: Vec<u32>,
    pub forced_tail_matches_stock: bool,
}

/// Five-arm donor-swap summary for one direction (`A <- B` or `B <- A`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DirectionalDonorSwapWireSummary {
    pub direction_label: String,
    pub layer_idx: usize,
    #[serde(default)]
    pub action_window_positions: Vec<usize>,
    #[serde(default)]
    pub filler_window_positions: Vec<usize>,
    pub stock_state_repeatable_max_abs_diff: f64,
    #[serde(default)]
    pub arms: BTreeMap<String, CausalSwapArmWireResult>,
    pub causal_selectivity_passed: bool,
}

/// Reply payload for `"op": "verify_causal_fork_swap"` (`"status": "causal_fork_swap_verified"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifyCausalForkSwapReply {
    pub layer_idx: usize,
    pub is_verified_causal_fork: bool,
    pub a_from_b: DirectionalDonorSwapWireSummary,
    pub b_from_a: DirectionalDonorSwapWireSummary,
}
