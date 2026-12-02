//! Measured receiver changes on matched causal and deployed token/bank replays.
mod schedule;
pub use schedule::{CausalFitSchedule, PhysicalStageBatch};

use portia_core::provenance::is_valid_sha256_hex;
use serde::{Deserialize, Serialize};
use portia_core::TokenId;
use std::collections::BTreeSet;
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PayloadGuardMargin {
    pub receiver: String,
    pub world_id: String,
    /// SHA-256 of the original serialized CaptureHistory, including the worker's actual banks.
    pub cursor_sha256: String,
    pub acquisition_sha256: String,
    pub predecessor_cursor_sha256: String,
    pub deployed_cursor_sha256: String,
    pub preferred: TokenId,
    pub sampled: TokenId,
    pub predecessor_margin: f64,
    pub deployed_margin: f64,
}

impl PayloadGuardMargin {
    pub fn passes(&self) -> bool {
        self.preferred != self.sampled && !self.world_id.is_empty() && !self.receiver.is_empty()
            && [&self.cursor_sha256, &self.acquisition_sha256, &self.predecessor_cursor_sha256, &self.deployed_cursor_sha256]
                .into_iter().all(|sha| is_valid_sha256_hex(sha)) && self.predecessor_margin.is_finite()
            && self.deployed_margin.is_finite() && self.deployed_margin > 0.
            && self.deployed_margin >= self.predecessor_margin
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageInterferenceReceipt {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub payload_guard_margins: Vec<PayloadGuardMargin>,
    pub stage_index: usize,
    pub receiver_groups: BTreeSet<usize>,
    pub predecessor_groups: BTreeSet<usize>,
    pub deployed_groups: BTreeSet<usize>,
    pub allocation_sha256: String,
    pub predecessor_executable_sha256: Option<String>,
    pub deployed_executable_sha256: Option<String>,
    pub predecessor_history_sha256: String,
    pub deployed_history_sha256: String,
    pub predecessor_inputs_sha256: String,
    pub deployed_inputs_sha256: String,
    pub min_signed_bf16_input_delta: f64,
    pub max_signed_bf16_input_delta: f64,
    pub max_bf16_input_delta: f64,
    pub receiver_bound: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageInterferenceReport {
    /// Full registered physical allocation (including any explicitly omitted Rapid groups).
    pub allocated_groups: usize,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub omitted_groups: BTreeSet<usize>,
    pub executable_sha256: String,
    pub allocation_sha256: String,
    pub stages: Vec<StageInterferenceReceipt>,
}

impl StageInterferenceReport {
    /// Verify a pinned report for the executable bytes and allocation being published.
    pub fn verify(&self, executable_sha256: &str, allocation_sha256: &str) -> Result<(), String> {
        if self.executable_sha256 != executable_sha256
            || self.allocation_sha256 != allocation_sha256
            || !is_valid_sha256_hex(executable_sha256)
            || !is_valid_sha256_hex(allocation_sha256)
            || self.stages.is_empty()
        {
            return Err("stage report refers to a different executable or allocation".into());
        }
        let mut seen = BTreeSet::new();
        for (index, s) in self.stages.iter().enumerate() {
            let sha = |ids: &BTreeSet<usize>, digest: &Option<String>| match digest {
                Some(d) => !ids.is_empty() && is_valid_sha256_hex(d),
                None => ids.is_empty(),
            };
            if (self.omitted_groups.is_empty() && s.stage_index != index)
                || (index > 0 && s.stage_index <= self.stages[index - 1].stage_index)
                || s.payload_guard_margins.iter().any(|guard| !guard.passes())
                || s.allocation_sha256 != allocation_sha256
                || s.receiver_groups.is_empty()
                || !seen.is_disjoint(&s.receiver_groups)
                || !s.predecessor_groups.is_subset(&seen)
                || !s.predecessor_groups.is_subset(&s.deployed_groups)
                || !sha(&s.predecessor_groups, &s.predecessor_executable_sha256)
                || !sha(&s.deployed_groups, &s.deployed_executable_sha256)
                || [
                    &s.predecessor_history_sha256,
                    &s.deployed_history_sha256,
                    &s.predecessor_inputs_sha256,
                    &s.deployed_inputs_sha256,
                ]
                .iter()
                .any(|d| !is_valid_sha256_hex(d))
                || !s.min_signed_bf16_input_delta.is_finite()
                || !s.max_signed_bf16_input_delta.is_finite()
                || s.min_signed_bf16_input_delta > s.max_signed_bf16_input_delta
                || !s.receiver_bound.is_finite()
                || s.max_bf16_input_delta
                    != s.min_signed_bf16_input_delta
                        .abs()
                        .max(s.max_signed_bf16_input_delta.abs())
                || s.max_bf16_input_delta > s.receiver_bound
                || (s.predecessor_inputs_sha256 == s.deployed_inputs_sha256
                    && s.max_bf16_input_delta != 0.0)
                || (s.predecessor_groups == s.deployed_groups
                    && (s.predecessor_executable_sha256 != s.deployed_executable_sha256
                        || s.predecessor_history_sha256 != s.deployed_history_sha256
                        || s.predecessor_inputs_sha256 != s.deployed_inputs_sha256
                        || s.max_bf16_input_delta != 0.))
            {
                return Err(format!("invalid staged receiver proof at index {index}"));
            }
            seen.extend(s.receiver_groups.iter().copied());
        }
        if !self.omitted_groups.is_disjoint(&seen)
            || !seen
                .union(&self.omitted_groups)
                .copied()
                .eq(0..self.allocated_groups)
            || self
                .stages
                .iter()
                .any(|s| !s.deployed_groups.is_subset(&seen))
        {
            return Err("stage report references unallocated receiver groups".into());
        }
        Ok(())
    }
}
