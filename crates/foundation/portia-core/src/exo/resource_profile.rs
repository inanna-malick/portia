//! Single-source hardware-scaled `RunResourceProfile` and interactive `FlightBreakpointPolicy`
//! eliminating scattered laptop magic scalars and cross-layer timeout inversions (`0` I/O).

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default context pressure thresholds for warning and requiring a fold, respectively.
pub const DEFAULT_SOFT_FOLD_CONTEXT_TOKENS: usize = 65_536;
pub const DEFAULT_HARD_FOLD_CONTEXT_TOKENS: usize = 81_920;
/// Orientation budget for turns that open a thinking envelope (independent of payload budget).
pub const DEFAULT_MAX_ORIENT_THINKING_TOKENS: usize = 1_536;

/// Canonical hardware profile presets scaling KV slot residency, context watermarks, batch
/// buckets, and cross-layer timeouts from one source of truth.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HardwareProfilePreset {
    /// `NVIDIA H200` (`141 GB` HBM3e, `>= 180 GB` host RAM, `150 GB` NVMe, `128k` `Inkling-2-Mini`).
    #[default]
    H200Sxm141Gb,
    /// `NVIDIA A100` (`80 GB` HBM2e, `128k` `Inkling-2-Mini`).
    A100Sxm80Gb,
    /// Local developer workstation (`<= 24 GB` VRAM).
    Workstation24Gb,
    /// Fast deterministic offline unit / `proptest` execution.
    DeterministicTest,
}

/// Interactive oscilloscope / `gdb`-style pause and breakpoint triggers for live `FlightSession`
/// and `portia-lab gym` runs (`pause_every_turns = 1_000` resumable sanity check rather than a
/// low hard-kill ceiling).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlightBreakpointPolicy {
    /// Yield a resumable `CheckpointPause` every `N` tree turns (`0` disables periodic pauses;
    /// default `1_000`).
    pub pause_every_turns: u32,
    /// Hard catastrophe safety ceiling (`default = 10_000`) preventing infinite runaway billing.
    pub catastrophe_max_turns: u32,
    /// Pause warm when `consecutive_check_failures >= 2` or whitened `Visit-41` lag-4 cosine
    /// crosses `rut_v41_cos_threshold`.
    pub break_on_rut: bool,
    pub rut_v41_cos_threshold: f32,
    /// Pause warm when relative `L23` goal-clause attention drops sharply (`<= 0.45 * prev`).
    pub break_on_clause_drop: bool,
    /// Pause warm if orient thinking or tool payload truncates against token ceiling.
    pub break_on_truncated: bool,
    /// Pause warm on entering `WorktreePosture::VerifiedDiff` before terminal `Respond`.
    pub break_before_respond: bool,
    /// Keep Docker container, out-of-tree `jj` workspaces, and GPU `kv_slot`s warm on pause/stop
    /// for interactive `deflate`, `xray`, `fork`, and counterfactual replay.
    pub keep_warm_on_pause: bool,
}

impl Default for FlightBreakpointPolicy {
    fn default() -> Self {
        Self {
            pause_every_turns: 1_000,
            catastrophe_max_turns: 10_000,
            break_on_rut: false,
            rut_v41_cos_threshold: 0.85,
            break_on_clause_drop: false,
            break_on_truncated: false,
            break_before_respond: false,
            keep_warm_on_pause: false,
        }
    }
}

/// Validation failure when cross-layer resource or timeout inequalities are violated.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ResourceProfileError {
    #[error("invalid resource profile inequality: {detail}")]
    InequalityViolation { detail: String },
}

/// Single-source hardware, context, batching, and monotonic timeout profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunResourceProfile {
    pub preset: HardwareProfilePreset,
    // Monotonic timeout ladder:
    //   guest_tool_default <= commit_verify <= verifier_container < worker_idle_lease
    //   rpc_span_timeout <= idempotency_ttl
    pub bash_default_timeout_ms: u64,
    pub python_default_timeout_ms: u64,
    pub rg_timeout_ms: u64,
    pub jj_vcs_timeout_ms: u64,
    pub commit_verify_timeout_ms: u64,
    pub verifier_timeout_secs: u64,
    pub agent_episode_timeout_secs: u64,
    pub rpc_control_timeout_secs: u64,
    pub rpc_span_timeout_secs: u64,
    pub blob_xfer_timeout_secs: u64,
    pub idempotency_ttl_secs: u64,
    pub worker_idle_lease_secs: u64,
    pub soft_drain_wall_secs: u64,
    pub hard_pod_ceiling_secs: u64,
    // Context & per-span token budgets (`max_position_embeddings = 131_072`):
    pub model_max_context_tokens: usize,
    pub soft_fold_context_tokens: usize,
    pub hard_fold_context_tokens: usize,
    #[serde(default)]
    pub thinking_budget_policy: crate::ThinkingBudgetPolicy,
    pub max_orient_thinking_tokens: usize,
    pub max_plan_gear_tokens: usize,
    pub max_tool_payload_tokens: usize,
    pub doorway_charter_max_tokens: usize,
    // GPU slot residency, sibling batching, & storage:
    pub max_concurrent_gpu_slots: usize,
    pub max_sibling_batch_size: usize,
    pub cuda_batch_buckets: Vec<usize>,
    pub max_turn_snapshots_per_slot: usize,
    pub blob_store_max_bytes: u64,
    pub max_http_rpc_body_bytes: usize,
    // Multi-actor supervision tree bounds:
    pub supervisor_awake_turn_budget: u32,
    pub max_tree_depth: u32,
    pub max_children_per_fork: usize,
    pub breakpoints: FlightBreakpointPolicy,
}

impl RunResourceProfile {
    #[must_use]
    pub fn from_preset(preset: HardwareProfilePreset) -> Self {
        match preset {
            HardwareProfilePreset::H200Sxm141Gb => Self {
                preset,
                bash_default_timeout_ms: 300_000,
                python_default_timeout_ms: 300_000,
                rg_timeout_ms: 60_000,
                jj_vcs_timeout_ms: 120_000,
                commit_verify_timeout_ms: 1_800_000,
                verifier_timeout_secs: 1_800,
                agent_episode_timeout_secs: 10_800,
                rpc_control_timeout_secs: 900,
                rpc_span_timeout_secs: 3_600,
                blob_xfer_timeout_secs: 1_800,
                idempotency_ttl_secs: 3_900,
                worker_idle_lease_secs: 2_700,
                soft_drain_wall_secs: 25_200,
                hard_pod_ceiling_secs: 28_800,
                model_max_context_tokens: 131_072,
                soft_fold_context_tokens: DEFAULT_SOFT_FOLD_CONTEXT_TOKENS,
                hard_fold_context_tokens: DEFAULT_HARD_FOLD_CONTEXT_TOKENS,
                thinking_budget_policy: crate::ThinkingBudgetPolicy::ForceCloseAtBudget,
                max_orient_thinking_tokens: DEFAULT_MAX_ORIENT_THINKING_TOKENS,
                max_plan_gear_tokens: 2_048,
                max_tool_payload_tokens: 16_384,
                doorway_charter_max_tokens: 4_096,
                max_concurrent_gpu_slots: 16,
                max_sibling_batch_size: 8,
                cuda_batch_buckets: vec![1, 2, 4, 8, 16],
                max_turn_snapshots_per_slot: 16,
                blob_store_max_bytes: 64 * 1024 * 1024 * 1024,
                max_http_rpc_body_bytes: 64 * 1024 * 1024,
                supervisor_awake_turn_budget: 16,
                max_tree_depth: 4,
                max_children_per_fork: 8,
                breakpoints: FlightBreakpointPolicy::default(),
            },
            HardwareProfilePreset::A100Sxm80Gb => {
                let mut p = Self::from_preset(HardwareProfilePreset::H200Sxm141Gb);
                p.preset = preset;
                p.max_concurrent_gpu_slots = 8;
                p.cuda_batch_buckets = vec![1, 2, 4, 8];
                p.soft_fold_context_tokens = 49_152;
                p.hard_fold_context_tokens = 73_728;
                p
            }
            HardwareProfilePreset::Workstation24Gb => {
                let mut p = Self::from_preset(HardwareProfilePreset::A100Sxm80Gb);
                p.preset = preset;
                p.max_concurrent_gpu_slots = 4;
                p.max_sibling_batch_size = 4;
                p.cuda_batch_buckets = vec![1, 2, 4];
                p.soft_fold_context_tokens = 32_768;
                p.hard_fold_context_tokens = 49_152;
                p.blob_store_max_bytes = 8 * 1024 * 1024 * 1024;
                p
            }
            HardwareProfilePreset::DeterministicTest => Self {
                preset,
                bash_default_timeout_ms: 30_000,
                python_default_timeout_ms: 30_000,
                rg_timeout_ms: 15_000,
                jj_vcs_timeout_ms: 30_000,
                commit_verify_timeout_ms: 120_000,
                verifier_timeout_secs: 120,
                agent_episode_timeout_secs: 600,
                rpc_control_timeout_secs: 60,
                rpc_span_timeout_secs: 180,
                blob_xfer_timeout_secs: 60,
                idempotency_ttl_secs: 300,
                worker_idle_lease_secs: 300,
                soft_drain_wall_secs: 1_200,
                hard_pod_ceiling_secs: 1_800,
                model_max_context_tokens: 131_072,
                soft_fold_context_tokens: DEFAULT_SOFT_FOLD_CONTEXT_TOKENS,
                hard_fold_context_tokens: DEFAULT_HARD_FOLD_CONTEXT_TOKENS,
                thinking_budget_policy: crate::ThinkingBudgetPolicy::ForceCloseAtBudget,
                max_orient_thinking_tokens: DEFAULT_MAX_ORIENT_THINKING_TOKENS,
                max_plan_gear_tokens: 512,
                max_tool_payload_tokens: 4_096,
                doorway_charter_max_tokens: 2_048,
                max_concurrent_gpu_slots: 4,
                max_sibling_batch_size: 4,
                cuda_batch_buckets: vec![1, 2, 4],
                max_turn_snapshots_per_slot: 8,
                blob_store_max_bytes: 2 * 1024 * 1024 * 1024,
                max_http_rpc_body_bytes: 16 * 1024 * 1024,
                supervisor_awake_turn_budget: 8,
                max_tree_depth: 3,
                max_children_per_fork: 6,
                breakpoints: FlightBreakpointPolicy {
                    pause_every_turns: 200,
                    catastrophe_max_turns: 1_000,
                    ..FlightBreakpointPolicy::default()
                },
            },
        }
    }

    /// Enforce monotonic cross-layer timeout and context inequalities at `H = 0`.
    pub fn validate(&self) -> Result<(), ResourceProfileError> {
        let verifier_ms = self.verifier_timeout_secs.saturating_mul(1_000);
        if self.bash_default_timeout_ms > self.commit_verify_timeout_ms {
            return Err(ResourceProfileError::InequalityViolation {
                detail: format!(
                    "bash_default_timeout_ms ({}) > commit_verify_timeout_ms ({})",
                    self.bash_default_timeout_ms, self.commit_verify_timeout_ms
                ),
            });
        }
        if self.commit_verify_timeout_ms < verifier_ms {
            return Err(ResourceProfileError::InequalityViolation {
                detail: format!(
                    "commit_verify_timeout_ms ({}) < verifier_timeout_ms ({verifier_ms})",
                    self.commit_verify_timeout_ms
                ),
            });
        }
        if self.worker_idle_lease_secs <= self.verifier_timeout_secs {
            return Err(ResourceProfileError::InequalityViolation {
                detail: format!(
                    "worker_idle_lease_secs ({}) <= verifier_timeout_secs ({})",
                    self.worker_idle_lease_secs, self.verifier_timeout_secs
                ),
            });
        }
        if self.idempotency_ttl_secs < self.rpc_span_timeout_secs {
            return Err(ResourceProfileError::InequalityViolation {
                detail: format!(
                    "idempotency_ttl_secs ({}) < rpc_span_timeout_secs ({})",
                    self.idempotency_ttl_secs, self.rpc_span_timeout_secs
                ),
            });
        }
        let min_pod_secs = self
            .agent_episode_timeout_secs
            .saturating_add(self.verifier_timeout_secs);
        if self.hard_pod_ceiling_secs > 0 && self.hard_pod_ceiling_secs < min_pod_secs {
            return Err(ResourceProfileError::InequalityViolation {
                detail: format!(
                    "hard_pod_ceiling_secs ({}) < agent + verifier timeout ({min_pod_secs})",
                    self.hard_pod_ceiling_secs
                ),
            });
        }
        if self.soft_drain_wall_secs > self.hard_pod_ceiling_secs
            && self.hard_pod_ceiling_secs > 0
        {
            return Err(ResourceProfileError::InequalityViolation {
                detail: format!(
                    "soft_drain_wall_secs ({}) > hard_pod_ceiling_secs ({})",
                    self.soft_drain_wall_secs, self.hard_pod_ceiling_secs
                ),
            });
        }
        if !(self.soft_fold_context_tokens < self.hard_fold_context_tokens
            && self.hard_fold_context_tokens <= self.model_max_context_tokens)
        {
            return Err(ResourceProfileError::InequalityViolation {
                detail: format!(
                    "expected soft_fold ({}) < hard_fold ({}) <= model_max ({})",
                    self.soft_fold_context_tokens,
                    self.hard_fold_context_tokens,
                    self.model_max_context_tokens
                ),
            });
        }
        if self.max_sibling_batch_size == 0
            || self.max_concurrent_gpu_slots < self.max_sibling_batch_size
        {
            return Err(ResourceProfileError::InequalityViolation {
                detail: format!(
                    "expected 0 < max_sibling_batch_size ({}) <= max_concurrent_gpu_slots ({})",
                    self.max_sibling_batch_size, self.max_concurrent_gpu_slots
                ),
            });
        }
        if self.breakpoints.catastrophe_max_turns == 0 {
            return Err(ResourceProfileError::InequalityViolation {
                detail: "catastrophe_max_turns must be > 0".to_string(),
            });
        }
        Ok(())
    }
}

impl Default for RunResourceProfile {
    fn default() -> Self {
        Self::from_preset(HardwareProfilePreset::H200Sxm141Gb)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_presets_satisfy_monotonic_cross_layer_inequalities() {
        for preset in [
            HardwareProfilePreset::H200Sxm141Gb,
            HardwareProfilePreset::A100Sxm80Gb,
            HardwareProfilePreset::Workstation24Gb,
            HardwareProfilePreset::DeterministicTest,
        ] {
            let profile = RunResourceProfile::from_preset(preset);
            profile.validate().expect("preset must be valid");
            assert_eq!(profile.max_orient_thinking_tokens, 1_536);
        }
    }

    #[test]
    fn validate_rejects_pod_ceiling_below_episode_plus_verifier_budget() {
        let mut bad = RunResourceProfile::from_preset(HardwareProfilePreset::H200Sxm141Gb);
        bad.hard_pod_ceiling_secs = 7_200; // 2h < 3h + 30m
        assert!(bad.validate().is_err());
    }
}
