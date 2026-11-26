//! Versioned domain-parametric lowered circuit plan (`portia-circuit-plan-v2`) unifying
//! static HuggingFace `.safetensors` edits, branchless fixed-tensor runtime mux banks, and
//! dynamic `SpanCartridge` mounts while preserving lossless round-trip compatibility with
//! shipped `Qwen3.5` `LoweredSqlCircuitPlan` artifacts (`ir::lowered_plan`).

use crate::error::V2CompilerError;
use crate::ir::scale_recipe::LoweredSqlCircuitPlan;
use crate::ir::{CaptureStageSpec, Circuit};
use portia_core::{CheckpointCompatibilityKey, LayerAttentionKind, QueryLayout, RmsNormWeightConvention};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

pub const CIRCUIT_PLAN_V2_SCHEMA_VERSION: &str = "portia-circuit-plan-v2";

/// Physical execution / deployment target for a lowered circuit plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "placement_kind", rename_all = "snake_case")]
pub enum CircuitPlacementKind {
    StaticHfSafetensors {
        static_mode: StaticPlacementMode,
    },
    FixedTensorExecutor {
        executor_id: String,
        max_state_registers: usize,
    },
    DynamicRuntimeSpan,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "static_mode", rename_all = "snake_case")]
pub enum StaticPlacementMode {
    WidenedMlp { widened_slots: usize },
    ZeroWidenIdentity { widened_slots: usize },
    NativeSlotReplace,
    ProjectedDenseAndVocab,
}

/// Cryptographic binding pairing logical capture matrix SHA-256 with raw `.safetensors` file SHA-256 (`R2-23`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarBindingReceipt {
    pub sidecar_rel_path: String,
    pub raw_safetensors_sha256: String,
    pub logical_capture_sha256: String,
}

/// Domain payload tag carried inside [`LoweredCircuitPlan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "domain", rename_all = "snake_case")]
pub enum CircuitDomainSpec {
    Sql {
        legacy_sql_plan: Box<LoweredSqlCircuitPlan>,
    },
    CategoryDiscourse {
        stratum_filter: Option<String>,
        require_exact_bf16_zero: bool,
    },
    CategoryReduction {
        stratum_filter: Option<String>,
        require_exact_bf16_zero: bool,
    },
    Custom {
        domain_name: String,
        metadata: BTreeMap<String, String>,
    },
}

/// Topology capability snapshot validated at lowering time (`Qwen3` vs `Qwen3.5`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanTopologyWitness {
    pub compatibility: CheckpointCompatibilityKey,
    pub rmsnorm_convention: RmsNormWeightConvention,
    pub query_layout: QueryLayout,
    pub layer_attention_kinds: Vec<LayerAttentionKind>,
    pub tie_word_embeddings: bool,
    pub passthrough_rotary_dim: usize,
}

/// Versioned domain-parametric lowered circuit plan (`v2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoweredCircuitPlan {
    pub schema_version: String,
    pub placement: CircuitPlacementKind,
    pub topology: Option<PlanTopologyWitness>,
    pub domain_spec: CircuitDomainSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub circuit: Option<Circuit>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capture_stages: Vec<CaptureStageSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sidecar_bindings: Vec<SidecarBindingReceipt>,
}

impl LoweredCircuitPlan {
    /// Lift an existing `Qwen3.5` [`LoweredSqlCircuitPlan`] losslessly into `v2`.
    pub fn from_sql_plan(_sql_plan: LoweredSqlCircuitPlan) -> Self {
        todo!("Brick 2B1: lossless LoweredSqlCircuitPlan -> LoweredCircuitPlan lift")
    }

    /// Project a `Sql`-domain [`LoweredCircuitPlan`] back to [`LoweredSqlCircuitPlan`].
    pub fn try_into_sql_plan(self) -> Result<LoweredSqlCircuitPlan, V2CompilerError> {
        todo!("Brick 2B1: lossless LoweredCircuitPlan -> LoweredSqlCircuitPlan projection")
    }

    /// Validate that every organ in `self.circuit` is supported by `self.topology` (rejecting
    /// `DeltaNet` organs on pure-GQA `Qwen3`, `InterleavedOutputGate` on `Plain` Q, and
    /// unrotated-tail pointers when `passthrough_rotary_dim == 0`, and rejecting runtime
    /// grammars/bank switches when `placement` is `StaticHfSafetensors`).
    pub fn validate_topology_and_placement(&self) -> Result<(), V2CompilerError> {
        todo!("Brick 2B1: topology & placement validation")
    }
}

/// Row-major `f64` matrices keyed by tensor name hydrated from an activation `.safetensors` sidecar.
pub type SidecarRowMatrices = BTreeMap<String, Vec<Vec<f64>>>;

/// Open `sidecar_path` once (`single-FD`), compute raw `.safetensors` SHA-256 and logical f64
/// content SHA-256, and verify against optional expected digests (`R2-23`).
pub fn bind_and_verify_activation_sidecar(
    _sidecar_path: &Path,
    _expected_raw_sha256: Option<&str>,
    _expected_logical_sha256: Option<&str>,
) -> Result<(SidecarBindingReceipt, SidecarRowMatrices), V2CompilerError> {
    todo!("Brick 2B1: single-FD R2-23 sidecar binding & verification")
}
