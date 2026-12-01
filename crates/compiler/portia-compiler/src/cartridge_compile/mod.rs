//! Pure-Rust Clarabel SOCP + `faer` weight-cartridge compilation (`cartridge_compile`),
//! explicit `PipeSlotObligationSpec` -> `ir::Circuit` elaboration, and `half::bf16` SwiGLU
//! bisimulation verification.

pub mod category_v2;
pub(crate) mod elaborate;
pub mod input_specs;
pub mod gpu_fit;
pub(crate) mod pipeline;
pub mod prepare;
#[cfg(test)]
mod tests;

pub use crate::lowering::bisimulation::{self, verify_wire_cartridge_bisimulation};
pub use category_v2::{
    realize_native_category, is_category_v2_compile_input, NativeRealization, NativeControlArtifact,
};
pub use input_specs::{
    default_mean_natural_token_norm, BackgroundActivationsSpec, CaptureStatus,
    CompilerWeightGeometrySpec, DeltaNetLayerWeightSpec, DownstreamMlpAntiEchoSpec,
    ExplicitObligationOrgan, PipeSlotObligationSpec, QkLayerVectorsSpec, TensorPipeCaptureResponse,
    TokenReadoutContrastSpec, DEFAULT_MEAN_NATURAL_TOKEN_NORM,
    DEFAULT_QWEN35_08B_BASE_INTERMEDIATE_SIZE,
};
pub use prepare::{
    compute_canonical_capture_sha256, hydrate_and_verify_sql_sidecar, slot_mount, sources,
    MountTarget, ObligationSource, SlotRange, SlotSpan,
};

use crate::wire::layer::LayerMap;
use crate::wire::{WireBisimulationReceipt, WireCartridgeManifestJson};
use anyhow::Result;
use portia_core::{Mode, WireBankKey};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Session mutability mode (`ReadOnly` vs `ReadWrite`), pruning `Mode::Write` obligations when `ReadOnly`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompileSessionMutability {
    ReadOnly,
    #[default]
    ReadWrite,
}

impl CompileSessionMutability {
    /// Active epistemic modes permitted under `ReadOnly` sessions (excludes `Mode::Write`).
    pub const READ_ONLY_MODES: [Mode; 5] = [
        Mode::Probe,
        Mode::Read,
        Mode::Ask,
        Mode::Result,
        Mode::Abstain,
    ];

    #[inline]
    #[must_use]
    pub const fn is_read_only(self) -> bool {
        matches!(self, Self::ReadOnly)
    }

    #[inline]
    #[must_use]
    pub const fn from_read_only(read_only: bool) -> Self {
        if read_only {
            Self::ReadOnly
        } else {
            Self::ReadWrite
        }
    }

    #[inline]
    #[must_use]
    pub const fn allows_mode(self, mode: Mode) -> bool {
        !self.is_read_only() || !matches!(mode, Mode::Write)
    }

    /// Active mode set for this session mutability (`Mode::ALL` when `ReadWrite`, `READ_ONLY_MODES` when `ReadOnly`).
    #[must_use]
    pub fn active_modes(self) -> Vec<Mode> {
        match self {
            Self::ReadWrite => Mode::ALL.to_vec(),
            Self::ReadOnly => Self::READ_ONLY_MODES.to_vec(),
        }
    }
}

/// Whether readout/gate target vectors must come from checkpoint geometry or may fall back to
/// synthetic fixture coordinates (`--allow-synthetic-fixture-targets`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetReadoutPolicy {
    ProductionCheckpointOnly,
    AllowSyntheticFixtures,
}

impl TargetReadoutPolicy {
    #[must_use]
    pub const fn from_allow_synthetic(allow_synthetic: bool) -> Self {
        if allow_synthetic {
            Self::AllowSyntheticFixtures
        } else {
            Self::ProductionCheckpointOnly
        }
    }

    #[must_use]
    pub const fn allows_synthetic(self) -> bool {
        matches!(self, Self::AllowSyntheticFixtures)
    }
}

/// Origin of the captured activation table fed into `compile`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CaptureSource {
    #[serde(rename = "input_json")]
    InputJson,
}

/// Independent calibration coverage recorded by the producer at capture time.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CaptureScope {
    pub independent_worlds: usize,
    pub fit_worlds: usize,
    pub guard_worlds: usize,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompileCartridgeInputSpec {
    /// Signed native observations for the named leaves in the lowered circuit.
    #[serde(default,skip_serializing_if="Vec::is_empty")]
    pub slot_obligations: Vec<category_v2::CategorySlotObligationSpec>,
    #[serde(default, skip_serializing_if = "gpu_fit::FitEvidence::is_empty")]
    pub fit_evidence: gpu_fit::FitEvidence,
    #[serde(default)]
    pub status: CaptureStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture_scope: Option<CaptureScope>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placement_measurements: Option<crate::wire::placement::PlacementMeasurements>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activations_safetensors: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activations_safetensors_sha256: Option<String>,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "crate::wire::layer::keyed_by_layer"
    )]
    pub activations: LayerMap<Vec<Vec<f64>>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "input_specs::wire_maps::opt_keyed_by_layer"
    )]
    pub residuals: Option<LayerMap<Vec<Vec<f64>>>>,
    #[serde(default)]
    pub obligations: Option<Vec<PipeSlotObligationSpec>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "input_specs::wire_maps::opt_mode_vec_map"
    )]
    pub mode_target_vectors: Option<BTreeMap<Mode, Vec<f64>>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub required_payload_modes: Vec<Mode>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capture_row_banks: Vec<WireBankKey>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub row_trajectory_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sibling_pairs: Option<input_specs::CaptureSiblingPairs>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub oracle_decisions: Vec<input_specs::CapturedRouterDecision>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lowered_circuit_plan: Option<Box<serde_json::value::RawValue>>,
    #[serde(default)]
    pub model_family: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_revision: Option<String>,
    #[serde(default)]
    pub base_intermediate_size: Option<usize>,
    #[serde(default)]
    pub widened_slots: Option<usize>,
    #[serde(default)]
    pub compiler_weight_geometry: Option<CompilerWeightGeometrySpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background_activations: Option<BackgroundActivationsSpec>,
    #[serde(default)]
    pub allow_synthetic_fixture_targets: bool,
}

/// Provenance & bisimulation receipt produced by [`compile_cartridge`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompileProvenanceReceipt {
    pub capture_source: CaptureSource,
    pub obligation_source: ObligationSource,
    pub hidden_dim: usize,
    pub read_only: bool,
    pub active_modes: Vec<Mode>,
    #[serde(flatten)]
    pub bisim: WireBisimulationReceipt,
}

/// Compile a [`WireCartridgeManifestJson`] in pure Rust (`ReadWrite`, `ProductionCheckpointOnly`).
pub fn compile_cartridge_command(
    input_json: &Path,
    out_json: &Path,
) -> Result<WireCartridgeManifestJson> {
    let (cartridge, _) = compile_cartridge(
        input_json,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        out_json,
    )?;
    Ok(cartridge)
}

/// Compile explicit [`PipeSlotObligationSpec`]s from `input_json` into `out_json` via `ir::Circuit`.
pub fn compile_cartridge(
    input_json: &Path,
    mutability: CompileSessionMutability,
    target_policy: TargetReadoutPolicy,
    out_json: &Path,
) -> Result<(WireCartridgeManifestJson, CompileProvenanceReceipt)> {
    compile_cartridge_with_plan_validator(
        input_json,
        mutability,
        target_policy,
        out_json,
        CompileCartridgeInputSpec::reject_embedded_plan,
    )
}

/// Compile after the domain owner validates any embedded plan; hash the original capture metadata.
pub fn compile_cartridge_with_plan_validator(
    input_json: &Path,
    mutability: CompileSessionMutability,
    target_policy: TargetReadoutPolicy,
    out_json: &Path,
    validate_plan: impl FnOnce(&serde_json::value::RawValue, &CompileCartridgeInputSpec) -> Result<()>,
) -> Result<(WireCartridgeManifestJson, CompileProvenanceReceipt)> {
    let spec = CompileCartridgeInputSpec::read_with_plan_validator(input_json, validate_plan)?;
    let gaps = spec.capture_scope.as_ref().map_or(&[][..], |scope| scope.reasons.as_slice());
    if !gaps.is_empty() {
        anyhow::bail!("targeted diagnostic capture lacks required calibration coverage: {}", gaps.join("; "));
    }
    anyhow::ensure!(
        spec.status != CaptureStatus::DiagnosticActivations,
        "targeted diagnostic capture lacks the required calibration coverage"
    );
    pipeline::compile_cartridge_input(spec, input_json, mutability, target_policy, out_json)
}
