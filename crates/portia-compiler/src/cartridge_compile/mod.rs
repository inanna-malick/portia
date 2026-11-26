//! Pure-Rust Clarabel SOCP + `faer` weight-cartridge compilation (`cartridge_compile`),
//! explicit `PipeSlotObligationSpec` -> `ir::Circuit` elaboration, and `half::bf16` SwiGLU
//! bisimulation verification.

pub mod category_v2;
pub(crate) mod elaborate;
pub mod input_specs;
pub(crate) mod pipeline;
pub mod prepare;
#[cfg(test)]
mod tests;

pub use crate::lowering::bisimulation::{self, verify_wire_cartridge_bisimulation};
pub use category_v2::{
    compile_category_v2_bundle, is_category_v2_compile_input, CategoryCompileBundleOutput,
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
use anyhow::{Context, Result};
use portia_core::{Mode, TableSchema, WireBankKey};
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

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompileCartridgeInputSpec {
    #[serde(default)]
    pub status: CaptureStatus,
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
    pub lowered_circuit_plan: Option<crate::ir::LoweredSqlCircuitPlan>,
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
    pipeline::compile_cartridge_pipeline(input_json, mutability, target_policy, out_json)
}

/// Compile a cartridge for target database tables (`mutability` prunes `Mode::Write` when `ReadOnly`).
pub fn compile_cartridge_for_tables(
    input_json: &Path,
    _discovered_tables: Option<&[TableSchema]>,
    mutability: CompileSessionMutability,
    target_policy: TargetReadoutPolicy,
    out_json: &Path,
) -> Result<(WireCartridgeManifestJson, CompileProvenanceReceipt)> {
    compile_cartridge(input_json, mutability, target_policy, out_json)
}

/// Elaborate and serialize the `SharedEpistemicCore + ModelScaleTier` [`crate::ir::LoweredSqlCircuitPlan`]
/// directly from `input_json`'s header/geometry metadata without loading `.safetensors` matrices.
pub fn emit_sql_circuit_plan_from_capture_json(
    input_json: &Path,
    out_json: &Path,
) -> Result<crate::ir::LoweredSqlCircuitPlan> {
    let raw = std::fs::read_to_string(input_json)
        .with_context(|| format!("failed reading capture JSON {}", input_json.display()))?;
    let spec: CompileCartridgeInputSpec = serde_json::from_str(&raw)
        .with_context(|| format!("failed parsing capture JSON {}", input_json.display()))?;
    let d_model = spec
        .compiler_weight_geometry
        .as_ref()
        .map(|g| g.norm_weight.len())
        .filter(|&d| d > 0)
        .or_else(|| {
            spec.activations
                .values()
                .find_map(|rows| rows.first().map(Vec::len))
        })
        .ok_or_else(|| {
            anyhow::anyhow!(
                "capture JSON {} lacks `compiler_weight_geometry.norm_weight` and inline `activations` to resolve `d_model`",
                input_json.display()
            )
        })?;
    let target_layer = spec
        .obligations
        .as_ref()
        .and_then(|obs| obs.first().map(|o| o.layer.get()))
        .or_else(|| spec.activations.keys().next_back().map(|l| l.get()))
        .unwrap_or(22);
    let plan = crate::ir::elaborate_sql_scale_circuit_plan(
        spec.model_family.as_deref(),
        d_model,
        None,
        target_layer,
        None,
    )?;
    if let Some(parent) = out_json.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed creating parent dir {}", parent.display()))?;
    }
    let json = serde_json::to_string_pretty(&plan)?;
    std::fs::write(out_json, json)
        .with_context(|| format!("failed writing circuit plan JSON {}", out_json.display()))?;
    Ok(plan)
}
