//! Pure-Rust Clarabel SOCP + `faer` weight-cartridge compilation (`cartridge_compile`),
//! Futamura-1 `RegimeExpr` schema specialization, and `half::bf16` SwiGLU bisimulation verification.

pub mod bisimulation;
#[cfg(test)]
mod bisimulation_tests;
#[cfg(test)]
mod capture_fixture_tests;
pub(crate) mod derive_bindings;
pub mod governance;
pub mod input_specs;
pub(crate) mod lowering;
pub(crate) mod lowering_geometry;
#[cfg(test)]
mod lowering_tests;
pub(crate) mod model_tables;
#[cfg(test)]
mod mode_union_tests;
pub(crate) mod obligations;
pub(crate) mod on_cursor;
#[cfg(test)]
mod regime_governance_tests;
#[cfg(test)]
mod scale_tests;
#[cfg(test)]
mod scale_tests_multiscale;
pub(crate) mod sidecar_hydration;
pub mod slot_mount;
pub mod sources;

pub use bisimulation::verify_wire_cartridge_bisimulation;
pub use governance::SchemaGovernanceColumns;
pub use input_specs::{
    default_mean_natural_token_norm, BackgroundActivationsSpec, CaptureStatus,
    CompilerWeightGeometrySpec, DeltaNetLayerWeightSpec, DownstreamMlpAntiEchoSpec,
    ExplicitObligationOrgan, PipeSlotObligationSpec, QkLayerVectorsSpec, TensorPipeCaptureResponse,
    TokenReadoutContrastSpec, DEFAULT_MEAN_NATURAL_TOKEN_NORM,
    DEFAULT_QWEN35_08B_BASE_INTERMEDIATE_SIZE,
};
pub use sidecar_hydration::compute_canonical_capture_sha256;
pub use slot_mount::{MountTarget, SlotRange, SlotSpan};
pub use sources::ObligationSource;

use crate::wire::{WireBisimulationReceipt, WireCartridgeManifestJson};
use crate::wire_layer::LayerMap;
use anyhow::{Context, Result};
use portia_core::pocket_dsl::{
    canonical_pocket_regime_dsl, GuardedModeRule, GuardedRuleStateBinding, PocketObsState,
    RegimeExpr,
};
use portia_core::{Mode, TableSchema, WireBankKey};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Session mutability mode (`ReadOnly` vs `ReadWrite`) for Futamura-1 `RegimeExpr` specialization.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompileSessionMutability {
    ReadOnly,
    #[default]
    ReadWrite,
}

impl CompileSessionMutability {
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

/// Origin of the `RegimeExpr` specialized during compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RegimeSource {
    #[serde(rename = "canonical_pocket_regime_dsl")]
    CanonicalPocketRegimeDsl,
    #[serde(rename = "custom_regime_json")]
    CustomRegimeJson,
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
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "crate::wire_layer::keyed_by_layer"
    )]
    pub activations: LayerMap<Vec<Vec<f64>>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "input_specs::wire_maps::opt_keyed_by_layer"
    )]
    pub residuals: Option<LayerMap<Vec<Vec<f64>>>>,
    #[serde(default)]
    pub row_states: Option<Vec<Option<PocketObsState>>>,
    #[serde(default)]
    pub obligations: Option<Vec<PipeSlotObligationSpec>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "input_specs::wire_maps::opt_mode_vec_map"
    )]
    pub mode_target_vectors: Option<BTreeMap<Mode, Vec<f64>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub payload_target_vectors: Option<BTreeMap<WireBankKey, Vec<f64>>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub required_payload_modes: Vec<Mode>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capture_row_banks: Vec<WireBankKey>,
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
    pub steward_columns: Vec<String>,
    #[serde(default)]
    pub lock_columns: Vec<String>,
    #[serde(default)]
    pub schema_disclosed: bool,
    #[serde(default)]
    pub allow_synthetic_fixture_targets: bool,
}

/// Provenance & schema-specialization receipt produced by `compile`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompileProvenanceReceipt {
    pub regime_source: RegimeSource,
    pub capture_source: CaptureSource,
    pub obligation_source: ObligationSource,
    pub hidden_dim: usize,
    pub matched_steward_columns: Vec<String>,
    pub matched_lock_columns: Vec<String>,
    pub read_only: bool,
    pub active_modes: Vec<Mode>,
    pub guarded_rules: Vec<GuardedModeRule>,
    pub rule_state_bindings: Vec<GuardedRuleStateBinding>,
    #[serde(flatten)]
    pub bisim: WireBisimulationReceipt,
}

/// Intermediate summary of Futamura-1 regime specialization over a target database schema.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecializedRegimeSummary {
    pub specialized_regime: RegimeExpr,
    pub active_modes: Vec<Mode>,
    pub guarded_rules: Vec<GuardedModeRule>,
    pub matched_steward_columns: Vec<String>,
    pub matched_lock_columns: Vec<String>,
    pub regime_source: RegimeSource,
}

pub fn specialize_regime_for_tables(
    discovered_tables: Option<&[TableSchema]>,
    mutability: CompileSessionMutability,
) -> Result<Vec<Mode>> {
    Ok(specialize_regime_and_columns_for_tables(discovered_tables, None, mutability)?.active_modes)
}

pub fn specialize_regime_and_columns_for_tables(
    discovered_tables: Option<&[TableSchema]>,
    regime_json: Option<&Path>,
    mutability: CompileSessionMutability,
) -> Result<SpecializedRegimeSummary> {
    specialize_regime_and_columns_with_tables(
        discovered_tables,
        regime_json,
        mutability,
        &SchemaGovernanceColumns::default(),
    )
}

pub fn specialize_regime_and_columns_with_tables(
    discovered_tables: Option<&[TableSchema]>,
    regime_json: Option<&Path>,
    mutability: CompileSessionMutability,
    governance: &SchemaGovernanceColumns,
) -> Result<SpecializedRegimeSummary> {
    let (base_regime, regime_source) = if let Some(reg_path) = regime_json {
        let raw = std::fs::read_to_string(reg_path)
            .with_context(|| format!("failed to read --regime-json {reg_path:?}"))?;
        let parsed: RegimeExpr = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse RegimeExpr from {reg_path:?}"))?;
        (parsed, RegimeSource::CustomRegimeJson)
    } else {
        (
            canonical_pocket_regime_dsl(),
            RegimeSource::CanonicalPocketRegimeDsl,
        )
    };

    let mut matched_steward_columns = Vec::new();
    let mut matched_lock_columns = Vec::new();
    let is_schema_disclosed = if let Some(tables) = discovered_tables {
        for t in tables {
            for c in &t.columns {
                let qualified = format!("{}.{}", t.table_name, c.name);
                if governance.is_steward_column(&t.table_name, &c.name) {
                    matched_steward_columns.push(qualified.clone());
                }
                if governance.is_lock_column(&t.table_name, &c.name) {
                    matched_lock_columns.push(qualified);
                }
            }
        }
        governance.schema_disclosed && !tables.is_empty()
    } else {
        governance.schema_disclosed
    };

    let has_steward_col = if discovered_tables.is_some() && !governance.steward_columns.is_empty() {
        !matched_steward_columns.is_empty()
    } else {
        true
    };
    let has_lock_col = if discovered_tables.is_some() && !governance.lock_columns.is_empty() {
        !matched_lock_columns.is_empty()
    } else {
        true
    };

    let specialized = base_regime.specialize_for_schema_invariants(
        mutability.is_read_only(),
        has_steward_col,
        has_lock_col,
        is_schema_disclosed,
    );
    Ok(SpecializedRegimeSummary {
        active_modes: specialized.active_modes(),
        guarded_rules: specialized.extract_guarded_rules(),
        specialized_regime: specialized,
        matched_steward_columns,
        matched_lock_columns,
        regime_source,
    })
}

/// Compile a [`WireCartridgeManifestJson`] in pure Rust (`portia-compiler` `faer` + Clarabel SOCP).
pub fn compile_cartridge_command(
    input_json: &Path,
    out_json: &Path,
) -> Result<WireCartridgeManifestJson> {
    let (cartridge, _) = compile_cartridge_for_tables(
        input_json,
        None,
        None,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        out_json,
    )?;
    Ok(cartridge)
}

pub fn compile_cartridge_for_tables(
    input_json: &Path,
    discovered_tables: Option<&[TableSchema]>,
    regime_json: Option<&Path>,
    mutability: CompileSessionMutability,
    target_policy: TargetReadoutPolicy,
    out_json: &Path,
) -> Result<(WireCartridgeManifestJson, CompileProvenanceReceipt)> {
    compile_cartridge_for_tables_with_governance(
        input_json,
        discovered_tables,
        regime_json,
        mutability,
        &SchemaGovernanceColumns::default(),
        target_policy,
        out_json,
    )
}

pub fn compile_cartridge_for_tables_with_governance(
    input_json: &Path,
    discovered_tables: Option<&[TableSchema]>,
    regime_json: Option<&Path>,
    mutability: CompileSessionMutability,
    governance: &SchemaGovernanceColumns,
    target_policy: TargetReadoutPolicy,
    out_json: &Path,
) -> Result<(WireCartridgeManifestJson, CompileProvenanceReceipt)> {
    lowering::compile_cartridge_with_governance(
        input_json,
        discovered_tables,
        regime_json,
        mutability,
        governance,
        target_policy,
        out_json,
    )
}
