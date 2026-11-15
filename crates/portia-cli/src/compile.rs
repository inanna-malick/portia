//! Pure-Rust Clarabel SOCP + `faer` weight-cartridge compilation (`portia-cli compile`),
//! `RegimeExpr` schema specialization, and `half::bf16` SwiGLU bisimulation verification.

pub mod bisimulation;
pub mod input_specs;
pub mod slot_mount;
#[cfg(test)]
mod tests;

pub use bisimulation::verify_wire_cartridge_bisimulation;
pub use input_specs::{
    BackgroundActivationsSpec, CaptureStatus, CompilerWeightGeometrySpec, DeltaNetLayerWeightSpec,
    DownstreamMlpAntiEchoSpec, ExplicitObligationOrgan, PipeSlotObligationSpec, QkLayerVectorsSpec,
    TensorPipeCaptureResponse, TokenReadoutContrastSpec, DEFAULT_QWEN35_08B_BASE_INTERMEDIATE_SIZE,
    DEFAULT_RESIDUAL_RADIUS_SCALE,
};
pub use slot_mount::{MountTarget, SlotRange, SlotSpan};

use anyhow::{Context, Result};
use portia_compiler::wire::{WireBisimulationReceipt, WireCartridgeManifestJson};
use portia_compiler::wire_layer::LayerMap;
use portia_core::pocket_dsl::{
    canonical_pocket_regime_dsl, GuardedModeRule, GuardedRuleStateBinding, PocketObsState,
    RegimeExpr,
};
use portia_core::{Mode, WireBankKey};
use portia_sql::{SessionMutability, SqlColumnRef};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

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

/// Origin of the captured activation table fed into `portia-cli compile`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CaptureSource {
    #[serde(rename = "input_json")]
    InputJson,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileCartridgeInputSpec {
    #[serde(default)]
    pub status: CaptureStatus,
    #[serde(with = "portia_compiler::wire_layer::keyed_by_layer")]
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
    /// Production unified captures require verified natural-token obligations for these banks.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub required_payload_modes: Vec<Mode>,
    /// Per-row dynamic mount provenance for oracle captures; validates all obligation indices.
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
    #[serde(default)]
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

/// Explicit governance column bindings (`--steward-col` / `--lock-col` / `--schema-disclosed` or
/// `CompileCartridgeInputSpec` fields) replacing English-word substring guessing and preventing
/// `--db` table inspection from implicitly pruning `Mode::Probe`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchemaGovernanceColumns {
    pub steward_columns: Vec<String>,
    pub lock_columns: Vec<String>,
    #[serde(default)]
    pub schema_disclosed: bool,
}

impl SchemaGovernanceColumns {
    #[must_use]
    pub fn new(steward_columns: Vec<String>, lock_columns: Vec<String>) -> Self {
        Self { steward_columns, lock_columns, schema_disclosed: false }
    }

    #[must_use]
    pub const fn with_schema_disclosed(mut self, schema_disclosed: bool) -> Self {
        self.schema_disclosed = schema_disclosed;
        self
    }

    /// Match an explicit column binding (`"col_name"`, `"\"a.b\""`, `"table_name.col_name"`, or
    /// `"\"my.tbl\".\"a.b\""`, case-insensitive) via [`SqlColumnRef::parse_sql_binding`].
    #[must_use]
    pub fn matches_binding(binding: &str, table_name: &str, col_name: &str) -> bool {
        SqlColumnRef::parse_sql_binding(binding)
            .is_some_and(|col_ref| col_ref.matches_table_and_column(Some(table_name), col_name))
    }

    #[must_use]
    pub fn is_steward_column(&self, table_name: &str, col_name: &str) -> bool {
        self.steward_columns.iter().any(|b| Self::matches_binding(b, table_name, col_name))
    }

    #[must_use]
    pub fn is_lock_column(&self, table_name: &str, col_name: &str) -> bool {
        self.lock_columns.iter().any(|b| Self::matches_binding(b, table_name, col_name))
    }
}

/// Provenance & schema-specialization receipt produced by `portia-cli compile`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompileProvenanceReceipt {
    pub regime_source: RegimeSource,
    pub capture_source: CaptureSource,
    pub obligation_source: crate::compile_v2::sources::ObligationSource,
    pub hidden_dim: usize,
    pub matched_steward_columns: Vec<String>,
    pub matched_lock_columns: Vec<String>,
    pub read_only: bool,
    pub active_modes: Vec<Mode>,
    pub guarded_rules: Vec<GuardedModeRule>,
    pub rule_state_bindings: Vec<GuardedRuleStateBinding>,
    /// The single authoritative `bf16` bisimulation receipt (flattened on the wire so every
    /// pre-existing flat key — `min_positive_gate_pre_silu`, `decoded_mode_matches`, … — survives).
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

/// Inspect schema invariants (`has_steward_col`, `has_lock_col`) from an optional database
/// target and specialize [`canonical_pocket_regime_dsl`].
pub fn specialize_regime_for_compile_target(
    db: Option<&Path>,
    mutability: SessionMutability,
) -> Result<Vec<Mode>> {
    let summary = specialize_regime_and_columns_for_compile_target(db, None, mutability)?;
    Ok(summary.active_modes)
}

pub fn specialize_regime_and_columns_for_compile_target(
    db: Option<&Path>,
    regime_json: Option<&Path>,
    mutability: SessionMutability,
) -> Result<SpecializedRegimeSummary> {
    specialize_regime_and_columns_with_governance(
        db,
        regime_json,
        mutability,
        &SchemaGovernanceColumns::default(),
    )
}

pub fn specialize_regime_and_columns_with_governance(
    db: Option<&Path>,
    regime_json: Option<&Path>,
    mutability: SessionMutability,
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
    let is_schema_disclosed = if let Some(db_path) = db {
        let raw_db = db_path.to_string_lossy();
        let target = portia_sql::DbTarget::parse(&raw_db)
            .map_err(|e| crate::mcp_cmd::workspace::scrub_secret_from_error(e, &raw_db))?;
        if let portia_sql::DbTarget::SqliteFile(ref p) = target {
            if !p.exists() {
                anyhow::bail!("SQLite database file not found: {:?}", p);
            }
            if !p.is_file() {
                anyhow::bail!("SQLite database path is not a regular file: {:?}", p);
            }
        }
        let backend = portia_sql::SqlxMultiDbBackend::open_with_mode(target, true)
            .map_err(|e| crate::mcp_cmd::workspace::scrub_secret_from_error(e, &raw_db))?;
        let tables = backend
            .discover_schemas_metadata()
            .map_err(|e| crate::mcp_cmd::workspace::scrub_secret_from_error(e, &raw_db))?;
        for t in &tables {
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

    let has_steward_col = if db.is_some() && !governance.steward_columns.is_empty() {
        !matched_steward_columns.is_empty()
    } else {
        true
    };
    let has_lock_col = if db.is_some() && !governance.lock_columns.is_empty() {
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
pub fn compile_cartridge_command(input_json: &Path, out_json: &Path) -> Result<WireCartridgeManifestJson> {
    let (cartridge, _) = compile_cartridge_for_target(
        input_json, None, None, SessionMutability::ReadWrite, TargetReadoutPolicy::ProductionCheckpointOnly, out_json,
    )?;
    Ok(cartridge)
}

/// Unified `portia-cli compile` entry point returning both the verified
/// [`WireCartridgeManifestJson`] and [`CompileProvenanceReceipt`].
pub fn compile_cartridge_for_target(
    input_json: &Path,
    db: Option<&Path>,
    regime_json: Option<&Path>,
    mutability: SessionMutability,
    target_policy: TargetReadoutPolicy,
    out_json: &Path,
) -> Result<(WireCartridgeManifestJson, CompileProvenanceReceipt)> {
    compile_cartridge_for_target_with_governance(
        input_json, db, regime_json, mutability, &SchemaGovernanceColumns::default(), target_policy, out_json,
    )
}

pub fn compile_cartridge_for_target_with_governance(
    input_json: &Path,
    db: Option<&Path>,
    regime_json: Option<&Path>,
    mutability: SessionMutability,
    governance: &SchemaGovernanceColumns,
    target_policy: TargetReadoutPolicy,
    out_json: &Path,
) -> Result<(WireCartridgeManifestJson, CompileProvenanceReceipt)> {
    crate::compile_v2::compile_cartridge_v2_with_governance(
        input_json, db, regime_json, mutability, governance, target_policy, out_json,
    )
}
