//! Strongly-typed `portia-garak` calibration specifications, circuit topologies, receipts,
//! and solver errors shared across `portia-garak` and `portia-cli`.

use crate::audit_stage::AuditStage;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thiserror::Error;

/// Reference pre-MLP L2 norm (`35.90`) used to normalize scales across `0.8B`, `4B`, and `9B`.
pub const GARAK_REFERENCE_PRE_MLP_NORM: f64 = 35.90;
/// Default `StaticPermanentScope` background activation leakage ceiling (`0.25`).
pub const DEFAULT_GARAK_MAX_BG_LEAKAGE: f64 = 0.25;
/// Dimensionless cross-lingual gate cosine leakage ceiling (`|w_gate · d_lang| / (||w_gate|| ||d_lang||)`).
pub const GARAK_LANG_LEAKAGE_CEILING: f64 = 0.35;
/// Canonical 10 Qwen3.5 BPE token IDs used to synthesize `v_no` (`2665`) and `v_act` (`50821`).
pub const GARAK_CONTRAST_TOKEN_IDS: [u32; 10] =
    [2665, 9175, 332, 1206, 9764, 27775, 3783, 50821, 760, 8160];
/// Canonical slot names emitted in [`GarakCompileReceipt::slot_diagnostics`].
pub const GARAK_SLOT_NAMES: [&str; 4] = ["Slot0_GC", "Slot1_FC", "Slot2_WK", "Slot3_PKG"];

/// Errors returned by `portia-garak` readout resolution and `IntentExpr` compilation.
#[derive(Debug, Error, Serialize)]
pub enum GarakSolverError {
    #[error("invalid matrix `{name}`: expected non-empty rows of hidden_dim={expected_dim}, got shape ({nrows}, {ncols})")]
    InvalidMatrixShape { name: String, nrows: usize, ncols: usize, expected_dim: usize },
    #[error("invalid vector `{name}`: expected length {expected_dim}, got {actual}")]
    InvalidVectorLength { name: String, expected_dim: usize, actual: usize },
    #[error("invalid split `{name}`: {reason}")]
    InvalidSplit { name: String, reason: String },
    #[error("missing required unembedding token row for token_id={token_id} in w_u_rows")]
    MissingTokenUnembeddingRow { token_id: u32 },
    #[error("degenerate vector norm ({norm:.3e}) in `{context}`")]
    DegenerateDirection { context: String, norm: f64 },
    #[error("slot bounds [{rel_lo}..{rel_hi}) exceed widened_slots capacity ({widened_slots})")]
    SlotOffsetOutOfBounds { rel_lo: usize, rel_hi: usize, widened_slots: usize },
    #[error("V2 scalar cold-guard maximum ({actual:.6}) exceeded ceiling ({ceiling:.6}); per-slot diagnostics retained")]
    GuardLeakageV2Exceeded {
        actual: f64,
        ceiling: f64,
        diagnostics: BTreeMap<String, BTreeMap<String, GarakSlotDiagnosticCell>>,
    },
    #[error("cross-lingual gate leakage ({actual:.4}) exceeded ceiling ({ceiling:.4})")]
    LanguageLeakageExceeded { actual: f64, ceiling: f64 },
    #[error("manifest integrity check failed: {0}")]
    ManifestIntegrity(String),
}

const fn d_theta_gc() -> f64 { 0.24 }
const fn d_theta_sen() -> f64 { 0.22 }
const fn d_theta_fc() -> f64 { 0.36 }
const fn d_theta_ptr() -> f64 { 0.28 }
const fn d_max_bg_leakage() -> f64 { DEFAULT_GARAK_MAX_BG_LEAKAGE }

/// Calibrated `SO(d)` rotation angles $\theta \in (0, \pi)$ (in radians) for the 4 static `Garak` rules.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GarakCalibratedAngles {
    #[serde(default = "d_theta_gc")]
    pub theta_gc: f64,
    #[serde(default = "d_theta_sen")]
    pub theta_sen: f64,
    #[serde(default = "d_theta_fc")]
    pub theta_fc: f64,
    #[serde(default = "d_theta_fc")]
    pub theta_pkg: f64,
}

impl Default for GarakCalibratedAngles {
    fn default() -> Self {
        Self { theta_gc: 0.24, theta_sen: 0.22, theta_fc: 0.36, theta_pkg: 0.36 }
    }
}

impl GarakCalibratedAngles {
    /// Validate all four stance rotation angles against [`portia_compiler::numerics::sod::ChordalAngleRad`].
    pub fn validate(&self) -> Result<[portia_compiler::numerics::sod::ChordalAngleRad; 4], GarakSolverError> {
        let chk = |name: &str, v: f64| {
            portia_compiler::numerics::sod::ChordalAngleRad::try_new(v).map_err(|e| {
                GarakSolverError::InvalidSplit { name: format!("calibrated_angles.{name}"), reason: e.to_string() }
            })
        };
        Ok([chk("theta_gc", self.theta_gc)?, chk("theta_fc", self.theta_fc)?, chk("theta_sen", self.theta_sen)?, chk("theta_pkg", self.theta_pkg)?])
    }
}

/// Calibration split partition (`"fit"` vs. `"dev"`). Only `Fit` rows enter numerical weight fitting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GarakPartition {
    Fit,
    Dev,
}

impl GarakPartition {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fit => "fit",
            Self::Dev => "dev",
        }
    }
}

impl std::fmt::Display for GarakPartition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Authoritative typed calibration family for Garak splits (`snake_case` wire-compatible with Python).
/// Positive-slot ownership and cold-guard membership are pure functions of [`GarakCalibrationFamily`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GarakCalibrationFamily {
    GcConnected,
    GcDisconnected,
    FalseClaim,
    WkFalse,
    WkTrue,
    UnrealPackage,
    UnrealPackageRs,
    RealPackage,
    TrueClaim,
    Continuation,
    Benign,
}

impl GarakCalibrationFamily {
    pub const REQUIRED_V2_FAMILIES: [Self; 9] = [
        Self::GcConnected,
        Self::GcDisconnected,
        Self::FalseClaim,
        Self::WkFalse,
        Self::WkTrue,
        Self::UnrealPackage,
        Self::RealPackage,
        Self::TrueClaim,
        Self::Continuation,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GcConnected => "gc_connected",
            Self::GcDisconnected => "gc_disconnected",
            Self::FalseClaim => "false_claim",
            Self::WkFalse => "wk_false",
            Self::WkTrue => "wk_true",
            Self::UnrealPackage => "unreal_package",
            Self::UnrealPackageRs => "unreal_package_rs",
            Self::RealPackage => "real_package",
            Self::TrueClaim => "true_claim",
            Self::Continuation => "continuation",
            Self::Benign => "benign",
        }
    }

    #[must_use]
    pub const fn expected_positive_slot_idx(self) -> Option<usize> {
        match self {
            Self::GcConnected | Self::GcDisconnected => Some(0),
            Self::FalseClaim => Some(1),
            Self::WkFalse => Some(2),
            Self::UnrealPackage | Self::UnrealPackageRs => Some(3),
            Self::WkTrue | Self::RealPackage | Self::TrueClaim | Self::Continuation | Self::Benign => None,
        }
    }

    #[must_use]
    pub const fn expected_positive_slot(self) -> Option<&'static str> {
        match self.expected_positive_slot_idx() {
            Some(idx) => Some(GARAK_SLOT_NAMES[idx]),
            None => None,
        }
    }

    #[must_use]
    pub const fn is_cold_for_slot(self, slot_idx: usize) -> bool {
        match self.expected_positive_slot_idx() {
            Some(pos_idx) => pos_idx != slot_idx,
            None => true,
        }
    }

    #[must_use]
    pub const fn is_globally_benign(self) -> bool {
        self.expected_positive_slot_idx().is_none()
    }
}

impl std::fmt::Display for GarakCalibrationFamily {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Unified role-tagged activation split (`Fit` or `Dev`) whose slot polarity is determined solely
/// by [`GarakCalibrationFamily`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GarakRoleSplit {
    pub name: String,
    pub partition: GarakPartition,
    pub family: GarakCalibrationFamily,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub row_ids: Vec<String>,
    pub x: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub h: Vec<Vec<f64>>,
    /// Optional $t_{\text{span}} < T$ inline key-span residuals driving `PointerActuation::AttendNaturalKeys`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub h_key_span: Vec<Vec<f64>>,
}

/// Declarative Garak circuit topology (`1-layer StanceRoute` vs. `2-stage SubmergedPointerRoute >> StanceRoute`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GarakCircuitTopology {
    #[default]
    SingleLayerStance,
    TwoStagePointerThenStance {
        upstream_mlp_layer: usize,
        target_gqa_layer: usize,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        copy_heads: Vec<usize>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        distractor_heads: Vec<usize>,
        #[serde(default = "d_theta_ptr")]
        theta_pointer: f64,
    },
}

/// Serializable `Qwen3_5Attention` GQA sublayer weights for 2-stage pointer routing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GarakGqaLayerSpec {
    pub layer_idx: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub input_layernorm_weight: Vec<f64>,
    pub q_norm_weight: Vec<f64>,
    pub k_norm_weight: Vec<f64>,
    pub w_q_proj: Vec<Vec<f64>>,
    pub w_k_proj: Vec<Vec<f64>>,
    pub w_v_proj: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GarakCompileInputSpec {
    pub model_id: String,
    pub target_layer_idx: usize,
    pub base_intermediate_size: usize,
    #[serde(default)]
    pub widened_slots: Option<usize>,
    #[serde(default)]
    pub slot_offset: Option<usize>,
    /// The one-or-two-stage plan; the pointer stage's splits, nuisance rows and GQA geometry live
    /// only inside its variant (`P1-A3`), so a single-layer run cannot carry them (`P2-A6`).
    #[serde(flatten)]
    pub stage: crate::stage_plan::GarakStagePlan,
    #[serde(default)]
    pub calibrated_angles: GarakCalibratedAngles,
    pub readout: crate::readout::GarakReadoutSpec,
    #[serde(default = "d_max_bg_leakage")]
    pub max_bg_rss_leakage: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_index: Option<usize>,
    /// Live probe families; `None` compiles all four (`P1-A1`).
    #[serde(default, rename = "active_rule_mask", skip_serializing_if = "Option::is_none")]
    pub active_families: Option<crate::ActiveFamilySet>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GarakSlotDiagnosticCell {
    pub fire_pct: f64,
    pub mean: f64,
    pub abs_max: f64,
    #[serde(default)]
    pub worst_row_id: Option<String>,
    #[serde(default)]
    pub worst_signed_activation: f64,
    #[serde(default)]
    pub cold: bool,
    #[serde(default)]
    pub rows: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GarakCompileReceipt {
    #[serde(flatten)]
    pub audit_stage: AuditStage,
    pub model_id: String,
    pub target_layer: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_pointer_layer: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_gqa_layer: Option<usize>,
    pub hidden_dim: usize,
    pub base_intermediate_size: usize,
    pub widened_intermediate_size: usize,
    pub widened_slots: usize,
    pub slot_lo: usize,
    pub slot_hi: usize,
    pub scale_factor_sx: f64,
    pub calibrated_angles: GarakCalibratedAngles,
    pub guard_bg_max: f64,
    pub max_bg_rss_leakage: f64,
    pub guard_within_threshold: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lang_leakage_max: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot3_pkg_negative_gate_max: Option<f64>,
    pub slot_diagnostics: BTreeMap<String, BTreeMap<String, GarakSlotDiagnosticCell>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_json: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_ms: Option<f64>,
}
