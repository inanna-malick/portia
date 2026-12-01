//! Closed 6-Organ Garak Recipe Algebra (`a..g`, `f>>c`, `g>>f`, `g>>f>>c`, `b>>f>>c`),
//! Downstream MLP / DeltaNet Geometry Specs, & Unified Recipe Compile Receipts (`organ_recipe`).

use crate::sham_c1::{GarakShamC1Audit, GarakSlotReplayMeta};
use crate::specs::{
    GarakCalibratedAngles, GarakCompileInputSpec, GarakSlotDiagnosticCell, GarakSolverError,
};
use portia_compiler::wire::WireCartridgeManifestJson;
use serde::de::{self, Deserializer};
use serde::{Deserialize, Serialize, Serializer};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;

/// Closed enumeration of every single-organ and Kleisli/Lie-coalesced Garak surgery recipe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GarakOrganRecipe {
    /// Anti-echo-projected `ResidualRotation` (`L* -> MLP[L* + 1]` chordal-secant nullspace).
    AntiEchoStance,
    /// `EpistemicBus` (`4`-axis biorthogonal `EpistemicStamp` + `EpistemicRead` at `L_ptr -> GQA[L_gqa]`).
    EpistemicBus,
    /// `ReflexGateClamp` (`Gold=No` vs `Gold=Yes` sign-fixed cotangent clamp at `L* -> MLP[L* + 1]`).
    ReflexClamp,
    /// `DeltaNetControl::DecayScrub` (`L_up -> DeltaNet[L_dn]`).
    DeltaNetDecayScrub,
    /// `DeltaNetControl::WriteShield` (`L_up -> DeltaNet[L_dn]`).
    DeltaNetWriteShield,
    /// `ResidualRotation` (`4` coupled 2-slot `SO(d)` epistemic diodes at `L*`).
    ResidualRotation,
    /// `AttendNaturalKeys` (`4` per-KV-fiber `SO(d)` pointer-reader diodes at `L_ptr -> GQA[L_gqa]`).
    AttendNaturalKeys,
    /// Same-layer $\mathfrak{so}(d)$-coalesced `ResidualRotation + ReflexGateClamp` (`8` slots at `L*`).
    StanceAndClamp,
    /// Two-stage Kleisli `AttendNaturalKeys >> ResidualRotation` (`L_ptr`, `L*`).
    PointerThenStance,
    /// Two-stage Kleisli `AttendNaturalKeys >> Coalesced(ResidualRotation + ReflexGateClamp)`.
    PointerThenStanceAndClamp,
    /// Two-stage Kleisli `EpistemicBus >> Coalesced(ResidualRotation + ReflexGateClamp)`.
    BusThenStanceAndClamp,
}

impl GarakOrganRecipe {
    pub const ALL: [Self; 11] = [
        Self::AntiEchoStance,
        Self::EpistemicBus,
        Self::ReflexClamp,
        Self::DeltaNetDecayScrub,
        Self::DeltaNetWriteShield,
        Self::ResidualRotation,
        Self::AttendNaturalKeys,
        Self::StanceAndClamp,
        Self::PointerThenStance,
        Self::PointerThenStanceAndClamp,
        Self::BusThenStanceAndClamp,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AntiEchoStance => "a",
            Self::EpistemicBus => "b",
            Self::ReflexClamp => "c",
            Self::DeltaNetDecayScrub => "d",
            Self::DeltaNetWriteShield => "e",
            Self::ResidualRotation => "f",
            Self::AttendNaturalKeys => "g",
            Self::StanceAndClamp => "f>>c",
            Self::PointerThenStance => "g>>f",
            Self::PointerThenStanceAndClamp => "g>>f>>c",
            Self::BusThenStanceAndClamp => "b>>f>>c",
        }
    }

    #[must_use]
    pub const fn needs_upstream_gqa(self) -> bool {
        matches!(
            self,
            Self::EpistemicBus
                | Self::AttendNaturalKeys
                | Self::PointerThenStance
                | Self::PointerThenStanceAndClamp
                | Self::BusThenStanceAndClamp
        )
    }

    #[must_use]
    pub const fn needs_downstream_mlp(self) -> bool {
        matches!(
            self,
            Self::AntiEchoStance
                | Self::ReflexClamp
                | Self::StanceAndClamp
                | Self::PointerThenStanceAndClamp
                | Self::BusThenStanceAndClamp
        )
    }

    #[must_use]
    pub const fn needs_deltanet(self) -> bool {
        matches!(self, Self::DeltaNetDecayScrub | Self::DeltaNetWriteShield)
    }
}

impl fmt::Display for GarakOrganRecipe {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for GarakOrganRecipe {
    type Err = GarakSolverError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let cleaned: String = raw
            .chars()
            .filter(|c| !c.is_whitespace())
            .flat_map(char::to_lowercase)
            .collect();
        match cleaned.as_str() {
            "a" | "anti_echo" | "antiecho" | "anti_echo_stance" => Ok(Self::AntiEchoStance),
            "b" | "bus" | "epistemic_bus" | "epistemicbus" => Ok(Self::EpistemicBus),
            "c" | "clamp" | "reflex_clamp" | "reflexclamp" | "reflex_gate_clamp"
            | "reflexgateclamp" => Ok(Self::ReflexClamp),
            "d" | "decay_scrub" | "decayscrub" | "deltanet_scrub" => Ok(Self::DeltaNetDecayScrub),
            "e" | "write_shield" | "writeshield" | "deltanet_shield" => {
                Ok(Self::DeltaNetWriteShield)
            }
            "f" | "stance" | "residual_rotation" | "residualrotation" => Ok(Self::ResidualRotation),
            "g" | "pointer" | "attend_natural_keys" | "attendnaturalkeys" => {
                Ok(Self::AttendNaturalKeys)
            }
            "f>>c" | "fc" | "stance_and_clamp" => Ok(Self::StanceAndClamp),
            "g>>f" | "gf" | "pointer_then_stance" => Ok(Self::PointerThenStance),
            "g>>f>>c" | "gfc" | "pointer_then_stance_and_clamp" => {
                Ok(Self::PointerThenStanceAndClamp)
            }
            "b>>f>>c" | "bfc" | "bus_then_stance_and_clamp" => Ok(Self::BusThenStanceAndClamp),
            _ => Err(GarakSolverError::InvalidSplit {
                name: "recipe".into(),
                reason: format!(
                    "unknown GarakOrganRecipe {raw:?}; expected one of a, b, c, d, e, f, g, f>>c, g>>f, g>>f>>c, b>>f>>c"
                ),
            }),
        }
    }
}

impl Serialize for GarakOrganRecipe {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for GarakOrganRecipe {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Self::from_str(&raw).map_err(de::Error::custom)
    }
}

/// Serializable `L* + 1` downstream SwiGLU block weights for `ReflexGateClamp` (`c`) and `AntiEcho` (`a`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GarakDownstreamMlpSpec {
    pub layer_idx: usize,
    pub post_attn_norm_weight: Vec<f64>,
    pub w_gate: Vec<Vec<f64>>,
    pub w_up: Vec<Vec<f64>>,
    pub w_down: Vec<Vec<f64>>,
    #[serde(default)]
    pub rmsnorm_convention: portia_core::RmsNormWeightConvention,
}

/// Serializable `Qwen3_5GatedDeltaNet` gate-layer weights (or checkpoint layer target) for `DecayScrub` (`d`) and `WriteShield` (`e`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GarakDeltaNetLayerSpec {
    pub upstream_mlp_layer: usize,
    pub layer_idx: usize,
    #[serde(default)]
    pub num_heads: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub input_layernorm_weight: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub w_a_proj: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub w_b_proj: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub a_log: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dt_bias: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub w_z_head_means: Option<Vec<Vec<f64>>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub flush_heads: Vec<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lock_heads: Vec<usize>,
    #[serde(default = "default_theta_deltanet")]
    pub theta_deltanet: f64,
    #[serde(default)]
    pub rmsnorm_convention: portia_core::RmsNormWeightConvention,
}

const fn default_theta_deltanet() -> f64 {
    0.26
}

/// Unified Rust input spec for compiling any [`GarakOrganRecipe`] (and optional `sham_c1` companion).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GarakRecipeCompileSpec {
    pub recipe: GarakOrganRecipe,
    #[serde(flatten)]
    pub input: GarakCompileInputSpec,
    /// Local HuggingFace `.safetensors` snapshot directory for direct zero-JSON-ferry weight mmap.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_dir: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture_checkpoint: Option<portia_core::CheckpointCompatibilityKey>,
    /// Orthonormal top singular rows of `W_U * (1 + final_norm)` (`10x` priority in 1-ULP `bf16` polish).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub w_u_top_rows: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub downstream_mlp: Option<GarakDownstreamMlpSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deltanet_layer: Option<GarakDeltaNetLayerSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emit_sham_c1_json: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sham_seed: Option<u64>,
}

/// Certified Rust receipt emitted for any [`GarakOrganRecipe`] compilation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GarakRecipeCompileReceipt {
    pub recipe: GarakOrganRecipe,
    pub backend: String,
    pub model_id: String,
    pub target_layer_idx: usize,
    pub upstream_mlp_layer: Option<usize>,
    pub target_gqa_layer: Option<usize>,
    pub target_deltanet_layer: Option<usize>,
    pub mounted_layers: Vec<usize>,
    pub hidden_dim: usize,
    pub base_intermediate_size: usize,
    pub widened_slots: usize,
    pub active_rule_mask: [bool; 4],
    pub calibrated_angles: GarakCalibratedAngles,
    pub guard_bg_max: f64,
    pub max_bg_rss_leakage: f64,
    pub guard_within_threshold: bool,
    pub lang_leakage_max: Option<f64>,
    pub slot3_pkg_negative_gate_max: Option<f64>,
    pub slot_diagnostics: BTreeMap<String, BTreeMap<String, GarakSlotDiagnosticCell>>,
    pub organ_audits: BTreeMap<String, Value>,
    pub replay_slots: Vec<GarakSlotReplayMeta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sham_audit: Option<GarakShamC1Audit>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_json: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sham_out_json: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_ms: Option<f64>,
}

/// Full output bundle from [`crate::concolic::compile_garak_organ_recipe`].
#[derive(Debug, Clone)]
pub struct CompiledGarakRecipeOutput {
    pub manifest: WireCartridgeManifestJson,
    pub receipt: GarakRecipeCompileReceipt,
    pub sham_manifest: Option<WireCartridgeManifestJson>,
}
