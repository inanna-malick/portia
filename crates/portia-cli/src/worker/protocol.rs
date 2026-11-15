//! JSON-over-stdio wire protocol (`WorkerRequest`, `WorkerResponse`, `CaptureBoundary`) and
//! `<tool_response>` observation wire formatting (`format_observation_wire_chunk`).

pub use super::wire_obs::{
    format_driver_observation_for_worker, format_live_schema_summary,
    format_observation_wire_chunk, truncate_wire_cell_value, ObservationWireChunk,
    MAX_WIRE_CELL_CHARS, MAX_WIRE_OBSERVATION_ROWS, MAX_WIRE_PROBE_ROWS,
};

use crate::model_identity::RuntimeProvenance;
use anyhow::{bail, Context, Result};
use portia_core::relay::{BankResolutionPolicy, RelayPhase};
use portia_core::{CartridgeBank, LotlNormalizedWireChunk, PenOwner};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// Return `true` when `cartridge` explicitly requests un-augmented `Base` trunk weights (`"none"`).
pub fn is_unpatched_base_cartridge_sentinel(cartridge: &Path) -> bool {
    cartridge
        .to_str()
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("none"))
}

/// Explicit cartridge selection policy (`|Type| == |ValidStates|`: distinguishes `--cartridge none`
/// unpatched trunk, auto-resolved default model cartridge, and explicit manifest paths).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CartridgeSelection {
    UnpatchedBase,
    DefaultForModel,
    ExplicitManifest(PathBuf),
}

impl CartridgeSelection {
    #[must_use]
    pub fn from_optional_path(cartridge: Option<&Path>) -> Self {
        match cartridge {
            None => Self::DefaultForModel,
            Some(p) if is_unpatched_base_cartridge_sentinel(p) => Self::UnpatchedBase,
            Some(p) => Self::ExplicitManifest(p.to_path_buf()),
        }
    }

    #[must_use]
    pub fn from_optional_str(raw: Option<&str>) -> Self {
        match raw.map(str::trim).filter(|s| !s.is_empty()) {
            None => Self::DefaultForModel,
            Some(s) => Self::from_optional_path(Some(Path::new(s))),
        }
    }

    #[must_use]
    pub fn as_optional_path(&self) -> Option<&Path> {
        match self {
            Self::DefaultForModel => None,
            Self::UnpatchedBase => Some(Path::new("none")),
            Self::ExplicitManifest(p) => Some(p.as_path()),
        }
    }

    #[must_use]
    pub const fn is_unpatched_base(&self) -> bool {
        matches!(self, Self::UnpatchedBase)
    }
}

/// Runtime cartridge mount state (`|Type| == |ValidStates|`: distinguishes `--cartridge none`
/// unpatched trunk from manifest/worker-reported [`CartridgeBank`] sets).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MountedCartridgeState {
    /// `--cartridge none`: zero widened MLP slots mounted; every bank resolves to `CartridgeBank::Base`.
    UnpatchedBaseTrunk,
    /// `--worker-cmd` custom shell worker without a manifest handshake: forwards all requested banks.
    ShellWorkerAllBanks,
    /// Cartridge manifest or worker handshake with parsed dynamic [`CartridgeBank`] keys
    /// (empty when only `permanent_static` slots or no dynamic banks are mounted).
    LoadedManifest {
        available_banks: BTreeSet<CartridgeBank>,
    },
}

impl MountedCartridgeState {
    #[must_use]
    pub const fn is_unpatched_base_trunk(&self) -> bool {
        matches!(self, Self::UnpatchedBaseTrunk)
    }

    #[must_use]
    pub fn has_manifest_bank(&self, bank: CartridgeBank) -> bool {
        match self {
            Self::UnpatchedBaseTrunk => false,
            Self::ShellWorkerAllBanks => true,
            Self::LoadedManifest { available_banks } => available_banks.contains(&bank),
        }
    }

    #[must_use]
    pub fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        match self {
            Self::UnpatchedBaseTrunk => BankResolutionPolicy::UnpatchedBaseTrunk,
            Self::ShellWorkerAllBanks => BankResolutionPolicy::AllRequestedMounted,
            Self::LoadedManifest { available_banks } => {
                BankResolutionPolicy::ManifestMounted(available_banks.clone())
            }
        }
    }

    #[must_use]
    pub const fn widened_slots(&self, scale_default: usize) -> usize {
        match self {
            Self::UnpatchedBaseTrunk => 0,
            Self::ShellWorkerAllBanks | Self::LoadedManifest { .. } => scale_default,
        }
    }
}

/// Canonical serde default for `mean_natural_token_norm` shared between worker RPC payloads
/// and compiler weight-geometry input specs.
pub const DEFAULT_MEAN_NATURAL_TOKEN_NORM: f64 = 1.0;

pub(crate) const fn default_mean_natural_token_norm() -> f64 {
    DEFAULT_MEAN_NATURAL_TOKEN_NORM
}

/// Validate an explicitly supplied `--cartridge` JSON path before spawning the worker so missing,
/// unreadable, or malformed JSON files fail immediately instead of silently running unpatched.
pub fn validate_explicit_cartridge_path(cartridge: &Path) -> Result<()> {
    if is_unpatched_base_cartridge_sentinel(cartridge) {
        return Ok(());
    }
    if !cartridge.exists() {
        bail!("Explicit cartridge file not found: {:?}", cartridge);
    }
    if !cartridge.is_file() {
        bail!(
            "Explicit cartridge path is not a regular file: {:?}",
            cartridge
        );
    }
    let raw = std::fs::read_to_string(cartridge)
        .with_context(|| format!("Failed to read explicit cartridge file {:?}", cartridge))?;
    portia_compiler::wire::WireCartridgeManifestJson::from_json_str(&raw).with_context(|| {
        format!(
            "Explicit cartridge file {:?} failed WireCartridgeManifestJson schema validation",
            cartridge
        )
    })?;
    Ok(())
}

/// JSON-over-stdio request sent from `portia-cli` to the thin PyTorch Qwen3.5 worker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum WorkerRequest {
    RuntimeMetadata,
    /// Reset the worker's incremental hybrid 18-DeltaNet + 6-GQA `past_key_values` cache.
    ResetSession,
    /// Reset per-task execution state (`db_observations_seen`, `last_tool_response_json`,
    /// `last_observed_row`, `write_applied_in_session`) at the start of a follow-up user prompt
    /// in a multi-task REPL or TUI session while preserving `past_key_values`.
    BeginTask,
    /// Mount `bank` (`Base`, `OrientTrunk`, or `ModePayload(mode)`) and consume `text` into the
    /// hybrid 18-DeltaNet + 6-GQA cache (`use_cache = True`).
    Prefill {
        bank: CartridgeBank,
        pen: PenOwner,
        text: LotlNormalizedWireChunk,
        #[serde(default)]
        reset_kv: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        capture_layer: Option<usize>,
    },
    /// Sample 1 token from `last_logits` under `bank` and `grammar_spec` without advancing
    /// `past_key_values` yet (Phase 1 of the two-phase `Sample -> Plan -> Consume` handoff).
    SampleToken {
        bank: CartridgeBank,
        pen: PenOwner,
        phase: RelayPhase,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        allowed_token_ids: Option<Vec<u32>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        grammar_spec: Option<portia_core::GrammarCartridgeSpec>,
    },
    /// Mount `bank` (`planned.consume_bank`, e.g. `CartridgeBank::Base` on closing `</sql>` /
    /// `</to_user>`) and forward `token_id` into `past_key_values` (Phase 2 of two-phase handoff).
    ConsumeToken {
        bank: CartridgeBank,
        pen: PenOwner,
        token_id: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        capture_layer: Option<usize>,
    },
    /// Extract weight-space geometry (`norm_weight`, `named_token_unembeddings`, `downstream_mlp_anti_echo`,
    /// `base_intermediate_size`, etc.) directly from the loaded trunk weights.
    ExtractCompilerWeightGeometry {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_layer: Option<usize>,
        #[serde(default)]
        token_ids: Vec<u32>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        qk_attn_layers: Vec<usize>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        deltanet_layers: Vec<usize>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        protected_token_ids: Vec<u32>,
        #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
        qk_head_partitions: serde_json::Map<String, serde_json::Value>,
    },
    CapturePayloadActivations {
        wire_prefix: String,
        payload: String,
        closing_tag: String,
        target_layer: usize,
    },
    /// Capture `(pre_mlp, residual)` at `<|im_start|>assistant\n<think>\n[MODE:` on `target_layer`,
    /// force `" <ORACLE_MODE>]\nPlan:"`, and generate genuine on-policy `Plan:` tokens under `Base`.
    CaptureAndGenerateOnPolicyPlan {
        wire_prefix: String,
        /// Canonical `[MODE: …]` label (`"PROBE"`, `"RESULT"`, …) — a string on the JSON edge only.
        oracle_mode: portia_core::WireModeLabel,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_layer: Option<usize>,
        max_plan_tokens: usize,
    },
}

/// Payload returned by `extract_compiler_weight_geometry` (`"status": "weight_geometry"`), boxed
/// inside [`WorkerResponse::WeightGeometry`] so per-token RPC variants keep a small stack footprint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkerWeightGeometryPayload {
    #[serde(default)]
    pub target_layer: Option<usize>,
    #[serde(default)]
    pub num_hidden_layers: Option<usize>,
    pub base_intermediate_size: usize,
    #[serde(default)]
    pub vocab_top_k_eigvecs: Vec<Vec<f64>>,
    #[serde(default)]
    pub protected_sql_embeddings: Vec<Vec<f64>>,
    #[serde(alias = "final_norm_weight", alias = "model_norm_weight")]
    pub norm_weight: Vec<f64>,
    #[serde(default = "default_mean_natural_token_norm")]
    pub mean_natural_token_norm: f64,
    #[serde(default, with = "portia_compiler::wire_layer::keyed_by_layer")]
    pub qk_layer_vectors: portia_compiler::wire_layer::LayerMap<crate::compile::QkLayerVectorsSpec>,
    #[serde(default, with = "portia_compiler::wire_layer::keyed_by_layer")]
    pub deltanet_layer_weights:
        portia_compiler::wire_layer::LayerMap<crate::compile::DeltaNetLayerWeightSpec>,
    #[serde(default)]
    pub named_token_unembeddings: BTreeMap<String, Vec<f64>>,
    #[serde(default)]
    pub downstream_mlp_anti_echo: Option<crate::compile::DownstreamMlpAntiEchoSpec>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActivationState {
    pub pre_mlp: Vec<f64>,
    pub residual: Vec<f64>,
}

pub type OnPolicyCaptureWithBackground = (Vec<f64>, Vec<f64>, String, Vec<ActivationState>);

/// Strongly-typed activation capture boundary tag (`"router_decision"`, `"router_background"`,
/// `"opener"`, `"field"`, `"value"`, `"background"`, `"close_0"`, `"close_1"`, ...).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CaptureBoundary {
    RouterDecision,
    RouterBackground,
    Opener,
    Field,
    Value,
    Background,
    CloseTag { subtoken_index: usize },
}

impl CaptureBoundary {
    #[must_use]
    pub fn as_wire_str(&self) -> std::borrow::Cow<'static, str> {
        match self {
            Self::RouterDecision => std::borrow::Cow::Borrowed("router_decision"),
            Self::RouterBackground => std::borrow::Cow::Borrowed("router_background"),
            Self::Opener => std::borrow::Cow::Borrowed("opener"),
            Self::Field => std::borrow::Cow::Borrowed("field"),
            Self::Value => std::borrow::Cow::Borrowed("value"),
            Self::Background => std::borrow::Cow::Borrowed("background"),
            Self::CloseTag { subtoken_index: 0 } => std::borrow::Cow::Borrowed("close_0"),
            Self::CloseTag { subtoken_index } => {
                std::borrow::Cow::Owned(format!("close_{subtoken_index}"))
            }
        }
    }

    pub fn from_wire_str(raw: &str) -> Option<Self> {
        match raw.trim() {
            "router_decision" => Some(Self::RouterDecision),
            "router_background" => Some(Self::RouterBackground),
            "opener" => Some(Self::Opener),
            "field" => Some(Self::Field),
            "value" => Some(Self::Value),
            "background" => Some(Self::Background),
            other => {
                let idx = other.strip_prefix("close_")?.parse::<usize>().ok()?;
                Some(Self::CloseTag {
                    subtoken_index: idx,
                })
            }
        }
    }
}

impl std::fmt::Display for CaptureBoundary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.as_wire_str())
    }
}

impl Serialize for CaptureBoundary {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.as_wire_str())
    }
}

impl<'de> Deserialize<'de> for CaptureBoundary {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Self::from_wire_str(&raw).ok_or_else(|| {
            serde::de::Error::custom(format!("unknown CaptureBoundary wire tag {raw:?}"))
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PayloadActivationRow {
    pub boundary: CaptureBoundary,
    pub pre_mlp: Vec<f64>,
    pub residual: Vec<f64>,
    pub target_token_id: u32,
    pub competitor_token_id: u32,
}

mod available_banks_wire_serde {
    use portia_core::CartridgeBank;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::collections::BTreeSet;

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum WireOrEnumBank {
        WireKey(String),
        EnumForm(CartridgeBank),
    }

    pub fn serialize<S: Serializer>(
        banks: &BTreeSet<CartridgeBank>,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        let keys: Vec<&'static str> = banks.iter().map(|b| b.wire_key()).collect();
        keys.serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<BTreeSet<CartridgeBank>, D::Error> {
        let raw_items = Vec::<WireOrEnumBank>::deserialize(deserializer)?;
        let mut out = BTreeSet::new();
        for item in raw_items {
            match item {
                WireOrEnumBank::WireKey(raw) => {
                    let bank = CartridgeBank::from_wire_key(&raw).ok_or_else(|| {
                        serde::de::Error::custom(format!(
                            "unknown CartridgeBank wire key in available_banks: {raw:?}"
                        ))
                    })?;
                    if bank != CartridgeBank::Base {
                        out.insert(bank);
                    }
                }
                WireOrEnumBank::EnumForm(bank) => {
                    if bank != CartridgeBank::Base {
                        out.insert(bank);
                    }
                }
            }
        }
        Ok(out)
    }
}

/// JSON-over-stdio response returned by the PyTorch Qwen3.5 worker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum WorkerResponse {
    RuntimeMetadata {
        provenance: RuntimeProvenance,
        #[serde(
            default,
            skip_serializing_if = "BTreeSet::is_empty",
            with = "available_banks_wire_serde"
        )]
        available_banks: BTreeSet<CartridgeBank>,
    },
    Prefilled {
        token_ids: Vec<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        captured_pre_mlp: Option<Vec<f32>>,
    },
    SampledToken {
        token_id: u32,
        token_piece: String,
        #[serde(default)]
        token_ids: Vec<u32>,
    },
    ConsumedToken {
        #[serde(default)]
        token_ids: Vec<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        captured_pre_mlp: Option<Vec<f32>>,
    },
    WeightGeometry(Box<WorkerWeightGeometryPayload>),
    PayloadActivations {
        rows: Vec<PayloadActivationRow>,
    },
    OnPolicyPlanCaptured {
        target_layer: usize,
        pre_mlp: Vec<f64>,
        residual: Vec<f64>,
        generated_plan_line: String,
        #[serde(default)]
        router_background: Vec<ActivationState>,
    },
    Error {
        message: String,
    },
    UnknownOp {
        op: String,
    },
}
