//! Dumb-tensor JSON-over-stdio worker protocol (`WorkerRequest`, `WorkerResponse`),
//! multi-layer activation capture specs, and `WorkerTransport` trait.

pub use super::mount_state::RuntimeProvenance;

use anyhow::Result;
use portia_compiler::wire_layer::LayerMap;
use portia_core::relay::{BankResolutionPolicy, RelayPhase};
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, LotlNormalizedWireChunk, Mode,
    PenOwner,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Which tensor activations to capture at each requested transformer layer (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CaptureValues {
    #[default]
    PreMlpOnly,
    PreMlpAndResidual,
}

impl CaptureValues {
    #[must_use]
    pub const fn includes_residual(self) -> bool {
        matches!(self, Self::PreMlpAndResidual)
    }
}

/// Multi-layer activation capture specification attached to `Prefill` or `ConsumeToken`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaptureRequest {
    pub layers: Vec<usize>,
    pub values: CaptureValues,
}

impl CaptureRequest {
    #[must_use]
    pub const fn none() -> Self {
        Self {
            layers: Vec::new(),
            values: CaptureValues::PreMlpOnly,
        }
    }

    #[must_use]
    pub fn pre_mlp(layers: impl Into<Vec<usize>>) -> Self {
        Self {
            layers: layers.into(),
            values: CaptureValues::PreMlpOnly,
        }
    }

    #[must_use]
    pub fn pre_mlp_and_residual(layers: impl Into<Vec<usize>>) -> Self {
        Self {
            layers: layers.into(),
            values: CaptureValues::PreMlpAndResidual,
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

/// Per-layer captured activation vectors at the final token of a `Prefill` or `ConsumeToken` forward pass.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CapturedLayerState {
    pub pre_mlp: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual: Option<Vec<f64>>,
}

impl CapturedLayerState {
    #[must_use]
    pub fn pre_mlp_l2_norm(&self) -> f64 {
        self.pre_mlp.iter().map(|&v| v * v).sum::<f64>().sqrt()
    }
}

const fn is_false(b: &bool) -> bool {
    !*b
}

/// Dumb-tensor JSON-over-stdio request sent to `portia_qwen_stdio_worker.py`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum WorkerRequest {
    RuntimeMetadata,
    ResetSession,
    #[serde(rename = "begin_task", alias = "reset_task_state")]
    ResetTaskState,
    Prefill {
        bank: CartridgeBank,
        pen: PenOwner,
        text: LotlNormalizedWireChunk,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        token_batches: Vec<Vec<u32>>,
        #[serde(default)]
        reset_kv: bool,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        capture_layers: Vec<usize>,
        #[serde(default, skip_serializing_if = "is_false")]
        capture_residual: bool,
    },
    SampleToken {
        bank: CartridgeBank,
        pen: PenOwner,
        phase: RelayPhase,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        allowed_token_ids: Option<Vec<u32>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        grammar_spec: Option<GrammarCartridgeSpec>,
    },
    ConsumeToken {
        bank: CartridgeBank,
        pen: PenOwner,
        token_id: u32,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        capture_layers: Vec<usize>,
        #[serde(default, skip_serializing_if = "is_false")]
        capture_residual: bool,
    },
    CloneKvSlot {
        src_kv_slot: String,
        dst_kv_slot: String,
    },
    DropKvSlot {
        kv_slot: String,
    },
}

#[derive(Serialize)]
struct SlottedWorkerRequestWire<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    kv_slot: Option<&'a str>,
    #[serde(flatten)]
    request: &'a WorkerRequest,
}

impl WorkerRequest {
    /// Serialize this request as a single JSON line (without trailing `\n`), optionally binding
    /// `"kv_slot"` for multi-session KV/DeltaNet multiplexing on a shared trunk worker.
    pub fn to_wire_json_with_slot(&self, kv_slot: Option<&str>) -> serde_json::Result<String> {
        let bound_slot = match self {
            Self::RuntimeMetadata | Self::CloneKvSlot { .. } | Self::DropKvSlot { .. } => None,
            Self::ResetSession
            | Self::ResetTaskState
            | Self::Prefill { .. }
            | Self::SampleToken { .. }
            | Self::ConsumeToken { .. } => kv_slot.map(str::trim).filter(|s| !s.is_empty()),
        };
        serde_json::to_string(&SlottedWorkerRequestWire {
            kv_slot: bound_slot,
            request: self,
        })
    }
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

    pub fn serialize<S: Serializer>(banks: &BTreeSet<CartridgeBank>, s: S) -> Result<S::Ok, S::Error> {
        let keys: Vec<&'static str> = banks.iter().map(|b| b.wire_key()).collect();
        keys.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<BTreeSet<CartridgeBank>, D::Error> {
        let mut out = BTreeSet::new();
        for item in Vec::<WireOrEnumBank>::deserialize(d)? {
            let bank = match item {
                WireOrEnumBank::WireKey(raw) => CartridgeBank::from_wire_key(&raw).ok_or_else(|| {
                    serde::de::Error::custom(format!("unknown CartridgeBank wire key: {raw:?}"))
                })?,
                WireOrEnumBank::EnumForm(bank) => bank,
            };
            if bank != CartridgeBank::Base {
                out.insert(bank);
            }
        }
        Ok(out)
    }
}

/// Dumb-tensor JSON-over-stdio response returned by `portia_qwen_stdio_worker.py`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum WorkerResponse {
    RuntimeMetadata {
        provenance: RuntimeProvenance,
        #[serde(default, skip_serializing_if = "BTreeSet::is_empty", with = "available_banks_wire_serde")]
        available_banks: BTreeSet<CartridgeBank>,
    },
    Prefilled {
        token_ids: Vec<u32>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty", with = "portia_compiler::wire_layer::keyed_by_layer")]
        captured_layers: LayerMap<CapturedLayerState>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        captured_pre_mlp: Option<Vec<f32>>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        top_token_ids: Vec<u32>,
    },
    SampledToken {
        token_id: u32,
        token_piece: String,
        #[serde(default)]
        token_ids: Vec<u32>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        top_token_ids: Vec<u32>,
    },
    ConsumedToken {
        #[serde(default)]
        token_ids: Vec<u32>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty", with = "portia_compiler::wire_layer::keyed_by_layer")]
        captured_layers: LayerMap<CapturedLayerState>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        captured_pre_mlp: Option<Vec<f32>>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        top_token_ids: Vec<u32>,
    },
    KvSlotCloned {
        src_kv_slot: String,
        dst_kv_slot: String,
        #[serde(default)]
        existed: bool,
    },
    KvSlotDropped {
        kv_slot: String,
        #[serde(default)]
        existed: bool,
    },
    Error {
        message: String,
    },
    UnknownOp {
        op: String,
    },
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct PrefillOutcome {
    pub token_ids: Vec<u32>,
    pub captured_layers: LayerMap<CapturedLayerState>,
    pub top_token_ids: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SampledTokenOutcome {
    pub token_id: u32,
    pub token_piece: String,
    pub token_ids: Vec<u32>,
    pub top_token_ids: Vec<u32>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ConsumeTokenOutcome {
    pub token_ids: Vec<u32>,
    pub captured_layers: LayerMap<CapturedLayerState>,
    pub top_token_ids: Vec<u32>,
}

/// Transport abstraction implemented by [`crate::stdio_client::StdioQwenWorkerClient`] and
/// deterministic in-memory test transports.
pub trait WorkerTransport {
    fn bank_resolution_policy(&self) -> BankResolutionPolicy;
    fn manifest_mode_grammar(&self, _mode: Mode) -> Option<GrammarCartridgeSpec> {
        None
    }
    fn provenance(&self) -> RuntimeProvenance {
        RuntimeProvenance::default()
    }
    fn reset_session(&mut self) -> Result<()>;
    fn reset_task_state(&mut self) -> Result<()>;
    /// Select the active `kv_slot` on workers that support multi-slot KV/DeltaNet multiplexing.
    fn select_kv_slot(&mut self, _kv_slot: &str) {}
    /// Deep-clone `src_slot` into `dst_slot` with isolated KV/DeltaNet tensor storage.
    fn clone_kv_slot(&mut self, _src_slot: &str, _dst_slot: &str) -> Result<bool> {
        Ok(false)
    }
    /// Drop `kv_slot` and release its per-slot KV/DeltaNet cache tensors.
    fn drop_kv_slot(&mut self, _kv_slot: &str) -> Result<bool> {
        Ok(false)
    }
    fn prefill(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        chunk: LotlNormalizedWireChunk,
        kv_disposition: KvPrefillDisposition,
        capture: &CaptureRequest,
    ) -> Result<PrefillOutcome>;
    /// Prefill historical/framing context (`history` replay or `TURN_CLOSE_SUFFIX`) with capture
    /// strictly suppressed even when a session-level `default_capture` is armed on the client.
    fn prefill_untraced(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        chunk: LotlNormalizedWireChunk,
        kv_disposition: KvPrefillDisposition,
    ) -> Result<PrefillOutcome> {
        self.prefill(bank, pen, chunk, kv_disposition, &CaptureRequest::none())
    }
    /// Replay one model forward per inner batch, bypassing tokenization and capture.
    fn prefill_token_batches(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        _batches: &[Vec<u32>],
        _kv_disposition: KvPrefillDisposition,
    ) -> Result<()> {
        anyhow::bail!("worker does not support replaying recorded token IDs")
    }
    fn sample_token(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        phase: RelayPhase,
        allowed_token_ids: Option<Vec<u32>>,
        grammar_spec: Option<GrammarCartridgeSpec>,
    ) -> Result<SampledTokenOutcome>;
    fn consume_token(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        token_id: u32,
        capture: &CaptureRequest,
    ) -> Result<ConsumeTokenOutcome>;
}
