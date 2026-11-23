//! Dumb-tensor JSON-over-stdio worker protocol (`WorkerRequest`, `WorkerResponse`),
//! 1-RTT `Inkling` `GenerateSpan` / `ReplayFromSnapshot` / `CaptureVisit48Sidecar` extensions
//! (`ADR-01`, `ADR-06`, `ADR-08`, `ADR-10`), and `WorkerTransport` trait.

pub use super::mount_state::RuntimeProvenance;
pub use portia_core::coords::{CaptureValues, CapturedLayerState};

use crate::error::{Result, WorkerFatalError};
use portia_compiler::wire_layer::{LayerMap, SiteMap};
use portia_core::coords::{LoopSiteCoord, VisitStepIndex};
use portia_core::exo::{ReplaySuffixSpan, RoutedSpanBranch, SnapshotId, ThinkingSpanSpec};
use portia_core::relay::{BankResolutionPolicy, PenSpanRecord, RelayPhase};
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, LotlNormalizedWireChunk, Mode,
    PenOwner,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

/// Multi-layer and multi-loop-site activation capture specification attached to `Prefill`,
/// `ConsumeToken`, or `GenerateSpan` (`ADR-03`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaptureRequest {
    pub layers: Vec<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sites: Vec<LoopSiteCoord>,
    pub values: CaptureValues,
}

impl CaptureRequest {
    #[must_use]
    pub const fn none() -> Self {
        Self {
            layers: Vec::new(),
            sites: Vec::new(),
            values: CaptureValues::PreMlpOnly,
        }
    }

    #[must_use]
    pub fn pre_mlp(layers: impl Into<Vec<usize>>) -> Self {
        Self {
            layers: layers.into(),
            sites: Vec::new(),
            values: CaptureValues::PreMlpOnly,
        }
    }

    #[must_use]
    pub fn pre_mlp_and_residual(layers: impl Into<Vec<usize>>) -> Self {
        Self {
            layers: layers.into(),
            sites: Vec::new(),
            values: CaptureValues::PreMlpAndResidual,
        }
    }

    #[must_use]
    pub fn sites_pre_mlp(sites: impl Into<Vec<LoopSiteCoord>>) -> Self {
        Self {
            layers: Vec::new(),
            sites: sites.into(),
            values: CaptureValues::PreMlpOnly,
        }
    }

    #[must_use]
    pub fn sites_pre_mlp_and_residual(sites: impl Into<Vec<LoopSiteCoord>>) -> Self {
        Self {
            layers: Vec::new(),
            sites: sites.into(),
            values: CaptureValues::PreMlpAndResidual,
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty() && self.sites.is_empty()
    }
}

const fn is_false(b: &bool) -> bool {
    !*b
}

/// Dumb-tensor JSON-over-stdio request sent to `portia_qwen_stdio_worker.py` or
/// `portia_inkling_stdio_worker.py`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        capture_sites: Vec<LoopSiteCoord>,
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
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        capture_sites: Vec<LoopSiteCoord>,
        #[serde(default, skip_serializing_if = "is_false")]
        capture_residual: bool,
    },
    /// 1-RTT `Inkling` turn decode with two-stage `RoutedSpanBranch` switching (`ADR-01`, `ADR-03`, `ADR-06`).
    GenerateSpan {
        orient_bank: CartridgeBank,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        thinking_phase: Option<ThinkingSpanSpec>,
        routed_branches: Vec<RoutedSpanBranch>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        temperature: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        seed: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        save_pre_turn_snapshot: Option<SnapshotId>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        save_post_turn_snapshot: Option<SnapshotId>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        capture_sites: Vec<LoopSiteCoord>,
        #[serde(default, skip_serializing_if = "is_false")]
        capture_residual: bool,
    },
    /// Exact `TurnBoundarySnapshot` rollback + chunked suffix prefill (`ADR-08`).
    ReplayFromSnapshot {
        snapshot_id: SnapshotId,
        prefix_unchanged_tokens: usize,
        suffix_spans: Vec<ReplaySuffixSpan>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        save_post_replay_snapshot: Option<SnapshotId>,
    },
    /// Stream `48`-visit `Inkling2Loop` activation sidecars directly to `.safetensors` (`ADR-03`, `ADR-10`).
    CaptureVisit48Sidecar {
        output_safetensors_path: PathBuf,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        site_steps: Vec<VisitStepIndex>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        spans: Vec<ReplaySuffixSpan>,
        #[serde(default)]
        top_k_coda_logits: usize,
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
    /// `"kv_slot"` for multi-session KV/DeltaNet/48-visit multiplexing on a shared trunk worker.
    pub fn to_wire_json_with_slot(&self, kv_slot: Option<&str>) -> serde_json::Result<String> {
        let bound_slot = match self {
            Self::RuntimeMetadata | Self::CloneKvSlot { .. } | Self::DropKvSlot { .. } => None,
            Self::ResetSession
            | Self::ResetTaskState
            | Self::Prefill { .. }
            | Self::SampleToken { .. }
            | Self::ConsumeToken { .. }
            | Self::GenerateSpan { .. }
            | Self::ReplayFromSnapshot { .. }
            | Self::CaptureVisit48Sidecar { .. } => {
                kv_slot.map(str::trim).filter(|s| !s.is_empty())
            }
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

    pub fn serialize<S: Serializer>(
        banks: &BTreeSet<CartridgeBank>,
        s: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        let keys: Vec<&'static str> = banks.iter().map(|b| b.wire_key()).collect();
        keys.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> std::result::Result<BTreeSet<CartridgeBank>, D::Error> {
        let mut out = BTreeSet::new();
        for item in Vec::<WireOrEnumBank>::deserialize(d)? {
            let bank = match item {
                WireOrEnumBank::WireKey(raw) => {
                    CartridgeBank::from_wire_key(&raw).ok_or_else(|| {
                        serde::de::Error::custom(format!(
                            "unknown CartridgeBank wire key: {raw:?}"
                        ))
                    })?
                }
                WireOrEnumBank::EnumForm(bank) => bank,
            };
            if bank != CartridgeBank::Base {
                out.insert(bank);
            }
        }
        Ok(out)
    }
}

/// Dumb-tensor JSON-over-stdio response returned by the Qwen or Inkling stdio worker.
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
        #[serde(
            default,
            skip_serializing_if = "BTreeMap::is_empty",
            with = "portia_compiler::wire_layer::keyed_by_layer"
        )]
        captured_layers: LayerMap<CapturedLayerState>,
        #[serde(
            default,
            skip_serializing_if = "BTreeMap::is_empty",
            with = "portia_compiler::wire_layer::keyed_by_site"
        )]
        captured_sites: SiteMap<CapturedLayerState>,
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
        #[serde(
            default,
            skip_serializing_if = "BTreeMap::is_empty",
            with = "portia_compiler::wire_layer::keyed_by_layer"
        )]
        captured_layers: LayerMap<CapturedLayerState>,
        #[serde(
            default,
            skip_serializing_if = "BTreeMap::is_empty",
            with = "portia_compiler::wire_layer::keyed_by_site"
        )]
        captured_sites: SiteMap<CapturedLayerState>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        captured_pre_mlp: Option<Vec<f32>>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        top_token_ids: Vec<u32>,
    },
    GeneratedSpan {
        selected_branch_id: String,
        #[serde(default)]
        thinking_token_ids: Vec<u32>,
        #[serde(default)]
        thinking_text: String,
        #[serde(default)]
        thinking_truncated: bool,
        #[serde(default)]
        thinking_stripped_from_kv: bool,
        #[serde(default)]
        header_token_ids: Vec<u32>,
        #[serde(default)]
        payload_token_ids: Vec<u32>,
        payload_text: String,
        #[serde(default)]
        close_token_ids: Vec<u32>,
        seq_len_after: usize,
        #[serde(default)]
        spans: Vec<PenSpanRecord>,
        #[serde(
            default,
            skip_serializing_if = "BTreeMap::is_empty",
            with = "portia_compiler::wire_layer::keyed_by_site"
        )]
        captured_sites: SiteMap<CapturedLayerState>,
    },
    ReplayedFromSnapshot {
        snapshot_id: SnapshotId,
        prefix_unchanged_tokens: usize,
        replayed_suffix_tokens: usize,
        seq_len_after: usize,
    },
    CapturedVisit48Sidecar {
        output_safetensors_path: PathBuf,
        schema_version: String,
        num_tokens: usize,
        num_visit_steps: usize,
        sha256: String,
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
    pub captured_sites: SiteMap<CapturedLayerState>,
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
    pub captured_sites: SiteMap<CapturedLayerState>,
    pub top_token_ids: Vec<u32>,
}

/// Outcome of `WorkerRequest::GenerateSpan` (`ADR-01`, `ADR-03`, `ADR-06`, `ADR-08`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeneratedSpanOutcome {
    pub selected_branch_id: String,
    pub thinking_token_ids: Vec<u32>,
    pub thinking_text: String,
    pub thinking_truncated: bool,
    pub thinking_stripped_from_kv: bool,
    pub header_token_ids: Vec<u32>,
    pub payload_token_ids: Vec<u32>,
    pub payload_text: String,
    pub close_token_ids: Vec<u32>,
    pub seq_len_after: usize,
    pub spans: Vec<PenSpanRecord>,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "portia_compiler::wire_layer::keyed_by_site"
    )]
    pub captured_sites: SiteMap<CapturedLayerState>,
}

/// Outcome of `WorkerRequest::ReplayFromSnapshot` (`ADR-08`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayedSnapshotOutcome {
    pub snapshot_id: SnapshotId,
    pub prefix_unchanged_tokens: usize,
    pub replayed_suffix_tokens: usize,
    pub seq_len_after: usize,
}

/// Outcome of `WorkerRequest::CaptureVisit48Sidecar` (`ADR-03`, `ADR-10`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Visit48SidecarOutcome {
    pub output_safetensors_path: PathBuf,
    pub schema_version: String,
    pub num_tokens: usize,
    pub num_visit_steps: usize,
    pub sha256: String,
}

/// Transport abstraction implemented by [`crate::stdio_client::StdioQwenWorkerClient`],
/// [`crate::stdio_client::SharedStdioWorkerHandle`], and deterministic in-memory test transports.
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
        Err(WorkerFatalError::UnsupportedTokenBatchReplay.into())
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
    /// Execute a 1-RTT `Inkling` `GenerateSpan` RPC (`ADR-01`, `ADR-03`, `ADR-06`).
    #[allow(clippy::too_many_arguments)]
    fn generate_span(
        &mut self,
        _orient_bank: CartridgeBank,
        _thinking_phase: Option<ThinkingSpanSpec>,
        _routed_branches: Vec<RoutedSpanBranch>,
        _temperature: Option<f64>,
        _seed: Option<u64>,
        _save_pre_turn_snapshot: Option<SnapshotId>,
        _save_post_turn_snapshot: Option<SnapshotId>,
        _capture: &CaptureRequest,
    ) -> Result<GeneratedSpanOutcome> {
        Err(WorkerFatalError::UnsupportedSpanRpc { op: "generate_span" }.into())
    }
    /// Roll back to `snapshot_id` and chunk-prefill `suffix_spans` (`ADR-08`).
    fn replay_from_snapshot(
        &mut self,
        _snapshot_id: SnapshotId,
        _prefix_unchanged_tokens: usize,
        _suffix_spans: Vec<ReplaySuffixSpan>,
        _save_post_replay_snapshot: Option<SnapshotId>,
    ) -> Result<ReplayedSnapshotOutcome> {
        Err(WorkerFatalError::UnsupportedSpanRpc {
            op: "replay_from_snapshot",
        }
        .into())
    }
    /// Capture a `48`-visit `Inkling2Loop` `.safetensors` activation sidecar (`ADR-03`, `ADR-10`).
    fn capture_visit48_sidecar(
        &mut self,
        _output_safetensors_path: PathBuf,
        _site_steps: Vec<VisitStepIndex>,
        _spans: Vec<ReplaySuffixSpan>,
        _top_k_coda_logits: usize,
    ) -> Result<Visit48SidecarOutcome> {
        Err(WorkerFatalError::UnsupportedSpanRpc {
            op: "capture_visit48_sidecar",
        }
        .into())
    }
}
