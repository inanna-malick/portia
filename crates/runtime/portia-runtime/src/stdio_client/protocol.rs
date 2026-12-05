//! Dumb-tensor JSON-over-stdio worker protocol (`WorkerRequest`, `WorkerResponse`),
//! 1-RTT `Inkling` Option C `GenerateSpan` / `SpliceKvSlot` / `ReplayFromSnapshot` /
//! `CaptureVisit48Sidecar` / `PageInactiveSlots` extensions, and `WorkerTransport` trait.

pub(super) mod raw_rpc;
mod transport;
#[doc(hidden)]
pub use transport::FrontierActiveToken;
pub use transport::{
    with_frontier_active, ClonedKvSlotOutcome, ConsumeTokenOutcome,
    GeneratedDeflatedSiblingsOutcome, GeneratedQwenDeflatedSiblingsOutcome,
    GeneratedRawTokensBatchOutcome, GeneratedRawTokensOutcome, GeneratedSpanOutcome,
    InactiveSlotsPagedOutcome, InspectedBf16ForwardOutcome, PrefillOutcome,
    ReplayedDeflatedTurnOutcome, ReplayedSnapshotOutcome, SampledTokenOutcome,
    SpanBatchMemberOutcome, SplicedKvSlotOutcome, VerifiedCausalForkSwapOutcome,
    Visit48SidecarOutcome, WorkerTransport,
};

pub use super::mount_state::RuntimeProvenance;
pub use portia_core::coords::{CaptureValues, CapturedLayerState};

use crate::error::{Result, WorkerFatalError};
use portia_core::coords::{LayerMap, SiteMap};
use portia_core::coords::{LoopSiteCoord, VisitStepIndex};
use portia_core::exo::{
    Collar4SpliceWireSpec, ExoDeflatedSiblingsReply, ExoDeflatedSiblingsRequest, ExoSpliceReceipt,
    KvSlotId, ReplaySuffixSpan, SnapshotId,
};
use portia_core::relay::protocol::inkling_exo_isa::ExoDeflatedTurnInterventionSpec;
use portia_core::relay::protocol::{
    DeflatedSiblingsWireReply, DeflatedSiblingsWireRequest, ExoIsaTurnOutput,
    ExoIsaTurnRequestSpec, GenerateRawTokensBatchReply, GenerateRawTokensBatchRequest,
    GenerateRawTokensReply, GenerateRawTokensRequest, InspectBf16ForwardReply,
    InspectBf16ForwardRequest, QwenDeflatedSiblingsReply, QwenDeflatedSiblingsRequest,
    ReloadCartridgeReply, ReloadCartridgeRequest, VerifyCausalForkSwapReply,
    VerifyCausalForkSwapRequest,
};
use portia_core::relay::{BankResolutionPolicy, RelayPhase};
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, Mode, NormalizedWireChunk, PenOwner,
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

fn deserialize_null_default_pathbuf<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<PathBuf, D::Error> {
    Option::<PathBuf>::deserialize(deserializer).map(Option::unwrap_or_default)
}

/// Dumb-tensor JSON-over-stdio request sent to `portia_qwen_stdio_worker.py` or
/// `portia_inkling_stdio_worker.py`.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum WorkerRequest {
    RuntimeMetadata {
        #[serde(default, skip_serializing_if = "is_false")]
        include_installed_substrate: bool,
    },
    EffectiveTokenizerChunk { offset: usize },
    ResetSession,
    #[serde(rename = "begin_task", alias = "reset_task_state")]
    ResetTaskState,
    Prefill {
        bank: CartridgeBank,
        pen: PenOwner,
        text: NormalizedWireChunk,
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
        #[serde(default, skip_serializing_if = "Option::is_none")]
        thinking_sampling: Option<crate::ThinkingSampling>,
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
    /// 1-RTT `Inkling` Option C (`15`-token ISA + intra-CoT `## {Op} Plan` gear-shift) turn decode.
    GenerateSpan {
        #[serde(flatten)]
        spec: ExoIsaTurnRequestSpec,
    },
    /// 1-RTT `[B, 1, D]` continuous-batch `Inkling` Option C turn decode (`D4`).
    GenerateSpanBatch {
        specs: Vec<ExoIsaTurnRequestSpec>,
    },
    /// Two-stage 1-RTT sibling turn fanout supporting both `Inkling` (`"base_turn"`, `Visit-41`
    /// `17@2` `resid_post` QR deflation) and `Qwen` (`"qwen_turn"`, `PreMlpNormalized` /
    /// `PostMlpResidual` deflation with preserved `whitener_ref`).
    GenerateDeflatedSiblings {
        #[serde(flatten)]
        request: DeflatedSiblingsWireRequest,
    },
    /// Raw unframed Qwen generation (`"op": "generate_raw_tokens"` — zero `<think>\n[MODE:` SQL
    /// framing, zero `.lark` grammar mask).
    GenerateRawTokens {
        #[serde(flatten)]
        request: GenerateRawTokensRequest,
    },
    /// Batched `[B, ...]` raw unframed generation (`"op": "generate_raw_tokens_batch"` —
    /// left-padded RoPE-exact prefill, lockstep `[B]` `TorchTensorVm`, & `[B, T, num_banks]` `register_mux`).
    GenerateRawTokensBatch {
        #[serde(flatten)]
        request: GenerateRawTokensBatchRequest,
    },
    /// Coalesce independently acknowledged requests on named, resident Qwen slots.
    FrontierSlotBatch {
        requests: Vec<FrontierSlotRequest>,
    },
    /// Teacher-forced real-kernel `bf16` forward layer inspection (`"op": "inspect_bf16_forward"`).
    InspectBf16Forward {
        #[serde(flatten)]
        request: InspectBf16ForwardRequest,
    },
    /// Bidirectional 5-arm causal fork donor-swap verification (`"op": "verify_causal_fork_swap"`).
    VerifyCausalForkSwap {
        #[serde(flatten)]
        request: VerifyCausalForkSwapRequest,
    },
    /// Exact `TurnBoundarySnapshot` rollback + chunked suffix prefill (`ADR-08`).
    ReplayFromSnapshot {
        snapshot_id: SnapshotId,
        prefix_unchanged_tokens: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        expected_prefix_sha256: Option<String>,
        suffix_spans: Vec<ReplaySuffixSpan>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        save_post_replay_snapshot: Option<SnapshotId>,
    },
    /// Replay a previously committed deflated turn with its exact per-lane `Visit-41` Stage-A
    /// `ExoDeflatedTurnInterventionSpec` (`B1` cold-replay numerical parity).
    ReplayDeflatedTurn {
        spans: Vec<ReplaySuffixSpan>,
        intervention: ExoDeflatedTurnInterventionSpec,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        save_post_turn_snapshot: Option<SnapshotId>,
    },
    /// `4`-token `ShortConv`-collared KV splice + suffix recomputation (`ADR-08`).
    SpliceKvSlot {
        splice: Collar4SpliceWireSpec,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        replacement_spans: Vec<ReplaySuffixSpan>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        save_post_splice_snapshot: Option<SnapshotId>,
    },
    /// Stream `48`-visit `Inkling2Loop` activation sidecars directly to `.safetensors` (`ADR-03`, `ADR-10`).
    CaptureVisit48Sidecar {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output_safetensors_path: Option<PathBuf>,
        #[serde(default, skip_serializing_if = "is_false")]
        emit_output_blob: bool,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        site_steps: Vec<VisitStepIndex>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        spans: Vec<ReplaySuffixSpan>,
        #[serde(default)]
        top_k_coda_logits: usize,
    },
    /// Hot-swap or unmount (`cartridge_blob_sha256: None`) the active sidecar cartridge manifest
    /// from the worker's content-addressable `/blobs/{sha256}` store.
    ReloadCartridgeBundle {
        #[serde(deserialize_with = "Option::deserialize")]
        cartridge_blob_sha256: Option<String>,
    },
    /// In-place warm cartridge reload (`"op": "reload_cartridge"`) on a live Qwen stdio worker,
    /// preserving the worker PID and base-model GPU VRAM allocation across streaming epochs.
    ReloadCartridge {
        #[serde(flatten)]
        request: ReloadCartridgeRequest,
    },
    CloneKvSlot {
        src_kv_slot: String,
        dst_kv_slot: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        dst_role_bank: Option<CartridgeBank>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        reprefill_spans: Vec<ReplaySuffixSpan>,
    },
    DropKvSlot {
        kv_slot: String,
    },
    DropKvSlotsPrefix {
        prefix: String,
    },
    PageInactiveSlots {
        active_kv_slots: Vec<KvSlotId>,
    },
}

#[derive(Serialize)]
struct SlottedWorkerRequestWire<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    kv_slot: Option<&'a str>,
    #[serde(flatten)]
    request: &'a WorkerRequest,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrontierSlotRequest {
    pub(crate) kv_slot: String,
    #[serde(flatten)]
    pub(crate) request: WorkerRequest,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrontierSlotReply {
    pub(crate) kv_slot: String,
    pub(crate) response: WorkerResponse,
}

/// Largest physical forward width observed for each frontier operation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrontierBatchWidths {
    #[serde(default)]
    pub prefill: usize,
    #[serde(default)]
    pub raw: usize,
    #[serde(default)]
    pub constrained: usize,
}

impl WorkerRequest {
    /// Serialize this request as a single JSON line (without trailing `\n`), optionally binding
    /// `"kv_slot"` for multi-session KV/DeltaNet/48-visit multiplexing on a shared trunk worker.
    pub fn to_wire_json_with_slot(&self, kv_slot: Option<&str>) -> serde_json::Result<String> {
        let bound_slot = match self {
            Self::RuntimeMetadata { .. }
            | Self::EffectiveTokenizerChunk { .. }
            | Self::ReloadCartridgeBundle { .. }
            | Self::ReloadCartridge { .. }
            | Self::CloneKvSlot { .. }
            | Self::DropKvSlot { .. }
            | Self::DropKvSlotsPrefix { .. }
            | Self::PageInactiveSlots { .. }
            | Self::GenerateRawTokensBatch { .. }
            | Self::FrontierSlotBatch { .. }
            | Self::InspectBf16Forward { .. }
            | Self::VerifyCausalForkSwap { .. } => None,
            Self::GenerateSpan { spec } if spec.kv_slot.is_some() => None,
            Self::GenerateDeflatedSiblings { request } if request.explicit_kv_slot().is_some() => {
                None
            }
            Self::GenerateRawTokens { request }
                if request
                    .slot_id
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty()) =>
            {
                None
            }
            Self::GenerateSpanBatch { specs }
                if !specs.is_empty() && specs.iter().all(|s| s.kv_slot.is_some()) =>
            {
                None
            }
            Self::ResetSession
            | Self::ResetTaskState
            | Self::Prefill { .. }
            | Self::SampleToken { .. }
            | Self::ConsumeToken { .. }
            | Self::GenerateSpan { .. }
            | Self::GenerateSpanBatch { .. }
            | Self::GenerateDeflatedSiblings { .. }
            | Self::GenerateRawTokens { .. }
            | Self::ReplayFromSnapshot { .. }
            | Self::ReplayDeflatedTurn { .. }
            | Self::SpliceKvSlot { .. }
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
                        serde::de::Error::custom(format!("unknown CartridgeBank wire key: {raw:?}"))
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

/// Discriminates worker-wide failures from errors that allow the next request to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerErrorKind {
    RequestError,
    SlotPoisoned,
    StaleMountEpoch,
    WorkerPoisoned,
    #[serde(other)]
    Other,
}

/// Dumb-tensor JSON-over-stdio response returned by the Qwen or Inkling stdio worker.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum WorkerResponse {
    ThinkingBudgetAborted {
        phase: portia_core::exo::ExoThinkingPhase,
        budget: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        slot_id: Option<String>,
    },
    EffectiveTokenizerChunk {
        total_bytes: usize,
        hex: String,
    },
    RuntimeMetadata {
        provenance: RuntimeProvenance,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        installed_substrate: Option<portia_arch::wire::deployment::InstalledSubstrate>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        worker_pid: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mount_epoch: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        frontier_max_batch_size: Option<usize>,
        #[serde(
            default,
            skip_serializing_if = "BTreeSet::is_empty",
            with = "available_banks_wire_serde"
        )]
        available_banks: BTreeSet<CartridgeBank>,
        #[serde(default, skip_serializing_if = "is_false")]
        executable_ready: bool,
    },
    Prefilled {
        token_ids: Vec<u32>,
        #[serde(
            default,
            skip_serializing_if = "BTreeMap::is_empty",
            with = "portia_core::coords::keyed_by_layer"
        )]
        captured_layers: LayerMap<CapturedLayerState>,
        #[serde(
            default,
            skip_serializing_if = "BTreeMap::is_empty",
            with = "portia_core::coords::keyed_by_site"
        )]
        captured_sites: SiteMap<CapturedLayerState>,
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
            with = "portia_core::coords::keyed_by_layer"
        )]
        captured_layers: LayerMap<CapturedLayerState>,
        #[serde(
            default,
            skip_serializing_if = "BTreeMap::is_empty",
            with = "portia_core::coords::keyed_by_site"
        )]
        captured_sites: SiteMap<CapturedLayerState>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        top_token_ids: Vec<u32>,
    },
    GeneratedSpan {
        #[serde(flatten)]
        output: ExoIsaTurnOutput,
    },
    GeneratedSpanBatch {
        outputs: Vec<ExoIsaTurnOutput>,
    },
    GeneratedSpanBatchPartial {
        outcomes: Vec<SpanBatchMemberOutcome>,
    },
    GeneratedDeflatedSiblings {
        #[serde(flatten)]
        reply: DeflatedSiblingsWireReply,
    },
    #[serde(alias = "raw_tokens_generated", alias = "generate_raw_tokens")]
    GeneratedRawTokens {
        #[serde(flatten)]
        reply: GenerateRawTokensReply,
    },
    #[serde(
        alias = "raw_tokens_batch_generated",
        alias = "generate_raw_tokens_batch"
    )]
    GeneratedRawTokensBatch {
        #[serde(flatten)]
        reply: GenerateRawTokensBatchReply,
    },
    FrontierSlotBatch {
        outcomes: Vec<FrontierSlotReply>,
        actual_max_batch_size: usize,
        actual_max_batch_size_by_operation: FrontierBatchWidths,
    },
    #[serde(alias = "bf16_forward_inspected", alias = "inspect_bf16_forward")]
    InspectedBf16Forward {
        #[serde(flatten)]
        reply: InspectBf16ForwardReply,
    },
    #[serde(
        alias = "verified_causal_fork_swap",
        alias = "verify_causal_fork_swap"
    )]
    CausalForkSwapVerified {
        #[serde(flatten)]
        reply: VerifyCausalForkSwapReply,
    },
    #[serde(alias = "cartridge_reloaded", alias = "reload_cartridge")]
    ReloadedCartridge {
        #[serde(flatten)]
        reply: ReloadCartridgeReply,
    },
    ReplayedFromSnapshot {
        snapshot_id: SnapshotId,
        prefix_unchanged_tokens: usize,
        replayed_suffix_tokens: usize,
        seq_len_after: usize,
    },
    ReplayedDeflatedTurn {
        seq_len_after: usize,
    },
    KvSlotSpliced {
        #[serde(flatten)]
        receipt: ExoSpliceReceipt,
        #[serde(default)]
        seq_len_after: usize,
    },
    CapturedVisit48Sidecar {
        #[serde(default, deserialize_with = "deserialize_null_default_pathbuf")]
        output_safetensors_path: PathBuf,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output_blob_sha256: Option<String>,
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
        #[serde(default)]
        reprefilled: bool,
        #[serde(default)]
        seq_len: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prefix_sha256: Option<String>,
    },
    KvSlotDropped {
        kv_slot: String,
        #[serde(default)]
        existed: bool,
    },
    DroppedKvSlots {
        #[serde(default)]
        dropped_slots: Vec<String>,
    },
    InactiveSlotsPaged {
        #[serde(default)]
        paged_to_cpu_slots: Vec<KvSlotId>,
        #[serde(default)]
        resident_gpu_slots: Vec<KvSlotId>,
    },
    Error {
        message: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error_kind: Option<WorkerErrorKind>,
    },
    UnknownOp {
        op: String,
    },
}

impl WorkerResponse {
    pub(super) fn poisoned_reason(&self) -> Option<&str> {
        let Self::Error {
            message,
            error_kind,
        } = self
        else {
            return None;
        };
        match error_kind {
            Some(WorkerErrorKind::WorkerPoisoned) => Some(message),
            Some(WorkerErrorKind::RequestError | WorkerErrorKind::SlotPoisoned | WorkerErrorKind::StaleMountEpoch | WorkerErrorKind::Other) => None,
            None => {
                // Legacy peers included these diagnostics in plain or wrapped exception messages.
                let mut words = message.split(|c: char| !c.is_alphanumeric() && c != '_');
                (message.contains("Worker poisoned:") || words.any(|w| w == "worker_poisoned"))
                    .then_some(message)
            }
        }
    }
}

#[cfg(test)]
mod tests;
