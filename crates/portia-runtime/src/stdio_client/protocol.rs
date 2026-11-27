//! Dumb-tensor JSON-over-stdio worker protocol (`WorkerRequest`, `WorkerResponse`),
//! 1-RTT `Inkling` Option C `GenerateSpan` / `SpliceKvSlot` / `ReplayFromSnapshot` /
//! `CaptureVisit48Sidecar` / `PageInactiveSlots` extensions, and `WorkerTransport` trait.

pub use super::mount_state::RuntimeProvenance;
pub use portia_core::coords::{CaptureValues, CapturedLayerState};

use crate::error::{Result, WorkerFatalError};
use portia_compiler::wire_layer::{LayerMap, SiteMap};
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
    ReloadCartridgeReply, ReloadCartridgeRequest,
};
use portia_core::relay::{BankResolutionPolicy, RelayPhase};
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
    /// Teacher-forced real-kernel `bf16` forward layer inspection (`"op": "inspect_bf16_forward"`).
    InspectBf16Forward {
        #[serde(flatten)]
        request: InspectBf16ForwardRequest,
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
        #[serde(default, skip_serializing_if = "Option::is_none")]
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

impl WorkerRequest {
    /// Serialize this request as a single JSON line (without trailing `\n`), optionally binding
    /// `"kv_slot"` for multi-session KV/DeltaNet/48-visit multiplexing on a shared trunk worker.
    pub fn to_wire_json_with_slot(&self, kv_slot: Option<&str>) -> serde_json::Result<String> {
        let bound_slot = match self {
            Self::RuntimeMetadata
            | Self::ReloadCartridgeBundle { .. }
            | Self::ReloadCartridge { .. }
            | Self::CloneKvSlot { .. }
            | Self::DropKvSlot { .. }
            | Self::DropKvSlotsPrefix { .. }
            | Self::PageInactiveSlots { .. }
            | Self::GenerateRawTokensBatch { .. }
            | Self::InspectBf16Forward { .. } => None,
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
#[allow(clippy::large_enum_variant)]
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
        #[serde(default, skip_serializing_if = "is_false")]
        executable_ready: bool,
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
    #[serde(alias = "bf16_forward_inspected", alias = "inspect_bf16_forward")]
    InspectedBf16Forward {
        #[serde(flatten)]
        reply: InspectBf16ForwardReply,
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

/// Outcome of `WorkerRequest::GenerateSpan` (`ExoIsaTurnOutput`).
pub type GeneratedSpanOutcome = ExoIsaTurnOutput;

/// Outcome of `WorkerRequest::GenerateDeflatedSiblings` (`ExoDeflatedSiblingsReply`).
pub type GeneratedDeflatedSiblingsOutcome = ExoDeflatedSiblingsReply;

/// Outcome of Qwen `WorkerRequest::GenerateDeflatedSiblings` (`QwenDeflatedSiblingsReply`).
pub type GeneratedQwenDeflatedSiblingsOutcome = QwenDeflatedSiblingsReply;

/// Outcome of `WorkerRequest::GenerateRawTokens` (`GenerateRawTokensReply`).
pub type GeneratedRawTokensOutcome = GenerateRawTokensReply;

/// Outcome of `WorkerRequest::GenerateRawTokensBatch` (`GenerateRawTokensBatchReply`).
pub type GeneratedRawTokensBatchOutcome = GenerateRawTokensBatchReply;

/// Outcome of `WorkerRequest::InspectBf16Forward` (`InspectBf16ForwardReply`).
pub type InspectedBf16ForwardOutcome = InspectBf16ForwardReply;

/// Per-member terminal outcome for `GenerateSpanBatch` when one or more lanes fail (`B6`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum SpanBatchMemberOutcome {
    Committed {
        slot_id: String,
        output: Box<ExoIsaTurnOutput>,
    },
    Failed {
        slot_id: String,
        error: String,
    },
}

/// Outcome of `WorkerRequest::ReplayDeflatedTurn` (`B1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayedDeflatedTurnOutcome {
    pub seq_len_after: usize,
}

/// Outcome of `WorkerRequest::ReplayFromSnapshot` (`ADR-08`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayedSnapshotOutcome {
    pub snapshot_id: SnapshotId,
    pub prefix_unchanged_tokens: usize,
    pub replayed_suffix_tokens: usize,
    pub seq_len_after: usize,
}

/// Outcome of `WorkerRequest::SpliceKvSlot` (`ADR-08`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SplicedKvSlotOutcome {
    pub receipt: ExoSpliceReceipt,
    pub seq_len_after: usize,
}

/// Outcome of `WorkerRequest::CloneKvSlot` (`ADR-02`, `D3` cross-role clone + suffix reprefill).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClonedKvSlotOutcome {
    pub src_kv_slot: String,
    pub dst_kv_slot: String,
    #[serde(default)]
    pub existed: bool,
    #[serde(default)]
    pub reprefilled: bool,
    #[serde(default)]
    pub seq_len: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_sha256: Option<String>,
}

/// Outcome of `WorkerRequest::PageInactiveSlots` (`ADR-09`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InactiveSlotsPagedOutcome {
    pub paged_to_cpu_slots: Vec<KvSlotId>,
    pub resident_gpu_slots: Vec<KvSlotId>,
}

/// Outcome of `WorkerRequest::CaptureVisit48Sidecar` (`ADR-03`, `ADR-10`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Visit48SidecarOutcome {
    #[serde(default, deserialize_with = "deserialize_null_default_pathbuf")]
    pub output_safetensors_path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_blob_sha256: Option<String>,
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
    /// Deep-clone `src` into `dst` with optional cross-role `dst_role_bank` re-tagging and
    /// `reprefill_spans` suffix replay (`D3`).
    fn clone_kv_slot_with_role(
        &mut self,
        src: &str,
        dst: &str,
        _dst_role_bank: Option<CartridgeBank>,
        _reprefill_spans: Vec<ReplaySuffixSpan>,
    ) -> Result<ClonedKvSlotOutcome> {
        let src_trimmed = src.trim();
        let resolved_src = if src_trimmed.is_empty() {
            "default".to_string()
        } else {
            src_trimmed.to_string()
        };
        let existed = self.clone_kv_slot(src, dst)?;
        Ok(ClonedKvSlotOutcome {
            src_kv_slot: resolved_src,
            dst_kv_slot: dst.trim().to_string(),
            existed,
            reprefilled: false,
            seq_len: 0,
            prefix_sha256: None,
        })
    }
    /// Drop `kv_slot` and release its per-slot KV/DeltaNet cache tensors.
    fn drop_kv_slot(&mut self, _kv_slot: &str) -> Result<bool> {
        Ok(false)
    }
    /// Drop all `kv_slot` caches whose names start with `prefix`, returning dropped slot IDs.
    fn drop_kv_slots_prefix(&mut self, _prefix: &str) -> Result<Vec<String>> {
        Ok(Vec::new())
    }
    /// Set or clear an episode-level deadline clamping per-RPC timeouts on transports that support it.
    fn set_episode_deadline(&mut self, _deadline: Option<std::time::Instant>) {}
    /// Bind an async cancellation token to abort in-flight HTTP RPCs and fire `/cancel-slots`.
    fn set_cancellation_token(&mut self, _token: tokio_util::sync::CancellationToken) {}
    /// Best-effort exact-slot decode cancellation on HTTP worker transports (`B6`).
    fn cancel_slots(&mut self, _slot_ids: &[String]) {}
    /// Best-effort episode-prefix decode cancellation for `slot_or_prefix` on HTTP worker transports.
    fn cancel_slot_or_prefix(&mut self, _slot_or_prefix: &str) {}
    /// Page inactive `kv_slot` caches to pinned host CPU DRAM (`ADR-09`).
    fn page_inactive_slots(
        &mut self,
        _active_kv_slots: Vec<KvSlotId>,
    ) -> Result<InactiveSlotsPagedOutcome> {
        Ok(InactiveSlotsPagedOutcome::default())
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
    /// Execute a 1-RTT `Inkling` Option C `GenerateSpan` RPC (`ADR-01`, `ADR-03`, `ADR-06`).
    fn generate_span(
        &mut self,
        _spec: ExoIsaTurnRequestSpec,
        _capture: &CaptureRequest,
    ) -> Result<GeneratedSpanOutcome> {
        Err(WorkerFatalError::UnsupportedSpanRpc { op: "generate_span" }.into())
    }
    /// Execute a 1-RTT `[B, 1, D]` continuous-batch `GenerateSpanBatch` RPC (`D4`),
    /// defaulting to sequential `generate_span` calls on mock/in-memory transports.
    fn generate_span_batch(
        &mut self,
        specs: Vec<ExoIsaTurnRequestSpec>,
        capture: &CaptureRequest,
    ) -> Result<Vec<GeneratedSpanOutcome>> {
        let outcomes = self.generate_span_batch_settled(specs, capture)?;
        let mut outputs = Vec::with_capacity(outcomes.len());
        let mut first_err: Option<String> = None;
        for item in outcomes {
            match item {
                SpanBatchMemberOutcome::Committed { output, .. } => outputs.push(*output),
                SpanBatchMemberOutcome::Failed { slot_id, error } => {
                    if first_err.is_none() {
                        first_err = Some(format!("slot {slot_id:?}: {error}"));
                    }
                }
            }
        }
        if let Some(message) = first_err {
            return Err(WorkerFatalError::RemoteWorkerError { message }.into());
        }
        Ok(outputs)
    }
    /// Execute `GenerateSpanBatch` returning explicit per-member terminal outcomes (`B6`),
    /// preserving any committed lane outputs when a sibling lane fails.
    fn generate_span_batch_settled(
        &mut self,
        specs: Vec<ExoIsaTurnRequestSpec>,
        capture: &CaptureRequest,
    ) -> Result<Vec<SpanBatchMemberOutcome>> {
        let mut outcomes = Vec::with_capacity(specs.len());
        for spec in specs {
            let slot_id = spec
                .kv_slot
                .as_ref()
                .map_or_else(|| "default".to_string(), |s| s.as_str().trim().to_string());
            match self.generate_span(spec, capture) {
                Ok(out) => outcomes.push(SpanBatchMemberOutcome::Committed {
                    slot_id,
                    output: Box::new(out),
                }),
                Err(err) => outcomes.push(SpanBatchMemberOutcome::Failed {
                    slot_id,
                    error: err.to_string(),
                }),
            }
        }
        Ok(outcomes)
    }
    /// Execute a two-stage 1-RTT `Inkling` `GenerateDeflatedSiblings` RPC (`Visit-41` `17@2`
    /// `resid_post[0..stem_tokens]` QR deflation + full Option C completion).
    fn generate_deflated_siblings(
        &mut self,
        request: ExoDeflatedSiblingsRequest,
    ) -> Result<ExoDeflatedSiblingsReply> {
        request.validate()?;
        Err(WorkerFatalError::UnknownOp {
            op: "generate_deflated_siblings".to_string(),
        }
        .into())
    }
    /// Execute a Qwen `GenerateDeflatedSiblings` RPC (`"qwen_turn"` wire branch with preserved
    /// `whitener_ref`, returning exact LCP divergence cursors and stop-token censorship taxonomy).
    fn generate_qwen_deflated_siblings(
        &mut self,
        request: QwenDeflatedSiblingsRequest,
    ) -> Result<QwenDeflatedSiblingsReply> {
        request.validate()?;
        Err(WorkerFatalError::UnknownOp {
            op: "generate_deflated_siblings".to_string(),
        }
        .into())
    }
    /// Execute raw unframed Qwen token generation (`"op": "generate_raw_tokens"` — zero
    /// `<think>\n[MODE:` framing, zero `.lark` grammar mask).
    fn generate_raw_tokens(
        &mut self,
        request: GenerateRawTokensRequest,
    ) -> Result<GenerateRawTokensReply> {
        request.validate()?;
        Err(WorkerFatalError::UnknownOp {
            op: "generate_raw_tokens".to_string(),
        }
        .into())
    }
    /// Execute batched `[B, ...]` raw unframed token generation (`"op": "generate_raw_tokens_batch"`).
    fn generate_raw_tokens_batch(
        &mut self,
        request: GenerateRawTokensBatchRequest,
    ) -> Result<GenerateRawTokensBatchReply> {
        request.validate()?;
        Err(WorkerFatalError::UnknownOp {
            op: "generate_raw_tokens_batch".to_string(),
        }
        .into())
    }
    /// Execute teacher-forced real-kernel `bf16` layer inspection (`"op": "inspect_bf16_forward"`).
    fn inspect_bf16_forward(
        &mut self,
        request: InspectBf16ForwardRequest,
    ) -> Result<InspectBf16ForwardReply> {
        request.validate()?;
        Err(WorkerFatalError::UnknownOp {
            op: "inspect_bf16_forward".to_string(),
        }
        .into())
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
    /// Roll back to `snapshot_id`, optionally verifying `expected_prefix_sha256`, and chunk-prefill `suffix_spans` (`ADR-08`).
    fn replay_from_snapshot_with_sha(
        &mut self,
        snapshot_id: SnapshotId,
        prefix_unchanged_tokens: usize,
        _expected_prefix_sha256: Option<String>,
        suffix_spans: Vec<ReplaySuffixSpan>,
        save_post_replay_snapshot: Option<SnapshotId>,
    ) -> Result<ReplayedSnapshotOutcome> {
        self.replay_from_snapshot(
            snapshot_id,
            prefix_unchanged_tokens,
            suffix_spans,
            save_post_replay_snapshot,
        )
    }
    /// Replay a previously committed deflated turn with its exact `Visit-41` Stage-A intervention (`B1`).
    fn replay_deflated_turn(
        &mut self,
        _spans: Vec<ReplaySuffixSpan>,
        intervention: ExoDeflatedTurnInterventionSpec,
        _save_post_turn_snapshot: Option<SnapshotId>,
    ) -> Result<ReplayedDeflatedTurnOutcome> {
        intervention
            .validate("WorkerTransport::replay_deflated_turn")
            .map_err(|e| WorkerFatalError::ProtocolMismatch(e.to_string()))?;
        Err(WorkerFatalError::UnsupportedSpanRpc {
            op: "replay_deflated_turn",
        }
        .into())
    }
    /// Execute a `4`-token `ShortConv`-collared KV splice + suffix recomputation (`ADR-08`).
    fn splice_kv_slot(
        &mut self,
        _splice: Collar4SpliceWireSpec,
        _replacement_spans: Vec<ReplaySuffixSpan>,
        _save_post_splice_snapshot: Option<SnapshotId>,
    ) -> Result<SplicedKvSlotOutcome> {
        Err(WorkerFatalError::UnsupportedSpanRpc {
            op: "splice_kv_slot",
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

#[cfg(test)]
mod tests {
    use super::*;
    use portia_core::relay::QwenStopReason;

    #[test]
    fn generate_raw_tokens_batch_wire_request_and_response_serde() {
        let req = WorkerRequest::GenerateRawTokensBatch {
            request: GenerateRawTokensBatchRequest {
                prompts_token_ids: Some(vec![vec![10, 20], vec![30]]),
                prompts_text: None,
                max_new_tokens: 64,
                temperature: 0.0,
                top_p: 1.0,
                min_p: 0.0,
                seed: Some(7),
                stop_token_ids: vec![11],
                stop_text_delimiters: vec!["\n\n".to_owned()],
                bank: CartridgeBank::Base,
                register_mux: None,
                tensor_vm_bundle_dir: None,
            },
        };
        let wire = req.to_wire_json_with_slot(Some("slot-ignored")).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&wire).unwrap();
        assert_eq!(parsed["op"], "generate_raw_tokens_batch");
        assert!(parsed.get("kv_slot").is_none());
        assert_eq!(
            parsed["stop_text_delimiters"],
            serde_json::json!(["\n\n"])
        );
        let req_back: WorkerRequest = serde_json::from_str(&wire).unwrap();
        assert_eq!(req_back, req);

        let py_reply_json = serde_json::json!({
            "status": "generated_raw_tokens_batch",
            "items": [
                {
                    "emitted_token_ids": [42, 43],
                    "text": "#### 18",
                    "stop_reason": "other_stop_token",
                    "seq_len_after": 4,
                    "mux_any_active": true,
                    "final_mux_state": 1,
                    "tensor_vm_any_active": true
                },
                {
                    "emitted_token_ids": [99],
                    "text": "#### 9",
                    "stop_reason": "endoftext_151643",
                    "raw_stop_token_id": 151643,
                    "seq_len_after": 3
                }
            ]
        });
        let resp: WorkerResponse = serde_json::from_value(py_reply_json).unwrap();
        match resp {
            WorkerResponse::GeneratedRawTokensBatch { ref reply } => {
                assert_eq!(reply.items.len(), 2);
                assert_eq!(reply.items[0].text, "#### 18");
                assert_eq!(reply.items[0].stop_reason, QwenStopReason::OtherStopToken);
                assert_eq!(reply.items[0].final_mux_state, Some(1));
                assert_eq!(reply.items[0].tensor_vm_any_active, Some(true));
                assert_eq!(reply.items[1].raw_stop_token_id, Some(151_643));
            }
            other => panic!("expected GeneratedRawTokensBatch, got {other:?}"),
        }
        let resp_roundtrip: WorkerResponse =
            serde_json::from_str(&serde_json::to_string(&resp).unwrap()).unwrap();
        assert_eq!(resp_roundtrip, resp);
    }
}
