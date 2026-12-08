//! Unified [`ConfiguredWorkerClient`] sum type multiplexing [`StdioQwenWorkerClient`],
//! [`SharedStdioWorkerHandle`], and [`HttpInklingWorkerClient`] behind [`WorkerTransport`].

use super::HttpInklingWorkerClient;
use crate::error::Result;
use crate::stdio_client::mount_state::RuntimeProvenance;
use crate::stdio_client::pipes::SharedStdioWorkerHandle;
use crate::stdio_client::protocol::raw_rpc::delegate_worker_transport_rpc;
use crate::stdio_client::protocol::{
    CaptureRequest, ClonedKvSlotOutcome, ConsumeTokenOutcome, FrontierActiveToken,
    GeneratedDeflatedSiblingsOutcome, GeneratedQwenDeflatedSiblingsOutcome,
    GeneratedRawTokensBatchOutcome, GeneratedRawTokensOutcome, GeneratedSpanOutcome,
    InactiveSlotsPagedOutcome, InspectedBf16ForwardOutcome, PrefillOutcome,
    ReplayedDeflatedTurnOutcome, ReplayedSnapshotOutcome, SampledTokenOutcome,
    SpanBatchMemberOutcome, SplicedKvSlotOutcome, VerifiedCausalForkSwapOutcome,
    Visit48SidecarOutcome, WorkerTransport,
};
use crate::stdio_client::StdioQwenWorkerClient;
use portia_core::coords::VisitStepIndex;
use portia_core::exo::{
    Collar4SpliceWireSpec, ExoDeflatedSiblingsRequest, KvSlotId, ReplaySuffixSpan, SnapshotId,
};
use portia_core::relay::protocol::inkling_exo_isa::ExoDeflatedTurnInterventionSpec;
use portia_core::relay::protocol::{
    ExoIsaTurnRequestSpec, GenerateRawTokensBatchRequest, GenerateRawTokensRequest,
    InspectBf16ForwardRequest, QwenDeflatedSiblingsRequest, VerifyCausalForkSwapRequest,
};
use portia_core::relay::{BankResolutionPolicy, RelayPhase};
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, Mode, NormalizedWireChunk, PenOwner,
};
use std::path::PathBuf;
use std::time::Instant;
use tokio_util::sync::CancellationToken;

/// Unified sum type multiplexing exclusive [`StdioQwenWorkerClient`], `kv_slot`-shared
/// [`SharedStdioWorkerHandle`], and resident `:18880` [`HttpInklingWorkerClient`] behind
/// [`WorkerTransport`] (`|Type| == |ValidStates|`).
pub enum ConfiguredWorkerClient {
    Stdio(StdioQwenWorkerClient),
    SharedStdio(SharedStdioWorkerHandle),
    Http(HttpInklingWorkerClient),
}

impl ConfiguredWorkerClient {
    fn transport(&self) -> &dyn WorkerTransport {
        match self {
            Self::Stdio(worker) => worker,
            Self::SharedStdio(worker) => worker,
            Self::Http(worker) => worker,
        }
    }

    fn transport_mut(&mut self) -> &mut dyn WorkerTransport {
        match self {
            Self::Stdio(worker) => worker,
            Self::SharedStdio(worker) => worker,
            Self::Http(worker) => worker,
        }
    }

    #[must_use]
    pub fn with_cancellation_token(mut self, token: CancellationToken) -> Self {
        self.set_cancellation_token(token);
        self
    }

    pub fn set_cancellation_token(&mut self, token: CancellationToken) {
        self.transport_mut().set_cancellation_token(token);
    }

    #[must_use]
    pub fn with_episode_deadline(mut self, deadline: Option<Instant>) -> Self {
        self.set_episode_deadline(deadline);
        self
    }

    pub fn set_episode_deadline(&mut self, deadline: Option<Instant>) {
        self.transport_mut().set_episode_deadline(deadline);
    }

    pub fn set_trace_jsonl(&mut self, path: &std::path::Path) -> Result<()> {
        match self {
            Self::Stdio(w) => w.set_trace_jsonl(path),
            Self::SharedStdio(w) => w.set_trace_jsonl(path),
            Self::Http(w) => w.set_trace_jsonl(path),
        }
    }

    pub fn clear_trace_jsonl(&mut self) {
        match self {
            Self::Stdio(w) => w.clear_trace_jsonl(),
            Self::SharedStdio(w) => w.clear_trace_jsonl(),
            Self::Http(w) => w.clear_trace_jsonl(),
        }
    }

    pub fn advance_trace_task_id(&mut self) {
        match self {
            Self::Stdio(w) => w.advance_trace_task_id(),
            Self::SharedStdio(w) => w.advance_trace_task_id(),
            Self::Http(w) => w.advance_trace_task_id(),
        }
    }

    pub fn trace_record(&mut self, record: serde_json::Value) -> Result<()> {
        match self {
            Self::Stdio(w) => w.trace_record(record),
            Self::SharedStdio(w) => w.trace_record(record),
            Self::Http(w) => w.trace_record(record),
        }
    }

    /// Disarm `Drop`-time `DropKvSlot` / `ResetSession` cleanup on resident HTTP handles
    /// (no-op on `Stdio` and `SharedStdio` transports).
    pub fn retain_owned_kv_slots_on_drop(&mut self) {
        match self {
            Self::Stdio(_) | Self::SharedStdio(_) => {}
            Self::Http(w) => w.retain_owned_kv_slots_on_drop(),
        }
    }

    pub fn generate_qwen_deflated_siblings(
        &mut self,
        request: QwenDeflatedSiblingsRequest,
    ) -> Result<GeneratedQwenDeflatedSiblingsOutcome> {
        <Self as WorkerTransport>::generate_qwen_deflated_siblings(self, request)
    }

    pub fn generate_raw_tokens(
        &mut self,
        request: GenerateRawTokensRequest,
    ) -> Result<GeneratedRawTokensOutcome> {
        <Self as WorkerTransport>::generate_raw_tokens(self, request)
    }

    pub fn generate_raw_tokens_batch(
        &mut self,
        request: GenerateRawTokensBatchRequest,
    ) -> Result<GeneratedRawTokensBatchOutcome> {
        <Self as WorkerTransport>::generate_raw_tokens_batch(self, request)
    }

    pub fn inspect_bf16_forward(
        &mut self,
        request: InspectBf16ForwardRequest,
    ) -> Result<InspectedBf16ForwardOutcome> {
        <Self as WorkerTransport>::inspect_bf16_forward(self, request)
    }

    pub fn verify_causal_fork_swap(
        &mut self,
        request: VerifyCausalForkSwapRequest,
    ) -> Result<VerifiedCausalForkSwapOutcome> {
        <Self as WorkerTransport>::verify_causal_fork_swap(self, request)
    }
}

impl WorkerTransport for ConfiguredWorkerClient {
    fn worker_pid(&self) -> Option<u32> {
        self.transport().worker_pid()
    }

    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        self.transport().bank_resolution_policy()
    }

    fn manifest_mode_grammar(&self, mode: Mode) -> Option<GrammarCartridgeSpec> {
        self.transport().manifest_mode_grammar(mode)
    }

    fn provenance(&self) -> RuntimeProvenance {
        self.transport().provenance()
    }

    fn active_kv_slot_id(&self) -> &str {
        self.transport().active_kv_slot_id()
    }

    fn select_kv_slot(&mut self, kv_slot: &str) {
        self.transport_mut().select_kv_slot(kv_slot);
    }

    fn clone_kv_slot(&mut self, src_slot: &str, dst_slot: &str) -> Result<bool> {
        self.transport_mut().clone_kv_slot(src_slot, dst_slot)
    }

    fn clone_kv_slot_with_role(
        &mut self,
        src: &str,
        dst: &str,
        dst_role_bank: Option<CartridgeBank>,
        reprefill_spans: Vec<ReplaySuffixSpan>,
    ) -> Result<ClonedKvSlotOutcome> {
        self.transport_mut()
            .clone_kv_slot_with_role(src, dst, dst_role_bank, reprefill_spans)
    }

    fn drop_kv_slot(&mut self, kv_slot: &str) -> Result<bool> {
        self.transport_mut().drop_kv_slot(kv_slot)
    }

    fn drop_kv_slots_prefix(&mut self, prefix: &str) -> Result<Vec<String>> {
        self.transport_mut().drop_kv_slots_prefix(prefix)
    }

    fn set_frontier_active(&mut self, active: bool, seal: FrontierActiveToken) {
        self.transport_mut().set_frontier_active(active, seal);
    }

    fn set_episode_deadline(&mut self, deadline: Option<Instant>) {
        Self::set_episode_deadline(self, deadline);
    }

    fn set_cancellation_token(&mut self, token: CancellationToken) {
        Self::set_cancellation_token(self, token);
    }

    fn cancel_slots(&mut self, slot_ids: &[String]) {
        self.transport_mut().cancel_slots(slot_ids);
    }

    fn cancel_slot_or_prefix(&mut self, slot_or_prefix: &str) {
        self.transport_mut().cancel_slot_or_prefix(slot_or_prefix);
    }

    delegate_worker_transport_rpc!(via Self::transport_mut);
}
