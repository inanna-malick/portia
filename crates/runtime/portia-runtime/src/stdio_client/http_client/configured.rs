//! Unified [`ConfiguredWorkerClient`] sum type multiplexing [`StdioQwenWorkerClient`],
//! [`SharedStdioWorkerHandle`], and [`HttpInklingWorkerClient`] behind [`WorkerTransport`].

use super::HttpInklingWorkerClient;
use crate::error::Result;
use crate::stdio_client::mount_state::RuntimeProvenance;
use crate::stdio_client::pipes::SharedStdioWorkerHandle;
use crate::stdio_client::protocol::{
    CaptureRequest, ClonedKvSlotOutcome, ConsumeTokenOutcome, GeneratedDeflatedSiblingsOutcome,
    GeneratedQwenDeflatedSiblingsOutcome, GeneratedRawTokensBatchOutcome,
    GeneratedRawTokensOutcome, GeneratedSpanOutcome, InactiveSlotsPagedOutcome,
    InspectedBf16ForwardOutcome, PrefillOutcome, ReplayedDeflatedTurnOutcome,
    ReplayedSnapshotOutcome, SampledTokenOutcome, SpanBatchMemberOutcome, SplicedKvSlotOutcome,
    FrontierActiveToken, VerifiedCausalForkSwapOutcome, Visit48SidecarOutcome, WorkerTransport,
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
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, NormalizedWireChunk, Mode,
    PenOwner,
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
        if let Self::Http(w) = self {
            w.set_cancellation_token(token);
        }
    }

    #[must_use]
    pub fn with_episode_deadline(mut self, deadline: Option<Instant>) -> Self {
        self.set_episode_deadline(deadline);
        self
    }

    pub fn set_episode_deadline(&mut self, deadline: Option<Instant>) {
        if let Self::Http(w) = self {
            w.set_episode_deadline(deadline);
        }
    }

    pub fn set_trace_jsonl(&mut self, path: & std::path::Path) -> Result<()> {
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

    fn reset_session(&mut self) -> Result<()> {
        self.transport_mut().reset_session()
    }

    fn reset_task_state(&mut self) -> Result<()> {
        self.transport_mut().reset_task_state()
    }

    fn active_kv_slot_id(&self) -> &str {
        self.transport().active_kv_slot_id()
    }

    fn select_kv_slot(&mut self, kv_slot: &str) {
        self.transport_mut().select_kv_slot(kv_slot)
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
        self.transport_mut().clone_kv_slot_with_role(src, dst, dst_role_bank, reprefill_spans)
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
        if let Self::Http(w) = self {
            w.cancel_remote_slots(slot_ids);
        }
    }

    fn cancel_slot_or_prefix(&mut self, slot_or_prefix: &str) {
        if let Self::Http(w) = self {
            w.cancel_remote_slot_or_prefix(slot_or_prefix);
        }
    }

    fn page_inactive_slots(
        &mut self,
        active_kv_slots: Vec<KvSlotId>,
    ) -> Result<InactiveSlotsPagedOutcome> {
        self.transport_mut().page_inactive_slots(active_kv_slots)
    }

    fn prefill(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        chunk: NormalizedWireChunk,
        kv_disposition: KvPrefillDisposition,
        capture: &CaptureRequest,
    ) -> Result<PrefillOutcome> {
        self.transport_mut().prefill(bank, pen, chunk, kv_disposition, capture)
    }

    fn prefill_untraced(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        chunk: NormalizedWireChunk,
        kv_disposition: KvPrefillDisposition,
    ) -> Result<PrefillOutcome> {
        self.transport_mut().prefill_untraced(bank, pen, chunk, kv_disposition)
    }

    fn prefill_token_batches(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        batches: &[Vec<u32>],
        kv_disposition: KvPrefillDisposition,
    ) -> Result<()> {
        self.transport_mut().prefill_token_batches(bank, pen, batches, kv_disposition)
    }

    fn prefill_token_batches_with_capture(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        batches: &[Vec<u32>],
        kv_disposition: KvPrefillDisposition,
        capture: &CaptureRequest,
    ) -> Result<PrefillOutcome> {
        self.transport_mut().prefill_token_batches_with_capture(bank, pen, batches, kv_disposition, capture)
    }

    fn sample_token(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        phase: RelayPhase,
        allowed_token_ids: Option<Vec<u32>>,
        grammar_spec: Option<GrammarCartridgeSpec>,
        sampling: Option<crate::ThinkingSampling>,
    ) -> Result<SampledTokenOutcome> {
        self.transport_mut().sample_token(
            bank,
            pen,
            phase,
            allowed_token_ids,
            grammar_spec,
            sampling,
        )
    }

    fn consume_token(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        token_id: u32,
        capture: &CaptureRequest,
    ) -> Result<ConsumeTokenOutcome> {
        self.transport_mut().consume_token(bank, pen, token_id, capture)
    }

    fn generate_span(
        &mut self,
        spec: ExoIsaTurnRequestSpec,
        capture: &CaptureRequest,
    ) -> Result<GeneratedSpanOutcome> {
        self.transport_mut().generate_span(spec, capture)
    }

    fn generate_span_batch(
        &mut self,
        specs: Vec<ExoIsaTurnRequestSpec>,
        capture: &CaptureRequest,
    ) -> Result<Vec<GeneratedSpanOutcome>> {
        self.transport_mut().generate_span_batch(specs, capture)
    }

    fn generate_span_batch_settled(
        &mut self,
        specs: Vec<ExoIsaTurnRequestSpec>,
        capture: &CaptureRequest,
    ) -> Result<Vec<SpanBatchMemberOutcome>> {
        self.transport_mut().generate_span_batch_settled(specs, capture)
    }

    fn generate_deflated_siblings(
        &mut self,
        request: ExoDeflatedSiblingsRequest,
    ) -> Result<GeneratedDeflatedSiblingsOutcome> {
        self.transport_mut().generate_deflated_siblings(request)
    }

    fn generate_qwen_deflated_siblings(
        &mut self,
        request: QwenDeflatedSiblingsRequest,
    ) -> Result<GeneratedQwenDeflatedSiblingsOutcome> {
        self.transport_mut().generate_qwen_deflated_siblings(request)
    }

    fn generate_raw_tokens(
        &mut self,
        request: GenerateRawTokensRequest,
    ) -> Result<GeneratedRawTokensOutcome> {
        self.transport_mut().generate_raw_tokens(request)
    }

    fn generate_raw_tokens_batch(
        &mut self,
        request: GenerateRawTokensBatchRequest,
    ) -> Result<GeneratedRawTokensBatchOutcome> {
        self.transport_mut().generate_raw_tokens_batch(request)
    }

    fn inspect_bf16_forward(
        &mut self,
        request: InspectBf16ForwardRequest,
    ) -> Result<InspectedBf16ForwardOutcome> {
        self.transport_mut().inspect_bf16_forward(request)
    }

    fn verify_causal_fork_swap(
        &mut self,
        request: VerifyCausalForkSwapRequest,
    ) -> Result<VerifiedCausalForkSwapOutcome> {
        self.transport_mut().verify_causal_fork_swap(request)
    }

    fn replay_from_snapshot(
        &mut self,
        snapshot_id: SnapshotId,
        prefix_unchanged_tokens: usize,
        suffix_spans: Vec<ReplaySuffixSpan>,
        save_post_replay_snapshot: Option<SnapshotId>,
    ) -> Result<ReplayedSnapshotOutcome> {
        self.replay_from_snapshot_with_sha(
            snapshot_id,
            prefix_unchanged_tokens,
            None,
            suffix_spans,
            save_post_replay_snapshot,
        )
    }

    fn replay_from_snapshot_with_sha(
        &mut self,
        snapshot_id: SnapshotId,
        prefix_unchanged_tokens: usize,
        expected_prefix_sha256: Option<String>,
        suffix_spans: Vec<ReplaySuffixSpan>,
        save_post_replay_snapshot: Option<SnapshotId>,
    ) -> Result<ReplayedSnapshotOutcome> {
        self.transport_mut().replay_from_snapshot_with_sha(
            snapshot_id,
            prefix_unchanged_tokens,
            expected_prefix_sha256,
            suffix_spans,
            save_post_replay_snapshot,
        )
    }

    fn replay_deflated_turn(
        &mut self,
        spans: Vec<ReplaySuffixSpan>,
        intervention: ExoDeflatedTurnInterventionSpec,
        save_post_turn_snapshot: Option<SnapshotId>,
    ) -> Result<ReplayedDeflatedTurnOutcome> {
        self.transport_mut().replay_deflated_turn(spans, intervention, save_post_turn_snapshot)
    }

    fn splice_kv_slot(
        &mut self,
        splice: Collar4SpliceWireSpec,
        replacement_spans: Vec<ReplaySuffixSpan>,
        save_post_splice_snapshot: Option<SnapshotId>,
    ) -> Result<SplicedKvSlotOutcome> {
        self.transport_mut().splice_kv_slot(splice, replacement_spans, save_post_splice_snapshot)
    }

    fn capture_visit48_sidecar(
        &mut self,
        output_safetensors_path: PathBuf,
        site_steps: Vec<VisitStepIndex>,
        spans: Vec<ReplaySuffixSpan>,
        top_k_coda_logits: usize,
    ) -> Result<Visit48SidecarOutcome> {
        self.transport_mut().capture_visit48_sidecar(
            output_safetensors_path,
            site_steps,
            spans,
            top_k_coda_logits,
        )
    }
}
