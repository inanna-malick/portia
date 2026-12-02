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
    InspectBf16ForwardRequest, QwenDeflatedSiblingsRequest,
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
}

impl WorkerTransport for ConfiguredWorkerClient {
    fn worker_pid(&self) -> Option<u32> {
        match self {
            Self::Stdio(w) => Some(w.worker_pid()),
            Self::SharedStdio(w) => w.worker_pid(),
            Self::Http(w) => w.worker_pid(),
        }
    }

    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        match self {
            Self::Stdio(w) => WorkerTransport::bank_resolution_policy(w),
            Self::SharedStdio(w) => WorkerTransport::bank_resolution_policy(w),
            Self::Http(w) => WorkerTransport::bank_resolution_policy(w),
        }
    }

    fn manifest_mode_grammar(&self, mode: Mode) -> Option<GrammarCartridgeSpec> {
        match self {
            Self::Stdio(w) => w.manifest_mode_grammar(mode),
            Self::SharedStdio(w) => w.manifest_mode_grammar(mode),
            Self::Http(w) => w.manifest_mode_grammar(mode),
        }
    }

    fn provenance(&self) -> RuntimeProvenance {
        match self {
            Self::Stdio(w) => w.provenance(),
            Self::SharedStdio(w) => w.provenance(),
            Self::Http(w) => w.provenance(),
        }
    }

    fn reset_session(&mut self) -> Result<()> {
        match self {
            Self::Stdio(w) => WorkerTransport::reset_session(w),
            Self::SharedStdio(w) => WorkerTransport::reset_session(w),
            Self::Http(w) => WorkerTransport::reset_session(w),
        }
    }

    fn reset_task_state(&mut self) -> Result<()> {
        match self {
            Self::Stdio(w) => WorkerTransport::reset_task_state(w),
            Self::SharedStdio(w) => WorkerTransport::reset_task_state(w),
            Self::Http(w) => WorkerTransport::reset_task_state(w),
        }
    }

    fn active_kv_slot_id(&self) -> &str {
        match self {
            Self::Stdio(w) => WorkerTransport::active_kv_slot_id(w),
            Self::SharedStdio(w) => WorkerTransport::active_kv_slot_id(w),
            Self::Http(w) => WorkerTransport::active_kv_slot_id(w),
        }
    }

    fn select_kv_slot(&mut self, kv_slot: &str) {
        match self {
            Self::Stdio(w) => WorkerTransport::select_kv_slot(w, kv_slot),
            Self::SharedStdio(w) => WorkerTransport::select_kv_slot(w, kv_slot),
            Self::Http(w) => WorkerTransport::select_kv_slot(w, kv_slot),
        }
    }

    fn clone_kv_slot(&mut self, src_slot: &str, dst_slot: &str) -> Result<bool> {
        match self {
            Self::Stdio(w) => WorkerTransport::clone_kv_slot(w, src_slot, dst_slot),
            Self::SharedStdio(w) => WorkerTransport::clone_kv_slot(w, src_slot, dst_slot),
            Self::Http(w) => WorkerTransport::clone_kv_slot(w, src_slot, dst_slot),
        }
    }

    fn clone_kv_slot_with_role(
        &mut self,
        src: &str,
        dst: &str,
        dst_role_bank: Option<CartridgeBank>,
        reprefill_spans: Vec<ReplaySuffixSpan>,
    ) -> Result<ClonedKvSlotOutcome> {
        match self {
            Self::Stdio(w) => {
                WorkerTransport::clone_kv_slot_with_role(w, src, dst, dst_role_bank, reprefill_spans)
            }
            Self::SharedStdio(w) => {
                WorkerTransport::clone_kv_slot_with_role(w, src, dst, dst_role_bank, reprefill_spans)
            }
            Self::Http(w) => {
                WorkerTransport::clone_kv_slot_with_role(w, src, dst, dst_role_bank, reprefill_spans)
            }
        }
    }

    fn drop_kv_slot(&mut self, kv_slot: &str) -> Result<bool> {
        match self {
            Self::Stdio(w) => WorkerTransport::drop_kv_slot(w, kv_slot),
            Self::SharedStdio(w) => WorkerTransport::drop_kv_slot(w, kv_slot),
            Self::Http(w) => WorkerTransport::drop_kv_slot(w, kv_slot),
        }
    }

    fn drop_kv_slots_prefix(&mut self, prefix: &str) -> Result<Vec<String>> {
        match self {
            Self::Stdio(w) => WorkerTransport::drop_kv_slots_prefix(w, prefix),
            Self::SharedStdio(w) => WorkerTransport::drop_kv_slots_prefix(w, prefix),
            Self::Http(w) => WorkerTransport::drop_kv_slots_prefix(w, prefix),
        }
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
        match self {
            Self::Stdio(w) => WorkerTransport::page_inactive_slots(w, active_kv_slots),
            Self::SharedStdio(w) => WorkerTransport::page_inactive_slots(w, active_kv_slots),
            Self::Http(w) => WorkerTransport::page_inactive_slots(w, active_kv_slots),
        }
    }

    fn prefill(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        chunk: NormalizedWireChunk,
        kv_disposition: KvPrefillDisposition,
        capture: &CaptureRequest,
    ) -> Result<PrefillOutcome> {
        match self {
            Self::Stdio(w) => WorkerTransport::prefill(w, bank, pen, chunk, kv_disposition, capture),
            Self::SharedStdio(w) => {
                WorkerTransport::prefill(w, bank, pen, chunk, kv_disposition, capture)
            }
            Self::Http(w) => WorkerTransport::prefill(w, bank, pen, chunk, kv_disposition, capture),
        }
    }

    fn prefill_untraced(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        chunk: NormalizedWireChunk,
        kv_disposition: KvPrefillDisposition,
    ) -> Result<PrefillOutcome> {
        match self {
            Self::Stdio(w) => WorkerTransport::prefill_untraced(w, bank, pen, chunk, kv_disposition),
            Self::SharedStdio(w) => {
                WorkerTransport::prefill_untraced(w, bank, pen, chunk, kv_disposition)
            }
            Self::Http(w) => WorkerTransport::prefill_untraced(w, bank, pen, chunk, kv_disposition),
        }
    }

    fn prefill_token_batches(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        batches: &[Vec<u32>],
        kv_disposition: KvPrefillDisposition,
    ) -> Result<()> {
        match self {
            Self::Stdio(w) => {
                WorkerTransport::prefill_token_batches(w, bank, pen, batches, kv_disposition)
            }
            Self::SharedStdio(w) => {
                WorkerTransport::prefill_token_batches(w, bank, pen, batches, kv_disposition)
            }
            Self::Http(w) => {
                WorkerTransport::prefill_token_batches(w, bank, pen, batches, kv_disposition)
            }
        }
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
        match self {
            Self::Stdio(w) => {
                WorkerTransport::sample_token(w, bank, pen, phase, allowed_token_ids, grammar_spec, sampling)
            }
            Self::SharedStdio(w) => {
                WorkerTransport::sample_token(w, bank, pen, phase, allowed_token_ids, grammar_spec, sampling)
            }
            Self::Http(w) => {
                WorkerTransport::sample_token(w, bank, pen, phase, allowed_token_ids, grammar_spec, sampling)
            }
        }
    }

    fn consume_token(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        token_id: u32,
        capture: &CaptureRequest,
    ) -> Result<ConsumeTokenOutcome> {
        match self {
            Self::Stdio(w) => WorkerTransport::consume_token(w, bank, pen, token_id, capture),
            Self::SharedStdio(w) => WorkerTransport::consume_token(w, bank, pen, token_id, capture),
            Self::Http(w) => WorkerTransport::consume_token(w, bank, pen, token_id, capture),
        }
    }

    fn generate_span(
        &mut self,
        spec: ExoIsaTurnRequestSpec,
        capture: &CaptureRequest,
    ) -> Result<GeneratedSpanOutcome> {
        match self {
            Self::Stdio(w) => WorkerTransport::generate_span(w, spec, capture),
            Self::SharedStdio(w) => WorkerTransport::generate_span(w, spec, capture),
            Self::Http(w) => WorkerTransport::generate_span(w, spec, capture),
        }
    }

    fn generate_span_batch(
        &mut self,
        specs: Vec<ExoIsaTurnRequestSpec>,
        capture: &CaptureRequest,
    ) -> Result<Vec<GeneratedSpanOutcome>> {
        match self {
            Self::Stdio(w) => WorkerTransport::generate_span_batch(w, specs, capture),
            Self::SharedStdio(w) => WorkerTransport::generate_span_batch(w, specs, capture),
            Self::Http(w) => WorkerTransport::generate_span_batch(w, specs, capture),
        }
    }

    fn generate_span_batch_settled(
        &mut self,
        specs: Vec<ExoIsaTurnRequestSpec>,
        capture: &CaptureRequest,
    ) -> Result<Vec<SpanBatchMemberOutcome>> {
        match self {
            Self::Stdio(w) => WorkerTransport::generate_span_batch_settled(w, specs, capture),
            Self::SharedStdio(w) => WorkerTransport::generate_span_batch_settled(w, specs, capture),
            Self::Http(w) => WorkerTransport::generate_span_batch_settled(w, specs, capture),
        }
    }

    fn generate_deflated_siblings(
        &mut self,
        request: ExoDeflatedSiblingsRequest,
    ) -> Result<GeneratedDeflatedSiblingsOutcome> {
        match self {
            Self::Stdio(w) => WorkerTransport::generate_deflated_siblings(w, request),
            Self::SharedStdio(w) => WorkerTransport::generate_deflated_siblings(w, request),
            Self::Http(w) => WorkerTransport::generate_deflated_siblings(w, request),
        }
    }

    fn generate_qwen_deflated_siblings(
        &mut self,
        request: QwenDeflatedSiblingsRequest,
    ) -> Result<GeneratedQwenDeflatedSiblingsOutcome> {
        match self {
            Self::Stdio(w) => WorkerTransport::generate_qwen_deflated_siblings(w, request),
            Self::SharedStdio(w) => WorkerTransport::generate_qwen_deflated_siblings(w, request),
            Self::Http(w) => WorkerTransport::generate_qwen_deflated_siblings(w, request),
        }
    }

    fn generate_raw_tokens(
        &mut self,
        request: GenerateRawTokensRequest,
    ) -> Result<GeneratedRawTokensOutcome> {
        match self {
            Self::Stdio(w) => WorkerTransport::generate_raw_tokens(w, request),
            Self::SharedStdio(w) => WorkerTransport::generate_raw_tokens(w, request),
            Self::Http(w) => WorkerTransport::generate_raw_tokens(w, request),
        }
    }

    fn generate_raw_tokens_batch(
        &mut self,
        request: GenerateRawTokensBatchRequest,
    ) -> Result<GeneratedRawTokensBatchOutcome> {
        match self {
            Self::Stdio(w) => WorkerTransport::generate_raw_tokens_batch(w, request),
            Self::SharedStdio(w) => WorkerTransport::generate_raw_tokens_batch(w, request),
            Self::Http(w) => WorkerTransport::generate_raw_tokens_batch(w, request),
        }
    }

    fn inspect_bf16_forward(
        &mut self,
        request: InspectBf16ForwardRequest,
    ) -> Result<InspectedBf16ForwardOutcome> {
        match self {
            Self::Stdio(w) => WorkerTransport::inspect_bf16_forward(w, request),
            Self::SharedStdio(w) => WorkerTransport::inspect_bf16_forward(w, request),
            Self::Http(w) => WorkerTransport::inspect_bf16_forward(w, request),
        }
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
        match self {
            Self::Stdio(w) => WorkerTransport::replay_from_snapshot_with_sha(
                w,
                snapshot_id,
                prefix_unchanged_tokens,
                expected_prefix_sha256,
                suffix_spans,
                save_post_replay_snapshot,
            ),
            Self::SharedStdio(w) => WorkerTransport::replay_from_snapshot_with_sha(
                w,
                snapshot_id,
                prefix_unchanged_tokens,
                expected_prefix_sha256,
                suffix_spans,
                save_post_replay_snapshot,
            ),
            Self::Http(w) => WorkerTransport::replay_from_snapshot_with_sha(
                w,
                snapshot_id,
                prefix_unchanged_tokens,
                expected_prefix_sha256,
                suffix_spans,
                save_post_replay_snapshot,
            ),
        }
    }

    fn replay_deflated_turn(
        &mut self,
        spans: Vec<ReplaySuffixSpan>,
        intervention: ExoDeflatedTurnInterventionSpec,
        save_post_turn_snapshot: Option<SnapshotId>,
    ) -> Result<ReplayedDeflatedTurnOutcome> {
        match self {
            Self::Stdio(w) => {
                WorkerTransport::replay_deflated_turn(w, spans, intervention, save_post_turn_snapshot)
            }
            Self::SharedStdio(w) => {
                WorkerTransport::replay_deflated_turn(w, spans, intervention, save_post_turn_snapshot)
            }
            Self::Http(w) => {
                WorkerTransport::replay_deflated_turn(w, spans, intervention, save_post_turn_snapshot)
            }
        }
    }

    fn splice_kv_slot(
        &mut self,
        splice: Collar4SpliceWireSpec,
        replacement_spans: Vec<ReplaySuffixSpan>,
        save_post_splice_snapshot: Option<SnapshotId>,
    ) -> Result<SplicedKvSlotOutcome> {
        match self {
            Self::Stdio(w) => WorkerTransport::splice_kv_slot(
                w,
                splice,
                replacement_spans,
                save_post_splice_snapshot,
            ),
            Self::SharedStdio(w) => WorkerTransport::splice_kv_slot(
                w,
                splice,
                replacement_spans,
                save_post_splice_snapshot,
            ),
            Self::Http(w) => WorkerTransport::splice_kv_slot(
                w,
                splice,
                replacement_spans,
                save_post_splice_snapshot,
            ),
        }
    }

    fn capture_visit48_sidecar(
        &mut self,
        output_safetensors_path: PathBuf,
        site_steps: Vec<VisitStepIndex>,
        spans: Vec<ReplaySuffixSpan>,
        top_k_coda_logits: usize,
    ) -> Result<Visit48SidecarOutcome> {
        match self {
            Self::Stdio(w) => WorkerTransport::capture_visit48_sidecar(
                w,
                output_safetensors_path,
                site_steps,
                spans,
                top_k_coda_logits,
            ),
            Self::SharedStdio(w) => WorkerTransport::capture_visit48_sidecar(
                w,
                output_safetensors_path,
                site_steps,
                spans,
                top_k_coda_logits,
            ),
            Self::Http(w) => WorkerTransport::capture_visit48_sidecar(
                w,
                output_safetensors_path,
                site_steps,
                spans,
                top_k_coda_logits,
            ),
        }
    }
}
