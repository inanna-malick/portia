//! WorkerTransport implementation for HTTP-backed sessions.

use super::http_policy::lock_unpoisoned;
use super::HttpInklingWorkerClient;
use crate::error::{Result, RuntimeError, WorkerFatalError};
use crate::stdio_client::mount_state::RuntimeProvenance;
use crate::stdio_client::pipes::merge_legacy_capture;
use crate::stdio_client::protocol::{
    CaptureRequest, ClonedKvSlotOutcome, ConsumeTokenOutcome, GeneratedDeflatedSiblingsOutcome,
    GeneratedQwenDeflatedSiblingsOutcome, GeneratedRawTokensBatchOutcome,
    GeneratedRawTokensOutcome, GeneratedSpanOutcome, InactiveSlotsPagedOutcome,
    InspectedBf16ForwardOutcome, PrefillOutcome, ReplayedDeflatedTurnOutcome,
    ReplayedSnapshotOutcome, SampledTokenOutcome, SpanBatchMemberOutcome, SplicedKvSlotOutcome,
    Visit48SidecarOutcome, WorkerRequest, WorkerResponse, WorkerTransport,
};
use portia_core::coords::LayerMap;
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

mod batch_settle;
mod replay;

impl WorkerTransport for HttpInklingWorkerClient {
    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        self.mounted_cartridge.bank_resolution_policy()
    }
    fn manifest_mode_grammar(&self, mode: Mode) -> Option<GrammarCartridgeSpec> {
        self.manifest_mode_grammars.get(&mode).cloned()
    }
    fn provenance(&self) -> RuntimeProvenance {
        self.provenance.clone()
    }

    fn reset_session(&mut self) -> Result<()> {
        let slot = self.active_kv_slot.clone();
        let _ = self.query_http_worker_on_slot(slot.as_deref(), &WorkerRequest::ResetSession)?;
        Ok(())
    }

    fn reset_task_state(&mut self) -> Result<()> {
        let slot = self.active_kv_slot.clone();
        match self.send_raw_rpc_on_slot(slot.as_deref(), &WorkerRequest::ResetTaskState)? {
            WorkerResponse::Prefilled { .. } | WorkerResponse::UnknownOp { .. } => Ok(()),
            WorkerResponse::Error { message, .. } => {
                Err(WorkerFatalError::RemoteWorkerError { message }.into())
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "unexpected response to reset_task_state: {other:?}"
            ))
            .into()),
        }
    }

    fn active_kv_slot_id(&self) -> &str {
        self.active_kv_slot
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("default")
    }

    fn select_kv_slot(&mut self, kv_slot: &str) {
        let trimmed = kv_slot.trim();
        if trimmed.is_empty() {
            self.active_kv_slot = None;
        } else {
            self.owned_kv_slots.insert(trimmed.to_string());
            lock_unpoisoned(&self.core.active_slots_registry).insert(trimmed.to_string());
            self.active_kv_slot = Some(trimmed.to_string());
            self.slot_closed = false;
        }
    }

    fn clone_kv_slot(&mut self, src_slot: &str, dst_slot: &str) -> Result<bool> {
        self.clone_kv_slot_with_role(src_slot, dst_slot, None, Vec::new())
            .map(|out| out.existed)
    }

    fn clone_kv_slot_with_role(
        &mut self,
        src_slot: &str,
        dst_slot: &str,
        dst_role_bank: Option<CartridgeBank>,
        reprefill_spans: Vec<ReplaySuffixSpan>,
    ) -> Result<ClonedKvSlotOutcome> {
        let src_trimmed = src_slot.trim();
        let dst_trimmed = dst_slot.trim();
        if dst_trimmed.is_empty() {
            return Err(RuntimeError::invalid_transition(
                "clone_kv_slot requires a non-empty dst_slot",
            ));
        }
        let resolved_src = if src_trimmed.is_empty() {
            "default".to_string()
        } else {
            src_trimmed.to_string()
        };
        let req = WorkerRequest::CloneKvSlot {
            src_kv_slot: resolved_src.clone(),
            dst_kv_slot: dst_trimmed.to_string(),
            dst_role_bank,
            reprefill_spans,
        };
        match self.send_raw_rpc_on_slot(None, &req)? {
            WorkerResponse::KvSlotCloned {
                src_kv_slot,
                dst_kv_slot,
                existed,
                reprefilled,
                seq_len,
                prefix_sha256,
            } => {
                if src_kv_slot.trim() != resolved_src || dst_kv_slot.trim() != dst_trimmed {
                    return Err(WorkerFatalError::ProtocolMismatch(format!(
                        "clone_kv_slot echoed mismatched slot IDs: requested ({resolved_src:?} -> {dst_trimmed:?}), got ({src_kv_slot:?} -> {dst_kv_slot:?})"
                    ))
                    .into());
                }
                if existed {
                    self.owned_kv_slots.insert(dst_kv_slot.clone());
                    lock_unpoisoned(&self.core.active_slots_registry).insert(dst_kv_slot.clone());
                    self.slot_closed = false;
                }
                Ok(ClonedKvSlotOutcome {
                    src_kv_slot,
                    dst_kv_slot,
                    existed,
                    reprefilled,
                    seq_len,
                    prefix_sha256,
                })
            }
            WorkerResponse::UnknownOp { .. } => Ok(ClonedKvSlotOutcome {
                src_kv_slot: resolved_src,
                dst_kv_slot: dst_trimmed.to_string(),
                existed: false,
                reprefilled: false,
                seq_len: 0,
                prefix_sha256: None,
            }),
            WorkerResponse::Error { message, .. } => {
                Err(WorkerFatalError::RemoteWorkerError { message }.into())
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "unexpected response to clone_kv_slot: {other:?}"
            ))
            .into()),
        }
    }

    fn drop_kv_slot(&mut self, kv_slot: &str) -> Result<bool> {
        let trimmed = kv_slot.trim();
        let target = if trimmed.is_empty() {
            "default"
        } else {
            trimmed
        };
        self.owned_kv_slots.remove(target);
        lock_unpoisoned(&self.core.active_slots_registry).remove(target);
        if self.active_kv_slot.as_deref() == Some(target) {
            self.active_kv_slot = None;
        }
        let req = WorkerRequest::DropKvSlot {
            kv_slot: target.to_string(),
        };
        match self.send_raw_rpc_on_slot(None, &req)? {
            WorkerResponse::KvSlotDropped { existed, .. } => Ok(existed),
            WorkerResponse::UnknownOp { .. } | WorkerResponse::Error { .. } => Ok(false),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "unexpected response to drop_kv_slot: {other:?}"
            ))
            .into()),
        }
    }

    fn drop_kv_slots_prefix(&mut self, prefix: &str) -> Result<Vec<String>> {
        let trimmed = prefix.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        let matching_owned: Vec<String> = self
            .owned_kv_slots
            .iter()
            .filter(|s| s.starts_with(trimmed))
            .cloned()
            .collect();
        for s in &matching_owned {
            self.owned_kv_slots.remove(s);
        }
        lock_unpoisoned(&self.core.active_slots_registry).retain(|s| !s.starts_with(trimmed));
        if self
            .active_kv_slot
            .as_deref()
            .is_some_and(|s| s.starts_with(trimmed))
        {
            self.active_kv_slot = None;
        }
        let req = WorkerRequest::DropKvSlotsPrefix {
            prefix: trimmed.to_string(),
        };
        match self.send_raw_rpc_on_slot(None, &req)? {
            WorkerResponse::DroppedKvSlots { dropped_slots } => Ok(dropped_slots),
            WorkerResponse::UnknownOp { .. } => {
                let mut fallback_dropped = Vec::new();
                for s in matching_owned {
                    let single_req = WorkerRequest::DropKvSlot { kv_slot: s.clone() };
                    match self.send_raw_rpc_on_slot(None, &single_req) {
                        Ok(WorkerResponse::KvSlotDropped { existed: true, .. }) => fallback_dropped.push(s),
                        Err(err @ RuntimeError::WorkerFatal(WorkerFatalError::WorkerPoisoned { .. })) => return Err(err),
                        Ok(_) | Err(_) => {}
                    }
                }
                Ok(fallback_dropped)
            }
            WorkerResponse::Error { .. } => Ok(Vec::new()),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "unexpected response to drop_kv_slots_prefix: {other:?}"
            ))
            .into()),
        }
    }

    fn set_episode_deadline(&mut self, deadline: Option<Instant>) {
        Self::set_episode_deadline(self, deadline);
    }

    fn set_cancellation_token(&mut self, token: CancellationToken) {
        Self::set_cancellation_token(self, token);
    }

    fn cancel_slots(&mut self, slot_ids: &[String]) {
        self.cancel_remote_slots(slot_ids);
    }

    fn cancel_slot_or_prefix(&mut self, slot_or_prefix: &str) {
        self.cancel_remote_slot_or_prefix(slot_or_prefix);
    }

    fn page_inactive_slots(
        &mut self,
        active_kv_slots: Vec<KvSlotId>,
    ) -> Result<InactiveSlotsPagedOutcome> {
        let req = WorkerRequest::PageInactiveSlots { active_kv_slots };
        match self.send_raw_rpc_on_slot(None, &req)? {
            WorkerResponse::InactiveSlotsPaged {
                paged_to_cpu_slots,
                resident_gpu_slots,
            } => Ok(InactiveSlotsPagedOutcome {
                paged_to_cpu_slots,
                resident_gpu_slots,
            }),
            WorkerResponse::UnknownOp { .. } => Ok(InactiveSlotsPagedOutcome::default()),
            WorkerResponse::Error { message, .. } => {
                Err(WorkerFatalError::RemoteWorkerError { message }.into())
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "unexpected response to page_inactive_slots: {other:?}"
            ))
            .into()),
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
        let eff = self.effective_capture(capture);
        let fb = eff.layers.first().copied();
        let req = WorkerRequest::Prefill {
            token_batches: Vec::new(),
            bank,
            pen,
            text: chunk,
            reset_kv: kv_disposition.should_reset_kv(),
            capture_layers: eff.layers.clone(),
            capture_sites: eff.sites.clone(),
            capture_residual: eff.values.includes_residual(),
        };
        let slot = self.active_kv_slot.clone();
        match self.query_http_worker_on_slot(slot.as_deref(), &req)? {
            WorkerResponse::Prefilled {
                token_ids,
                captured_layers,
                captured_sites,
                captured_pre_mlp,
                top_token_ids,
            } => Ok(PrefillOutcome {
                token_ids,
                captured_layers: merge_legacy_capture(captured_layers, captured_pre_mlp, fb),
                captured_sites,
                top_token_ids,
            }),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected Prefilled response, got {other:?}"
            ))
            .into()),
        }
    }

    fn prefill_untraced(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        chunk: NormalizedWireChunk,
        kv_disposition: KvPrefillDisposition,
    ) -> Result<PrefillOutcome> {
        let req = WorkerRequest::Prefill {
            token_batches: Vec::new(),
            bank,
            pen,
            text: chunk,
            reset_kv: kv_disposition.should_reset_kv(),
            capture_layers: Vec::new(),
            capture_sites: Vec::new(),
            capture_residual: false,
        };
        let slot = self.active_kv_slot.clone();
        match self.query_http_worker_on_slot(slot.as_deref(), &req)? {
            WorkerResponse::Prefilled {
                token_ids,
                top_token_ids,
                ..
            } => Ok(PrefillOutcome {
                token_ids,
                captured_layers: LayerMap::new(),
                captured_sites: portia_core::coords::SiteMap::new(),
                top_token_ids,
            }),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected Prefilled response, got {other:?}"
            ))
            .into()),
        }
    }

    fn prefill_token_batches(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        batches: &[Vec<u32>],
        kv_disposition: KvPrefillDisposition,
    ) -> Result<()> {
        let req = WorkerRequest::Prefill {
            bank,
            pen,
            text: NormalizedWireChunk::from_user_prompt_envelope(""),
            token_batches: batches.to_vec(),
            reset_kv: kv_disposition.should_reset_kv(),
            capture_layers: Vec::new(),
            capture_sites: Vec::new(),
            capture_residual: false,
        };
        let slot = self.active_kv_slot.clone();
        match self.query_http_worker_on_slot(slot.as_deref(), &req)? {
            WorkerResponse::Prefilled { token_ids, .. }
                if token_ids.iter().eq(batches.iter().flatten()) =>
            {
                Ok(())
            }
            WorkerResponse::Prefilled { .. } => Err(WorkerFatalError::ProtocolMismatch(
                "HTTP worker acknowledged different replay token IDs".into(),
            )
            .into()),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected Prefilled response, got {other:?}"
            ))
            .into()),
        }
    }

    fn sample_token(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        phase: RelayPhase,
        allowed_token_ids: Option<Vec<u32>>,
        grammar_spec: Option<GrammarCartridgeSpec>,
    ) -> Result<SampledTokenOutcome> {
        let req = WorkerRequest::SampleToken {
            bank,
            pen,
            phase,
            allowed_token_ids,
            grammar_spec,
        };
        let slot = self.active_kv_slot.clone();
        match self.query_http_worker_on_slot(slot.as_deref(), &req)? {
            WorkerResponse::SampledToken {
                token_id,
                token_piece,
                token_ids,
                top_token_ids,
            } => {
                let resolved_ids = if token_ids.is_empty() {
                    vec![token_id]
                } else {
                    token_ids
                };
                Ok(SampledTokenOutcome {
                    token_id,
                    token_piece,
                    token_ids: resolved_ids,
                    top_token_ids,
                })
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected SampledToken response, got {other:?}"
            ))
            .into()),
        }
    }

    fn consume_token(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        token_id: u32,
        capture: &CaptureRequest,
    ) -> Result<ConsumeTokenOutcome> {
        let eff = self.effective_capture(capture);
        let fb = eff.layers.first().copied();
        let req = WorkerRequest::ConsumeToken {
            bank,
            pen,
            token_id,
            capture_layers: eff.layers.clone(),
            capture_sites: eff.sites.clone(),
            capture_residual: eff.values.includes_residual(),
        };
        let slot = self.active_kv_slot.clone();
        match self.query_http_worker_on_slot(slot.as_deref(), &req)? {
            WorkerResponse::ConsumedToken {
                token_ids,
                captured_layers,
                captured_sites,
                captured_pre_mlp,
                top_token_ids,
            }
            | WorkerResponse::Prefilled {
                token_ids,
                captured_layers,
                captured_sites,
                captured_pre_mlp,
                top_token_ids,
            } => Ok(ConsumeTokenOutcome {
                token_ids,
                captured_layers: merge_legacy_capture(captured_layers, captured_pre_mlp, fb),
                captured_sites,
                top_token_ids,
            }),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected ConsumedToken response, got {other:?}"
            ))
            .into()),
        }
    }

    fn generate_span(
        &mut self,
        mut spec: ExoIsaTurnRequestSpec,
        capture: &CaptureRequest,
    ) -> Result<GeneratedSpanOutcome> {
        let eff = self.effective_capture(capture);
        if spec.capture_sites.is_empty() && !eff.sites.is_empty() {
            spec.capture_sites = eff.sites.clone();
            spec.capture_residual = eff.values.includes_residual();
        }
        let anchor_kinds = spec.capture_anchor_kinds.clone();
        let requested_states_out = self.prepare_http_turn_spec(&mut spec)?;
        let req = WorkerRequest::GenerateSpan { spec };
        let slot = self.active_kv_slot.clone();
        match self.query_http_worker_on_slot(slot.as_deref(), &req)? {
            WorkerResponse::GeneratedSpan { mut output } => {
                if let (Some(out_p), Some(sha)) =
                    (requested_states_out, output.states_blob_sha256.clone())
                {
                    self.append_states_blob_and_rebase_output(
                        &sha,
                        &out_p,
                        &anchor_kinds,
                        &mut output,
                    )?;
                }
                Ok(output)
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected GeneratedSpan response, got {other:?}"
            ))
            .into()),
        }
    }

    fn generate_span_batch_settled(
        &mut self,
        specs: Vec<ExoIsaTurnRequestSpec>,
        capture: &CaptureRequest,
    ) -> Result<Vec<SpanBatchMemberOutcome>> {
        self.http_generate_span_batch_settled(specs, capture)
    }

    fn generate_span_batch(
        &mut self,
        specs: Vec<ExoIsaTurnRequestSpec>,
        capture: &CaptureRequest,
    ) -> Result<Vec<GeneratedSpanOutcome>> {
        self.http_generate_span_batch(specs, capture)
    }

    fn generate_deflated_siblings(
        &mut self,
        request: ExoDeflatedSiblingsRequest,
    ) -> Result<GeneratedDeflatedSiblingsOutcome> {
        self.http_generate_deflated_siblings(request)
    }

    fn generate_qwen_deflated_siblings(
        &mut self,
        request: QwenDeflatedSiblingsRequest,
    ) -> Result<GeneratedQwenDeflatedSiblingsOutcome> {
        self.http_generate_qwen_deflated_siblings(request)
    }

    fn replay_from_snapshot(
        &mut self,
        snapshot_id: SnapshotId,
        prefix_unchanged_tokens: usize,
        suffix_spans: Vec<ReplaySuffixSpan>,
        save_post_replay_snapshot: Option<SnapshotId>,
    ) -> Result<ReplayedSnapshotOutcome> {
        self.http_replay_from_snapshot(
            snapshot_id,
            prefix_unchanged_tokens,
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
        self.http_replay_from_snapshot_with_sha(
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
        self.http_replay_deflated_turn(spans, intervention, save_post_turn_snapshot)
    }

    fn splice_kv_slot(
        &mut self,
        splice: Collar4SpliceWireSpec,
        replacement_spans: Vec<ReplaySuffixSpan>,
        save_post_splice_snapshot: Option<SnapshotId>,
    ) -> Result<SplicedKvSlotOutcome> {
        self.http_splice_kv_slot(splice, replacement_spans, save_post_splice_snapshot)
    }

    fn capture_visit48_sidecar(
        &mut self,
        caller_output_path: PathBuf,
        site_steps: Vec<VisitStepIndex>,
        spans: Vec<ReplaySuffixSpan>,
        top_k_coda_logits: usize,
    ) -> Result<Visit48SidecarOutcome> {
        self.http_capture_visit48_sidecar(caller_output_path, site_steps, spans, top_k_coda_logits)
    }

    fn generate_raw_tokens(
        &mut self,
        request: GenerateRawTokensRequest,
    ) -> Result<GeneratedRawTokensOutcome> {
        request.validate()?;
        let req = WorkerRequest::GenerateRawTokens { request };
        let slot = self.active_kv_slot.clone();
        match self.query_http_worker_on_slot(slot.as_deref(), &req)? {
            WorkerResponse::GeneratedRawTokens { reply } => Ok(reply),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected GeneratedRawTokens response, got {other:?}"
            ))
            .into()),
        }
    }

    fn generate_raw_tokens_batch(
        &mut self,
        request: GenerateRawTokensBatchRequest,
    ) -> Result<GeneratedRawTokensBatchOutcome> {
        request.validate()?;
        let req = WorkerRequest::GenerateRawTokensBatch {
            request: request.clone(),
        };
        match self.query_http_worker_on_slot(None, &req)? {
            WorkerResponse::GeneratedRawTokensBatch { reply } => {
                reply.validate_against(&request)?;
                Ok(reply)
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected GeneratedRawTokensBatch response, got {other:?}"
            ))
            .into()),
        }
    }

    fn inspect_bf16_forward(
        &mut self,
        request: InspectBf16ForwardRequest,
    ) -> Result<InspectedBf16ForwardOutcome> {
        request.validate()?;
        let req = WorkerRequest::InspectBf16Forward { request };
        match self.query_http_worker_on_slot(None, &req)? {
            WorkerResponse::InspectedBf16Forward { reply } => Ok(reply),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected InspectedBf16Forward response, got {other:?}"
            ))
            .into()),
        }
    }
}
