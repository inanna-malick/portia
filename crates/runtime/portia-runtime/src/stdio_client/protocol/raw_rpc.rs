//! Shared `RawWorkerRpc` substrate seam, `WorkerResponse` error/poison/mismatch decoders,
//! and unified `WorkerTransport` RPC dispatch across stdio, shared-slot, and HTTP clients.

use super::{
    CaptureRequest, ClonedKvSlotOutcome, ConsumeTokenOutcome, GeneratedDeflatedSiblingsOutcome,
    GeneratedQwenDeflatedSiblingsOutcome, GeneratedRawTokensBatchOutcome,
    GeneratedRawTokensOutcome, GeneratedSpanOutcome, InactiveSlotsPagedOutcome,
    InspectedBf16ForwardOutcome, PrefillOutcome, ReplayedDeflatedTurnOutcome,
    ReplayedSnapshotOutcome, SampledTokenOutcome, SpanBatchMemberOutcome, SplicedKvSlotOutcome,
    VerifiedCausalForkSwapOutcome, Visit48SidecarOutcome, WorkerErrorKind, WorkerRequest,
    WorkerResponse,
};
use crate::error::{Result, RuntimeError, WorkerFatalError};
use portia_core::coords::{LayerMap, SiteMap, VisitStepIndex};
use portia_core::exo::{
    Collar4SpliceWireSpec, ExoAnchorKind, ExoDeflatedSiblingsRequest, KvSlotId, ReplaySuffixSpan,
    SnapshotId,
};
use portia_core::relay::protocol::inkling_exo_isa::ExoDeflatedTurnInterventionSpec;
use portia_core::relay::protocol::{
    DeflatedSiblingsWireReply, DeflatedSiblingsWireRequest, ExoIsaTurnRequestSpec,
    GenerateRawTokensBatchRequest, GenerateRawTokensRequest, InspectBf16ForwardRequest,
    QwenDeflatedSiblingsRequest, VerifyCausalForkSwapRequest,
};
use portia_core::relay::RelayPhase;
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, NormalizedWireChunk, PenOwner,
};
use std::path::PathBuf;

/// Slot-binding and frontier-scheduling scope for a worker RPC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::stdio_client) enum RpcScope {
    /// Per-slot forward eligible for `FrontierStdioWorker` batch coalescing.
    SlotForward,
    /// Scalar operation bound to the handle's active `kv_slot`.
    ActiveSlot,
    /// Process-wide / unslotted operation (`kv_slot: None`).
    Global,
}

/// Transport-staged local artifact paths captured before wire serialization and reconciled
/// after receiving the worker reply.
#[derive(Debug, Default)]
pub(in crate::stdio_client) enum PreparedRpcStaging {
    #[default]
    None,
    SpanStates {
        states_out: Option<PathBuf>,
        anchor_kinds: Vec<ExoAnchorKind>,
    },
    SpanBatchStates(Vec<(Option<PathBuf>, Vec<ExoAnchorKind>)>),
    InklingDeflated {
        basis_out: Option<PathBuf>,
        base_states_out: Option<PathBuf>,
        base_anchor_kinds: Vec<ExoAnchorKind>,
    },
    QwenDeflated {
        basis_out: Option<PathBuf>,
        sidecar_out: Option<PathBuf>,
    },
    Visit48Sidecar {
        caller_output_path: PathBuf,
    },
}

#[must_use]
pub(in crate::stdio_client) const fn request_needs_transport_staging(req: &WorkerRequest) -> bool {
    matches!(
        req,
        WorkerRequest::GenerateSpan { .. }
            | WorkerRequest::GenerateSpanBatch { .. }
            | WorkerRequest::GenerateDeflatedSiblings { .. }
            | WorkerRequest::ReplayDeflatedTurn { .. }
            | WorkerRequest::CaptureVisit48Sidecar { .. }
    )
}

/// Classify fatal process poison, per-slot poison, stale mount epochs, and thinking-budget aborts
/// on a raw [`WorkerResponse`] while preserving `UnknownOp` and ordinary `Error` replies for
/// callers that handle capability fallbacks explicitly.
pub(in crate::stdio_client) fn decode_raw_worker_response(
    response: WorkerResponse,
    allow_stale_mount_epoch: bool,
    on_poison: impl FnOnce(&str) -> WorkerFatalError,
) -> Result<WorkerResponse> {
    if let Some(message) = response.poisoned_reason() {
        return Err(on_poison(message).into());
    }
    match response {
        WorkerResponse::Error {
            error_kind: Some(WorkerErrorKind::SlotPoisoned),
            message,
        } => Err(RuntimeError::SlotPoisoned { message }),
        WorkerResponse::Error {
            error_kind: Some(WorkerErrorKind::StaleMountEpoch),
            message,
        } if allow_stale_mount_epoch => Err(RuntimeError::StaleMountEpoch { message }),
        WorkerResponse::ThinkingBudgetAborted {
            phase,
            budget,
            slot_id,
        } => Err(RuntimeError::ThinkingBudgetAborted {
            phase,
            budget,
            slot_id,
        }),
        other => Ok(other),
    }
}

/// Promote residual `WorkerResponse::Error` and `WorkerResponse::UnknownOp` replies into errors.
pub(in crate::stdio_client) fn promote_query_response(
    response: WorkerResponse,
) -> Result<WorkerResponse> {
    match response {
        WorkerResponse::Error { message, .. } => {
            Err(WorkerFatalError::RemoteWorkerError { message }.into())
        }
        WorkerResponse::UnknownOp { op } => Err(WorkerFatalError::UnknownOp { op }.into()),
        other => Ok(other),
    }
}

fn classify_unexpected_response(
    response: WorkerResponse,
    format_mismatch: impl FnOnce(&WorkerResponse) -> String,
) -> RuntimeError {
    if let Some(message) = response.poisoned_reason() {
        return WorkerFatalError::WorkerPoisoned {
            message: message.to_owned(),
        }
        .into();
    }
    match response {
        WorkerResponse::Error {
            error_kind: Some(WorkerErrorKind::SlotPoisoned),
            message,
        } => RuntimeError::SlotPoisoned { message },
        WorkerResponse::Error {
            error_kind: Some(WorkerErrorKind::StaleMountEpoch),
            message,
        } => RuntimeError::StaleMountEpoch { message },
        WorkerResponse::Error {
            error_kind: Some(WorkerErrorKind::WorkerPoisoned),
            message,
        } => WorkerFatalError::WorkerPoisoned { message }.into(),
        WorkerResponse::Error {
            error_kind: Some(WorkerErrorKind::RequestError | WorkerErrorKind::Other) | None,
            message,
        } => WorkerFatalError::RemoteWorkerError { message }.into(),
        WorkerResponse::ThinkingBudgetAborted {
            phase,
            budget,
            slot_id,
        } => RuntimeError::ThinkingBudgetAborted {
            phase,
            budget,
            slot_id,
        },
        WorkerResponse::UnknownOp { op } => WorkerFatalError::UnknownOp { op }.into(),
        other @ (WorkerResponse::EffectiveTokenizerChunk { .. }
        | WorkerResponse::RuntimeMetadata { .. }
        | WorkerResponse::Prefilled { .. }
        | WorkerResponse::SampledToken { .. }
        | WorkerResponse::ConsumedToken { .. }
        | WorkerResponse::GeneratedSpan { .. }
        | WorkerResponse::GeneratedSpanBatch { .. }
        | WorkerResponse::GeneratedSpanBatchPartial { .. }
        | WorkerResponse::GeneratedDeflatedSiblings { .. }
        | WorkerResponse::GeneratedRawTokens { .. }
        | WorkerResponse::GeneratedRawTokensBatch { .. }
        | WorkerResponse::FrontierSlotBatch { .. }
        | WorkerResponse::InspectedBf16Forward { .. }
        | WorkerResponse::CausalForkSwapVerified { .. }
        | WorkerResponse::ReloadedCartridge { .. }
        | WorkerResponse::ReplayedFromSnapshot { .. }
        | WorkerResponse::ReplayedDeflatedTurn { .. }
        | WorkerResponse::KvSlotSpliced { .. }
        | WorkerResponse::CapturedVisit48Sidecar { .. }
        | WorkerResponse::KvSlotCloned { .. }
        | WorkerResponse::KvSlotDropped { .. }
        | WorkerResponse::DroppedKvSlots { .. }
        | WorkerResponse::InactiveSlotsPaged { .. }) => {
            WorkerFatalError::ProtocolMismatch(format_mismatch(&other)).into()
        }
    }
}

pub(in crate::stdio_client) fn unexpected_worker_response(
    expected: &str,
    response: WorkerResponse,
) -> RuntimeError {
    classify_unexpected_response(response, |other| {
        format!("expected {expected} response, got {other:?}")
    })
}

pub(in crate::stdio_client) fn unexpected_control_response(
    op: &str,
    response: WorkerResponse,
) -> RuntimeError {
    classify_unexpected_response(response, |other| {
        format!("unexpected response to {op}: {other:?}")
    })
}

pub(in crate::stdio_client) fn prefill_token_batch_request(
    bank: CartridgeBank,
    pen: PenOwner,
    batches: &[Vec<u32>],
    kv_disposition: KvPrefillDisposition,
    capture: &CaptureRequest,
) -> WorkerRequest {
    WorkerRequest::Prefill {
        bank,
        pen,
        text: NormalizedWireChunk::from_user_prompt_envelope(""),
        token_batches: batches.to_vec(),
        reset_kv: kv_disposition.should_reset_kv(),
        capture_layers: capture.layers.clone(),
        capture_sites: capture.sites.clone(),
        capture_residual: capture.values.includes_residual(),
    }
}

pub(in crate::stdio_client) fn accept_prefill(response: WorkerResponse) -> Result<PrefillOutcome> {
    match response {
        WorkerResponse::Prefilled {
            token_ids,
            captured_layers,
            captured_sites,
            top_token_ids,
        } => Ok(PrefillOutcome {
            token_ids,
            captured_layers,
            captured_sites,
            top_token_ids,
        }),
        other => Err(unexpected_worker_response("Prefilled", other)),
    }
}

pub(in crate::stdio_client) fn accept_prefill_token_batches(
    response: WorkerResponse,
    batches: &[Vec<u32>],
) -> Result<PrefillOutcome> {
    let outcome = accept_prefill(response)?;
    if !outcome.token_ids.iter().eq(batches.iter().flatten()) {
        return Err(WorkerFatalError::ProtocolMismatch(
            "worker acknowledged different replay token IDs".into(),
        )
        .into());
    }
    Ok(outcome)
}

pub(in crate::stdio_client) fn drop_slot(
    target: &str,
    send: impl FnOnce(&WorkerRequest) -> Result<WorkerResponse>,
) -> Result<bool> {
    let req = WorkerRequest::DropKvSlot {
        kv_slot: target.to_string(),
    };
    match send(&req)? {
        WorkerResponse::KvSlotDropped { existed, .. } => Ok(existed),
        WorkerResponse::UnknownOp { .. } | WorkerResponse::Error { .. } => Ok(false),
        other => Err(unexpected_control_response("drop_kv_slot", other)),
    }
}

pub(in crate::stdio_client) fn drop_prefix(
    prefix: &str,
    send: impl FnOnce(&WorkerRequest) -> Result<WorkerResponse>,
) -> Result<Vec<String>> {
    let req = WorkerRequest::DropKvSlotsPrefix {
        prefix: prefix.to_owned(),
    };
    match send(&req)? {
        WorkerResponse::DroppedKvSlots { dropped_slots } => Ok(dropped_slots),
        WorkerResponse::UnknownOp { .. } | WorkerResponse::Error { .. } => Ok(Vec::new()),
        other => Err(unexpected_control_response("drop_kv_slots_prefix", other)),
    }
}

pub(in crate::stdio_client) fn clone_slot(
    src_slot: &str,
    dst_slot: &str,
    dst_role_bank: Option<CartridgeBank>,
    reprefill_spans: Vec<ReplaySuffixSpan>,
    send: impl FnOnce(&WorkerRequest) -> Result<WorkerResponse>,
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
    match send(&req)? {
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
        other => Err(unexpected_control_response("clone_kv_slot", other)),
    }
}

pub(in crate::stdio_client) fn accept_page(
    response: WorkerResponse,
) -> Result<InactiveSlotsPagedOutcome> {
    match response {
        WorkerResponse::InactiveSlotsPaged {
            paged_to_cpu_slots,
            resident_gpu_slots,
        } => Ok(InactiveSlotsPagedOutcome {
            paged_to_cpu_slots,
            resident_gpu_slots,
        }),
        WorkerResponse::UnknownOp { .. } => Ok(InactiveSlotsPagedOutcome::default()),
        other => Err(unexpected_control_response("page_inactive_slots", other)),
    }
}

pub(in crate::stdio_client) fn prepare_stdio_remote_request(
    req: &mut WorkerRequest,
    is_remote: bool,
) -> Result<PreparedRpcStaging> {
    if is_remote {
        match req {
            WorkerRequest::GenerateSpan { spec } => {
                crate::stdio_client::pipes::prepare_remote_safe_turn_spec(spec, true)?;
            }
            WorkerRequest::GenerateSpanBatch { specs } => {
                for spec in specs {
                    crate::stdio_client::pipes::prepare_remote_safe_turn_spec(spec, true)?;
                }
            }
            WorkerRequest::GenerateDeflatedSiblings {
                request: DeflatedSiblingsWireRequest::Inkling(request),
            } => {
                crate::stdio_client::pipes::prepare_remote_safe_deflated_siblings_request(
                    request, true,
                )?;
            }
            WorkerRequest::ReplayDeflatedTurn { intervention, .. } => {
                crate::stdio_client::pipes::prepare_remote_safe_deflated_intervention(
                    intervention,
                    true,
                )?;
            }
            WorkerRequest::RuntimeMetadata { .. }
            | WorkerRequest::EffectiveTokenizerChunk { .. }
            | WorkerRequest::ResetSession
            | WorkerRequest::ResetTaskState
            | WorkerRequest::Prefill { .. }
            | WorkerRequest::SampleToken { .. }
            | WorkerRequest::ConsumeToken { .. }
            | WorkerRequest::GenerateDeflatedSiblings {
                request: DeflatedSiblingsWireRequest::Qwen(_),
            }
            | WorkerRequest::GenerateRawTokens { .. }
            | WorkerRequest::GenerateRawTokensBatch { .. }
            | WorkerRequest::FrontierSlotBatch { .. }
            | WorkerRequest::InspectBf16Forward { .. }
            | WorkerRequest::VerifyCausalForkSwap { .. }
            | WorkerRequest::ReplayFromSnapshot { .. }
            | WorkerRequest::SpliceKvSlot { .. }
            | WorkerRequest::CaptureVisit48Sidecar { .. }
            | WorkerRequest::ReloadCartridgeBundle { .. }
            | WorkerRequest::ReloadCartridge { .. }
            | WorkerRequest::CloneKvSlot { .. }
            | WorkerRequest::DropKvSlot { .. }
            | WorkerRequest::DropKvSlotsPrefix { .. }
            | WorkerRequest::PageInactiveSlots { .. } => {}
        }
    }
    Ok(PreparedRpcStaging::None)
}

/// Internal substrate seam unifying [`crate::stdio_client::StdioQwenWorkerClient`],
/// [`crate::stdio_client::SharedStdioWorkerHandle`], and
/// [`crate::stdio_client::HttpInklingWorkerClient`].
pub(in crate::stdio_client) trait RawWorkerRpc {
    fn default_capture(&self) -> &CaptureRequest;
    fn active_slot_id(&self) -> &str;
    fn send_rpc(&mut self, scope: RpcScope, req: WorkerRequest) -> Result<WorkerResponse>;

    fn query_rpc(&mut self, scope: RpcScope, req: WorkerRequest) -> Result<WorkerResponse> {
        promote_query_response(self.send_rpc(scope, req)?)
    }

    fn prepare_request(&mut self, _req: &mut WorkerRequest) -> Result<PreparedRpcStaging> {
        Ok(PreparedRpcStaging::None)
    }

    fn finish_reply(
        &mut self,
        _staging: PreparedRpcStaging,
        _resp: &mut WorkerResponse,
    ) -> Result<()> {
        Ok(())
    }

    fn effective_capture<'a>(&'a self, explicit: &'a CaptureRequest) -> &'a CaptureRequest {
        if explicit.is_empty() {
            self.default_capture()
        } else {
            explicit
        }
    }

    fn execute_staged_rpc(
        &mut self,
        scope: RpcScope,
        mut req: WorkerRequest,
        check_before_finish: impl FnOnce(&WorkerRequest, &WorkerResponse) -> Result<()>,
    ) -> Result<WorkerResponse> {
        let staging = self.prepare_request(&mut req)?;
        let snapshot = matches!(
            req,
            WorkerRequest::GenerateDeflatedSiblings { .. }
        )
        .then(|| req.clone());
        let mut resp = self.query_rpc(scope, req)?;
        if let Some(ref prepared_req) = snapshot {
            check_before_finish(prepared_req, &resp)?;
        } else {
            check_before_finish(&WorkerRequest::ResetSession, &resp)?;
        }
        self.finish_reply(staging, &mut resp)?;
        Ok(resp)
    }

    fn rpc_reset_session(&mut self) -> Result<()> {
        let _ = self.query_rpc(RpcScope::ActiveSlot, WorkerRequest::ResetSession)?;
        Ok(())
    }

    fn rpc_reset_task_state(&mut self) -> Result<()> {
        match self.send_rpc(RpcScope::ActiveSlot, WorkerRequest::ResetTaskState)? {
            WorkerResponse::Prefilled { .. } | WorkerResponse::UnknownOp { .. } => Ok(()),
            other => Err(unexpected_control_response("reset_task_state", other)),
        }
    }

    fn rpc_page_inactive_slots(
        &mut self,
        active_kv_slots: Vec<KvSlotId>,
    ) -> Result<InactiveSlotsPagedOutcome> {
        accept_page(self.send_rpc(
            RpcScope::Global,
            WorkerRequest::PageInactiveSlots { active_kv_slots },
        )?)
    }

    fn rpc_prefill(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        chunk: NormalizedWireChunk,
        kv_disposition: KvPrefillDisposition,
        capture: &CaptureRequest,
    ) -> Result<PrefillOutcome> {
        let eff = self.effective_capture(capture);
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
        accept_prefill(self.query_rpc(RpcScope::SlotForward, req)?)
    }

    fn rpc_prefill_untraced(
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
        match self.query_rpc(RpcScope::SlotForward, req)? {
            WorkerResponse::Prefilled {
                token_ids,
                top_token_ids,
                ..
            } => Ok(PrefillOutcome {
                token_ids,
                captured_layers: LayerMap::new(),
                captured_sites: SiteMap::new(),
                top_token_ids,
            }),
            other => Err(unexpected_worker_response("Prefilled", other)),
        }
    }

    fn rpc_prefill_token_batches_with_capture(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        batches: &[Vec<u32>],
        kv_disposition: KvPrefillDisposition,
        capture: &CaptureRequest,
    ) -> Result<PrefillOutcome> {
        let req = prefill_token_batch_request(bank, pen, batches, kv_disposition, capture);
        accept_prefill_token_batches(self.query_rpc(RpcScope::SlotForward, req)?, batches)
    }

    fn rpc_sample_token(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        phase: RelayPhase,
        allowed_token_ids: Option<Vec<u32>>,
        grammar_spec: Option<GrammarCartridgeSpec>,
        sampling: Option<crate::ThinkingSampling>,
    ) -> Result<SampledTokenOutcome> {
        let req = WorkerRequest::SampleToken {
            thinking_sampling: sampling,
            bank,
            pen,
            phase,
            allowed_token_ids,
            grammar_spec,
        };
        match self.query_rpc(RpcScope::SlotForward, req)? {
            WorkerResponse::SampledToken {
                token_id,
                token_piece,
                token_ids,
                top_token_ids,
            } => Ok(SampledTokenOutcome {
                token_id,
                token_piece,
                token_ids: if token_ids.is_empty() {
                    vec![token_id]
                } else {
                    token_ids
                },
                top_token_ids,
            }),
            other => Err(unexpected_worker_response("SampledToken", other)),
        }
    }

    fn rpc_consume_token(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        token_id: u32,
        capture: &CaptureRequest,
    ) -> Result<ConsumeTokenOutcome> {
        let eff = self.effective_capture(capture);
        let req = WorkerRequest::ConsumeToken {
            bank,
            pen,
            token_id,
            capture_layers: eff.layers.clone(),
            capture_sites: eff.sites.clone(),
            capture_residual: eff.values.includes_residual(),
        };
        match self.query_rpc(RpcScope::SlotForward, req)? {
            WorkerResponse::ConsumedToken {
                token_ids,
                captured_layers,
                captured_sites,
                top_token_ids,
            }
            | WorkerResponse::Prefilled {
                token_ids,
                captured_layers,
                captured_sites,
                top_token_ids,
            } => Ok(ConsumeTokenOutcome {
                token_ids,
                captured_layers,
                captured_sites,
                top_token_ids,
            }),
            other => Err(unexpected_worker_response("ConsumedToken", other)),
        }
    }

    fn rpc_generate_span(
        &mut self,
        mut spec: ExoIsaTurnRequestSpec,
        capture: &CaptureRequest,
    ) -> Result<GeneratedSpanOutcome> {
        let eff = self.effective_capture(capture);
        if spec.capture_sites.is_empty() && !eff.sites.is_empty() {
            spec.capture_sites = eff.sites.clone();
            spec.capture_residual = eff.values.includes_residual();
        }
        let req = WorkerRequest::GenerateSpan { spec };
        match self.execute_staged_rpc(RpcScope::ActiveSlot, req, |_, _| Ok(()))? {
            WorkerResponse::GeneratedSpan { output } => Ok(output),
            other => Err(unexpected_worker_response("GeneratedSpan", other)),
        }
    }

    fn rpc_generate_span_batch_settled(
        &mut self,
        mut specs: Vec<ExoIsaTurnRequestSpec>,
        capture: &CaptureRequest,
    ) -> Result<Vec<SpanBatchMemberOutcome>> {
        if specs.is_empty() {
            return Ok(Vec::new());
        }
        let eff = self.effective_capture(capture);
        if !eff.sites.is_empty() {
            let (sites, include_residual) = (eff.sites.clone(), eff.values.includes_residual());
            for spec in &mut specs {
                if spec.capture_sites.is_empty() {
                    spec.capture_sites = sites.clone();
                    spec.capture_residual = include_residual;
                }
            }
        }
        let default_slot = self.active_slot_id().to_string();
        let slot_ids: Vec<String> = specs
            .iter()
            .map(|s| {
                s.kv_slot
                    .as_ref()
                    .map_or_else(|| default_slot.clone(), |k| k.as_str().trim().to_string())
            })
            .collect();
        let expected_len = slot_ids.len();
        let req = WorkerRequest::GenerateSpanBatch { specs };
        let resp = self.execute_staged_rpc(RpcScope::ActiveSlot, req, |_, r| {
            if let WorkerResponse::GeneratedSpanBatch { outputs } = r {
                if outputs.len() != expected_len {
                    return Err(WorkerFatalError::ProtocolMismatch(format!(
                        "GeneratedSpanBatch returned {} outputs for {expected_len} requested specs",
                        outputs.len()
                    ))
                    .into());
                }
            } else if let WorkerResponse::GeneratedSpanBatchPartial { outcomes } = r {
                if outcomes.len() != expected_len {
                    return Err(WorkerFatalError::ProtocolMismatch(format!(
                        "GeneratedSpanBatchPartial returned {} outcomes for {expected_len} requested specs",
                        outcomes.len()
                    ))
                    .into());
                }
            }
            Ok(())
        })?;
        match resp {
            WorkerResponse::GeneratedSpanBatch { outputs } => Ok(slot_ids
                .into_iter()
                .zip(outputs)
                .map(|(slot_id, out)| SpanBatchMemberOutcome::Committed {
                    slot_id,
                    output: Box::new(out),
                })
                .collect()),
            WorkerResponse::GeneratedSpanBatchPartial { outcomes } => Ok(outcomes),
            other => Err(unexpected_worker_response("GeneratedSpanBatch", other)),
        }
    }

    fn rpc_generate_deflated_siblings(
        &mut self,
        mut request: ExoDeflatedSiblingsRequest,
    ) -> Result<GeneratedDeflatedSiblingsOutcome> {
        request.validate()?;
        if request.base_turn.capture_sites.is_empty() && !self.default_capture().sites.is_empty() {
            request.base_turn.capture_sites = self.default_capture().sites.clone();
            request.base_turn.capture_residual = self.default_capture().values.includes_residual();
        }
        let req = WorkerRequest::GenerateDeflatedSiblings {
            request: DeflatedSiblingsWireRequest::Inkling(request),
        };
        let resp = self.execute_staged_rpc(RpcScope::ActiveSlot, req, |prepared, r| {
            if let (
                WorkerRequest::GenerateDeflatedSiblings {
                    request: DeflatedSiblingsWireRequest::Inkling(req_ref),
                },
                WorkerResponse::GeneratedDeflatedSiblings {
                    reply: DeflatedSiblingsWireReply::Inkling(rep_ref),
                },
            ) = (prepared, r)
            {
                rep_ref.validate_against(req_ref)?;
            }
            Ok(())
        })?;
        match resp {
            WorkerResponse::GeneratedDeflatedSiblings {
                reply: DeflatedSiblingsWireReply::Inkling(reply),
            } => Ok(reply),
            other => Err(unexpected_worker_response(
                "Inkling GeneratedDeflatedSiblings",
                other,
            )),
        }
    }

    fn rpc_generate_qwen_deflated_siblings(
        &mut self,
        mut request: QwenDeflatedSiblingsRequest,
    ) -> Result<GeneratedQwenDeflatedSiblingsOutcome> {
        request.validate()?;
        if request.qwen_turn.capture_layers.is_empty() && !self.default_capture().layers.is_empty()
        {
            request.qwen_turn.capture_layers = self.default_capture().layers.clone();
            request.qwen_turn.capture_residual = self.default_capture().values.includes_residual();
        }
        let req = WorkerRequest::GenerateDeflatedSiblings {
            request: DeflatedSiblingsWireRequest::Qwen(request),
        };
        let resp = self.execute_staged_rpc(RpcScope::ActiveSlot, req, |prepared, r| {
            if let (
                WorkerRequest::GenerateDeflatedSiblings {
                    request: DeflatedSiblingsWireRequest::Qwen(req_ref),
                },
                WorkerResponse::GeneratedDeflatedSiblings {
                    reply: DeflatedSiblingsWireReply::Qwen(rep_ref),
                },
            ) = (prepared, r)
            {
                rep_ref.validate_against(req_ref)?;
            }
            Ok(())
        })?;
        match resp {
            WorkerResponse::GeneratedDeflatedSiblings {
                reply: DeflatedSiblingsWireReply::Qwen(reply),
            } => Ok(reply),
            other => Err(unexpected_worker_response(
                "Qwen GeneratedDeflatedSiblings",
                other,
            )),
        }
    }

    fn rpc_generate_raw_tokens(
        &mut self,
        request: GenerateRawTokensRequest,
    ) -> Result<GeneratedRawTokensOutcome> {
        request.validate()?;
        let req = WorkerRequest::GenerateRawTokens { request };
        match self.execute_staged_rpc(RpcScope::SlotForward, req, |_, _| Ok(()))? {
            WorkerResponse::GeneratedRawTokens { reply } => Ok(reply),
            other => Err(unexpected_worker_response("GeneratedRawTokens", other)),
        }
    }

    fn rpc_generate_raw_tokens_batch(
        &mut self,
        request: GenerateRawTokensBatchRequest,
    ) -> Result<GeneratedRawTokensBatchOutcome> {
        request.validate()?;
        let req = WorkerRequest::GenerateRawTokensBatch {
            request: request.clone(),
        };
        match self.query_rpc(RpcScope::Global, req)? {
            WorkerResponse::GeneratedRawTokensBatch { reply } => {
                reply.validate_against(&request)?;
                Ok(reply)
            }
            other => Err(unexpected_worker_response("GeneratedRawTokensBatch", other)),
        }
    }

    fn rpc_inspect_bf16_forward(
        &mut self,
        request: InspectBf16ForwardRequest,
    ) -> Result<InspectedBf16ForwardOutcome> {
        request.validate()?;
        let req = WorkerRequest::InspectBf16Forward { request };
        match self.query_rpc(RpcScope::Global, req)? {
            WorkerResponse::InspectedBf16Forward { reply } => Ok(reply),
            other => Err(unexpected_worker_response("InspectedBf16Forward", other)),
        }
    }

    fn rpc_verify_causal_fork_swap(
        &mut self,
        request: VerifyCausalForkSwapRequest,
    ) -> Result<VerifiedCausalForkSwapOutcome> {
        request.validate()?;
        let req = WorkerRequest::VerifyCausalForkSwap { request };
        match self.query_rpc(RpcScope::Global, req)? {
            WorkerResponse::CausalForkSwapVerified { reply } => Ok(reply),
            other => Err(unexpected_worker_response("CausalForkSwapVerified", other)),
        }
    }

    fn rpc_replay_from_snapshot_with_sha(
        &mut self,
        snapshot_id: SnapshotId,
        prefix_unchanged_tokens: usize,
        expected_prefix_sha256: Option<String>,
        suffix_spans: Vec<ReplaySuffixSpan>,
        save_post_replay_snapshot: Option<SnapshotId>,
    ) -> Result<ReplayedSnapshotOutcome> {
        let req = WorkerRequest::ReplayFromSnapshot {
            snapshot_id,
            prefix_unchanged_tokens,
            expected_prefix_sha256,
            suffix_spans,
            save_post_replay_snapshot,
        };
        match self.query_rpc(RpcScope::ActiveSlot, req)? {
            WorkerResponse::ReplayedFromSnapshot {
                snapshot_id,
                prefix_unchanged_tokens,
                replayed_suffix_tokens,
                seq_len_after,
            } => Ok(ReplayedSnapshotOutcome {
                snapshot_id,
                prefix_unchanged_tokens,
                replayed_suffix_tokens,
                seq_len_after,
            }),
            other => Err(unexpected_worker_response("ReplayedFromSnapshot", other)),
        }
    }

    fn rpc_replay_deflated_turn(
        &mut self,
        spans: Vec<ReplaySuffixSpan>,
        intervention: ExoDeflatedTurnInterventionSpec,
        save_post_turn_snapshot: Option<SnapshotId>,
    ) -> Result<ReplayedDeflatedTurnOutcome> {
        intervention
            .validate("WorkerTransport::replay_deflated_turn")
            .map_err(|e| WorkerFatalError::ProtocolMismatch(e.to_string()))?;
        let req = WorkerRequest::ReplayDeflatedTurn {
            spans,
            intervention,
            save_post_turn_snapshot,
        };
        match self.execute_staged_rpc(RpcScope::ActiveSlot, req, |_, _| Ok(()))? {
            WorkerResponse::ReplayedDeflatedTurn { seq_len_after } => {
                Ok(ReplayedDeflatedTurnOutcome { seq_len_after })
            }
            other => Err(unexpected_worker_response("ReplayedDeflatedTurn", other)),
        }
    }

    fn rpc_splice_kv_slot(
        &mut self,
        splice: Collar4SpliceWireSpec,
        replacement_spans: Vec<ReplaySuffixSpan>,
        save_post_splice_snapshot: Option<SnapshotId>,
    ) -> Result<SplicedKvSlotOutcome> {
        let req = WorkerRequest::SpliceKvSlot {
            splice,
            replacement_spans,
            save_post_splice_snapshot,
        };
        match self.query_rpc(RpcScope::ActiveSlot, req)? {
            WorkerResponse::KvSlotSpliced {
                receipt,
                seq_len_after,
            } => Ok(SplicedKvSlotOutcome {
                receipt,
                seq_len_after,
            }),
            other => Err(unexpected_worker_response("KvSlotSpliced", other)),
        }
    }

    fn rpc_capture_visit48_sidecar(
        &mut self,
        output_safetensors_path: PathBuf,
        site_steps: Vec<VisitStepIndex>,
        spans: Vec<ReplaySuffixSpan>,
        top_k_coda_logits: usize,
    ) -> Result<Visit48SidecarOutcome> {
        let req = WorkerRequest::CaptureVisit48Sidecar {
            output_safetensors_path: Some(output_safetensors_path),
            emit_output_blob: false,
            site_steps,
            spans,
            top_k_coda_logits,
        };
        match self.execute_staged_rpc(RpcScope::ActiveSlot, req, |_, _| Ok(()))? {
            WorkerResponse::CapturedVisit48Sidecar {
                output_safetensors_path,
                output_blob_sha256,
                schema_version,
                num_tokens,
                num_visit_steps,
                sha256,
            } => Ok(Visit48SidecarOutcome {
                output_safetensors_path,
                output_blob_sha256,
                schema_version,
                num_tokens,
                num_visit_steps,
                sha256,
            }),
            other => Err(unexpected_worker_response("CapturedVisit48Sidecar", other)),
        }
    }
}

macro_rules! delegate_worker_transport_rpc {
    (@emit $call:path; $(fn $name:ident(&mut $self_id:ident $(, $arg:ident : $ty:ty)*) -> $ret:ty = $target_fn:ident;)*) => {
        $(
            fn $name(&mut $self_id $(, $arg : $ty)*) -> $ret {
                $call($self_id).$target_fn($($arg),*)
            }
        )*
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
    };
    () => {
        delegate_worker_transport_rpc!(@emit std::convert::identity;
            fn reset_session(&mut self) -> Result<()> = rpc_reset_session;
            fn reset_task_state(&mut self) -> Result<()> = rpc_reset_task_state;
            fn page_inactive_slots(&mut self, active_kv_slots: Vec<KvSlotId>) -> Result<InactiveSlotsPagedOutcome> = rpc_page_inactive_slots;
            fn prefill(&mut self, bank: CartridgeBank, pen: PenOwner, chunk: NormalizedWireChunk, kv_disposition: KvPrefillDisposition, capture: &CaptureRequest) -> Result<PrefillOutcome> = rpc_prefill;
            fn prefill_untraced(&mut self, bank: CartridgeBank, pen: PenOwner, chunk: NormalizedWireChunk, kv_disposition: KvPrefillDisposition) -> Result<PrefillOutcome> = rpc_prefill_untraced;
            fn prefill_token_batches_with_capture(&mut self, bank: CartridgeBank, pen: PenOwner, batches: &[Vec<u32>], kv_disposition: KvPrefillDisposition, capture: &CaptureRequest) -> Result<PrefillOutcome> = rpc_prefill_token_batches_with_capture;
            fn sample_token(&mut self, bank: CartridgeBank, pen: PenOwner, phase: RelayPhase, allowed_token_ids: Option<Vec<u32>>, grammar_spec: Option<GrammarCartridgeSpec>, sampling: Option<crate::ThinkingSampling>) -> Result<SampledTokenOutcome> = rpc_sample_token;
            fn consume_token(&mut self, bank: CartridgeBank, pen: PenOwner, token_id: u32, capture: &CaptureRequest) -> Result<ConsumeTokenOutcome> = rpc_consume_token;
            fn generate_span(&mut self, spec: ExoIsaTurnRequestSpec, capture: &CaptureRequest) -> Result<GeneratedSpanOutcome> = rpc_generate_span;
            fn generate_span_batch_settled(&mut self, specs: Vec<ExoIsaTurnRequestSpec>, capture: &CaptureRequest) -> Result<Vec<SpanBatchMemberOutcome>> = rpc_generate_span_batch_settled;
            fn generate_deflated_siblings(&mut self, request: ExoDeflatedSiblingsRequest) -> Result<GeneratedDeflatedSiblingsOutcome> = rpc_generate_deflated_siblings;
            fn generate_qwen_deflated_siblings(&mut self, request: QwenDeflatedSiblingsRequest) -> Result<GeneratedQwenDeflatedSiblingsOutcome> = rpc_generate_qwen_deflated_siblings;
            fn generate_raw_tokens(&mut self, request: GenerateRawTokensRequest) -> Result<GeneratedRawTokensOutcome> = rpc_generate_raw_tokens;
            fn generate_raw_tokens_batch(&mut self, request: GenerateRawTokensBatchRequest) -> Result<GeneratedRawTokensBatchOutcome> = rpc_generate_raw_tokens_batch;
            fn inspect_bf16_forward(&mut self, request: InspectBf16ForwardRequest) -> Result<InspectedBf16ForwardOutcome> = rpc_inspect_bf16_forward;
            fn verify_causal_fork_swap(&mut self, request: VerifyCausalForkSwapRequest) -> Result<VerifiedCausalForkSwapOutcome> = rpc_verify_causal_fork_swap;
            fn replay_from_snapshot_with_sha(&mut self, snapshot_id: SnapshotId, prefix_unchanged_tokens: usize, expected_prefix_sha256: Option<String>, suffix_spans: Vec<ReplaySuffixSpan>, save_post_replay_snapshot: Option<SnapshotId>) -> Result<ReplayedSnapshotOutcome> = rpc_replay_from_snapshot_with_sha;
            fn replay_deflated_turn(&mut self, spans: Vec<ReplaySuffixSpan>, intervention: ExoDeflatedTurnInterventionSpec, save_post_turn_snapshot: Option<SnapshotId>) -> Result<ReplayedDeflatedTurnOutcome> = rpc_replay_deflated_turn;
            fn splice_kv_slot(&mut self, splice: Collar4SpliceWireSpec, replacement_spans: Vec<ReplaySuffixSpan>, save_post_splice_snapshot: Option<SnapshotId>) -> Result<SplicedKvSlotOutcome> = rpc_splice_kv_slot;
            fn capture_visit48_sidecar(&mut self, output_safetensors_path: PathBuf, site_steps: Vec<VisitStepIndex>, spans: Vec<ReplaySuffixSpan>, top_k_coda_logits: usize) -> Result<Visit48SidecarOutcome> = rpc_capture_visit48_sidecar;
        );
    };
    (via $target_mut:path) => {
        delegate_worker_transport_rpc!(@emit $target_mut;
            fn reset_session(&mut self) -> Result<()> = reset_session;
            fn reset_task_state(&mut self) -> Result<()> = reset_task_state;
            fn page_inactive_slots(&mut self, active_kv_slots: Vec<KvSlotId>) -> Result<InactiveSlotsPagedOutcome> = page_inactive_slots;
            fn prefill(&mut self, bank: CartridgeBank, pen: PenOwner, chunk: NormalizedWireChunk, kv_disposition: KvPrefillDisposition, capture: &CaptureRequest) -> Result<PrefillOutcome> = prefill;
            fn prefill_untraced(&mut self, bank: CartridgeBank, pen: PenOwner, chunk: NormalizedWireChunk, kv_disposition: KvPrefillDisposition) -> Result<PrefillOutcome> = prefill_untraced;
            fn prefill_token_batches(&mut self, bank: CartridgeBank, pen: PenOwner, batches: &[Vec<u32>], kv_disposition: KvPrefillDisposition) -> Result<()> = prefill_token_batches;
            fn prefill_token_batches_with_capture(&mut self, bank: CartridgeBank, pen: PenOwner, batches: &[Vec<u32>], kv_disposition: KvPrefillDisposition, capture: &CaptureRequest) -> Result<PrefillOutcome> = prefill_token_batches_with_capture;
            fn sample_token(&mut self, bank: CartridgeBank, pen: PenOwner, phase: RelayPhase, allowed_token_ids: Option<Vec<u32>>, grammar_spec: Option<GrammarCartridgeSpec>, sampling: Option<crate::ThinkingSampling>) -> Result<SampledTokenOutcome> = sample_token;
            fn consume_token(&mut self, bank: CartridgeBank, pen: PenOwner, token_id: u32, capture: &CaptureRequest) -> Result<ConsumeTokenOutcome> = consume_token;
            fn generate_span(&mut self, spec: ExoIsaTurnRequestSpec, capture: &CaptureRequest) -> Result<GeneratedSpanOutcome> = generate_span;
            fn generate_span_batch(&mut self, specs: Vec<ExoIsaTurnRequestSpec>, capture: &CaptureRequest) -> Result<Vec<GeneratedSpanOutcome>> = generate_span_batch;
            fn generate_span_batch_settled(&mut self, specs: Vec<ExoIsaTurnRequestSpec>, capture: &CaptureRequest) -> Result<Vec<SpanBatchMemberOutcome>> = generate_span_batch_settled;
            fn generate_deflated_siblings(&mut self, request: ExoDeflatedSiblingsRequest) -> Result<GeneratedDeflatedSiblingsOutcome> = generate_deflated_siblings;
            fn generate_qwen_deflated_siblings(&mut self, request: QwenDeflatedSiblingsRequest) -> Result<GeneratedQwenDeflatedSiblingsOutcome> = generate_qwen_deflated_siblings;
            fn generate_raw_tokens(&mut self, request: GenerateRawTokensRequest) -> Result<GeneratedRawTokensOutcome> = generate_raw_tokens;
            fn generate_raw_tokens_batch(&mut self, request: GenerateRawTokensBatchRequest) -> Result<GeneratedRawTokensBatchOutcome> = generate_raw_tokens_batch;
            fn inspect_bf16_forward(&mut self, request: InspectBf16ForwardRequest) -> Result<InspectedBf16ForwardOutcome> = inspect_bf16_forward;
            fn verify_causal_fork_swap(&mut self, request: VerifyCausalForkSwapRequest) -> Result<VerifiedCausalForkSwapOutcome> = verify_causal_fork_swap;
            fn replay_from_snapshot_with_sha(&mut self, snapshot_id: SnapshotId, prefix_unchanged_tokens: usize, expected_prefix_sha256: Option<String>, suffix_spans: Vec<ReplaySuffixSpan>, save_post_replay_snapshot: Option<SnapshotId>) -> Result<ReplayedSnapshotOutcome> = replay_from_snapshot_with_sha;
            fn replay_deflated_turn(&mut self, spans: Vec<ReplaySuffixSpan>, intervention: ExoDeflatedTurnInterventionSpec, save_post_turn_snapshot: Option<SnapshotId>) -> Result<ReplayedDeflatedTurnOutcome> = replay_deflated_turn;
            fn splice_kv_slot(&mut self, splice: Collar4SpliceWireSpec, replacement_spans: Vec<ReplaySuffixSpan>, save_post_splice_snapshot: Option<SnapshotId>) -> Result<SplicedKvSlotOutcome> = splice_kv_slot;
            fn capture_visit48_sidecar(&mut self, output_safetensors_path: PathBuf, site_steps: Vec<VisitStepIndex>, spans: Vec<ReplaySuffixSpan>, top_k_coda_logits: usize) -> Result<Visit48SidecarOutcome> = capture_visit48_sidecar;
        );
    };
}

pub(in crate::stdio_client) use delegate_worker_transport_rpc;
