//! WorkerTransport implementation for HTTP-backed sessions.

use super::http_policy::lock_unpoisoned;
use super::HttpInklingWorkerClient;
use crate::error::{Result, RuntimeError, WorkerFatalError};
use crate::stdio_client::mount_state::RuntimeProvenance;
use crate::stdio_client::protocol::raw_rpc::{
    clone_slot, delegate_worker_transport_rpc, drop_slot, unexpected_control_response,
    PreparedRpcStaging, RawWorkerRpc, RpcScope,
};
use crate::stdio_client::protocol::{
    CaptureRequest, ClonedKvSlotOutcome, ConsumeTokenOutcome, GeneratedDeflatedSiblingsOutcome,
    GeneratedQwenDeflatedSiblingsOutcome, GeneratedRawTokensBatchOutcome,
    GeneratedRawTokensOutcome, GeneratedSpanOutcome, InactiveSlotsPagedOutcome,
    InspectedBf16ForwardOutcome, PrefillOutcome, ReplayedDeflatedTurnOutcome,
    ReplayedSnapshotOutcome, SampledTokenOutcome, SpanBatchMemberOutcome, SplicedKvSlotOutcome,
    VerifiedCausalForkSwapOutcome, Visit48SidecarOutcome, WorkerRequest, WorkerResponse,
    WorkerTransport,
};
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

#[cfg(test)]
mod tests;

impl RawWorkerRpc for HttpInklingWorkerClient {
    fn default_capture(&self) -> &CaptureRequest {
        &self.default_capture
    }

    fn active_slot_id(&self) -> &str {
        <Self as WorkerTransport>::active_kv_slot_id(self)
    }

    fn send_rpc(&mut self, scope: RpcScope, req: WorkerRequest) -> Result<WorkerResponse> {
        let slot = match scope {
            RpcScope::SlotForward | RpcScope::ActiveSlot => self.active_kv_slot.clone(),
            RpcScope::Global => None,
        };
        self.send_raw_rpc_on_slot(slot.as_deref(), &req)
    }

    fn prepare_request(&mut self, req: &mut WorkerRequest) -> Result<PreparedRpcStaging> {
        let slot = self.active_kv_slot.clone();
        let (staging, tracked) = self.prepare_http_request(slot.as_deref(), req)?;
        if !tracked.is_empty() {
            {
                let mut owned = lock_unpoisoned(&self.owned_kv_slots);
                for sid in tracked {
                    owned.insert(sid);
                }
            }
            self.slot_closed
                .store(false, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(staging)
    }

    fn finish_reply(
        &mut self,
        staging: PreparedRpcStaging,
        resp: &mut WorkerResponse,
    ) -> Result<()> {
        self.finish_http_reply(staging, resp)
    }
}

impl WorkerTransport for HttpInklingWorkerClient {
    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        self.mounted_cartridge
            .bank_resolution_policy_for_worker(&self.provenance)
    }

    fn manifest_mode_grammar(&self, mode: Mode) -> Option<GrammarCartridgeSpec> {
        self.manifest_mode_grammars.get(&mode).cloned()
    }

    fn provenance(&self) -> RuntimeProvenance {
        self.provenance.clone()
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
            lock_unpoisoned(&self.owned_kv_slots).insert(trimmed.to_string());
            lock_unpoisoned(&self.core.active_slots_registry).insert(trimmed.to_string());
            self.active_kv_slot = Some(trimmed.to_string());
            self.slot_closed
                .store(false, std::sync::atomic::Ordering::Relaxed);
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
        let outcome = clone_slot(src_slot, dst_slot, dst_role_bank, reprefill_spans, |req| {
            self.send_raw_rpc_on_slot(None, req)
        })?;
        if outcome.existed {
            lock_unpoisoned(&self.owned_kv_slots).insert(outcome.dst_kv_slot.clone());
            lock_unpoisoned(&self.core.active_slots_registry).insert(outcome.dst_kv_slot.clone());
            self.slot_closed
                .store(false, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(outcome)
    }

    fn drop_kv_slot(&mut self, kv_slot: &str) -> Result<bool> {
        let trimmed = kv_slot.trim();
        let target = if trimmed.is_empty() {
            "default"
        } else {
            trimmed
        };
        lock_unpoisoned(&self.owned_kv_slots).remove(target);
        lock_unpoisoned(&self.core.active_slots_registry).remove(target);
        if self.active_kv_slot.as_deref() == Some(target) {
            self.active_kv_slot = None;
        }
        drop_slot(target, |req| self.send_raw_rpc_on_slot(None, req))
    }

    fn drop_kv_slots_prefix(&mut self, prefix: &str) -> Result<Vec<String>> {
        let trimmed = prefix.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        let matching_owned: Vec<String> = {
            let mut owned = lock_unpoisoned(&self.owned_kv_slots);
            let matched: Vec<String> = owned
                .iter()
                .filter(|s| s.starts_with(trimmed))
                .cloned()
                .collect();
            for s in &matched {
                owned.remove(s);
            }
            matched
        };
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
                        Ok(WorkerResponse::KvSlotDropped { existed: true, .. }) => {
                            fallback_dropped.push(s);
                        }
                        Err(
                            err @ RuntimeError::WorkerFatal(WorkerFatalError::WorkerPoisoned {
                                ..
                            }),
                        ) => return Err(err),
                        Ok(_) | Err(_) => {}
                    }
                }
                Ok(fallback_dropped)
            }
            WorkerResponse::Error { .. } => Ok(Vec::new()),
            other => Err(unexpected_control_response("drop_kv_slots_prefix", other)),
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

    delegate_worker_transport_rpc!();
}
