use crate::stdio_client::protocol::raw_rpc::{
    delegate_worker_transport_rpc, prepare_stdio_remote_request, promote_query_response,
    request_needs_transport_staging, PreparedRpcStaging, RawWorkerRpc, RpcScope,
};
use portia_core::RawKvPersistence;

use super::*;

impl SharedStdioWorkerHandle {
    fn track_owned_slots(&mut self, tracked: Vec<String>) {
        if !tracked.is_empty() {
            for sid in tracked {
                self.owned_kv_slots.insert(sid);
            }
            self.slot_closed = false;
        }
    }
}

impl RawWorkerRpc for SharedStdioWorkerHandle {
    fn default_capture(&self) -> &CaptureRequest {
        &self.default_capture
    }

    fn active_slot_id(&self) -> &str {
        <Self as WorkerTransport>::active_kv_slot_id(self)
    }

    fn send_rpc(&mut self, scope: RpcScope, req: WorkerRequest) -> Result<WorkerResponse> {
        match scope {
            RpcScope::SlotForward => self.query_slot_forward(req),
            RpcScope::ActiveSlot => {
                let _parked = self.park_frontier();
                self.inner
                    .connection()
                    .send_raw_rpc_on_slot(Some(&self.kv_slot), &req)
            }
            RpcScope::Global => {
                let _parked = self.park_frontier();
                self.inner.connection().send_raw_rpc_on_slot(None, &req)
            }
        }
    }

    fn query_rpc(&mut self, scope: RpcScope, req: WorkerRequest) -> Result<WorkerResponse> {
        match scope {
            RpcScope::SlotForward => self.query_slot_forward(req),
            RpcScope::ActiveSlot | RpcScope::Global => {
                promote_query_response(self.send_rpc(scope, req)?)
            }
        }
    }

    fn prepare_request(&mut self, req: &mut WorkerRequest) -> Result<PreparedRpcStaging> {
        match req {
            WorkerRequest::GenerateSpanBatch { specs } => {
                for s in specs.iter() {
                    let sid = s.kv_slot.as_ref().map_or_else(
                        || self.kv_slot.clone(),
                        |k| k.as_str().trim().to_string(),
                    );
                    if !sid.is_empty() {
                        self.owned_kv_slots.insert(sid);
                        self.slot_closed = false;
                    }
                }
            }
            WorkerRequest::GenerateDeflatedSiblings {
                request: DeflatedSiblingsWireRequest::Inkling(request),
            } => {
                for sid in &request.target_kv_slots {
                    let clean = sid.as_str().trim();
                    if !clean.is_empty() {
                        self.owned_kv_slots.insert(clean.to_string());
                        self.slot_closed = false;
                    }
                }
            }
            WorkerRequest::GenerateDeflatedSiblings {
                request: DeflatedSiblingsWireRequest::Qwen(request),
            } => {
                if let Some(slot) = request.qwen_turn.kv_slot.as_mut() {
                    let resolved = self.physical_slot(slot.as_str());
                    if !resolved.is_empty() {
                        self.owned_kv_slots.insert(resolved.clone());
                        self.slot_closed = false;
                    }
                    *slot = KvSlotId::new(resolved);
                }
                if let Some(prefix_slot) = request.qwen_turn.prefix_kv_slot.as_mut() {
                    *prefix_slot = KvSlotId::new(self.physical_slot(prefix_slot.as_str()));
                }
                for dst_opt in &mut request.qwen_turn.persist_lane_kv_slots {
                    if let Some(dst) = dst_opt.as_mut() {
                        let resolved = self.physical_slot(dst);
                        self.owned_kv_slots.insert(resolved.clone());
                        self.slot_closed = false;
                        *dst = resolved;
                    }
                }
                if !self.inner.is_http() {
                    return Ok(PreparedRpcStaging::None);
                }
            }
            WorkerRequest::GenerateRawTokens { request } => {
                if let Some(slot) = request.prefix_slot_id.as_mut() {
                    *slot = self.physical_slot(slot);
                }
                if let Some(slot) = request.slot_id.as_mut() {
                    *slot = self.physical_slot(slot);
                }
                if request.kv_persistence == RawKvPersistence::CommitSlot {
                    let target = request.slot_id.as_ref().unwrap_or(&self.kv_slot);
                    self.owned_kv_slots.insert(target.clone());
                    self.slot_closed = false;
                }
                let tracked = if self.inner.is_http() {
                    match self.inner.connection() {
                        physical::Connection::Stdio(_) => Vec::new(),
                        physical::Connection::Http(http) => {
                            http.register_generation_slots_on_slot(Some(&self.kv_slot), req)
                        }
                    }
                } else {
                    Vec::new()
                };
                self.track_owned_slots(tracked);
                return Ok(PreparedRpcStaging::None);
            }
            WorkerRequest::CaptureVisit48Sidecar { .. } if !self.inner.is_http() => {
                return Ok(PreparedRpcStaging::None);
            }
            WorkerRequest::RuntimeMetadata { .. }
            | WorkerRequest::EffectiveTokenizerChunk { .. }
            | WorkerRequest::ResetSession
            | WorkerRequest::ResetTaskState
            | WorkerRequest::Prefill { .. }
            | WorkerRequest::SampleToken { .. }
            | WorkerRequest::ConsumeToken { .. }
            | WorkerRequest::GenerateSpan { .. }
            | WorkerRequest::GenerateRawTokensBatch { .. }
            | WorkerRequest::FrontierSlotBatch { .. }
            | WorkerRequest::InspectBf16Forward { .. }
            | WorkerRequest::VerifyCausalForkSwap { .. }
            | WorkerRequest::ReplayFromSnapshot { .. }
            | WorkerRequest::ReplayDeflatedTurn { .. }
            | WorkerRequest::SpliceKvSlot { .. }
            | WorkerRequest::CaptureVisit48Sidecar { .. }
            | WorkerRequest::ReloadCartridgeBundle { .. }
            | WorkerRequest::ReloadCartridge { .. }
            | WorkerRequest::CloneKvSlot { .. }
            | WorkerRequest::DropKvSlot { .. }
            | WorkerRequest::DropKvSlotsPrefix { .. }
            | WorkerRequest::PageInactiveSlots { .. } => {}
        }

        if !request_needs_transport_staging(req) {
            return Ok(PreparedRpcStaging::None);
        }

        let (staging, tracked) = {
            let _parked = self.park_frontier();
            match self.inner.connection() {
                physical::Connection::Stdio(stdio) => (
                    prepare_stdio_remote_request(req, stdio.is_remote())?,
                    Vec::new(),
                ),
                physical::Connection::Http(http) => {
                    http.prepare_http_request(Some(&self.kv_slot), req)?
                }
            }
        };
        self.track_owned_slots(tracked);
        Ok(staging)
    }

    fn finish_reply(
        &mut self,
        staging: PreparedRpcStaging,
        resp: &mut WorkerResponse,
    ) -> Result<()> {
        if matches!(staging, PreparedRpcStaging::None) || !self.inner.is_http() {
            return Ok(());
        }
        let _parked = self.park_frontier();
        match self.inner.connection() {
            physical::Connection::Stdio(_) => Ok(()),
            physical::Connection::Http(http) => http.finish_http_reply(staging, resp),
        }
    }
}

impl WorkerTransport for SharedStdioWorkerHandle {
    fn worker_pid(&self) -> Option<u32> {
        self.inner.worker_pid()
    }

    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        self.inner.bank_resolution_policy()
    }

    fn manifest_mode_grammar(&self, mode: Mode) -> Option<GrammarCartridgeSpec> {
        self.inner.manifest_mode_grammar(mode)
    }

    fn provenance(&self) -> RuntimeProvenance {
        Self::provenance(self)
    }

    fn set_frontier_active(&mut self, active: bool, _seal: FrontierActiveToken) {
        Self::set_frontier_active(self, active);
    }

    fn active_kv_slot_id(&self) -> &str {
        let trimmed = self.kv_slot.trim();
        if trimmed.is_empty() {
            "default"
        } else {
            trimmed
        }
    }

    fn select_kv_slot(&mut self, kv_slot: &str) {
        Self::select_kv_slot(self, kv_slot);
    }

    fn clone_kv_slot(&mut self, src_slot: &str, dst_slot: &str) -> Result<bool> {
        Self::clone_kv_slot(self, src_slot, dst_slot)
    }

    fn clone_kv_slot_with_role(
        &mut self,
        src: &str,
        dst: &str,
        dst_role_bank: Option<CartridgeBank>,
        reprefill_spans: Vec<ReplaySuffixSpan>,
    ) -> Result<ClonedKvSlotOutcome> {
        Self::clone_kv_slot_with_role(self, src, dst, dst_role_bank, reprefill_spans)
    }

    fn drop_kv_slot(&mut self, kv_slot: &str) -> Result<bool> {
        let target = self.physical_slot(kv_slot);
        let dropped = {
            let _parked = self.park_frontier();
            self.inner.drop_kv_slot(&target)?
        };
        self.owned_kv_slots.remove(&target);
        if self.owned_kv_slots.is_empty() {
            self.slot_closed = true;
        }
        Ok(dropped)
    }

    fn drop_kv_slots_prefix(&mut self, prefix: &str) -> Result<Vec<String>> {
        let trimmed = prefix.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        let qualified = self.physical_slot(trimmed);
        let trimmed = qualified.as_str();
        let matching_owned: Vec<String> = self
            .owned_kv_slots
            .iter()
            .filter(|s| s.starts_with(trimmed))
            .cloned()
            .collect();
        let dropped = {
            let _parked = self.park_frontier();
            let mut dropped = self.inner.drop_kv_slots_prefix(trimmed)?;
            if dropped.is_empty() {
                for slot in &matching_owned {
                    if self.inner.drop_kv_slot(slot)? {
                        dropped.push(slot.clone());
                    }
                }
            }
            dropped
        };
        for slot in matching_owned {
            self.owned_kv_slots.remove(&slot);
        }
        self.slot_closed = self.owned_kv_slots.is_empty();
        Ok(dropped)
    }

    delegate_worker_transport_rpc!();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn stdio_prepare_and_finish_never_acquire_worker_mutex() {
        let stdio = Arc::new(Mutex::new(
            StdioQwenWorkerClient::spawn_shell("cat").unwrap(),
        ));
        let handle = SharedStdioWorkerHandle::qwen_job(Arc::clone(&stdio), 3);
        let held_stdio_lock = stdio.lock().unwrap();

        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut handle = handle;
            let mut raw_req = WorkerRequest::GenerateRawTokens {
                request: GenerateRawTokensRequest {
                    prefix_slot_id: Some("pre_turn".into()),
                    slot_id: Some("branch".into()),
                    kv_persistence: RawKvPersistence::CommitSlot,
                    ..Default::default()
                },
            };
            let raw_staging = RawWorkerRpc::prepare_request(&mut handle, &mut raw_req).unwrap();
            assert!(matches!(raw_staging, PreparedRpcStaging::None));

            let mut visit_req = WorkerRequest::CaptureVisit48Sidecar {
                output_safetensors_path: Some(PathBuf::from("/tmp/unused-visit48.safetensors")),
                emit_output_blob: false,
                site_steps: Vec::new(),
                spans: Vec::new(),
                top_k_coda_logits: 4,
            };
            let visit_staging = RawWorkerRpc::prepare_request(&mut handle, &mut visit_req).unwrap();
            assert!(matches!(visit_staging, PreparedRpcStaging::None));

            let mut dummy_resp = WorkerResponse::UnknownOp { op: String::new() };
            RawWorkerRpc::finish_reply(
                &mut handle,
                PreparedRpcStaging::Visit48Sidecar {
                    caller_output_path: PathBuf::from("/tmp/unused-visit48.safetensors"),
                },
                &mut dummy_resp,
            )
            .unwrap();

            tx.send((handle, raw_req)).unwrap();
        });

        let (handle, prepared_raw) = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("Stdio prepare_request/finish_reply must not block on Mutex<StdioQwenWorkerClient>");
        drop(held_stdio_lock);

        let WorkerRequest::GenerateRawTokens { request } = prepared_raw else {
            panic!("expected GenerateRawTokens");
        };
        assert_eq!(request.prefix_slot_id.as_deref(), Some("nursery.3.pre_turn"));
        assert_eq!(request.slot_id.as_deref(), Some("nursery.3.branch"));
        assert!(handle.owned_kv_slots.contains("nursery.3.branch"));
    }
}
