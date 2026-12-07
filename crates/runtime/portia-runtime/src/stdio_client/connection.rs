use super::protocol::raw_rpc::{
    clone_slot, decode_raw_worker_response, delegate_worker_transport_rpc, drop_prefix, drop_slot,
    prepare_stdio_remote_request, promote_query_response, PreparedRpcStaging, RawWorkerRpc,
    RpcScope,
};
use super::*;

impl StdioQwenWorkerClient {
    pub(super) fn send_raw_rpc_on_slot(
        &mut self,
        kv_slot: Option<&str>,
        req: &WorkerRequest,
    ) -> Result<WorkerResponse> {
        if self.worker_poisoned || self.broken_pipe {
            return Err(WorkerFatalError::WorkerPoisoned {
                message: "the worker is no longer usable".into(),
            }
            .into());
        }
        let mut line = req.to_wire_json_with_slot(kv_slot)?;
        line.push('\n');
        let timeout =
            effective_timeout_for_request(self.rpc_timeout, self.rpc_timeout_explicit, req);
        if let Err(err) = self
            .stdin
            .write_all(line.as_bytes())
            .and_then(|()| self.stdin.flush())
        {
            return Err(self.fail_fatal(WorkerFatalError::PipeWrite(err.to_string())));
        }
        let resp_line = match self.stdout_rx.recv_timeout(timeout) {
            Ok(Ok(s)) => s,
            Ok(Err(io_err)) => {
                return Err(self.fail_fatal(WorkerFatalError::StdoutRead(io_err.to_string())));
            }
            Err(RecvTimeoutError::Timeout) => {
                return Err(self.fail_fatal(WorkerFatalError::Timeout(timeout)));
            }
            Err(RecvTimeoutError::Disconnected) => {
                let tail = self.stderr_tail().join("\n");
                let suffix = if tail.is_empty() {
                    String::new()
                } else {
                    format!(":\n{tail}")
                };
                return Err(self.fail_fatal(WorkerFatalError::UnexpectedEof(suffix)));
            }
        };
        let trimmed = resp_line.trim();
        let val: serde_json::Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                return Err(self.fail_fatal(WorkerFatalError::InvalidWireJson {
                    raw: resp_line,
                    detail: e.to_string(),
                }));
            }
        };
        let explicit_executable_ready = val
            .get("executable_ready")
            .and_then(serde_json::Value::as_bool);
        let explicit_frontier_max_batch_size = val
            .get("frontier_max_batch_size")
            .and_then(serde_json::Value::as_u64)
            .and_then(|cap| usize::try_from(cap).ok())
            .filter(|cap| *cap > 0);
        let response: WorkerResponse = match serde_json::from_value(val) {
            Ok(r) => r,
            Err(e) => {
                return Err(self.fail_fatal(WorkerFatalError::InvalidWireJson {
                    raw: resp_line,
                    detail: e.to_string(),
                }));
            }
        };
        let decoded = decode_raw_worker_response(response, true, |message| {
            self.mark_unhealthy_poisoned();
            WorkerFatalError::WorkerPoisoned {
                message: message.to_owned(),
            }
        })?;
        if matches!(
            req,
            WorkerRequest::RuntimeMetadata { .. } | WorkerRequest::ReloadCartridgeBundle { .. }
        ) {
            self.last_explicit_executable_ready = explicit_executable_ready;
        }
        if matches!(req, WorkerRequest::RuntimeMetadata { .. }) {
            self.frontier_max_batch_size = explicit_frontier_max_batch_size;
        }
        Ok(decoded)
    }

    pub(super) fn send_raw_rpc(&mut self, req: &WorkerRequest) -> Result<WorkerResponse> {
        let slot = self.active_kv_slot.clone();
        self.send_raw_rpc_on_slot(slot.as_deref(), req)
    }

    pub fn query_stdio_worker_on_slot(
        &mut self,
        kv_slot: Option<&str>,
        req: &WorkerRequest,
    ) -> Result<WorkerResponse> {
        promote_query_response(self.send_raw_rpc_on_slot(kv_slot, req)?)
    }

    pub fn query_stdio_worker(&mut self, req: &WorkerRequest) -> Result<WorkerResponse> {
        let slot = self.active_kv_slot.clone();
        self.query_stdio_worker_on_slot(slot.as_deref(), req)
    }

    pub fn clone_kv_slot(&mut self, src_slot: &str, dst_slot: &str) -> Result<bool> {
        self.clone_kv_slot_with_role(src_slot, dst_slot, None, Vec::new())
            .map(|out| out.existed)
    }

    pub fn clone_kv_slot_with_role(
        &mut self,
        src_slot: &str,
        dst_slot: &str,
        dst_role_bank: Option<CartridgeBank>,
        reprefill_spans: Vec<ReplaySuffixSpan>,
    ) -> Result<ClonedKvSlotOutcome> {
        clone_slot(src_slot, dst_slot, dst_role_bank, reprefill_spans, |req| {
            self.send_raw_rpc_on_slot(None, req)
        })
    }

    #[must_use]
    pub const fn is_executable_ready(&self) -> bool {
        self.executable_ready
    }

    #[must_use]
    pub const fn measured_hello(&self) -> Option<&portia_core::MeasuredWorkerHello> {
        self.provenance.measured_hello.as_ref()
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

    pub fn drop_kv_slot(&mut self, kv_slot: &str) -> Result<bool> {
        let trimmed = kv_slot.trim();
        let target = if trimmed.is_empty() {
            "default"
        } else {
            trimmed
        };
        if self.active_kv_slot.as_deref() == Some(target) {
            self.active_kv_slot = None;
        }
        if !self.is_healthy() {
            return Ok(false);
        }
        drop_slot(target, |req| self.send_raw_rpc_on_slot(None, req))
    }

    pub fn drop_kv_slots_prefix(&mut self, prefix: &str) -> Result<Vec<String>> {
        let trimmed = prefix.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        if self
            .active_kv_slot
            .as_deref()
            .is_some_and(|s| s.starts_with(trimmed))
        {
            self.active_kv_slot = None;
        }
        if !self.is_healthy() {
            return Ok(Vec::new());
        }
        drop_prefix(trimmed, |req| self.send_raw_rpc_on_slot(None, req))
    }
}

impl RawWorkerRpc for StdioQwenWorkerClient {
    fn default_capture(&self) -> &CaptureRequest {
        &self.default_capture
    }

    fn active_slot_id(&self) -> &str {
        <Self as WorkerTransport>::active_kv_slot_id(self)
    }

    fn send_rpc(&mut self, scope: RpcScope, req: WorkerRequest) -> Result<WorkerResponse> {
        match scope {
            RpcScope::SlotForward | RpcScope::ActiveSlot => self.send_raw_rpc(&req),
            RpcScope::Global => self.send_raw_rpc_on_slot(None, &req),
        }
    }

    fn prepare_request(&mut self, req: &mut WorkerRequest) -> Result<PreparedRpcStaging> {
        prepare_stdio_remote_request(req, self.is_remote())
    }
}

impl WorkerTransport for StdioQwenWorkerClient {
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

    fn worker_pid(&self) -> Option<u32> {
        Some(Self::worker_pid(self))
    }

    fn active_kv_slot_id(&self) -> &str {
        self.active_kv_slot
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("default")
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
        Self::drop_kv_slot(self, kv_slot)
    }

    fn drop_kv_slots_prefix(&mut self, prefix: &str) -> Result<Vec<String>> {
        Self::drop_kv_slots_prefix(self, prefix)
    }

    delegate_worker_transport_rpc!();
}
