use super::*;

pub(super) fn prefill_token_batch_request(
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

pub(super) fn accept_prefill(response: WorkerResponse) -> Result<PrefillOutcome> {
    match response {
        WorkerResponse::Prefilled { token_ids, captured_layers, captured_sites, top_token_ids } => {
            Ok(PrefillOutcome { token_ids, captured_layers, captured_sites, top_token_ids })
        }
        other => Err(WorkerFatalError::ProtocolMismatch(format!(
            "expected Prefilled response, got {other:?}"
        ))
        .into()),
    }
}

pub(super) fn accept_prefill_token_batches(
    response: WorkerResponse,
    batches: &[Vec<u32>],
) -> Result<PrefillOutcome> {
    let outcome = accept_prefill(response)?;
    if !outcome.token_ids.iter().eq(batches.iter().flatten()) {
        return Err(WorkerFatalError::ProtocolMismatch(
            "worker acknowledged different replay token IDs".into(),
        ).into());
    }
    Ok(outcome)
}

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
            self.broken_pipe = true;
            self.kill_child_tree();
            return Err(WorkerFatalError::PipeWrite(err.to_string()).into());
        }
        let resp_line = match self.stdout_rx.recv_timeout(timeout) {
            Ok(Ok(s)) => s,
            Ok(Err(io_err)) => {
                self.broken_pipe = true;
                return Err(WorkerFatalError::StdoutRead(io_err.to_string()).into());
            }
            Err(RecvTimeoutError::Timeout) => {
                self.broken_pipe = true;
                self.kill_child_tree();
                return Err(WorkerFatalError::Timeout(timeout).into());
            }
            Err(RecvTimeoutError::Disconnected) => {
                self.broken_pipe = true;
                let tail = self.stderr_tail().join("\n");
                let suffix = if tail.is_empty() {
                    String::new()
                } else {
                    format!(":\n{tail}")
                };
                return Err(WorkerFatalError::UnexpectedEof(suffix).into());
            }
        };
        let trimmed = resp_line.trim();
        let val: serde_json::Value =
            serde_json::from_str(trimmed).map_err(|e| WorkerFatalError::InvalidWireJson {
                raw: resp_line.clone(),
                detail: e.to_string(),
            })?;
        if matches!(
            req,
            WorkerRequest::RuntimeMetadata { .. } | WorkerRequest::ReloadCartridgeBundle { .. }
        ) {
            self.last_explicit_executable_ready = val
                .get("executable_ready")
                .and_then(serde_json::Value::as_bool);
        }
        if matches!(req, WorkerRequest::RuntimeMetadata { .. }) {
            self.frontier_max_batch_size = val
                .get("frontier_max_batch_size")
                .and_then(serde_json::Value::as_u64)
                .and_then(|cap| usize::try_from(cap).ok())
                .filter(|cap| *cap > 0);
        }
        let response: WorkerResponse =
            serde_json::from_value(val).map_err(|e| WorkerFatalError::InvalidWireJson {
                raw: resp_line,
                detail: e.to_string(),
            })?;
        if let Some(message) = response.poisoned_reason() {
            self.mark_unhealthy_poisoned();
            return Err(WorkerFatalError::WorkerPoisoned {
                message: message.to_owned(),
            }
            .into());
        }
        if let WorkerResponse::Error { error_kind: Some(WorkerErrorKind::SlotPoisoned), message } = response {
            return Err(RuntimeError::SlotPoisoned { message });
        }
        if let WorkerResponse::Error { error_kind: Some(WorkerErrorKind::StaleMountEpoch), message } = response {
            return Err(RuntimeError::StaleMountEpoch { message });
        }
        if let WorkerResponse::ThinkingBudgetAborted { phase, budget, slot_id } = response {
            return Err(RuntimeError::ThinkingBudgetAborted { phase, budget, slot_id });
        }
        Ok(response)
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
        let resp = self.send_raw_rpc_on_slot(kv_slot, req)?;
        if let WorkerResponse::Error { message, .. } = &resp {
            return Err(WorkerFatalError::RemoteWorkerError {
                message: message.clone(),
            }
            .into());
        }
        if let WorkerResponse::UnknownOp { op } = &resp {
            return Err(WorkerFatalError::UnknownOp { op: op.clone() }.into());
        }
        Ok(resp)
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
        pipes::clone_slot(src_slot, dst_slot, dst_role_bank, reprefill_spans, |req| self.send_raw_rpc_on_slot(None, req))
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
        pipes::drop_slot(target, |req| self.send_raw_rpc_on_slot(None, req))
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
        pipes::drop_prefix(trimmed, |req| self.send_raw_rpc_on_slot(None, req))
    }

    pub(super) fn effective_capture<'a>(
        &'a self,
        explicit: &'a CaptureRequest,
    ) -> &'a CaptureRequest {
        if explicit.is_empty() {
            &self.default_capture
        } else {
            explicit
        }
    }
}
