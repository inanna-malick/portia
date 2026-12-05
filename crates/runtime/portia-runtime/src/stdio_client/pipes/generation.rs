use super::*;
use portia_core::RawKvPersistence;

impl SharedStdioWorkerHandle {
    pub(super) fn rpc_generate_span(
        &mut self,
        mut spec: ExoIsaTurnRequestSpec,
        capture: &CaptureRequest,
    ) -> Result<GeneratedSpanOutcome> {
        let eff = if capture.is_empty() {
            &self.default_capture
        } else {
            capture
        };
        if spec.capture_sites.is_empty() && !eff.sites.is_empty() {
            spec.capture_sites = eff.sites.clone();
            spec.capture_residual = eff.values.includes_residual();
        }
        let resp = {
            let mut guard = self.inner.connection();
            prepare_remote_safe_turn_spec(&mut spec, guard.is_remote())?;
            let req = WorkerRequest::GenerateSpan { spec };
            guard.query(Some(&self.kv_slot), &req)?
        };
        match resp {
            WorkerResponse::GeneratedSpan { output } => Ok(output),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected GeneratedSpan response, got {other:?}"
            ))
            .into()),
        }
    }

    pub(super) fn rpc_generate_span_batch_settled(
        &mut self,
        mut specs: Vec<ExoIsaTurnRequestSpec>,
        capture: &CaptureRequest,
    ) -> Result<Vec<SpanBatchMemberOutcome>> {
        if specs.is_empty() {
            return Ok(Vec::new());
        }
        let eff = if capture.is_empty() {
            &self.default_capture
        } else {
            capture
        };
        if !eff.sites.is_empty() {
            let sites = eff.sites.clone();
            let include_residual = eff.values.includes_residual();
            for spec in &mut specs {
                if spec.capture_sites.is_empty() {
                    spec.capture_sites = sites.clone();
                    spec.capture_residual = include_residual;
                }
            }
        }
        let slot_ids: Vec<String> = specs
            .iter()
            .map(|s| {
                s.kv_slot
                    .as_ref()
                    .map_or_else(|| self.kv_slot.clone(), |k| k.as_str().trim().to_string())
            })
            .collect();
        for sid in &slot_ids {
            if !sid.is_empty() {
                self.owned_kv_slots.insert(sid.clone());
                self.slot_closed = false;
            }
        }
        let resp = {
            let mut guard = self.inner.connection();
            let is_remote = guard.is_remote();
            for spec in &mut specs {
                prepare_remote_safe_turn_spec(spec, is_remote)?;
            }
            let req = WorkerRequest::GenerateSpanBatch { specs };
            guard.send_raw_rpc_on_slot(Some(&self.kv_slot), &req)?
        };
        match resp {
            WorkerResponse::GeneratedSpanBatch { outputs } => {
                if outputs.len() != slot_ids.len() {
                    return Err(WorkerFatalError::ProtocolMismatch(format!(
                        "GeneratedSpanBatch returned {} outputs for {} requested specs",
                        outputs.len(),
                        slot_ids.len()
                    ))
                    .into());
                }
                Ok(slot_ids
                    .into_iter()
                    .zip(outputs)
                    .map(|(slot_id, out)| SpanBatchMemberOutcome::Committed {
                        slot_id,
                        output: Box::new(out),
                    })
                    .collect())
            }
            WorkerResponse::GeneratedSpanBatchPartial { outcomes } => {
                if outcomes.len() != slot_ids.len() {
                    return Err(WorkerFatalError::ProtocolMismatch(format!(
                        "GeneratedSpanBatchPartial returned {} outcomes for {} requested specs",
                        outcomes.len(),
                        slot_ids.len()
                    ))
                    .into());
                }
                Ok(outcomes)
            }
            WorkerResponse::Error { message, .. } => {
                Err(WorkerFatalError::RemoteWorkerError { message }.into())
            }
            WorkerResponse::UnknownOp { op } => Err(WorkerFatalError::UnknownOp { op }.into()),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected GeneratedSpanBatch response, got {other:?}"
            ))
            .into()),
        }
    }

    pub(super) fn rpc_generate_span_batch(
        &mut self,
        specs: Vec<ExoIsaTurnRequestSpec>,
        capture: &CaptureRequest,
    ) -> Result<Vec<GeneratedSpanOutcome>> {
        let outcomes = self.generate_span_batch_settled(specs, capture)?;
        outcomes.into_iter().map(SpanBatchMemberOutcome::into_output).collect()
    }

    pub(super) fn rpc_generate_deflated_siblings(
        &mut self,
        mut request: ExoDeflatedSiblingsRequest,
    ) -> Result<GeneratedDeflatedSiblingsOutcome> {
        request.validate()?;
        for sid in &request.target_kv_slots {
            let clean = sid.as_str().trim();
            if !clean.is_empty() {
                self.owned_kv_slots.insert(clean.to_string());
                self.slot_closed = false;
            }
        }
        if request.base_turn.capture_sites.is_empty() && !self.default_capture.sites.is_empty() {
            request.base_turn.capture_sites = self.default_capture.sites.clone();
            request.base_turn.capture_residual = self.default_capture.values.includes_residual();
        }
        let resp = {
            let mut guard = self.inner.connection();
            prepare_remote_safe_deflated_siblings_request(&mut request, guard.is_remote())?;
            let req = WorkerRequest::GenerateDeflatedSiblings {
                request: DeflatedSiblingsWireRequest::Inkling(request.clone()),
            };
            guard.query(Some(&self.kv_slot), &req)?
        };
        match resp {
            WorkerResponse::GeneratedDeflatedSiblings {
                reply: DeflatedSiblingsWireReply::Inkling(reply),
            } => {
                reply.validate_against(&request)?;
                Ok(reply)
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected Inkling GeneratedDeflatedSiblings response, got {other:?}"
            ))
            .into()),
        }
    }

    pub(super) fn rpc_generate_qwen_deflated_siblings(
        &mut self,
        mut request: QwenDeflatedSiblingsRequest,
    ) -> Result<GeneratedQwenDeflatedSiblingsOutcome> {
        request.validate()?;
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
        if request.qwen_turn.capture_layers.is_empty() && !self.default_capture.layers.is_empty() {
            request.qwen_turn.capture_layers = self.default_capture.layers.clone();
            request.qwen_turn.capture_residual = self.default_capture.values.includes_residual();
        }
        let (reply, tracked_slots) = {
            let _parked = self.park_frontier();
            match self.inner.connection() {
                physical::Connection::Http(http_client) => http_client
                    .http_generate_qwen_deflated_siblings_on_slot(Some(&self.kv_slot), request)?,
                physical::Connection::Stdio(mut stdio_client) => {
                    // Preserve `whitener_ref` (`safetensors_path` + `sha256`) verbatim on local stdio; never expand inline JSON float arrays.
                    let req = WorkerRequest::GenerateDeflatedSiblings {
                        request: DeflatedSiblingsWireRequest::Qwen(request.clone()),
                    };
                    let resp = stdio_client.query_stdio_worker_on_slot(Some(&self.kv_slot), &req)?;
                    match resp {
                        WorkerResponse::GeneratedDeflatedSiblings {
                            reply: DeflatedSiblingsWireReply::Qwen(reply),
                        } => {
                            reply.validate_against(&request)?;
                            (reply, Vec::new())
                        }
                        other => {
                            return Err(WorkerFatalError::ProtocolMismatch(format!(
                                "expected Qwen GeneratedDeflatedSiblings response, got {other:?}"
                            ))
                            .into());
                        }
                    }
                }
            }
        };
        if !tracked_slots.is_empty() {
            for sid in tracked_slots {
                self.owned_kv_slots.insert(sid);
            }
            self.slot_closed = false;
        }
        Ok(reply)
    }

    pub(super) fn rpc_generate_raw_tokens(
        &mut self,
        mut request: GenerateRawTokensRequest,
    ) -> Result<GeneratedRawTokensOutcome> {
        request.validate()?;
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
        let req = WorkerRequest::GenerateRawTokens { request };
        let resp = self.query_slot_forward(req)?;
        match resp {
            WorkerResponse::GeneratedRawTokens { reply } => Ok(reply),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected GeneratedRawTokens response, got {other:?}"
            ))
            .into()),
        }
    }

    pub(super) fn rpc_generate_raw_tokens_batch(
        &mut self,
        request: GenerateRawTokensBatchRequest,
    ) -> Result<GeneratedRawTokensBatchOutcome> {
        request.validate()?;
        let req = WorkerRequest::GenerateRawTokensBatch {
            request: request.clone(),
        };
        let resp = {
            let mut guard = self.inner.connection();
            guard.query(None, &req)?
        };
        match resp {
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

    pub(super) fn rpc_inspect_bf16_forward(
        &mut self,
        request: InspectBf16ForwardRequest,
    ) -> Result<InspectedBf16ForwardOutcome> {
        request.validate()?;
        let req = WorkerRequest::InspectBf16Forward { request };
        let resp = {
            let mut guard = self.inner.connection();
            guard.query(None, &req)?
        };
        match resp {
            WorkerResponse::InspectedBf16Forward { reply } => Ok(reply),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected InspectedBf16Forward response, got {other:?}"
            ))
            .into()),
        }
    }

    pub(super) fn rpc_verify_causal_fork_swap(
        &mut self,
        request: VerifyCausalForkSwapRequest,
    ) -> Result<VerifiedCausalForkSwapOutcome> {
        request.validate()?;
        let req = WorkerRequest::VerifyCausalForkSwap { request };
        let resp = {
            let mut guard = self.inner.connection();
            guard.query(None, &req)?
        };
        match resp {
            WorkerResponse::CausalForkSwapVerified { reply } => Ok(reply),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected CausalForkSwapVerified response, got {other:?}"
            ))
            .into()),
        }
    }
}
