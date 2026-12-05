use crate::stdio_client::connection::{accept_prefill, accept_prefill_token_batches, prefill_token_batch_request};
use super::*;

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
        SharedStdioWorkerHandle::provenance(self)
    }

    fn set_frontier_active(&mut self, active: bool, _seal: FrontierActiveToken) {
        Self::set_frontier_active(self, active);
    }

    fn reset_session(&mut self) -> Result<()> {
        let _parked = self.park_frontier();
        let mut guard = self.inner.connection();
        let _ =
            guard.query(Some(&self.kv_slot), &WorkerRequest::ResetSession)?;
        Ok(())
    }

    fn reset_task_state(&mut self) -> Result<()> {
        let _parked = self.park_frontier();
        let mut guard = self.inner.connection();
        match guard.send_raw_rpc_on_slot(Some(&self.kv_slot), &WorkerRequest::ResetTaskState)? {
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

    fn page_inactive_slots(
        &mut self,
        active_kv_slots: Vec<KvSlotId>,
    ) -> Result<InactiveSlotsPagedOutcome> {
        let _parked = self.park_frontier();
        let mut guard = self.inner.connection();
        accept_page(guard.send_raw_rpc_on_slot(None, &WorkerRequest::PageInactiveSlots { active_kv_slots })?)
    }

    fn prefill(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        chunk: NormalizedWireChunk,
        kv_disposition: KvPrefillDisposition,
        capture: &CaptureRequest,
    ) -> Result<PrefillOutcome> {
        let eff = if capture.is_empty() {
            &self.default_capture
        } else {
            capture
        };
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
        let resp = self.query_slot_forward(req)?;
        accept_prefill(resp)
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
        let resp = self.query_slot_forward(req)?;
        match resp {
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

    fn prefill_token_batches_with_capture(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        batches: &[Vec<u32>],
        kv_disposition: KvPrefillDisposition,
        capture: &CaptureRequest,
    ) -> Result<PrefillOutcome> {
        let request = prefill_token_batch_request(bank, pen, batches, kv_disposition, capture);
        accept_prefill_token_batches(self.query_slot_forward(request)?, batches)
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
        let req = WorkerRequest::SampleToken {
            thinking_sampling: sampling,
            bank,
            pen,
            phase,
            allowed_token_ids,
            grammar_spec,
        };
        let resp = self.query_slot_forward(req)?;
        match resp {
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
        let eff = if capture.is_empty() {
            &self.default_capture
        } else {
            capture
        };
        let req = WorkerRequest::ConsumeToken {
            bank,
            pen,
            token_id,
            capture_layers: eff.layers.clone(),
            capture_sites: eff.sites.clone(),
            capture_residual: eff.values.includes_residual(),
        };
        let resp = self.query_slot_forward(req)?;
        match resp {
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
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected ConsumedToken response, got {other:?}"
            ))
            .into()),
        }
    }

    fn generate_span(
        &mut self,
        spec: ExoIsaTurnRequestSpec,
        capture: &CaptureRequest,
    ) -> Result<GeneratedSpanOutcome> {
        self.rpc_generate_span(spec, capture)
    }

    fn generate_span_batch_settled(
        &mut self,
        specs: Vec<ExoIsaTurnRequestSpec>,
        capture: &CaptureRequest,
    ) -> Result<Vec<SpanBatchMemberOutcome>> {
        self.rpc_generate_span_batch_settled(specs, capture)
    }

    fn generate_span_batch(
        &mut self,
        specs: Vec<ExoIsaTurnRequestSpec>,
        capture: &CaptureRequest,
    ) -> Result<Vec<GeneratedSpanOutcome>> {
        self.rpc_generate_span_batch(specs, capture)
    }

    fn generate_deflated_siblings(
        &mut self,
        request: ExoDeflatedSiblingsRequest,
    ) -> Result<GeneratedDeflatedSiblingsOutcome> {
        self.rpc_generate_deflated_siblings(request)
    }

    fn generate_qwen_deflated_siblings(
        &mut self,
        request: QwenDeflatedSiblingsRequest,
    ) -> Result<GeneratedQwenDeflatedSiblingsOutcome> {
        self.rpc_generate_qwen_deflated_siblings(request)
    }

    fn generate_raw_tokens(
        &mut self,
        request: GenerateRawTokensRequest,
    ) -> Result<GeneratedRawTokensOutcome> {
        self.rpc_generate_raw_tokens(request)
    }

    fn generate_raw_tokens_batch(
        &mut self,
        request: GenerateRawTokensBatchRequest,
    ) -> Result<GeneratedRawTokensBatchOutcome> {
        self.rpc_generate_raw_tokens_batch(request)
    }

    fn inspect_bf16_forward(
        &mut self,
        request: InspectBf16ForwardRequest,
    ) -> Result<InspectedBf16ForwardOutcome> {
        self.rpc_inspect_bf16_forward(request)
    }

    fn verify_causal_fork_swap(
        &mut self,
        request: VerifyCausalForkSwapRequest,
    ) -> Result<VerifiedCausalForkSwapOutcome> {
        self.rpc_verify_causal_fork_swap(request)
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
        let req = WorkerRequest::ReplayFromSnapshot {
            snapshot_id,
            prefix_unchanged_tokens,
            expected_prefix_sha256,
            suffix_spans,
            save_post_replay_snapshot,
        };
        let resp = {
            let mut guard = self.inner.connection();
            guard.query(Some(&self.kv_slot), &req)?
        };
        match resp {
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
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected ReplayedFromSnapshot response, got {other:?}"
            ))
            .into()),
        }
    }

    fn replay_deflated_turn(
        &mut self,
        spans: Vec<ReplaySuffixSpan>,
        mut intervention: ExoDeflatedTurnInterventionSpec,
        save_post_turn_snapshot: Option<SnapshotId>,
    ) -> Result<ReplayedDeflatedTurnOutcome> {
        intervention
            .validate("SharedStdioWorkerHandle::replay_deflated_turn")
            .map_err(|e| WorkerFatalError::ProtocolMismatch(e.to_string()))?;
        let resp = {
            let mut guard = self.inner.connection();
            prepare_remote_safe_deflated_intervention(&mut intervention, guard.is_remote())?;
            let req = WorkerRequest::ReplayDeflatedTurn {
                spans,
                intervention,
                save_post_turn_snapshot,
            };
            guard.query(Some(&self.kv_slot), &req)?
        };
        match resp {
            WorkerResponse::ReplayedDeflatedTurn { seq_len_after } => {
                Ok(ReplayedDeflatedTurnOutcome { seq_len_after })
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected ReplayedDeflatedTurn response, got {other:?}"
            ))
            .into()),
        }
    }

    fn splice_kv_slot(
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
        let resp = {
            let mut guard = self.inner.connection();
            guard.query(Some(&self.kv_slot), &req)?
        };
        match resp {
            WorkerResponse::KvSlotSpliced {
                receipt,
                seq_len_after,
            } => Ok(SplicedKvSlotOutcome {
                receipt,
                seq_len_after,
            }),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected KvSlotSpliced response, got {other:?}"
            ))
            .into()),
        }
    }

    fn capture_visit48_sidecar(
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
        let resp = {
            let mut guard = self.inner.connection();
            guard.query(Some(&self.kv_slot), &req)?
        };
        match resp {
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
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected CapturedVisit48Sidecar response, got {other:?}"
            ))
            .into()),
        }
    }
}
