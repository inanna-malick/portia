use super::*;
use crate::error::RuntimeError;

impl WorkerTransport for SharedStdioWorkerHandle {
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
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _ =
            guard.query_stdio_worker_on_slot(Some(&self.kv_slot), &WorkerRequest::ResetSession)?;
        Ok(())
    }

    fn reset_task_state(&mut self) -> Result<()> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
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
        let trimmed = kv_slot.trim();
        let target = if trimmed.is_empty() {
            "default"
        } else {
            trimmed
        };
        self.owned_kv_slots.remove(target);
        if self.owned_kv_slots.is_empty() {
            self.slot_closed = true;
        }
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .drop_kv_slot(target)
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
        if self.owned_kv_slots.is_empty() {
            self.slot_closed = true;
        }
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut dropped = guard.drop_kv_slots_prefix(trimmed)?;
        if dropped.is_empty() {
            for s in matching_owned {
                match guard.drop_kv_slot(&s) {
                    Ok(true) => dropped.push(s),
                    Err(err @ RuntimeError::WorkerFatal(WorkerFatalError::WorkerPoisoned { .. })) => return Err(err),
                    Ok(false) | Err(_) => {}
                }
            }
        }
        Ok(dropped)
    }

    fn page_inactive_slots(
        &mut self,
        active_kv_slots: Vec<KvSlotId>,
    ) -> Result<InactiveSlotsPagedOutcome> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        WorkerTransport::page_inactive_slots(&mut *guard, active_kv_slots)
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
        let resp = {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.query_stdio_worker_on_slot(Some(&self.kv_slot), &req)?
        };
        match resp {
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
        let resp = {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.query_stdio_worker_on_slot(Some(&self.kv_slot), &req)?
        };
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

    fn prefill_token_batches(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        batches: &[Vec<u32>],
        kv_disposition: KvPrefillDisposition,
    ) -> Result<()> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .prefill_token_batches_on_slot(Some(&self.kv_slot), bank, pen, batches, kv_disposition)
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
        let resp = {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.query_stdio_worker_on_slot(Some(&self.kv_slot), &req)?
        };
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
        let fb = eff.layers.first().copied();
        let req = WorkerRequest::ConsumeToken {
            bank,
            pen,
            token_id,
            capture_layers: eff.layers.clone(),
            capture_sites: eff.sites.clone(),
            capture_residual: eff.values.includes_residual(),
        };
        let resp = {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.query_stdio_worker_on_slot(Some(&self.kv_slot), &req)?
        };
        match resp {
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
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.query_stdio_worker_on_slot(Some(&self.kv_slot), &req)?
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
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            prepare_remote_safe_deflated_intervention(&mut intervention, guard.is_remote())?;
            let req = WorkerRequest::ReplayDeflatedTurn {
                spans,
                intervention,
                save_post_turn_snapshot,
            };
            guard.query_stdio_worker_on_slot(Some(&self.kv_slot), &req)?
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
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.query_stdio_worker_on_slot(Some(&self.kv_slot), &req)?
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
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.query_stdio_worker_on_slot(Some(&self.kv_slot), &req)?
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
