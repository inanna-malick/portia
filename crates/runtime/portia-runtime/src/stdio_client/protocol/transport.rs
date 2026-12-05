use super::*;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct PrefillOutcome {
    pub token_ids: Vec<u32>,
    pub captured_layers: LayerMap<CapturedLayerState>,
    pub captured_sites: SiteMap<CapturedLayerState>,
    pub top_token_ids: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SampledTokenOutcome {
    pub token_id: u32,
    pub token_piece: String,
    pub token_ids: Vec<u32>,
    pub top_token_ids: Vec<u32>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ConsumeTokenOutcome {
    pub token_ids: Vec<u32>,
    pub captured_layers: LayerMap<CapturedLayerState>,
    pub captured_sites: SiteMap<CapturedLayerState>,
    pub top_token_ids: Vec<u32>,
}

/// Outcome of `WorkerRequest::GenerateSpan` (`ExoIsaTurnOutput`).
pub type GeneratedSpanOutcome = ExoIsaTurnOutput;

/// Outcome of `WorkerRequest::GenerateDeflatedSiblings` (`ExoDeflatedSiblingsReply`).
pub type GeneratedDeflatedSiblingsOutcome = ExoDeflatedSiblingsReply;

/// Outcome of Qwen `WorkerRequest::GenerateDeflatedSiblings` (`QwenDeflatedSiblingsReply`).
pub type GeneratedQwenDeflatedSiblingsOutcome = QwenDeflatedSiblingsReply;

/// Outcome of `WorkerRequest::GenerateRawTokens` (`GenerateRawTokensReply`).
pub type GeneratedRawTokensOutcome = GenerateRawTokensReply;

/// Outcome of `WorkerRequest::GenerateRawTokensBatch` (`GenerateRawTokensBatchReply`).
pub type GeneratedRawTokensBatchOutcome = GenerateRawTokensBatchReply;

/// Outcome of `WorkerRequest::InspectBf16Forward` (`InspectBf16ForwardReply`).
pub type InspectedBf16ForwardOutcome = InspectBf16ForwardReply;

/// Outcome of `WorkerRequest::VerifyCausalForkSwap` (`VerifyCausalForkSwapReply`).
pub type VerifiedCausalForkSwapOutcome = VerifyCausalForkSwapReply;

/// Per-member terminal outcome for `GenerateSpanBatch` when one or more lanes fail (`B6`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum SpanBatchMemberOutcome {
    ThinkingBudgetAborted {
        phase: portia_core::exo::ExoThinkingPhase,
        budget: usize,
        slot_id: String,
    },
    Committed {
        slot_id: String,
        output: Box<ExoIsaTurnOutput>,
    },
    Failed {
        slot_id: String,
        error: String,
    },
}

impl SpanBatchMemberOutcome {
    pub(crate) fn into_output(self) -> Result<GeneratedSpanOutcome> {
        match self {
            Self::Committed { output, .. } => Ok(*output),
            Self::Failed { slot_id, error } => Err(WorkerFatalError::RemoteWorkerError {
                message: format!("slot {slot_id:?}: {error}"),
            }.into()),
            Self::ThinkingBudgetAborted { phase, budget, slot_id } =>
                Err(crate::RuntimeError::ThinkingBudgetAborted { phase, budget, slot_id: Some(slot_id) }),
        }
    }
}

/// Outcome of `WorkerRequest::ReplayDeflatedTurn` (`B1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayedDeflatedTurnOutcome {
    pub seq_len_after: usize,
}

/// Outcome of `WorkerRequest::ReplayFromSnapshot` (`ADR-08`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayedSnapshotOutcome {
    pub snapshot_id: SnapshotId,
    pub prefix_unchanged_tokens: usize,
    pub replayed_suffix_tokens: usize,
    pub seq_len_after: usize,
}

/// Outcome of `WorkerRequest::SpliceKvSlot` (`ADR-08`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SplicedKvSlotOutcome {
    pub receipt: ExoSpliceReceipt,
    pub seq_len_after: usize,
}

/// Outcome of `WorkerRequest::CloneKvSlot` (`ADR-02`, `D3` cross-role clone + suffix reprefill).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClonedKvSlotOutcome {
    pub src_kv_slot: String,
    pub dst_kv_slot: String,
    #[serde(default)]
    pub existed: bool,
    #[serde(default)]
    pub reprefilled: bool,
    #[serde(default)]
    pub seq_len: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_sha256: Option<String>,
}

/// Outcome of `WorkerRequest::PageInactiveSlots` (`ADR-09`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InactiveSlotsPagedOutcome {
    pub paged_to_cpu_slots: Vec<KvSlotId>,
    pub resident_gpu_slots: Vec<KvSlotId>,
}

/// Outcome of `WorkerRequest::CaptureVisit48Sidecar` (`ADR-03`, `ADR-10`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Visit48SidecarOutcome {
    #[serde(default, deserialize_with = "deserialize_null_default_pathbuf")]
    pub output_safetensors_path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_blob_sha256: Option<String>,
    pub schema_version: String,
    pub num_tokens: usize,
    pub num_visit_steps: usize,
    pub sha256: String,
}

/// Transport abstraction implemented by [`crate::stdio_client::StdioQwenWorkerClient`],
/// [`crate::stdio_client::SharedStdioWorkerHandle`], and deterministic in-memory test transports.
pub trait WorkerTransport {
    fn bank_resolution_policy(&self) -> BankResolutionPolicy;
    fn manifest_mode_grammar(&self, _mode: Mode) -> Option<GrammarCartridgeSpec> {
        None
    }
    fn provenance(&self) -> RuntimeProvenance {
        RuntimeProvenance::default()
    }
    /// Process that owns the live KV slots, for physical residency checks on local transports.
    fn worker_pid(&self) -> Option<u32> {
        None
    }
    fn reset_session(&mut self) -> Result<()>;
    fn reset_task_state(&mut self) -> Result<()>;
    /// Active KV/DeltaNet slot identifier bound on this transport (`"default"` unless switched via [`Self::select_kv_slot`]).
    fn active_kv_slot_id(&self) -> &str {
        "default"
    }
    /// Select the active `kv_slot` on workers that support multi-slot KV/DeltaNet multiplexing.
    fn select_kv_slot(&mut self, _kv_slot: &str) {}
    /// Deep-clone `src_slot` into `dst_slot` with isolated KV/DeltaNet tensor storage.
    fn clone_kv_slot(&mut self, _src_slot: &str, _dst_slot: &str) -> Result<bool> {
        Ok(false)
    }
    /// Deep-clone `src` into `dst` with optional cross-role `dst_role_bank` re-tagging and
    /// `reprefill_spans` suffix replay (`D3`).
    fn clone_kv_slot_with_role(
        &mut self,
        src: &str,
        dst: &str,
        _dst_role_bank: Option<CartridgeBank>,
        _reprefill_spans: Vec<ReplaySuffixSpan>,
    ) -> Result<ClonedKvSlotOutcome> {
        let src_trimmed = src.trim();
        let resolved_src = if src_trimmed.is_empty() {
            "default".to_string()
        } else {
            src_trimmed.to_string()
        };
        let existed = self.clone_kv_slot(src, dst)?;
        Ok(ClonedKvSlotOutcome {
            src_kv_slot: resolved_src,
            dst_kv_slot: dst.trim().to_string(),
            existed,
            reprefilled: false,
            seq_len: 0,
            prefix_sha256: None,
        })
    }
    /// Drop `kv_slot` and release its per-slot KV/DeltaNet cache tensors.
    fn drop_kv_slot(&mut self, _kv_slot: &str) -> Result<bool> {
        Ok(false)
    }
    /// Drop all `kv_slot` caches whose names start with `prefix`, returning dropped slot IDs.
    fn drop_kv_slots_prefix(&mut self, _prefix: &str) -> Result<Vec<String>> {
        Ok(Vec::new())
    }
    /// Internal sealed hook used by [`with_frontier_active`] to mark this lane as actively
    /// stepping frontier model forwards (`true`) or parked in host/scalar work (`false`).
    #[doc(hidden)]
    fn set_frontier_active(&mut self, _active: bool, _seal: FrontierActiveToken) {}
    /// Set or clear an episode-level deadline clamping per-RPC timeouts on transports that support it.
    fn set_episode_deadline(&mut self, _deadline: Option<std::time::Instant>) {}
    /// Bind an async cancellation token to abort in-flight HTTP RPCs and fire `/cancel-slots`.
    fn set_cancellation_token(&mut self, _token: tokio_util::sync::CancellationToken) {}
    /// Best-effort exact-slot decode cancellation on HTTP worker transports (`B6`).
    fn cancel_slots(&mut self, _slot_ids: &[String]) {}
    /// Best-effort episode-prefix decode cancellation for `slot_or_prefix` on HTTP worker transports.
    fn cancel_slot_or_prefix(&mut self, _slot_or_prefix: &str) {}
    /// Page inactive `kv_slot` caches to pinned host CPU DRAM (`ADR-09`).
    fn page_inactive_slots(
        &mut self,
        _active_kv_slots: Vec<KvSlotId>,
    ) -> Result<InactiveSlotsPagedOutcome> {
        Ok(InactiveSlotsPagedOutcome::default())
    }
    fn prefill(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        chunk: NormalizedWireChunk,
        kv_disposition: KvPrefillDisposition,
        capture: &CaptureRequest,
    ) -> Result<PrefillOutcome>;
    /// Prefill historical/framing context (`history` replay or `TURN_CLOSE_SUFFIX`) with capture
    /// strictly suppressed even when a session-level `default_capture` is armed on the client.
    fn prefill_untraced(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        chunk: NormalizedWireChunk,
        kv_disposition: KvPrefillDisposition,
    ) -> Result<PrefillOutcome> {
        self.prefill(bank, pen, chunk, kv_disposition, &CaptureRequest::none())
    }
    /// Replay one model forward per inner batch, bypassing tokenization and capture.
    fn prefill_token_batches(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        batches: &[Vec<u32>],
        kv_disposition: KvPrefillDisposition,
    ) -> Result<()> {
        self.prefill_token_batches_with_capture(bank, pen, batches, kv_disposition, &CaptureRequest::none())
            .map(|_| ())
    }
    /// Replay acknowledged IDs batch-for-batch, capturing the final forwarded token.
    fn prefill_token_batches_with_capture(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        _batches: &[Vec<u32>],
        _kv_disposition: KvPrefillDisposition,
        _capture: &CaptureRequest,
    ) -> Result<PrefillOutcome> {
        Err(WorkerFatalError::UnsupportedTokenBatchReplay.into())
    }
    fn sample_token(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        phase: RelayPhase,
        allowed_token_ids: Option<Vec<u32>>,
        grammar_spec: Option<GrammarCartridgeSpec>,
        sampling: Option<crate::ThinkingSampling>,
    ) -> Result<SampledTokenOutcome>;
    fn consume_token(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        token_id: u32,
        capture: &CaptureRequest,
    ) -> Result<ConsumeTokenOutcome>;
    /// Execute a 1-RTT `Inkling` Option C `GenerateSpan` RPC (`ADR-01`, `ADR-03`, `ADR-06`).
    fn generate_span(
        &mut self,
        _spec: ExoIsaTurnRequestSpec,
        _capture: &CaptureRequest,
    ) -> Result<GeneratedSpanOutcome> {
        Err(WorkerFatalError::UnsupportedSpanRpc {
            op: "generate_span",
        }
        .into())
    }
    /// Execute a 1-RTT `[B, 1, D]` continuous-batch `GenerateSpanBatch` RPC (`D4`),
    /// defaulting to sequential `generate_span` calls on mock/in-memory transports.
    fn generate_span_batch(
        &mut self,
        specs: Vec<ExoIsaTurnRequestSpec>,
        capture: &CaptureRequest,
    ) -> Result<Vec<GeneratedSpanOutcome>> {
        let outcomes = self.generate_span_batch_settled(specs, capture)?;
        outcomes.into_iter().map(SpanBatchMemberOutcome::into_output).collect()
    }
    /// Execute `GenerateSpanBatch` returning explicit per-member terminal outcomes (`B6`),
    /// preserving any committed lane outputs when a sibling lane fails.
    fn generate_span_batch_settled(
        &mut self,
        specs: Vec<ExoIsaTurnRequestSpec>,
        capture: &CaptureRequest,
    ) -> Result<Vec<SpanBatchMemberOutcome>> {
        let mut outcomes = Vec::with_capacity(specs.len());
        for spec in specs {
            let slot_id = spec
                .kv_slot
                .as_ref()
                .map_or_else(|| "default".to_string(), |s| s.as_str().trim().to_string());
            match self.generate_span(spec, capture) {
                Ok(out) => outcomes.push(SpanBatchMemberOutcome::Committed {
                    slot_id,
                    output: Box::new(out),
                }),
                Err(crate::RuntimeError::ThinkingBudgetAborted { phase, budget, .. }) =>
                    outcomes.push(SpanBatchMemberOutcome::ThinkingBudgetAborted { slot_id, phase, budget }),
                Err(err) => outcomes.push(SpanBatchMemberOutcome::Failed {
                    slot_id,
                    error: err.to_string(),
                }),
            }
        }
        Ok(outcomes)
    }
    /// Execute a two-stage 1-RTT `Inkling` `GenerateDeflatedSiblings` RPC (`Visit-41` `17@2`
    /// `resid_post[0..stem_tokens]` QR deflation + full Option C completion).
    fn generate_deflated_siblings(
        &mut self,
        request: ExoDeflatedSiblingsRequest,
    ) -> Result<ExoDeflatedSiblingsReply> {
        request.validate()?;
        Err(WorkerFatalError::UnknownOp {
            op: "generate_deflated_siblings".to_string(),
        }
        .into())
    }
    /// Execute a Qwen `GenerateDeflatedSiblings` RPC (`"qwen_turn"` wire branch with preserved
    /// `whitener_ref`, returning exact LCP divergence cursors and stop-token censorship taxonomy).
    fn generate_qwen_deflated_siblings(
        &mut self,
        request: QwenDeflatedSiblingsRequest,
    ) -> Result<QwenDeflatedSiblingsReply> {
        request.validate()?;
        Err(WorkerFatalError::UnknownOp {
            op: "generate_deflated_siblings".to_string(),
        }
        .into())
    }
    /// Execute raw unframed Qwen token generation (`"op": "generate_raw_tokens"` — zero
    /// `<think>\n[MODE:` framing, zero `.lark` grammar mask).
    fn generate_raw_tokens(
        &mut self,
        request: GenerateRawTokensRequest,
    ) -> Result<GenerateRawTokensReply> {
        request.validate()?;
        Err(WorkerFatalError::UnknownOp {
            op: "generate_raw_tokens".to_string(),
        }
        .into())
    }
    /// Execute batched `[B, ...]` raw unframed token generation (`"op": "generate_raw_tokens_batch"`).
    fn generate_raw_tokens_batch(
        &mut self,
        request: GenerateRawTokensBatchRequest,
    ) -> Result<GenerateRawTokensBatchReply> {
        request.validate()?;
        Err(WorkerFatalError::UnknownOp {
            op: "generate_raw_tokens_batch".to_string(),
        }
        .into())
    }
    /// Execute teacher-forced real-kernel `bf16` layer inspection (`"op": "inspect_bf16_forward"`).
    fn inspect_bf16_forward(
        &mut self,
        request: InspectBf16ForwardRequest,
    ) -> Result<InspectBf16ForwardReply> {
        request.validate()?;
        Err(WorkerFatalError::UnknownOp {
            op: "inspect_bf16_forward".to_string(),
        }
        .into())
    }
    /// Execute bidirectional 5-arm causal fork donor-swap verification (`"op": "verify_causal_fork_swap"`).
    fn verify_causal_fork_swap(
        &mut self,
        request: VerifyCausalForkSwapRequest,
    ) -> Result<VerifyCausalForkSwapReply> {
        request.validate()?;
        Err(WorkerFatalError::UnknownOp {
            op: "verify_causal_fork_swap".to_string(),
        }
        .into())
    }
    /// Roll back to `snapshot_id` and chunk-prefill `suffix_spans` (`ADR-08`).
    fn replay_from_snapshot(
        &mut self,
        _snapshot_id: SnapshotId,
        _prefix_unchanged_tokens: usize,
        _suffix_spans: Vec<ReplaySuffixSpan>,
        _save_post_replay_snapshot: Option<SnapshotId>,
    ) -> Result<ReplayedSnapshotOutcome> {
        Err(WorkerFatalError::UnsupportedSpanRpc {
            op: "replay_from_snapshot",
        }
        .into())
    }
    /// Roll back to `snapshot_id`, optionally verifying `expected_prefix_sha256`, and chunk-prefill `suffix_spans` (`ADR-08`).
    fn replay_from_snapshot_with_sha(
        &mut self,
        snapshot_id: SnapshotId,
        prefix_unchanged_tokens: usize,
        _expected_prefix_sha256: Option<String>,
        suffix_spans: Vec<ReplaySuffixSpan>,
        save_post_replay_snapshot: Option<SnapshotId>,
    ) -> Result<ReplayedSnapshotOutcome> {
        self.replay_from_snapshot(
            snapshot_id,
            prefix_unchanged_tokens,
            suffix_spans,
            save_post_replay_snapshot,
        )
    }
    /// Replay a previously committed deflated turn with its exact `Visit-41` Stage-A intervention (`B1`).
    fn replay_deflated_turn(
        &mut self,
        _spans: Vec<ReplaySuffixSpan>,
        intervention: ExoDeflatedTurnInterventionSpec,
        _save_post_turn_snapshot: Option<SnapshotId>,
    ) -> Result<ReplayedDeflatedTurnOutcome> {
        intervention
            .validate("WorkerTransport::replay_deflated_turn")
            .map_err(|e| WorkerFatalError::ProtocolMismatch(e.to_string()))?;
        Err(WorkerFatalError::UnsupportedSpanRpc {
            op: "replay_deflated_turn",
        }
        .into())
    }
    /// Execute a `4`-token `ShortConv`-collared KV splice + suffix recomputation (`ADR-08`).
    fn splice_kv_slot(
        &mut self,
        _splice: Collar4SpliceWireSpec,
        _replacement_spans: Vec<ReplaySuffixSpan>,
        _save_post_splice_snapshot: Option<SnapshotId>,
    ) -> Result<SplicedKvSlotOutcome> {
        Err(WorkerFatalError::UnsupportedSpanRpc {
            op: "splice_kv_slot",
        }
        .into())
    }
    /// Capture a `48`-visit `Inkling2Loop` `.safetensors` activation sidecar (`ADR-03`, `ADR-10`).
    fn capture_visit48_sidecar(
        &mut self,
        _output_safetensors_path: PathBuf,
        _site_steps: Vec<VisitStepIndex>,
        _spans: Vec<ReplaySuffixSpan>,
        _top_k_coda_logits: usize,
    ) -> Result<Visit48SidecarOutcome> {
        Err(WorkerFatalError::UnsupportedSpanRpc {
            op: "capture_visit48_sidecar",
        }
        .into())
    }
}

/// Crate-sealed witness ensuring external callers enter active frontier spans exclusively via
/// [`with_frontier_active`] rather than un-guarded boolean toggles.
#[doc(hidden)]
pub struct FrontierActiveToken(pub(crate) ());

/// Scope live frontier batch participation strictly to an active model-forward sequence,
/// automatically parking the lane on normal return, error, or panic.
pub fn with_frontier_active<W: WorkerTransport + ?Sized, R>(
    worker: &mut W,
    f: impl FnOnce(&mut W) -> R,
) -> R {
    struct ActiveScope<'a, W: WorkerTransport + ?Sized>(&'a mut W);
    impl<W: WorkerTransport + ?Sized> Drop for ActiveScope<'_, W> {
        fn drop(&mut self) {
            self.0.set_frontier_active(false, FrontierActiveToken(()));
        }
    }
    worker.set_frontier_active(true, FrontierActiveToken(()));
    let scope = ActiveScope(worker);
    f(scope.0)
}
