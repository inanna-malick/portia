use super::*;

pub(super) struct MockInklingWorker {
    queued_turns: VecDeque<GeneratedSpanOutcome>,
    pub generate_span_calls: usize,
    pub sample_token_calls: usize,
    pub consume_token_calls: usize,
    pub replay_from_snapshot_calls: usize,
    pub splice_kv_slot_calls: usize,
    pub prefill_calls: usize,
}

impl MockInklingWorker {
    pub(super) fn new() -> Self {
        Self {
            queued_turns: VecDeque::new(),
            generate_span_calls: 0,
            sample_token_calls: 0,
            consume_token_calls: 0,
            replay_from_snapshot_calls: 0,
            splice_kv_slot_calls: 0,
            prefill_calls: 0,
        }
    }

    pub(super) fn push_tool_turn(
        &mut self,
        ch: ExoChannel,
        args: serde_json::Value,
        cot_tokens: Vec<u32>,
        body_tokens: Vec<u32>,
        captured_sites: SiteMap<CapturedLayerState>,
    ) {
        let name = ch.as_str();
        let raw_payload = args.to_string();
        let role_bank = CartridgeBank::ExoRole(ExoRoleStance::Implementer);
        let prod_bank = CartridgeBank::ExoPayload(ch);

        let mut payload_plus_end = body_tokens;
        payload_plus_end.push(TOK_END_MESSAGE);

        let mut spans = vec![
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 0,
                phase: RelayPhase::TurnOpenPrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: role_bank,
                text: "<|message_model|><|content_thinking|>".to_string(),
                token_ids: vec![TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING],
            },
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 1,
                phase: RelayPhase::ThinkingBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(role_bank),
                consumer_bank: role_bank,
                text: format!("plan {name}"),
                token_ids: cot_tokens,
            },
        ];

        let plan_section_md = if matches!(ch, ExoChannel::Fold | ExoChannel::Rewind) {
            let plan_bank = CartridgeBank::ExoPlan(ch);
            let hdr = if ch == ExoChannel::Fold {
                "## Fold Plan\n"
            } else {
                "## Rewind Plan\n"
            };
            spans.push(PenSpanRecord {
                thinking_budget_forced: false,
                step_index: spans.len(),
                phase: RelayPhase::PostModePrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: plan_bank,
                text: hdr.to_string(),
                token_ids: vec![701, 702],
            });
            spans.push(PenSpanRecord {
                thinking_budget_forced: false,
                step_index: spans.len(),
                phase: RelayPhase::PlanBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(plan_bank),
                consumer_bank: plan_bank,
                text: "keep goal and latest turn".to_string(),
                token_ids: vec![703, 704],
            });
            Some(format!("{hdr}keep goal and latest turn"))
        } else {
            None
        };

        spans.push(PenSpanRecord {
            thinking_budget_forced: false,
            step_index: spans.len(),
            phase: RelayPhase::PostThinkingPrefill,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: CartridgeBank::OrientTrunk,
            text: "<|end_message|><|message_model|>".to_string(),
            token_ids: vec![TOK_END_MESSAGE, TOK_MESSAGE_MODEL],
        });
        spans.push(PenSpanRecord {
            thinking_budget_forced: false,
            step_index: spans.len(),
            phase: RelayPhase::ModeLabel,
            pen: PenOwner::RouterPen,
            producer_bank: Some(CartridgeBank::OrientTrunk),
            consumer_bank: CartridgeBank::OrientTrunk,
            text: ch.token_str().to_string(),
            token_ids: vec![ch.token_id()],
        });
        spans.push(PenSpanRecord {
            thinking_budget_forced: false,
            step_index: spans.len(),
            phase: RelayPhase::PayloadBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(prod_bank),
            consumer_bank: CartridgeBank::Base,
            text: format!("{raw_payload}<|end_message|>"),
            token_ids: payload_plus_end,
        });
        spans.push(PenSpanRecord {
            thinking_budget_forced: false,
            step_index: spans.len(),
            phase: RelayPhase::TurnComplete,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: CartridgeBank::Base,
            text: "<|content_model_end_sampling|>".to_string(),
            token_ids: vec![TOK_MODEL_END_SAMPLING],
        });

        self.queued_turns.push_back(ExoIsaTurnOutput {
            channel: ch,
            pre_plan_channel: None,
            orient_thinking_md: format!("plan {name}"),
            plan_section_md,
            raw_payload,
            injected_hud: None,
            thinking_truncated: false,
            payload_truncated: false,
            spans,
            seq_len_after: 64,
            captured_sites,
            l23_clause_attn_mass: Vec::new(),
            v41_whitened_max_lag4_cos: None,
            visit41_anchor_id: None,
            states_blob_sha256: None,
            opcode_logits_13: std::collections::BTreeMap::new(),
            ..ExoIsaTurnOutput::default()
        });
    }

    pub(super) fn push_python_turn(&mut self, source: &str, cot_tokens: Vec<u32>, body_tokens: Vec<u32>) {
        let ch = ExoChannel::Python;
        let role_bank = CartridgeBank::ExoRole(ExoRoleStance::Implementer);
        let prod_bank = CartridgeBank::ExoPayload(ch);
        let mut payload_plus_end = body_tokens;
        payload_plus_end.push(TOK_END_MESSAGE);
        let spans = vec![
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 0,
                phase: RelayPhase::TurnOpenPrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: role_bank,
                text: "<|message_model|><|content_thinking|>".to_string(),
                token_ids: vec![TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING],
            },
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 1,
                phase: RelayPhase::ThinkingBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(role_bank),
                consumer_bank: role_bank,
                text: "probe via python".to_string(),
                token_ids: cot_tokens,
            },
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 2,
                phase: RelayPhase::PostThinkingPrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: CartridgeBank::OrientTrunk,
                text: "<|end_message|><|message_model|>".to_string(),
                token_ids: vec![TOK_END_MESSAGE, TOK_MESSAGE_MODEL],
            },
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 3,
                phase: RelayPhase::ModeLabel,
                pen: PenOwner::RouterPen,
                producer_bank: Some(CartridgeBank::OrientTrunk),
                consumer_bank: CartridgeBank::OrientTrunk,
                text: ch.token_str().to_string(),
                token_ids: vec![ch.token_id()],
            },
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 4,
                phase: RelayPhase::PayloadBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(prod_bank),
                consumer_bank: CartridgeBank::Base,
                text: format!("{source}<|end_message|>"),
                token_ids: payload_plus_end,
            },
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 5,
                phase: RelayPhase::TurnComplete,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: CartridgeBank::Base,
                text: "<|content_model_end_sampling|>".to_string(),
                token_ids: vec![TOK_MODEL_END_SAMPLING],
            },
        ];
        self.queued_turns.push_back(ExoIsaTurnOutput {
            channel: ch,
            pre_plan_channel: None,
            orient_thinking_md: "probe via python".to_string(),
            plan_section_md: None,
            raw_payload: source.to_string(),
            injected_hud: None,
            thinking_truncated: false,
            payload_truncated: false,
            spans,
            seq_len_after: 80,
            captured_sites: BTreeMap::new(),
            l23_clause_attn_mass: Vec::new(),
            v41_whitened_max_lag4_cos: None,
            visit41_anchor_id: None,
            states_blob_sha256: None,
            opcode_logits_13: std::collections::BTreeMap::new(),
            ..ExoIsaTurnOutput::default()
        });
    }
}

impl WorkerTransport for MockInklingWorker {
    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        BankResolutionPolicy::AllRequestedMounted
    }

    fn reset_session(&mut self) -> Result<()> {
        Ok(())
    }

    fn reset_task_state(&mut self) -> Result<()> {
        Ok(())
    }

    fn prefill(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        chunk: NormalizedWireChunk,
        _kv_disposition: KvPrefillDisposition,
        _capture: &CaptureRequest,
    ) -> Result<PrefillOutcome> {
        self.prefill_calls += 1;
        let tids: Vec<u32> = chunk
            .as_str()
            .bytes()
            .take(6)
            .map(|b| u32::from(b) + 300)
            .collect();
        Ok(PrefillOutcome {
            token_ids: if tids.is_empty() { vec![301] } else { tids },
            ..PrefillOutcome::default()
        })
    }

    fn prefill_token_batches(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        _batches: &[Vec<u32>],
        _kv_disposition: KvPrefillDisposition,
    ) -> Result<()> {
        self.prefill_calls += 1;
        Ok(())
    }

    fn sample_token(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        _phase: RelayPhase,
        _allowed_token_ids: Option<Vec<u32>>,
        _grammar_spec: Option<GrammarCartridgeSpec>,
        _sampling: Option<portia_runtime::ThinkingSampling>,
    ) -> Result<SampledTokenOutcome> {
        self.sample_token_calls += 1;
        Err(WorkerFatalError::ProtocolMismatch(
            "InklingExoIsaProtocol must never invoke sample_token".to_string(),
        )
        .into())
    }

    fn consume_token(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        _token_id: u32,
        _capture: &CaptureRequest,
    ) -> Result<ConsumeTokenOutcome> {
        self.consume_token_calls += 1;
        Err(WorkerFatalError::ProtocolMismatch(
            "InklingExoIsaProtocol must never invoke consume_token".to_string(),
        )
        .into())
    }

    fn generate_span(
        &mut self,
        _spec: ExoIsaTurnRequestSpec,
        _capture: &CaptureRequest,
    ) -> Result<GeneratedSpanOutcome> {
        self.generate_span_calls += 1;
        self.queued_turns.pop_front().ok_or_else(|| {
            WorkerFatalError::ProtocolMismatch("MockInklingWorker ran out of queued spans".into())
                .into()
        })
    }

    fn replay_from_snapshot(
        &mut self,
        snapshot_id: SnapshotId,
        prefix_unchanged_tokens: usize,
        suffix_spans: Vec<ReplaySuffixSpan>,
        _save_post_replay_snapshot: Option<SnapshotId>,
    ) -> Result<ReplayedSnapshotOutcome> {
        self.replay_from_snapshot_calls += 1;
        let replayed_suffix_tokens: usize = suffix_spans.iter().map(|s| s.token_ids.len()).sum();
        Ok(ReplayedSnapshotOutcome {
            snapshot_id,
            prefix_unchanged_tokens,
            replayed_suffix_tokens,
            seq_len_after: prefix_unchanged_tokens + replayed_suffix_tokens,
        })
    }

    fn splice_kv_slot(
        &mut self,
        splice: Collar4SpliceWireSpec,
        replacement_spans: Vec<ReplaySuffixSpan>,
        _save_post_splice_snapshot: Option<SnapshotId>,
    ) -> Result<SplicedKvSlotOutcome> {
        self.splice_kv_slot_calls += 1;
        let recompute_from = splice
            .prefix_unchanged_tokens
            .saturating_sub(splice.collar_tokens);
        let replacement_tokens: usize =
            replacement_spans.iter().map(|s| s.token_ids.len()).sum();
        let seq_len_after = recompute_from + replacement_tokens;
        let tokens_saved = splice
            .old_suffix_start_token
            .saturating_sub(splice.new_suffix_start_token);
        Ok(SplicedKvSlotOutcome {
            receipt: ExoSpliceReceipt {
                regime: splice.regime,
                prefix_unchanged_tokens: splice.prefix_unchanged_tokens,
                old_suffix_start_token: splice.old_suffix_start_token,
                new_suffix_start_token: splice.new_suffix_start_token,
                collar_recompute_tokens: splice.collar_tokens,
                tokens_saved,
            },
            seq_len_after,
        })
    }
}
