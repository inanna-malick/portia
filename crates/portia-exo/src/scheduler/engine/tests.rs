use super::*;
use crate::sandbox::InProcessGuestPort;
use crate::scheduler::BytePlusOneBpeEncoder;
use portia_core::exo::ReplaySuffixSpan;
use portia_core::hylo::RoseTree;
use portia_core::relay::protocol::ExoIsaTurnOutput;
use portia_core::relay::{BankResolutionPolicy, GrammarCartridgeSpec, PenSpanRecord, RelayPhase};
use portia_core::{LotlNormalizedWireChunk, Mode};
use portia_runtime::{
    ClonedKvSlotOutcome, ConsumeTokenOutcome, PrefillOutcome, SampledTokenOutcome,
};

#[derive(Default)]
struct ResumeProbeWorker {
    active_slot: String,
    slot_tokens: BTreeMap<String, Vec<u32>>,
    slot_spans: BTreeMap<String, Vec<ReplaySuffixSpan>>,
    reset_calls: usize,
    fail_clone_probe: bool,
    scripted_turns: Vec<ExoIsaTurnOutput>,
}

impl WorkerTransport for ResumeProbeWorker {
    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        BankResolutionPolicy::AllRequestedMounted
    }

    fn reset_session(&mut self) -> portia_runtime::Result<()> {
        self.reset_calls += 1;
        self.slot_tokens
            .entry(self.active_slot.clone())
            .or_default()
            .clear();
        self.slot_spans
            .entry(self.active_slot.clone())
            .or_default()
            .clear();
        Ok(())
    }

    fn reset_task_state(&mut self) -> portia_runtime::Result<()> {
        Ok(())
    }

    fn select_kv_slot(&mut self, kv_slot: &str) {
        self.active_slot = kv_slot.to_string();
    }

    fn clone_kv_slot_with_role(
        &mut self,
        src: &str,
        dst: &str,
        _dst_role_bank: Option<CartridgeBank>,
        _reprefill_spans: Vec<ReplaySuffixSpan>,
    ) -> portia_runtime::Result<ClonedKvSlotOutcome> {
        if self.fail_clone_probe {
            return Err(WorkerFatalError::RemoteWorkerError {
                message: "simulated clone_kv_slot transport failure".to_string(),
            }
            .into());
        }
        let seq_len = self.slot_tokens.get(src).map_or(0, Vec::len);
        let existed = self.slot_tokens.contains_key(src);
        let prefix_sha256 = existed.then(|| {
            let spans = self.slot_spans.get(src).map(Vec::as_slice).unwrap_or(&[]);
            crate::dom::compute_spans_prefix_sha256(spans, seq_len)
        });
        if existed && src != dst {
            let cloned = self.slot_tokens.get(src).cloned().unwrap_or_default();
            self.slot_tokens.insert(dst.to_string(), cloned);
            let cloned_sp = self.slot_spans.get(src).cloned().unwrap_or_default();
            self.slot_spans.insert(dst.to_string(), cloned_sp);
        }
        Ok(ClonedKvSlotOutcome {
            src_kv_slot: src.to_string(),
            dst_kv_slot: dst.to_string(),
            existed,
            reprefilled: false,
            seq_len,
            prefix_sha256,
        })
    }

    fn prefill(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        chunk: LotlNormalizedWireChunk,
        kv_disposition: KvPrefillDisposition,
        _capture: &CaptureRequest,
    ) -> portia_runtime::Result<PrefillOutcome> {
        let slot = self.slot_tokens.entry(self.active_slot.clone()).or_default();
        let sp_slot = self.slot_spans.entry(self.active_slot.clone()).or_default();
        if matches!(kv_disposition, KvPrefillDisposition::ResetSessionKv) {
            slot.clear();
            sp_slot.clear();
        }
        let fake: Vec<u32> = chunk.as_str().bytes().map(|b| u32::from(b) + 1).collect();
        slot.extend_from_slice(&fake);
        sp_slot.push(ReplaySuffixSpan {
            bank,
            pen,
            token_ids: fake.clone(),
        });
        Ok(PrefillOutcome {
            token_ids: fake,
            ..PrefillOutcome::default()
        })
    }

    fn prefill_token_batches(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        batches: &[Vec<u32>],
        kv_disposition: KvPrefillDisposition,
    ) -> portia_runtime::Result<()> {
        let slot = self.slot_tokens.entry(self.active_slot.clone()).or_default();
        let sp_slot = self.slot_spans.entry(self.active_slot.clone()).or_default();
        if matches!(kv_disposition, KvPrefillDisposition::ResetSessionKv) {
            slot.clear();
            sp_slot.clear();
        }
        for batch in batches {
            slot.extend_from_slice(batch);
            sp_slot.push(ReplaySuffixSpan {
                bank,
                pen,
                token_ids: batch.clone(),
            });
        }
        Ok(())
    }

    fn sample_token(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        _phase: RelayPhase,
        _allowed_token_ids: Option<Vec<u32>>,
        _grammar_spec: Option<GrammarCartridgeSpec>,
    ) -> portia_runtime::Result<SampledTokenOutcome> {
        Err(WorkerFatalError::ProtocolMismatch("unused".to_string()).into())
    }

    fn consume_token(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        _token_id: u32,
        _capture: &CaptureRequest,
    ) -> portia_runtime::Result<ConsumeTokenOutcome> {
        Err(WorkerFatalError::ProtocolMismatch("unused".to_string()).into())
    }

    fn generate_span(
        &mut self,
        spec: ExoIsaTurnRequestSpec,
        _capture: &CaptureRequest,
    ) -> portia_runtime::Result<ExoIsaTurnOutput> {
        if self.scripted_turns.is_empty() {
            return Err(WorkerFatalError::ProtocolMismatch("no scripted turn".into()).into());
        }
        let mut out = self.scripted_turns.remove(0);
        let slot_name = spec
            .kv_slot
            .as_ref()
            .map_or("root", |s| s.as_str())
            .to_string();
        let slot = self.slot_tokens.entry(slot_name.clone()).or_default();
        for sp in &out.spans {
            slot.extend_from_slice(&sp.token_ids);
        }
        out.seq_len_after = slot.len();
        self.slot_spans
            .entry(slot_name)
            .or_default()
            .extend(pen_spans_to_replay_spans(&out.spans));
        Ok(out)
    }
}

fn init_tiny_git_repo(root: &std::path::Path) {
    std::fs::create_dir_all(root.join("src")).unwrap();
    std::fs::write(root.join("src/lib.rs"), "pub fn v() -> i32 { 1 }\n").unwrap();
    for args in [
        &["init", "-b", "main"][..],
        &["add", "."][..],
        &["commit", "-m", "init"][..],
    ] {
        let st = std::process::Command::new("git")
            .args(args)
            .current_dir(root)
            .env("GIT_AUTHOR_NAME", "Exo")
            .env("GIT_AUTHOR_EMAIL", "exo@portia.local")
            .env("GIT_COMMITTER_NAME", "Exo")
            .env("GIT_COMMITTER_EMAIL", "exo@portia.local")
            .status()
            .unwrap();
        assert!(st.success());
    }
}

fn build_read_span_output(enc: &dyn PlainBpeEncoder) -> ExoIsaTurnOutput {
    let role_bank = CartridgeBank::ExoRole(ExoRoleStance::Coordinator);
    let think_md = "check src/lib.rs";
    let think_toks = enc.encode_plain(think_md).unwrap().into_vec();
    let payload = r#"{"spans":[{"path":"src/lib.rs"}]}"#;
    let mut payload_toks = enc.encode_plain(payload).unwrap().into_vec();
    payload_toks.push(portia_core::exo::TOK_END_MESSAGE);
    let spans = vec![
        PenSpanRecord {
            step_index: 0,
            phase: RelayPhase::TurnOpenPrefill,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: role_bank,
            token_ids: vec![
                portia_core::exo::TOK_MESSAGE_MODEL,
                portia_core::exo::TOK_CONTENT_THINKING,
            ],
            text: "<|message_model|><|content_thinking|>".to_string(),
        },
        PenSpanRecord {
            step_index: 1,
            phase: RelayPhase::ThinkingBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(role_bank),
            consumer_bank: role_bank,
            token_ids: think_toks,
            text: think_md.to_string(),
        },
        PenSpanRecord {
            step_index: 2,
            phase: RelayPhase::PostThinkingPrefill,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: CartridgeBank::OrientTrunk,
            token_ids: vec![
                portia_core::exo::TOK_END_MESSAGE,
                portia_core::exo::TOK_MESSAGE_MODEL,
            ],
            text: "<|end_message|><|message_model|>".to_string(),
        },
        PenSpanRecord {
            step_index: 3,
            phase: RelayPhase::ModeLabel,
            pen: PenOwner::RouterPen,
            producer_bank: Some(CartridgeBank::OrientTrunk),
            consumer_bank: CartridgeBank::ExoPayload(ExoChannel::Read),
            token_ids: vec![ExoChannel::Read.token_id()],
            text: ExoChannel::Read.token_str().to_string(),
        },
        PenSpanRecord {
            step_index: 4,
            phase: RelayPhase::PayloadBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(CartridgeBank::ExoPayload(ExoChannel::Read)),
            consumer_bank: CartridgeBank::Base,
            token_ids: payload_toks,
            text: format!("{payload}<|end_message|>"),
        },
        PenSpanRecord {
            step_index: 5,
            phase: RelayPhase::TurnComplete,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: CartridgeBank::Base,
            token_ids: vec![portia_core::exo::TOK_MODEL_END_SAMPLING],
            text: "<|content_model_end_sampling|>".to_string(),
        },
    ];
    ExoIsaTurnOutput {
        channel: ExoChannel::Read,
        pre_plan_channel: None,
        orient_thinking_md: think_md.to_string(),
        plan_section_md: None,
        raw_payload: payload.to_string(),
        injected_hud: None,
        thinking_truncated: false,
        payload_truncated: false,
        spans,
        seq_len_after: 0,
        captured_sites: BTreeMap::new(),
        l23_clause_attn_mass: Vec::new(),
        visit41_anchor_id: None,
        v41_whitened_max_lag4_cos: None,
        states_blob_sha256: None,
        opcode_logits_13: BTreeMap::new(),
        ..ExoIsaTurnOutput::default()
    }
}

#[tokio::test]
async fn resume_persisted_root_hardens_cold_fallback_drift_transport_err_dangling_children_and_ui_turns()
{
    let tmp = tempfile::tempdir().unwrap();
    init_tiny_git_repo(tmp.path());
    let enc: Arc<dyn PlainBpeEncoder> = Arc::new(BytePlusOneBpeEncoder);

    let sb0 = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            crate::sandbox::DisposableSandboxDir::from_tempdir(&tmp).unwrap(),
        ),
        WorkspaceLease::default(),
    )
    .await
    .unwrap();
    let mut boot_worker = ResumeProbeWorker::default();
    boot_worker
        .scripted_turns
        .push(build_read_span_output(enc.as_ref()));

    let mut cfg = ActorSchedulerConfig::default();
    cfg.resource_profile.breakpoints.pause_every_turns = 1;

    let mut sched0 = ActorScheduler::boot_root(
        &mut boot_worker,
        sb0,
        "Inspect src/lib.rs",
        TmlReasoningEffort::XHigh099,
        cfg.clone(),
        42,
        Arc::clone(&enc),
    )
    .await
    .unwrap();
    let r0 = sched0.run_until_root_done(&mut boot_worker).await.unwrap();
    assert_eq!(r0.total_turns_executed, 1);

    let mut persisted = sched0.node(&ActorNodeId::root()).unwrap().episode.clone();
    // Stamp a snapshot on the tree so we can verify cold fallback clears stale snapshots:
    stamp_tail_post_replay_snapshot(&mut persisted.context_tree, SnapshotId::new("stale_snap"));

    // (d) Dangling live child actors (`active_children > 0` or `has_suspended_children`) fail closed:
    let mut dangling_active = persisted.clone();
    dangling_active.epistemic.active_children = 2;
    let sb_d1 = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            crate::sandbox::DisposableSandboxDir::from_tempdir(&tmp).unwrap(),
        ),
        WorkspaceLease::default(),
    )
    .await
    .unwrap();
    let err_active = ActorScheduler::resume_persisted_root(
        &mut boot_worker,
        sb_d1,
        dangling_active,
        1,
        cfg.clone(),
        42,
        Arc::clone(&enc),
        true,
    )
    .await
    .err()
    .expect("active_children > 0 must fail closed");
    assert!(matches!(
        err_active,
        SchedulerError::Harness(HarnessInternalError::InvalidStateTransition { .. })
    ));

    let mut dangling_susp = persisted.clone();
    dangling_susp.epistemic.has_suspended_children = true;
    let sb_d2 = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            crate::sandbox::DisposableSandboxDir::from_tempdir(&tmp).unwrap(),
        ),
        WorkspaceLease::default(),
    )
    .await
    .unwrap();
    let err_susp = ActorScheduler::resume_persisted_root(
        &mut boot_worker,
        sb_d2,
        dangling_susp,
        1,
        cfg.clone(),
        42,
        Arc::clone(&enc),
        true,
    )
    .await
    .err()
    .expect("has_suspended_children must fail closed");
    assert!(matches!(
        err_susp,
        SchedulerError::Harness(HarnessInternalError::InvalidStateTransition { .. })
    ));

    // (c) Transport `Err` from `clone_kv_slot_with_role` propagates fail-closed (`?`):
    let mut failing_worker = ResumeProbeWorker {
        fail_clone_probe: true,
        ..ResumeProbeWorker::default()
    };
    let sb_err = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            crate::sandbox::DisposableSandboxDir::from_tempdir(&tmp).unwrap(),
        ),
        WorkspaceLease::default(),
    )
    .await
    .unwrap();
    let err_transport = ActorScheduler::resume_persisted_root(
        &mut failing_worker,
        sb_err,
        persisted.clone(),
        1,
        cfg.clone(),
        42,
        Arc::clone(&enc),
        true,
    )
    .await
    .err()
    .expect("transport error must not be swallowed");
    assert!(matches!(err_transport, SchedulerError::Runtime(_)));

    // (a) `!probe.existed` on `warm_kv_already_live == true` falls back cleanly to cold prefill:
    let expected_tokens = flatten_token_tape(&persisted.context_tree).total_tokens;
    let mut restarted_worker = ResumeProbeWorker::default();
    let sb_cold = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            crate::sandbox::DisposableSandboxDir::from_tempdir(&tmp).unwrap(),
        ),
        WorkspaceLease::default(),
    )
    .await
    .unwrap();
    let mut legacy_state = persisted.clone();
    legacy_state.epistemic.posture = WorktreePosture::VerifiedDiff;
    let sched_restarted = ActorScheduler::resume_persisted_root(
        &mut restarted_worker,
        sb_cold,
        legacy_state,
        1,
        cfg.clone(),
        42,
        Arc::clone(&enc),
        true,
    )
    .await
    .expect("missing KV slot must fall back to cold prefill");
    assert_eq!(
        sched_restarted.node(&ActorNodeId::root()).unwrap().episode.epistemic.posture,
        WorktreePosture::Clean,
        "a legacy verified flag has no receipt for the resumed tree"
    );
    assert_eq!(restarted_worker.reset_calls, 1);
    assert_eq!(restarted_worker.slot_tokens["root"].len(), expected_tokens);
    assert!(
        crate::dom::snapshot_cursor::linearize_dom_tree(
            &sched_restarted
                .node(&ActorNodeId::root())
                .unwrap()
                .episode
                .context_tree
        )
        .checkpoints
        .is_empty(),
        "stale worker snapshots must be cleared on cold fallback"
    );

    // (b) `probe.seq_len > tape.total_tokens` resets & cold-replays cleanly, plus nested
    //     `RoseTree` `TurnRecord` (`TurnId(9)`) & `replay_root_on_cpu` `base_ui_turn_index`:
    let mut nested_state = persisted.clone();
    if let Some(turn_tree) = nested_state.context_tree.children.pop() {
        if let ContextNode::TurnRecord(mut rec) = turn_tree.label {
            rec.turn_id = TurnId(9);
            let hdr = enc.encode_plain("folded").unwrap();
            let body = enc.encode_plain("nested container").unwrap();
            let toks =
                FramedWireTokens::frame_exo_role_obs(ExoRoleEnvelope::Tool, &hdr, &body);
            nested_state.context_tree.children.push(RoseTree {
                label: ContextNode::FoldedSection {
                    title: "nested".to_string(),
                    markdown_body: "nested container".to_string(),
                    wire_text: "nested container".to_string(),
                    tokens: toks,
                    post_node_snapshot: None,
                },
                children: vec![RoseTree {
                    label: ContextNode::TurnRecord(rec),
                    children: Vec::new(),
                }],
            });
        }
    }
    assert_eq!(max_next_turn_id_in_tree(&nested_state.context_tree), 10);
    let nested_expected_tokens = flatten_token_tape(&nested_state.context_tree).total_tokens;

    let mut drifted_worker = ResumeProbeWorker::default();
    drifted_worker
        .slot_tokens
        .insert("root".to_string(), vec![7u32; nested_expected_tokens + 64]);
    drifted_worker
        .scripted_turns
        .push(build_read_span_output(enc.as_ref()));

    let sb_drift = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            crate::sandbox::DisposableSandboxDir::from_tempdir(&tmp).unwrap(),
        ),
        WorkspaceLease::default(),
    )
    .await
    .unwrap();
    let mut sched_drift = ActorScheduler::resume_persisted_root(
        &mut drifted_worker,
        sb_drift,
        nested_state,
        10,
        cfg,
        42,
        Arc::clone(&enc),
        true,
    )
    .await
    .expect("drifted seq_len > total_tokens must reset and cold-replay");
    assert_eq!(drifted_worker.reset_calls, 1);
    assert_eq!(
        drifted_worker.slot_tokens["root"].len(),
        nested_expected_tokens
    );

    let r_resumed = sched_drift
        .run_until_root_done(&mut drifted_worker)
        .await
        .unwrap();
    assert_eq!(r_resumed.turn_records.len(), 1);
    assert_eq!(r_resumed.turn_records[0].turn_id, TurnId(10));

    let (_final_env, _summary, wire_spans) = r_resumed
        .replay_root_on_cpu(BankResolutionPolicy::AllRequestedMounted)
        .expect("replay_root_on_cpu on resumed receipt");
    let assistant_ui_turns: Vec<usize> = wire_spans
        .iter()
        .filter_map(|sp| match sp.kind {
            portia_runtime::EpisodeSpanKind::AssistantCollapsedSpan { turn_index, .. }
            | portia_runtime::EpisodeSpanKind::AssistantRelaySpan { turn_index, .. } => {
                Some(turn_index)
            }
            portia_runtime::EpisodeSpanKind::UserPromptSegment { .. }
            | portia_runtime::EpisodeSpanKind::ToolObservation { .. } => None,
        })
        .collect();
    assert!(
        !assistant_ui_turns.is_empty() && assistant_ui_turns.iter().all(|&idx| idx == 10),
        "expected monotonic base_ui_turn_index == 10 on resumed replay, got {assistant_ui_turns:?}"
    );
    let _ = Mode::Read;
}
