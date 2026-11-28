use super::*;
use crate::dom::parse_fold_program;
use crate::sandbox::InProcessGuestPort;
use crate::scheduler::BytePlusOneBpeEncoder;
use portia_core::exo::ReplaySuffixSpan;
use portia_core::hylo::RoseTree;
use portia_core::relay::protocol::ExoIsaTurnOutput;
use portia_core::relay::{BankResolutionPolicy, GrammarCartridgeSpec, PenSpanRecord, RelayPhase};
use portia_core::{NormalizedWireChunk, Mode};
use portia_runtime::{
    ClonedKvSlotOutcome, ConsumeTokenOutcome, PrefillOutcome, SampledTokenOutcome,
};

#[derive(Default)]
pub(super) struct ResumeProbeWorker {
    active_slot: String,
    pub(super) slot_tokens: BTreeMap<String, Vec<u32>>,
    slot_spans: BTreeMap<String, Vec<ReplaySuffixSpan>>,
    reset_calls: usize,
    fail_clone_probe: bool,
    pub(super) scripted_turns: Vec<ExoIsaTurnOutput>,
}

impl WorkerTransport for ResumeProbeWorker {
    fn clone_kv_slot(&mut self, src: &str, dst: &str) -> portia_runtime::Result<bool> {
        Ok(self.clone_kv_slot_with_role(src, dst, None, vec![])?.existed)
    }

    fn splice_kv_slot(&mut self, splice: Collar4SpliceWireSpec, suffix: Vec<ReplaySuffixSpan>,
        _save: Option<SnapshotId>) -> portia_runtime::Result<portia_runtime::SplicedKvSlotOutcome> {
        let spans = self.slot_spans.get_mut(&self.active_slot).unwrap();
        let old_len = self.slot_tokens[&self.active_slot].len();
        let mut keep = splice.prefix_unchanged_tokens - splice.collar_tokens;
        spans.retain_mut(|span| {
            span.token_ids.truncate(keep);
            keep -= span.token_ids.len();
            !span.token_ids.is_empty()
        });
        assert_eq!(keep, 0);
        spans.extend(suffix);
        let tokens: Vec<_> = spans.iter().flat_map(|span| span.token_ids.iter().copied()).collect();
        let seq_len_after = tokens.len();
        self.slot_tokens.insert(self.active_slot.clone(), tokens);
        Ok(portia_runtime::SplicedKvSlotOutcome { seq_len_after, receipt: portia_core::exo::ExoSpliceReceipt {
            regime: splice.regime, prefix_unchanged_tokens: splice.prefix_unchanged_tokens,
            old_suffix_start_token: splice.old_suffix_start_token, new_suffix_start_token: splice.new_suffix_start_token,
            collar_recompute_tokens: splice.collar_tokens, tokens_saved: old_len.saturating_sub(seq_len_after),
        }})
    }

    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        BankResolutionPolicy::AllRequestedMounted
    }

    fn replay_from_snapshot_with_sha(
        &mut self, snapshot_id: SnapshotId, prefix: usize, expected: Option<String>,
        suffix: Vec<ReplaySuffixSpan>, _save: Option<SnapshotId>,
    ) -> portia_runtime::Result<portia_runtime::ReplayedSnapshotOutcome> {
        let spans = self.slot_spans.get_mut(&self.active_slot).unwrap();
        assert_eq!(expected, Some(crate::dom::compute_spans_prefix_sha256(spans, prefix)));
        let mut remaining = prefix;
        spans.retain_mut(|span| {
            span.token_ids.truncate(remaining);
            remaining -= span.token_ids.len();
            !span.token_ids.is_empty()
        });
        assert_eq!(remaining, 0);
        let replayed_suffix_tokens = suffix.iter().map(|span| span.token_ids.len()).sum();
        spans.extend(suffix);
        self.slot_tokens.insert(self.active_slot.clone(), spans.iter().flat_map(|s| s.token_ids.iter().copied()).collect());
        Ok(portia_runtime::ReplayedSnapshotOutcome { snapshot_id, prefix_unchanged_tokens: prefix,
            replayed_suffix_tokens, seq_len_after: prefix + replayed_suffix_tokens })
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
        chunk: NormalizedWireChunk,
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

pub(super) async fn attach_test_sandbox(tmp: &tempfile::TempDir) -> JjSandbox<InProcessGuestPort> {
    JjSandbox::init_or_attach(
        InProcessGuestPort::new(crate::sandbox::DisposableSandboxDir::from_tempdir(tmp).unwrap()),
        WorkspaceLease::default(),
    )
    .await
    .unwrap()
}

pub(super) fn init_tiny_git_repo(root: &std::path::Path) {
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

#[tokio::test]
async fn byte0_legend_changes_only_declaration_and_preserves_worker_snapshot_witness() {
    use portia_core::exo::{DEFAULT_EXO_KERNEL_CARD, EXO_TOOL_DECLARE_XML};

    let compact = "read path:lo-hi; rg; edit; commit; respond";
    let mut lengths = Vec::new();
    for custom in [None, Some(compact)] {
        let tmp = tempfile::tempdir().unwrap();
        init_tiny_git_repo(tmp.path());
        let sandbox = attach_test_sandbox(&tmp).await;
        let mut worker = ResumeProbeWorker::default();
        let scheduler = ActorScheduler::boot_root(
            &mut worker,
            sandbox,
            "Inspect src/lib.rs",
            TmlReasoningEffort::XHigh099,
            ActorSchedulerConfig {
                custom_byte0_tool_legend: custom.map(str::to_owned),
                ..ActorSchedulerConfig::default()
            },
            42,
            Arc::new(BytePlusOneBpeEncoder),
        )
        .await
        .unwrap();
        let root = scheduler.node(&ActorNodeId::root()).unwrap();
        let mut episode = root.episode.clone();
        assert_eq!(
            episode
                .open_turn_spec(0)
                .unwrap()
                .max_orient_thinking_tokens,
            1_536
        );
        episode.effort = TmlReasoningEffort::NONE;
        assert_eq!(
            episode
                .open_turn_spec(0)
                .unwrap()
                .max_orient_thinking_tokens,
            0
        );

        let mut tree = episode.context_tree;
        let ContextNode::Byte0System {
            wire_text, tokens, ..
        } = &tree.children[0].label
        else {
            panic!("expected Byte-0 system declaration");
        };
        let legend = custom.unwrap_or(EXO_TOOL_DECLARE_XML);
        assert_eq!(wire_text.lines().next(), Some(legend));
        let encode = |body: &str| BytePlusOneBpeEncoder.encode_plain(body).unwrap();
        let expected = FramedWireTokens::frame_system_xml(&encode("tool_declare"), &encode(legend))
            .concat_framed(&FramedWireTokens::frame_exo_role_obs(
                ExoRoleEnvelope::System,
                &encode("exo_kernel"),
                &encode(DEFAULT_EXO_KERNEL_CARD),
            ))
            .concat_framed(&FramedWireTokens::frame_role_text(
                ExoRoleEnvelope::System,
                &encode(&ExoEpisodeState::effort_system_body(
                    TmlReasoningEffort::XHigh099,
                )),
            ));
        assert_eq!(tokens, &expected);
        lengths.push(tokens.len());

        let slot = root.kv_slot.as_str();
        let snapshot = SnapshotId::new("boot");
        stamp_tail_post_replay_snapshot(&mut tree, snapshot.clone());
        let plan =
            compute_resolved_snapshot_replay_plan(&tree, &tree, &worker.bank_resolution_policy())
                .unwrap();
        assert_eq!(plan.snapshot_id, snapshot);
        assert!(plan.suffix_spans.is_empty());
        assert_eq!(plan.prefix_unchanged_tokens, worker.slot_tokens[slot].len());
        assert_eq!(
            plan.expected_prefix_sha256,
            crate::dom::compute_spans_prefix_sha256(
                &worker.slot_spans[slot],
                plan.prefix_unchanged_tokens
            )
        );
    }
    assert_eq!(
        lengths[0] - lengths[1],
        EXO_TOOL_DECLARE_XML.len() - compact.len()
    );
}

#[tokio::test]
async fn rewind_reuses_pinned_read_snapshot_only_for_unchanged_content() {
    let tmp = tempfile::tempdir().unwrap();
    init_tiny_git_repo(tmp.path());
    std::fs::write(
        tmp.path().join("src/lib.rs"),
        "first\n    indented\n\tthird\n",
    )
    .unwrap();
    let mut sandbox = attach_test_sandbox(&tmp).await;
    let encoder = BytePlusOneBpeEncoder;
    let mut worker = ResumeProbeWorker::default();
    let mut episode = boot_root_actor_slot(
        &mut worker,
        &KvSlotId::new("root"),
        "Inspect",
        TmlReasoningEffort::HIGH,
        ExoRoleStance::Coordinator,
        SessionAccessMode::ReadOnly,
        None,
        &encoder,
    )
    .unwrap();
    let boot_snapshot = SnapshotId::new("boot");
    stamp_tail_post_replay_snapshot(&mut episode.context_tree, boot_snapshot.clone());
    let program =
        parse_fold_program(r#"ctx.keep_goal().pin_file("src/lib.rs", 2, 3).keep_last_turns(2).build()"#).unwrap();
    let pins = resolve_fold_pin_cache(&sandbox, &program.statements)
        .await
        .unwrap();
    let mut tree = evaluate_fold_program(
        &episode.context_tree,
        &program,
        |spec| {
            assert_eq!(spec, &pins[0].0);
            pins[0].1.clone()
        },
        |text| encoder.encode_plain(text),
    )
    .unwrap();
    assert_pinned_wire(
        &tree,
        r#"{"spans":[{"path":"src/lib.rs","lo":2,"hi":3}]}"#,
        "[pinned \"src/lib.rs\":2-3 (of 3)]\n     2\t    indented\n     3\t\tthird",
    );

    let snapshot = SnapshotId::new("pinned");
    stamp_tail_post_replay_snapshot(&mut tree, snapshot.clone());
    let (rewound, notices) = rewind_tree_to_turn_in_sandbox(&sandbox, &tree, TurnId(0), &encoder)
        .await
        .unwrap();
    assert_eq!(rewound, tree);
    assert!(notices.is_empty());
    let policy = worker.bank_resolution_policy();
    let plan = compute_resolved_snapshot_replay_plan(&tree, &rewound, &policy).unwrap();
    assert_eq!(plan.snapshot_id, snapshot);
    assert!(plan.suffix_spans.is_empty());
    assert_eq!(
        plan.expected_prefix_sha256,
        compute_resolved_token_tape_prefix_sha256(
            &tree,
            &policy,
            flatten_token_tape(&tree).total_tokens
        )
    );

    std::fs::write(
        tmp.path().join("src/lib.rs"),
        "first\n    modified\n\tthird\n",
    )
    .unwrap();
    let (changed, _) = rewind_tree_to_turn_in_sandbox(&sandbox, &tree, TurnId(0), &encoder)
        .await
        .unwrap();
    let ContextNode::PinnedFileExcerpt {
        wire_text,
        tokens,
        post_node_snapshot,
        ..
    } = &changed.children.last().unwrap().label
    else {
        panic!("expected refreshed pin");
    };
    assert_eq!(
        wire_text,
        "[pinned \"src/lib.rs\":2-3 (of 3)]\n     2\t    modified\n     3\t\tthird"
    );
    assert!(post_node_snapshot.is_none());
    let plan = compute_resolved_snapshot_replay_plan(&tree, &changed, &policy).unwrap();
    assert_eq!(plan.snapshot_id, boot_snapshot);
    assert_eq!(
        plan.prefix_unchanged_tokens,
        worker.slot_tokens["root"].len()
    );
    assert_eq!(
        plan.expected_prefix_sha256,
        crate::dom::compute_spans_prefix_sha256(
            &worker.slot_spans["root"],
            plan.prefix_unchanged_tokens
        )
    );
    assert_eq!(
        plan.suffix_spans,
        [ReplaySuffixSpan {
            bank: CartridgeBank::Base,
            pen: PenOwner::HarnessPen,
            token_ids: tokens.as_slice().to_vec(),
        }]
    );

    let ContextNode::PinnedFileExcerpt { path, owner, .. } = &mut tree.children.last_mut().unwrap().label else {
        panic!("expected saved pin");
    };
    *path = WorkspaceRelPath::new("src/ file.rs").unwrap();
    *owner = None;
    let err = validate_rewind_refresh_pins(&tree).unwrap_err();
    assert!(matches!(err, ModelVisibleToolError::IllegalToolCall { tool, detail }
        if tool == "rewind" && detail.contains("src/ file.rs") && detail.contains("Fold")));

    tree.children.push(RoseTree {
        label: ContextNode::UserGoal {
            wire_text: "charter".into(),
            tokens: FramedWireTokens::frame_role_text(
                ExoRoleEnvelope::Parent,
                &encoder.encode_plain("charter").unwrap(),
            ),
            bank: CartridgeBank::Base,
            post_goal_snapshot: Some(SnapshotId::new("stale_charter")),
        },
        children: Vec::new(),
    });
    let charter_end = tree.children.len();
    let completed = InklingExoIsaProtocol::finalize_span_output(
        &policy, &episode.open_turn_spec(1).unwrap(), build_read_span_output(&encoder),
    ).unwrap();
    let call = parse_channel_payload(ExoChannel::Read, &completed.action.raw_payload).unwrap();
    for id in [TurnId(1), TurnId(2)] {
        let outcome = execute_exo_tool_call(&mut sandbox, id, &call).await.unwrap().unwrap();
        let record = build_turn_record_for_completed(
            id, flatten_token_tape(&tree).total_tokens, Some(SnapshotId::new(format!("pre_{id}"))),
            Some(SnapshotId::new(format!("post_{id}"))), &completed, None, Some(call.clone()), outcome, &encoder,
        ).unwrap();
        tree.children.push(RoseTree { label: ContextNode::TurnRecord(Box::new(record)), children: vec![] });
    }
    validate_rewind_refresh_pins(&tree).expect("pin before last charter is not refreshed");
    let (projected, notices) = rewind_tree_to_turn_in_sandbox(&sandbox, &tree, TurnId(1), &encoder).await.unwrap();
    assert!(notices.contains("historical pin \"src/ file.rs\": ownership unknown; not refreshed"));
    assert_eq!(projected.children, tree.children[..charter_end + 1]);
    let pins = resolve_fold_pin_cache(&sandbox, &program.statements)
        .await
        .unwrap();
    let mut folded = evaluate_fold_program(
        &tree,
        &program,
        |_| pins[0].1.clone(),
        |text| encoder.encode_plain(text),
    )
    .unwrap();
    assert!(matches!(
        &folded.children[charter_end - 1].label,
        ContextNode::UserGoal {
            post_goal_snapshot: None,
            ..
        }
    ));
    stamp_tail_post_replay_snapshot(&mut folded, SnapshotId::new("fold_tail"));
    assert!(matches!(&folded.children[charter_end..], [first, last] if
        matches!(&first.label, ContextNode::TurnRecord(rec) if rec.turn_id == TurnId(1)) &&
        matches!(&last.label, ContextNode::TurnRecord(rec) if rec.turn_id == TurnId(2) && rec.post_turn_snapshot == Some(SnapshotId::new("fold_tail")))));
    let (rewind, _) = rewind_tree_to_turn_in_sandbox(&sandbox, &folded, TurnId(1), &encoder)
        .await
        .unwrap();
    let replay = compute_resolved_snapshot_replay_plan(&folded, &rewind, &policy).unwrap();
    assert_eq!(replay.snapshot_id, boot_snapshot);
    assert_eq!(replay.expected_prefix_sha256, plan.expected_prefix_sha256);
    assert_eq!(replay.prefix_unchanged_tokens, plan.prefix_unchanged_tokens);
    assert_eq!(rewind.children, folded.children[..charter_end + 1]);
    let mut suffix = rewind.clone();
    suffix.children.drain(..episode.context_tree.children.len());
    assert_eq!(replay.suffix_spans, flatten_token_tape(&suffix).spans);
}

fn assert_pinned_wire(tree: &crate::dom::ContextTree, invoke: &str, observation: &str) {
    let ContextNode::PinnedFileExcerpt {
        wire_text, tokens, ..
    } = &tree.children.last().unwrap().label
    else {
        panic!("expected a live pin");
    };
    assert_eq!(wire_text, observation);
    let encoder = BytePlusOneBpeEncoder;
    let invoke = encoder.encode_plain(invoke).unwrap();
    let observation = encoder
        .encode_plain(&format!("[t0 op=read kv=pinned]\n{observation}"))
        .unwrap();
    assert_eq!(
        tokens,
        &FramedWireTokens::frame_exo_channel_invoke(true, ExoChannel::Read, &invoke)
            .seal_end_sampling()
            .concat_framed(&FramedWireTokens::frame_role_text(
                ExoRoleEnvelope::Tool,
                &observation
            ))
    );
}

#[tokio::test]
async fn empty_pins_keep_the_requested_read_across_fold_and_rewind() {
    let path = "src/a,b:c.rs";
    let program = parse_fold_program(&format!(
        r#"ctx.keep_goal().pin_file("{path}", 2, 3).build()"#
    ))
    .unwrap();
    let tmp = tempfile::tempdir().unwrap();
    init_tiny_git_repo(tmp.path());
    let file = tmp.path().join(path);
    let encoder = BytePlusOneBpeEncoder;
    let mut worker = ResumeProbeWorker::default();
    let sandbox = attach_test_sandbox(&tmp).await;
    let scheduler = ActorScheduler::boot_root(
        &mut worker,
        sandbox,
        "Inspect",
        TmlReasoningEffort::HIGH,
        ActorSchedulerConfig::default(),
        42,
        Arc::new(encoder),
    )
    .await
    .unwrap();
    let root = &scheduler
        .node(&ActorNodeId::root())
        .unwrap()
        .episode
        .context_tree;
    let sandbox = &scheduler.sandbox;
    let invoke = r#"{"spans":[{"path":"src/a,b:c.rs","lo":2,"hi":3}]}"#;
    for (initial, lines) in [("", 0), ("first\n", 1)] {
        std::fs::write(&file, initial).unwrap();
        let pins = resolve_fold_pin_cache(sandbox, &program.statements)
            .await
            .unwrap();
        let mut tree = evaluate_fold_program(
            root,
            &program,
            |spec| {
                assert_eq!(spec, &pins[0].0);
                pins[0].1.clone()
            },
            |text| encoder.encode_plain(text),
        )
        .unwrap();
        assert_pinned_wire(
            &tree,
            invoke,
            &format!("[pinned {path:?}: no lines (of {lines})]"),
        );
        let ContextNode::PinnedFileExcerpt {
            requested_bounds,
            lo,
            hi,
            ..
        } = &tree.children.last().unwrap().label
        else {
            panic!("expected pin")
        };
        assert_eq!(*requested_bounds, Some((2, 3)));
        assert_eq!((*lo, *hi), if lines == 0 { (0, 0) } else { (2, 1) });
        let snapshot = SnapshotId::new("empty_pin");
        stamp_tail_post_replay_snapshot(&mut tree, snapshot.clone());
        let saved = serde_json::from_slice(&serde_json::to_vec(&tree).unwrap()).unwrap();
        let (rewind, notices) = rewind_tree_to_turn_in_sandbox(sandbox, &saved, TurnId(0), &encoder)
            .await
            .unwrap();
        assert_eq!(rewind, tree);
        assert!(notices.is_empty());
        let policy = worker.bank_resolution_policy();
        let replay = compute_resolved_snapshot_replay_plan(&tree, &rewind, &policy).unwrap();
        assert_eq!(replay.snapshot_id, snapshot);
        assert!(replay.suffix_spans.is_empty());
        assert_eq!(
            replay.expected_prefix_sha256,
            compute_resolved_token_tape_prefix_sha256(
                &tree,
                &policy,
                flatten_token_tape(&tree).total_tokens
            )
        );

        std::fs::write(&file, "first\n  two\n\tthree\nlast\n").unwrap();
        let (refreshed, _) = rewind_tree_to_turn_in_sandbox(sandbox, &rewind, TurnId(0), &encoder)
            .await
            .unwrap();
        let body = "     2\t  two\n     3\t\tthree";
        assert_pinned_wire(
            &refreshed,
            invoke,
            &format!("[pinned {path:?}:2-3 (of 4)]\n{body}"),
        );
        assert!(matches!(
            refreshed.children.last().unwrap().label,
            ContextNode::PinnedFileExcerpt {
                post_node_snapshot: None,
                ..
            }
        ));
    }
}

fn build_read_span_output(enc: &dyn PlainBpeEncoder) -> ExoIsaTurnOutput {
    build_span_output(enc, ExoChannel::Read, r#"{"spans":[{"path":"src/lib.rs"}]}"#)
}

pub(super) fn build_span_output(enc: &dyn PlainBpeEncoder, channel: ExoChannel, payload: &str) -> ExoIsaTurnOutput {
    let role_bank = CartridgeBank::ExoRole(ExoRoleStance::Coordinator);
    let think_md = "check src/lib.rs";
    let think_toks = enc.encode_plain(think_md).unwrap().into_vec();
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
            consumer_bank: CartridgeBank::ExoPayload(channel),
            token_ids: vec![channel.token_id()],
            text: channel.token_str().to_string(),
        },
        PenSpanRecord {
            step_index: 4,
            phase: RelayPhase::PayloadBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(CartridgeBank::ExoPayload(channel)),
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
        channel,
        orient_thinking_md: think_md.to_string(),
        raw_payload: payload.to_string(),
        spans,
        ..ExoIsaTurnOutput::default()
    }
}

#[tokio::test]
async fn invalid_cached_trim_rejects_fork_before_allocating_any_sibling() {
    let tmp = tempfile::tempdir().unwrap();
    init_tiny_git_repo(tmp.path());
    let mut worker = ResumeProbeWorker::default();
    let mut scheduler = ActorScheduler::boot_root(
        &mut worker, attach_test_sandbox(&tmp).await, "Inspect", TmlReasoningEffort::HIGH,
        ActorSchedulerConfig::default(), 42, Arc::new(BytePlusOneBpeEncoder),
    ).await.unwrap();
    let payload = serde_json::json!({"subtasks": [
        {"name": "first", "role_stance": "reviewer", "owned_paths": [], "contract": "Review lib"},
        {"name": "second", "role_stance": "reviewer", "owned_paths": [], "contract": "Review tests",
         "boot_mode": {"mode": "cached_clone", "boot_trim_script": r#"ctx.keep_goal().pin_file("src/ file.rs", 1, 1).build()"#}}
    ]});
    worker.scripted_turns.push(build_span_output(&BytePlusOneBpeEncoder, ExoChannel::Fork, &payload.to_string()));
    assert!(matches!(scheduler.step_next_turn(&mut worker).await.unwrap(), Some(ActorTurnOutcome::Continued { .. })));
    let root = scheduler.node(&ActorNodeId::root()).unwrap();
    let ContextNode::TurnRecord(rec) = &root.episode.context_tree.children.last().unwrap().label else { panic!("no Fork turn"); };
    assert!(matches!(&rec.outcome, ExoToolOutcome::ModelError {
        channel: ExoChannel::Fork, error: ModelVisibleToolError::SupervisionRejected { detail, .. }
    } if detail.contains("second") && detail.contains("src/ file.rs")));
    assert!(root.active_children.is_empty());
    assert_eq!(scheduler.nodes.len(), 1);
    assert_eq!(scheduler.sandbox.actor_count(), 1);
    assert_eq!(worker.slot_tokens.keys().collect::<Vec<_>>(), [&root.kv_slot.as_str()]);
}

#[tokio::test]
async fn resume_persisted_root_hardens_cold_fallback_drift_transport_err_dangling_children_and_ui_turns()
{
    let tmp = tempfile::tempdir().unwrap();
    init_tiny_git_repo(tmp.path());
    let enc: Arc<dyn PlainBpeEncoder> = Arc::new(BytePlusOneBpeEncoder);

    let sb0 = attach_test_sandbox(&tmp).await;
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
    let sb_d1 = attach_test_sandbox(&tmp).await;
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
    let sb_d2 = attach_test_sandbox(&tmp).await;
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
    let sb_err = attach_test_sandbox(&tmp).await;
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
    let sb_cold = attach_test_sandbox(&tmp).await;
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

    let sb_drift = attach_test_sandbox(&tmp).await;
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
