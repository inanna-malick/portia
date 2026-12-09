use super::*;
use crate::dom::parse_fold_program;
use crate::sandbox::InProcessGuestPort;
use crate::scheduler::BytePlusOneBpeEncoder;
use portia_core::exo::ReplaySuffixSpan;
use portia_core::hylo::RoseTree;
use portia_core::relay::protocol::inkling_exo_isa::ExoDeflatedTurnInterventionSpec;
use portia_core::relay::protocol::ExoIsaTurnOutput;
use portia_core::relay::{BankResolutionPolicy, GrammarCartridgeSpec, PenSpanRecord, RelayPhase};
use portia_core::{NormalizedWireChunk, Mode};
use portia_runtime::{
    ClonedKvSlotOutcome, ConsumeTokenOutcome, PrefillOutcome, SampledTokenOutcome,
};

#[derive(Clone)]
struct ProbeSnapshot {
    spans: Vec<ReplaySuffixSpan>,
    interventions: Vec<(usize, ExoDeflatedTurnInterventionSpec)>,
}

#[derive(Default)]
pub(super) struct ResumeProbeWorker {
    active_slot: String,
    pub(super) slot_tokens: BTreeMap<String, Vec<u32>>,
    slot_spans: BTreeMap<String, Vec<ReplaySuffixSpan>>,
    reset_calls: usize,
    unsupported_token_batches: bool,
    pub(super) interventions: Vec<(usize, ExoDeflatedTurnInterventionSpec)>,
    fail_clone_probe: bool,
    abort_thinking: bool,
    reported_deflated_cursor: Option<usize>,
    snapshots: BTreeMap<(String, SnapshotId), ProbeSnapshot>,
    pub(super) scripted_turns: Vec<ExoIsaTurnOutput>,
    pub(super) bank_policy_override: Option<BankResolutionPolicy>,
    pub(super) splice_calls: usize,
    pub(super) observed_pre_turn_snapshots: Vec<Option<SnapshotId>>,
}

impl ResumeProbeWorker {
    fn save_tip(&mut self, save: Option<SnapshotId>) {
        if let Some(id) = save {
            let snapshot = ProbeSnapshot {
                spans: self.slot_spans[&self.active_slot].clone(),
                interventions: self.interventions.clone(),
            };
            self.snapshots
                .insert((self.active_slot.clone(), id), snapshot);
        }
    }
}

impl WorkerTransport for ResumeProbeWorker {
    fn clone_kv_slot(&mut self, src: &str, dst: &str) -> portia_runtime::Result<bool> {
        Ok(self.clone_kv_slot_with_role(src, dst, None, vec![])?.existed)
    }

    fn splice_kv_slot(
        &mut self,
        splice: Collar4SpliceWireSpec,
        suffix: Vec<ReplaySuffixSpan>,
        save: Option<SnapshotId>,
    ) -> portia_runtime::Result<portia_runtime::SplicedKvSlotOutcome> {
        self.splice_calls += 1;
        let spans = self.slot_spans.get_mut(&self.active_slot).unwrap();
        let old_len = self.slot_tokens[&self.active_slot].len();
        let mut keep = splice.prefix_unchanged_tokens - splice.collar_tokens;
        spans.retain_mut(|span| {
            span.token_ids.truncate(keep);
            keep -= span.token_ids.len();
            !span.token_ids.is_empty()
        });
        assert_eq!(keep, 0);
        self.interventions
            .retain(|(offset, _)| *offset < splice.prefix_unchanged_tokens);
        spans.extend(suffix);
        let tokens: Vec<_> = spans.iter().flat_map(|span| span.token_ids.iter().copied()).collect();
        let seq_len_after = tokens.len();
        self.slot_tokens.insert(self.active_slot.clone(), tokens);
        self.save_tip(save);
        Ok(portia_runtime::SplicedKvSlotOutcome {
            seq_len_after,
            receipt: portia_core::exo::ExoSpliceReceipt {
                regime: splice.regime,
                prefix_unchanged_tokens: splice.prefix_unchanged_tokens,
                old_suffix_start_token: splice.old_suffix_start_token,
                new_suffix_start_token: splice.new_suffix_start_token,
                collar_recompute_tokens: splice.collar_tokens,
                tokens_saved: old_len.saturating_sub(seq_len_after),
            },
        })
    }

    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        self.bank_policy_override
            .clone()
            .unwrap_or(BankResolutionPolicy::AllRequestedMounted)
    }

    fn replay_from_snapshot_with_sha(
        &mut self,
        snapshot_id: SnapshotId,
        prefix: usize,
        expected: Option<String>,
        suffix: Vec<ReplaySuffixSpan>,
        save: Option<SnapshotId>,
    ) -> portia_runtime::Result<portia_runtime::ReplayedSnapshotOutcome> {
        let spans = self.slot_spans.get_mut(&self.active_slot).unwrap();
        if let Some(saved) = self
            .snapshots
            .get(&(self.active_slot.clone(), snapshot_id.clone()))
        {
            assert_eq!(
                prefix,
                saved
                    .spans
                    .iter()
                    .map(|span| span.token_ids.len())
                    .sum::<usize>()
            );
            spans.clone_from(&saved.spans);
            self.interventions.clone_from(&saved.interventions);
        }
        self.interventions.retain(|(offset, _)| *offset < prefix);
        assert_eq!(
            expected,
            Some(crate::dom::compute_spans_prefix_sha256(spans, prefix))
        );
        let mut remaining = prefix;
        spans.retain_mut(|span| {
            span.token_ids.truncate(remaining);
            remaining -= span.token_ids.len();
            !span.token_ids.is_empty()
        });
        assert_eq!(remaining, 0);
        let replayed_suffix_tokens = suffix.iter().map(|span| span.token_ids.len()).sum();
        spans.extend(suffix);
        self.slot_tokens.insert(
            self.active_slot.clone(),
            spans
                .iter()
                .flat_map(|s| s.token_ids.iter().copied())
                .collect(),
        );
        self.save_tip(save);
        Ok(portia_runtime::ReplayedSnapshotOutcome {
            snapshot_id,
            prefix_unchanged_tokens: prefix,
            replayed_suffix_tokens,
            seq_len_after: prefix + replayed_suffix_tokens,
        })
    }

    fn reset_session(&mut self) -> portia_runtime::Result<()> {
        self.reset_calls += 1;
        self.snapshots
            .retain(|(slot, _), _| slot != &self.active_slot);
        self.interventions.clear();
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
        if self.unsupported_token_batches {
            return Err(WorkerFatalError::UnsupportedTokenBatchReplay.into());
        }
        let slot = self
            .slot_tokens
            .entry(self.active_slot.clone())
            .or_default();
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

    fn replay_deflated_turn(
        &mut self,
        spans: Vec<ReplaySuffixSpan>,
        intervention: ExoDeflatedTurnInterventionSpec,
        save: Option<SnapshotId>,
    ) -> portia_runtime::Result<portia_runtime::stdio_client::ReplayedDeflatedTurnOutcome> {
        let prefix = self.slot_tokens[&self.active_slot].len();
        self.interventions.push((prefix, intervention));
        for span in spans {
            self.prefill_token_batches(
                span.bank,
                span.pen,
                &[span.token_ids],
                KvPrefillDisposition::AppendIntraTurnKv,
            )?;
        }
        self.save_tip(save);
        Ok(portia_runtime::stdio_client::ReplayedDeflatedTurnOutcome {
            seq_len_after: self
                .reported_deflated_cursor
                .unwrap_or(self.slot_tokens[&self.active_slot].len()),
        })
    }

    fn sample_token(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        _phase: RelayPhase,
        _allowed_token_ids: Option<Vec<u32>>,
        _grammar_spec: Option<GrammarCartridgeSpec>,
        _sampling: Option<portia_runtime::ThinkingSampling>,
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
        self.observed_pre_turn_snapshots
            .push(spec.save_pre_turn_snapshot.clone());
        if self.abort_thinking {
            return Err(RuntimeError::ThinkingBudgetAborted {
                phase: portia_core::exo::ExoThinkingPhase::ThinkingBody,
                budget: spec.max_orient_thinking_tokens,
                slot_id: spec.kv_slot.map(|slot| slot.0),
            });
        }
        if self.scripted_turns.is_empty() {
            return Err(WorkerFatalError::ProtocolMismatch("no scripted turn".into()).into());
        }
        let mut out = self.scripted_turns.remove(0);
        // A real worker stamps each span with the bank the request asked for; mirror that so a
        // scripted `ExoRole` thinking body follows the hylo-phase projection of `role_stance_bank`.
        for sp in &mut out.spans {
            if matches!(sp.phase, RelayPhase::ThinkingBody | RelayPhase::TurnOpenPrefill) {
                if matches!(sp.consumer_bank, CartridgeBank::ExoRole(_)) {
                    sp.consumer_bank = spec.role_stance_bank;
                }
                if matches!(sp.producer_bank, Some(CartridgeBank::ExoRole(_))) {
                    sp.producer_bank = Some(spec.role_stance_bank);
                }
            }
        }
        let slot_name = spec
            .kv_slot
            .as_ref()
            .map_or("root", |s| s.as_str())
            .to_string();
        let slot = self.slot_tokens.entry(slot_name.clone()).or_default();
        if let Some(intervention) = &out.deflated_intervention {
            self.interventions.push((slot.len(), intervention.clone()));
        }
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
    let default_legend = crate::render_byte0_legend_for_profile(Default::default());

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
        let legend = custom.unwrap_or(&default_legend);
        assert!(wire_text.starts_with(legend));
        let encode = |body: &str| BytePlusOneBpeEncoder.encode_plain(body).unwrap();
        let expected = FramedWireTokens::frame_system_xml(&encode("tool_declare"), &encode(legend))
            .concat_framed(&FramedWireTokens::frame_role_text(
                ExoRoleEnvelope::System,
                &encode(portia_core::exo::DEFAULT_EXO_KERNEL_CARD),
            ))
            .concat_framed(&FramedWireTokens::frame_role_text(
                ExoRoleEnvelope::System,
                &encode(&TmlReasoningEffort::XHigh099.system_body()),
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
        default_legend.len() - compact.len()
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
        &crate::render_byte0_legend_for_profile(Default::default()),
        Default::default(),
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
    let err = validate_rewind(&tree, TurnId(0)).unwrap_err();
    assert!(
        matches!(err, ModelVisibleToolError::IllegalToolCall { tool, detail }
        if tool == "rewind" && detail.contains("src/ file.rs") && detail.contains("Fold"))
    );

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
    let call = parse_channel_payload(portia_core::exo::ExoWireProfile::LegacyJson, ExoChannel::Read, &completed.action.raw_payload).unwrap();
    for id in [TurnId(1), TurnId(2)] {
        let outcome = execute_exo_tool_call(&mut sandbox, id, &call).await.unwrap().unwrap();
        let record = build_turn_record_for_completed(
            id, flatten_token_tape(&tree).total_tokens, Some(SnapshotId::new(format!("pre_{id}"))),
            Some(SnapshotId::new(format!("post_{id}"))), &completed, None, Some(call.clone()), outcome, &encoder,
        ).unwrap();
        tree.children.push(RoseTree { label: ContextNode::TurnRecord(Box::new(record)), children: vec![] });
    }
    validate_rewind(&tree, TurnId(0)).expect("pin before last charter is not refreshed");
    let (projected, notices) = rewind_tree_to_turn_in_sandbox(&sandbox, &tree, TurnId(1), &encoder)
        .await
        .unwrap();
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
            thinking_budget_forced: false,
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
            thinking_budget_forced: false,
            step_index: 1,
            phase: RelayPhase::ThinkingBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(role_bank),
            consumer_bank: role_bank,
            token_ids: think_toks,
            text: think_md.to_string(),
        },
        PenSpanRecord {
            thinking_budget_forced: false,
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
            thinking_budget_forced: false,
            step_index: 3,
            phase: RelayPhase::ModeLabel,
            pen: PenOwner::RouterPen,
            producer_bank: Some(CartridgeBank::OrientTrunk),
            consumer_bank: CartridgeBank::ExoPayload(channel),
            token_ids: vec![channel.token_id()],
            text: channel.token_str().to_string(),
        },
        PenSpanRecord {
            thinking_budget_forced: false,
            step_index: 4,
            phase: RelayPhase::PayloadBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(CartridgeBank::ExoPayload(channel)),
            consumer_bank: CartridgeBank::Base,
            token_ids: payload_toks,
            text: format!("{payload}<|end_message|>"),
        },
        PenSpanRecord {
            thinking_budget_forced: false,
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

#[test]
fn byte0_frames_profile_matched_declaration_and_kernel_card_then_validates_resume() {
    use crate::automaton::exo_isa_wire::{
        render_kernel_card_for_profile, NATIVE_SYMPATHETIC_KERNEL_CARD,
    };
    use portia_core::exo::{ExoWireProfile, TOK_CONTENT_TEXT, TOK_MESSAGE_SYSTEM};

    let encoder = BytePlusOneBpeEncoder;
    let encode = |body: &str| {
        crate::scheduler::boot::encode_plain_internal(&encoder, body).unwrap()
    };
    let effort_frame = ExoEpisodeState::frame_effort_system_tokens(TmlReasoningEffort::HIGH, |body| {
        crate::scheduler::boot::encode_plain_internal(&encoder, body)
    })
    .unwrap();

    for profile in [
        ExoWireProfile::LegacyJson,
        ExoWireProfile::NativeSympathetic,
        ExoWireProfile::TmlNativeBash,
        ExoWireProfile::TmlNativeTools,
    ] {
        let legend = crate::render_byte0_legend_for_profile(profile);
        let kernel_card = render_kernel_card_for_profile(profile);
        let mut worker = ResumeProbeWorker::default();
        let episode = boot_root_actor_slot(
            &mut worker,
            &KvSlotId::new("root"),
            "Inspect src/lib.rs",
            TmlReasoningEffort::HIGH,
            ExoRoleStance::Coordinator,
            SessionAccessMode::ReadOnly,
            &legend,
            profile,
            &encoder,
        )
        .unwrap();

        let declaration =
            FramedWireTokens::frame_system_xml(&encode("tool_declare"), &encode(&legend));
        let card_frame =
            FramedWireTokens::frame_role_text(ExoRoleEnvelope::System, &encode(kernel_card));
        let full = declaration
            .clone()
            .concat_framed(&card_frame)
            .concat_framed(&effort_frame);

        let ContextNode::Byte0System {
            wire_text, tokens, ..
        } = &episode.context_tree.children[0].label
        else {
            panic!("expected Byte-0 system declaration");
        };
        assert_eq!(tokens, &full, "{profile:?}");
        assert!(wire_text.contains(kernel_card), "{profile:?}");
        assert!(!wire_text.contains("exo_kernel"), "{profile:?}");
        // Exactly two anonymous system text blocks: the kernel card and the effort message.
        let opener = [TOK_MESSAGE_SYSTEM, TOK_CONTENT_TEXT];
        assert_eq!(
            tokens
                .as_slice()
                .windows(opener.len())
                .filter(|window| *window == opener)
                .count(),
            2,
            "{profile:?}"
        );

        let config = ActorSchedulerConfig {
            wire_profile: profile,
            ..Default::default()
        };
        assert_eq!(episode.wire_profile, profile);
        assert!(config.validate_resume(&episode, &encoder).is_ok(), "{profile:?}");

        // A persisted Byte-0 that lost its trailing effort frame must be rejected.
        let mut truncated = episode.clone();
        let ContextNode::Byte0System { tokens, .. } = &mut truncated.context_tree.children[0].label
        else {
            panic!("expected Byte-0 system declaration");
        };
        *tokens = declaration.concat_framed(&card_frame);
        assert!(config.validate_resume(&truncated, &encoder).is_err(), "{profile:?}");

        // A duplicated effort frame ahead of the tail frame must be rejected.
        let mut duplicated = episode.clone();
        let ContextNode::Byte0System { tokens, .. } =
            &mut duplicated.context_tree.children[0].label
        else {
            panic!("expected Byte-0 system declaration");
        };
        *tokens = full.concat_framed(&effort_frame);
        assert!(config.validate_resume(&duplicated, &encoder).is_err(), "{profile:?}");

        // A live configuration on the sibling profile must be rejected.
        let crossed = ActorSchedulerConfig {
            wire_profile: match profile {
                ExoWireProfile::LegacyJson => ExoWireProfile::NativeSympathetic,
                ExoWireProfile::NativeSympathetic => ExoWireProfile::TmlNativeBash,
                ExoWireProfile::TmlNativeBash => ExoWireProfile::TmlNativeTools,
                ExoWireProfile::TmlNativeTools => ExoWireProfile::LegacyJson,
            },
            ..Default::default()
        };
        assert!(crossed.validate_resume(&episode, &encoder).is_err(), "{profile:?}");
    }

    // The sympathetic card teaches non-JSON surfaces only.
    assert_eq!(
        kernel_card_for(ExoWireProfile::LegacyJson),
        portia_core::exo::DEFAULT_EXO_KERNEL_CARD
    );
    assert!(NATIVE_SYMPATHETIC_KERNEL_CARD.contains("`read`: `src/lib.rs:1-60`"));
    for forbidden in ["\"path\"", "\"cmd\"", "Next: <opcode>", "exo_kernel"] {
        assert!(
            !NATIVE_SYMPATHETIC_KERNEL_CARD.contains(forbidden),
            "sympathetic kernel card must not advertise {forbidden}"
        );
    }

    fn kernel_card_for(profile: ExoWireProfile) -> &'static str {
        render_kernel_card_for_profile(profile)
    }
}

pub(super) mod replay;

#[tokio::test]
async fn thinking_closure_and_profile_bind_live_dom_stream_and_replay() {
    use crate::schema::wire_codec::{NativeCodingToolset, ToolsetHList};
    use portia_core::exo::{ExoTurnTerminationKind, ExoWireProfile};

    let raw = r#"{"spans":[{"path":"src/lib.rs"}]}"#;
    let call =
        crate::parse_channel_payload(ExoWireProfile::LegacyJson, ExoChannel::Read, raw).unwrap();
    for profile in [
        ExoWireProfile::LegacyJson,
        ExoWireProfile::NativeSympathetic,
    ] {
        let wire = match profile {
            ExoWireProfile::LegacyJson => raw.to_owned(),
            ExoWireProfile::NativeSympathetic => {
                NativeCodingToolset::encode_exo_call(&call).unwrap()
            }
            ExoWireProfile::TmlNativeBash | ExoWireProfile::TmlNativeTools => {
                unreachable!("15-op Read channel loop")
            }
        };
        for forced in [false, true] {
            let tmp = tempfile::tempdir().unwrap();
            init_tiny_git_repo(tmp.path());
            let mut worker = ResumeProbeWorker::default();
            let mut output = build_span_output(&BytePlusOneBpeEncoder, ExoChannel::Read, &wire);
            let budget = output.spans[1].token_ids.len() + usize::from(!forced);
            output.spans[2].thinking_budget_forced = forced;
            output.thinking_budget_forced = forced;
            output.thinking_truncated = forced;
            worker.scripted_turns.push(output);
            let mut config = ActorSchedulerConfig {
                wire_profile: profile,
                ..Default::default()
            };
            config.resource_profile.max_orient_thinking_tokens = budget;
            let mut scheduler = ActorScheduler::boot_root(
                &mut worker,
                attach_test_sandbox(&tmp).await,
                "Inspect",
                TmlReasoningEffort::HIGH,
                config,
                42,
                Arc::new(BytePlusOneBpeEncoder),
            )
            .await
            .unwrap();
            scheduler.step_next_turn(&mut worker).await.unwrap();
            let record = &scheduler.turn_records()[0];
            assert!(record.outcome_ok);
            assert_eq!(record.wire_profile, profile);
            assert_eq!(record.thinking_budget_forced, forced);
            assert_eq!(record.bank_spans.iter().filter(|span| span.thinking_budget_forced)
                .map(|span| span.phase).collect::<Vec<_>>(),
                if forced { vec![RelayPhase::PostThinkingPrefill] } else { vec![] });
            assert_eq!(
                record.termination,
                if forced {
                    ExoTurnTerminationKind::ThinkingBudgetForced
                } else {
                    ExoTurnTerminationKind::Clean
                }
            );
            let root = scheduler.node(scheduler.root_id()).unwrap();
            assert!(root.episode.context_tree.children.iter().any(|n| {
                matches!(&n.label, ContextNode::TurnRecord(turn) if turn.thinking_budget_forced == forced)
            }));
            let initial = scheduler.initial_root_episode_state.clone();
            let replay = |state: &ExoEpisodeState| {
                replay_episode_tape_on_cpu(
                    state,
                    &root.replay_tape,
                    worker.bank_resolution_policy(),
                )
            };
            let (replayed, _, _) = replay(&initial).unwrap();
            assert_eq!(replayed.context_tree, root.episode.context_tree);
            let mut crossed = initial;
            crossed.wire_profile = match profile {
                ExoWireProfile::LegacyJson => ExoWireProfile::NativeSympathetic,
                ExoWireProfile::NativeSympathetic => ExoWireProfile::LegacyJson,
                ExoWireProfile::TmlNativeBash | ExoWireProfile::TmlNativeTools => {
                    ExoWireProfile::LegacyJson
                }
            };
            assert!(replay(&crossed).is_err());
        }
    }
}

#[tokio::test]
async fn budget_abort_records_a_channelless_attempt_before_tool_dispatch() {
    let tmp = tempfile::tempdir().unwrap();
    init_tiny_git_repo(tmp.path());
    let mut worker = ResumeProbeWorker {
        abort_thinking: true,
        ..Default::default()
    };
    let mut config = ActorSchedulerConfig::default();
    config.resource_profile.thinking_budget_policy =
        portia_core::ThinkingBudgetPolicy::AbortOnBudget;
    config.resource_profile.max_orient_thinking_tokens = 1;
    let mut scheduler = ActorScheduler::boot_root(
        &mut worker,
        attach_test_sandbox(&tmp).await,
        "Inspect",
        TmlReasoningEffort::HIGH,
        config,
        42,
        Arc::new(BytePlusOneBpeEncoder),
    )
    .await
    .unwrap();
    let before = scheduler.initial_root_episode_state.context_tree.clone();
    let err = scheduler.step_next_turn(&mut worker).await.unwrap_err();
    let SchedulerError::ThinkingBudgetAborted {
        attempt,
        additional_attempts,
    } = err
    else {
        panic!("expected a thinking-budget abort");
    };
    assert!(additional_attempts.is_empty());
    assert_eq!(attempt.actor_id, ActorId::root());
    assert_eq!(attempt.budget, 1);
    let json = serde_json::to_value(attempt).unwrap();
    assert_eq!(json["termination"], "thinking_budget_aborted");
    assert!(json.get("channel").is_none());
    assert_eq!(
        scheduler
            .node(scheduler.root_id())
            .unwrap()
            .episode
            .context_tree,
        before
    );
    assert!(scheduler.turn_records().is_empty());
}

#[cfg(test)]
fn build_tml_native_tools_turn_output(
    encoder: &dyn PlainBpeEncoder,
    thinking_md: &str,
    blocks: &[(&str, ExoChannel, &str)],
) -> ExoIsaTurnOutput {
    use portia_core::exo::{TOK_CONTENT_TEXT, TOK_INVOKE_TOOL_JSON};
    use portia_core::relay::protocol::inkling_exo_isa::OptionCSpanEndings;

    let role_bank = CartridgeBank::ExoRole(ExoRoleStance::Coordinator);
    let orient_bank = CartridgeBank::OrientTrunk;
    let think_toks = encoder.encode_plain(thinking_md).unwrap();

    let mut owned_mode_toks: Vec<Vec<u32>> = Vec::with_capacity(blocks.len());
    let mut owned_body_toks: Vec<Vec<u32>> = Vec::with_capacity(blocks.len());
    let mut owned_mode_strs: Vec<String> = Vec::with_capacity(blocks.len());
    for &(hdr_or_text, _ch, body) in blocks {
        if hdr_or_text == "<|content_text|>" {
            owned_mode_toks.push(vec![TOK_CONTENT_TEXT]);
            owned_mode_strs.push("<|content_text|>".to_string());
        } else {
            let mut m_toks = encoder.encode_plain(hdr_or_text).unwrap().as_slice().to_vec();
            m_toks.push(TOK_INVOKE_TOOL_JSON);
            owned_mode_toks.push(m_toks);
            owned_mode_strs.push(format!("{hdr_or_text}<|content_invoke_tool_json|>"));
        }
        owned_body_toks.push(encoder.encode_plain(body).unwrap().as_slice().to_vec());
    }

    type ScriptedTmlBlock<'a> = (&'a str, &'a [u32], CartridgeBank, &'a str, &'a [u32]);
    let span_blocks: Vec<ScriptedTmlBlock<'_>> = blocks
        .iter()
        .enumerate()
        .map(|(idx, &(_hdr, ch, body))| {
            (
                owned_mode_strs[idx].as_str(),
                owned_mode_toks[idx].as_slice(),
                CartridgeBank::ExoPayload(ch),
                body,
                owned_body_toks[idx].as_slice(),
            )
        })
        .collect();

    let spans = InklingExoIsaProtocol::build_tml_native_tools_spans(
        true,
        role_bank,
        orient_bank,
        thinking_md,
        think_toks.as_slice(),
        &span_blocks,
        OptionCSpanEndings::default(),
    )
    .expect("valid TmlNativeTools spans");

    let primary_channel = blocks
        .iter()
        .find(|&&(hdr, _, _)| hdr != "<|content_text|>")
        .map(|&(_, ch, _)| ch)
        .unwrap_or(blocks[0].1);
    let raw_payload = if blocks.len() == 1 {
        blocks[0].2.to_string()
    } else {
        blocks
            .iter()
            .filter(|&&(hdr, _, _)| hdr != "<|content_text|>")
            .map(|&(_, _, b)| b)
            .next()
            .unwrap_or(blocks[0].2)
            .to_string()
    };
    let seq_len_after = spans.iter().map(|s| s.token_ids.len()).sum();

    let mut out = build_span_output(encoder, ExoChannel::Read, "{}");
    out.thinking_budget_forced = false;
    out.channel = primary_channel;
    out.pre_plan_channel = None;
    out.orient_thinking_md = thinking_md.to_string();
    out.plan_section_md = None;
    out.raw_payload = raw_payload;
    out.injected_hud = None;
    out.thinking_truncated = false;
    out.payload_truncated = false;
    out.spans = spans;
    out.seq_len_after = seq_len_after;
    out
}

#[tokio::test]
async fn tml_native_tools_multi_turn_grep_read_edit_bash_respond_and_format_error_retry_e2e() {
    use portia_core::exo::{
        ExoTurnTerminationKind, ExoWireProfile, ParsedTmlNativeToolCall,
        DEFAULT_EXO_MAX_TURN_TOKENS, TOK_CONTENT_TEXT, TOK_MESSAGE_TOOL, TOK_MESSAGE_USER,
    };
    use portia_core::PrefillSegmentKind;

    let tmp = tempfile::tempdir().unwrap();
    init_tiny_git_repo(tmp.path());
    std::fs::write(tmp.path().join("app.py"), "def calc():\n    return 0\n").unwrap();
    std::fs::write(
        tmp.path().join("test_app.py"),
        "import unittest\nimport app\nclass TestApp(unittest.TestCase):\n    def test_calc(self):\n        self.assertEqual(app.calc(), 42)\n",
    )
    .unwrap();

    let enc = BytePlusOneBpeEncoder;
    let mut worker = ResumeProbeWorker::default();

    // Turn 0: `grep` with 0 matches -> MUST stay `ExoToolOutcome::Ok` (`Prefill:ToolObs`), not `ToolObsError`!
    let grep_zero = ParsedTmlNativeToolCall::Grep {
        pattern: "nonexistent_symbol_xyz".to_string(),
        path: None,
        glob: None,
        case_insensitive: false,
        context_lines: None,
        max_hits: None,
    };
    worker.scripted_turns.push(build_tml_native_tools_turn_output(
        &enc,
        "```python\n# unclosed markdown fence allowed in unconstrained TmlNativeTools thinking\n",
        &[("grep", ExoChannel::Rg, &grep_zero.encode_invoke_json())],
    ));

    // Turn 1: `grep` locating `def calc` in `app.py`:
    let grep_hit = ParsedTmlNativeToolCall::Grep {
        pattern: "def calc".to_string(),
        path: Some("app.py".to_string()),
        glob: None,
        case_insensitive: false,
        context_lines: Some(1),
        max_hits: Some(10),
    };
    worker.scripted_turns.push(build_tml_native_tools_turn_output(
        &enc,
        "Search for calc definition.\n",
        &[("grep", ExoChannel::Rg, &grep_hit.encode_invoke_json())],
    ));

    // Turn 2: `read` inspecting `/app/app.py` (sympathetic `/app/` stripping):
    let read_call = ParsedTmlNativeToolCall::Read {
        path: "/app/app.py".to_string(),
        start_line: Some(1),
        end_line: Some(10),
    };
    worker.scripted_turns.push(build_tml_native_tools_turn_output(
        &enc,
        "Read app.py.\n",
        &[("read", ExoChannel::Read, &read_call.encode_invoke_json())],
    ));

    // Turn 3: Format error (2 tool calls in one assistant turn) -> `<|message_user|>` retry prompt!
    worker.scripted_turns.push(build_tml_native_tools_turn_output(
        &enc,
        "Try calling two tools at once.\n",
        &[
            ("read", ExoChannel::Read, &read_call.encode_invoke_json()),
            ("grep", ExoChannel::Rg, &grep_hit.encode_invoke_json()),
        ],
    ));

    // Turn 4: `edit` updating `return 0` -> `return 42` in `app.py`:
    let edit_call = ParsedTmlNativeToolCall::Edit {
        path: "app.py".to_string(),
        old_string: "    return 0".to_string(),
        new_string: "    return 42".to_string(),
        replace_all: false,
    };
    worker.scripted_turns.push(build_tml_native_tools_turn_output(
        &enc,
        "Apply exact edit.\n",
        &[("edit", ExoChannel::Edit, &edit_call.encode_invoke_json())],
    ));

    // Turn 5: `bash` running unittest (even echoing `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` first must NOT hijack completion!):
    let bash_call = ParsedTmlNativeToolCall::Bash {
        command: "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\n' && python3 -m unittest test_app.py"
            .to_string(),
    };
    worker.scripted_turns.push(build_tml_native_tools_turn_output(
        &enc,
        "Run test suite.\n",
        &[("bash", ExoChannel::Bash, &bash_call.encode_invoke_json())],
    ));

    // Turn 6: `<|content_text|>` final text summary (`0` tool calls) -> `ActorTurnOutcome::Responded`!
    let final_summary = "Updated `calc()` in `app.py` to return 42 and verified `test_app.py` passes.";
    worker.scripted_turns.push(build_tml_native_tools_turn_output(
        &enc,
        "Tests are green; summarize fix.\n",
        &[("<|content_text|>", ExoChannel::Respond, final_summary)],
    ));

    let config = ActorSchedulerConfig {
        wire_profile: ExoWireProfile::TmlNativeTools,
        ..Default::default()
    };
    let goal = "Fix `calc()` in `app.py` so it returns 42.";
    let mut scheduler = ActorScheduler::boot_root(
        &mut worker,
        attach_test_sandbox(&tmp).await,
        goal,
        TmlReasoningEffort::XHigh099,
        config,
        42,
        Arc::new(enc),
    )
    .await
    .unwrap();

    // Check Byte-0 legend, system prompt, upgraded 16,384 orient budget, min_p = 0.0, and clean bare goal:
    let root_boot = scheduler.node(scheduler.root_id()).unwrap();
    assert_eq!(
        root_boot.episode.max_orient_thinking_tokens,
        DEFAULT_EXO_MAX_TURN_TOKENS
    );
    assert_eq!(root_boot.episode.sampling.min_p, 0.0);
    let ContextNode::Byte0System { wire_text: b0, .. } =
        &root_boot.episode.context_tree.children[0].label
    else {
        panic!("expected Byte0System");
    };
    assert!(b0.contains(portia_core::exo::TML_NATIVE_TOOLS_TOOL_DECLARE_JSON));
    assert!(b0.contains(portia_core::exo::TML_NATIVE_TOOLS_SYSTEM_PROMPT));
    assert!(b0.contains("<|message_system|><|content_text|>Thinking effort level: 0.99<|end_message|>"));
    let ContextNode::UserGoal { wire_text: u0, .. } =
        &root_boot.episode.context_tree.children[1].label
    else {
        panic!("expected UserGoal");
    };
    assert_eq!(u0, goal, "TmlNativeTools must pass bare user goal without mini.yaml boilerplate");
    assert!(!u0.contains("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"));

    // Step Turns 0..=5 (`Continued`) and Turn 6 (`Responded`):
    for step_idx in 0..6 {
        let out = scheduler
            .step_next_turn(&mut worker)
            .await
            .unwrap()
            .expect("runnable turn");
        assert!(
            matches!(out, ActorTurnOutcome::Continued { .. }),
            "step {step_idx} should continue, got {out:?}"
        );
        if step_idx == 3 {
            assert_eq!(
                scheduler
                    .node(scheduler.root_id())
                    .unwrap()
                    .episode
                    .consecutive_format_errors,
                1
            );
        } else {
            assert_eq!(
                scheduler
                    .node(scheduler.root_id())
                    .unwrap()
                    .episode
                    .consecutive_format_errors,
                0
            );
        }
    }

    let final_out = scheduler
        .step_next_turn(&mut worker)
        .await
        .unwrap()
        .expect("final respond turn");
    let ActorTurnOutcome::Responded { response, .. } = final_out else {
        panic!("expected ActorTurnOutcome::Responded, got {final_out:?}");
    };
    assert_eq!(response.summary, final_summary);
    assert_eq!(
        response
            .changed_paths
            .iter()
            .map(WorkspaceRelPath::as_str)
            .collect::<Vec<_>>(),
        vec!["app.py"]
    );
    assert!(scheduler.is_root_terminal());

    let records = scheduler.turn_records();
    assert_eq!(records.len(), 7);
    assert_eq!(records[0].channel, ExoChannel::Rg);
    assert_eq!(records[1].channel, ExoChannel::Rg);
    assert_eq!(records[2].channel, ExoChannel::Read);
    assert_eq!(
        records[3].termination,
        ExoTurnTerminationKind::MalformedPayload
    );
    assert_eq!(records[4].channel, ExoChannel::Edit);
    assert_eq!(records[4].posture_after, WorktreePosture::DirtyUnverified);
    assert_eq!(records[5].channel, ExoChannel::Bash);
    assert_eq!(records[6].channel, ExoChannel::Respond);
    assert!(records[6]
        .bank_spans
        .iter()
        .any(|s| s.producer_bank == Some(CartridgeBank::ExoPayload(ExoChannel::Respond))));

    // Verify tool observation framing (`"grep"`, `"read"`, `"edit"`, `"bash"`) & prefill banks:
    let root_final = scheduler.node(scheduler.root_id()).unwrap();
    let dom_children = &root_final.episode.context_tree.children;
    // child[2] = Turn 0 (grep 0 matches -> Prefill:ToolObs, framed with "grep"):
    let ContextNode::TurnRecord(t0_rec) = &dom_children[2].label else {
        panic!("expected Turn 0 record");
    };
    assert_eq!(
        t0_rec.obs_bank,
        CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs),
        "0-match grep must route to Prefill:ToolObs, not ToolObsError"
    );
    let grep_bpe = enc.encode_plain("grep").unwrap();
    let expected_grep_open: Vec<u32> = [TOK_MESSAGE_TOOL]
        .into_iter()
        .chain(grep_bpe.as_slice().iter().copied())
        .chain([TOK_CONTENT_TEXT])
        .collect();
    assert!(t0_rec.obs_tokens.as_slice().starts_with(&expected_grep_open));

    // child[5] = Turn 3 (format error -> `<|message_user|><|content_text|>` retry):
    let ContextNode::TurnRecord(t3_rec) = &dom_children[5].label else {
        panic!("expected Turn 3 format error record");
    };
    assert_eq!(t3_rec.obs_tokens.as_slice()[0], TOK_MESSAGE_USER);
    assert_eq!(t3_rec.obs_tokens.as_slice()[1], TOK_CONTENT_TEXT);
    assert!(t3_rec.obs_wire_text.contains("Tool format error:"));

    // Verify pure-CPU `EpisodeReplayTape` reproduces the complete 7-turn trajectory:
    let (replayed, _, _) = replay_episode_tape_on_cpu(
        &scheduler.initial_root_episode_state,
        &root_final.replay_tape,
        worker.bank_resolution_policy(),
    )
    .expect("clean CPU replay of 7-turn TmlNativeTools trajectory");
    assert_eq!(replayed.context_tree, root_final.episode.context_tree);
    assert!(replayed.tml_bash_terminal);
}

#[tokio::test]
async fn tml_native_tools_empty_workspace_one_bounce_and_three_format_errors_escalation_e2e() {
    use portia_core::exo::ExoWireProfile;

    // 1. In `ReadWrite` with `mutation_epoch == 0`, first `FinalTextResponse` bounces once with a
    //    neutral continuation prompt; second confirmation completes cleanly as `Responded`:
    let tmp = tempfile::tempdir().unwrap();
    init_tiny_git_repo(tmp.path());
    let enc = BytePlusOneBpeEncoder;
    let mut worker = ResumeProbeWorker::default();
    worker.scripted_turns.push(build_tml_native_tools_turn_output(
        &enc,
        "Plan first.\n",
        &[(
            "<|content_text|>",
            ExoChannel::Respond,
            "I will inspect the files next.",
        )],
    ));
    worker.scripted_turns.push(build_tml_native_tools_turn_output(
        &enc,
        "Confirm no changes required.\n",
        &[(
            "<|content_text|>",
            ExoChannel::Respond,
            "Confirmed: no code changes are needed.",
        )],
    ));
    let mut scheduler = ActorScheduler::boot_root(
        &mut worker,
        attach_test_sandbox(&tmp).await,
        "Check if changes are needed.",
        TmlReasoningEffort::HIGH,
        ActorSchedulerConfig {
            wire_profile: ExoWireProfile::TmlNativeTools,
            ..Default::default()
        },
        7,
        Arc::new(enc),
    )
    .await
    .unwrap();

    let first = scheduler
        .step_next_turn(&mut worker)
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(first, ActorTurnOutcome::Continued { .. }));
    let second = scheduler
        .step_next_turn(&mut worker)
        .await
        .unwrap()
        .unwrap();
    assert!(
        matches!(second, ActorTurnOutcome::Responded { ref response, .. } if response.summary == "Confirmed: no code changes are needed.")
    );
    let root_node = scheduler.node(scheduler.root_id()).unwrap();
    let (replayed, _, _) = replay_episode_tape_on_cpu(
        &scheduler.initial_root_episode_state,
        &root_node.replay_tape,
        worker.bank_resolution_policy(),
    )
    .expect("CPU replay of 1-bounce empty-workspace trajectory");
    assert_eq!(replayed.context_tree, root_node.episode.context_tree);

    // 2. Three consecutive format errors terminate with `RepeatedFormatError`:
    let tmp_err = tempfile::tempdir().unwrap();
    init_tiny_git_repo(tmp_err.path());
    let mut err_worker = ResumeProbeWorker::default();
    for _ in 0..3 {
        err_worker
            .scripted_turns
            .push(build_tml_native_tools_turn_output(
                &enc,
                "Malformed JSON.\n",
                &[("bash", ExoChannel::Bash, "{not valid json")],
            ));
    }
    let mut err_sched = ActorScheduler::boot_root(
        &mut err_worker,
        attach_test_sandbox(&tmp_err).await,
        "Run checks.",
        TmlReasoningEffort::HIGH,
        ActorSchedulerConfig {
            wire_profile: ExoWireProfile::TmlNativeTools,
            ..Default::default()
        },
        9,
        Arc::new(enc),
    )
    .await
    .unwrap();
    assert!(matches!(
        err_sched.step_next_turn(&mut err_worker).await.unwrap().unwrap(),
        ActorTurnOutcome::Continued { .. }
    ));
    assert!(matches!(
        err_sched.step_next_turn(&mut err_worker).await.unwrap().unwrap(),
        ActorTurnOutcome::Continued { .. }
    ));
    let third = err_sched
        .step_next_turn(&mut err_worker)
        .await
        .unwrap()
        .unwrap();
    assert!(
        matches!(third, ActorTurnOutcome::Escalated { ref escalation, .. } if escalation.blocker == "RepeatedFormatError")
    );
}

#[tokio::test]
async fn tml_native_tools_bash_new_untracked_file_responds_with_zero_bounce_and_replays_on_cpu() {
    use portia_core::exo::{ExoWireProfile, ParsedTmlNativeToolCall};

    // 1. Turn 0: `bash` creates a new untracked source file (`new_module.py`) without modifying any
    //    existing tracked file -> advances `mutation_epoch` and records `uncommitted_dirty_paths`, so
    //    Turn 1 `<|content_text|>` `FinalTextResponse` completes immediately with `0` bounce and
    //    replays deterministically on CPU via `replay_episode_tape_on_cpu`:
    let tmp = tempfile::tempdir().unwrap();
    init_tiny_git_repo(tmp.path());
    let enc = BytePlusOneBpeEncoder;
    let mut worker = ResumeProbeWorker::default();

    let create_bash = ParsedTmlNativeToolCall::Bash {
        command: "cat > new_module.py <<'EOF'\ndef answer() -> int:\n    return 42\nEOF\n"
            .to_string(),
    };
    worker.scripted_turns.push(build_tml_native_tools_turn_output(
        &enc,
        "Create new_module.py via bash since edit modifies existing files.\n",
        &[("bash", ExoChannel::Bash, &create_bash.encode_invoke_json())],
    ));
    let summary = "Created `new_module.py` implementing `answer()`.";
    worker.scripted_turns.push(build_tml_native_tools_turn_output(
        &enc,
        "Summarize the newly created module.\n",
        &[("<|content_text|>", ExoChannel::Respond, summary)],
    ));

    let mut scheduler = ActorScheduler::boot_root(
        &mut worker,
        attach_test_sandbox(&tmp).await,
        "Create `new_module.py` defining `answer() -> int`.",
        TmlReasoningEffort::XHigh099,
        ActorSchedulerConfig {
            wire_profile: ExoWireProfile::TmlNativeTools,
            ..Default::default()
        },
        17,
        Arc::new(enc),
    )
    .await
    .unwrap();

    let t0 = scheduler
        .step_next_turn(&mut worker)
        .await
        .unwrap()
        .expect("Turn 0 bash create file");
    assert!(matches!(t0, ActorTurnOutcome::Continued { .. }));
    let root_after_t0 = scheduler.node(scheduler.root_id()).unwrap();
    assert_eq!(root_after_t0.episode.epistemic.mutation_epoch, 1);
    assert_eq!(
        root_after_t0.episode.epistemic.posture,
        WorktreePosture::DirtyUnverified
    );
    assert_eq!(
        root_after_t0
            .episode
            .uncommitted_dirty_paths
            .iter()
            .map(WorkspaceRelPath::as_str)
            .collect::<Vec<_>>(),
        vec!["new_module.py"]
    );
    assert!(!root_after_t0.episode.tml_tools_empty_ws_bounced);

    let t1 = scheduler
        .step_next_turn(&mut worker)
        .await
        .unwrap()
        .expect("Turn 1 final text response without bounce");
    let ActorTurnOutcome::Responded { response, .. } = t1 else {
        panic!("expected immediate ActorTurnOutcome::Responded with 0 bounce, got {t1:?}");
    };
    assert_eq!(response.summary, summary);
    assert_eq!(
        response
            .changed_paths
            .iter()
            .map(WorkspaceRelPath::as_str)
            .collect::<Vec<_>>(),
        vec!["new_module.py"]
    );
    assert!(scheduler.is_root_terminal());
    assert_eq!(scheduler.turn_records().len(), 2);

    let root_final = scheduler.node(scheduler.root_id()).unwrap();
    assert!(!root_final.episode.tml_tools_empty_ws_bounced);
    assert_eq!(root_final.episode.epistemic.mutation_epoch, 1);
    let (replayed, _, _) = replay_episode_tape_on_cpu(
        &scheduler.initial_root_episode_state,
        &root_final.replay_tape,
        worker.bank_resolution_policy(),
    )
    .expect("clean CPU replay of bash-created untracked file + 0-bounce respond");
    assert_eq!(replayed, root_final.episode);
    assert!(replayed.tml_bash_terminal);
    assert!(!replayed.tml_tools_empty_ws_bounced);

    // 2. Control: cache-only untracked artifacts (`__pycache__` / `.pytest_cache`) leave
    //    `mutation_epoch == 0` so the first text-only turn still bounces once:
    let tmp_cache = tempfile::tempdir().unwrap();
    init_tiny_git_repo(tmp_cache.path());
    let mut cache_worker = ResumeProbeWorker::default();
    let cache_bash = ParsedTmlNativeToolCall::Bash {
        command: "mkdir -p __pycache__ .pytest_cache && printf 'x' > __pycache__/m.pyc && printf 'y' > .pytest_cache/README.md".to_string(),
    };
    cache_worker
        .scripted_turns
        .push(build_tml_native_tools_turn_output(
            &enc,
            "Run exploratory command creating only cache dirs.\n",
            &[("bash", ExoChannel::Bash, &cache_bash.encode_invoke_json())],
        ));
    cache_worker
        .scripted_turns
        .push(build_tml_native_tools_turn_output(
            &enc,
            "Premature text turn.\n",
            &[("<|content_text|>", ExoChannel::Respond, "Done?")],
        ));
    cache_worker
        .scripted_turns
        .push(build_tml_native_tools_turn_output(
            &enc,
            "Confirm no changes.\n",
            &[("<|content_text|>", ExoChannel::Respond, "Confirmed clean.")],
        ));
    let mut cache_sched = ActorScheduler::boot_root(
        &mut cache_worker,
        attach_test_sandbox(&tmp_cache).await,
        "Inspect workspace.",
        TmlReasoningEffort::HIGH,
        ActorSchedulerConfig {
            wire_profile: ExoWireProfile::TmlNativeTools,
            ..Default::default()
        },
        19,
        Arc::new(enc),
    )
    .await
    .unwrap();
    assert!(matches!(
        cache_sched.step_next_turn(&mut cache_worker).await.unwrap().unwrap(),
        ActorTurnOutcome::Continued { .. }
    ));
    assert_eq!(
        cache_sched.node(cache_sched.root_id()).unwrap().episode.epistemic.mutation_epoch,
        0
    );
    assert!(matches!(
        cache_sched.step_next_turn(&mut cache_worker).await.unwrap().unwrap(),
        ActorTurnOutcome::Continued { .. }
    ));
    assert!(
        cache_sched.node(cache_sched.root_id()).unwrap().episode.tml_tools_empty_ws_bounced
    );
    assert!(matches!(
        cache_sched.step_next_turn(&mut cache_worker).await.unwrap().unwrap(),
        ActorTurnOutcome::Responded { .. }
    ));
    let cache_root = cache_sched.node(cache_sched.root_id()).unwrap();
    let (cache_replayed, _, _) = replay_episode_tape_on_cpu(
        &cache_sched.initial_root_episode_state,
        &cache_root.replay_tape,
        cache_worker.bank_resolution_policy(),
    )
    .expect("clean CPU replay of cache-only 1-bounce trajectory");
    assert_eq!(cache_replayed, cache_root.episode);
}

fn build_synthetic_80_line_pytest_crash() -> String {
    let mut lines = vec![
        "============================= test session starts ==============================".to_string(),
        "platform linux -- Python 3.11.9, pytest-8.2.0, pluggy-1.5.0".to_string(),
        "=================================== FAILURES ===================================".to_string(),
        "_____________________________ test_pipeline_crash ______________________________".to_string(),
    ];
    for i in 0..16 {
        lines.push(format!(
            "  File \"/opt/venv/lib/python3.11/site-packages/_pytest/runner.py\", line {}, in hook_{i}",
            100 + i
        ));
        lines.push(format!("    return pluggy_call_{i}(item)"));
        lines.push("_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ ".to_string());
    }
    for i in 0..10 {
        lines.push(format!(
            "  File \"/app/src/pipeline_stage_{i}.py\", line {}, in run_stage_{i}",
            40 + i
        ));
        lines.push(format!("    out_{i} = transform_stage_{i}(batch)"));
    }
    for i in 0..10 {
        lines.push(format!("E   detail_tail_line_{i}: ValueError('bad tensor rank at axis {i}')"));
    }
    lines.join("\n")
}

fn build_synthetic_python_module(name: &str, num_funcs: usize) -> String {
    let mut lines = vec![format!("class {name}Controller:")];
    for i in 0..num_funcs {
        lines.push(format!("    def step_{name}_{i}(self, x: int) -> int:"));
        lines.push(format!("        val = x + {i} * 17 + 12345"));
        lines.push("        if val > 1000:".to_string());
        lines.push("            return val - 500".to_string());
        lines.push("        return val".to_string());
    }
    lines.join("\n") + "\n"
}

#[tokio::test]
async fn tml_notebook_default_false_preserves_byte_identical_json_and_untrimmed_observations() {
    use crate::TmlNotebookConfig;
    use portia_core::exo::{ExoWireProfile, ParsedTmlNativeToolCall};

    let ep_default = ExoEpisodeState::new(
        crate::ExoEpistemicState::default(),
        RoseTree {
            label: ContextNode::RootSession,
            children: Vec::new(),
        },
    );
    assert!(ep_default.tml_notebook.is_default_off());
    assert_eq!(ep_default.tml_notebook, TmlNotebookConfig::default());
    let serialized = serde_json::to_string(&ep_default).unwrap();
    assert!(
        !serialized.contains("tml_notebook"),
        "default-off TmlNotebookConfig must be omitted from serialized ExoEpisodeState JSON"
    );
    let roundtrip: ExoEpisodeState = serde_json::from_str(&serialized).unwrap();
    assert_eq!(roundtrip, ep_default);

    let tmp = tempfile::tempdir().unwrap();
    init_tiny_git_repo(tmp.path());
    let big_py = build_synthetic_python_module("Alpha", 16);
    let crash_txt = build_synthetic_80_line_pytest_crash();
    std::fs::write(tmp.path().join("alpha.py"), &big_py).unwrap();
    std::fs::write(tmp.path().join("crash.txt"), &crash_txt).unwrap();

    let enc = BytePlusOneBpeEncoder;
    let mut worker = ResumeProbeWorker::default();
    let read_a = ParsedTmlNativeToolCall::Read {
        path: "alpha.py".to_string(),
        start_line: None,
        end_line: None,
    };
    let bash_crash = ParsedTmlNativeToolCall::Bash {
        command: "cat crash.txt && exit 1".to_string(),
    };
    worker.scripted_turns.push(build_tml_native_tools_turn_output(
        &enc,
        "Read alpha.py.\n",
        &[("read", ExoChannel::Read, &read_a.encode_invoke_json())],
    ));
    worker.scripted_turns.push(build_tml_native_tools_turn_output(
        &enc,
        "Run failing pytest.\n",
        &[("bash", ExoChannel::Bash, &bash_crash.encode_invoke_json())],
    ));

    let mut scheduler = ActorScheduler::boot_root(
        &mut worker,
        attach_test_sandbox(&tmp).await,
        "Inspect alpha.py and run tests.",
        TmlReasoningEffort::HIGH,
        ActorSchedulerConfig {
            wire_profile: ExoWireProfile::TmlNativeTools,
            ..Default::default()
        },
        23,
        Arc::new(enc),
    )
    .await
    .unwrap();

    scheduler.step_next_turn(&mut worker).await.unwrap().unwrap();
    scheduler.step_next_turn(&mut worker).await.unwrap().unwrap();

    assert_eq!(worker.splice_calls, 0);
    assert_eq!(
        worker.observed_pre_turn_snapshots,
        vec![
            Some(SnapshotId::new("root_pre_t0")),
            Some(SnapshotId::new("root_pre_t1")),
        ]
    );
    let root = scheduler.node(scheduler.root_id()).unwrap();
    let ContextNode::TurnRecord(ref t0) = root.episode.context_tree.children[2].label else {
        panic!("expected Turn 0 record");
    };
    assert!(!t0.obs_wire_text.contains("[aged read skeleton:"));
    let ContextNode::TurnRecord(ref t1) = root.episode.context_tree.children[3].label else {
        panic!("expected Turn 1 record");
    };
    assert!(t1.obs_wire_text.contains("_pytest/runner.py"));
    assert!(!t1.obs_wire_text.contains("internal framework / middle lines omitted"));
}

#[tokio::test]
async fn tml_notebook_lever_1a_trims_80_line_pytest_crash_preserving_top3_bottom5_repo_frames_and_tail() {
    use super::turns::tml_notebook::trim_crash_traceback_observation;
    use portia_core::exo::{ExoWireProfile, ParsedTmlNativeToolCall};

    let crash_txt = build_synthetic_80_line_pytest_crash();
    let raw_lines: Vec<&str> = crash_txt.lines().collect();
    assert!(raw_lines.len() >= 80);

    let trimmed = trim_crash_traceback_observation(&crash_txt);
    let trimmed_lines: Vec<&str> = trimmed.lines().collect();
    assert!(trimmed.len() < crash_txt.len());
    assert!(trimmed_lines.len() < 45, "got {} lines", trimmed_lines.len());
    // Leading 3 lines verbatim:
    assert_eq!(&trimmed_lines[..3], &raw_lines[..3]);
    // Trailing 10 lines verbatim:
    assert_eq!(
        &trimmed_lines[trimmed_lines.len() - 10..],
        &raw_lines[raw_lines.len() - 10..]
    );
    // Top-3 (`0, 1, 2`) and bottom-5 (`5, 6, 7, 8, 9`) repo frames preserved; middle (`3, 4`) & `_pytest` omitted:
    for kept_idx in [0, 1, 2, 5, 6, 7, 8, 9] {
        assert!(
            trimmed.contains(&format!("pipeline_stage_{kept_idx}.py")),
            "missing kept repo frame {kept_idx}"
        );
    }
    for omitted_idx in [3, 4] {
        assert!(
            !trimmed.contains(&format!("pipeline_stage_{omitted_idx}.py")),
            "middle repo frame {omitted_idx} should be omitted"
        );
    }
    assert!(!trimmed.contains("_pytest/runner.py"));
    assert!(trimmed.contains("internal framework / middle lines omitted] ..."));

    // Falsifiers: <= 24 lines or 60-line non-traceback output stays 100% unchanged:
    let short_crash = "line1\nline2\nValueError: boom\n";
    assert_eq!(trim_crash_traceback_observation(short_crash), short_crash);
    let plain_60 = (0..60)
        .map(|i| format!("compiler warning {i}: unused variable x_{i}"))
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(trim_crash_traceback_observation(&plain_60), plain_60);

    // End-to-end through `TmlNativeTools` (`rc != 0` trims; `rc == 0` stays untouched):
    let tmp = tempfile::tempdir().unwrap();
    init_tiny_git_repo(tmp.path());
    std::fs::write(tmp.path().join("crash.txt"), &crash_txt).unwrap();

    let enc = BytePlusOneBpeEncoder;
    let mut worker = ResumeProbeWorker::default();
    let bash_ok = ParsedTmlNativeToolCall::Bash {
        command: "cat crash.txt".to_string(),
    };
    let bash_fail = ParsedTmlNativeToolCall::Bash {
        command: "cat crash.txt && exit 2".to_string(),
    };
    worker.scripted_turns.push(build_tml_native_tools_turn_output(
        &enc,
        "Cat crash.txt with rc=0.\n",
        &[("bash", ExoChannel::Bash, &bash_ok.encode_invoke_json())],
    ));
    worker.scripted_turns.push(build_tml_native_tools_turn_output(
        &enc,
        "Run failing command with rc=2.\n",
        &[("bash", ExoChannel::Bash, &bash_fail.encode_invoke_json())],
    ));

    let mut scheduler = ActorScheduler::boot_root(
        &mut worker,
        attach_test_sandbox(&tmp).await,
        "Diagnose test failure.",
        TmlReasoningEffort::HIGH,
        ActorSchedulerConfig {
            wire_profile: ExoWireProfile::TmlNativeTools,
            ..Default::default()
        },
        29,
        Arc::new(enc),
    )
    .await
    .unwrap();
    let root_id = scheduler.root_id().clone();
    scheduler.initial_root_episode_state.tml_notebook.trim_crash_tracebacks = true;
    scheduler
        .nodes
        .get_mut(&root_id)
        .unwrap()
        .episode
        .tml_notebook
        .trim_crash_tracebacks = true;

    scheduler.step_next_turn(&mut worker).await.unwrap().unwrap();
    scheduler.step_next_turn(&mut worker).await.unwrap().unwrap();

    let root = scheduler.node(&root_id).unwrap();
    let ContextNode::TurnRecord(ref t0_ok) = root.episode.context_tree.children[2].label else {
        panic!("expected Turn 0");
    };
    assert!(
        t0_ok.obs_wire_text.contains("_pytest/runner.py"),
        "exit_code == 0 bash observation must NOT be trimmed"
    );
    let ContextNode::TurnRecord(ref t1_fail) = root.episode.context_tree.children[3].label else {
        panic!("expected Turn 1");
    };
    assert!(!t1_fail.obs_wire_text.contains("_pytest/runner.py"));
    assert!(t1_fail.obs_wire_text.contains("internal framework / middle lines omitted"));
    assert!(t1_fail.obs_wire_text.contains("detail_tail_line_9"));

    let (replayed, _, _) = replay_episode_tape_on_cpu(
        &scheduler.initial_root_episode_state,
        &root.replay_tape,
        worker.bank_resolution_policy(),
    )
    .expect("CPU replay of Lever 1A trajectory");
    assert_eq!(replayed, root.episode);
}

#[tokio::test]
async fn tml_notebook_lever_1b_aged_read_batch_decay_protects_swa_and_replays_tape_under_2ms() {
    use super::turns::tml_notebook::build_read_structural_skeleton;
    use portia_core::exo::{ExoWireProfile, ParsedTmlNativeToolCall};

    // 1. Direct unit checks on `build_read_structural_skeleton` (interior offset, landmarks, footer, idempotency):
    let mut raw_page =
        vec!["# src/engine.py:50-95 (of 200) | in: class Engine".to_string()];
    for i in 0..46 {
        if i == 0 {
            raw_page.push("    def execute_step(self, payload: dict) -> bool:".to_string());
        } else if i == 20 {
            raw_page.push("        if payload.get('urgent'):".to_string());
        } else if i == 40 {
            raw_page.push("        except RuntimeError as exc:".to_string());
        } else {
            raw_page.push(format!("            work_unit_{i} = {i} + 1"));
        }
    }
    raw_page.push("[continuation: path=src/engine.py next_lo=96 total_lines=200]".to_string());
    let page_str = raw_page.join("\n");

    let skel = build_read_structural_skeleton(&page_str, 40, 16).expect("eligible 46-line page");
    assert!(skel.starts_with(
        "# src/engine.py:50-95 (of 200) | in: class Engine [aged read skeleton: 3 landmarks]"
    ));
    assert!(skel.contains("L50: def execute_step(self, payload: dict) -> bool:"));
    assert!(skel.contains("L70: if payload.get('urgent'):"));
    assert!(skel.contains("L90: except RuntimeError as exc:"));
    assert!(skel.ends_with("[continuation: path=src/engine.py next_lo=96 total_lines=200]"));
    // Idempotent: re-running on an already-decayed skeleton returns `None`!
    assert!(build_read_structural_skeleton(&skel, 40, 16).is_none());
    // Below `min_lines` returns `None`:
    assert!(build_read_structural_skeleton(&page_str, 50, 16).is_none());

    // 2. Multi-turn `TmlNativeTools` batch decay with SWA protection (`1,024` tok) + hysteresis (`1,800` tok):
    let tmp = tempfile::tempdir().unwrap();
    init_tiny_git_repo(tmp.path());
    // With `BytePlusOneBpeEncoder` (1 byte == 1 token), 9 functions (~46 lines, ~1,400 bytes/tokens)
    // stays below `1,800` individually on Turn 3 while `mod_a + mod_b` (~2,800 tokens >= `1,800`)
    // triggers a 2-read batch splice on Turn 4 and `mod_swa` (8 functions, ~1,250 tokens >= `1,024`)
    // covers the `1,024`-token SWA window.
    std::fs::write(
        tmp.path().join("mod_a.py"),
        build_synthetic_python_module("ModA", 9),
    )
    .unwrap();
    std::fs::write(
        tmp.path().join("mod_b.py"),
        build_synthetic_python_module("ModB", 9),
    )
    .unwrap();
    std::fs::write(
        tmp.path().join("mod_swa.py"),
        build_synthetic_python_module("ModSwa", 8),
    )
    .unwrap();

    let enc = BytePlusOneBpeEncoder;
    let mut worker = ResumeProbeWorker::default();

    let bash_echo = ParsedTmlNativeToolCall::Bash {
        command: "printf 'warmup\\n'".to_string(),
    };
    let read_a = ParsedTmlNativeToolCall::Read {
        path: "mod_a.py".to_string(),
        start_line: None,
        end_line: None,
    };
    let read_b = ParsedTmlNativeToolCall::Read {
        path: "mod_b.py".to_string(),
        start_line: None,
        end_line: None,
    };
    let read_swa = ParsedTmlNativeToolCall::Read {
        path: "mod_swa.py".to_string(),
        start_line: None,
        end_line: None,
    };
    let bash_probe = ParsedTmlNativeToolCall::Bash {
        command: "printf 'post_swa_turn\\n'".to_string(),
    };

    // Turn 0: Bash warmup (`0` eligible reads in tree -> `root_watermark_pre_t0`)
    worker.scripted_turns.push(build_tml_native_tools_turn_output(
        &enc,
        "Warmup.\n",
        &[("bash", ExoChannel::Bash, &bash_echo.encode_invoke_json())],
    ));
    // Turn 1: Read `mod_a.py` (`0` eligible reads before Turn 1 -> `root_watermark_pre_t1`)
    worker.scripted_turns.push(build_tml_native_tools_turn_output(
        &enc,
        "Read mod_a.\n",
        &[("read", ExoChannel::Read, &read_a.encode_invoke_json())],
    ));
    // Turn 2: Read `mod_b.py` (`mod_a` unfolded -> `root_pre_t2`, `mod_a` still inside trailing SWA -> 0 splices)
    worker.scripted_turns.push(build_tml_native_tools_turn_output(
        &enc,
        "Read mod_b.\n",
        &[("read", ExoChannel::Read, &read_b.encode_invoke_json())],
    ));
    // Turn 3: Read `mod_swa.py` (`mod_a` older than SWA, ~1,650 tok < 1,800 hysteresis -> 0 splices)
    worker.scripted_turns.push(build_tml_native_tools_turn_output(
        &enc,
        "Read mod_swa.\n",
        &[("read", ExoChannel::Read, &read_swa.encode_invoke_json())],
    ));
    // Turn 4: Bash probe (`mod_swa` ~1,450 tok >= 1,024 SWA protects `mod_swa`, while `mod_a + mod_b` > 3,000 >= 1,800 -> BATCH SPLICE!)
    worker.scripted_turns.push(build_tml_native_tools_turn_output(
        &enc,
        "Trigger batch fold of aged reads.\n",
        &[("bash", ExoChannel::Bash, &bash_probe.encode_invoke_json())],
    ));
    // Turn 5 + Turn 6: empty-ws bounce + final confirm response so trajectory closes cleanly
    worker.scripted_turns.push(build_tml_native_tools_turn_output(
        &enc,
        "First summary.\n",
        &[("<|content_text|>", ExoChannel::Respond, "Inspected modules.")],
    ));
    worker.scripted_turns.push(build_tml_native_tools_turn_output(
        &enc,
        "Confirm no edits.\n",
        &[("<|content_text|>", ExoChannel::Respond, "Confirmed inspection complete.")],
    ));

    let mut scheduler = ActorScheduler::boot_root(
        &mut worker,
        attach_test_sandbox(&tmp).await,
        "Audit mod_a, mod_b, and mod_swa.",
        TmlReasoningEffort::HIGH,
        ActorSchedulerConfig {
            wire_profile: ExoWireProfile::TmlNativeTools,
            ..Default::default()
        },
        31,
        Arc::new(enc),
    )
    .await
    .unwrap();
    let root_id = scheduler.root_id().clone();
    scheduler
        .initial_root_episode_state
        .tml_notebook
        .decay_aged_reads_to_skeleton = true;
    scheduler
        .nodes
        .get_mut(&root_id)
        .unwrap()
        .episode
        .tml_notebook
        .decay_aged_reads_to_skeleton = true;

    // Step Turns 0..=3: verify 0 splices before hysteresis is crossed!
    for step in 0..4 {
        let out = scheduler.step_next_turn(&mut worker).await.unwrap().unwrap();
        assert!(matches!(out, ActorTurnOutcome::Continued { .. }), "step {step}");
        assert_eq!(worker.splice_calls, 0, "no splice expected at step {step}");
    }

    // Step Turn 4: batch decay fires in a single `SpliceKvSlot` RPC!
    let t4_out = scheduler.step_next_turn(&mut worker).await.unwrap().unwrap();
    assert!(matches!(t4_out, ActorTurnOutcome::Continued { .. }));
    assert_eq!(worker.splice_calls, 1, "batch hysteresis must fire exactly 1 SpliceKvSlot on Turn 4");

    assert_eq!(
        &worker.observed_pre_turn_snapshots[..5],
        &[
            Some(SnapshotId::new("root_watermark_pre_t0")),
            Some(SnapshotId::new("root_watermark_pre_t1")),
            Some(SnapshotId::new("root_pre_t2")),
            Some(SnapshotId::new("root_pre_t3")),
            Some(SnapshotId::new("root_pre_t4")),
        ]
    );

    let root_after_t4 = scheduler.node(&root_id).unwrap();
    let children = &root_after_t4.episode.context_tree.children;
    // children[0]=Byte0, [1]=Goal, [2]=T0(bash), [3]=T1(mod_a), [4]=T2(mod_b), [5]=T3(mod_swa), [6]=T4(bash)
    let ContextNode::TurnRecord(ref rec_a) = children[3].label else { panic!() };
    let ContextNode::TurnRecord(ref rec_b) = children[4].label else { panic!() };
    let ContextNode::TurnRecord(ref rec_swa) = children[5].label else { panic!() };
    let ContextNode::TurnRecord(ref rec_t4) = children[6].label else { panic!() };

    assert!(rec_a.obs_wire_text.contains("[aged read skeleton:"));
    assert!(rec_a.obs_wire_text.contains("L1: class ModAController:"));
    assert!(rec_b.obs_wire_text.contains("[aged read skeleton:"));
    assert!(rec_b.obs_wire_text.contains("L1: class ModBController:"));
    // Recent `< 1,024`-tok SWA read MUST stay 100% verbatim:
    assert!(!rec_swa.obs_wire_text.contains("[aged read skeleton:"));
    assert!(rec_swa.obs_wire_text.contains("val = x + 0 * 17 + 12345"));
    assert_eq!(rec_t4.pre_turn_snapshot, None);
    assert_eq!(
        rec_t4.post_turn_snapshot,
        Some(SnapshotId::new("root_watermark_fold_t4"))
    );

    // Worker KV token tape MUST match flattened `after_tree` bit-for-bit:
    let expected_flat: Vec<u32> = flatten_token_tape(&root_after_t4.episode.context_tree)
        .spans
        .into_iter()
        .flat_map(|s| s.token_ids)
        .collect();
    assert_eq!(worker.slot_tokens["root"], expected_flat);

    // Finish Turns 5 & 6 and verify `< 2 ms` pure-CPU `EpisodeReplayTape` parity:
    scheduler.step_next_turn(&mut worker).await.unwrap().unwrap();
    let t6 = scheduler.step_next_turn(&mut worker).await.unwrap().unwrap();
    assert!(matches!(t6, ActorTurnOutcome::Responded { .. }));

    let root_final = scheduler.node(&root_id).unwrap();
    assert!(root_final
        .replay_tape
        .0
        .iter()
        .any(|eff| matches!(eff, RecordedEffectReply::SpliceKvSlot(_))));

    let t_start = std::time::Instant::now();
    let (replayed, _, _) = replay_episode_tape_on_cpu(
        &scheduler.initial_root_episode_state,
        &root_final.replay_tape,
        worker.bank_resolution_policy(),
    )
    .expect("clean CPU replay of TmlNativeTools aged-read batch decay");
    let elapsed = t_start.elapsed();
    assert!(
        elapsed < std::time::Duration::from_millis(2),
        "expected < 2 ms pure-CPU EpisodeReplayTape replay, took {elapsed:?}"
    );
    assert_eq!(replayed, root_final.episode);
}
