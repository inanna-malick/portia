use super::*;

pub(super) struct ToolTurn<'a> {
    pub(super) actor_id: &'a ActorNodeId,
    pub(super) kv_slot: &'a KvSlotId,
    pub(super) turn_id: TurnId,
    pub(super) pre_snap: &'a Option<SnapshotId>,
    pub(super) completed: &'a CompletedRelayTurn<InklingExoIsaProtocol>,
    pub(super) pre_posture: WorktreePosture,
}

pub(super) struct DispatchedTool {
    pub(super) scheduler_turn_outcome: ActorTurnOutcome,
    pub(super) defer_parent_integration: Option<RespondRequest>,
    pub(super) defer_child_escalation: Option<EscalateRequest>,
    pub(super) should_prefill_obs: bool,
    pub(super) append_turn_record: bool,
    pub(super) splice_for_tape: Option<(SpliceKvSlotDemand, SpliceKvSlotReply)>,
    pub(super) replay_for_tape: Option<(ReplayFromSnapshotDemand, ReplayFromSnapshotReply)>,
    pub(super) parsed_call_opt: Option<ExoToolCall>,
    pub(super) tool_outcome: ExoToolOutcome,
}

impl<P: GuestExecPort> ActorScheduler<P> {
    pub(super) async fn dispatch_tool<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        turn: ToolTurn<'_>,
        parsed_res: Result<ExoToolCall, ModelVisibleToolError>,
    ) -> Result<DispatchedTool, SchedulerError> {
        let ToolTurn {
            actor_id,
            kv_slot,
            turn_id,
            pre_snap,
            completed,
            pre_posture,
        } = turn;
        let channel = completed.mode;
        let turn_idx_u32 = turn_id.0;
        let mut scheduler_turn_outcome = ActorTurnOutcome::Continued {
            actor: actor_id.clone(),
        };
        let mut defer_parent_integration: Option<RespondRequest> = None;
        let mut defer_child_escalation: Option<EscalateRequest> = None;
        let mut should_prefill_obs = true;
        let mut append_turn_record = true;
        let mut splice_for_tape: Option<(SpliceKvSlotDemand, SpliceKvSlotReply)> = None;
        let mut replay_for_tape: Option<(ReplayFromSnapshotDemand, ReplayFromSnapshotReply)> = None;
        let bpe_enc = Arc::clone(&self.bpe_encoder);
        let awake_budget = self.supervisor_awake_budget();
        let (parsed_call_opt, tool_outcome) = match parsed_res {
            Err(ModelVisibleToolError::InvalidFoldScript { detail }) if channel == ExoChannel::Fork => (
                None,
                ExoToolOutcome::ModelError {
                    channel,
                    error: ModelVisibleToolError::SupervisionRejected {
                        tool: channel.as_str().into(),
                        detail,
                    },
                },
            ),
            Err(model_err) => (
                None,
                ExoToolOutcome::ModelError {
                    channel,
                    error: model_err,
                },
            ),
            Ok(ExoToolCall::Fold(fold_req)) => {
                let call_val = ExoToolCall::Fold(fold_req.clone());
                match preflight_fold(&fold_req.script) {
                    Err(err) => (
                        Some(call_val),
                        ExoToolOutcome::ModelError {
                            channel: ExoChannel::Fold,
                            error: err,
                        },
                    ),
                    Ok(prog) => {
                        self.sandbox.select_actor(actor_id.actor_id())?;
                        let pin_cache =
                            resolve_fold_pin_cache(&self.sandbox, &prog.statements).await?;
                        let before_tree = self
                            .nodes
                            .get(actor_id)
                            .map(|n| n.episode.context_tree.clone())
                            .ok_or_else(|| SchedulerError::UnknownActor {
                                actor: actor_id.clone(),
                            })?;
                        let eval_res = evaluate_fold_program(
                            &before_tree,
                            &prog,
                            |spec| {
                                pin_cache
                                    .iter()
                                    .find(|(s, _)| s == spec)
                                    .map(|(_, r)| r.clone())
                                    .unwrap_or_else(|| {
                                        Err(ModelVisibleToolError::PathNotFound {
                                            path: spec.path.to_string(),
                                        })
                                    })
                            },
                            |txt| bpe_enc.encode_plain(txt),
                        );
                        match eval_res.and_then(|after| {
                            let plan = cold_replay::plan_fold_splice(&before_tree, &after)?;
                            Ok((after, plan))
                        }) {
                            Err(err) => (
                                Some(call_val),
                                ExoToolOutcome::ModelError {
                                    channel: ExoChannel::Fold,
                                    error: err,
                                },
                            ),
                            Ok((mut after_tree, splice_plan)) => {
                                let fold_snap =
                                    SnapshotId::new(format!("{kv_slot}_fold_t{turn_idx_u32}"));
                                let bank_policy = worker.bank_resolution_policy();
                                worker.select_kv_slot(kv_slot.as_str());
                                if let Some(ps) = pre_snap {
                                    let pre_sha = compute_resolved_token_tape_prefix_sha256(
                                        &before_tree,
                                        &bank_policy,
                                        splice_plan.old_total_tokens,
                                    );
                                    worker.replay_from_snapshot_with_sha(
                                        ps.clone(),
                                        splice_plan.old_total_tokens,
                                        Some(pre_sha),
                                        Vec::new(),
                                        None,
                                    )?;
                                }
                                let splice_out = worker.splice_kv_slot(
                                    splice_plan.wire_spec,
                                    splice_plan.replacement_spans.clone(),
                                    Some(fold_snap.clone()),
                                )?;
                                splice_for_tape = Some((
                                    SpliceKvSlotDemand {
                                        splice: splice_plan.wire_spec,
                                        replacement_spans: splice_plan.replacement_spans,
                                        save_post_splice_snapshot: Some(fold_snap.clone()),
                                    },
                                    SpliceKvSlotReply {
                                        receipt: splice_out.receipt,
                                        seq_len_after: splice_out.seq_len_after,
                                    },
                                ));
                                stamp_tail_post_replay_snapshot(&mut after_tree, fold_snap);
                                should_prefill_obs = false;
                                append_turn_record = false;
                                if let Some(node) = self.nodes.get_mut(actor_id) {
                                    node.episode.context_tree = after_tree;
                                }
                                let digest = self.sandbox.tracked_tree_digest().await?;
                                (
                                    Some(call_val),
                                    ExoToolOutcome::Ok {
                                        channel: ExoChannel::Fold,
                                        rendered_wire_body: "context folded".to_string(),
                                        exit_code: None,
                                        tracked_tree_mutated: false,
                                        tracked_diff_nonempty_vs_base: digest.non_empty_vs_base,
                                        verification_passed: false,
                                        touched_paths: Vec::new(),
                                    },
                                )
                            }
                        }
                    }
                }
            }
            Ok(ExoToolCall::Rewind(rewind_req)) => {
                let call_val = ExoToolCall::Rewind(rewind_req.clone());
                self.sandbox.select_actor(actor_id.actor_id())?;
                let mut before_tree = self
                    .nodes
                    .get(actor_id)
                    .map(|node| node.episode.context_tree.clone())
                    .ok_or_else(|| SchedulerError::UnknownActor {
                        actor: actor_id.clone(),
                    })?;
                let result = match validate_rewind(&before_tree, rewind_req.to_turn) {
                    Ok(()) => {
                        self.unfinished_rewind = Some((actor_id.clone(), rewind_req.to_turn));
                        execute_exo_tool_call(&mut self.sandbox, turn_id, &call_val).await?
                    }
                    Err(err) => Err(err),
                };
                match result {
                    Err(err) => (
                        Some(call_val),
                        ExoToolOutcome::ModelError {
                            channel: ExoChannel::Rewind,
                            error: err,
                        },
                    ),
                    Ok(mut ok_out) => {
                        if let Some(ps) = pre_snap {
                            stamp_tail_post_replay_snapshot(&mut before_tree, ps.clone());
                        }
                        let (mut rewound_tree, pin_notices) = rewind_tree_to_turn_in_sandbox(
                            &self.sandbox,
                            &before_tree,
                            rewind_req.to_turn,
                            bpe_enc.as_ref(),
                        )
                        .await?;
                        if let ExoToolOutcome::Ok { rendered_wire_body, .. } = &mut ok_out {
                            rendered_wire_body.push_str(&pin_notices);
                        }
                        let rewind_snap =
                            SnapshotId::new(format!("{kv_slot}_rewind_t{turn_idx_u32}"));
                        let rewind_kv_seq_len = flatten_token_tape(&rewound_tree).total_tokens
                            + self.last_turn_tokens.len();
                        let rec = build_turn_record_for_completed(
                            turn_id,
                            rewind_kv_seq_len,
                            None,
                            Some(rewind_snap.clone()),
                            completed,
                            None,
                            Some(call_val.clone()),
                            ok_out.clone(),
                            bpe_enc.as_ref(),
                        )?;
                        rewound_tree.children.push(RoseTree {
                            label: ContextNode::TurnRecord(Box::new(rec)),
                            children: Vec::new(),
                        });
                        let bank_policy = worker.bank_resolution_policy();
                        worker.select_kv_slot(kv_slot.as_str());
                        if let Ok(replay_plan) = compute_resolved_snapshot_replay_plan(
                            &before_tree,
                            &rewound_tree,
                            &bank_policy,
                        ) {
                            let rep_out = worker.replay_from_snapshot_with_sha(
                                replay_plan.snapshot_id.clone(),
                                replay_plan.prefix_unchanged_tokens,
                                Some(replay_plan.expected_prefix_sha256.clone()),
                                replay_plan.suffix_spans.clone(),
                                Some(rewind_snap.clone()),
                            )?;
                            replay_for_tape = Some((
                                ReplayFromSnapshotDemand {
                                    snapshot_id: replay_plan.snapshot_id,
                                    prefix_unchanged_tokens: replay_plan.prefix_unchanged_tokens,
                                    expected_prefix_sha256: Some(
                                        replay_plan.expected_prefix_sha256,
                                    ),
                                    suffix_spans: replay_plan.suffix_spans,
                                    save_post_replay_snapshot: Some(rewind_snap),
                                },
                                ReplayFromSnapshotReply {
                                    snapshot_id: rep_out.snapshot_id,
                                    prefix_unchanged_tokens: rep_out.prefix_unchanged_tokens,
                                    replayed_suffix_tokens: rep_out.replayed_suffix_tokens,
                                    seq_len_after: rep_out.seq_len_after,
                                },
                            ));
                        } else {
                            let splice_plan =
                                compute_collar4_splice_plan(&before_tree, &rewound_tree);
                            if let Some(ps) = pre_snap {
                                let pre_sha = compute_resolved_token_tape_prefix_sha256(
                                    &before_tree,
                                    &bank_policy,
                                    splice_plan.old_total_tokens,
                                );
                                worker.replay_from_snapshot_with_sha(
                                    ps.clone(),
                                    splice_plan.old_total_tokens,
                                    Some(pre_sha),
                                    Vec::new(),
                                    None,
                                )?;
                            }
                            let sp_out = worker.splice_kv_slot(
                                splice_plan.wire_spec,
                                splice_plan.replacement_spans.clone(),
                                Some(rewind_snap.clone()),
                            )?;
                            splice_for_tape = Some((
                                SpliceKvSlotDemand {
                                    splice: splice_plan.wire_spec,
                                    replacement_spans: splice_plan.replacement_spans,
                                    save_post_splice_snapshot: Some(rewind_snap),
                                },
                                SpliceKvSlotReply {
                                    receipt: sp_out.receipt,
                                    seq_len_after: sp_out.seq_len_after,
                                },
                            ));
                        }
                        should_prefill_obs = false;
                        append_turn_record = false;
                        if let Some(node) = self.nodes.get_mut(actor_id) {
                            node.episode.context_tree = rewound_tree;
                        }
                        (Some(call_val), ok_out)
                    }
                }
            }
            Ok(ExoToolCall::Fork(fork_req)) => {
                let call_val = ExoToolCall::Fork(fork_req.clone());
                match self
                    .handle_fork_request(worker, actor_id, &fork_req, pre_snap.as_ref())
                    .await
                {
                    Ok(summary_body) => {
                        self.sandbox.select_actor(actor_id.actor_id())?;
                        let digest = self.sandbox.tracked_tree_digest().await?;
                        let out = ExoToolOutcome::Ok {
                            channel: ExoChannel::Fork,
                            rendered_wire_body: summary_body,
                            exit_code: None,
                            tracked_tree_mutated: false,
                            tracked_diff_nonempty_vs_base: digest.non_empty_vs_base,
                            verification_passed: false,
                            touched_paths: Vec::new(),
                        };
                        if let Some(node) = self.nodes.get_mut(actor_id) {
                            node.supervisor_awake_turn_budget = 0;
                            node.status = ActorRunStatus::WaitingForChildren;
                        }
                        scheduler_turn_outcome = ActorTurnOutcome::RequestedFork {
                            parent: actor_id.clone(),
                            request: fork_req,
                        };
                        (Some(call_val), out)
                    }
                    Err(
                        recoverable_err @ (SchedulerError::OverlappingOwnedPaths { .. }
                        | SchedulerError::InvalidBootTrim { .. }
                        | SchedulerError::DuplicateActor { .. }
                        | SchedulerError::MaxForkFanoutExceeded { .. }
                        | SchedulerError::MaxTreeDepthExceeded { .. }
                        | SchedulerError::DirtyParentWritableFork { .. }
                        | SchedulerError::LeaseAttenuationViolation { .. }),
                    ) => (
                        Some(call_val),
                        ExoToolOutcome::ModelError {
                            channel: ExoChannel::Fork,
                            error: ModelVisibleToolError::SupervisionRejected {
                                tool: ExoChannel::Fork.as_str().to_string(),
                                detail: format_recoverable_fork_error(&recoverable_err),
                            },
                        },
                    ),
                    Err(fatal_err) => return Err(fatal_err),
                }
            }
            Ok(ExoToolCall::MsgSubagent(msg_req)) => {
                self.dispatch_subagent_directive(actor_id, msg_req, &mut scheduler_turn_outcome)
                    .await?
            }
            Ok(ExoToolCall::MsgParent(msg_req)) => {
                let parent_id = self
                    .nodes
                    .get(actor_id)
                    .and_then(|n| n.parent.clone())
                    .ok_or_else(|| {
                        SchedulerError::Harness(HarnessInternalError::InvalidStateTransition {
                            detail: format!("actor `{actor_id}` has no supervisor for MsgParent"),
                        })
                    })?;

                if let Some(parent_node) = self.nodes.get_mut(&parent_id) {
                    parent_node
                        .inbound_mailbox
                        .push(SupervisorMailboxMsg::FromChild {
                            child: actor_id.clone(),
                            request: msg_req.clone(),
                        });
                    parent_node.supervisor_awake_turn_budget = awake_budget;
                    if parent_node.status == ActorRunStatus::WaitingForChildren {
                        parent_node.status = ActorRunStatus::Runnable;
                    }
                }

                self.sandbox.select_actor(actor_id.actor_id())?;
                let digest = self.sandbox.tracked_tree_digest().await?;
                let call_val = ExoToolCall::MsgParent(msg_req.clone());
                let out = ExoToolOutcome::Ok {
                    channel: ExoChannel::MsgParent,
                    rendered_wire_body: format!(
                        "delivered message to supervisor `{parent_id}` (blocking={})",
                        msg_req.blocking
                    ),
                    exit_code: None,
                    tracked_tree_mutated: false,
                    tracked_diff_nonempty_vs_base: digest.non_empty_vs_base,
                    verification_passed: false,
                    touched_paths: Vec::new(),
                };
                if let Some(child_node) = self.nodes.get_mut(actor_id) {
                    if msg_req.blocking {
                        child_node.status = ActorRunStatus::SuspendedOnParent;
                    }
                }
                self.refresh_actor_epistemic_pressure(&parent_id);
                scheduler_turn_outcome = ActorTurnOutcome::SentParentMessage {
                    child: actor_id.clone(),
                    request: msg_req,
                };
                (Some(call_val), out)
            }
            Ok(ExoToolCall::Escalate(esc_req)) => {
                self.sandbox.select_actor(actor_id.actor_id())?;
                let digest = self.sandbox.tracked_tree_digest().await?;
                let call_val = ExoToolCall::Escalate(esc_req.clone());
                let out = ExoToolOutcome::Ok {
                    channel: ExoChannel::Escalate,
                    rendered_wire_body: esc_req.blocker.clone(),
                    exit_code: None,
                    tracked_tree_mutated: false,
                    tracked_diff_nonempty_vs_base: digest.non_empty_vs_base,
                    verification_passed: false,
                    touched_paths: Vec::new(),
                };
                should_prefill_obs = false;
                defer_child_escalation = Some(esc_req.clone());
                scheduler_turn_outcome = ActorTurnOutcome::Escalated {
                    actor: actor_id.clone(),
                    escalation: esc_req,
                };
                (Some(call_val), out)
            }
            Ok(ExoToolCall::Respond(resp_req)) => {
                self.sandbox.select_actor(actor_id.actor_id())?;
                let exec_res = execute_exo_tool_call(
                    &mut self.sandbox,
                    turn_id,
                    &ExoToolCall::Respond(resp_req.clone()),
                )
                .await?;
                let call_val = ExoToolCall::Respond(resp_req.clone());
                let out = match exec_res {
                    Ok(ExoToolOutcome::Ok {
                        verification_passed: false,
                        ..
                    }) if pre_posture == WorktreePosture::VerifiedDiff => {
                        return Err(HarnessInternalError::InvalidStateTransition {
                            detail:
                                "respond verification receipt no longer matches the workspace tree"
                                    .to_string(),
                        }
                        .into());
                    }
                    Ok(ok_out) => ok_out,
                    Err(err) => ExoToolOutcome::ModelError {
                        channel: ExoChannel::Respond,
                        error: err,
                    },
                };
                if matches!(out, ExoToolOutcome::Ok { .. }) {
                    should_prefill_obs = false;
                    defer_parent_integration = Some(resp_req.clone());
                    scheduler_turn_outcome = ActorTurnOutcome::Responded {
                        actor: actor_id.clone(),
                        response: resp_req,
                    };
                }
                (Some(call_val), out)
            }
            Ok(
                local_call @ (ExoToolCall::Read(_)
                | ExoToolCall::Rg(_)
                | ExoToolCall::Edit(_)
                | ExoToolCall::Bash(_)
                | ExoToolCall::Python(_)
                | ExoToolCall::Commit(_)),
            ) => {
                self.sandbox.select_actor(actor_id.actor_id())?;
                let exec_res =
                    execute_exo_tool_call(&mut self.sandbox, turn_id, &local_call).await?;
                let ch = local_call.channel();
                let out = match exec_res {
                    Ok(ok_out) => ok_out,
                    Err(err) => ExoToolOutcome::ModelError {
                        channel: ch,
                        error: err,
                    },
                };
                // Auto-rebase active children whenever supervisor seals a `Commit`!
                if matches!(local_call, ExoToolCall::Commit(_))
                    && matches!(out, ExoToolOutcome::Ok { .. })
                {
                    self.rebase_children_if_parent_advanced(actor_id).await?;
                }
                (Some(local_call), out)
            }
        };
        Ok(DispatchedTool {
            scheduler_turn_outcome,
            defer_parent_integration,
            defer_child_escalation,
            should_prefill_obs,
            append_turn_record,
            splice_for_tape,
            replay_for_tape,
            parsed_call_opt,
            tool_outcome,
        })
    }
}

#[tokio::test]
async fn rewind_reports_pin_missing_from_restored_checkpoint() {
    check_deflated_rewind(false).await;
}

#[tokio::test]
async fn rewind_rejects_a_retained_intervention_before_sandbox_mutation() {
    check_deflated_rewind(true).await;
}

#[cfg(test)]
async fn check_deflated_rewind(retained_intervention: bool) {
    use crate::scheduler::engine::tests::replay::test_intervention;
    use crate::dom::algebra::build_pinned_file_excerpt;
    use crate::scheduler::boot::read_pin_excerpt;
    use crate::scheduler::engine::tests::{attach_test_sandbox, build_span_output, init_tiny_git_repo, ResumeProbeWorker};
    use crate::scheduler::BytePlusOneBpeEncoder;
    use crate::types::LineSpanSpec;

    let tmp = tempfile::tempdir().unwrap();
    init_tiny_git_repo(tmp.path());
    let encoder = BytePlusOneBpeEncoder;
    let mut worker = ResumeProbeWorker::default();
    let mut scheduler = ActorScheduler::boot_root(
        &mut worker, attach_test_sandbox(&tmp).await, "Inspect", TmlReasoningEffort::HIGH,
        ActorSchedulerConfig::default(), 42, Arc::new(encoder),
    ).await.unwrap();
    std::fs::write(tmp.path().join("test_checkpoint.py"),
        "import unittest\nfrom pathlib import Path\nclass Check(unittest.TestCase):\n def test_src(self):\n  self.assertTrue(Path('src/lib.rs').is_file())\n").unwrap();
    let mut commit = build_span_output(
        &encoder,
        ExoChannel::Commit,
        r#"{"message":"seal tests","verify_cmd":["python3","-m","unittest","test_checkpoint"]}"#,
    );
    commit.deflated_intervention = retained_intervention.then(test_intervention);
    worker.scripted_turns.push(commit);
    scheduler.step_next_turn(&mut worker).await.unwrap();
    assert!(scheduler.sandbox.checkpoints().contains_key(&TurnId(0)));

    let root = ActorNodeId::root();
    let transient = "src/after-checkpoint.rs";
    std::fs::write(tmp.path().join(transient), "new\n").unwrap();
    let span = LineSpanSpec { path: WorkspaceRelPath::new(transient).unwrap(), lo: Some(1), hi: Some(1) };
    let excerpt = read_pin_excerpt(&scheduler.sandbox, &span).await.unwrap().unwrap();
    let pin = build_pinned_file_excerpt(span, excerpt, None, |body| encoder.encode_plain(body)).unwrap();
    let pin = RoseTree { label: pin, children: vec![] };
    for span in flatten_token_tape(&pin).spans {
        worker.prefill_token_batches(span.bank, span.pen, &[span.token_ids], KvPrefillDisposition::AppendIntraTurnKv).unwrap();
    }
    scheduler
        .nodes
        .get_mut(&root)
        .unwrap()
        .episode
        .context_tree
        .children
        .push(pin);
    let mut rewind = build_span_output(
        &encoder,
        ExoChannel::Rewind,
        r#"{"to_turn":"t0","lesson":"discard transient file"}"#,
    );
    rewind.deflated_intervention = Some(test_intervention());
    worker.scripted_turns.push(rewind);
    scheduler.step_next_turn(&mut worker).await.unwrap();

    let tree = &scheduler.node(&root).unwrap().episode.context_tree;
    let children = &tree.children;
    let ContextNode::TurnRecord(rec) = &children.last().unwrap().label else {
        panic!("missing Rewind receipt");
    };
    if retained_intervention {
        assert!(
            matches!(&rec.outcome, ExoToolOutcome::ModelError {channel: ExoChannel::Rewind, error: ModelVisibleToolError::IllegalToolCall {detail, ..}} if detail.contains("deflation intervention"))
        );
        assert!(rec.deflated_intervention.is_some());
        assert!(tmp.path().join(transient).is_file());
        assert!(scheduler.unfinished_rewind.is_none());
        return;
    }
    assert!(rec.deflated_intervention.is_none());
    assert!(!tmp.path().join(transient).exists());
    assert!(!children
        .iter()
        .any(|child| matches!(&child.label, ContextNode::PinnedFileExcerpt { .. })));
    assert!(matches!(
        rec.outcome,
        ExoToolOutcome::Ok {
            channel: ExoChannel::Rewind,
            ..
        }
    ));
    assert!(rec.obs_wire_text.contains("rewound workspace to t0"));
    assert!(rec.obs_wire_text.contains(&format!(
        "dropped pin {transient:?}: file or directory not found"
    )));
    assert_eq!(
        rec.obs_tokens,
        FramedWireTokens::frame_named_tool_obs(
            &encoder.encode_plain(ExoChannel::Rewind.as_str()).unwrap(),
            &encoder.encode_plain(&rec.obs_wire_text).unwrap()
        )
    );
    let mut cold = ResumeProbeWorker::default();
    cold.select_kv_slot("root");
    let end = cold_replay_context_tree_on_selected_slot(&mut cold, tree).unwrap();
    assert_eq!(end, worker.slot_tokens["root"].len());
    assert_eq!(cold.slot_tokens["root"], worker.slot_tokens["root"]);
    assert_eq!(cold.interventions, worker.interventions);
    assert!(cold.interventions.is_empty());
}

#[tokio::test]
async fn cached_child_rewind_refreshes_its_pre_charter_pin_or_fails_closed() {
    use crate::dom::PinOwner;
    use crate::sandbox::{DisposableSandboxDir, GuestOp, GuestOpReply, InProcessGuestPort};
    use crate::scheduler::engine::tests::{build_span_output, init_tiny_git_repo, ResumeProbeWorker};
    use crate::scheduler::BytePlusOneBpeEncoder;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct Guest { inner: InProcessGuestPort, fail_read: Arc<AtomicBool> }
    impl GuestExecPort for Guest {
        fn workspace_root(&self) -> &std::path::Path { self.inner.workspace_root() }
        async fn exec_guest_op(&self, op: GuestOp) -> Result<GuestOpReply, portia_sandbox::SandboxError> {
            let inner = if let GuestOp::Scoped { op, .. } = &op { op.as_ref() } else { &op };
            if self.fail_read.load(Ordering::SeqCst) && matches!(inner, GuestOp::Read(_)) {
                return Ok(GuestOpReply::OsError { op: "read".into(), errno: Some(5), path: Some("data.txt".into()), message: "injected read failure".into() });
            }
            self.inner.exec_guest_op(op).await
        }
    }
    for inject_failure in [false, true] {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("data.txt"), "first\nbase\n").unwrap();
        std::fs::write(tmp.path().join("test_checkpoint.py"), "import unittest\nfrom pathlib import Path\nclass Check(unittest.TestCase):\n def test_file(self):\n  self.assertTrue(Path('data.txt').is_file())\n").unwrap();
        init_tiny_git_repo(tmp.path());
        let fail_read = Arc::new(AtomicBool::new(false));
        let guest = Guest { inner: InProcessGuestPort::new(DisposableSandboxDir::from_tempdir(&tmp).unwrap()), fail_read: fail_read.clone() };
        let sandbox = JjSandbox::init_or_attach(guest, WorkspaceLease::default()).await.unwrap();
        let mut worker = ResumeProbeWorker::default();
        let encoder = BytePlusOneBpeEncoder;
        let mut scheduler = ActorScheduler::boot_root(&mut worker, sandbox, "Inspect", TmlReasoningEffort::HIGH,
            ActorSchedulerConfig::default(), 42, Arc::new(encoder)).await.unwrap();
        let turns = [
            (ExoChannel::Read, r#"{"path":"data.txt"}"#),
            (ExoChannel::Fold, r#"ctx.keep_goal().pin_file("data.txt", 1, 1).keep_last_turns(1).build()"#),
            (ExoChannel::Fork, r#"{"subtasks":[{"name":"child","role_stance":"coordinator","owned_paths":["data.txt"],"contract":"Edit data","boot_mode":{"mode":"cached_clone"}}]}"#),
            (ExoChannel::Edit, r#"{"path":"data.txt","old":"base","new":"old"}"#),
            (ExoChannel::Commit, r#"{"message":"seal old","verify_cmd":["python3","-m","unittest","test_checkpoint"]}"#),
            (ExoChannel::Edit, r#"{"path":"data.txt","old":"old","new":"new"}"#),
            (ExoChannel::Fold, r#"ctx.keep_goal().pin_file("data.txt", 2, 2).keep_last_turns(4).build()"#),
        ];
        let mut child_id = None;
        let mut initial_child = None;
        for (channel, payload) in turns {
            worker.scripted_turns.push(build_span_output(&encoder, channel, payload));
            scheduler.step_next_turn(&mut worker).await.unwrap();
            let turn = scheduler.turn_records.last().unwrap();
            assert!(turn.outcome_ok, "{channel}: {:?}", scheduler.nodes[&ActorNodeId(turn.actor_id.clone())].episode.context_tree.children.last().map(|tail| &tail.label));
            if channel == ExoChannel::Fork {
                let child = scheduler.nodes.values().find(|node| node.parent.is_some()).unwrap();
                assert!(child.episode.context_tree.children.iter().any(|node| matches!(node.label,
                    ContextNode::PinnedFileExcerpt { owner: Some(PinOwner::Ancestor), .. })));
                initial_child = Some(child.episode.clone());
                child_id = Some(child.id.clone());
            }
        }
        let child_id = child_id.unwrap();
        let before = &scheduler.nodes[&child_id].episode.context_tree;
        let charter = before.children.iter().rposition(|node| matches!(node.label, ContextNode::UserGoal { .. })).unwrap();
        assert!(before.children[..charter].iter().any(|node| matches!(&node.label,
            ContextNode::PinnedFileExcerpt { owner: Some(PinOwner::CurrentActor), numbered_excerpt, .. } if numbered_excerpt.ends_with("\tnew"))));
        let child_file = std::path::Path::new(scheduler.sandbox.actor_rel_dir(child_id.actor_id()).unwrap()).join("data.txt");
        assert_eq!(std::fs::read_to_string(&child_file).unwrap(), "first\nnew\n");
        fail_read.store(inject_failure, Ordering::SeqCst);
        worker.scripted_turns.push(build_span_output(&encoder, ExoChannel::Rewind, r#"{"to_turn":"t1","lesson":"restore old"}"#));
        let rewind = scheduler.step_next_turn(&mut worker).await;
        assert_eq!(std::fs::read_to_string(&child_file).unwrap(), "first\nold\n");
        if inject_failure {
            assert!(matches!(rewind, Err(SchedulerError::Harness(HarnessInternalError::GuestOs { .. }))));
            assert!(scheduler.step_next_turn(&mut worker).await.is_err());
            assert!(scheduler.step_runnable_siblings_batched(&mut worker).await.is_err());
            assert!(scheduler.run_receipt().is_err());
            let persisted = serde_json::from_slice(&serde_json::to_vec(&scheduler.export_persisted_state()).unwrap()).unwrap();
            let resumed = ActorScheduler::resume_persisted_tree(&mut worker, scheduler.into_sandbox(), persisted,
                ActorSchedulerConfig::default(), 42, Arc::new(encoder), false).await;
            assert!(resumed.err().unwrap().to_string().contains("unfinished Rewind(t1)"));
            continue;
        }
        rewind.unwrap();
        let child = &scheduler.nodes[&child_id];
        let tree = &child.episode.context_tree;
        assert!(tree.children[..charter].iter().any(|node| matches!(&node.label,
            ContextNode::PinnedFileExcerpt { numbered_excerpt, .. } if numbered_excerpt.ends_with("\told"))));
        assert!(tree.children[..charter].iter().any(|node| matches!(node.label, ContextNode::TurnRecord(_))));
        assert!(matches!(tree.children[charter].label, ContextNode::UserGoal { .. }));
        assert!(matches!(child.replay_tape.0.last(), Some(RecordedEffectReply::SpliceKvSlot(reply)) if reply.seq_len_after == flatten_token_tape(tree).total_tokens));
        let tokens: Vec<_> = flatten_token_tape(tree).spans.into_iter().flat_map(|span| span.token_ids).collect();
        assert_eq!(worker.slot_tokens[child.kv_slot.as_str()], tokens);
        let (replayed, ..) = replay_episode_tape_on_cpu(&initial_child.unwrap(), &child.replay_tape, worker.bank_resolution_policy()).unwrap();
        assert_eq!(flatten_token_tape(&replayed.context_tree), flatten_token_tape(tree));
    }
}
