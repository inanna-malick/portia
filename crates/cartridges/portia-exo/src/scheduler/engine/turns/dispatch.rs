use super::*;
use portia_core::relay::protocol::inkling_exo_isa::ExoDeflatedTurnInterventionSpec;

pub(super) struct ToolTurn<'a> {
    pub(super) actor_id: &'a ActorNodeId,
    pub(super) kv_slot: &'a KvSlotId,
    pub(super) turn_id: TurnId,
    pub(super) pre_snap: &'a Option<SnapshotId>,
    pub(super) completed: &'a CompletedRelayTurn<InklingExoIsaProtocol>,
    pub(super) raw_deflated_intervention: &'a Option<ExoDeflatedTurnInterventionSpec>,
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
            raw_deflated_intervention,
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
            Err(model_err) => (
                None,
                ExoToolOutcome::ModelError {
                    channel,
                    error: model_err,
                },
            ),
            Ok(ExoToolCall::Fold(fold_req)) => {
                let call_val = ExoToolCall::Fold(fold_req.clone());
                match parse_fold_program(&fold_req.script) {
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
                        match eval_res {
                            Err(err) => (
                                Some(call_val),
                                ExoToolOutcome::ModelError {
                                    channel: ExoChannel::Fold,
                                    error: err,
                                },
                            ),
                            Ok(mut after_tree) => {
                                let splice_plan =
                                    compute_collar4_splice_plan(&before_tree, &after_tree);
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
                match execute_exo_tool_call(&mut self.sandbox, turn_id, &call_val).await? {
                    Err(err) => (
                        Some(call_val),
                        ExoToolOutcome::ModelError {
                            channel: ExoChannel::Rewind,
                            error: err,
                        },
                    ),
                    Ok(ok_out) => {
                        let mut before_tree = self
                            .nodes
                            .get(actor_id)
                            .map(|n| n.episode.context_tree.clone())
                            .ok_or_else(|| SchedulerError::UnknownActor {
                                actor: actor_id.clone(),
                            })?;
                        if let Some(ps) = pre_snap {
                            stamp_tail_post_replay_snapshot(&mut before_tree, ps.clone());
                        }
                        let mut rewound_tree = rewind_tree_to_turn_in_sandbox(
                            &self.sandbox,
                            &before_tree,
                            rewind_req.to_turn,
                            bpe_enc.as_ref(),
                        )
                        .await?;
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
                            raw_deflated_intervention.clone(),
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
                            let fallback_snap = pre_snap
                                .clone()
                                .unwrap_or_else(|| SnapshotId::new("rewind_base"));
                            let replayed_toks: usize = splice_plan
                                .replacement_spans
                                .iter()
                                .map(|s| s.token_ids.len())
                                .sum();
                            let expected_sha = compute_resolved_token_tape_prefix_sha256(
                                &rewound_tree,
                                &bank_policy,
                                splice_plan.wire_spec.prefix_unchanged_tokens,
                            );
                            replay_for_tape = Some((
                                ReplayFromSnapshotDemand {
                                    snapshot_id: fallback_snap.clone(),
                                    prefix_unchanged_tokens: splice_plan
                                        .wire_spec
                                        .prefix_unchanged_tokens,
                                    expected_prefix_sha256: Some(expected_sha),
                                    suffix_spans: splice_plan.replacement_spans,
                                    save_post_replay_snapshot: Some(rewind_snap),
                                },
                                ReplayFromSnapshotReply {
                                    snapshot_id: fallback_snap,
                                    prefix_unchanged_tokens: splice_plan
                                        .wire_spec
                                        .prefix_unchanged_tokens,
                                    replayed_suffix_tokens: replayed_toks,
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
