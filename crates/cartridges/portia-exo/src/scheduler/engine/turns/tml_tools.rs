use super::tml_bash::{build_tml_turn_record, TmlNativeBashDispatched};
use super::*;
use crate::automaton::exo_isa_wire::parsed_tml_native_tool_call_to_exo_call;
use crate::automaton::LegalExoChannelSet;
use crate::sandbox::{exec_bash_at_turn, exec_edit, exec_read, exec_rg};
use crate::types::{normalize_exo_wire_body, NonEmptyVec};
use portia_core::exo::{
    classify_tml_native_tools_spans, render_tml_native_tools_retry_prompt,
    ClassifiedTmlNativeToolsTurn, ExoTurnTerminationKind,
    TML_NATIVE_TOOLS_MAX_CONSECUTIVE_FORMAT_ERRORS,
};
use portia_core::relay::protocol::inkling_exo_isa::ExoDeflatedTurnInterventionSpec;

const EMPTY_WORKSPACE_TEXT_BOUNCE_PROMPT: &str =
    "No tool was invoked and the workspace has no changes yet; invoke a tool to continue, or reply again to confirm no changes are needed.";

fn is_eligible_untracked_workspace_path(path: &WorkspaceRelPath) -> bool {
    let rel = path.as_str();
    if rel.is_empty()
        || rel == "."
        || rel.starts_with("target/")
        || rel.starts_with("dist/")
        || rel.starts_with("build/")
    {
        return false;
    }
    for seg in rel.split('/') {
        if matches!(
            seg,
            ".git"
                | ".jj"
                | "node_modules"
                | ".venv"
                | "venv"
                | "__pycache__"
                | ".pytest_cache"
                | ".mypy_cache"
                | ".ruff_cache"
                | ".hypothesis"
                | ".tox"
                | ".nox"
                | "htmlcov"
                | ".gocache"
                | ".vulture-cache"
                | ".vitest"
                | ".turbo"
                | ".cache"
        ) || seg.starts_with(".exo_")
            || seg.ends_with(".egg-info")
        {
            return false;
        }
    }
    let file_name = rel.rsplit('/').next().unwrap_or(rel);
    !(file_name == "coverage.out"
        || file_name.starts_with(".coverage")
        || file_name.starts_with("__debug_bin")
        || matches!(file_name, "a.out" | "core")
        || file_name.ends_with(".pyc")
        || file_name.ends_with(".pyo")
        || file_name.ends_with(".test")
        || file_name.ends_with(".orig")
        || file_name.ends_with(".rej")
        || file_name.ends_with(".bak"))
}

async fn has_live_dirty_untracked_paths<P: GuestExecPort>(
    sandbox: &JjSandbox<P>,
    existing_dirty_paths: &[WorkspaceRelPath],
) -> Result<bool, HarnessInternalError> {
    if existing_dirty_paths.is_empty() {
        return Ok(false);
    }
    let untracked = sandbox.list_untracked_workspace_files().await?;
    Ok(untracked
        .iter()
        .filter(|p| is_eligible_untracked_workspace_path(p))
        .any(|p| existing_dirty_paths.contains(p)))
}

impl<P: GuestExecPort> ActorScheduler<P> {
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn dispatch_and_record_tml_native_tools_turn<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        actor_id: &ActorNodeId,
        kv_slot: &KvSlotId,
        turn_id: TurnId,
        pre_snap: Option<SnapshotId>,
        post_snap: Option<SnapshotId>,
        completed: &CompletedRelayTurn<InklingExoIsaProtocol>,
        legal_now: &LegalExoChannelSet,
        raw_deflated_intervention: Option<ExoDeflatedTurnInterventionSpec>,
        payload_truncated: bool,
        thinking_budget_forced: bool,
    ) -> Result<TmlNativeBashDispatched, SchedulerError> {
        let classified = classify_tml_native_tools_spans(&completed.spans, payload_truncated);

        match classified {
            ClassifiedTmlNativeToolsTurn::FormatError { detail } => {
                let rendered_user_prompt = render_tml_native_tools_retry_prompt(&detail);
                let prev_err = self
                    .nodes
                    .get(actor_id)
                    .map_or(0, |n| n.episode.consecutive_format_errors);
                let consecutive_format_errors = prev_err.saturating_add(1);
                let exceeded_max_retries =
                    consecutive_format_errors >= TML_NATIVE_TOOLS_MAX_CONSECUTIVE_FORMAT_ERRORS;

                let retry_bpe =
                    encode_plain_internal(self.bpe_encoder.as_ref(), &rendered_user_prompt)?;
                let obs_tokens =
                    FramedWireTokens::frame_role_text(ExoRoleEnvelope::User, &retry_bpe);
                let obs_bank = CartridgeBank::Base;
                let tool_outcome = ExoToolOutcome::ModelError {
                    channel: completed.mode,
                    error: ModelVisibleToolError::InvalidToolJson {
                        detail: rendered_user_prompt.clone(),
                    },
                };

                let rec = build_tml_turn_record(
                    turn_id,
                    pre_snap,
                    post_snap,
                    completed,
                    raw_deflated_intervention,
                    None,
                    tool_outcome.clone(),
                    rendered_user_prompt.clone(),
                    obs_tokens.clone(),
                    obs_bank,
                )?;

                let fallback_wire = format!(
                    "<|message_user|><|content_text|>{}<|end_message|>",
                    rendered_user_prompt.replace("<|", "<\u{200b}|")
                );
                worker.select_kv_slot(kv_slot.as_str());
                prefill_framed_tokens_or_fallback(
                    worker,
                    obs_bank,
                    PenOwner::HarnessPen,
                    &obs_tokens,
                    fallback_wire,
                    KvPrefillDisposition::AppendIntraTurnKv,
                )?;

                let scheduler_turn_outcome = if let Some(node) = self.nodes.get_mut(actor_id) {
                    node.episode.context_tree.children.push(RoseTree {
                        label: ContextNode::TurnRecord(Box::new(rec)),
                        children: Vec::new(),
                    });
                    node.episode.consecutive_format_errors = consecutive_format_errors;
                    node.episode.tml_bash_terminal = exceeded_max_retries;
                    if exceeded_max_retries {
                        let esc = EscalateRequest {
                            blocker: "RepeatedFormatError".to_string(),
                            options: NonEmptyVec::singleton("RepeatedFormatError".to_string()),
                        };
                        node.status = ActorRunStatus::Escalated {
                            escalation: esc.clone(),
                        };
                        ActorTurnOutcome::Escalated {
                            actor: actor_id.clone(),
                            escalation: esc,
                        }
                    } else {
                        ActorTurnOutcome::Continued {
                            actor: actor_id.clone(),
                        }
                    }
                } else {
                    return Err(SchedulerError::UnknownActor {
                        actor: actor_id.clone(),
                    });
                };

                let termination = if payload_truncated {
                    ExoTurnTerminationKind::PayloadTruncated
                } else {
                    ExoTurnTerminationKind::MalformedPayload
                };
                let obs_tokens_for_tape =
                    (!exceeded_max_retries).then(|| obs_tokens.as_slice().to_vec());

                Ok(TmlNativeBashDispatched {
                    scheduler_turn_outcome,
                    termination,
                    parsed_call_opt: None,
                    tool_outcome,
                    splice_for_tape: None,
                    obs_tokens_for_tape,
                })
            }
            ClassifiedTmlNativeToolsTurn::ToolCall {
                thinking_md: _,
                preamble_text: _,
                call,
            } => {
                let tool_kind = call.tool_kind();
                let tool_name = tool_kind.as_tool_name();
                let exo_channel = call.exo_channel();

                let (parsed_call_opt, mut tool_outcome) = if !legal_now.contains(exo_channel) {
                    (
                        None,
                        ExoToolOutcome::ModelError {
                            channel: exo_channel,
                            error: ModelVisibleToolError::IllegalToolCall {
                                tool: tool_name.to_string(),
                                detail: "tool is epistemically sealed in current session access mode"
                                    .to_string(),
                            },
                        },
                    )
                } else {
                    match parsed_tml_native_tool_call_to_exo_call(&call) {
                        Err(model_err) => (
                            None,
                            ExoToolOutcome::ModelError {
                                channel: exo_channel,
                                error: model_err,
                            },
                        ),
                        Ok(domain_call) => {
                            let existing_dirty_paths = self
                                .nodes
                                .get(actor_id)
                                .map(|n| n.episode.uncommitted_dirty_paths.clone())
                                .unwrap_or_default();
                            self.sandbox.select_actor(actor_id.actor_id())?;
                            let mut exec_res = match &domain_call {
                                ExoToolCall::Bash(req) => {
                                    let untracked_before: BTreeSet<WorkspaceRelPath> = self
                                        .sandbox
                                        .list_untracked_workspace_files()
                                        .await?
                                        .into_iter()
                                        .filter(is_eligible_untracked_workspace_path)
                                        .collect();
                                    let mut res =
                                        exec_bash_at_turn(&mut self.sandbox, turn_id, req).await?;
                                    if let Ok(ExoToolOutcome::Ok {
                                        ref mut tracked_tree_mutated,
                                        ref mut tracked_diff_nonempty_vs_base,
                                        ref mut touched_paths,
                                        ..
                                    }) = res
                                    {
                                        let untracked_after: BTreeSet<WorkspaceRelPath> = self
                                            .sandbox
                                            .list_untracked_workspace_files()
                                            .await?
                                            .into_iter()
                                            .filter(is_eligible_untracked_workspace_path)
                                            .collect();
                                        let created_untracked: Vec<WorkspaceRelPath> =
                                            untracked_after
                                                .difference(&untracked_before)
                                                .cloned()
                                                .collect();
                                        let removed_dirty_untracked = untracked_before
                                            .difference(&untracked_after)
                                            .any(|p| existing_dirty_paths.contains(p));
                                        let still_has_dirty_untracked =
                                            !created_untracked.is_empty()
                                                || untracked_after
                                                    .iter()
                                                    .any(|p| existing_dirty_paths.contains(p));
                                        if !created_untracked.is_empty() || removed_dirty_untracked
                                        {
                                            *tracked_tree_mutated = true;
                                        }
                                        if still_has_dirty_untracked {
                                            *tracked_diff_nonempty_vs_base = true;
                                        }
                                        for path in created_untracked {
                                            if !touched_paths.contains(&path) {
                                                touched_paths.push(path);
                                            }
                                        }
                                    }
                                    res
                                }
                                ExoToolCall::Read(req) => exec_read(&self.sandbox, req).await?,
                                ExoToolCall::Edit(req) => {
                                    exec_edit(&mut self.sandbox, req).await?
                                }
                                ExoToolCall::Rg(req) => exec_rg(&self.sandbox, req).await?,
                                ExoToolCall::Python(_)
                                | ExoToolCall::Fold(_)
                                | ExoToolCall::Commit(_)
                                | ExoToolCall::Rewind(_)
                                | ExoToolCall::Fork(_)
                                | ExoToolCall::MsgSubagent(_)
                                | ExoToolCall::MsgParent(_)
                                | ExoToolCall::Escalate(_)
                                | ExoToolCall::Respond(_) => {
                                    unreachable!(
                                        "parsed_tml_native_tool_call_to_exo_call produces only Bash, Read, Edit, or Rg"
                                    )
                                }
                            };
                            if !matches!(domain_call, ExoToolCall::Bash(_)) {
                                if let Ok(ExoToolOutcome::Ok {
                                    ref mut tracked_diff_nonempty_vs_base,
                                    ..
                                }) = exec_res
                                {
                                    if !*tracked_diff_nonempty_vs_base
                                        && has_live_dirty_untracked_paths(
                                            &self.sandbox,
                                            &existing_dirty_paths,
                                        )
                                        .await?
                                    {
                                        *tracked_diff_nonempty_vs_base = true;
                                    }
                                }
                            }
                            let out = match exec_res {
                                Ok(ok_out) => ok_out,
                                Err(err) => ExoToolOutcome::ModelError {
                                    channel: exo_channel,
                                    error: err,
                                },
                            };
                            (Some(domain_call), out)
                        }
                    }
                };

                let eff_notebook = self
                    .nodes
                    .get(actor_id)
                    .map(|n| n.episode.tml_notebook.effective())
                    .unwrap_or_default();

                if eff_notebook.trim_crash_tracebacks
                    && matches!(parsed_call_opt, Some(ExoToolCall::Bash(_)))
                {
                    if let ExoToolOutcome::Ok {
                        ref mut rendered_wire_body,
                        exit_code: Some(code),
                        ..
                    } = tool_outcome
                    {
                        if code != 0 {
                            let norm = normalize_exo_wire_body(rendered_wire_body);
                            *rendered_wire_body =
                                super::tml_notebook::trim_crash_traceback_observation(&norm);
                        }
                    }
                }

                let obs_body = match &tool_outcome {
                    ExoToolOutcome::Ok {
                        rendered_wire_body, ..
                    } => normalize_exo_wire_body(rendered_wire_body),
                    ExoToolOutcome::ModelError { error, .. } => {
                        normalize_exo_wire_body(&error.to_string())
                    }
                };
                let tool_name_bpe = encode_plain_internal(self.bpe_encoder.as_ref(), tool_name)?;
                let body_bpe = encode_plain_internal(self.bpe_encoder.as_ref(), &obs_body)?;
                let (obs_tokens, fallback_wire) = match &tool_outcome {
                    ExoToolOutcome::Ok { .. } => (
                        FramedWireTokens::frame_named_tool_obs(&tool_name_bpe, &body_bpe),
                        format!("<|message_tool|>{tool_name}<|content_text|>{obs_body}<|end_message|>"),
                    ),
                    ExoToolOutcome::ModelError { .. } => (
                        FramedWireTokens::frame_named_tool_error(&tool_name_bpe, &body_bpe),
                        format!(
                            "<|message_tool|>{tool_name}<|content_tool_error|>{obs_body}<|end_message|>"
                        ),
                    ),
                };
                let obs_bank = tool_outcome.observation_prefill_bank(Some(&obs_tokens));

                let rec = build_tml_turn_record(
                    turn_id,
                    pre_snap,
                    post_snap,
                    completed,
                    raw_deflated_intervention,
                    parsed_call_opt.clone(),
                    tool_outcome.clone(),
                    obs_body,
                    obs_tokens.clone(),
                    obs_bank,
                )?;

                let planned_decay = if eff_notebook.decay_aged_reads_to_skeleton {
                    let before_tree = self
                        .nodes
                        .get(actor_id)
                        .map(|n| n.episode.context_tree.clone())
                        .ok_or_else(|| SchedulerError::UnknownActor {
                            actor: actor_id.clone(),
                        })?;
                    super::tml_notebook::try_plan_aged_read_batch_decay(
                        &before_tree,
                        &rec,
                        kv_slot,
                        turn_id,
                        &eff_notebook,
                        self.bpe_encoder.as_ref(),
                    )?
                } else {
                    None
                };

                let (splice_for_tape, obs_tokens_for_tape) = if let Some(decay) = planned_decay {
                    worker.select_kv_slot(kv_slot.as_str());
                    let splice_out = worker.splice_kv_slot(
                        decay.splice_plan.wire_spec,
                        decay.splice_plan.replacement_spans.clone(),
                        Some(decay.fold_snap.clone()),
                    )?;
                    if let Some(node) = self.nodes.get_mut(actor_id) {
                        node.episode.context_tree = decay.after_tree;
                        node.episode.consecutive_format_errors = 0;
                        node.episode.tml_bash_terminal = false;
                    } else {
                        return Err(SchedulerError::UnknownActor {
                            actor: actor_id.clone(),
                        });
                    }
                    (
                        Some((
                            SpliceKvSlotDemand {
                                splice: decay.splice_plan.wire_spec,
                                replacement_spans: decay.splice_plan.replacement_spans,
                                save_post_splice_snapshot: Some(decay.fold_snap),
                            },
                            SpliceKvSlotReply {
                                receipt: splice_out.receipt,
                                seq_len_after: splice_out.seq_len_after,
                            },
                        )),
                        None,
                    )
                } else {
                    if let Some(node) = self.nodes.get_mut(actor_id) {
                        node.episode.context_tree.children.push(RoseTree {
                            label: ContextNode::TurnRecord(Box::new(rec)),
                            children: Vec::new(),
                        });
                        node.episode.consecutive_format_errors = 0;
                        node.episode.tml_bash_terminal = false;
                    } else {
                        return Err(SchedulerError::UnknownActor {
                            actor: actor_id.clone(),
                        });
                    }

                    worker.select_kv_slot(kv_slot.as_str());
                    prefill_framed_tokens_or_fallback(
                        worker,
                        obs_bank,
                        PenOwner::HarnessPen,
                        &obs_tokens,
                        fallback_wire,
                        KvPrefillDisposition::AppendIntraTurnKv,
                    )?;
                    (None, Some(obs_tokens.as_slice().to_vec()))
                };

                let termination = if thinking_budget_forced {
                    ExoTurnTerminationKind::ThinkingBudgetForced
                } else {
                    ExoTurnTerminationKind::Clean
                };

                Ok(TmlNativeBashDispatched {
                    scheduler_turn_outcome: ActorTurnOutcome::Continued {
                        actor: actor_id.clone(),
                    },
                    termination,
                    parsed_call_opt,
                    tool_outcome,
                    splice_for_tape,
                    obs_tokens_for_tape,
                })
            }
            ClassifiedTmlNativeToolsTurn::FinalTextResponse {
                thinking_md: _,
                response_text,
            } => {
                let termination = if thinking_budget_forced {
                    ExoTurnTerminationKind::ThinkingBudgetForced
                } else {
                    ExoTurnTerminationKind::Clean
                };

                let should_bounce_empty_ws = self.nodes.get(actor_id).is_some_and(|n| {
                    n.episode.epistemic.access_mode == SessionAccessMode::ReadWrite
                        && n.episode.epistemic.mutation_epoch == 0
                        && !n.episode.tml_tools_empty_ws_bounced
                });

                if should_bounce_empty_ws {
                    let bounce_bpe = encode_plain_internal(
                        self.bpe_encoder.as_ref(),
                        EMPTY_WORKSPACE_TEXT_BOUNCE_PROMPT,
                    )?;
                    let obs_tokens =
                        FramedWireTokens::frame_role_text(ExoRoleEnvelope::User, &bounce_bpe);
                    let obs_bank = CartridgeBank::Base;
                    let tool_outcome = ExoToolOutcome::ModelError {
                        channel: ExoChannel::Respond,
                        error: ModelVisibleToolError::SupervisionRejected {
                            tool: ExoChannel::Respond.as_str().to_string(),
                            detail: EMPTY_WORKSPACE_TEXT_BOUNCE_PROMPT.to_string(),
                        },
                    };
                    let rec = build_tml_turn_record(
                        turn_id,
                        pre_snap,
                        post_snap,
                        completed,
                        raw_deflated_intervention,
                        None,
                        tool_outcome.clone(),
                        EMPTY_WORKSPACE_TEXT_BOUNCE_PROMPT.to_string(),
                        obs_tokens.clone(),
                        obs_bank,
                    )?;
                    let Some(node) = self.nodes.get_mut(actor_id) else {
                        return Err(SchedulerError::UnknownActor {
                            actor: actor_id.clone(),
                        });
                    };
                    node.episode.context_tree.children.push(RoseTree {
                        label: ContextNode::TurnRecord(Box::new(rec)),
                        children: Vec::new(),
                    });
                    node.episode.consecutive_format_errors = 0;
                    node.episode.tml_tools_empty_ws_bounced = true;
                    node.episode.tml_bash_terminal = false;

                    let fallback_wire = format!(
                        "<|message_user|><|content_text|>{EMPTY_WORKSPACE_TEXT_BOUNCE_PROMPT}<|end_message|>"
                    );
                    worker.select_kv_slot(kv_slot.as_str());
                    prefill_framed_tokens_or_fallback(
                        worker,
                        obs_bank,
                        PenOwner::HarnessPen,
                        &obs_tokens,
                        fallback_wire,
                        KvPrefillDisposition::AppendIntraTurnKv,
                    )?;

                    return Ok(TmlNativeBashDispatched {
                        scheduler_turn_outcome: ActorTurnOutcome::Continued {
                            actor: actor_id.clone(),
                        },
                        termination,
                        parsed_call_opt: None,
                        tool_outcome,
                        splice_for_tape: None,
                        obs_tokens_for_tape: Some(obs_tokens.as_slice().to_vec()),
                    });
                }

                self.sandbox.select_actor(actor_id.actor_id())?;
                let digest = self.sandbox.tracked_tree_digest().await?;
                let changed_paths = self
                    .nodes
                    .get(actor_id)
                    .map(|n| n.episode.uncommitted_dirty_paths.clone())
                    .unwrap_or_default();
                let norm_resp = normalize_exo_wire_body(&response_text);
                let resp_hdr_bpe =
                    encode_plain_internal(self.bpe_encoder.as_ref(), ExoChannel::Respond.as_str())?;
                let body_bpe = encode_plain_internal(self.bpe_encoder.as_ref(), &norm_resp)?;
                let obs_tokens = FramedWireTokens::frame_named_tool_obs(&resp_hdr_bpe, &body_bpe);
                let obs_bank = CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs);
                let resp_req = RespondRequest {
                    summary: response_text.clone(),
                    changed_paths: changed_paths.clone(),
                };
                let call_val = ExoToolCall::Respond(resp_req.clone());
                let tool_outcome = ExoToolOutcome::Ok {
                    channel: ExoChannel::Respond,
                    rendered_wire_body: response_text.clone(),
                    exit_code: None,
                    tracked_tree_mutated: false,
                    tracked_diff_nonempty_vs_base: digest.non_empty_vs_base
                        || has_live_dirty_untracked_paths(&self.sandbox, &changed_paths).await?,
                    verification_passed: false,
                    touched_paths: changed_paths.clone(),
                };
                let rec = build_tml_turn_record(
                    turn_id,
                    pre_snap,
                    post_snap,
                    completed,
                    raw_deflated_intervention,
                    Some(call_val.clone()),
                    tool_outcome.clone(),
                    norm_resp,
                    obs_tokens,
                    obs_bank,
                )?;
                let Some(node) = self.nodes.get_mut(actor_id) else {
                    return Err(SchedulerError::UnknownActor {
                        actor: actor_id.clone(),
                    });
                };
                node.episode.context_tree.children.push(RoseTree {
                    label: ContextNode::TurnRecord(Box::new(rec)),
                    children: Vec::new(),
                });
                node.episode.consecutive_format_errors = 0;
                node.episode.tml_bash_terminal = true;
                node.status = ActorRunStatus::Completed {
                    summary: response_text,
                    changed_paths,
                    jj_commit_id: digest.jj_commit_id,
                };

                Ok(TmlNativeBashDispatched {
                    scheduler_turn_outcome: ActorTurnOutcome::Responded {
                        actor: actor_id.clone(),
                        response: resp_req,
                    },
                    termination,
                    parsed_call_opt: Some(call_val),
                    tool_outcome,
                    splice_for_tape: None,
                    obs_tokens_for_tape: None,
                })
            }
        }
    }
}
