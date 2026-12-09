use super::*;
use crate::dom::{pen_spans_to_replay_spans, TurnRecordNode};
use crate::types::NonEmptyVec;
use portia_core::exo::{
    check_tml_native_bash_submission, classify_tml_native_bash_turn,
    format_tml_native_bash_observation_json, TmlBashTurnOutcome, TmlBashTurnParse,
    TmlSystemUnameInfo, TML_NATIVE_BASH_DEFAULT_TIMEOUT_MS, TML_NATIVE_BASH_ENV_VARS,
    TML_NATIVE_BASH_MAX_CONSECUTIVE_FORMAT_ERRORS,
};
use portia_core::relay::protocol::inkling_exo_isa::ExoDeflatedTurnInterventionSpec;
use portia_core::relay::RelayPhase;

pub(super) struct TmlNativeBashDispatched {
    pub(super) scheduler_turn_outcome: ActorTurnOutcome,
    pub(super) termination: portia_core::exo::ExoTurnTerminationKind,
    pub(super) parsed_call_opt: Option<ExoToolCall>,
    pub(super) tool_outcome: ExoToolOutcome,
    pub(super) splice_for_tape: Option<(SpliceKvSlotDemand, SpliceKvSlotReply)>,
    pub(super) obs_tokens_for_tape: Option<Vec<u32>>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_tml_turn_record(
    turn_id: TurnId,
    pre_turn_snapshot: Option<SnapshotId>,
    post_turn_snapshot: Option<SnapshotId>,
    completed: &CompletedRelayTurn<InklingExoIsaProtocol>,
    deflated_intervention: Option<ExoDeflatedTurnInterventionSpec>,
    call: Option<ExoToolCall>,
    outcome: ExoToolOutcome,
    obs_wire_text: String,
    obs_tokens: FramedWireTokens,
    obs_bank: CartridgeBank,
) -> Result<TurnRecordNode, HarnessInternalError> {
    let has_retained_thinking = completed.spans.iter().any(|s| {
        matches!(
            s.phase,
            RelayPhase::ThinkingBody
                | RelayPhase::PostModePrefill
                | RelayPhase::PlanBody
                | RelayPhase::PostThinkingPrefill
        )
    });
    let retained_thinking_md = if has_retained_thinking {
        let span_cot: String = completed
            .spans
            .iter()
            .filter(|s| {
                matches!(
                    s.phase,
                    RelayPhase::ThinkingBody | RelayPhase::PostModePrefill | RelayPhase::PlanBody
                )
            })
            .map(|s| s.text.strip_suffix("<|end_message|>").unwrap_or(&s.text))
            .collect();
        if span_cot.is_empty() {
            Some(completed.plan.clone())
        } else {
            Some(span_cot)
        }
    } else {
        None
    };
    let raw_payload = completed.action.raw_payload.clone();
    let action_wire_text = if completed.full_wire_text.is_empty() {
        completed.payload.clone()
    } else {
        completed.full_wire_text.clone()
    };
    let raw_span_tokens: Vec<u32> = completed
        .spans
        .iter()
        .flat_map(|s| s.token_ids.iter().copied())
        .collect();
    let action_tokens = FramedWireTokens::try_from_validated(raw_span_tokens)
        .map_err(HarnessInternalError::TokenFraming)?;
    let expected_mode_bank = CartridgeBank::ExoPayload(completed.mode);
    let action_bank = completed
        .spans
        .iter()
        .rfind(|s| s.phase == RelayPhase::PayloadBody && s.producer_bank == Some(expected_mode_bank))
        .or_else(|| {
            completed
                .spans
                .iter()
                .rfind(|s| s.phase == RelayPhase::PayloadBody)
        })
        .and_then(|s| s.producer_bank)
        .unwrap_or(expected_mode_bank);
    let action_spans = pen_spans_to_replay_spans(&completed.spans);

    Ok(TurnRecordNode {
        turn_id,
        pre_turn_snapshot,
        post_turn_snapshot,
        retained_thinking_md,
        thinking_budget_forced: completed
            .spans
            .iter()
            .any(|span| span.thinking_budget_forced),
        raw_payload,
        call,
        action_wire_text,
        action_tokens,
        action_bank,
        action_pen: PenOwner::PayloadPen,
        action_spans,
        deflated_intervention,
        outcome,
        obs_wire_text,
        obs_tokens,
        obs_bank,
    })
}

pub(in crate::scheduler::engine) async fn probe_sandbox_uname_for_tml_bash<P: GuestExecPort>(
    sandbox: &JjSandbox<P>,
) -> TmlSystemUnameInfo {
    let reply = sandbox
        .exec_active_guest_op(portia_sandbox::GuestOp::RunCommand {
            program: "sh".to_string(),
            args: vec![
                "-c".to_string(),
                "uname -s && uname -r && uname -v && uname -m".to_string(),
            ],
            cwd: ".".to_string(),
            env: BTreeMap::new(),
            timeout_ms: 5_000,
            spill_limit_bytes: 0,
        })
        .await;
    if let Ok(portia_sandbox::GuestOpReply::CommandDone(out)) = reply {
        if out.exit_code == Some(0) {
            let lines: Vec<&str> = out.stdout.lines().map(str::trim).collect();
            if lines.len() >= 4 && lines[..4].iter().all(|l| !l.is_empty()) {
                return TmlSystemUnameInfo {
                    system: lines[0].to_string(),
                    release: lines[1].to_string(),
                    version: lines[2].to_string(),
                    machine: lines[3].to_string(),
                };
            }
        }
    }
    TmlSystemUnameInfo::default()
}

impl<P: GuestExecPort> ActorScheduler<P> {
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn dispatch_and_record_tml_native_bash_turn<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        actor_id: &ActorNodeId,
        kv_slot: &KvSlotId,
        turn_id: TurnId,
        pre_snap: Option<SnapshotId>,
        post_snap: Option<SnapshotId>,
        completed: &CompletedRelayTurn<InklingExoIsaProtocol>,
        raw_deflated_intervention: Option<ExoDeflatedTurnInterventionSpec>,
        payload_truncated: bool,
        thinking_budget_forced: bool,
    ) -> Result<TmlNativeBashDispatched, SchedulerError> {
        let blocks = InklingExoIsaProtocol::extract_tml_native_bash_blocks(&completed.spans);
        let parsed = classify_tml_native_bash_turn(&blocks, payload_truncated);

        match parsed {
            TmlBashTurnParse::FormatError {
                reason,
                rendered_user_prompt,
            } => {
                let prev_err = self
                    .nodes
                    .get(actor_id)
                    .map_or(0, |n| n.episode.consecutive_format_errors);
                let consecutive_format_errors = prev_err.saturating_add(1);
                let exceeded_max_retries =
                    consecutive_format_errors >= TML_NATIVE_BASH_MAX_CONSECUTIVE_FORMAT_ERRORS;
                let _outcome_tag = TmlBashTurnOutcome::FormatErrorRetry {
                    reason,
                    rendered_user_prompt: rendered_user_prompt.clone(),
                    consecutive_format_errors,
                    exceeded_max_retries,
                };

                let retry_bpe =
                    encode_plain_internal(self.bpe_encoder.as_ref(), &rendered_user_prompt)?;
                let obs_tokens =
                    FramedWireTokens::frame_role_text(ExoRoleEnvelope::User, &retry_bpe);
                let obs_bank = CartridgeBank::Base;
                let tool_outcome = ExoToolOutcome::ModelError {
                    channel: ExoChannel::Bash,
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
                    portia_core::exo::ExoTurnTerminationKind::PayloadTruncated
                } else {
                    portia_core::exo::ExoTurnTerminationKind::MalformedPayload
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
            TmlBashTurnParse::SingleBashCall { command } => {
                let call_val = ExoToolCall::Bash(crate::types::BashRequest {
                    cmd: command.clone(),
                    timeout_ms: None,
                });
                self.sandbox.select_actor(actor_id.actor_id())?;
                let raw_res = portia_sandbox::combinators::exec_raw_merged_bash_at_turn(
                    &mut self.sandbox,
                    &command,
                    &TML_NATIVE_BASH_ENV_VARS,
                    TML_NATIVE_BASH_DEFAULT_TIMEOUT_MS,
                )
                .await?;

                let (returncode, merged_output, exc_info, mutated, nonempty_vs_base, touched) =
                    match raw_res {
                        Ok(obs) => (
                            obs.returncode,
                            obs.merged_output,
                            obs.exception_info,
                            obs.tracked_tree_mutated,
                            obs.tracked_diff_nonempty_vs_base,
                            obs.touched_paths,
                        ),
                        Err(guest_err) => {
                            let digest = self.sandbox.tracked_tree_digest().await?;
                            (
                                -1,
                                String::new(),
                                Some(guest_err.to_string()),
                                false,
                                digest.non_empty_vs_base,
                                Vec::new(),
                            )
                        }
                    };

                let termination = if thinking_budget_forced {
                    portia_core::exo::ExoTurnTerminationKind::ThinkingBudgetForced
                } else {
                    portia_core::exo::ExoTurnTerminationKind::Clean
                };

                let typed_outcome = if let Some(submission) =
                    check_tml_native_bash_submission(returncode, &merged_output)
                {
                    TmlBashTurnOutcome::SubmittedFinalOutput { submission }
                } else {
                    let observation_json = format_tml_native_bash_observation_json(
                        returncode,
                        &merged_output,
                        exc_info.as_deref(),
                    );
                    TmlBashTurnOutcome::ExecutedCommand {
                        returncode,
                        observation_json,
                        route_to_tool_obs_error: returncode != 0,
                    }
                };

                match typed_outcome {
                    TmlBashTurnOutcome::SubmittedFinalOutput { submission } => {
                        let digest = self.sandbox.tracked_tree_digest().await?;
                        let observation_json =
                            format_tml_native_bash_observation_json(0, &merged_output, None);
                        let bash_bpe =
                            encode_plain_internal(self.bpe_encoder.as_ref(), "bash")?;
                        let body_bpe =
                            encode_plain_internal(self.bpe_encoder.as_ref(), &observation_json)?;
                        let obs_tokens =
                            FramedWireTokens::frame_named_tool_obs(&bash_bpe, &body_bpe);
                        let obs_bank =
                            CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs);
                        let tool_outcome = ExoToolOutcome::Ok {
                            channel: ExoChannel::Bash,
                            rendered_wire_body: observation_json.clone(),
                            exit_code: Some(0),
                            tracked_tree_mutated: mutated,
                            tracked_diff_nonempty_vs_base: nonempty_vs_base,
                            verification_passed: true,
                            touched_paths: touched.clone(),
                        };
                        let rec = build_tml_turn_record(
                            turn_id,
                            pre_snap,
                            post_snap,
                            completed,
                            raw_deflated_intervention,
                            Some(call_val.clone()),
                            tool_outcome.clone(),
                            observation_json,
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
                            summary: submission.clone(),
                            changed_paths: touched.clone(),
                            jj_commit_id: digest.jj_commit_id,
                        };
                        let resp = RespondRequest {
                            summary: submission,
                            changed_paths: touched,
                        };
                        Ok(TmlNativeBashDispatched {
                            scheduler_turn_outcome: ActorTurnOutcome::Responded {
                                actor: actor_id.clone(),
                                response: resp,
                            },
                            termination,
                            parsed_call_opt: Some(call_val),
                            tool_outcome,
                            splice_for_tape: None,
                            obs_tokens_for_tape: None,
                        })
                    }
                    TmlBashTurnOutcome::ExecutedCommand {
                        returncode: rc,
                        observation_json,
                        route_to_tool_obs_error,
                    } => {
                        let bash_bpe =
                            encode_plain_internal(self.bpe_encoder.as_ref(), "bash")?;
                        let body_bpe =
                            encode_plain_internal(self.bpe_encoder.as_ref(), &observation_json)?;
                        let obs_tokens =
                            FramedWireTokens::frame_named_tool_obs(&bash_bpe, &body_bpe);
                        let obs_bank = if route_to_tool_obs_error {
                            CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObsError)
                        } else {
                            CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs)
                        };
                        let tool_outcome = ExoToolOutcome::Ok {
                            channel: ExoChannel::Bash,
                            rendered_wire_body: observation_json.clone(),
                            exit_code: Some(rc),
                            tracked_tree_mutated: mutated,
                            tracked_diff_nonempty_vs_base: nonempty_vs_base,
                            verification_passed: false,
                            touched_paths: touched,
                        };
                        let rec = build_tml_turn_record(
                            turn_id,
                            pre_snap,
                            post_snap,
                            completed,
                            raw_deflated_intervention,
                            Some(call_val.clone()),
                            tool_outcome.clone(),
                            observation_json.clone(),
                            obs_tokens.clone(),
                            obs_bank,
                        )?;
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

                        let fallback_wire = format!(
                            "<|message_tool|>bash<|content_text|>{observation_json}<|end_message|>"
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

                        Ok(TmlNativeBashDispatched {
                            scheduler_turn_outcome: ActorTurnOutcome::Continued {
                                actor: actor_id.clone(),
                            },
                            termination,
                            parsed_call_opt: Some(call_val),
                            tool_outcome,
                            splice_for_tape: None,
                            obs_tokens_for_tape: Some(obs_tokens.as_slice().to_vec()),
                        })
                    }
                    TmlBashTurnOutcome::FormatErrorRetry { .. } => {
                        unreachable!("SingleBashCall produces only ExecutedCommand or SubmittedFinalOutput")
                    }
                }
            }
        }
    }
}
