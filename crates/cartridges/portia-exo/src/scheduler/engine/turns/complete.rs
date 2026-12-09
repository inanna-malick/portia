use super::dispatch::{DispatchedTool, ToolTurn};
use super::*;
use portia_core::exo::lab_bridge::{CaptureCartridgeSource, D1CaptureProvenance};

impl<P: GuestExecPort> ActorScheduler<P> {
    pub(in crate::scheduler::engine) async fn finish_actor_turn_output<
        W: WorkerTransport + ?Sized,
    >(
        &mut self,
        worker: &mut W,
        prepared: PreparedActorTurn,
        raw_span_out: ExoIsaTurnOutput,
    ) -> Result<ActorTurnOutcome, SchedulerError> {
        let PreparedActorTurn {
            actor_id,
            parent_actor_id,
            kv_slot,
            turn_idx_u32,
            role_stance,
            pre_turn_episode_state,
            pre_digest_op_id,
            pre_digest_commit_id,
            pre_snap,
            post_snap,
            turn_spec,
        } = prepared;

        let turn_id = TurnId(turn_idx_u32);
        let rng_seed = raw_span_out
            .effective_seed
            .or(turn_spec.sampling.seed)
            .unwrap_or(self.base_seed);
        let provenance = worker.provenance();
        let source = CaptureCartridgeSource::from_worker(
            provenance.cartridge_path.map(Into::into),
            provenance.cartridge_sha256,
            provenance.cartridge_mounted,
        )
        .map_err(HarnessInternalError::CoreProtocol)?;
        let turn_origin = match &turn_spec.turn_actuation {
            Some(act) => act.turn_origin(),
            None => {
                if raw_span_out.deflated_intervention.is_some()
                    || raw_span_out.discovery_arm.is_some()
                {
                    portia_core::exo::ExoTurnOrigin::DeflatedSibling
                } else {
                    raw_span_out.turn_origin
                }
            }
        };
        let capture_provenance = D1CaptureProvenance::new(
            turn_spec.effort,
            portia_core::exo::ExoSamplingParams {
                seed: Some(rng_seed),
                ..turn_spec.sampling.clone()
            },
            source,
        )
        .map_err(HarnessInternalError::CoreProtocol)?
        .with_turn_origin(turn_origin);
        let deflation_spec_sha16 = raw_span_out
            .deflated_intervention
            .as_ref()
            .and_then(|iv| {
                (!iv.lane_basis_vectors.is_empty())
                    .then(|| iv.lane_basis_sha256.chars().take(16).collect::<String>())
            })
            .or_else(|| {
                turn_spec
                    .visit41_deflator
                    .as_ref()
                    .and_then(|d| d.spec_sha16.clone())
            });
        let visit41_anchor_id = raw_span_out.visit41_anchor_id;
        let v41_whitened_max_lag4_cos = raw_span_out.v41_whitened_max_lag4_cos;
        let l23_clause_attn_mass = raw_span_out.l23_clause_attn_mass.clone();
        let opcode_logits_13 = raw_span_out.opcode_logits_13.clone();
        let anchor_telemetry = ExoTurnAnchorTelemetry::from_turn_output(&raw_span_out);
        let raw_deflated_intervention = raw_span_out.deflated_intervention.clone();
        let raw_thinking_truncated = raw_span_out.thinking_truncated;
        let raw_seq_len_after = raw_span_out.seq_len_after;
        let raw_span_out_for_tape = raw_span_out.clone();

        let completed = InklingExoIsaProtocol::finalize_span_output(
            &worker.bank_resolution_policy(),
            &turn_spec,
            raw_span_out,
        )
        .map_err(HarnessInternalError::CoreProtocol)?;

        let pre_posture = pre_turn_episode_state.epistemic.posture;
        self.last_turn_pre_state = Some(pre_turn_episode_state);
        self.last_turn_tokens = completed
            .spans
            .iter()
            .flat_map(|s| s.token_ids.iter().copied())
            .collect();

        let bank_spans = build_pen_span_windows(&completed.spans);
        let channel = completed.mode;
        let raw_payload = completed.action.raw_payload.clone();
        let payload_truncated = completed.action.payload_truncated;

        let legal_now = {
            let Some(node) = self.nodes.get(&actor_id) else {
                return Err(SchedulerError::UnknownActor { actor: actor_id });
            };
            crate::automaton::legal_channels_for_profile(
                &node.episode.epistemic,
                turn_spec.wire_profile,
            )
        };
        let thinking_budget_forced = completed
            .spans
            .iter()
            .any(|span| span.thinking_budget_forced);

        let existing_tokens_before_append = self.nodes.get(&actor_id).map_or(0, |n| {
            flatten_token_tape(&n.episode.context_tree).total_tokens
        });
        let kv_seq_len = if raw_seq_len_after > 0 {
            raw_seq_len_after
        } else {
            existing_tokens_before_append + self.last_turn_tokens.len()
        };

        let (
            scheduler_turn_outcome,
            defer_parent_integration,
            defer_child_escalation,
            splice_for_tape,
            replay_for_tape,
            parsed_call_opt,
            tool_outcome,
            termination,
            obs_tokens_for_tape,
        ) = if turn_spec.wire_profile == portia_core::exo::ExoWireProfile::TmlNativeBash {
            let tml_disp = self
                .dispatch_and_record_tml_native_bash_turn(
                    worker,
                    &actor_id,
                    &kv_slot,
                    turn_id,
                    pre_snap,
                    post_snap,
                    &completed,
                    raw_deflated_intervention,
                    payload_truncated,
                    thinking_budget_forced,
                )
                .await?;
            (
                tml_disp.scheduler_turn_outcome,
                None,
                None,
                None,
                None,
                tml_disp.parsed_call_opt,
                tml_disp.tool_outcome,
                tml_disp.termination,
                tml_disp.obs_tokens_for_tape,
            )
        } else if turn_spec.wire_profile == portia_core::exo::ExoWireProfile::TmlNativeTools {
            let tml_disp = self
                .dispatch_and_record_tml_native_tools_turn(
                    worker,
                    &actor_id,
                    &kv_slot,
                    turn_id,
                    pre_snap,
                    post_snap,
                    &completed,
                    &legal_now,
                    raw_deflated_intervention,
                    payload_truncated,
                    thinking_budget_forced,
                )
                .await?;
            (
                tml_disp.scheduler_turn_outcome,
                None,
                None,
                tml_disp.splice_for_tape,
                None,
                tml_disp.parsed_call_opt,
                tml_disp.tool_outcome,
                tml_disp.termination,
                tml_disp.obs_tokens_for_tape,
            )
        } else {
            let branch_max_payload = turn_spec
                .branches
                .iter()
                .find(|b| b.channel == channel)
                .map(|b| b.max_payload_tokens)
                .unwrap_or(DEFAULT_MAX_TOOL_PAYLOAD_TOKENS);

            let parsed_res = if !legal_now.contains(channel) {
                Err(ModelVisibleToolError::IllegalToolCall {
                    tool: channel.as_str().to_string(),
                    detail: "channel is epistemically sealed in current state".to_string(),
                })
            } else if payload_truncated {
                Err(ModelVisibleToolError::PayloadTruncated {
                    channel: channel.as_str().to_string(),
                    max_tokens: branch_max_payload,
                })
            } else {
                parse_channel_payload(turn_spec.wire_profile, channel, &raw_payload)
            };

            let termination = if payload_truncated {
                portia_core::exo::ExoTurnTerminationKind::PayloadTruncated
            } else if parsed_res.is_err() {
                portia_core::exo::ExoTurnTerminationKind::MalformedPayload
            } else if thinking_budget_forced {
                portia_core::exo::ExoTurnTerminationKind::ThinkingBudgetForced
            } else {
                portia_core::exo::ExoTurnTerminationKind::Clean
            };

            // ADR-02: snapshot primary `/app` digest before mutating child tool calls so we verify
            // out-of-tree sibling isolation at `H = 0`.
            let root_digest_before_child = if actor_id != self.root_id
                && matches!(
                    channel,
                    ExoChannel::Edit
                        | ExoChannel::Bash
                        | ExoChannel::Python
                        | ExoChannel::Commit
                        | ExoChannel::Rewind
                ) {
                Some(
                    self.sandbox
                        .actor_tracked_tree_digest(self.root_id.actor_id())
                        .await?,
                )
            } else {
                None
            };
            let DispatchedTool {
                scheduler_turn_outcome,
                defer_parent_integration,
                defer_child_escalation,
                should_prefill_obs,
                append_turn_record,
                splice_for_tape,
                replay_for_tape,
                parsed_call_opt,
                mut tool_outcome,
            } = self
                .dispatch_tool(
                    worker,
                    ToolTurn {
                        actor_id: &actor_id,
                        kv_slot: &kv_slot,
                        turn_id,
                        pre_snap: &pre_snap,
                        completed: &completed,
                        pre_posture,
                    },
                    parsed_res,
                )
                .await?;
            if let Some(root_before) = root_digest_before_child {
                let root_after = self
                    .sandbox
                    .actor_tracked_tree_digest(self.root_id.actor_id())
                    .await?;
                if root_after.diff_sha256 != root_before.diff_sha256
                    || root_after.jj_commit_id != root_before.jj_commit_id
                {
                    return Err(SchedulerError::Harness(HarnessInternalError::JjFailure {
                        op: Cow::Borrowed("adr02_root_isolation_invariant"),
                        detail: format!(
                            "child `{actor_id}` turn `{turn_id}` (`{channel}`) mutated primary root workspace ({} -> {})",
                            root_before.jj_commit_id, root_after.jj_commit_id
                        ),
                    }));
                }
            }

            let mut built_obs_tokens: Option<FramedWireTokens> = None;
            if append_turn_record {
                if should_prefill_obs {
                    self.maybe_inject_soft_high_water_warning(
                        &actor_id,
                        &completed,
                        &mut tool_outcome,
                    );
                }
                if let Some(node) = self.nodes.get_mut(&actor_id) {
                    let rec = build_turn_record_for_completed(
                        turn_id,
                        kv_seq_len,
                        pre_snap,
                        post_snap,
                        &completed,
                        raw_deflated_intervention,
                        parsed_call_opt.clone(),
                        tool_outcome.clone(),
                        self.bpe_encoder.as_ref(),
                    )?;
                    built_obs_tokens = Some(rec.obs_tokens.clone());
                    node.episode.context_tree.children.push(RoseTree {
                        label: ContextNode::TurnRecord(Box::new(rec)),
                        children: Vec::new(),
                    });
                }
            }

            let mut obs_tokens_for_tape: Option<Vec<u32>> = None;
            if should_prefill_obs {
                let obs_tokens = match built_obs_tokens {
                    Some(toks) => toks,
                    None => {
                        let body = tool_outcome.format_plate24b_payload(turn_id, kv_seq_len);
                        let bpe = encode_plain_internal(self.bpe_encoder.as_ref(), &body)?;
                        let tool_name_bpe = encode_plain_internal(
                            self.bpe_encoder.as_ref(),
                            tool_outcome.channel().as_str(),
                        )?;
                        match &tool_outcome {
                            ExoToolOutcome::Ok { .. } => {
                                FramedWireTokens::frame_named_tool_obs(&tool_name_bpe, &bpe)
                            }
                            ExoToolOutcome::ModelError { .. } => {
                                FramedWireTokens::frame_named_tool_error(&tool_name_bpe, &bpe)
                            }
                        }
                    }
                };
                obs_tokens_for_tape = Some(obs_tokens.as_slice().to_vec());
                Self::prefill_tool_observation_on_slot(
                    worker,
                    &kv_slot,
                    turn_id,
                    kv_seq_len,
                    &obs_tokens,
                    &tool_outcome,
                )?;
            }

            (
                scheduler_turn_outcome,
                defer_parent_integration,
                defer_child_escalation,
                splice_for_tape,
                replay_for_tape,
                parsed_call_opt,
                tool_outcome,
                termination,
                obs_tokens_for_tape,
            )
        };

        // Advance actor's pure coalgebra state + closed-loop L23 / Visit-41 telemetry + ReplayTape!
        self.sandbox.select_actor(actor_id.actor_id())?;
        let sealed_checkpoints = self.sandbox.rewindable_checkpoints_count();
        let rut_cos_threshold = self
            .config
            .resource_profile
            .breakpoints
            .rut_v41_cos_threshold;

        let (posture_after, consecutive_failures_after, detected_clause_drop) = {
            let Some(node) = self.nodes.get_mut(&actor_id) else {
                return Err(SchedulerError::UnknownActor { actor: actor_id });
            };
            let collapsible = count_turn_records_in_tree(&node.episode.context_tree);
            let event = crate::automaton::outcome_to_transition_event(
                parsed_call_opt.as_ref(),
                &tool_outcome,
                sealed_checkpoints,
                collapsible,
            );
            node.episode.epistemic = crate::automaton::advance_for_profile(
                node.episode.epistemic.clone(),
                turn_spec.wire_profile,
                &event,
            )?;
            let next_posture = node.episode.epistemic.posture;
            node.episode.update_uncommitted_dirty_state(
                parsed_call_opt.as_ref(),
                &tool_outcome,
                next_posture,
                Some(&pre_digest_commit_id),
            );

            let newly_neglected = if !l23_clause_attn_mass.is_empty() {
                let neg = detect_neglected_clause_indices(
                    &node.last_l23_clause_attn_mass,
                    &l23_clause_attn_mass,
                );
                node.episode.neglected_clause_indices = neg.clone();
                node.last_l23_clause_attn_mass = l23_clause_attn_mass.clone();
                neg
            } else {
                Vec::new()
            };
            node.episode.last_v41_whitened_max_lag4_cos = v41_whitened_max_lag4_cos;
            node.episode.rut_v41_cos_threshold = rut_cos_threshold;
            node.episode.pending_turn_actuation = None;
            let failures = node.episode.epistemic.consecutive_check_failures;
            (next_posture, failures, newly_neglected)
        };
        self.refresh_actor_epistemic_pressure(&actor_id);

        // Append turn effects to `node.replay_tape` AFTER `refresh_actor_epistemic_pressure` so
        // `ExecActionReply.env_state` carries the exact post-turn epistemic pressure & context tree.
        if let Some(node) = self.nodes.get_mut(&actor_id) {
            node.replay_tape
                .record_generate_span(&turn_spec, raw_span_out_for_tape);
            let mut env_for_tape = node.episode.clone();
            if let Some((ref sp_req, _)) = splice_for_tape {
                env_for_tape.epistemic.pending_kv_splice = Some(sp_req.clone());
            }
            if let Some((ref rp_req, _)) = replay_for_tape {
                env_for_tape.epistemic.pending_snapshot_replay = Some(rp_req.clone());
            }
            node.replay_tape.record_exec_action(
                turn_idx_u32 as usize,
                &completed,
                None,
                ExecActionReply {
                    env_state: env_for_tape,
                    observation: tool_outcome.clone(),
            })?;
            let coalgebra_terminal = if matches!(
                turn_spec.wire_profile,
                portia_core::exo::ExoWireProfile::TmlNativeBash
                    | portia_core::exo::ExoWireProfile::TmlNativeTools
            ) {
                node.episode.tml_bash_terminal
            } else {
                matches!(channel, ExoChannel::Respond | ExoChannel::Escalate)
                    && legal_now.contains(channel)
            };
            if !coalgebra_terminal {
                if let Some((_, sp_rep)) = splice_for_tape {
                    node.replay_tape
                        .0
                        .push(RecordedEffectReply::SpliceKvSlot(sp_rep));
                } else if let Some((_, rp_rep)) = replay_for_tape {
                    node.replay_tape
                        .0
                        .push(RecordedEffectReply::ReplayFromSnapshot(rp_rep));
                } else if let Some(obs_toks) = obs_tokens_for_tape {
                    node.replay_tape
                        .0
                        .push(RecordedEffectReply::Prefill(PrefillReply {
                            qwen_thinking_tokens: None,
                            model_family: None,
                            token_ids: obs_toks,
                            captured_layers: BTreeMap::new(),
                            captured_sites: BTreeMap::new(),
                        }));
                }
            }
        }

        // Record `FlightBreakpointPolicy` triggers observed during this turn!
        let bp = &self.config.resource_profile.breakpoints;
        if bp.break_on_truncated && (raw_thinking_truncated || payload_truncated) {
            self.step_pause_events
                .push(CheckpointPauseReason::Truncated {
                    actor: actor_id.clone(),
                    channel,
                });
        }
        if bp.break_on_clause_drop && !detected_clause_drop.is_empty() {
            self.step_pause_events
                .push(CheckpointPauseReason::ClauseDrop {
                    actor: actor_id.clone(),
                    neglected_clause_indices: detected_clause_drop,
                });
        }
        let v41_crossed = v41_whitened_max_lag4_cos
            .is_some_and(|cos| cos.is_finite() && cos >= bp.rut_v41_cos_threshold);
        if bp.break_on_rut && (consecutive_failures_after >= 2 || v41_crossed) {
            self.step_pause_events.push(CheckpointPauseReason::Rut {
                actor: actor_id.clone(),
                consecutive_check_failures: consecutive_failures_after,
                v41_whitened_max_lag4_cos,
            });
        }
        if bp.break_before_respond
            && pre_posture != WorktreePosture::VerifiedDiff
            && posture_after == WorktreePosture::VerifiedDiff
        {
            self.step_pause_events
                .push(CheckpointPauseReason::BeforeRespond {
                    actor: actor_id.clone(),
                });
        }

        // Bound woken supervisor local turns (`supervisor_awake_budget`) so a supervisor that
        // forgets `msg_subagent` yields back to its active children (auto-resuming any
        // `SuspendedOnParent` children on budget exhaustion so neither side can deadlock).
        if !matches!(
            scheduler_turn_outcome,
            ActorTurnOutcome::RequestedFork { .. } | ActorTurnOutcome::SentSubagentMessages { .. }
        ) {
            let suspended_children: Vec<ActorNodeId> = self
                .nodes
                .get(&actor_id)
                .map(|n| n.active_children.clone())
                .unwrap_or_default()
                .into_iter()
                .filter(|cid| {
                    self.nodes
                        .get(cid)
                        .is_some_and(|c| c.status == ActorRunStatus::SuspendedOnParent)
                })
                .collect();
            let exhausted_awake_budget = if let Some(node) = self.nodes.get_mut(&actor_id) {
                if node.status == ActorRunStatus::Runnable
                    && !node.active_children.is_empty()
                    && node.inbound_mailbox.is_empty()
                {
                    node.supervisor_awake_turn_budget =
                        node.supervisor_awake_turn_budget.saturating_sub(1);
                    node.supervisor_awake_turn_budget == 0
                } else {
                    false
                }
            } else {
                false
            };
            if exhausted_awake_budget {
                if !suspended_children.is_empty() {
                    self.rebase_children_if_parent_advanced(&actor_id).await?;
                    for cid in &suspended_children {
                        if let Some(child_node) = self.nodes.get_mut(cid) {
                            let child_turns = child_node.episode.epistemic.turns_elapsed;
                            child_node
                                .inbound_mailbox
                                .push(SupervisorMailboxMsg::FromParent {
                                    from: actor_id.clone(),
                                    directive: "[supervisor awake turn budget elapsed without msg_subagent; workspace rebased onto latest supervisor state -- continue]".to_string(),
                                    granted_paths: Vec::new(),
                                });
                            child_node.status = ActorRunStatus::Runnable;
                            self.sandbox
                                .advance_actor_rewind_floor(cid.actor_id(), TurnId(child_turns));
                        }
                    }
                }
                if let Some(node) = self.nodes.get_mut(&actor_id) {
                    node.status = ActorRunStatus::WaitingForChildren;
                }
                self.refresh_actor_epistemic_pressure(&actor_id);
            }
        }

        let post_digest = self.sandbox.tracked_tree_digest().await?;
        let global_step = self.total_turns_executed;
        self.total_turns_executed = self.total_turns_executed.saturating_add(1);

        self.turn_records.push(ActorTurnStreamRecord {
            global_step,
            actor_id: actor_id.actor_id().clone(),
            parent_actor_id,
            turn_id,
            role_stance,
            channel,
            bank_spans,
            pre_turn_jj_op_id: pre_digest_op_id,
            jj_op_id: post_digest.jj_op_id,
            jj_commit_id: post_digest.jj_commit_id,
            rng_seed,
            posture_after,
            outcome_ok: tool_outcome.is_ok(),
            thinking_budget_forced,
            turn_origin,
            wire_profile: turn_spec.wire_profile,
            capture_provenance: Some(capture_provenance),
            termination,
            deflation_spec_sha16,
            visit41_anchor_id,
            v41_whitened_max_lag4_cos,
            l23_clause_attn_mass,
            opcode_logits_13,
            anchor_telemetry,
        });

        if let Some(resp_req) = defer_parent_integration {
            self.integrate_completed_child(worker, &actor_id, &resp_req)
                .await?;
        }
        if let Some(esc_req) = defer_child_escalation {
            self.handle_child_escalation(worker, &actor_id, &esc_req)
                .await?;
        }

        // Ensure `sandbox` active actor ends on `root` whenever root is runnable or terminal so
        // callers extracting patches from `sandbox` observe root's integrated workspace directly.
        let _ = self.sandbox.select_actor(self.root_id.actor_id());

        self.unfinished_rewind = None;
        Ok(scheduler_turn_outcome)
    }
}
