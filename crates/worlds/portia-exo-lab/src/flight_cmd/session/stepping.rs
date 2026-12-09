use super::*;

/// Reconstruct the selected cold slot up to the supplied DOM boundary.
pub fn prefill_context_tree_spans<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    tree: &ContextTree,
) -> Result<usize, GymError> {
    Ok(portia_exo::scheduler::engine::cold_replay_context_tree_on_selected_slot(worker, tree)?)
}

fn reconstruct_pre_turn_episode_state_from_node(
    base_initial: &ExoEpisodeState,
    actor_episode: &ExoEpisodeState,
    target_turn: TurnId,
    effort: TmlReasoningEffort,
    resource_profile: &RunResourceProfile,
) -> ExoEpisodeState {
    let mut pre_tree = actor_episode.context_tree.clone();
    pre_tree.children.retain(|c| match &c.label {
        ContextNode::TurnRecord(tr) => tr.turn_id.0 < target_turn.0,
        ContextNode::RootSession
        | ContextNode::Byte0System { .. }
        | ContextNode::UserGoal { .. }
        | ContextNode::FoldedSection { .. }
        | ContextNode::PinnedFileExcerpt { .. } => true,
    });

    let mut ep = base_initial.epistemic.clone();
    ep.role_stance = actor_episode.epistemic.role_stance;
    ep.has_writable_paths = actor_episode.epistemic.has_writable_paths;
    let mut sealed = 0u32;
    let mut collapsible = 0u32;
    for child in &pre_tree.children {
        if let ContextNode::TurnRecord(tr) = &child.label {
            if matches!(tr.call, Some(ExoToolCall::Commit(_))) && tr.outcome.is_ok() {
                sealed = sealed.saturating_add(1);
            }
            if matches!(tr.call, Some(ExoToolCall::Fold(_))) && tr.outcome.is_ok() {
                collapsible = 0;
            } else {
                collapsible = collapsible.saturating_add(1);
            }
            let ev =
                outcome_to_transition_event(tr.call.as_ref(), &tr.outcome, sealed, collapsible);
            if let Ok(next_ep) = advance(ep.clone(), &ev) {
                ep = next_ep;
            }
        }
    }

    let mut state = ExoEpisodeState::new(ep, pre_tree);
    state.effort = effort;
    state.wire_profile = actor_episode.wire_profile;
    state.sampling.clone_from(&actor_episode.sampling);
    state.sampling_seed_source.clone_from(&actor_episode.sampling_seed_source);
    state.apply_resource_profile(resource_profile);
    state
        .clause_token_spans
        .clone_from(&actor_episode.clause_token_spans);
    state
}

/// Result of stepping an [`ActorScheduler`] under a [`FlightBreakpointPolicy`].
#[derive(Debug, Clone)]
pub struct SteppedFlightSlice {
    pub receipt: SchedulerRunReceipt,
    pub pause_reason: FlightPauseReason,
    pub newly_recorded_checkpoints: Vec<FlightTurnCheckpoint>,
}

/// Single canonical turn-stepping loop shared by `FlightSession` and `portia-lab gym` (`SingleTree`):
/// steps `scheduler`, streams every turn immediately into `GymTraceDeck` (`turns_stream.jsonl` +
/// `trace.sqlite`) AND optional live `D1` `bundle_dir`, records surgical `FlightTurnCheckpoint`s
/// (with `pre_turn_episode_state` and `emitted_tokens` on **every** turn!), and yields cleanly on
/// the first tripped [`FlightBreakpointPolicy`] trigger or `step_limit`.
#[allow(clippy::too_many_arguments)]
pub async fn step_scheduler_with_flight_policy<P, W>(
    scheduler: &mut ActorScheduler<P>,
    worker: &mut W,
    episode_id: &str,
    task_id: &str,
    arm: D1ExperimentArm,
    policy: &FlightBreakpointPolicy,
    step_limit: Option<u32>,
    deadline: Option<tokio::time::Instant>,
    trace_deck: Option<&GymTraceDeck>,
    live_bundle_dir: Option<&Path>,
) -> Result<SteppedFlightSlice, GymError>
where
    P: GuestExecPort,
    W: WorkerTransport + ?Sized,
{
    step_scheduler_with_flight_policy_and_history(
        scheduler,
        worker,
        episode_id,
        task_id,
        arm,
        policy,
        step_limit,
        deadline,
        trace_deck,
        live_bundle_dir,
        &[],
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn step_scheduler_with_flight_policy_and_history<P, W>(
    scheduler: &mut ActorScheduler<P>,
    worker: &mut W,
    episode_id: &str,
    task_id: &str,
    arm: D1ExperimentArm,
    policy: &FlightBreakpointPolicy,
    step_limit: Option<u32>,
    deadline: Option<tokio::time::Instant>,
    trace_deck: Option<&GymTraceDeck>,
    live_bundle_dir: Option<&Path>,
    prior_turn_history: &[ActorTurnStreamRecord],
) -> Result<SteppedFlightSlice, GymError>
where
    P: GuestExecPort,
    W: WorkerTransport + ?Sized,
{
    execute_flight_slice(
        scheduler,
        worker,
        episode_id,
        task_id,
        arm,
        policy,
        step_limit,
        deadline,
        trace_deck,
        live_bundle_dir,
        prior_turn_history,
        |_, _| Ok(()),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn execute_flight_slice<P, W, F>(
    scheduler: &mut ActorScheduler<P>,
    worker: &mut W,
    episode_id: &str,
    task_id: &str,
    arm: D1ExperimentArm,
    policy: &FlightBreakpointPolicy,
    step_limit: Option<u32>,
    deadline: Option<tokio::time::Instant>,
    trace_deck: Option<&GymTraceDeck>,
    live_bundle_dir: Option<&Path>,
    prior_turn_history: &[ActorTurnStreamRecord],
    mut on_turn_committed: F,
) -> Result<SteppedFlightSlice, GymError>
where
    P: GuestExecPort,
    W: WorkerTransport + ?Sized,
    F: FnMut(&ActorScheduler<P>, &[FlightTurnCheckpoint]) -> Result<(), GymError>,
{
    let ceiling = scheduler
        .config()
        .max_total_turns
        .min(policy.catastrophe_max_turns.max(1));
    let mut executed_in_slice = 0u32;
    let mut checkpoints = Vec::new();
    let mut aborted_attempts = Vec::new();
    let mut pause_reason: Option<FlightPauseReason> = None;

    let initial_root_template = scheduler
        .node(&ActorNodeId::root())
        .map(|n| n.episode.clone());

    while !scheduler.is_root_terminal() && scheduler.total_turns_executed() < ceiling {
        if let Some(limit) = step_limit {
            if executed_in_slice >= limit {
                pause_reason = Some(FlightPauseReason::StepSliceCompleted {
                    executed_steps: executed_in_slice,
                });
                break;
            }
        }
        if let Some(dl) = deadline {
            if tokio::time::Instant::now() >= dl {
                pause_reason = Some(FlightPauseReason::TurnCeilingReached {
                    global_step: GlobalStep::new(scheduler.total_turns_executed()),
                    ceiling,
                });
                break;
            }
        }

        let prev_len = scheduler.turn_records().len();
        let is_deadline_cancel = |err: &portia_exo::SchedulerError, dl: tokio::time::Instant| -> bool {
            if tokio::time::Instant::now() + std::time::Duration::from_secs(10) < dl {
                return false;
            }
            let msg = err.to_string();
            msg.contains("HTTP worker request cancelled") || msg.contains("timed out")
        };
        let progress: Result<bool, portia_exo::SchedulerError> = async { Ok(match deadline {
            Some(dl) => {
                let rem = dl.saturating_duration_since(tokio::time::Instant::now());
                if rem.is_zero() {
                    false
                } else {
                    let batched = match tokio::time::timeout(
                        rem,
                        scheduler.step_runnable_siblings_batched(worker),
                    )
                    .await
                    {
                        Ok(Ok(v)) => v,
                        Ok(Err(err)) if is_deadline_cancel(&err, dl) => Vec::new(),
                        Ok(Err(err)) => return Err(err),
                        Err(_) => Vec::new(),
                    };
                    if !batched.is_empty() {
                        true
                    } else {
                        let rem2 = dl.saturating_duration_since(tokio::time::Instant::now());
                        if rem2.is_zero() {
                            false
                        } else {
                            match tokio::time::timeout(rem2, scheduler.step_next_turn(worker)).await
                            {
                                Ok(Ok(opt)) => opt.is_some(),
                                Ok(Err(err)) if is_deadline_cancel(&err, dl) => false,
                                Ok(Err(err)) => return Err(err),
                                Err(_) => false,
                            }
                        }
                    }
                }
            }
            None => {
                let batched = scheduler.step_runnable_siblings_batched(worker).await?;
                if !batched.is_empty() {
                    true
                } else {
                    scheduler.step_next_turn(worker).await?.is_some()
                }
            }
        }) }.await;

        let all_turns = scheduler.turn_records();
        if all_turns.len() > prev_len {
            let prev_ckpt_len = checkpoints.len();
            let snap_receipt = scheduler.run_receipt()?;
            for idx in prev_len..all_turns.len() {
                let rec = &all_turns[idx];
                executed_in_slice = executed_in_slice.saturating_add(1);
                if let Some(deck) = trace_deck {
                    deck.record_turn(episode_id, rec).await?;
                }

                let actor_node_id = ActorNodeId(rec.actor_id.clone());
                let actor_node_opt = scheduler.node(&actor_node_id);
                let turn_node_opt = actor_node_opt.and_then(|n| {
                    n.episode.context_tree.children.iter().rev().find_map(|c| {
                        if let ContextNode::TurnRecord(tr) = &c.label {
                            (tr.turn_id == rec.turn_id).then_some(tr.as_ref())
                        } else {
                            None
                        }
                    })
                });

                let slot = scheduler.config().resolve_actor_kv_slot(&actor_node_id);
                let pre_snap = turn_node_opt
                    .and_then(|tr| tr.pre_turn_snapshot.clone())
                    .or_else(|| Some(SnapshotId::new(format!("{slot}_pre_t{}", rec.turn_id.0))));
                let post_snap = turn_node_opt.and_then(|tr| tr.post_turn_snapshot.clone());

                let is_latest = idx + 1 == all_turns.len();
                let emitted_tokens = turn_node_opt
                    .map(|tr| tr.action_tokens.as_slice().to_vec())
                    .filter(|v| !v.is_empty())
                    .unwrap_or_else(|| {
                        if is_latest {
                            snap_receipt.last_turn_tokens.clone()
                        } else {
                            Vec::new()
                        }
                    });

                let pre_turn_episode_state =
                    if is_latest && snap_receipt.last_turn_pre_state.is_some() {
                        snap_receipt.last_turn_pre_state.clone()
                    } else if let (Some(actor_node), Some(init_tmpl)) =
                        (actor_node_opt, initial_root_template.as_ref())
                    {
                        Some(reconstruct_pre_turn_episode_state_from_node(
                            init_tmpl,
                            &actor_node.episode,
                            rec.turn_id,
                            actor_node.episode.effort,
                            &scheduler.config().resource_profile,
                        ))
                    } else {
                        snap_receipt.last_turn_pre_state.clone()
                    };

                let prefix_token_ids_sha256 = pre_turn_episode_state.as_ref().map(|ep| {
                    use sha2::{Digest, Sha256};
                    let ids: Vec<_> = flatten_token_tape(&ep.context_tree)
                        .spans.iter().flat_map(|span| span.token_ids.iter().copied()).collect();
                    serde_json::to_vec(&ids).map(|bytes| hex::encode(Sha256::digest(bytes)))
                }).transpose()?;
                checkpoints.push(FlightTurnCheckpoint {
                    prefix_token_ids_sha256,
                    global_step: GlobalStep::new(rec.global_step),
                    turn_id: rec.turn_id,
                    actor_id: rec.actor_id.as_str().to_string(),
                    role_stance: rec.role_stance,
                    channel: rec.channel,
                    turn_origin: rec.turn_origin,
                    pre_turn_jj_op_id: RecordedVcsCoordinate::from_raw(&rec.pre_turn_jj_op_id),
                    post_turn_jj_op_id: RecordedVcsCoordinate::from_raw(&rec.jj_op_id),
                    post_turn_jj_commit_id: RecordedVcsCoordinate::from_raw(&rec.jj_commit_id),
                    pre_turn_snapshot_id: pre_snap,
                    post_turn_snapshot_id: post_snap,
                    pre_turn_episode_state,
                    emitted_tokens,
                });

                if pause_reason.is_none() {
                    if prior_turn_history.is_empty() {
                        pause_reason = evaluate_turn_breakpoint(policy, &all_turns[..idx], rec);
                    } else {
                        let mut full_hist = Vec::with_capacity(prior_turn_history.len() + idx);
                        full_hist.extend_from_slice(prior_turn_history);
                        full_hist.extend_from_slice(&all_turns[..idx]);
                        pause_reason = evaluate_turn_breakpoint(policy, &full_hist, rec);
                    }
                }
            }

            if let Some(b_dir) = live_bundle_dir {
                let default_kinds = scheduler
                    .config()
                    .wire_profile
                    .default_capture_anchor_kinds();
                if prior_turn_history.is_empty() {
                    let _ = write_episode_anchors_parquet(
                        b_dir,
                        episode_id,
                        task_id,
                        arm,
                        default_kinds,
                        scheduler.turn_records(),
                        None,
                    )?;
                } else {
                    let mut combined =
                        Vec::with_capacity(prior_turn_history.len() + all_turns.len());
                    combined.extend_from_slice(prior_turn_history);
                    combined.extend_from_slice(all_turns);
                    let _ = write_episode_anchors_parquet(
                        b_dir,
                        episode_id,
                        task_id,
                        arm,
                        default_kinds,
                        &combined,
                        None,
                    )?;
                }
            }

            on_turn_committed(scheduler, &checkpoints[prev_ckpt_len..])?;
        }

        let step_progressed = match progress {
            Ok(progressed) => progressed,
            Err(portia_exo::SchedulerError::ThinkingBudgetAborted { attempt, additional_attempts }) => {
                pause_reason = Some(FlightPauseReason::ThinkingBudgetAborted {
                    global_step: GlobalStep::new(attempt.global_step),
                });
                aborted_attempts.push(*attempt);
                aborted_attempts.extend(additional_attempts);
                if let Some(deck) = trace_deck {
                    for aborted in &aborted_attempts {
                        deck.record_abort(episode_id, aborted).await?;
                    }
                }
                break;
            }
            Err(err) => return Err(err.into()),
        };
        if pause_reason.is_some() || !step_progressed {
            break;
        }
    }

    let mut receipt = scheduler.run_receipt()?;
    receipt.aborted_attempts = aborted_attempts;
    let resolved_reason = pause_reason.unwrap_or_else(|| {
        if scheduler.is_root_terminal() {
            FlightPauseReason::RootCompleted {
                global_step: GlobalStep::new(receipt.total_turns_executed),
            }
        } else {
            FlightPauseReason::TurnCeilingReached {
                global_step: GlobalStep::new(receipt.total_turns_executed),
                ceiling,
            }
        }
    });

    Ok(SteppedFlightSlice {
        receipt,
        pause_reason: resolved_reason,
        newly_recorded_checkpoints: checkpoints,
    })
}

/// Warm non-destructive `flight resume` stepping directly via [`JjSandbox::restore_checkpoints`] +
/// [`ActorScheduler::resume_persisted_root`] + [`step_scheduler_with_flight_policy`] (`SingleTree`:
/// `0` synthetic `## Prior Flight Turns` prompt stuffing, stable `kv_slot_prefix`, continuous
/// `GlobalStep` & `TurnId`, and `100%` pre-resume `ContextTree` + `turn_records` preservation).
pub async fn resume_root_episode_slice<P, W>(
    state: &mut FlightSessionState,
    sandbox: JjSandbox<P>,
    worker: &mut W,
    bpe_encoder: Arc<dyn PlainBpeEncoder>,
    step_limit: Option<u32>,
    warm_kv_already_live: bool,
) -> Result<(JjSandbox<P>, bool), GymError>
where
    P: GuestExecPort,
    W: WorkerTransport + ?Sized,
{
    let mut session = FlightSession::resume(
        state.clone(),
        sandbox,
        worker,
        bpe_encoder,
        warm_kv_already_live,
    )
    .await?;
    session.step_until_pause(worker, step_limit).await?;
    let root_terminal = session.scheduler.is_root_terminal();
    *state = session.state;
    Ok((session.scheduler.into_sandbox(), root_terminal))
}

/// Surgical single-turn actuation (`portia-lab flight inject-turn`) routed directly through the
/// single `FlightSession::resume` + `ActorScheduler::stage_guided_turn` + `step_until_pause(Some(1))`
/// coalgebraic trunk (`0` parallel execution loops).
pub async fn inject_episode_turn<P, W>(
    state: &mut FlightSessionState,
    sandbox: JjSandbox<P>,
    worker: &mut W,
    bpe_encoder: Arc<dyn PlainBpeEncoder>,
    target_actor: Option<&portia_exo::ActorId>,
    mode: portia_core::exo::ExoGuidedTurnMode,
    warm_kv_already_live: bool,
) -> Result<(JjSandbox<P>, bool), GymError>
where
    P: GuestExecPort,
    W: WorkerTransport + ?Sized,
{
    let _ = state.preflight_guided_turn(target_actor, &mode, bpe_encoder.as_ref())?;
    let _ = write_pre_hint_specimen_bookmark(
        state,
        target_actor,
        &mode,
        Some(bpe_encoder.as_ref()),
    )?;
    let mut session = FlightSession::resume(
        state.clone(),
        sandbox,
        worker,
        bpe_encoder,
        warm_kv_already_live,
    )
    .await?;
    let target_node = target_actor.cloned().map(ActorNodeId);
    let _ = session
        .scheduler
        .stage_guided_turn(target_node.as_ref(), mode)?;
    session.step_until_pause(worker, Some(1)).await?;
    let root_terminal = session.scheduler.is_root_terminal();
    *state = session.state;
    Ok((session.scheduler.into_sandbox(), root_terminal))
}
