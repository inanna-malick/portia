use super::*;

impl<P: GuestExecPort> ActorScheduler<P> {
    pub(in crate::scheduler::engine) fn effective_catastrophe_turn_cap(&self) -> u32 {
        let cat = self
            .config
            .resource_profile
            .breakpoints
            .catastrophe_max_turns;
        if cat == 0 {
            self.config.max_total_turns
        } else {
            self.config.max_total_turns.min(cat)
        }
    }

    fn set_replay_tape_turn_actuation(
        &mut self,
        actor_id: &ActorNodeId,
        actuation: Option<portia_core::exo::ExoTurnActuationWire>,
    ) {
        let updated_exec = if let Some(node) = self.nodes.get_mut(actor_id) {
            node.episode.pending_turn_actuation.clone_from(&actuation);
            if let Some(last_env) =
                node.replay_tape
                    .0
                    .iter_mut()
                    .rev()
                    .find_map(|entry| match entry {
                        RecordedEffectReply::ExecAction { env_state, .. } => Some(env_state),
                        RecordedEffectReply::Prefill(_)
                        | RecordedEffectReply::SqlPrefill { .. }
                        | RecordedEffectReply::SampleToken(_)
                        | RecordedEffectReply::ConsumeToken(_)
                        | RecordedEffectReply::GenerateSpan(_)
                        | RecordedEffectReply::BoundGenerateSpan { .. }
                        | RecordedEffectReply::ReplayFromSnapshot(_)
                        | RecordedEffectReply::SpliceKvSlot(_)
                        | RecordedEffectReply::SuspendedAsk { .. }
                        | RecordedEffectReply::Interrupt(_) => None,
                    })
            {
                last_env.pending_turn_actuation.clone_from(&actuation);
                true
            } else {
                false
            }
        } else {
            false
        };
        if !updated_exec && actor_id == &self.root_id {
            self.initial_root_episode_state.pending_turn_actuation = actuation;
        }
    }

    /// Validate `mode` (`SeededThink` vs `GuidedReplay`) against the target actor's live
    /// `ExoEpistemicState`, `ExoWireProfile` codec/grammar, `MarkdownDoc::GENERATION_LARK`, and
    /// active thinking budget, then stage the verified one-shot actuation onto the single
    /// coalgebraic scheduler trunk (syncing `EpisodeReplayTape` for `< 2 ms` CPU replay parity).
    pub fn stage_guided_turn(
        &mut self,
        target_actor: Option<&ActorNodeId>,
        mode: portia_core::exo::ExoGuidedTurnMode,
    ) -> Result<(ActorNodeId, crate::automaton::VerifiedExoTurnActuation), SchedulerError> {
        require_finished_rewind(&self.unfinished_rewind)?;
        let stale_actors: Vec<ActorNodeId> = self
            .nodes
            .iter()
            .filter_map(|(id, n)| n.episode.pending_turn_actuation.is_some().then_some(id.clone()))
            .collect();
        for id in stale_actors {
            self.set_replay_tape_turn_actuation(&id, None);
        }

        let awake_budget = self.supervisor_awake_budget();
        for id in &self.spawn_order {
            if let Some(node) = self.nodes.get_mut(id) {
                if node.status == ActorRunStatus::WaitingForChildren
                    && !node.inbound_mailbox.is_empty()
                {
                    node.status = ActorRunStatus::Runnable;
                    if !node.active_children.is_empty() {
                        node.supervisor_awake_turn_budget =
                            node.supervisor_awake_turn_budget.max(awake_budget);
                    }
                }
            }
        }

        let actor_id = match target_actor {
            Some(explicit) => {
                let Some(node) = self.nodes.get(explicit) else {
                    return Err(SchedulerError::UnknownActor {
                        actor: explicit.clone(),
                    });
                };
                if node.status != ActorRunStatus::Runnable {
                    return Err(SchedulerError::ActorNotRunnableForInjection {
                        actor: explicit.clone(),
                        status: Box::new(node.status.clone()),
                    });
                }
                explicit.clone()
            }
            None => self
                .select_next_actor()?
                .ok_or(SchedulerError::NoRunnableActorForInjection)?,
        };

        let verified = {
            let Some(node) = self.nodes.get(&actor_id) else {
                return Err(SchedulerError::UnknownActor { actor: actor_id });
            };
            crate::automaton::VerifiedExoTurnActuation::verify(
                mode,
                &node.episode,
                self.bpe_encoder.as_ref(),
            )?
        };
        let wire = verified.to_wire_spec();
        self.set_replay_tape_turn_actuation(&actor_id, Some(wire));
        Ok((actor_id, verified))
    }

    /// Verify and execute a single guided actor turn (`SeededThink` or `GuidedReplay`) directly
    /// through the single `ActorScheduler` coalgebraic trunk.
    pub async fn step_injected_turn<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        target_actor: Option<&ActorNodeId>,
        mode: portia_core::exo::ExoGuidedTurnMode,
    ) -> Result<ActorTurnOutcome, SchedulerError> {
        let _ = self.stage_guided_turn(target_actor, mode)?;
        self.step_next_turn(worker)
            .await?
            .ok_or(SchedulerError::NoRunnableActorForInjection)
    }

    /// Step a single scheduled actor turn, returning `Ok(None)` when root is terminal or
    /// `max_total_turns` is reached.
    pub async fn step_next_turn<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
    ) -> Result<Option<ActorTurnOutcome>, SchedulerError> {
        require_finished_rewind(&self.unfinished_rewind)?;
        if self.total_turns_executed >= self.effective_catastrophe_turn_cap() {
            return Ok(None);
        }
        let Some(actor_id) = self.select_next_actor()? else {
            return Ok(None);
        };

        let prepared = match self.prepare_actor_turn_spec(worker, &actor_id).await {
            Ok(prep) => prep,
            Err(err) => {
                self.set_replay_tape_turn_actuation(&actor_id, None);
                return Err(err);
            }
        };
        self.touch_gpu_slots(worker, std::slice::from_ref(&prepared.kv_slot))?;
        worker.select_kv_slot(prepared.kv_slot.as_str());
        let raw_span_out =
            match worker.generate_span(prepared.turn_spec.clone(), &self.capture_request) {
                Ok(output) => output,
                Err(RuntimeError::ThinkingBudgetAborted { phase, budget, .. }) => {
                    self.set_replay_tape_turn_actuation(&actor_id, None);
                    return Err(self.abort_error(&prepared, phase, budget));
                }
                Err(err) => {
                    self.set_replay_tape_turn_actuation(&actor_id, None);
                    return Err(err.into());
                }
            };
        let outcome = self
            .finish_actor_turn_output(worker, prepared, raw_span_out)
            .await?;
        Ok(Some(outcome))
    }

    /// Step `>= 2` runnable sibling leaf actors concurrently in **1 batched GPU pass**
    /// (`worker.generate_deflated_siblings` on homogeneous Turn-0 `Fork(Speculative)` batches, or
    /// `worker.generate_span_batch` otherwise, up to `config.max_sibling_batch_size`), executing
    /// each sibling's workspace tool on its disjoint `jj` workspace (`D4`).
    ///
    /// Returns `Ok(Vec::new())` when fewer than `2` runnable sibling leaf actors are eligible.
    pub async fn step_runnable_siblings_batched<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
    ) -> Result<Vec<ActorTurnOutcome>, SchedulerError> {
        require_finished_rewind(&self.unfinished_rewind)?;
        if self.total_turns_executed >= self.effective_catastrophe_turn_cap() {
            return Ok(Vec::new());
        }
        let batch_ids = self.select_runnable_sibling_leaf_batch();
        if batch_ids.len() < 2 {
            return Ok(Vec::new());
        }

        let mut prepared_batch = Vec::with_capacity(batch_ids.len());
        for actor_id in &batch_ids {
            prepared_batch.push(self.prepare_actor_turn_spec(worker, actor_id).await?);
        }

        let batch_slots: Vec<KvSlotId> = prepared_batch.iter().map(|p| p.kv_slot.clone()).collect();
        self.touch_gpu_slots(worker, &batch_slots)?;

        let capture = if self.capture_request.is_empty() {
            CaptureRequest::none()
        } else {
            self.capture_request.clone()
        };

        let first_batch_group = self
            .nodes
            .get(&prepared_batch[0].actor_id)
            .map_or(0, |n| n.fork_batch_id);
        let eligible_turn0_speculative = prepared_batch.len() <= MAX_DEFLATED_SIBLINGS
            && prepared_batch.iter().all(|p| {
                p.turn_idx_u32 == 0
                    && self.nodes.get(&p.actor_id).is_some_and(|n| {
                        n.fork_kind == ExoForkKind::Speculative
                            && n.fork_batch_id == first_batch_group
                    })
            })
            && {
                let first = &prepared_batch[0];
                let first_prefix =
                    flatten_token_tape(&first.pre_turn_episode_state.context_tree).spans;
                prepared_batch[1..].iter().all(|p| {
                    p.turn_spec.role_stance_bank == first.turn_spec.role_stance_bank
                        && p.turn_spec.orient_bank == first.turn_spec.orient_bank
                        && p.turn_spec.effort == first.turn_spec.effort
                        && p.turn_spec.wire_profile == first.turn_spec.wire_profile
                        && p.turn_spec.thinking_budget_policy
                            == first.turn_spec.thinking_budget_policy
                        && p.turn_spec.max_orient_thinking_tokens
                            == first.turn_spec.max_orient_thinking_tokens
                        && p.turn_spec.sampling.temperature == first.turn_spec.sampling.temperature
                        && p.turn_spec.sampling.min_p == first.turn_spec.sampling.min_p
                        && p.turn_spec.branches == first.turn_spec.branches
                        && flatten_token_tape(&p.pre_turn_episode_state.context_tree).spans
                            == first_prefix
                })
            };

        if eligible_turn0_speculative {
            let mut base_turn = prepared_batch[0].turn_spec.clone();
            base_turn.save_pre_turn_snapshot = None;
            base_turn.save_post_turn_snapshot = None;
            if !capture.sites.is_empty() && base_turn.capture_sites.is_empty() {
                base_turn.capture_sites = capture.sites.clone();
                base_turn.capture_residual = capture.values.includes_residual();
            }
            let whitener_spec = base_turn.visit41_deflator.take();
            let seed_base = base_turn.sampling.seed;
            let deflated_req = ExoDeflatedSiblingsRequest {
                base_turn,
                k_siblings: prepared_batch.len(),
                stem_tokens: DEFAULT_DEFLATED_SIBLING_STEM_TOKENS,
                gamma: DEFAULT_DEFLATED_SIBLING_GAMMA,
                arm: InklingDiscoveryArm::Deflated,
                whitener_spec,
                basis_safetensors_out: None,
                emit_basis_blob: false,
                seed_base,
                target_kv_slots: batch_slots.clone(),
                baseline_turn_spans: Vec::new(),
            };
            worker.select_kv_slot(prepared_batch[0].kv_slot.as_str());
            let reply = match worker.generate_deflated_siblings(deflated_req) {
                Ok(reply) => reply,
                Err(RuntimeError::ThinkingBudgetAborted {
                    phase,
                    budget,
                    slot_id: Some(slot),
                }) => {
                    let lane = prepared_batch
                        .iter()
                        .find(|p| p.kv_slot.as_str() == slot)
                        .ok_or_else(|| HarnessInternalError::InvalidStateTransition {
                            detail: format!("worker aborted an unrequested sibling slot {slot}"),
                        })?;
                    return Err(self.abort_error(lane, phase, budget));
                }
                Err(err) => return Err(err.into()),
            };
            if reply.siblings.len() != prepared_batch.len() {
                return Err(SchedulerError::Harness(
                    HarnessInternalError::InvalidStateTransition {
                        detail: format!(
                            "batched deflated sibling generation returned {} outputs for {} sibling requests",
                            reply.siblings.len(),
                            prepared_batch.len()
                        ),
                    },
                ));
            }

            let pooled_template = if !reply.basis_vectors.is_empty() {
                Some(if let Some(ref vault_dir) = self.deflation_vault_dir {
                    build_deflation_wire_spec_safetensors_with_gamma(
                        vault_dir,
                        &reply.basis_vectors,
                        DEFAULT_DEFLATED_SIBLING_GAMMA,
                    )?
                } else {
                    Visit41DeflationWireSpec {
                        gamma: DEFAULT_DEFLATED_SIBLING_GAMMA,
                        prior_whitened_vectors: reply.basis_vectors,
                        rut_cosine_threshold: Some(0.98),
                        spec_sha16: None,
                        safetensors_path: None,
                        safetensors_blob_sha256: reply.basis_blob_sha256,
                        max_rut_lag: DEFAULT_MAX_RUT_LAG,
                    }
                })
            } else {
                None
            };

            let mut outcomes = Vec::with_capacity(prepared_batch.len());
            for (mut prepared, raw_out) in prepared_batch.into_iter().zip(reply.siblings) {
                if self
                    .nodes
                    .get(&prepared.actor_id)
                    .is_some_and(|n| n.status == ActorRunStatus::Cancelled)
                {
                    continue;
                }

                // B1: Stamp this lane's exact Stage-A basis & seed onto `prepared.turn_spec`
                // (never attributing the final pooled basis to earlier lanes!).
                if let Some(ref interv) = raw_out.deflated_intervention {
                    prepared.turn_spec.sampling.seed = Some(interv.effective_seed);
                    if !interv.lane_basis_vectors.is_empty() {
                        let lane_spec = if let Some(ref vault_dir) = self.deflation_vault_dir {
                            build_deflation_wire_spec_safetensors_with_gamma(
                                vault_dir,
                                &interv.lane_basis_vectors,
                                interv.gamma,
                            )?
                        } else {
                            Visit41DeflationWireSpec {
                                gamma: interv.gamma,
                                prior_whitened_vectors: interv.lane_basis_vectors.clone(),
                                rut_cosine_threshold: Some(0.98),
                                spec_sha16: Some(
                                    interv.lane_basis_sha256.chars().take(16).collect(),
                                ),
                                safetensors_path: None,
                                safetensors_blob_sha256: None,
                                max_rut_lag: DEFAULT_MAX_RUT_LAG,
                            }
                        };
                        prepared.turn_spec.visit41_deflator = Some(lane_spec);
                    } else {
                        prepared.turn_spec.visit41_deflator = None;
                    }
                }

                if let Some(ref tmpl) = pooled_template {
                    if let Some(node) = self.nodes.get_mut(&prepared.actor_id) {
                        node.episode.visit41_deflator_template = Some(tmpl.clone());
                        node.episode.force_visit41_deflator = true;
                    }
                }

                // B1: Preserve the live deflated KV cache materialized into `prepared.kv_slot`
                // by the worker; if the transport did not materialize `committed_kv_slot`, replay
                // with `replay_deflated_turn` so numerical state is NEVER rebuilt without Visit-41 intervention!
                let slot_already_committed =
                    raw_out.committed_kv_slot.as_ref() == Some(&prepared.kv_slot);
                if !slot_already_committed {
                    let prefix_len =
                        flatten_token_tape(&prepared.pre_turn_episode_state.context_tree)
                            .total_tokens;
                    let action_replay_spans = pen_spans_to_replay_spans(&raw_out.spans);
                    worker.select_kv_slot(prepared.kv_slot.as_str());
                    worker.splice_kv_slot(
                        Collar4SpliceWireSpec {
                            regime: ExoSpliceRegime::TipOfPhaseExact,
                            prefix_unchanged_tokens: prefix_len,
                            old_suffix_start_token: prefix_len,
                            new_suffix_start_token: prefix_len,
                            collar_tokens: 0,
                        },
                        Vec::new(),
                        prepared.pre_snap.clone(),
                    )?;
                    if let Some(ref ps) = prepared.pre_snap {
                        let bank_policy = worker.bank_resolution_policy();
                        let expected_sha = compute_resolved_token_tape_prefix_sha256(
                            &prepared.pre_turn_episode_state.context_tree,
                            &bank_policy,
                            prefix_len,
                        );
                        if let Some(ref interv) = raw_out.deflated_intervention {
                            worker.replay_from_snapshot_with_sha(
                                ps.clone(),
                                prefix_len,
                                Some(expected_sha),
                                Vec::new(),
                                None,
                            )?;
                            worker.replay_deflated_turn(
                                action_replay_spans,
                                interv.clone(),
                                prepared.post_snap.clone(),
                            )?;
                        } else {
                            worker.replay_from_snapshot_with_sha(
                                ps.clone(),
                                prefix_len,
                                Some(expected_sha),
                                action_replay_spans,
                                None,
                            )?;
                        }
                    } else if let Some(ref interv) = raw_out.deflated_intervention {
                        worker.replay_deflated_turn(
                            action_replay_spans,
                            interv.clone(),
                            prepared.post_snap.clone(),
                        )?;
                    }
                }

                let out = self
                    .finish_actor_turn_output(worker, prepared, raw_out)
                    .await?;
                outcomes.push(out);
            }

            let _ = self.sandbox.select_actor(self.root_id.actor_id());
            return Ok(outcomes);
        }

        let specs: Vec<ExoIsaTurnRequestSpec> =
            prepared_batch.iter().map(|p| p.turn_spec.clone()).collect();
        let settled = worker.generate_span_batch_settled(specs, &capture)?;
        if settled.len() != prepared_batch.len() {
            return Err(SchedulerError::Harness(
                HarnessInternalError::InvalidStateTransition {
                    detail: format!(
                        "batched sibling generation returned {} outcomes for {} sibling requests",
                        settled.len(),
                        prepared_batch.len()
                    ),
                },
            ));
        }

        let mut outcomes = Vec::with_capacity(prepared_batch.len());
        let mut aborts = Vec::new();
        let mut first_failed_member: Option<(String, String)> = None;
        for (prepared, member_outcome) in prepared_batch.into_iter().zip(settled) {
            match member_outcome {
                SpanBatchMemberOutcome::Committed { output, .. } => {
                    if self
                        .nodes
                        .get(&prepared.actor_id)
                        .is_some_and(|n| n.status == ActorRunStatus::Cancelled)
                    {
                        continue;
                    }
                    let out = self
                        .finish_actor_turn_output(worker, prepared, *output)
                        .await?;
                    outcomes.push(out);
                }
                SpanBatchMemberOutcome::ThinkingBudgetAborted {
                    slot_id,
                    phase,
                    budget,
                } => {
                    if prepared.kv_slot.as_str() != slot_id {
                        return Err(HarnessInternalError::InvalidStateTransition {
                            detail: format!(
                                "out-of-order thinking budget abort for slot {slot_id}"
                            ),
                        }
                        .into());
                    }
                    aborts.push(self.aborted_turn(&prepared, phase, budget));
                }
                SpanBatchMemberOutcome::Failed { slot_id, error } => {
                    if first_failed_member.is_none() {
                        first_failed_member = Some((slot_id, error));
                    }
                }
            }
        }

        let _ = self.sandbox.select_actor(self.root_id.actor_id());
        let mut aborts = aborts.into_iter();
        if let Some(attempt) = aborts.next() {
            return Err(SchedulerError::ThinkingBudgetAborted {
                attempt: Box::new(attempt),
                additional_attempts: aborts.collect(),
            });
        }
        if let Some((slot_id, error)) = first_failed_member {
            return Err(RuntimeError::WorkerFatal(WorkerFatalError::RemoteWorkerError {
                message: format!(
                    "partial span batch failure on slot `{slot_id}` ({} committed lane(s) applied): {error}",
                    outcomes.len()
                ),
            })
            .into());
        }
        Ok(outcomes)
    }

    fn aborted_turn(
        &mut self,
        prepared: &PreparedActorTurn,
        phase: portia_core::exo::ExoThinkingPhase,
        budget: usize,
    ) -> AbortedActorTurn {
        let global_step = self.total_turns_executed;
        self.total_turns_executed = global_step.saturating_add(1);
        AbortedActorTurn {
            global_step,
            actor_id: prepared.actor_id.actor_id().clone(),
            parent_actor_id: prepared.parent_actor_id.clone(),
            turn_id: TurnId(prepared.turn_idx_u32),
            role_stance: prepared.role_stance,
            phase,
            budget,
            rng_seed: prepared.turn_spec.sampling.seed.unwrap_or(self.base_seed),
            effort: prepared.turn_spec.effort,
            wire_profile: prepared.turn_spec.wire_profile,
        }
    }

    fn abort_error(
        &mut self,
        prepared: &PreparedActorTurn,
        phase: portia_core::exo::ExoThinkingPhase,
        budget: usize,
    ) -> SchedulerError {
        SchedulerError::ThinkingBudgetAborted {
            attempt: Box::new(self.aborted_turn(prepared, phase, budget)),
            additional_attempts: Vec::new(),
        }
    }

    /// Drop all actor `kv_slot` caches owned by this scheduler instance on `worker`.
    pub fn drop_all_kv_slots<W: WorkerTransport + ?Sized>(&mut self, worker: &mut W) {
        let mut slots: BTreeSet<KvSlotId> =
            self.nodes.values().map(|n| n.kv_slot.clone()).collect();
        slots.extend(self.lru_gpu_slots.drain(..));
        for slot in slots {
            let _ = worker.drop_kv_slot(slot.as_str());
        }
    }

    /// Snapshot the current [`SchedulerRunReceipt`] without stepping additional turns (`Beta P2-4b`).
    pub fn run_receipt(&self) -> Result<SchedulerRunReceipt, SchedulerError> {
        require_finished_rewind(&self.unfinished_rewind)?;
        let Some(root_node) = self.nodes.get(&self.root_id) else {
            return Err(SchedulerError::UnknownActor {
                actor: self.root_id.clone(),
            });
        };
        let turn_cap = self.effective_catastrophe_turn_cap();
        let exhausted_turn_budget = !self.is_root_terminal()
            && self.last_checkpoint_pause.is_none()
            && self.total_turns_executed >= turn_cap;
        let episode_replay_tapes: BTreeMap<
            ActorId,
            EpisodeReplayTape<ExoToolOutcome, ExoEpisodeState>,
        > = self
            .nodes
            .iter()
            .map(|(nid, node)| (nid.actor_id().clone(), node.replay_tape.clone()))
            .collect();

        Ok(SchedulerRunReceipt {
            root_id: self.root_id.clone(),
            root_status: root_node.status.clone(),
            initial_root_episode_state: self.initial_root_episode_state.clone(),
            final_root_epistemic: root_node.episode.epistemic.clone(),
            final_root_context_tree: root_node.episode.context_tree.clone(),
            total_turns_executed: self.total_turns_executed,
            turn_records: self.turn_records.clone(),
            aborted_attempts: Vec::new(),
            exhausted_turn_budget,
            paused_at_checkpoint: self.last_checkpoint_pause.clone(),
            last_turn_pre_state: self.last_turn_pre_state.clone(),
            last_turn_tokens: self.last_turn_tokens.clone(),
            episode_replay_tapes,
        })
    }

    /// Drive turns across the actor tree (automatically batching `>= 2` runnable sibling leaf
    /// actors via [`Self::step_runnable_siblings_batched`]) until `root` reaches `Completed` /
    /// `Escalated`, a warm `FlightBreakpointPolicy` checkpoint pause fires, or `max_total_turns`
    /// is exhausted, streaming every turn to `on_turn`.
    pub async fn run_until_root_done_with<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        mut on_turn: impl FnMut(&ActorTurnStreamRecord),
    ) -> Result<SchedulerRunReceipt, SchedulerError> {
        self.last_checkpoint_pause = None;
        self.step_pause_events.clear();
        let turn_cap = self.effective_catastrophe_turn_cap();

        while !self.is_root_terminal() && self.total_turns_executed < turn_cap {
            let prev_len = self.turn_records.len();
            let batched = self.step_runnable_siblings_batched(worker).await?;
            let progressed = if !batched.is_empty() {
                true
            } else {
                self.step_next_turn(worker).await?.is_some()
            };
            if self.turn_records.len() > prev_len {
                for rec in &self.turn_records[prev_len..] {
                    on_turn(rec);
                }
            }
            if !progressed {
                break;
            }
            if !self.is_root_terminal() {
                if let Some(reason) = self.step_pause_events.drain(..).next() {
                    self.turns_at_last_pause = self.total_turns_executed;
                    self.last_checkpoint_pause = Some(reason);
                    break;
                }
                let pause_every = self.config.resource_profile.breakpoints.pause_every_turns;
                if pause_every > 0
                    && self
                        .total_turns_executed
                        .saturating_sub(self.turns_at_last_pause)
                        >= pause_every
                {
                    self.turns_at_last_pause = self.total_turns_executed;
                    self.last_checkpoint_pause = Some(CheckpointPauseReason::Periodic {
                        turns_executed: self.total_turns_executed,
                    });
                    break;
                }
            } else {
                self.step_pause_events.clear();
            }
        }

        let _ = self.sandbox.select_actor(self.root_id.actor_id());
        self.run_receipt()
    }

    /// Drive turns across the actor tree until `root` finishes, pauses on a `FlightBreakpointPolicy`
    /// trigger, or reaches `max_total_turns`.
    pub async fn run_until_root_done<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
    ) -> Result<SchedulerRunReceipt, SchedulerError> {
        self.run_until_root_done_with(worker, |_| {}).await
    }
}
