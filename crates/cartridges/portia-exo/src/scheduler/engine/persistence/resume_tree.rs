use super::*;

impl<P: GuestExecPort> ActorScheduler<P> {
    /// Rehydrate a complete [`ActorScheduler`] supervision tree (including live child subagents,
    /// `inbound_mailbox`es, `completed_unmerged_children`, `JjSandbox` actor workspace metadata,
    /// and Turn-`0..N` causal `replay_tape`s) across warm or cold `FlightSession` pauses (`R-1`, `R-2`).
    pub async fn resume_persisted_tree<W: WorkerTransport + ?Sized>(
        worker: &mut W,
        mut sandbox: JjSandbox<P>,
        mut persisted: PersistedSchedulerState,
        config: ActorSchedulerConfig,
        base_seed: u64,
        bpe_encoder: Arc<dyn PlainBpeEncoder>,
        warm_kv_already_live: bool,
    ) -> Result<Self, SchedulerError> {
        require_finished_rewind(&persisted.unfinished_rewind)?;
        if !persisted.nodes.contains_key(&persisted.root_id) {
            return Err(SchedulerError::UnknownActor {
                actor: persisted.root_id,
            });
        }
        for node in persisted.nodes.values() {
            config.validate_resume(&node.episode, bpe_encoder.as_ref())?;
        }
        sandbox.restore_persisted_state(persisted.sandbox_state);

        let mut rehydrated_nodes: BTreeMap<ActorNodeId, ActorNodeState> = BTreeMap::new();
        let mut live_slots: Vec<KvSlotId> = Vec::new();
        let mut max_fork_batch_id = persisted.next_fork_batch_id;
        let bank_resolution = worker.bank_resolution_policy();

        for (node_id, mut pn) in persisted.nodes {
            validate_tree_turn_span_consistency(&pn.episode.context_tree).map_err(|detail| {
                SchedulerError::Harness(HarnessInternalError::InvalidStateTransition { detail })
            })?;
            max_fork_batch_id = max_fork_batch_id.max(pn.fork_batch_id.saturating_add(1));
            let resolved_slot = config.resolve_actor_kv_slot(&node_id);
            pn.kv_slot = resolved_slot.clone();
            pn.episode.epistemic.child_fork_kind = pn.parent.as_ref().map(|_| pn.fork_kind);
            config.configure_actor(&mut pn.episode, node_id.actor_id(), base_seed);
            infer_goal_clause_spans_if_empty(&mut pn.episode, bpe_encoder.as_ref());

            let collapsible = count_turn_records_in_tree(&pn.episode.context_tree);
            let max_next_turn_id = max_next_turn_id_in_tree(&pn.episode.context_tree);
            pn.episode.epistemic.collapsible_turns = collapsible;
            pn.episode.epistemic.turns_elapsed = pn
                .episode
                .epistemic
                .turns_elapsed
                .max(collapsible)
                .max(max_next_turn_id);
            pn.episode.epistemic.has_writable_paths = pn.lease.has_writable_paths();
            if sandbox.select_actor(node_id.actor_id()).is_ok() {
                pn.episode.epistemic.sealed_checkpoints_available =
                    sandbox.rewindable_checkpoints_count();
            }

            let is_actor_terminal = matches!(
                pn.status,
                ActorRunStatus::Completed { .. }
                    | ActorRunStatus::Escalated { .. }
                    | ActorRunStatus::Cancelled
            );

            if !is_actor_terminal {
                if pn.episode.epistemic.posture == WorktreePosture::VerifiedDiff {
                    sandbox.select_actor(node_id.actor_id())?;
                    let digest = sandbox.tracked_tree_digest().await?;
                    revalidate_posture(&sandbox, &digest, &mut pn.episode.epistemic.posture);
                }
                live_slots.push(resolved_slot.clone());
                worker.select_kv_slot(resolved_slot.as_str());
                let probe_opt = if warm_kv_already_live
                    && !tree_has_any_deflated_turn(&pn.episode.context_tree)
                {
                    Some(worker.clone_kv_slot_with_role(
                        resolved_slot.as_str(),
                        resolved_slot.as_str(),
                        None,
                        Vec::new(),
                    )?)
                } else {
                    None
                };

                let initial_tape_total = flatten_token_tape(&pn.episode.context_tree).total_tokens;
                let use_warm_kv = probe_opt.as_ref().is_some_and(|probe| {
                    if !probe.existed || probe.seq_len == 0 || probe.seq_len > initial_tape_total {
                        return false;
                    }
                    let expected_sha = compute_resolved_token_tape_prefix_sha256(
                        &pn.episode.context_tree,
                        &bank_resolution,
                        probe.seq_len,
                    );
                    probe.prefix_sha256.as_deref() == Some(expected_sha.as_str())
                });

                if !use_warm_kv {
                    crate::dom::snapshot_cursor::clear_all_tree_snapshots(
                        &mut pn.episode.context_tree,
                    );
                    pn.episode.epistemic.pending_kv_rollback = false;
                    pn.episode.epistemic.pending_kv_splice = None;
                    pn.episode.epistemic.pending_snapshot_replay = None;
                }

                let tape = flatten_token_tape(&pn.episode.context_tree);
                let coalesced_spans = coalesce_replay_spans(&tape.spans);
                pn.episode.epistemic.context_pressure = if matches!(
                    pn.episode.wire_profile,
                    portia_core::exo::ExoWireProfile::TmlNativeBash
                        | portia_core::exo::ExoWireProfile::TmlNativeTools
                ) {
                    crate::automaton::ContextPressure::Normal
                } else {
                    classify_context_pressure(
                        tape.total_tokens,
                        pn.episode.epistemic.turns_elapsed,
                        pn.episode.epistemic.collapsible_turns,
                        pn.episode.epistemic.consecutive_folds,
                        config.soft_fold_context_tokens,
                        config.hard_fold_context_tokens,
                    )
                };

                if let Some(probe) = probe_opt.filter(|_| use_warm_kv) {
                    if probe.seq_len < tape.total_tokens {
                        let tail_spans =
                            slice_replay_spans_from_token_offset(&coalesced_spans, probe.seq_len);
                        for span in &tail_spans {
                            prefill_replay_span(
                                worker,
                                span,
                                KvPrefillDisposition::AppendIntraTurnKv,
                            )?;
                        }
                    }
                } else {
                    cold_replay_context_tree_on_selected_slot(worker, &pn.episode.context_tree)?;
                }
            }

            rehydrated_nodes.insert(
                node_id,
                ActorNodeState {
                    id: pn.id,
                    parent: pn.parent,
                    depth: pn.depth,
                    kv_slot: pn.kv_slot,
                    fork_kind: pn.fork_kind,
                    fork_batch_id: pn.fork_batch_id,
                    lease: pn.lease,
                    episode: pn.episode,
                    status: pn.status,
                    inbound_mailbox: pn.inbound_mailbox,
                    active_children: pn.active_children,
                    completed_unmerged_children: pn.completed_unmerged_children,
                    last_rebased_scaffold_commit: pn.last_rebased_scaffold_commit,
                    supervisor_awake_turn_budget: pn.supervisor_awake_turn_budget,
                    charter: pn.charter,
                    boot_splice_outcome: None,
                    replay_tape: pn.replay_tape,
                    last_l23_clause_attn_mass: pn.last_l23_clause_attn_mass,
                },
            );
        }

        let _ = sandbox.select_actor(persisted.root_id.actor_id());
        let max_gpu = config.max_concurrent_gpu_slots.max(1);
        let mut lru_gpu_slots: Vec<KvSlotId> = persisted
            .lru_gpu_slots
            .into_iter()
            .map(|s| {
                rehydrated_nodes
                    .values()
                    .find(|n| n.kv_slot == s)
                    .map_or(s, |n| n.kv_slot.clone())
            })
            .filter(|s| live_slots.contains(s))
            .collect();
        for ls in live_slots {
            if !lru_gpu_slots.contains(&ls) {
                lru_gpu_slots.push(ls);
            }
        }
        if lru_gpu_slots.is_empty() {
            lru_gpu_slots.push(config.resolve_actor_kv_slot(&persisted.root_id));
        }
        lru_gpu_slots.truncate(max_gpu);
        worker.page_inactive_slots(lru_gpu_slots.clone())?;

        config.configure_actor(
            &mut persisted.initial_root_episode_state,
            persisted.root_id.actor_id(),
            base_seed,
        );

        let mut spawn_order = persisted.spawn_order;
        for id in rehydrated_nodes.keys() {
            if !spawn_order.contains(id) {
                spawn_order.push(id.clone());
            }
        }

        Ok(Self {
            config,
            base_seed,
            root_id: persisted.root_id,
            initial_root_episode_state: persisted.initial_root_episode_state,
            sandbox,
            bpe_encoder,
            nodes: rehydrated_nodes,
            spawn_order,
            next_fork_batch_id: max_fork_batch_id.max(1),
            lru_gpu_slots,
            turn_records: Vec::new(),
            total_turns_executed: persisted.total_turns_executed,
            turns_at_last_pause: persisted.total_turns_executed,
            last_checkpoint_pause: None,
            step_pause_events: Vec::new(),
            capture_request: CaptureRequest::none(),
            deflation_vault_dir: None,
            last_turn_pre_state: None,
            unfinished_rewind: None,
            last_turn_tokens: Vec::new(),
        })
    }
}
