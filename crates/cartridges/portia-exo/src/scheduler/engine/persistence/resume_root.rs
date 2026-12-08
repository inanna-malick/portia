use super::*;

impl<P: GuestExecPort> ActorScheduler<P> {
    /// Resume an [`ActorScheduler`] directly from a persisted root [`ExoEpisodeState`]
    /// (preserving existing `ContextTree` `TurnRecord`s, monotonic next `TurnId`, and
    /// `ExoEpistemicState` with zero prompt-stuffing or `ContextTree` resets).
    ///
    /// - When `warm_kv_already_live == true`: selects `root_kv_slot` without resetting the warm
    ///   VRAM KV cache, prefilling only any newly appended tail spans beyond the live slot's
    ///   current `seq_len`.
    /// - When `warm_kv_already_live == false`: resets `root_kv_slot` and replays
    ///   `flatten_token_tape(&persisted_state.context_tree).spans` via `prefill_token_batches`.
    #[allow(clippy::too_many_arguments)]
    pub async fn resume_persisted_root<W: WorkerTransport + ?Sized>(
        worker: &mut W,
        mut sandbox: JjSandbox<P>,
        mut persisted_state: ExoEpisodeState,
        prior_turns_executed: u32,
        config: ActorSchedulerConfig,
        base_seed: u64,
        bpe_encoder: Arc<dyn PlainBpeEncoder>,
        warm_kv_already_live: bool,
    ) -> Result<Self, SchedulerError> {
        if persisted_state.epistemic.active_children > 0
            || persisted_state.epistemic.has_suspended_children
        {
            return Err(SchedulerError::Harness(
                HarnessInternalError::InvalidStateTransition {
                    detail: format!(
                        "cannot resume persisted root state with dangling live child actors (active_children={}, has_suspended_children={})",
                        persisted_state.epistemic.active_children,
                        persisted_state.epistemic.has_suspended_children,
                    ),
                },
            ));
        }

        validate_tree_turn_span_consistency(&persisted_state.context_tree).map_err(|detail| {
            SchedulerError::Harness(HarnessInternalError::InvalidStateTransition { detail })
        })?;

        config.validate_resume(&persisted_state, bpe_encoder.as_ref())?;
        let root_actor = sandbox.lease().actor_id.clone();
        let root_id = ActorNodeId(root_actor.clone());
        let root_slot = config.resolve_actor_kv_slot(&root_id);
        let root_lease = sandbox.lease().clone();
        let access_mode = if root_lease.read_only {
            SessionAccessMode::ReadOnly
        } else {
            SessionAccessMode::ReadWrite
        };

        sandbox.select_actor(&root_actor)?;
        let initial_scaffold = sandbox.actor_effective_commit(&root_actor).await?;

        let collapsible = count_turn_records_in_tree(&persisted_state.context_tree);
        let max_next_turn_id = max_next_turn_id_in_tree(&persisted_state.context_tree);

        if persisted_state.epistemic.posture == WorktreePosture::VerifiedDiff {
            let digest = sandbox.tracked_tree_digest().await?;
            revalidate_posture(&sandbox, &digest, &mut persisted_state.epistemic.posture);
        }
        persisted_state.epistemic.access_mode = access_mode;
        persisted_state.epistemic.actor_role = crate::automaton::ExoActorRole::RootSupervisor;
        persisted_state.epistemic.has_writable_paths = root_lease.has_writable_paths();
        persisted_state.epistemic.collapsible_turns = collapsible;
        persisted_state.epistemic.turns_elapsed = persisted_state
            .epistemic
            .turns_elapsed
            .max(collapsible)
            .max(max_next_turn_id);
        persisted_state.epistemic.sealed_checkpoints_available =
            sandbox.rewindable_checkpoints_count();
        infer_goal_clause_spans_if_empty(&mut persisted_state, bpe_encoder.as_ref());
        config.configure_actor(&mut persisted_state, root_id.actor_id(), base_seed);

        let mut lru_gpu_slots = vec![root_slot.clone()];
        let max_gpu = config.max_concurrent_gpu_slots.max(1);
        lru_gpu_slots.truncate(max_gpu);
        worker.page_inactive_slots(lru_gpu_slots.clone())?;
        worker.select_kv_slot(root_slot.as_str());

        let probe_opt =
            if warm_kv_already_live && !tree_has_any_deflated_turn(&persisted_state.context_tree) {
                Some(worker.clone_kv_slot_with_role(
                    root_slot.as_str(),
                    root_slot.as_str(),
                    None,
                    Vec::new(),
                )?)
            } else {
                None
            };

        let bank_resolution = worker.bank_resolution_policy();
        let initial_tape_total = flatten_token_tape(&persisted_state.context_tree).total_tokens;
        let use_warm_kv = probe_opt.as_ref().is_some_and(|probe| {
            if !probe.existed || probe.seq_len == 0 || probe.seq_len > initial_tape_total {
                return false;
            }
            let expected_sha = compute_resolved_token_tape_prefix_sha256(
                &persisted_state.context_tree,
                &bank_resolution,
                probe.seq_len,
            );
            probe.prefix_sha256.as_deref() == Some(expected_sha.as_str())
        });

        if !use_warm_kv {
            crate::dom::snapshot_cursor::clear_all_tree_snapshots(
                &mut persisted_state.context_tree,
            );
            persisted_state.epistemic.pending_kv_rollback = false;
            persisted_state.epistemic.pending_kv_splice = None;
            persisted_state.epistemic.pending_snapshot_replay = None;
        }

        let tape = flatten_token_tape(&persisted_state.context_tree);
        let coalesced_spans = coalesce_replay_spans(&tape.spans);
        persisted_state.epistemic.context_pressure = if matches!(
            persisted_state.wire_profile,
            portia_core::exo::ExoWireProfile::TmlNativeBash
                | portia_core::exo::ExoWireProfile::TmlNativeTools
        ) {
            crate::automaton::ContextPressure::Normal
        } else {
            classify_context_pressure(
                tape.total_tokens,
                persisted_state.epistemic.turns_elapsed,
                persisted_state.epistemic.collapsible_turns,
                persisted_state.epistemic.consecutive_folds,
                config.soft_fold_context_tokens,
                config.hard_fold_context_tokens,
            )
        };

        if let Some(probe) = probe_opt.filter(|_| use_warm_kv) {
            if probe.seq_len < tape.total_tokens {
                let tail_spans =
                    slice_replay_spans_from_token_offset(&coalesced_spans, probe.seq_len);
                for span in &tail_spans {
                    prefill_replay_span(worker, span, KvPrefillDisposition::AppendIntraTurnKv)?;
                }
            }
        } else {
            cold_replay_context_tree_on_selected_slot(worker, &persisted_state.context_tree)?;
        }

        let initial_root_episode_state = persisted_state.clone();
        let root_replay_tape = initial_replay_tape_for_episode(&persisted_state);

        let mut nodes = BTreeMap::new();
        nodes.insert(
            root_id.clone(),
            ActorNodeState {
                id: root_id.clone(),
                parent: None,
                depth: 0,
                kv_slot: root_slot,
                fork_kind: ExoForkKind::Subtasks,
                fork_batch_id: 0,
                lease: root_lease,
                episode: persisted_state,
                status: ActorRunStatus::Runnable,
                inbound_mailbox: Vec::new(),
                active_children: Vec::new(),
                completed_unmerged_children: Vec::new(),
                last_rebased_scaffold_commit: initial_scaffold,
                supervisor_awake_turn_budget: 0,
                charter: None,
                boot_splice_outcome: None,
                replay_tape: root_replay_tape,
                last_l23_clause_attn_mass: Vec::new(),
            },
        );

        Ok(Self {
            config,
            base_seed,
            root_id: root_id.clone(),
            initial_root_episode_state,
            sandbox,
            bpe_encoder,
            nodes,
            spawn_order: vec![root_id],
            next_fork_batch_id: 1,
            lru_gpu_slots,
            turn_records: Vec::new(),
            total_turns_executed: prior_turns_executed,
            turns_at_last_pause: prior_turns_executed,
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
