use super::*;

impl<P: GuestExecPort> ActorScheduler<P> {
    /// Boot the root actor on `worker` + `sandbox` and construct an [`ActorScheduler`].
    pub async fn boot_root<W: WorkerTransport + ?Sized>(
        worker: &mut W,
        mut sandbox: JjSandbox<P>,
        goal_markdown: &str,
        effort: TmlReasoningEffort,
        config: ActorSchedulerConfig,
        base_seed: u64,
        bpe_encoder: Arc<dyn PlainBpeEncoder>,
    ) -> Result<Self, SchedulerError> {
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
        let rendered_tml_goal = match config.wire_profile {
            portia_core::exo::ExoWireProfile::TmlNativeBash => {
                let uname =
                    crate::scheduler::engine::turns::tml_bash::probe_sandbox_uname_for_tml_bash(
                        &sandbox,
                    )
                    .await;
                Some(portia_core::exo::render_tml_native_bash_instance_prompt(
                    goal_markdown,
                    &uname,
                ))
            }
            portia_core::exo::ExoWireProfile::LegacyJson
            | portia_core::exo::ExoWireProfile::NativeSympathetic
            | portia_core::exo::ExoWireProfile::TmlNativeTools => None,
        };
        let effective_goal = rendered_tml_goal.as_deref().unwrap_or(goal_markdown);
        let mut root_episode = boot_root_actor_slot(
            worker,
            &root_slot,
            effective_goal,
            effort,
            ExoRoleStance::Coordinator,
            access_mode,
            &config.byte0_legend(),
            config.wire_profile,
            bpe_encoder.as_ref(),
        )?;
        root_episode.epistemic.has_writable_paths = root_lease.has_writable_paths();
        config.configure_actor(&mut root_episode, root_id.actor_id(), base_seed);
        let initial_root_episode_state = root_episode.clone();
        let root_replay_tape = initial_replay_tape_for_episode(&root_episode);

        let mut lru_gpu_slots = vec![root_slot.clone()];
        let max_gpu = config.max_concurrent_gpu_slots.max(1);
        lru_gpu_slots.truncate(max_gpu);
        worker.page_inactive_slots(lru_gpu_slots.clone())?;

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
                episode: root_episode,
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
            total_turns_executed: 0,
            turns_at_last_pause: 0,
            last_checkpoint_pause: None,
            step_pause_events: Vec::new(),
            capture_request: CaptureRequest::none(),
            deflation_vault_dir: None,
            last_turn_pre_state: None,
            unfinished_rewind: None,
            last_turn_tokens: Vec::new(),
        })
    }

    /// Snapshot the full live actor graph, mailboxes, unmerged child queue, causal replay tapes,
    /// and `JjSandbox` actor workspace metadata for warm `FlightSession` pause/resume (`R-1`, `R-2`).
    #[must_use]
    pub fn export_persisted_state(&self) -> PersistedSchedulerState {
        let mut nodes = BTreeMap::new();
        for (id, n) in &self.nodes {
            nodes.insert(
                id.clone(),
                PersistedActorNodeState {
                    id: n.id.clone(),
                    parent: n.parent.clone(),
                    depth: n.depth,
                    kv_slot: n.kv_slot.clone(),
                    fork_kind: n.fork_kind,
                    fork_batch_id: n.fork_batch_id,
                    lease: n.lease.clone(),
                    episode: n.episode.clone(),
                    status: n.status.clone(),
                    inbound_mailbox: n.inbound_mailbox.clone(),
                    active_children: n.active_children.clone(),
                    completed_unmerged_children: n.completed_unmerged_children.clone(),
                    last_rebased_scaffold_commit: n.last_rebased_scaffold_commit.clone(),
                    supervisor_awake_turn_budget: n.supervisor_awake_turn_budget,
                    charter: n.charter.clone(),
                    replay_tape: n.replay_tape.clone(),
                    last_l23_clause_attn_mass: n.last_l23_clause_attn_mass.clone(),
                },
            );
        }
        PersistedSchedulerState {
            unfinished_rewind: self.unfinished_rewind.clone(),
            root_id: self.root_id.clone(),
            initial_root_episode_state: self.initial_root_episode_state.clone(),
            nodes,
            spawn_order: self.spawn_order.clone(),
            next_fork_batch_id: self.next_fork_batch_id,
            lru_gpu_slots: self.lru_gpu_slots.clone(),
            total_turns_executed: self.total_turns_executed,
            sandbox_state: self.sandbox.export_persisted_state(),
        }
    }
}
