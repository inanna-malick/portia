use super::*;

impl<P: GuestExecPort> ActorScheduler<P> {
    pub(in crate::scheduler::engine) async fn rebase_children_if_parent_advanced(
        &mut self,
        parent_id: &ActorNodeId,
    ) -> Result<(), SchedulerError> {
        let (active_children, prev_scaffold) = {
            let Some(parent_node) = self.nodes.get(parent_id) else {
                return Err(SchedulerError::UnknownActor {
                    actor: parent_id.clone(),
                });
            };
            if parent_node.active_children.is_empty() {
                return Ok(());
            }
            (
                parent_node.active_children.clone(),
                parent_node.last_rebased_scaffold_commit.clone(),
            )
        };

        let current_parent_commit = self
            .sandbox
            .actor_effective_commit(parent_id.actor_id())
            .await?;
        if current_parent_commit == prev_scaffold {
            return Ok(());
        }

        let child_actors: Vec<ActorId> = active_children
            .iter()
            .map(|cid| cid.actor_id().clone())
            .collect();
        // `rebase_children_onto_updated_scaffold` pre-probes mergeability via `jj new --no-edit`
        // + `jj abandon` first, so conflicts never mutate any child workspace or need `jj op restore`!
        let outcomes = self
            .sandbox
            .rebase_children_onto_updated_scaffold(&current_parent_commit, &child_actors)
            .await?;

        let awake_budget = self.supervisor_awake_budget();
        if let Some(conflicted) = outcomes.iter().find(|r| r.has_conflicts) {
            let paths = conflicted
                .conflicted_paths
                .iter()
                .map(WorkspaceRelPath::as_str)
                .collect::<Vec<_>>()
                .join(", ");
            let conflict_child = ActorNodeId(conflicted.child_actor.clone());
            if let Some(parent_node) = self.nodes.get_mut(parent_id) {
                parent_node.last_rebased_scaffold_commit = current_parent_commit.clone();
                parent_node
                    .inbound_mailbox
                    .push(SupervisorMailboxMsg::FromChild {
                        child: conflict_child,
                        request: MsgParentRequest {
                            intent: format!(
                                "[auto-rebase onto updated @scaffold `{current_parent_commit}` conflicted on [{paths}] and was aborted cleanly; coordinate via msg_subagent or resolve at merge time]"
                            ),
                            symbol: None,
                            sig: None,
                            blocking: false,
                        },
                    });
                parent_node.supervisor_awake_turn_budget = awake_budget;
                if parent_node.status == ActorRunStatus::WaitingForChildren {
                    parent_node.status = ActorRunStatus::Runnable;
                }
            }
            return Ok(());
        }

        if let Some(parent_node) = self.nodes.get_mut(parent_id) {
            parent_node.last_rebased_scaffold_commit = current_parent_commit;
        }
        Ok(())
    }

    pub(in crate::scheduler::engine) fn resolve_child_actor_id(
        parent_id: &ActorNodeId,
        raw_name: &str,
    ) -> Result<ActorNodeId, SchedulerError> {
        let clean = raw_name.trim().trim_matches('/');
        let candidate = if parent_id.actor_id() == &ActorId::root() {
            clean.to_string()
        } else {
            format!("{}/{clean}", parent_id.actor_id())
        };
        let actor_id = ActorId::new(candidate).map_err(HarnessInternalError::ActorId)?;
        Ok(ActorNodeId(actor_id))
    }

    pub(in crate::scheduler::engine) async fn handle_fork_request<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        parent_id: &ActorNodeId,
        fork_req: &ForkRequest,
        parent_pre_fork_snapshot: Option<&SnapshotId>,
    ) -> Result<String, SchedulerError> {
        let subtasks = fork_req.subtasks.as_slice();
        if subtasks.len() > self.config.max_children_per_fork {
            return Err(SchedulerError::MaxForkFanoutExceeded {
                requested_children: subtasks.len(),
                max_children_per_fork: self.config.max_children_per_fork,
            });
        }

        let (
            parent_depth,
            parent_slot,
            parent_lease,
            parent_posture,
            parent_turns_elapsed,
            parent_role_stance,
            parent_effort,
            parent_clause_spans,
            parent_tree,
            parent_dirty_paths,
            parent_dirty_rev,
            existing_active_children,
        ) = {
            let Some(parent) = self.nodes.get(parent_id) else {
                return Err(SchedulerError::UnknownActor {
                    actor: parent_id.clone(),
                });
            };
            (
                parent.depth,
                parent.kv_slot.clone(),
                parent.lease.clone(),
                parent.episode.epistemic.posture,
                parent.episode.epistemic.turns_elapsed,
                parent.episode.epistemic.role_stance,
                parent.episode.effort,
                parent.episode.clause_token_spans.clone(),
                parent.episode.context_tree.clone(),
                parent.episode.uncommitted_dirty_paths.clone(),
                parent.episode.dirty_base_rev_short.clone(),
                parent.active_children.clone(),
            )
        };

        let requested_depth = parent_depth.saturating_add(1);
        if requested_depth > self.config.max_tree_depth {
            return Err(SchedulerError::MaxTreeDepthExceeded {
                requested_depth,
                max_tree_depth: self.config.max_tree_depth,
            });
        }

        // Resolve child IDs & monotonically attenuated leases (`child ⊆ parent.lease`), checking
        // duplicates and pairwise disjointness across existing and newly requested siblings.
        let mut planned_children = Vec::with_capacity(subtasks.len());
        let mut existing_lease_list: Vec<(ActorNodeId, WorkspaceLease)> = Vec::new();
        let mut new_lease_list: Vec<(ActorNodeId, WorkspaceLease)> =
            Vec::with_capacity(subtasks.len());
        let mut existing_sibling_prefix_sets: Vec<OwnedPathSet> = Vec::new();

        for existing_cid in &existing_active_children {
            if let Some(existing_node) = self.nodes.get(existing_cid) {
                existing_lease_list.push((existing_cid.clone(), existing_node.lease.clone()));
                if matches!(existing_node.lease.owned_paths, OwnedPathSet::Prefixes(_)) {
                    existing_sibling_prefix_sets.push(existing_node.lease.owned_paths.clone());
                }
            }
        }

        for sub in subtasks {
            let child_id = Self::resolve_child_actor_id(parent_id, &sub.name)?;
            if self.nodes.contains_key(&child_id)
                || new_lease_list.iter().any(|(cid, _)| cid == &child_id)
            {
                return Err(SchedulerError::DuplicateActor { actor: child_id });
            }

            // `Reviewer` keeps its rigid `0`-owned-path caste; every other stance routes through
            // the capability-governed `@scaffold` hylo lease so a zero-write-lease helper is
            // admissible even while the parent posture is dirty.
            let attenuated = if sub.role_stance == ExoRoleStance::Reviewer {
                AttenuatedChildLease::for_fork_subtask(
                    parent_id,
                    &parent_lease,
                    parent_posture,
                    &child_id,
                    sub.role_stance,
                    &sub.owned_paths,
                )?
            } else {
                AttenuatedChildLease::for_hylo_subtask(
                    parent_id,
                    &parent_lease,
                    parent_posture,
                    &child_id,
                    &sub.owned_paths,
                )?
            };
            let runtime_lease = attenuated.into_lease();
            let trim = match &sub.boot_mode {
                ForkBootMode::CachedClone { boot_trim_script: Some(script) } => {
                    Some(preflight_fold(script).map_err(|source| SchedulerError::InvalidBootTrim {
                        child: child_id.clone(), source,
                    })?)
                }
                ForkBootMode::CachedClone { boot_trim_script: None } | ForkBootMode::DoorwayFresh => None,
            };
            // Resolve the child `effort` BEFORE any workspace spawn or KV slot mutation so a
            // rejected `cached_clone` + explicit `effort` override leaks zero child KV slots.
            let child_effort = sub
                .resolve_child_effort(parent_effort)
                .map_err(|source| SchedulerError::InvalidBootTrim {
                    child: child_id.clone(),
                    source,
                })?;
            new_lease_list.push((child_id.clone(), runtime_lease.clone()));
            planned_children.push((child_id, runtime_lease, sub, trim, child_effort));
        }

        validate_disjoint_fork_leases(fork_req.kind, &existing_lease_list, &new_lease_list)?;

        let parent_scaffold_commit = self
            .sandbox
            .actor_effective_commit(parent_id.actor_id())
            .await?;
        let base_git_rev = self.sandbox.base_git_rev().to_string();
        let charter_max_tokens = self
            .config
            .resource_profile
            .doorway_charter_max_tokens
            .max(64);
        let rut_cos_threshold = self
            .config
            .resource_profile
            .breakpoints
            .rut_v41_cos_threshold;

        let fork_batch_id = self.next_fork_batch_id;
        self.next_fork_batch_id = self.next_fork_batch_id.saturating_add(1);

        let mut spawned_labels = Vec::with_capacity(planned_children.len());
        let mut spawned_ids = Vec::with_capacity(planned_children.len());

        for (idx, (child_id, child_lease, subtask, trim, child_effort)) in
            planned_children.into_iter().enumerate()
        {
            let spawned_ws = self
                .sandbox
                .spawn_child_workspace(
                    parent_id.actor_id(),
                    child_id.actor_id(),
                    child_lease.clone(),
                )
                .await?;

            // Collect BOTH co-spawned AND already-active sibling `owned_paths` sets so double-blind
            // children never see sibling files in `@scaffold` diff!
            let mut excluded_sibling_sets: Vec<OwnedPathSet> = existing_sibling_prefix_sets.clone();
            for (sib_idx, sib_spec) in subtasks.iter().enumerate() {
                if sib_idx == idx {
                    continue;
                }
                if matches!(sib_spec.owned_paths, OwnedPathSet::Prefixes(_)) {
                    excluded_sibling_sets.push(sib_spec.owned_paths.clone());
                }
            }

            let filtered_diff = self
                .sandbox
                .diff_between_commits_filtered(
                    &base_git_rev,
                    &spawned_ws.scaffold_commit_id,
                    &excluded_sibling_sets,
                )
                .await?;

            let capability_only_reader = subtask.role_stance == ExoRoleStance::Reviewer
                || !child_lease.has_writable_paths();
            let (access_mode, initial_posture) = if capability_only_reader {
                self.sandbox
                    .set_actor_comparison_base(child_id.actor_id(), base_git_rev.clone())?;
                self.sandbox
                    .set_actor_lease(child_id.actor_id(), child_lease.clone())?;
                self.sandbox.select_actor(child_id.actor_id())?;
                let rev_digest = self.sandbox.tracked_tree_digest().await?;
                let posture = if rev_digest.non_empty_vs_base {
                    WorktreePosture::DirtyUnverified
                } else {
                    WorktreePosture::Clean
                };
                (SessionAccessMode::ReadWrite, posture)
            } else {
                (SessionAccessMode::ReadWrite, WorktreePosture::Clean)
            };

            let mut charter_subtask = subtask.clone();
            if fork_req.kind == ExoForkKind::Speculative {
                if let Some(first_sub) = subtasks.first() {
                    if first_sub.role_stance == subtask.role_stance
                        && first_sub.owned_paths == subtask.owned_paths
                    {
                        charter_subtask.contract = first_sub.contract.clone();
                    }
                }
            }
            let built_charter = build_subagent_charter(
                parent_id,
                &child_id,
                &charter_subtask,
                fork_req.kind,
                child_lease.read_only,
                &filtered_diff,
                charter_max_tokens,
                self.bpe_encoder.as_ref(),
            );
            if let Some(ref spilled_diff) = built_charter.spilled_scaffold_diff {
                self.sandbox
                    .write_actor_spill_file(child_id.actor_id(), "scaffold.diff", spilled_diff)
                    .await?;
            }
            let charter = built_charter.charter;
            let child_slot = self.config.resolve_actor_kv_slot(&child_id);

            let (mut child_episode, boot_splice_outcome) = match &subtask.boot_mode {
                ForkBootMode::DoorwayFresh => {
                    self.touch_gpu_slots(worker, std::slice::from_ref(&child_slot))?;
                    let ep = boot_doorway_fresh_child(
                        worker,
                        &child_slot,
                        &charter,
                        child_effort,
                        subtask.role_stance,
                        access_mode,
                        initial_posture,
                        &self.config.byte0_legend(),
                        self.config.wire_profile,
                        self.bpe_encoder.as_ref(),
                    )?;
                    (ep, None)
                }
                ForkBootMode::CachedClone { .. } => {
                    self.touch_gpu_slots(worker, &[child_slot.clone(), parent_slot.clone()])?;
                    let outcome = boot_cached_clone_child(
                        worker,
                        &mut self.sandbox,
                        &parent_slot,
                        parent_role_stance,
                        child_effort,
                        &parent_clause_spans,
                        parent_pre_fork_snapshot,
                        &child_id,
                        &child_slot,
                        &parent_tree,
                        &charter,
                        trim.as_ref(),
                        subtask.role_stance,
                        access_mode,
                        initial_posture,
                        self.bpe_encoder.as_ref(),
                    )
                    .await?;
                    let boot_splice = outcome.lineage.boot_splice_outcome().cloned();
                    (outcome.state, boot_splice)
                }
            };
            child_episode.epistemic.child_fork_kind = Some(fork_req.kind);
            child_episode.epistemic.has_writable_paths = child_lease.has_writable_paths();
            self.config
                .configure_actor(&mut child_episode, child_id.actor_id(), self.base_seed);
            let _ = rut_cos_threshold;
            if capability_only_reader && !parent_dirty_paths.is_empty() {
                child_episode.uncommitted_dirty_paths = parent_dirty_paths.clone();
                child_episode.dirty_base_rev_short = parent_dirty_rev.clone();
            }
            let child_replay_tape = initial_replay_tape_for_episode(&child_episode);

            spawned_labels.push(format!("{} ({:?})", child_id, subtask.role_stance));
            spawned_ids.push(child_id.clone());
            self.spawn_order.push(child_id.clone());
            self.nodes.insert(
                child_id.clone(),
                ActorNodeState {
                    id: child_id,
                    parent: Some(parent_id.clone()),
                    depth: requested_depth,
                    kv_slot: child_slot,
                    fork_kind: fork_req.kind,
                    fork_batch_id,
                    lease: child_lease,
                    episode: child_episode,
                    status: ActorRunStatus::Runnable,
                    inbound_mailbox: Vec::new(),
                    active_children: Vec::new(),
                    completed_unmerged_children: Vec::new(),
                    last_rebased_scaffold_commit: spawned_ws.scaffold_commit_id,
                    supervisor_awake_turn_budget: 0,
                    charter: Some(charter),
                    boot_splice_outcome,
                    replay_tape: child_replay_tape,
                    last_l23_clause_attn_mass: Vec::new(),
                },
            );
        }

        // RC-2: parent cannot rewind past an active fork boundary.
        self.sandbox
            .advance_actor_rewind_floor(parent_id.actor_id(), TurnId(parent_turns_elapsed));

        if let Some(parent) = self.nodes.get_mut(parent_id) {
            parent.last_rebased_scaffold_commit = parent_scaffold_commit;
            parent.active_children.extend(spawned_ids);
        }
        let budget_slots: Vec<KvSlotId> = self.lru_gpu_slots.clone();
        self.touch_gpu_slots(worker, &budget_slots[..budget_slots.len().min(1)])?;

        Ok(format!(
            "spawned {} subagent(s): {}",
            spawned_labels.len(),
            spawned_labels.join(", ")
        ))
    }
}
