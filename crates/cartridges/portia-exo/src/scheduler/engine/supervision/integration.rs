use super::*;

impl<P: GuestExecPort> ActorScheduler<P> {
    pub(in crate::scheduler::engine) async fn finalize_ready_child_batch_for_parent(
        &mut self,
        parent_id: &ActorNodeId,
    ) -> Result<bool, SchedulerError> {
        let should_finalize = self.nodes.get(parent_id).is_some_and(|p| {
            p.active_children.is_empty() && !p.completed_unmerged_children.is_empty()
        });
        if !should_finalize {
            return Ok(false);
        }

        let batch = self
            .nodes
            .get_mut(parent_id)
            .map(|p| std::mem::take(&mut p.completed_unmerged_children))
            .unwrap_or_default();

        // Separate 0-edit / `Reviewer` children (`sha == scaffold_commit_id` or `0` writable paths)
        // from children that actually produced tracked commits to merge!
        let mut merge_commit_pairs: Vec<(ActorId, String)> = Vec::new();
        for (cid, _, sha) in &batch {
            let (has_writable, scaffold_sha) = self
                .nodes
                .get(cid)
                .map(|n| {
                    (
                        n.lease.has_writable_paths(),
                        n.last_rebased_scaffold_commit.clone(),
                    )
                })
                .unwrap_or((true, String::new()));
            if has_writable && *sha != scaffold_sha {
                merge_commit_pairs.push((cid.actor_id().clone(), sha.clone()));
            }
        }

        if merge_commit_pairs.is_empty() {
            for (cid, _, _) in &batch {
                self.sandbox
                    .cleanup_child_workspace(cid.actor_id(), None)
                    .await?;
            }
            self.sandbox.select_actor(parent_id.actor_id())?;
            let parent_digest = self.sandbox.tracked_tree_digest().await?;
            if let Some(parent_node) = self.nodes.get_mut(parent_id) {
                parent_node.episode.epistemic = advance(
                    parent_node.episode.epistemic.clone(),
                    &ExoTransitionEvent::SubagentIntegrated {
                        remaining_active_children: 0,
                        tracked_diff_nonempty_vs_base: false,
                    },
                )?;
                parent_node.last_rebased_scaffold_commit = parent_digest.jj_commit_id;
                for (cid, resp, sha) in batch {
                    parent_node
                        .inbound_mailbox
                        .push(SupervisorMailboxMsg::ChildCompleted {
                            child: cid,
                            summary: resp.summary,
                            merged_paths: resp.changed_paths,
                            jj_commit_id: sha,
                        });
                }
                parent_node.supervisor_awake_turn_budget = 0;
                parent_node.status = ActorRunStatus::Runnable;
            }
            return Ok(true);
        }

        let parent_before_digest = self
            .sandbox
            .actor_tracked_tree_digest(parent_id.actor_id())
            .await?;
        let merge_msg = format!(
            "octo-merge {} subagent(s) into {}",
            merge_commit_pairs.len(),
            parent_id
        );
        let merge_out = self
            .sandbox
            .octo_merge_children(parent_id.actor_id(), &merge_commit_pairs, &merge_msg)
            .await?;

        if merge_out.has_conflicts {
            // `octo_merge_children` already rolled back the parent workspace actor-locally!
            for (cid, _, _) in &batch {
                self.sandbox
                    .cleanup_child_workspace_preserving_bookmark(cid.actor_id())
                    .await?;
            }
            self.sandbox.select_actor(parent_id.actor_id())?;
            let parent_digest = self.sandbox.tracked_tree_digest().await?;
            let unmerged_children: Vec<(ActorNodeId, String, String)> = batch
                .into_iter()
                .map(|(cid, resp, sha)| (cid, sha, resp.summary))
                .collect();
            if let Some(parent_node) = self.nodes.get_mut(parent_id) {
                parent_node.episode.epistemic = advance(
                    parent_node.episode.epistemic.clone(),
                    &ExoTransitionEvent::SubagentIntegrated {
                        remaining_active_children: 0,
                        tracked_diff_nonempty_vs_base: true,
                    },
                )?;
                parent_node.last_rebased_scaffold_commit = parent_digest.jj_commit_id;
                parent_node
                    .inbound_mailbox
                    .push(SupervisorMailboxMsg::ChildMergeConflict {
                        children: unmerged_children,
                        conflicted_paths: merge_out.conflicted_paths,
                    });
                parent_node.supervisor_awake_turn_budget = 0;
                parent_node.status = ActorRunStatus::Runnable;
            }
            return Ok(true);
        }

        for (cid, _, _) in &batch {
            self.sandbox
                .cleanup_child_workspace(cid.actor_id(), None)
                .await?;
        }
        self.sandbox.select_actor(parent_id.actor_id())?;
        let parent_after_digest = self.sandbox.tracked_tree_digest().await?;
        let child_changed_parent_tree = parent_after_digest.diff_sha256
            != parent_before_digest.diff_sha256
            && parent_after_digest.non_empty_vs_base;

        if let Some(parent_node) = self.nodes.get_mut(parent_id) {
            parent_node.episode.epistemic = advance(
                parent_node.episode.epistemic.clone(),
                &ExoTransitionEvent::SubagentIntegrated {
                    remaining_active_children: 0,
                    tracked_diff_nonempty_vs_base: child_changed_parent_tree,
                },
            )?;
            parent_node.last_rebased_scaffold_commit = parent_after_digest.jj_commit_id;
            for (cid, resp, sha) in batch {
                parent_node
                    .inbound_mailbox
                    .push(SupervisorMailboxMsg::ChildCompleted {
                        child: cid,
                        summary: resp.summary,
                        merged_paths: resp.changed_paths,
                        jj_commit_id: sha,
                    });
            }
            parent_node.supervisor_awake_turn_budget = 0;
            parent_node.status = ActorRunStatus::Runnable;
        }
        Ok(true)
    }

    pub(in crate::scheduler::engine) async fn integrate_completed_child<
        W: WorkerTransport + ?Sized,
    >(
        &mut self,
        worker: &mut W,
        child_id: &ActorNodeId,
        response: &RespondRequest,
    ) -> Result<(), SchedulerError> {
        let (
            parent_id_opt,
            child_slot,
            fork_kind,
            child_fork_batch_id,
            child_writable,
            child_posture,
        ) = {
            let Some(child_node) = self.nodes.get(child_id) else {
                return Err(SchedulerError::UnknownActor {
                    actor: child_id.clone(),
                });
            };
            (
                child_node.parent.clone(),
                child_node.kv_slot.clone(),
                child_node.fork_kind,
                child_node.fork_batch_id,
                child_node.lease.has_writable_paths(),
                child_node.episode.epistemic.posture,
            )
        };

        if fork_kind == ExoForkKind::Speculative
            && child_writable
            && child_posture != WorktreePosture::VerifiedDiff
        {
            return Err(SchedulerError::Harness(
                HarnessInternalError::InvalidStateTransition {
                    detail: format!(
                        "writable speculative child `{child_id}` attempted to integrate without VerifiedDiff posture ({child_posture:?})"
                    ),
                },
            ));
        }

        let child_commit = self
            .sandbox
            .actor_effective_commit(child_id.actor_id())
            .await?;

        if let Some(child_node) = self.nodes.get_mut(child_id) {
            child_node.status = ActorRunStatus::Completed {
                summary: response.summary.clone(),
                changed_paths: response.changed_paths.clone(),
                jj_commit_id: child_commit.clone(),
            };
        }

        let Some(parent_id) = parent_id_opt else {
            return Ok(());
        };

        self.drop_actor_kv_slot(worker, &child_slot)?;

        // Speculative forks (`B8`): first verified `Respond` wins and cancels ONLY sibling
        // speculative slots sharing the same `fork_batch_id`, preserving independent `Subtasks`
        // and any other speculative groups!
        if fork_kind == ExoForkKind::Speculative {
            let sibling_losers: Vec<(ActorNodeId, KvSlotId)> = {
                let Some(parent_node) = self.nodes.get(&parent_id) else {
                    return Err(SchedulerError::UnknownActor { actor: parent_id });
                };
                parent_node
                    .active_children
                    .iter()
                    .filter(|cid| *cid != child_id)
                    .filter_map(|cid| {
                        let n = self.nodes.get(cid)?;
                        let same_group = n.fork_kind == ExoForkKind::Speculative
                            && n.fork_batch_id == child_fork_batch_id;
                        same_group.then(|| (cid.clone(), n.kv_slot.clone()))
                    })
                    .collect()
            };
            let loser_ids: BTreeSet<ActorNodeId> =
                sibling_losers.iter().map(|(id, _)| id.clone()).collect();
            for (loser_id, loser_slot) in sibling_losers {
                self.cancel_descendant_subtree(worker, &loser_id).await?;
                self.drop_actor_kv_slot(worker, &loser_slot)?;
                if let Some(loser_node) = self.nodes.get_mut(&loser_id) {
                    loser_node.status = ActorRunStatus::Cancelled;
                }
                self.sandbox
                    .cleanup_child_workspace(loser_id.actor_id(), None)
                    .await?;
            }
            let same_group_completed: BTreeSet<ActorNodeId> = self
                .nodes
                .iter()
                .filter(|&(nid, n)| {
                    nid != child_id
                        && n.parent.as_ref() == Some(&parent_id)
                        && n.fork_kind == ExoForkKind::Speculative
                        && n.fork_batch_id == child_fork_batch_id
                })
                .map(|(nid, _)| nid.clone())
                .collect();
            for stale_id in &same_group_completed {
                self.sandbox
                    .cleanup_child_workspace(stale_id.actor_id(), None)
                    .await?;
            }
            if let Some(parent_node) = self.nodes.get_mut(&parent_id) {
                parent_node
                    .active_children
                    .retain(|cid| cid != child_id && !loser_ids.contains(cid));
                parent_node
                    .completed_unmerged_children
                    .retain(|(cid, _, _)| !same_group_completed.contains(cid));
                parent_node.completed_unmerged_children.push((
                    child_id.clone(),
                    response.clone(),
                    child_commit,
                ));
            }
        } else if let Some(parent_node) = self.nodes.get_mut(&parent_id) {
            parent_node.active_children.retain(|cid| cid != child_id);
            parent_node.completed_unmerged_children.push((
                child_id.clone(),
                response.clone(),
                child_commit,
            ));
        }

        let _ = self
            .finalize_ready_child_batch_for_parent(&parent_id)
            .await?;
        self.refresh_actor_epistemic_pressure(&parent_id);
        Ok(())
    }

    pub(in crate::scheduler::engine) async fn handle_child_escalation<
        W: WorkerTransport + ?Sized,
    >(
        &mut self,
        worker: &mut W,
        child_id: &ActorNodeId,
        escalation: &EscalateRequest,
    ) -> Result<(), SchedulerError> {
        let (parent_id_opt, child_slot) = {
            let Some(child_node) = self.nodes.get_mut(child_id) else {
                return Err(SchedulerError::UnknownActor {
                    actor: child_id.clone(),
                });
            };
            child_node.status = ActorRunStatus::Escalated {
                escalation: escalation.clone(),
            };
            (child_node.parent.clone(), child_node.kv_slot.clone())
        };

        self.cancel_descendant_subtree(worker, child_id).await?;

        let Some(parent_id) = parent_id_opt else {
            return Ok(());
        };
        self.drop_actor_kv_slot(worker, &child_slot)?;
        self.sandbox
            .cleanup_child_workspace(child_id.actor_id(), None)
            .await?;

        let (remaining_active, has_ready_completed_siblings) = {
            let Some(parent_node) = self.nodes.get_mut(&parent_id) else {
                return Err(SchedulerError::UnknownActor { actor: parent_id });
            };
            parent_node.active_children.retain(|cid| cid != child_id);
            parent_node
                .inbound_mailbox
                .push(SupervisorMailboxMsg::ChildEscalated {
                    child: child_id.clone(),
                    escalation: escalation.clone(),
                });
            let rem = u32::try_from(parent_node.active_children.len()).unwrap_or(0);
            (rem, !parent_node.completed_unmerged_children.is_empty())
        };

        // Never strand `completed_unmerged_children` when the last remaining active sibling escalates!
        if remaining_active == 0 && has_ready_completed_siblings {
            let _ = self
                .finalize_ready_child_batch_for_parent(&parent_id)
                .await?;
        } else {
            let awake_budget = self.supervisor_awake_budget();
            if let Some(parent_node) = self.nodes.get_mut(&parent_id) {
                parent_node.episode.epistemic = advance(
                    parent_node.episode.epistemic.clone(),
                    &ExoTransitionEvent::SubagentIntegrated {
                        remaining_active_children: remaining_active,
                        tracked_diff_nonempty_vs_base: false,
                    },
                )?;
                parent_node.supervisor_awake_turn_budget = if remaining_active > 0 {
                    awake_budget
                } else {
                    0
                };
                parent_node.status = ActorRunStatus::Runnable;
            }
        }
        self.refresh_actor_epistemic_pressure(&parent_id);
        Ok(())
    }
}
