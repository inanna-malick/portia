use super::*;

impl<P: GuestExecPort> ActorScheduler<P> {
    pub(in crate::scheduler::engine) async fn dispatch_subagent_directive(
        &mut self,
        actor_id: &ActorNodeId,
        msg_req: crate::types::MsgSubagentRequest,
        scheduler_turn_outcome: &mut ActorTurnOutcome,
    ) -> Result<(Option<ExoToolCall>, ExoToolOutcome), SchedulerError> {
        // First rebase active children if parent sealed an updated `@scaffold` commit!
        self.rebase_children_if_parent_advanced(actor_id).await?;

        let active_children = self
            .nodes
            .get(actor_id)
            .map(|n| n.active_children.clone())
            .ok_or_else(|| SchedulerError::UnknownActor {
                actor: actor_id.clone(),
            })?;

        let call_val = ExoToolCall::MsgSubagent(msg_req.clone());
        let mut resolved_targets: Vec<ActorNodeId> =
            Vec::with_capacity(msg_req.to.as_slice().len());
        let mut target_err: Option<ModelVisibleToolError> = None;

        for target_raw in msg_req.to.as_slice() {
            let exact = ActorNodeId(target_raw.clone());
            if active_children.contains(&exact) {
                resolved_targets.push(exact);
                continue;
            }
            if let Ok(rel_child) = Self::resolve_child_actor_id(actor_id, target_raw.as_str()) {
                if active_children.contains(&rel_child) {
                    resolved_targets.push(rel_child);
                    continue;
                }
            }
            let active_list = active_children
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            target_err = Some(ModelVisibleToolError::SupervisionRejected {
                        tool: ExoChannel::MsgSubagent.as_str().to_string(),
                        detail: format!(
                            "unknown or inactive child subagent `{target_raw}`; active_children=[{active_list}]"
                        ),
                    });
            break;
        }

        // Validate monotonic `grant_paths` attenuation (`child ⊆ parent.lease`,
        // `!parent_posture.is_dirty()`, non-`Reviewer`) and sibling disjointness before
        // mutating any leases or mailboxes!
        if target_err.is_none() && !msg_req.grant_paths.is_empty() {
            let (parent_lease, parent_posture) = {
                let Some(pnode) = self.nodes.get(actor_id) else {
                    return Err(SchedulerError::UnknownActor {
                        actor: actor_id.clone(),
                    });
                };
                (pnode.lease.clone(), pnode.episode.epistemic.posture)
            };
            let mut updated_leases: Vec<(ActorNodeId, ExoForkKind, u64, WorkspaceLease)> =
                Vec::new();
            for sib_id in &active_children {
                let Some(sib_node) = self.nodes.get(sib_id) else {
                    continue;
                };
                let next_lease = if resolved_targets.contains(sib_id) {
                    let sibling_stance = sib_node.episode.epistemic.role_stance;
                    // `Reviewer` keeps the rigid caste grant ban; every other stance routes through
                    // the capability-governed hylo grant so a zero-write-lease helper
                    // (`owned_paths: []`) can receive `grant_paths` once the parent is clean.
                    let attenuation = if sibling_stance == ExoRoleStance::Reviewer {
                        AttenuatedChildLease::for_subagent_grant(
                            actor_id,
                            &parent_lease,
                            parent_posture,
                            sib_id,
                            sibling_stance,
                            &sib_node.lease,
                            &msg_req.grant_paths,
                        )
                    } else {
                        AttenuatedChildLease::for_hylo_grant(
                            actor_id,
                            &parent_lease,
                            parent_posture,
                            sib_id,
                            &sib_node.lease,
                            &msg_req.grant_paths,
                        )
                    };
                    match attenuation {
                        Ok(att) => att.into_lease(),
                        Err(
                            att_err @ (SchedulerError::LeaseAttenuationViolation { .. }
                            | SchedulerError::DirtyParentWritableFork { .. }),
                        ) => {
                            target_err = Some(ModelVisibleToolError::SupervisionRejected {
                                tool: ExoChannel::MsgSubagent.as_str().to_string(),
                                detail: att_err.to_string(),
                            });
                            break;
                        }
                        Err(other) => return Err(other),
                    }
                } else {
                    sib_node.lease.clone()
                };
                updated_leases.push((
                    sib_id.clone(),
                    sib_node.fork_kind,
                    sib_node.fork_batch_id,
                    next_lease,
                ));
            }
            if target_err.is_none() {
                match validate_disjoint_grouped_sibling_leases(&updated_leases) {
                    Ok(()) => {
                        for (sib_id, _, _, next_lease) in updated_leases {
                            self.sandbox
                                .set_actor_lease(sib_id.actor_id(), next_lease.clone())?;
                            if let Some(sib_node) = self.nodes.get_mut(&sib_id) {
                                sib_node.episode.epistemic.has_writable_paths =
                                    next_lease.has_writable_paths();
                                sib_node.lease = next_lease;
                            }
                        }
                    }
                    Err(SchedulerError::OverlappingOwnedPaths { left, right, path }) => {
                        target_err = Some(ModelVisibleToolError::SupervisionRejected {
                                    tool: ExoChannel::MsgSubagent.as_str().to_string(),
                                    detail: format!(
                                        "`grant_paths` creates overlapping `owned_paths` between `{left}` and `{right}` on `{path}`"
                                    ),
                                });
                    }
                    Err(other) => return Err(other),
                }
            }
        }

        Ok(if let Some(rej_err) = target_err {
            (
                Some(call_val),
                ExoToolOutcome::ModelError {
                    channel: ExoChannel::MsgSubagent,
                    error: rej_err,
                },
            )
        } else {
            for target_id in &resolved_targets {
                if let Some(child_node) = self.nodes.get_mut(target_id) {
                    let child_turns = child_node.episode.epistemic.turns_elapsed;
                    child_node
                        .inbound_mailbox
                        .push(SupervisorMailboxMsg::FromParent {
                            from: actor_id.clone(),
                            directive: msg_req.directive.clone(),
                            granted_paths: msg_req.grant_paths.clone(),
                        });
                    if child_node.status == ActorRunStatus::SuspendedOnParent {
                        child_node.status = ActorRunStatus::Runnable;
                    }
                    self.sandbox
                        .advance_actor_rewind_floor(target_id.actor_id(), TurnId(child_turns));
                }
            }

            let still_has_suspended = active_children.iter().any(|cid| {
                self.nodes
                    .get(cid)
                    .is_some_and(|c| c.status == ActorRunStatus::SuspendedOnParent)
            });
            self.sandbox.select_actor(actor_id.actor_id())?;
            let digest = self.sandbox.tracked_tree_digest().await?;
            let out = ExoToolOutcome::Ok {
                channel: ExoChannel::MsgSubagent,
                rendered_wire_body: format!(
                    "dispatched directive to {} subagent(s)",
                    resolved_targets.len()
                ),
                exit_code: None,
                tracked_tree_mutated: false,
                tracked_diff_nonempty_vs_base: digest.non_empty_vs_base,
                verification_passed: false,
                touched_paths: Vec::new(),
            };
            if let Some(parent_node) = self.nodes.get_mut(actor_id) {
                parent_node.supervisor_awake_turn_budget = 0;
                if !parent_node.active_children.is_empty()
                    && !still_has_suspended
                    && parent_node.inbound_mailbox.is_empty()
                {
                    parent_node.status = ActorRunStatus::WaitingForChildren;
                }
            }
            *scheduler_turn_outcome = ActorTurnOutcome::SentSubagentMessages {
                parent: actor_id.clone(),
                request: msg_req,
            };
            (Some(call_val), out)
        })
    }
}
