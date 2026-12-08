use super::*;

impl<P: GuestExecPort> ActorScheduler<P> {
    pub(in crate::scheduler::engine) fn touch_gpu_slots<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        pinned: &[KvSlotId],
    ) -> Result<(), SchedulerError> {
        for slot in pinned.iter().rev() {
            self.lru_gpu_slots.retain(|s| s != slot);
            self.lru_gpu_slots.insert(0, slot.clone());
        }
        let live_slots: BTreeSet<KvSlotId> = self
            .nodes
            .values()
            .filter(|n| {
                matches!(
                    n.status,
                    ActorRunStatus::Runnable
                        | ActorRunStatus::WaitingForChildren
                        | ActorRunStatus::SuspendedOnParent
                )
            })
            .map(|n| n.kv_slot.clone())
            .collect();
        self.lru_gpu_slots.retain(|s| live_slots.contains(s));
        let budget = self
            .config
            .max_concurrent_gpu_slots
            .max(1)
            .max(pinned.len());
        let resident: Vec<KvSlotId> = self.lru_gpu_slots.iter().take(budget).cloned().collect();
        worker.page_inactive_slots(resident)?;
        Ok(())
    }

    pub(in crate::scheduler::engine) fn refresh_actor_epistemic_pressure(
        &mut self,
        actor_id: &ActorNodeId,
    ) {
        let has_suspended = self
            .nodes
            .get(actor_id)
            .map(|n| n.active_children.clone())
            .unwrap_or_default()
            .iter()
            .any(|cid| {
                self.nodes
                    .get(cid)
                    .is_some_and(|c| c.status == ActorRunStatus::SuspendedOnParent)
            });
        let soft_cap = self.config.soft_fold_context_tokens;
        let hard_cap = self.config.hard_fold_context_tokens;
        if let Some(node) = self.nodes.get_mut(actor_id) {
            let total_tokens = flatten_token_tape(&node.episode.context_tree).total_tokens;
            let collapsible = count_turn_records_in_tree(&node.episode.context_tree);
            node.episode.epistemic.collapsible_turns = collapsible;
            node.episode.epistemic.has_suspended_children = has_suspended;
            node.episode.epistemic.context_pressure = if matches!(
                node.episode.wire_profile,
                portia_core::exo::ExoWireProfile::TmlNativeBash
                    | portia_core::exo::ExoWireProfile::TmlNativeTools
            ) {
                crate::automaton::ContextPressure::Normal
            } else {
                classify_context_pressure(
                    total_tokens,
                    node.episode.epistemic.turns_elapsed,
                    collapsible,
                    node.episode.epistemic.consecutive_folds,
                    soft_cap,
                    hard_cap,
                )
            };
        }
    }

    pub(in crate::scheduler::engine) fn drop_actor_kv_slot<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        slot: &KvSlotId,
    ) -> Result<(), SchedulerError> {
        self.lru_gpu_slots.retain(|s| s != slot);
        let _ = worker.drop_kv_slot(slot.as_str())?;
        Ok(())
    }

    pub(in crate::scheduler::engine) async fn cancel_descendant_subtree<
        W: WorkerTransport + ?Sized,
    >(
        &mut self,
        worker: &mut W,
        supervisor_id: &ActorNodeId,
    ) -> Result<(), SchedulerError> {
        let mut stack = vec![supervisor_id.clone()];
        let mut to_cancel = Vec::new();
        while let Some(sup_id) = stack.pop() {
            let children = self
                .nodes
                .get_mut(&sup_id)
                .map(|n| std::mem::take(&mut n.active_children))
                .unwrap_or_default();
            for cid in children {
                stack.push(cid.clone());
                to_cancel.push(cid);
            }
        }
        for cid in to_cancel {
            let slot_opt = self.nodes.get_mut(&cid).map(|c| {
                c.status = ActorRunStatus::Cancelled;
                c.kv_slot.clone()
            });
            if let Some(slot) = slot_opt {
                self.drop_actor_kv_slot(worker, &slot)?;
            }
            self.sandbox
                .cleanup_child_workspace(cid.actor_id(), None)
                .await?;
        }
        Ok(())
    }

    pub(in crate::scheduler::engine) fn maybe_inject_soft_high_water_warning(
        &self,
        actor_id: &ActorNodeId,
        completed: &CompletedRelayTurn<InklingExoIsaProtocol>,
        outcome: &mut ExoToolOutcome,
    ) {
        let soft_cap = self.config.soft_fold_context_tokens;
        let hard_cap = self.config.hard_fold_context_tokens;
        if soft_cap == 0 {
            return;
        }
        let Some(node) = self.nodes.get(actor_id) else {
            return;
        };
        let next_collapsible = count_turn_records_in_tree(&node.episode.context_tree) + 1;
        if next_collapsible < 2 {
            return;
        }
        let existing_tokens = flatten_token_tape(&node.episode.context_tree).total_tokens;
        let action_tokens: usize = completed.spans.iter().map(|s| s.token_ids.len()).sum();
        let approx_kv = existing_tokens + action_tokens;
        let plate_payload = outcome
            .format_plate24b_payload(TurnId(node.episode.epistemic.turns_elapsed), approx_kv);
        let ExoToolOutcome::Ok {
            rendered_wire_body, ..
        } = outcome
        else {
            return;
        };
        let obs_tokens_est = match encode_plain_internal(self.bpe_encoder.as_ref(), &plate_payload)
        {
            Ok(b_bpe) => FramedWireTokens::frame_role_text(ExoRoleEnvelope::Tool, &b_bpe).len(),
            Err(_) => plate_payload.len() / 3 + 6,
        };
        let projected = existing_tokens + action_tokens + obs_tokens_est;
        if projected < soft_cap {
            return;
        }
        let footer = if hard_cap > 0 && projected >= hard_cap {
            format!(
                "[context_pressure=hard_fold_required tokens={projected}/{hard_cap} -- next turn requires fold to compact stale turns]"
            )
        } else if hard_cap > 0 {
            format!(
                "[context_pressure=soft_high_water tokens={projected}/{hard_cap} -- run fold soon to compact stale turns]"
            )
        } else {
            format!(
                "[context_pressure=soft_high_water tokens={projected} -- run fold soon to compact stale turns]"
            )
        };
        *rendered_wire_body = ObservationBudgeter::budget_with_preserved_footer(
            rendered_wire_body,
            &footer,
            MAX_OBSERVATION_BYTES,
            MAX_SINGLE_READ_LINE_BYTES,
        );
    }

    pub(in crate::scheduler::engine) fn select_next_actor(
        &mut self,
    ) -> Result<Option<ActorNodeId>, SchedulerError> {
        if self.is_root_terminal() {
            return Ok(None);
        }
        let awake_budget = self.supervisor_awake_budget();

        // Wake any `WaitingForChildren` supervisor that received an inbound mailbox message.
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

        // Priority 0: Explicit operator-staged turn injection (`pending_turn_actuation`).
        for id in &self.spawn_order {
            if let Some(node) = self.nodes.get(id) {
                if node.status == ActorRunStatus::Runnable
                    && node.episode.pending_turn_actuation.is_some()
                {
                    return Ok(Some(id.clone()));
                }
            }
        }

        // Priority 1: Runnable supervisor with active children (`!active_children.is_empty()`),
        // pending inbound mailbox, or a child suspended on it (`blocking=true`).
        for id in &self.spawn_order {
            let Some(node) = self.nodes.get(id) else {
                continue;
            };
            if node.status != ActorRunStatus::Runnable {
                continue;
            }
            let has_suspended_child = node.active_children.iter().any(|cid| {
                self.nodes
                    .get(cid)
                    .is_some_and(|c| c.status == ActorRunStatus::SuspendedOnParent)
            });
            if !node.active_children.is_empty()
                || !node.inbound_mailbox.is_empty()
                || has_suspended_child
            {
                return Ok(Some(id.clone()));
            }
        }

        // Priority 2: Deepest runnable actor (subagents before supervisors).
        let mut best: Option<(u32, ActorNodeId)> = None;
        for id in &self.spawn_order {
            if let Some(node) = self.nodes.get(id) {
                if node.status == ActorRunStatus::Runnable {
                    let replace = match &best {
                        None => true,
                        Some((best_depth, _)) => node.depth > *best_depth,
                    };
                    if replace {
                        best = Some((node.depth, id.clone()));
                    }
                }
            }
        }
        if let Some((_, chosen)) = best {
            return Ok(Some(chosen));
        }

        let suspended_actors = self
            .nodes
            .values()
            .filter(|n| {
                matches!(
                    n.status,
                    ActorRunStatus::WaitingForChildren | ActorRunStatus::SuspendedOnParent
                )
            })
            .count();
        Err(SchedulerError::DeadlockedActors { suspended_actors })
    }

    pub(in crate::scheduler::engine) fn drain_actor_mailbox<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        actor_id: &ActorNodeId,
    ) -> Result<(), SchedulerError> {
        let (slot, cur_turns_elapsed, pending) = {
            let Some(node) = self.nodes.get_mut(actor_id) else {
                return Err(SchedulerError::UnknownActor {
                    actor: actor_id.clone(),
                });
            };
            if node.inbound_mailbox.is_empty() {
                return Ok(());
            }
            (
                node.kv_slot.clone(),
                node.episode.epistemic.turns_elapsed,
                std::mem::take(&mut node.inbound_mailbox),
            )
        };

        self.touch_gpu_slots(worker, std::slice::from_ref(&slot))?;
        worker.select_kv_slot(slot.as_str());

        let mut saw_parent_directive = false;
        for msg in pending {
            if matches!(msg, SupervisorMailboxMsg::FromParent { .. }) {
                saw_parent_directive = true;
            }
            let (role, title, header_tag, body) = format_mailbox_envelope(&msg);
            let header_bpe = encode_plain_internal(self.bpe_encoder.as_ref(), &header_tag)?;
            let body_bpe = encode_plain_internal(self.bpe_encoder.as_ref(), &body)?;
            let framed = FramedWireTokens::frame_exo_role_obs(role, &header_bpe, &body_bpe);
            let wire = format!(
                "{}{header_tag}<|content_text|>{body}<|end_message|>",
                role.token_str()
            );
            prefill_framed_tokens_or_fallback(
                worker,
                CartridgeBank::Base,
                PenOwner::HarnessPen,
                &framed,
                wire.clone(),
                KvPrefillDisposition::AppendIntraTurnKv,
            )?;
            if let Some(node) = self.nodes.get_mut(actor_id) {
                node.episode.context_tree.children.push(RoseTree {
                    label: ContextNode::FoldedSection {
                        title,
                        markdown_body: body,
                        wire_text: wire,
                        tokens: framed,
                        post_node_snapshot: None,
                    },
                    children: Vec::new(),
                });
            }
        }

        if saw_parent_directive {
            self.sandbox
                .advance_actor_rewind_floor(actor_id.actor_id(), TurnId(cur_turns_elapsed));
        }
        Ok(())
    }

    pub(in crate::scheduler::engine) fn select_runnable_sibling_leaf_batch(
        &mut self,
    ) -> Vec<ActorNodeId> {
        if self.is_root_terminal()
            || self
                .nodes
                .values()
                .any(|n| n.episode.pending_turn_actuation.is_some())
        {
            return Vec::new();
        }
        let remaining_budget = usize::try_from(
            self.config
                .max_total_turns
                .saturating_sub(self.total_turns_executed),
        )
        .unwrap_or(usize::MAX);
        let batch_cap = self
            .config
            .max_sibling_batch_size
            .max(1)
            .min(self.config.max_concurrent_gpu_slots.max(1));
        let max_batch = batch_cap.min(remaining_budget);
        if max_batch < 2 {
            return Vec::new();
        }
        let awake_budget = self.supervisor_awake_budget();

        // Wake any `WaitingForChildren` supervisor that received an inbound mailbox message.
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

        // Yield to sequential `step_next_turn` whenever a runnable supervisor has active children
        // (e.g. processing `msg_parent(blocking=false)` across `Read -> Edit -> Commit -> MsgSubagent`),
        // pending mail, or a child blocked on `SuspendedOnParent`.
        for id in &self.spawn_order {
            let Some(node) = self.nodes.get(id) else {
                continue;
            };
            if node.status != ActorRunStatus::Runnable {
                continue;
            }
            let has_suspended_child = node.active_children.iter().any(|cid| {
                self.nodes
                    .get(cid)
                    .is_some_and(|c| c.status == ActorRunStatus::SuspendedOnParent)
            });
            if !node.active_children.is_empty()
                || !node.inbound_mailbox.is_empty()
                || has_suspended_child
            {
                return Vec::new();
            }
        }

        // Group runnable leaf actors (`active_children.is_empty()`) by `(parent_id, group_key)`
        // where `Speculative` forks keep their distinct `fork_batch_id` (`B8`).
        let mut groups_by_parent: BTreeMap<(ActorNodeId, u64), (u32, usize, Vec<ActorNodeId>)> =
            BTreeMap::new();
        for (ord_idx, id) in self.spawn_order.iter().enumerate() {
            let Some(node) = self.nodes.get(id) else {
                continue;
            };
            if node.status != ActorRunStatus::Runnable || !node.active_children.is_empty() {
                continue;
            }
            let Some(ref parent_id) = node.parent else {
                continue;
            };
            let group_batch = if node.fork_kind == ExoForkKind::Speculative {
                node.fork_batch_id.max(1)
            } else {
                0
            };
            let entry = groups_by_parent
                .entry((parent_id.clone(), group_batch))
                .or_insert_with(|| (node.depth, ord_idx, Vec::new()));
            entry.2.push(id.clone());
        }

        let mut best_group: Option<(u32, usize, Vec<ActorNodeId>)> = None;
        for (_, (depth, first_ord, members)) in groups_by_parent {
            if members.len() < 2 {
                continue;
            }
            let replace = match &best_group {
                None => true,
                Some((best_depth, best_ord, _)) => {
                    depth > *best_depth || (depth == *best_depth && first_ord < *best_ord)
                }
            };
            if replace {
                best_group = Some((depth, first_ord, members));
            }
        }

        match best_group {
            Some((_, _, mut siblings)) => {
                siblings.truncate(max_batch);
                siblings
            }
            None => Vec::new(),
        }
    }
}
