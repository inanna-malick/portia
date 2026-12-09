use super::*;

impl<P: GuestExecPort> ActorScheduler<P> {
    pub(in crate::scheduler::engine) fn prefill_tool_observation_on_slot<
        W: WorkerTransport + ?Sized,
    >(
        worker: &mut W,
        kv_slot: &KvSlotId,
        turn_id: TurnId,
        kv_seq_len: usize,
        obs_tokens: &FramedWireTokens,
        outcome: &ExoToolOutcome,
    ) -> Result<(), SchedulerError> {
        let obs_bank = outcome.observation_prefill_bank(Some(obs_tokens));
        let fallback_wire = outcome.format_plate24b_wire_envelope(turn_id, kv_seq_len);
        worker.select_kv_slot(kv_slot.as_str());
        prefill_framed_tokens_or_fallback(
            worker,
            obs_bank,
            PenOwner::HarnessPen,
            obs_tokens,
            fallback_wire,
            KvPrefillDisposition::AppendIntraTurnKv,
        )?;
        Ok(())
    }

    pub(in crate::scheduler::engine) async fn prepare_actor_turn_spec<
        W: WorkerTransport + ?Sized,
    >(
        &mut self,
        worker: &mut W,
        actor_id: &ActorNodeId,
    ) -> Result<PreparedActorTurn, SchedulerError> {
        self.sandbox.select_actor(actor_id.actor_id())?;
        self.drain_actor_mailbox(worker, actor_id)?;
        self.refresh_actor_epistemic_pressure(actor_id);

        let pre_digest = self.sandbox.tracked_tree_digest().await?;
        let (
            parent_actor_id,
            kv_slot,
            turn_idx_u32,
            role_stance,
            pre_turn_episode_state,
            mut turn_spec,
        ) = {
            let Some(node) = self.nodes.get_mut(actor_id) else {
                return Err(SchedulerError::UnknownActor {
                    actor: actor_id.clone(),
                });
            };
            revalidate_posture(
                &self.sandbox,
                &pre_digest,
                &mut node.episode.epistemic.posture,
            );
            let t_u32 = node.episode.epistemic.turns_elapsed;
            let t_usize = usize::try_from(t_u32).unwrap_or(usize::MAX);
            let mut spec = node.episode.open_turn_spec(t_usize).map_err(|err| {
                HarnessInternalError::SchemaLowering {
                    detail: err.to_string(),
                }
            })?;
            spec.kv_slot = Some(node.kv_slot.clone());
            let eff_notebook = node.episode.tml_notebook.effective();
            let use_moving_watermark = node.episode.wire_profile
                == portia_core::exo::ExoWireProfile::TmlNativeTools
                && eff_notebook.decay_aged_reads_to_skeleton
                && !super::tml_notebook::tree_has_unfolded_eligible_read(
                    &node.episode.context_tree,
                    &eff_notebook,
                );
            let pre_snap_name = if use_moving_watermark {
                format!("{}_watermark_pre_t{t_u32}", node.kv_slot)
            } else {
                format!("{}_pre_t{t_u32}", node.kv_slot)
            };
            spec.save_pre_turn_snapshot = Some(SnapshotId::new(pre_snap_name));
            spec.save_post_turn_snapshot = None;
            let mut pre_ep = node.episode.clone();
            pre_ep.pending_turn_actuation = None;
            (
                node.parent.as_ref().map(|p| p.actor_id().clone()),
                node.kv_slot.clone(),
                t_u32,
                node.episode.epistemic.role_stance,
                pre_ep,
                spec,
            )
        };

        if let Some(ref vault_dir) = self.deflation_vault_dir {
            if let Some(ref mut def) = turn_spec.visit41_deflator {
                if !def.prior_whitened_vectors.is_empty() {
                    let (sha16, st_path) = persist_deflation_basis_safetensors(
                        vault_dir,
                        &def.prior_whitened_vectors,
                    )?;
                    def.prior_whitened_vectors.clear();
                    def.spec_sha16 = Some(sha16);
                    def.safetensors_path = Some(st_path);
                }
            }
        }

        if let Some(ref bundle_dir) = self.config.capture_bundle_dir {
            let bundle_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(bundle_dir);
            if let Some(parent) = bundle_paths
                .states_safetensors
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
            {
                std::fs::create_dir_all(parent).map_err(HarnessInternalError::GuestIo)?;
            }
            if !self.config.capture_anchor_kinds.is_empty() {
                turn_spec.capture_anchor_kinds = self.config.capture_anchor_kinds.clone();
            } else if turn_spec.capture_anchor_kinds.is_empty() {
                turn_spec.capture_anchor_kinds =
                    turn_spec.wire_profile.default_capture_anchor_kinds().to_vec();
            }
            turn_spec.states_safetensors_out = Some(bundle_paths.states_safetensors);
        }

        let pre_snap = turn_spec.save_pre_turn_snapshot.clone();
        let post_snap = turn_spec.save_post_turn_snapshot.clone();

        Ok(PreparedActorTurn {
            actor_id: actor_id.clone(),
            parent_actor_id,
            kv_slot,
            turn_idx_u32,
            role_stance,
            pre_turn_episode_state,
            pre_digest_op_id: pre_digest.jj_op_id,
            pre_digest_commit_id: pre_digest.jj_commit_id,
            pre_snap,
            post_snap,
            turn_spec,
        })
    }
}
