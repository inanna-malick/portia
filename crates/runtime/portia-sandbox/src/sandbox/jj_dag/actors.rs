use super::*;

impl<P: GuestExecPort> JjSandbox<P> {
    #[must_use]
    pub fn port(&self) -> &P {
        &self.port
    }

    #[must_use]
    pub fn into_port(self) -> P {
        self.port
    }

    /// Authorize the host's exact direct-argv check in addition to standard test runners.
    pub fn set_configured_verification_argv(&mut self, argv: Option<NonEmptyVec<String>>) {
        self.configured_verification_argv = argv;
    }

    #[must_use]
    pub fn base_git_rev(&self) -> &str {
        &self.base_git_rev
    }

    #[must_use]
    pub fn active_actor(&self) -> &ActorId {
        &self.active_actor
    }

    #[must_use]
    pub fn actor_count(&self) -> usize {
        self.actors.len()
    }

    #[must_use]
    pub fn active_rel_dir(&self) -> &str {
        self.actors
            .get(&self.active_actor)
            .map_or(".", |entry| entry.rel_dir.as_str())
    }

    #[must_use]
    pub fn active_wired_env(&self) -> BTreeMap<String, String> {
        self.actors
            .get(&self.active_actor)
            .map_or_else(default_vcs_env, |entry| entry.wired_env.clone())
    }

    #[must_use]
    pub fn active_comparison_base_rev(&self) -> &str {
        self.actors
            .get(&self.active_actor)
            .map_or(self.base_git_rev.as_str(), |entry| {
                entry.comparison_base_rev.as_str()
            })
    }

    #[must_use]
    pub fn lease(&self) -> &WorkspaceLease {
        &self.lease
    }

    #[must_use]
    pub fn checkpoints(&self) -> &BTreeMap<TurnId, SealedCheckpoint> {
        &self.checkpoints
    }

    /// Whether this actor has sealed a successful check for the exact current tree.
    pub fn has_verification_for(&self, digest: &TrackedTreeDigest) -> bool {
        self.verified_receipt_for(digest).is_some()
    }

    pub(super) fn verified_receipt_for(
        &self,
        digest: &TrackedTreeDigest,
    ) -> Option<&VerificationReceipt> {
        self.checkpoints
            .values()
            .filter(|checkpoint| checkpoint.verifies_current_tree())
            .filter_map(|checkpoint| checkpoint.verification.as_ref())
            .find(|receipt| receipt.matches(digest))
    }

    /// Restore persisted per-turn [`SealedCheckpoint`] entries onto the active actor workspace.
    pub fn restore_checkpoints(&mut self, checkpoints: BTreeMap<TurnId, SealedCheckpoint>) {
        self.checkpoints = checkpoints.clone();
        self.checkpoints_by_actor
            .insert(self.active_actor.clone(), checkpoints);
    }

    /// Snapshot all per-actor workspace metadata and sealed checkpoints for warm `FlightSession` persistence (`R-2`).
    #[must_use]
    pub fn export_persisted_state(&self) -> PersistedSandboxState {
        let mut actors = self.actors.clone();
        if let Some(entry) = actors.get_mut(&self.active_actor) {
            entry.lease = self.lease.clone();
        }
        let mut checkpoints_by_actor = self.checkpoints_by_actor.clone();
        checkpoints_by_actor.insert(self.active_actor.clone(), self.checkpoints.clone());
        PersistedSandboxState {
            base_git_rev: self.base_git_rev.clone(),
            preserve_root_target_dir: self.preserve_root_target_dir,
            active_actor: self.active_actor.clone(),
            actors,
            checkpoints_by_actor,
        }
    }

    /// Rehydrate all persisted child/root actor workspace entries and per-actor checkpoints (`R-2`).
    pub fn restore_persisted_state(&mut self, persisted: PersistedSandboxState) {
        if !persisted.base_git_rev.trim().is_empty() {
            self.base_git_rev = persisted.base_git_rev;
        }
        self.preserve_root_target_dir = persisted.preserve_root_target_dir;
        let repo_root = self.port.workspace_root().to_path_buf();
        for (actor_id, mut entry) in persisted.actors {
            if entry.wired_env.is_empty() {
                let preserve_target = (entry.rel_dir.trim().is_empty()
                    || entry.rel_dir.trim() == ".")
                    && self.preserve_root_target_dir;
                entry.wired_env = build_actor_workspace_env_with_target(
                    &repo_root,
                    &entry.rel_dir,
                    preserve_target,
                );
            }
            self.actors.insert(actor_id, entry);
        }
        for (actor_id, ckpts) in persisted.checkpoints_by_actor {
            self.checkpoints_by_actor.insert(actor_id, ckpts);
        }
        let target_actor = if self.actors.contains_key(&persisted.active_actor) {
            persisted.active_actor
        } else {
            ActorId::root()
        };
        if let Some(active_entry) = self.actors.get(&target_actor).cloned() {
            self.active_actor = target_actor.clone();
            self.lease = active_entry.lease;
            self.checkpoints = self
                .checkpoints_by_actor
                .get(&target_actor)
                .cloned()
                .unwrap_or_default();
        }
    }

    /// Return the monotonic `rewind_floor` for `actor_id` (`TurnId(0)` initially; advances across
    /// inbound `MsgSubagent` directives and active `Fork`s so an actor cannot rewind past supervisor
    /// feedback or fork boundaries, `RC-2`).
    #[must_use]
    pub fn actor_rewind_floor(&self, actor_id: &ActorId) -> TurnId {
        self.actors
            .get(actor_id)
            .map_or(TurnId(0), |entry| entry.rewind_floor)
    }

    /// Monotonically raise `actor_id`'s `rewind_floor` to at least `min_turn` (`RC-2`).
    pub fn advance_actor_rewind_floor(&mut self, actor_id: &ActorId, min_turn: TurnId) {
        if let Some(entry) = self.actors.get_mut(actor_id) {
            if min_turn > entry.rewind_floor {
                entry.rewind_floor = min_turn;
            }
        }
    }

    /// Count sealed checkpoints in the active workspace at or above its monotonic `rewind_floor`.
    #[must_use]
    pub fn rewindable_checkpoints_count(&self) -> u32 {
        let floor = self.actor_rewind_floor(&self.active_actor);
        let eligible = self
            .checkpoints
            .keys()
            .filter(|&&turn| turn >= floor)
            .count();
        u32::try_from(eligible).unwrap_or(u32::MAX)
    }

    /// Execute `op` scoped to the currently active actor's workspace directory (`"."` for `root`,
    /// `/tmp/exo_ctl/<hash16>/ws/<slug>` for spawned child workspaces).
    pub async fn exec_active_guest_op(&self, op: GuestOp) -> Result<GuestOpReply, SandboxError> {
        let dir = self.active_rel_dir();
        if dir == "." || dir.trim().is_empty() {
            self.port.exec_guest_op(op).await
        } else {
            self.port
                .exec_guest_op(GuestOp::Scoped {
                    cwd: dir.to_string(),
                    op: Box::new(op),
                })
                .await
        }
    }

    fn flush_active_actor_state(&mut self) {
        if let Some(entry) = self.actors.get_mut(&self.active_actor) {
            entry.lease = self.lease.clone();
        }
        self.checkpoints_by_actor
            .insert(self.active_actor.clone(), self.checkpoints.clone());
    }

    /// Switch active actor context (`lease`, `checkpoints`, `rel_dir`, `wired_env`) in `O(1)`.
    pub fn select_actor(&mut self, actor_id: &ActorId) -> Result<(), SandboxError> {
        if &self.active_actor == actor_id {
            return Ok(());
        }
        let Some(target_entry) = self.actors.get(actor_id).cloned() else {
            return Err(SandboxError::JjFailure {
                op: Cow::Borrowed("select_actor"),
                detail: format!("unknown actor workspace `{actor_id}`"),
            });
        };
        self.flush_active_actor_state();
        self.active_actor = actor_id.clone();
        self.lease = target_entry.lease;
        self.checkpoints = self
            .checkpoints_by_actor
            .get(actor_id)
            .cloned()
            .unwrap_or_default();
        Ok(())
    }

    /// Update an actor's [`WorkspaceLease`] (e.g. `MsgSubagent` `grant_paths` lease widening).
    pub fn set_actor_lease(
        &mut self,
        actor_id: &ActorId,
        new_lease: WorkspaceLease,
    ) -> Result<(), SandboxError> {
        let Some(entry) = self.actors.get_mut(actor_id) else {
            return Err(SandboxError::JjFailure {
                op: Cow::Borrowed("set_actor_lease"),
                detail: format!("unknown actor workspace `{actor_id}`"),
            });
        };
        entry.lease = new_lease.clone();
        if &self.active_actor == actor_id {
            self.lease = new_lease;
        }
        Ok(())
    }

    /// Override an actor's diff comparison base (e.g. `base_git_rev` for `Reviewer` branches).
    pub fn set_actor_comparison_base(
        &mut self,
        actor_id: &ActorId,
        comparison_base_rev: impl Into<String>,
    ) -> Result<(), SandboxError> {
        let Some(entry) = self.actors.get_mut(actor_id) else {
            return Err(SandboxError::JjFailure {
                op: Cow::Borrowed("set_actor_comparison_base"),
                detail: format!("unknown actor workspace `{actor_id}`"),
            });
        };
        entry.comparison_base_rev = comparison_base_rev.into();
        Ok(())
    }

    /// Restore an actor's `scaffold_commit_id` (and optionally `comparison_base_rev`) after
    /// aborting a conflicted scaffold rebase.
    pub fn restore_actor_scaffold_rev(
        &mut self,
        actor_id: &ActorId,
        scaffold_rev: impl Into<String>,
        restore_comparison_base: bool,
    ) -> Result<(), SandboxError> {
        let Some(entry) = self.actors.get_mut(actor_id) else {
            return Err(SandboxError::JjFailure {
                op: Cow::Borrowed("restore_actor_scaffold_rev"),
                detail: format!("unknown actor workspace `{actor_id}`"),
            });
        };
        let rev = scaffold_rev.into();
        entry.scaffold_commit_id = rev.clone();
        if restore_comparison_base {
            entry.comparison_base_rev = rev;
        }
        Ok(())
    }

    #[must_use]
    pub fn actor_lease(&self, actor_id: &ActorId) -> Option<&WorkspaceLease> {
        if &self.active_actor == actor_id {
            Some(&self.lease)
        } else {
            self.actors.get(actor_id).map(|e| &e.lease)
        }
    }

    #[must_use]
    pub fn actor_rel_dir(&self, actor_id: &ActorId) -> Option<&str> {
        self.actors.get(actor_id).map(|e| e.rel_dir.as_str())
    }
}
