use super::*;

impl<P: GuestExecPort> JjSandbox<P> {
    /// Explicitly track newly created source files (`Edit`) inside the active actor's workspace
    /// under `snapshot.auto-track = "none()"`.
    pub async fn track_workspace_paths(
        &self,
        paths: &[WorkspaceRelPath],
    ) -> Result<(), SandboxError> {
        let filtered: Vec<WorkspaceRelPath> = paths
            .iter()
            .filter(|p| p.as_str() != ".")
            .cloned()
            .collect();
        if filtered.is_empty() {
            return Ok(());
        }
        self.dispatch_vcs_unit(
            "track_workspace_paths",
            VcsGuestOp::TrackWorkspacePaths {
                ws_dir: self.active_rel_dir().to_string(),
                paths: filtered,
                patch_eligible_only: false,
            },
        )
        .await
    }

    /// Track non-ignored, patch-eligible untracked workspace files (`<= 1 MiB` UTF-8 text without
    /// NUL bytes, or valid in-tree relative symlinks) permitted by `self.lease.owned_paths`.
    pub(super) async fn track_eligible_untracked_workspace_files(
        &self,
    ) -> Result<(), SandboxError> {
        if self.lease.read_only {
            return Ok(());
        }
        let untracked = self.list_untracked_workspace_files().await?;
        let permitted: Vec<WorkspaceRelPath> = untracked
            .into_iter()
            .filter(|p| p.as_str() != "." && self.lease.owned_paths.permits_write(p))
            .collect();
        if permitted.is_empty() {
            return Ok(());
        }
        self.dispatch_vcs_unit(
            "track_workspace_paths",
            VcsGuestOp::TrackWorkspacePaths {
                ws_dir: self.active_rel_dir().to_string(),
                paths: permitted,
                patch_eligible_only: true,
            },
        )
        .await
    }

    /// List untracked regular files inside the active actor's workspace (pruning VCS metadata,
    /// `node_modules`, tool caches, and root `/target`, `/dist`, `/build`, while keeping nested
    /// source paths like `pkg/build/foo.rs` visible).
    pub async fn list_untracked_workspace_files(
        &self,
    ) -> Result<Vec<WorkspaceRelPath>, SandboxError> {
        let reply = self
            .dispatch_vcs_op(
                "list_untracked_workspace_files",
                VcsGuestOp::ListUntrackedWorkspaceFiles {
                    ws_dir: self.active_rel_dir().to_string(),
                },
            )
            .await?;
        match reply {
            VcsGuestReply::Paths(paths) => Ok(paths),
            other @ (VcsGuestReply::Unit
            | VcsGuestReply::Initialized { .. }
            | VcsGuestReply::TreeDigest(_)
            | VcsGuestReply::CommitSha(_)
            | VcsGuestReply::ChildSpawned { .. }
            | VcsGuestReply::ChildrenRebased(_)
            | VcsGuestReply::OctoMerged { .. }
            | VcsGuestReply::Patch(_)
            | VcsGuestReply::Error { .. }) => Err(unexpected_vcs_reply(
                "list_untracked_workspace_files",
                &other,
            )),
        }
    }

    /// Delete specific untracked files inside the active actor's workspace (used when rolling back
    /// an `OutsideWorkspaceLease` or mutating `verify_cmd` violation).
    pub async fn remove_workspace_files(
        &self,
        paths: &[WorkspaceRelPath],
    ) -> Result<(), SandboxError> {
        let filtered: Vec<WorkspaceRelPath> = paths
            .iter()
            .filter(|p| p.as_str() != ".")
            .cloned()
            .collect();
        if filtered.is_empty() {
            return Ok(());
        }
        self.dispatch_vcs_unit(
            "remove_workspace_files",
            VcsGuestOp::RemoveWorkspaceFiles {
                ws_dir: self.active_rel_dir().to_string(),
                paths: filtered,
            },
        )
        .await
    }

    /// Actor-locally restore the active actor's tracked working-copy tree to `commit_id` without
    /// touching any sibling workspace or global op-log.
    pub async fn restore_active_workspace_to_commit(
        &mut self,
        commit_id: &str,
    ) -> Result<(), SandboxError> {
        let trimmed = commit_id.trim();
        if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(SandboxError::JjFailure {
                op: Cow::Borrowed("restore_active_workspace_to_commit"),
                detail: format!("invalid commit_id {commit_id:?}"),
            });
        }
        self.dispatch_vcs_unit(
            "restore_active_workspace_to_commit",
            VcsGuestOp::RestoreWorkspaceToCommit {
                ws_dir: self.active_rel_dir().to_string(),
                commit_id: trimmed.to_string(),
            },
        )
        .await
    }

    /// Snapshot working-copy changes in `actor_id`'s workspace and compute [`TrackedTreeDigest`] (`ADR-07`).
    pub async fn actor_tracked_tree_digest(
        &self,
        actor_id: &ActorId,
    ) -> Result<TrackedTreeDigest, SandboxError> {
        let Some(entry) = self.actors.get(actor_id) else {
            return Err(SandboxError::JjFailure {
                op: Cow::Borrowed("actor_tracked_tree_digest"),
                detail: format!("unknown actor workspace `{actor_id}`"),
            });
        };
        self.tracked_tree_digest_for_dir(&entry.comparison_base_rev, &entry.rel_dir)
            .await
    }

    /// Snapshot working-copy changes in the active actor's workspace and compute [`TrackedTreeDigest`] (`ADR-07`).
    pub async fn tracked_tree_digest(&self) -> Result<TrackedTreeDigest, SandboxError> {
        self.tracked_tree_digest_for_dir(self.active_comparison_base_rev(), self.active_rel_dir())
            .await
    }

    async fn tracked_tree_digest_for_dir(
        &self,
        comparison_base_rev: &str,
        ws_dir: &str,
    ) -> Result<TrackedTreeDigest, SandboxError> {
        let reply = self
            .dispatch_vcs_op(
                "tracked_tree_digest",
                VcsGuestOp::TrackedTreeDigest {
                    ws_dir: ws_dir.to_string(),
                    comparison_base_rev: comparison_base_rev.to_string(),
                },
            )
            .await?;
        match reply {
            VcsGuestReply::TreeDigest(digest) => Ok(*digest),
            other @ (VcsGuestReply::Unit
            | VcsGuestReply::Initialized { .. }
            | VcsGuestReply::Paths(_)
            | VcsGuestReply::CommitSha(_)
            | VcsGuestReply::ChildSpawned { .. }
            | VcsGuestReply::ChildrenRebased(_)
            | VcsGuestReply::OctoMerged { .. }
            | VcsGuestReply::Patch(_)
            | VcsGuestReply::Error { .. }) => {
                Err(unexpected_vcs_reply("tracked_tree_digest", &other))
            }
        }
    }

    /// Return tracked relative paths modified between `actor_id`'s `comparison_base_rev` and `@`.
    pub async fn changed_paths_vs_comparison_base(
        &self,
        actor_id: &ActorId,
    ) -> Result<Vec<WorkspaceRelPath>, SandboxError> {
        let Some(entry) = self.actors.get(actor_id) else {
            return Err(SandboxError::JjFailure {
                op: Cow::Borrowed("changed_paths_vs_comparison_base"),
                detail: format!("unknown actor workspace `{actor_id}`"),
            });
        };
        let reply = self
            .dispatch_vcs_op(
                "changed_paths_vs_comparison_base",
                VcsGuestOp::ChangedPathsVsBase {
                    ws_dir: entry.rel_dir.clone(),
                    comparison_base_rev: entry.comparison_base_rev.clone(),
                },
            )
            .await?;
        match reply {
            VcsGuestReply::Paths(paths) => Ok(paths),
            other @ (VcsGuestReply::Unit
            | VcsGuestReply::Initialized { .. }
            | VcsGuestReply::TreeDigest(_)
            | VcsGuestReply::CommitSha(_)
            | VcsGuestReply::ChildSpawned { .. }
            | VcsGuestReply::ChildrenRebased(_)
            | VcsGuestReply::OctoMerged { .. }
            | VcsGuestReply::Patch(_)
            | VcsGuestReply::Error { .. }) => Err(unexpected_vcs_reply(
                "changed_paths_vs_comparison_base",
                &other,
            )),
        }
    }

    /// Return tracked relative paths modified between `from_rev` and `to_rev` in pure Rust.
    pub async fn changed_paths_between_commits(
        &self,
        from_rev: &str,
        to_rev: &str,
    ) -> Result<Vec<WorkspaceRelPath>, SandboxError> {
        if from_rev == to_rev {
            return Ok(Vec::new());
        }
        let reply = self
            .dispatch_vcs_op(
                "changed_paths_between_commits",
                VcsGuestOp::ChangedPathsBetweenCommits {
                    from_rev: from_rev.to_string(),
                    to_rev: to_rev.to_string(),
                },
            )
            .await?;
        match reply {
            VcsGuestReply::Paths(paths) => Ok(paths),
            other @ (VcsGuestReply::Unit
            | VcsGuestReply::Initialized { .. }
            | VcsGuestReply::TreeDigest(_)
            | VcsGuestReply::CommitSha(_)
            | VcsGuestReply::ChildSpawned { .. }
            | VcsGuestReply::ChildrenRebased(_)
            | VcsGuestReply::OctoMerged { .. }
            | VcsGuestReply::Patch(_)
            | VcsGuestReply::Error { .. }) => Err(unexpected_vcs_reply(
                "changed_paths_between_commits",
                &other,
            )),
        }
    }

    /// Snapshot `actor_id`'s workspace and return its effective 40-char commit ID (`@-` when `@` is
    /// an empty undescribed single-parent cursor, else `@`).
    pub async fn actor_effective_commit(&self, actor_id: &ActorId) -> Result<String, SandboxError> {
        let Some(ws_dir) = self.actor_rel_dir(actor_id) else {
            return Err(SandboxError::JjFailure {
                op: Cow::Borrowed("actor_effective_commit"),
                detail: format!("unknown actor workspace `{actor_id}`"),
            });
        };
        let reply = self
            .dispatch_vcs_op(
                "actor_effective_commit",
                VcsGuestOp::ActorEffectiveCommit {
                    ws_dir: ws_dir.to_string(),
                },
            )
            .await?;
        match reply {
            VcsGuestReply::CommitSha(sha) => {
                if sha.is_empty() || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(SandboxError::JjFailure {
                        op: Cow::Borrowed("actor_effective_commit"),
                        detail: format!("invalid commit SHA {sha:?} for `{actor_id}`"),
                    });
                }
                Ok(sha)
            }
            other @ (VcsGuestReply::Unit
            | VcsGuestReply::Initialized { .. }
            | VcsGuestReply::Paths(_)
            | VcsGuestReply::TreeDigest(_)
            | VcsGuestReply::ChildSpawned { .. }
            | VcsGuestReply::ChildrenRebased(_)
            | VcsGuestReply::OctoMerged { .. }
            | VcsGuestReply::Patch(_)
            | VcsGuestReply::Error { .. }) => {
                Err(unexpected_vcs_reply("actor_effective_commit", &other))
            }
        }
    }

    /// Return a unified Git diff between `from_rev` and `to_rev`, filtering out any files matched by
    /// `excluded_paths` (used for double-blind `DoorwayFresh` `@scaffold` charters).
    pub async fn diff_between_commits_filtered(
        &self,
        from_rev: &str,
        to_rev: &str,
        excluded_paths: &[OwnedPathSet],
    ) -> Result<String, SandboxError> {
        if from_rev == to_rev {
            return Ok(String::new());
        }
        let reply = self
            .dispatch_vcs_op(
                "diff_between_commits_filtered",
                VcsGuestOp::DiffBetweenCommitsFiltered {
                    from_rev: from_rev.to_string(),
                    to_rev: to_rev.to_string(),
                    excluded_paths: excluded_paths.to_vec(),
                },
            )
            .await?;
        match reply {
            VcsGuestReply::Patch(patch) => Ok(patch),
            other @ (VcsGuestReply::Unit
            | VcsGuestReply::Initialized { .. }
            | VcsGuestReply::Paths(_)
            | VcsGuestReply::TreeDigest(_)
            | VcsGuestReply::CommitSha(_)
            | VcsGuestReply::ChildSpawned { .. }
            | VcsGuestReply::ChildrenRebased(_)
            | VcsGuestReply::OctoMerged { .. }
            | VcsGuestReply::Error { .. }) => Err(unexpected_vcs_reply(
                "diff_between_commits_filtered",
                &other,
            )),
        }
    }

    /// Export colocated `jj` root state cleanly onto Git `HEAD`, forgetting secondary out-of-tree
    /// `/tmp/exo_ctl/<hash16>/ws/*` worktrees and reaping child Python REPLs so external `DeepSWE`
    /// verifiers (`git diff --binary <base> HEAD`) observe the exact finalized tree (`Spec 01 §4`, `ADR-04`).
    pub async fn finalize_to_git_head(&mut self) -> Result<String, SandboxError> {
        let non_root_actors: Vec<ActorId> = self
            .actors
            .keys()
            .filter(|&id| id != &ActorId::root())
            .cloned()
            .collect();
        for cid in non_root_actors {
            let _ = self
                .port
                .exec_guest_op(GuestOp::PythonRepl(GuestPythonReplRequest::reset_only(
                    cid, ".",
                )))
                .await;
        }

        let reply = self
            .dispatch_vcs_op("finalize_to_git_head", VcsGuestOp::FinalizeToGitHead)
            .await?;
        let head = match reply {
            VcsGuestReply::CommitSha(sha) => sha,
            other @ (VcsGuestReply::Unit
            | VcsGuestReply::Initialized { .. }
            | VcsGuestReply::Paths(_)
            | VcsGuestReply::TreeDigest(_)
            | VcsGuestReply::ChildSpawned { .. }
            | VcsGuestReply::ChildrenRebased(_)
            | VcsGuestReply::OctoMerged { .. }
            | VcsGuestReply::Patch(_)
            | VcsGuestReply::Error { .. }) => {
                return Err(unexpected_vcs_reply("finalize_to_git_head", &other));
            }
        };

        if head.is_empty() || !head.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(SandboxError::JjFailure {
                op: Cow::Borrowed("finalize_to_git_head"),
                detail: format!("invalid finalized Git HEAD {head:?}"),
            });
        }
        let root_id = ActorId::root();
        self.actors.retain(|id, _| id == &root_id);
        self.active_actor = root_id;
        if let Some(root_entry) = self.actors.get(&self.active_actor) {
            self.lease = root_entry.lease.clone();
        }
        Ok(head)
    }

    /// Create or switch to an isolated workspace for `actor_id` (`"."` for `root`,
    /// `/tmp/exo_ctl/<repo_hash16>/ws/<slug>` for secondary actors, `ADR-02`).
    pub async fn checkout_workspace(&mut self, actor_id: &ActorId) -> Result<String, SandboxError> {
        let bookmark = actor_id.to_jj_bookmark();
        let slug = actor_id.to_workspace_slug();
        let is_root = actor_id == &ActorId::root();
        let ws_abs_dir = if is_root {
            ".".to_string()
        } else {
            self.child_workspace_abs_dir(actor_id)
        };

        self.dispatch_vcs_unit(
            "checkout_workspace",
            VcsGuestOp::CheckoutWorkspace {
                actor_is_root: is_root,
                slug,
                bookmark,
                ws_abs_dir: ws_abs_dir.clone(),
            },
        )
        .await?;

        if is_root {
            self.lease.actor_id = actor_id.clone();
            if !self.actors.contains_key(actor_id) {
                self.actors.insert(
                    actor_id.clone(),
                    ActorWorkspaceEntry {
                        rel_dir: ".".to_string(),
                        lease: self.lease.clone(),
                        comparison_base_rev: self.base_git_rev.clone(),
                        scaffold_commit_id: self.base_git_rev.clone(),
                        rewind_floor: TurnId(0),
                        wired_env: build_actor_workspace_env_with_target(
                            self.port.workspace_root(),
                            ".",
                            self.preserve_root_target_dir,
                        ),
                    },
                );
            }
            let _ = self.select_actor(actor_id);
            return Ok(".".to_string());
        }

        let mut new_lease = self.lease.clone();
        new_lease.actor_id = actor_id.clone();
        let wired_env = build_actor_workspace_env_with_target(
            self.port.workspace_root(),
            &ws_abs_dir,
            self.preserve_root_target_dir,
        );
        self.actors
            .entry(actor_id.clone())
            .or_insert_with(|| ActorWorkspaceEntry {
                rel_dir: ws_abs_dir.clone(),
                lease: new_lease,
                comparison_base_rev: self.base_git_rev.clone(),
                scaffold_commit_id: self.base_git_rev.clone(),
                rewind_floor: TurnId(0),
                wired_env,
            });
        self.select_actor(actor_id)?;
        Ok(ws_abs_dir)
    }

    /// Extract a clean unified `git` patch of all root tracked modifications against `base_git_rev`,
    /// including uncommitted working-copy `@` edits on timeout, without staging untracked binaries
    /// (`0` `git add -N .`, `ADR-04`).
    pub async fn extract_git_patch_against_base(&self) -> Result<String, SandboxError> {
        let reply = self
            .dispatch_vcs_op(
                "extract_git_patch_against_base",
                VcsGuestOp::ExtractGitPatchAgainstBase {
                    base_git_rev: self.base_git_rev.clone(),
                },
            )
            .await?;
        match reply {
            VcsGuestReply::Patch(patch) => Ok(patch),
            other @ (VcsGuestReply::Unit
            | VcsGuestReply::Initialized { .. }
            | VcsGuestReply::Paths(_)
            | VcsGuestReply::TreeDigest(_)
            | VcsGuestReply::CommitSha(_)
            | VcsGuestReply::ChildSpawned { .. }
            | VcsGuestReply::ChildrenRebased(_)
            | VcsGuestReply::OctoMerged { .. }
            | VcsGuestReply::Error { .. }) => Err(unexpected_vcs_reply(
                "extract_git_patch_against_base",
                &other,
            )),
        }
    }
}
