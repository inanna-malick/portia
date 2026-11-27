use super::*;

impl<P: GuestExecPort> JjSandbox<P> {
    /// Create an isolated out-of-tree secondary `jj` workspace at
    /// `/tmp/exo_ctl/<repo_hash16>/ws/<slug>` rooted at `parent_actor`'s current `@scaffold` commit,
    /// symlinking `node_modules` (`node_modules`, `*/node_modules`, `*/*/node_modules`) and writing
    /// PEP 660 `sitecustomize.py` (`ADR-02`).
    pub async fn spawn_child_workspace(
        &mut self,
        parent_actor: &ActorId,
        child_actor: &ActorId,
        mut child_lease: WorkspaceLease,
    ) -> Result<SpawnedChildWorkspace, SandboxError> {
        if child_actor == &ActorId::root() {
            return Err(SandboxError::JjFailure {
                op: Cow::Borrowed("spawn_child_workspace"),
                detail: "cannot spawn `root` as a secondary child workspace".to_string(),
            });
        }
        let Some(parent_dir) = self.actor_rel_dir(parent_actor).map(str::to_owned) else {
            return Err(SandboxError::JjFailure {
                op: Cow::Borrowed("spawn_child_workspace"),
                detail: format!("unknown parent actor `{parent_actor}`"),
            });
        };

        child_lease.actor_id = child_actor.clone();
        let slug = child_actor.to_workspace_slug();
        let bookmark = child_actor.to_jj_bookmark();
        let ws_abs_dir = self.child_workspace_abs_dir(child_actor);

        let reply = self
            .dispatch_vcs_op(
                "spawn_child_workspace",
                VcsGuestOp::SpawnChildWorkspace {
                    parent_dir,
                    slug,
                    bookmark,
                    ws_abs_dir: ws_abs_dir.clone(),
                },
            )
            .await?;

        let (scaffold_commit_id, child_wc_commit_id, jj_op_id) = match reply {
            VcsGuestReply::ChildSpawned {
                scaffold_commit_id,
                child_wc_commit_id,
                jj_op_id,
            } => (scaffold_commit_id, child_wc_commit_id, jj_op_id),
            other @ (VcsGuestReply::Unit
            | VcsGuestReply::Initialized { .. }
            | VcsGuestReply::Paths(_)
            | VcsGuestReply::TreeDigest(_)
            | VcsGuestReply::CommitSha(_)
            | VcsGuestReply::ChildrenRebased(_)
            | VcsGuestReply::OctoMerged { .. }
            | VcsGuestReply::Patch(_)
            | VcsGuestReply::Error { .. }) => {
                return Err(unexpected_vcs_reply("spawn_child_workspace", &other));
            }
        };

        let wired_env = build_actor_workspace_env_with_target(
            self.port.workspace_root(),
            &ws_abs_dir,
            self.preserve_root_target_dir,
        );
        self.actors.insert(
            child_actor.clone(),
            ActorWorkspaceEntry {
                rel_dir: ws_abs_dir.clone(),
                lease: child_lease,
                comparison_base_rev: scaffold_commit_id.clone(),
                scaffold_commit_id: scaffold_commit_id.clone(),
                rewind_floor: TurnId(0),
                wired_env: wired_env.clone(),
            },
        );
        self.checkpoints_by_actor
            .insert(child_actor.clone(), BTreeMap::new());

        Ok(SpawnedChildWorkspace {
            child_actor: child_actor.clone(),
            workspace_rel_dir: ws_abs_dir,
            scaffold_commit_id,
            child_wc_commit_id,
            jj_op_id,
            wired_env,
        })
    }

    /// Reap `child_actor`'s persistent `python3` REPL session, forget its secondary `jj`
    /// workspace, abandon any empty undescribed working-copy revision (or explicit `abandon_commit_id`),
    /// and delete `/tmp/exo_ctl/<repo_hash16>/{ws,tmp,spill,py_shim}/<slug>` (`ADR-02`).
    pub async fn cleanup_child_workspace(
        &mut self,
        child_actor: &ActorId,
        abandon_commit_id: Option<&str>,
    ) -> Result<(), SandboxError> {
        self.cleanup_child_workspace_inner(child_actor, abandon_commit_id, true)
            .await
    }

    /// Clean up `child_actor`'s secondary workspace and `/tmp/exo_ctl` directories while keeping its
    /// `exo/<slug>` `jj` bookmark intact so a supervisor resolving a merge conflict can inspect it.
    pub async fn cleanup_child_workspace_preserving_bookmark(
        &mut self,
        child_actor: &ActorId,
    ) -> Result<(), SandboxError> {
        self.cleanup_child_workspace_inner(child_actor, None, false)
            .await
    }

    async fn cleanup_child_workspace_inner(
        &mut self,
        child_actor: &ActorId,
        abandon_commit_id: Option<&str>,
        delete_bookmark: bool,
    ) -> Result<(), SandboxError> {
        if child_actor == &ActorId::root() {
            return Ok(());
        }
        if &self.active_actor == child_actor {
            let root = ActorId::root();
            if self.actors.contains_key(&root) {
                let _ = self.select_actor(&root);
            }
        }
        let _ = self
            .port
            .exec_guest_op(GuestOp::PythonRepl(GuestPythonReplRequest::reset_only(
                child_actor.clone(),
                ".",
            )))
            .await;

        let slug = child_actor.to_workspace_slug();
        let bookmark = child_actor.to_jj_bookmark();
        let ws_dir = self
            .actor_rel_dir(child_actor)
            .map(str::to_owned)
            .unwrap_or_else(|| self.child_workspace_abs_dir(child_actor));
        let abandon_sha = abandon_commit_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);

        self.dispatch_vcs_unit(
            "cleanup_child_workspace",
            VcsGuestOp::CleanupChildWorkspace {
                slug,
                bookmark,
                ws_dir,
                abandon_commit_id: abandon_sha,
                delete_bookmark,
            },
        )
        .await?;

        self.actors.remove(child_actor);
        self.checkpoints_by_actor.remove(child_actor);
        Ok(())
    }

    /// Write an out-of-tree spill artifact (such as oversized `scaffold.diff`) into
    /// `/tmp/exo_ctl/<repo_hash16>/spill/<slug>/<filename>`, readable via `.exo_spill/<filename>`.
    pub async fn write_actor_spill_file(
        &self,
        actor_id: &ActorId,
        filename: &str,
        content: &str,
    ) -> Result<(), SandboxError> {
        let clean_name = filename.trim().trim_start_matches('/');
        if clean_name.is_empty() || clean_name.contains("..") || clean_name.contains('\0') {
            return Err(SandboxError::JjFailure {
                op: Cow::Borrowed("write_actor_spill_file"),
                detail: format!("invalid spill filename {filename:?}"),
            });
        }
        self.dispatch_vcs_unit(
            "write_actor_spill_file",
            VcsGuestOp::WriteActorSpillFile {
                slug: actor_id.to_workspace_slug(),
                clean_filename: clean_name.to_string(),
                content: content.to_string(),
            },
        )
        .await
    }

    /// Rebase active child workspaces onto an updated parent `@scaffold` commit, pre-probing
    /// mergeability in memory via `jj_lib::rewrite::merge_commit_trees` so conflicted rebases never
    /// mutate any child workspace (`ADR-02`).
    pub async fn rebase_children_onto_updated_scaffold(
        &mut self,
        parent_commit: &str,
        child_workspaces: &[ActorId],
    ) -> Result<Vec<ChildRebaseOutcome>, SandboxError> {
        let trimmed_parent = parent_commit.trim();
        if trimmed_parent.is_empty() || !trimmed_parent.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(SandboxError::JjFailure {
                op: Cow::Borrowed("rebase_children_onto_updated_scaffold"),
                detail: format!("invalid parent_commit SHA {parent_commit:?}"),
            });
        }

        let mut specs = Vec::with_capacity(child_workspaces.len());
        for child_id in child_workspaces {
            let Some(ws_dir) = self.actor_rel_dir(child_id).map(str::to_owned) else {
                return Err(SandboxError::JjFailure {
                    op: Cow::Borrowed("rebase_children_onto_updated_scaffold"),
                    detail: format!("unknown child workspace `{child_id}`"),
                });
            };
            specs.push(VcsChildRebaseSpec {
                child_actor: child_id.clone(),
                ws_dir,
                bookmark: child_id.to_jj_bookmark(),
            });
        }

        let reply = self
            .dispatch_vcs_op(
                "rebase_children_onto_updated_scaffold",
                VcsGuestOp::RebaseChildrenOntoScaffold {
                    parent_commit: trimmed_parent.to_string(),
                    children: specs,
                },
            )
            .await?;

        let outcomes = match reply {
            VcsGuestReply::ChildrenRebased(list) => list,
            other @ (VcsGuestReply::Unit
            | VcsGuestReply::Initialized { .. }
            | VcsGuestReply::Paths(_)
            | VcsGuestReply::TreeDigest(_)
            | VcsGuestReply::CommitSha(_)
            | VcsGuestReply::ChildSpawned { .. }
            | VcsGuestReply::OctoMerged { .. }
            | VcsGuestReply::Patch(_)
            | VcsGuestReply::Error { .. }) => {
                return Err(unexpected_vcs_reply(
                    "rebase_children_onto_updated_scaffold",
                    &other,
                ));
            }
        };

        if outcomes.iter().all(|o| !o.has_conflicts) {
            for child_id in child_workspaces {
                if let Some(entry) = self.actors.get_mut(child_id) {
                    let prev_scaffold = entry.scaffold_commit_id.clone();
                    entry.scaffold_commit_id = trimmed_parent.to_string();
                    if entry.comparison_base_rev == prev_scaffold {
                        entry.comparison_base_rev = trimmed_parent.to_string();
                    }
                }
            }
        }

        Ok(outcomes)
    }

    /// Merge completed child commits into `parent_actor` via `jj_lib::rewrite::merge_commit_trees`,
    /// detecting conflicts directly from `merged_tree.conflicts()` without mutating any workspace on
    /// conflict (`ADR-02`).
    pub async fn octo_merge_children(
        &mut self,
        parent_actor: &ActorId,
        child_commits: &[(ActorId, String)],
        message: &str,
    ) -> Result<OctoMergeOutcome, SandboxError> {
        if child_commits.is_empty() {
            return Err(SandboxError::JjFailure {
                op: Cow::Borrowed("octo_merge_children"),
                detail: "octo_merge_children requires at least one child commit".to_string(),
            });
        }
        let Some(parent_dir) = self.actor_rel_dir(parent_actor).map(str::to_owned) else {
            return Err(SandboxError::JjFailure {
                op: Cow::Borrowed("octo_merge_children"),
                detail: format!("unknown parent actor `{parent_actor}`"),
            });
        };
        let mut shas = Vec::with_capacity(child_commits.len());
        for (cid, sha) in child_commits {
            let trimmed = sha.trim();
            if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(SandboxError::JjFailure {
                    op: Cow::Borrowed("octo_merge_children"),
                    detail: format!("invalid child commit SHA {sha:?} for `{cid}`"),
                });
            }
            shas.push(trimmed.to_string());
        }

        let reply = self
            .dispatch_vcs_op(
                "octo_merge_children",
                VcsGuestOp::OctoMergeChildren {
                    parent_dir,
                    parent_bookmark: parent_actor.to_jj_bookmark(),
                    child_commits: shas,
                    message: message.to_string(),
                },
            )
            .await?;

        let (merge_commit_id, pre_merge_op_id, post_merge_op_id, has_conflicts, conflicted_paths) =
            match reply {
                VcsGuestReply::OctoMerged {
                    merge_commit_id,
                    pre_merge_op_id,
                    post_merge_op_id,
                    has_conflicts,
                    conflicted_paths,
                } => (
                    merge_commit_id,
                    pre_merge_op_id,
                    post_merge_op_id,
                    has_conflicts,
                    conflicted_paths,
                ),
                other @ (VcsGuestReply::Unit
                | VcsGuestReply::Initialized { .. }
                | VcsGuestReply::Paths(_)
                | VcsGuestReply::TreeDigest(_)
                | VcsGuestReply::CommitSha(_)
                | VcsGuestReply::ChildSpawned { .. }
                | VcsGuestReply::ChildrenRebased(_)
                | VcsGuestReply::Patch(_)
                | VcsGuestReply::Error { .. }) => {
                    return Err(unexpected_vcs_reply("octo_merge_children", &other));
                }
            };

        if !has_conflicts {
            if let Some(entry) = self.actors.get_mut(parent_actor) {
                entry.scaffold_commit_id = merge_commit_id.clone();
            }
        }

        Ok(OctoMergeOutcome {
            parent_actor: parent_actor.clone(),
            merge_commit_id,
            pre_merge_op_id,
            post_merge_op_id,
            has_conflicts,
            conflicted_paths,
        })
    }
}
