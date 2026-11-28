use super::*;

impl<P: GuestExecPort> JjSandbox<P> {
    /// Record an unsealed per-turn `jj` snapshot (`TurnId` -> `op_id` / `change_id`).
    pub async fn snapshot_checkpoint(
        &mut self,
        turn_id: TurnId,
    ) -> Result<CheckpointId, SandboxError> {
        let digest = self.tracked_tree_digest().await?;
        Ok(CheckpointId {
            turn_id,
            jj_change_id: digest.jj_change_id,
            jj_op_id: digest.jj_op_id,
        })
    }

    /// Run `verify_cmd` inside the active actor's workspace; if exit code == `0`, seal a named
    /// `jj` checkpoint for `turn_id` (`0` global `jj op restore` on verify failure).
    pub async fn seal_checkpoint(
        &mut self,
        turn_id: TurnId,
        message: &str,
        verify_cmd: &NonEmptyVec<String>,
    ) -> Result<Result<SealedCheckpoint, GuestToolError>, SandboxError> {
        let Some(recognized_check) =
            VerifiedCheckKind::from_argv(verify_cmd, self.configured_verification_argv.as_ref())
        else {
            return Ok(Err(GuestToolError::CommitVerificationFailed {
                exit_code: None,
                output_preview: "verify_cmd must run a supported test runner or the configured check as direct argv".to_string(),
            }));
        };
        self.track_eligible_untracked_workspace_files().await?;
        let digest_before = self.tracked_tree_digest().await?;
        let Some(candidate_tree) = digest_before
            .git_tree_sha
            .as_ref()
            .filter(|_| digest_before.non_empty_vs_base)
        else {
            return Ok(Err(GuestToolError::CommitVerificationFailed {
                exit_code: None,
                output_preview:
                    "verification requires a resolved tree with changes against the base"
                        .to_string(),
            }));
        };
        let untracked_before = self.list_untracked_workspace_files().await?;
        let slice = verify_cmd.as_slice();
        let verify_reply = self
            .exec_active_guest_op(GuestOp::RunCommand {
                program: slice[0].clone(),
                args: slice[1..].to_vec(),
                cwd: ".".to_string(),
                env: self.active_wired_env(),
                timeout_ms: DEFAULT_VERIFY_TIMEOUT_MS,
                spill_limit_bytes: VERIFY_SPILL_LIMIT_BYTES,
            })
            .await?;

        let verify_out = match verify_reply {
            GuestOpReply::CommandDone(out) => out,
            GuestOpReply::ModelError(err) => {
                return Ok(Err(GuestToolError::CommitVerificationFailed {
                    exit_code: None,
                    output_preview: err.to_string(),
                }));
            }
            other @ (GuestOpReply::Handshaken { .. }
            | GuestOpReply::EchoFrame { .. }
            | GuestOpReply::ReadDone { .. }
            | GuestOpReply::RgDone { .. }
            | GuestOpReply::EditDone { .. }
            | GuestOpReply::PythonDone(_)
            | GuestOpReply::Vcs(_)
            | GuestOpReply::Cancelled { .. }
            | GuestOpReply::ShuttingDown
            | GuestOpReply::OsError { .. }) => {
                return Err(SandboxError::JjFailure {
                    op: Cow::Borrowed("seal_checkpoint_verify"),
                    detail: format!("unexpected guest reply during verify_cmd: {other:?}"),
                });
            }
        };

        if verify_out.timed_out {
            let post_timeout = self.tracked_tree_digest().await?;
            if post_timeout.git_tree_sha != digest_before.git_tree_sha {
                self.restore_active_workspace_to_commit(&digest_before.jj_commit_id)
                    .await?;
            }
            let untracked_after = self.list_untracked_workspace_files().await?;
            let created_untracked: Vec<WorkspaceRelPath> = untracked_after
                .into_iter()
                .filter(|p| !untracked_before.contains(p))
                .collect();
            self.remove_workspace_files(&created_untracked).await?;
            return Ok(Err(GuestToolError::CommandTimedOut {
                timeout_ms: DEFAULT_VERIFY_TIMEOUT_MS,
            }));
        }

        let digest_after_verify = self.tracked_tree_digest().await?;
        let verify_mutated_tracked = digest_after_verify.git_tree_sha != digest_before.git_tree_sha;
        if verify_mutated_tracked {
            self.restore_active_workspace_to_commit(&digest_before.jj_commit_id)
                .await?;
            let untracked_after = self.list_untracked_workspace_files().await?;
            let created_untracked: Vec<WorkspaceRelPath> = untracked_after
                .into_iter()
                .filter(|p| !untracked_before.contains(p))
                .collect();
            self.remove_workspace_files(&created_untracked).await?;
        }

        let distilled = verify_out.distilled;
        if verify_out.exit_code != Some(0) {
            let combined = if verify_out.stderr.trim().is_empty() {
                verify_out.stdout
            } else if verify_out.stdout.trim().is_empty() {
                verify_out.stderr
            } else {
                format!("{}\n{}", verify_out.stdout.trim(), verify_out.stderr.trim())
            };
            return Ok(Err(GuestToolError::CommitVerificationFailed {
                exit_code: verify_out.exit_code,
                output_preview: if distilled {
                    combined
                } else {
                    truncate_preview(&combined, 1024)
                },
            }));
        }

        if verify_mutated_tracked {
            return Ok(Err(GuestToolError::CommitVerificationFailed {
                exit_code: verify_out.exit_code,
                output_preview: "verify_cmd modified tracked workspace files during verification; apply mutations via edit/bash first, then pass a non-mutating test command to commit".to_string(),
            }));
        }

        let failure = match verify_out.execution_evidence {
            Some(true) => None,
            Some(false) => Some("the runner exited successfully without reporting any executed tests"),
            None if recognized_check.has_execution_evidence("", "") => None,
            None => Some("verification inconclusive: no complete runner record confirmed execution; rerun with a shorter test summary"),
        };
        if let Some(reason) = failure {
            return Ok(Err(GuestToolError::CommitVerificationFailed {
                exit_code: verify_out.exit_code,
                output_preview: reason.to_owned(),
            }));
        }

        let bookmark = self.lease.actor_id.to_jj_bookmark();
        let active_dir = self.active_rel_dir().to_string();
        let sealed_reply = self
            .dispatch_vcs_op(
                "seal_checkpoint_commit",
                VcsGuestOp::SealCheckpointCommit {
                    ws_dir: active_dir,
                    message: message.to_string(),
                    bookmark,
                    expected_tree: candidate_tree.clone(),
                },
            )
            .await?;

        let sealed_commit_id = match sealed_reply {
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
                return Err(unexpected_vcs_reply("seal_checkpoint_commit", &other));
            }
        };

        let tree_digest = self.tracked_tree_digest().await?;
        if tree_digest.git_tree_sha.as_ref() != Some(candidate_tree) {
            return Ok(Err(GuestToolError::CommitVerificationFailed {
                exit_code: verify_out.exit_code,
                output_preview: "the worktree changed while sealing the verified checkpoint"
                    .to_string(),
            }));
        }
        let sealed = SealedCheckpoint {
            id: CheckpointId {
                turn_id,
                jj_change_id: tree_digest.jj_change_id.clone(),
                jj_op_id: tree_digest.jj_op_id.clone(),
            },
            message: message.to_string(),
            sealed_commit_id,
            verification: Some(VerificationReceipt {
                candidate_tree_digest: candidate_tree.clone(),
                recognized_check,
                argv: verify_cmd.clone(),
                exit_code: 0,
                duration_ms: verify_out.duration_ms,
                distilled,
                stdout_preview: if distilled {
                    verify_out.stdout
                } else {
                    truncate_preview(&verify_out.stdout, 1024)
                },
                stderr_preview: truncate_preview(&verify_out.stderr, 1024),
            }),
            tree_digest,
        };
        self.checkpoints.insert(turn_id, sealed.clone());
        self.checkpoints_by_actor
            .insert(self.active_actor.clone(), self.checkpoints.clone());
        Ok(Ok(sealed))
    }

    /// Actor-locally restore ONLY the active workspace to the sealed checkpoint at `to_turn`
    /// (`0` repo-wide `jj op restore`!), enforcing monotonic `rewind_floor` (`RC-2`).
    pub async fn rewind_workspace(
        &mut self,
        to_turn: TurnId,
    ) -> Result<Result<SealedCheckpoint, GuestToolError>, SandboxError> {
        let floor = self.actor_rewind_floor(&self.active_actor);
        if to_turn < floor {
            return Ok(Err(GuestToolError::SupervisionRejected {
                tool: "rewind".to_string(),
                detail: format!(
                    "cannot rewind to {to_turn} below monotonic rewind_floor {floor} (supervisor directive or fork boundary)"
                ),
            }));
        }
        let Some(mut target) = self.checkpoints.get(&to_turn).cloned() else {
            return Ok(Err(GuestToolError::UnknownRewindTarget {
                target: to_turn.to_string(),
            }));
        };
        if target.sealed_commit_id.trim().is_empty() {
            return Err(SandboxError::JjFailure {
                op: Cow::Borrowed("rewind_workspace"),
                detail: format!("checkpoint {to_turn} missing sealed_commit_id"),
            });
        }
        self.track_eligible_untracked_workspace_files().await?;
        let ws_dir = self.active_rel_dir().to_string();
        let bookmark = self.active_actor.to_jj_bookmark();
        self.dispatch_vcs_unit(
            "rewind_workspace",
            VcsGuestOp::RewindWorkspace {
                ws_dir,
                target_commit_id: target.sealed_commit_id.clone(),
                bookmark,
            },
        )
        .await?;

        let refreshed_digest = self.tracked_tree_digest().await?;
        target.id.jj_change_id = refreshed_digest.jj_change_id.clone();
        target.id.jj_op_id = refreshed_digest.jj_op_id.clone();
        target.tree_digest = refreshed_digest;
        if !target.verifies_current_tree() {
            target.verification = self.verified_receipt_for(&target.tree_digest).cloned();
        }

        self.checkpoints.retain(|&turn, _| turn <= to_turn);
        self.checkpoints.insert(to_turn, target.clone());
        self.checkpoints_by_actor
            .insert(self.active_actor.clone(), self.checkpoints.clone());
        Ok(Ok(target))
    }

    /// Single-actor repository op-log restore (`~5 ms`); fails closed whenever multiple actor
    /// workspaces are active so sibling edits can never be wiped by global op-log restore (`ADR-02`).
    pub async fn rewind_to_op(&mut self, jj_op_id: &str) -> Result<(), SandboxError> {
        if self.actors.len() > 1 {
            return Err(SandboxError::JjFailure {
                op: Cow::Borrowed("rewind_to_op"),
                detail: format!(
                    "global `jj op restore` is forbidden when {} actor workspaces are active; use actor-local `rewind_workspace` or `restore_active_workspace_to_commit`",
                    self.actors.len()
                ),
            });
        }
        let trimmed = jj_op_id.trim();
        if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(SandboxError::JjFailure {
                op: Cow::Borrowed("rewind_to_op"),
                detail: format!("invalid jj_op_id {jj_op_id:?}"),
            });
        }
        self.dispatch_vcs_unit(
            "rewind_to_op",
            VcsGuestOp::RewindToOp {
                jj_op_id: trimmed.to_string(),
            },
        )
        .await
    }
}
