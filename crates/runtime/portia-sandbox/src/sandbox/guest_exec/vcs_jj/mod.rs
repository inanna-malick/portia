//! Pure-Rust in-process `jj-lib` (`=0.35.0`) + `gix` + `similar` + `walkdir` VCS executor
//! backing [`VcsGuestOp`] across both [`super::InProcessGuestPort`] and static-musl
//! `portia-exo-guest` (`0` `/bin/sh`, `0` external `jj` forks, `0` external `git` forks).

mod branches;
mod diff_and_patch;
mod finalize_git;
mod rewind;
mod snapshot;
use crate::sandbox::guest_protocol::{VcsGuestOp, VcsGuestReply};
use branches::{
    op_cleanup_child_workspace, op_octo_merge_children, op_rebase_children_onto_scaffold,
    op_spawn_child_workspace, op_write_actor_spill_file,
};
use diff_and_patch::{
    op_changed_paths_between_commits, op_changed_paths_vs_base, op_diff_between_commits_filtered,
    op_extract_git_patch_against_base, op_tracked_tree_digest,
};
use finalize_git::{op_checkout_workspace, op_finalize_to_git_head};
use rewind::{
    op_actor_effective_commit, op_list_untracked_workspace_files, op_remove_workspace_files,
    op_restore_workspace_to_commit, op_rewind_to_op, op_rewind_workspace,
    op_seal_checkpoint_commit, op_track_workspace_paths,
};
use snapshot::op_init_or_attach;
use std::path::Path;

const MAX_NEW_FILE_SIZE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_DIFF_BLOB_BYTES: usize = 1024 * 1024;

const EXO_REPO_JJ_CONFIG_TOML: &str =
    "[snapshot]\nauto-track = \"none()\"\nmax-new-file-size = \"64MiB\"\n";

const EXO_USER_SETTINGS_TOML: &str = "[user]\nname = \"Exo\"\nemail = \"exo@portia.local\"\n\n[snapshot]\nauto-track = \"none()\"\nmax-new-file-size = \"64MiB\"\n";

type VcsResult<T> = Result<T, String>;

fn vcs_err(ctx: &str, err: impl std::fmt::Display) -> String {
    format!("{ctx}: {err}")
}

pub(super) fn path_is_tracked(workspace: &Path, relative: &str) -> VcsResult<bool> {
    let destination = workspace.join(relative);
    for root in workspace.ancestors() {
        let relative = destination
            .strip_prefix(root)
            .map_err(|err| vcs_err("workspace path", err))?;
        let has_metadata = |name| match root.join(name).symlink_metadata() {
            Ok(_) => Ok(true),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(err) => Err(vcs_err("workspace metadata", err)),
        };
        if has_metadata(".jj")? {
            let (workspace, repo) =
                snapshot::load_workspace_and_repo(&snapshot::build_user_settings()?, root)?;
            let tree = snapshot::workspace_wc_commit(&repo, workspace.workspace_name())?
                .tree()
                .map_err(|err| vcs_err("working copy tree", err))?;
            let path = jj_lib::repo_path::RepoPath::from_internal_string(
                relative.to_str().ok_or("non-UTF8 workspace path")?,
            )
            .map_err(|err| vcs_err("repo path", err))?;
            if !tree
                .path_value(path)
                .map_err(|err| vcs_err("working copy entry", err))?
                .is_absent()
            {
                return Ok(true);
            }
        }
        if has_metadata(".git")? {
            let repo = snapshot::open_git_repo_lenient(root)?;
            let index = repo
                .index_or_empty()
                .map_err(|err| vcs_err("git index", err))?;
            if index
                .entry_index_by_path(relative.as_os_str().as_encoded_bytes().into())
                .is_ok()
            {
                return Ok(true);
            }
            let tree = repo
                .head_tree_id_or_empty()
                .map_err(|err| vcs_err("HEAD tree", err))?
                .object()
                .map_err(|err| vcs_err("HEAD object", err))?
                .try_into_tree()
                .map_err(|err| vcs_err("HEAD tree", err))?;
            if tree
                .lookup_entry_by_path(relative)
                .map_err(|err| vcs_err("HEAD entry", err))?
                .is_some()
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

pub(super) fn exec_vcs_op(repo_root: &Path, op: VcsGuestOp) -> VcsGuestReply {
    let op_label = match &op {
        VcsGuestOp::InitOrAttach { .. } => "init_or_attach",
        VcsGuestOp::TrackWorkspacePaths { .. } => "track_workspace_paths",
        VcsGuestOp::ListUntrackedWorkspaceFiles { .. } => "list_untracked_workspace_files",
        VcsGuestOp::RemoveWorkspaceFiles { .. } => "remove_workspace_files",
        VcsGuestOp::RestoreWorkspaceToCommit { .. } => "restore_active_workspace_to_commit",
        VcsGuestOp::TrackedTreeDigest { .. } => "tracked_tree_digest",
        VcsGuestOp::ChangedPathsVsBase { .. } => "changed_paths_vs_comparison_base",
        VcsGuestOp::ChangedPathsBetweenCommits { .. } => "changed_paths_between_commits",
        VcsGuestOp::ActorEffectiveCommit { .. } => "actor_effective_commit",
        VcsGuestOp::SealCheckpointCommit { .. } => "seal_checkpoint_commit",
        VcsGuestOp::RewindWorkspace { .. } => "rewind_workspace",
        VcsGuestOp::RewindToOp { .. } => "rewind_to_op",
        VcsGuestOp::SpawnChildWorkspace { .. } => "spawn_child_workspace",
        VcsGuestOp::CleanupChildWorkspace { .. } => "cleanup_child_workspace",
        VcsGuestOp::WriteActorSpillFile { .. } => "write_actor_spill_file",
        VcsGuestOp::RebaseChildrenOntoScaffold { .. } => "rebase_children_onto_updated_scaffold",
        VcsGuestOp::OctoMergeChildren { .. } => "octo_merge_children",
        VcsGuestOp::DiffBetweenCommitsFiltered { .. } => "diff_between_commits_filtered",
        VcsGuestOp::ExtractGitPatchAgainstBase { .. } => "extract_git_patch_against_base",
        VcsGuestOp::FinalizeToGitHead => "finalize_to_git_head",
        VcsGuestOp::CheckoutWorkspace { .. } => "checkout_workspace",
    };

    if let Err(detail) = super::standalone_vcs::ensure_guest_or_sandbox_vcs_ownership(repo_root) {
        return VcsGuestReply::Error {
            op: op_label.to_string(),
            detail,
        };
    }

    let res = match op {
        VcsGuestOp::InitOrAttach {
            bookmark,
            explicit_base_git_rev,
            root_slug,
        } => op_init_or_attach(
            repo_root,
            &bookmark,
            explicit_base_git_rev.as_deref(),
            &root_slug,
        ),
        VcsGuestOp::TrackWorkspacePaths {
            ws_dir,
            paths,
            patch_eligible_only,
        } => op_track_workspace_paths(repo_root, &ws_dir, &paths, patch_eligible_only),
        VcsGuestOp::ListUntrackedWorkspaceFiles { ws_dir } => {
            op_list_untracked_workspace_files(repo_root, &ws_dir)
        }
        VcsGuestOp::RemoveWorkspaceFiles { ws_dir, paths } => {
            op_remove_workspace_files(repo_root, &ws_dir, &paths)
        }
        VcsGuestOp::RestoreWorkspaceToCommit { ws_dir, commit_id } => {
            op_restore_workspace_to_commit(repo_root, &ws_dir, &commit_id)
        }
        VcsGuestOp::TrackedTreeDigest {
            ws_dir,
            comparison_base_rev,
        } => op_tracked_tree_digest(repo_root, &ws_dir, &comparison_base_rev),
        VcsGuestOp::ChangedPathsVsBase {
            ws_dir,
            comparison_base_rev,
        } => op_changed_paths_vs_base(repo_root, &ws_dir, &comparison_base_rev),
        VcsGuestOp::ChangedPathsBetweenCommits { from_rev, to_rev } => {
            op_changed_paths_between_commits(repo_root, &from_rev, &to_rev)
        }
        VcsGuestOp::ActorEffectiveCommit { ws_dir } => {
            op_actor_effective_commit(repo_root, &ws_dir)
        }
        VcsGuestOp::SealCheckpointCommit {
            ws_dir,
            message,
            bookmark,
            expected_tree,
        } => op_seal_checkpoint_commit(repo_root, &ws_dir, &message, &bookmark, &expected_tree),
        VcsGuestOp::RewindWorkspace {
            ws_dir,
            target_commit_id,
            bookmark,
        } => op_rewind_workspace(repo_root, &ws_dir, &target_commit_id, &bookmark),
        VcsGuestOp::RewindToOp { jj_op_id } => op_rewind_to_op(repo_root, &jj_op_id),
        VcsGuestOp::SpawnChildWorkspace {
            parent_dir,
            slug,
            bookmark,
            ws_abs_dir,
        } => op_spawn_child_workspace(repo_root, &parent_dir, &slug, &bookmark, &ws_abs_dir),
        VcsGuestOp::CleanupChildWorkspace {
            slug,
            bookmark,
            ws_dir,
            abandon_commit_id,
            delete_bookmark,
        } => op_cleanup_child_workspace(
            repo_root,
            &slug,
            &bookmark,
            &ws_dir,
            abandon_commit_id.as_deref(),
            delete_bookmark,
        ),
        VcsGuestOp::WriteActorSpillFile {
            slug,
            clean_filename,
            content,
        } => op_write_actor_spill_file(repo_root, &slug, &clean_filename, &content),
        VcsGuestOp::RebaseChildrenOntoScaffold {
            parent_commit,
            children,
        } => op_rebase_children_onto_scaffold(repo_root, &parent_commit, &children),
        VcsGuestOp::OctoMergeChildren {
            parent_dir,
            parent_bookmark,
            child_commits,
            message,
        } => op_octo_merge_children(
            repo_root,
            &parent_dir,
            &parent_bookmark,
            &child_commits,
            &message,
        ),
        VcsGuestOp::DiffBetweenCommitsFiltered {
            from_rev,
            to_rev,
            excluded_paths,
        } => op_diff_between_commits_filtered(repo_root, &from_rev, &to_rev, &excluded_paths),
        VcsGuestOp::ExtractGitPatchAgainstBase { base_git_rev } => {
            op_extract_git_patch_against_base(repo_root, &base_git_rev)
        }
        VcsGuestOp::FinalizeToGitHead => op_finalize_to_git_head(repo_root),
        VcsGuestOp::CheckoutWorkspace {
            actor_is_root,
            slug,
            bookmark,
            ws_abs_dir,
        } => op_checkout_workspace(repo_root, actor_is_root, &slug, &bookmark, &ws_abs_dir),
    };

    match res {
        Ok(reply) => reply,
        Err(detail) => VcsGuestReply::Error {
            op: op_label.to_string(),
            detail,
        },
    }
}
