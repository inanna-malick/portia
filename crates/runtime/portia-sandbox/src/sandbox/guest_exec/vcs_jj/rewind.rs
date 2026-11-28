use super::{vcs_err, VcsResult};
use crate::sandbox::guest_exec::standalone_vcs::{
    collect_non_ignored_untracked_workspace_paths, is_patch_eligible_untracked_disk_entry,
    normalize_untracked_file_mode_for_jj,
};
use crate::sandbox::guest_protocol::VcsGuestReply;
use crate::sandbox::jj_dag::GitTreeSha;
use crate::types::WorkspaceRelPath;
use jj_lib::matchers::{FilesMatcher, NothingMatcher};
use jj_lib::object_id::ObjectId as _;
use jj_lib::op_store::{OperationId, RefTarget};
use jj_lib::ref_name::RefName;
use jj_lib::repo_path::RepoPathBuf;
use std::collections::HashSet;
use std::path::Path;

use super::snapshot::{
    build_user_settings, commit_tx, effective_commit_for_wc, load_commit_ensuring_imported,
    load_workspace_and_repo, resolve_ws_dir_path, rewrite_commit_avoiding_git_sec_collision,
    snapshot_workspace, workspace_wc_commit,
};
pub(super) fn op_track_workspace_paths(
    repo_root: &Path,
    ws_dir: &str,
    paths: &[WorkspaceRelPath],
    patch_eligible_only: bool,
) -> VcsResult<VcsGuestReply> {
    if paths.is_empty() {
        return Ok(VcsGuestReply::Unit);
    }
    let ws_path = resolve_ws_dir_path(repo_root, ws_dir);
    let mut repo_paths: Vec<RepoPathBuf> = Vec::with_capacity(paths.len());
    for rel in paths {
        if rel.as_str() == "." {
            continue;
        }
        if patch_eligible_only {
            if !is_patch_eligible_untracked_disk_entry(&ws_path, rel) {
                continue;
            }
        } else {
            let disk_file = ws_path.join(rel.as_str());
            normalize_untracked_file_mode_for_jj(&disk_file);
        }
        let rp = RepoPathBuf::from_internal_string(rel.as_str().to_string())
            .map_err(|e| vcs_err("parse repo path for track_workspace_paths", e))?;
        repo_paths.push(rp);
    }
    if repo_paths.is_empty() {
        return Ok(VcsGuestReply::Unit);
    }
    let matcher = FilesMatcher::new(&repo_paths);
    let _ = snapshot_workspace(repo_root, &ws_path, &matcher, false)?;
    Ok(VcsGuestReply::Unit)
}

pub(super) fn op_list_untracked_workspace_files(
    repo_root: &Path,
    ws_dir: &str,
) -> VcsResult<VcsGuestReply> {
    let ws_path = resolve_ws_dir_path(repo_root, ws_dir);
    let settings = build_user_settings()?;
    let (ws, repo) = load_workspace_and_repo(&settings, &ws_path)?;
    let wc_commit = workspace_wc_commit(&repo, ws.workspace_name())?;
    let wc_tree = wc_commit
        .tree()
        .map_err(|e| vcs_err("read wc_commit tree", e))?;

    let mut tracked: HashSet<String> = HashSet::new();
    for (repo_path, val_res) in wc_tree.entries() {
        if val_res.is_ok() {
            tracked.insert(repo_path.into_internal_string());
        }
    }

    let untracked = collect_non_ignored_untracked_workspace_paths(repo_root, &ws_path, &tracked);
    Ok(VcsGuestReply::Paths(untracked))
}

pub(super) fn op_remove_workspace_files(
    repo_root: &Path,
    ws_dir: &str,
    paths: &[WorkspaceRelPath],
) -> VcsResult<VcsGuestReply> {
    if paths.is_empty() {
        return Ok(VcsGuestReply::Unit);
    }
    let ws_path = resolve_ws_dir_path(repo_root, ws_dir);
    let ws_canon = ws_path.canonicalize().unwrap_or_else(|_| ws_path.clone());
    for rel in paths {
        if rel.as_str() == "." {
            continue;
        }
        let target = ws_canon.join(rel.as_str());
        if let Ok(parent_canon) = target.parent().unwrap_or(&ws_canon).canonicalize() {
            if parent_canon.starts_with(&ws_canon) {
                let _ = std::fs::remove_file(&target);
            }
        }
    }
    Ok(VcsGuestReply::Unit)
}

pub(super) fn op_restore_workspace_to_commit(
    repo_root: &Path,
    ws_dir: &str,
    commit_id: &str,
) -> VcsResult<VcsGuestReply> {
    let ws_path = resolve_ws_dir_path(repo_root, ws_dir);
    let (mut ws, repo, wc_commit) = snapshot_workspace(repo_root, &ws_path, &NothingMatcher, true)?;
    let from_commit = load_commit_ensuring_imported(&repo, commit_id, "restore_from")?;

    let mut tx = repo.start_transaction();
    let target_tree_id = from_commit.tree_id().clone();
    let new_wc = rewrite_commit_avoiding_git_sec_collision(
        tx.repo_mut(),
        &wc_commit,
        "rewrite wc_commit during restore",
        |b| b.set_tree_id(target_tree_id.clone()),
    )?;
    let new_repo = commit_tx(
        tx,
        "commit restore transaction",
        "restore workspace to commit",
    )?;
    let updated_wc = workspace_wc_commit(&new_repo, ws.workspace_name()).unwrap_or(new_wc);
    ws.check_out(new_repo.op_id().clone(), None, &updated_wc)
        .map_err(|e| vcs_err("check out restored workspace tree", e))?;
    Ok(VcsGuestReply::Unit)
}

pub(super) fn op_actor_effective_commit(
    repo_root: &Path,
    ws_dir: &str,
) -> VcsResult<VcsGuestReply> {
    let ws_path = resolve_ws_dir_path(repo_root, ws_dir);
    let (_ws, repo, wc_commit) = snapshot_workspace(repo_root, &ws_path, &NothingMatcher, true)?;
    let eff = effective_commit_for_wc(&repo, &wc_commit)?;
    Ok(VcsGuestReply::CommitSha(eff.id().hex()))
}

pub(super) fn op_seal_checkpoint_commit(
    repo_root: &Path,
    ws_dir: &str,
    message: &str,
    bookmark: &str,
    expected_tree: &GitTreeSha,
) -> VcsResult<VcsGuestReply> {
    let ws_path = resolve_ws_dir_path(repo_root, ws_dir);
    let (mut ws, repo, wc_commit) =
        snapshot_workspace(repo_root, &ws_path, &NothingMatcher, false)?;
    if wc_commit
        .tree_id()
        .as_merge()
        .as_resolved()
        .is_none_or(|id| id.hex() != expected_tree.0)
    {
        return Err("the candidate tree changed before sealing the checkpoint".to_string());
    }
    let ws_name = ws.workspace_name().to_owned();

    let mut tx = repo.start_transaction();
    let sealed = rewrite_commit_avoiding_git_sec_collision(
        tx.repo_mut(),
        &wc_commit,
        "write sealed checkpoint commit",
        |b| b.set_description(message),
    )?;
    tx.repo_mut()
        .rebase_descendants()
        .map_err(|e| vcs_err("rebase descendants on seal_checkpoint", e))?;
    let next_wc = tx
        .repo_mut()
        .check_out(ws_name.clone(), &sealed)
        .map_err(|e| vcs_err("create empty @ commit on sealed checkpoint", e))?;
    tx.repo_mut().set_local_bookmark_target(
        RefName::new(bookmark),
        RefTarget::normal(sealed.id().clone()),
    );
    if tx.repo().has_rewrites() {
        tx.repo_mut()
            .rebase_descendants()
            .map_err(|e| vcs_err("rebase descendants before export on seal_checkpoint", e))?;
    }
    let _ = jj_lib::git::export_refs(tx.repo_mut());
    let new_repo = commit_tx(
        tx,
        "commit seal_checkpoint transaction",
        "seal checkpoint commit",
    )?;
    let next_wc = workspace_wc_commit(&new_repo, &ws_name).unwrap_or(next_wc);
    ws.check_out(new_repo.op_id().clone(), None, &next_wc)
        .map_err(|e| vcs_err("update working copy after seal_checkpoint", e))?;

    Ok(VcsGuestReply::CommitSha(sealed.id().hex()))
}

pub(super) fn op_rewind_workspace(
    repo_root: &Path,
    ws_dir: &str,
    target_commit_id: &str,
    bookmark: &str,
) -> VcsResult<VcsGuestReply> {
    let ws_path = resolve_ws_dir_path(repo_root, ws_dir);
    let (mut ws, repo, _wc_commit) =
        snapshot_workspace(repo_root, &ws_path, &NothingMatcher, true)?;
    let target_commit = load_commit_ensuring_imported(&repo, target_commit_id, "rewind_target")?;
    let ws_name = ws.workspace_name().to_owned();

    let mut tx = repo.start_transaction();
    let new_wc = tx
        .repo_mut()
        .check_out(ws_name.clone(), &target_commit)
        .map_err(|e| vcs_err("check out target checkpoint in workspace", e))?;
    tx.repo_mut().set_local_bookmark_target(
        RefName::new(bookmark),
        RefTarget::normal(new_wc.id().clone()),
    );
    if tx.repo().has_rewrites() {
        tx.repo_mut()
            .rebase_descendants()
            .map_err(|e| vcs_err("rebase descendants on rewind_workspace", e))?;
    }
    let _ = jj_lib::git::export_refs(tx.repo_mut());
    let new_repo = commit_tx(
        tx,
        "commit rewind_workspace transaction",
        "rewind workspace to checkpoint",
    )?;
    let new_wc = workspace_wc_commit(&new_repo, &ws_name).unwrap_or(new_wc);
    ws.check_out(new_repo.op_id().clone(), None, &new_wc)
        .map_err(|e| vcs_err("materialize rewound workspace on disk", e))?;
    Ok(VcsGuestReply::Unit)
}

pub(super) fn op_rewind_to_op(repo_root: &Path, jj_op_id: &str) -> VcsResult<VcsGuestReply> {
    let trimmed = jj_op_id.trim();
    let op_id = OperationId::try_from_hex(trimmed)
        .ok_or_else(|| format!("invalid jj_op_id {jj_op_id:?}"))?;
    let settings = build_user_settings()?;
    let (mut ws, repo) = load_workspace_and_repo(&settings, repo_root)?;
    let target_op = repo
        .loader()
        .load_operation(&op_id)
        .map_err(|e| vcs_err("load target operation", e))?;
    let target_view = target_op
        .view()
        .map_err(|e| vcs_err("read target operation view", e))?;

    let mut tx = repo.start_transaction();
    tx.repo_mut().set_view(target_view.store_view().clone());
    let new_repo = commit_tx(
        tx,
        "commit op restore transaction",
        format!("restore to operation {trimmed}"),
    )?;
    let ws_name = ws.workspace_name().to_owned();
    if let Ok(wc) = workspace_wc_commit(&new_repo, &ws_name) {
        ws.check_out(new_repo.op_id().clone(), None, &wc)
            .map_err(|e| vcs_err("update working copy after op restore", e))?;
    }
    Ok(VcsGuestReply::Unit)
}
