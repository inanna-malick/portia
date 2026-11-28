use super::{vcs_err, VcsResult};
use crate::sandbox::guest_exec::exo_control_root_for_repo;
use crate::sandbox::guest_protocol::VcsGuestReply;
use jj_lib::backend::TreeValue;
use jj_lib::matchers::NothingMatcher;
use jj_lib::merged_tree::MergedTree;
use jj_lib::object_id::ObjectId as _;
use jj_lib::op_store::RefTarget;
use jj_lib::ref_name::{RefName, WorkspaceName, WorkspaceNameBuf};
use jj_lib::repo::Repo as _;
use jj_lib::workspace::{default_working_copy_factory, Workspace};
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use tokio::io::AsyncReadExt as _;

use super::branches::{setup_actor_ctl_dirs, symlink_repo_node_modules};
use super::snapshot::{
    commit_tx, effective_commit_for_wc, snapshot_workspace, snapshot_workspace_tracking_eligible,
    workspace_wc_commit,
};
fn ensure_tracked_tree_files_materialized_on_disk(
    repo_root: &Path,
    tree: &MergedTree,
) -> VcsResult<()> {
    let store = tree.store();
    pollster::block_on(async {
        for (repo_path, val_res) in tree.entries() {
            let Ok(merged_val) = val_res else {
                continue;
            };
            let Some(Some(tv)) = merged_val.as_resolved() else {
                continue;
            };
            let rel_str = repo_path.as_internal_file_string();
            let disk_path = repo_root.join(rel_str);
            match tv {
                TreeValue::File { id, executable, .. } => {
                    // Always verify `.gitignore` or any missing/typechanged tracked file matches the finalized commit.
                    let disk_meta = std::fs::symlink_metadata(&disk_path).ok();
                    let is_regular_on_disk =
                        disk_meta.as_ref().is_some_and(|m| m.file_type().is_file());
                    let needs_restore = rel_str == ".gitignore"
                        || rel_str.ends_with("/.gitignore")
                        || !is_regular_on_disk;
                    if needs_restore {
                        let mut reader = store
                            .read_file(&repo_path, id)
                            .await
                            .map_err(|e| vcs_err("read finalized blob", e))?;
                        let mut bytes = Vec::new();
                        reader
                            .read_to_end(&mut bytes)
                            .await
                            .map_err(|e| vcs_err("stream finalized blob", e))?;
                        let disk_matches = is_regular_on_disk
                            && std::fs::read(&disk_path).is_ok_and(|cur| cur == bytes);
                        if !disk_matches {
                            if let Some(ref m) = disk_meta {
                                if m.file_type().is_dir() {
                                    let _ = std::fs::remove_dir_all(&disk_path);
                                } else if !m.file_type().is_file() {
                                    let _ = std::fs::remove_file(&disk_path);
                                }
                            }
                            if let Some(parent) = disk_path.parent() {
                                std::fs::create_dir_all(parent)
                                    .map_err(|e| vcs_err("mkdir parent on finalize", e))?;
                            }
                            std::fs::write(&disk_path, &bytes)
                                .map_err(|e| vcs_err("restore tracked file on finalize", e))?;
                            let mode = if *executable { 0o755 } else { 0o644 };
                            let _ = std::fs::set_permissions(
                                &disk_path,
                                std::fs::Permissions::from_mode(mode),
                            );
                        }
                    }
                }
                TreeValue::Symlink(id) => {
                    let target = store
                        .read_symlink(&repo_path, id)
                        .await
                        .map_err(|e| vcs_err("read finalized symlink", e))?;
                    let disk_meta = std::fs::symlink_metadata(&disk_path).ok();
                    let link_matches = disk_meta
                        .as_ref()
                        .is_some_and(|m| m.file_type().is_symlink())
                        && std::fs::read_link(&disk_path)
                            .is_ok_and(|cur| cur == Path::new(&target));
                    if !link_matches {
                        if let Some(ref m) = disk_meta {
                            if m.file_type().is_dir() {
                                let _ = std::fs::remove_dir_all(&disk_path);
                            } else {
                                let _ = std::fs::remove_file(&disk_path);
                            }
                        }
                        if let Some(parent) = disk_path.parent() {
                            std::fs::create_dir_all(parent)
                                .map_err(|e| vcs_err("mkdir symlink parent on finalize", e))?;
                        }
                        std::os::unix::fs::symlink(&target, &disk_path)
                            .map_err(|e| vcs_err("restore tracked symlink on finalize", e))?;
                    }
                }
                TreeValue::Tree(_) | TreeValue::GitSubmodule(_) => {}
            }
        }
        Ok(())
    })
}

pub(super) fn op_finalize_to_git_head(repo_root: &Path) -> VcsResult<VcsGuestReply> {
    let (mut ws, repo, wc_commit) =
        snapshot_workspace_tracking_eligible(repo_root, repo_root, true)?;
    if wc_commit.has_conflict() {
        return Err("cannot finalize_to_git_head with conflicted root working copy".to_string());
    }
    let final_commit = effective_commit_for_wc(&repo, &wc_commit)?;
    let final_sha = final_commit.id().hex();

    let exo_bookmarks: Vec<String> = repo
        .view()
        .local_bookmarks()
        .filter_map(|(name, _)| {
            let s = name.as_str();
            s.starts_with("exo/").then(|| s.to_string())
        })
        .collect();

    let mut tx = repo.start_transaction();
    for bm in exo_bookmarks {
        tx.repo_mut()
            .set_local_bookmark_target(RefName::new(&bm), RefTarget::absent());
    }

    let final_wc = if wc_commit.id() == final_commit.id() {
        tx.repo_mut()
            .check_out(WorkspaceName::DEFAULT.to_owned(), &final_commit)
            .map_err(|e| vcs_err("create empty cursor on finalized commit", e))?
    } else {
        wc_commit.clone()
    };

    tx.repo_mut()
        .rebase_descendants()
        .map_err(|e| vcs_err("rebase descendants on finalize", e))?;
    let _ = jj_lib::git::export_refs(tx.repo_mut());
    jj_lib::git::reset_head(tx.repo_mut(), &final_wc)
        .map_err(|e| vcs_err("jj git reset_head on finalize", e))?;

    // Guarantee `.git/HEAD` points directly at `final_commit` even if `old_head_target` matched
    // while a symbolic branch ref was moved separately.
    if let Ok(git_repo) = jj_lib::git::get_git_repo(tx.repo().store()) {
        let target_oid = gix::ObjectId::from_bytes_or_panic(final_commit.id().as_bytes());
        let head_matches = git_repo
            .head_id()
            .is_ok_and(|oid| oid.detach() == target_oid);
        if !head_matches {
            if let Ok(head_ref_name) = gix::refs::FullName::try_from("HEAD") {
                let edit = gix::refs::transaction::RefEdit {
                    change: gix::refs::transaction::Change::Update {
                        log: gix::refs::transaction::LogChange {
                            message: "finalize to git head".into(),
                            ..Default::default()
                        },
                        expected: gix::refs::transaction::PreviousValue::Any,
                        new: gix::refs::Target::Object(target_oid),
                    },
                    name: head_ref_name,
                    deref: false,
                };
                let _ = git_repo.edit_reference(edit);
            }
        }
    }

    let new_repo = commit_tx(
        tx,
        "commit finalize_to_git_head transaction",
        "finalize colocated root state to git HEAD",
    )?;
    let final_wc = workspace_wc_commit(&new_repo, WorkspaceName::DEFAULT).unwrap_or(final_wc);
    ws.check_out(new_repo.op_id().clone(), None, &final_wc)
        .map_err(|e| vcs_err("check out finalized root workspace", e))?;

    let final_tree = final_commit
        .tree()
        .map_err(|e| vcs_err("load finalized tree", e))?;
    ensure_tracked_tree_files_materialized_on_disk(repo_root, &final_tree)?;

    Ok(VcsGuestReply::CommitSha(final_sha))
}

pub(super) fn op_checkout_workspace(
    repo_root: &Path,
    actor_is_root: bool,
    slug: &str,
    bookmark: &str,
    ws_abs_dir: &str,
) -> VcsResult<VcsGuestReply> {
    if actor_is_root {
        let (mut ws, repo, wc_commit) =
            snapshot_workspace(repo_root, repo_root, &NothingMatcher, true)?;
        let ws_name = ws.workspace_name().to_owned();
        let existing_bm = repo
            .view()
            .get_local_bookmark(RefName::new(bookmark))
            .as_normal()
            .cloned();
        let mut tx = repo.start_transaction();
        if let Some(bm_id) = existing_bm {
            if &bm_id != wc_commit.id() {
                if let Ok(bm_commit) = tx.repo().store().get_commit(&bm_id) {
                    if !bm_commit.is_empty(tx.repo()).unwrap_or(true)
                        || !bm_commit.description().is_empty()
                    {
                        let new_wc = tx
                            .repo_mut()
                            .check_out(ws_name.clone(), &bm_commit)
                            .map_err(|e| vcs_err("checkout root bookmark", e))?;
                        let new_repo =
                            commit_tx(tx, "commit root checkout", "checkout root bookmark")?;
                        let new_wc = workspace_wc_commit(&new_repo, &ws_name).unwrap_or(new_wc);
                        ws.check_out(new_repo.op_id().clone(), None, &new_wc)
                            .map_err(|e| vcs_err("materialize root checkout", e))?;
                        return Ok(VcsGuestReply::Unit);
                    }
                    tx.repo_mut()
                        .edit(ws_name.clone(), &bm_commit)
                        .map_err(|e| vcs_err("edit root bookmark", e))?;
                    let new_repo = commit_tx(tx, "commit root edit", "edit root bookmark")?;
                    let edit_wc = workspace_wc_commit(&new_repo, &ws_name).unwrap_or(bm_commit);
                    ws.check_out(new_repo.op_id().clone(), None, &edit_wc)
                        .map_err(|e| vcs_err("materialize root edit", e))?;
                    return Ok(VcsGuestReply::Unit);
                }
            }
        } else {
            tx.repo_mut().set_local_bookmark_target(
                RefName::new(bookmark),
                RefTarget::normal(wc_commit.id().clone()),
            );
            if tx.repo().has_changes() {
                let _ = commit_tx(tx, "commit set root bookmark", "set root bookmark")?;
            }
        }
        return Ok(VcsGuestReply::Unit);
    }

    let ctl_root = exo_control_root_for_repo(repo_root);
    setup_actor_ctl_dirs(&ctl_root, slug)?;

    let (primary_ws, mut repo, root_wc) =
        snapshot_workspace(repo_root, repo_root, &NothingMatcher, true)?;
    let bm_commit_id = match repo
        .view()
        .get_local_bookmark(RefName::new(bookmark))
        .as_normal()
        .cloned()
    {
        Some(id) => id,
        None => {
            let eff = effective_commit_for_wc(&repo, &root_wc)?;
            let mut tx = repo.start_transaction();
            tx.repo_mut().set_local_bookmark_target(
                RefName::new(bookmark),
                RefTarget::normal(eff.id().clone()),
            );
            repo = commit_tx(
                tx,
                "commit seed actor bookmark",
                "seed secondary actor bookmark",
            )?;
            eff.id().clone()
        }
    };

    let child_ws_name = WorkspaceNameBuf::from(slug.to_string());
    let child_ws_path = PathBuf::from(ws_abs_dir);
    let ws_registered = repo.view().get_wc_commit_id(&child_ws_name).is_some();
    let ws_on_disk = child_ws_path.join(".jj").is_dir();

    if !ws_registered || !ws_on_disk {
        if ws_registered {
            let mut tx = repo.start_transaction();
            let _ = tx.repo_mut().remove_wc_commit(&child_ws_name);
            repo = commit_tx(
                tx,
                "commit forget half-open workspace",
                "forget half-open workspace",
            )?;
        }
        let _ = std::fs::remove_dir_all(&child_ws_path);
        std::fs::create_dir_all(&child_ws_path)
            .map_err(|e| vcs_err("mkdir secondary checkout workspace", e))?;

        let (mut child_ws, repo_after_init) = Workspace::init_workspace_with_existing_repo(
            &child_ws_path,
            primary_ws.repo_path(),
            &repo,
            &*default_working_copy_factory(),
            child_ws_name.clone(),
        )
        .map_err(|e| vcs_err("init secondary checkout workspace", e))?;

        let target_commit = repo_after_init
            .store()
            .get_commit(&bm_commit_id)
            .map_err(|e| vcs_err("load secondary bookmark commit", e))?;
        let mut tx = repo_after_init.start_transaction();
        let child_wc = tx
            .repo_mut()
            .check_out(child_ws_name.clone(), &target_commit)
            .map_err(|e| vcs_err("check out secondary bookmark commit", e))?;
        let final_repo = commit_tx(
            tx,
            "commit secondary workspace checkout",
            "checkout secondary workspace",
        )?;
        let child_wc = workspace_wc_commit(&final_repo, &child_ws_name).unwrap_or(child_wc);
        child_ws
            .check_out(final_repo.op_id().clone(), None, &child_wc)
            .map_err(|e| vcs_err("materialize secondary checkout workspace", e))?;
        symlink_repo_node_modules(repo_root, &child_ws_path)?;
    }

    Ok(VcsGuestReply::Unit)
}
