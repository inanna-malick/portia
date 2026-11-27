use super::{vcs_err, VcsResult};
use crate::sandbox::guest_exec::{exo_control_root_for_repo, PEP660_SITECUSTOMIZE_PY};
use crate::sandbox::guest_protocol::{VcsChildRebaseSpec, VcsGuestReply};
use crate::sandbox::jj_dag::ChildRebaseOutcome;
use crate::types::WorkspaceRelPath;
use jj_lib::backend::CommitId;
use jj_lib::commit::Commit;
use jj_lib::matchers::NothingMatcher;
use jj_lib::merged_tree::MergedTree;
use jj_lib::object_id::ObjectId as _;
use jj_lib::op_store::RefTarget;
use jj_lib::ref_name::{RefName, WorkspaceNameBuf};
use jj_lib::repo::{ReadonlyRepo, Repo as _};
use jj_lib::workspace::{default_working_copy_factory, Workspace};
use pollster::FutureExt as _;
use std::collections::{BTreeSet, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::diff_and_patch::has_leftover_conflict_markers;
use super::snapshot::{
    build_user_settings, commit_tx, effective_commit_for_wc, ensure_git_info_exclude,
    load_commit_ensuring_imported, load_workspace_and_repo, open_git_repo_lenient,
    resolve_ws_dir_path, snapshot_workspace, workspace_wc_commit,
};
pub(super) fn setup_actor_ctl_dirs(ctl_root: &Path, slug: &str) -> VcsResult<()> {
    for sub in ["tmp", "spill", "py_shim"] {
        let dir = ctl_root.join(sub).join(slug);
        std::fs::create_dir_all(&dir).map_err(|e| vcs_err(&format!("mkdir {sub}/{slug}"), e))?;
    }
    std::fs::create_dir_all(ctl_root.join("ws")).map_err(|e| vcs_err("mkdir ws", e))?;
    let shim_file = ctl_root.join("py_shim").join(slug).join("sitecustomize.py");
    std::fs::write(&shim_file, PEP660_SITECUSTOMIZE_PY)
        .map_err(|e| vcs_err("write sitecustomize.py", e))?;
    Ok(())
}

pub(super) fn symlink_repo_node_modules(repo_root: &Path, child_ws_dir: &Path) -> VcsResult<()> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    let root_nm = repo_root.join("node_modules");
    if root_nm.is_dir() {
        candidates.push(root_nm);
    }
    if let Ok(rd1) = std::fs::read_dir(repo_root) {
        for e1 in rd1.flatten() {
            let name1 = e1.file_name().to_string_lossy().into_owned();
            if name1 == ".git" || name1 == ".jj" || name1.starts_with(".exo") {
                continue;
            }
            let p1 = e1.path();
            if !p1.is_dir() {
                continue;
            }
            let nm1 = p1.join("node_modules");
            if nm1.is_dir() {
                candidates.push(nm1);
            }
            if let Ok(rd2) = std::fs::read_dir(&p1) {
                for e2 in rd2.flatten() {
                    let name2 = e2.file_name().to_string_lossy().into_owned();
                    if name2 == "node_modules" || name2 == ".git" || name2 == ".jj" {
                        continue;
                    }
                    let p2 = e2.path();
                    if p2.is_dir() {
                        let nm2 = p2.join("node_modules");
                        if nm2.is_dir() {
                            candidates.push(nm2);
                        }
                    }
                }
            }
        }
    }

    for src_nm in candidates {
        let Ok(rel_nm) = src_nm.strip_prefix(repo_root) else {
            continue;
        };
        let dst_nm = child_ws_dir.join(rel_nm);
        if std::fs::symlink_metadata(&dst_nm).is_err() {
            if let Some(parent) = dst_nm.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| vcs_err("mkdir parent for node_modules symlink", e))?;
            }
            std::os::unix::fs::symlink(&src_nm, &dst_nm)
                .map_err(|e| vcs_err("symlink node_modules", e))?;
        }
    }
    Ok(())
}

fn collect_conflicted_paths(merged_tree: &MergedTree) -> Vec<WorkspaceRelPath> {
    let mut out = BTreeSet::new();
    for (repo_path, _val) in merged_tree.conflicts() {
        if let Ok(rel) = WorkspaceRelPath::new(repo_path.as_internal_file_string()) {
            out.insert(rel);
        }
    }
    out.into_iter().collect()
}

pub(super) fn op_spawn_child_workspace(
    repo_root: &Path,
    parent_dir: &str,
    slug: &str,
    bookmark: &str,
    ws_abs_dir: &str,
) -> VcsResult<VcsGuestReply> {
    if let Ok(git_repo) = open_git_repo_lenient(repo_root) {
        ensure_git_info_exclude(git_repo.path())?;
    }

    let parent_path = resolve_ws_dir_path(repo_root, parent_dir);
    let (mut parent_ws, mut repo, parent_wc) =
        snapshot_workspace(repo_root, &parent_path, &NothingMatcher, true)?;
    let parent_ws_name = parent_ws.workspace_name().to_owned();

    let is_empty_cursor = parent_wc
        .is_empty(repo.as_ref())
        .map_err(|e| vcs_err("check parent wc empty", e))?
        && parent_wc.description().is_empty()
        && parent_wc.parent_ids().len() == 1
        && parent_wc.parent_ids()[0] != *repo.store().root_commit_id();

    let scaffold_commit = if is_empty_cursor {
        repo.store()
            .get_commit(&parent_wc.parent_ids()[0])
            .map_err(|e| vcs_err("load parent @- scaffold commit", e))?
    } else {
        let pinned = parent_wc.clone();
        let mut tx = repo.start_transaction();
        let next_parent_wc = tx
            .repo_mut()
            .check_out(parent_ws_name.clone(), &pinned)
            .map_err(|e| vcs_err("advance parent working copy onto empty cursor", e))?;
        repo = commit_tx(
            tx,
            "commit parent scaffold pin",
            "pin parent scaffold before child spawn",
        )?;
        let next_parent_wc = workspace_wc_commit(&repo, &parent_ws_name).unwrap_or(next_parent_wc);
        parent_ws
            .check_out(repo.op_id().clone(), None, &next_parent_wc)
            .map_err(|e| vcs_err("update parent working copy after pin", e))?;
        pinned
    };

    let child_ws_name = WorkspaceNameBuf::from(slug.to_string());
    if repo.view().get_wc_commit_id(&child_ws_name).is_some() {
        let mut tx = repo.start_transaction();
        let _ = tx.repo_mut().remove_wc_commit(&child_ws_name);
        repo = commit_tx(
            tx,
            "commit forget stale child ws",
            "forget stale child workspace before spawn",
        )?;
    }

    let ctl_root = exo_control_root_for_repo(repo_root);
    let child_ws_path = PathBuf::from(ws_abs_dir);
    for dir in [
        child_ws_path.clone(),
        ctl_root.join("tmp").join(slug),
        ctl_root.join("spill").join(slug),
        ctl_root.join("py_shim").join(slug),
    ] {
        let _ = std::fs::remove_dir_all(&dir);
    }
    setup_actor_ctl_dirs(&ctl_root, slug)?;
    std::fs::create_dir_all(&child_ws_path)
        .map_err(|e| vcs_err("mkdir child workspace root", e))?;

    let (mut child_ws, repo_after_init) = Workspace::init_workspace_with_existing_repo(
        &child_ws_path,
        parent_ws.repo_path(),
        &repo,
        &*default_working_copy_factory(),
        child_ws_name.clone(),
    )
    .map_err(|e| vcs_err("init secondary child jj workspace", e))?;

    let mut tx = repo_after_init.start_transaction();
    let child_wc = tx
        .repo_mut()
        .check_out(child_ws_name.clone(), &scaffold_commit)
        .map_err(|e| vcs_err("check out scaffold in child workspace", e))?;
    tx.repo_mut().set_local_bookmark_target(
        RefName::new(bookmark),
        RefTarget::normal(scaffold_commit.id().clone()),
    );
    let final_repo = commit_tx(
        tx,
        "commit child scaffold checkout",
        "checkout scaffold in child workspace",
    )?;
    let child_wc = workspace_wc_commit(&final_repo, &child_ws_name).unwrap_or(child_wc);
    child_ws
        .check_out(final_repo.op_id().clone(), None, &child_wc)
        .map_err(|e| vcs_err("materialize child workspace files", e))?;

    symlink_repo_node_modules(repo_root, &child_ws_path)?;

    Ok(VcsGuestReply::ChildSpawned {
        scaffold_commit_id: scaffold_commit.id().hex(),
        child_wc_commit_id: child_wc.id().hex(),
        jj_op_id: final_repo.op_id().hex(),
    })
}

pub(super) fn op_cleanup_child_workspace(
    repo_root: &Path,
    slug: &str,
    bookmark: &str,
    ws_dir: &str,
    abandon_commit_id: Option<&str>,
    delete_bookmark: bool,
) -> VcsResult<VcsGuestReply> {
    let settings = build_user_settings()?;
    let (_ws, repo) = load_workspace_and_repo(&settings, repo_root)?;
    let child_ws_name = WorkspaceNameBuf::from(slug.to_string());

    let empty_wc_to_abandon: Option<Commit> = repo
        .view()
        .get_wc_commit_id(&child_ws_name)
        .and_then(|cid| repo.store().get_commit(cid).ok())
        .filter(|c| {
            c.id() != repo.store().root_commit_id()
                && c.description().is_empty()
                && c.is_empty(repo.as_ref()).unwrap_or(false)
        });

    let mut tx = repo.start_transaction();
    let _ = tx.repo_mut().remove_wc_commit(&child_ws_name);

    let explicit_abandon = abandon_commit_id.map(str::trim).unwrap_or("");
    if !explicit_abandon.is_empty() {
        if let Some(cid) = CommitId::try_from_hex(explicit_abandon) {
            if &cid != tx.repo().store().root_commit_id() {
                if let Ok(c) = tx.repo().store().get_commit(&cid) {
                    tx.repo_mut().record_abandoned_commit(&c);
                }
            }
        }
    } else if let Some(empty_wc) = empty_wc_to_abandon {
        if tx.repo().view().heads().contains(empty_wc.id()) {
            tx.repo_mut().record_abandoned_commit(&empty_wc);
        }
    }

    if delete_bookmark {
        tx.repo_mut()
            .set_local_bookmark_target(RefName::new(bookmark), RefTarget::absent());
    }
    if tx.repo().has_rewrites() {
        tx.repo_mut()
            .rebase_descendants()
            .map_err(|e| vcs_err("rebase descendants during cleanup_child_workspace", e))?;
    }
    if tx.repo().has_changes() {
        let _ = commit_tx(
            tx,
            "commit cleanup_child_workspace",
            "cleanup child workspace",
        )?;
    }

    let ctl_root = exo_control_root_for_repo(repo_root);
    let ws_path = resolve_ws_dir_path(repo_root, ws_dir);
    for dir in [
        ws_path,
        ctl_root.join("tmp").join(slug),
        ctl_root.join("spill").join(slug),
        ctl_root.join("py_shim").join(slug),
    ] {
        let _ = std::fs::remove_dir_all(&dir);
    }
    Ok(VcsGuestReply::Unit)
}

pub(super) fn op_write_actor_spill_file(
    repo_root: &Path,
    slug: &str,
    clean_filename: &str,
    content: &str,
) -> VcsResult<VcsGuestReply> {
    let target = exo_control_root_for_repo(repo_root)
        .join("spill")
        .join(slug)
        .join(clean_filename);
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent).map_err(|e| vcs_err("mkdir spill parent", e))?;
    }
    std::fs::write(&target, content.as_bytes()).map_err(|e| vcs_err("write spill file", e))?;
    Ok(VcsGuestReply::Unit)
}

fn find_roots_of_range(
    repo: &Arc<ReadonlyRepo>,
    parent_id: &CommitId,
    child_at_id: &CommitId,
) -> VcsResult<Vec<Commit>> {
    let index = repo.index();
    let root_id = repo.store().root_commit_id();
    if index
        .is_ancestor(child_at_id, parent_id)
        .map_err(|e| vcs_err("index.is_ancestor", e))?
    {
        return Ok(Vec::new());
    }
    let mut visited: HashSet<CommitId> = HashSet::new();
    let mut queue: VecDeque<CommitId> = VecDeque::new();
    let mut in_range: Vec<Commit> = Vec::new();
    visited.insert(child_at_id.clone());
    queue.push_back(child_at_id.clone());

    while let Some(cur_id) = queue.pop_front() {
        if &cur_id == root_id {
            continue;
        }
        let is_anc = index
            .is_ancestor(&cur_id, parent_id)
            .map_err(|e| vcs_err("index.is_ancestor walk", e))?;
        if is_anc {
            continue;
        }
        let commit = repo
            .store()
            .get_commit(&cur_id)
            .map_err(|e| vcs_err("load commit in rebase walk", e))?;
        for pid in commit.parent_ids() {
            if visited.insert(pid.clone()) {
                queue.push_back(pid.clone());
            }
        }
        in_range.push(commit);
    }

    let in_range_ids: HashSet<CommitId> = in_range.iter().map(|c| c.id().clone()).collect();
    let roots: Vec<Commit> = in_range
        .into_iter()
        .filter(|c| !c.parent_ids().iter().any(|pid| in_range_ids.contains(pid)))
        .collect();
    Ok(roots)
}

pub(super) fn op_rebase_children_onto_scaffold(
    repo_root: &Path,
    parent_commit_hex: &str,
    children: &[VcsChildRebaseSpec],
) -> VcsResult<VcsGuestReply> {
    if children.is_empty() {
        return Ok(VcsGuestReply::ChildrenRebased(Vec::new()));
    }

    // Snapshot all target child workspaces first so dirty `@` edits are included in conflict probes.
    for child in children {
        let ws_path = resolve_ws_dir_path(repo_root, &child.ws_dir);
        let _ = snapshot_workspace(repo_root, &ws_path, &NothingMatcher, true)?;
    }

    let settings = build_user_settings()?;
    let (_root_ws, repo) = load_workspace_and_repo(&settings, repo_root)?;
    let parent_commit = load_commit_ensuring_imported(&repo, parent_commit_hex, "parent_scaffold")?;

    // Pass 1: Pure in-memory mergeability probe (`0` op-log churn or workspace mutations on conflict).
    for child in children {
        let ws_path = resolve_ws_dir_path(repo_root, &child.ws_dir);
        let (child_ws, _) = load_workspace_and_repo(&settings, &ws_path)?;
        let child_wc = workspace_wc_commit(&repo, child_ws.workspace_name())?;
        let roots = find_roots_of_range(&repo, parent_commit.id(), child_wc.id())?;
        if roots.is_empty() {
            continue;
        }
        let probe_tree = jj_lib::rewrite::merge_commit_trees(
            repo.as_ref(),
            &[parent_commit.clone(), child_wc.clone()],
        )
        .block_on()
        .map_err(|e| vcs_err("probe child rebase merge_commit_trees", e))?;
        if probe_tree.has_conflict() {
            let conflicted_paths = collect_conflicted_paths(&probe_tree);
            return Ok(VcsGuestReply::ChildrenRebased(vec![ChildRebaseOutcome {
                child_actor: child.child_actor.clone(),
                new_commit_id: child_wc.id().hex(),
                jj_op_id: repo.op_id().hex(),
                has_conflicts: true,
                conflicted_paths,
            }]));
        }
    }

    // Pass 2: All children merge cleanly; rebase each child using `child_ws`'s own `ReadonlyRepo`
    // (`Arc::ptr_eq` store invariant for `LocalWorkingCopy::check_out`) and materialize on disk.
    let mut outcomes = Vec::with_capacity(children.len());
    for child in children {
        let ws_path = resolve_ws_dir_path(repo_root, &child.ws_dir);
        let (mut child_ws, child_repo) = load_workspace_and_repo(&settings, &ws_path)?;
        let child_ws_name = child_ws.workspace_name().to_owned();
        let child_parent_commit =
            load_commit_ensuring_imported(&child_repo, parent_commit_hex, "parent_scaffold")?;
        let child_wc = workspace_wc_commit(&child_repo, &child_ws_name)?;
        let roots = find_roots_of_range(&child_repo, child_parent_commit.id(), child_wc.id())?;

        let mut tx = child_repo.start_transaction();
        if roots.is_empty() {
            let _ = tx
                .repo_mut()
                .check_out(child_ws_name.clone(), &child_parent_commit)
                .map_err(|e| vcs_err("advance idle child onto updated scaffold", e))?;
        } else {
            for root_c in roots {
                let mut new_parents: Vec<CommitId> = Vec::new();
                for pid in root_c.parent_ids() {
                    let is_anc = child_repo
                        .index()
                        .is_ancestor(pid, child_parent_commit.id())
                        .unwrap_or(false);
                    let mapped = if is_anc {
                        child_parent_commit.id().clone()
                    } else {
                        pid.clone()
                    };
                    if !new_parents.contains(&mapped) {
                        new_parents.push(mapped);
                    }
                }
                if new_parents.is_empty() {
                    new_parents.push(child_parent_commit.id().clone());
                }
                jj_lib::rewrite::rebase_commit(tx.repo_mut(), root_c, new_parents)
                    .block_on()
                    .map_err(|e| vcs_err("rebase child root commit", e))?;
            }
            tx.repo_mut()
                .rebase_descendants()
                .map_err(|e| vcs_err("rebase child descendants", e))?;
        }

        if tx.repo().has_rewrites() {
            tx.repo_mut()
                .rebase_descendants()
                .map_err(|e| vcs_err("rebase child descendants", e))?;
        }

        let updated_wc = {
            let wc_id = tx
                .repo()
                .view()
                .get_wc_commit_id(&child_ws_name)
                .cloned()
                .ok_or_else(|| {
                    format!("rebased child `{}` missing wc_commit", child.child_actor)
                })?;
            tx.repo()
                .store()
                .get_commit(&wc_id)
                .map_err(|e| vcs_err("load rebased child wc_commit", e))?
        };
        tx.repo_mut().set_local_bookmark_target(
            RefName::new(&child.bookmark),
            RefTarget::normal(updated_wc.id().clone()),
        );
        let new_child_repo = commit_tx(
            tx,
            "commit child rebase transaction",
            format!("rebase child workspace {} onto scaffold", child.child_actor),
        )?;
        let updated_wc = workspace_wc_commit(&new_child_repo, &child_ws_name).unwrap_or(updated_wc);
        child_ws
            .check_out(new_child_repo.op_id().clone(), None, &updated_wc)
            .map_err(|e| vcs_err("check out rebased child workspace on disk", e))?;

        let wc_tree = updated_wc
            .tree()
            .map_err(|e| vcs_err("read rebased child tree", e))?;
        let has_conflicts = wc_tree.has_conflict();
        let conflicted_paths = if has_conflicts {
            collect_conflicted_paths(&wc_tree)
        } else {
            Vec::new()
        };

        outcomes.push(ChildRebaseOutcome {
            child_actor: child.child_actor.clone(),
            new_commit_id: updated_wc.id().hex(),
            jj_op_id: new_child_repo.op_id().hex(),
            has_conflicts,
            conflicted_paths,
        });
    }

    Ok(VcsGuestReply::ChildrenRebased(outcomes))
}

pub(super) fn op_octo_merge_children(
    repo_root: &Path,
    parent_dir: &str,
    parent_bookmark: &str,
    child_commits: &[String],
    message: &str,
) -> VcsResult<VcsGuestReply> {
    let parent_path = resolve_ws_dir_path(repo_root, parent_dir);
    let (mut parent_ws, repo, parent_wc) =
        snapshot_workspace(repo_root, &parent_path, &NothingMatcher, true)?;
    let pre_merge_op_id = repo.op_id().hex();
    let parent_eff = effective_commit_for_wc(&repo, &parent_wc)?;

    let mut commits: Vec<Commit> = Vec::with_capacity(1 + child_commits.len());
    commits.push(parent_eff.clone());
    for sha in child_commits {
        let c = load_commit_ensuring_imported(&repo, sha, "child_commit")?;
        commits.push(c);
    }

    let merged_tree = jj_lib::rewrite::merge_commit_trees(repo.as_ref(), &commits)
        .block_on()
        .map_err(|e| vcs_err("merge_commit_trees in octo_merge_children", e))?;

    if merged_tree.has_conflict() {
        let conflicted_paths = collect_conflicted_paths(&merged_tree);
        return Ok(VcsGuestReply::OctoMerged {
            merge_commit_id: parent_eff.id().hex(),
            pre_merge_op_id: pre_merge_op_id.clone(),
            post_merge_op_id: pre_merge_op_id,
            has_conflicts: true,
            conflicted_paths,
        });
    }

    let parent_eff_tree = parent_eff
        .tree()
        .map_err(|e| vcs_err("load parent_eff tree", e))?;
    if has_leftover_conflict_markers(&parent_eff_tree, &merged_tree)? {
        return Ok(VcsGuestReply::OctoMerged {
            merge_commit_id: parent_eff.id().hex(),
            pre_merge_op_id: pre_merge_op_id.clone(),
            post_merge_op_id: pre_merge_op_id,
            has_conflicts: true,
            conflicted_paths: Vec::new(),
        });
    }

    let parent_ws_name = parent_ws.workspace_name().to_owned();
    let parent_ids: Vec<CommitId> = commits.iter().map(|c| c.id().clone()).collect();
    let mut tx = repo.start_transaction();
    let merge_commit = tx
        .repo_mut()
        .new_commit(parent_ids, merged_tree.id())
        .set_description(message)
        .write()
        .map_err(|e| vcs_err("write octo-merge commit", e))?;
    let next_parent_wc = tx
        .repo_mut()
        .check_out(parent_ws_name.clone(), &merge_commit)
        .map_err(|e| vcs_err("check out empty @ commit on octo-merge", e))?;
    tx.repo_mut().set_local_bookmark_target(
        RefName::new(parent_bookmark),
        RefTarget::normal(merge_commit.id().clone()),
    );
    if tx.repo().has_rewrites() {
        tx.repo_mut()
            .rebase_descendants()
            .map_err(|e| vcs_err("rebase descendants on octo-merge", e))?;
    }
    let _ = jj_lib::git::export_refs(tx.repo_mut());
    let new_repo = commit_tx(
        tx,
        "commit octo-merge transaction",
        "octo-merge child commits",
    )?;
    let next_parent_wc = workspace_wc_commit(&new_repo, &parent_ws_name).unwrap_or(next_parent_wc);
    parent_ws
        .check_out(new_repo.op_id().clone(), None, &next_parent_wc)
        .map_err(|e| vcs_err("materialize octo-merge in parent workspace", e))?;

    Ok(VcsGuestReply::OctoMerged {
        merge_commit_id: merge_commit.id().hex(),
        pre_merge_op_id,
        post_merge_op_id: new_repo.op_id().hex(),
        has_conflicts: false,
        conflicted_paths: Vec::new(),
    })
}
