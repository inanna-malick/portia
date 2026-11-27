//! Pure-Rust workspace reset (`preinit_reset_workspace`), gated at entry by
//! [`verify_sandbox_vcs_ownership`] so neither unmarked checkouts nor linked worktrees can ever
//! have their `.jj`, index, `HEAD`, or untracked files touched.

use super::ownership::{
    stamp_sandbox_sentinel, verify_sandbox_vcs_ownership, DisposableSandboxDir,
    EXO_SANDBOX_SENTINEL_FILENAME,
};
use super::patch_export::{load_git_blob_bytes, read_base_tree_entries};
use super::{
    build_workspace_base_ignores, compute_relative_path_between_dirs,
    ensure_path_user_writable_no_follow, is_preserved_cache_dir_name, open_local_gix_repo,
    remove_path_or_dir_writable, seed_tracked_git_exclude_patterns,
    validate_link_target_stays_within_root,
};
use crate::sandbox::exo_control_root_for_repo;
use jj_lib::gitignore::GitIgnoreFile;
use portia_core::GitCommitSha;
use std::collections::BTreeSet;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

fn clean_untracked_preserving_gitignored(
    cur_dir: &Path,
    rel_prefix: &str,
    tracked_files: &BTreeSet<String>,
    tracked_ancestors: &BTreeSet<String>,
    parent_ignores: &Arc<GitIgnoreFile>,
) -> std::io::Result<()> {
    ensure_path_user_writable_no_follow(cur_dir);
    let local_ignores = parent_ignores
        .chain_with_file(rel_prefix, cur_dir.join(".gitignore"))
        .unwrap_or_else(|_| Arc::clone(parent_ignores));

    let entries: Vec<std::fs::DirEntry> = match std::fs::read_dir(cur_dir) {
        Ok(rd) => rd.filter_map(Result::ok).collect(),
        Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => return Ok(()),
        Err(err) => return Err(err),
    };
    for entry in entries {
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        if rel_prefix.is_empty() && (name == ".git" || name == EXO_SANDBOX_SENTINEL_FILENAME) {
            continue;
        }
        let rel = if rel_prefix.is_empty() {
            name.to_string()
        } else {
            format!("{rel_prefix}{name}")
        };
        let path = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };

        // Preserve both directory and symlinked `.venv`, `venv`, and `node_modules` caches
        // (`symlink_metadata` reports `is_symlink() == true` and `is_dir() == false` for `/app/.venv -> /opt/venv`!).
        if !tracked_files.contains(&rel) && is_preserved_cache_dir_name(name) {
            continue;
        }

        if ft.is_symlink() {
            if tracked_files.contains(&rel) {
                continue;
            }
            let dir_rel_slash = format!("{rel}/");
            if local_ignores.matches(&rel) || local_ignores.matches(&dir_rel_slash) {
                continue;
            }
            ensure_path_user_writable_no_follow(cur_dir);
            let _ = std::fs::remove_file(&path);
        } else if ft.is_dir() {
            let dir_rel_slash = format!("{rel}/");
            if tracked_ancestors.contains(&rel) {
                clean_untracked_preserving_gitignored(
                    &path,
                    &dir_rel_slash,
                    tracked_files,
                    tracked_ancestors,
                    &local_ignores,
                )?;
                if std::fs::read_dir(&path).is_ok_and(|mut it| it.next().is_none()) {
                    ensure_path_user_writable_no_follow(cur_dir);
                    let _ = std::fs::remove_dir(&path);
                }
            } else if local_ignores.matches(&dir_rel_slash) {
                // Strictly preserve `.gitignore`d directories (`target/`, `*.egg-info/`, etc.).
                continue;
            } else {
                ensure_path_user_writable_no_follow(&path);
                clean_untracked_preserving_gitignored(
                    &path,
                    &dir_rel_slash,
                    tracked_files,
                    tracked_ancestors,
                    &local_ignores,
                )?;
                if std::fs::read_dir(&path).is_ok_and(|mut it| it.next().is_none()) {
                    ensure_path_user_writable_no_follow(cur_dir);
                    let _ = std::fs::remove_dir(&path);
                }
            }
        } else if !tracked_files.contains(&rel) && !local_ignores.matches(&rel) {
            ensure_path_user_writable_no_follow(cur_dir);
            ensure_path_user_writable_no_follow(&path);
            let _ = std::fs::remove_file(&path);
        }
    }
    Ok(())
}

/// Reset a disposable Git sandbox cleanly to `base_git_rev` (or `HEAD` when `None`, never rewinding
/// newer commits to a stale `.git/info/exo_base_rev`!) in pure Rust (`gix` + `jj_lib::gitignore`),
/// verifying standalone VCS ownership first (`[R2-01]`), preserving `.gitignore`d caches (`target/`,
/// `*.egg-info/`, `node_modules/`, `.venv/`, including symlinked `.venv`/`node_modules`), failing
/// closed if `.jj` removal fails, and seeding `.git/info/exo_base_rev` + `TRACKED_GIT_EXCLUDE_PATTERNS`
/// into `.git/info/exclude`.
pub fn preinit_reset_workspace(
    sandbox: &DisposableSandboxDir,
    base_git_rev: Option<&str>,
) -> Result<GitCommitSha, String> {
    let workspace_root = sandbox.as_path();
    verify_sandbox_vcs_ownership(workspace_root)?;

    let jj_dir = workspace_root.join(".jj");
    if std::fs::symlink_metadata(&jj_dir).is_ok() {
        remove_path_or_dir_writable(&jj_dir)
            .map_err(|e| format!("removing stale .jj at {}: {e}", jj_dir.display()))?;
        if std::fs::symlink_metadata(&jj_dir).is_ok() {
            return Err(format!(
                "stale .jj at {} still exists after removal attempt",
                jj_dir.display()
            ));
        }
    }

    let exo_ws_dir = workspace_root.join(".exo_workspaces");
    if std::fs::symlink_metadata(&exo_ws_dir).is_ok() {
        remove_path_or_dir_writable(&exo_ws_dir).map_err(|e| {
            format!(
                "removing stale .exo_workspaces at {}: {e}",
                exo_ws_dir.display()
            )
        })?;
    }

    let ctl_root = exo_control_root_for_repo(workspace_root);
    if std::fs::symlink_metadata(&ctl_root).is_ok() {
        let _ = remove_path_or_dir_writable(&ctl_root);
    }

    let repo = open_local_gix_repo(workspace_root)?;
    let git_dir = repo.git_dir().to_path_buf();
    let exo_base_file = git_dir.join("info/exo_base_rev");

    let explicit_clean = base_git_rev.map(str::trim).filter(|s| !s.is_empty());

    let target_oid = if let Some(exp) = explicit_clean {
        let spec = format!("{exp}^{{commit}}");
        repo.rev_parse_single(spec.as_str())
            .map_err(|e| format!("resolving base_git_rev {exp:?}: {e}"))?
            .detach()
    } else {
        repo.head_id()
            .map_err(|e| format!("resolving HEAD: {e}"))?
            .detach()
    };

    let commit = repo
        .find_commit(target_oid)
        .map_err(|e| format!("finding commit {target_oid}: {e}"))?;
    let tree_oid = commit
        .tree_id()
        .map_err(|e| format!("reading commit tree_id: {e}"))?
        .detach();

    let base_entries = read_base_tree_entries(&repo, target_oid)?;

    let mut index = if tree_oid == gix::ObjectId::empty_tree(repo.object_hash()) {
        gix::index::File::from_state(
            gix::index::State::new(repo.object_hash()),
            repo.index_path(),
        )
    } else {
        repo.index_from_tree(&tree_oid)
            .map_err(|e| format!("index_from_tree({tree_oid}): {e}"))?
    };

    let mut tracked_files = BTreeSet::new();
    let mut tracked_ancestors = BTreeSet::new();
    for rel_str in base_entries.keys() {
        tracked_files.insert(rel_str.clone());
        let mut cur = Path::new(rel_str).parent();
        while let Some(p) = cur {
            let s = p.to_string_lossy();
            if s.is_empty() {
                break;
            }
            tracked_ancestors.insert(s.into_owned());
            cur = p.parent();
        }
    }

    // Pre-clean any type-mismatched paths (`file <-> symlink` or `dir <-> file/symlink`) and
    // restore write permission on read-only tracked files so `gix` checkout never writes through a
    // stale symlink or fails on `0444` files.
    for (rel, (_oid, base_mode)) in &base_entries {
        let disk_path = workspace_root.join(rel);
        if let Ok(meta) = std::fs::symlink_metadata(&disk_path) {
            let ft = meta.file_type();
            if base_mode.is_symlink() {
                if !ft.is_symlink() {
                    let _ = remove_path_or_dir_writable(&disk_path);
                }
            } else if !ft.is_file() {
                let _ = remove_path_or_dir_writable(&disk_path);
            } else {
                ensure_path_user_writable_no_follow(&disk_path);
            }
        }
    }

    let mut checkout_opts = repo
        .checkout_options(gix::worktree::stack::state::attributes::Source::IdMapping)
        .unwrap_or_default();
    checkout_opts.overwrite_existing = true;
    checkout_opts.destination_is_initially_empty = false;

    let odb = repo
        .objects
        .clone()
        .into_arc()
        .map_err(|e| format!("cloning ODB handle: {e}"))?;
    gix::worktree::state::checkout(
        &mut index,
        workspace_root,
        odb,
        &gix::progress::Discard,
        &gix::progress::Discard,
        &AtomicBool::new(false),
        checkout_opts,
    )
    .map_err(|e| format!("gix worktree checkout failed: {e}"))?;

    // Explicitly verify/materialize tracked `120000` symlinks under the same sandbox-containment
    // and in-tree remapping policy as `materialize.rs` (`B14`), even if `core.symlinks = false` was set.
    #[cfg(unix)]
    {
        let ws_canon = workspace_root.canonicalize().map_err(|e| {
            format!(
                "canonicalizing workspace root {}: {e}",
                workspace_root.display()
            )
        })?;
        for (rel, (oid, base_mode)) in &base_entries {
            if !base_mode.is_symlink() {
                continue;
            }
            let target_bytes = load_git_blob_bytes(&repo, *oid)?;
            let disk_path = ws_canon.join(rel);
            let target_str = match std::str::from_utf8(&target_bytes) {
                Ok(s) => s,
                Err(e) => {
                    let _ = remove_path_or_dir_writable(&disk_path);
                    return Err(format!("non-UTF-8 tracked symlink `{rel}` target: {e}"));
                }
            };
            let raw_target = Path::new(target_str);
            let rel_depth = Path::new(rel).parent().map_or(0, |p| {
                p.components()
                    .filter(|c| matches!(c, Component::Normal(_)))
                    .count()
            });
            let disk_parent = disk_path.parent().unwrap_or(&ws_canon);
            let effective_target: PathBuf = if !raw_target.is_absolute()
                && validate_link_target_stays_within_root(raw_target, rel_depth).is_ok()
            {
                raw_target.to_path_buf()
            } else if raw_target.is_absolute() {
                let candidate = raw_target
                    .canonicalize()
                    .unwrap_or_else(|_| raw_target.to_path_buf());
                if candidate.starts_with(&ws_canon) {
                    compute_relative_path_between_dirs(disk_parent, &candidate).unwrap_or(candidate)
                } else {
                    let _ = remove_path_or_dir_writable(&disk_path);
                    return Err(format!(
                        "refusing tracked symlink `{rel}` -> {target_str:?} escaping sandbox root {}",
                        ws_canon.display()
                    ));
                }
            } else {
                let _ = remove_path_or_dir_writable(&disk_path);
                return Err(format!(
                    "refusing tracked symlink `{rel}` -> {target_str:?} escaping sandbox root {}",
                    ws_canon.display()
                ));
            };

            let already_matches = std::fs::symlink_metadata(&disk_path)
                .is_ok_and(|m| m.file_type().is_symlink())
                && std::fs::read_link(&disk_path).is_ok_and(|cur| cur == effective_target);
            if !already_matches {
                let _ = remove_path_or_dir_writable(&disk_path);
                if let Some(parent) = disk_path.parent() {
                    std::fs::create_dir_all(parent)
                        .map_err(|e| format!("creating parent {}: {e}", parent.display()))?;
                }
                std::os::unix::fs::symlink(&effective_target, &disk_path)
                    .map_err(|e| format!("restoring symlink {}: {e}", disk_path.display()))?;
            }
            if let Ok(resolved) = disk_path.canonicalize() {
                if !resolved.starts_with(&ws_canon) {
                    let _ = remove_path_or_dir_writable(&disk_path);
                    return Err(format!(
                        "refusing tracked symlink `{rel}` -> {:?} resolving to {} outside sandbox {}",
                        effective_target,
                        resolved.display(),
                        ws_canon.display()
                    ));
                }
            }
        }
    }

    index
        .write(gix::index::write::Options::default())
        .map_err(|e| format!("writing .git/index: {e}"))?;

    let head_ref_name = gix::refs::FullName::try_from("HEAD")
        .map_err(|e| format!("constructing HEAD ref name: {e}"))?;
    let head_edit = gix::refs::transaction::RefEdit {
        change: gix::refs::transaction::Change::Update {
            log: gix::refs::transaction::LogChange {
                message: "exo base reset".into(),
                ..Default::default()
            },
            expected: gix::refs::transaction::PreviousValue::Any,
            new: gix::refs::Target::Object(target_oid),
        },
        name: head_ref_name,
        deref: false,
    };
    repo.edit_reference(head_edit)
        .map_err(|e| format!("updating HEAD to {target_oid}: {e}"))?;

    let resolved_hex = target_oid.to_hex().to_string();
    let info_dir = git_dir.join("info");
    std::fs::create_dir_all(&info_dir)
        .map_err(|e| format!("creating {}: {e}", info_dir.display()))?;
    std::fs::write(&exo_base_file, format!("{resolved_hex}\n"))
        .map_err(|e| format!("writing exo_base_rev: {e}"))?;
    seed_tracked_git_exclude_patterns(&git_dir)?;

    let root_ignores = build_workspace_base_ignores(workspace_root);
    clean_untracked_preserving_gitignored(
        workspace_root,
        "",
        &tracked_files,
        &tracked_ancestors,
        &root_ignores,
    )
    .map_err(|e| format!("cleaning untracked files: {e}"))?;
    stamp_sandbox_sentinel(workspace_root)
        .map_err(|e| format!("stamping {EXO_SANDBOX_SENTINEL_FILENAME}: {e}"))?;
    verify_sandbox_vcs_ownership(workspace_root)?;

    GitCommitSha::try_new(resolved_hex).map_err(|e| e.to_string())
}
