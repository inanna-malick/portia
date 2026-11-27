//! True VCS-aware standalone sandbox materializer (`[R2-01]`) and `flight fork` sandbox cloner:
//! - Materializes standalone `<dst_canon>/.git` from standalone Git checkouts, linked Git
//!   worktrees (`gitdir:` files), shared `objects/info/alternates` stores, and colocated or
//!   non-colocated/linked `jj` workspaces without mutating `source_repo`.
//! - Copies working-tree files while skipping `.git`, `.jj`, `.exo_workspaces`,
//!   `.exo_sandbox_sentinel`, top-level `target/`, and nested submodule `.git` pointers, and
//!   validates/relativizes symlinks so nothing in `<dst_canon>` points back to the host repo.
//! - Forks an existing verified sandbox (`DisposableSandboxDir::fork_from_sandbox`) into a fresh
//!   empty child directory, rewriting `.jj/repo/store/git_target` to `"../../../.git"` and
//!   verifying full VCS ownership before `restore_local_jj_op_and_checkout` runs.

mod git_store;
use git_store::{materialize_standalone_git_dir, resolve_source_git_state};
mod copy_tree;
use copy_tree::{copy_sandbox_tree_for_fork, copy_working_tree_for_source_clone};

use super::ownership::{
    decode_jj_path_bytes, ensure_dest_dir_absent_or_empty, stamp_sandbox_sentinel,
    verify_sandbox_vcs_ownership, DisposableSandboxDir, EXO_SANDBOX_SENTINEL_FILENAME,
};
use super::{
    compute_relative_path_between_dirs, is_preserved_cache_dir_name, load_local_jj_workspace,
    make_tree_user_writable_no_follow, open_local_gix_repo, remove_path_or_dir_writable,
    seed_tracked_git_exclude_patterns, validate_link_target_stays_within_root,
};
use jj_lib::object_id::ObjectId as _;
use jj_lib::repo::Repo as _;
use std::collections::BTreeSet;
use std::fs::OpenOptions;
use std::io::Write as _;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static MATERIALIZE_STAGE_SEQ: AtomicU64 = AtomicU64::new(0);

pub(super) struct DestinationMaterializeReservation {
    lock_path: PathBuf,
}

impl DestinationMaterializeReservation {
    pub(super) fn acquire(
        dest_dir: &Path,
        op_label: &str,
    ) -> Result<(Self, PathBuf, String), String> {
        let raw_parent = dest_dir.parent().filter(|p| !p.as_os_str().is_empty());
        let parent_dir = raw_parent.unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent_dir).map_err(|e| {
            format!(
                "creating parent directory {} for {op_label}: {e}",
                parent_dir.display()
            )
        })?;
        let parent_canon = parent_dir.canonicalize().map_err(|e| {
            format!(
                "canonicalizing parent directory {} for {op_label}: {e}",
                parent_dir.display()
            )
        })?;
        let dest_name = dest_dir
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty() && *s != "." && *s != "..")
            .ok_or_else(|| {
                format!(
                    "destination {} must have a normal leaf directory name for {op_label}",
                    dest_dir.display()
                )
            })?
            .to_owned();
        let lock_path = parent_canon.join(format!(".exo_materialize_lock.{dest_name}"));
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
            .map_err(|e| {
                if e.kind() == std::io::ErrorKind::AlreadyExists {
                    format!(
                        "concurrent {op_label} reservation already active for {} ({})",
                        dest_dir.display(),
                        lock_path.display()
                    )
                } else {
                    format!(
                        "acquiring {op_label} reservation lock {}: {e}",
                        lock_path.display()
                    )
                }
            })?;
        let _ = writeln!(file, "pid={}", std::process::id());
        Ok((Self { lock_path }, parent_canon, dest_name))
    }
}

impl Drop for DestinationMaterializeReservation {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.lock_path);
    }
}

fn create_owned_stage_dir(
    parent_canon: &Path,
    dest_name: &str,
    op_label: &str,
) -> Result<PathBuf, String> {
    let seq = MATERIALIZE_STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
    let stage_dir = parent_canon.join(format!(
        ".exo_stage.{dest_name}.{}.{seq}",
        std::process::id()
    ));
    std::fs::create_dir(&stage_dir).map_err(|e| {
        format!(
            "creating exclusive staging directory {} for {op_label}: {e}",
            stage_dir.display()
        )
    })?;
    stage_dir.canonicalize().map_err(|e| {
        let _ = remove_path_or_dir_writable(&stage_dir);
        format!(
            "canonicalizing staging directory {} for {op_label}: {e}",
            stage_dir.display()
        )
    })
}

fn snapshot_source_vcs_pin(src_canon: &Path) -> Result<(Option<String>, Option<String>), String> {
    let git_head = if std::fs::symlink_metadata(src_canon.join(".git")).is_ok() {
        let repo = open_local_gix_repo(src_canon)?;
        Some(
            repo.head_id()
                .map_err(|e| format!("reading HEAD in {}: {e}", src_canon.display()))?
                .detach()
                .to_hex()
                .to_string(),
        )
    } else {
        None
    };
    let jj_op = if std::fs::symlink_metadata(src_canon.join(".jj")).is_ok() {
        let ws = load_local_jj_workspace(src_canon)?;
        let jj_repo = ws
            .repo_loader()
            .load_at_head()
            .map_err(|e| format!("reading jj head in {}: {e}", src_canon.display()))?;
        Some(jj_repo.op_id().hex())
    } else {
        None
    };
    Ok((git_head, jj_op))
}

pub(super) fn normalize_jj_git_target_to_standalone_dot_git(ws_canon: &Path) -> Result<(), String> {
    let git_target_file = ws_canon.join(".jj/repo/store/git_target");
    if std::fs::symlink_metadata(&git_target_file).is_err() {
        return Ok(());
    }
    let gt_meta = std::fs::symlink_metadata(&git_target_file).map_err(|e| {
        format!(
            "statting `.jj/repo/store/git_target` in {}: {e}",
            ws_canon.display()
        )
    })?;
    if gt_meta.file_type().is_symlink() || !gt_meta.file_type().is_file() {
        return Err(format!(
            "`.jj/repo/store/git_target` in {} must be a regular file",
            ws_canon.display()
        ));
    }
    // `jj-lib` stores raw path bytes in `git_target` with zero trailing newline!
    std::fs::write(&git_target_file, b"../../../.git").map_err(|e| {
        format!(
            "rewriting `.jj/repo/store/git_target` in {}: {e}",
            ws_canon.display()
        )
    })
}

fn cleanup_failed_materialization(dst_canon: &Path, dst_existed_before: bool) {
    if dst_existed_before {
        if let Ok(rd) = std::fs::read_dir(dst_canon) {
            for entry in rd.flatten() {
                let _ = remove_path_or_dir_writable(&entry.path());
            }
        }
    } else {
        let _ = remove_path_or_dir_writable(dst_canon);
    }
}

impl DisposableSandboxDir {
    /// Materialize a standalone VCS sandbox from `source_repo` into a fresh or completely empty
    /// `dest_sandbox_dir` (`[R2-01]`), leaving `source_repo` `100%` untouched (even when
    /// `source_repo` is a linked Git worktree with a `gitdir:` file or a colocated/linked `jj`
    /// workspace), skipping top-level `target/`, stamping a v2 `.exo_sandbox_sentinel` bound to
    /// `dst_canon`, and verifying full VCS ownership before returning.
    pub fn clone_from_source_repo(
        source_repo: &Path,
        dest_sandbox_dir: &Path,
    ) -> Result<Self, String> {
        let src_canon = source_repo.canonicalize().map_err(|e| {
            format!(
                "canonicalizing source workspace {}: {e}",
                source_repo.display()
            )
        })?;
        if !src_canon.is_dir() {
            return Err(format!(
                "source workspace {} is not a directory",
                src_canon.display()
            ));
        }

        let (_reservation, parent_canon, dest_name) =
            DestinationMaterializeReservation::acquire(dest_sandbox_dir, "clone_from_source_repo")?;
        let dst_target = parent_canon.join(&dest_name);
        if dst_target == src_canon {
            return Err(format!(
                "refusing to materialize disposable sandbox onto source repository {} in place",
                src_canon.display()
            ));
        }
        if src_canon.starts_with(&dst_target) {
            return Err(format!(
                "refusing to materialize disposable sandbox at ancestor {} of source repository {}",
                dst_target.display(),
                src_canon.display()
            ));
        }
        let dst_existed_before =
            ensure_dest_dir_absent_or_empty(dest_sandbox_dir, "clone_from_source_repo")?;

        let pin_before = snapshot_source_vcs_pin(&src_canon)?;
        let stage_canon =
            create_owned_stage_dir(&parent_canon, &dest_name, "clone_from_source_repo")?;
        let mut skip_canons = vec![stage_canon.clone()];
        if dst_existed_before {
            if let Ok(dc) = dest_sandbox_dir.canonicalize() {
                skip_canons.push(dc);
            }
        }

        let stage_res: Result<(), String> = (|| {
            let src_state = resolve_source_git_state(&src_canon)?;
            materialize_standalone_git_dir(&src_state, &stage_canon)?;
            copy_working_tree_for_source_clone(
                &src_canon,
                &stage_canon,
                &src_canon,
                &stage_canon,
                &skip_canons,
                0,
            )?;
            let pin_after = snapshot_source_vcs_pin(&src_canon)?;
            if pin_after != pin_before {
                return Err(format!(
                    "concurrent source VCS mutation detected during clone_from_source_repo on {} ({pin_before:?} -> {pin_after:?})",
                    src_canon.display()
                ));
            }
            Ok(())
        })();

        if let Err(err) = stage_res {
            let _ = remove_path_or_dir_writable(&stage_canon);
            return Err(err);
        }

        let dst_still_existed =
            match ensure_dest_dir_absent_or_empty(dest_sandbox_dir, "clone_from_source_repo") {
                Ok(existed) => existed,
                Err(err) => {
                    let _ = remove_path_or_dir_writable(&stage_canon);
                    return Err(err);
                }
            };
        if dst_still_existed {
            if let Err(err) = std::fs::remove_dir(dest_sandbox_dir) {
                let _ = remove_path_or_dir_writable(&stage_canon);
                return Err(format!(
                    "replacing empty destination {} before atomic swap: {err}",
                    dest_sandbox_dir.display()
                ));
            }
        }
        if let Err(err) = std::fs::rename(&stage_canon, dest_sandbox_dir) {
            let _ = remove_path_or_dir_writable(&stage_canon);
            if dst_existed_before {
                let _ = std::fs::create_dir_all(dest_sandbox_dir);
            }
            return Err(format!(
                "publishing staged sandbox {} -> {}: {err}",
                stage_canon.display(),
                dest_sandbox_dir.display()
            ));
        }

        let dst_canon = match dest_sandbox_dir.canonicalize() {
            Ok(c) => c,
            Err(e) => {
                cleanup_failed_materialization(dest_sandbox_dir, dst_existed_before);
                return Err(format!(
                    "canonicalizing disposable sandbox directory {}: {e}",
                    dest_sandbox_dir.display()
                ));
            }
        };

        let finalize_res: Result<(), String> = (|| {
            stamp_sandbox_sentinel(&dst_canon).map_err(|e| {
                format!(
                    "stamping {EXO_SANDBOX_SENTINEL_FILENAME} in {}: {e}",
                    dst_canon.display()
                )
            })?;
            verify_sandbox_vcs_ownership(&dst_canon)?;
            Ok(())
        })();

        if let Err(err) = finalize_res {
            cleanup_failed_materialization(&dst_canon, dst_existed_before);
            return Err(err);
        }

        Ok(Self::from_verified_canonical_path(dst_canon))
    }

    /// Fork an existing verified standalone sandbox (`parent_sandbox_root`) into a fresh or
    /// completely empty `fresh_child_ws_dir` (`portia-lab flight fork`), copying standalone `.git`
    /// and `.jj`, rewriting `.jj/repo/store/git_target` to `"../../../.git"`, stamping a v2
    /// `.exo_sandbox_sentinel` bound to `fresh_child_ws_dir`, and verifying full VCS ownership.
    pub fn fork_from_sandbox(
        parent_sandbox_root: &Path,
        fresh_child_ws_dir: &Path,
    ) -> Result<Self, String> {
        verify_sandbox_vcs_ownership(parent_sandbox_root)?;
        let parent_canon = parent_sandbox_root.canonicalize().map_err(|e| {
            format!(
                "canonicalizing parent sandbox {}: {e}",
                parent_sandbox_root.display()
            )
        })?;

        let (_reservation, child_parent_canon, child_name) =
            DestinationMaterializeReservation::acquire(fresh_child_ws_dir, "fork_from_sandbox")?;
        let child_target = child_parent_canon.join(&child_name);
        if child_target == parent_canon {
            return Err(format!(
                "refusing to fork disposable sandbox {} onto itself",
                parent_canon.display()
            ));
        }
        if parent_canon.starts_with(&child_target) {
            return Err(format!(
                "refusing to fork disposable sandbox into ancestor {} of parent {}",
                child_target.display(),
                parent_canon.display()
            ));
        }
        let dst_existed_before =
            ensure_dest_dir_absent_or_empty(fresh_child_ws_dir, "fork_from_sandbox")?;

        let pin_before = snapshot_source_vcs_pin(&parent_canon)?;
        let stage_canon =
            create_owned_stage_dir(&child_parent_canon, &child_name, "fork_from_sandbox")?;
        let mut skip_canons = vec![stage_canon.clone()];
        if dst_existed_before {
            if let Ok(cc) = fresh_child_ws_dir.canonicalize() {
                skip_canons.push(cc);
            }
        }

        let stage_res: Result<(), String> = (|| {
            copy_sandbox_tree_for_fork(
                &parent_canon,
                &stage_canon,
                &parent_canon,
                &stage_canon,
                &skip_canons,
                0,
            )?;
            let pin_after = snapshot_source_vcs_pin(&parent_canon)?;
            if pin_after != pin_before {
                return Err(format!(
                    "concurrent parent sandbox VCS mutation detected during fork_from_sandbox on {} ({pin_before:?} -> {pin_after:?})",
                    parent_canon.display()
                ));
            }
            Ok(())
        })();

        if let Err(err) = stage_res {
            let _ = remove_path_or_dir_writable(&stage_canon);
            return Err(err);
        }

        let dst_still_existed =
            match ensure_dest_dir_absent_or_empty(fresh_child_ws_dir, "fork_from_sandbox") {
                Ok(existed) => existed,
                Err(err) => {
                    let _ = remove_path_or_dir_writable(&stage_canon);
                    return Err(err);
                }
            };
        if dst_still_existed {
            if let Err(err) = std::fs::remove_dir(fresh_child_ws_dir) {
                let _ = remove_path_or_dir_writable(&stage_canon);
                return Err(format!(
                    "replacing empty child destination {} before atomic swap: {err}",
                    fresh_child_ws_dir.display()
                ));
            }
        }
        if let Err(err) = std::fs::rename(&stage_canon, fresh_child_ws_dir) {
            let _ = remove_path_or_dir_writable(&stage_canon);
            if dst_existed_before {
                let _ = std::fs::create_dir_all(fresh_child_ws_dir);
            }
            return Err(format!(
                "publishing staged forked sandbox {} -> {}: {err}",
                stage_canon.display(),
                fresh_child_ws_dir.display()
            ));
        }

        let child_canon = match fresh_child_ws_dir.canonicalize() {
            Ok(c) => c,
            Err(e) => {
                cleanup_failed_materialization(fresh_child_ws_dir, dst_existed_before);
                return Err(format!(
                    "canonicalizing forked child sandbox directory {}: {e}",
                    fresh_child_ws_dir.display()
                ));
            }
        };

        let finalize_res: Result<(), String> = (|| {
            normalize_jj_git_target_to_standalone_dot_git(&child_canon)?;
            stamp_sandbox_sentinel(&child_canon).map_err(|e| {
                format!(
                    "stamping {EXO_SANDBOX_SENTINEL_FILENAME} in forked child {}: {e}",
                    child_canon.display()
                )
            })?;
            verify_sandbox_vcs_ownership(&child_canon)?;
            Ok(())
        })();

        if let Err(err) = finalize_res {
            cleanup_failed_materialization(&child_canon, dst_existed_before);
            return Err(err);
        }

        Ok(Self::from_verified_canonical_path(child_canon))
    }
}

/// Recursively copy `src` into `dst` preserving regular file permissions and Unix symlinks (`0` `cp -a`).
pub fn copy_dir_recursive_preserving_symlinks(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry_res in std::fs::read_dir(src)? {
        let entry = entry_res?;
        let file_type = entry.file_type()?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());

        if file_type.is_symlink() {
            let link_target = std::fs::read_link(&src_path)?;
            if let Ok(existing_meta) = std::fs::symlink_metadata(&dst_path) {
                if existing_meta.file_type().is_dir() && !existing_meta.file_type().is_symlink() {
                    make_tree_user_writable_no_follow(&dst_path);
                    let _ = std::fs::remove_dir_all(&dst_path);
                } else {
                    let _ = std::fs::remove_file(&dst_path);
                }
            }
            #[cfg(unix)]
            {
                std::os::unix::fs::symlink(&link_target, &dst_path)?;
            }
            #[cfg(not(unix))]
            {
                if src_path.is_dir() {
                    copy_dir_recursive_preserving_symlinks(&src_path, &dst_path)?;
                } else if src_path.is_file() {
                    std::fs::copy(&src_path, &dst_path)?;
                }
            }
        } else if file_type.is_dir() {
            copy_dir_recursive_preserving_symlinks(&src_path, &dst_path)?;
        } else if file_type.is_file() {
            std::fs::copy(&src_path, &dst_path)?;
        }
    }
    Ok(())
}
