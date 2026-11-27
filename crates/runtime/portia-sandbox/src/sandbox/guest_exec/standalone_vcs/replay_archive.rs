//! Pure-Rust `.jj` op-log + `.git` replay `.tar.gz` archiving (`archive_vcs_replay_tar_gz`),
//! safe unpacking (`restore_vcs_replay_tar_gz`), and operation-log rollback
//! (`restore_local_jj_op_and_checkout`, gated at entry by [`verify_sandbox_vcs_ownership`]).

use super::materialize::normalize_jj_git_target_to_standalone_dot_git;
use super::ownership::{
    ensure_dest_dir_absent_or_empty, stamp_sandbox_sentinel, verify_sandbox_vcs_ownership,
    verify_standalone_vcs_topology, EXO_SANDBOX_SENTINEL_FILENAME,
};
use super::{
    build_workspace_base_ignores, load_local_jj_workspace, snapshot_and_export_local_jj,
    validate_link_target_stays_within_root, EXO_HEAD_TREE_TAR_REL, SNAPSHOT_MAX_NEW_FILE_BYTES,
};
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use jj_lib::backend::TreeValue;
use jj_lib::matchers::EverythingMatcher;
use jj_lib::object_id::ObjectId as _;
use jj_lib::op_walk;
use jj_lib::repo::Repo as _;
use jj_lib::working_copy::SnapshotOptions;
use pollster::FutureExt as _;
use portia_core::JjOpId;
use std::fs::File;
use std::path::{Component, Path, PathBuf};
use tokio::io::AsyncReadExt as _;

const MAX_PACKFILE_ARCHIVE_BYTES: u64 = 512 * 1024 * 1024;

/// Exit code returned by `portia-exo-guest archive-replay` when `.jj` is absent (`exit 44`).
pub const EXIT_CODE_MISSING_JJ_DIR: u8 = 44;

fn compute_dir_size_bytes(dir: &Path) -> u64 {
    walkdir::WalkDir::new(dir)
        .follow_links(false)
        .into_iter()
        .filter_map(Result::ok)
        .filter_map(|e| e.metadata().ok())
        .filter(|m| m.is_file())
        .map(|m| m.len())
        .sum()
}

fn append_rel_path_recursive_to_tar<W: std::io::Write>(
    builder: &mut tar::Builder<W>,
    workspace_root: &Path,
    rel_target: &Path,
    skip_rel: Option<&Path>,
) -> Result<(), String> {
    let full_start = workspace_root.join(rel_target);
    if !full_start.exists() && full_start.symlink_metadata().is_err() {
        return Ok(());
    }

    for entry_res in walkdir::WalkDir::new(&full_start).follow_links(false) {
        let entry = entry_res.map_err(|e| format!("walkdir {}: {e}", full_start.display()))?;
        let full_p = entry.path();
        let rel_p = full_p
            .strip_prefix(workspace_root)
            .map_err(|e| format!("strip_prefix: {e}"))?;
        if rel_p.as_os_str().is_empty() {
            continue;
        }
        if skip_rel.is_some_and(|sk| rel_p == sk) {
            continue;
        }
        let ft = entry.file_type();
        if ft.is_symlink() {
            let target = std::fs::read_link(full_p)
                .map_err(|e| format!("read_link({}): {e}", full_p.display()))?;
            let meta = std::fs::symlink_metadata(full_p)
                .map_err(|e| format!("symlink_metadata({}): {e}", full_p.display()))?;
            let mut hdr = tar::Header::new_gnu();
            hdr.set_metadata_in_mode(&meta, tar::HeaderMode::Deterministic);
            hdr.set_entry_type(tar::EntryType::Symlink);
            hdr.set_size(0);
            builder
                .append_link(&mut hdr, rel_p, target)
                .map_err(|e| format!("tar append_link({}): {e}", rel_p.display()))?;
        } else if ft.is_dir() {
            builder
                .append_dir(rel_p, full_p)
                .map_err(|e| format!("tar append_dir({}): {e}", rel_p.display()))?;
        } else if ft.is_file() {
            builder
                .append_path_with_name(full_p, rel_p)
                .map_err(|e| format!("tar append_path({}): {e}", rel_p.display()))?;
        }
    }
    Ok(())
}

fn build_jj_head_tree_fallback_tar(workspace_root: &Path) -> Result<Vec<u8>, String> {
    let ws = load_local_jj_workspace(workspace_root)?;
    let repo = ws
        .repo_loader()
        .load_at_head()
        .map_err(|e| format!("load_at_head: {e}"))?;
    let Some(wc_cid) = repo.view().get_wc_commit_id(ws.workspace_name()).cloned() else {
        return Ok(Vec::new());
    };
    let wc_commit = repo
        .store()
        .get_commit(&wc_cid)
        .map_err(|e| format!("get_commit: {e}"))?;
    let tree = wc_commit.tree().map_err(|e| format!("wc tree: {e}"))?;

    let mut tar_buf = Vec::new();
    {
        let mut tb = tar::Builder::new(&mut tar_buf);
        for (repo_path, val_res) in tree.entries() {
            let Ok(merged_val) = val_res else {
                continue;
            };
            let Some(Some(tv)) = merged_val.as_resolved() else {
                continue;
            };
            let rel_str = repo_path.as_internal_file_string();
            match tv {
                TreeValue::File { id, executable, .. } => {
                    let mut reader = repo
                        .store()
                        .read_file(&repo_path, id)
                        .block_on()
                        .map_err(|e| format!("read_file({rel_str}): {e}"))?;
                    let mut bytes = Vec::new();
                    reader
                        .read_to_end(&mut bytes)
                        .block_on()
                        .map_err(|e| format!("read_to_end({rel_str}): {e}"))?;
                    let mut hdr = tar::Header::new_gnu();
                    hdr.set_size(bytes.len() as u64);
                    hdr.set_mode(if *executable { 0o755 } else { 0o644 });
                    hdr.set_mtime(0);
                    hdr.set_cksum();
                    tb.append_data(&mut hdr, rel_str, bytes.as_slice())
                        .map_err(|e| format!("append_data({rel_str}): {e}"))?;
                }
                TreeValue::Symlink(id) => {
                    let target = repo
                        .store()
                        .read_symlink(&repo_path, id)
                        .block_on()
                        .map_err(|e| format!("read_symlink({rel_str}): {e}"))?;
                    let mut hdr = tar::Header::new_gnu();
                    hdr.set_entry_type(tar::EntryType::Symlink);
                    hdr.set_size(0);
                    hdr.set_mode(0o777);
                    hdr.set_mtime(0);
                    tb.append_link(&mut hdr, rel_str, Path::new(&target))
                        .map_err(|e| format!("append_link({rel_str}): {e}"))?;
                }
                TreeValue::Tree(_) => {}
                TreeValue::GitSubmodule(id) => {
                    return Err(format!(
                        "unsupported gitlink submodule entry `{rel_str}` (commit {}): standalone VCS requires flattened trees without gitlink submodules",
                        id.hex()
                    ));
                }
            }
        }
        tb.finish().map_err(|e| format!("tar finish: {e}"))?;
    }
    Ok(tar_buf)
}

/// Build `vcs_replay.jj.tar.gz` bytes from a local `.jj` workspace in pure Rust (`tar` + `flate2` + `jj-lib`).
pub fn archive_vcs_replay_tar_gz(workspace_root: &Path) -> Result<Vec<u8>, String> {
    if !workspace_root.join(".jj").is_dir() {
        return Err(format!(
            "workspace {} does not contain a `.jj` directory",
            workspace_root.display()
        ));
    }

    let _ = snapshot_and_export_local_jj(workspace_root, workspace_root);
    let _ = std::fs::remove_file(workspace_root.join(EXO_HEAD_TREE_TAR_REL));

    let enc = GzEncoder::new(Vec::new(), Compression::default());
    let mut builder = tar::Builder::new(enc);
    builder.follow_symlinks(false);

    append_rel_path_recursive_to_tar(
        &mut builder,
        workspace_root,
        Path::new(".jj"),
        Some(Path::new(EXO_HEAD_TREE_TAR_REL)),
    )?;

    for git_meta in [
        ".git/HEAD",
        ".git/config",
        ".git/info",
        ".git/refs",
        ".git/packed-refs",
        ".git/shallow",
    ] {
        append_rel_path_recursive_to_tar(&mut builder, workspace_root, Path::new(git_meta), None)?;
    }

    let mut need_tree_fallback = false;
    let git_objects = workspace_root.join(".git/objects");
    if git_objects.is_dir() {
        if let Ok(entries) = std::fs::read_dir(&git_objects) {
            let mut sorted_entries: Vec<PathBuf> =
                entries.filter_map(Result::ok).map(|e| e.path()).collect();
            sorted_entries.sort();
            for obj_path in sorted_entries {
                let Some(name) = obj_path.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                if name == "info" {
                    continue;
                }
                let rel_obj = Path::new(".git/objects").join(name);
                if name == "pack" {
                    if compute_dir_size_bytes(&obj_path) < MAX_PACKFILE_ARCHIVE_BYTES {
                        append_rel_path_recursive_to_tar(
                            &mut builder,
                            workspace_root,
                            &rel_obj,
                            None,
                        )?;
                    } else {
                        need_tree_fallback = true;
                    }
                } else {
                    append_rel_path_recursive_to_tar(&mut builder, workspace_root, &rel_obj, None)?;
                }
            }
        }
    }

    if need_tree_fallback {
        if let Ok(fallback_tar) = build_jj_head_tree_fallback_tar(workspace_root) {
            if !fallback_tar.is_empty() {
                let mut hdr = tar::Header::new_gnu();
                hdr.set_size(fallback_tar.len() as u64);
                hdr.set_mode(0o644);
                hdr.set_mtime(0);
                hdr.set_cksum();
                builder
                    .append_data(&mut hdr, EXO_HEAD_TREE_TAR_REL, fallback_tar.as_slice())
                    .map_err(|e| format!("append {EXO_HEAD_TREE_TAR_REL}: {e}"))?;
            }
        }
    }

    let gz_enc = builder
        .into_inner()
        .map_err(|e| format!("finalizing tar archive: {e}"))?;
    let gz_bytes = gz_enc
        .finish()
        .map_err(|e| format!("finishing gzip stream: {e}"))?;
    if gz_bytes.is_empty() {
        return Err("encoded replay archive is empty".to_string());
    }
    Ok(gz_bytes)
}

fn validate_clean_rel_tar_path(path: &Path) -> Result<(bool, usize), String> {
    if path.as_os_str().is_empty() || path.is_absolute() {
        return Err(format!("unsafe absolute or empty tar entry {path:?}"));
    }
    let mut normal_segs: Vec<&std::ffi::OsStr> = Vec::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(seg) => normal_segs.push(seg),
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("unsafe path traversal entry {path:?}"));
            }
        }
    }
    if normal_segs.is_empty() {
        return Err(format!("empty normalized tar entry {path:?}"));
    }
    let is_jj = normal_segs.first().is_some_and(|first| *first == ".jj");
    let parent_depth = normal_segs.len().saturating_sub(1);
    Ok((is_jj, parent_depth))
}

fn validate_tar_archive_entries_safe(archive_tar_gz: &Path) -> Result<(), String> {
    let file = File::open(archive_tar_gz)
        .map_err(|e| format!("opening replay archive {}: {e}", archive_tar_gz.display()))?;
    let mut archive = tar::Archive::new(GzDecoder::new(file));
    let entries = archive
        .entries()
        .map_err(|e| format!("reading tar entries {}: {e}", archive_tar_gz.display()))?;

    let mut has_jj = false;
    for entry_res in entries {
        let entry = entry_res.map_err(|e| format!("corrupt tar entry: {e}"))?;
        let raw_path = entry
            .path()
            .map_err(|e| format!("invalid tar entry path: {e}"))?;
        let (entry_is_jj, parent_depth) = validate_clean_rel_tar_path(&raw_path)?;
        if entry_is_jj {
            has_jj = true;
        }
        if let Some(link_name) = entry
            .link_name()
            .map_err(|e| format!("invalid tar link_name: {e}"))?
        {
            validate_link_target_stays_within_root(&link_name, parent_depth)
                .map_err(|detail| format!("{detail} in replay archive"))?;
        }
    }

    if !has_jj {
        return Err("replay archive does not contain `.jj/`".to_string());
    }
    Ok(())
}

/// Extract `archive_tar_gz` into `dest_workspace` (requiring `dest_workspace` to be either fresh/empty
/// or an already-verified disposable sandbox, and rejecting `..`, absolute paths, and escaping symlinks)
/// and materialize the archived `jj` `head_op_id` `@` working copy on disk.
pub fn restore_vcs_replay_tar_gz(archive_tar_gz: &Path, dest_workspace: &Path) -> Result<(), String> {
    let meta = std::fs::metadata(archive_tar_gz)
        .map_err(|e| format!("missing or unreadable archive {}: {e}", archive_tar_gz.display()))?;
    if !meta.is_file() || meta.len() == 0 {
        return Err(format!(
            "replay archive {} is empty or not a regular file",
            archive_tar_gz.display()
        ));
    }
    validate_tar_archive_entries_safe(archive_tar_gz)?;

    if ensure_dest_dir_absent_or_empty(dest_workspace, "restore_vcs_replay_tar_gz").is_err() {
        verify_sandbox_vcs_ownership(dest_workspace)?;
    }

    std::fs::create_dir_all(dest_workspace)
        .map_err(|e| format!("create_dir_all({}): {e}", dest_workspace.display()))?;
    let dest_canon = dest_workspace
        .canonicalize()
        .map_err(|e| format!("canonicalizing {}: {e}", dest_workspace.display()))?;

    let op_heads_dir = dest_canon.join(".jj/repo/op_heads/heads");
    if op_heads_dir.exists() {
        std::fs::remove_dir_all(&op_heads_dir).map_err(|e| {
            format!(
                "clearing stale op_heads {} before replay unpack: {e}",
                op_heads_dir.display()
            )
        })?;
    }

    {
        let file = File::open(archive_tar_gz)
            .map_err(|e| format!("re-opening archive {}: {e}", archive_tar_gz.display()))?;
        let mut archive = tar::Archive::new(GzDecoder::new(file));
        let entries = archive
            .entries()
            .map_err(|e| format!("tar entries failed: {e}"))?;
        for entry_res in entries {
            let mut entry = entry_res.map_err(|e| format!("tar entry read failed: {e}"))?;
            entry
                .unpack_in(&dest_canon)
                .map_err(|e| format!("tar unpack_in failed: {e}"))?;
        }
    }

    if dest_canon.join(".git").is_dir() {
        normalize_jj_git_target_to_standalone_dot_git(&dest_canon)?;
        verify_standalone_vcs_topology(&dest_canon)?;
    }

    let explicit_head_op = std::fs::read_dir(&op_heads_dir)
        .ok()
        .and_then(|mut it| it.find_map(Result::ok))
        .and_then(|e| e.file_name().into_string().ok())
        .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_hexdigit()));

    let mut ws = load_local_jj_workspace(&dest_canon)?;
    let op_selector = explicit_head_op.as_deref().unwrap_or("@");
    let target_op = op_walk::resolve_op_for_load(ws.repo_loader(), op_selector)
        .map_err(|e| format!("resolving archived op {op_selector:?}: {e}"))?;
    let repo = ws
        .repo_loader()
        .load_at(&target_op)
        .map_err(|e| format!("loading repo at archived op: {e}"))?;

    if dest_canon.join(".git").exists() {
        let mut tx = repo.start_transaction();
        let _ = jj_lib::git::export_refs(tx.repo_mut());
        // Drop `tx` without committing a new op so `op_heads` stays pinned at `target_op`.
    }

    let fallback_tar_path = dest_canon.join(EXO_HEAD_TREE_TAR_REL);
    if let Some(wc_cid) = repo.view().get_wc_commit_id(ws.workspace_name()).cloned() {
        let wc_commit = repo
            .store()
            .get_commit(&wc_cid)
            .map_err(|e| format!("missing commit {wc_cid:?} in restored store: {e}"))?;

        let mut locked_ws = ws
            .start_working_copy_mutation()
            .map_err(|e| format!("start_working_copy_mutation: {e}"))?;
        locked_ws
            .locked_wc()
            .recover(&repo.store().root_commit())
            .block_on()
            .map_err(|e| format!("recover root_commit: {e}"))?;
        if dest_canon.join(".git").exists() {
            let snap_opts = SnapshotOptions {
                base_ignores: build_workspace_base_ignores(&dest_canon),
                progress: None,
                start_tracking_matcher: &EverythingMatcher,
                max_new_file_size: SNAPSHOT_MAX_NEW_FILE_BYTES,
            };
            let _ = locked_ws.locked_wc().snapshot(&snap_opts).block_on();
        }

        match locked_ws.locked_wc().check_out(&wc_commit).block_on() {
            Ok(_) => {
                let _ = std::fs::remove_file(&fallback_tar_path);
                locked_ws
                    .finish(repo.op_id().clone())
                    .map_err(|e| format!("finish working copy state: {e}"))?;
            }
            Err(checkout_err) => {
                if fallback_tar_path.is_file() {
                    let tf = File::open(&fallback_tar_path)
                        .map_err(|e| format!("opening fallback tree tar: {e}"))?;
                    let mut fallback_arch = tar::Archive::new(tf);
                    let fb_entries = fallback_arch
                        .entries()
                        .map_err(|e| format!("reading fallback tree tar: {e}"))?;
                    for ent_res in fb_entries {
                        let mut ent =
                            ent_res.map_err(|e| format!("fallback tree entry error: {e}"))?;
                        let rel = ent
                            .path()
                            .map_err(|e| format!("fallback tree path error: {e}"))?;
                        let (_, parent_depth) = validate_clean_rel_tar_path(&rel)?;
                        if let Some(link_name) = ent
                            .link_name()
                            .map_err(|e| format!("fallback link_name error: {e}"))?
                        {
                            validate_link_target_stays_within_root(&link_name, parent_depth)
                                .map_err(|detail| format!("{detail} in fallback tree"))?;
                        }
                        ent.unpack_in(&dest_canon)
                            .map_err(|e| format!("unpacking fallback tree: {e}"))?;
                    }
                    let _ = std::fs::remove_file(&fallback_tar_path);
                    let _ = locked_ws.locked_wc().recover(&wc_commit).block_on();
                    locked_ws
                        .finish(repo.op_id().clone())
                        .map_err(|e| format!("finish fallback working copy: {e}"))?;
                } else {
                    return Err(format!(
                        "missing Git tree objects for restored commit {}: {checkout_err}",
                        wc_cid.hex()
                    ));
                }
            }
        }
    }

    stamp_sandbox_sentinel(&dest_canon).map_err(|e| {
        format!(
            "stamping {EXO_SANDBOX_SENTINEL_FILENAME} in {}: {e}",
            dest_canon.display()
        )
    })?;
    if dest_canon.join(".git").exists() {
        verify_sandbox_vcs_ownership(&dest_canon)?;
    }
    Ok(())
}

/// Restore a local `.jj` sandbox workspace to `op_id` (full hex or prefix) and check out its `@`
/// commit on disk, verifying full VCS ownership (`[R2-01]`) before touching `.jj` or working tree.
pub fn restore_local_jj_op_and_checkout(
    workspace_root: &Path,
    op_id: &JjOpId,
) -> Result<(), String> {
    verify_sandbox_vcs_ownership(workspace_root)?;
    if !workspace_root.join(".jj").is_dir() {
        return Err(format!(
            "workspace {} does not contain a `.jj` directory",
            workspace_root.display()
        ));
    }
    let op_str = op_id.as_str();
    let mut ws = load_local_jj_workspace(workspace_root)?;
    let head_repo = ws
        .repo_loader()
        .load_at_head()
        .map_err(|e| format!("load_at_head: {e}"))?;

    // Sync `TreeState` to current on-disk bytes before rolling back so `check_out` removes
    // post-op untracked files while preserving `.gitignore`d directories.
    if let Ok(mut locked_ws) = ws.start_working_copy_mutation() {
        let snap_opts = SnapshotOptions {
            base_ignores: build_workspace_base_ignores(workspace_root),
            progress: None,
            start_tracking_matcher: &EverythingMatcher,
            max_new_file_size: SNAPSHOT_MAX_NEW_FILE_BYTES,
        };
        let _ = locked_ws.locked_wc().snapshot(&snap_opts).block_on();
        let _ = locked_ws.finish(head_repo.op_id().clone());
    }

    let target_op = op_walk::resolve_op_for_load(ws.repo_loader(), op_str)
        .map_err(|e| format!("resolving op {op_str:?}: {e}"))?;
    let target_view = target_op
        .view()
        .map_err(|e| format!("reading op view {op_str:?}: {e}"))?;

    let mut tx = head_repo.start_transaction();
    tx.repo_mut().set_view(target_view.store_view().clone());
    if workspace_root.join(".git").exists() {
        let _ = jj_lib::git::export_refs(tx.repo_mut());
    }
    let repo = if tx.repo_mut().has_changes() {
        tx.commit(format!("restore to operation {op_str}"))
            .map_err(|e| format!("committing op restore: {e}"))?
    } else {
        head_repo
    };

    if let Some(wc_cid) = repo.view().get_wc_commit_id(ws.workspace_name()).cloned() {
        let wc_commit = repo
            .store()
            .get_commit(&wc_cid)
            .map_err(|e| format!("loading wc_commit: {e}"))?;
        ws.check_out(repo.op_id().clone(), None, &wc_commit)
            .map_err(|e| format!("checking out restored commit: {e}"))?;
    }
    Ok(())
}

/// Walk `.jj` operation ancestors in pure Rust (`jj-lib`) and return chronological [`JjOpId`]s
/// (oldest non-root operation first, current head operation last).
#[must_use]
pub fn list_local_jj_op_log_ids(workspace_root: &Path) -> Vec<JjOpId> {
    let Ok(ws) = load_local_jj_workspace(workspace_root) else {
        return Vec::new();
    };
    let op_store = ws.repo_loader().op_store();
    let op_heads_store = ws.repo_loader().op_heads_store();
    let Ok(head_ops) = op_walk::get_current_head_ops(op_store, op_heads_store.as_ref()) else {
        return Vec::new();
    };

    let root_op_id = op_store.root_operation_id();
    let mut ops_rev: Vec<JjOpId> = Vec::new();
    for op_res in op_walk::walk_ancestors(&head_ops) {
        let Ok(op) = op_res else {
            break;
        };
        if op.id() == root_op_id {
            continue;
        }
        if let Ok(valid_id) = JjOpId::try_new(op.id().hex()) {
            ops_rev.push(valid_id);
        }
    }
    ops_rev.reverse();
    ops_rev
}
