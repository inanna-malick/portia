use super::{vcs_err, VcsResult, MAX_DIFF_BLOB_BYTES};
use crate::sandbox::guest_protocol::VcsGuestReply;
use crate::sandbox::jj_dag::{GitTreeSha, TrackedTreeDigest};
use crate::types::{OwnedPathSet, WorkspaceRelPath};
use futures::StreamExt as _;
use jj_lib::backend::{FileId, SymlinkId, TreeValue};
use jj_lib::matchers::{EverythingMatcher, NothingMatcher};
use jj_lib::merged_tree::{MergedTree, TreeDiffEntry};
use jj_lib::object_id::ObjectId as _;
use jj_lib::repo_path::RepoPath;
use jj_lib::store::Store;
use sha2::{Digest, Sha256};
use similar::TextDiff;
use std::io::Write as _;
use std::path::Path;
use tokio::io::AsyncReadExt as _;

use super::snapshot::{
    build_user_settings, load_commit_ensuring_imported, load_workspace_and_repo,
    resolve_ws_dir_path, snapshot_workspace, snapshot_workspace_tracking_eligible,
};
async fn read_file_bounded_async(
    store: &Store,
    path: &RepoPath,
    id: &FileId,
    max_bytes: usize,
) -> VcsResult<Option<Vec<u8>>> {
    let reader = store
        .read_file(path, id)
        .await
        .map_err(|e| vcs_err(&format!("read blob {}", path.as_internal_file_string()), e))?;
    let cap_u64 = u64::try_from(max_bytes)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let mut limited = reader.take(cap_u64);
    let mut buf = Vec::new();
    limited.read_to_end(&mut buf).await.map_err(|e| {
        vcs_err(
            &format!("stream blob {}", path.as_internal_file_string()),
            e,
        )
    })?;
    if buf.len() > max_bytes || buf.contains(&0) {
        return Ok(None);
    }
    Ok(Some(buf))
}

async fn read_symlink_bytes_async(
    store: &Store,
    path: &RepoPath,
    id: &SymlinkId,
    max_bytes: usize,
) -> VcsResult<Option<Vec<u8>>> {
    let target = store.read_symlink(path, id).await.map_err(|e| {
        vcs_err(
            &format!("read symlink {}", path.as_internal_file_string()),
            e,
        )
    })?;
    let bytes = target.into_bytes();
    if bytes.len() > max_bytes || bytes.contains(&0u8) {
        return Ok(None);
    }
    Ok(Some(bytes))
}

#[derive(Clone, Debug)]
struct ResolvedPatchSide {
    mode: &'static str,
    short_id: String,
    full_id: String,
    kind: PatchSideKind,
}

#[derive(Clone, Debug)]
enum PatchSideKind {
    File(FileId),
    Symlink(SymlinkId),
    Unsupported,
}

fn describe_tree_value(val: Option<&TreeValue>) -> Option<ResolvedPatchSide> {
    let v = val?;
    match v {
        TreeValue::File {
            id,
            executable,
            copy_id: _,
        } => {
            let full = id.hex();
            let short = full.get(..10).unwrap_or(&full).to_string();
            Some(ResolvedPatchSide {
                mode: if *executable { "100755" } else { "100644" },
                short_id: short,
                full_id: full,
                kind: PatchSideKind::File(id.clone()),
            })
        }
        TreeValue::Symlink(id) => {
            let full = id.hex();
            let short = full.get(..10).unwrap_or(&full).to_string();
            Some(ResolvedPatchSide {
                mode: "120000",
                short_id: short,
                full_id: full,
                kind: PatchSideKind::Symlink(id.clone()),
            })
        }
        TreeValue::Tree(_) | TreeValue::GitSubmodule(_) => Some(ResolvedPatchSide {
            mode: "160000",
            short_id: "0000000000".to_string(),
            full_id: v.hex(),
            kind: PatchSideKind::Unsupported,
        }),
    }
}

async fn load_side_text_bytes(
    store: &Store,
    path: &RepoPath,
    side: &ResolvedPatchSide,
) -> VcsResult<Option<Vec<u8>>> {
    match &side.kind {
        PatchSideKind::File(fid) => {
            read_file_bounded_async(store, path, fid, MAX_DIFF_BLOB_BYTES).await
        }
        PatchSideKind::Symlink(sid) => {
            read_symlink_bytes_async(store, path, sid, MAX_DIFF_BLOB_BYTES).await
        }
        PatchSideKind::Unsupported => Ok(None),
    }
}

/// Generate a standard Git unified patch (`--no-renames`) directly from `jj-lib` trees using
/// `similar::TextDiff::from_lines` on byte slices (`\r\n` and missing-EOF-newline preserved),
/// skipping binary blobs containing NUL bytes or `> 1 MiB`.
fn render_git_unified_patch_from_trees(
    base_tree: &MergedTree,
    target_tree: &MergedTree,
    excluded_paths: &[OwnedPathSet],
) -> VcsResult<String> {
    if base_tree.id() == target_tree.id() {
        return Ok(String::new());
    }
    let store = target_tree.store();
    pollster::block_on(async {
        let mut out: Vec<u8> = Vec::new();
        let mut stream = base_tree.diff_stream(target_tree, &EverythingMatcher);
        while let Some(TreeDiffEntry { path, values }) = stream.next().await {
            let path_str = path.as_internal_file_string();
            if !excluded_paths.is_empty() {
                if let Ok(rel) = WorkspaceRelPath::new(path_str) {
                    if excluded_paths.iter().any(|ex| ex.permits_write(&rel)) {
                        continue;
                    }
                }
            }
            let diff = values.map_err(|e| vcs_err("read tree diff entry", e))?;
            let before_opt = diff.before.as_resolved().and_then(|v| v.as_ref());
            let after_opt = diff.after.as_resolved().and_then(|v| v.as_ref());
            let before_side = describe_tree_value(before_opt);
            let after_side = describe_tree_value(after_opt);

            match (before_side, after_side) {
                (None, None) => {}
                (None, Some(after)) => {
                    let Some(new_bytes) = load_side_text_bytes(store, &path, &after).await? else {
                        continue;
                    };
                    let _ = writeln!(out, "diff --git a/{path_str} b/{path_str}");
                    let _ = writeln!(out, "new file mode {}", after.mode);
                    let _ = writeln!(out, "index 0000000000..{}", after.short_id);
                    if !new_bytes.is_empty() {
                        let _ = writeln!(out, "--- /dev/null");
                        let _ = writeln!(out, "+++ b/{path_str}");
                        let text_diff = TextDiff::from_lines(&b""[..], new_bytes.as_slice());
                        text_diff
                            .unified_diff()
                            .context_radius(3)
                            .missing_newline_hint(true)
                            .to_writer(&mut out)
                            .map_err(|e| vcs_err("format added-file unified diff", e))?;
                    }
                }
                (Some(before), None) => {
                    let Some(old_bytes) = load_side_text_bytes(store, &path, &before).await? else {
                        continue;
                    };
                    let _ = writeln!(out, "diff --git a/{path_str} b/{path_str}");
                    let _ = writeln!(out, "deleted file mode {}", before.mode);
                    let _ = writeln!(out, "index {}..0000000000", before.short_id);
                    if !old_bytes.is_empty() {
                        let _ = writeln!(out, "--- a/{path_str}");
                        let _ = writeln!(out, "+++ /dev/null");
                        let text_diff = TextDiff::from_lines(old_bytes.as_slice(), &b""[..]);
                        text_diff
                            .unified_diff()
                            .context_radius(3)
                            .missing_newline_hint(true)
                            .to_writer(&mut out)
                            .map_err(|e| vcs_err("format deleted-file unified diff", e))?;
                    }
                }
                (Some(before), Some(after)) => {
                    if before.mode != after.mode
                        && (before.mode == "120000" || after.mode == "120000")
                    {
                        // Type change (file <-> symlink): emit delete + add so `git apply` applies cleanly.
                        if let Some(old_bytes) = load_side_text_bytes(store, &path, &before).await?
                        {
                            let _ = writeln!(out, "diff --git a/{path_str} b/{path_str}");
                            let _ = writeln!(out, "deleted file mode {}", before.mode);
                            let _ = writeln!(out, "index {}..0000000000", before.short_id);
                            if !old_bytes.is_empty() {
                                let _ = writeln!(out, "--- a/{path_str}");
                                let _ = writeln!(out, "+++ /dev/null");
                                TextDiff::from_lines(old_bytes.as_slice(), &b""[..])
                                    .unified_diff()
                                    .context_radius(3)
                                    .missing_newline_hint(true)
                                    .to_writer(&mut out)
                                    .map_err(|e| vcs_err("format typechange delete diff", e))?;
                            }
                        }
                        if let Some(new_bytes) = load_side_text_bytes(store, &path, &after).await? {
                            let _ = writeln!(out, "diff --git a/{path_str} b/{path_str}");
                            let _ = writeln!(out, "new file mode {}", after.mode);
                            let _ = writeln!(out, "index 0000000000..{}", after.short_id);
                            if !new_bytes.is_empty() {
                                let _ = writeln!(out, "--- /dev/null");
                                let _ = writeln!(out, "+++ b/{path_str}");
                                TextDiff::from_lines(&b""[..], new_bytes.as_slice())
                                    .unified_diff()
                                    .context_radius(3)
                                    .missing_newline_hint(true)
                                    .to_writer(&mut out)
                                    .map_err(|e| vcs_err("format typechange add diff", e))?;
                            }
                        }
                        continue;
                    }

                    let content_changed = before.full_id != after.full_id;
                    let mode_changed = before.mode != after.mode;
                    if !content_changed && !mode_changed {
                        continue;
                    }
                    if !content_changed {
                        let _ = writeln!(out, "diff --git a/{path_str} b/{path_str}");
                        let _ = writeln!(out, "old mode {}", before.mode);
                        let _ = writeln!(out, "new mode {}", after.mode);
                        continue;
                    }
                    let (Some(old_bytes), Some(new_bytes)) = (
                        load_side_text_bytes(store, &path, &before).await?,
                        load_side_text_bytes(store, &path, &after).await?,
                    ) else {
                        continue;
                    };
                    let _ = writeln!(out, "diff --git a/{path_str} b/{path_str}");
                    if mode_changed {
                        let _ = writeln!(out, "old mode {}", before.mode);
                        let _ = writeln!(out, "new mode {}", after.mode);
                        let _ = writeln!(out, "index {}..{}", before.short_id, after.short_id);
                    } else {
                        let _ = writeln!(
                            out,
                            "index {}..{} {}",
                            before.short_id, after.short_id, after.mode
                        );
                    }
                    if old_bytes != new_bytes {
                        let _ = writeln!(out, "--- a/{path_str}");
                        let _ = writeln!(out, "+++ b/{path_str}");
                        let text_diff =
                            TextDiff::from_lines(old_bytes.as_slice(), new_bytes.as_slice());
                        text_diff
                            .unified_diff()
                            .context_radius(3)
                            .missing_newline_hint(true)
                            .to_writer(&mut out)
                            .map_err(|e| vcs_err("format modified-file unified diff", e))?;
                    }
                }
            }
        }
        Ok(String::from_utf8_lossy(&out).into_owned())
    })
}

fn compute_tree_diff_digest(
    base_tree: &MergedTree,
    target_tree: &MergedTree,
) -> VcsResult<(bool, String)> {
    if base_tree.id() == target_tree.id() {
        let empty_hash = hex::encode(Sha256::digest(b""));
        return Ok((false, empty_hash));
    }
    pollster::block_on(async {
        let mut hasher = Sha256::new();
        let mut non_empty = false;
        let mut stream = base_tree.diff_stream(target_tree, &EverythingMatcher);
        while let Some(TreeDiffEntry { path, values }) = stream.next().await {
            let diff = values.map_err(|e| vcs_err("hash tree diff entry", e))?;
            non_empty = true;
            hasher.update(path.as_internal_file_string().as_bytes());
            hasher.update([0u8]);
            for side in [&diff.before, &diff.after] {
                for term in side.iter() {
                    match term {
                        None => hasher.update(b"none;"),
                        Some(TreeValue::File {
                            id,
                            executable,
                            copy_id: _,
                        }) => {
                            let tag: &[u8] = if *executable { b"file+x:" } else { b"file:" };
                            hasher.update(tag);
                            hasher.update(id.as_bytes());
                            hasher.update(b";");
                        }
                        Some(TreeValue::Symlink(id)) => {
                            hasher.update(b"sym:");
                            hasher.update(id.as_bytes());
                            hasher.update(b";");
                        }
                        Some(TreeValue::Tree(id)) => {
                            hasher.update(b"tree:");
                            hasher.update(id.as_bytes());
                            hasher.update(b";");
                        }
                        Some(TreeValue::GitSubmodule(id)) => {
                            hasher.update(b"submod:");
                            hasher.update(id.as_bytes());
                            hasher.update(b";");
                        }
                    }
                }
                hasher.update([0xff]);
            }
        }
        if !non_empty {
            Ok((false, hex::encode(Sha256::digest(b""))))
        } else {
            Ok((true, hex::encode(hasher.finalize())))
        }
    })
}

pub(super) fn has_leftover_conflict_markers(
    base_tree: &MergedTree,
    merged_tree: &MergedTree,
) -> VcsResult<bool> {
    let store = merged_tree.store();
    pollster::block_on(async {
        let mut stream = base_tree.diff_stream(merged_tree, &EverythingMatcher);
        while let Some(TreeDiffEntry { path, values }) = stream.next().await {
            let Ok(diff) = values else {
                return Ok(true);
            };
            let Some(Some(TreeValue::File { id, .. })) = diff.after.as_resolved() else {
                continue;
            };
            let Some(bytes) =
                read_file_bounded_async(store, &path, id, MAX_DIFF_BLOB_BYTES).await?
            else {
                continue;
            };
            let had_marker_before = match diff.before.as_resolved() {
                Some(Some(TreeValue::File { id: old_id, .. })) => {
                    read_file_bounded_async(store, &path, old_id, MAX_DIFF_BLOB_BYTES)
                        .await?
                        .is_some_and(|old_b| contains_git_conflict_marker(&old_b))
                }
                _ => false,
            };
            if !had_marker_before && contains_git_conflict_marker(&bytes) {
                return Ok(true);
            }
        }
        Ok(false)
    })
}

fn contains_git_conflict_marker(bytes: &[u8]) -> bool {
    let mut has_open = false;
    let mut has_sep = false;
    for line in bytes.split(|&b| b == b'\n') {
        let trimmed = line.strip_suffix(b"\r").unwrap_or(line);
        if trimmed.starts_with(b"<<<<<<< ") || trimmed == b"<<<<<<<" {
            has_open = true;
        } else if has_open && trimmed == b"=======" {
            has_sep = true;
        } else if has_open && has_sep && (trimmed.starts_with(b">>>>>>> ") || trimmed == b">>>>>>>")
        {
            return true;
        }
    }
    false
}

pub(super) fn op_tracked_tree_digest(
    repo_root: &Path,
    ws_dir: &str,
    comparison_base_rev: &str,
) -> VcsResult<VcsGuestReply> {
    let ws_path = resolve_ws_dir_path(repo_root, ws_dir);
    let (_ws, repo, wc_commit) = snapshot_workspace(repo_root, &ws_path, &NothingMatcher, true)?;
    let base_commit = load_commit_ensuring_imported(&repo, comparison_base_rev, "comparison_base")?;
    let base_tree = base_commit
        .tree()
        .map_err(|e| vcs_err("load comparison base tree", e))?;
    let wc_tree = wc_commit
        .tree()
        .map_err(|e| vcs_err("load working copy tree", e))?;
    let (non_empty_vs_base, diff_sha256) = compute_tree_diff_digest(&base_tree, &wc_tree)?;

    Ok(VcsGuestReply::TreeDigest(Box::new(TrackedTreeDigest {
        git_tree_sha: wc_commit
            .tree_id()
            .as_merge()
            .as_resolved()
            .map(|id| GitTreeSha(id.hex())),
        jj_change_id: wc_commit.change_id().reverse_hex(),
        jj_commit_id: wc_commit.id().hex(),
        jj_op_id: repo.op_id().hex(),
        non_empty_vs_base,
        diff_sha256,
    })))
}

fn collect_changed_paths_between_trees(
    from_tree: &MergedTree,
    to_tree: &MergedTree,
) -> VcsResult<Vec<WorkspaceRelPath>> {
    if from_tree.id() == to_tree.id() {
        return Ok(Vec::new());
    }
    pollster::block_on(async {
        let mut paths = Vec::new();
        let mut stream = from_tree.diff_stream(to_tree, &EverythingMatcher);
        while let Some(TreeDiffEntry { path, values }) = stream.next().await {
            let _ = values.map_err(|e| vcs_err("read diff entry for changed paths", e))?;
            if let Ok(rel) = WorkspaceRelPath::new(path.as_internal_file_string()) {
                paths.push(rel);
            }
        }
        paths.sort();
        paths.dedup();
        Ok(paths)
    })
}

pub(super) fn op_changed_paths_vs_base(
    repo_root: &Path,
    ws_dir: &str,
    comparison_base_rev: &str,
) -> VcsResult<VcsGuestReply> {
    let ws_path = resolve_ws_dir_path(repo_root, ws_dir);
    let (_ws, repo, wc_commit) = snapshot_workspace(repo_root, &ws_path, &NothingMatcher, true)?;
    let base_commit = load_commit_ensuring_imported(&repo, comparison_base_rev, "comparison_base")?;
    let paths = collect_changed_paths_between_trees(
        &base_commit.tree().map_err(|e| vcs_err("base tree", e))?,
        &wc_commit.tree().map_err(|e| vcs_err("wc tree", e))?,
    )?;
    Ok(VcsGuestReply::Paths(paths))
}

pub(super) fn op_changed_paths_between_commits(
    repo_root: &Path,
    from_rev: &str,
    to_rev: &str,
) -> VcsResult<VcsGuestReply> {
    if from_rev.trim() == to_rev.trim() {
        return Ok(VcsGuestReply::Paths(Vec::new()));
    }
    let settings = build_user_settings()?;
    let (_ws, repo) = load_workspace_and_repo(&settings, repo_root)?;
    let from_c = load_commit_ensuring_imported(&repo, from_rev, "from_rev")?;
    let to_c = load_commit_ensuring_imported(&repo, to_rev, "to_rev")?;
    let paths = collect_changed_paths_between_trees(
        &from_c.tree().map_err(|e| vcs_err("from tree", e))?,
        &to_c.tree().map_err(|e| vcs_err("to tree", e))?,
    )?;
    Ok(VcsGuestReply::Paths(paths))
}

pub(super) fn op_diff_between_commits_filtered(
    repo_root: &Path,
    from_rev: &str,
    to_rev: &str,
    excluded_paths: &[OwnedPathSet],
) -> VcsResult<VcsGuestReply> {
    if from_rev.trim() == to_rev.trim() {
        return Ok(VcsGuestReply::Patch(String::new()));
    }
    let settings = build_user_settings()?;
    let (_ws, repo) = load_workspace_and_repo(&settings, repo_root)?;
    let from_c = load_commit_ensuring_imported(&repo, from_rev, "from_rev")?;
    let to_c = load_commit_ensuring_imported(&repo, to_rev, "to_rev")?;
    let patch = render_git_unified_patch_from_trees(
        &from_c.tree().map_err(|e| vcs_err("from tree", e))?,
        &to_c.tree().map_err(|e| vcs_err("to tree", e))?,
        excluded_paths,
    )?;
    Ok(VcsGuestReply::Patch(patch))
}

pub(super) fn op_extract_git_patch_against_base(
    repo_root: &Path,
    base_git_rev: &str,
) -> VcsResult<VcsGuestReply> {
    let (_ws, repo, wc_commit) = snapshot_workspace_tracking_eligible(repo_root, repo_root, true)?;
    let base_commit = load_commit_ensuring_imported(&repo, base_git_rev, "base_git_rev")?;
    let base_tree = base_commit
        .tree()
        .map_err(|e| vcs_err("load base_git_rev tree", e))?;
    let wc_tree = wc_commit
        .tree()
        .map_err(|e| vcs_err("load root working-copy tree", e))?;
    let patch = render_git_unified_patch_from_trees(&base_tree, &wc_tree, &[])?;
    Ok(VcsGuestReply::Patch(patch))
}
