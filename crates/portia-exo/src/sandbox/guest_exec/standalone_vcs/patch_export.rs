//! Pure-Rust `--no-renames` unified Git patch exporter (`export_clean_workspace_patch`) and
//! belt-and-suspenders diff sanitizer (`sanitize_unified_git_patch`).

use super::{
    is_preserved_cache_dir_name, load_local_jj_workspace, open_local_gix_repo,
    snapshot_and_export_local_jj,
};
use crate::sandbox::{exo_control_root_for_repo, TRACKED_GIT_EXCLUDE_PATTERNS};
use jj_lib::backend::TreeValue;
use jj_lib::commit::Commit as JjCommit;
use jj_lib::gitignore::GitIgnoreFile;
use jj_lib::merged_tree::MergedTree;
use jj_lib::object_id::ObjectId as _;
use jj_lib::ref_name::WorkspaceName;
use jj_lib::repo::{ReadonlyRepo, Repo as _};
use pollster::FutureExt as _;
use portia_core::{ExportedWorkspacePatch, PatchExportOrigin};
use similar::TextDiff;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::io::AsyncReadExt as _;

pub(super) const MAX_PATCH_BLOB_BYTES: usize = 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum GitEntryMode {
    RegularFile,
    ExecutableFile,
    Symlink,
}

impl GitEntryMode {
    pub(super) const fn as_octal_str(self) -> &'static str {
        match self {
            Self::RegularFile => "100644",
            Self::ExecutableFile => "100755",
            Self::Symlink => "120000",
        }
    }

    pub(super) const fn is_symlink(self) -> bool {
        matches!(self, Self::Symlink)
    }
}

pub(super) type BaseTreeEntries = BTreeMap<String, (gix::ObjectId, GitEntryMode)>;
type WorkspaceFileDeltas = BTreeMap<String, Option<(Vec<u8>, GitEntryMode)>>;

/// Pure-Rust belt-and-suspenders sanitizer stripping any `diff --git` file section that contains
/// binary hunks (`GIT binary patch`, `Binary files ... differ`, NUL bytes), exceeds `1 MiB`,
/// touches `.jj/` / `.exo_*` / `node_modules/` / `.venv/`, or introduces Git/Jujutsu conflict
/// markers (`<<<<<<< `, `=======`, `>>>>>>> `, `%%%%%%% `) on newly added `+` hunk lines.
#[must_use]
pub fn sanitize_unified_git_patch(raw_patch: &[u8]) -> Vec<u8> {
    if raw_patch.is_empty() {
        return Vec::new();
    }
    let Ok(text) = std::str::from_utf8(raw_patch) else {
        return Vec::new();
    };
    let mut kept = String::with_capacity(text.len());
    let mut cursor = text;
    while !cursor.is_empty() {
        let Some(rel_start) = (if cursor.starts_with("diff --git ") {
            Some(0)
        } else {
            cursor.find("\ndiff --git ").map(|i| i + 1)
        }) else {
            break;
        };
        let block_rest = &cursor[rel_start..];
        let (block, next_cursor) = match block_rest[11..].find("\ndiff --git ") {
            Some(next_rel) => {
                let split_at = 11 + next_rel + 1;
                (&block_rest[..split_at], &block_rest[split_at..])
            }
            None => (block_rest, ""),
        };
        cursor = next_cursor;

        if should_keep_diff_section(block) {
            kept.push_str(block);
            if !kept.ends_with('\n') {
                kept.push('\n');
            }
        }
    }
    kept.into_bytes()
}

fn is_added_conflict_marker_line(body: &str) -> bool {
    let trimmed = body.strip_suffix('\r').unwrap_or(body);
    trimmed == "<<<<<<<"
        || trimmed.starts_with("<<<<<<< ")
        || trimmed == "======="
        || trimmed == ">>>>>>>"
        || trimmed.starts_with(">>>>>>> ")
        || trimmed.starts_with("%%%%%%% ")
}

fn should_keep_diff_section(section: &str) -> bool {
    if section.is_empty() || section.len() > MAX_PATCH_BLOB_BYTES {
        return false;
    }
    if section.as_bytes().contains(&0u8)
        || section.contains("\nGIT binary patch\n")
        || section.contains("\nBinary files ")
    {
        return false;
    }
    let first_line = section.lines().next().unwrap_or("");
    if let Some(b_path) = first_line.rsplit_once(" b/").map(|(_, right)| right.trim()) {
        if is_always_excluded_vcs_or_env_path(b_path) {
            return false;
        }
    }
    let mut in_hunk = false;
    for line in section.lines().skip(1) {
        if line.starts_with("@@ ") {
            in_hunk = true;
            continue;
        }
        if !in_hunk || line.starts_with("+++ ") || line.starts_with("--- ") {
            continue;
        }
        if let Some(body) = line.strip_prefix('+') {
            if is_added_conflict_marker_line(body) {
                return false;
            }
        }
    }
    true
}

fn is_always_excluded_vcs_or_env_path(rel: &str) -> bool {
    rel.is_empty()
        || rel == ".git"
        || rel.starts_with(".git/")
        || rel == ".jj"
        || rel.starts_with(".jj/")
        || rel.starts_with(".exo_")
        || rel.contains("/.exo_")
        || rel == "node_modules"
        || rel.starts_with("node_modules/")
        || rel.contains("/node_modules/")
        || rel == ".venv"
        || rel.starts_with(".venv/")
        || rel.contains("/.venv/")
        || rel == "venv"
        || rel.starts_with("venv/")
        || rel.contains("/venv/")
}

/// Exclude VCS/harness/cache paths (`TRACKED_GIT_EXCLUDE_PATTERNS` parity) without ever
/// blacklisting legitimate `debug*` or `*.out` source/fixture files or nested `pkg/build/` paths.
fn is_excluded_patch_rel_path(rel: &str, is_tracked_in_base: bool) -> bool {
    if is_always_excluded_vcs_or_env_path(rel) {
        return true;
    }
    if is_tracked_in_base {
        return false;
    }
    if rel.starts_with("target/") || rel.starts_with("dist/") || rel.starts_with("build/") {
        return true;
    }
    for seg in rel.split('/') {
        if matches!(
            seg,
            "__pycache__"
                | ".pytest_cache"
                | ".mypy_cache"
                | ".ruff_cache"
                | ".hypothesis"
                | ".tox"
                | ".nox"
                | "htmlcov"
                | ".gocache"
                | ".vulture-cache"
                | ".vitest"
                | ".turbo"
        ) || seg.ends_with(".egg-info")
        {
            return true;
        }
    }
    let file_name = Path::new(rel)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(rel);
    file_name == "coverage.out"
        || file_name.starts_with(".coverage")
        || file_name.starts_with("__debug_bin")
        || matches!(file_name, "a.out" | "core")
        || file_name.ends_with(".pyc")
        || file_name.ends_with(".pyo")
        || file_name.ends_with(".test")
        || file_name.ends_with(".orig")
        || file_name.ends_with(".rej")
        || file_name.ends_with(".bak")
}

fn git_blob_oid_short7(bytes: &[u8]) -> String {
    match gix::objs::compute_hash(gix::hash::Kind::Sha1, gix::objs::Kind::Blob, bytes) {
        Ok(oid) => oid.to_hex_with_len(7).to_string(),
        Err(_) => "0000000".to_string(),
    }
}

fn walk_gix_tree_entries(
    repo: &gix::Repository,
    tree_oid: gix::ObjectId,
    rel_prefix: &str,
    out: &mut BaseTreeEntries,
) -> Result<(), String> {
    let tree = repo
        .find_tree(tree_oid)
        .map_err(|e| format!("find_tree({tree_oid}): {e}"))?;
    for entry_res in tree.iter() {
        let entry = entry_res.map_err(|e| format!("tree iter({tree_oid}): {e}"))?;
        let Ok(name) = std::str::from_utf8(entry.filename()) else {
            continue;
        };
        let rel = if rel_prefix.is_empty() {
            name.to_owned()
        } else {
            format!("{rel_prefix}{name}")
        };
        match entry.mode().kind() {
            gix::objs::tree::EntryKind::Blob => {
                out.insert(rel, (entry.object_id(), GitEntryMode::RegularFile));
            }
            gix::objs::tree::EntryKind::BlobExecutable => {
                out.insert(rel, (entry.object_id(), GitEntryMode::ExecutableFile));
            }
            gix::objs::tree::EntryKind::Link => {
                out.insert(rel, (entry.object_id(), GitEntryMode::Symlink));
            }
            gix::objs::tree::EntryKind::Tree => {
                let sub_prefix = format!("{rel}/");
                walk_gix_tree_entries(repo, entry.object_id(), &sub_prefix, out)?;
            }
            gix::objs::tree::EntryKind::Commit => {}
        }
    }
    Ok(())
}

pub(super) fn read_base_tree_entries(
    repo: &gix::Repository,
    base_commit_oid: gix::ObjectId,
) -> Result<BaseTreeEntries, String> {
    let commit = repo
        .find_commit(base_commit_oid)
        .map_err(|e| format!("find_commit({base_commit_oid}): {e}"))?;
    let tree_oid = commit
        .tree_id()
        .map_err(|e| format!("tree_id: {e}"))?
        .detach();
    let mut out = BTreeMap::new();
    if tree_oid == gix::ObjectId::empty_tree(repo.object_hash()) {
        return Ok(out);
    }
    walk_gix_tree_entries(repo, tree_oid, "", &mut out)?;
    Ok(out)
}

pub(super) fn load_git_blob_bytes(
    repo: &gix::Repository,
    oid: gix::ObjectId,
) -> Result<Vec<u8>, String> {
    let obj = repo
        .find_object(oid)
        .map_err(|e| format!("find_object({oid}): {e}"))?;
    Ok(obj.data.clone())
}

fn select_clean_jj_commit_for_export(
    repo: &Arc<ReadonlyRepo>,
    wc_commit: JjCommit,
) -> Option<JjCommit> {
    if !wc_commit.has_conflict() {
        let is_empty_cursor = wc_commit.is_empty(repo.as_ref()).unwrap_or(false)
            && wc_commit.description().is_empty()
            && wc_commit.parent_ids().len() == 1
            && wc_commit.parent_ids()[0] != *repo.store().root_commit_id();
        if is_empty_cursor {
            if let Ok(parent) = repo.store().get_commit(&wc_commit.parent_ids()[0]) {
                if !parent.has_conflict() {
                    return Some(parent);
                }
            }
        }
        return Some(wc_commit);
    }
    wc_commit
        .parents()
        .flatten()
        .find(|parent| parent.id() != repo.store().root_commit_id() && !parent.has_conflict())
}

fn collect_jj_tree_changes_vs_base(
    jj_repo: &Arc<ReadonlyRepo>,
    tree: &MergedTree,
    base_entries: &BaseTreeEntries,
) -> Result<WorkspaceFileDeltas, String> {
    let mut present_paths = BTreeSet::new();
    let mut changes: WorkspaceFileDeltas = BTreeMap::new();

    for (repo_path, val_res) in tree.entries() {
        let Ok(merged_val) = val_res else {
            continue;
        };
        let Some(Some(tv)) = merged_val.as_resolved() else {
            continue;
        };
        let rel = repo_path.as_internal_file_string().to_owned();
        match tv {
            TreeValue::File {
                id,
                executable,
                copy_id: _,
            } => {
                present_paths.insert(rel.clone());
                let in_base = base_entries.contains_key(&rel);
                if is_excluded_patch_rel_path(&rel, in_base) {
                    continue;
                }
                let mode = if *executable {
                    GitEntryMode::ExecutableFile
                } else {
                    GitEntryMode::RegularFile
                };
                let same_as_base = base_entries.get(&rel).is_some_and(|(base_oid, base_mode)| {
                    *base_mode == mode && base_oid.as_bytes() == id.as_bytes()
                });
                if same_as_base {
                    continue;
                }

                let reader = jj_repo
                    .store()
                    .read_file(&repo_path, id)
                    .block_on()
                    .map_err(|e| format!("jj read_file({rel}): {e}"))?;
                let cap_u64 = u64::try_from(MAX_PATCH_BLOB_BYTES)
                    .unwrap_or(u64::MAX)
                    .saturating_add(1);
                let mut limited = reader.take(cap_u64);
                let mut buf = Vec::new();
                limited
                    .read_to_end(&mut buf)
                    .block_on()
                    .map_err(|e| format!("jj read_to_end({rel}): {e}"))?;
                if buf.len() > MAX_PATCH_BLOB_BYTES || buf.contains(&0u8) {
                    continue;
                }
                changes.insert(rel, Some((buf, mode)));
            }
            TreeValue::Symlink(id) => {
                present_paths.insert(rel.clone());
                let in_base = base_entries.contains_key(&rel);
                if is_excluded_patch_rel_path(&rel, in_base) {
                    continue;
                }
                let same_as_base = base_entries.get(&rel).is_some_and(|(base_oid, base_mode)| {
                    *base_mode == GitEntryMode::Symlink && base_oid.as_bytes() == id.as_bytes()
                });
                if same_as_base {
                    continue;
                }
                let target = jj_repo
                    .store()
                    .read_symlink(&repo_path, id)
                    .block_on()
                    .map_err(|e| format!("jj read_symlink({rel}): {e}"))?;
                let bytes = target.into_bytes();
                if bytes.len() > MAX_PATCH_BLOB_BYTES || bytes.contains(&0u8) {
                    continue;
                }
                changes.insert(rel, Some((bytes, GitEntryMode::Symlink)));
            }
            TreeValue::Tree(_) | TreeValue::GitSubmodule(_) => continue,
        }
    }

    for base_rel in base_entries.keys() {
        if !present_paths.contains(base_rel) && !is_excluded_patch_rel_path(base_rel, true) {
            changes.insert(base_rel.clone(), None);
        }
    }

    Ok(changes)
}

fn read_symlink_target_bytes(path: &Path) -> Option<Vec<u8>> {
    let target = std::fs::read_link(path).ok()?;
    let target_str = target.to_str()?;
    let bytes = target_str.as_bytes().to_vec();
    if bytes.len() > MAX_PATCH_BLOB_BYTES || bytes.contains(&0u8) {
        return None;
    }
    Some(bytes)
}

fn collect_worktree_changes_vs_base(
    ws_abs: &Path,
    git_dir: &Path,
    base_entries: &BaseTreeEntries,
) -> Result<WorkspaceFileDeltas, String> {
    let mut changes: WorkspaceFileDeltas = BTreeMap::new();

    for (rel, (base_oid, base_mode)) in base_entries {
        if is_excluded_patch_rel_path(rel, true) {
            continue;
        }
        let disk_path = ws_abs.join(rel);
        let Ok(meta) = std::fs::symlink_metadata(&disk_path) else {
            changes.insert(rel.clone(), None);
            continue;
        };
        let ft = meta.file_type();
        if ft.is_symlink() {
            let Some(bytes) = read_symlink_target_bytes(&disk_path) else {
                continue;
            };
            let disk_oid =
                gix::objs::compute_hash(gix::hash::Kind::Sha1, gix::objs::Kind::Blob, &bytes).ok();
            if disk_oid == Some(*base_oid) && *base_mode == GitEntryMode::Symlink {
                continue;
            }
            changes.insert(rel.clone(), Some((bytes, GitEntryMode::Symlink)));
        } else if ft.is_file() {
            if usize::try_from(meta.len()).map_or(true, |len| len > MAX_PATCH_BLOB_BYTES) {
                continue;
            }
            let Ok(bytes) = std::fs::read(&disk_path) else {
                continue;
            };
            #[cfg(unix)]
            let disk_mode = {
                use std::os::unix::fs::PermissionsExt as _;
                if (meta.permissions().mode() & 0o111) != 0 {
                    GitEntryMode::ExecutableFile
                } else {
                    GitEntryMode::RegularFile
                }
            };
            #[cfg(not(unix))]
            let disk_mode = if *base_mode == GitEntryMode::ExecutableFile {
                GitEntryMode::ExecutableFile
            } else {
                GitEntryMode::RegularFile
            };

            let disk_oid =
                gix::objs::compute_hash(gix::hash::Kind::Sha1, gix::objs::Kind::Blob, &bytes).ok();
            if disk_oid == Some(*base_oid) && disk_mode == *base_mode {
                continue;
            }
            changes.insert(rel.clone(), Some((bytes, disk_mode)));
        } else if ft.is_dir() {
            changes.insert(rel.clone(), None);
        }
    }

    let mut root_ignores = GitIgnoreFile::empty();
    let builtin_text = TRACKED_GIT_EXCLUDE_PATTERNS.join("\n");
    if let Ok(chained) =
        root_ignores.chain("", Path::new(".git/info/exclude"), builtin_text.as_bytes())
    {
        root_ignores = chained;
    }
    if let Ok(chained) = root_ignores.chain_with_file("", git_dir.join("info/exclude")) {
        root_ignores = chained;
    }

    fn walk_untracked(
        cur_dir: &Path,
        rel_prefix: &str,
        base_entries: &BaseTreeEntries,
        parent_ignores: &Arc<GitIgnoreFile>,
        out: &mut WorkspaceFileDeltas,
    ) {
        let local_ignores = parent_ignores
            .chain_with_file(rel_prefix, cur_dir.join(".gitignore"))
            .unwrap_or_else(|_| Arc::clone(parent_ignores));
        let Ok(entries) = std::fs::read_dir(cur_dir) else {
            return;
        };
        let mut sorted: Vec<std::fs::DirEntry> = entries.filter_map(Result::ok).collect();
        sorted.sort_by_key(|e| e.file_name());
        for entry in sorted {
            let fname_os = entry.file_name();
            let Some(name) = fname_os.to_str() else {
                continue;
            };
            if matches!(name, ".git" | ".jj") || is_preserved_cache_dir_name(name) {
                continue;
            }
            let rel = if rel_prefix.is_empty() {
                name.to_owned()
            } else {
                format!("{rel_prefix}{name}")
            };
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                let dir_slash = format!("{rel}/");
                if base_entries.contains_key(&rel)
                    || local_ignores.matches(&rel)
                    || local_ignores.matches(&dir_slash)
                    || is_excluded_patch_rel_path(&rel, false)
                {
                    continue;
                }
                let Some(bytes) = read_symlink_target_bytes(&entry.path()) else {
                    continue;
                };
                out.insert(rel, Some((bytes, GitEntryMode::Symlink)));
            } else if ft.is_dir() {
                let dir_slash = format!("{rel}/");
                if local_ignores.matches(&dir_slash) || is_excluded_patch_rel_path(&rel, false) {
                    continue;
                }
                walk_untracked(
                    &entry.path(),
                    &dir_slash,
                    base_entries,
                    &local_ignores,
                    out,
                );
            } else if ft.is_file() {
                if base_entries.contains_key(&rel)
                    || local_ignores.matches(&rel)
                    || is_excluded_patch_rel_path(&rel, false)
                {
                    continue;
                }
                let Ok(meta) = entry.metadata() else {
                    continue;
                };
                if usize::try_from(meta.len()).map_or(true, |len| len > MAX_PATCH_BLOB_BYTES) {
                    continue;
                }
                let Ok(bytes) = std::fs::read(entry.path()) else {
                    continue;
                };
                #[cfg(unix)]
                let mode = {
                    use std::os::unix::fs::PermissionsExt as _;
                    if (meta.permissions().mode() & 0o111) != 0 {
                        GitEntryMode::ExecutableFile
                    } else {
                        GitEntryMode::RegularFile
                    }
                };
                #[cfg(not(unix))]
                let mode = GitEntryMode::RegularFile;
                out.insert(rel, Some((bytes, mode)));
            }
        }
    }

    walk_untracked(ws_abs, "", base_entries, &root_ignores, &mut changes);
    Ok(changes)
}

fn try_extract_jj_workspace_changes(
    primary_repo_root: &Path,
    ws_dir: &Path,
    base_entries: &BaseTreeEntries,
) -> Option<WorkspaceFileDeltas> {
    if !ws_dir.join(".jj").is_dir() {
        return None;
    }
    let jj_repo = snapshot_and_export_local_jj(primary_repo_root, ws_dir).ok()?;
    let ws = load_local_jj_workspace(ws_dir).ok()?;
    let wc_cid = jj_repo.view().get_wc_commit_id(ws.workspace_name()).cloned()?;
    let wc_commit = jj_repo.store().get_commit(&wc_cid).ok()?;
    let clean_commit = select_clean_jj_commit_for_export(&jj_repo, wc_commit)?;
    let tree = clean_commit.tree().ok()?;
    collect_jj_tree_changes_vs_base(&jj_repo, &tree, base_entries).ok()
}

fn append_deleted_entry_diff(
    patch: &mut String,
    rel: &str,
    old_short: &str,
    old_mode: GitEntryMode,
    old_str: &str,
) {
    let mode_str = old_mode.as_octal_str();
    patch.push_str(&format!("diff --git a/{rel} b/{rel}\n"));
    patch.push_str(&format!("deleted file mode {mode_str}\n"));
    patch.push_str(&format!("index {old_short}..0000000\n"));
    if !old_str.is_empty() {
        let diff = TextDiff::from_lines(old_str, "");
        let udiff = diff
            .unified_diff()
            .context_radius(3)
            .missing_newline_hint(true)
            .header(&format!("a/{rel}"), "/dev/null")
            .to_string();
        patch.push_str(&udiff);
        if !patch.ends_with('\n') {
            patch.push('\n');
        }
    }
}

fn append_added_entry_diff(
    patch: &mut String,
    rel: &str,
    new_short: &str,
    new_mode: GitEntryMode,
    new_str: &str,
) {
    let mode_str = new_mode.as_octal_str();
    patch.push_str(&format!("diff --git a/{rel} b/{rel}\n"));
    patch.push_str(&format!("new file mode {mode_str}\n"));
    patch.push_str(&format!("index 0000000..{new_short}\n"));
    if !new_str.is_empty() {
        let diff = TextDiff::from_lines("", new_str);
        let udiff = diff
            .unified_diff()
            .context_radius(3)
            .missing_newline_hint(true)
            .header("/dev/null", &format!("b/{rel}"))
            .to_string();
        patch.push_str(&udiff);
        if !patch.ends_with('\n') {
            patch.push('\n');
        }
    }
}

fn render_no_renames_unified_patch(
    git_repo: &gix::Repository,
    base_entries: &BaseTreeEntries,
    changes: &WorkspaceFileDeltas,
) -> Vec<u8> {
    let mut patch = String::new();

    for (rel, change_opt) in changes {
        let base_info = base_entries.get(rel).copied();
        match (base_info, change_opt) {
            (Some((old_oid, old_mode)), None) => {
                let Ok(old_bytes) = load_git_blob_bytes(git_repo, old_oid) else {
                    continue;
                };
                if old_bytes.len() > MAX_PATCH_BLOB_BYTES || old_bytes.contains(&0u8) {
                    continue;
                }
                let Ok(old_str) = std::str::from_utf8(&old_bytes) else {
                    continue;
                };
                let old_short = old_oid.to_hex_with_len(7).to_string();
                append_deleted_entry_diff(&mut patch, rel, &old_short, old_mode, old_str);
            }
            (None, Some((new_bytes, new_mode))) => {
                if new_bytes.len() > MAX_PATCH_BLOB_BYTES || new_bytes.contains(&0u8) {
                    continue;
                }
                let Ok(new_str) = std::str::from_utf8(new_bytes) else {
                    continue;
                };
                let new_short = git_blob_oid_short7(new_bytes);
                append_added_entry_diff(&mut patch, rel, &new_short, *new_mode, new_str);
            }
            (Some((old_oid, old_mode)), Some((new_bytes, new_mode))) => {
                if new_bytes.len() > MAX_PATCH_BLOB_BYTES || new_bytes.contains(&0u8) {
                    continue;
                }
                let Ok(old_bytes) = load_git_blob_bytes(git_repo, old_oid) else {
                    continue;
                };
                if old_bytes.len() > MAX_PATCH_BLOB_BYTES || old_bytes.contains(&0u8) {
                    continue;
                }
                if old_bytes == *new_bytes && old_mode == *new_mode {
                    continue;
                }
                let (Ok(old_str), Ok(new_str)) =
                    (std::str::from_utf8(&old_bytes), std::str::from_utf8(new_bytes))
                else {
                    continue;
                };

                let old_short = old_oid.to_hex_with_len(7).to_string();
                let new_short = git_blob_oid_short7(new_bytes);

                // `file <-> symlink` (`100644/100755 <-> 120000`) typechanges emit `deleted file mode`
                // followed by `new file mode` so `git apply` applies them cleanly.
                if old_mode.is_symlink() != new_mode.is_symlink() {
                    let mut typechange_pair = String::new();
                    append_deleted_entry_diff(
                        &mut typechange_pair,
                        rel,
                        &old_short,
                        old_mode,
                        old_str,
                    );
                    append_added_entry_diff(
                        &mut typechange_pair,
                        rel,
                        &new_short,
                        *new_mode,
                        new_str,
                    );
                    let sanitized_pair = sanitize_unified_git_patch(typechange_pair.as_bytes());
                    if sanitized_pair
                        .windows(12)
                        .filter(|w| *w == b"diff --git a")
                        .count()
                        == 2
                    {
                        if let Ok(s) = std::str::from_utf8(&sanitized_pair) {
                            patch.push_str(s);
                        }
                    }
                    continue;
                }

                patch.push_str(&format!("diff --git a/{rel} b/{rel}\n"));
                if old_mode != *new_mode {
                    patch.push_str(&format!("old mode {}\n", old_mode.as_octal_str()));
                    patch.push_str(&format!("new mode {}\n", new_mode.as_octal_str()));
                    if old_bytes != *new_bytes {
                        patch.push_str(&format!("index {old_short}..{new_short}\n"));
                    }
                } else {
                    patch.push_str(&format!(
                        "index {old_short}..{new_short} {}\n",
                        old_mode.as_octal_str()
                    ));
                }
                if old_bytes != *new_bytes {
                    let diff = TextDiff::from_lines(old_str, new_str);
                    let udiff = diff
                        .unified_diff()
                        .context_radius(3)
                        .missing_newline_hint(true)
                        .header(&format!("a/{rel}"), &format!("b/{rel}"))
                        .to_string();
                    patch.push_str(&udiff);
                    if !patch.ends_with('\n') {
                        patch.push('\n');
                    }
                }
            }
            (None, None) => {}
        }
    }

    sanitize_unified_git_patch(patch.as_bytes())
}

/// Export a clean `--no-renames` unified Git patch against `base_git_rev` (or `.git/info/exo_base_rev` /
/// `HEAD` when `None`), returning [`ExportedWorkspacePatch`] with explicit [`PatchExportOrigin`]:
///
/// 1. Root `.jj` `@` / `@-` commit tree (`PatchExportOrigin::FinalizedRootCommit`).
/// 2. Root working-tree fallback (`PatchExportOrigin::WorkingTreeFallback`).
/// 3. Disjoint unmerged child workspaces in `/tmp/exo_ctl/<hash16>/ws/*`, `.exo_workspaces/*`, or
///    secondary `jj` workspace views salvaged onto the root delta map (`PatchExportOrigin::UnmergedChildSalvage { child_count }`),
///    even when root already carries a non-empty `@scaffold` diff.
pub fn export_clean_workspace_patch(
    workspace_root: &Path,
    base_git_rev: Option<&str>,
) -> Result<ExportedWorkspacePatch, String> {
    let git_repo = open_local_gix_repo(workspace_root)?;
    let git_dir = git_repo.git_dir().to_path_buf();

    let eff_base_str = if let Some(exp) = base_git_rev.map(str::trim).filter(|s| !s.is_empty()) {
        exp.to_owned()
    } else if let Ok(saved) = std::fs::read_to_string(git_dir.join("info/exo_base_rev")) {
        let trimmed = saved.trim();
        if !trimmed.is_empty() {
            trimmed.to_owned()
        } else {
            "HEAD".to_owned()
        }
    } else {
        "HEAD".to_owned()
    };

    let base_commit_oid = git_repo
        .rev_parse_single(format!("{eff_base_str}^{{commit}}").as_str())
        .map_err(|e| format!("resolving base_git_rev {eff_base_str:?}: {e}"))?
        .detach();
    let base_entries = read_base_tree_entries(&git_repo, base_commit_oid)?;

    let has_root_jj = workspace_root.join(".jj").is_dir();
    let mut root_deltas: WorkspaceFileDeltas = BTreeMap::new();
    let mut base_origin = if has_root_jj {
        PatchExportOrigin::FinalizedRootCommit
    } else {
        PatchExportOrigin::WorkingTreeFallback
    };

    if let Some(jj_deltas) =
        try_extract_jj_workspace_changes(workspace_root, workspace_root, &base_entries)
    {
        let jj_patch = render_no_renames_unified_patch(&git_repo, &base_entries, &jj_deltas);
        if !jj_patch.is_empty() {
            root_deltas = jj_deltas;
            base_origin = PatchExportOrigin::FinalizedRootCommit;
        }
    }

    if root_deltas.is_empty() {
        let wt_deltas = collect_worktree_changes_vs_base(workspace_root, &git_dir, &base_entries)?;
        let wt_patch = render_no_renames_unified_patch(&git_repo, &base_entries, &wt_deltas);
        if !wt_patch.is_empty() {
            root_deltas = wt_deltas;
            base_origin = PatchExportOrigin::WorkingTreeFallback;
        }
    }

    // Scan unmerged child workspaces in `.exo_workspaces/*`, `/tmp/exo_ctl/<hash16>/ws/*`, and
    // registered secondary `jj` views, salvaging modified paths that are disjoint from `root_deltas`
    // and from other salvaged children (stripping inherited `@scaffold` entries matching `root_deltas`).
    let ctl_root = exo_control_root_for_repo(workspace_root);
    let mut seen_canon = BTreeSet::new();
    let mut child_dirs: Vec<PathBuf> = Vec::new();
    for parent_cand in [workspace_root.join(".exo_workspaces"), ctl_root.join("ws")] {
        if let Ok(rd) = std::fs::read_dir(&parent_cand) {
            let mut sub: Vec<PathBuf> = rd
                .filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            sub.sort();
            for dir in sub {
                let key = dir.canonicalize().unwrap_or_else(|_| dir.clone());
                if seen_canon.insert(key) {
                    child_dirs.push(dir);
                }
            }
        }
    }

    let mut raw_children: Vec<(String, WorkspaceFileDeltas)> = Vec::new();
    let mut processed_jj_ws_names: BTreeSet<String> = BTreeSet::new();

    for child_ws in &child_dirs {
        let label = child_ws
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("child")
            .to_owned();
        if let Ok(ws) = load_local_jj_workspace(child_ws) {
            processed_jj_ws_names.insert(ws.workspace_name().as_str().to_owned());
        }
        let child_delta = match try_extract_jj_workspace_changes(
            workspace_root,
            child_ws,
            &base_entries,
        ) {
            Some(d) if !d.is_empty() => d,
            _ => match collect_worktree_changes_vs_base(child_ws, &git_dir, &base_entries) {
                Ok(d) => d,
                Err(_) => continue,
            },
        };
        if !child_delta.is_empty() {
            raw_children.push((label, child_delta));
        }
    }

    // Belt-and-suspenders: check secondary `jj` workspace views registered in `.jj/repo` in case
    // any child workspace directory was moved/unlinked while its commit remained in the store.
    if has_root_jj {
        if let Ok(ws) = load_local_jj_workspace(workspace_root) {
            if let Ok(jj_repo) = ws.repo_loader().load_at_head() {
                let mut sec_entries: Vec<(String, jj_lib::backend::CommitId)> = jj_repo
                    .view()
                    .wc_commit_ids()
                    .iter()
                    .filter(|(name, _)| {
                        name.as_str() != WorkspaceName::DEFAULT.as_str()
                            && !processed_jj_ws_names.contains(name.as_str())
                    })
                    .map(|(name, cid)| (name.as_str().to_owned(), cid.clone()))
                    .collect();
                sec_entries.sort_by(|a, b| a.0.cmp(&b.0));

                for (ws_name, cid) in sec_entries {
                    let Ok(wc_commit) = jj_repo.store().get_commit(&cid) else {
                        continue;
                    };
                    let Some(clean_commit) =
                        select_clean_jj_commit_for_export(&jj_repo, wc_commit)
                    else {
                        continue;
                    };
                    let Ok(tree) = clean_commit.tree() else {
                        continue;
                    };
                    let Ok(child_delta) =
                        collect_jj_tree_changes_vs_base(&jj_repo, &tree, &base_entries)
                    else {
                        continue;
                    };
                    if !child_delta.is_empty() {
                        raw_children.push((ws_name, child_delta));
                    }
                }
            }
        }
    }

    let mut net_children: Vec<(String, WorkspaceFileDeltas)> = Vec::new();
    for (label, raw_delta) in raw_children {
        let net: WorkspaceFileDeltas = raw_delta
            .into_iter()
            .filter(|(path, val)| root_deltas.get(path) != Some(val))
            .collect();
        if !net.is_empty() {
            net_children.push((label, net));
        }
    }

    let mut multi_child_conflict_paths: BTreeSet<String> = BTreeSet::new();
    let mut first_child_val_by_path: BTreeMap<String, Option<(Vec<u8>, GitEntryMode)>> =
        BTreeMap::new();
    for (_label, net) in &net_children {
        for (path, val) in net {
            if let Some(prev) = first_child_val_by_path.get(path) {
                if prev != val {
                    multi_child_conflict_paths.insert(path.clone());
                }
            } else {
                first_child_val_by_path.insert(path.clone(), val.clone());
            }
        }
    }

    let mut combined_deltas = root_deltas.clone();
    let mut contributing_children = 0usize;

    for (label, net) in net_children {
        let mut child_contributed = false;
        for (path, val) in net {
            if root_deltas.contains_key(&path) {
                let _ = writeln!(
                    std::io::stderr(),
                    "[portia-exo] skipping conflicting child `{label}` delta on root-modified path `{path}`"
                );
                continue;
            }
            if multi_child_conflict_paths.contains(&path) {
                let _ = writeln!(
                    std::io::stderr(),
                    "[portia-exo] skipping conflicting child `{label}` delta on overlapping sibling path `{path}`"
                );
                continue;
            }
            if combined_deltas.get(&path) == Some(&val) {
                continue;
            }
            let single = BTreeMap::from([(path.clone(), val.clone())]);
            if render_no_renames_unified_patch(&git_repo, &base_entries, &single).is_empty() {
                continue;
            }
            combined_deltas.insert(path, val);
            child_contributed = true;
        }
        if child_contributed {
            contributing_children += 1;
        }
    }

    if !combined_deltas.is_empty() {
        let combined_patch =
            render_no_renames_unified_patch(&git_repo, &base_entries, &combined_deltas);
        if !combined_patch.is_empty() {
            let origin = if contributing_children > 0 {
                PatchExportOrigin::UnmergedChildSalvage {
                    child_count: contributing_children,
                }
            } else {
                base_origin
            };
            return Ok(ExportedWorkspacePatch {
                unified_diff: combined_patch,
                origin,
            });
        }
    }

    Ok(ExportedWorkspacePatch {
        unified_diff: Vec::new(),
        origin: base_origin,
    })
}
