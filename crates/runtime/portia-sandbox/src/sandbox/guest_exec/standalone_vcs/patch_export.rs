//! Pure-Rust `--no-renames` unified Git patch exporter (`export_clean_workspace_patch`) and
//! belt-and-suspenders diff sanitizer (`sanitize_unified_git_patch`).

use super::{
    is_preserved_cache_dir_name, load_local_jj_workspace, open_local_gix_repo,
    snapshot_and_export_local_jj, validate_link_target_stays_within_root,
};
use crate::sandbox::TRACKED_GIT_EXCLUDE_PATTERNS;
use jj_lib::backend::TreeValue;
use jj_lib::gitignore::GitIgnoreFile;
use jj_lib::merged_tree::MergedTree;
use jj_lib::object_id::ObjectId as _;
use jj_lib::repo::{ReadonlyRepo, Repo as _};
use pollster::FutureExt as _;
use portia_core::{ExportedWorkspacePatch, PatchExportOrigin};
use similar::TextDiff;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;
use tokio::io::AsyncReadExt as _;

pub(in crate::sandbox::guest_exec) const MAX_PATCH_BLOB_BYTES: usize = 1024 * 1024;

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
/// blocks in added lines of the same hunk.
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
    let mut open = false;
    let mut separator = false;
    for line in section.lines().skip(1) {
        if line.starts_with("@@ ") {
            in_hunk = true;
            open = false;
            separator = false;
            continue;
        }
        let Some(body) = line.strip_prefix('+').filter(|_| in_hunk) else {
            continue;
        };
        let marker = body.trim_end_matches('\r');
        if marker == "<<<<<<<" || marker.starts_with("<<<<<<< ") {
            open = true;
            separator = false;
        } else if open
            && (marker == "=======" || marker.starts_with("%%%%%%% ") || marker.starts_with("+++++++ "))
        {
            separator = true;
        } else if open && (marker == ">>>>>>>" || marker.starts_with(">>>>>>> ")) {
            if separator {
                return false;
            }
            open = false;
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
pub(in crate::sandbox::guest_exec) fn is_excluded_patch_rel_path(
    rel: &str,
    is_tracked_in_base: bool,
) -> bool {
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
            gix::objs::tree::EntryKind::Commit => {
                return Err(format!(
                    "unsupported gitlink submodule entry `{rel}` (mode 160000 commit {}): standalone VCS requires flattened trees without gitlink submodules",
                    entry.object_id()
                ));
            }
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

fn collect_jj_tree_changes_vs_base(
    jj_repo: &Arc<ReadonlyRepo>,
    tree: &MergedTree,
    base_entries: &BaseTreeEntries,
) -> Result<WorkspaceFileDeltas, String> {
    let mut present_paths = BTreeSet::new();
    let mut changes: WorkspaceFileDeltas = BTreeMap::new();

    for (repo_path, val_res) in tree.entries() {
        let merged_val = val_res.map_err(|e| format!("read JJ tree entry: {e}"))?;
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
            TreeValue::Tree(_) => continue,
            TreeValue::GitSubmodule(id) => {
                return Err(format!(
                    "unsupported gitlink submodule entry `{rel}` (commit {}): standalone VCS requires flattened trees without gitlink submodules",
                    id.hex()
                ));
            }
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
                let parent_depth = rel.bytes().filter(|&b| b == b'/').count();
                let Ok(link_target) = std::fs::read_link(entry.path()) else {
                    continue;
                };
                if validate_link_target_stays_within_root(&link_target, parent_depth).is_err() {
                    continue;
                }
                let Some(bytes) = read_symlink_target_bytes(&entry.path()) else {
                    continue;
                };
                out.insert(rel, Some((bytes, GitEntryMode::Symlink)));
            } else if ft.is_dir() {
                let dir_slash = format!("{rel}/");
                if local_ignores.matches(&dir_slash)
                    || local_ignores.matches(&rel)
                    || is_excluded_patch_rel_path(&rel, false)
                {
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
                if bytes.contains(&0u8) || std::str::from_utf8(&bytes).is_err() {
                    continue;
                }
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

fn extract_root_jj_changes(
    root: &Path,
    base_entries: &BaseTreeEntries,
) -> Result<WorkspaceFileDeltas, String> {
    let jj_repo = snapshot_and_export_local_jj(root, root)?;
    let ws = load_local_jj_workspace(root)?;
    let wc_id = jj_repo
        .view()
        .get_wc_commit_id(ws.workspace_name())
        .ok_or_else(|| "root workspace has no working-copy commit".to_string())?;
    let commit = jj_repo
        .store()
        .get_commit(wc_id)
        .map_err(|e| format!("read root working-copy commit: {e}"))?;
    if commit.has_conflict() {
        return Err("root working-copy tree has unresolved conflicts".to_string());
    }
    let tree = commit.tree().map_err(|e| e.to_string())?;
    collect_jj_tree_changes_vs_base(&jj_repo, &tree, base_entries)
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

/// Export the root workspace's text patch against its recorded base revision.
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

    let (root_deltas, origin) = if workspace_root.join(".jj").is_dir() {
        (
            extract_root_jj_changes(workspace_root, &base_entries)?,
            PatchExportOrigin::FinalizedRootCommit,
        )
    } else {
        (
            collect_worktree_changes_vs_base(workspace_root, &git_dir, &base_entries)?,
            PatchExportOrigin::WorkingTreeFallback,
        )
    };
    Ok(ExportedWorkspacePatch {
        unified_diff: render_no_renames_unified_patch(&git_repo, &base_entries, &root_deltas),
        origin,
    })
}
