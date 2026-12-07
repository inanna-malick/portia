//! Standalone pure-Rust host & container VCS utilities (`gix` + `jj-lib` + `similar` + `tar` +
//! `flate2` + `walkdir`; `0` external `git`, `jj`, `tar`, or `/bin/sh` subprocesses).
//!
//! Shared between host-side `portia-exo` callers and static-musl `portia-exo-guest` one-shot CLI
//! subcommands (`preinit-reset`, `export-clean-patch`, `archive-replay`).

mod materialize;
mod ownership;
mod patch_export;
mod replay_archive;
mod reset;
#[cfg(test)]
mod tests;

pub use self::materialize::copy_dir_recursive_preserving_symlinks;
pub(super) use self::ownership::ensure_guest_or_sandbox_vcs_ownership;
pub use self::ownership::{
    verify_sandbox_vcs_ownership, DisposableSandboxDir, ExoSandboxSentinelV2,
    FlightWorkspaceSource, EXO_SANDBOX_SENTINEL_FILENAME, EXO_SANDBOX_SENTINEL_SCHEMA_V2,
};
pub(in crate::sandbox::guest_exec) use self::patch_export::{
    is_excluded_patch_rel_path, MAX_PATCH_BLOB_BYTES,
};
pub use self::patch_export::{export_clean_workspace_patch, sanitize_unified_git_patch};
pub use self::replay_archive::{
    archive_vcs_replay_tar_gz, list_local_jj_op_log_ids, restore_local_jj_op_and_checkout,
    restore_vcs_replay_tar_gz, EXIT_CODE_MISSING_JJ_DIR,
};
pub use self::reset::preinit_reset_workspace;

use crate::sandbox::TRACKED_GIT_EXCLUDE_PATTERNS;
use crate::types::WorkspaceRelPath;
use jj_lib::config::{ConfigLayer, ConfigSource, StackedConfig};
use jj_lib::gitignore::GitIgnoreFile;
use jj_lib::matchers::{EverythingMatcher, FilesMatcher, Matcher};
use jj_lib::merged_tree::MergedTree;
use jj_lib::repo::{ReadonlyRepo, Repo as _, StoreFactories};
use jj_lib::repo_path::RepoPathBuf;
use jj_lib::settings::UserSettings;
use jj_lib::working_copy::{SnapshotError, SnapshotOptions};
use jj_lib::workspace::{
    default_working_copy_factories, DefaultWorkspaceLoaderFactory, Workspace,
    WorkspaceLoaderFactory as _,
};
use pollster::FutureExt as _;
use std::collections::{BTreeSet, HashSet};
use std::io::Write as _;
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

pub(super) const SNAPSHOT_MAX_NEW_FILE_BYTES: u64 = 64 * 1024 * 1024;
pub(super) const EXO_HEAD_TREE_TAR_REL: &str = ".jj/exo_head_tree.tar";

pub(super) fn open_local_gix_repo(workspace_root: &Path) -> Result<gix::Repository, String> {
    let opts = gix::open::Options::isolated()
        .strict_config(false)
        .config_overrides(["user.name=Exo", "user.email=exo@portia.local"]);
    let ts_repo = match gix::ThreadSafeRepository::open_opts(workspace_root, opts) {
        Ok(r) => r,
        Err(_) => gix::ThreadSafeRepository::open(workspace_root)
            .map_err(|e| format!("gix open({}): {e}", workspace_root.display()))?,
    };
    let mut repo = ts_repo.to_thread_local();
    let _ = repo.committer_or_set_generic_fallback();
    Ok(repo)
}

pub(super) fn build_exo_jj_settings(repo_dir_opt: Option<&Path>) -> Result<UserSettings, String> {
    let mut config = StackedConfig::with_defaults();
    let base_toml = r#"
[user]
name = "Exo"
email = "exo@portia.local"

[operation]
hostname = "exo-host"
username = "exo"

[snapshot]
max-new-file-size = "64MiB"
"#;
    let env_layer = ConfigLayer::parse(ConfigSource::EnvBase, base_toml)
        .map_err(|e| format!("parsing base jj config: {e}"))?;
    config.add_layer(env_layer);

    if let Some(repo_dir) = repo_dir_opt {
        let cfg_path = repo_dir.join("config.toml");
        if cfg_path.is_file() {
            let _ = config.load_file(ConfigSource::Repo, cfg_path);
        }
    }

    UserSettings::from_config(config).map_err(|e| format!("building jj UserSettings: {e}"))
}

pub(super) fn load_local_jj_workspace(workspace_root: &Path) -> Result<Workspace, String> {
    let loader_factory = DefaultWorkspaceLoaderFactory;
    let loader = loader_factory
        .create(workspace_root)
        .map_err(|e| format!("loading jj workspace {}: {e}", workspace_root.display()))?;
    let settings = build_exo_jj_settings(Some(loader.repo_path()))?;
    loader
        .load(
            &settings,
            &StoreFactories::default(),
            &default_working_copy_factories(),
        )
        .map_err(|e| format!("initializing jj workspace {}: {e}", workspace_root.display()))
}

pub(super) fn build_workspace_base_ignores(workspace_root: &Path) -> Arc<GitIgnoreFile> {
    build_workspace_base_ignores_with_unreadable(workspace_root, &[])
}

fn build_workspace_base_ignores_with_unreadable(
    workspace_root: &Path,
    extra_unreadable_dirs: &[String],
) -> Arc<GitIgnoreFile> {
    let mut ignores = GitIgnoreFile::empty();
    let builtin_text = TRACKED_GIT_EXCLUDE_PATTERNS.join("\n");
    if let Ok(chained) = ignores.chain("", Path::new(".git/info/exclude"), builtin_text.as_bytes())
    {
        ignores = chained;
    }
    if let Ok(git_repo) = open_local_gix_repo(workspace_root) {
        let exclude_path = git_repo.git_dir().join("info/exclude");
        if let Ok(chained) = ignores.chain_with_file("", exclude_path) {
            ignores = chained;
        }
    }
    if let Ok(chained) = ignores.chain_with_file("", workspace_root.join(".gitignore")) {
        ignores = chained;
    }
    if !extra_unreadable_dirs.is_empty() {
        let mut dyn_lines = String::new();
        for rel in extra_unreadable_dirs {
            dyn_lines.push('/');
            dyn_lines.push_str(rel.trim_matches('/'));
            dyn_lines.push_str("/\n");
        }
        if let Ok(chained) = ignores.chain("", Path::new(".exo_unreadable"), dyn_lines.as_bytes()) {
            ignores = chained;
        }
    }
    ignores
}

fn is_recoverable_snapshot_err(err: &SnapshotError) -> bool {
    let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(e) = cur {
        if let Some(io_err) = e.downcast_ref::<std::io::Error>() {
            if matches!(
                io_err.kind(),
                std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::NotFound
            ) {
                return true;
            }
            #[cfg(unix)]
            if let Some(raw) = io_err.raw_os_error() {
                if raw == nix::errno::Errno::EACCES as i32 || raw == nix::errno::Errno::EPERM as i32
                {
                    return true;
                }
            }
        }
        cur = e.source();
    }
    matches!(
        err,
        SnapshotError::InvalidUtf8Path { .. } | SnapshotError::InvalidUtf8SymlinkTarget { .. }
    )
}

fn find_unreadable_dirs_in_ws(ws_path: &Path) -> Vec<String> {
    let mut unreadable = Vec::new();
    let walker = walkdir::WalkDir::new(ws_path)
        .follow_links(false)
        .into_iter()
        .filter_entry(|entry| {
            if entry.depth() == 0 {
                return true;
            }
            let name = entry.file_name().to_string_lossy();
            !matches!(name.as_ref(), ".git" | ".jj")
        });
    for item in walker {
        if let Err(w_err) = item {
            if let Some(p) = w_err.path() {
                if let Ok(rel) = p.strip_prefix(ws_path) {
                    let s = rel.to_string_lossy().replace('\\', "/");
                    if !s.is_empty() {
                        unreadable.push(s);
                    }
                }
            }
        }
    }
    unreadable
}

pub(in crate::sandbox::guest_exec) fn normalize_untracked_file_mode_for_jj(disk_path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        if let Ok(meta) = std::fs::symlink_metadata(disk_path) {
            if meta.is_file() {
                let raw_mode = meta.permissions().mode() & 0o777;
                if (raw_mode & 0o644) != 0o644 {
                    let target_mode = if raw_mode & 0o111 != 0 { 0o755 } else { 0o644 };
                    let _ = std::fs::set_permissions(
                        disk_path,
                        std::fs::Permissions::from_mode(target_mode),
                    );
                }
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = disk_path;
    }
}

fn is_always_pruned_untracked_dir(name: &str, at_workspace_root: bool) -> bool {
    if matches!(
        name,
        ".git"
            | ".jj"
            | "node_modules"
            | ".venv"
            | "venv"
            | "__pycache__"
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
    ) || name.starts_with(".exo_")
        || matches!(name, ".exo_workspaces" | ".exo_spill")
        || name.ends_with(".egg-info")
    {
        return true;
    }
    at_workspace_root && matches!(name, "target" | "dist" | "build")
}

/// Discover non-ignored untracked files/symlinks inside `ws_path`, chaining
/// [`TRACKED_GIT_EXCLUDE_PATTERNS`], `<primary_repo_root>/.git/info/exclude`, and per-directory
/// `.gitignore` files while skipping unreadable `0000` directories cleanly (`ADR-07`).
pub(in crate::sandbox::guest_exec) fn collect_non_ignored_untracked_workspace_paths(
    primary_repo_root: &Path,
    ws_path: &Path,
    tracked_paths: &HashSet<String>,
) -> Vec<WorkspaceRelPath> {
    let mut root_ignores = GitIgnoreFile::empty();
    let builtin_text = TRACKED_GIT_EXCLUDE_PATTERNS.join("\n");
    if let Ok(chained) =
        root_ignores.chain("", Path::new(".git/info/exclude"), builtin_text.as_bytes())
    {
        root_ignores = chained;
    }
    if let Ok(git_repo) = open_local_gix_repo(primary_repo_root) {
        let exclude_path = git_repo.git_dir().join("info/exclude");
        if let Ok(chained) = root_ignores.chain_with_file("", exclude_path) {
            root_ignores = chained;
        }
    }

    fn walk_dir(
        cur_dir: &Path,
        rel_prefix: &str,
        tracked_paths: &HashSet<String>,
        parent_ignores: &Arc<GitIgnoreFile>,
        out: &mut Vec<WorkspaceRelPath>,
    ) {
        let local_ignores = parent_ignores
            .chain_with_file(rel_prefix, cur_dir.join(".gitignore"))
            .unwrap_or_else(|_| Arc::clone(parent_ignores));
        let Ok(entries) = std::fs::read_dir(cur_dir) else {
            return;
        };
        let mut sorted: Vec<std::fs::DirEntry> = entries.filter_map(Result::ok).collect();
        sorted.sort_by_key(|e| e.file_name());
        let at_root = rel_prefix.is_empty();

        for entry in sorted {
            let fname_os = entry.file_name();
            let Some(name) = fname_os.to_str() else {
                continue;
            };
            if matches!(name, ".git" | ".jj") {
                continue;
            }
            let rel = if at_root {
                name.to_owned()
            } else {
                format!("{rel_prefix}{name}")
            };
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_dir() {
                if is_always_pruned_untracked_dir(name, at_root) {
                    continue;
                }
                let dir_slash = format!("{rel}/");
                if local_ignores.matches(&dir_slash) || local_ignores.matches(&rel) {
                    continue;
                }
                walk_dir(&entry.path(), &dir_slash, tracked_paths, &local_ignores, out);
            } else if ft.is_file() {
                if tracked_paths.contains(&rel)
                    || local_ignores.matches(&rel)
                    || name.starts_with(".exo_")
                    || name.starts_with(".coverage")
                    || name == "coverage.out"
                    || name.ends_with(".pyc")
                    || name.ends_with(".pyo")
                    || name.ends_with(".test")
                {
                    continue;
                }
                if let Ok(rel_path) = WorkspaceRelPath::new(rel) {
                    out.push(rel_path);
                }
            } else if ft.is_symlink() {
                let dir_slash = format!("{rel}/");
                if tracked_paths.contains(&rel)
                    || local_ignores.matches(&rel)
                    || local_ignores.matches(&dir_slash)
                    || is_preserved_cache_dir_name(name)
                    || name.starts_with(".exo_")
                {
                    continue;
                }
                if let Ok(rel_path) = WorkspaceRelPath::new(rel) {
                    out.push(rel_path);
                }
            }
        }
    }

    let mut out = Vec::new();
    walk_dir(ws_path, "", tracked_paths, &root_ignores, &mut out);
    out.sort();
    out.dedup();
    out
}

/// Check whether an untracked workspace entry on disk is eligible for automatic patch/checkpoint
/// tracking (`!is_excluded_patch_rel_path`, `<= 1 MiB` UTF-8 text without NUL bytes, or a valid
/// in-tree relative symlink), normalizing `0o600` temp-file modes to `0o644` / `0o755`.
pub(in crate::sandbox::guest_exec) fn is_patch_eligible_untracked_disk_entry(
    ws_path: &Path,
    rel: &WorkspaceRelPath,
) -> bool {
    let rel_str = rel.as_str();
    if rel_str == "." || is_excluded_patch_rel_path(rel_str, false) {
        return false;
    }
    let disk_path = ws_path.join(rel_str);
    let Ok(meta) = std::fs::symlink_metadata(&disk_path) else {
        return false;
    };
    let ft = meta.file_type();
    if ft.is_file() {
        if usize::try_from(meta.len()).map_or(true, |len| len > MAX_PATCH_BLOB_BYTES) {
            return false;
        }
        let Ok(bytes) = std::fs::read(&disk_path) else {
            return false;
        };
        if bytes.len() > MAX_PATCH_BLOB_BYTES
            || bytes.contains(&0u8)
            || std::str::from_utf8(&bytes).is_err()
        {
            return false;
        }
        normalize_untracked_file_mode_for_jj(&disk_path);
        true
    } else if ft.is_symlink() {
        let Ok(link_target) = std::fs::read_link(&disk_path) else {
            return false;
        };
        let Some(target_str) = link_target.to_str() else {
            return false;
        };
        if target_str.len() > MAX_PATCH_BLOB_BYTES || target_str.as_bytes().contains(&0u8) {
            return false;
        }
        let parent_depth = rel_str.bytes().filter(|&b| b == b'/').count();
        validate_link_target_stays_within_root(&link_target, parent_depth).is_ok()
    } else {
        false
    }
}

pub(in crate::sandbox::guest_exec) fn collect_patch_eligible_untracked_repo_paths(
    primary_repo_root: &Path,
    ws_path: &Path,
    wc_tree: &MergedTree,
) -> Vec<RepoPathBuf> {
    let mut tracked: HashSet<String> = HashSet::new();
    for (repo_path, val_res) in wc_tree.entries() {
        if val_res.is_ok() {
            tracked.insert(repo_path.into_internal_string());
        }
    }
    collect_non_ignored_untracked_workspace_paths(primary_repo_root, ws_path, &tracked)
        .into_iter()
        .filter(|rel| is_patch_eligible_untracked_disk_entry(ws_path, rel))
        .filter_map(|rel| RepoPathBuf::from_internal_string(rel.as_str().to_owned()).ok())
        .collect()
}

pub(super) fn snapshot_and_export_local_jj(
    primary_repo_root: &Path,
    ws_dir: &Path,
) -> Result<Arc<ReadonlyRepo>, String> {
    let primary_canon = primary_repo_root.canonicalize().map_err(|e| {
        format!(
            "canonicalizing primary workspace {}: {e}",
            primary_repo_root.display()
        )
    })?;
    self::ownership::verify_standalone_vcs_topology(&primary_canon)?;

    let mut ws = load_local_jj_workspace(ws_dir)?;
    let auto_track_none = ws
        .settings()
        .get_string("snapshot.auto-track")
        .is_ok_and(|v| v.trim() == "none()");
    let base_ignores = build_workspace_base_ignores(&primary_canon);

    let ws_name = ws.workspace_name().to_owned();
    let mut repo = ws
        .repo_loader()
        .load_at_head()
        .map_err(|e| format!("load_at_head: {e}"))?;
    let wc_id = repo
        .view()
        .get_wc_commit_id(&ws_name)
        .ok_or_else(|| format!("no working-copy commit for {}", ws_name.as_str()))?
        .clone();
    let wc = repo
        .store()
        .get_commit(&wc_id)
        .map_err(|e| format!("load working-copy commit: {e}"))?;

    let eligible_repo_paths = if auto_track_none {
        match wc.tree() {
            Ok(wc_tree) => {
                collect_patch_eligible_untracked_repo_paths(&primary_canon, ws_dir, &wc_tree)
            }
            Err(_) => Vec::new(),
        }
    } else {
        Vec::new()
    };
    let files_matcher = FilesMatcher::new(&eligible_repo_paths);
    let matcher: &dyn Matcher = if auto_track_none {
        &files_matcher
    } else {
        &EverythingMatcher
    };

    let mut locked_ws = ws
        .start_working_copy_mutation()
        .map_err(|e| format!("lock working copy: {e}"))?;
    let snap_opts = SnapshotOptions {
        base_ignores,
        progress: None,
        start_tracking_matcher: matcher,
        max_new_file_size: SNAPSHOT_MAX_NEW_FILE_BYTES,
    };
    let snap_outcome = match locked_ws.locked_wc().snapshot(&snap_opts).block_on() {
        Ok(ok) => Ok(ok),
        Err(first_err) if is_recoverable_snapshot_err(&first_err) => {
            let unreadable = find_unreadable_dirs_in_ws(ws_dir);
            if !unreadable.is_empty() {
                let retry_ignores =
                    build_workspace_base_ignores_with_unreadable(&primary_canon, &unreadable);
                let retry_opts = SnapshotOptions {
                    base_ignores: retry_ignores,
                    progress: None,
                    start_tracking_matcher: matcher,
                    max_new_file_size: SNAPSHOT_MAX_NEW_FILE_BYTES,
                };
                locked_ws.locked_wc().snapshot(&retry_opts).block_on()
            } else {
                Err(first_err)
            }
        }
        Err(err) => Err(err),
    };
    let new_tree_id = match snap_outcome {
        Ok((tid, _)) => tid,
        Err(err) if is_recoverable_snapshot_err(&err) => {
            drop(locked_ws);
            return Ok(repo);
        }
        Err(err) => return Err(format!("snapshot working copy: {err}")),
    };
    if &new_tree_id != wc.tree_id() {
        let mut tx = repo.start_transaction();
        let mut rewritten_opt = None;
        for sec_bump in 0i64..16 {
            let mut builder = tx
                .repo_mut()
                .rewrite_commit(&wc)
                .set_tree_id(new_tree_id.clone());
            if sec_bump > 0 {
                let mut sig = builder.committer().clone();
                sig.timestamp.timestamp.0 = sig.timestamp.timestamp.0.saturating_add(sec_bump * 1000);
                builder = builder.set_committer(sig);
            }
            match builder.write() {
                Ok(c) => {
                    rewritten_opt = Some(c);
                    break;
                }
                Err(err) if sec_bump < 15 && err.to_string().contains("already exists") => continue,
                Err(err) => return Err(format!("rewrite working-copy commit: {err}")),
            }
        }
        let rewritten = rewritten_opt
            .ok_or_else(|| "exhausted committer timestamp collision retries".to_string())?;
        tx.repo_mut()
            .set_wc_commit(ws_name, rewritten.id().clone())
            .map_err(|e| format!("set working-copy commit: {e}"))?;
        tx.repo_mut()
            .rebase_descendants()
            .map_err(|e| format!("rebase working-copy descendants: {e}"))?;
        if primary_canon.join(".git").exists() {
            jj_lib::git::export_refs(tx.repo_mut()).map_err(|e| format!("export Git refs: {e}"))?;
        }
        repo = tx
            .commit("snapshot working copy")
            .map_err(|e| format!("commit working copy: {e}"))?;
    }
    locked_ws
        .finish(repo.op_id().clone())
        .map_err(|e| format!("finish working copy: {e}"))?;
    Ok(repo)
}

pub(super) fn is_preserved_cache_dir_name(name: &str) -> bool {
    matches!(name, "node_modules" | ".venv" | "venv")
}

pub(super) fn ensure_path_user_writable_no_follow(path: &Path) {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return;
    };
    let ft = meta.file_type();
    if ft.is_symlink() {
        return;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let cur_mode = meta.permissions().mode();
        let add_bits = if ft.is_dir() { 0o700 } else { 0o600 };
        if (cur_mode & add_bits) != add_bits {
            let _ = std::fs::set_permissions(
                path,
                std::fs::Permissions::from_mode(cur_mode | add_bits),
            );
        }
    }
}

pub(super) fn make_tree_user_writable_no_follow(path: &Path) {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return;
    };
    let ft = meta.file_type();
    if ft.is_symlink() {
        return;
    }
    ensure_path_user_writable_no_follow(path);
    if ft.is_dir() {
        if let Ok(rd) = std::fs::read_dir(path) {
            for entry in rd.flatten() {
                make_tree_user_writable_no_follow(&entry.path());
            }
        }
    }
}

pub(super) fn remove_path_or_dir_writable(path: &Path) -> std::io::Result<()> {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(err),
    };
    if let Some(parent) = path.parent() {
        ensure_path_user_writable_no_follow(parent);
    }
    let ft = meta.file_type();
    if ft.is_dir() && !ft.is_symlink() {
        make_tree_user_writable_no_follow(path);
        std::fs::remove_dir_all(path)
    } else {
        ensure_path_user_writable_no_follow(path);
        std::fs::remove_file(path)
    }
}

pub(super) fn seed_tracked_git_exclude_patterns(git_dir: &Path) -> Result<(), String> {
    let info_dir = git_dir.join("info");
    std::fs::create_dir_all(&info_dir)
        .map_err(|e| format!("creating {}: {e}", info_dir.display()))?;
    let exclude_path = info_dir.join("exclude");
    let mut exclude_body = if exclude_path.is_file() {
        std::fs::read_to_string(&exclude_path).unwrap_or_default()
    } else {
        String::new()
    };
    let mut existing_lines: BTreeSet<String> =
        exclude_body.lines().map(|l| l.trim().to_owned()).collect();
    for &pat in TRACKED_GIT_EXCLUDE_PATTERNS {
        if !existing_lines.contains(pat) {
            if !exclude_body.is_empty() && !exclude_body.ends_with('\n') {
                exclude_body.push('\n');
            }
            exclude_body.push('\n');
            exclude_body.push_str(pat);
            exclude_body.push('\n');
            existing_lines.insert(pat.to_owned());
        }
    }
    std::fs::write(&exclude_path, exclude_body)
        .map_err(|e| format!("writing {}: {e}", exclude_path.display()))
}

pub(super) fn validate_link_target_stays_within_root(
    link_target: &Path,
    entry_parent_depth: usize,
) -> Result<(), String> {
    if link_target.is_absolute() {
        return Err(format!(
            "unsafe absolute link target {link_target:?} escaping workspace root"
        ));
    }
    let mut depth = entry_parent_depth;
    for comp in link_target.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(_) => {
                depth = depth.saturating_add(1);
            }
            Component::ParentDir => {
                let Some(next_depth) = depth.checked_sub(1) else {
                    return Err(format!(
                        "unsafe escaping symlink target {link_target:?}"
                    ));
                };
                depth = next_depth;
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(format!(
                    "unsafe rooted link target {link_target:?}"
                ));
            }
        }
    }
    Ok(())
}

pub(super) fn compute_relative_path_between_dirs(from_dir: &Path, to_path: &Path) -> Option<PathBuf> {
    let from_comps: Vec<Component<'_>> = from_dir.components().collect();
    let to_comps: Vec<Component<'_>> = to_path.components().collect();
    if from_comps.is_empty() || to_comps.is_empty() || from_comps[0] != to_comps[0] {
        return None;
    }
    let mut common = 0usize;
    while common < from_comps.len()
        && common < to_comps.len()
        && from_comps[common] == to_comps[common]
    {
        common += 1;
    }
    let mut rel = PathBuf::new();
    for _ in common..from_comps.len() {
        rel.push("..");
    }
    for comp in &to_comps[common..] {
        rel.push(comp.as_os_str());
    }
    if rel.as_os_str().is_empty() {
        rel.push(".");
    }
    Some(rel)
}

fn parse_subcommand_flags(
    subcmd: &str,
    args: &[String],
    allow_base_rev: bool,
) -> Result<(PathBuf, Option<String>), String> {
    let mut workspace_root: Option<PathBuf> = None;
    let mut base_rev: Option<String> = None;
    let mut idx = 0usize;
    while idx < args.len() {
        let arg = &args[idx];
        if arg == "--workspace-root" {
            idx += 1;
            let val = args
                .get(idx)
                .ok_or_else(|| format!("{subcmd}: missing value for `--workspace-root`"))?;
            workspace_root = Some(PathBuf::from(val));
        } else if let Some(val) = arg.strip_prefix("--workspace-root=") {
            workspace_root = Some(PathBuf::from(val));
        } else if allow_base_rev && arg == "--base-rev" {
            idx += 1;
            let val = args
                .get(idx)
                .ok_or_else(|| format!("{subcmd}: missing value for `--base-rev`"))?;
            base_rev = Some(val.clone());
        } else if allow_base_rev && arg.starts_with("--base-rev=") {
            if let Some(val) = arg.strip_prefix("--base-rev=") {
                base_rev = Some(val.to_owned());
            }
        } else {
            return Err(format!("{subcmd}: unexpected argument {arg:?}"));
        }
        idx += 1;
    }

    let resolved_ws = match workspace_root {
        Some(p) => p,
        None => std::env::var("EXO_WORKSPACE_ROOT")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .ok_or_else(|| format!("{subcmd}: `--workspace-root <DIR>` is required"))?,
    };
    Ok((resolved_ws, base_rev))
}

/// Dispatch one-shot `portia-exo-guest` CLI subcommands (`preinit-reset`, `export-clean-patch`,
/// `archive-replay`) when `argv[1]` matches; returns `None` when invoked as the long-lived
/// stdio guest daemon.
#[must_use]
pub fn try_run_guest_one_shot_cli(raw_args: &[String]) -> Option<ExitCode> {
    let subcmd = raw_args.first()?.as_str();
    let tail = &raw_args[1..];
    match subcmd {
        "preinit-reset" => {
            let (ws_root, base_rev) = match parse_subcommand_flags(subcmd, tail, true) {
                Ok(parsed) => parsed,
                Err(msg) => {
                    let _ = writeln!(std::io::stderr(), "[portia-exo-guest] {msg}");
                    return Some(ExitCode::from(2));
                }
            };
            let sandbox = match DisposableSandboxDir::for_container_guest(&ws_root) {
                Ok(sb) => sb,
                Err(err) => {
                    let _ = writeln!(
                        std::io::stderr(),
                        "[portia-exo-guest preinit-reset] {err}"
                    );
                    return Some(ExitCode::from(1));
                }
            };
            match preinit_reset_workspace(&sandbox, base_rev.as_deref()) {
                Ok(sha) => {
                    let mut out = std::io::stdout().lock();
                    if writeln!(out, "{sha}").and_then(|()| out.flush()).is_err() {
                        return Some(ExitCode::from(1));
                    }
                    Some(ExitCode::SUCCESS)
                }
                Err(err) => {
                    let _ = writeln!(
                        std::io::stderr(),
                        "[portia-exo-guest preinit-reset] {err}"
                    );
                    Some(ExitCode::from(1))
                }
            }
        }
        "export-clean-patch" => {
            let (ws_root, base_rev) = match parse_subcommand_flags(subcmd, tail, true) {
                Ok(parsed) => parsed,
                Err(msg) => {
                    let _ = writeln!(std::io::stderr(), "[portia-exo-guest] {msg}");
                    return Some(ExitCode::from(2));
                }
            };
            match export_clean_workspace_patch(&ws_root, base_rev.as_deref()) {
                Ok(exported) => {
                    let json = match serde_json::to_string(&exported) {
                        Ok(s) => s,
                        Err(err) => {
                            let _ = writeln!(
                                std::io::stderr(),
                                "[portia-exo-guest export-clean-patch] serialize error: {err}"
                            );
                            return Some(ExitCode::from(1));
                        }
                    };
                    let mut out = std::io::stdout().lock();
                    if writeln!(out, "{json}").and_then(|()| out.flush()).is_err() {
                        return Some(ExitCode::from(1));
                    }
                    Some(ExitCode::SUCCESS)
                }
                Err(err) => {
                    let _ = writeln!(
                        std::io::stderr(),
                        "[portia-exo-guest export-clean-patch] {err}"
                    );
                    Some(ExitCode::from(1))
                }
            }
        }
        "archive-replay" => {
            let (ws_root, _) = match parse_subcommand_flags(subcmd, tail, false) {
                Ok(parsed) => parsed,
                Err(msg) => {
                    let _ = writeln!(std::io::stderr(), "[portia-exo-guest] {msg}");
                    return Some(ExitCode::from(2));
                }
            };
            if !ws_root.join(".jj").is_dir() {
                let _ = writeln!(
                    std::io::stderr(),
                    "[portia-exo-guest archive-replay] missing .jj directory at {}",
                    ws_root.display()
                );
                return Some(ExitCode::from(EXIT_CODE_MISSING_JJ_DIR));
            }
            match archive_vcs_replay_tar_gz(&ws_root) {
                Ok(bytes) => {
                    let mut out = std::io::stdout().lock();
                    if out.write_all(&bytes).and_then(|()| out.flush()).is_err() {
                        return Some(ExitCode::from(1));
                    }
                    Some(ExitCode::SUCCESS)
                }
                Err(err) => {
                    let _ = writeln!(
                        std::io::stderr(),
                        "[portia-exo-guest archive-replay] {err}"
                    );
                    Some(ExitCode::from(1))
                }
            }
        }
        _ => None,
    }
}
