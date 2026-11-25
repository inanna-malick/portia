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
pub use self::patch_export::{export_clean_workspace_patch, sanitize_unified_git_patch};
pub use self::replay_archive::{
    archive_vcs_replay_tar_gz, list_local_jj_op_log_ids, restore_local_jj_op_and_checkout,
    restore_vcs_replay_tar_gz, EXIT_CODE_MISSING_JJ_DIR,
};
pub use self::reset::preinit_reset_workspace;

use crate::sandbox::TRACKED_GIT_EXCLUDE_PATTERNS;
use jj_lib::config::{ConfigLayer, ConfigSource, StackedConfig};
use jj_lib::gitignore::GitIgnoreFile;
use jj_lib::matchers::{EverythingMatcher, Matcher, NothingMatcher};
use jj_lib::repo::{ReadonlyRepo, Repo as _, StoreFactories};
use jj_lib::settings::UserSettings;
use jj_lib::working_copy::SnapshotOptions;
use jj_lib::workspace::{
    default_working_copy_factories, DefaultWorkspaceLoaderFactory, Workspace,
    WorkspaceLoaderFactory as _,
};
use pollster::FutureExt as _;
use std::collections::BTreeSet;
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
    ignores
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
    let matcher: &dyn Matcher = if auto_track_none {
        &NothingMatcher
    } else {
        &EverythingMatcher
    };
    let base_ignores = build_workspace_base_ignores(&primary_canon);

    let ws_name = ws.workspace_name().to_owned();
    let mut repo = ws
        .repo_loader()
        .load_at_head()
        .map_err(|e| format!("load_at_head: {e}"))?;

    if let Ok(mut locked_ws) = ws.start_working_copy_mutation() {
        let snap_opts = SnapshotOptions {
            base_ignores,
            progress: None,
            start_tracking_matcher: matcher,
            max_new_file_size: SNAPSHOT_MAX_NEW_FILE_BYTES,
        };
        if let Ok((new_tree_id, _stats)) = locked_ws.locked_wc().snapshot(&snap_opts).block_on() {
            let wc_cid_opt = repo.view().get_wc_commit_id(&ws_name).cloned();
            if let Some(wc_cid) = wc_cid_opt {
                if let Ok(wc_commit) = repo.store().get_commit(&wc_cid) {
                    if &new_tree_id != wc_commit.tree_id() {
                        let mut tx = repo.start_transaction();
                        if let Ok(rewritten) = tx
                            .repo_mut()
                            .rewrite_commit(&wc_commit)
                            .set_tree_id(new_tree_id)
                            .write()
                        {
                            let _ = tx
                                .repo_mut()
                                .set_wc_commit(ws_name, rewritten.id().clone());
                            let _ = tx.repo_mut().rebase_descendants();
                            if primary_canon.join(".git").exists() {
                                let _ = jj_lib::git::export_refs(tx.repo_mut());
                            }
                            if let Ok(committed) = tx.commit("snapshot working copy") {
                                repo = committed;
                            }
                        }
                    }
                }
            }
            let _ = locked_ws.finish(repo.op_id().clone());
        }
    }

    let ws_canon = ws_dir
        .canonicalize()
        .unwrap_or_else(|_| ws_dir.to_path_buf());
    if ws_canon == primary_canon && primary_canon.join(".git").exists() {
        let mut tx = repo.start_transaction();
        let _ = jj_lib::git::export_refs(tx.repo_mut());
        // Drop `tx` without committing a synthetic `"export git refs"` operation when the
        // working-copy tree is already clean so `.jj/repo/op_heads` stays pinned at the
        // exact `TrackedTreeDigest.jj_op_id` recorded by `JjSandbox`.
    }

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
    for pat in TRACKED_GIT_EXCLUDE_PATTERNS {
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
