use super::{
    vcs_err, VcsResult, EXO_REPO_JJ_CONFIG_TOML, EXO_USER_SETTINGS_TOML, MAX_NEW_FILE_SIZE_BYTES,
};
use crate::sandbox::guest_exec::exo_control_root_for_repo;
use crate::sandbox::guest_protocol::VcsGuestReply;
use crate::sandbox::TRACKED_GIT_EXCLUDE_PATTERNS;
use jj_lib::backend::CommitId;
use jj_lib::commit::Commit;
use jj_lib::config::{ConfigLayer, ConfigSource, StackedConfig};
use jj_lib::gitignore::GitIgnoreFile;
use jj_lib::matchers::{Matcher, NothingMatcher};
use jj_lib::op_store::RefTarget;
use jj_lib::ref_name::{RefName, WorkspaceName};
use jj_lib::repo::{ReadonlyRepo, Repo as _, StoreFactories};
use jj_lib::settings::UserSettings;
use jj_lib::working_copy::{SnapshotError, SnapshotOptions, WorkingCopyFreshness};
use jj_lib::workspace::{default_working_copy_factories, Workspace};
use pollster::FutureExt as _;
use std::collections::HashSet;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::branches::setup_actor_ctl_dirs;
pub(super) fn commit_tx(
    mut tx: jj_lib::transaction::Transaction,
    ctx: &'static str,
    description: impl Into<String>,
) -> VcsResult<Arc<ReadonlyRepo>> {
    if tx.repo().has_rewrites() {
        tx.repo_mut()
            .rebase_descendants()
            .map_err(|e| vcs_err(ctx, e))?;
    }
    tx.commit(description).map_err(|e| vcs_err(ctx, e))
}

pub(super) fn rewrite_commit_avoiding_git_sec_collision<F>(
    mut_repo: &mut jj_lib::repo::MutableRepo,
    wc_commit: &Commit,
    ctx: &'static str,
    mut configure: F,
) -> VcsResult<Commit>
where
    F: for<'a> FnMut(
        jj_lib::commit_builder::CommitBuilder<'a>,
    ) -> jj_lib::commit_builder::CommitBuilder<'a>,
{
    for sec_bump in 0i64..16 {
        let mut builder = configure(mut_repo.rewrite_commit(wc_commit));
        if sec_bump > 0 {
            let mut sig = builder.committer().clone();
            sig.timestamp.timestamp.0 = sig.timestamp.timestamp.0.saturating_add(sec_bump * 1000);
            builder = builder.set_committer(sig);
        }
        match builder.write() {
            Ok(commit) => return Ok(commit),
            Err(err) if sec_bump < 15 && err.to_string().contains("already exists") => continue,
            Err(err) => return Err(vcs_err(ctx, err)),
        }
    }
    Err(format!(
        "{ctx}: exhausted committer timestamp collision retries"
    ))
}

pub(super) fn build_user_settings() -> VcsResult<UserSettings> {
    let mut config = StackedConfig::with_defaults();
    let layer = ConfigLayer::parse(ConfigSource::CommandArg, EXO_USER_SETTINGS_TOML)
        .map_err(|e| vcs_err("parse jj user config", e))?;
    config.add_layer(layer);
    UserSettings::from_config(config).map_err(|e| vcs_err("init jj UserSettings", e))
}

pub(super) fn open_git_repo_lenient(repo_root: &Path) -> VcsResult<gix::Repository> {
    let mut opts = gix::open::Options::isolated();
    opts = opts.strict_config(false);
    match gix::open_opts(repo_root, opts) {
        Ok(repo) => Ok(repo),
        Err(_) => gix::open(repo_root).map_err(|e| vcs_err("open git repository", e)),
    }
}

pub(super) fn ensure_git_info_exclude(git_dir: &Path) -> VcsResult<()> {
    let info_dir = git_dir.join("info");
    std::fs::create_dir_all(&info_dir).map_err(|e| vcs_err("mkdir .git/info", e))?;
    let exclude_path = info_dir.join("exclude");
    let existing = std::fs::read_to_string(&exclude_path).unwrap_or_default();
    let existing_lines: HashSet<&str> = existing.lines().map(str::trim).collect();
    let mut to_append = String::new();
    for &pat in TRACKED_GIT_EXCLUDE_PATTERNS {
        if !existing_lines.contains(pat) {
            to_append.push('\n');
            to_append.push_str(pat);
            to_append.push('\n');
        }
    }
    if !to_append.is_empty() {
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&exclude_path)
            .map_err(|e| vcs_err("open .git/info/exclude", e))?;
        file.write_all(to_append.as_bytes())
            .map_err(|e| vcs_err("append .git/info/exclude", e))?;
    }
    Ok(())
}

fn write_repo_jj_config_toml(repo_root: &Path) -> VcsResult<()> {
    let repo_dir = repo_root.join(".jj").join("repo");
    if repo_dir.is_dir() {
        std::fs::write(repo_dir.join("config.toml"), EXO_REPO_JJ_CONFIG_TOML)
            .map_err(|e| vcs_err("write .jj/repo/config.toml", e))?;
    }
    Ok(())
}

fn build_base_ignores(repo_root: &Path, extra_unreadable_dirs: &[String]) -> Arc<GitIgnoreFile> {
    let mut ignores = GitIgnoreFile::empty();
    let builtin_text = TRACKED_GIT_EXCLUDE_PATTERNS.join("\n");
    if let Ok(chained) = ignores.chain("", Path::new(".git/info/exclude"), builtin_text.as_bytes())
    {
        ignores = chained;
    }
    if let Ok(git_repo) = open_git_repo_lenient(repo_root) {
        let exclude_file = git_repo.path().join("info").join("exclude");
        if let Ok(chained) = ignores.chain_with_file("", exclude_file) {
            ignores = chained;
        }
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

pub(super) fn resolve_ws_dir_path(repo_root: &Path, ws_dir: &str) -> PathBuf {
    let trimmed = ws_dir.trim();
    if trimmed.is_empty() || trimmed == "." {
        repo_root.to_path_buf()
    } else if Path::new(trimmed).is_absolute() {
        PathBuf::from(trimmed)
    } else {
        repo_root.join(trimmed)
    }
}

pub(super) fn load_workspace_and_repo(
    settings: &UserSettings,
    ws_path: &Path,
) -> VcsResult<(Workspace, Arc<ReadonlyRepo>)> {
    let ws = Workspace::load(
        settings,
        ws_path,
        &StoreFactories::default(),
        &default_working_copy_factories(),
    )
    .map_err(|e| vcs_err(&format!("load jj workspace at {}", ws_path.display()), e))?;
    let repo = ws
        .repo_loader()
        .load_at_head()
        .map_err(|e| vcs_err("load jj repo at head", e))?;
    Ok((ws, repo))
}

fn is_recoverable_untracked_snapshot_err(err: &SnapshotError) -> bool {
    let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(e) = cur {
        if let Some(io_err) = e.downcast_ref::<std::io::Error>() {
            if matches!(
                io_err.kind(),
                std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::NotFound
            ) {
                return true;
            }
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

fn find_unreadable_workspace_dirs(ws_path: &Path) -> Vec<String> {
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

pub(super) fn workspace_wc_commit(
    repo: &Arc<ReadonlyRepo>,
    ws_name: &WorkspaceName,
) -> VcsResult<Commit> {
    let wc_id = repo.view().get_wc_commit_id(ws_name).ok_or_else(|| {
        format!(
            "workspace `{}` has no working-copy commit",
            ws_name.as_str()
        )
    })?;
    repo.store()
        .get_commit(wc_id)
        .map_err(|e| vcs_err("load working-copy commit", e))
}

/// Refresh stale working copy if needed and snapshot with `matcher`.
/// When `allow_permission_fallback` is `true`, unreadable `0000` untracked directories retry with
/// dynamic ignore pruning and ultimately fall back to the un-snapshotted `@` commit instead of
/// failing the episode.
pub(super) fn snapshot_workspace(
    repo_root: &Path,
    ws_path: &Path,
    matcher: &dyn Matcher,
    allow_permission_fallback: bool,
) -> VcsResult<(Workspace, Arc<ReadonlyRepo>, Commit)> {
    let settings = build_user_settings()?;
    let (mut ws, mut repo) = load_workspace_and_repo(&settings, ws_path)?;
    let ws_name = ws.workspace_name().to_owned();
    let mut wc_commit = workspace_wc_commit(&repo, &ws_name)?;

    // Reconcile stale working copy state before snapshotting.
    {
        let mut locked_ws = ws
            .start_working_copy_mutation()
            .map_err(|e| vcs_err("lock working copy for freshness check", e))?;
        let freshness = WorkingCopyFreshness::check_stale(locked_ws.locked_wc(), &wc_commit, &repo)
            .map_err(|e| vcs_err("check working copy staleness", e))?;
        match freshness {
            WorkingCopyFreshness::Fresh => {}
            WorkingCopyFreshness::Updated(wc_op) => {
                repo = repo
                    .reload_at(&wc_op)
                    .map_err(|e| vcs_err("reload repo at working copy op", e))?;
                wc_commit = workspace_wc_commit(&repo, &ws_name)?;
            }
            WorkingCopyFreshness::WorkingCopyStale | WorkingCopyFreshness::SiblingOperation => {
                locked_ws
                    .locked_wc()
                    .check_out(&wc_commit)
                    .block_on()
                    .map_err(|e| vcs_err("update stale working copy", e))?;
                locked_ws
                    .finish(repo.op_id().clone())
                    .map_err(|e| vcs_err("finish stale working copy update", e))?;
            }
        }
    }

    let mut locked_ws = ws
        .start_working_copy_mutation()
        .map_err(|e| vcs_err("lock working copy for snapshot", e))?;
    let base_ignores = build_base_ignores(repo_root, &[]);
    let opts = SnapshotOptions {
        base_ignores,
        progress: None,
        start_tracking_matcher: matcher,
        max_new_file_size: MAX_NEW_FILE_SIZE_BYTES,
    };

    let snap_outcome = match locked_ws.locked_wc().snapshot(&opts).block_on() {
        Ok(ok) => Ok(ok),
        Err(first_err)
            if allow_permission_fallback && is_recoverable_untracked_snapshot_err(&first_err) =>
        {
            let unreadable = find_unreadable_workspace_dirs(ws_path);
            if !unreadable.is_empty() {
                let retry_ignores = build_base_ignores(repo_root, &unreadable);
                let retry_opts = SnapshotOptions {
                    base_ignores: retry_ignores,
                    progress: None,
                    start_tracking_matcher: matcher,
                    max_new_file_size: MAX_NEW_FILE_SIZE_BYTES,
                };
                locked_ws.locked_wc().snapshot(&retry_opts).block_on()
            } else {
                Err(first_err)
            }
        }
        Err(err) => Err(err),
    };

    let new_tree_id = match snap_outcome {
        Ok((tree_id, _stats)) => tree_id,
        Err(err) if allow_permission_fallback && is_recoverable_untracked_snapshot_err(&err) => {
            drop(locked_ws);
            return Ok((ws, repo, wc_commit));
        }
        Err(err) => return Err(vcs_err("snapshot working copy", err)),
    };

    if new_tree_id != *wc_commit.tree_id() {
        let mut tx = repo.start_transaction();
        let rewritten = rewrite_commit_avoiding_git_sec_collision(
            tx.repo_mut(),
            &wc_commit,
            "rewrite working-copy commit on snapshot",
            |b| b.set_tree_id(new_tree_id.clone()),
        )?;
        repo = commit_tx(tx, "commit snapshot transaction", "snapshot working copy")?;
        wc_commit = workspace_wc_commit(&repo, &ws_name).unwrap_or(rewritten);
    }

    locked_ws
        .finish(repo.op_id().clone())
        .map_err(|e| vcs_err("finish working copy snapshot", e))?;
    Ok((ws, repo, wc_commit))
}

/// Refresh stale working copy and snapshot both already-tracked edits and any non-ignored,
/// patch-eligible untracked workspace files (`<= 1 MiB` UTF-8 text without NUL bytes, or valid
/// in-tree relative symlinks; excluding `TRACKED_GIT_EXCLUDE_PATTERNS`, `.gitignore`, and binary
/// scratch artifacts).
pub(super) fn snapshot_workspace_tracking_eligible(
    repo_root: &Path,
    ws_path: &Path,
    allow_permission_fallback: bool,
) -> VcsResult<(Workspace, Arc<ReadonlyRepo>, Commit)> {
    let settings = build_user_settings()?;
    let (ws, repo) = load_workspace_and_repo(&settings, ws_path)?;
    let wc_commit = workspace_wc_commit(&repo, ws.workspace_name())?;
    let eligible = match wc_commit.tree() {
        Ok(wc_tree) => {
            crate::sandbox::guest_exec::standalone_vcs::collect_patch_eligible_untracked_repo_paths(
                repo_root,
                ws_path,
                &wc_tree,
            )
        }
        Err(_) => Vec::new(),
    };
    let matcher = jj_lib::matchers::FilesMatcher::new(&eligible);
    snapshot_workspace(repo_root, ws_path, &matcher, allow_permission_fallback)
}

fn parse_commit_id(rev_hex: &str, label: &str) -> VcsResult<CommitId> {
    let trimmed = rev_hex.trim();
    if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("invalid {label} commit SHA {rev_hex:?}"));
    }
    CommitId::try_from_hex(trimmed).ok_or_else(|| format!("invalid {label} hex {rev_hex:?}"))
}

pub(super) fn load_commit_ensuring_imported(
    repo: &Arc<ReadonlyRepo>,
    rev_hex: &str,
    label: &str,
) -> VcsResult<Commit> {
    let cid = parse_commit_id(rev_hex, label)?;
    let has_in_index = repo.index().has_id(&cid).unwrap_or(false);
    if !has_in_index {
        if let Ok(gb) = jj_lib::git::get_git_backend(repo.store()) {
            let _ = gb.import_head_commits([&cid]);
        }
    }
    repo.store()
        .get_commit(&cid)
        .map_err(|e| vcs_err(&format!("load commit {label} ({rev_hex})"), e))
}

pub(super) fn effective_commit_for_wc(
    repo: &Arc<ReadonlyRepo>,
    wc_commit: &Commit,
) -> VcsResult<Commit> {
    let is_empty = wc_commit
        .is_empty(repo.as_ref())
        .map_err(|e| vcs_err("check wc_commit.is_empty", e))?;
    if is_empty
        && wc_commit.description().is_empty()
        && wc_commit.parent_ids().len() == 1
        && wc_commit.parent_ids()[0] != *repo.store().root_commit_id()
    {
        repo.store()
            .get_commit(&wc_commit.parent_ids()[0])
            .map_err(|e| vcs_err("load parent of empty wc_commit", e))
    } else {
        Ok(wc_commit.clone())
    }
}

pub(super) fn op_init_or_attach(
    repo_root: &Path,
    bookmark: &str,
    explicit_base_git_rev: Option<&str>,
    root_slug: &str,
) -> VcsResult<VcsGuestReply> {
    crate::sandbox::guest_exec::standalone_vcs::ensure_guest_or_sandbox_vcs_ownership(repo_root)?;
    let git_repo = open_git_repo_lenient(repo_root)?;
    let git_dir = git_repo.path().to_path_buf();
    ensure_git_info_exclude(&git_dir)?;

    let ctl_root = exo_control_root_for_repo(repo_root);
    setup_actor_ctl_dirs(&ctl_root, root_slug)?;
    if root_slug != "root" {
        setup_actor_ctl_dirs(&ctl_root, "root")?;
    }

    let base_rev_file = git_dir.join("info").join("exo_base_rev");
    let explicit_trimmed = explicit_base_git_rev.map(str::trim).unwrap_or("");
    let jj_exists = repo_root.join(".jj").exists();

    let base_git_rev = if !explicit_trimmed.is_empty() {
        let spec = format!("{explicit_trimmed}^{{commit}}");
        let oid = git_repo
            .rev_parse_single(spec.as_bytes())
            .map_err(|e| vcs_err(&format!("rev-parse {spec}"), e))?
            .detach();
        let sha = oid.to_hex().to_string();
        std::fs::write(&base_rev_file, format!("{sha}\n"))
            .map_err(|e| vcs_err("write exo_base_rev", e))?;
        sha
    } else if !jj_exists {
        let oid = git_repo
            .head_id()
            .map_err(|e| vcs_err("read git HEAD id", e))?
            .detach();
        let sha = oid.to_hex().to_string();
        std::fs::write(&base_rev_file, format!("{sha}\n"))
            .map_err(|e| vcs_err("write exo_base_rev", e))?;
        sha
    } else {
        let cached = std::fs::read_to_string(&base_rev_file)
            .unwrap_or_default()
            .trim()
            .to_string();
        if !cached.is_empty() && cached.bytes().all(|b| b.is_ascii_hexdigit()) {
            cached
        } else {
            let oid = git_repo
                .head_id()
                .map_err(|e| vcs_err("read git HEAD id", e))?
                .detach();
            let sha = oid.to_hex().to_string();
            std::fs::write(&base_rev_file, format!("{sha}\n"))
                .map_err(|e| vcs_err("write exo_base_rev", e))?;
            sha
        }
    };

    let settings = build_user_settings()?;
    if !jj_exists {
        let (mut ws, repo) = Workspace::init_external_git(&settings, repo_root, &git_dir)
            .map_err(|e| vcs_err("init colocated jj workspace", e))?;
        write_repo_jj_config_toml(repo_root)?;

        let git_settings = settings
            .git_settings()
            .map_err(|e| vcs_err("load git settings", e))?;
        let mut tx = repo.start_transaction();
        jj_lib::git::import_head(tx.repo_mut()).map_err(|e| vcs_err("jj git import_head", e))?;
        let import_stats = jj_lib::git::import_refs(tx.repo_mut(), &git_settings)
            .map_err(|e| vcs_err("jj git import_refs", e))?;
        for (symbol, (_old, new_target)) in &import_stats.changed_remote_bookmarks {
            if symbol.remote == jj_lib::git::REMOTE_NAME_FOR_LOCAL_GIT_REPO {
                let _ = tx.repo_mut().merge_local_bookmark(
                    &symbol.name,
                    RefTarget::absent_ref(),
                    new_target,
                );
            }
        }
        let ws_name = ws.workspace_name().to_owned();
        let maybe_git_head = tx.repo().view().git_head().as_normal().cloned();
        let wc_commit = if let Some(head_id) = maybe_git_head {
            let head_commit = tx
                .repo()
                .store()
                .get_commit(&head_id)
                .map_err(|e| vcs_err("load imported git head commit", e))?;
            tx.repo_mut()
                .check_out(ws_name.clone(), &head_commit)
                .map_err(|e| vcs_err("check out git head in default workspace", e))?
        } else {
            workspace_wc_commit(&repo, &ws_name)?
        };
        tx.repo_mut().set_local_bookmark_target(
            RefName::new(bookmark),
            RefTarget::normal(wc_commit.id().clone()),
        );
        let new_repo = commit_tx(
            tx,
            "commit initial colocated import",
            "import git refs and initialize colocated workspace",
        )?;
        let wc_commit = workspace_wc_commit(&new_repo, &ws_name).unwrap_or(wc_commit);

        let mut locked_ws = ws
            .start_working_copy_mutation()
            .map_err(|e| vcs_err("lock initial working copy", e))?;
        locked_ws
            .locked_wc()
            .reset(&wc_commit)
            .block_on()
            .map_err(|e| vcs_err("reset initial working copy to git HEAD", e))?;
        locked_ws
            .finish(new_repo.op_id().clone())
            .map_err(|e| vcs_err("finish initial working copy state", e))?;

        // Snapshot any pre-existing dirty tracked modifications on top of HEAD without auto-tracking.
        let _ = snapshot_workspace(repo_root, repo_root, &NothingMatcher, true)?;
    } else {
        write_repo_jj_config_toml(repo_root)?;
        let (_ws, repo, wc_commit) =
            snapshot_workspace(repo_root, repo_root, &NothingMatcher, true)?;
        let mut tx = repo.start_transaction();
        tx.repo_mut().set_local_bookmark_target(
            RefName::new(bookmark),
            RefTarget::normal(wc_commit.id().clone()),
        );
        if tx.repo().has_changes() {
            let _ = commit_tx(
                tx,
                "commit attach bookmark",
                "update actor bookmark on attach",
            )?;
        }
    }

    let preserve_root_target_dir = repo_root.join("target").is_dir();
    Ok(VcsGuestReply::Initialized {
        base_git_rev,
        preserve_root_target_dir,
    })
}
