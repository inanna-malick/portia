//! Pure-Rust in-process `jj-lib` (`=0.35.0`) + `gix` + `similar` + `walkdir` VCS executor
//! backing [`VcsGuestOp`] across both [`super::InProcessGuestPort`] and static-musl
//! `portia-exo-guest` (`0` `/bin/sh`, `0` external `jj` forks, `0` external `git` forks).

use super::{exo_control_root_for_repo, PEP660_SITECUSTOMIZE_PY};
use crate::sandbox::guest_protocol::{VcsChildRebaseSpec, VcsGuestOp, VcsGuestReply};
use crate::sandbox::jj_dag::{ChildRebaseOutcome, TrackedTreeDigest};
use crate::sandbox::TRACKED_GIT_EXCLUDE_PATTERNS;
use crate::types::{OwnedPathSet, WorkspaceRelPath};
use futures::StreamExt as _;
use jj_lib::backend::{CommitId, FileId, SymlinkId, TreeValue};
use jj_lib::commit::Commit;
use jj_lib::config::{ConfigLayer, ConfigSource, StackedConfig};
use jj_lib::gitignore::GitIgnoreFile;
use jj_lib::matchers::{EverythingMatcher, FilesMatcher, Matcher, NothingMatcher};
use jj_lib::merged_tree::{MergedTree, TreeDiffEntry};
use jj_lib::object_id::ObjectId as _;
use jj_lib::op_store::{OperationId, RefTarget};
use jj_lib::ref_name::{RefName, WorkspaceName, WorkspaceNameBuf};
use jj_lib::repo::{ReadonlyRepo, Repo as _, StoreFactories};
use jj_lib::repo_path::{RepoPath, RepoPathBuf};
use jj_lib::settings::UserSettings;
use jj_lib::store::Store;
use jj_lib::working_copy::{SnapshotError, SnapshotOptions, WorkingCopyFreshness};
use jj_lib::workspace::{default_working_copy_factories, default_working_copy_factory, Workspace};
use pollster::FutureExt as _;
use sha2::{Digest, Sha256};
use similar::TextDiff;
use std::collections::{BTreeSet, HashSet, VecDeque};
use std::io::Write as _;
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::io::AsyncReadExt as _;

const MAX_NEW_FILE_SIZE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_DIFF_BLOB_BYTES: usize = 1024 * 1024;

const EXO_REPO_JJ_CONFIG_TOML: &str = "[snapshot]\nauto-track = \"none()\"\nmax-new-file-size = \"64MiB\"\n";

const EXO_USER_SETTINGS_TOML: &str = "[user]\nname = \"Exo\"\nemail = \"exo@portia.local\"\n\n[snapshot]\nauto-track = \"none()\"\nmax-new-file-size = \"64MiB\"\n";

type VcsResult<T> = Result<T, String>;

fn vcs_err(ctx: &str, err: impl std::fmt::Display) -> String {
    format!("{ctx}: {err}")
}

fn commit_tx(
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

fn rewrite_commit_avoiding_git_sec_collision<F>(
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
    Err(format!("{ctx}: exhausted committer timestamp collision retries"))
}

fn build_user_settings() -> VcsResult<UserSettings> {
    let mut config = StackedConfig::with_defaults();
    let layer = ConfigLayer::parse(ConfigSource::CommandArg, EXO_USER_SETTINGS_TOML)
        .map_err(|e| vcs_err("parse jj user config", e))?;
    config.add_layer(layer);
    UserSettings::from_config(config).map_err(|e| vcs_err("init jj UserSettings", e))
}

fn open_git_repo_lenient(repo_root: &Path) -> VcsResult<gix::Repository> {
    let mut opts = gix::open::Options::isolated();
    opts = opts.strict_config(false);
    match gix::open_opts(repo_root, opts) {
        Ok(repo) => Ok(repo),
        Err(_) => gix::open(repo_root).map_err(|e| vcs_err("open git repository", e)),
    }
}

fn ensure_git_info_exclude(git_dir: &Path) -> VcsResult<()> {
    let info_dir = git_dir.join("info");
    std::fs::create_dir_all(&info_dir).map_err(|e| vcs_err("mkdir .git/info", e))?;
    let exclude_path = info_dir.join("exclude");
    let existing = std::fs::read_to_string(&exclude_path).unwrap_or_default();
    let existing_lines: HashSet<&str> = existing.lines().map(str::trim).collect();
    let mut to_append = String::new();
    for pat in TRACKED_GIT_EXCLUDE_PATTERNS {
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

fn resolve_ws_dir_path(repo_root: &Path, ws_dir: &str) -> PathBuf {
    let trimmed = ws_dir.trim();
    if trimmed.is_empty() || trimmed == "." {
        repo_root.to_path_buf()
    } else if Path::new(trimmed).is_absolute() {
        PathBuf::from(trimmed)
    } else {
        repo_root.join(trimmed)
    }
}

fn load_workspace_and_repo(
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
                if raw == nix::errno::Errno::EACCES as i32
                    || raw == nix::errno::Errno::EPERM as i32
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

fn workspace_wc_commit(repo: &Arc<ReadonlyRepo>, ws_name: &WorkspaceName) -> VcsResult<Commit> {
    let wc_id = repo
        .view()
        .get_wc_commit_id(ws_name)
        .ok_or_else(|| format!("workspace `{}` has no working-copy commit", ws_name.as_str()))?;
    repo.store()
        .get_commit(wc_id)
        .map_err(|e| vcs_err("load working-copy commit", e))
}

/// Refresh stale working copy if needed and snapshot with `matcher`.
/// When `allow_permission_fallback` is `true`, unreadable `0000` untracked directories retry with
/// dynamic ignore pruning and ultimately fall back to the un-snapshotted `@` commit instead of
/// failing the episode.
fn snapshot_workspace(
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

fn parse_commit_id(rev_hex: &str, label: &str) -> VcsResult<CommitId> {
    let trimmed = rev_hex.trim();
    if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("invalid {label} commit SHA {rev_hex:?}"));
    }
    CommitId::try_from_hex(trimmed).ok_or_else(|| format!("invalid {label} hex {rev_hex:?}"))
}

fn load_commit_ensuring_imported(repo: &Arc<ReadonlyRepo>, rev_hex: &str, label: &str) -> VcsResult<Commit> {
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

fn effective_commit_for_wc(repo: &Arc<ReadonlyRepo>, wc_commit: &Commit) -> VcsResult<Commit> {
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

fn setup_actor_ctl_dirs(ctl_root: &Path, slug: &str) -> VcsResult<()> {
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

fn symlink_repo_node_modules(repo_root: &Path, child_ws_dir: &Path) -> VcsResult<()> {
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
    limited
        .read_to_end(&mut buf)
        .await
        .map_err(|e| vcs_err(&format!("stream blob {}", path.as_internal_file_string()), e))?;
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
    let target = store
        .read_symlink(path, id)
        .await
        .map_err(|e| vcs_err(&format!("read symlink {}", path.as_internal_file_string()), e))?;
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
                    if before.mode != after.mode && (before.mode == "120000" || after.mode == "120000") {
                        // Type change (file <-> symlink): emit delete + add so `git apply` applies cleanly.
                        if let Some(old_bytes) = load_side_text_bytes(store, &path, &before).await? {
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

fn has_leftover_conflict_markers(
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
            let Some(bytes) = read_file_bounded_async(store, &path, id, MAX_DIFF_BLOB_BYTES).await?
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
        } else if has_open
            && has_sep
            && (trimmed.starts_with(b">>>>>>> ") || trimmed == b">>>>>>>")
        {
            return true;
        }
    }
    false
}

fn op_init_or_attach(
    repo_root: &Path,
    bookmark: &str,
    explicit_base_git_rev: Option<&str>,
    root_slug: &str,
) -> VcsResult<VcsGuestReply> {
    super::standalone_vcs::ensure_guest_or_sandbox_vcs_ownership(repo_root)?;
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
                let _ = tx
                    .repo_mut()
                    .merge_local_bookmark(&symbol.name, RefTarget::absent_ref(), new_target);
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
            let _ = commit_tx(tx, "commit attach bookmark", "update actor bookmark on attach")?;
        }
    }

    let preserve_root_target_dir = repo_root.join("target").is_dir();
    Ok(VcsGuestReply::Initialized {
        base_git_rev,
        preserve_root_target_dir,
    })
}

fn op_track_workspace_paths(
    repo_root: &Path,
    ws_dir: &str,
    paths: &[WorkspaceRelPath],
) -> VcsResult<VcsGuestReply> {
    if paths.is_empty() {
        return Ok(VcsGuestReply::Unit);
    }
    let ws_path = resolve_ws_dir_path(repo_root, ws_dir);
    let mut repo_paths: Vec<RepoPathBuf> = Vec::with_capacity(paths.len());
    for rel in paths {
        if rel.as_str() == "." {
            continue;
        }
        let disk_file = ws_path.join(rel.as_str());
        if let Ok(meta) = std::fs::symlink_metadata(&disk_file) {
            if meta.is_file() {
                let raw_mode = meta.permissions().mode() & 0o777;
                if (raw_mode & 0o644) != 0o644 {
                    let target_mode = if raw_mode & 0o111 != 0 { 0o755 } else { 0o644 };
                    let _ = std::fs::set_permissions(
                        &disk_file,
                        std::fs::Permissions::from_mode(target_mode),
                    );
                }
            }
        }
        let rp = RepoPathBuf::from_internal_string(rel.as_str().to_string())
            .map_err(|e| vcs_err("parse repo path for track_workspace_paths", e))?;
        repo_paths.push(rp);
    }
    if repo_paths.is_empty() {
        return Ok(VcsGuestReply::Unit);
    }
    let matcher = FilesMatcher::new(&repo_paths);
    let _ = snapshot_workspace(repo_root, &ws_path, &matcher, false)?;
    Ok(VcsGuestReply::Unit)
}

fn op_list_untracked_workspace_files(
    repo_root: &Path,
    ws_dir: &str,
) -> VcsResult<VcsGuestReply> {
    let ws_path = resolve_ws_dir_path(repo_root, ws_dir);
    let settings = build_user_settings()?;
    let (ws, repo) = load_workspace_and_repo(&settings, &ws_path)?;
    let wc_commit = workspace_wc_commit(&repo, ws.workspace_name())?;
    let wc_tree = wc_commit
        .tree()
        .map_err(|e| vcs_err("read wc_commit tree", e))?;

    let mut tracked: HashSet<String> = HashSet::new();
    for (repo_path, val_res) in wc_tree.entries() {
        if val_res.is_ok() {
            tracked.insert(repo_path.into_internal_string());
        }
    }

    let mut untracked: Vec<WorkspaceRelPath> = Vec::new();
    let walker = walkdir::WalkDir::new(&ws_path)
        .follow_links(false)
        .into_iter()
        .filter_entry(|entry| {
            if entry.depth() == 0 {
                return true;
            }
            let name = entry.file_name().to_string_lossy();
            let n = name.as_ref();
            if entry.file_type().is_dir() {
                if matches!(
                    n,
                    ".git"
                        | ".jj"
                        | "node_modules"
                        | ".gocache"
                        | ".vulture-cache"
                        | ".vitest"
                        | ".turbo"
                        | "__pycache__"
                        | ".pytest_cache"
                        | ".mypy_cache"
                        | ".ruff_cache"
                        | ".hypothesis"
                        | ".tox"
                        | ".nox"
                        | "htmlcov"
                        | ".venv"
                        | "venv"
                ) || n.starts_with(".exo")
                    || n.ends_with(".egg-info")
                {
                    return false;
                }
                if entry.depth() == 1 && matches!(n, "target" | "dist" | "build") {
                    return false;
                }
            }
            true
        });

    for entry_res in walker {
        let Ok(entry) = entry_res else {
            // Unreadable `0000` directories are skipped cleanly without aborting the episode.
            continue;
        };
        if !(entry.file_type().is_file() || entry.file_type().is_symlink()) {
            continue;
        }
        let fname = entry.file_name().to_string_lossy();
        let fn_str = fname.as_ref();
        if matches!(fn_str, "node_modules" | ".venv" | "venv")
            || fn_str.ends_with(".pyc")
            || fn_str.ends_with(".pyo")
            || fn_str.starts_with(".coverage")
            || fn_str == "coverage.out"
            || fn_str.starts_with(".exo")
        {
            continue;
        }
        let Ok(rel_os) = entry.path().strip_prefix(&ws_path) else {
            continue;
        };
        let Some(rel_str) = rel_os.to_str() else {
            continue;
        };
        let normalized = rel_str.replace('\\', "/");
        if normalized.is_empty() || tracked.contains(&normalized) {
            continue;
        }
        if let Ok(rel) = WorkspaceRelPath::new(normalized) {
            untracked.push(rel);
        }
    }
    untracked.sort();
    untracked.dedup();
    Ok(VcsGuestReply::Paths(untracked))
}

fn op_remove_workspace_files(
    repo_root: &Path,
    ws_dir: &str,
    paths: &[WorkspaceRelPath],
) -> VcsResult<VcsGuestReply> {
    if paths.is_empty() {
        return Ok(VcsGuestReply::Unit);
    }
    let ws_path = resolve_ws_dir_path(repo_root, ws_dir);
    let ws_canon = ws_path.canonicalize().unwrap_or_else(|_| ws_path.clone());
    for rel in paths {
        if rel.as_str() == "." {
            continue;
        }
        let target = ws_canon.join(rel.as_str());
        if let Ok(parent_canon) = target
            .parent()
            .unwrap_or(&ws_canon)
            .canonicalize()
        {
            if parent_canon.starts_with(&ws_canon) {
                let _ = std::fs::remove_file(&target);
            }
        }
    }
    Ok(VcsGuestReply::Unit)
}

fn op_restore_workspace_to_commit(
    repo_root: &Path,
    ws_dir: &str,
    commit_id: &str,
) -> VcsResult<VcsGuestReply> {
    let ws_path = resolve_ws_dir_path(repo_root, ws_dir);
    let (mut ws, repo, wc_commit) = snapshot_workspace(repo_root, &ws_path, &NothingMatcher, true)?;
    let from_commit = load_commit_ensuring_imported(&repo, commit_id, "restore_from")?;

    let mut tx = repo.start_transaction();
    let target_tree_id = from_commit.tree_id().clone();
    let new_wc = rewrite_commit_avoiding_git_sec_collision(
        tx.repo_mut(),
        &wc_commit,
        "rewrite wc_commit during restore",
        |b| b.set_tree_id(target_tree_id.clone()),
    )?;
    let new_repo = commit_tx(tx, "commit restore transaction", "restore workspace to commit")?;
    let updated_wc = workspace_wc_commit(&new_repo, ws.workspace_name()).unwrap_or(new_wc);
    ws.check_out(new_repo.op_id().clone(), None, &updated_wc)
        .map_err(|e| vcs_err("check out restored workspace tree", e))?;
    Ok(VcsGuestReply::Unit)
}

fn op_tracked_tree_digest(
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

    Ok(VcsGuestReply::TreeDigest(TrackedTreeDigest {
        jj_change_id: wc_commit.change_id().reverse_hex(),
        jj_commit_id: wc_commit.id().hex(),
        jj_op_id: repo.op_id().hex(),
        non_empty_vs_base,
        diff_sha256,
    }))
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

fn op_changed_paths_vs_base(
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

fn op_changed_paths_between_commits(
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

fn op_actor_effective_commit(repo_root: &Path, ws_dir: &str) -> VcsResult<VcsGuestReply> {
    let ws_path = resolve_ws_dir_path(repo_root, ws_dir);
    let (_ws, repo, wc_commit) = snapshot_workspace(repo_root, &ws_path, &NothingMatcher, true)?;
    let eff = effective_commit_for_wc(&repo, &wc_commit)?;
    Ok(VcsGuestReply::CommitSha(eff.id().hex()))
}

fn op_seal_checkpoint_commit(
    repo_root: &Path,
    ws_dir: &str,
    message: &str,
    bookmark: &str,
) -> VcsResult<VcsGuestReply> {
    let ws_path = resolve_ws_dir_path(repo_root, ws_dir);
    let (mut ws, repo, wc_commit) =
        snapshot_workspace(repo_root, &ws_path, &NothingMatcher, false)?;
    let ws_name = ws.workspace_name().to_owned();

    let mut tx = repo.start_transaction();
    let sealed = rewrite_commit_avoiding_git_sec_collision(
        tx.repo_mut(),
        &wc_commit,
        "write sealed checkpoint commit",
        |b| b.set_description(message),
    )?;
    tx.repo_mut()
        .rebase_descendants()
        .map_err(|e| vcs_err("rebase descendants on seal_checkpoint", e))?;
    let next_wc = tx
        .repo_mut()
        .check_out(ws_name.clone(), &sealed)
        .map_err(|e| vcs_err("create empty @ commit on sealed checkpoint", e))?;
    tx.repo_mut().set_local_bookmark_target(
        RefName::new(bookmark),
        RefTarget::normal(sealed.id().clone()),
    );
    if tx.repo().has_rewrites() {
        tx.repo_mut()
            .rebase_descendants()
            .map_err(|e| vcs_err("rebase descendants before export on seal_checkpoint", e))?;
    }
    let _ = jj_lib::git::export_refs(tx.repo_mut());
    let new_repo = commit_tx(tx, "commit seal_checkpoint transaction", "seal checkpoint commit")?;
    let next_wc = workspace_wc_commit(&new_repo, &ws_name).unwrap_or(next_wc);
    ws.check_out(new_repo.op_id().clone(), None, &next_wc)
        .map_err(|e| vcs_err("update working copy after seal_checkpoint", e))?;

    Ok(VcsGuestReply::CommitSha(sealed.id().hex()))
}

fn op_rewind_workspace(
    repo_root: &Path,
    ws_dir: &str,
    target_commit_id: &str,
    bookmark: &str,
) -> VcsResult<VcsGuestReply> {
    let ws_path = resolve_ws_dir_path(repo_root, ws_dir);
    let (mut ws, repo, _wc_commit) =
        snapshot_workspace(repo_root, &ws_path, &NothingMatcher, true)?;
    let target_commit = load_commit_ensuring_imported(&repo, target_commit_id, "rewind_target")?;
    let ws_name = ws.workspace_name().to_owned();

    let mut tx = repo.start_transaction();
    let new_wc = tx
        .repo_mut()
        .check_out(ws_name.clone(), &target_commit)
        .map_err(|e| vcs_err("check out target checkpoint in workspace", e))?;
    tx.repo_mut().set_local_bookmark_target(
        RefName::new(bookmark),
        RefTarget::normal(new_wc.id().clone()),
    );
    if tx.repo().has_rewrites() {
        tx.repo_mut()
            .rebase_descendants()
            .map_err(|e| vcs_err("rebase descendants on rewind_workspace", e))?;
    }
    let _ = jj_lib::git::export_refs(tx.repo_mut());
    let new_repo = commit_tx(
        tx,
        "commit rewind_workspace transaction",
        "rewind workspace to checkpoint",
    )?;
    let new_wc = workspace_wc_commit(&new_repo, &ws_name).unwrap_or(new_wc);
    ws.check_out(new_repo.op_id().clone(), None, &new_wc)
        .map_err(|e| vcs_err("materialize rewound workspace on disk", e))?;
    Ok(VcsGuestReply::Unit)
}

fn op_rewind_to_op(repo_root: &Path, jj_op_id: &str) -> VcsResult<VcsGuestReply> {
    let trimmed = jj_op_id.trim();
    let op_id = OperationId::try_from_hex(trimmed)
        .ok_or_else(|| format!("invalid jj_op_id {jj_op_id:?}"))?;
    let settings = build_user_settings()?;
    let (mut ws, repo) = load_workspace_and_repo(&settings, repo_root)?;
    let target_op = repo
        .loader()
        .load_operation(&op_id)
        .map_err(|e| vcs_err("load target operation", e))?;
    let target_view = target_op
        .view()
        .map_err(|e| vcs_err("read target operation view", e))?;

    let mut tx = repo.start_transaction();
    tx.repo_mut().set_view(target_view.store_view().clone());
    let new_repo = commit_tx(
        tx,
        "commit op restore transaction",
        format!("restore to operation {trimmed}"),
    )?;
    let ws_name = ws.workspace_name().to_owned();
    if let Ok(wc) = workspace_wc_commit(&new_repo, &ws_name) {
        ws.check_out(new_repo.op_id().clone(), None, &wc)
            .map_err(|e| vcs_err("update working copy after op restore", e))?;
    }
    Ok(VcsGuestReply::Unit)
}

fn op_spawn_child_workspace(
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
        let next_parent_wc =
            workspace_wc_commit(&repo, &parent_ws_name).unwrap_or(next_parent_wc);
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

fn op_cleanup_child_workspace(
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
        if tx
            .repo()
            .view()
            .heads()
            .contains(empty_wc.id())
        {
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

fn op_write_actor_spill_file(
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

fn op_rebase_children_onto_scaffold(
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
            format!(
                "rebase child workspace {} onto scaffold",
                child.child_actor
            ),
        )?;
        let updated_wc =
            workspace_wc_commit(&new_child_repo, &child_ws_name).unwrap_or(updated_wc);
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

fn op_octo_merge_children(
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
    let new_repo = commit_tx(tx, "commit octo-merge transaction", "octo-merge child commits")?;
    let next_parent_wc =
        workspace_wc_commit(&new_repo, &parent_ws_name).unwrap_or(next_parent_wc);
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

fn op_diff_between_commits_filtered(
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

fn op_extract_git_patch_against_base(
    repo_root: &Path,
    base_git_rev: &str,
) -> VcsResult<VcsGuestReply> {
    let (_ws, repo, wc_commit) = snapshot_workspace(repo_root, repo_root, &NothingMatcher, true)?;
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

fn ensure_tracked_tree_files_materialized_on_disk(
    repo_root: &Path,
    tree: &MergedTree,
) -> VcsResult<()> {
    let store = tree.store();
    pollster::block_on(async {
        for (repo_path, val_res) in tree.entries() {
            let Ok(merged_val) = val_res else {
                continue;
            };
            let Some(Some(tv)) = merged_val.as_resolved() else {
                continue;
            };
            let rel_str = repo_path.as_internal_file_string();
            let disk_path = repo_root.join(rel_str);
            match tv {
                TreeValue::File { id, executable, .. } => {
                    // Always verify `.gitignore` or any missing/typechanged tracked file matches the finalized commit.
                    let disk_meta = std::fs::symlink_metadata(&disk_path).ok();
                    let is_regular_on_disk =
                        disk_meta.as_ref().is_some_and(|m| m.file_type().is_file());
                    let needs_restore = rel_str == ".gitignore"
                        || rel_str.ends_with("/.gitignore")
                        || !is_regular_on_disk;
                    if needs_restore {
                        let mut reader = store
                            .read_file(&repo_path, id)
                            .await
                            .map_err(|e| vcs_err("read finalized blob", e))?;
                        let mut bytes = Vec::new();
                        reader
                            .read_to_end(&mut bytes)
                            .await
                            .map_err(|e| vcs_err("stream finalized blob", e))?;
                        let disk_matches = is_regular_on_disk
                            && std::fs::read(&disk_path).is_ok_and(|cur| cur == bytes);
                        if !disk_matches {
                            if let Some(ref m) = disk_meta {
                                if m.file_type().is_dir() {
                                    let _ = std::fs::remove_dir_all(&disk_path);
                                } else if !m.file_type().is_file() {
                                    let _ = std::fs::remove_file(&disk_path);
                                }
                            }
                            if let Some(parent) = disk_path.parent() {
                                std::fs::create_dir_all(parent)
                                    .map_err(|e| vcs_err("mkdir parent on finalize", e))?;
                            }
                            std::fs::write(&disk_path, &bytes)
                                .map_err(|e| vcs_err("restore tracked file on finalize", e))?;
                            let mode = if *executable { 0o755 } else { 0o644 };
                            let _ = std::fs::set_permissions(
                                &disk_path,
                                std::fs::Permissions::from_mode(mode),
                            );
                        }
                    }
                }
                TreeValue::Symlink(id) => {
                    let target = store
                        .read_symlink(&repo_path, id)
                        .await
                        .map_err(|e| vcs_err("read finalized symlink", e))?;
                    let disk_meta = std::fs::symlink_metadata(&disk_path).ok();
                    let link_matches = disk_meta
                        .as_ref()
                        .is_some_and(|m| m.file_type().is_symlink())
                        && std::fs::read_link(&disk_path)
                            .is_ok_and(|cur| cur == Path::new(&target));
                    if !link_matches {
                        if let Some(ref m) = disk_meta {
                            if m.file_type().is_dir() {
                                let _ = std::fs::remove_dir_all(&disk_path);
                            } else {
                                let _ = std::fs::remove_file(&disk_path);
                            }
                        }
                        if let Some(parent) = disk_path.parent() {
                            std::fs::create_dir_all(parent)
                                .map_err(|e| vcs_err("mkdir symlink parent on finalize", e))?;
                        }
                        std::os::unix::fs::symlink(&target, &disk_path)
                            .map_err(|e| vcs_err("restore tracked symlink on finalize", e))?;
                    }
                }
                TreeValue::Tree(_) | TreeValue::GitSubmodule(_) => {}
            }
        }
        Ok(())
    })
}

fn op_finalize_to_git_head(repo_root: &Path) -> VcsResult<VcsGuestReply> {
    let ctl_root = exo_control_root_for_repo(repo_root);
    let (mut ws, mut repo, mut wc_commit) =
        snapshot_workspace(repo_root, repo_root, &NothingMatcher, true)?;
    if wc_commit.has_conflict() {
        return Err("cannot finalize_to_git_head with conflicted root working copy".to_string());
    }
    let final_commit = effective_commit_for_wc(&repo, &wc_commit)?;
    let final_sha = final_commit.id().hex();

    // Always snapshot and preserve any remaining unmerged secondary `jj` workspaces in
    // `/tmp/exo_ctl/<hash16>/ws/*` and `.exo_workspaces/*` (even when `root_has_diff == true`,
    // e.g. `@scaffold -> @spawn` runs where root holds `@scaffold` while unmerged children edited
    // disjoint files) so `export_clean_workspace_patch` can salvage disjoint child deltas.
    for parent_cand in [repo_root.join(".exo_workspaces"), ctl_root.join("ws")] {
        if let Ok(rd) = std::fs::read_dir(&parent_cand) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.is_dir() && p.join(".jj").is_dir() {
                    let _ = snapshot_workspace(repo_root, &p, &NothingMatcher, true);
                }
            }
        }
    }
    if let Ok(reloaded) = ws.repo_loader().load_at_head() {
        repo = reloaded;
        if let Ok(reloaded_wc) = workspace_wc_commit(&repo, WorkspaceName::DEFAULT) {
            wc_commit = reloaded_wc;
        }
    }

    let exo_bookmarks: Vec<String> = repo
        .view()
        .local_bookmarks()
        .filter_map(|(name, _)| {
            let s = name.as_str();
            s.starts_with("exo/").then(|| s.to_string())
        })
        .collect();

    let mut tx = repo.start_transaction();
    for bm in exo_bookmarks {
        tx.repo_mut()
            .set_local_bookmark_target(RefName::new(&bm), RefTarget::absent());
    }

    let final_wc = if wc_commit.id() == final_commit.id() {
        tx.repo_mut()
            .check_out(WorkspaceName::DEFAULT.to_owned(), &final_commit)
            .map_err(|e| vcs_err("create empty cursor on finalized commit", e))?
    } else {
        wc_commit.clone()
    };

    tx.repo_mut()
        .rebase_descendants()
        .map_err(|e| vcs_err("rebase descendants on finalize", e))?;
    let _ = jj_lib::git::export_refs(tx.repo_mut());
    jj_lib::git::reset_head(tx.repo_mut(), &final_wc)
        .map_err(|e| vcs_err("jj git reset_head on finalize", e))?;

    // Guarantee `.git/HEAD` points directly at `final_commit` even if `old_head_target` matched
    // while a symbolic branch ref was moved separately.
    if let Ok(git_repo) = jj_lib::git::get_git_repo(tx.repo().store()) {
        let target_oid = gix::ObjectId::from_bytes_or_panic(final_commit.id().as_bytes());
        let head_matches = git_repo.head_id().is_ok_and(|oid| oid.detach() == target_oid);
        if !head_matches {
            if let Ok(head_ref_name) = gix::refs::FullName::try_from("HEAD") {
                let edit = gix::refs::transaction::RefEdit {
                    change: gix::refs::transaction::Change::Update {
                        log: gix::refs::transaction::LogChange {
                            message: "finalize to git head".into(),
                            ..Default::default()
                        },
                        expected: gix::refs::transaction::PreviousValue::Any,
                        new: gix::refs::Target::Object(target_oid),
                    },
                    name: head_ref_name,
                    deref: false,
                };
                let _ = git_repo.edit_reference(edit);
            }
        }
    }

    let new_repo = commit_tx(
        tx,
        "commit finalize_to_git_head transaction",
        "finalize colocated root state to git HEAD",
    )?;
    let final_wc = workspace_wc_commit(&new_repo, WorkspaceName::DEFAULT).unwrap_or(final_wc);
    ws.check_out(new_repo.op_id().clone(), None, &final_wc)
        .map_err(|e| vcs_err("check out finalized root workspace", e))?;

    let final_tree = final_commit
        .tree()
        .map_err(|e| vcs_err("load finalized tree", e))?;
    ensure_tracked_tree_files_materialized_on_disk(repo_root, &final_tree)?;

    Ok(VcsGuestReply::CommitSha(final_sha))
}

fn op_checkout_workspace(
    repo_root: &Path,
    actor_is_root: bool,
    slug: &str,
    bookmark: &str,
    ws_abs_dir: &str,
) -> VcsResult<VcsGuestReply> {
    if actor_is_root {
        let (mut ws, repo, wc_commit) =
            snapshot_workspace(repo_root, repo_root, &NothingMatcher, true)?;
        let ws_name = ws.workspace_name().to_owned();
        let existing_bm = repo
            .view()
            .get_local_bookmark(RefName::new(bookmark))
            .as_normal()
            .cloned();
        let mut tx = repo.start_transaction();
        if let Some(bm_id) = existing_bm {
            if &bm_id != wc_commit.id() {
                if let Ok(bm_commit) = tx.repo().store().get_commit(&bm_id) {
                    if !bm_commit.is_empty(tx.repo()).unwrap_or(true)
                        || !bm_commit.description().is_empty()
                    {
                        let new_wc = tx
                            .repo_mut()
                            .check_out(ws_name.clone(), &bm_commit)
                            .map_err(|e| vcs_err("checkout root bookmark", e))?;
                        let new_repo =
                            commit_tx(tx, "commit root checkout", "checkout root bookmark")?;
                        let new_wc = workspace_wc_commit(&new_repo, &ws_name).unwrap_or(new_wc);
                        ws.check_out(new_repo.op_id().clone(), None, &new_wc)
                            .map_err(|e| vcs_err("materialize root checkout", e))?;
                        return Ok(VcsGuestReply::Unit);
                    }
                    tx.repo_mut()
                        .edit(ws_name.clone(), &bm_commit)
                        .map_err(|e| vcs_err("edit root bookmark", e))?;
                    let new_repo = commit_tx(tx, "commit root edit", "edit root bookmark")?;
                    let edit_wc = workspace_wc_commit(&new_repo, &ws_name).unwrap_or(bm_commit);
                    ws.check_out(new_repo.op_id().clone(), None, &edit_wc)
                        .map_err(|e| vcs_err("materialize root edit", e))?;
                    return Ok(VcsGuestReply::Unit);
                }
            }
        } else {
            tx.repo_mut().set_local_bookmark_target(
                RefName::new(bookmark),
                RefTarget::normal(wc_commit.id().clone()),
            );
            if tx.repo().has_changes() {
                let _ = commit_tx(tx, "commit set root bookmark", "set root bookmark")?;
            }
        }
        return Ok(VcsGuestReply::Unit);
    }

    let ctl_root = exo_control_root_for_repo(repo_root);
    setup_actor_ctl_dirs(&ctl_root, slug)?;

    let (primary_ws, mut repo, root_wc) =
        snapshot_workspace(repo_root, repo_root, &NothingMatcher, true)?;
    let bm_commit_id = match repo
        .view()
        .get_local_bookmark(RefName::new(bookmark))
        .as_normal()
        .cloned()
    {
        Some(id) => id,
        None => {
            let eff = effective_commit_for_wc(&repo, &root_wc)?;
            let mut tx = repo.start_transaction();
            tx.repo_mut().set_local_bookmark_target(
                RefName::new(bookmark),
                RefTarget::normal(eff.id().clone()),
            );
            repo = commit_tx(
                tx,
                "commit seed actor bookmark",
                "seed secondary actor bookmark",
            )?;
            eff.id().clone()
        }
    };

    let child_ws_name = WorkspaceNameBuf::from(slug.to_string());
    let child_ws_path = PathBuf::from(ws_abs_dir);
    let ws_registered = repo.view().get_wc_commit_id(&child_ws_name).is_some();
    let ws_on_disk = child_ws_path.join(".jj").is_dir();

    if !ws_registered || !ws_on_disk {
        if ws_registered {
            let mut tx = repo.start_transaction();
            let _ = tx.repo_mut().remove_wc_commit(&child_ws_name);
            repo = commit_tx(
                tx,
                "commit forget half-open workspace",
                "forget half-open workspace",
            )?;
        }
        let _ = std::fs::remove_dir_all(&child_ws_path);
        std::fs::create_dir_all(&child_ws_path)
            .map_err(|e| vcs_err("mkdir secondary checkout workspace", e))?;

        let (mut child_ws, repo_after_init) = Workspace::init_workspace_with_existing_repo(
            &child_ws_path,
            primary_ws.repo_path(),
            &repo,
            &*default_working_copy_factory(),
            child_ws_name.clone(),
        )
        .map_err(|e| vcs_err("init secondary checkout workspace", e))?;

        let target_commit = repo_after_init
            .store()
            .get_commit(&bm_commit_id)
            .map_err(|e| vcs_err("load secondary bookmark commit", e))?;
        let mut tx = repo_after_init.start_transaction();
        let child_wc = tx
            .repo_mut()
            .check_out(child_ws_name.clone(), &target_commit)
            .map_err(|e| vcs_err("check out secondary bookmark commit", e))?;
        let final_repo = commit_tx(
            tx,
            "commit secondary workspace checkout",
            "checkout secondary workspace",
        )?;
        let child_wc = workspace_wc_commit(&final_repo, &child_ws_name).unwrap_or(child_wc);
        child_ws
            .check_out(final_repo.op_id().clone(), None, &child_wc)
            .map_err(|e| vcs_err("materialize secondary checkout workspace", e))?;
        symlink_repo_node_modules(repo_root, &child_ws_path)?;
    }

    Ok(VcsGuestReply::Unit)
}

pub(super) fn exec_vcs_op(repo_root: &Path, op: VcsGuestOp) -> VcsGuestReply {
    let op_label = match &op {
        VcsGuestOp::InitOrAttach { .. } => "init_or_attach",
        VcsGuestOp::TrackWorkspacePaths { .. } => "track_workspace_paths",
        VcsGuestOp::ListUntrackedWorkspaceFiles { .. } => "list_untracked_workspace_files",
        VcsGuestOp::RemoveWorkspaceFiles { .. } => "remove_workspace_files",
        VcsGuestOp::RestoreWorkspaceToCommit { .. } => "restore_active_workspace_to_commit",
        VcsGuestOp::TrackedTreeDigest { .. } => "tracked_tree_digest",
        VcsGuestOp::ChangedPathsVsBase { .. } => "changed_paths_vs_comparison_base",
        VcsGuestOp::ChangedPathsBetweenCommits { .. } => "changed_paths_between_commits",
        VcsGuestOp::ActorEffectiveCommit { .. } => "actor_effective_commit",
        VcsGuestOp::SealCheckpointCommit { .. } => "seal_checkpoint_commit",
        VcsGuestOp::RewindWorkspace { .. } => "rewind_workspace",
        VcsGuestOp::RewindToOp { .. } => "rewind_to_op",
        VcsGuestOp::SpawnChildWorkspace { .. } => "spawn_child_workspace",
        VcsGuestOp::CleanupChildWorkspace { .. } => "cleanup_child_workspace",
        VcsGuestOp::WriteActorSpillFile { .. } => "write_actor_spill_file",
        VcsGuestOp::RebaseChildrenOntoScaffold { .. } => "rebase_children_onto_updated_scaffold",
        VcsGuestOp::OctoMergeChildren { .. } => "octo_merge_children",
        VcsGuestOp::DiffBetweenCommitsFiltered { .. } => "diff_between_commits_filtered",
        VcsGuestOp::ExtractGitPatchAgainstBase { .. } => "extract_git_patch_against_base",
        VcsGuestOp::FinalizeToGitHead => "finalize_to_git_head",
        VcsGuestOp::CheckoutWorkspace { .. } => "checkout_workspace",
    };

    if let Err(detail) = super::standalone_vcs::ensure_guest_or_sandbox_vcs_ownership(repo_root) {
        return VcsGuestReply::Error {
            op: op_label.to_string(),
            detail,
        };
    }

    let res = match op {
        VcsGuestOp::InitOrAttach {
            bookmark,
            explicit_base_git_rev,
            root_slug,
        } => op_init_or_attach(
            repo_root,
            &bookmark,
            explicit_base_git_rev.as_deref(),
            &root_slug,
        ),
        VcsGuestOp::TrackWorkspacePaths { ws_dir, paths } => {
            op_track_workspace_paths(repo_root, &ws_dir, &paths)
        }
        VcsGuestOp::ListUntrackedWorkspaceFiles { ws_dir } => {
            op_list_untracked_workspace_files(repo_root, &ws_dir)
        }
        VcsGuestOp::RemoveWorkspaceFiles { ws_dir, paths } => {
            op_remove_workspace_files(repo_root, &ws_dir, &paths)
        }
        VcsGuestOp::RestoreWorkspaceToCommit { ws_dir, commit_id } => {
            op_restore_workspace_to_commit(repo_root, &ws_dir, &commit_id)
        }
        VcsGuestOp::TrackedTreeDigest {
            ws_dir,
            comparison_base_rev,
        } => op_tracked_tree_digest(repo_root, &ws_dir, &comparison_base_rev),
        VcsGuestOp::ChangedPathsVsBase {
            ws_dir,
            comparison_base_rev,
        } => op_changed_paths_vs_base(repo_root, &ws_dir, &comparison_base_rev),
        VcsGuestOp::ChangedPathsBetweenCommits { from_rev, to_rev } => {
            op_changed_paths_between_commits(repo_root, &from_rev, &to_rev)
        }
        VcsGuestOp::ActorEffectiveCommit { ws_dir } => op_actor_effective_commit(repo_root, &ws_dir),
        VcsGuestOp::SealCheckpointCommit {
            ws_dir,
            message,
            bookmark,
        } => op_seal_checkpoint_commit(repo_root, &ws_dir, &message, &bookmark),
        VcsGuestOp::RewindWorkspace {
            ws_dir,
            target_commit_id,
            bookmark,
        } => op_rewind_workspace(repo_root, &ws_dir, &target_commit_id, &bookmark),
        VcsGuestOp::RewindToOp { jj_op_id } => op_rewind_to_op(repo_root, &jj_op_id),
        VcsGuestOp::SpawnChildWorkspace {
            parent_dir,
            slug,
            bookmark,
            ws_abs_dir,
        } => op_spawn_child_workspace(repo_root, &parent_dir, &slug, &bookmark, &ws_abs_dir),
        VcsGuestOp::CleanupChildWorkspace {
            slug,
            bookmark,
            ws_dir,
            abandon_commit_id,
            delete_bookmark,
        } => op_cleanup_child_workspace(
            repo_root,
            &slug,
            &bookmark,
            &ws_dir,
            abandon_commit_id.as_deref(),
            delete_bookmark,
        ),
        VcsGuestOp::WriteActorSpillFile {
            slug,
            clean_filename,
            content,
        } => op_write_actor_spill_file(repo_root, &slug, &clean_filename, &content),
        VcsGuestOp::RebaseChildrenOntoScaffold {
            parent_commit,
            children,
        } => op_rebase_children_onto_scaffold(repo_root, &parent_commit, &children),
        VcsGuestOp::OctoMergeChildren {
            parent_dir,
            parent_bookmark,
            child_commits,
            message,
        } => op_octo_merge_children(
            repo_root,
            &parent_dir,
            &parent_bookmark,
            &child_commits,
            &message,
        ),
        VcsGuestOp::DiffBetweenCommitsFiltered {
            from_rev,
            to_rev,
            excluded_paths,
        } => op_diff_between_commits_filtered(repo_root, &from_rev, &to_rev, &excluded_paths),
        VcsGuestOp::ExtractGitPatchAgainstBase { base_git_rev } => {
            op_extract_git_patch_against_base(repo_root, &base_git_rev)
        }
        VcsGuestOp::FinalizeToGitHead => op_finalize_to_git_head(repo_root),
        VcsGuestOp::CheckoutWorkspace {
            actor_is_root,
            slug,
            bookmark,
            ws_abs_dir,
        } => op_checkout_workspace(repo_root, actor_is_root, &slug, &bookmark, &ws_abs_dir),
    };

    match res {
        Ok(reply) => reply,
        Err(detail) => VcsGuestReply::Error {
            op: op_label.to_string(),
            detail,
        },
    }
}
