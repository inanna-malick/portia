//! Standalone pure-Rust host & container VCS utilities (`gix` + `jj-lib` + `similar` + `tar` +
//! `flate2` + `walkdir`; `0` external `git`, `jj`, `tar`, or `/bin/sh` subprocesses).
//!
//! Shared between host-side `portia-exo` callers and static-musl `portia-exo-guest` one-shot CLI
//! subcommands (`preinit-reset`, `export-clean-patch`, `archive-replay`).

use super::exo_control_root_for_repo;
use crate::sandbox::TRACKED_GIT_EXCLUDE_PATTERNS;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use jj_lib::backend::TreeValue;
use jj_lib::commit::Commit as JjCommit;
use jj_lib::config::{ConfigLayer, ConfigSource, StackedConfig};
use jj_lib::gitignore::GitIgnoreFile;
use jj_lib::matchers::{EverythingMatcher, Matcher, NothingMatcher};
use jj_lib::merged_tree::MergedTree;
use jj_lib::object_id::ObjectId as _;
use jj_lib::op_walk;
use jj_lib::ref_name::WorkspaceName;
use jj_lib::repo::{ReadonlyRepo, Repo as _, StoreFactories};
use jj_lib::settings::UserSettings;
use jj_lib::working_copy::SnapshotOptions;
use jj_lib::workspace::{default_working_copy_factories, DefaultWorkspaceLoaderFactory, Workspace, WorkspaceLoaderFactory as _};
use pollster::FutureExt as _;
use portia_core::{ExportedWorkspacePatch, GitCommitSha, JjOpId, PatchExportOrigin};
use similar::TextDiff;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Write as _;
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use tokio::io::AsyncReadExt as _;

const MAX_PATCH_BLOB_BYTES: usize = 1024 * 1024;
const MAX_PACKFILE_ARCHIVE_BYTES: u64 = 512 * 1024 * 1024;
const SNAPSHOT_MAX_NEW_FILE_BYTES: u64 = 64 * 1024 * 1024;
const EXO_HEAD_TREE_TAR_REL: &str = ".jj/exo_head_tree.tar";

/// Exit code returned by `portia-exo-guest archive-replay` when `.jj` is absent (`exit 44`).
pub const EXIT_CODE_MISSING_JJ_DIR: u8 = 44;

type BaseTreeEntries = BTreeMap<String, (gix::ObjectId, bool)>;
type WorkspaceFileDeltas = BTreeMap<String, Option<(Vec<u8>, bool)>>;

fn open_local_gix_repo(workspace_root: &Path) -> Result<gix::Repository, String> {
    let opts = gix::open::Options::isolated()
        .strict_config(false)
        .config_overrides(["user.name=Exo", "user.email=exo@portia.local"]);
    let ts_repo = gix::ThreadSafeRepository::open_opts(workspace_root, opts)
        .or_else(|_| gix::ThreadSafeRepository::open(workspace_root))
        .map_err(|e| format!("gix open({}): {e}", workspace_root.display()))?;
    let mut repo = ts_repo.to_thread_local();
    let _ = repo.committer_or_set_generic_fallback();
    Ok(repo)
}

fn build_exo_jj_settings(repo_dir_opt: Option<&Path>) -> Result<UserSettings, String> {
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

fn load_local_jj_workspace(workspace_root: &Path) -> Result<Workspace, String> {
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

fn build_workspace_base_ignores(workspace_root: &Path) -> Arc<GitIgnoreFile> {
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

fn snapshot_and_export_local_jj(
    primary_repo_root: &Path,
    ws_dir: &Path,
) -> Result<Arc<ReadonlyRepo>, String> {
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
    let base_ignores = build_workspace_base_ignores(primary_repo_root);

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
                            if primary_repo_root.join(".git").exists() {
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

    if ws_dir == primary_repo_root && primary_repo_root.join(".git").exists() {
        let mut tx = repo.start_transaction();
        let _ = jj_lib::git::export_refs(tx.repo_mut());
        // Drop `tx` without committing a synthetic `"export git refs"` operation when the
        // working-copy tree is already clean so `.jj/repo/op_heads` stays pinned at the
        // exact `TrackedTreeDigest.jj_op_id` recorded by `JjSandbox`.
    }

    Ok(repo)
}

fn is_preserved_cache_dir_name(name: &str) -> bool {
    matches!(name, "node_modules" | ".venv" | "venv")
}

fn clean_untracked_preserving_gitignored(
    cur_dir: &Path,
    rel_prefix: &str,
    tracked_files: &BTreeSet<String>,
    tracked_ancestors: &BTreeSet<String>,
    parent_ignores: &Arc<GitIgnoreFile>,
) -> std::io::Result<()> {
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
        if rel_prefix.is_empty() && name == ".git" {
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

        if ft.is_dir() {
            if is_preserved_cache_dir_name(name) {
                continue;
            }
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
                    let _ = std::fs::remove_dir(&path);
                }
            } else if local_ignores.matches(&dir_rel_slash) {
                // Strictly preserve `.gitignore`d directories (`target/`, `*.egg-info/`, etc.).
                continue;
            } else {
                clean_untracked_preserving_gitignored(
                    &path,
                    &dir_rel_slash,
                    tracked_files,
                    tracked_ancestors,
                    &local_ignores,
                )?;
                if std::fs::read_dir(&path).is_ok_and(|mut it| it.next().is_none()) {
                    let _ = std::fs::remove_dir(&path);
                }
            }
        } else if !tracked_files.contains(&rel) && !local_ignores.matches(&rel) {
            let _ = std::fs::remove_file(&path);
        }
    }
    Ok(())
}

fn seed_tracked_git_exclude_patterns(git_dir: &Path) -> Result<(), String> {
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

/// Reset a Git workspace cleanly to `base_git_rev` (or cached `.git/info/exo_base_rev` / `HEAD` when
/// `None`) in pure Rust (`gix` + `jj_lib::gitignore`), preserving `.gitignore`d caches
/// (`target/`, `*.egg-info/`, `node_modules/`, `.venv/`), removing `.jj`, `.exo_workspaces`, and
/// `exo_control_root_for_repo(workspace_root)`, and seeding `.git/info/exo_base_rev` +
/// [`TRACKED_GIT_EXCLUDE_PATTERNS`] into `.git/info/exclude`.
pub fn preinit_reset_workspace(
    workspace_root: &Path,
    base_git_rev: Option<&str>,
) -> Result<GitCommitSha, String> {
    let ctl_root = exo_control_root_for_repo(workspace_root);
    for dir_to_rm in [
        workspace_root.join(".jj"),
        workspace_root.join(".exo_workspaces"),
        ctl_root,
    ] {
        if dir_to_rm.exists() {
            let _ = std::fs::remove_dir_all(&dir_to_rm);
        }
    }

    let repo = open_local_gix_repo(workspace_root)?;
    let git_dir = repo.git_dir().to_path_buf();
    let exo_base_file = git_dir.join("info/exo_base_rev");

    let explicit_clean = base_git_rev.map(str::trim).filter(|s| !s.is_empty());
    let cached_base = std::fs::read_to_string(&exo_base_file)
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());

    let target_oid = if let Some(exp) = explicit_clean {
        let spec = format!("{exp}^{{commit}}");
        repo.rev_parse_single(spec.as_str())
            .map_err(|e| format!("resolving base_git_rev {exp:?}: {e}"))?
            .detach()
    } else if let Some(ref cached) = cached_base {
        let spec = format!("{cached}^{{commit}}");
        match repo.rev_parse_single(spec.as_str()) {
            Ok(id) => id.detach(),
            Err(_) => repo
                .head_id()
                .map_err(|e| format!("resolving HEAD: {e}"))?
                .detach(),
        }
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
    for entry in index.entries() {
        if let Ok(rel_str) = std::str::from_utf8(entry.path(&index)) {
            tracked_files.insert(rel_str.to_owned());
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

    let root_ignores = GitIgnoreFile::empty()
        .chain_with_file("", git_dir.join("info/exclude"))
        .unwrap_or_else(|_| GitIgnoreFile::empty());
    clean_untracked_preserving_gitignored(
        workspace_root,
        "",
        &tracked_files,
        &tracked_ancestors,
        &root_ignores,
    )
    .map_err(|e| format!("cleaning untracked files: {e}"))?;

    let resolved_hex = target_oid.to_hex().to_string();
    let info_dir = git_dir.join("info");
    std::fs::create_dir_all(&info_dir)
        .map_err(|e| format!("creating {}: {e}", info_dir.display()))?;
    std::fs::write(&exo_base_file, format!("{resolved_hex}\n"))
        .map_err(|e| format!("writing exo_base_rev: {e}"))?;
    seed_tracked_git_exclude_patterns(&git_dir)?;

    GitCommitSha::try_new(resolved_hex).map_err(|e| e.to_string())
}

/// Pure-Rust belt-and-suspenders sanitizer stripping any `diff --git` file section that contains
/// binary hunks (`GIT binary patch`, `Binary files ... differ`, NUL bytes), exceeds `1 MiB`,
/// touches `.jj/` / `.exo_*` / `node_modules/` / `.venv/`, or introduces Git/Jujutsu conflict
/// markers (`<<<<<<<`, `%%%%%%% `, `>>>>>>>`).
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
    for line in section.lines().skip(1) {
        if line.starts_with("+++ ") || line.starts_with("--- ") {
            continue;
        }
        if let Some(body) = line.strip_prefix('+').or_else(|| line.strip_prefix(' ')) {
            if body.starts_with("<<<<<<<")
                || body.starts_with(">>>>>>>")
                || body.starts_with("%%%%%%% ")
            {
                return false;
            }
        }
    }
    true
}

fn is_always_excluded_vcs_or_env_path(rel: &str) -> bool {
    if rel.is_empty()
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
    {
        return true;
    }
    false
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

fn has_conflict_markers(text: &str) -> bool {
    text.lines().any(|line| {
        line.starts_with("<<<<<<<")
            || line.starts_with(">>>>>>>")
            || line.starts_with("%%%%%%% ")
    })
}

fn git_blob_oid_short7(bytes: &[u8]) -> String {
    match gix::objs::compute_hash(gix::hash::Kind::Sha1, gix::objs::Kind::Blob, bytes) {
        Ok(oid) => oid.to_hex_with_len(7).to_string(),
        Err(_) => "0000000".to_string(),
    }
}

fn read_base_tree_entries(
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
    let index = repo
        .index_from_tree(&tree_oid)
        .map_err(|e| format!("index_from_tree: {e}"))?;
    for entry in index.entries() {
        let is_file = entry.mode == gix::index::entry::Mode::FILE
            || entry.mode == gix::index::entry::Mode::FILE_EXECUTABLE;
        if !is_file {
            continue;
        }
        let Ok(rel) = std::str::from_utf8(entry.path(&index)) else {
            continue;
        };
        let exec = entry.mode == gix::index::entry::Mode::FILE_EXECUTABLE;
        out.insert(rel.to_owned(), (entry.id, exec));
    }
    Ok(out)
}

fn load_git_blob_bytes(repo: &gix::Repository, oid: gix::ObjectId) -> Result<Vec<u8>, String> {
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
        let (id, executable) = match tv {
            TreeValue::File {
                id,
                executable,
                copy_id: _,
            } => (id, *executable),
            TreeValue::Symlink(_) | TreeValue::Tree(_) | TreeValue::GitSubmodule(_) => continue,
        };
        let rel = repo_path.as_internal_file_string().to_owned();
        present_paths.insert(rel.clone());

        let in_base = base_entries.contains_key(&rel);
        if is_excluded_patch_rel_path(&rel, in_base) {
            continue;
        }

        let same_as_base = base_entries.get(&rel).is_some_and(|(base_oid, base_exec)| {
            *base_exec == executable && base_oid.as_bytes() == id.as_bytes()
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
        changes.insert(rel, Some((buf, executable)));
    }

    for base_rel in base_entries.keys() {
        if !present_paths.contains(base_rel) && !is_excluded_patch_rel_path(base_rel, true) {
            changes.insert(base_rel.clone(), None);
        }
    }

    Ok(changes)
}

fn collect_worktree_changes_vs_base(
    ws_abs: &Path,
    git_dir: &Path,
    base_entries: &BaseTreeEntries,
) -> Result<WorkspaceFileDeltas, String> {
    let mut changes: WorkspaceFileDeltas = BTreeMap::new();

    for (rel, (base_oid, base_exec)) in base_entries {
        if is_excluded_patch_rel_path(rel, true) {
            continue;
        }
        let disk_path = ws_abs.join(rel);
        let Ok(meta) = std::fs::symlink_metadata(&disk_path) else {
            changes.insert(rel.clone(), None);
            continue;
        };
        if !meta.file_type().is_file() {
            continue;
        }
        if usize::try_from(meta.len()).map_or(true, |len| len > MAX_PATCH_BLOB_BYTES) {
            continue;
        }
        let Ok(bytes) = std::fs::read(&disk_path) else {
            continue;
        };
        #[cfg(unix)]
        let disk_exec = {
            use std::os::unix::fs::PermissionsExt as _;
            (meta.permissions().mode() & 0o111) != 0
        };
        #[cfg(not(unix))]
        let disk_exec = *base_exec;

        let disk_oid =
            gix::objs::compute_hash(gix::hash::Kind::Sha1, gix::objs::Kind::Blob, &bytes).ok();
        if disk_oid == Some(*base_oid) && disk_exec == *base_exec {
            continue;
        }
        changes.insert(rel.clone(), Some((bytes, disk_exec)));
    }

    let root_ignores = GitIgnoreFile::empty()
        .chain_with_file("", git_dir.join("info/exclude"))
        .unwrap_or_else(|_| GitIgnoreFile::empty());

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
                continue;
            }
            if ft.is_dir() {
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
                let exec = {
                    use std::os::unix::fs::PermissionsExt as _;
                    (meta.permissions().mode() & 0o111) != 0
                };
                #[cfg(not(unix))]
                let exec = false;
                out.insert(rel, Some((bytes, exec)));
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

const fn format_mode_octal(exec: bool) -> &'static str {
    if exec {
        "100755"
    } else {
        "100644"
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
            (Some((old_oid, old_exec)), None) => {
                let Ok(old_bytes) = load_git_blob_bytes(git_repo, old_oid) else {
                    continue;
                };
                if old_bytes.contains(&0u8) {
                    continue;
                }
                let Ok(old_str) = std::str::from_utf8(&old_bytes) else {
                    continue;
                };
                let old_short = old_oid.to_hex_with_len(7).to_string();
                let mode_str = format_mode_octal(old_exec);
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
            (None, Some((new_bytes, new_exec))) => {
                if new_bytes.len() > MAX_PATCH_BLOB_BYTES || new_bytes.contains(&0u8) {
                    continue;
                }
                let Ok(new_str) = std::str::from_utf8(new_bytes) else {
                    continue;
                };
                if has_conflict_markers(new_str) {
                    continue;
                }
                let new_short = git_blob_oid_short7(new_bytes);
                let mode_str = format_mode_octal(*new_exec);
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
            (Some((old_oid, old_exec)), Some((new_bytes, new_exec))) => {
                if new_bytes.len() > MAX_PATCH_BLOB_BYTES || new_bytes.contains(&0u8) {
                    continue;
                }
                let Ok(new_str) = std::str::from_utf8(new_bytes) else {
                    continue;
                };
                let Ok(old_bytes) = load_git_blob_bytes(git_repo, old_oid) else {
                    continue;
                };
                if old_bytes.contains(&0u8) {
                    continue;
                }
                let Ok(old_str) = std::str::from_utf8(&old_bytes) else {
                    continue;
                };
                if !has_conflict_markers(old_str) && has_conflict_markers(new_str) {
                    continue;
                }
                if old_bytes == *new_bytes && old_exec == *new_exec {
                    continue;
                }

                let old_short = old_oid.to_hex_with_len(7).to_string();
                let new_short = git_blob_oid_short7(new_bytes);
                patch.push_str(&format!("diff --git a/{rel} b/{rel}\n"));
                if old_exec != *new_exec {
                    patch.push_str(&format!("old mode {}\n", format_mode_octal(old_exec)));
                    patch.push_str(&format!("new mode {}\n", format_mode_octal(*new_exec)));
                    if old_bytes != *new_bytes {
                        patch.push_str(&format!("index {old_short}..{new_short}\n"));
                    }
                } else {
                    patch.push_str(&format!(
                        "index {old_short}..{new_short} {}\n",
                        format_mode_octal(old_exec)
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
/// 3. Unmerged child workspaces in `/tmp/exo_ctl/<hash16>/ws/*`, `.exo_workspaces/*`, or secondary
///    `jj` workspace views (`PatchExportOrigin::UnmergedChildSalvage { child_count }`) when root is clean.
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
    if let Some(jj_deltas) =
        try_extract_jj_workspace_changes(workspace_root, workspace_root, &base_entries)
    {
        let jj_patch = render_no_renames_unified_patch(&git_repo, &base_entries, &jj_deltas);
        if !jj_patch.is_empty() {
            return Ok(ExportedWorkspacePatch {
                unified_diff: jj_patch,
                origin: PatchExportOrigin::FinalizedRootCommit,
            });
        }
    }

    let wt_deltas = collect_worktree_changes_vs_base(workspace_root, &git_dir, &base_entries)?;
    let wt_patch = render_no_renames_unified_patch(&git_repo, &base_entries, &wt_deltas);
    if !wt_patch.is_empty() {
        return Ok(ExportedWorkspacePatch {
            unified_diff: wt_patch,
            origin: PatchExportOrigin::WorkingTreeFallback,
        });
    }

    // Root diff is empty: salvage non-conflicting unmerged child workspaces from
    // `.exo_workspaces/*`, `/tmp/exo_ctl/<hash16>/ws/*`, and any registered secondary `jj` views.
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

    let mut salvaged_changes: WorkspaceFileDeltas = BTreeMap::new();
    let mut contributing_children = 0usize;
    let mut processed_jj_ws_names: BTreeSet<String> = BTreeSet::new();

    for child_ws in &child_dirs {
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
        if child_delta.is_empty() {
            continue;
        }
        let conflict_with_prior = child_delta.iter().any(|(path, val)| {
            salvaged_changes
                .get(path)
                .is_some_and(|existing| existing != val)
        });
        if !conflict_with_prior {
            for (k, v) in child_delta {
                salvaged_changes.insert(k, v);
            }
            contributing_children += 1;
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

                for (_ws_name, cid) in sec_entries {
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
                    if child_delta.is_empty() {
                        continue;
                    }
                    let conflict_with_prior = child_delta.iter().any(|(path, val)| {
                        salvaged_changes
                            .get(path)
                            .is_some_and(|existing| existing != val)
                    });
                    if !conflict_with_prior {
                        for (k, v) in child_delta {
                            salvaged_changes.insert(k, v);
                        }
                        contributing_children += 1;
                    }
                }
            }
        }
    }

    if !salvaged_changes.is_empty() && contributing_children > 0 {
        let salvaged_patch =
            render_no_renames_unified_patch(&git_repo, &base_entries, &salvaged_changes);
        if !salvaged_patch.is_empty() {
            return Ok(ExportedWorkspacePatch {
                unified_diff: salvaged_patch,
                origin: PatchExportOrigin::UnmergedChildSalvage {
                    child_count: contributing_children,
                },
            });
        }
    }

    Ok(ExportedWorkspacePatch {
        unified_diff: Vec::new(),
        origin: if has_root_jj {
            PatchExportOrigin::FinalizedRootCommit
        } else {
            PatchExportOrigin::WorkingTreeFallback
        },
    })
}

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
                TreeValue::Tree(_) | TreeValue::GitSubmodule(_) => {}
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

fn validate_link_target_stays_within_root(
    link_target: &Path,
    entry_parent_depth: usize,
) -> Result<(), String> {
    if link_target.is_absolute() {
        return Err(format!(
            "unsafe absolute link target {link_target:?} in replay archive"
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
                        "unsafe escaping symlink target {link_target:?} in replay archive"
                    ));
                };
                depth = next_depth;
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(format!(
                    "unsafe rooted link target {link_target:?} in replay archive"
                ));
            }
        }
    }
    Ok(())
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
            validate_link_target_stays_within_root(&link_name, parent_depth)?;
        }
    }

    if !has_jj {
        return Err("replay archive does not contain `.jj/`".to_string());
    }
    Ok(())
}

/// Extract `archive_tar_gz` into `dest_workspace` (rejecting `..`, absolute paths, and escaping
/// symlinks) and materialize the archived `jj` `head_op_id` `@` working copy on disk.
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

    std::fs::create_dir_all(dest_workspace)
        .map_err(|e| format!("create_dir_all({}): {e}", dest_workspace.display()))?;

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
                .unpack_in(dest_workspace)
                .map_err(|e| format!("tar unpack_in failed: {e}"))?;
        }
    }

    let op_heads_dir = dest_workspace.join(".jj/repo/op_heads/heads");
    let explicit_head_op = std::fs::read_dir(&op_heads_dir)
        .ok()
        .and_then(|mut it| it.find_map(Result::ok))
        .and_then(|e| e.file_name().into_string().ok())
        .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_hexdigit()));

    let mut ws = load_local_jj_workspace(dest_workspace)?;
    let op_selector = explicit_head_op.as_deref().unwrap_or("@");
    let target_op = op_walk::resolve_op_for_load(ws.repo_loader(), op_selector)
        .map_err(|e| format!("resolving archived op {op_selector:?}: {e}"))?;
    let repo = ws
        .repo_loader()
        .load_at(&target_op)
        .map_err(|e| format!("loading repo at archived op: {e}"))?;

    if dest_workspace.join(".git").exists() {
        let mut tx = repo.start_transaction();
        let _ = jj_lib::git::export_refs(tx.repo_mut());
        // Drop `tx` without committing a new op so `op_heads` stays pinned at `target_op`.
    }

    let fallback_tar_path = dest_workspace.join(EXO_HEAD_TREE_TAR_REL);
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
                            validate_link_target_stays_within_root(&link_name, parent_depth)?;
                        }
                        ent.unpack_in(dest_workspace)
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

    Ok(())
}

/// Restore a local `.jj` workspace to `op_id` (full hex or prefix) and check out its `@` commit on disk.
pub fn restore_local_jj_op_and_checkout(
    workspace_root: &Path,
    op_id: &JjOpId,
) -> Result<(), String> {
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
            match preinit_reset_workspace(&ws_root, base_rev.as_deref()) {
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
