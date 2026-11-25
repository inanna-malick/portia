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

/// Sentinel filename stamped at the root of every disposable sandbox workspace (`S-1`).
pub const EXO_SANDBOX_SENTINEL_FILENAME: &str = ".exo_sandbox_sentinel";

const EXO_SANDBOX_SENTINEL_BODY: &[u8] = b"portia-exo-disposable-sandbox-v1\n";

/// Explicit local flight workspace origin (`S-1`): separates an operator's read-only source
/// checkout (`SourceRepoToClone`, cloned into `<run_dir>/workspace`) from an already-isolated
/// disposable sandbox (`ExistingSandbox`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FlightWorkspaceSource {
    SourceRepoToClone(PathBuf),
    ExistingSandbox(DisposableSandboxDir),
}

/// Witness-carrying path to an isolated disposable workspace directory (`|Type| == |ValidStates|`, `S-1`).
///
/// Constructible strictly from:
/// 1. Cloning/copying a [`FlightWorkspaceSource`] into `<run_dir>/workspace` and stamping
///    [`.exo_sandbox_sentinel`](EXO_SANDBOX_SENTINEL_FILENAME) ([`Self::from_flight_workspace_source`] /
///    [`Self::clone_from_source_repo`]),
/// 2. Opening an existing sandbox directory already bearing `.exo_sandbox_sentinel` ([`Self::open_existing`])
///    or container `/app` via [`Self::for_container_guest`], or
/// 3. A live [`tempfile::TempDir`] in tests ([`Self::from_tempdir`] / [`Self::in_tempdir`]).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DisposableSandboxDir(PathBuf);

fn stamp_sandbox_sentinel(dir: &Path) -> std::io::Result<()> {
    std::fs::write(dir.join(EXO_SANDBOX_SENTINEL_FILENAME), EXO_SANDBOX_SENTINEL_BODY)
}

fn copy_dir_excluding_subtree_and_exo_meta(
    src: &Path,
    dst: &Path,
    skip_canon: Option<&Path>,
    at_root: bool,
) -> std::io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry_res in std::fs::read_dir(src)? {
        let entry = entry_res?;
        let name_os = entry.file_name();
        if let Some(name) = name_os.to_str() {
            if at_root
                && matches!(
                    name,
                    ".jj" | ".exo_workspaces" | EXO_SANDBOX_SENTINEL_FILENAME
                )
            {
                continue;
            }
        }
        let src_path = entry.path();
        if let Some(skip) = skip_canon {
            if src_path.canonicalize().ok().as_deref() == Some(skip) {
                continue;
            }
        }
        let file_type = entry.file_type()?;
        let dst_path = dst.join(&name_os);

        if file_type.is_symlink() {
            let link_target = std::fs::read_link(&src_path)?;
            if let Ok(existing_meta) = std::fs::symlink_metadata(&dst_path) {
                if existing_meta.file_type().is_dir() {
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
                    copy_dir_excluding_subtree_and_exo_meta(&src_path, &dst_path, skip_canon, false)?;
                } else if src_path.is_file() {
                    std::fs::copy(&src_path, &dst_path)?;
                }
            }
        } else if file_type.is_dir() {
            copy_dir_excluding_subtree_and_exo_meta(&src_path, &dst_path, skip_canon, false)?;
        } else if file_type.is_file() {
            std::fs::copy(&src_path, &dst_path)?;
        }
    }
    Ok(())
}

impl DisposableSandboxDir {
    /// Clone/copy `source_repo` into `dest_sandbox_dir`, leaving `source_repo` `100%` read-only
    /// untouched, clearing any inherited `.git/info/exo_base_rev`, and stamping `.exo_sandbox_sentinel`.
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
        std::fs::create_dir_all(dest_sandbox_dir).map_err(|e| {
            format!(
                "creating disposable sandbox directory {}: {e}",
                dest_sandbox_dir.display()
            )
        })?;
        let dst_canon = dest_sandbox_dir.canonicalize().map_err(|e| {
            format!(
                "canonicalizing disposable sandbox directory {}: {e}",
                dest_sandbox_dir.display()
            )
        })?;
        if dst_canon == src_canon {
            return Err(format!(
                "refusing to materialize disposable sandbox onto source repository {} in place",
                src_canon.display()
            ));
        }
        if src_canon.starts_with(&dst_canon) {
            return Err(format!(
                "refusing to materialize disposable sandbox at ancestor {} of source repository {}",
                dst_canon.display(),
                src_canon.display()
            ));
        }

        let skip_canon = dst_canon.starts_with(&src_canon).then_some(dst_canon.as_path());
        copy_dir_excluding_subtree_and_exo_meta(&src_canon, &dst_canon, skip_canon, true).map_err(
            |e| {
                format!(
                    "cloning source workspace {} into {}: {e}",
                    src_canon.display(),
                    dst_canon.display()
                )
            },
        )?;

        // Never inherit a stale `.git/info/exo_base_rev` from the source checkout so fresh clones
        // anchor cleanly to the cloned `HEAD` when no explicit `base_git_rev` is provided.
        if let Ok(repo) = open_local_gix_repo(&dst_canon) {
            let inherited_base = repo.git_dir().join("info/exo_base_rev");
            if inherited_base.exists() {
                let _ = std::fs::remove_file(inherited_base);
            }
        }

        stamp_sandbox_sentinel(&dst_canon).map_err(|e| {
            format!(
                "stamping {EXO_SANDBOX_SENTINEL_FILENAME} in {}: {e}",
                dst_canon.display()
            )
        })?;
        Ok(Self(dst_canon))
    }

    /// Materialize a [`DisposableSandboxDir`] inside `dest_sandbox_dir` from a [`FlightWorkspaceSource`].
    pub fn from_flight_workspace_source(
        source: &FlightWorkspaceSource,
        dest_sandbox_dir: &Path,
    ) -> Result<Self, String> {
        match source {
            FlightWorkspaceSource::SourceRepoToClone(src) => {
                Self::clone_from_source_repo(src, dest_sandbox_dir)
            }
            FlightWorkspaceSource::ExistingSandbox(existing) => {
                let same_dir = dest_sandbox_dir == existing.as_path()
                    || dest_sandbox_dir.canonicalize().ok().as_deref() == Some(existing.as_path());
                if same_dir {
                    stamp_sandbox_sentinel(existing.as_path()).map_err(|e| {
                        format!(
                            "refreshing {EXO_SANDBOX_SENTINEL_FILENAME} in {}: {e}",
                            existing.as_path().display()
                        )
                    })?;
                    Ok(existing.clone())
                } else {
                    Self::clone_from_source_repo(existing.as_path(), dest_sandbox_dir)
                }
            }
        }
    }

    /// Attach to an existing disposable sandbox directory that already carries `.exo_sandbox_sentinel`.
    pub fn open_existing(sandbox_dir: impl AsRef<Path>) -> Result<Self, String> {
        let raw = sandbox_dir.as_ref();
        if !raw.is_dir() {
            return Err(format!(
                "disposable sandbox directory {} does not exist",
                raw.display()
            ));
        }
        let sentinel = raw.join(EXO_SANDBOX_SENTINEL_FILENAME);
        if !sentinel.is_file() {
            return Err(format!(
                "refusing to open {} as DisposableSandboxDir: missing `{EXO_SANDBOX_SENTINEL_FILENAME}` (pass operator repos via FlightWorkspaceSource::SourceRepoToClone so they are cloned into <run_dir>/workspace)",
                raw.display()
            ));
        }
        let canon = raw.canonicalize().unwrap_or_else(|_| raw.to_path_buf());
        Ok(Self(canon))
    }

    /// Explicit container-guest constructor accepting either container `/app` or an already-stamped
    /// disposable sandbox directory (`portia-exo-guest preinit-reset`).
    pub fn for_container_guest(workdir: impl AsRef<Path>) -> Result<Self, String> {
        let raw = workdir.as_ref();
        if raw.join(EXO_SANDBOX_SENTINEL_FILENAME).is_file() {
            return Self::open_existing(raw);
        }
        let canon = raw.canonicalize().unwrap_or_else(|_| raw.to_path_buf());
        if raw == Path::new("/app") || canon == Path::new("/app") {
            if !canon.is_dir() {
                return Err(format!(
                    "container workspace {} is not a directory",
                    canon.display()
                ));
            }
            let _ = stamp_sandbox_sentinel(&canon);
            return Ok(Self(canon));
        }
        Err(format!(
            "refusing container-guest reset outside `/app` without `{EXO_SANDBOX_SENTINEL_FILENAME}`: {}",
            raw.display()
        ))
    }

    /// Construct a [`DisposableSandboxDir`] at the root of a live [`tempfile::TempDir`] in tests.
    pub fn from_tempdir(temp_dir: &tempfile::TempDir) -> std::io::Result<Self> {
        Self::in_tempdir(temp_dir, temp_dir.path())
    }

    /// Construct a [`DisposableSandboxDir`] at `candidate` strictly inside `temp_dir` in tests.
    pub fn in_tempdir(
        temp_dir: &tempfile::TempDir,
        candidate: impl AsRef<Path>,
    ) -> std::io::Result<Self> {
        let cand_ref = candidate.as_ref();
        std::fs::create_dir_all(cand_ref)?;
        let tmp_canon = temp_dir.path().canonicalize()?;
        let cand_canon = cand_ref.canonicalize()?;
        if !cand_canon.starts_with(&tmp_canon) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "sandbox candidate {} escapes TempDir {}",
                    cand_canon.display(),
                    tmp_canon.display()
                ),
            ));
        }
        stamp_sandbox_sentinel(&cand_canon)?;
        Ok(Self(cand_canon))
    }

    #[inline]
    #[must_use]
    pub fn as_path(&self) -> &Path {
        &self.0
    }

    #[inline]
    #[must_use]
    pub fn into_path_buf(self) -> PathBuf {
        self.0
    }
}

impl AsRef<Path> for DisposableSandboxDir {
    #[inline]
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GitEntryMode {
    RegularFile,
    ExecutableFile,
    Symlink,
}

impl GitEntryMode {
    const fn as_octal_str(self) -> &'static str {
        match self {
            Self::RegularFile => "100644",
            Self::ExecutableFile => "100755",
            Self::Symlink => "120000",
        }
    }

    const fn is_symlink(self) -> bool {
        matches!(self, Self::Symlink)
    }
}

type BaseTreeEntries = BTreeMap<String, (gix::ObjectId, GitEntryMode)>;
type WorkspaceFileDeltas = BTreeMap<String, Option<(Vec<u8>, GitEntryMode)>>;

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
                if existing_meta.file_type().is_dir() {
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

fn open_local_gix_repo(workspace_root: &Path) -> Result<gix::Repository, String> {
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

fn ensure_path_user_writable_no_follow(path: &Path) {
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

fn make_tree_user_writable_no_follow(path: &Path) {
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

fn remove_path_or_dir_writable(path: &Path) -> std::io::Result<()> {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(err),
    };
    if let Some(parent) = path.parent() {
        ensure_path_user_writable_no_follow(parent);
    }
    if meta.file_type().is_dir() {
        make_tree_user_writable_no_follow(path);
        std::fs::remove_dir_all(path)
    } else {
        ensure_path_user_writable_no_follow(path);
        std::fs::remove_file(path)
    }
}

fn clean_untracked_preserving_gitignored(
    cur_dir: &Path,
    rel_prefix: &str,
    tracked_files: &BTreeSet<String>,
    tracked_ancestors: &BTreeSet<String>,
    parent_ignores: &Arc<GitIgnoreFile>,
) -> std::io::Result<()> {
    ensure_path_user_writable_no_follow(cur_dir);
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
        if rel_prefix.is_empty() && (name == ".git" || name == EXO_SANDBOX_SENTINEL_FILENAME) {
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

        // Preserve both directory and symlinked `.venv`, `venv`, and `node_modules` caches
        // (`symlink_metadata` reports `is_symlink() == true` and `is_dir() == false` for `/app/.venv -> /opt/venv`!).
        if !tracked_files.contains(&rel) && is_preserved_cache_dir_name(name) {
            continue;
        }

        if ft.is_symlink() {
            if tracked_files.contains(&rel) {
                continue;
            }
            let dir_rel_slash = format!("{rel}/");
            if local_ignores.matches(&rel) || local_ignores.matches(&dir_rel_slash) {
                continue;
            }
            ensure_path_user_writable_no_follow(cur_dir);
            let _ = std::fs::remove_file(&path);
        } else if ft.is_dir() {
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
                    ensure_path_user_writable_no_follow(cur_dir);
                    let _ = std::fs::remove_dir(&path);
                }
            } else if local_ignores.matches(&dir_rel_slash) {
                // Strictly preserve `.gitignore`d directories (`target/`, `*.egg-info/`, etc.).
                continue;
            } else {
                ensure_path_user_writable_no_follow(&path);
                clean_untracked_preserving_gitignored(
                    &path,
                    &dir_rel_slash,
                    tracked_files,
                    tracked_ancestors,
                    &local_ignores,
                )?;
                if std::fs::read_dir(&path).is_ok_and(|mut it| it.next().is_none()) {
                    ensure_path_user_writable_no_follow(cur_dir);
                    let _ = std::fs::remove_dir(&path);
                }
            }
        } else if !tracked_files.contains(&rel) && !local_ignores.matches(&rel) {
            ensure_path_user_writable_no_follow(cur_dir);
            ensure_path_user_writable_no_follow(&path);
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

/// Reset a disposable Git sandbox cleanly to `base_git_rev` (or `HEAD` when `None`, never rewinding
/// newer commits to a stale `.git/info/exo_base_rev`!) in pure Rust (`gix` + `jj_lib::gitignore`),
/// preserving `.gitignore`d caches (`target/`, `*.egg-info/`, `node_modules/`, `.venv/`, including
/// symlinked `.venv`/`node_modules`), failing closed if `.jj` removal fails, and seeding
/// `.git/info/exo_base_rev` + [`TRACKED_GIT_EXCLUDE_PATTERNS`] into `.git/info/exclude`.
pub fn preinit_reset_workspace(
    sandbox: &DisposableSandboxDir,
    base_git_rev: Option<&str>,
) -> Result<GitCommitSha, String> {
    let workspace_root = sandbox.as_path();
    let jj_dir = workspace_root.join(".jj");
    if std::fs::symlink_metadata(&jj_dir).is_ok() {
        remove_path_or_dir_writable(&jj_dir)
            .map_err(|e| format!("removing stale .jj at {}: {e}", jj_dir.display()))?;
        if std::fs::symlink_metadata(&jj_dir).is_ok() {
            return Err(format!(
                "stale .jj at {} still exists after removal attempt",
                jj_dir.display()
            ));
        }
    }

    let exo_ws_dir = workspace_root.join(".exo_workspaces");
    if std::fs::symlink_metadata(&exo_ws_dir).is_ok() {
        remove_path_or_dir_writable(&exo_ws_dir).map_err(|e| {
            format!(
                "removing stale .exo_workspaces at {}: {e}",
                exo_ws_dir.display()
            )
        })?;
    }

    let ctl_root = exo_control_root_for_repo(workspace_root);
    if std::fs::symlink_metadata(&ctl_root).is_ok() {
        let _ = remove_path_or_dir_writable(&ctl_root);
    }

    let repo = open_local_gix_repo(workspace_root)?;
    let git_dir = repo.git_dir().to_path_buf();
    let exo_base_file = git_dir.join("info/exo_base_rev");

    let explicit_clean = base_git_rev.map(str::trim).filter(|s| !s.is_empty());

    let target_oid = if let Some(exp) = explicit_clean {
        let spec = format!("{exp}^{{commit}}");
        repo.rev_parse_single(spec.as_str())
            .map_err(|e| format!("resolving base_git_rev {exp:?}: {e}"))?
            .detach()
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

    let base_entries = read_base_tree_entries(&repo, target_oid)?;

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
    for rel_str in base_entries.keys() {
        tracked_files.insert(rel_str.clone());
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

    // Pre-clean any type-mismatched paths (`file <-> symlink` or `dir <-> file/symlink`) and
    // restore write permission on read-only tracked files so `gix` checkout never writes through a
    // stale symlink or fails on `0444` files.
    for (rel, (_oid, base_mode)) in &base_entries {
        let disk_path = workspace_root.join(rel);
        if let Ok(meta) = std::fs::symlink_metadata(&disk_path) {
            let ft = meta.file_type();
            if base_mode.is_symlink() {
                if !ft.is_symlink() {
                    let _ = remove_path_or_dir_writable(&disk_path);
                }
            } else if !ft.is_file() {
                let _ = remove_path_or_dir_writable(&disk_path);
            } else {
                ensure_path_user_writable_no_follow(&disk_path);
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

    // Explicitly verify/materialize tracked `120000` symlinks even if `core.symlinks = false` was set.
    #[cfg(unix)]
    for (rel, (oid, base_mode)) in &base_entries {
        if !base_mode.is_symlink() {
            continue;
        }
        let target_bytes = load_git_blob_bytes(&repo, *oid)?;
        let Ok(target_str) = std::str::from_utf8(&target_bytes) else {
            continue;
        };
        let disk_path = workspace_root.join(rel);
        let already_matches = std::fs::symlink_metadata(&disk_path)
            .is_ok_and(|m| m.file_type().is_symlink())
            && std::fs::read_link(&disk_path).is_ok_and(|cur| cur == Path::new(target_str));
        if !already_matches {
            let _ = remove_path_or_dir_writable(&disk_path);
            if let Some(parent) = disk_path.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("creating parent {}: {e}", parent.display()))?;
            }
            std::os::unix::fs::symlink(target_str, &disk_path)
                .map_err(|e| format!("restoring symlink {}: {e}", disk_path.display()))?;
        }
    }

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

    let resolved_hex = target_oid.to_hex().to_string();
    let info_dir = git_dir.join("info");
    std::fs::create_dir_all(&info_dir)
        .map_err(|e| format!("creating {}: {e}", info_dir.display()))?;
    std::fs::write(&exo_base_file, format!("{resolved_hex}\n"))
        .map_err(|e| format!("writing exo_base_rev: {e}"))?;
    seed_tracked_git_exclude_patterns(&git_dir)?;

    let root_ignores = build_workspace_base_ignores(workspace_root);
    clean_untracked_preserving_gitignored(
        workspace_root,
        "",
        &tracked_files,
        &tracked_ancestors,
        &root_ignores,
    )
    .map_err(|e| format!("cleaning untracked files: {e}"))?;
    stamp_sandbox_sentinel(workspace_root)
        .map_err(|e| format!("stamping {EXO_SANDBOX_SENTINEL_FILENAME}: {e}"))?;

    GitCommitSha::try_new(resolved_hex).map_err(|e| e.to_string())
}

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
    walk_gix_tree_entries(repo, tree_oid, "", &mut out)?;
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
            // Tracked file/symlink replaced by a directory: record deletion of tracked entry at `rel`.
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

    let op_heads_dir = dest_workspace.join(".jj/repo/op_heads/heads");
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
                .unpack_in(dest_workspace)
                .map_err(|e| format!("tar unpack_in failed: {e}"))?;
        }
    }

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
        if dest_workspace.join(".git").exists() {
            let snap_opts = SnapshotOptions {
                base_ignores: build_workspace_base_ignores(dest_workspace),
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

    stamp_sandbox_sentinel(dest_workspace)
        .map_err(|e| format!("stamping {EXO_SANDBOX_SENTINEL_FILENAME} in {}: {e}", dest_workspace.display()))?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sandbox::{InProcessGuestPort, JjSandbox};
    use crate::types::{ActorId, OwnedPathSet, WorkspaceLease, WorkspaceRelPath};
    use std::process::Command;

    fn git_cmd(repo: &Path, args: &[&str]) -> String {
        let out = Command::new("git")
            .args(args)
            .current_dir(repo)
            .env("GIT_AUTHOR_NAME", "Test")
            .env("GIT_AUTHOR_EMAIL", "test@portia.local")
            .env("GIT_COMMITTER_NAME", "Test")
            .env("GIT_COMMITTER_EMAIL", "test@portia.local")
            .output()
            .expect("git command");
        assert!(
            out.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    }

    #[test]
    fn sanitize_unified_git_patch_allows_rst_context_underline_and_rejects_added_conflict_markers()
    {
        // [control]: surrounding `' '` context lines contain RST `=======` underline and fixture
        // conflict markers, while added `+` lines are clean code.
        let control_patch = concat!(
            "diff --git a/docs/api.py b/docs/api.py\n",
            "index 1111111..2222222 100644\n",
            "--- a/docs/api.py\n",
            "+++ b/docs/api.py\n",
            "@@ -1,6 +1,7 @@\n",
            " def compute():\n",
            "     \"\"\"Summary\n",
            " =======\n",
            " <<<<<<< fixture_in_context\n",
            "     \"\"\"\n",
            "-    return 1\n",
            "+    return 2\n",
        );
        let kept = sanitize_unified_git_patch(control_patch.as_bytes());
        assert_eq!(String::from_utf8_lossy(&kept), control_patch);

        // [witness]: newly added `+` hunk lines introducing `<<<<<<< `, `=======`, or `>>>>>>> `
        // conflict markers are rejected.
        for bad_added_line in ["+<<<<<<< HEAD\n", "+=======\n", "+>>>>>>> branch\n"] {
            let witness_patch = format!(
                concat!(
                    "diff --git a/src/lib.rs b/src/lib.rs\n",
                    "index 1111111..2222222 100644\n",
                    "--- a/src/lib.rs\n",
                    "+++ b/src/lib.rs\n",
                    "@@ -1,2 +1,3 @@\n",
                    " pub fn ok() {{}}\n",
                    "{}"
                ),
                bad_added_line
            );
            assert!(
                sanitize_unified_git_patch(witness_patch.as_bytes()).is_empty(),
                "expected added conflict marker {bad_added_line:?} to be rejected"
            );
        }
    }

    #[tokio::test]
    async fn disjoint_child_salvages_onto_nonempty_root_scaffold_and_skips_conflicts() {
        let tmp = tempfile::tempdir().unwrap();
        let repo = tmp.path().join("repo");
        std::fs::create_dir_all(repo.join("src")).unwrap();
        git_cmd(&repo, &["init", "-b", "main"]);
        std::fs::write(repo.join("src/a.rs"), "pub fn a() -> i32 { 1 }\n").unwrap();
        std::fs::write(repo.join("src/b.rs"), "pub fn b() -> i32 { 2 }\n").unwrap();
        std::fs::write(repo.join("src/c.rs"), "pub fn c() -> i32 { 3 }\n").unwrap();
        git_cmd(&repo, &["add", "."]);
        git_cmd(&repo, &["commit", "-m", "base"]);
        let base_sha = git_cmd(&repo, &["rev-parse", "HEAD"]);
        let repo_sb = DisposableSandboxDir::in_tempdir(&tmp, &repo).unwrap();
        preinit_reset_workspace(&repo_sb, Some(&base_sha)).unwrap();

        let mut sb = JjSandbox::init_or_attach_with_base(
            InProcessGuestPort::new(repo_sb),
            WorkspaceLease::default(),
            Some(&base_sha),
        )
        .await
        .unwrap();

        // Root applies `@scaffold` edit on `src/a.rs` (`root_has_diff == true`!) before spawning children:
        std::fs::write(repo.join("src/a.rs"), "pub fn a() -> i32 { 10 }\n").unwrap();
        let _ = sb
            .seal_checkpoint(
                crate::types::TurnId(0),
                "@scaffold a.rs",
                &crate::types::NonEmptyVec::singleton("true".to_string()),
            )
            .await
            .unwrap();

        let child_b = ActorId::new("impl/b").unwrap();
        let spawned_b = sb
            .spawn_child_workspace(
                &ActorId::root(),
                &child_b,
                WorkspaceLease {
                    actor_id: child_b.clone(),
                    owned_paths: OwnedPathSet::Prefixes(BTreeSet::from([
                        WorkspaceRelPath::new("src/b.rs").unwrap(),
                    ])),
                    read_only: false,
                },
            )
            .await
            .unwrap();

        let child_c = ActorId::new("impl/c").unwrap();
        let spawned_c = sb
            .spawn_child_workspace(
                &ActorId::root(),
                &child_c,
                WorkspaceLease {
                    actor_id: child_c.clone(),
                    owned_paths: OwnedPathSet::Unrestricted,
                    read_only: false,
                },
            )
            .await
            .unwrap();

        // `child_b` edits disjoint `src/b.rs`; `child_c` edits disjoint `src/c.rs` AND conflicting `src/a.rs`:
        std::fs::write(
            Path::new(&spawned_b.workspace_rel_dir).join("src/b.rs"),
            "pub fn b() -> i32 { 20 }\n",
        )
        .unwrap();
        std::fs::write(
            Path::new(&spawned_c.workspace_rel_dir).join("src/c.rs"),
            "pub fn c() -> i32 { 30 }\n",
        )
        .unwrap();
        std::fs::write(
            Path::new(&spawned_c.workspace_rel_dir).join("src/a.rs"),
            "pub fn a() -> i32 { 999 }\n",
        )
        .unwrap();

        sb.select_actor(&ActorId::root()).unwrap();
        let finalized_head = sb.finalize_to_git_head().await.unwrap();
        assert_ne!(finalized_head, base_sha);

        let exported = export_clean_workspace_patch(&repo, Some(&base_sha)).unwrap();
        assert_eq!(
            exported.origin,
            PatchExportOrigin::UnmergedChildSalvage { child_count: 2 }
        );
        let diff_str = String::from_utf8(exported.unified_diff.clone()).unwrap();
        assert!(diff_str.contains("+pub fn a() -> i32 { 10 }"));
        assert!(!diff_str.contains("999"), "conflicting child edit on root-modified src/a.rs must be skipped");
        assert!(diff_str.contains("+pub fn b() -> i32 { 20 }"));
        assert!(diff_str.contains("+pub fn c() -> i32 { 30 }"));

        // Verify exported patch applies cleanly to a fresh `base_sha` checkout:
        let verify_dir = tmp.path().join("verify_apply");
        copy_dir_recursive_preserving_symlinks(&repo, &verify_dir).unwrap();
        let verify_sb = DisposableSandboxDir::in_tempdir(&tmp, &verify_dir).unwrap();
        preinit_reset_workspace(&verify_sb, Some(&base_sha)).unwrap();
        let patch_path = tmp.path().join("salvaged.patch");
        std::fs::write(&patch_path, &exported.unified_diff).unwrap();
        git_cmd(&verify_dir, &["apply", patch_path.to_str().unwrap()]);
        assert_eq!(
            std::fs::read_to_string(verify_dir.join("src/a.rs")).unwrap(),
            "pub fn a() -> i32 { 10 }\n"
        );
        assert_eq!(
            std::fs::read_to_string(verify_dir.join("src/b.rs")).unwrap(),
            "pub fn b() -> i32 { 20 }\n"
        );
        assert_eq!(
            std::fs::read_to_string(verify_dir.join("src/c.rs")).unwrap(),
            "pub fn c() -> i32 { 30 }\n"
        );

        let _ = remove_path_or_dir_writable(&exo_control_root_for_repo(&repo));
        let _ = remove_path_or_dir_writable(&exo_control_root_for_repo(&verify_dir));
    }

    #[cfg(unix)]
    #[test]
    fn preinit_reset_preserves_symlinked_venv_and_cleans_readonly_untracked_dirs_and_jj() {
        use std::os::unix::fs::PermissionsExt as _;

        let tmp = tempfile::tempdir().unwrap();
        let ext_venv = tmp.path().join("opt_venv/bin");
        let ext_nm = tmp.path().join("opt_nm/pkg");
        std::fs::create_dir_all(&ext_venv).unwrap();
        std::fs::create_dir_all(&ext_nm).unwrap();
        std::fs::write(ext_venv.join("python"), "#!/bin/sh\n").unwrap();
        std::fs::write(ext_nm.join("index.js"), "module.exports = 1;\n").unwrap();

        let repo = tmp.path().join("app");
        std::fs::create_dir_all(repo.join("src")).unwrap();
        git_cmd(&repo, &["init", "-b", "main"]);
        std::fs::write(repo.join(".gitignore"), ".venv/\nnode_modules/\n").unwrap();
        std::fs::write(repo.join("src/main.py"), "X = 1\n").unwrap();
        git_cmd(&repo, &["add", "."]);
        git_cmd(&repo, &["commit", "-m", "init"]);
        let base_sha = git_cmd(&repo, &["rev-parse", "HEAD"]);

        std::os::unix::fs::symlink(tmp.path().join("opt_venv"), repo.join(".venv")).unwrap();
        std::os::unix::fs::symlink(tmp.path().join("opt_nm"), repo.join("node_modules")).unwrap();
        std::os::unix::fs::symlink("src/main.py", repo.join("untracked_link.py")).unwrap();

        // Create `0444`/`0555` read-only untracked directory and read-only `.jj` directory:
        let ro_dir = repo.join("readonly_untracked/sub");
        std::fs::create_dir_all(&ro_dir).unwrap();
        let ro_file = ro_dir.join("locked.txt");
        std::fs::write(&ro_file, "locked\n").unwrap();
        std::fs::set_permissions(&ro_file, std::fs::Permissions::from_mode(0o444)).unwrap();
        std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o555)).unwrap();
        std::fs::set_permissions(
            repo.join("readonly_untracked"),
            std::fs::Permissions::from_mode(0o555),
        )
        .unwrap();

        let jj_ro = repo.join(".jj/repo");
        std::fs::create_dir_all(&jj_ro).unwrap();
        std::fs::write(jj_ro.join("op"), "state").unwrap();
        std::fs::set_permissions(&jj_ro, std::fs::Permissions::from_mode(0o555)).unwrap();
        std::fs::set_permissions(repo.join(".jj"), std::fs::Permissions::from_mode(0o555))
            .unwrap();

        let repo_sb = DisposableSandboxDir::in_tempdir(&tmp, &repo).unwrap();
        let reset = preinit_reset_workspace(&repo_sb, Some(&base_sha)).unwrap();
        assert_eq!(reset.as_str(), base_sha);

        assert!(
            std::fs::symlink_metadata(repo.join(".venv"))
                .unwrap()
                .file_type()
                .is_symlink(),
            "symlinked .venv must survive preinit_reset_workspace"
        );
        assert!(repo.join(".venv/bin/python").is_file());
        assert!(
            std::fs::symlink_metadata(repo.join("node_modules"))
                .unwrap()
                .file_type()
                .is_symlink(),
            "symlinked node_modules must survive preinit_reset_workspace"
        );
        assert!(repo.join("node_modules/pkg/index.js").is_file());
        assert!(
            std::fs::symlink_metadata(repo.join("untracked_link.py")).is_err(),
            "non-ignored untracked symlink must be cleaned"
        );
        assert!(
            !repo.join("readonly_untracked").exists(),
            "0555/0444 untracked directory must be chmodded and removed"
        );
        assert!(!repo.join(".jj").exists(), "read-only .jj must be removed");
    }

    #[cfg(unix)]
    #[test]
    fn posix_120000_symlink_diff_typechange_and_reset_roundtrip_plus_oversized_base_guard() {
        let tmp = tempfile::tempdir().unwrap();
        let repo = tmp.path().join("sym_repo");
        std::fs::create_dir_all(repo.join("src")).unwrap();
        git_cmd(&repo, &["init", "-b", "main"]);
        std::fs::write(repo.join("src/target_a.txt"), "alpha\n").unwrap();
        std::fs::write(repo.join("src/target_b.txt"), "beta\n").unwrap();
        std::fs::write(repo.join("src/file_to_sym.txt"), "was regular file\n").unwrap();
        std::os::unix::fs::symlink("target_a.txt", repo.join("src/sym_to_file.txt")).unwrap();
        std::os::unix::fs::symlink("target_a.txt", repo.join("src/sym_retarget.txt")).unwrap();
        // Oversized > 1 MiB tracked base blob (`MAX_PATCH_BLOB_BYTES + 2048`):
        let huge_base = "x\n".repeat((MAX_PATCH_BLOB_BYTES / 2) + 1024);
        std::fs::write(repo.join("src/huge.txt"), &huge_base).unwrap();
        git_cmd(&repo, &["add", "."]);
        git_cmd(&repo, &["commit", "-m", "base with symlinks and huge blob"]);
        let base_sha = git_cmd(&repo, &["rev-parse", "HEAD"]);

        let apply_clone = tmp.path().join("apply_clone");
        copy_dir_recursive_preserving_symlinks(&repo, &apply_clone).unwrap();

        // Mutate:
        // 1. `file -> symlink`: `src/file_to_sym.txt` becomes symlink `-> target_b.txt`
        std::fs::remove_file(repo.join("src/file_to_sym.txt")).unwrap();
        std::os::unix::fs::symlink("target_b.txt", repo.join("src/file_to_sym.txt")).unwrap();
        // 2. `symlink -> file`: `src/sym_to_file.txt` becomes regular file
        std::fs::remove_file(repo.join("src/sym_to_file.txt")).unwrap();
        std::fs::write(repo.join("src/sym_to_file.txt"), "now regular file\n").unwrap();
        // 3. `symlink -> symlink`: `src/sym_retarget.txt` points to `target_b.txt`
        std::fs::remove_file(repo.join("src/sym_retarget.txt")).unwrap();
        std::os::unix::fs::symlink("target_b.txt", repo.join("src/sym_retarget.txt")).unwrap();
        // 4. Added `120000` symlink: `src/added_sym.txt -> target_a.txt`
        std::os::unix::fs::symlink("target_a.txt", repo.join("src/added_sym.txt")).unwrap();
        // 5. Modify `src/huge.txt` (> 1 MiB old_bytes must be skipped pre-TextDiff!):
        std::fs::write(repo.join("src/huge.txt"), "small replacement\n").unwrap();

        let exported = export_clean_workspace_patch(&repo, Some(&base_sha)).unwrap();
        let diff_str = String::from_utf8(exported.unified_diff.clone()).unwrap();
        assert!(diff_str.contains("deleted file mode 100644"));
        assert!(diff_str.contains("new file mode 120000"));
        assert!(diff_str.contains("deleted file mode 120000"));
        assert!(diff_str.contains("new file mode 100644"));
        assert!(
            !diff_str.contains("src/huge.txt"),
            "oversized base blob must be skipped before TextDiff"
        );

        // Apply exported patch via `git apply` onto `apply_clone` and verify exact symlink/file parity:
        let patch_file = tmp.path().join("sym.patch");
        std::fs::write(&patch_file, &exported.unified_diff).unwrap();
        git_cmd(&apply_clone, &["apply", patch_file.to_str().unwrap()]);
        assert_eq!(
            std::fs::read_link(apply_clone.join("src/file_to_sym.txt")).unwrap(),
            Path::new("target_b.txt")
        );
        assert!(
            std::fs::symlink_metadata(apply_clone.join("src/sym_to_file.txt"))
                .unwrap()
                .file_type()
                .is_file()
        );
        assert_eq!(
            std::fs::read_to_string(apply_clone.join("src/sym_to_file.txt")).unwrap(),
            "now regular file\n"
        );
        assert_eq!(
            std::fs::read_link(apply_clone.join("src/sym_retarget.txt")).unwrap(),
            Path::new("target_b.txt")
        );
        assert_eq!(
            std::fs::read_link(apply_clone.join("src/added_sym.txt")).unwrap(),
            Path::new("target_a.txt")
        );

        // Round-trip `preinit_reset_workspace` on `repo`: must restore base symlinks and regular
        // files WITHOUT writing through `src/file_to_sym.txt -> target_b.txt`!
        let repo_sb = DisposableSandboxDir::in_tempdir(&tmp, &repo).unwrap();
        preinit_reset_workspace(&repo_sb, Some(&base_sha)).unwrap();
        assert_eq!(
            std::fs::read_to_string(repo.join("src/target_b.txt")).unwrap(),
            "beta\n",
            "preinit_reset must unlink stale symlink before restoring regular file"
        );
        assert!(
            std::fs::symlink_metadata(repo.join("src/file_to_sym.txt"))
                .unwrap()
                .file_type()
                .is_file()
        );
        assert_eq!(
            std::fs::read_to_string(repo.join("src/file_to_sym.txt")).unwrap(),
            "was regular file\n"
        );
        assert_eq!(
            std::fs::read_link(repo.join("src/sym_to_file.txt")).unwrap(),
            Path::new("target_a.txt")
        );
        assert_eq!(
            std::fs::read_link(repo.join("src/sym_retarget.txt")).unwrap(),
            Path::new("target_a.txt")
        );
        assert!(std::fs::symlink_metadata(repo.join("src/added_sym.txt")).is_err());
    }

    #[tokio::test]
    async fn restore_vcs_replay_tar_gz_clears_stale_op_heads_over_existing_jj_workspace() {
        let tmp = tempfile::tempdir().unwrap();
        let repo = tmp.path().join("repo");
        std::fs::create_dir_all(&repo).unwrap();
        git_cmd(&repo, &["init", "-b", "main"]);
        std::fs::write(repo.join("state.txt"), "base\n").unwrap();
        git_cmd(&repo, &["add", "."]);
        git_cmd(&repo, &["commit", "-m", "base"]);

        let port = InProcessGuestPort::new(DisposableSandboxDir::in_tempdir(&tmp, &repo).unwrap());
        let sb = JjSandbox::init_or_attach(port, WorkspaceLease::default())
            .await
            .unwrap();
        std::fs::write(repo.join("state.txt"), "archived_op_a\n").unwrap();
        let dig_a = sb.tracked_tree_digest().await.unwrap();
        let archive_bytes = archive_vcs_replay_tar_gz(&repo).unwrap();
        let archive_path = tmp.path().join("vcs_replay.jj.tar.gz");
        std::fs::write(&archive_path, &archive_bytes).unwrap();

        // Advance `repo` to a newer stale op `B` so `.jj/repo/op_heads/heads` holds a different head
        // (and also inject extra synthetic stale hex op_head filenames sorting ahead of `dig_a`).
        std::fs::write(repo.join("state.txt"), "stale_op_b\n").unwrap();
        let dig_b = sb.tracked_tree_digest().await.unwrap();
        assert_ne!(dig_a.jj_op_id, dig_b.jj_op_id);
        let op_heads_dir = repo.join(".jj/repo/op_heads/heads");
        std::fs::write(op_heads_dir.join("0000000000000000"), b"").unwrap();
        std::fs::write(op_heads_dir.join("ffffffffffffffff"), b"").unwrap();

        restore_vcs_replay_tar_gz(&archive_path, &repo).unwrap();

        let heads: Vec<String> = std::fs::read_dir(&op_heads_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(
            heads,
            vec![dig_a.jj_op_id],
            "restore_vcs_replay_tar_gz must clear stale op_heads before unpacking"
        );
        assert_eq!(
            std::fs::read_to_string(repo.join("state.txt")).unwrap(),
            "archived_op_a\n"
        );
    }
}
