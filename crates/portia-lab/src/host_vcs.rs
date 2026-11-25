//! Pure-Rust local host VCS (`jj-lib` + `gix`), unified patch synthesis (`--no-renames` via `similar`),
//! and replay archive (`tar` + `flate2` + `walkdir`) primitives (`0` host `sh`, `tar`, `cp`, `jj`, or `git`
//! subprocesses).

use crate::gym_cmd::{
    sanitize_unified_git_patch, GymFinalizerError, JjMilestoneNode, MAX_PATCH_FILE_BYTES,
    PREINIT_GIT_EXCLUDE_PATTERNS,
};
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
use jj_lib::repo::{ReadonlyRepo, Repo, StoreFactories};
use jj_lib::settings::UserSettings;
use jj_lib::working_copy::SnapshotOptions;
use jj_lib::workspace::{default_working_copy_factories, Workspace, WorkspaceLoaderFactory};
use pollster::FutureExt as _;
use portia_exo::{ActorId, TurnId};
use similar::TextDiff;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use tokio::io::AsyncReadExt as _;

const MAX_PACKFILE_ARCHIVE_BYTES: u64 = 512 * 1024 * 1024;
const EXO_HEAD_TREE_TAR_REL: &str = ".jj/exo_head_tree.tar";
const SNAPSHOT_MAX_NEW_FILE_BYTES: u64 = 64 * 1024 * 1024;

fn open_local_gix_repo(workspace_root: &Path) -> Result<gix::Repository, String> {
    let opts = gix::open::Options::isolated()
        .config_overrides(["user.name=Exo", "user.email=exo@portia.local"]);
    let ts_repo = gix::ThreadSafeRepository::open_opts(workspace_root, opts)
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

pub(crate) fn load_local_jj_workspace(workspace_root: &Path) -> Result<Workspace, String> {
    let loader_factory = jj_lib::workspace::DefaultWorkspaceLoaderFactory;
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

/// Snapshot any uncommitted working-copy edits into `@` (honoring `snapshot.auto-track` in
/// `.jj/repo/config.toml`) and export bookmarks/refs to `.git` when colocated.
pub(crate) fn snapshot_and_export_local_jj(
    workspace_root: &Path,
) -> Result<Arc<ReadonlyRepo>, String> {
    let mut ws = load_local_jj_workspace(workspace_root)?;
    let auto_track_none = ws
        .settings()
        .get_string("snapshot.auto-track")
        .is_ok_and(|v| v.trim() == "none()");
    let matcher: &dyn Matcher = if auto_track_none {
        &NothingMatcher
    } else {
        &EverythingMatcher
    };
    let base_ignores = build_workspace_base_ignores(workspace_root);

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
                            if workspace_root.join(".git").exists() {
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

    if workspace_root.join(".git").exists() {
        let mut tx = repo.start_transaction();
        let _ = jj_lib::git::export_refs(tx.repo_mut());
        if tx.repo_mut().has_changes() {
            if let Ok(committed) = tx.commit("export git refs") {
                repo = committed;
            }
        }
    }

    Ok(repo)
}

/// Configure `.jj/repo/config.toml` (`snapshot.max-new-file-size = "64MiB"`) idempotently in pure Rust.
pub(crate) fn configure_local_jj_repo_limits_pure(
    workspace_root: &Path,
) -> Result<(), GymFinalizerError> {
    let repo_dir = workspace_root.join(".jj/repo");
    if !repo_dir.is_dir() {
        return Ok(());
    }
    let cfg_path = repo_dir.join("config.toml");
    let existing = if cfg_path.is_file() {
        std::fs::read_to_string(&cfg_path).map_err(|e| GymFinalizerError::PatchExportFailed {
            container_id: workspace_root.display().to_string(),
            detail: format!("reading {}: {e}", cfg_path.display()),
        })?
    } else {
        String::new()
    };

    let mut table: toml::Table = if existing.trim().is_empty() {
        toml::Table::new()
    } else {
        toml::from_str(&existing).map_err(|e| GymFinalizerError::PatchExportFailed {
            container_id: workspace_root.display().to_string(),
            detail: format!("parsing {}: {e}", cfg_path.display()),
        })?
    };

    let snap_entry = table
        .entry("snapshot")
        .or_insert_with(|| toml::Value::Table(toml::Table::new()));
    let Some(snap_tbl) = snap_entry.as_table_mut() else {
        return Err(GymFinalizerError::PatchExportFailed {
            container_id: workspace_root.display().to_string(),
            detail: "`snapshot` in .jj/repo/config.toml is not a TOML table".to_string(),
        });
    };

    if !snap_tbl.contains_key("max-new-file-size") {
        snap_tbl.insert(
            "max-new-file-size".to_string(),
            toml::Value::String("64MiB".to_string()),
        );
        let serialized =
            toml::to_string(&table).map_err(|e| GymFinalizerError::PatchExportFailed {
                container_id: workspace_root.display().to_string(),
                detail: format!("serializing {}: {e}", cfg_path.display()),
            })?;
        std::fs::write(&cfg_path, serialized).map_err(|e| GymFinalizerError::PatchExportFailed {
            container_id: workspace_root.display().to_string(),
            detail: format!("writing {}: {e}", cfg_path.display()),
        })?;
    }
    Ok(())
}

/// Restore a local `.jj` workspace to `op_id_str` and check out its `@` commit on disk (`0` `jj` CLI).
pub(crate) fn restore_local_jj_op_and_checkout(
    workspace_root: &Path,
    op_id_str: &str,
) -> Result<(), String> {
    let trimmed = op_id_str.trim();
    if trimmed.is_empty() || !workspace_root.join(".jj").is_dir() {
        return Ok(());
    }
    let mut ws = load_local_jj_workspace(workspace_root)?;
    let head_repo = ws
        .repo_loader()
        .load_at_head()
        .map_err(|e| format!("load_at_head: {e}"))?;

    // Sync `TreeState` to the current on-disk bytes before rolling back so `check_out` cleanly
    // overwrites modified files and removes post-op untracked files (preserving `.gitignore`d dirs).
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

    let target_op = op_walk::resolve_op_for_load(ws.repo_loader(), trimmed)
        .map_err(|e| format!("resolving op {trimmed:?}: {e}"))?;
    let target_view = target_op
        .view()
        .map_err(|e| format!("reading op view {trimmed:?}: {e}"))?;

    let mut tx = head_repo.start_transaction();
    tx.repo_mut().set_view(target_view.store_view().clone());
    if workspace_root.join(".git").exists() {
        let _ = jj_lib::git::export_refs(tx.repo_mut());
    }
    let repo = if tx.repo_mut().has_changes() {
        tx.commit(format!("restore to operation {trimmed}"))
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

/// Walk `.jj` operation ancestors in pure Rust (`jj-lib`) and return chronological milestones.
pub(crate) fn list_jj_op_log_milestones(ws_root: &Path) -> Vec<JjMilestoneNode> {
    let Ok(ws) = load_local_jj_workspace(ws_root) else {
        return Vec::new();
    };
    let op_store = ws.repo_loader().op_store();
    let op_heads_store = ws.repo_loader().op_heads_store();
    let Ok(head_ops) = op_walk::get_current_head_ops(op_store, op_heads_store.as_ref()) else {
        return Vec::new();
    };

    let root_op_id = op_store.root_operation_id();
    let ws_name = ws.workspace_name().to_owned();
    let mut ops_rev: Vec<(String, String)> = Vec::new();
    for op_res in op_walk::walk_ancestors(&head_ops) {
        let Ok(op) = op_res else {
            break;
        };
        if op.id() == root_op_id {
            continue;
        }
        let op_short: String = op.id().hex().chars().take(16).collect();
        let commit_hex = op
            .view()
            .ok()
            .and_then(|v| v.get_wc_commit_id(&ws_name).map(|cid| cid.hex()))
            .unwrap_or_else(|| op_short.clone());
        ops_rev.push((op_short, commit_hex));
    }
    ops_rev.reverse();
    ops_rev
        .into_iter()
        .enumerate()
        .map(|(idx, (op_id, commit_id))| JjMilestoneNode {
            milestone_index: idx,
            global_step: u32::try_from(idx).unwrap_or(0),
            actor_id: ActorId::root(),
            turn_id: TurnId(u32::try_from(idx).unwrap_or(0)),
            jj_op_id: op_id,
            jj_commit_id: commit_id,
        })
        .collect()
}

/// Recursively copy `src` into `dst` preserving regular file permissions and Unix symlinks (`0` `cp -a`).
pub(crate) fn copy_dir_recursive_preserving_symlinks(
    src: &Path,
    dst: &Path,
) -> std::io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry_res in std::fs::read_dir(src)? {
        let entry = entry_res?;
        let file_type = entry.file_type()?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());

        if file_type.is_symlink() {
            let link_target = std::fs::read_link(&src_path)?;
            if dst_path.symlink_metadata().is_ok() {
                let _ = std::fs::remove_file(&dst_path);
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

/// Build `vcs_replay.jj.tar.gz` from a local `.jj` workspace in pure Rust (`tar` + `flate2` + `jj-lib`).
pub(crate) fn build_local_jj_replay_tar_gz_bytes(
    workspace_root: &Path,
) -> Result<Vec<u8>, GymFinalizerError> {
    if !workspace_root.join(".jj").is_dir() {
        return Err(GymFinalizerError::ReplayArchiveFailed {
            path: workspace_root.display().to_string(),
            detail: "workspace does not contain a `.jj` directory".to_string(),
        });
    }

    let _ = snapshot_and_export_local_jj(workspace_root);
    let _ = std::fs::remove_file(workspace_root.join(EXO_HEAD_TREE_TAR_REL));

    let enc = GzEncoder::new(Vec::new(), Compression::default());
    let mut builder = tar::Builder::new(enc);
    builder.follow_symlinks(false);

    let map_err = |detail: String| GymFinalizerError::ReplayArchiveFailed {
        path: workspace_root.display().to_string(),
        detail,
    };

    append_rel_path_recursive_to_tar(
        &mut builder,
        workspace_root,
        Path::new(".jj"),
        Some(Path::new(EXO_HEAD_TREE_TAR_REL)),
    )
    .map_err(map_err)?;

    for git_meta in [
        ".git/HEAD",
        ".git/config",
        ".git/info",
        ".git/refs",
        ".git/packed-refs",
        ".git/shallow",
    ] {
        append_rel_path_recursive_to_tar(&mut builder, workspace_root, Path::new(git_meta), None)
            .map_err(map_err)?;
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
                        )
                        .map_err(map_err)?;
                    } else {
                        need_tree_fallback = true;
                    }
                } else {
                    append_rel_path_recursive_to_tar(&mut builder, workspace_root, &rel_obj, None)
                        .map_err(map_err)?;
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
                    .map_err(|e| map_err(format!("append {EXO_HEAD_TREE_TAR_REL}: {e}")))?;
            }
        }
    }

    let gz_enc = builder
        .into_inner()
        .map_err(|e| map_err(format!("finalizing tar archive: {e}")))?;
    let gz_bytes = gz_enc
        .finish()
        .map_err(|e| map_err(format!("finishing gzip stream: {e}")))?;
    if gz_bytes.is_empty() {
        return Err(map_err("encoded replay archive is empty".to_string()));
    }
    Ok(gz_bytes)
}

fn validate_clean_rel_tar_path(path: &Path) -> Result<bool, String> {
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
    let is_jj = normal_segs.first().is_some_and(|first| *first == ".jj");
    Ok(is_jj)
}

/// Validate every entry inside `archive_tar_gz` in pure Rust (`tar` + `flate2`), rejecting absolute
/// paths, `..` components, escaping links, and archives missing `.jj/`.
pub(crate) fn validate_tar_archive_entries_safe_pure(
    archive_tar_gz: &Path,
) -> Result<(), GymFinalizerError> {
    let file = File::open(archive_tar_gz).map_err(|e| GymFinalizerError::ReplayArchiveFailed {
        path: archive_tar_gz.display().to_string(),
        detail: format!("opening replay archive: {e}"),
    })?;
    let mut archive = tar::Archive::new(GzDecoder::new(file));
    let entries = archive
        .entries()
        .map_err(|e| GymFinalizerError::ReplayArchiveFailed {
            path: archive_tar_gz.display().to_string(),
            detail: format!("reading tar entries: {e}"),
        })?;

    let mut has_jj = false;
    for entry_res in entries {
        let entry = entry_res.map_err(|e| GymFinalizerError::ReplayArchiveFailed {
            path: archive_tar_gz.display().to_string(),
            detail: format!("corrupt tar entry: {e}"),
        })?;
        let raw_path = entry
            .path()
            .map_err(|e| GymFinalizerError::ReplayArchiveFailed {
                path: archive_tar_gz.display().to_string(),
                detail: format!("invalid tar entry path: {e}"),
            })?;
        let entry_is_jj = validate_clean_rel_tar_path(&raw_path).map_err(|detail| {
            GymFinalizerError::ReplayArchiveFailed {
                path: archive_tar_gz.display().to_string(),
                detail,
            }
        })?;
        if entry_is_jj {
            has_jj = true;
        }
        if let Ok(Some(link_name)) = entry.link_name() {
            if link_name.is_absolute()
                || link_name
                    .components()
                    .any(|c| matches!(c, Component::ParentDir | Component::RootDir | Component::Prefix(_)))
            {
                return Err(GymFinalizerError::ReplayArchiveFailed {
                    path: archive_tar_gz.display().to_string(),
                    detail: format!("unsafe link target {link_name:?} in replay archive"),
                });
            }
        }
    }

    if !has_jj {
        return Err(GymFinalizerError::ReplayArchiveFailed {
            path: archive_tar_gz.display().to_string(),
            detail: "replay archive does not contain `.jj/`".to_string(),
        });
    }
    Ok(())
}

/// Extract `archive_tar_gz` into `dest_workspace` and materialize the archived `jj` `head_op_id`
/// working copy in pure Rust (`tar` + `flate2` + `jj-lib`, `0` host subprocesses).
pub(crate) fn restore_jj_replay_archive_pure(
    archive_tar_gz: &Path,
    dest_workspace: &Path,
) -> Result<(), GymFinalizerError> {
    let meta =
        std::fs::metadata(archive_tar_gz).map_err(|e| GymFinalizerError::ReplayArchiveFailed {
            path: archive_tar_gz.display().to_string(),
            detail: format!("missing or unreadable archive: {e}"),
        })?;
    if !meta.is_file() || meta.len() == 0 {
        return Err(GymFinalizerError::ReplayArchiveFailed {
            path: archive_tar_gz.display().to_string(),
            detail: "replay archive is empty or not a regular file".to_string(),
        });
    }
    validate_tar_archive_entries_safe_pure(archive_tar_gz)?;

    std::fs::create_dir_all(dest_workspace).map_err(|e| {
        GymFinalizerError::ReplayArchiveFailed {
            path: dest_workspace.display().to_string(),
            detail: format!("create_dir_all failed: {e}"),
        }
    })?;

    {
        let file =
            File::open(archive_tar_gz).map_err(|e| GymFinalizerError::ReplayArchiveFailed {
                path: archive_tar_gz.display().to_string(),
                detail: format!("re-opening archive: {e}"),
            })?;
        let mut archive = tar::Archive::new(GzDecoder::new(file));
        let entries = archive
            .entries()
            .map_err(|e| GymFinalizerError::ReplayArchiveFailed {
                path: dest_workspace.display().to_string(),
                detail: format!("tar entries failed: {e}"),
            })?;
        for entry_res in entries {
            let mut entry = entry_res.map_err(|e| GymFinalizerError::ReplayArchiveFailed {
                path: dest_workspace.display().to_string(),
                detail: format!("tar entry read failed: {e}"),
            })?;
            entry.unpack_in(dest_workspace).map_err(|e| {
                GymFinalizerError::ReplayArchiveFailed {
                    path: dest_workspace.display().to_string(),
                    detail: format!("tar unpack_in failed: {e}"),
                }
            })?;
        }
    }

    let op_heads_dir = dest_workspace.join(".jj/repo/op_heads/heads");
    let explicit_head_op = std::fs::read_dir(&op_heads_dir)
        .ok()
        .and_then(|mut it| it.find_map(Result::ok))
        .and_then(|e| e.file_name().into_string().ok())
        .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_hexdigit()));

    let mut ws = load_local_jj_workspace(dest_workspace).map_err(|detail| {
        GymFinalizerError::ReplayArchiveFailed {
            path: dest_workspace.display().to_string(),
            detail,
        }
    })?;

    let op_selector = explicit_head_op.as_deref().unwrap_or("@");
    let target_op = op_walk::resolve_op_for_load(ws.repo_loader(), op_selector).map_err(|e| {
        GymFinalizerError::ReplayArchiveFailed {
            path: dest_workspace.display().to_string(),
            detail: format!("resolving archived op {op_selector:?}: {e}"),
        }
    })?;
    let repo = ws.repo_loader().load_at(&target_op).map_err(|e| {
        GymFinalizerError::ReplayArchiveFailed {
            path: dest_workspace.display().to_string(),
            detail: format!("loading repo at archived op: {e}"),
        }
    })?;

    if dest_workspace.join(".git").exists() {
        let mut tx = repo.start_transaction();
        let _ = jj_lib::git::export_refs(tx.repo_mut());
        // Intentionally drop `tx` without committing a new op so `.jj/repo/op_heads/heads` stays
        // pinned at the exact archived `target_op` while `.git/refs` receives exported bookmarks!
    }

    let fallback_tar_path = dest_workspace.join(EXO_HEAD_TREE_TAR_REL);
    if let Some(wc_cid) = repo.view().get_wc_commit_id(ws.workspace_name()).cloned() {
        let wc_commit = repo.store().get_commit(&wc_cid).map_err(|e| {
            GymFinalizerError::ReplayArchiveFailed {
                path: dest_workspace.display().to_string(),
                detail: format!("missing commit {wc_cid:?} in restored store: {e}"),
            }
        })?;

        let mut locked_ws = ws.start_working_copy_mutation().map_err(|e| {
            GymFinalizerError::ReplayArchiveFailed {
                path: dest_workspace.display().to_string(),
                detail: format!("start_working_copy_mutation: {e}"),
            }
        })?;
        locked_ws
            .locked_wc()
            .recover(&repo.store().root_commit())
            .block_on()
            .map_err(|e| GymFinalizerError::ReplayArchiveFailed {
                path: dest_workspace.display().to_string(),
                detail: format!("recover root_commit: {e}"),
            })?;

        let checkout_res = locked_ws.locked_wc().check_out(&wc_commit).block_on();
        match checkout_res {
            Ok(_) => {
                let _ = std::fs::remove_file(&fallback_tar_path);
                locked_ws.finish(repo.op_id().clone()).map_err(|e| {
                    GymFinalizerError::ReplayArchiveFailed {
                        path: dest_workspace.display().to_string(),
                        detail: format!("finish working copy state: {e}"),
                    }
                })?;
            }
            Err(checkout_err) => {
                if fallback_tar_path.is_file() {
                    let tf = File::open(&fallback_tar_path).map_err(|e| {
                        GymFinalizerError::ReplayArchiveFailed {
                            path: fallback_tar_path.display().to_string(),
                            detail: format!("opening fallback tree tar: {e}"),
                        }
                    })?;
                    let mut fallback_arch = tar::Archive::new(tf);
                    let fb_entries = fallback_arch.entries().map_err(|e| {
                        GymFinalizerError::ReplayArchiveFailed {
                            path: fallback_tar_path.display().to_string(),
                            detail: format!("reading fallback tree tar: {e}"),
                        }
                    })?;
                    for ent_res in fb_entries {
                        let mut ent = ent_res.map_err(|e| {
                            GymFinalizerError::ReplayArchiveFailed {
                                path: fallback_tar_path.display().to_string(),
                                detail: format!("fallback tree entry error: {e}"),
                            }
                        })?;
                        let rel = ent.path().map_err(|e| {
                            GymFinalizerError::ReplayArchiveFailed {
                                path: fallback_tar_path.display().to_string(),
                                detail: format!("fallback tree path error: {e}"),
                            }
                        })?;
                        validate_clean_rel_tar_path(&rel).map_err(|detail| {
                            GymFinalizerError::ReplayArchiveFailed {
                                path: fallback_tar_path.display().to_string(),
                                detail,
                            }
                        })?;
                        ent.unpack_in(dest_workspace).map_err(|e| {
                            GymFinalizerError::ReplayArchiveFailed {
                                path: dest_workspace.display().to_string(),
                                detail: format!("unpacking fallback tree: {e}"),
                            }
                        })?;
                    }
                    let _ = std::fs::remove_file(&fallback_tar_path);
                    let _ = locked_ws.locked_wc().recover(&wc_commit).block_on();
                    locked_ws.finish(repo.op_id().clone()).map_err(|e| {
                        GymFinalizerError::ReplayArchiveFailed {
                            path: dest_workspace.display().to_string(),
                            detail: format!("finish fallback working copy: {e}"),
                        }
                    })?;
                } else {
                    return Err(GymFinalizerError::ReplayArchiveFailed {
                        path: dest_workspace.display().to_string(),
                        detail: format!(
                            "missing Git tree objects for restored commit {}: {checkout_err}",
                            wc_cid.hex()
                        ),
                    });
                }
            }
        }
    }

    Ok(())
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

    let entries: Vec<std::fs::DirEntry> = std::fs::read_dir(cur_dir)?.collect::<Result<_, _>>()?;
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
        let ft = entry.file_type()?;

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
                // Strictly preserve `.gitignore`d directories (`target/`, `*.egg-info/`, etc.)!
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

/// Reset a local Git workspace cleanly to `base_git_rev` in pure Rust (`gix` + `jj_lib::gitignore`),
/// strictly preserving `.gitignore`d caches (`target/`, `*.egg-info/`, `node_modules/`, `.venv/`)
/// and seeding `.git/info/exo_base_rev` + `.git/info/exclude`.
pub(crate) fn reset_local_git_workspace_to_base_rev_pure(
    workspace_root: &Path,
    base_git_rev: &str,
) -> Result<String, GymFinalizerError> {
    let map_err = |detail: String| GymFinalizerError::PatchExportFailed {
        container_id: workspace_root.display().to_string(),
        detail,
    };

    let ctl_root = portia_exo::sandbox::exo_control_root_for_repo(workspace_root);
    let trimmed_base = base_git_rev.trim();

    let repo = open_local_gix_repo(workspace_root).map_err(map_err)?;
    let git_dir = repo.git_dir().to_path_buf();

    let resolved_hex = if !trimmed_base.is_empty() {
        for dir_to_rm in [
            workspace_root.join(".jj"),
            workspace_root.join(".exo_workspaces"),
            ctl_root,
        ] {
            if dir_to_rm.exists() {
                let _ = std::fs::remove_dir_all(&dir_to_rm);
            }
        }

        let spec = format!("{trimmed_base}^{{commit}}");
        let target_oid = repo
            .rev_parse_single(spec.as_str())
            .map_err(|e| map_err(format!("resolving {trimmed_base:?}: {e}")))?
            .detach();
        let commit = repo
            .find_commit(target_oid)
            .map_err(|e| map_err(format!("finding commit {target_oid}: {e}")))?;
        let tree_oid = commit
            .tree_id()
            .map_err(|e| map_err(format!("reading commit tree_id: {e}")))?
            .detach();

        let mut index = if tree_oid == gix::ObjectId::empty_tree(repo.object_hash()) {
            gix::index::File::from_state(
                gix::index::State::new(repo.object_hash()),
                repo.index_path(),
            )
        } else {
            repo.index_from_tree(&tree_oid)
                .map_err(|e| map_err(format!("index_from_tree({tree_oid}): {e}")))?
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
            .map_err(|e| map_err(format!("cloning ODB handle: {e}")))?;
        gix::worktree::state::checkout(
            &mut index,
            workspace_root,
            odb,
            &gix::progress::Discard,
            &gix::progress::Discard,
            &AtomicBool::new(false),
            checkout_opts,
        )
        .map_err(|e| map_err(format!("gix worktree checkout failed: {e}")))?;

        index
            .write(gix::index::write::Options::default())
            .map_err(|e| map_err(format!("writing .git/index: {e}")))?;

        let head_edit = gix::refs::transaction::RefEdit {
            change: gix::refs::transaction::Change::Update {
                log: gix::refs::transaction::LogChange {
                    message: "exo base reset".into(),
                    ..Default::default()
                },
                expected: gix::refs::transaction::PreviousValue::Any,
                new: gix::refs::Target::Object(target_oid),
            },
            name: "HEAD".try_into().expect("valid HEAD ref name"),
            deref: false,
        };
        repo.edit_reference(head_edit)
            .map_err(|e| map_err(format!("updating HEAD to {target_oid}: {e}")))?;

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
        .map_err(|e| map_err(format!("cleaning untracked files: {e}")))?;

        target_oid.to_hex().to_string()
    } else {
        repo.head_id()
            .map_err(|e| map_err(format!("resolving HEAD: {e}")))?
            .detach()
            .to_hex()
            .to_string()
    };

    let info_dir = git_dir.join("info");
    std::fs::create_dir_all(&info_dir)
        .map_err(|e| map_err(format!("creating {}: {e}", info_dir.display())))?;
    std::fs::write(info_dir.join("exo_base_rev"), format!("{resolved_hex}\n"))
        .map_err(|e| map_err(format!("writing exo_base_rev: {e}")))?;

    let exclude_path = info_dir.join("exclude");
    let mut exclude_body = if exclude_path.is_file() {
        std::fs::read_to_string(&exclude_path).unwrap_or_default()
    } else {
        String::new()
    };
    let mut existing_lines: BTreeSet<String> = exclude_body.lines().map(str::to_owned).collect();
    for pat in PREINIT_GIT_EXCLUDE_PATTERNS {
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
        .map_err(|e| map_err(format!("writing {}: {e}", exclude_path.display())))?;

    Ok(resolved_hex)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PatchTierMode {
    Tier1Jj,
    Tier2Worktree,
}

fn is_excluded_rel_path(rel: &str, mode: PatchTierMode) -> bool {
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
        || rel.ends_with(".test")
        || rel.ends_with(".out")
        || rel.ends_with(".orig")
        || rel.ends_with(".rej")
        || rel.ends_with(".bak")
    {
        return true;
    }
    let file_name = Path::new(rel)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(rel);
    if file_name.starts_with("__debug_bin") {
        return true;
    }
    if mode == PatchTierMode::Tier2Worktree
        && (matches!(rel, "a.out" | "core")
            || rel.starts_with("target/")
            || rel.starts_with("dist/")
            || [
                "repro",
                "scratch",
                "debug",
                "tmp_",
                "temp_",
                "_scratch",
                "test_scratch",
                "test_repro",
            ]
            .iter()
            .any(|pfx| rel.starts_with(pfx)))
    {
        return true;
    }
    false
}

type BaseTreeEntries = BTreeMap<String, (gix::ObjectId, bool)>;
type WorkspaceFileDeltas = BTreeMap<String, Option<(Vec<u8>, bool)>>;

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
        let is_file = matches!(
            entry.mode,
            gix::index::entry::Mode::FILE | gix::index::entry::Mode::FILE_EXECUTABLE
        );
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
        let TreeValue::File { id, executable, .. } = tv else {
            continue;
        };
        let rel = repo_path.as_internal_file_string().to_owned();
        present_paths.insert(rel.clone());

        if is_excluded_rel_path(&rel, PatchTierMode::Tier1Jj) {
            continue;
        }

        let same_as_base = base_entries.get(&rel).is_some_and(|(base_oid, base_exec)| {
            *base_exec == *executable && base_oid.as_bytes() == id.as_bytes()
        });
        if same_as_base {
            continue;
        }

        let mut reader = jj_repo
            .store()
            .read_file(&repo_path, id)
            .block_on()
            .map_err(|e| format!("jj read_file({rel}): {e}"))?;
        let mut buf = Vec::new();
        reader
            .read_to_end(&mut buf)
            .block_on()
            .map_err(|e| format!("jj read_to_end({rel}): {e}"))?;
        changes.insert(rel, Some((buf, *executable)));
    }

    for base_rel in base_entries.keys() {
        if !present_paths.contains(base_rel)
            && !is_excluded_rel_path(base_rel, PatchTierMode::Tier1Jj)
        {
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

    // 1. Check all tracked base entries for modifications or deletions:
    for (rel, (base_oid, base_exec)) in base_entries {
        if is_excluded_rel_path(rel, PatchTierMode::Tier2Worktree) {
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
        if (meta.len() as usize) > MAX_PATCH_FILE_BYTES {
            continue;
        }
        let Ok(bytes) = std::fs::read(&disk_path) else {
            continue;
        };
        #[cfg(unix)]
        let disk_exec = {
            use std::os::unix::fs::PermissionsExt;
            (meta.permissions().mode() & 0o111) != 0
        };
        #[cfg(not(unix))]
        let disk_exec = *base_exec;

        let disk_oid = gix::objs::compute_hash(gix::hash::Kind::Sha1, gix::objs::Kind::Blob, &bytes)
            .ok();
        if disk_oid == Some(*base_oid) && disk_exec == *base_exec {
            continue;
        }
        changes.insert(rel.clone(), Some((bytes, disk_exec)));
    }

    // 2. Walk untracked non-ignored files (`git ls-files --others --exclude-standard` parity):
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
            };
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
                if local_ignores.matches(&dir_slash)
                    || is_excluded_rel_path(&rel, PatchTierMode::Tier2Worktree)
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
                    || is_excluded_rel_path(&rel, PatchTierMode::Tier2Worktree)
                {
                    continue;
                }
                let Ok(meta) = entry.metadata() else {
                    continue;
                };
                if (meta.len() as usize) > MAX_PATCH_FILE_BYTES {
                    continue;
                }
                let Ok(bytes) = std::fs::read(entry.path()) else {
                    continue;
                };
                #[cfg(unix)]
                let exec = {
                    use std::os::unix::fs::PermissionsExt;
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

fn extract_workspace_changes(
    root_git_repo: &gix::Repository,
    ws_dir: &Path,
    base_entries: &BaseTreeEntries,
) -> Result<(WorkspaceFileDeltas, PatchTierMode), String> {
    if ws_dir.join(".jj").is_dir() {
        if let Ok(jj_repo) = snapshot_and_export_local_jj(ws_dir) {
            if let Ok(ws) = load_local_jj_workspace(ws_dir) {
                if let Some(wc_cid) = jj_repo.view().get_wc_commit_id(ws.workspace_name()).cloned()
                {
                    if let Ok(wc_commit) = jj_repo.store().get_commit(&wc_cid) {
                        if let Some(clean_commit) =
                            select_clean_jj_commit_for_export(&jj_repo, wc_commit)
                        {
                            if let Ok(tree) = clean_commit.tree() {
                                if let Ok(changes) = collect_jj_tree_changes_vs_base(
                                    &jj_repo,
                                    &tree,
                                    base_entries,
                                ) {
                                    return Ok((changes, PatchTierMode::Tier1Jj));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let changes = collect_worktree_changes_vs_base(ws_dir, root_git_repo.git_dir(), base_entries)?;
    Ok((changes, PatchTierMode::Tier2Worktree))
}

fn format_mode_octal(exec: bool) -> &'static str {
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
            // Deleted file (`a/<rel>` -> `/dev/null`):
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
                        .header(&format!("a/{rel}"), "/dev/null")
                        .to_string();
                    patch.push_str(&udiff);
                    if !patch.ends_with('\n') {
                        patch.push('\n');
                    }
                }
            }
            // Added file (`/dev/null` -> `b/<rel>`):
            (None, Some((new_bytes, new_exec))) => {
                if new_bytes.len() > MAX_PATCH_FILE_BYTES || new_bytes.contains(&0u8) {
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
                        .header("/dev/null", &format!("b/{rel}"))
                        .to_string();
                    patch.push_str(&udiff);
                    if !patch.ends_with('\n') {
                        patch.push('\n');
                    }
                }
            }
            // Modified file (`a/<rel>` -> `b/<rel>`):
            (Some((old_oid, old_exec)), Some((new_bytes, new_exec))) => {
                if new_bytes.len() > MAX_PATCH_FILE_BYTES || new_bytes.contains(&0u8) {
                    continue;
                }
                let Ok(new_str) = std::str::from_utf8(new_bytes) else {
                    continue;
                };
                if has_conflict_markers(new_str) {
                    continue;
                }
                let Ok(old_bytes) = load_git_blob_bytes(git_repo, old_oid) else {
                    continue;
                };
                if old_bytes.contains(&0u8) {
                    continue;
                }
                let Ok(old_str) = std::str::from_utf8(&old_bytes) else {
                    continue;
                };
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

/// Export a clean, non-binary `--no-renames` unified Git patch against `base_git_rev` from a local
/// workspace in pure Rust (`gix` + `jj-lib` + `similar`), including unmerged child salvage from
/// `.exo_workspaces/*` and `<ctl_root>/ws/*`.
pub(crate) fn export_clean_local_patch_pure(
    workspace_root: &Path,
    base_git_rev: &str,
) -> Result<(Vec<u8>, bool), GymFinalizerError> {
    let map_err = |detail: String| GymFinalizerError::PatchExportFailed {
        container_id: workspace_root.display().to_string(),
        detail,
    };

    let git_repo = open_local_gix_repo(workspace_root).map_err(map_err)?;
    let git_dir = git_repo.git_dir().to_path_buf();

    let eff_base_str = if !base_git_rev.trim().is_empty() {
        base_git_rev.trim().to_owned()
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
        .map_err(|e| map_err(format!("resolving base_git_rev {eff_base_str:?}: {e}")))?
        .detach();
    let base_entries = read_base_tree_entries(&git_repo, base_commit_oid).map_err(map_err)?;

    let (root_changes, root_tier) =
        extract_workspace_changes(&git_repo, workspace_root, &base_entries).map_err(map_err)?;
    let mut patch_bytes = render_no_renames_unified_patch(&git_repo, &base_entries, &root_changes);
    let mut used_fallback = root_tier == PatchTierMode::Tier2Worktree;

    if patch_bytes.is_empty() {
        let ctl_root = portia_exo::sandbox::exo_control_root_for_repo(workspace_root);
        let mut child_dirs: Vec<PathBuf> = Vec::new();
        for parent_cand in [workspace_root.join(".exo_workspaces"), ctl_root.join("ws")] {
            if let Ok(rd) = std::fs::read_dir(&parent_cand) {
                let mut sub: Vec<PathBuf> = rd
                    .filter_map(Result::ok)
                    .map(|e| e.path())
                    .filter(|p| p.is_dir())
                    .collect();
                sub.sort();
                child_dirs.extend(sub);
            }
        }

        if !child_dirs.is_empty() {
            let mut salvaged_changes: BTreeMap<String, Option<(Vec<u8>, bool)>> = BTreeMap::new();
            for child_ws in child_dirs {
                let Ok((child_delta, _)) =
                    extract_workspace_changes(&git_repo, &child_ws, &base_entries)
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
                }
            }

            if !salvaged_changes.is_empty() {
                let cand =
                    render_no_renames_unified_patch(&git_repo, &base_entries, &salvaged_changes);
                if !cand.is_empty() {
                    patch_bytes = cand;
                    used_fallback = true;
                }
            }
        }
    }

    Ok((patch_bytes, used_fallback))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_path_traversal_and_missing_jj_in_tar_gz_validator() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let missing_jj = tmp.path().join("no_jj.tar.gz");
        {
            let f = File::create(&missing_jj).expect("create");
            let mut b = tar::Builder::new(GzEncoder::new(f, Compression::fast()));
            let mut h = tar::Header::new_gnu();
            h.set_size(2);
            h.set_mode(0o644);
            h.set_cksum();
            b.append_data(&mut h, "README.md", &b"hi"[..]).expect("append");
            b.into_inner().expect("tar").finish().expect("gz");
        }
        assert!(validate_tar_archive_entries_safe_pure(&missing_jj).is_err());
        assert!(validate_clean_rel_tar_path(Path::new("../etc/passwd")).is_err());
        assert!(validate_clean_rel_tar_path(Path::new("/abs/path")).is_err());
        assert_eq!(validate_clean_rel_tar_path(Path::new(".jj/repo/type")), Ok(true));
    }
}
