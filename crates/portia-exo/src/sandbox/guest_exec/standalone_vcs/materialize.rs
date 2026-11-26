//! True VCS-aware standalone sandbox materializer (`[R2-01]`) and `flight fork` sandbox cloner:
//! - Materializes standalone `<dst_canon>/.git` from standalone Git checkouts, linked Git
//!   worktrees (`gitdir:` files), shared `objects/info/alternates` stores, and colocated or
//!   non-colocated/linked `jj` workspaces without mutating `source_repo`.
//! - Copies working-tree files while skipping `.git`, `.jj`, `.exo_workspaces`,
//!   `.exo_sandbox_sentinel`, top-level `target/`, and nested submodule `.git` pointers, and
//!   validates/relativizes symlinks so nothing in `<dst_canon>` points back to the host repo.
//! - Forks an existing verified sandbox (`DisposableSandboxDir::fork_from_sandbox`) into a fresh
//!   empty child directory, rewriting `.jj/repo/store/git_target` to `"../../../.git"` and
//!   verifying full VCS ownership before `restore_local_jj_op_and_checkout` runs.

use super::ownership::{
    decode_jj_path_bytes, ensure_dest_dir_absent_or_empty, stamp_sandbox_sentinel,
    verify_sandbox_vcs_ownership, DisposableSandboxDir, EXO_SANDBOX_SENTINEL_FILENAME,
};
use super::{
    compute_relative_path_between_dirs, is_preserved_cache_dir_name, load_local_jj_workspace,
    make_tree_user_writable_no_follow, open_local_gix_repo, remove_path_or_dir_writable,
    seed_tracked_git_exclude_patterns, validate_link_target_stays_within_root,
};
use jj_lib::object_id::ObjectId as _;
use jj_lib::repo::Repo as _;
use std::collections::BTreeSet;
use std::path::{Component, Path, PathBuf};

struct ResolvedSourceGitState {
    src_common_dir: PathBuf,
    head_oid: gix::ObjectId,
    symbolic_branch: Option<String>,
    object_hash: gix::hash::Kind,
}

fn validate_symbolic_branch_ref(raw_ref: &str) -> Option<String> {
    let trimmed = raw_ref.trim();
    let rest = trimmed.strip_prefix("refs/heads/")?;
    if rest.is_empty() || rest.starts_with('/') || rest.ends_with('/') || rest.contains("..") {
        return None;
    }
    for comp in Path::new(rest).components() {
        match comp {
            Component::Normal(_) => {}
            Component::CurDir
            | Component::ParentDir
            | Component::RootDir
            | Component::Prefix(_) => return None,
        }
    }
    Some(trimmed.to_owned())
}

fn resolve_source_git_state(src_canon: &Path) -> Result<ResolvedSourceGitState, String> {
    if std::fs::symlink_metadata(src_canon.join(".git")).is_ok() {
        let source_git = open_local_gix_repo(src_canon)?;
        let src_git_dir = source_git.git_dir().canonicalize().map_err(|e| {
            format!(
                "canonicalizing source git_dir {}: {e}",
                source_git.git_dir().display()
            )
        })?;
        let src_common_dir = source_git.common_dir().canonicalize().map_err(|e| {
            format!(
                "canonicalizing source common_dir {}: {e}",
                source_git.common_dir().display()
            )
        })?;
        let head_oid = source_git.head_id().map_err(|e| {
            format!(
                "resolving HEAD commit in source repository {}: {e}",
                src_canon.display()
            )
        })?.detach();
        let head_file_text = std::fs::read_to_string(src_git_dir.join("HEAD")).unwrap_or_default();
        let symbolic_branch = head_file_text
            .trim()
            .strip_prefix("ref:")
            .and_then(|s| validate_symbolic_branch_ref(s.trim()));
        return Ok(ResolvedSourceGitState {
            src_common_dir,
            head_oid,
            symbolic_branch,
            object_hash: source_git.object_hash(),
        });
    }

    if std::fs::symlink_metadata(src_canon.join(".jj")).is_ok() {
        let ws = load_local_jj_workspace(src_canon)?;
        let jj_repo = ws
            .repo_loader()
            .load_at_head()
            .map_err(|e| format!("loading source jj repo at {}: {e}", src_canon.display()))?;
        let store_dir = ws.repo_path().join("store");
        let gt_bytes = std::fs::read(store_dir.join("git_target")).map_err(|e| {
            format!(
                "reading source jj `store/git_target` for {}: {e}",
                src_canon.display()
            )
        })?;
        let gt_rel = decode_jj_path_bytes(&gt_bytes)?;
        let backing_git_dir = store_dir.join(&gt_rel).canonicalize().map_err(|e| {
            format!(
                "resolving source jj `store/git_target` ({:?}) for {}: {e}",
                gt_rel,
                src_canon.display()
            )
        })?;
        let source_git = open_local_gix_repo(&backing_git_dir)?;
        let src_common_dir = source_git.common_dir().canonicalize().map_err(|e| {
            format!(
                "canonicalizing backing git common_dir {}: {e}",
                source_git.common_dir().display()
            )
        })?;
        let wc_cid = jj_repo
            .view()
            .get_wc_commit_id(ws.workspace_name())
            .cloned()
            .ok_or_else(|| {
                format!(
                    "source jj workspace {} has no working-copy commit",
                    src_canon.display()
                )
            })?;
        let wc_commit = jj_repo
            .store()
            .get_commit(&wc_cid)
            .map_err(|e| format!("reading source jj wc_commit: {e}"))?;
        let chosen_cid = if wc_commit.is_empty(jj_repo.as_ref()).unwrap_or(false)
            && wc_commit.description().is_empty()
            && wc_commit.parent_ids().len() == 1
        {
            if wc_commit.parent_ids()[0] != *jj_repo.store().root_commit_id() {
                wc_commit.parent_ids()[0].clone()
            } else if let Some(git_head_cid) = jj_repo.view().git_head().as_normal().cloned() {
                git_head_cid
            } else {
                wc_cid
            }
        } else {
            wc_cid
        };
        let head_hex = chosen_cid.hex();
        let head_oid = gix::ObjectId::from_hex(head_hex.as_bytes()).map_err(|e| {
            format!(
                "parsing backing git commit SHA {head_hex:?} from jj workspace {}: {e}",
                src_canon.display()
            )
        })?;
        return Ok(ResolvedSourceGitState {
            src_common_dir,
            head_oid,
            symbolic_branch: None,
            object_hash: source_git.object_hash(),
        });
    }

    Err(format!(
        "source workspace {} does not contain a `.git` or `.jj` repository",
        src_canon.display()
    ))
}

fn copy_regular_files_recursive_no_symlinks(
    src_dir: &Path,
    dst_dir: &Path,
    skip_top_names: &[&str],
    at_top: bool,
) -> Result<(), String> {
    if !src_dir.is_dir() {
        return Ok(());
    }
    std::fs::create_dir_all(dst_dir)
        .map_err(|e| format!("creating directory {}: {e}", dst_dir.display()))?;
    let rd = std::fs::read_dir(src_dir)
        .map_err(|e| format!("reading directory {}: {e}", src_dir.display()))?;
    for entry_res in rd {
        let entry = entry_res.map_err(|e| format!("dir entry in {}: {e}", src_dir.display()))?;
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        if at_top && skip_top_names.contains(&name) {
            continue;
        }
        let src_p = entry.path();
        let dst_p = dst_dir.join(&name_os);
        let ft = entry
            .file_type()
            .map_err(|e| format!("file_type({}): {e}", src_p.display()))?;
        if ft.is_symlink() {
            // Dereference regular files/dirs inside host `.git/objects` or `.git/refs` only if
            // needed, never creating symlinks inside standalone `.git`.
            let meta = std::fs::metadata(&src_p)
                .map_err(|e| format!("dereferencing git metadata {}: {e}", src_p.display()))?;
            if meta.is_dir() {
                copy_regular_files_recursive_no_symlinks(&src_p, &dst_p, skip_top_names, false)?;
            } else if meta.is_file() && !dst_p.exists() {
                std::fs::copy(&src_p, &dst_p)
                    .map_err(|e| format!("copying {} -> {}: {e}", src_p.display(), dst_p.display()))?;
            }
        } else if ft.is_dir() {
            copy_regular_files_recursive_no_symlinks(&src_p, &dst_p, skip_top_names, false)?;
        } else if ft.is_file() && !dst_p.exists() {
            std::fs::copy(&src_p, &dst_p)
                .map_err(|e| format!("copying {} -> {}: {e}", src_p.display(), dst_p.display()))?;
        }
    }
    Ok(())
}

fn copy_git_objects_flattening_alternates(
    objects_dir: &Path,
    dst_objects_dir: &Path,
    visited: &mut BTreeSet<PathBuf>,
) -> Result<(), String> {
    if !objects_dir.is_dir() {
        return Ok(());
    }
    let canon_obj = objects_dir
        .canonicalize()
        .map_err(|e| format!("canonicalizing objects dir {}: {e}", objects_dir.display()))?;
    if !visited.insert(canon_obj.clone()) {
        return Ok(());
    }

    copy_regular_files_recursive_no_symlinks(&canon_obj, dst_objects_dir, &["info"], true)?;

    let alternates_file = canon_obj.join("info/alternates");
    if alternates_file.is_file() {
        let raw_alt = std::fs::read_to_string(&alternates_file).map_err(|e| {
            format!(
                "reading source git alternates {}: {e}",
                alternates_file.display()
            )
        })?;
        for line in raw_alt.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let alt_path = canon_obj.join(trimmed);
            copy_git_objects_flattening_alternates(&alt_path, dst_objects_dir, visited)?;
        }
    }
    Ok(())
}

fn write_scrubbed_standalone_git_config(
    src_common_dir: &Path,
    dst_git_dir: &Path,
    object_hash: gix::hash::Kind,
) -> Result<(), String> {
    let dst_config_path = dst_git_dir.join("config");
    let src_config_path = src_common_dir.join("config");

    let default_minimal_config = || -> String {
        if object_hash == gix::hash::Kind::Sha1 {
            concat!(
                "[core]\n",
                "\trepositoryformatversion = 0\n",
                "\tfilemode = true\n",
                "\tbare = false\n",
                "\tlogallrefupdates = true\n",
            )
            .to_string()
        } else {
            format!(
                concat!(
                    "[core]\n",
                    "\trepositoryformatversion = 1\n",
                    "\tfilemode = true\n",
                    "\tbare = false\n",
                    "\tlogallrefupdates = true\n",
                    "[extensions]\n",
                    "\tobjectFormat = {}\n",
                ),
                object_hash
            )
        }
    };

    if !src_config_path.is_file() {
        return std::fs::write(&dst_config_path, default_minimal_config())
            .map_err(|e| format!("writing {}: {e}", dst_config_path.display()));
    }

    let mut cfg = match gix::config::File::from_path_no_includes(
        src_config_path.clone(),
        gix::config::Source::Local,
    ) {
        Ok(parsed) => parsed,
        Err(_) => {
            return std::fs::write(&dst_config_path, default_minimal_config())
                .map_err(|e| format!("writing {}: {e}", dst_config_path.display()));
        }
    };

    for forbidden_sec in ["include", "includeIf"] {
        let ids: Vec<_> = cfg
            .sections_by_name(forbidden_sec)
            .map(|it| it.map(|s| s.id()).collect())
            .unwrap_or_default();
        for id in ids {
            let _ = cfg.remove_section_by_id(id);
        }
    }

    let core_ids: Vec<_> = cfg
        .sections_by_name("core")
        .map(|it| it.map(|s| s.id()).collect())
        .unwrap_or_default();
    for id in core_ids {
        if let Some(mut sec) = cfg.section_mut_by_id(id) {
            for key in [
                "worktree",
                "hooksPath",
                "fsmonitor",
                "splitIndex",
                "sharedRepository",
                "bare",
            ] {
                while sec.remove(key).is_some() {}
            }
        }
    }

    let ext_ids: Vec<_> = cfg
        .sections_by_name("extensions")
        .map(|it| it.map(|s| s.id()).collect())
        .unwrap_or_default();
    for id in ext_ids {
        if let Some(mut sec) = cfg.section_mut_by_id(id) {
            while sec.remove("worktreeConfig").is_some() {}
        }
    }

    if let Ok(mut core_sec) = cfg.section_mut_or_create_new("core", None) {
        if let Ok(bare_key) = gix::config::parse::section::ValueName::try_from("bare") {
            let _ = core_sec.set(bare_key, "false".into());
        }
    }

    let mut rendered = cfg.to_string();
    if !rendered.ends_with('\n') {
        rendered.push('\n');
    }
    std::fs::write(&dst_config_path, rendered)
        .map_err(|e| format!("writing scrubbed {}: {e}", dst_config_path.display()))
}

fn materialize_standalone_git_dir(
    src_state: &ResolvedSourceGitState,
    dst_canon: &Path,
) -> Result<(), String> {
    let dst_git_dir = dst_canon.join(".git");
    for sub in ["objects/pack", "objects/info", "refs/heads", "refs/tags", "info"] {
        std::fs::create_dir_all(dst_git_dir.join(sub))
            .map_err(|e| format!("creating {}: {e}", dst_git_dir.join(sub).display()))?;
    }

    let mut visited_obj_dirs = BTreeSet::new();
    copy_git_objects_flattening_alternates(
        &src_state.src_common_dir.join("objects"),
        &dst_git_dir.join("objects"),
        &mut visited_obj_dirs,
    )?;

    for single_file in ["packed-refs", "shallow"] {
        let src_f = src_state.src_common_dir.join(single_file);
        if src_f.is_file() {
            std::fs::copy(&src_f, dst_git_dir.join(single_file)).map_err(|e| {
                format!(
                    "copying {} -> {}: {e}",
                    src_f.display(),
                    dst_git_dir.join(single_file).display()
                )
            })?;
        }
    }

    copy_regular_files_recursive_no_symlinks(
        &src_state.src_common_dir.join("refs"),
        &dst_git_dir.join("refs"),
        &["worktrees"],
        true,
    )?;

    let head_hex = src_state.head_oid.to_hex().to_string();
    if let Some(ref sym_ref) = src_state.symbolic_branch {
        let branch_ref_file = dst_git_dir.join(sym_ref);
        if let Some(parent) = branch_ref_file.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("creating ref parent {}: {e}", parent.display()))?;
        }
        std::fs::write(&branch_ref_file, format!("{head_hex}\n"))
            .map_err(|e| format!("writing {}: {e}", branch_ref_file.display()))?;
        std::fs::write(dst_git_dir.join("HEAD"), format!("ref: {sym_ref}\n"))
            .map_err(|e| format!("writing {}: {e}", dst_git_dir.join("HEAD").display()))?;
    } else {
        std::fs::write(dst_git_dir.join("HEAD"), format!("{head_hex}\n"))
            .map_err(|e| format!("writing {}: {e}", dst_git_dir.join("HEAD").display()))?;
    }

    write_scrubbed_standalone_git_config(
        &src_state.src_common_dir,
        &dst_git_dir,
        src_state.object_hash,
    )?;

    let src_exclude = src_state.src_common_dir.join("info/exclude");
    if src_exclude.is_file() {
        std::fs::copy(&src_exclude, dst_git_dir.join("info/exclude"))
            .map_err(|e| format!("copying {}: {e}", src_exclude.display()))?;
    }
    seed_tracked_git_exclude_patterns(&dst_git_dir)?;

    let dst_repo = open_local_gix_repo(dst_canon)?;
    let commit = dst_repo.find_commit(src_state.head_oid).map_err(|e| {
        format!(
            "verifying HEAD commit {} in standalone sandbox {}: {e}",
            src_state.head_oid,
            dst_canon.display()
        )
    })?;
    let tree_oid = commit
        .tree_id()
        .map_err(|e| format!("reading HEAD tree_id in {}: {e}", dst_canon.display()))?
        .detach();
    let mut index = if tree_oid == gix::ObjectId::empty_tree(dst_repo.object_hash()) {
        gix::index::File::from_state(
            gix::index::State::new(dst_repo.object_hash()),
            dst_repo.index_path(),
        )
    } else {
        dst_repo
            .index_from_tree(&tree_oid)
            .map_err(|e| format!("building standalone index_from_tree({tree_oid}): {e}"))?
    };
    index
        .write(gix::index::write::Options::default())
        .map_err(|e| format!("writing standalone .git/index in {}: {e}", dst_canon.display()))?;

    Ok(())
}

fn copy_validated_symlink(
    src_root_canon: &Path,
    dst_root_canon: &Path,
    src_path: &Path,
    dst_path: &Path,
    entry_name: &str,
    rel_depth: usize,
    allow_external_cache_symlink: bool,
) -> Result<(), String> {
    let raw_target = std::fs::read_link(src_path)
        .map_err(|e| format!("reading symlink {}: {e}", src_path.display()))?;

    let target_to_create: PathBuf = if !raw_target.is_absolute()
        && validate_link_target_stays_within_root(&raw_target, rel_depth).is_ok()
    {
        if let Ok(resolved) = src_path.canonicalize() {
            if !resolved.starts_with(src_root_canon) {
                if allow_external_cache_symlink && is_preserved_cache_dir_name(entry_name) {
                    resolved
                } else {
                    return Err(format!(
                        "refusing to copy symlink {} -> {:?} whose resolved target {} escapes {}",
                        src_path.display(),
                        raw_target,
                        resolved.display(),
                        src_root_canon.display()
                    ));
                }
            } else {
                raw_target
            }
        } else {
            raw_target
        }
    } else if let Ok(resolved) = src_path.canonicalize() {
        if let Ok(rel_inside_src) = resolved.strip_prefix(src_root_canon) {
            let mapped_dst_target = dst_root_canon.join(rel_inside_src);
            let dst_parent = dst_path.parent().unwrap_or(dst_root_canon);
            compute_relative_path_between_dirs(dst_parent, &mapped_dst_target)
                .unwrap_or(mapped_dst_target)
        } else if allow_external_cache_symlink && is_preserved_cache_dir_name(entry_name) {
            resolved
        } else {
            return Err(format!(
                "refusing to copy escaping symlink {} -> {:?} pointing to {} outside {}",
                src_path.display(),
                raw_target,
                resolved.display(),
                src_root_canon.display()
            ));
        }
    } else {
        return Err(format!(
            "refusing to copy escaping or broken symlink {} -> {:?} outside {}",
            src_path.display(),
            raw_target,
            src_root_canon.display()
        ));
    };

    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&target_to_create, dst_path).map_err(|e| {
            format!(
                "creating symlink {} -> {:?}: {e}",
                dst_path.display(),
                target_to_create
            )
        })
    }
    #[cfg(not(unix))]
    {
        let _ = target_to_create;
        if src_path.is_file() {
            std::fs::copy(src_path, dst_path)
                .map(|_| ())
                .map_err(|e| format!("copying symlinked file {}: {e}", src_path.display()))
        } else {
            Ok(())
        }
    }
}

fn is_top_level_build_or_cache(name: &str) -> bool {
    matches!(
        name,
        ".venv" | "node_modules" | ".direnv" | ".pytest_cache" | "__pycache__" | "target"
    )
}

fn copy_working_tree_for_source_clone(
    src_root_canon: &Path,
    dst_root_canon: &Path,
    cur_src: &Path,
    cur_dst: &Path,
    skip_canon: Option<&Path>,
    rel_depth: usize,
) -> Result<(), String> {
    std::fs::create_dir_all(cur_dst)
        .map_err(|e| format!("creating {}: {e}", cur_dst.display()))?;
    let rd = std::fs::read_dir(cur_src)
        .map_err(|e| format!("reading {}: {e}", cur_src.display()))?;
    for entry_res in rd {
        let entry = entry_res.map_err(|e| format!("reading entry in {}: {e}", cur_src.display()))?;
        let name_os = entry.file_name();
        if let Some(name) = name_os.to_str() {
            // Strip `.git` (including nested submodule `.git` pointer files!), `.jj`,
            // `.exo_workspaces`, `.exo_sandbox_sentinel` at all depths, plus top-level build and dependency caches
            // so multi-GB Rust build artifacts are never copied from operator checkouts.
            if matches!(
                name,
                ".git" | ".jj" | ".exo_workspaces" | EXO_SANDBOX_SENTINEL_FILENAME
            ) {
                continue;
            }
            if rel_depth == 0 && is_top_level_build_or_cache(name) {
                continue;
            }
        }
        let src_path = entry.path();
        if let Some(skip) = skip_canon {
            if src_path.canonicalize().ok().as_deref() == Some(skip) {
                continue;
            }
        }
        let ft = entry
            .file_type()
            .map_err(|e| format!("file_type({}): {e}", src_path.display()))?;
        let dst_path = cur_dst.join(&name_os);
        let entry_name = name_os.to_string_lossy();

        if ft.is_symlink() {
            copy_validated_symlink(
                src_root_canon,
                dst_root_canon,
                &src_path,
                &dst_path,
                &entry_name,
                rel_depth,
                false,
            )?;
        } else if ft.is_dir() {
            copy_working_tree_for_source_clone(
                src_root_canon,
                dst_root_canon,
                &src_path,
                &dst_path,
                skip_canon,
                rel_depth + 1,
            )?;
        } else if ft.is_file() {
            std::fs::copy(&src_path, &dst_path).map_err(|e| {
                format!(
                    "copying {} -> {}: {e}",
                    src_path.display(),
                    dst_path.display()
                )
            })?;
        }
    }
    Ok(())
}

fn copy_sandbox_tree_for_fork(
    parent_root_canon: &Path,
    child_root_canon: &Path,
    cur_src: &Path,
    cur_dst: &Path,
    skip_canon: Option<&Path>,
    rel_depth: usize,
) -> Result<(), String> {
    std::fs::create_dir_all(cur_dst)
        .map_err(|e| format!("creating {}: {e}", cur_dst.display()))?;
    let rd = std::fs::read_dir(cur_src)
        .map_err(|e| format!("reading {}: {e}", cur_src.display()))?;
    for entry_res in rd {
        let entry = entry_res.map_err(|e| format!("reading entry in {}: {e}", cur_src.display()))?;
        let name_os = entry.file_name();
        if let Some(name) = name_os.to_str() {
            if rel_depth == 0
                && (matches!(name, ".exo_workspaces" | EXO_SANDBOX_SENTINEL_FILENAME)
                    || is_top_level_build_or_cache(name))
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
        let ft = entry
            .file_type()
            .map_err(|e| format!("file_type({}): {e}", src_path.display()))?;
        let dst_path = cur_dst.join(&name_os);
        let entry_name = name_os.to_string_lossy();

        if ft.is_symlink() {
            copy_validated_symlink(
                parent_root_canon,
                child_root_canon,
                &src_path,
                &dst_path,
                &entry_name,
                rel_depth,
                true,
            )?;
        } else if ft.is_dir() {
            copy_sandbox_tree_for_fork(
                parent_root_canon,
                child_root_canon,
                &src_path,
                &dst_path,
                skip_canon,
                rel_depth + 1,
            )?;
        } else if ft.is_file() {
            std::fs::copy(&src_path, &dst_path).map_err(|e| {
                format!(
                    "copying {} -> {}: {e}",
                    src_path.display(),
                    dst_path.display()
                )
            })?;
        }
    }
    Ok(())
}

pub(super) fn normalize_jj_git_target_to_standalone_dot_git(ws_canon: &Path) -> Result<(), String> {
    let git_target_file = ws_canon.join(".jj/repo/store/git_target");
    if std::fs::symlink_metadata(&git_target_file).is_err() {
        return Ok(());
    }
    let gt_meta = std::fs::symlink_metadata(&git_target_file).map_err(|e| {
        format!(
            "statting `.jj/repo/store/git_target` in {}: {e}",
            ws_canon.display()
        )
    })?;
    if gt_meta.file_type().is_symlink() || !gt_meta.file_type().is_file() {
        return Err(format!(
            "`.jj/repo/store/git_target` in {} must be a regular file",
            ws_canon.display()
        ));
    }
    // `jj-lib` stores raw path bytes in `git_target` with zero trailing newline!
    std::fs::write(&git_target_file, b"../../../.git").map_err(|e| {
        format!(
            "rewriting `.jj/repo/store/git_target` in {}: {e}",
            ws_canon.display()
        )
    })
}

fn cleanup_failed_materialization(dst_canon: &Path, dst_existed_before: bool) {
    if dst_existed_before {
        if let Ok(rd) = std::fs::read_dir(dst_canon) {
            for entry in rd.flatten() {
                let _ = remove_path_or_dir_writable(&entry.path());
            }
        }
    } else {
        let _ = remove_path_or_dir_writable(dst_canon);
    }
}

impl DisposableSandboxDir {
    /// Materialize a standalone VCS sandbox from `source_repo` into a fresh or completely empty
    /// `dest_sandbox_dir` (`[R2-01]`), leaving `source_repo` `100%` untouched (even when
    /// `source_repo` is a linked Git worktree with a `gitdir:` file or a colocated/linked `jj`
    /// workspace), skipping top-level `target/`, stamping a v2 `.exo_sandbox_sentinel` bound to
    /// `dst_canon`, and verifying full VCS ownership before returning.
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

        let dst_existed_before =
            ensure_dest_dir_absent_or_empty(dest_sandbox_dir, "clone_from_source_repo")?;
        if !dst_existed_before {
            std::fs::create_dir_all(dest_sandbox_dir).map_err(|e| {
                format!(
                    "creating disposable sandbox directory {}: {e}",
                    dest_sandbox_dir.display()
                )
            })?;
        }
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
            if !dst_existed_before {
                let _ = std::fs::remove_dir(&dst_canon);
            }
            return Err(format!(
                "refusing to materialize disposable sandbox at ancestor {} of source repository {}",
                dst_canon.display(),
                src_canon.display()
            ));
        }

        let materialize_res: Result<(), String> = (|| {
            let src_state = resolve_source_git_state(&src_canon)?;
            materialize_standalone_git_dir(&src_state, &dst_canon)?;

            let skip_canon = dst_canon.starts_with(&src_canon).then_some(dst_canon.as_path());
            copy_working_tree_for_source_clone(
                &src_canon,
                &dst_canon,
                &src_canon,
                &dst_canon,
                skip_canon,
                0,
            )?;

            stamp_sandbox_sentinel(&dst_canon).map_err(|e| {
                format!(
                    "stamping {EXO_SANDBOX_SENTINEL_FILENAME} in {}: {e}",
                    dst_canon.display()
                )
            })?;
            verify_sandbox_vcs_ownership(&dst_canon)?;
            Ok(())
        })();

        if let Err(err) = materialize_res {
            cleanup_failed_materialization(&dst_canon, dst_existed_before);
            return Err(err);
        }

        Ok(Self::from_verified_canonical_path(dst_canon))
    }

    /// Fork an existing verified standalone sandbox (`parent_sandbox_root`) into a fresh or
    /// completely empty `fresh_child_ws_dir` (`portia-lab flight fork`), copying standalone `.git`
    /// and `.jj`, rewriting `.jj/repo/store/git_target` to `"../../../.git"`, stamping a v2
    /// `.exo_sandbox_sentinel` bound to `fresh_child_ws_dir`, and verifying full VCS ownership.
    pub fn fork_from_sandbox(
        parent_sandbox_root: &Path,
        fresh_child_ws_dir: &Path,
    ) -> Result<Self, String> {
        verify_sandbox_vcs_ownership(parent_sandbox_root)?;
        let parent_canon = parent_sandbox_root.canonicalize().map_err(|e| {
            format!(
                "canonicalizing parent sandbox {}: {e}",
                parent_sandbox_root.display()
            )
        })?;

        let dst_existed_before =
            ensure_dest_dir_absent_or_empty(fresh_child_ws_dir, "fork_from_sandbox")?;
        if !dst_existed_before {
            std::fs::create_dir_all(fresh_child_ws_dir).map_err(|e| {
                format!(
                    "creating forked child sandbox directory {}: {e}",
                    fresh_child_ws_dir.display()
                )
            })?;
        }
        let child_canon = fresh_child_ws_dir.canonicalize().map_err(|e| {
            format!(
                "canonicalizing forked child sandbox directory {}: {e}",
                fresh_child_ws_dir.display()
            )
        })?;
        if child_canon == parent_canon {
            return Err(format!(
                "refusing to fork disposable sandbox {} onto itself",
                parent_canon.display()
            ));
        }
        if parent_canon.starts_with(&child_canon) {
            if !dst_existed_before {
                let _ = std::fs::remove_dir(&child_canon);
            }
            return Err(format!(
                "refusing to fork disposable sandbox into ancestor {} of parent {}",
                child_canon.display(),
                parent_canon.display()
            ));
        }

        let fork_res: Result<(), String> = (|| {
            let skip_canon = child_canon
                .starts_with(&parent_canon)
                .then_some(child_canon.as_path());
            copy_sandbox_tree_for_fork(
                &parent_canon,
                &child_canon,
                &parent_canon,
                &child_canon,
                skip_canon,
                0,
            )?;
            normalize_jj_git_target_to_standalone_dot_git(&child_canon)?;
            stamp_sandbox_sentinel(&child_canon).map_err(|e| {
                format!(
                    "stamping {EXO_SANDBOX_SENTINEL_FILENAME} in forked child {}: {e}",
                    child_canon.display()
                )
            })?;
            verify_sandbox_vcs_ownership(&child_canon)?;
            Ok(())
        })();

        if let Err(err) = fork_res {
            cleanup_failed_materialization(&child_canon, dst_existed_before);
            return Err(err);
        }

        Ok(Self::from_verified_canonical_path(child_canon))
    }
}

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
                if existing_meta.file_type().is_dir() && !existing_meta.file_type().is_symlink() {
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
