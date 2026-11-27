use super::*;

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

pub(super) fn copy_working_tree_for_source_clone(
    src_root_canon: &Path,
    dst_root_canon: &Path,
    cur_src: &Path,
    cur_dst: &Path,
    skip_canons: &[PathBuf],
    rel_depth: usize,
) -> Result<(), String> {
    std::fs::create_dir_all(cur_dst).map_err(|e| format!("creating {}: {e}", cur_dst.display()))?;
    let rd =
        std::fs::read_dir(cur_src).map_err(|e| format!("reading {}: {e}", cur_src.display()))?;
    for entry_res in rd {
        let entry =
            entry_res.map_err(|e| format!("reading entry in {}: {e}", cur_src.display()))?;
        let name_os = entry.file_name();
        if let Some(name) = name_os.to_str() {
            // Strip `.git` (including nested submodule `.git` pointer files!), `.jj`,
            // `.exo_workspaces`, `.exo_sandbox_sentinel`, and transient `.exo_stage.` /
            // `.exo_materialize_lock.` markers at all depths, plus top-level build and dependency caches
            // so multi-GB Rust build artifacts are never copied from operator checkouts.
            if matches!(
                name,
                ".git" | ".jj" | ".exo_workspaces" | EXO_SANDBOX_SENTINEL_FILENAME
            ) || name.starts_with(".exo_stage.")
                || name.starts_with(".exo_materialize_lock.")
            {
                continue;
            }
            if rel_depth == 0 && is_top_level_build_or_cache(name) {
                continue;
            }
        }
        let src_path = entry.path();
        if !skip_canons.is_empty() {
            if let Ok(sc) = src_path.canonicalize() {
                if skip_canons.iter().any(|skip| skip == &sc) {
                    continue;
                }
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
                skip_canons,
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

pub(super) fn copy_sandbox_tree_for_fork(
    parent_root_canon: &Path,
    child_root_canon: &Path,
    cur_src: &Path,
    cur_dst: &Path,
    skip_canons: &[PathBuf],
    rel_depth: usize,
) -> Result<(), String> {
    std::fs::create_dir_all(cur_dst).map_err(|e| format!("creating {}: {e}", cur_dst.display()))?;
    let rd =
        std::fs::read_dir(cur_src).map_err(|e| format!("reading {}: {e}", cur_src.display()))?;
    for entry_res in rd {
        let entry =
            entry_res.map_err(|e| format!("reading entry in {}: {e}", cur_src.display()))?;
        let name_os = entry.file_name();
        if let Some(name) = name_os.to_str() {
            if name.starts_with(".exo_stage.") || name.starts_with(".exo_materialize_lock.") {
                continue;
            }
            if rel_depth == 0
                && (matches!(name, ".exo_workspaces" | EXO_SANDBOX_SENTINEL_FILENAME)
                    || is_top_level_build_or_cache(name))
            {
                continue;
            }
        }
        let src_path = entry.path();
        if !skip_canons.is_empty() {
            if let Ok(sc) = src_path.canonicalize() {
                if skip_canons.iter().any(|skip| skip == &sc) {
                    continue;
                }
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
                skip_canons,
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
