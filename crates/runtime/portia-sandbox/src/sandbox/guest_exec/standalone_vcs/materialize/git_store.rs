use super::*;

pub(super) struct ResolvedSourceGitState {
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

pub(super) fn resolve_source_git_state(src_canon: &Path) -> Result<ResolvedSourceGitState, String> {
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
        let head_oid = source_git
            .head_id()
            .map_err(|e| {
                format!(
                    "resolving HEAD commit in source repository {}: {e}",
                    src_canon.display()
                )
            })?
            .detach();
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
                std::fs::copy(&src_p, &dst_p).map_err(|e| {
                    format!("copying {} -> {}: {e}", src_p.display(), dst_p.display())
                })?;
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

pub(super) fn materialize_standalone_git_dir(
    src_state: &ResolvedSourceGitState,
    dst_canon: &Path,
) -> Result<(), String> {
    let dst_git_dir = dst_canon.join(".git");
    for sub in [
        "objects/pack",
        "objects/info",
        "refs/heads",
        "refs/tags",
        "info",
    ] {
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
    let _ = super::super::patch_export::read_base_tree_entries(&dst_repo, src_state.head_oid)?;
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
        .map_err(|e| {
            format!(
                "writing standalone .git/index in {}: {e}",
                dst_canon.display()
            )
        })?;

    Ok(())
}
