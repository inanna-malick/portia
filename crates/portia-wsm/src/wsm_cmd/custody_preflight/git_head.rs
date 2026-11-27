use super::*;

fn is_valid_git_oid_hex(s: &str) -> bool {
    (7..=64).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn resolve_gitdir_head_hex(git_dir: &Path) -> Result<String> {
    let head_path = git_dir.join("HEAD");
    let raw_head = fs::read_to_string(&head_path)
        .with_context(|| format!("failed reading git HEAD at {}", head_path.display()))?;
    let trimmed = raw_head.trim();
    if let Some(rest) = trimmed.strip_prefix("ref:") {
        let rel_ref = rest.trim();
        ensure!(
            !rel_ref.is_empty(),
            "empty symbolic ref in {}",
            head_path.display()
        );
        ensure!(
            rel_ref.starts_with("refs/")
                && Path::new(rel_ref)
                    .components()
                    .all(|part| matches!(part, Component::Normal(_))),
            "invalid symbolic reference: {rel_ref}"
        );
        let common_dir = match fs::read_to_string(git_dir.join("commondir")) {
            Ok(path) => git_dir.join(path.trim()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => git_dir.to_path_buf(),
            Err(err) => return Err(err.into()),
        };
        let loose_ref = common_dir.join(rel_ref);
        if loose_ref.is_file() {
            let oid = fs::read_to_string(&loose_ref)
                .with_context(|| format!("failed reading ref {}", loose_ref.display()))?;
            let oid_trimmed = oid.trim().to_ascii_lowercase();
            ensure!(
                is_valid_git_oid_hex(&oid_trimmed),
                "invalid git commit OID {oid_trimmed:?} in {}",
                loose_ref.display()
            );
            return Ok(oid_trimmed);
        }
        let packed_refs = common_dir.join("packed-refs");
        if packed_refs.is_file() {
            let packed = fs::read_to_string(&packed_refs)
                .with_context(|| format!("failed reading {}", packed_refs.display()))?;
            for line in packed.lines() {
                let line = line.trim();
                if line.is_empty() || line.starts_with('#') || line.starts_with('^') {
                    continue;
                }
                if let Some((oid, name)) = line.split_once(' ') {
                    if name.trim() == rel_ref && is_valid_git_oid_hex(oid.trim()) {
                        return Ok(oid.trim().to_ascii_lowercase());
                    }
                }
            }
        }
        bail!(
            "unborn or missing git ref {rel_ref:?} referenced by {}",
            head_path.display()
        );
    }
    let hex = trimmed.to_ascii_lowercase();
    ensure!(
        is_valid_git_oid_hex(&hex),
        "invalid detached git HEAD {trimmed:?} in {}",
        head_path.display()
    );
    Ok(hex)
}

pub(crate) fn resolve_wsm_git_head(wsm_repo_dir: &Path) -> Result<String> {
    ensure!(
        wsm_repo_dir.is_dir(),
        "wsm_repo_dir does not exist or is not a directory: {}",
        wsm_repo_dir.display()
    );
    let dot_git = wsm_repo_dir.join(".git");
    if dot_git.is_dir() {
        return resolve_gitdir_head_hex(&dot_git);
    }
    if dot_git.is_file() {
        let raw = fs::read_to_string(&dot_git).with_context(|| {
            format!("failed reading worktree .git pointer {}", dot_git.display())
        })?;
        if let Some(target) = raw.trim().strip_prefix("gitdir:") {
            let target_path = Path::new(target.trim());
            let resolved = if target_path.is_absolute() {
                target_path.to_path_buf()
            } else {
                wsm_repo_dir.join(target_path)
            };
            return resolve_gitdir_head_hex(&resolved);
        }
        bail!("invalid .git file pointer at {}", dot_git.display());
    }
    if wsm_repo_dir.join("HEAD").is_file() && wsm_repo_dir.join("objects").is_dir() {
        return resolve_gitdir_head_hex(wsm_repo_dir);
    }
    bail!(
        "wsm_repo_dir {} is not a git repository (missing .git)",
        wsm_repo_dir.display()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linked_checkout_resolves_common_loose_then_packed_branch() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let checkout = tmp.path().join("checkout");
        let common = tmp.path().join("metadata");
        let admin = common.join("worktrees/checkout");
        fs::create_dir_all(&checkout)?;
        fs::create_dir_all(&admin)?;
        fs::create_dir_all(common.join("refs/heads"))?;
        fs::write(
            checkout.join(".git"),
            "gitdir: ../metadata/worktrees/checkout\n",
        )?;
        fs::write(admin.join("commondir"), "../..\n")?;
        fs::write(admin.join("HEAD"), "ref: refs/heads/lab\n")?;
        let loose = "1".repeat(40);
        let packed = "2".repeat(40);
        fs::write(
            common.join("packed-refs"),
            format!("{packed} refs/heads/lab\n"),
        )?;
        fs::write(common.join("refs/heads/lab"), &loose)?;
        assert_eq!(resolve_wsm_git_head(&checkout)?, loose);
        fs::remove_file(common.join("refs/heads/lab"))?;
        assert_eq!(resolve_wsm_git_head(&checkout)?, packed);
        fs::write(admin.join("HEAD"), "ref: refs/../HEAD\n")?;
        assert!(resolve_wsm_git_head(&checkout).is_err());
        Ok(())
    }
}
