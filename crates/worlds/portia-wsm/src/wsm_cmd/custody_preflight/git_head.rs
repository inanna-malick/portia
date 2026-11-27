use super::*;
use flate2::read::ZlibDecoder;
use std::io::ErrorKind;

const MAX_HOPS: usize = 8;

fn full_oid(hex: &str) -> Result<String> {
    ensure!(
        matches!(hex.len(), 40 | 64) && hex.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "invalid full git OID: {hex:?}"
    );
    Ok(hex.to_ascii_lowercase())
}

fn read_optional(path: &Path) -> Result<Option<String>> {
    match fs::read_to_string(path) {
        Ok(contents) => Ok(Some(contents)),
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err).with_context(|| format!("failed reading {}", path.display())),
    }
}

fn read_ref(git_dir: &Path, common_dir: &Path, name: &str) -> Result<String> {
    ensure!(
        name.starts_with("refs/")
            && Path::new(name)
                .components()
                .all(|part| matches!(part, Component::Normal(_))),
        "invalid symbolic reference: {name}"
    );
    if let Some(value) = read_optional(&git_dir.join(name))? {
        return Ok(value);
    }
    if git_dir != common_dir {
        if let Some(value) = read_optional(&common_dir.join(name))? {
            return Ok(value);
        }
    }
    if let Some(packed) = read_optional(&common_dir.join("packed-refs"))? {
        let mut lines = packed.lines();
        while let Some(line) = lines.next() {
            if let Some((hex, packed_name)) = line.split_once(' ') {
                if packed_name == name {
                    let oid = full_oid(hex)?;
                    return match lines.next().and_then(|next| next.strip_prefix('^')) {
                        Some(peeled) => full_oid(peeled),
                        None => Ok(oid),
                    };
                }
            }
        }
    }
    bail!("unborn or missing git ref {name:?}")
}

fn loose_tag_target(common_dir: &Path, oid: &str) -> Result<Option<String>> {
    let (dir, file) = oid.split_at(2);
    let path = common_dir.join("objects").join(dir).join(file);
    let object = match fs::File::open(&path) {
        Ok(file) => file,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err.into()),
    };
    let mut prefix = Vec::new();
    ZlibDecoder::new(object)
        .take(128)
        .read_to_end(&mut prefix)?;
    let nul = prefix
        .iter()
        .position(|&byte| byte == 0)
        .context("missing loose object header")?;
    let header = std::str::from_utf8(&prefix[..nul])?;
    let (kind, size) = header
        .split_once(' ')
        .context("invalid loose object header")?;
    let size = size.parse::<u64>()?;
    match kind {
        "commit" | "tree" | "blob" => Ok(None),
        "tag" => {
            let body = &prefix[nul + 1..];
            let end = body
                .iter()
                .position(|&byte| byte == b'\n')
                .context("missing tag target line")?;
            ensure!(
                (end as u64) < size,
                "tag target exceeds declared object size"
            );
            let hex = body[..end]
                .strip_prefix(b"object ")
                .context("invalid tag target line")?;
            Ok(Some(full_oid(std::str::from_utf8(hex)?)?))
        }
        _ => bail!("unknown loose object type: {kind:?}"),
    }
}

fn peel_loose_tags(common_dir: &Path, mut oid: String) -> Result<String> {
    let mut hops = 0;
    while let Some(target) = loose_tag_target(common_dir, &oid)
        .with_context(|| format!("failed reading loose git object {oid}"))?
    {
        ensure!(hops < MAX_HOPS, "git tag chain exceeds {MAX_HOPS} hops");
        oid = target;
        hops += 1;
    }
    Ok(oid)
}

fn resolve_gitdir_head_hex(git_dir: &Path) -> Result<String> {
    let head_path = git_dir.join("HEAD");
    let mut value = fs::read_to_string(&head_path)
        .with_context(|| format!("failed reading git HEAD at {}", head_path.display()))?;
    let common_dir = read_optional(&git_dir.join("commondir"))?
        .map_or_else(|| git_dir.to_path_buf(), |path| git_dir.join(path.trim()));
    let mut hops = 0;
    while let Some(name) = value.trim().strip_prefix("ref:") {
        ensure!(
            hops < MAX_HOPS,
            "git symbolic ref chain exceeds {MAX_HOPS} hops"
        );
        value = read_ref(git_dir, &common_dir, name.trim())?;
        hops += 1;
    }
    peel_loose_tags(&common_dir, full_oid(value.trim())?)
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
    use flate2::{write::ZlibEncoder, Compression};
    use std::io::Write;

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
        fs::write(admin.join("HEAD"), "ref: refs/worktree/current\n")?;
        fs::create_dir_all(admin.join("refs/worktree"))?;
        fs::create_dir_all(common.join("refs/worktree"))?;
        let local = admin.join("refs/worktree/current");
        fs::write(&local, "ref: refs/heads/lab\n")?;
        fs::write(common.join("refs/worktree/current"), "3".repeat(40))?;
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
        fs::remove_file(local)?;
        assert_eq!(resolve_wsm_git_head(&checkout)?, "3".repeat(40));
        fs::write(admin.join("HEAD"), "ref: refs/../HEAD\n")?;
        assert!(resolve_wsm_git_head(&checkout).is_err());
        Ok(())
    }

    #[test]
    fn packed_tag_uses_only_its_adjacent_peeled_oid() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let tag = "a".repeat(40);
        let commit = "b".repeat(40);
        let branch = "c".repeat(40);
        fs::write(
            dir.join("packed-refs"),
            format!("{branch} refs/heads/main\n{tag} refs/tags/v1\n^{commit}\n"),
        )?;
        fs::write(dir.join("HEAD"), "ref: refs/tags/v1\n")?;
        assert_eq!(resolve_gitdir_head_hex(dir)?, commit);
        fs::write(dir.join("HEAD"), "ref: refs/heads/main\n")?;
        assert_eq!(resolve_gitdir_head_hex(dir)?, branch);
        fs::write(
            dir.join("packed-refs"),
            format!("{tag} refs/heads/main\n^abc1234\n"),
        )?;
        assert!(resolve_gitdir_head_hex(dir).is_err());
        Ok(())
    }

    fn write_object(dir: &Path, oid: &str, kind: &str, body: &str) -> Result<()> {
        let shard = dir.join("objects").join(&oid[..2]);
        fs::create_dir_all(&shard)?;
        let mut encoder = ZlibEncoder::new(
            fs::File::create(shard.join(&oid[2..]))?,
            Compression::default(),
        );
        write!(encoder, "{kind} {}\0{body}", body.len())?;
        encoder.finish()?;
        Ok(())
    }

    #[test]
    fn nested_loose_tags_peel_from_loose_and_unpeeled_packed_refs() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let commit = "f".repeat(64);
        write_object(dir, &commit, "commit", "message\n")?;
        let mut target = commit.clone();
        for depth in 1..=9 {
            let tag = format!("{depth:064x}");
            let kind = if depth == 1 { "commit" } else { "tag" };
            write_object(
                dir,
                &tag,
                "tag",
                &format!("object {target}\ntype {kind}\ntag t{depth}\n"),
            )?;
            target = tag;
            fs::write(dir.join("HEAD"), "ref: refs/tags/test\n")?;
            fs::create_dir_all(dir.join("refs/tags"))?;
            let loose = dir.join("refs/tags/test");
            fs::write(&loose, &target)?;
            if depth <= 8 {
                assert_eq!(resolve_gitdir_head_hex(dir)?, commit);
            } else {
                assert!(resolve_gitdir_head_hex(dir).is_err());
            }
            fs::remove_file(loose)?;
            fs::write(
                dir.join("packed-refs"),
                format!("{target} refs/tags/test\n"),
            )?;
            if depth <= 8 {
                assert_eq!(resolve_gitdir_head_hex(dir)?, commit);
            } else {
                assert!(resolve_gitdir_head_hex(dir).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn symbolic_chains_accept_eight_links_but_not_nine_or_a_cycle() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        fs::create_dir_all(dir.join("refs/remotes/origin"))?;
        fs::write(dir.join("HEAD"), "ref: refs/remotes/origin/HEAD")?;
        let mut tip = dir.join("refs/remotes/origin/HEAD");
        for depth in 2..=8 {
            let name = format!("refs/remotes/origin/branch-{depth}");
            fs::write(tip, format!("ref: {name}"))?;
            tip = dir.join(name);
        }
        fs::write(&tip, "A".repeat(64))?;
        assert_eq!(resolve_gitdir_head_hex(dir)?, "a".repeat(64));
        fs::write(&tip, "ref: refs/remotes/origin/main")?;
        fs::write(dir.join("refs/remotes/origin/main"), "b".repeat(40))?;
        assert!(resolve_gitdir_head_hex(dir).is_err());
        fs::write(
            dir.join("refs/remotes/origin/HEAD"),
            "ref: refs/remotes/origin/HEAD",
        )?;
        assert!(resolve_gitdir_head_hex(dir).is_err());
        Ok(())
    }

    #[test]
    fn detached_head_requires_full_hex_oid() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        for len in [7, 39, 40, 41, 63, 64, 65] {
            fs::write(tmp.path().join("HEAD"), "F".repeat(len))?;
            assert_eq!(
                resolve_gitdir_head_hex(tmp.path()).is_ok(),
                matches!(len, 40 | 64),
                "length {len}"
            );
        }
        fs::write(tmp.path().join("HEAD"), "g".repeat(40))?;
        assert!(resolve_gitdir_head_hex(tmp.path()).is_err());
        Ok(())
    }
}
