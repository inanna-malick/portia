//! Structured `.exo_sandbox_sentinel` v2 ownership receipts and standalone VCS topology
//! verification (`[R2-01]`: rejecting linked Git worktree `gitdir:` files, `common_dir` escapes,
//! `objects/info/alternates`, `core.worktree` overrides, linked `.jj/repo` pointer files,
//! escaping `.jj/repo/store/git_target` targets, and forged/copied sentinel receipts).

use super::{
    open_local_gix_repo, remove_path_or_dir_writable, validate_link_target_stays_within_root,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Sentinel filename stamped at the root of every disposable sandbox workspace (`S-1`).
pub const EXO_SANDBOX_SENTINEL_FILENAME: &str = ".exo_sandbox_sentinel";

/// Canonical JSON schema identifier for `.exo_sandbox_sentinel` ownership receipts (`[R2-01]`).
pub const EXO_SANDBOX_SENTINEL_SCHEMA_V2: &str = "portia-exo-disposable-sandbox-v2";

static SENTINEL_NONCE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Structured v2 JSON ownership receipt stamped at `<sandbox>/.exo_sandbox_sentinel` (`[R2-01]`).
///
/// Binds the sentinel strictly to `canonical_sandbox_root` so copying `.exo_sandbox_sentinel`
/// from sandbox A into another checkout B fails closed on `open_existing` / `verify_sandbox_vcs_ownership`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExoSandboxSentinelV2 {
    pub schema: String,
    pub canonical_sandbox_root: String,
    pub created_nonce: String,
}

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
/// 1. Materializing a standalone VCS copy of [`FlightWorkspaceSource`] / `source_repo` into a
///    fresh empty directory and stamping [`.exo_sandbox_sentinel`](EXO_SANDBOX_SENTINEL_FILENAME)
///    ([`Self::from_flight_workspace_source`], [`Self::clone_from_source_repo`], [`Self::fork_from_sandbox`]),
/// 2. Opening an existing sandbox directory verified via [`verify_sandbox_vcs_ownership`]
///    ([`Self::open_existing`]) or container `/app` via [`Self::for_container_guest`], or
/// 3. A live [`tempfile::TempDir`] in tests ([`Self::from_tempdir`] / [`Self::in_tempdir`]).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DisposableSandboxDir(PathBuf);

fn generate_sentinel_nonce(canon_dir: &Path) -> String {
    let seq = SENTINEL_NONCE_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos());
    let mut hasher = Sha256::new();
    hasher.update(pid.to_le_bytes());
    hasher.update(seq.to_le_bytes());
    hasher.update(nanos.to_le_bytes());
    hasher.update(canon_dir.as_os_str().as_encoded_bytes());
    let digest = hex::encode(hasher.finalize());
    digest[..32].to_string()
}

pub(super) fn stamp_sandbox_sentinel(dir: &Path) -> std::io::Result<()> {
    let canon = dir.canonicalize()?;
    if verify_sentinel_receipt(&canon).is_ok() {
        return Ok(());
    }
    let canon_str = canon.to_str().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "sandbox root {} is not valid UTF-8 for {EXO_SANDBOX_SENTINEL_FILENAME}",
                canon.display()
            ),
        )
    })?;
    let sentinel_path = canon.join(EXO_SANDBOX_SENTINEL_FILENAME);
    if let Ok(meta) = std::fs::symlink_metadata(&sentinel_path) {
        let ft = meta.file_type();
        if ft.is_symlink() || ft.is_dir() {
            remove_path_or_dir_writable(&sentinel_path)?;
        }
    }
    let receipt = ExoSandboxSentinelV2 {
        schema: EXO_SANDBOX_SENTINEL_SCHEMA_V2.to_string(),
        canonical_sandbox_root: canon_str.to_string(),
        created_nonce: generate_sentinel_nonce(&canon),
    };
    let mut payload = serde_json::to_vec_pretty(&receipt)
        .map_err(|e| std::io::Error::other(format!("serializing sentinel v2 JSON: {e}")))?;
    payload.push(b'\n');
    std::fs::write(sentinel_path, payload)
}

pub(super) fn ensure_dest_dir_absent_or_empty(
    dest_dir: &Path,
    op_label: &str,
) -> Result<bool, String> {
    match std::fs::symlink_metadata(dest_dir) {
        Ok(meta) => {
            let ft = meta.file_type();
            if ft.is_symlink() {
                return Err(format!(
                    "refusing to {op_label} into symlink destination {}",
                    dest_dir.display()
                ));
            }
            if !ft.is_dir() {
                return Err(format!(
                    "refusing to {op_label} into non-directory destination {}",
                    dest_dir.display()
                ));
            }
            let mut rd = std::fs::read_dir(dest_dir).map_err(|e| {
                format!(
                    "reading destination directory {} before {op_label}: {e}",
                    dest_dir.display()
                )
            })?;
            if rd.next().is_some() {
                return Err(format!(
                    "refusing to materialize into non-empty directory {} during {op_label}",
                    dest_dir.display()
                ));
            }
            Ok(true)
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(format!(
            "inspecting destination directory {} before {op_label}: {e}",
            dest_dir.display(),
            e = err
        )),
    }
}

pub(super) fn verify_sentinel_receipt(dst_canon: &Path) -> Result<ExoSandboxSentinelV2, String> {
    let sentinel_path = dst_canon.join(EXO_SANDBOX_SENTINEL_FILENAME);
    let meta = std::fs::symlink_metadata(&sentinel_path).map_err(|_| {
        format!(
            "refusing to open {} as DisposableSandboxDir: missing `{EXO_SANDBOX_SENTINEL_FILENAME}` (pass operator repos via FlightWorkspaceSource::SourceRepoToClone so they are cloned into <run_dir>/workspace)",
            dst_canon.display()
        )
    })?;
    let ft = meta.file_type();
    if ft.is_symlink() || !ft.is_file() {
        return Err(format!(
            "refusing sandbox {}: `{EXO_SANDBOX_SENTINEL_FILENAME}` must be a regular file (never a symlink or directory)",
            dst_canon.display()
        ));
    }
    let raw_bytes = std::fs::read(&sentinel_path).map_err(|e| {
        format!(
            "reading `{EXO_SANDBOX_SENTINEL_FILENAME}` in {}: {e}",
            dst_canon.display()
        )
    })?;
    let receipt: ExoSandboxSentinelV2 = serde_json::from_slice(&raw_bytes).map_err(|e| {
        format!(
            "invalid or legacy `{EXO_SANDBOX_SENTINEL_FILENAME}` in {} (expected `{EXO_SANDBOX_SENTINEL_SCHEMA_V2}` JSON): {e}",
            dst_canon.display()
        )
    })?;
    if receipt.schema != EXO_SANDBOX_SENTINEL_SCHEMA_V2 {
        return Err(format!(
            "unsupported `{EXO_SANDBOX_SENTINEL_FILENAME}` schema {:?} in {} (expected {:?})",
            receipt.schema,
            dst_canon.display(),
            EXO_SANDBOX_SENTINEL_SCHEMA_V2
        ));
    }
    if receipt.created_nonce.trim().is_empty() {
        return Err(format!(
            "invalid `{EXO_SANDBOX_SENTINEL_FILENAME}` in {}: empty `created_nonce`",
            dst_canon.display()
        ));
    }
    if Path::new(&receipt.canonical_sandbox_root) != dst_canon {
        return Err(format!(
            "refusing forged or copied `{EXO_SANDBOX_SENTINEL_FILENAME}` in {}: sentinel `canonical_sandbox_root` is {:?}, which does not match {}",
            dst_canon.display(),
            receipt.canonical_sandbox_root,
            dst_canon.display()
        ));
    }
    Ok(receipt)
}

fn verify_no_escaping_symlinks_in_tree(
    tree_root: &Path,
    allowed_boundary_canon: &Path,
    tree_label: &str,
) -> Result<(), String> {
    for entry_res in walkdir::WalkDir::new(tree_root).follow_links(false) {
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) => {
                if err
                    .io_error()
                    .is_some_and(|ioe| ioe.kind() == std::io::ErrorKind::PermissionDenied)
                {
                    continue;
                }
                return Err(format!(
                    "walking {tree_label} tree {}: {err}",
                    tree_root.display()
                ));
            }
        };
        if !entry.file_type().is_symlink() {
            continue;
        }
        let full_p = entry.path();
        let rel_to_boundary = full_p.strip_prefix(allowed_boundary_canon).map_err(|e| {
            format!(
                "{tree_label} symlink {} escaped boundary {}: {e}",
                full_p.display(),
                allowed_boundary_canon.display()
            )
        })?;
        let parent_depth = rel_to_boundary.components().count().saturating_sub(1);
        let link_target = std::fs::read_link(full_p).map_err(|e| {
            format!(
                "reading symlink {} inside {tree_label}: {e}",
                full_p.display()
            )
        })?;
        validate_link_target_stays_within_root(&link_target, parent_depth).map_err(|detail| {
            format!(
                "escaping symlink {} -> {:?} inside {tree_label}: {detail}",
                full_p.display(),
                link_target
            )
        })?;
        if let Ok(resolved) = full_p.canonicalize() {
            if !resolved.starts_with(allowed_boundary_canon) {
                return Err(format!(
                    "symlink {} inside {tree_label} resolves to {} outside {}",
                    full_p.display(),
                    resolved.display(),
                    allowed_boundary_canon.display()
                ));
            }
        }
    }
    Ok(())
}

pub(super) fn decode_jj_path_bytes(bytes: &[u8]) -> Result<PathBuf, String> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt as _;
        Ok(PathBuf::from(std::ffi::OsStr::from_bytes(bytes)))
    }
    #[cfg(not(unix))]
    {
        let s = std::str::from_utf8(bytes)
            .map_err(|e| format!("invalid UTF-8 path in jj store file: {e}"))?;
        Ok(PathBuf::from(s))
    }
}

/// Verify that `dst_canon` owns a completely standalone `.git` directory (and standalone `.jj`
/// directory if present) with zero `gitdir:` pointer files, zero `common_dir` / `core.worktree`
/// escapes, zero `objects/info/alternates`, zero linked `.jj/repo` pointer files, and zero
/// escaping `.jj/repo/store/git_target` or VCS symlinks (`[R2-01]`).
pub(super) fn verify_standalone_vcs_topology(dst_canon: &Path) -> Result<(), String> {
    if !dst_canon.is_dir() {
        return Err(format!(
            "sandbox workspace {} is not a directory",
            dst_canon.display()
        ));
    }

    let expected_git_dir = dst_canon.join(".git");
    let git_meta = std::fs::symlink_metadata(&expected_git_dir).map_err(|e| {
        format!(
            "sandbox {} does not contain a standalone `.git` directory: {e}",
            dst_canon.display()
        )
    })?;
    let git_ft = git_meta.file_type();
    if git_ft.is_symlink() || !git_ft.is_dir() {
        return Err(format!(
            "refusing sandbox {}: `.git` is not a real standalone directory (linked Git worktree `gitdir:` pointer files and symlinks are forbidden)",
            dst_canon.display()
        ));
    }

    if std::fs::symlink_metadata(expected_git_dir.join("commondir")).is_ok() {
        return Err(format!(
            "refusing sandbox {}: `.git/commondir` linked-worktree pointer is forbidden",
            dst_canon.display()
        ));
    }
    for alt_rel in ["objects/info/alternates", "objects/info/http-alternates"] {
        if std::fs::symlink_metadata(expected_git_dir.join(alt_rel)).is_ok() {
            return Err(format!(
                "refusing sandbox {}: `.git/{alt_rel}` shared object store pointer is forbidden",
                dst_canon.display()
            ));
        }
    }
    verify_no_escaping_symlinks_in_tree(&expected_git_dir, &expected_git_dir, ".git")?;

    let repo = open_local_gix_repo(dst_canon)?;
    let actual_git_dir = repo.git_dir().canonicalize().map_err(|e| {
        format!(
            "canonicalizing resolved git_dir {} for {}: {e}",
            repo.git_dir().display(),
            dst_canon.display()
        )
    })?;
    if actual_git_dir != expected_git_dir {
        return Err(format!(
            "refusing sandbox {}: resolved git_dir {} escapes standalone {}",
            dst_canon.display(),
            actual_git_dir.display(),
            expected_git_dir.display()
        ));
    }
    let actual_common_dir = repo.common_dir().canonicalize().map_err(|e| {
        format!(
            "canonicalizing resolved common_dir {} for {}: {e}",
            repo.common_dir().display(),
            dst_canon.display()
        )
    })?;
    if actual_common_dir != expected_git_dir {
        return Err(format!(
            "refusing sandbox {}: resolved common_dir {} escapes standalone {}",
            dst_canon.display(),
            actual_common_dir.display(),
            expected_git_dir.display()
        ));
    }
    let Some(work_dir) = repo.workdir() else {
        return Err(format!(
            "refusing sandbox {}: repository resolved as bare without a work_dir",
            dst_canon.display()
        ));
    };
    let actual_work_dir = work_dir.canonicalize().map_err(|e| {
        format!(
            "canonicalizing resolved work_dir {} for {}: {e}",
            work_dir.display(),
            dst_canon.display()
        )
    })?;
    if actual_work_dir != dst_canon {
        return Err(format!(
            "refusing sandbox {}: resolved work_dir {} (`core.worktree`) does not match {}",
            dst_canon.display(),
            actual_work_dir.display(),
            dst_canon.display()
        ));
    }

    let jj_dir = dst_canon.join(".jj");
    if let Ok(jj_meta) = std::fs::symlink_metadata(&jj_dir) {
        let jj_ft = jj_meta.file_type();
        if jj_ft.is_symlink() || !jj_ft.is_dir() {
            return Err(format!(
                "refusing sandbox {}: `.jj` must be a real directory (never a file or symlink)",
                dst_canon.display()
            ));
        }
        let jj_repo_dir = jj_dir.join("repo");
        let jj_repo_meta = std::fs::symlink_metadata(&jj_repo_dir).map_err(|e| {
            format!(
                "refusing sandbox {}: `.jj/repo` missing or unreadable: {e}",
                dst_canon.display()
            )
        })?;
        let jj_repo_ft = jj_repo_meta.file_type();
        if jj_repo_ft.is_symlink() || !jj_repo_ft.is_dir() {
            return Err(format!(
                "refusing sandbox {}: `.jj/repo` is not a real directory (linked `jj` workspace pointer files and symlinks are forbidden)",
                dst_canon.display()
            ));
        }
        verify_no_escaping_symlinks_in_tree(&jj_dir, dst_canon, ".jj")?;

        let git_target_file = jj_repo_dir.join("store/git_target");
        if let Ok(gt_meta) = std::fs::symlink_metadata(&git_target_file) {
            let gt_ft = gt_meta.file_type();
            if gt_ft.is_symlink() || !gt_ft.is_file() {
                return Err(format!(
                    "refusing sandbox {}: `.jj/repo/store/git_target` must be a regular file",
                    dst_canon.display()
                ));
            }
            let gt_bytes = std::fs::read(&git_target_file).map_err(|e| {
                format!(
                    "reading `.jj/repo/store/git_target` in {}: {e}",
                    dst_canon.display()
                )
            })?;
            let gt_rel_or_abs = decode_jj_path_bytes(&gt_bytes)?;
            let resolved_target = jj_repo_dir
                .join("store")
                .join(&gt_rel_or_abs)
                .canonicalize()
                .map_err(|e| {
                    format!(
                        "resolving `.jj/repo/store/git_target` ({:?}) in {}: {e}",
                        gt_rel_or_abs,
                        dst_canon.display()
                    )
                })?;
            if resolved_target != expected_git_dir {
                return Err(format!(
                    "refusing sandbox {}: `.jj/repo/store/git_target` resolves to {} outside standalone {}",
                    dst_canon.display(),
                    resolved_target.display(),
                    expected_git_dir.display()
                ));
            }
        }
    }

    Ok(())
}

const HEALED_JJ_REPO_CONFIG_TOML: &[u8] =
    b"[snapshot]\nauto-track = \"none()\"\nmax-new-file-size = \"64MiB\"\n";

fn is_jj_cli_migrated_config_link_target(target: &Path) -> bool {
    let comps: Vec<String> = target
        .components()
        .filter_map(|c| match c {
            std::path::Component::Normal(s) => s.to_str().map(str::to_owned),
            std::path::Component::Prefix(_)
            | std::path::Component::RootDir
            | std::path::Component::CurDir
            | std::path::Component::ParentDir => None,
        })
        .collect();
    if comps.len() < 4 {
        return false;
    }
    let n = comps.len();
    let hex_id = &comps[n - 2];
    comps[n - 4] == "jj"
        && comps[n - 3] == "repos"
        && comps[n - 1] == "config.toml"
        && hex_id.len() >= 8
        && hex_id.bytes().all(|b| b.is_ascii_hexdigit())
}

fn heal_jj_cli_migrated_repo_config_in_owned_sandbox(dst_canon: &Path) -> Result<(), String> {
    let jj_dir = dst_canon.join(".jj");
    let Ok(jj_meta) = std::fs::symlink_metadata(&jj_dir) else {
        return Ok(());
    };
    if jj_meta.file_type().is_symlink() || !jj_meta.file_type().is_dir() {
        return Ok(());
    }
    let jj_repo_dir = jj_dir.join("repo");
    let Ok(repo_meta) = std::fs::symlink_metadata(&jj_repo_dir) else {
        return Ok(());
    };
    if repo_meta.file_type().is_symlink() || !repo_meta.file_type().is_dir() {
        return Ok(());
    }
    let cfg_path = jj_repo_dir.join("config.toml");
    let Ok(cfg_meta) = std::fs::symlink_metadata(&cfg_path) else {
        return Ok(());
    };
    if !cfg_meta.file_type().is_symlink() {
        return Ok(());
    }
    let link_target = std::fs::read_link(&cfg_path)
        .map_err(|e| format!("reading `.jj/repo/config.toml` symlink in {}: {e}", dst_canon.display()))?;
    if !is_jj_cli_migrated_config_link_target(&link_target) {
        return Ok(());
    }
    std::fs::remove_file(&cfg_path).map_err(|e| {
        format!(
            "removing `jj`-migrated `.jj/repo/config.toml` symlink in {}: {e}",
            dst_canon.display()
        )
    })?;
    std::fs::write(&cfg_path, HEALED_JJ_REPO_CONFIG_TOML).map_err(|e| {
        format!(
            "materializing standalone `.jj/repo/config.toml` in {}: {e}",
            dst_canon.display()
        )
    })
}

/// Verify both `.exo_sandbox_sentinel` v2 ownership (`canonical_sandbox_root == dst_canon`) AND
/// standalone `.git` / `.jj` VCS topology before any index, `HEAD`, `.jj`, or working-tree write (`[R2-01]`).
pub fn verify_sandbox_vcs_ownership(sandbox_dir: &Path) -> Result<(), String> {
    let meta = std::fs::symlink_metadata(sandbox_dir).map_err(|_| {
        format!(
            "disposable sandbox directory {} does not exist",
            sandbox_dir.display()
        )
    })?;
    if !meta.is_dir() && !meta.file_type().is_symlink() {
        return Err(format!(
            "disposable sandbox path {} is not a directory",
            sandbox_dir.display()
        ));
    }
    let dst_canon = sandbox_dir.canonicalize().map_err(|e| {
        format!(
            "canonicalizing disposable sandbox directory {}: {e}",
            sandbox_dir.display()
        )
    })?;
    let _receipt = verify_sentinel_receipt(&dst_canon)?;
    heal_jj_cli_migrated_repo_config_in_owned_sandbox(&dst_canon)?;
    verify_standalone_vcs_topology(&dst_canon)
}

/// Gate `VcsGuestOp` execution across both host sandboxes (requiring a pre-existing valid v2
/// `.exo_sandbox_sentinel` + standalone VCS topology) and isolated container `/app` (verifying
/// standalone `/app/.git` topology first before stamping `/app/.exo_sandbox_sentinel` if absent).
pub(in crate::sandbox::guest_exec) fn ensure_guest_or_sandbox_vcs_ownership(
    repo_root: &Path,
) -> Result<(), String> {
    let canon = repo_root.canonicalize().map_err(|e| {
        format!(
            "canonicalizing VCS workspace {}: {e}",
            repo_root.display()
        )
    })?;
    if (repo_root == Path::new("/app") || canon == Path::new("/app"))
        && std::fs::symlink_metadata(canon.join(EXO_SANDBOX_SENTINEL_FILENAME)).is_err()
    {
        let _ = DisposableSandboxDir::for_container_guest(&canon)?;
        return Ok(());
    }
    verify_sandbox_vcs_ownership(&canon)
}

impl DisposableSandboxDir {
    #[inline]
    pub(super) fn from_verified_canonical_path(canon: PathBuf) -> Self {
        Self(canon)
    }

    /// Re-verify `.exo_sandbox_sentinel` v2 ownership and standalone `.git` / `.jj` topology.
    pub fn verify_vcs_ownership(&self) -> Result<(), String> {
        verify_sandbox_vcs_ownership(&self.0)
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
                verify_sandbox_vcs_ownership(existing.as_path())?;
                let same_dir = dest_sandbox_dir == existing.as_path()
                    || dest_sandbox_dir.canonicalize().ok().as_deref() == Some(existing.as_path());
                if same_dir {
                    Ok(existing.clone())
                } else {
                    Self::clone_from_source_repo(existing.as_path(), dest_sandbox_dir)
                }
            }
        }
    }

    /// Attach to an existing disposable sandbox directory, verifying both its v2
    /// `.exo_sandbox_sentinel` (`canonical_sandbox_root == dst_canon`) and standalone VCS topology.
    pub fn open_existing(sandbox_dir: impl AsRef<Path>) -> Result<Self, String> {
        let raw = sandbox_dir.as_ref();
        verify_sandbox_vcs_ownership(raw)?;
        let canon = raw.canonicalize().map_err(|e| {
            format!(
                "canonicalizing disposable sandbox directory {}: {e}",
                raw.display()
            )
        })?;
        Ok(Self(canon))
    }

    /// Explicit container-guest constructor accepting either container `/app` (after verifying
    /// standalone `/app/.git` topology with zero escaping symlinks/`alternates`) or an already-stamped
    /// disposable sandbox directory (`portia-exo-guest preinit-reset`).
    pub fn for_container_guest(workdir: impl AsRef<Path>) -> Result<Self, String> {
        let raw = workdir.as_ref();
        if std::fs::symlink_metadata(raw.join(EXO_SANDBOX_SENTINEL_FILENAME)).is_ok() {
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
            verify_standalone_vcs_topology(&canon)?;
            stamp_sandbox_sentinel(&canon).map_err(|e| {
                format!(
                    "stamping `{EXO_SANDBOX_SENTINEL_FILENAME}` in container workspace {}: {e}",
                    canon.display()
                )
            })?;
            verify_sandbox_vcs_ownership(&canon)?;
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
        if std::fs::symlink_metadata(cand_canon.join(".git")).is_ok()
            || std::fs::symlink_metadata(cand_canon.join(".jj")).is_ok()
        {
            verify_standalone_vcs_topology(&cand_canon).map_err(|detail| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, detail)
            })?;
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
