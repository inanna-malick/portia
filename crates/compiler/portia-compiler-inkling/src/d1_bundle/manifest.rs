//! Single-resolution generation pinning, streaming `64 KiB` SHA-256 member verification against
//! `generation_manifest.json`, and age+count-gated generation pruning (`[R2-15]`).

use super::bundle_io_err;
use crate::InklingCompilerError;
use portia_core::exo::ParquetSafetensorsBundlePaths;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, ErrorKind, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, SystemTime};

/// Canonical `.safetensors` `__metadata__["schema_version"]` shared with `bundle_io.py`.
pub use portia_arch::inkling::d1_bundle::D1_BUNDLE_SCHEMA_VERSION;

/// Generational seal manifest filename inside `<bundle_dir>/generations/gen_<uuid>/` (`R-8`, `[R2-15]`).
pub const D1_GENERATION_MANIFEST_FILENAME: &str = "generation_manifest.json";

pub(crate) const D1_GENERATIONS_DIRNAME: &str = "generations";
pub(crate) const D1_CURRENT_SYMLINK_NAME: &str = "current";
pub(crate) const D1_SHA256_STREAM_BUF_BYTES: usize = 64 * 1024;

/// Minimum number of newest `generations/gen_*` snapshots always retained during publication.
pub const D1_MIN_RETAINED_GENERATIONS: usize = 4;

/// Minimum age before any superseded generation beyond [`D1_MIN_RETAINED_GENERATIONS`] may be pruned,
/// ensuring lock-free concurrent readers that just resolved `current` never hit `ENOENT` mid-open.
pub const D1_MIN_GENERATION_PRUNE_AGE: Duration = Duration::from_secs(60);

pub(crate) const REQUIRED_D1_MEMBER_FILENAMES: [&str; 4] = [
    ParquetSafetensorsBundlePaths::ANCHORS_FILENAME,
    ParquetSafetensorsBundlePaths::ATTN_SPANS_FILENAME,
    ParquetSafetensorsBundlePaths::EXPERT_FIRES_FILENAME,
    ParquetSafetensorsBundlePaths::STATES_FILENAME,
];

const RESOLVE_CURRENT_MAX_ATTEMPTS: usize = 3;

/// Idempotency record persisted inside `generation_manifest.json` so retrying a staged merge
/// or append after `current` switched recognizes the already-committed attempt, heals top-level
/// compatibility links, and returns the existing `AnchorId` assignment without duplicating rows.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct D1CommittedAttemptSpan {
    pub attempt_id: String,
    pub staging_digest_sha256: String,
    pub start_anchor_id: u64,
    pub anchor_count: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub anchor_ids: Vec<u64>,
}

/// Per-generation seal manifest written to `<bundle_dir>/generations/gen_<uuid>/generation_manifest.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct D1GenerationManifest {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub capture_provenance: BTreeMap<u64, portia_core::exo::lab_bridge::D1CaptureProvenance>,
    pub schema_version: String,
    pub generation_uuid: String,
    pub n_anchors: usize,
    pub files: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub committed_attempts: BTreeMap<String, D1CommittedAttemptSpan>,
}

impl D1GenerationManifest {
    pub(super) fn captured_sources(anchors: &[crate::D1AnchorRecord]) -> BTreeMap<u64, portia_core::exo::lab_bridge::D1CaptureProvenance> {
        anchors.iter().filter_map(|anchor| anchor.capture_provenance.clone()
            .map(|source| (anchor.anchor_id.get(), source))).collect()
    }

    pub(super) fn check_anchors(&self, gen_dir: &Path, anchors: &[crate::D1AnchorRecord]) -> Result<(), D1ManifestVerifyError> {
        let manifest_path = gen_dir.join(D1_GENERATION_MANIFEST_FILENAME);
        if self.n_anchors != anchors.len() {
            return Err(D1ManifestVerifyError::AnchorCountMismatch {
                manifest_path, expected_from_manifest: self.n_anchors,
                manifest_n_anchors: self.n_anchors, actual_n_anchors: anchors.len(),
            });
        }
        if self.capture_provenance != Self::captured_sources(anchors) {
            return Err(D1ManifestVerifyError::CorruptBundleManifest {
                manifest_path, detail: "capture provenance differs from anchors.parquet".to_owned(),
            });
        }
        Ok(())
    }
}

/// Summary returned by [` super::validate_d1_bundle_dir `].
#[derive(Debug, Clone, PartialEq)]
pub struct D1BundleValidationReport {
    pub paths: ParquetSafetensorsBundlePaths,
    pub n_anchors: usize,
    pub n_sites: usize,
    pub hidden_size: usize,
    pub n_expert_fires: usize,
    pub n_attn_spans: usize,
    pub manifest: Option<D1GenerationManifest>,
}

/// Typed verification errors emitted when `generation_manifest.json` or its member SHA-256 digests fail validation.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum D1ManifestVerifyError {
    #[error("CorruptBundleManifest at {manifest_path}: missing required generation_manifest.json")]
    MissingManifest { manifest_path: PathBuf },

    #[error("CorruptBundleManifest at {manifest_path}: {detail}")]
    CorruptBundleManifest {
        manifest_path: PathBuf,
        detail: String,
    },

    #[error(
        "CorruptBundleManifest at {manifest_path}: schema_version={actual:?}, expected {expected:?}"
    )]
    SchemaVersionMismatch {
        manifest_path: PathBuf,
        expected: String,
        actual: String,
    },

    #[error(
        "CorruptBundleManifest at {manifest_path}: n_anchors={manifest_n_anchors} != actual {actual_n_anchors}"
    )]
    AnchorCountMismatch {
        manifest_path: PathBuf,
        expected_from_manifest: usize,
        manifest_n_anchors: usize,
        actual_n_anchors: usize,
    },

    #[error(
        "CorruptBundleManifest at {manifest_path}: invalid or path-traversal member key {member:?}"
    )]
    InvalidMemberPath {
        manifest_path: PathBuf,
        member: String,
    },

    #[error("CorruptBundleManifest at {manifest_path}: missing required member {member:?}")]
    MissingMemberEntry {
        manifest_path: PathBuf,
        member: String,
    },

    #[error("CorruptBundleManifest at {manifest_path}: unexpected extra member {member:?}")]
    UnexpectedMemberEntry {
        manifest_path: PathBuf,
        member: String,
    },

    #[error(
        "CorruptBundleManifest at {manifest_path}: SHA-256 mismatch on {member} (expected {expected_sha256}, actual {actual_sha256})"
    )]
    MemberDigestMismatch {
        manifest_path: PathBuf,
        member: String,
        expected_sha256: String,
        actual_sha256: String,
    },
}

impl D1ManifestVerifyError {
    #[must_use]
    pub fn manifest_path(&self) -> &Path {
        match self {
            Self::MissingManifest { manifest_path }
            | Self::CorruptBundleManifest { manifest_path, .. }
            | Self::SchemaVersionMismatch { manifest_path, .. }
            | Self::AnchorCountMismatch { manifest_path, .. }
            | Self::InvalidMemberPath { manifest_path, .. }
            | Self::MissingMemberEntry { manifest_path, .. }
            | Self::UnexpectedMemberEntry { manifest_path, .. }
            | Self::MemberDigestMismatch { manifest_path, .. } => manifest_path,
        }
    }
}

impl From<D1ManifestVerifyError> for InklingCompilerError {
    fn from(err: D1ManifestVerifyError) -> Self {
        let path = err.manifest_path().to_path_buf();
        let detail = err.to_string();
        Self::SkeletonIo { path, detail }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ResolvedD1ReadPaths {
    pub paths: ParquetSafetensorsBundlePaths,
    pub pinned_dir: PathBuf,
    pub is_generational: bool,
}

pub(crate) fn path_looks_like_generation_dir(dir: &Path) -> bool {
    let Some(leaf) = dir.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    if !leaf.starts_with("gen_") {
        return false;
    }
    dir.parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        == Some(D1_GENERATIONS_DIRNAME)
}

fn build_paths_in_pinned_dir(
    logical_bundle_dir: &Path,
    pinned_dir: &Path,
) -> ParquetSafetensorsBundlePaths {
    ParquetSafetensorsBundlePaths {
        bundle_dir: logical_bundle_dir.to_path_buf(),
        anchors_parquet: pinned_dir.join(ParquetSafetensorsBundlePaths::ANCHORS_FILENAME),
        expert_fires_parquet: pinned_dir.join(ParquetSafetensorsBundlePaths::EXPERT_FIRES_FILENAME),
        attn_spans_parquet: pinned_dir.join(ParquetSafetensorsBundlePaths::ATTN_SPANS_FILENAME),
        states_safetensors: pinned_dir.join(ParquetSafetensorsBundlePaths::STATES_FILENAME),
    }
}

fn resolve_symlink_or_dir_with_retry(link_or_dir: &Path, base_dir: &Path) -> Option<PathBuf> {
    let mut last_dangling_target: Option<PathBuf> = None;
    for attempt in 0..RESOLVE_CURRENT_MAX_ATTEMPTS {
        let meta = match std::fs::symlink_metadata(link_or_dir) {
            Ok(m) => m,
            Err(e) if e.kind() == ErrorKind::NotFound => return None,
            Err(_) => return None,
        };
        if meta.file_type().is_symlink() {
            if let Ok(raw_target) = std::fs::read_link(link_or_dir) {
                let joined = if raw_target.is_relative() {
                    base_dir.join(&raw_target)
                } else {
                    raw_target
                };
                match std::fs::canonicalize(&joined) {
                    Ok(canon) => return Some(canon),
                    Err(e) if e.kind() == ErrorKind::NotFound => {
                        last_dangling_target = Some(joined);
                        if attempt + 1 < RESOLVE_CURRENT_MAX_ATTEMPTS {
                            std::thread::yield_now();
                            continue;
                        }
                    }
                    Err(_) => return Some(joined),
                }
            }
        } else if meta.is_dir() {
            if let Ok(canon) = std::fs::canonicalize(link_or_dir) {
                return Some(canon);
            }
            return Some(link_or_dir.to_path_buf());
        } else {
            return None;
        }
    }
    last_dangling_target
}

pub(crate) fn resolve_d1_bundle_read_paths_detailed(bundle_dir: &Path) -> ResolvedD1ReadPaths {
    // Case 1: Caller passed `<bundle_dir>/current` directly as `bundle_dir`.
    if bundle_dir
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n == D1_CURRENT_SYMLINK_NAME)
    {
        if let Ok(meta) = std::fs::symlink_metadata(bundle_dir) {
            if meta.file_type().is_symlink() {
                let parent_base = bundle_dir.parent().unwrap_or_else(|| Path::new("."));
                if let Some(pinned_dir) = resolve_symlink_or_dir_with_retry(bundle_dir, parent_base)
                {
                    return ResolvedD1ReadPaths {
                        paths: build_paths_in_pinned_dir(parent_base, &pinned_dir),
                        pinned_dir,
                        is_generational: true,
                    };
                }
            }
        }
    }

    // Case 2: Standard generational bundle `<bundle_dir>/current -> generations/gen_<uuid>`.
    let cur = bundle_dir.join(D1_CURRENT_SYMLINK_NAME);
    if let Some(pinned_dir) = resolve_symlink_or_dir_with_retry(&cur, bundle_dir) {
        let is_gen = !pinned_dir
            .components()
            .any(|c| c.as_os_str() == D1_CURRENT_SYMLINK_NAME)
            || path_looks_like_generation_dir(&pinned_dir);
        return ResolvedD1ReadPaths {
            paths: build_paths_in_pinned_dir(bundle_dir, &pinned_dir),
            pinned_dir,
            is_generational: is_gen,
        };
    }

    // Case 3: Caller passed `<bundle_dir>/generations/gen_<uuid>` directly or legacy flat `<bundle_dir>`.
    let is_gen = path_looks_like_generation_dir(bundle_dir);
    ResolvedD1ReadPaths {
        paths: ParquetSafetensorsBundlePaths::from_bundle_dir(bundle_dir),
        pinned_dir: bundle_dir.to_path_buf(),
        is_generational: is_gen,
    }
}

/// Resolve `<bundle_dir>/current` **once** (with a bounded 3-attempt retry loop if `canonicalize`
/// races with simultaneous symlink flip + old-generation cleanup) into concrete immutable paths
/// inside `<bundle_dir>/generations/gen_<uuid>/` (never returning `/current/` path components),
/// falling back to `<bundle_dir>/` for legacy flat bundles (`[R2-15]`).
#[must_use]
pub fn resolve_d1_bundle_read_paths(bundle_dir: &Path) -> ParquetSafetensorsBundlePaths {
    resolve_d1_bundle_read_paths_detailed(bundle_dir).paths
}

/// Open `path` once, compute its streaming SHA-256 digest in `64 KiB` [`BufReader`] chunks,
/// rewind the file descriptor to byte `0`, and return `(file, sha256_hex)`.
pub(crate) fn open_and_sha256_file_64k(
    path: &Path,
) -> Result<(File, String), InklingCompilerError> {
    let mut file = File::open(path).map_err(|e| bundle_io_err(path, e.to_string()))?;
    let sha = sha256_hex_open_file(&mut file, path)?;
    file.seek(SeekFrom::Start(0))
        .map_err(|e| bundle_io_err(path, format!("rewinding {} after SHA-256: {e}", path.display())))?;
    Ok((file, sha))
}

pub(crate) fn sha256_hex_file(path: &Path) -> Result<String, InklingCompilerError> {
    let mut file = File::open(path).map_err(|e| bundle_io_err(path, e.to_string()))?;
    sha256_hex_open_file(&mut file, path)
}

fn sha256_hex_open_file(file: &mut File, path: &Path) -> Result<String, InklingCompilerError> {
    file.seek(SeekFrom::Start(0))
        .map_err(|e| bundle_io_err(path, e.to_string()))?;
    let mut reader = BufReader::with_capacity(D1_SHA256_STREAM_BUF_BYTES, file);
    let mut hasher = Sha256::new();
    loop {
        let buf = reader
            .fill_buf()
            .map_err(|e| bundle_io_err(path, e.to_string()))?;
        let n = buf.len();
        if n == 0 {
            break;
        }
        hasher.update(buf);
        reader.consume(n);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

fn is_safe_single_filename(name: &str) -> bool {
    if name.is_empty() || name.contains('/') || name.contains('\\') || name.contains('\0') {
        return false;
    }
    let mut comps = Path::new(name).components();
    matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none()
}

fn is_valid_sha256_hex(raw: &str) -> bool {
    raw.len() == 64 && raw.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Parse and validate `generation_manifest.json` inside `gen_dir` against pre-computed open-FD
/// member SHA-256 digests (`actual_digests`) and optional `expected_n_anchors`.
pub(crate) fn verify_manifest_against_digests(
    gen_dir: &Path,
    expected_n_anchors: Option<usize>,
    actual_digests: &BTreeMap<&str, String>,
) -> Result<D1GenerationManifest, D1ManifestVerifyError> {
    let manifest_path = gen_dir.join(D1_GENERATION_MANIFEST_FILENAME);
    let raw_json = match std::fs::read_to_string(&manifest_path) {
        Ok(s) => s,
        Err(e) if e.kind() == ErrorKind::NotFound => {
            return Err(D1ManifestVerifyError::MissingManifest { manifest_path });
        }
        Err(e) => {
            return Err(D1ManifestVerifyError::CorruptBundleManifest {
                manifest_path,
                detail: format!("reading generation_manifest.json: {e}"),
            });
        }
    };

    let manifest: D1GenerationManifest = serde_json::from_str(&raw_json).map_err(|e| {
        D1ManifestVerifyError::CorruptBundleManifest {
            manifest_path: manifest_path.clone(),
            detail: format!("invalid JSON in generation_manifest.json: {e}"),
        }
    })?;

    if manifest.schema_version != D1_BUNDLE_SCHEMA_VERSION {
        return Err(D1ManifestVerifyError::SchemaVersionMismatch {
            manifest_path,
            expected: D1_BUNDLE_SCHEMA_VERSION.to_string(),
            actual: manifest.schema_version,
        });
    }

    let uuid_trimmed = manifest.generation_uuid.trim();
    if uuid_trimmed.is_empty() || !is_safe_single_filename(uuid_trimmed) {
        return Err(D1ManifestVerifyError::CorruptBundleManifest {
            manifest_path,
            detail: format!("invalid generation_uuid {:?}", manifest.generation_uuid),
        });
    }

    if let Some(actual_n) = expected_n_anchors {
        if manifest.n_anchors != actual_n {
            return Err(D1ManifestVerifyError::AnchorCountMismatch {
                manifest_path,
                expected_from_manifest: manifest.n_anchors,
                manifest_n_anchors: manifest.n_anchors,
                actual_n_anchors: actual_n,
            });
        }
    }

    for key in manifest.files.keys() {
        if !is_safe_single_filename(key) {
            return Err(D1ManifestVerifyError::InvalidMemberPath {
                manifest_path,
                member: key.clone(),
            });
        }
        if !REQUIRED_D1_MEMBER_FILENAMES.contains(&key.as_str()) {
            return Err(D1ManifestVerifyError::UnexpectedMemberEntry {
                manifest_path,
                member: key.clone(),
            });
        }
    }

    for req_name in REQUIRED_D1_MEMBER_FILENAMES {
        let Some(expected_raw) = manifest.files.get(req_name) else {
            return Err(D1ManifestVerifyError::MissingMemberEntry {
                manifest_path,
                member: req_name.to_string(),
            });
        };
        if !is_valid_sha256_hex(expected_raw) {
            return Err(D1ManifestVerifyError::CorruptBundleManifest {
                manifest_path,
                detail: format!(
                    "member {req_name:?} has malformed SHA-256 hex digest {expected_raw:?}"
                ),
            });
        }
        let expected_norm = expected_raw.to_ascii_lowercase();
        let actual_sha = match actual_digests.get(req_name) {
            Some(s) => s.clone(),
            None => sha256_hex_file(&gen_dir.join(req_name)).map_err(|e| {
                D1ManifestVerifyError::CorruptBundleManifest {
                    manifest_path: manifest_path.clone(),
                    detail: format!("hashing member {req_name:?}: {e}"),
                }
            })?,
        };
        if actual_sha != expected_norm {
            return Err(D1ManifestVerifyError::MemberDigestMismatch {
                manifest_path,
                member: req_name.to_string(),
                expected_sha256: expected_norm,
                actual_sha256: actual_sha,
            });
        }
    }

    Ok(manifest)
}

/// Verify `generation_manifest.json` and all 4 member SHA-256 digests inside `gen_dir`.
pub fn verify_d1_generation_manifest(
    gen_dir: &Path,
    expected_n_anchors: Option<usize>,
) -> Result<D1GenerationManifest, D1ManifestVerifyError> {
    let empty = BTreeMap::new();
    let manifest = verify_manifest_against_digests(gen_dir, expected_n_anchors, &empty)?;
    let anchors = super::read_d1_anchors_parquet(&gen_dir.join(ParquetSafetensorsBundlePaths::ANCHORS_FILENAME))
        .map_err(|err| D1ManifestVerifyError::CorruptBundleManifest {
            manifest_path: gen_dir.join(D1_GENERATION_MANIFEST_FILENAME),
            detail: err.to_string(),
        })?;
    manifest.check_anchors(gen_dir, &anchors)?;
    Ok(manifest)
}

/// Prune superseded `generations/gen_*` snapshots under `.d1.lock` while always preserving at least
/// [`D1_MIN_RETAINED_GENERATIONS`] newest generations AND any generation younger than
/// [`D1_MIN_GENERATION_PRUNE_AGE`] so concurrent lock-free readers never hit `ENOENT` mid-open.
pub(crate) fn prune_stale_d1_generations(root_dir: &Path, active_gen_dir_name: &str) {
    let gens_root = root_dir.join(D1_GENERATIONS_DIRNAME);
    let Ok(read_dir) = std::fs::read_dir(&gens_root) else {
        return;
    };

    let current_target_name = std::fs::read_link(root_dir.join(D1_CURRENT_SYMLINK_NAME))
        .ok()
        .and_then(|p| p.file_name().map(|s| s.to_string_lossy().into_owned()));

    let now = SystemTime::now();
    let mut candidates: Vec<(SystemTime, PathBuf, String)> = Vec::new();
    for entry_res in read_dir {
        let Ok(entry) = entry_res else {
            continue;
        };
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|s| s.to_str()).map(str::to_owned) else {
            continue;
        };
        if !name.starts_with("gen_") {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_dir() {
            continue;
        }
        let mtime = meta.modified().unwrap_or(now);
        candidates.push((mtime, path, name));
    }

    if candidates.len() <= D1_MIN_RETAINED_GENERATIONS {
        return;
    }

    // Sort newest-first by modification time (breaking ties lexicographically).
    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.2.cmp(&a.2)));

    for (idx, (mtime, path, name)) in candidates.into_iter().enumerate() {
        if idx < D1_MIN_RETAINED_GENERATIONS {
            continue;
        }
        if name == active_gen_dir_name {
            continue;
        }
        if current_target_name.as_deref() == Some(name.as_str()) {
            continue;
        }
        let age = now.duration_since(mtime).unwrap_or(Duration::ZERO);
        if age >= D1_MIN_GENERATION_PRUNE_AGE {
            let _ = std::fs::remove_dir_all(&path);
        }
    }
}
