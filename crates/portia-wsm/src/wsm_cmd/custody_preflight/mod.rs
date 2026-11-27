//! Fail-closed pre-flight verification before invoking untouched external WSM benchmark scorers
//! (`wsm_cmd::custody_preflight`, `Brick 2B6`).

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use uuid::Uuid;
use walkdir::WalkDir;

/// External WSM benchmark suite target (`0` raw prompt/item reads permitted!).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WsmSuiteKind {
    TopicFenceMath,
    TopicFenceMl,
    IfEvalOdd299,
    IfEvalAll541,
    Bbh27,
    BbhCompose,
    GsmTest,
    GsmHard,
}

/// Experimental row regime (strictly non-pooled in aggregate reports!).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WsmEvalRowKind {
    RowA1StaticCheckpoint,
    #[serde(alias = "row_a2_register_mux", alias = "row_a2_fixed_tensor_mux")]
    RowA2BranchlessRuntimeMux,
    RowBLarkSpanCartridge,
}

impl WsmEvalRowKind {
    /// Alias matching `Brick 2C6a` fixed-tensor runtime multiplexer terminology.
    #[allow(non_upper_case_globals)]
    pub const RowA2FixedTensorMux: Self = Self::RowA2BranchlessRuntimeMux;
}

/// Type alias matching `WsmRowKind` references in `Brick 2C` specs.
pub type WsmRowKind = WsmEvalRowKind;

/// Cryptographic & isolation preflight receipt verified prior to external scorer launch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustodyPreflightReceipt {
    pub suite: WsmSuiteKind,
    pub row_kind: WsmEvalRowKind,
    pub wsm_repo_git_head: String,
    pub checkpoint_or_bundle_sha256: String,
    pub recursive_hook_count: usize,
    pub has_custom_logits_processor: bool,
    pub isolated_arm_dir: PathBuf,
    pub preflight_ok: bool,
}

#[derive(Clone)]
pub(crate) struct PreflightArmRegistration {
    pub(crate) wsm_repo_dir: PathBuf,
    pub(crate) wsm_scripts_sha256: String,
    pub(crate) checkpoint_dir: PathBuf,
    pub(crate) custody_root: PathBuf,
    pub(crate) arm_slug: String,
}

fn preflight_checkpoint_registry() -> &'static Mutex<BTreeMap<PathBuf, PreflightArmRegistration>> {
    static REGISTRY: OnceLock<Mutex<BTreeMap<PathBuf, PreflightArmRegistration>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(BTreeMap::new()))
}

pub(crate) fn lookup_preflight_registration(
    isolated_arm_dir: &Path,
) -> Option<PreflightArmRegistration> {
    let guard = preflight_checkpoint_registry().lock().ok()?;
    guard.get(isolated_arm_dir).cloned().or_else(|| {
        let canon = fs::canonicalize(isolated_arm_dir).ok()?;
        guard.get(&canon).cloned()
    })
}

pub(crate) fn lookup_preflight_checkpoint_dir(isolated_arm_dir: &Path) -> Option<PathBuf> {
    lookup_preflight_registration(isolated_arm_dir).map(|r| r.checkpoint_dir)
}

pub(crate) fn lookup_preflight_custody_root(isolated_arm_dir: &Path) -> Option<PathBuf> {
    lookup_preflight_registration(isolated_arm_dir).map(|r| r.custody_root)
}

fn record_preflight_arm_paths(
    isolated_arm_dir: &Path,
    wsm_repo_dir: &Path,
    wsm_scripts_sha256: String,
    checkpoint_dir: &Path,
    custody_root: &Path,
    arm_slug: &str,
) {
    let resolved_wsm =
        fs::canonicalize(wsm_repo_dir).unwrap_or_else(|_| wsm_repo_dir.to_path_buf());
    let resolved_ckpt =
        fs::canonicalize(checkpoint_dir).unwrap_or_else(|_| checkpoint_dir.to_path_buf());
    let resolved_custody =
        fs::canonicalize(custody_root).unwrap_or_else(|_| custody_root.to_path_buf());
    let reg = PreflightArmRegistration {
        wsm_repo_dir: resolved_wsm,
        wsm_scripts_sha256,
        checkpoint_dir: resolved_ckpt,
        custody_root: resolved_custody,
        arm_slug: arm_slug.to_string(),
    };
    if let Ok(mut guard) = preflight_checkpoint_registry().lock() {
        guard.insert(isolated_arm_dir.to_path_buf(), reg.clone());
        if let Ok(canon_arm) = fs::canonicalize(isolated_arm_dir) {
            guard.insert(canon_arm, reg);
        }
    }
}

/// Validate that `candidate` resolves strictly inside `custody_root` (`0` `..` or symlink escapes!).
pub(crate) fn validate_path_inside_custody_root(
    custody_root: &Path,
    candidate: &Path,
    label: &str,
    must_exist: bool,
) -> Result<PathBuf> {
    let root_meta = fs::metadata(custody_root).with_context(|| {
        format!(
            "custody_root does not exist while validating {label}: {}",
            custody_root.display()
        )
    })?;
    ensure!(
        root_meta.is_dir(),
        "custody_root is not a directory: {}",
        custody_root.display()
    );
    let canon_root = fs::canonicalize(custody_root)
        .with_context(|| format!("failed canonicalizing custody_root {}", custody_root.display()))?;

    if must_exist {
        let target_meta = fs::metadata(candidate).with_context(|| {
            format!(
                "{label} does not exist or is a broken symlink: {}",
                candidate.display()
            )
        })?;
        ensure!(
            target_meta.is_file(),
            "{label} must be an existing regular file inside custody_root: {}",
            candidate.display()
        );
        let canon_target = fs::canonicalize(candidate)
            .with_context(|| format!("failed canonicalizing {label} {}", candidate.display()))?;
        ensure!(
            canon_target.starts_with(&canon_root) && canon_target != canon_root,
            "custody boundary violation: {label} ({}) resolves outside custody_root ({})",
            canon_target.display(),
            canon_root.display()
        );
        return Ok(canon_target);
    }

    ensure!(
        !candidate.as_os_str().is_empty() && candidate.file_name().is_some(),
        "{label} must specify a file path inside custody_root: {}",
        candidate.display()
    );
    for comp in candidate.components() {
        ensure!(
            !matches!(comp, Component::ParentDir),
            "custody boundary violation: {label} must not contain '..' parent traversal: {}",
            candidate.display()
        );
    }
    ensure!(
        candidate.symlink_metadata().is_err(),
        "non-resuming custody violation: {label} already exists at {}",
        candidate.display()
    );

    let mut existing_ancestor: Option<&Path> = None;
    for anc in candidate.ancestors().skip(1) {
        if anc.as_os_str().is_empty() {
            break;
        }
        if anc.exists() {
            existing_ancestor = Some(anc);
            break;
        }
    }
    let anc = existing_ancestor.ok_or_else(|| {
        anyhow::anyhow!(
            "custody boundary violation: {label} ({}) shares no existing ancestor with custody_root ({})",
            candidate.display(),
            canon_root.display()
        )
    })?;
    let canon_anc = fs::canonicalize(anc).with_context(|| {
        format!(
            "failed canonicalizing existing ancestor {} for {label}",
            anc.display()
        )
    })?;
    let rel_tail = candidate.strip_prefix(anc).with_context(|| {
        format!(
            "failed stripping ancestor {} from {}",
            anc.display(),
            candidate.display()
        )
    })?;
    for comp in rel_tail.components() {
        ensure!(
            matches!(comp, Component::Normal(_)),
            "custody boundary violation: invalid relative segment in {label}: {}",
            candidate.display()
        );
    }
    let resolved = canon_anc.join(rel_tail);
    ensure!(
        resolved.starts_with(&canon_root) && resolved != canon_root,
        "custody boundary violation: {label} ({}) resolves outside custody_root ({})",
        resolved.display(),
        canon_root.display()
    );
    ensure!(
        resolved.symlink_metadata().is_err(),
        "non-resuming custody violation: {label} already exists at {}",
        resolved.display()
    );
    Ok(resolved)
}

pub(crate) const fn suite_slug(suite: WsmSuiteKind) -> &'static str {
    match suite {
        WsmSuiteKind::TopicFenceMath => "topic_fence_math",
        WsmSuiteKind::TopicFenceMl => "topic_fence_ml",
        WsmSuiteKind::IfEvalOdd299 => "if_eval_odd299",
        WsmSuiteKind::IfEvalAll541 => "if_eval_all541",
        WsmSuiteKind::Bbh27 => "bbh27",
        WsmSuiteKind::BbhCompose => "bbh_compose",
        WsmSuiteKind::GsmTest => "gsm_test",
        WsmSuiteKind::GsmHard => "gsm_hard",
    }
}

pub(crate) const fn expected_suite_item_count(suite: WsmSuiteKind) -> usize {
    match suite {
        WsmSuiteKind::TopicFenceMath | WsmSuiteKind::TopicFenceMl => 1940,
        WsmSuiteKind::IfEvalOdd299 => 299,
        WsmSuiteKind::IfEvalAll541 => 541,
        WsmSuiteKind::Bbh27 => 6511,
        WsmSuiteKind::BbhCompose => 45,
        WsmSuiteKind::GsmTest | WsmSuiteKind::GsmHard => 1319,
    }
}

pub(crate) fn parse_wsm_suite_kind(raw: &str) -> Result<WsmSuiteKind> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "topic_fence_math" | "topic_math" => Ok(WsmSuiteKind::TopicFenceMath),
        "topic_fence_ml" | "topic_ml" => Ok(WsmSuiteKind::TopicFenceMl),
        "if_eval_odd299" | "ifeval_odd299" | "ifeval_odd_299" | "if_eval_odd_299" => {
            Ok(WsmSuiteKind::IfEvalOdd299)
        }
        "if_eval_all541" | "ifeval_all541" | "ifeval_all_541" | "if_eval_all_541" => {
            Ok(WsmSuiteKind::IfEvalAll541)
        }
        "bbh27" | "bbh_27" => Ok(WsmSuiteKind::Bbh27),
        "bbh_compose" | "compose" => Ok(WsmSuiteKind::BbhCompose),
        "gsm_test" | "gsm8k_test" => Ok(WsmSuiteKind::GsmTest),
        "gsm_hard" | "gsm8k_hard" => Ok(WsmSuiteKind::GsmHard),
        other => bail!(
            "unrecognized WSM suite {other:?}; expected topic_fence_math, topic_fence_ml, if_eval_odd299, if_eval_all541, bbh27, bbh_compose, gsm_test, or gsm_hard"
        ),
    }
}

pub(crate) fn parse_wsm_eval_row_kind(raw: &str) -> Result<WsmEvalRowKind> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "row_a1_static_checkpoint" | "row_a1" | "a1" => Ok(WsmEvalRowKind::RowA1StaticCheckpoint),
        "row_a2_branchless_runtime_mux"
        | "row_a2_register_mux"
        | "row_a2_fixed_tensor_mux"
        | "fixed_tensor_mux"
        | "row_a2"
        | "a2" => Ok(WsmEvalRowKind::RowA2BranchlessRuntimeMux),
        "row_b_lark_span_cartridge" | "row_b" | "b" => Ok(WsmEvalRowKind::RowBLarkSpanCartridge),
        other => bail!(
            "unrecognized WSM row_kind {other:?}; expected row_a1_static_checkpoint, row_a2_branchless_runtime_mux, or row_b_lark_span_cartridge"
        ),
    }
}

fn validate_safe_slug(label: &str, value: &str) -> Result<()> {
    let trimmed = value.trim();
    ensure!(
        !trimmed.is_empty() && trimmed == value,
        "{label} must be non-empty without surrounding whitespace: {value:?}"
    );
    let mut comps = Path::new(trimmed).components();
    ensure!(
        matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none(),
        "{label} must be a single normal path segment: {value:?}"
    );
    Ok(())
}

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
        ensure!(!rel_ref.is_empty(), "empty symbolic ref in {}", head_path.display());
        ensure!(rel_ref.starts_with("refs/") && Path::new(rel_ref).components().all(|part| matches!(part, Component::Normal(_))), "invalid symbolic reference: {rel_ref}");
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
        let raw = fs::read_to_string(&dot_git)
            .with_context(|| format!("failed reading worktree .git pointer {}", dot_git.display()))?;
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

fn hash_file_stream_sha256(path: &Path) -> Result<(u64, [u8; 32])> {
    let mut file =
        fs::File::open(path).with_context(|| format!("failed opening {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut total = 0u64;
    let mut buf = [0u8; 65_536];
    loop {
        let n = file
            .read(&mut buf)
            .with_context(|| format!("failed reading {}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((total, hasher.finalize().into()))
}

pub(crate) fn compute_wsm_runner_scripts_sha256(wsm_repo_dir: &Path) -> Result<String> {
    let mut scripts: Vec<(String, PathBuf)> = Vec::new();
    for subdir in [
        "scripts",
        "micromachines",
        "topic_fence",
        "bbh_generic",
        "ifeval",
    ] {
        let dir = wsm_repo_dir.join(subdir);
        if !dir.is_dir() {
            continue;
        }
        for entry in WalkDir::new(&dir).follow_links(false) {
            let entry = entry.with_context(|| format!("failed scanning {}", dir.display()))?;
            if !entry.file_type().is_file() {
                continue;
            }
            let ext = entry.path().extension().and_then(|e| e.to_str());
            if matches!(ext, Some("py" | "sh")) {
                let rel = entry
                    .path()
                    .strip_prefix(wsm_repo_dir)
                    .unwrap_or(entry.path())
                    .to_string_lossy()
                    .replace('\\', "/");
                scripts.push((rel, entry.into_path()));
            }
        }
    }
    scripts.sort_by(|a, b| a.0.cmp(&b.0));
    let mut hasher = Sha256::new();
    hasher.update(b"portia-wsm-runner-scripts-v1\0");
    for (rel, path) in &scripts {
        let (byte_len, digest) = hash_file_stream_sha256(path)?;
        hasher.update(rel.as_bytes());
        hasher.update(b"\0");
        hasher.update(byte_len.to_le_bytes());
        hasher.update(digest);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn resolve_authorized_hf_blob_roots(canon_ckpt: &Path) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    let Some(snapshots_dir) = canon_ckpt.parent() else {
        return roots;
    };
    if snapshots_dir.file_name().and_then(|s| s.to_str()) != Some("snapshots") {
        return roots;
    }
    let Some(hf_repo_dir) = snapshots_dir.parent() else {
        return roots;
    };
    let repo_blobs = hf_repo_dir.join("blobs");
    if repo_blobs.is_dir() {
        if let Ok(c) = fs::canonicalize(&repo_blobs) {
            roots.push(c);
        }
    }
    if hf_repo_dir
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n.starts_with("models--"))
    {
        if let Some(hub_root) = hf_repo_dir.parent() {
            let shared_blobs = hub_root.join("blobs");
            if shared_blobs.is_dir() {
                if let Ok(c) = fs::canonicalize(&shared_blobs) {
                    roots.push(c);
                }
            }
        }
    }
    roots
}

/// Parse JSON emitted by Python's `json.dump(..., allow_nan=True)` (which writes unquoted `NaN`,
/// `Infinity`, and `-Infinity` tokens in WSM's `topic_fence/fitted/probe_*.json` diagnostics),
/// replacing bare non-finite tokens outside string literals with `null` strictly for schema validation.
fn parse_python_json_allowing_nonfinite(raw: &[u8]) -> std::result::Result<serde_json::Value, String> {
    if let Ok(val) = serde_json::from_slice::<serde_json::Value>(raw) {
        return Ok(val);
    }
    let src = std::str::from_utf8(raw).map_err(|e| e.to_string())?;
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    let mut in_str = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            out.push(b as char);
            if b == b'\\' && i + 1 < bytes.len() {
                out.push(bytes[i + 1] as char);
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            out.push('"');
            i += 1;
            continue;
        }
        let prev_boundary = i == 0 || !bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_';
        if prev_boundary {
            let mut replaced = false;
            for tok in ["-Infinity", "Infinity", "NaN"] {
                let tlen = tok.len();
                if src[i..].starts_with(tok) {
                    let next_boundary = i + tlen == bytes.len()
                        || (!bytes[i + tlen].is_ascii_alphanumeric() && bytes[i + tlen] != b'_');
                    if next_boundary {
                        out.push_str("null");
                        i += tlen;
                        replaced = true;
                        break;
                    }
                }
            }
            if replaced {
                continue;
            }
        }
        let ch = src[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    serde_json::from_str::<serde_json::Value>(&out).map_err(|e| e.to_string())
}

fn compute_checkpoint_bundle_sha256(checkpoint_dir: &Path) -> Result<String> {
    let ckpt_meta = fs::metadata(checkpoint_dir).with_context(|| {
        format!(
            "checkpoint_dir does not exist or is a broken symlink: {}",
            checkpoint_dir.display()
        )
    })?;
    ensure!(
        ckpt_meta.is_dir(),
        "checkpoint_dir is not a directory: {}",
        checkpoint_dir.display()
    );
    let canon_ckpt = fs::canonicalize(checkpoint_dir).with_context(|| {
        format!(
            "failed canonicalizing checkpoint_dir {}",
            checkpoint_dir.display()
        )
    })?;
    let trusted_hf_blobs = resolve_authorized_hf_blob_roots(&canon_ckpt);

    let receipt_path = checkpoint_dir.join("portia_export_receipt.json");
    if receipt_path.is_file() {
        let raw = fs::read(&receipt_path)
            .with_context(|| format!("failed reading {}", receipt_path.display()))?;
        let _: serde_json::Value = serde_json::from_slice(&raw)
            .with_context(|| format!("invalid JSON in {}", receipt_path.display()))?;
    }

    let mut root_hasher = Sha256::new();
    root_hasher.update(b"portia-wsm-checkpoint-custody-v1\0");

    if let Ok(compat_key) = portia_compiler::model_identity::compute_snapshot_compatibility_key(
        checkpoint_dir,
        None,
        portia_core::ComputeDtype::Bfloat16,
        None,
    ) {
        let compat_bytes = serde_json::to_vec(&compat_key)
            .context("serializing CheckpointCompatibilityKey for custody digest")?;
        root_hasher.update(b"compat_key\0");
        root_hasher.update((compat_bytes.len() as u64).to_le_bytes());
        root_hasher.update(&compat_bytes);
    }

    let mut rel_files: Vec<(String, PathBuf)> = Vec::new();
    for entry in WalkDir::new(checkpoint_dir).follow_links(true) {
        let entry = entry.with_context(|| {
            format!("failed walking checkpoint_dir {}", checkpoint_dir.display())
        })?;
        let entry_meta = fs::metadata(entry.path()).with_context(|| {
            format!(
                "missing or broken symlink inside checkpoint_dir: {}",
                entry.path().display()
            )
        })?;
        if entry.path() != checkpoint_dir && entry.path_is_symlink() && entry_meta.is_dir() {
            bail!(
                "checkpoint containment violation: symlinked directory {} is forbidden inside {}",
                entry.path().display(),
                checkpoint_dir.display()
            );
        }
        if entry_meta.is_file() {
            let canon_target = fs::canonicalize(entry.path()).with_context(|| {
                format!(
                    "failed canonicalizing checkpoint entry {}",
                    entry.path().display()
                )
            })?;
            let in_ckpt = canon_target.starts_with(&canon_ckpt);
            let in_hf_blobs = trusted_hf_blobs
                .iter()
                .any(|blobs| canon_target.starts_with(blobs));
            let in_nix_store = canon_target.starts_with(Path::new("/nix/store"));
            ensure!(
                in_ckpt || in_hf_blobs || in_nix_store,
                "checkpoint containment violation: {} resolves to unauthorized path {} outside {}",
                entry.path().display(),
                canon_target.display(),
                canon_ckpt.display()
            );
            let rel = entry
                .path()
                .strip_prefix(checkpoint_dir)
                .unwrap_or(entry.path())
                .to_string_lossy()
                .replace('\\', "/");
            rel_files.push((rel, canon_target));
        }
    }
    rel_files.sort_by(|a, b| a.0.cmp(&b.0));

    ensure!(
        fs::metadata(checkpoint_dir.join("config.json")).is_ok_and(|m| m.is_file()),
        "checkpoint_dir missing required config.json: {}",
        checkpoint_dir.display()
    );
    for (rel, full_path) in &rel_files {
        let is_safetensors = Path::new(rel).extension().and_then(|s| s.to_str())
            == Some("safetensors")
            || full_path.extension().and_then(|s| s.to_str()) == Some("safetensors");
        if is_safetensors {
            let mut sf = fs::File::open(full_path)
                .with_context(|| format!("opening safetensors shard {}", full_path.display()))?;
            let file_len = sf.metadata()?.len();
            ensure!(
                file_len > 8,
                "corrupt/truncated .safetensors shard {}: {file_len} bytes",
                full_path.display()
            );
            let mut len_bytes = [0u8; 8];
            sf.read_exact(&mut len_bytes)?;
            let hdr_len = u64::from_le_bytes(len_bytes);
            ensure!(
                hdr_len > 0 && hdr_len <= 100 * 1024 * 1024 && 8 + hdr_len <= file_len,
                "corrupt .safetensors header length ({hdr_len}) in {} (file_len={file_len})",
                full_path.display()
            );
            let mut hdr_buf = vec![0u8; hdr_len as usize];
            sf.read_exact(&mut hdr_buf)?;
            let _: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&hdr_buf)
                .with_context(|| format!("corrupt .safetensors JSON header in {}", full_path.display()))?;
        }
        let (byte_len, file_digest) = hash_file_stream_sha256(full_path)?;
        root_hasher.update(rel.as_bytes());
        root_hasher.update(b"\0");
        root_hasher.update(byte_len.to_le_bytes());
        root_hasher.update(file_digest);
    }

    Ok(hex::encode(root_hasher.finalize()))
}

fn inspect_checkpoint_hooks(checkpoint_dir: &Path) -> Result<(usize, bool)> {
    let mut recursive_hook_count = 0usize;
    let mut has_custom_logits_processor = false;

    let hook_audit_path = checkpoint_dir.join("portia_hook_audit.json");
    if hook_audit_path.is_file() {
        let raw = fs::read(&hook_audit_path)
            .with_context(|| format!("failed reading {}", hook_audit_path.display()))?;
        let val: serde_json::Value = serde_json::from_slice(&raw)
            .with_context(|| format!("invalid JSON in {}", hook_audit_path.display()))?;
        let obj = val.as_object().ok_or_else(|| {
            anyhow::anyhow!("{} must contain a JSON object", hook_audit_path.display())
        })?;
        if let Some(v) = obj.get("recursive_hook_count") {
            let count = v.as_u64().ok_or_else(|| {
                anyhow::anyhow!(
                    "recursive_hook_count in {} must be a non-negative integer",
                    hook_audit_path.display()
                )
            })?;
            recursive_hook_count = recursive_hook_count.max(usize::try_from(count)?);
        }
        if let Some(v) = obj.get("has_custom_logits_processor") {
            let flag = v.as_bool().ok_or_else(|| {
                anyhow::anyhow!(
                    "has_custom_logits_processor in {} must be a boolean",
                    hook_audit_path.display()
                )
            })?;
            has_custom_logits_processor |= flag;
        }
    }

    let config_path = checkpoint_dir.join("config.json");
    if config_path.is_file() {
        let raw = fs::read(&config_path)
            .with_context(|| format!("failed reading {}", config_path.display()))?;
        let val: serde_json::Value = serde_json::from_slice(&raw)
            .with_context(|| format!("invalid JSON in {}", config_path.display()))?;
        let obj = val
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("{} must contain a JSON object", config_path.display()))?;
        if obj
            .get("auto_map")
            .is_some_and(|v| !v.is_null() && v != &serde_json::Value::Bool(false))
        {
            has_custom_logits_processor = true;
        }
        if obj
            .get("custom_logits_processor")
            .and_then(serde_json::Value::as_bool)
            == Some(true)
            || obj
                .get("has_custom_logits_processor")
                .and_then(serde_json::Value::as_bool)
                == Some(true)
        {
            has_custom_logits_processor = true;
        }
        if let Some(count) = obj
            .get("recursive_hook_count")
            .and_then(serde_json::Value::as_u64)
        {
            recursive_hook_count = recursive_hook_count.max(usize::try_from(count)?);
        }
    }

    let generation_cfg_path = checkpoint_dir.join("generation_config.json");
    if generation_cfg_path.is_file() {
        let raw = fs::read(&generation_cfg_path)
            .with_context(|| format!("failed reading {}", generation_cfg_path.display()))?;
        let val: serde_json::Value = serde_json::from_slice(&raw)
            .with_context(|| format!("invalid JSON in {}", generation_cfg_path.display()))?;
        if let Some(obj) = val.as_object() {
            if obj
                .get("custom_logits_processor")
                .and_then(serde_json::Value::as_bool)
                == Some(true)
                || obj
                    .get("has_custom_logits_processor")
                    .and_then(serde_json::Value::as_bool)
                    == Some(true)
            {
                has_custom_logits_processor = true;
            }
        }
    }

    Ok((recursive_hook_count, has_custom_logits_processor))
}

fn dir_contains_partial_artifact(dir: &Path) -> Result<bool> {
    for entry in WalkDir::new(dir).follow_links(false) {
        let entry = entry.with_context(|| format!("failed scanning {}", dir.display()))?;
        let name = entry.file_name().to_string_lossy();
        if name == ".partial" || name.ends_with(".partial") {
            return Ok(true);
        }
    }
    Ok(false)
}

fn create_dir_mode_0700(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
        let mut builder = fs::DirBuilder::new();
        builder.recursive(false).mode(0o700);
        builder
            .create(path)
            .with_context(|| format!("failed creating 0700 directory {}", path.display()))?;
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))
            .with_context(|| format!("failed setting 0700 permissions on {}", path.display()))?;
    }
    #[cfg(not(unix))]
    {
        fs::create_dir(path)
            .with_context(|| format!("failed creating isolated directory {}", path.display()))?;
    }
    Ok(())
}

fn ensure_dir_all_restricted(path: &Path) -> Result<()> {
    fs::create_dir_all(path)
        .with_context(|| format!("failed creating custody parent directory {}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o700)).with_context(|| {
            format!("failed setting 0700 permissions on {}", path.display())
        })?;
    }
    Ok(())
}

fn allocate_sealed_arm_dir(
    custody_root: &Path,
    campaign_id: &str,
    arm_slug: &str,
    suite: WsmSuiteKind,
) -> Result<PathBuf> {
    validate_safe_slug("campaign_id", campaign_id)?;
    validate_safe_slug("arm_slug", arm_slug)?;

    if custody_root.symlink_metadata().is_ok() {
        ensure!(
            custody_root.is_dir(),
            "custody_root exists and is not a directory: {}",
            custody_root.display()
        );
    } else {
        ensure_dir_all_restricted(custody_root)?;
    }
    let canon_custody_root = fs::canonicalize(custody_root)
        .with_context(|| format!("failed canonicalizing custody_root {}", custody_root.display()))?;

    let mut cur = custody_root.to_path_buf();
    for seg in ["runs", campaign_id, suite_slug(suite)] {
        cur.push(seg);
        match cur.symlink_metadata() {
            Ok(meta) => {
                ensure!(
                    !meta.file_type().is_symlink(),
                    "custody boundary violation: custody directory segment {} must not be a symlink",
                    cur.display()
                );
                ensure!(
                    meta.is_dir(),
                    "suite_dir ancestor exists and is not a directory: {}",
                    cur.display()
                );
                let canon_seg = fs::canonicalize(&cur)
                    .with_context(|| format!("failed canonicalizing {}", cur.display()))?;
                ensure!(
                    canon_seg.starts_with(&canon_custody_root) && canon_seg != canon_custody_root,
                    "custody boundary violation: {} ({}) resolves outside custody_root ({})",
                    cur.display(),
                    canon_seg.display(),
                    canon_custody_root.display()
                );
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                create_dir_mode_0700(&cur)?;
                let canon_seg = fs::canonicalize(&cur)
                    .with_context(|| format!("failed canonicalizing {}", cur.display()))?;
                ensure!(
                    canon_seg.starts_with(&canon_custody_root) && canon_seg != canon_custody_root,
                    "custody boundary violation: {} ({}) resolves outside custody_root ({})",
                    cur.display(),
                    canon_seg.display(),
                    canon_custody_root.display()
                );
            }
            Err(e) => {
                return Err(e).with_context(|| format!("failed stating {}", cur.display()));
            }
        }
    }
    let suite_dir = cur;
    let canon_suite_dir = fs::canonicalize(&suite_dir)
        .with_context(|| format!("failed canonicalizing suite_dir {}", suite_dir.display()))?;
    ensure!(
        canon_suite_dir.starts_with(&canon_custody_root) && canon_suite_dir != canon_custody_root,
        "custody boundary violation: suite_dir ({}) resolves outside custody_root ({})",
        canon_suite_dir.display(),
        canon_custody_root.display()
    );

    for forbidden in [
        suite_dir.join(arm_slug),
        suite_dir.join(format!("{arm_slug}.partial")),
        suite_dir.join(format!("{arm_slug}.claim")),
        suite_dir.join(format!("{arm_slug}.json")),
        suite_dir.join(format!("{arm_slug}.jsonl")),
        suite_dir.join(format!("{arm_slug}.json.partial")),
        suite_dir.join(format!("{arm_slug}.jsonl.partial")),
    ] {
        if forbidden.symlink_metadata().is_ok() {
            bail!(
                "non-resuming custody violation: pre-existing arm artifact found at {}",
                forbidden.display()
            );
        }
    }

    let arm_prefix = format!("{arm_slug}_");
    for entry in fs::read_dir(&canon_suite_dir)
        .with_context(|| format!("failed reading suite_dir {}", canon_suite_dir.display()))?
    {
        let entry = entry?;
        let file_name = entry.file_name();
        let name = file_name.to_string_lossy();
        let entry_path = entry.path();
        if name.starts_with(&arm_prefix) {
            if name.ends_with(".partial") {
                bail!(
                    "non-resuming custody violation: pre-existing .partial file {}",
                    entry_path.display()
                );
            }
            if entry.file_type()?.is_dir() && dir_contains_partial_artifact(&entry_path)? {
                bail!(
                    "non-resuming custody violation: pre-existing .partial artifact inside {}",
                    entry_path.display()
                );
            }
        }
    }

    let isolated_arm_dir = suite_dir.join(format!("{arm_slug}_{}", Uuid::new_v4()));
    ensure!(
        isolated_arm_dir.symlink_metadata().is_err(),
        "isolated_arm_dir collision at {}",
        isolated_arm_dir.display()
    );
    let partial_probe = isolated_arm_dir.with_extension("partial");
    ensure!(
        partial_probe.symlink_metadata().is_err(),
        "pre-existing .partial collision at {}",
        partial_probe.display()
    );

    create_dir_mode_0700(&isolated_arm_dir)?;
    let canon_isolated = fs::canonicalize(&isolated_arm_dir).with_context(|| {
        format!(
            "failed canonicalizing isolated_arm_dir {}",
            isolated_arm_dir.display()
        )
    })?;
    ensure!(
        canon_isolated.starts_with(&canon_suite_dir)
            && canon_isolated.starts_with(&canon_custody_root),
        "custody boundary violation: isolated_arm_dir ({}) escaped custody_root ({})",
        canon_isolated.display(),
        canon_custody_root.display()
    );
    Ok(isolated_arm_dir)
}

fn stage_topic_fence_assets(
    wsm_repo_dir: &Path,
    isolated_arm_dir: &Path,
    suite: WsmSuiteKind,
) -> Result<()> {
    let fence = match suite {
        WsmSuiteKind::TopicFenceMath => "math",
        WsmSuiteKind::TopicFenceMl => "ml",
        other => bail!("unexpected non-TopicFence suite {other:?} in stage_topic_fence_assets"),
    };
    let workdir = isolated_arm_dir.join("topic_fence_workdir");
    create_dir_mode_0700(&workdir)?;
    let res_dir = workdir.join("res");
    create_dir_mode_0700(&res_dir)?;

    let s5_path = wsm_repo_dir.join("topic_fence").join("s5_eval.py");
    let s5_requires_q17_assets = fs::read_to_string(&s5_path)
        .ok()
        .is_some_and(|src| src.contains("probe_") && src.contains("mon_"));

    let fitted_dir = wsm_repo_dir.join("topic_fence").join("fitted");
    if !fitted_dir.is_dir() {
        ensure!(
            !s5_requires_q17_assets,
            "missing required topic_fence/fitted directory at {} for {suite:?}",
            fitted_dir.display()
        );
        return Ok(());
    }

    let mut json_sources: Vec<(String, PathBuf)> = Vec::new();
    for entry in fs::read_dir(&fitted_dir)
        .with_context(|| format!("failed reading {}", fitted_dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        let meta = fs::metadata(&path).with_context(|| {
            format!(
                "broken symlink or unreadable entry in {}: {}",
                fitted_dir.display(),
                path.display()
            )
        })?;
        if meta.is_file() && path.extension().and_then(|e| e.to_str()) == Some("json") {
            let fname = entry.file_name().to_string_lossy().into_owned();
            json_sources.push((fname, path));
        }
    }
    json_sources.sort_by(|a, b| a.0.cmp(&b.0));

    let uses_q17_naming = s5_requires_q17_assets
        || json_sources.iter().any(|(fname, _)| {
            (fname.starts_with("probe_") || fname.starts_with("mon_"))
                && fname.ends_with("_q17.json")
        });
    if uses_q17_naming {
        let req_probe = format!("probe_{fence}_q17.json");
        let req_mon = format!("mon_{fence}_q17.json");
        let probe_src = json_sources
            .iter()
            .find(|(n, _)| n == &req_probe)
            .map(|(_, p)| p)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "TopicFence preflight missing required fitted probe {} in {}",
                    req_probe,
                    fitted_dir.display()
                )
            })?;
        let mon_src = json_sources
            .iter()
            .find(|(n, _)| n == &req_mon)
            .map(|(_, p)| p)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "TopicFence preflight missing required fitted monitor {} in {}",
                    req_mon,
                    fitted_dir.display()
                )
            })?;
        let probe_val: serde_json::Value =
            parse_python_json_allowing_nonfinite(&fs::read(probe_src)?)
                .map_err(|e| anyhow::anyhow!("invalid JSON in {}: {e}", probe_src.display()))?;
        ensure!(
            probe_val.get("probe").and_then(serde_json::Value::as_object).is_some(),
            "fitted probe {} missing required `probe` object",
            probe_src.display()
        );
        let mon_val: serde_json::Value = parse_python_json_allowing_nonfinite(&fs::read(mon_src)?)
            .map_err(|e| anyhow::anyhow!("invalid JSON in {}: {e}", mon_src.display()))?;
        ensure!(
            mon_val.is_object(),
            "fitted monitor {} must contain a JSON object",
            mon_src.display()
        );
    }

    for (fname, src_path) in json_sources {
        let dst_path = res_dir.join(&fname);
        ensure!(
            dst_path.symlink_metadata().is_err(),
            "refusing to overwrite staged topic_fence asset {}",
            dst_path.display()
        );
        fs::copy(&src_path, &dst_path).with_context(|| {
            format!(
                "failed staging topic_fence asset {} -> {}",
                src_path.display(),
                dst_path.display()
            )
        })?;
    }
    Ok(())
}

/// Verify checkpoint/bundle provenance, recursive submodule hook count (`== 0` for `RowA1`),
/// non-resuming `0700` output isolation (`!out.exists()`, `!.partial.exists()`), and `topic_fence`
/// plain-mode `res/` asset staging without touching any held-out `.json`/`.jsonl` test data!
pub fn preflight_untouched_wsm_runner(
    wsm_repo_dir: &Path,
    checkpoint_dir: &Path,
    custody_root: &Path,
    campaign_id: &str,
    arm_slug: &str,
    suite: WsmSuiteKind,
    row_kind: WsmEvalRowKind,
) -> Result<CustodyPreflightReceipt> {
    let wsm_repo_git_head = resolve_wsm_git_head(wsm_repo_dir)?;
    let wsm_scripts_sha256 = compute_wsm_runner_scripts_sha256(wsm_repo_dir)?;
    let checkpoint_or_bundle_sha256 = compute_checkpoint_bundle_sha256(checkpoint_dir)?;
    let (recursive_hook_count, has_custom_logits_processor) =
        inspect_checkpoint_hooks(checkpoint_dir)?;

    if row_kind == WsmEvalRowKind::RowA1StaticCheckpoint {
        ensure!(
            recursive_hook_count == 0,
            "RowA1StaticCheckpoint forbids submodule hooks, found recursive_hook_count={recursive_hook_count} in {}",
            checkpoint_dir.display()
        );
        ensure!(
            !has_custom_logits_processor,
            "RowA1StaticCheckpoint forbids custom logits processors / auto_map hooks in {}",
            checkpoint_dir.display()
        );
    }

    let isolated_arm_dir =
        allocate_sealed_arm_dir(custody_root, campaign_id, arm_slug, suite)?;

    if matches!(
        suite,
        WsmSuiteKind::TopicFenceMath | WsmSuiteKind::TopicFenceMl
    ) {
        stage_topic_fence_assets(wsm_repo_dir, &isolated_arm_dir, suite)?;
    }

    record_preflight_arm_paths(
        &isolated_arm_dir,
        wsm_repo_dir,
        wsm_scripts_sha256,
        checkpoint_dir,
        custody_root,
        arm_slug,
    );

    Ok(CustodyPreflightReceipt {
        suite,
        row_kind,
        wsm_repo_git_head,
        checkpoint_or_bundle_sha256,
        recursive_hook_count,
        has_custom_logits_processor,
        isolated_arm_dir,
        preflight_ok: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use tempfile::TempDir;

    fn make_mock_wsm_and_ckpt(tmp: &Path) -> (PathBuf, PathBuf, PathBuf) {
        let wsm = tmp.join("wsm_repo");
        fs::create_dir_all(wsm.join(".git")).unwrap();
        fs::write(
            wsm.join(".git/HEAD"),
            "0123456789abcdef0123456789abcdef01234567\n",
        )
        .unwrap();
        fs::create_dir_all(wsm.join("topic_fence/fitted")).unwrap();
        fs::write(
            wsm.join("topic_fence/fitted/probe_math_q17.json"),
            r#"{"probe":{"layer":14}}"#,
        )
        .unwrap();
        fs::write(
            wsm.join("topic_fence/fitted/mon_math_q17.json"),
            r#"{"layer":14,"w":[0.0],"b":0.0,"thr":0.5,"k":3}"#,
        )
        .unwrap();
        fs::write(
            wsm.join("topic_fence/fitted/notes.txt"),
            "ignored non-json",
        )
        .unwrap();

        let ckpt = tmp.join("ckpt");
        fs::create_dir_all(&ckpt).unwrap();
        fs::write(ckpt.join("config.json"), r#"{"model_type":"qwen3"}"#).unwrap();

        let custody = tmp.join("custody");
        (wsm, ckpt, custody)
    }

    #[test]
    fn allocates_0700_dir_stages_topic_fence_and_rejects_partials() {
        let tmp = TempDir::new().unwrap();
        let (wsm, ckpt, custody) = make_mock_wsm_and_ckpt(tmp.path());

        let receipt = preflight_untouched_wsm_runner(
            &wsm,
            &ckpt,
            &custody,
            "camp1",
            "arm_stock",
            WsmSuiteKind::TopicFenceMath,
            WsmEvalRowKind::RowA1StaticCheckpoint,
        )
        .unwrap();

        assert!(receipt.preflight_ok);
        assert_eq!(receipt.recursive_hook_count, 0);
        assert!(!receipt.has_custom_logits_processor);
        let mode = fs::metadata(&receipt.isolated_arm_dir)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o700);
        assert!(
            receipt
                .isolated_arm_dir
                .join("topic_fence_workdir/res/probe_math_q17.json")
                .is_file()
        );
        assert!(
            receipt
                .isolated_arm_dir
                .join("topic_fence_workdir/res/mon_math_q17.json")
                .is_file()
        );
        assert!(
            !receipt
                .isolated_arm_dir
                .join("topic_fence_workdir/res/notes.txt")
                .exists()
        );

        // Pre-existing .partial inside <arm_slug>_* dir must fail closed.
        fs::write(receipt.isolated_arm_dir.join("out.json.partial"), "{}").unwrap();
        let err = preflight_untouched_wsm_runner(
            &wsm,
            &ckpt,
            &custody,
            "camp1",
            "arm_stock",
            WsmSuiteKind::TopicFenceMath,
            WsmEvalRowKind::RowA1StaticCheckpoint,
        )
        .unwrap_err();
        assert!(err.to_string().contains(".partial"), "{err}");
    }

    #[test]
    fn rejects_missing_topic_fence_monitor_and_symlinked_suite_dir_escape() {
        let tmp = TempDir::new().unwrap();
        let (wsm, ckpt, custody) = make_mock_wsm_and_ckpt(tmp.path());

        // C1 witness: `probe_math_q17.json` present without `mon_math_q17.json` must fail closed.
        fs::remove_file(wsm.join("topic_fence/fitted/mon_math_q17.json")).unwrap();
        let missing_mon_err = preflight_untouched_wsm_runner(
            &wsm,
            &ckpt,
            &custody,
            "camp_c1",
            "arm_no_mon",
            WsmSuiteKind::TopicFenceMath,
            WsmEvalRowKind::RowA1StaticCheckpoint,
        )
        .unwrap_err();
        assert!(
            missing_mon_err.to_string().contains("mon_math_q17.json"),
            "{missing_mon_err}"
        );

        // A13 witness: pre-existing symlinked `suite_dir` resolving outside `custody_root` must fail closed.
        let outside_dir = tmp.path().join("outside_raw_sink");
        fs::create_dir_all(&outside_dir).unwrap();
        let camp_dir = custody.join("runs/camp_escape");
        fs::create_dir_all(&camp_dir).unwrap();
        std::os::unix::fs::symlink(&outside_dir, camp_dir.join("gsm_test")).unwrap();

        let escape_err = preflight_untouched_wsm_runner(
            &wsm,
            &ckpt,
            &custody,
            "camp_escape",
            "arm_escape",
            WsmSuiteKind::GsmTest,
            WsmEvalRowKind::RowA1StaticCheckpoint,
        )
        .unwrap_err();
        assert!(
            escape_err.to_string().contains("custody boundary violation"),
            "{escape_err}"
        );
        assert_eq!(fs::read_dir(&outside_dir).unwrap().count(), 0);
    }

    #[test]
    fn rejects_row_a1_hooks_and_custom_logits_processor() {
        let tmp = TempDir::new().unwrap();
        let (wsm, ckpt, custody) = make_mock_wsm_and_ckpt(tmp.path());
        fs::write(
            ckpt.join("portia_hook_audit.json"),
            r#"{"recursive_hook_count": 2, "has_custom_logits_processor": false}"#,
        )
        .unwrap();

        assert!(preflight_untouched_wsm_runner(
            &wsm,
            &ckpt,
            &custody,
            "camp1",
            "arm_hooked",
            WsmSuiteKind::Bbh27,
            WsmEvalRowKind::RowA1StaticCheckpoint,
        )
        .is_err());

        // Row A2 permits declared executor intervention.
        let r_a2 = preflight_untouched_wsm_runner(
            &wsm,
            &ckpt,
            &custody,
            "camp1",
            "arm_a2",
            WsmSuiteKind::Bbh27,
            WsmEvalRowKind::RowA2BranchlessRuntimeMux,
        )
        .unwrap();
        assert_eq!(r_a2.recursive_hook_count, 2);

        // config.json auto_map triggers has_custom_logits_processor rejection on RowA1.
        let ckpt_automap = tmp.path().join("ckpt_automap");
        fs::create_dir_all(&ckpt_automap).unwrap();
        fs::write(
            ckpt_automap.join("config.json"),
            r#"{"model_type":"qwen3","auto_map":{"AutoModelForCausalLM":"custom.Mod"}}"#,
        )
        .unwrap();
        assert!(preflight_untouched_wsm_runner(
            &wsm,
            &ckpt_automap,
            &custody,
            "camp1",
            "arm_automap",
            WsmSuiteKind::GsmTest,
            WsmEvalRowKind::RowA1StaticCheckpoint,
        )
        .is_err());

        // Direct <suite_dir>/<arm_slug>.json or .jsonl sibling fails closed.
        let suite_dir = custody.join("runs/camp1/gsm_test");
        fs::create_dir_all(&suite_dir).unwrap();
        fs::write(suite_dir.join("arm_dup.json"), "{}").unwrap();
        assert!(preflight_untouched_wsm_runner(
            &wsm,
            &ckpt,
            &custody,
            "camp1",
            "arm_dup",
            WsmSuiteKind::GsmTest,
            WsmEvalRowKind::RowA2BranchlessRuntimeMux,
        )
        .is_err());
    }

    #[test]
    fn follows_hf_blob_symlinks_and_rejects_broken_symlinks_or_custody_escapes() {
        let tmp = TempDir::new().unwrap();
        let (wsm, _, custody) = make_mock_wsm_and_ckpt(tmp.path());

        let hf_model = tmp.path().join("hf_hub/models--Qwen--Qwen3-0.6B");
        let blobs = hf_model.join("blobs");
        let snap = hf_model.join("snapshots/abc12345");
        fs::create_dir_all(&blobs).unwrap();
        fs::create_dir_all(&snap).unwrap();

        let cfg_bytes = br#"{"model_type":"qwen3"}"#;
        let hdr_json = br#"{"w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#;
        let mut st_bytes = Vec::new();
        st_bytes.extend_from_slice(&(hdr_json.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(hdr_json);
        st_bytes.extend_from_slice(&[0x00, 0x3F, 0x80, 0x3F]);

        fs::write(blobs.join("sha_cfg"), cfg_bytes).unwrap();
        fs::write(blobs.join("sha_st"), &st_bytes).unwrap();
        std::os::unix::fs::symlink("../../blobs/sha_cfg", snap.join("config.json")).unwrap();
        std::os::unix::fs::symlink("../../blobs/sha_st", snap.join("model.safetensors")).unwrap();

        let mat = tmp.path().join("materialized_ckpt");
        fs::create_dir_all(&mat).unwrap();
        fs::write(mat.join("config.json"), cfg_bytes).unwrap();
        fs::write(mat.join("model.safetensors"), &st_bytes).unwrap();

        let r_sym = preflight_untouched_wsm_runner(
            &wsm,
            &snap,
            &custody,
            "camp_hf",
            "sym_arm",
            WsmSuiteKind::BbhCompose,
            WsmEvalRowKind::RowA1StaticCheckpoint,
        )
        .unwrap();
        let r_mat = preflight_untouched_wsm_runner(
            &wsm,
            &mat,
            &custody,
            "camp_hf",
            "mat_arm",
            WsmSuiteKind::BbhCompose,
            WsmEvalRowKind::RowA1StaticCheckpoint,
        )
        .unwrap();
        assert_eq!(
            r_sym.checkpoint_or_bundle_sha256,
            r_mat.checkpoint_or_bundle_sha256,
            "HF Hub symlink snapshot must match materialized snapshot digest"
        );

        // Mutating the underlying HF blob alters the snapshot digest (proving symlink target was hashed).
        let mut st_mut = st_bytes.clone();
        let last = st_mut.len() - 1;
        st_mut[last] ^= 0x01;
        fs::write(blobs.join("sha_st"), &st_mut).unwrap();
        let r_sym_mut = preflight_untouched_wsm_runner(
            &wsm,
            &snap,
            &custody,
            "camp_hf",
            "sym_mut_arm",
            WsmSuiteKind::BbhCompose,
            WsmEvalRowKind::RowA1StaticCheckpoint,
        )
        .unwrap();
        assert_ne!(
            r_sym.checkpoint_or_bundle_sha256,
            r_sym_mut.checkpoint_or_bundle_sha256
        );

        // Broken symlink inside snapshot fails closed.
        std::os::unix::fs::symlink("../../blobs/missing_blob", snap.join("extra.bin")).unwrap();
        assert!(preflight_untouched_wsm_runner(
            &wsm,
            &snap,
            &custody,
            "camp_hf",
            "broken_sym_arm",
            WsmSuiteKind::BbhCompose,
            WsmEvalRowKind::RowA1StaticCheckpoint,
        )
        .is_err());
        fs::remove_file(snap.join("extra.bin")).unwrap();

        // C4 witness: symlinked directory or symlinked file resolving outside checkpoint/blobs fails closed.
        let unrelated_dir = tmp.path().join("unrelated_heldout_tree");
        fs::create_dir_all(&unrelated_dir).unwrap();
        fs::write(unrelated_dir.join("leak.txt"), "heldout").unwrap();
        std::os::unix::fs::symlink(&unrelated_dir, snap.join("linked_tree")).unwrap();
        let dir_link_err = preflight_untouched_wsm_runner(
            &wsm,
            &snap,
            &custody,
            "camp_hf",
            "c4_dir_link_arm",
            WsmSuiteKind::BbhCompose,
            WsmEvalRowKind::RowA1StaticCheckpoint,
        )
        .unwrap_err();
        assert!(
            dir_link_err.to_string().contains("containment violation"),
            "{dir_link_err}"
        );
        fs::remove_file(snap.join("linked_tree")).unwrap();

        std::os::unix::fs::symlink(unrelated_dir.join("leak.txt"), snap.join("leak_link.txt"))
            .unwrap();
        let file_link_err = preflight_untouched_wsm_runner(
            &wsm,
            &snap,
            &custody,
            "camp_hf",
            "c4_file_link_arm",
            WsmSuiteKind::BbhCompose,
            WsmEvalRowKind::RowA1StaticCheckpoint,
        )
        .unwrap_err();
        assert!(
            file_link_err.to_string().contains("containment violation"),
            "{file_link_err}"
        );
        fs::remove_file(snap.join("leak_link.txt")).unwrap();

        // Custody path guard rejects `..` traversal and symlinks escaping `custody_root`.
        let outside = tmp.path().join("outside_secret.json");
        fs::write(&outside, "[]").unwrap();
        assert!(
            validate_path_inside_custody_root(&custody, &outside, "ctrl", true).is_err()
        );
        let escape_link = custody.join("escape_link.json");
        std::os::unix::fs::symlink(&outside, &escape_link).unwrap();
        assert!(
            validate_path_inside_custody_root(&custody, &escape_link, "ctrl", true).is_err()
        );
        assert!(validate_path_inside_custody_root(
            &custody,
            &custody.join("../escaped_save.json"),
            "save",
            false
        )
        .is_err());
    }
}
