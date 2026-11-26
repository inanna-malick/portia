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
struct PreflightArmRegistration {
    checkpoint_dir: PathBuf,
    custody_root: PathBuf,
}

fn preflight_checkpoint_registry() -> &'static Mutex<BTreeMap<PathBuf, PreflightArmRegistration>> {
    static REGISTRY: OnceLock<Mutex<BTreeMap<PathBuf, PreflightArmRegistration>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(BTreeMap::new()))
}

pub(crate) fn lookup_preflight_checkpoint_dir(isolated_arm_dir: &Path) -> Option<PathBuf> {
    let guard = preflight_checkpoint_registry().lock().ok()?;
    guard
        .get(isolated_arm_dir)
        .map(|r| r.checkpoint_dir.clone())
        .or_else(|| {
            let canon = fs::canonicalize(isolated_arm_dir).ok()?;
            guard.get(&canon).map(|r| r.checkpoint_dir.clone())
        })
}

pub(crate) fn lookup_preflight_custody_root(isolated_arm_dir: &Path) -> Option<PathBuf> {
    let guard = preflight_checkpoint_registry().lock().ok()?;
    guard
        .get(isolated_arm_dir)
        .map(|r| r.custody_root.clone())
        .or_else(|| {
            let canon = fs::canonicalize(isolated_arm_dir).ok()?;
            guard.get(&canon).map(|r| r.custody_root.clone())
        })
}

fn record_preflight_arm_paths(isolated_arm_dir: &Path, checkpoint_dir: &Path, custody_root: &Path) {
    let resolved_ckpt =
        fs::canonicalize(checkpoint_dir).unwrap_or_else(|_| checkpoint_dir.to_path_buf());
    let resolved_custody =
        fs::canonicalize(custody_root).unwrap_or_else(|_| custody_root.to_path_buf());
    let reg = PreflightArmRegistration {
        checkpoint_dir: resolved_ckpt,
        custody_root: resolved_custody,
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
        let loose_ref = git_dir.join(rel_ref);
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
        let packed_refs = git_dir.join("packed-refs");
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

fn resolve_wsm_git_head(wsm_repo_dir: &Path) -> Result<String> {
    ensure!(
        wsm_repo_dir.is_dir(),
        "wsm_repo_dir does not exist or is not a directory: {}",
        wsm_repo_dir.display()
    );
    let opts = gix::open::Options::isolated().strict_config(false);
    let maybe_repo = gix::open_opts(wsm_repo_dir, opts)
        .ok()
        .or_else(|| gix::open(wsm_repo_dir).ok());
    if let Some(repo) = maybe_repo {
        if let Ok(oid) = repo.head_id() {
            return Ok(oid.detach().to_hex().to_string());
        }
    }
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
        if entry_meta.is_file() {
            let rel = entry
                .path()
                .strip_prefix(checkpoint_dir)
                .unwrap_or(entry.path())
                .to_string_lossy()
                .replace('\\', "/");
            rel_files.push((rel, entry.into_path()));
        }
    }
    rel_files.sort_by(|a, b| a.0.cmp(&b.0));

    ensure!(
        fs::metadata(checkpoint_dir.join("config.json")).is_ok_and(|m| m.is_file()),
        "checkpoint_dir missing required config.json: {}",
        checkpoint_dir.display()
    );
    for (rel, full_path) in &rel_files {
        if full_path.extension().and_then(|s| s.to_str()) == Some("safetensors") {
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

    let suite_dir = custody_root
        .join("runs")
        .join(campaign_id)
        .join(suite_slug(suite));

    if suite_dir.exists() {
        ensure!(
            suite_dir.is_dir(),
            "suite_dir exists and is not a directory: {}",
            suite_dir.display()
        );
        for forbidden in [
            suite_dir.join(arm_slug),
            suite_dir.join(format!("{arm_slug}.partial")),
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
        for entry in fs::read_dir(&suite_dir)
            .with_context(|| format!("failed reading suite_dir {}", suite_dir.display()))?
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
    } else {
        ensure_dir_all_restricted(&suite_dir)?;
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
    Ok(isolated_arm_dir)
}

fn stage_topic_fence_assets(wsm_repo_dir: &Path, isolated_arm_dir: &Path) -> Result<()> {
    let workdir = isolated_arm_dir.join("topic_fence_workdir");
    create_dir_mode_0700(&workdir)?;
    let res_dir = workdir.join("res");
    create_dir_mode_0700(&res_dir)?;

    let fitted_dir = wsm_repo_dir.join("topic_fence").join("fitted");
    if !fitted_dir.is_dir() {
        return Ok(());
    }

    let mut json_sources: Vec<(String, PathBuf)> = Vec::new();
    for entry in fs::read_dir(&fitted_dir)
        .with_context(|| format!("failed reading {}", fitted_dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_file()
            && path.extension().and_then(|e| e.to_str()) == Some("json")
        {
            let fname = entry.file_name().to_string_lossy().into_owned();
            json_sources.push((fname, path));
        }
    }
    json_sources.sort_by(|a, b| a.0.cmp(&b.0));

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
        stage_topic_fence_assets(wsm_repo_dir, &isolated_arm_dir)?;
    }

    record_preflight_arm_paths(&isolated_arm_dir, checkpoint_dir, custody_root);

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
