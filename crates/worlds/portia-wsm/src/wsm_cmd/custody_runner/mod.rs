//! Sealed untouched WSM scorer subprocess runner & aggregate-only paired discordant reducer
//! (`wsm_cmd::custody_runner`, `Bricks 2B6 & 2C6a`).

mod bbh;
mod gsm;
mod ifeval;
mod row_a2_mux;
mod stats;
mod topic_fence;

#[cfg(test)]
pub(crate) use bbh::BBH27_TOOL_TASKS;
pub use row_a2_mux::{
    RowA2GenerationAttestation, ROW_A2_GENERATION_ATTESTATION_FILENAME,
    ROW_A2_GENERATION_ATTESTATION_SCHEMA_V1,
};
pub use stats::{reduce_paired_custody_aggregates, CustodyAggregateReport, PairedArmComparison};

use crate::wsm_cmd::custody_preflight::{
    compute_wsm_runner_scripts_sha256, lookup_preflight_checkpoint_dir,
    lookup_preflight_custody_root, lookup_preflight_registration, preflight_untouched_wsm_runner,
    validate_path_inside_custody_root, CustodyPreflightReceipt, WsmEvalRowKind, WsmSuiteKind,
};
use anyhow::{bail, ensure, Context, Result};
use portia_core::relay::protocol::sibling_deflation::BranchlessBankMuxWireSpec;
use row_a2_mux::{generate_sealed_row_a2_mux_predictions, RowA2AttestationInputs};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use stats::validate_verdict_coverage;
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

/// Configuration for sealed external WSM custody evaluation (`Brick 2C6a`).
///
/// All per-item verdict caches (`control_arm_verdict_paths`, `save_verdicts_json`) and `RowA2`
/// mux generation inputs (`row_a2_mux_generations_path`) are validated strictly inside
/// `custody_root`, while `out_aggregate_json` emits only the zero-text `CustodyAggregateReport`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustodyEvalConfig {
    pub wsm_repo_dir: PathBuf,
    pub checkpoint_dir: PathBuf,
    pub custody_root: PathBuf,
    pub campaign_id: String,
    pub arm_slug: String,
    pub suite: WsmSuiteKind,
    pub row_kind: WsmEvalRowKind,
    #[serde(default)]
    pub control_arm_verdict_paths: BTreeMap<String, PathBuf>,
    #[serde(default)]
    pub save_verdicts_json: Option<PathBuf>,
    #[serde(
        default,
        alias = "candidate_mux_predictions",
        alias = "candidate_mux_predictions_path"
    )]
    pub row_a2_mux_generations_path: Option<PathBuf>,
    #[serde(default)]
    pub model_family: Option<String>,
    #[serde(default)]
    pub cartridge_path: Option<PathBuf>,
    #[serde(default)]
    pub register_mux_json_path: Option<PathBuf>,
    #[serde(default)]
    pub tensor_vm_bundle_dir: Option<PathBuf>,
    #[serde(default)]
    pub out_aggregate_json: Option<PathBuf>,
}

/// Hashed per-item verdict tuple retained strictly in memory for paired CI reduction (`0` prompt/text strings!).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HashedCustodyItemVerdict {
    pub item_id_sha256: String,
    pub stratum: String,
    pub passed: bool,
    pub response_sha256: String,
    pub finish_kind: String,
    pub emitted_tokens: usize,
}

pub(super) fn sha256_hex_str(s: &str) -> String {
    let mut h = Sha256::new();
    h.update(s.as_bytes());
    hex::encode(h.finalize())
}

fn verify_sealed_arm_dir_ready(preflight: &CustodyPreflightReceipt) -> Result<()> {
    ensure!(
        preflight.preflight_ok,
        "refusing sealed WSM run: preflight_ok is false"
    );
    if preflight.row_kind == WsmEvalRowKind::RowA1StaticCheckpoint {
        ensure!(
            preflight.recursive_hook_count == 0 && !preflight.has_custom_logits_processor,
            "refusing RowA1StaticCheckpoint run with hooks={} custom_logits_processor={}",
            preflight.recursive_hook_count,
            preflight.has_custom_logits_processor
        );
    }
    ensure!(
        preflight.isolated_arm_dir.is_dir(),
        "isolated_arm_dir does not exist: {}",
        preflight.isolated_arm_dir.display()
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&preflight.isolated_arm_dir)
            .with_context(|| format!("stat {}", preflight.isolated_arm_dir.display()))?
            .permissions()
            .mode()
            & 0o777;
        ensure!(
            mode == 0o700,
            "isolated_arm_dir {} must have mode 0700, found {:04o}",
            preflight.isolated_arm_dir.display(),
            mode
        );
    }
    Ok(())
}

fn resolve_checkpoint_for_runner(preflight: &CustodyPreflightReceipt) -> Result<PathBuf> {
    if let Some(ckpt) = lookup_preflight_checkpoint_dir(&preflight.isolated_arm_dir) {
        return Ok(ckpt);
    }
    bail!(
        "checkpoint_dir not registered for isolated_arm_dir {} (run preflight_untouched_wsm_runner first)",
        preflight.isolated_arm_dir.display()
    )
}

pub(super) fn run_checked_command(cmd: &mut Command, label: &str) -> Result<()> {
    let status = cmd
        .status()
        .with_context(|| format!("failed spawning untouched WSM runner ({label})"))?;
    ensure!(
        status.success(),
        "untouched WSM runner ({label}) exited with non-zero status: {status}"
    );
    Ok(())
}

pub(super) fn assert_fresh_output_target(out_path: &Path) -> Result<()> {
    ensure!(
        out_path.symlink_metadata().is_err(),
        "non-resuming custody violation: output already exists at {}",
        out_path.display()
    );
    let partial_path = PathBuf::from(format!("{}.partial", out_path.display()));
    ensure!(
        partial_path.symlink_metadata().is_err(),
        "non-resuming custody violation: .partial already exists at {}",
        partial_path.display()
    );
    Ok(())
}

pub(super) fn write_sealed_file_mode_0600(path: &Path, bytes: &[u8]) -> Result<()> {
    assert_fresh_output_target(path)?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("failed creating exclusive sealed file {}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        f.set_permissions(fs::Permissions::from_mode(0o600))?;
    }
    f.write_all(bytes)?;
    f.sync_all()?;
    Ok(())
}

pub(super) fn load_json_rows_flexible(path: &Path) -> Result<Vec<serde_json::Value>> {
    let raw_bytes = fs::read(path).with_context(|| format!("failed reading {}", path.display()))?;
    if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&raw_bytes) {
        if let Some(arr) = val.get("rows").and_then(serde_json::Value::as_array) {
            return Ok(arr.clone());
        }
        if let Some(arr) = val.as_array() {
            return Ok(arr.clone());
        }
    }
    let text = std::str::from_utf8(&raw_bytes)
        .with_context(|| format!("invalid UTF-8 in {}", path.display()))?;
    let mut rows = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: serde_json::Value = serde_json::from_str(trimmed)
            .with_context(|| format!("invalid JSONL row at {}:{}", path.display(), idx + 1))?;
        rows.push(row);
    }
    ensure!(
        !rows.is_empty(),
        "no `rows` array or JSONL records found in {}",
        path.display()
    );
    Ok(rows)
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StoredVerdictPayload {
    Array(Vec<HashedCustodyItemVerdict>),
    Envelope {
        #[serde(default)]
        suite: Option<WsmSuiteKind>,
        verdicts: Vec<HashedCustodyItemVerdict>,
    },
}

fn load_sealed_custody_verdicts_json(
    path: &Path,
    expected_suite: WsmSuiteKind,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    let raw =
        fs::read(path).with_context(|| format!("failed reading verdicts at {}", path.display()))?;
    let parsed: StoredVerdictPayload = serde_json::from_slice(&raw)
        .with_context(|| format!("invalid verdict JSON in {}", path.display()))?;
    match parsed {
        StoredVerdictPayload::Array(items) => Ok(items),
        StoredVerdictPayload::Envelope { suite, verdicts } => {
            if let Some(s) = suite {
                ensure!(
                    s == expected_suite,
                    "control verdict suite mismatch in {}: expected {expected_suite:?}, found {s:?}",
                    path.display()
                );
            }
            Ok(verdicts)
        }
    }
}

fn ensure_restricted_custody_parent_dirs(
    custody_root: &Path,
    target_file: &Path,
) -> Result<PathBuf> {
    let canon_root = fs::canonicalize(custody_root)
        .with_context(|| format!("failed canonicalizing {}", custody_root.display()))?;
    let parent = target_file
        .parent()
        .ok_or_else(|| anyhow::anyhow!("missing parent directory for {}", target_file.display()))?;
    ensure!(
        parent.starts_with(&canon_root),
        "custody boundary violation: parent {} is outside {}",
        parent.display(),
        canon_root.display()
    );
    let rel = parent.strip_prefix(&canon_root)?;
    let mut cur = canon_root.clone();
    for comp in rel.components() {
        cur.push(comp);
        if !cur.exists() {
            fs::create_dir(&cur)
                .with_context(|| format!("failed creating custody subdir {}", cur.display()))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&cur, fs::Permissions::from_mode(0o700))?;
            }
        }
    }
    let canon_parent = fs::canonicalize(&cur)?;
    ensure!(
        canon_parent.starts_with(&canon_root),
        "custody boundary violation: canonical parent {} escaped {}",
        canon_parent.display(),
        canon_root.display()
    );
    Ok(canon_parent)
}

fn write_sealed_custody_verdicts_json(
    custody_root: &Path,
    validated_save_path: &Path,
    verdicts: &[HashedCustodyItemVerdict],
) -> Result<()> {
    assert_fresh_output_target(validated_save_path)?;
    let canon_parent = ensure_restricted_custody_parent_dirs(custody_root, validated_save_path)?;
    let fname = validated_save_path
        .file_name()
        .ok_or_else(|| anyhow::anyhow!("missing filename on {}", validated_save_path.display()))?;
    let final_dest = canon_parent.join(fname);
    assert_fresh_output_target(&final_dest)?;

    let mut tmp = tempfile::NamedTempFile::new_in(&canon_parent)
        .with_context(|| format!("failed allocating tempfile in {}", canon_parent.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        tmp.as_file()
            .set_permissions(fs::Permissions::from_mode(0o600))?;
    }
    let bytes = serde_json::to_vec_pretty(verdicts)?;
    tmp.write_all(&bytes)?;
    tmp.as_file().sync_all()?;
    tmp.persist_noclobber(&final_dest)
        .map_err(|e| anyhow::anyhow!("failed persisting {}: {}", final_dest.display(), e.error))?;
    Ok(())
}

fn resolve_custody_root_for_preflight(preflight: &CustodyPreflightReceipt) -> Result<PathBuf> {
    if let Some(root) = lookup_preflight_custody_root(&preflight.isolated_arm_dir) {
        return Ok(root);
    }
    // Fallback layout: <custody_root>/runs/<campaign_id>/<suite_slug>/<arm_slug>_<uuid>
    let mut anc = preflight.isolated_arm_dir.ancestors();
    let _arm_dir = anc.next();
    let _suite_dir = anc.next();
    let _camp_dir = anc.next();
    let runs_dir = anc.next();
    let maybe_root = anc.next();
    if let (Some(runs), Some(root)) = (runs_dir, maybe_root) {
        if runs.file_name().and_then(|s| s.to_str()) == Some("runs") && root.is_dir() {
            return Ok(root.to_path_buf());
        }
    }
    bail!(
        "unable to resolve custody_root for isolated_arm_dir {}",
        preflight.isolated_arm_dir.display()
    )
}

fn sha256_file_hex(path: &Path) -> Result<String> {
    let bytes =
        fs::read(path).with_context(|| format!("failed reading {} for sha256", path.display()))?;
    let mut h = Sha256::new();
    h.update(&bytes);
    Ok(hex::encode(h.finalize()))
}

fn validate_and_hash_tensor_vm_bundle_dir(bundle_dir: &Path) -> Result<(PathBuf, String, String)> {
    ensure!(
        !bundle_dir.to_string_lossy().trim().is_empty(),
        "--tensor-vm-bundle-dir must not be empty or whitespace-only"
    );
    ensure!(
        bundle_dir.is_dir(),
        "--tensor-vm-bundle-dir does not exist or is not a directory: {}",
        bundle_dir.display()
    );
    let manifest_path = bundle_dir.join("manifest.json");
    ensure!(
        manifest_path.is_file(),
        "--tensor-vm-bundle-dir missing required manifest.json: {}",
        manifest_path.display()
    );
    let tables_path = bundle_dir.join("tables.safetensors");
    ensure!(
        tables_path.is_file(),
        "--tensor-vm-bundle-dir missing required tables.safetensors: {}",
        tables_path.display()
    );
    let manifest_sha256 = sha256_file_hex(&manifest_path)?;
    let tables_sha256 = sha256_file_hex(&tables_path)?;
    let canon_dir = fs::canonicalize(bundle_dir).unwrap_or_else(|_| bundle_dir.to_path_buf());
    Ok((canon_dir, manifest_sha256, tables_sha256))
}

fn is_valid_sha256_hex_64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub(super) fn compute_tensor_vm_bundle_sha256(
    manifest_sha256: &str,
    tables_sha256: &str,
) -> String {
    let mut h = Sha256::new();
    h.update(b"portia-wsm-row-a2-tensor-vm-bundle-v1\0");
    h.update(manifest_sha256.as_bytes());
    h.update(b"\0");
    h.update(tables_sha256.as_bytes());
    hex::encode(h.finalize())
}

#[cfg(test)]
pub(super) fn setup_mock_repo_and_ckpt(tmp: &Path) -> (PathBuf, PathBuf, PathBuf) {
    let wsm = tmp.join("wsm_mock");
    fs::create_dir_all(wsm.join(".git")).unwrap();
    fs::write(
        wsm.join(".git/HEAD"),
        "fedcba9876543210fedcba9876543210fedcba98\n",
    )
    .unwrap();

    let ckpt = tmp.join("ckpt_mock");
    fs::create_dir_all(&ckpt).unwrap();
    fs::write(ckpt.join("config.json"), br#"{"model_type":"qwen3"}"#).unwrap();

    let custody = tmp.join("custody_vault");
    (wsm, ckpt, custody)
}

mod evaluation;
pub use evaluation::{
    execute_custody_eval, run_sealed_wsm_custody_arm, run_sealed_wsm_custody_arm_with_mux,
    verify_sealed_row_a2_generation_attestation,
};

#[cfg(test)]
mod tests;
