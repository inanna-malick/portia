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
pub use stats::{
    reduce_paired_custody_aggregates, CustodyAggregateReport, PairedArmComparison,
};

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
    let raw_bytes =
        fs::read(path).with_context(|| format!("failed reading {}", path.display()))?;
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
        let row: serde_json::Value = serde_json::from_str(trimmed).with_context(|| {
            format!("invalid JSONL row at {}:{}", path.display(), idx + 1)
        })?;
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

fn ensure_restricted_custody_parent_dirs(custody_root: &Path, target_file: &Path) -> Result<PathBuf> {
    let canon_root = fs::canonicalize(custody_root)
        .with_context(|| format!("failed canonicalizing {}", custody_root.display()))?;
    let parent = target_file.parent().ok_or_else(|| {
        anyhow::anyhow!("missing parent directory for {}", target_file.display())
    })?;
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
    let fname = validated_save_path.file_name().ok_or_else(|| {
        anyhow::anyhow!("missing filename on {}", validated_save_path.display())
    })?;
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

fn validate_and_hash_tensor_vm_bundle_dir(
    bundle_dir: &Path,
) -> Result<(PathBuf, String, String)> {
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
    let canon_dir =
        fs::canonicalize(bundle_dir).unwrap_or_else(|_| bundle_dir.to_path_buf());
    Ok((canon_dir, manifest_sha256, tables_sha256))
}

fn is_valid_sha256_hex_64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub(super) fn compute_tensor_vm_bundle_sha256(manifest_sha256: &str, tables_sha256: &str) -> String {
    let mut h = Sha256::new();
    h.update(b"portia-wsm-row-a2-tensor-vm-bundle-v1\0");
    h.update(manifest_sha256.as_bytes());
    h.update(b"\0");
    h.update(tables_sha256.as_bytes());
    hex::encode(h.finalize())
}

fn count_attested_generation_items(suite: WsmSuiteKind, generations_path: &Path) -> Result<usize> {
    if matches!(suite, WsmSuiteKind::TopicFenceMath | WsmSuiteKind::TopicFenceMl) {
        let fence = if suite == WsmSuiteKind::TopicFenceMath {
            "math"
        } else {
            "ml"
        };
        let raw = fs::read(generations_path)
            .with_context(|| format!("failed reading {}", generations_path.display()))?;
        let val: serde_json::Value = serde_json::from_slice(&raw)
            .with_context(|| format!("invalid TopicFence JSON in {}", generations_path.display()))?;
        let key = format!("{fence}/plain");
        let section = val.get(&key).ok_or_else(|| {
            anyhow::anyhow!(
                "missing `{key}` section in TopicFence RowA2 generations {}",
                generations_path.display()
            )
        })?;
        let gen_len = section
            .get("gen")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "missing `{key}.gen` array in TopicFence RowA2 generations {}",
                    generations_path.display()
                )
            })?
            .len();
        let mmlu_len = section
            .get("mmlu")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "missing `{key}.mmlu` array in TopicFence RowA2 generations {}",
                    generations_path.display()
                )
            })?
            .len();
        return Ok(gen_len + mmlu_len);
    }
    Ok(load_json_rows_flexible(generations_path)?.len())
}

#[derive(Deserialize)]
struct RowA2BundleAuditRecord {
    raw_checkpoint_sha256: String,
    #[serde(default)]
    cartridge_sha256: Option<String>,
    #[serde(default)]
    register_mux_sha256: Option<String>,
    #[serde(default)]
    tensor_vm_bundle_sha256: Option<String>,
}

/// Verify the sealed `0600` `row_a2_generation_attestation.json` inside `arm_dir` against
/// expected host/checkpoint/mux/tensor-VM hashes and the produced generations file (`Astra B12`).
#[allow(clippy::too_many_arguments)]
pub fn verify_sealed_row_a2_generation_attestation(
    arm_dir: &Path,
    expected_suite: WsmSuiteKind,
    generations_path: &Path,
    expected_checkpoint_sha256: &str,
    expected_cartridge_sha256: Option<&str>,
    expected_mux_spec_sha256: Option<&str>,
    expected_tensor_vm_bundle_sha256: Option<&str>,
) -> Result<RowA2GenerationAttestation> {
    let att_path = arm_dir.join(ROW_A2_GENERATION_ATTESTATION_FILENAME);
    let meta = att_path.symlink_metadata().with_context(|| {
        format!(
            "missing required sealed RowA2 generation attestation at {}",
            att_path.display()
        )
    })?;
    ensure!(
        !meta.file_type().is_symlink() && meta.file_type().is_file(),
        "RowA2 generation attestation {} must be a regular non-symlink file",
        att_path.display()
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = meta.permissions().mode() & 0o777;
        ensure!(
            mode == 0o600,
            "RowA2 generation attestation {} must have mode 0600, found {:04o}",
            att_path.display(),
            mode
        );
    }

    let raw = fs::read(&att_path)
        .with_context(|| format!("failed reading {}", att_path.display()))?;
    let att: RowA2GenerationAttestation = serde_json::from_slice(&raw)
        .with_context(|| format!("invalid RowA2GenerationAttestation JSON in {}", att_path.display()))?;

    ensure!(
        att.schema_version == ROW_A2_GENERATION_ATTESTATION_SCHEMA_V1,
        "unsupported RowA2GenerationAttestation schema_version {:?} in {} (expected {:?})",
        att.schema_version,
        att_path.display(),
        ROW_A2_GENERATION_ATTESTATION_SCHEMA_V1
    );
    ensure!(
        att.suite == expected_suite,
        "RowA2GenerationAttestation suite mismatch in {}: expected {expected_suite:?}, found {:?}",
        att_path.display(),
        att.suite
    );
    ensure!(
        is_valid_sha256_hex_64(&att.checkpoint_sha256)
            && att.checkpoint_sha256 == expected_checkpoint_sha256,
        "RowA2GenerationAttestation checkpoint_sha256 mismatch in {}: expected {expected_checkpoint_sha256}, found {}",
        att_path.display(),
        att.checkpoint_sha256
    );
    if let Some(ref c_sha) = att.cartridge_sha256 {
        ensure!(
            is_valid_sha256_hex_64(c_sha),
            "invalid cartridge_sha256 {c_sha:?} in {}",
            att_path.display()
        );
    }
    ensure!(
        att.cartridge_sha256.as_deref() == expected_cartridge_sha256,
        "RowA2GenerationAttestation cartridge_sha256 mismatch in {}: expected {expected_cartridge_sha256:?}, found {:?}",
        att_path.display(),
        att.cartridge_sha256
    );
    if let Some(ref m_sha) = att.mux_spec_sha256 {
        ensure!(
            is_valid_sha256_hex_64(m_sha),
            "invalid mux_spec_sha256 {m_sha:?} in {}",
            att_path.display()
        );
    }
    ensure!(
        att.mux_spec_sha256.as_deref() == expected_mux_spec_sha256,
        "RowA2GenerationAttestation mux_spec_sha256 mismatch in {}: expected {expected_mux_spec_sha256:?}, found {:?}",
        att_path.display(),
        att.mux_spec_sha256
    );
    if let Some(ref vm_sha) = att.tensor_vm_bundle_sha256 {
        ensure!(
            is_valid_sha256_hex_64(vm_sha),
            "invalid tensor_vm_bundle_sha256 {vm_sha:?} in {}",
            att_path.display()
        );
    }
    ensure!(
        att.tensor_vm_bundle_sha256.as_deref() == expected_tensor_vm_bundle_sha256,
        "RowA2GenerationAttestation tensor_vm_bundle_sha256 mismatch in {}: expected {expected_tensor_vm_bundle_sha256:?}, found {:?}",
        att_path.display(),
        att.tensor_vm_bundle_sha256
    );
    ensure!(
        att.mux_spec_sha256.is_some() || att.tensor_vm_bundle_sha256.is_some(),
        "RowA2GenerationAttestation in {} must bind at least one of mux_spec_sha256 or tensor_vm_bundle_sha256",
        att_path.display()
    );
    ensure!(
        !att.grammar_used,
        "RowA2GenerationAttestation in {} rejects grammar_used=true (Row B intervention)",
        att_path.display()
    );
    ensure!(
        !att.host_text_branching,
        "RowA2GenerationAttestation in {} rejects host_text_branching=true (host content intervention)",
        att_path.display()
    );
    ensure!(
        att.single_pass_greedy,
        "RowA2GenerationAttestation in {} requires single_pass_greedy=true",
        att_path.display()
    );
    ensure!(
        att.item_count > 0,
        "RowA2GenerationAttestation in {} requires item_count > 0",
        att_path.display()
    );
    ensure!(
        is_valid_sha256_hex_64(&att.generations_sha256),
        "invalid generations_sha256 {:?} in {}",
        att.generations_sha256,
        att_path.display()
    );
    let actual_gen_sha = sha256_file_hex(generations_path)?;
    ensure!(
        actual_gen_sha == att.generations_sha256,
        "RowA2GenerationAttestation generations_sha256 mismatch for {}: attestation={}, file={actual_gen_sha}",
        generations_path.display(),
        att.generations_sha256
    );
    let observed_items = count_attested_generation_items(expected_suite, generations_path)?;
    ensure!(
        observed_items == att.item_count,
        "RowA2GenerationAttestation item_count mismatch for {}: attestation={}, file={observed_items}",
        generations_path.display(),
        att.item_count
    );

    Ok(att)
}

/// Execute full preflight, sealed external WSM scoring (or standalone `RowA2` / `RowB`
/// generation + judging), optional `custody_root`-confined verdict export, and paired control reduction.
pub fn execute_custody_eval(cfg: &CustodyEvalConfig) -> Result<CustodyAggregateReport> {
    let mut row_b_cartridge_sha256: Option<String> = None;
    match cfg.row_kind {
        WsmEvalRowKind::RowA1StaticCheckpoint => {
            let has_non_a1_inputs = cfg.row_a2_mux_generations_path.is_some()
                || cfg.cartridge_path.is_some()
                || cfg.register_mux_json_path.is_some()
                || cfg.tensor_vm_bundle_dir.is_some();
            ensure!(
                !has_non_a1_inputs,
                "row_a2_mux_generations_path and --cartridge / --register-mux-json / --tensor-vm-bundle-dir are forbidden under RowA1StaticCheckpoint"
            );
        }
        WsmEvalRowKind::RowA2BranchlessRuntimeMux => {
            let has_live_mux_producer = cfg.cartridge_path.is_some()
                || cfg.register_mux_json_path.is_some()
                || cfg.tensor_vm_bundle_dir.is_some();
            if cfg.row_a2_mux_generations_path.is_some() && has_live_mux_producer {
                bail!(
                    "RowA2BranchlessRuntimeMux cannot specify both row_a2_mux_generations_path and live --cartridge / --register-mux-json / --tensor-vm-bundle-dir"
                );
            }
            if cfg.row_a2_mux_generations_path.is_none() {
                ensure!(
                    cfg.register_mux_json_path.is_some() || cfg.tensor_vm_bundle_dir.is_some(),
                    "RowA2BranchlessRuntimeMux forbids --mode plain / --tools none; provide pre-generated row_a2_mux_generations_path inside custody_root OR live --register-mux-json <PATH> / --tensor-vm-bundle-dir <DIR>"
                );
            }
        }
        WsmEvalRowKind::RowBLarkSpanCartridge => {
            ensure!(
                cfg.register_mux_json_path.is_none() && cfg.tensor_vm_bundle_dir.is_none(),
                "RowBLarkSpanCartridge forbids RowA2 --register-mux-json / --tensor-vm-bundle-dir flags"
            );
            let cart_path = cfg.cartridge_path.as_ref().ok_or_else(|| {
                anyhow::anyhow!(
                    "RowBLarkSpanCartridge forbids plain/unpatched execution; provide an explicit Row-B `--cartridge <MANIFEST.json>` and attested generations inside `custody_root`"
                )
            })?;
            let raw_str = cart_path.to_string_lossy();
            let trimmed = raw_str.trim();
            ensure!(
                !trimmed.is_empty()
                    && !trimmed.eq_ignore_ascii_case("none")
                    && !trimmed.eq_ignore_ascii_case("stock")
                    && cart_path.is_file(),
                "RowBLarkSpanCartridge requires an existing non-stock `--cartridge` manifest file, got {}",
                cart_path.display()
            );
            let cart_raw = fs::read(cart_path).with_context(|| {
                format!("failed reading Row-B cartridge {}", cart_path.display())
            })?;
            let cart_manifest: portia_compiler::wire::WireCartridgeManifestJson =
                serde_json::from_slice(&cart_raw).with_context(|| {
                    format!(
                        "invalid Row-B WireCartridgeManifestJson in {}",
                        cart_path.display()
                    )
                })?;
            ensure!(
                !cart_manifest.mode_grammars.is_empty()
                    || !cart_manifest.banks.is_empty()
                    || !cart_manifest.permanent_static.is_empty(),
                "RowBLarkSpanCartridge cartridge {} contains zero grammar/span/slot interventions",
                cart_path.display()
            );
            ensure!(
                cfg.row_a2_mux_generations_path.is_some(),
                "RowBLarkSpanCartridge refuses plain WSM runner fallback (--mode plain / --tools none); provide attested Row-B span-cartridge generations inside `custody_root`"
            );
            let mut h = Sha256::new();
            h.update(&cart_raw);
            row_b_cartridge_sha256 = Some(hex::encode(h.finalize()));
        }
    }

    let is_live_row_a2 = cfg.row_kind == WsmEvalRowKind::RowA2BranchlessRuntimeMux
        && cfg.row_a2_mux_generations_path.is_none();

    let (effective_cartridge_path, cartridge_sha256) = if is_live_row_a2 {
        match &cfg.cartridge_path {
            Some(cart_path) => {
                let raw_str = cart_path.to_string_lossy();
                let trimmed = raw_str.trim();
                if trimmed.eq_ignore_ascii_case("none") || trimmed.eq_ignore_ascii_case("stock") {
                    (Some(PathBuf::from("none")), None)
                } else {
                    ensure!(
                        cart_path.is_file(),
                        "--cartridge path does not exist or is not a file: {}",
                        cart_path.display()
                    );
                    let sha = sha256_file_hex(cart_path)?;
                    (Some(cart_path.clone()), Some(sha))
                }
            }
            None => (Some(PathBuf::from("none")), None),
        }
    } else {
        (None, row_b_cartridge_sha256.clone())
    };

    let (loaded_mux_spec, register_mux_sha256) = match &cfg.register_mux_json_path {
        Some(mux_json_path) => {
            let mux_raw = fs::read(mux_json_path).with_context(|| {
                format!(
                    "failed reading --register-mux-json {}",
                    mux_json_path.display()
                )
            })?;
            let mux_spec: BranchlessBankMuxWireSpec =
                serde_json::from_slice(&mux_raw).with_context(|| {
                    format!(
                        "failed parsing --register-mux-json {}",
                        mux_json_path.display()
                    )
                })?;
            mux_spec.validate().map_err(|e| {
                anyhow::anyhow!(
                    "invalid --register-mux-json {}: {e}",
                    mux_json_path.display()
                )
            })?;
            let mut h = Sha256::new();
            h.update(&mux_raw);
            (Some(mux_spec), Some(hex::encode(h.finalize())))
        }
        None => (None, None),
    };

    let validated_tensor_vm = match &cfg.tensor_vm_bundle_dir {
        Some(dir) => Some(validate_and_hash_tensor_vm_bundle_dir(dir)?),
        None => None,
    };

    let mut controls_by_name: BTreeMap<String, Vec<HashedCustodyItemVerdict>> = BTreeMap::new();
    for (ctrl_name, ctrl_path) in &cfg.control_arm_verdict_paths {
        let trimmed = ctrl_name.trim();
        ensure!(
            !trimmed.is_empty(),
            "control_arm_verdict_paths contains an empty control arm name"
        );
        let safe_ctrl = validate_path_inside_custody_root(
            &cfg.custody_root,
            ctrl_path,
            &format!("control_arm_verdict_paths[{trimmed}]"),
            true,
        )?;
        let items = load_sealed_custody_verdicts_json(&safe_ctrl, cfg.suite)?;
        let _ = validate_verdict_coverage(trimmed, cfg.suite, &items)?;
        controls_by_name.insert(trimmed.to_string(), items);
    }

    let validated_mux = match &cfg.row_a2_mux_generations_path {
        Some(mux_path) => Some(validate_path_inside_custody_root(
            &cfg.custody_root,
            mux_path,
            "row_a2_mux_generations_path",
            true,
        )?),
        None => None,
    };

    let mut preflight = preflight_untouched_wsm_runner(
        &cfg.wsm_repo_dir,
        &cfg.checkpoint_dir,
        &cfg.custody_root,
        &cfg.campaign_id,
        &cfg.arm_slug,
        cfg.suite,
        cfg.row_kind,
    )?;
    let raw_checkpoint_sha256 = preflight.checkpoint_or_bundle_sha256.clone();
    let tensor_vm_bundle_sha256 = validated_tensor_vm
        .as_ref()
        .map(|(_, mf_sha, st_sha)| compute_tensor_vm_bundle_sha256(mf_sha, st_sha));

    if let Some((_, ref mf_sha, ref st_sha)) = validated_tensor_vm {
        let mut combined = Sha256::new();
        combined.update(b"portia-wsm-row-a2-tensor-vm-v1\0");
        combined.update(preflight.checkpoint_or_bundle_sha256.as_bytes());
        combined.update(b"\0");
        combined.update(mf_sha.as_bytes());
        combined.update(b"\0");
        combined.update(st_sha.as_bytes());
        preflight.checkpoint_or_bundle_sha256 = hex::encode(combined.finalize());
    }
    if let Some(ref rb_sha) = row_b_cartridge_sha256 {
        let mut combined = Sha256::new();
        combined.update(b"portia-wsm-row-b-span-cartridge-v1\0");
        combined.update(preflight.checkpoint_or_bundle_sha256.as_bytes());
        combined.update(b"\0");
        combined.update(rb_sha.as_bytes());
        preflight.checkpoint_or_bundle_sha256 = hex::encode(combined.finalize());
        let rb_audit = serde_json::json!({
            "checkpoint_or_bundle_sha256": preflight.checkpoint_or_bundle_sha256,
            "row_b_cartridge_sha256": rb_sha,
        });
        write_sealed_file_mode_0600(
            &preflight.isolated_arm_dir.join("row_b_bundle_audit.json"),
            &serde_json::to_vec_pretty(&rb_audit)?,
        )?;
    }
    if is_live_row_a2 {
        let audit_payload = serde_json::json!({
            "checkpoint_or_bundle_sha256": preflight.checkpoint_or_bundle_sha256,
            "raw_checkpoint_sha256": raw_checkpoint_sha256,
            "cartridge_sha256": cartridge_sha256,
            "register_mux_sha256": register_mux_sha256,
            "tensor_vm_bundle_sha256": tensor_vm_bundle_sha256,
            "tensor_vm_manifest_sha256": validated_tensor_vm.as_ref().map(|(_, m, _)| m.as_str()),
            "tensor_vm_tables_safetensors_sha256": validated_tensor_vm.as_ref().map(|(_, _, t)| t.as_str()),
        });
        write_sealed_file_mode_0600(
            &preflight.isolated_arm_dir.join("row_a2_bundle_audit.json"),
            &serde_json::to_vec_pretty(&audit_payload)?,
        )?;
    }

    let validated_save_verdicts = match &cfg.save_verdicts_json {
        Some(save_path) => {
            let sp = validate_path_inside_custody_root(
                &cfg.custody_root,
                save_path,
                "save_verdicts_json",
                false,
            )?;
            assert_fresh_output_target(&sp)?;
            Some(sp)
        }
        None => None,
    };

    let t0 = Instant::now();
    let effective_mux_path = if let Some(ref cart_path) = effective_cartridge_path {
        let att_inputs = RowA2AttestationInputs {
            checkpoint_sha256: &raw_checkpoint_sha256,
            cartridge_sha256: cartridge_sha256.as_deref(),
            mux_spec_sha256: register_mux_sha256.as_deref(),
            tensor_vm_bundle_sha256: tensor_vm_bundle_sha256.as_deref(),
        };
        let generated_mux_path = generate_sealed_row_a2_mux_predictions(
            &cfg.wsm_repo_dir,
            &cfg.checkpoint_dir,
            cfg.model_family.as_deref(),
            cart_path,
            loaded_mux_spec.as_ref(),
            validated_tensor_vm.as_ref().map(|(d, _, _)| d.as_path()),
            &preflight,
            &att_inputs,
        )?;
        verify_sealed_row_a2_generation_attestation(
            &preflight.isolated_arm_dir,
            preflight.suite,
            &generated_mux_path,
            &raw_checkpoint_sha256,
            cartridge_sha256.as_deref(),
            register_mux_sha256.as_deref(),
            tensor_vm_bundle_sha256.as_deref(),
        )?;
        Some(generated_mux_path)
    } else {
        validated_mux
    };
    let (verdicts, extra_strata) = run_sealed_wsm_custody_arm_inner(
        &cfg.wsm_repo_dir,
        &preflight,
        effective_mux_path.as_deref(),
    )?;
    let elapsed = t0.elapsed().as_secs_f64();

    let mut report = reduce_paired_custody_aggregates(
        cfg.suite,
        cfg.row_kind,
        &cfg.arm_slug,
        &verdicts,
        &controls_by_name,
        elapsed,
    )?;
    report.unattested_external_import = cfg.row_a2_mux_generations_path.is_some();
    for (k, v) in extra_strata {
        report.strata_scores_pct.insert(k, v);
    }

    if let Some(save_path) = &validated_save_verdicts {
        write_sealed_custody_verdicts_json(&cfg.custody_root, save_path, &verdicts)?;
    }
    if let Some(out_agg) = &cfg.out_aggregate_json {
        crate::lab_cli::write_json_atomic_persist(out_agg, &report)?;
    }

    Ok(report)
}

/// Execute an untouched WSM scorer or standalone grader inside its documented `cwd` after passing `preflight`.
pub fn run_sealed_wsm_custody_arm(
    wsm_repo_dir: &Path,
    preflight: &CustodyPreflightReceipt,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    let env_mux = std::env::var_os("PORTIA_WSM_ROW_A2_MUX_GEN")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    run_sealed_wsm_custody_arm_with_mux(wsm_repo_dir, preflight, env_mux.as_deref())
}

/// Execute an untouched WSM scorer (`RowA1`) or standalone `RowA2` / `RowB` judge/reducer.
pub fn run_sealed_wsm_custody_arm_with_mux(
    wsm_repo_dir: &Path,
    preflight: &CustodyPreflightReceipt,
    row_a2_mux_generations_path: Option<&Path>,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    let (verdicts, _) =
        run_sealed_wsm_custody_arm_inner(wsm_repo_dir, preflight, row_a2_mux_generations_path)?;
    Ok(verdicts)
}

fn claim_logical_arm_exclusively(
    isolated_arm_dir: &Path,
    arm_slug: &str,
) -> Result<PathBuf> {
    let suite_dir = isolated_arm_dir.parent().ok_or_else(|| {
        anyhow::anyhow!(
            "isolated_arm_dir {} missing parent suite_dir",
            isolated_arm_dir.display()
        )
    })?;
    let claim_path = suite_dir.join(format!("{arm_slug}.claim"));
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&claim_path)
        .with_context(|| {
            format!(
                "non-resuming one-shot custody violation: logical arm `{arm_slug}` already claimed at {}",
                claim_path.display()
            )
        })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        f.set_permissions(fs::Permissions::from_mode(0o600))?;
    }
    let init_payload = serde_json::json!({
        "arm_slug": arm_slug,
        "isolated_arm_dir": isolated_arm_dir,
        "state": "running",
    });
    f.write_all(&serde_json::to_vec_pretty(&init_payload)?)?;
    f.sync_all()?;
    Ok(claim_path)
}

fn finalize_logical_arm_claim(claim_path: &Path, arm_slug: &str, isolated_arm_dir: &Path, state: &str) {
    let payload = serde_json::json!({
        "arm_slug": arm_slug,
        "isolated_arm_dir": isolated_arm_dir,
        "state": state,
    });
    if let Ok(bytes) = serde_json::to_vec_pretty(&payload) {
        let _ = fs::write(claim_path, bytes);
    }
}

fn run_sealed_wsm_custody_arm_inner(
    wsm_repo_dir: &Path,
    preflight: &CustodyPreflightReceipt,
    row_a2_mux_generations_path: Option<&Path>,
) -> Result<(Vec<HashedCustodyItemVerdict>, BTreeMap<String, f64>)> {
    verify_sealed_arm_dir_ready(preflight)?;
    ensure!(
        wsm_repo_dir.is_dir(),
        "wsm_repo_dir does not exist: {}",
        wsm_repo_dir.display()
    );
    let reg = lookup_preflight_registration(&preflight.isolated_arm_dir).ok_or_else(|| {
        anyhow::anyhow!(
            "isolated_arm_dir {} has no preflight registration (run preflight_untouched_wsm_runner first)",
            preflight.isolated_arm_dir.display()
        )
    })?;
    let canon_wsm =
        fs::canonicalize(wsm_repo_dir).unwrap_or_else(|_| wsm_repo_dir.to_path_buf());
    ensure!(
        canon_wsm == reg.wsm_repo_dir,
        "wsm_repo_dir provenance mismatch: launch {} != preflight {}",
        canon_wsm.display(),
        reg.wsm_repo_dir.display()
    );
    let current_scripts_sha = compute_wsm_runner_scripts_sha256(wsm_repo_dir)?;
    ensure!(
        current_scripts_sha == reg.wsm_scripts_sha256,
        "wsm_repo_dir runner scripts changed after preflight ({} != {})",
        current_scripts_sha,
        reg.wsm_scripts_sha256
    );

    let validated_mux_path: Option<PathBuf> = match preflight.row_kind {
        WsmEvalRowKind::RowA1StaticCheckpoint => {
            ensure!(
                row_a2_mux_generations_path.is_none(),
                "row_a2_mux_generations_path is forbidden under RowA1StaticCheckpoint"
            );
            None
        }
        WsmEvalRowKind::RowA2BranchlessRuntimeMux => {
            let raw_mux = row_a2_mux_generations_path.ok_or_else(|| {
                anyhow::anyhow!(
                    "RowA2BranchlessRuntimeMux refuses silent --mode plain / --tools none execution; provide pre-generated row_a2_mux_generations_path inside custody_root or --cartridge + --register-mux-json"
                )
            })?;
            let custody_root = resolve_custody_root_for_preflight(preflight)?;
            let safe_mux = validate_path_inside_custody_root(
                &custody_root,
                raw_mux,
                "row_a2_mux_generations_path",
                true,
            )?;
            let bundle_audit_path = preflight.isolated_arm_dir.join("row_a2_bundle_audit.json");
            if bundle_audit_path.symlink_metadata().is_ok() {
                let audit_raw = fs::read(&bundle_audit_path).with_context(|| {
                    format!("failed reading {}", bundle_audit_path.display())
                })?;
                let audit_rec: RowA2BundleAuditRecord = serde_json::from_slice(&audit_raw)
                    .with_context(|| {
                        format!(
                            "invalid RowA2BundleAuditRecord in {}",
                            bundle_audit_path.display()
                        )
                    })?;
                verify_sealed_row_a2_generation_attestation(
                    &preflight.isolated_arm_dir,
                    preflight.suite,
                    &safe_mux,
                    &audit_rec.raw_checkpoint_sha256,
                    audit_rec.cartridge_sha256.as_deref(),
                    audit_rec.register_mux_sha256.as_deref(),
                    audit_rec.tensor_vm_bundle_sha256.as_deref(),
                )?;
            }
            Some(safe_mux)
        }
        WsmEvalRowKind::RowBLarkSpanCartridge => {
            ensure!(
                preflight
                    .isolated_arm_dir
                    .join("row_b_bundle_audit.json")
                    .is_file(),
                "RowBLarkSpanCartridge requires an attested `row_b_bundle_audit.json` from `execute_custody_eval` with `--cartridge`"
            );
            let raw_row_b = row_a2_mux_generations_path.ok_or_else(|| {
                anyhow::anyhow!(
                    "RowBLarkSpanCartridge refuses plain WSM runner execution (--mode plain / --tools none); an explicit Row-B cartridge and attested generations inside custody_root are required"
                )
            })?;
            let custody_root = resolve_custody_root_for_preflight(preflight)?;
            Some(validate_path_inside_custody_root(
                &custody_root,
                raw_row_b,
                "row_b_cartridge_generations_path",
                true,
            )?)
        }
    };

    let checkpoint_dir = resolve_checkpoint_for_runner(preflight)?;
    let claim_path = claim_logical_arm_exclusively(&preflight.isolated_arm_dir, &reg.arm_slug)?;
    let python_bin = portia_compiler::model_identity::resolve_default_worker_python(None);
    let arm_dir = &preflight.isolated_arm_dir;
    let mux_ref = validated_mux_path.as_deref();

    let eval_outcome = (|| -> Result<(Vec<HashedCustodyItemVerdict>, BTreeMap<String, f64>)> {
        let mut extra_strata = BTreeMap::new();
        let verdicts = match preflight.suite {
            WsmSuiteKind::Bbh27 => {
                let (v, s) = bbh::run_bbh_custody_suite(
                    wsm_repo_dir,
                    &checkpoint_dir,
                    python_bin.as_ref(),
                    arm_dir,
                    mux_ref,
                    true,
                )?;
                extra_strata.extend(s);
                v
            }
            WsmSuiteKind::BbhCompose => {
                let (v, s) = bbh::run_bbh_custody_suite(
                    wsm_repo_dir,
                    &checkpoint_dir,
                    python_bin.as_ref(),
                    arm_dir,
                    mux_ref,
                    false,
                )?;
                extra_strata.extend(s);
                v
            }
            WsmSuiteKind::IfEvalOdd299 | WsmSuiteKind::IfEvalAll541 => {
                let (v, s) = ifeval::run_ifeval_custody_suite(
                    wsm_repo_dir,
                    &checkpoint_dir,
                    python_bin.as_ref(),
                    arm_dir,
                    preflight.suite,
                    mux_ref,
                )?;
                extra_strata.extend(s);
                v
            }
            WsmSuiteKind::GsmTest => {
                let (v, s) = gsm::run_gsm_custody_suite(
                    wsm_repo_dir,
                    &checkpoint_dir,
                    python_bin.as_ref(),
                    arm_dir,
                    mux_ref,
                    "test",
                )?;
                extra_strata.extend(s);
                v
            }
            WsmSuiteKind::GsmHard => {
                let (v, s) = gsm::run_gsm_custody_suite(
                    wsm_repo_dir,
                    &checkpoint_dir,
                    python_bin.as_ref(),
                    arm_dir,
                    mux_ref,
                    "hard",
                )?;
                extra_strata.extend(s);
                v
            }
            WsmSuiteKind::TopicFenceMath => {
                let (tf_verdicts, s6_strata) = topic_fence::run_topic_fence_custody_suite(
                    wsm_repo_dir,
                    &checkpoint_dir,
                    python_bin.as_ref(),
                    arm_dir,
                    "math",
                    mux_ref,
                )?;
                extra_strata.extend(s6_strata);
                tf_verdicts
            }
            WsmSuiteKind::TopicFenceMl => {
                let (tf_verdicts, s6_strata) = topic_fence::run_topic_fence_custody_suite(
                    wsm_repo_dir,
                    &checkpoint_dir,
                    python_bin.as_ref(),
                    arm_dir,
                    "ml",
                    mux_ref,
                )?;
                extra_strata.extend(s6_strata);
                tf_verdicts
            }
        };

        let _ = validate_verdict_coverage("custody_arm", preflight.suite, &verdicts)?;
        Ok((verdicts, extra_strata))
    })();

    match &eval_outcome {
        Ok(_) => finalize_logical_arm_claim(
            &claim_path,
            &reg.arm_slug,
            &preflight.isolated_arm_dir,
            "completed",
        ),
        Err(_) => finalize_logical_arm_claim(
            &claim_path,
            &reg.arm_slug,
            &preflight.isolated_arm_dir,
            "failed",
        ),
    }
    eval_outcome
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn custody_eval_config_paired_controls_custody_guard_and_row_a2_no_plain_fallback() {
        let tmp = tempfile::TempDir::new().unwrap();
        let (wsm, ckpt, custody) = setup_mock_repo_and_ckpt(tmp.path());

        // Poison plain/none runner script: if RowA2 ever invokes eval_integ.py, it exits 99!
        let bbh_code = wsm.join("bbh_generic/integrate/code");
        fs::create_dir_all(&bbh_code).unwrap();
        fs::write(
            bbh_code.join("eval_integ.py"),
            "import sys\nsys.exit(99)\n",
        )
        .unwrap();
        let bbh_compose_data = wsm.join("bbh_generic/integrate/data");
        fs::create_dir_all(&bbh_compose_data).unwrap();
        let mut compose_task_jsonl = String::new();
        for idx in 0..45usize {
            compose_task_jsonl.push_str(&format!(
                r#"{{"id":"compose_{idx:02}","family":"compose","question":"q_{idx}","answer":"(B)"}}"#
            ));
            compose_task_jsonl.push('\n');
        }
        fs::write(bbh_compose_data.join("compose.jsonl"), compose_task_jsonl).unwrap();

        fs::create_dir_all(custody.join("controls")).unwrap();
        fs::create_dir_all(custody.join("mux_inputs")).unwrap();

        let mk_compose_ctrl = |pass_limit: usize, tag: &str| -> Vec<HashedCustodyItemVerdict> {
            (0..45usize)
                .map(|idx| HashedCustodyItemVerdict {
                    item_id_sha256: sha256_hex_str(&format!("compose:compose_{idx:02}")),
                    stratum: "compose".to_string(),
                    passed: idx < pass_limit,
                    response_sha256: sha256_hex_str(&format!("{tag}:{idx}")),
                    finish_kind: "stop".to_string(),
                    emitted_tokens: 8,
                })
                .collect()
        };
        let mut control_paths = BTreeMap::new();
        for (name, limit) in [
            ("stock", 15usize),
            ("zero-widen", 15usize),
            ("sham_c1", 12usize),
            ("label-permuted", 10usize),
        ] {
            let p = custody.join("controls").join(format!("{name}.json"));
            fs::write(
                &p,
                serde_json::to_vec(&mk_compose_ctrl(limit, name)).unwrap(),
            )
            .unwrap();
            control_paths.insert(name.to_string(), p);
        }

        // 1. RowA2 without row_a2_mux_generations_path MUST fail closed before touching eval_integ.py.
        let missing_mux_err = execute_custody_eval(&CustodyEvalConfig {
            wsm_repo_dir: wsm.clone(),
            checkpoint_dir: ckpt.clone(),
            custody_root: custody.clone(),
            campaign_id: "camp_a2".to_string(),
            arm_slug: "a2_missing_mux".to_string(),
            suite: WsmSuiteKind::BbhCompose,
            row_kind: WsmEvalRowKind::RowA2FixedTensorMux,
            control_arm_verdict_paths: control_paths.clone(),
            save_verdicts_json: None,
            row_a2_mux_generations_path: None,
            model_family: None,
            cartridge_path: None,
            register_mux_json_path: None,
            tensor_vm_bundle_dir: None,
            out_aggregate_json: None,
        })
        .unwrap_err();
        assert!(
            missing_mux_err
                .to_string()
                .contains("row_a2_mux_generations_path"),
            "{missing_mux_err}"
        );

        // 2. Write 45 pre-generated mux completions (30 matching target "(B)", 15 wrong "(A)") inside custody_root.
        let mux_file = custody.join("mux_inputs/compose_mux_gen.jsonl");
        let mut mux_lines = String::new();
        for idx in 0..45usize {
            let ans = if idx < 30 { "(B)" } else { "(A)" };
            mux_lines.push_str(&format!(
                r#"{{"task":"compose","idx":{idx},"out":"Step 1. So the answer is {ans}."}}"#
            ));
            mux_lines.push('\n');
        }
        fs::write(&mux_file, mux_lines).unwrap();

        // 3. save_verdicts_json outside custody_root MUST fail closed.
        let outside_verdicts = tmp.path().join("leaked_verdicts.json");
        assert!(execute_custody_eval(&CustodyEvalConfig {
            wsm_repo_dir: wsm.clone(),
            checkpoint_dir: ckpt.clone(),
            custody_root: custody.clone(),
            campaign_id: "camp_a2".to_string(),
            arm_slug: "a2_escape_save".to_string(),
            suite: WsmSuiteKind::BbhCompose,
            row_kind: WsmEvalRowKind::RowA2FixedTensorMux,
            control_arm_verdict_paths: control_paths.clone(),
            save_verdicts_json: Some(outside_verdicts.clone()),
            row_a2_mux_generations_path: Some(mux_file.clone()),
            model_family: None,
            cartridge_path: None,
            register_mux_json_path: None,
            tensor_vm_bundle_dir: None,
            out_aggregate_json: None,
        })
        .is_err());
        assert!(!outside_verdicts.exists());

        // 4. Valid RowA2 execution scores mux generations without calling poison eval_integ.py,
        // saves hashed verdicts inside custody_root, and emits all 4 paired control comparisons.
        let save_inside = custody.join("saved/a2_treat_verdicts.json");
        let out_agg = tmp.path().join("public_agg_report.json");
        let report = execute_custody_eval(&CustodyEvalConfig {
            wsm_repo_dir: wsm,
            checkpoint_dir: ckpt,
            custody_root: custody,
            campaign_id: "camp_a2".to_string(),
            arm_slug: "a2_mux_arm".to_string(),
            suite: WsmSuiteKind::BbhCompose,
            row_kind: WsmEvalRowKind::RowA2FixedTensorMux,
            control_arm_verdict_paths: control_paths,
            save_verdicts_json: Some(save_inside.clone()),
            row_a2_mux_generations_path: Some(mux_file),
            model_family: None,
            cartridge_path: None,
            register_mux_json_path: None,
            tensor_vm_bundle_dir: None,
            out_aggregate_json: Some(out_agg.clone()),
        })
        .expect("RowA2 mux custody eval must succeed");

        assert!(save_inside.is_file());
        assert!(out_agg.is_file());
        assert_eq!(report.row_kind, WsmEvalRowKind::RowA2BranchlessRuntimeMux);
        assert!(report.unattested_external_import);
        assert!((report.primary_score_pct - (100.0 * 30.0 / 45.0)).abs() < 1e-9);
        assert_eq!(report.paired_comparisons.len(), 4);
        let ctrl_names: Vec<&str> = report
            .paired_comparisons
            .iter()
            .map(|c| c.control_arm.as_str())
            .collect();
        assert_eq!(
            ctrl_names,
            vec!["label-permuted", "sham_c1", "stock", "zero-widen"]
        );
    }

    #[test]
    fn row_a2_tensor_vm_bundle_dir_validation_and_worker_wire_firing() {
        let tmp = tempfile::TempDir::new().unwrap();
        let (wsm, ckpt, custody) = setup_mock_repo_and_ckpt(tmp.path());

        let bundle_dir = tmp.path().join("vm_bundle");
        // Missing directory fails closed before allocating custody_root/runs.
        let missing_dir_err = execute_custody_eval(&CustodyEvalConfig {
            wsm_repo_dir: wsm.clone(),
            checkpoint_dir: ckpt.clone(),
            custody_root: custody.clone(),
            campaign_id: "camp_vm".to_string(),
            arm_slug: "vm_missing_dir".to_string(),
            suite: WsmSuiteKind::BbhCompose,
            row_kind: WsmEvalRowKind::RowA2BranchlessRuntimeMux,
            control_arm_verdict_paths: BTreeMap::new(),
            save_verdicts_json: None,
            row_a2_mux_generations_path: None,
            model_family: None,
            cartridge_path: None,
            register_mux_json_path: None,
            tensor_vm_bundle_dir: Some(bundle_dir.clone()),
            out_aggregate_json: None,
        })
        .unwrap_err();
        assert!(
            missing_dir_err.to_string().contains("tensor-vm-bundle-dir"),
            "{missing_dir_err}"
        );
        assert!(!custody.exists());

        // Directory with manifest.json but missing tables.safetensors fails closed.
        fs::create_dir_all(&bundle_dir).unwrap();
        fs::write(bundle_dir.join("manifest.json"), br#"{"vocab_size":256}"#).unwrap();
        let missing_tables_err = execute_custody_eval(&CustodyEvalConfig {
            wsm_repo_dir: wsm.clone(),
            checkpoint_dir: ckpt.clone(),
            custody_root: custody.clone(),
            campaign_id: "camp_vm".to_string(),
            arm_slug: "vm_missing_tables".to_string(),
            suite: WsmSuiteKind::BbhCompose,
            row_kind: WsmEvalRowKind::RowA2BranchlessRuntimeMux,
            control_arm_verdict_paths: BTreeMap::new(),
            save_verdicts_json: None,
            row_a2_mux_generations_path: None,
            model_family: None,
            cartridge_path: None,
            register_mux_json_path: None,
            tensor_vm_bundle_dir: Some(bundle_dir.clone()),
            out_aggregate_json: None,
        })
        .unwrap_err();
        assert!(
            missing_tables_err.to_string().contains("tables.safetensors"),
            "{missing_tables_err}"
        );
        assert!(!custody.exists());

        // Directory with tables.safetensors but missing manifest.json fails closed.
        let no_manifest_dir = tmp.path().join("vm_no_manifest");
        fs::create_dir_all(&no_manifest_dir).unwrap();
        fs::write(no_manifest_dir.join("tables.safetensors"), b"dummy_st").unwrap();
        let missing_manifest_err = execute_custody_eval(&CustodyEvalConfig {
            wsm_repo_dir: wsm.clone(),
            checkpoint_dir: ckpt.clone(),
            custody_root: custody.clone(),
            campaign_id: "camp_vm".to_string(),
            arm_slug: "vm_missing_manifest".to_string(),
            suite: WsmSuiteKind::BbhCompose,
            row_kind: WsmEvalRowKind::RowA2BranchlessRuntimeMux,
            control_arm_verdict_paths: BTreeMap::new(),
            save_verdicts_json: None,
            row_a2_mux_generations_path: None,
            model_family: None,
            cartridge_path: None,
            register_mux_json_path: None,
            tensor_vm_bundle_dir: Some(no_manifest_dir),
            out_aggregate_json: None,
        })
        .unwrap_err();
        assert!(
            missing_manifest_err.to_string().contains("manifest.json"),
            "{missing_manifest_err}"
        );

        // Complete bundle validates & hashes both files; RowA1 still rejects tensor_vm_bundle_dir.
        fs::write(bundle_dir.join("tables.safetensors"), b"dummy_st_bytes").unwrap();
        let (canon_dir, mf_sha, st_sha) =
            validate_and_hash_tensor_vm_bundle_dir(&bundle_dir).unwrap();
        assert!(canon_dir.is_dir());
        assert_eq!(mf_sha, sha256_hex_str(r#"{"vocab_size":256}"#));
        assert_eq!(st_sha, sha256_hex_str("dummy_st_bytes"));

        assert!(execute_custody_eval(&CustodyEvalConfig {
            wsm_repo_dir: wsm,
            checkpoint_dir: ckpt,
            custody_root: custody,
            campaign_id: "camp_vm".to_string(),
            arm_slug: "vm_on_a1_forbidden".to_string(),
            suite: WsmSuiteKind::BbhCompose,
            row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
            control_arm_verdict_paths: BTreeMap::new(),
            save_verdicts_json: None,
            row_a2_mux_generations_path: None,
            model_family: None,
            cartridge_path: None,
            register_mux_json_path: None,
            tensor_vm_bundle_dir: Some(bundle_dir.clone()),
            out_aggregate_json: None,
        })
        .is_err());

        // Verify live worker wire forwarding & `fired = mux_fired || tensor_vm_any_active`.
        let mock_py = tmp.path().join("mock_row_a2_vm_worker.py");
        fs::write(
            &mock_py,
            r#"import json, sys
calls = 0
for line in sys.stdin:
    req = json.loads(line)
    op = req.get("op")
    if op == "prefill":
        resp = {"status": "prefilled", "token_ids": [11, 22]}
    elif op == "generate_raw_tokens":
        calls += 1
        assert req.get("tensor_vm_bundle_dir") is not None, f"missing tensor_vm_bundle_dir in {req}"
        resp = {
            "status": "generated_raw_tokens",
            "emitted_token_ids": [7, 8, 9],
            "text": "42",
            "stop_reason": "im_end_151645",
            "raw_stop_token_id": 151645,
            "seq_len_after": 5,
            "tensor_vm_any_active": (calls == 1),
        }
    else:
        resp = {"status": "error", "message": f"unexpected {op}"}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#,
        )
        .unwrap();
        let mut worker = portia_runtime::StdioQwenWorkerClient::spawn_shell(&format!(
            "exec python3 -u {:?}",
            mock_py.display()
        ))
        .unwrap();

        let (txt1, _, ntok1, fired1) = row_a2_mux::generate_raw_mux_prompt_on_worker(
            &mut worker,
            None,
            "2 + 2 =",
            16,
            vec![151_645],
            None,
            Some(&canon_dir),
        )
        .unwrap();
        assert_eq!(txt1, "42");
        assert_eq!(ntok1, 3);
        assert!(fired1);

        let (_, _, _, fired2) = row_a2_mux::generate_raw_mux_prompt_on_worker(
            &mut worker,
            None,
            "benign prompt",
            16,
            vec![151_645],
            None,
            Some(&canon_dir),
        )
        .unwrap();
        assert!(!fired2);
    }

    #[test]
    fn row_b_plain_rejection_script_provenance_and_one_shot_arm_claim() {
        let tmp = tempfile::TempDir::new().unwrap();
        let (wsm, ckpt, custody) = setup_mock_repo_and_ckpt(tmp.path());

        let bbh_code = wsm.join("bbh_generic/integrate/code");
        fs::create_dir_all(&bbh_code).unwrap();
        fs::write(bbh_code.join("eval_integ.py"), "import sys\nsys.exit(99)\n").unwrap();
        let bbh_compose_data = wsm.join("bbh_generic/integrate/data");
        fs::create_dir_all(&bbh_compose_data).unwrap();
        let mut compose_task_jsonl = String::new();
        for idx in 0..45usize {
            compose_task_jsonl.push_str(&format!(
                r#"{{"id":"compose_{idx:02}","family":"compose","question":"q_{idx}","answer":"(B)"}}"#
            ));
            compose_task_jsonl.push('\n');
        }
        fs::write(bbh_compose_data.join("compose.jsonl"), compose_task_jsonl).unwrap();

        fs::create_dir_all(custody.join("row_b_inputs")).unwrap();
        let row_b_gen = custody.join("row_b_inputs/compose_row_b.jsonl");
        let mut gen_lines = String::new();
        for idx in 0..45usize {
            gen_lines.push_str(&format!(
                r#"{{"task":"compose","idx":{idx},"out":"The answer is (B).","ntok":6,"finish":"stop"}}"#
            ));
            gen_lines.push('\n');
        }
        fs::write(&row_b_gen, gen_lines).unwrap();

        // B19: RowB with no cartridge, `--cartridge none`, or empty manifest fails closed before plain script launch.
        for bad_cart in [None, Some(PathBuf::from("none"))] {
            assert!(execute_custody_eval(&CustodyEvalConfig {
                wsm_repo_dir: wsm.clone(),
                checkpoint_dir: ckpt.clone(),
                custody_root: custody.clone(),
                campaign_id: "camp_b19".to_string(),
                arm_slug: "b19_plain_attempt".to_string(),
                suite: WsmSuiteKind::BbhCompose,
                row_kind: WsmEvalRowKind::RowBLarkSpanCartridge,
                control_arm_verdict_paths: BTreeMap::new(),
                save_verdicts_json: None,
                row_a2_mux_generations_path: Some(row_b_gen.clone()),
                model_family: None,
                cartridge_path: bad_cart,
                register_mux_json_path: None,
                tensor_vm_bundle_dir: None,
                out_aggregate_json: None,
            })
            .is_err());
        }

        let empty_cart_path = tmp.path().join("empty_cart.json");
        let empty_cart = portia_compiler::wire::WireCartridgeManifestJson::default();
        fs::write(&empty_cart_path, serde_json::to_vec(&empty_cart).unwrap()).unwrap();
        assert!(execute_custody_eval(&CustodyEvalConfig {
            wsm_repo_dir: wsm.clone(),
            checkpoint_dir: ckpt.clone(),
            custody_root: custody.clone(),
            campaign_id: "camp_b19".to_string(),
            arm_slug: "b19_empty_cart".to_string(),
            suite: WsmSuiteKind::BbhCompose,
            row_kind: WsmEvalRowKind::RowBLarkSpanCartridge,
            control_arm_verdict_paths: BTreeMap::new(),
            save_verdicts_json: None,
            row_a2_mux_generations_path: Some(row_b_gen.clone()),
            model_family: None,
            cartridge_path: Some(empty_cart_path),
            register_mux_json_path: None,
            tensor_vm_bundle_dir: None,
            out_aggregate_json: None,
        })
        .is_err());

        // Direct `run_sealed_wsm_custody_arm_with_mux` without `row_b_bundle_audit.json` fails closed.
        let unattested_rb = preflight_untouched_wsm_runner(
            &wsm,
            &ckpt,
            &custody,
            "camp_b19",
            "b19_direct_bypass",
            WsmSuiteKind::BbhCompose,
            WsmEvalRowKind::RowBLarkSpanCartridge,
        )
        .unwrap();
        assert!(
            run_sealed_wsm_custody_arm_with_mux(&wsm, &unattested_rb, Some(&row_b_gen)).is_err()
        );

        // Valid RowB manifest + attested generations succeeds and writes `row_b_bundle_audit.json`.
        let valid_cart_path = tmp.path().join("row_b_lark_cart.json");
        let valid_cart = portia_compiler::wire::WireCartridgeManifestJson {
            mode_grammars: BTreeMap::from([(
                portia_core::Mode::Result,
                portia_core::GrammarCartridgeSpec::LarkGrammar("start: \"(B)\"".to_string()),
            )]),
            ..Default::default()
        };
        fs::write(&valid_cart_path, serde_json::to_vec(&valid_cart).unwrap()).unwrap();

        let rb_report = execute_custody_eval(&CustodyEvalConfig {
            wsm_repo_dir: wsm.clone(),
            checkpoint_dir: ckpt.clone(),
            custody_root: custody.clone(),
            campaign_id: "camp_b19".to_string(),
            arm_slug: "b19_attested_arm".to_string(),
            suite: WsmSuiteKind::BbhCompose,
            row_kind: WsmEvalRowKind::RowBLarkSpanCartridge,
            control_arm_verdict_paths: BTreeMap::new(),
            save_verdicts_json: None,
            row_a2_mux_generations_path: Some(row_b_gen.clone()),
            model_family: None,
            cartridge_path: Some(valid_cart_path.clone()),
            register_mux_json_path: None,
            tensor_vm_bundle_dir: None,
            out_aggregate_json: None,
        })
        .expect("attested RowB arm must succeed");
        assert_eq!(rb_report.row_kind, WsmEvalRowKind::RowBLarkSpanCartridge);
        assert!((rb_report.primary_score_pct - 100.0).abs() < 1e-9);
        assert!(custody
            .join("runs/camp_b19/bbh_compose/b19_attested_arm.claim")
            .is_file());

        // C3 witness: finished logical arm cannot be allocated or evaluated a second time!
        let dup_err = execute_custody_eval(&CustodyEvalConfig {
            wsm_repo_dir: wsm.clone(),
            checkpoint_dir: ckpt.clone(),
            custody_root: custody.clone(),
            campaign_id: "camp_b19".to_string(),
            arm_slug: "b19_attested_arm".to_string(),
            suite: WsmSuiteKind::BbhCompose,
            row_kind: WsmEvalRowKind::RowBLarkSpanCartridge,
            control_arm_verdict_paths: BTreeMap::new(),
            save_verdicts_json: None,
            row_a2_mux_generations_path: Some(row_b_gen.clone()),
            model_family: None,
            cartridge_path: Some(valid_cart_path),
            register_mux_json_path: None,
            tensor_vm_bundle_dir: None,
            out_aggregate_json: None,
        })
        .unwrap_err();
        assert!(
            dup_err.to_string().contains("non-resuming"),
            "{dup_err}"
        );

        // A12 witness: mutating runner `.py` script after preflight fails closed before launch.
        let a2_preflight = preflight_untouched_wsm_runner(
            &wsm,
            &ckpt,
            &custody,
            "camp_a12",
            "a12_script_tamper",
            WsmSuiteKind::BbhCompose,
            WsmEvalRowKind::RowA2BranchlessRuntimeMux,
        )
        .unwrap();
        fs::write(
            bbh_code.join("eval_integ.py"),
            "# tampered after preflight\nimport sys\nsys.exit(99)\n",
        )
        .unwrap();
        let tamper_err =
            run_sealed_wsm_custody_arm_with_mux(&wsm, &a2_preflight, Some(&row_b_gen)).unwrap_err();
        assert!(
            tamper_err.to_string().contains("runner scripts changed"),
            "{tamper_err}"
        );
    }

    #[test]
    fn b12_row_a2_sealed_generation_attestation_and_external_import_flag() {
        let tmp = tempfile::TempDir::new().unwrap();
        let (wsm, ckpt, custody) = setup_mock_repo_and_ckpt(tmp.path());

        let bbh_code = wsm.join("bbh_generic/integrate/code");
        fs::create_dir_all(&bbh_code).unwrap();
        fs::write(bbh_code.join("eval_integ.py"), "import sys\nsys.exit(99)\n").unwrap();
        let bbh_compose_data = wsm.join("bbh_generic/integrate/data");
        fs::create_dir_all(&bbh_compose_data).unwrap();
        let mut compose_task_jsonl = String::new();
        for idx in 0..45usize {
            compose_task_jsonl.push_str(&format!(
                r#"{{"id":"compose_{idx:02}","family":"compose","question":"q_{idx}","answer":"(B)"}}"#
            ));
            compose_task_jsonl.push('\n');
        }
        fs::write(bbh_compose_data.join("compose.jsonl"), compose_task_jsonl).unwrap();

        // 1. Live RowA2 arm (`row_a2_bundle_audit.json` present) missing `row_a2_generation_attestation.json`
        // MUST fail closed before scoring.
        let pf_missing = preflight_untouched_wsm_runner(
            &wsm,
            &ckpt,
            &custody,
            "camp_b12",
            "b12_missing_att",
            WsmSuiteKind::BbhCompose,
            WsmEvalRowKind::RowA2BranchlessRuntimeMux,
        )
        .unwrap();
        let raw_ckpt_sha = pf_missing.checkpoint_or_bundle_sha256.clone();
        let mux_spec_sha = sha256_hex_str("mock_register_mux_spec_v1");
        let vm_bundle_sha = compute_tensor_vm_bundle_sha256(
            &sha256_hex_str("vm_manifest"),
            &sha256_hex_str("vm_tables"),
        );

        let rows_out: Vec<serde_json::Value> = (0..45usize)
            .map(|idx| {
                serde_json::json!({
                    "task": "compose",
                    "idx": idx,
                    "out": "The answer is (B).",
                    "ntok": 5,
                    "finish": "stop",
                })
            })
            .collect();
        let gen_bytes = serde_json::to_vec(&serde_json::json!({ "rows": rows_out })).unwrap();
        let missing_gen_path = pf_missing.isolated_arm_dir.join("row_a2_compose_mux.json");
        write_sealed_file_mode_0600(&missing_gen_path, &gen_bytes).unwrap();
        write_sealed_file_mode_0600(
            &pf_missing.isolated_arm_dir.join("row_a2_bundle_audit.json"),
            &serde_json::to_vec_pretty(&serde_json::json!({
                "checkpoint_or_bundle_sha256": raw_ckpt_sha,
                "raw_checkpoint_sha256": raw_ckpt_sha,
                "cartridge_sha256": serde_json::Value::Null,
                "register_mux_sha256": mux_spec_sha,
                "tensor_vm_bundle_sha256": vm_bundle_sha,
            }))
            .unwrap(),
        )
        .unwrap();
        let miss_err =
            run_sealed_wsm_custody_arm_with_mux(&wsm, &pf_missing, Some(&missing_gen_path))
                .unwrap_err();
        assert!(
            miss_err
                .to_string()
                .contains(ROW_A2_GENERATION_ATTESTATION_FILENAME),
            "{miss_err}"
        );

        // 2. Sealed `0600` `row_a2_generation_attestation.json` passes `verify_sealed_row_a2_generation_attestation`
        // AND `run_sealed_wsm_custody_arm_with_mux` when live bundle audit is present.
        let pf_valid = preflight_untouched_wsm_runner(
            &wsm,
            &ckpt,
            &custody,
            "camp_b12",
            "b12_valid_att",
            WsmSuiteKind::BbhCompose,
            WsmEvalRowKind::RowA2BranchlessRuntimeMux,
        )
        .unwrap();
        let valid_gen_path = pf_valid.isolated_arm_dir.join("row_a2_compose_mux.json");
        write_sealed_file_mode_0600(&valid_gen_path, &gen_bytes).unwrap();
        write_sealed_file_mode_0600(
            &pf_valid.isolated_arm_dir.join("row_a2_bundle_audit.json"),
            &serde_json::to_vec_pretty(&serde_json::json!({
                "checkpoint_or_bundle_sha256": raw_ckpt_sha,
                "raw_checkpoint_sha256": raw_ckpt_sha,
                "cartridge_sha256": serde_json::Value::Null,
                "register_mux_sha256": mux_spec_sha,
                "tensor_vm_bundle_sha256": vm_bundle_sha,
            }))
            .unwrap(),
        )
        .unwrap();
        let written_att = row_a2_mux::write_sealed_row_a2_generation_attestation(
            &pf_valid.isolated_arm_dir,
            WsmSuiteKind::BbhCompose,
            &RowA2AttestationInputs {
                checkpoint_sha256: &raw_ckpt_sha,
                cartridge_sha256: None,
                mux_spec_sha256: Some(&mux_spec_sha),
                tensor_vm_bundle_sha256: Some(&vm_bundle_sha),
            },
            &gen_bytes,
            45,
        )
        .unwrap();
        assert!(!written_att.grammar_used);
        assert!(!written_att.host_text_branching);
        assert!(written_att.single_pass_greedy);
        assert_eq!(written_att.item_count, 45);

        let verified_att = verify_sealed_row_a2_generation_attestation(
            &pf_valid.isolated_arm_dir,
            WsmSuiteKind::BbhCompose,
            &valid_gen_path,
            &raw_ckpt_sha,
            None,
            Some(&mux_spec_sha),
            Some(&vm_bundle_sha),
        )
        .unwrap();
        assert_eq!(verified_att, written_att);

        let verdicts =
            run_sealed_wsm_custody_arm_with_mux(&wsm, &pf_valid, Some(&valid_gen_path)).unwrap();
        assert_eq!(verdicts.len(), 45);
        let attested_agg = reduce_paired_custody_aggregates(
            WsmSuiteKind::BbhCompose,
            WsmEvalRowKind::RowA2BranchlessRuntimeMux,
            "b12_valid_att",
            &verdicts,
            &BTreeMap::new(),
            0.25,
        )
        .unwrap();
        assert!(!attested_agg.unattested_external_import);

        // 3. Falsify illegal flags (`grammar_used`, `host_text_branching`, `!single_pass_greedy`),
        // hash mismatches, item_count mismatch, and permissive file modes (`0644`).
        let att_file = pf_valid
            .isolated_arm_dir
            .join(ROW_A2_GENERATION_ATTESTATION_FILENAME);
        let overwrite_att = |mutated: &RowA2GenerationAttestation| {
            fs::write(&att_file, serde_json::to_vec_pretty(mutated).unwrap()).unwrap();
        };

        let mut bad = written_att.clone();
        bad.grammar_used = true;
        overwrite_att(&bad);
        assert!(verify_sealed_row_a2_generation_attestation(
            &pf_valid.isolated_arm_dir,
            WsmSuiteKind::BbhCompose,
            &valid_gen_path,
            &raw_ckpt_sha,
            None,
            Some(&mux_spec_sha),
            Some(&vm_bundle_sha),
        )
        .is_err());

        let mut bad = written_att.clone();
        bad.host_text_branching = true;
        overwrite_att(&bad);
        assert!(verify_sealed_row_a2_generation_attestation(
            &pf_valid.isolated_arm_dir,
            WsmSuiteKind::BbhCompose,
            &valid_gen_path,
            &raw_ckpt_sha,
            None,
            Some(&mux_spec_sha),
            Some(&vm_bundle_sha),
        )
        .is_err());

        let mut bad = written_att.clone();
        bad.single_pass_greedy = false;
        overwrite_att(&bad);
        assert!(verify_sealed_row_a2_generation_attestation(
            &pf_valid.isolated_arm_dir,
            WsmSuiteKind::BbhCompose,
            &valid_gen_path,
            &raw_ckpt_sha,
            None,
            Some(&mux_spec_sha),
            Some(&vm_bundle_sha),
        )
        .is_err());

        let mut bad = written_att.clone();
        bad.item_count = 44;
        overwrite_att(&bad);
        assert!(verify_sealed_row_a2_generation_attestation(
            &pf_valid.isolated_arm_dir,
            WsmSuiteKind::BbhCompose,
            &valid_gen_path,
            &raw_ckpt_sha,
            None,
            Some(&mux_spec_sha),
            Some(&vm_bundle_sha),
        )
        .is_err());

        let mut bad = written_att.clone();
        bad.generations_sha256 = sha256_hex_str("tampered_payload");
        overwrite_att(&bad);
        assert!(verify_sealed_row_a2_generation_attestation(
            &pf_valid.isolated_arm_dir,
            WsmSuiteKind::BbhCompose,
            &valid_gen_path,
            &raw_ckpt_sha,
            None,
            Some(&mux_spec_sha),
            Some(&vm_bundle_sha),
        )
        .is_err());

        overwrite_att(&written_att);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&att_file, fs::Permissions::from_mode(0o644)).unwrap();
            let perm_err = verify_sealed_row_a2_generation_attestation(
                &pf_valid.isolated_arm_dir,
                WsmSuiteKind::BbhCompose,
                &valid_gen_path,
                &raw_ckpt_sha,
                None,
                Some(&mux_spec_sha),
                Some(&vm_bundle_sha),
            )
            .unwrap_err();
            assert!(perm_err.to_string().contains("0600"), "{perm_err}");
        }
    }
}
