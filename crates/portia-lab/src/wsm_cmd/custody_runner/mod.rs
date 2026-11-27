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
pub use stats::{
    reduce_paired_custody_aggregates, CustodyAggregateReport, PairedArmComparison,
};

use crate::wsm_cmd::custody_preflight::{
    lookup_preflight_checkpoint_dir, lookup_preflight_custody_root,
    preflight_untouched_wsm_runner, validate_path_inside_custody_root, CustodyPreflightReceipt,
    WsmEvalRowKind, WsmSuiteKind,
};
use anyhow::{bail, ensure, Context, Result};
use portia_core::relay::protocol::sibling_deflation::BranchlessBankMuxWireSpec;
use row_a2_mux::generate_sealed_row_a2_mux_predictions;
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
    if let Ok(raw) = std::env::var("PORTIA_WSM_CHECKPOINT_DIR") {
        let p = PathBuf::from(raw.trim());
        if p.is_dir() {
            return Ok(p);
        }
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
    let mut f = fs::File::create(path)
        .with_context(|| format!("failed creating sealed RowA2 file {}", path.display()))?;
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

pub(super) fn strip_think_blocks(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(start) = rest.find("<think>") {
        out.push_str(&rest[..start]);
        if let Some(end) = rest[start + 7..].find("</think>") {
            rest = &rest[start + 7 + end + 8..];
        } else {
            return out;
        }
    }
    out.push_str(rest);
    out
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

/// Execute full preflight, sealed external WSM scoring (or standalone `RowA2` mux generation +
/// judging), optional `custody_root`-confined verdict export, and paired control reduction.
pub fn execute_custody_eval(cfg: &CustodyEvalConfig) -> Result<CustodyAggregateReport> {
    let has_live_mux_producer =
        cfg.cartridge_path.is_some() || cfg.register_mux_json_path.is_some();
    if cfg.row_kind == WsmEvalRowKind::RowA2BranchlessRuntimeMux {
        if cfg.row_a2_mux_generations_path.is_some() && has_live_mux_producer {
            bail!(
                "RowA2BranchlessRuntimeMux cannot specify both row_a2_mux_generations_path and live --cartridge / --register-mux-json"
            );
        }
        if cfg.row_a2_mux_generations_path.is_none() {
            ensure!(
                cfg.cartridge_path.is_some() && cfg.register_mux_json_path.is_some(),
                "RowA2BranchlessRuntimeMux forbids --mode plain / --tools none; provide pre-generated row_a2_mux_generations_path inside custody_root OR both --cartridge <PATH> and --register-mux-json <PATH>"
            );
        }
    } else {
        ensure!(
            cfg.row_a2_mux_generations_path.is_none() && !has_live_mux_producer,
            "row_a2_mux_generations_path and --cartridge / --register-mux-json are only valid under RowA2BranchlessRuntimeMux, got {:?}",
            cfg.row_kind
        );
    }

    let live_mux_inputs = match (&cfg.cartridge_path, &cfg.register_mux_json_path) {
        (Some(cart_path), Some(mux_json_path)) => {
            ensure!(
                cart_path.is_file(),
                "--cartridge path does not exist or is not a file: {}",
                cart_path.display()
            );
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
            Some((cart_path.clone(), mux_spec))
        }
        _ => None,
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

    let preflight = preflight_untouched_wsm_runner(
        &cfg.wsm_repo_dir,
        &cfg.checkpoint_dir,
        &cfg.custody_root,
        &cfg.campaign_id,
        &cfg.arm_slug,
        cfg.suite,
        cfg.row_kind,
    )?;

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
    let effective_mux_path = if let Some((ref cart_path, ref mux_spec)) = live_mux_inputs {
        Some(generate_sealed_row_a2_mux_predictions(
            &cfg.wsm_repo_dir,
            &cfg.checkpoint_dir,
            cfg.model_family.as_deref(),
            cart_path,
            mux_spec,
            &preflight,
        )?)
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

/// Execute an untouched WSM scorer (`RowA1` / `RowB`) or standalone `RowA2` mux judge/reducer.
pub fn run_sealed_wsm_custody_arm_with_mux(
    wsm_repo_dir: &Path,
    preflight: &CustodyPreflightReceipt,
    row_a2_mux_generations_path: Option<&Path>,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    let (verdicts, _) =
        run_sealed_wsm_custody_arm_inner(wsm_repo_dir, preflight, row_a2_mux_generations_path)?;
    Ok(verdicts)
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

    let validated_mux_path: Option<PathBuf> =
        if preflight.row_kind == WsmEvalRowKind::RowA2BranchlessRuntimeMux {
            let raw_mux = row_a2_mux_generations_path.ok_or_else(|| {
                anyhow::anyhow!(
                    "RowA2BranchlessRuntimeMux refuses silent --mode plain / --tools none execution; provide pre-generated row_a2_mux_generations_path inside custody_root or --cartridge + --register-mux-json"
                )
            })?;
            let custody_root = resolve_custody_root_for_preflight(preflight)?;
            Some(validate_path_inside_custody_root(
                &custody_root,
                raw_mux,
                "row_a2_mux_generations_path",
                true,
            )?)
        } else {
            ensure!(
                row_a2_mux_generations_path.is_none(),
                "row_a2_mux_generations_path is forbidden unless row_kind is RowA2BranchlessRuntimeMux (got {:?})",
                preflight.row_kind
            );
            None
        };

    let checkpoint_dir = resolve_checkpoint_for_runner(preflight)?;
    let python_bin = portia_compiler::model_identity::resolve_default_worker_python(None);
    let arm_dir = &preflight.isolated_arm_dir;
    let mux_ref = validated_mux_path.as_deref();
    let mut extra_strata = BTreeMap::new();

    let verdicts = match preflight.suite {
        WsmSuiteKind::Bbh27 => bbh::run_bbh_custody_suite(
            wsm_repo_dir,
            &checkpoint_dir,
            python_bin.as_ref(),
            arm_dir,
            mux_ref,
            true,
        )?,
        WsmSuiteKind::BbhCompose => bbh::run_bbh_custody_suite(
            wsm_repo_dir,
            &checkpoint_dir,
            python_bin.as_ref(),
            arm_dir,
            mux_ref,
            false,
        )?,
        WsmSuiteKind::IfEvalOdd299 | WsmSuiteKind::IfEvalAll541 => ifeval::run_ifeval_custody_suite(
            wsm_repo_dir,
            &checkpoint_dir,
            python_bin.as_ref(),
            arm_dir,
            preflight.suite,
            mux_ref,
        )?,
        WsmSuiteKind::GsmTest => gsm::run_gsm_custody_suite(
            wsm_repo_dir,
            &checkpoint_dir,
            python_bin.as_ref(),
            arm_dir,
            mux_ref,
            "test",
        )?,
        WsmSuiteKind::GsmHard => gsm::run_gsm_custody_suite(
            wsm_repo_dir,
            &checkpoint_dir,
            python_bin.as_ref(),
            arm_dir,
            mux_ref,
            "hard",
        )?,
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
            out_aggregate_json: Some(out_agg.clone()),
        })
        .expect("RowA2 mux custody eval must succeed");

        assert!(save_inside.is_file());
        assert!(out_agg.is_file());
        assert_eq!(report.row_kind, WsmEvalRowKind::RowA2BranchlessRuntimeMux);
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
}
