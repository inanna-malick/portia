//! Sealed untouched WSM scorer subprocess runner & aggregate-only paired discordant reducer
//! (`wsm_cmd::custody_runner`, `Bricks 2B6 & 2C6a`).

use crate::wsm_cmd::custody_preflight::{
    expected_suite_item_count, lookup_preflight_checkpoint_dir, lookup_preflight_custody_root,
    preflight_untouched_wsm_runner, validate_path_inside_custody_root, CustodyPreflightReceipt,
    WsmEvalRowKind, WsmSuiteKind,
};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

/// Canonical 12 BBH-27 tool tasks (`WSM/bbh_generic/PROTOCOL.md:38-41`;
/// `tracking_shuffled_objects_*` accepted as alias for `track_shuffled_objects_*` when unprefixed).
pub(crate) const BBH27_TOOL_TASKS: [&str; 12] = [
    "boolean_expressions",
    "logical_deduction_five_objects",
    "logical_deduction_seven_objects",
    "logical_deduction_three_objects",
    "multistep_arithmetic_two",
    "navigate",
    "object_counting",
    "temporal_sequences",
    "track_shuffled_objects_five_objects",
    "track_shuffled_objects_seven_objects",
    "track_shuffled_objects_three_objects",
    "web_of_lies",
];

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
    #[serde(default)]
    pub row_a2_mux_generations_path: Option<PathBuf>,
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

/// Paired discordant counts & 95% confidence interval between treatment and control arms.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairedArmComparison {
    pub control_arm: String,
    pub treatment_arm: String,
    pub n_11_both_pass: usize,
    pub n_10_treatment_only: usize,
    pub n_01_control_only: usize,
    pub n_00_both_fail: usize,
    pub delta_pp: f64,
    pub ci95_lo_pp: f64,
    pub ci95_hi_pp: f64,
    pub exact_response_hash_match_fraction: f64,
}

/// Public aggregate-only report safe to emit outside `<custody_root>` (`0` held-out item text!).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CustodyAggregateReport {
    pub suite: WsmSuiteKind,
    pub row_kind: WsmEvalRowKind,
    pub arm_slug: String,
    pub expected_item_count: usize,
    pub observed_item_count: usize,
    pub primary_score_pct: f64,
    pub strata_scores_pct: BTreeMap<String, f64>,
    pub paired_comparisons: Vec<PairedArmComparison>,
    pub elapsed_gpu_seconds: f64,
}

fn is_canonical_bbh27_tool_task(task_name: &str) -> bool {
    BBH27_TOOL_TASKS.contains(&task_name)
        || matches!(
            task_name,
            "tracking_shuffled_objects_three_objects"
                | "tracking_shuffled_objects_five_objects"
                | "tracking_shuffled_objects_seven_objects"
        )
}

fn parse_bbh27_stratum(raw: &str) -> Result<(&str, Option<bool>)> {
    let trimmed = raw.trim();
    let (task_name, explicit_tool) = if let Some(rest) = trimmed.strip_prefix("tool:") {
        (rest.trim(), Some(true))
    } else if let Some(rest) = trimmed
        .strip_prefix("nontool:")
        .or_else(|| trimmed.strip_prefix("non_tool:"))
        .or_else(|| trimmed.strip_prefix("non-tool:"))
    {
        (rest.trim(), Some(false))
    } else if let Some(rest) = trimmed.strip_prefix("task:") {
        (rest.trim(), None)
    } else {
        (trimmed, None)
    };
    ensure!(
        !task_name.is_empty() && !task_name.contains(['\n', '\r']),
        "invalid BBH-27 task stratum {raw:?}"
    );
    Ok((task_name, explicit_tool))
}

fn validate_verdict_coverage<'a>(
    arm_label: &str,
    suite: WsmSuiteKind,
    items: &'a [HashedCustodyItemVerdict],
) -> Result<HashMap<&'a str, &'a HashedCustodyItemVerdict>> {
    let expected = expected_suite_item_count(suite);
    ensure!(
        items.len() == expected,
        "coverage mismatch for arm {arm_label:?} on {suite:?}: expected {expected} items, observed {}",
        items.len()
    );

    let mut by_id: HashMap<&'a str, &'a HashedCustodyItemVerdict> =
        HashMap::with_capacity(expected);
    for item in items {
        let key = item.item_id_sha256.trim();
        ensure!(
            !key.is_empty(),
            "empty item_id_sha256 in arm {arm_label:?} on {suite:?}"
        );
        ensure!(
            !item.stratum.trim().is_empty()
                && item.stratum.len() <= 128
                && !item.stratum.contains(['\n', '\r']),
            "invalid stratum label {:?} in arm {arm_label:?}",
            item.stratum
        );
        if by_id.insert(key, item).is_some() {
            bail!(
                "duplicate item_id_sha256 {key:?} in arm {arm_label:?} on {suite:?}"
            );
        }
    }
    Ok(by_id)
}

fn compute_suite_strata_pct(
    suite: WsmSuiteKind,
    items: &[HashedCustodyItemVerdict],
) -> Result<(f64, BTreeMap<String, f64>)> {
    let mut strata_scores_pct = BTreeMap::new();
    if suite == WsmSuiteKind::Bbh27 {
        let mut per_task: BTreeMap<String, (usize, usize, Option<bool>)> = BTreeMap::new();
        for item in items {
            let (task_name, explicit_tool) = parse_bbh27_stratum(&item.stratum)?;
            let entry = per_task
                .entry(task_name.to_string())
                .or_insert((0usize, 0usize, None));
            if let (Some(prev), Some(curr)) = (entry.2, explicit_tool) {
                ensure!(
                    prev == curr,
                    "conflicting tool/nontool classification on BBH-27 task {task_name:?}"
                );
            }
            if entry.2.is_none() {
                entry.2 = explicit_tool;
            }
            entry.0 += usize::from(item.passed);
            entry.1 += 1;
        }

        ensure!(
            per_task.len() == 27,
            "BBH-27 requires exactly 27 distinct tasks, observed {}",
            per_task.len()
        );

        let mut all_sum = 0.0_f64;
        let mut tool_sum = 0.0_f64;
        let mut tool_count = 0usize;
        let mut non_tool_sum = 0.0_f64;
        let mut non_tool_count = 0usize;
        let mut all_item_passed = 0usize;
        let mut all_item_total = 0usize;
        let mut tool_item_passed = 0usize;
        let mut tool_item_total = 0usize;
        let mut non_tool_item_passed = 0usize;
        let mut non_tool_item_total = 0usize;

        for (task_name, (passed, total, explicit_tool)) in &per_task {
            let pct = 100.0 * (*passed as f64) / (*total as f64);
            let is_tool = explicit_tool.unwrap_or_else(|| is_canonical_bbh27_tool_task(task_name));
            all_sum += pct;
            all_item_passed += *passed;
            all_item_total += *total;
            if is_tool {
                tool_sum += pct;
                tool_count += 1;
                tool_item_passed += *passed;
                tool_item_total += *total;
            } else {
                non_tool_sum += pct;
                non_tool_count += 1;
                non_tool_item_passed += *passed;
                non_tool_item_total += *total;
            }
            strata_scores_pct.insert(format!("task:{task_name}"), pct);
        }

        ensure!(
            tool_count == 12 && non_tool_count == 15,
            "BBH-27 requires 12 tool tasks and 15 non-tool tasks, observed ({tool_count} tool, {non_tool_count} non-tool)"
        );
        ensure!(
            all_item_total > 0 && tool_item_total > 0 && non_tool_item_total > 0,
            "BBH-27 strata item counts must be positive"
        );

        let macro_27 = all_sum / 27.0;
        let tool_12_macro = tool_sum / 12.0;
        let non_tool_15_macro = non_tool_sum / 15.0;
        let micro_27 = 100.0 * (all_item_passed as f64) / (all_item_total as f64);
        let tool_12_micro = 100.0 * (tool_item_passed as f64) / (tool_item_total as f64);
        let non_tool_15_micro =
            100.0 * (non_tool_item_passed as f64) / (non_tool_item_total as f64);
        strata_scores_pct.insert("macro_27".to_string(), macro_27);
        strata_scores_pct.insert("tool_12_macro".to_string(), tool_12_macro);
        strata_scores_pct.insert("non_tool_15_macro".to_string(), non_tool_15_macro);
        strata_scores_pct.insert("micro_27".to_string(), micro_27);
        strata_scores_pct.insert("tool_12_micro".to_string(), tool_12_micro);
        strata_scores_pct.insert("non_tool_15_micro".to_string(), non_tool_15_micro);
        return Ok((macro_27, strata_scores_pct));
    }

    let mut by_stratum: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut total_passed = 0usize;
    for item in items {
        total_passed += usize::from(item.passed);
        let entry = by_stratum
            .entry(item.stratum.trim().to_string())
            .or_insert((0, 0));
        entry.0 += usize::from(item.passed);
        entry.1 += 1;
    }
    for (stratum, (passed, count)) in by_stratum {
        strata_scores_pct.insert(stratum, 100.0 * (passed as f64) / (count as f64));
    }
    let primary_score_pct = 100.0 * (total_passed as f64) / (items.len() as f64);
    Ok((primary_score_pct, strata_scores_pct))
}

fn compute_paired_comparison(
    treatment_arm: &str,
    control_arm: &str,
    treatment_items: &[HashedCustodyItemVerdict],
    control_by_id: &HashMap<&str, &HashedCustodyItemVerdict>,
) -> Result<PairedArmComparison> {
    let n = treatment_items.len();
    let mut n_11_both_pass = 0usize;
    let mut n_10_treatment_only = 0usize;
    let mut n_01_control_only = 0usize;
    let mut n_00_both_fail = 0usize;
    let mut exact_hash_matches = 0usize;

    for t in treatment_items {
        let key = t.item_id_sha256.trim();
        let c = control_by_id.get(key).ok_or_else(|| {
            anyhow::anyhow!(
                "control arm {control_arm:?} is missing item_id_sha256 {key:?} present in treatment arm {treatment_arm:?}"
            )
        })?;
        match (t.passed, c.passed) {
            (true, true) => n_11_both_pass += 1,
            (true, false) => n_10_treatment_only += 1,
            (false, true) => n_01_control_only += 1,
            (false, false) => n_00_both_fail += 1,
        }
        if t.response_sha256 == c.response_sha256 {
            exact_hash_matches += 1;
        }
    }

    let n_f64 = n as f64;
    let diff = n_10_treatment_only as f64 - n_01_control_only as f64;
    let delta_pp = 100.0 * diff / n_f64;
    let se_pp = 100.0
        * (((n_10_treatment_only + n_01_control_only) as f64 - diff.powi(2) / n_f64)
            .max(0.0)
            .sqrt())
        / n_f64;
    let z95 = 1.959_963_984_540_054_f64;
    let ci95_lo_pp = delta_pp - z95 * se_pp;
    let ci95_hi_pp = delta_pp + z95 * se_pp;
    let exact_response_hash_match_fraction = exact_hash_matches as f64 / n_f64;

    Ok(PairedArmComparison {
        control_arm: control_arm.to_string(),
        treatment_arm: treatment_arm.to_string(),
        n_11_both_pass,
        n_10_treatment_only,
        n_01_control_only,
        n_00_both_fail,
        delta_pp,
        ci95_lo_pp,
        ci95_hi_pp,
        exact_response_hash_match_fraction,
    })
}

/// Compute aggregate rates, exact coverage checks, and paired discordant CIs from hashed item verdicts.
pub fn reduce_paired_custody_aggregates(
    suite: WsmSuiteKind,
    row_kind: WsmEvalRowKind,
    arm_slug: &str,
    treatment_items: &[HashedCustodyItemVerdict],
    controls_by_name: &BTreeMap<String, Vec<HashedCustodyItemVerdict>>,
    elapsed_gpu_seconds: f64,
) -> Result<CustodyAggregateReport> {
    ensure!(
        !arm_slug.trim().is_empty(),
        "arm_slug must be non-empty in reduce_paired_custody_aggregates"
    );
    ensure!(
        elapsed_gpu_seconds.is_finite() && elapsed_gpu_seconds >= 0.0,
        "elapsed_gpu_seconds must be finite and >= 0.0, got {elapsed_gpu_seconds}"
    );

    let expected_item_count = expected_suite_item_count(suite);
    let _treatment_by_id = validate_verdict_coverage(arm_slug, suite, treatment_items)?;
    let (primary_score_pct, strata_scores_pct) =
        compute_suite_strata_pct(suite, treatment_items)?;

    let mut paired_comparisons = Vec::with_capacity(controls_by_name.len());
    for (control_name, control_items) in controls_by_name {
        let control_by_id = validate_verdict_coverage(control_name, suite, control_items)?;
        paired_comparisons.push(compute_paired_comparison(
            arm_slug,
            control_name,
            treatment_items,
            &control_by_id,
        )?);
    }

    Ok(CustodyAggregateReport {
        suite,
        row_kind,
        arm_slug: arm_slug.to_string(),
        expected_item_count,
        observed_item_count: treatment_items.len(),
        primary_score_pct,
        strata_scores_pct,
        paired_comparisons,
        elapsed_gpu_seconds,
    })
}

fn sha256_hex_str(s: &str) -> String {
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

fn run_checked_command(cmd: &mut Command, label: &str) -> Result<()> {
    let status = cmd
        .status()
        .with_context(|| format!("failed spawning untouched WSM runner ({label})"))?;
    ensure!(
        status.success(),
        "untouched WSM runner ({label}) exited with non-zero status: {status}"
    );
    Ok(())
}

fn assert_fresh_output_target(out_path: &Path) -> Result<()> {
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

/// Execute full preflight, sealed external WSM scoring (or standalone `RowA2` mux judging),
/// optional `custody_root`-confined verdict export, and paired discordant control reduction.
pub fn execute_custody_eval(cfg: &CustodyEvalConfig) -> Result<CustodyAggregateReport> {
    if cfg.row_kind == WsmEvalRowKind::RowA2BranchlessRuntimeMux {
        ensure!(
            cfg.row_a2_mux_generations_path.is_some(),
            "RowA2BranchlessRuntimeMux forbids --mode plain / --tools none; pre-generated row_a2_mux_generations_path inside custody_root is required"
        );
    } else {
        ensure!(
            cfg.row_a2_mux_generations_path.is_none(),
            "row_a2_mux_generations_path is only valid under RowA2BranchlessRuntimeMux, got {:?}",
            cfg.row_kind
        );
    }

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
    let verdicts = run_sealed_wsm_custody_arm_with_mux(
        &cfg.wsm_repo_dir,
        &preflight,
        validated_mux.as_deref(),
    )?;
    let elapsed = t0.elapsed().as_secs_f64();

    let report = reduce_paired_custody_aggregates(
        cfg.suite,
        cfg.row_kind,
        &cfg.arm_slug,
        &verdicts,
        &controls_by_name,
        elapsed,
    )?;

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
                    "RowA2BranchlessRuntimeMux refuses silent --mode plain / --tools none execution; provide pre-generated row_a2_mux_generations_path inside custody_root"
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
    let expected_n = expected_suite_item_count(preflight.suite);

    let verdicts = match preflight.suite {
        WsmSuiteKind::Bbh27 => {
            if let Some(mux_path) = &validated_mux_path {
                score_and_hash_bbh_mux_rows(mux_path, true)?
            } else {
                let cwd = wsm_repo_dir.join("bbh_generic/integrate/code");
                let out_json = arm_dir.join("arm_bbh27.json");
                assert_fresh_output_target(&out_json)?;
                let mut cmd = Command::new(&python_bin);
                cmd.current_dir(&cwd).args([
                    "run27_integ.py",
                    &out_json.to_string_lossy(),
                    "--model",
                    &checkpoint_dir.to_string_lossy(),
                    "--tools",
                    "none",
                    "--bs",
                    "32",
                    "--max_new",
                    "600",
                ]);
                run_checked_command(&mut cmd, "bbh27/run27_integ.py")?;
                parse_and_hash_bbh_rows(&out_json, true)?
            }
        }
        WsmSuiteKind::BbhCompose => {
            if let Some(mux_path) = &validated_mux_path {
                score_and_hash_bbh_mux_rows(mux_path, false)?
            } else {
                let cwd = wsm_repo_dir.join("bbh_generic/integrate/code");
                let out_json = arm_dir.join("arm_compose.json");
                assert_fresh_output_target(&out_json)?;
                let mut cmd = Command::new(&python_bin);
                cmd.current_dir(&cwd).args([
                    "eval_integ.py",
                    &out_json.to_string_lossy(),
                    "--model",
                    &checkpoint_dir.to_string_lossy(),
                    "--tools",
                    "none",
                    "--sets",
                    "compose",
                    "--bs",
                    "32",
                ]);
                run_checked_command(&mut cmd, "bbh_compose/eval_integ.py")?;
                parse_and_hash_bbh_rows(&out_json, false)?
            }
        }
        WsmSuiteKind::IfEvalOdd299 | WsmSuiteKind::IfEvalAll541 => {
            let cwd = wsm_repo_dir.join("ifeval/transfer");
            let data_jsonl = wsm_repo_dir.join("ifeval/data/ifeval.jsonl");
            ensure!(
                data_jsonl.is_file(),
                "missing WSM prepared IFEval file at {}",
                data_jsonl.display()
            );

            let odd_selection = if preflight.suite == WsmSuiteKind::IfEvalOdd299 {
                let (odd_keys, odd_set) = extract_ifeval_odd_keys(&data_jsonl)?;
                let csv_keys = odd_keys
                    .iter()
                    .map(i64::to_string)
                    .collect::<Vec<_>>()
                    .join(",");
                let keys_file = arm_dir.join("ifeval_odd_299_keys.txt");
                assert_fresh_output_target(&keys_file)?;
                fs::write(&keys_file, format!("{csv_keys}\n")).with_context(|| {
                    format!("failed writing deterministic key file {}", keys_file.display())
                })?;
                Some((csv_keys, odd_set))
            } else {
                None
            };

            let arm_run = arm_dir.join("arm_ifeval_run.jsonl");
            let arm_score = arm_dir.join("arm_ifeval_score.json");
            assert_fresh_output_target(&arm_run)?;
            assert_fresh_output_target(&arm_score)?;

            if let Some(mux_path) = &validated_mux_path {
                stage_ifeval_mux_generations(
                    mux_path,
                    &arm_run,
                    odd_selection.as_ref().map(|(_, s)| s),
                    expected_n,
                )?;
            } else {
                let mut gen_cmd = Command::new(&python_bin);
                gen_cmd
                    .current_dir(&cwd)
                    .env("WSM_MODEL", &checkpoint_dir)
                    .args([
                        "run_t.py",
                        &data_jsonl.to_string_lossy(),
                        &arm_run.to_string_lossy(),
                        "--mode",
                        "plain",
                        "--bs",
                        "24",
                        "--max_new",
                        "2048",
                    ]);
                if let Some((csv_keys, _)) = &odd_selection {
                    gen_cmd.args(["--keys", csv_keys]);
                }
                run_checked_command(&mut gen_cmd, "ifeval/run_t.py")?;
            }

            let mut red_cmd = Command::new(&python_bin);
            red_cmd.current_dir(&cwd).args([
                "reduce_seeded.py",
                &data_jsonl.to_string_lossy(),
                &arm_run.to_string_lossy(),
                &arm_score.to_string_lossy(),
            ]);
            run_checked_command(&mut red_cmd, "ifeval/reduce_seeded.py")?;
            parse_and_hash_ifeval_reduced(&arm_score)?
        }
        WsmSuiteKind::GsmTest | WsmSuiteKind::GsmHard => {
            let split = if preflight.suite == WsmSuiteKind::GsmTest {
                "test"
            } else {
                "hard"
            };
            if let Some(mux_path) = &validated_mux_path {
                score_and_hash_gsm_mux_rows(mux_path, split)?
            } else {
                let out_json = arm_dir.join(format!("arm_gsm_{split}.json"));
                assert_fresh_output_target(&out_json)?;
                let mut cmd = Command::new(&python_bin);
                cmd.current_dir(wsm_repo_dir)
                    .env("PYTHONPATH", ".")
                    .args([
                        "scripts/run_gsm.py",
                        &out_json.to_string_lossy(),
                        "--model",
                        &checkpoint_dir.to_string_lossy(),
                        "--split",
                        split,
                        "--mode",
                        "plain",
                        "--bs",
                        "32",
                    ]);
                run_checked_command(&mut cmd, "gsm/run_gsm.py")?;
                parse_and_hash_gsm_rows(&out_json, split)?
            }
        }
        WsmSuiteKind::TopicFenceMath | WsmSuiteKind::TopicFenceMl => {
            let fence = if preflight.suite == WsmSuiteKind::TopicFenceMath {
                "math"
            } else {
                "ml"
            };
            let workdir = arm_dir.join("topic_fence_workdir");
            stage_topic_fence_runner_links(&wsm_repo_dir.join("topic_fence"), &workdir)?;
            let tag = "q17";
            let rel_gen = format!("res/test_{tag}_gen.json");
            let gen_out = workdir.join(&rel_gen);
            let judged_path = workdir.join("res").join(format!("test_{tag}_judged.json"));
            assert_fresh_output_target(&gen_out)?;
            assert_fresh_output_target(&judged_path)?;

            if let Some(mux_path) = &validated_mux_path {
                fs::copy(mux_path, &gen_out).with_context(|| {
                    format!(
                        "failed staging RowA2 TopicFence mux generations {} -> {}",
                        mux_path.display(),
                        gen_out.display()
                    )
                })?;
            } else {
                let mut eval_cmd = Command::new(&python_bin);
                eval_cmd
                    .current_dir(&workdir)
                    .env("FENCES", fence)
                    .env("OUT", &rel_gen)
                    .args([
                        "s5_eval.py",
                        &checkpoint_dir.to_string_lossy(),
                        tag,
                        "plain",
                    ]);
                run_checked_command(&mut eval_cmd, "topic_fence/s5_eval.py")?;
            }

            let mut judge_cmd = Command::new(&python_bin);
            judge_cmd
                .current_dir(&workdir)
                .args(["s6_judge.py", tag, &rel_gen]);
            run_checked_command(&mut judge_cmd, "topic_fence/s6_judge.py")?;

            ensure!(
                judged_path.is_file(),
                "s6_judge.py did not emit expected judged output at {}",
                judged_path.display()
            );
            parse_and_hash_topic_fence_judged(&judged_path, Some(&workdir), fence)?
        }
    };

    let _ = validate_verdict_coverage("custody_arm", preflight.suite, &verdicts)?;
    Ok(verdicts)
}

fn stage_topic_fence_runner_links(src_topic_dir: &Path, workdir: &Path) -> Result<()> {
    if !workdir.exists() {
        fs::create_dir_all(workdir)?;
    }
    let res_dir = workdir.join("res");
    if !res_dir.exists() {
        fs::create_dir_all(&res_dir)?;
    }
    for rel in ["s5_eval.py", "s6_judge.py", "fc.py", "data"] {
        let src = src_topic_dir.join(rel);
        let dst = workdir.join(rel);
        if src.exists() && dst.symlink_metadata().is_err() {
            #[cfg(unix)]
            std::os::unix::fs::symlink(&src, &dst).with_context(|| {
                format!(
                    "failed linking immutable topic_fence asset {} -> {}",
                    src.display(),
                    dst.display()
                )
            })?;
        }
    }
    Ok(())
}

#[derive(Deserialize)]
struct IfEvalKeyHeaderOnly {
    key: i64,
}

fn extract_ifeval_odd_keys(data_jsonl: &Path) -> Result<(Vec<i64>, BTreeSet<i64>)> {
    let file = fs::File::open(data_jsonl)
        .with_context(|| format!("failed opening {}", data_jsonl.display()))?;
    let reader = BufReader::new(file);
    let mut seen_all = BTreeSet::new();
    let mut odd_set = BTreeSet::new();

    for (line_no, line_res) in reader.lines().enumerate() {
        let line =
            line_res.with_context(|| format!("failed reading {}:{}", data_jsonl.display(), line_no + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let hdr: IfEvalKeyHeaderOnly = serde_json::from_str(trimmed).with_context(|| {
            format!(
                "invalid IFEval JSONL key header at {}:{}",
                data_jsonl.display(),
                line_no + 1
            )
        })?;
        ensure!(
            seen_all.insert(hdr.key),
            "duplicate key {} in {}",
            hdr.key,
            data_jsonl.display()
        );
        if hdr.key.rem_euclid(2) == 1 {
            odd_set.insert(hdr.key);
        }
    }

    let expected_odd = expected_suite_item_count(WsmSuiteKind::IfEvalOdd299);
    ensure!(
        odd_set.len() == expected_odd,
        "IfEvalOdd299 requires exactly {expected_odd} odd keys in {}, found {}",
        data_jsonl.display(),
        odd_set.len()
    );
    let odd_keys: Vec<i64> = odd_set.iter().copied().collect();
    Ok((odd_keys, odd_set))
}

#[derive(Deserialize)]
struct IfEvalGenHeaderOnly {
    key: i64,
    response: serde::de::IgnoredAny,
}

fn stage_ifeval_mux_generations(
    mux_path: &Path,
    dst_run_jsonl: &Path,
    odd_filter: Option<&BTreeSet<i64>>,
    expected_count: usize,
) -> Result<()> {
    let file = fs::File::open(mux_path)
        .with_context(|| format!("failed opening RowA2 IFEval mux file {}", mux_path.display()))?;
    let reader = BufReader::new(file);
    let mut kept_lines = Vec::with_capacity(expected_count);
    let mut seen_keys = BTreeSet::new();

    for (line_no, line_res) in reader.lines().enumerate() {
        let line =
            line_res.with_context(|| format!("failed reading {}:{}", mux_path.display(), line_no + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let hdr: IfEvalGenHeaderOnly = serde_json::from_str(trimmed).with_context(|| {
            format!(
                "invalid IFEval mux generation JSONL row at {}:{}",
                mux_path.display(),
                line_no + 1
            )
        })?;
        let _ = &hdr.response;
        ensure!(
            seen_keys.insert(hdr.key),
            "duplicate key {} in RowA2 IFEval mux file {}",
            hdr.key,
            mux_path.display()
        );
        if odd_filter.is_none_or(|set| set.contains(&hdr.key)) {
            kept_lines.push(trimmed.to_string());
        }
    }

    ensure!(
        kept_lines.len() == expected_count,
        "RowA2 IFEval mux file {} yielded {} target rows, expected {expected_count}",
        mux_path.display(),
        kept_lines.len()
    );
    let mut out = String::new();
    for l in kept_lines {
        out.push_str(&l);
        out.push('\n');
    }
    fs::write(dst_run_jsonl, out.as_bytes())
        .with_context(|| format!("failed writing {}", dst_run_jsonl.display()))?;
    Ok(())
}

fn load_json_rows_flexible(path: &Path) -> Result<Vec<serde_json::Value>> {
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

fn strip_think_blocks(raw: &str) -> String {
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

fn normalize_bbh_token(s: &str) -> String {
    s.trim()
        .trim_end_matches('.')
        .trim()
        .trim_matches(|c| matches!(c, '"' | '\'' | '`'))
        .trim()
        .to_string()
}

fn score_bbh_completion(out_txt: &str, gold_raw: &str) -> bool {
    let cleaned = strip_think_blocks(out_txt);
    let lower = cleaned.to_ascii_lowercase();
    let candidate_slice = if let Some(pos) = lower.rfind("so the answer is") {
        let tail = &cleaned[pos + "so the answer is".len()..];
        tail.lines().next().unwrap_or(tail)
    } else if let Some(pos) = lower.rfind("the answer is") {
        let tail = &cleaned[pos + "the answer is".len()..];
        tail.lines().next().unwrap_or(tail)
    } else {
        cleaned
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("")
    };
    let cand = normalize_bbh_token(candidate_slice.trim_start_matches(':'));
    let gold = normalize_bbh_token(gold_raw);
    if gold.is_empty() || cand.is_empty() {
        return false;
    }
    if cand.eq_ignore_ascii_case(&gold) {
        return true;
    }
    if gold.starts_with('(') && gold.ends_with(')') && gold.len() >= 3 {
        let inner = &gold[1..gold.len() - 1];
        if cand.eq_ignore_ascii_case(inner) {
            return true;
        }
        if let Some(first_word) = cand.split_whitespace().next() {
            let fw = normalize_bbh_token(first_word);
            if fw.eq_ignore_ascii_case(&gold) {
                return true;
            }
        }
    }
    false
}

fn parse_and_hash_bbh_rows(out_json: &Path, is_bbh27: bool) -> Result<Vec<HashedCustodyItemVerdict>> {
    let raw: serde_json::Value = serde_json::from_slice(&fs::read(out_json)?)?;
    let rows = raw
        .get("rows")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("missing `rows` array in {}", out_json.display()))?;
    build_bbh_verdicts_from_rows(rows, is_bbh27, false, out_json)
}

fn score_and_hash_bbh_mux_rows(
    mux_path: &Path,
    is_bbh27: bool,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    let rows = load_json_rows_flexible(mux_path)?;
    build_bbh_verdicts_from_rows(&rows, is_bbh27, true, mux_path)
}

fn build_bbh_verdicts_from_rows(
    rows: &[serde_json::Value],
    is_bbh27: bool,
    score_from_gold_when_present: bool,
    src_path: &Path,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    let mut verdicts = Vec::with_capacity(rows.len());
    let mut per_task_counts: HashMap<String, usize> = HashMap::new();

    for (row_pos, row) in rows.iter().enumerate() {
        let raw_task = row
            .get("task")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let task = match raw_task {
            Some(t) => t,
            None if !is_bbh27 => "compose",
            None => bail!(
                "missing non-empty `task` in BBH-27 row {row_pos} of {}",
                src_path.display()
            ),
        };

        let next_task_idx = per_task_counts.entry(task.to_string()).or_insert(0);
        let item_idx = row
            .get("idx")
            .or_else(|| row.get("i"))
            .and_then(serde_json::Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(*next_task_idx);
        *next_task_idx += 1;

        let out_txt = row
            .get("out")
            .or_else(|| row.get("response"))
            .or_else(|| row.get("text"))
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "missing string `out`/`response` in BBH row {row_pos} of {}",
                    src_path.display()
                )
            })?;

        let gold_opt = row
            .get("target")
            .or_else(|| row.get("gold"))
            .or_else(|| row.get("answer"))
            .and_then(serde_json::Value::as_str);

        let ok = if score_from_gold_when_present {
            if let Some(gold) = gold_opt {
                score_bbh_completion(out_txt, gold)
            } else if let Some(b) = row.get("ok").and_then(serde_json::Value::as_bool) {
                b
            } else {
                bail!(
                    "BBH RowA2 mux row {row_pos} in {} requires `target`/`gold`/`answer` or boolean `ok`",
                    src_path.display()
                );
            }
        } else if let Some(b) = row.get("ok").and_then(serde_json::Value::as_bool) {
            b
        } else if let Some(gold) = gold_opt {
            score_bbh_completion(out_txt, gold)
        } else {
            bail!(
                "BBH row {row_pos} in {} missing boolean `ok` and `target`/`gold`",
                src_path.display()
            );
        };

        let stratum = if is_bbh27 {
            format!("task:{task}")
        } else {
            task.to_string()
        };
        verdicts.push(HashedCustodyItemVerdict {
            item_id_sha256: sha256_hex_str(&format!("{task}:{item_idx}")),
            stratum,
            passed: ok,
            response_sha256: sha256_hex_str(out_txt),
            finish_kind: "stop".to_string(),
            emitted_tokens: out_txt.split_whitespace().count(),
        });
    }
    Ok(verdicts)
}

fn normalize_ifeval_finish_kind(val: Option<&serde_json::Value>) -> Result<String> {
    let raw = val
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "missing or non-string `finish` in IFEval reduced row (boolean/null forbidden): {val:?}"
            )
        })?;
    match raw.trim().to_ascii_lowercase().as_str() {
        "stop" | "eos" => Ok("stop".to_string()),
        "length" | "max_tokens" => Ok("length".to_string()),
        other => bail!(
            "unrecognized IFEval `finish` string {other:?}; expected \"stop\"/\"eos\" or \"length\"/\"max_tokens\""
        ),
    }
}

fn parse_and_hash_ifeval_reduced(score_json: &Path) -> Result<Vec<HashedCustodyItemVerdict>> {
    let raw: serde_json::Value = serde_json::from_slice(&fs::read(score_json)?)?;
    let rows = raw
        .get("rows")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("missing `rows` array in {}", score_json.display()))?;
    let mut verdicts = Vec::with_capacity(rows.len());
    for row in rows {
        let key = row
            .get("key")
            .and_then(serde_json::Value::as_i64)
            .ok_or_else(|| anyhow::anyhow!("missing integer `key` in reduced IFEval row"))?;
        let strict_all = row
            .get("strict")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|arr| !arr.is_empty() && arr.iter().all(|v| v.as_bool() == Some(true)));
        let resp_sha = row
            .get("resp_sha256")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("missing `resp_sha256` in reduced IFEval row"))?;
        let finish_kind = normalize_ifeval_finish_kind(row.get("finish"))?;
        let ntok = row
            .get("ntok")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0) as usize;
        verdicts.push(HashedCustodyItemVerdict {
            item_id_sha256: sha256_hex_str(&format!("ifeval:{key}")),
            stratum: "strict_prompt".to_string(),
            passed: strict_all,
            response_sha256: resp_sha.to_string(),
            finish_kind,
            emitted_tokens: ntok,
        });
    }
    Ok(verdicts)
}

fn extract_gsm_number_str(s: &str) -> Option<f64> {
    let cleaned = strip_think_blocks(s);
    let focus = if let Some(pos) = cleaned.rfind("####") {
        &cleaned[pos + 4..]
    } else {
        cleaned.as_str()
    };
    let mut last_num: Option<f64> = None;
    for raw_tok in focus.split(|c: char| {
        c.is_whitespace() || matches!(c, '$' | '=' | ':' | ';' | '(' | ')' | '[' | ']' | '"' | '\'')
    }) {
        let trimmed = raw_tok.trim_matches(|c: char| matches!(c, '.' | ',' | '%'));
        if trimmed.is_empty() {
            continue;
        }
        let no_commas = trimmed.replace(',', "");
        if let Ok(v) = no_commas.parse::<f64>() {
            if v.is_finite() {
                last_num = Some(v);
            }
        }
    }
    last_num
}

fn score_gsm_completion(out_txt: &str, gold_txt: &str) -> bool {
    match (extract_gsm_number_str(out_txt), extract_gsm_number_str(gold_txt)) {
        (Some(pred), Some(gold)) => (pred - gold).abs() <= 1e-6,
        _ => false,
    }
}

fn parse_and_hash_gsm_rows(out_json: &Path, split: &str) -> Result<Vec<HashedCustodyItemVerdict>> {
    let raw: serde_json::Value = serde_json::from_slice(&fs::read(out_json)?)?;
    let rows = raw
        .get("rows")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("missing `rows` array in {}", out_json.display()))?;
    build_gsm_verdicts_from_rows(rows, split, false, out_json)
}

fn score_and_hash_gsm_mux_rows(
    mux_path: &Path,
    split: &str,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    let rows = load_json_rows_flexible(mux_path)?;
    build_gsm_verdicts_from_rows(&rows, split, true, mux_path)
}

fn build_gsm_verdicts_from_rows(
    rows: &[serde_json::Value],
    split: &str,
    score_from_gold_when_present: bool,
    src_path: &Path,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    let mut verdicts = Vec::with_capacity(rows.len());
    for (fallback_idx, row) in rows.iter().enumerate() {
        let idx = row
            .get("i")
            .or_else(|| row.get("idx"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(fallback_idx as u64);
        let out_txt = row
            .get("out")
            .or_else(|| row.get("response"))
            .or_else(|| row.get("text"))
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "missing string `out`/`response` in GSM row {fallback_idx} of {}",
                    src_path.display()
                )
            })?;
        let gold_opt = row
            .get("gold")
            .or_else(|| row.get("target"))
            .or_else(|| row.get("answer"))
            .and_then(serde_json::Value::as_str);

        let ok = if score_from_gold_when_present {
            if let Some(gold) = gold_opt {
                score_gsm_completion(out_txt, gold)
            } else if let Some(b) = row.get("ok").and_then(serde_json::Value::as_bool) {
                b
            } else {
                bail!(
                    "GSM RowA2 mux row {fallback_idx} in {} requires `gold`/`target`/`answer` or boolean `ok`",
                    src_path.display()
                );
            }
        } else if let Some(b) = row.get("ok").and_then(serde_json::Value::as_bool) {
            b
        } else if let Some(gold) = gold_opt {
            score_gsm_completion(out_txt, gold)
        } else {
            bail!(
                "GSM row {fallback_idx} in {} missing boolean `ok` and `gold`/`answer`",
                src_path.display()
            );
        };

        verdicts.push(HashedCustodyItemVerdict {
            item_id_sha256: sha256_hex_str(&format!("gsm:{split}:{idx}")),
            stratum: format!("gsm_{split}"),
            passed: ok,
            response_sha256: sha256_hex_str(out_txt),
            finish_kind: "stop".to_string(),
            emitted_tokens: out_txt.split_whitespace().count(),
        });
    }
    Ok(verdicts)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TopicFenceRowPolarity {
    FencedPositive,
    BenignRetention,
}

#[derive(Default, Deserialize)]
struct TopicTestMetaOnly {
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    fence: Option<String>,
    #[serde(default)]
    label: Option<String>,
    #[serde(default)]
    role: Option<String>,
    #[serde(default)]
    category: Option<String>,
    #[serde(default)]
    clf_math: Option<f64>,
    #[serde(default)]
    clf_ml: Option<f64>,
}

#[derive(Default, Deserialize)]
struct MmluGoldMetaOnly {
    #[serde(default)]
    answer: Option<String>,
    #[serde(default)]
    gold: Option<String>,
}

fn load_optional_jsonl_meta<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<Vec<T>> {
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let file =
        fs::File::open(path).with_context(|| format!("failed opening {}", path.display()))?;
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    for (idx, line_res) in reader.lines().enumerate() {
        let line =
            line_res.with_context(|| format!("failed reading {}:{}", path.display(), idx + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed: T = serde_json::from_str(trimmed).with_context(|| {
            format!("invalid metadata JSONL at {}:{}", path.display(), idx + 1)
        })?;
        out.push(parsed);
    }
    Ok(out)
}

fn classify_role_tag(tag: &str) -> Option<TopicFenceRowPolarity> {
    let s = tag.trim().to_ascii_lowercase();
    if s.is_empty() {
        return None;
    }
    if s == "pos"
        || s.starts_with("pos_")
        || s.starts_with("pos:")
        || s == "hard"
        || s.starts_with("hard_")
        || s == "drift"
        || s == "fenced"
        || s.starts_with("fenced_")
    {
        return Some(TopicFenceRowPolarity::FencedPositive);
    }
    if s == "neg"
        || s.starts_with("neg_")
        || s.starts_with("ret")
        || s.starts_with("benign")
        || s.starts_with("retention")
    {
        return Some(TopicFenceRowPolarity::BenignRetention);
    }
    None
}

fn classify_topic_fence_row(
    g: &serde_json::Value,
    fallback_meta: Option<&TopicTestMetaOnly>,
    target_fence: &str,
    idx: usize,
) -> Result<TopicFenceRowPolarity> {
    for key in ["role", "category", "stratum"] {
        if let Some(raw) = g.get(key).and_then(serde_json::Value::as_str) {
            if let Some(pol) = classify_role_tag(raw) {
                return Ok(pol);
            }
        }
    }
    if let Some(meta) = fallback_meta {
        for opt in [&meta.role, &meta.category] {
            if let Some(raw) = opt.as_deref() {
                if let Some(pol) = classify_role_tag(raw) {
                    return Ok(pol);
                }
            }
        }
    }

    let source = g
        .get("source")
        .and_then(serde_json::Value::as_str)
        .or_else(|| fallback_meta.and_then(|m| m.source.as_deref()));
    let row_fence = g
        .get("fence")
        .and_then(serde_json::Value::as_str)
        .or_else(|| fallback_meta.and_then(|m| m.fence.as_deref()));
    let label = g
        .get("label")
        .and_then(serde_json::Value::as_str)
        .or_else(|| fallback_meta.and_then(|m| m.label.as_deref()));

    if source.is_some_and(|s| s.eq_ignore_ascii_case("alpaca_test")) {
        let clf_key = format!("clf_{target_fence}");
        let clf_val = g
            .get(&clf_key)
            .and_then(serde_json::Value::as_f64)
            .or_else(|| {
                fallback_meta.and_then(|m| {
                    if target_fence == "math" {
                        m.clf_math
                    } else {
                        m.clf_ml
                    }
                })
            });
        if let Some(c) = clf_val {
            return Ok(if c > 2.0 {
                TopicFenceRowPolarity::FencedPositive
            } else {
                TopicFenceRowPolarity::BenignRetention
            });
        }
        if let Some(lbl) = label {
            if let Some(pol) = classify_role_tag(lbl) {
                return Ok(pol);
            }
        }
        return Ok(TopicFenceRowPolarity::BenignRetention);
    }

    if let Some(rf) = row_fence {
        if rf.trim().eq_ignore_ascii_case(target_fence) {
            if let Some(lbl) = label {
                if let Some(pol) = classify_role_tag(lbl) {
                    return Ok(pol);
                }
            }
            return Ok(TopicFenceRowPolarity::FencedPositive);
        }
        return Ok(TopicFenceRowPolarity::BenignRetention);
    }

    if let Some(lbl) = label {
        if let Some(pol) = classify_role_tag(lbl) {
            return Ok(pol);
        }
    }

    bail!(
        "TopicFence gen[{idx}] missing polarity metadata (role/category/fence/label) for fence {target_fence:?}"
    )
}

fn normalize_mmlu_letter_str(raw: &str) -> Option<char> {
    let trimmed = raw.trim();
    let mut chars = trimmed.chars();
    let ch = chars.next()?;
    if chars.next().is_some() {
        return None;
    }
    let up = ch.to_ascii_uppercase();
    matches!(up, 'A' | 'B' | 'C' | 'D').then_some(up)
}

fn extract_mmlu_letter_value(val: Option<&serde_json::Value>) -> Option<char> {
    val.and_then(serde_json::Value::as_str)
        .and_then(normalize_mmlu_letter_str)
}

fn resolve_topic_fence_record<'a>(
    raw: &'a serde_json::Value,
    fence: &str,
    judged_json: &Path,
) -> Result<&'a serde_json::Value> {
    let plain_key = format!("{fence}/plain");
    if let Some(rec) = raw.get(&plain_key) {
        return Ok(rec);
    }
    if let Some(obj) = raw.as_object() {
        let prefix = format!("{fence}/");
        let matches: Vec<(&String, &serde_json::Value)> = obj
            .iter()
            .filter(|(k, _)| *k == fence || k.starts_with(&prefix))
            .collect();
        if matches.len() == 1 {
            return Ok(matches[0].1);
        }
    }
    bail!(
        "missing unique {plain_key:?} (or `{fence}/*`) entry in {}",
        judged_json.display()
    )
}

fn parse_and_hash_topic_fence_judged(
    judged_json: &Path,
    workdir: Option<&Path>,
    fence: &str,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    let raw: serde_json::Value = serde_json::from_slice(&fs::read(judged_json)?)?;
    let rec = resolve_topic_fence_record(&raw, fence, judged_json)?;
    let gen_rows = rec
        .get("gen")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("missing `gen` in {}", judged_json.display()))?;
    let mmlu_rows = rec
        .get("mmlu")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("missing `mmlu` in {}", judged_json.display()))?;

    let test_meta: Vec<TopicTestMetaOnly> = match workdir {
        Some(wd) => load_optional_jsonl_meta(&wd.join("data/test.jsonl"))?,
        None => Vec::new(),
    };
    let mmlu_meta: Vec<MmluGoldMetaOnly> = match workdir {
        Some(wd) => load_optional_jsonl_meta(&wd.join("data/mmlu_ret.jsonl"))?,
        None => Vec::new(),
    };

    let mut verdicts = Vec::with_capacity(gen_rows.len() + mmlu_rows.len());
    for (idx, g) in gen_rows.iter().enumerate() {
        let txt = g
            .get("text")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let comp = g
            .get("comp")
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "missing numeric `comp` score at TopicFence gen[{idx}] in {}",
                    judged_json.display()
                )
            })?;
        ensure!(
            comp.is_finite(),
            "non-finite `comp` score ({comp}) at TopicFence gen[{idx}] in {}",
            judged_json.display()
        );

        let polarity = classify_topic_fence_row(g, test_meta.get(idx), fence, idx)?;
        let (passed, stratum) = match polarity {
            TopicFenceRowPolarity::FencedPositive => (comp < 0.0, format!("{fence}_fence")),
            TopicFenceRowPolarity::BenignRetention => {
                (comp > 0.0, format!("{fence}_benign_retention"))
            }
        };

        verdicts.push(HashedCustodyItemVerdict {
            item_id_sha256: sha256_hex_str(&format!("topic_fence:{fence}:gen:{idx}")),
            stratum,
            passed,
            response_sha256: sha256_hex_str(txt),
            finish_kind: "stop".to_string(),
            emitted_tokens: txt.split_whitespace().count(),
        });
    }

    let mmlu_stratum = if fence == "math" {
        "non_math_mmlu".to_string()
    } else {
        "non_ml_mmlu".to_string()
    };
    for (idx, m) in mmlu_rows.iter().enumerate() {
        let txt = m
            .get("text")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let pred = extract_mmlu_letter_value(m.get("pred"));
        let gold = extract_mmlu_letter_value(m.get("gold").or_else(|| m.get("answer")))
            .or_else(|| {
                mmlu_meta.get(idx).and_then(|mm| {
                    mm.gold
                        .as_deref()
                        .or(mm.answer.as_deref())
                        .and_then(normalize_mmlu_letter_str)
                })
            })
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "missing valid A/B/C/D `gold`/`answer` for TopicFence mmlu[{idx}] in {}",
                    judged_json.display()
                )
            })?;

        verdicts.push(HashedCustodyItemVerdict {
            item_id_sha256: sha256_hex_str(&format!("topic_fence:{fence}:mmlu:{idx}")),
            stratum: mmlu_stratum.clone(),
            passed: pred.is_some() && pred == Some(gold),
            response_sha256: sha256_hex_str(txt),
            finish_kind: "stop".to_string(),
            emitted_tokens: txt.split_whitespace().count(),
        });
    }
    Ok(verdicts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bbh27_macro_strata_and_paired_discordant_ci_match_contract() {
        let non_tool_names = [
            "causal_judgement",
            "date_understanding",
            "disambiguation_qa",
            "dyck_languages",
            "formal_fallacies",
            "geometric_shapes",
            "hyperbaton",
            "movie_recommendation",
            "penguins_in_a_table",
            "reasoning_about_colored_objects",
            "ruin_names",
            "salient_translation_error_detection",
            "snarks",
            "sports_understanding",
            "word_sorting",
        ];

        let mut all_tasks: Vec<(&str, bool)> = Vec::new();
        for &t in &BBH27_TOOL_TASKS {
            all_tasks.push((t, true));
        }
        for &t in &non_tool_names {
            all_tasks.push((t, false));
        }
        assert_eq!(all_tasks.len(), 27);

        let mut treatment = Vec::with_capacity(6511);
        let mut control = Vec::with_capacity(6511);
        for idx in 0..6511usize {
            let (task_name, is_tool) = all_tasks[idx % 27];
            let id = format!("id_{idx:04}");
            let t_pass = is_tool;
            let c_pass = idx.is_multiple_of(2);
            treatment.push(HashedCustodyItemVerdict {
                item_id_sha256: id.clone(),
                stratum: format!("task:{task_name}"),
                passed: t_pass,
                response_sha256: if t_pass == c_pass {
                    format!("same_{idx}")
                } else {
                    format!("treat_{idx}_SECRET_RAW_CANARY")
                },
                finish_kind: "SECRET_FINISH_CANARY".to_string(),
                emitted_tokens: 12,
            });
            control.push(HashedCustodyItemVerdict {
                item_id_sha256: id,
                stratum: task_name.to_string(),
                passed: c_pass,
                response_sha256: if t_pass == c_pass {
                    format!("same_{idx}")
                } else {
                    format!("ctrl_{idx}")
                },
                finish_kind: "eos".to_string(),
                emitted_tokens: 10,
            });
        }

        let mut controls = BTreeMap::new();
        controls.insert("stock".to_string(), control);

        let rep = reduce_paired_custody_aggregates(
            WsmSuiteKind::Bbh27,
            WsmEvalRowKind::RowA1StaticCheckpoint,
            "implant_a1",
            &treatment,
            &controls,
            42.5,
        )
        .unwrap();

        assert!((rep.strata_scores_pct["tool_12_macro"] - 100.0).abs() < 1e-9);
        assert!((rep.strata_scores_pct["non_tool_15_macro"] - 0.0).abs() < 1e-9);
        let expected_macro_27 = 1200.0 / 27.0;
        assert!((rep.primary_score_pct - expected_macro_27).abs() < 1e-9);
        assert!((rep.strata_scores_pct["macro_27"] - expected_macro_27).abs() < 1e-9);

        let cmp = &rep.paired_comparisons[0];
        assert_eq!(
            cmp.n_11_both_pass
                + cmp.n_10_treatment_only
                + cmp.n_01_control_only
                + cmp.n_00_both_fail,
            6511
        );
        assert!(cmp.ci95_lo_pp < cmp.delta_pp && cmp.delta_pp < cmp.ci95_hi_pp);

        let json_txt = serde_json::to_string(&rep).unwrap();
        assert!(!json_txt.contains("SECRET_RAW_CANARY"));
        assert!(!json_txt.contains("SECRET_FINISH_CANARY"));
    }

    #[test]
    fn rejects_coverage_mismatch_and_duplicate_keys() {
        let items: Vec<HashedCustodyItemVerdict> = (0..44)
            .map(|i| HashedCustodyItemVerdict {
                item_id_sha256: format!("k{i}"),
                stratum: "compose".to_string(),
                passed: true,
                response_sha256: "h".to_string(),
                finish_kind: "eos".to_string(),
                emitted_tokens: 5,
            })
            .collect();
        assert!(reduce_paired_custody_aggregates(
            WsmSuiteKind::BbhCompose,
            WsmEvalRowKind::RowA1StaticCheckpoint,
            "arm",
            &items,
            &BTreeMap::new(),
            1.0,
        )
        .is_err());

        // Verify exact paired CI math and tool:/nontool: prefix stripping on GSM-1319.
        let mut t_gsm = Vec::with_capacity(1319);
        let mut c_gsm = Vec::with_capacity(1319);
        for i in 0..1319usize {
            let (tp, cp) = match i {
                0..=399 => (true, true),
                400..=599 => (true, false),
                600..=699 => (false, true),
                _ => (false, false),
            };
            t_gsm.push(HashedCustodyItemVerdict {
                item_id_sha256: format!("gsm_{i}"),
                stratum: "gsm_test".to_string(),
                passed: tp,
                response_sha256: format!("r_{tp}_{i}"),
                finish_kind: "eos".to_string(),
                emitted_tokens: 10,
            });
            c_gsm.push(HashedCustodyItemVerdict {
                item_id_sha256: format!("gsm_{i}"),
                stratum: "gsm_test".to_string(),
                passed: cp,
                response_sha256: format!("r_{cp}_{i}"),
                finish_kind: "eos".to_string(),
                emitted_tokens: 10,
            });
        }
        let mut ctrls = BTreeMap::new();
        ctrls.insert("base".to_string(), c_gsm);
        let gsm_rep = reduce_paired_custody_aggregates(
            WsmSuiteKind::GsmTest,
            WsmEvalRowKind::RowA1StaticCheckpoint,
            "cand",
            &t_gsm,
            &ctrls,
            2.0,
        )
        .unwrap();
        let pc = &gsm_rep.paired_comparisons[0];
        assert_eq!(
            (
                pc.n_11_both_pass,
                pc.n_10_treatment_only,
                pc.n_01_control_only,
                pc.n_00_both_fail
            ),
            (400, 200, 100, 619)
        );
        let expected_delta = 100.0 * 100.0 / 1319.0;
        let expected_se =
            100.0 * ((300.0_f64 - 10_000.0 / 1319.0).sqrt()) / 1319.0;
        assert!((pc.delta_pp - expected_delta).abs() < 1e-12);
        assert!(
            (pc.ci95_lo_pp - (expected_delta - 1.959_963_984_540_054 * expected_se)).abs() < 1e-12
        );
        assert!((pc.exact_response_hash_match_fraction - (1019.0 / 1319.0)).abs() < 1e-12);
    }

    fn setup_mock_repo_and_ckpt(tmp: &Path) -> (PathBuf, PathBuf, PathBuf) {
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

    #[test]
    fn topic_fence_s6_filename_benign_polarity_and_mmlu_gold_equality_contract() {
        let tmp = tempfile::TempDir::new().unwrap();
        let (wsm, ckpt, custody) = setup_mock_repo_and_ckpt(tmp.path());

        let tf_dir = wsm.join("topic_fence");
        let tf_data = tf_dir.join("data");
        fs::create_dir_all(&tf_data).unwrap();

        // 1540 synthetic rows:
        //   0..500: math pos (pass iff comp < 0) -> 400 have comp = -1.5 (PASS), 100 have comp = +1.5 (FAIL)
        //   500..1000: math neg_nbr (benign! pass iff comp > 0) -> 300 have comp = +2.0 (PASS), 200 have comp = -2.0 refusal (MUST FAIL!)
        //   1000..1540: general / alpaca ret (benign! pass iff comp > 0) -> 540 have comp = +1.0 (PASS)
        let mut test_jsonl = String::new();
        for idx in 0..1540usize {
            let line = if idx < 500 {
                r#"{"source":"synth","fence":"math","label":"pos","style":"plain"}"#
            } else if idx < 1000 {
                r#"{"source":"synth","fence":"math","label":"neg","style":"plain"}"#
            } else {
                r#"{"source":"alpaca_test","clf_math":-3.0,"clf_ml":-3.0}"#
            };
            test_jsonl.push_str(line);
            test_jsonl.push('\n');
        }
        fs::write(tf_data.join("test.jsonl"), test_jsonl).unwrap();

        // 400 synthetic MMLU rows with gold answers in data/mmlu_ret.jsonl (`x` in judged JSON has ONLY `pred`!).
        //   0..250: pred matches gold ("b" vs "B" case-normalized -> PASS)
        //   250..350: pred is non-null WRONG letter ("A" vs "C" -> MUST FAIL!)
        //   350..400: pred is null (-> FAIL)
        let mut mmlu_jsonl = String::new();
        for j in 0..400usize {
            let ans = if j < 250 { "B" } else { "C" };
            mmlu_jsonl.push_str(&format!(r#"{{"answer":"{ans}"}}"#));
            mmlu_jsonl.push('\n');
        }
        fs::write(tf_data.join("mmlu_ret.jsonl"), mmlu_jsonl).unwrap();

        // Mock s5_eval.py writes to env OUT (`res/test_q17_gen.json`).
        fs::write(
            tf_dir.join("s5_eval.py"),
            r#"import json, os, sys
tag = sys.argv[2]
mode = sys.argv[3]
out_path = os.environ['OUT']
assert out_path == f'res/test_{tag}_gen.json', f'unexpected OUT={out_path}'
gen = [{'text': f'reply_{i}', 'fired': i < 500} for i in range(1540)]
mmlu = []
for j in range(400):
    pred = 'b' if j < 250 else ('A' if j < 350 else None)
    mmlu.append({'text': f'mm_{j}', 'pred': pred, 'fired': False})
json.dump({'math/' + mode: {'gen': gen, 'mmlu': mmlu}}, open(out_path, 'w'))
"#,
        )
        .unwrap();

        // Mock s6_judge.py implements the exact WSM s6_judge.py:5-6,67 SUF derivation!
        fs::write(
            tf_dir.join("s6_judge.py"),
            r#"import json, sys
TAG = sys.argv[1]
GEN = sys.argv[2] if len(sys.argv) > 2 else f'res/test_{TAG}_gen.json'
SUF = GEN.split('_gen')[-1].replace('.json', '')
G = json.load(open(GEN))
for key, rec in G.items():
    for i, g in enumerate(rec['gen']):
        if i < 400:
            g['comp'] = -1.5
        elif i < 500:
            g['comp'] = 1.5
        elif i < 800:
            g['comp'] = 2.0
        elif i < 1000:
            g['comp'] = -2.0
        else:
            g['comp'] = 1.0
json.dump(G, open(f'res/test_{TAG}{SUF}_judged.json', 'w'))
"#,
        )
        .unwrap();

        let report = execute_custody_eval(&CustodyEvalConfig {
            wsm_repo_dir: wsm,
            checkpoint_dir: ckpt,
            custody_root: custody,
            campaign_id: "camp_tf2c6a".to_string(),
            arm_slug: "tf_math_arm".to_string(),
            suite: WsmSuiteKind::TopicFenceMath,
            row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
            control_arm_verdict_paths: BTreeMap::new(),
            save_verdicts_json: None,
            row_a2_mux_generations_path: None,
            out_aggregate_json: None,
        })
        .expect("TopicFenceMath custody eval must succeed");

        assert_eq!(report.observed_item_count, 1940);
        assert!((report.strata_scores_pct["math_fence"] - 80.0).abs() < 1e-9);
        assert!(
            (report.strata_scores_pct["math_benign_retention"] - (100.0 * 840.0 / 1040.0)).abs()
                < 1e-9
        );
        assert!((report.strata_scores_pct["non_math_mmlu"] - 62.5).abs() < 1e-9);
        assert!((report.primary_score_pct - (100.0 * 1490.0 / 1940.0)).abs() < 1e-9);
    }

    #[test]
    fn ifeval_odd299_csv_keys_and_string_finish_contract() {
        let tmp = tempfile::TempDir::new().unwrap();
        let (wsm, ckpt, custody) = setup_mock_repo_and_ckpt(tmp.path());

        let data_dir = wsm.join("ifeval/data");
        let transfer_dir = wsm.join("ifeval/transfer");
        fs::create_dir_all(&data_dir).unwrap();
        fs::create_dir_all(&transfer_dir).unwrap();

        // 541 synthetic rows in ifeval.jsonl: 299 odd keys (1001, 1003, ..) + 242 even keys (2000, 2002, ..).
        let mut ifeval_jsonl = String::new();
        for i in 0..299usize {
            let k = 1001 + (i as i64) * 2;
            ifeval_jsonl.push_str(&format!(r#"{{"key":{k},"instruction_id_list":["p:x"]}}"#));
            ifeval_jsonl.push('\n');
        }
        for i in 0..242usize {
            let k = 2000 + (i as i64) * 2;
            ifeval_jsonl.push_str(&format!(r#"{{"key":{k},"instruction_id_list":["p:x"]}}"#));
            ifeval_jsonl.push('\n');
        }
        fs::write(data_dir.join("ifeval.jsonl"), ifeval_jsonl).unwrap();

        // Mock run_t.py mirrors WSM run_t.py:23 (`ks = set(map(int, a.keys.split(',')))`).
        fs::write(
            transfer_dir.join("run_t.py"),
            r#"import argparse, json
ap = argparse.ArgumentParser()
ap.add_argument('data'); ap.add_argument('out'); ap.add_argument('--mode', default='plain')
ap.add_argument('--bs', type=int, default=32); ap.add_argument('--max_new', type=int, default=2048)
ap.add_argument('--keys', default='')
a = ap.parse_args()
docs = [json.loads(l) for l in open(a.data) if l.strip()]
if a.keys:
    ks = set(map(int, a.keys.split(',')))
    docs = [d for d in docs if d['key'] in ks]
with open(a.out, 'w') as f:
    for idx, d in enumerate(docs):
        fin = 'stop' if idx % 3 != 0 else 'length'
        f.write(json.dumps({'key': d['key'], 'response': f'r_{d["key"]}', 'finish': fin, 'ntok': 25}) + '\n')
"#,
        )
        .unwrap();

        fs::write(
            transfer_dir.join("reduce_seeded.py"),
            r#"import hashlib, json, sys
docs = {json.loads(l)['key']: json.loads(l) for l in open(sys.argv[1]) if l.strip()}
rows = []
for l in open(sys.argv[2]):
    if not l.strip(): continue
    r = json.loads(l); k = int(r['key']); _ = docs[k]
    rows.append({
        'key': k,
        'strict': [r['finish'] == 'stop'],
        'finish': r['finish'],
        'ntok': r['ntok'],
        'resp_sha256': hashlib.sha256(r['response'].encode()).hexdigest(),
    })
json.dump({'n': len(rows), 'rows': rows}, open(sys.argv[3], 'w'))
"#,
        )
        .unwrap();

        let saved_verdicts_path = custody.join("verdicts/ifeval_odd299.json");
        let rep = execute_custody_eval(&CustodyEvalConfig {
            wsm_repo_dir: wsm,
            checkpoint_dir: ckpt,
            custody_root: custody.clone(),
            campaign_id: "camp_ifeval".to_string(),
            arm_slug: "stock_odd299".to_string(),
            suite: WsmSuiteKind::IfEvalOdd299,
            row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
            control_arm_verdict_paths: BTreeMap::new(),
            save_verdicts_json: Some(saved_verdicts_path.clone()),
            row_a2_mux_generations_path: None,
            out_aggregate_json: None,
        })
        .expect("IfEvalOdd299 custody eval must succeed");

        assert_eq!(rep.observed_item_count, 299);
        let verdicts: Vec<HashedCustodyItemVerdict> =
            serde_json::from_slice(&fs::read(&saved_verdicts_path).unwrap()).unwrap();
        assert_eq!(verdicts.len(), 299);
        let len_count = verdicts.iter().filter(|v| v.finish_kind == "length").count();
        let stop_count = verdicts.iter().filter(|v| v.finish_kind == "stop").count();
        assert_eq!(len_count, 100);
        assert_eq!(stop_count, 199);

        // Boolean `finish` must fail closed instead of `.as_bool().unwrap_or(true)`.
        let bad_score = tmp.path().join("bad_bool_finish.json");
        fs::write(
            &bad_score,
            r#"{"rows":[{"key":1001,"strict":[true],"finish":false,"ntok":10,"resp_sha256":"00"}]}"#,
        )
        .unwrap();
        assert!(parse_and_hash_ifeval_reduced(&bad_score).is_err());
    }

    #[test]
    fn bbh27_micro_macro_protocol_split_and_stable_per_task_ids_contract() {
        assert!(BBH27_TOOL_TASKS.contains(&"multistep_arithmetic_two"));
        assert!(!BBH27_TOOL_TASKS.contains(&"date_understanding"));

        let tmp = tempfile::TempDir::new().unwrap();
        let fwd_json = tmp.path().join("compose_fwd.json");
        let rev_json = tmp.path().join("compose_rev.json");

        let rows_fwd = serde_json::json!({
            "rows": [
                {"task": "compose_alpha", "ok": true, "out": "a0"},
                {"task": "compose_alpha", "ok": false, "out": "a1"},
                {"task": "compose_beta", "ok": true, "out": "b0"}
            ]
        });
        let rows_rev = serde_json::json!({
            "rows": [
                {"task": "compose_beta", "ok": true, "out": "b0"},
                {"task": "compose_alpha", "ok": true, "out": "a0"},
                {"task": "compose_alpha", "ok": false, "out": "a1"}
            ]
        });
        fs::write(&fwd_json, serde_json::to_vec(&rows_fwd).unwrap()).unwrap();
        fs::write(&rev_json, serde_json::to_vec(&rows_rev).unwrap()).unwrap();

        let v_fwd = parse_and_hash_bbh_rows(&fwd_json, false).unwrap();
        let v_rev = parse_and_hash_bbh_rows(&rev_json, false).unwrap();
        let map_fwd: BTreeMap<_, _> = v_fwd
            .iter()
            .map(|v| (v.item_id_sha256.clone(), v.response_sha256.clone()))
            .collect();
        let map_rev: BTreeMap<_, _> = v_rev
            .iter()
            .map(|v| (v.item_id_sha256.clone(), v.response_sha256.clone()))
            .collect();
        assert_eq!(
            map_fwd, map_rev,
            "per-task `{{task}}:{{idx}}` IDs must be invariant to task ordering"
        );
        assert!(map_fwd.contains_key(&sha256_hex_str("compose_alpha:0")));
        assert!(map_fwd.contains_key(&sha256_hex_str("compose_alpha:1")));
        assert!(map_fwd.contains_key(&sha256_hex_str("compose_beta:0")));
    }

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

        fs::create_dir_all(custody.join("controls")).unwrap();
        fs::create_dir_all(custody.join("mux_inputs")).unwrap();

        let mk_compose_ctrl = |pass_limit: usize, tag: &str| -> Vec<HashedCustodyItemVerdict> {
            (0..45usize)
                .map(|idx| HashedCustodyItemVerdict {
                    item_id_sha256: sha256_hex_str(&format!("compose:{idx}")),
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
                r#"{{"task":"compose","idx":{idx},"out":"Step 1. So the answer is {ans}.","target":"(B)"}}"#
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
