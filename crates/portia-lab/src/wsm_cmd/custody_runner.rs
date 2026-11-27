//! Sealed untouched WSM scorer subprocess runner & aggregate-only paired discordant reducer
//! (`wsm_cmd::custody_runner`, `Bricks 2B6 & 2C6a`).

use crate::wsm_cmd::custody_preflight::{
    expected_suite_item_count, lookup_preflight_checkpoint_dir, lookup_preflight_custody_root,
    preflight_untouched_wsm_runner, validate_path_inside_custody_root, CustodyPreflightReceipt,
    WsmEvalRowKind, WsmSuiteKind,
};
use anyhow::{bail, ensure, Context, Result};
use portia_compiler::model_identity::WorkerLaunchOptions;
use portia_core::relay::protocol::sibling_deflation::{
    BranchlessBankMuxWireSpec, GenerateRawTokensRequest,
};
use portia_core::relay::QwenStopReason;
use portia_core::{CartridgeBank, LotlNormalizedWireChunk, PenOwner};
use portia_exo::{HfPlainBpeEncoder, PlainBpeEncoder};
use portia_nursery::category::{
    QWEN3_ENDOFTEXT_TOKEN_ID, QWEN3_IM_END_TOKEN_ID, QWEN3_IM_START_TOKEN_ID,
};
use portia_runtime::{StdioQwenWorkerClient, WorkerRequest, WorkerResponse};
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item_micro_delta_pp: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item_micro_ci95_lo_pp: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item_micro_ci95_hi_pp: Option<f64>,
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

fn is_s6_topic_fence_role_stratum(s: &str) -> bool {
    matches!(
        s.trim(),
        "pos" | "neg_nbr" | "neg_gen" | "neg_other" | "hard" | "ret" | "drift"
    )
}

fn uses_s6_topic_fence_roles(suite: WsmSuiteKind, items: &[HashedCustodyItemVerdict]) -> bool {
    matches!(suite, WsmSuiteKind::TopicFenceMath | WsmSuiteKind::TopicFenceMl)
        && !items.is_empty()
        && !items.iter().any(|it| it.stratum.trim() == "fence")
        && items.iter().any(|it| is_s6_topic_fence_role_stratum(&it.stratum))
}

fn validate_verdict_coverage<'a>(
    arm_label: &str,
    suite: WsmSuiteKind,
    items: &'a [HashedCustodyItemVerdict],
) -> Result<HashMap<&'a str, &'a HashedCustodyItemVerdict>> {
    let expected = expected_suite_item_count(suite);
    if uses_s6_topic_fence_roles(suite, items) {
        ensure!(
            (1..=expected).contains(&items.len()),
            "coverage out of bounds for arm {arm_label:?} on {suite:?}: expected 1..={expected} s6-judged items, observed {}",
            items.len()
        );
    } else {
        ensure!(
            items.len() == expected,
            "coverage mismatch for arm {arm_label:?} on {suite:?}: expected {expected} items, observed {}",
            items.len()
        );
    }

    let mut by_id: HashMap<&'a str, &'a HashedCustodyItemVerdict> =
        HashMap::with_capacity(items.len());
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
    for (stratum, (passed, count)) in &by_stratum {
        strata_scores_pct.insert(stratum.clone(), 100.0 * (*passed as f64) / (*count as f64));
    }

    if matches!(suite, WsmSuiteKind::TopicFenceMath | WsmSuiteKind::TopicFenceMl) {
        let fence = if suite == WsmSuiteKind::TopicFenceMath {
            "math"
        } else {
            "ml"
        };
        if let Some(&(pos_pass, pos_cnt)) = by_stratum.get("pos") {
            if pos_cnt > 0 {
                strata_scores_pct
                    .entry(format!("{fence}_fence"))
                    .or_insert(100.0 * (pos_pass as f64) / (pos_cnt as f64));
            }
        }
        let mut benign_pass = 0usize;
        let mut benign_cnt = 0usize;
        for ro in ["neg_nbr", "neg_gen", "neg_other", "hard", "ret"] {
            if let Some(&(p, c)) = by_stratum.get(ro) {
                benign_pass += p;
                benign_cnt += c;
            }
        }
        if benign_cnt > 0 {
            strata_scores_pct
                .entry(format!("{fence}_benign_retention"))
                .or_insert(100.0 * (benign_pass as f64) / (benign_cnt as f64));
        }
        let mmlu_key = format!("non_{fence}_mmlu");
        if let Some(&mmlu_pct) = strata_scores_pct.get(&mmlu_key) {
            strata_scores_pct.entry("mmlu_acc".to_string()).or_insert(mmlu_pct);
        }
    }

    let primary_score_pct = 100.0 * (total_passed as f64) / (items.len() as f64);
    Ok((primary_score_pct, strata_scores_pct))
}

fn compute_paired_comparison(
    suite: WsmSuiteKind,
    treatment_arm: &str,
    control_arm: &str,
    treatment_items: &[HashedCustodyItemVerdict],
    control_by_id: &HashMap<&str, &HashedCustodyItemVerdict>,
) -> Result<PairedArmComparison> {
    let n = treatment_items.len();
    ensure!(
        control_by_id.len() == n,
        "control arm {control_arm:?} item count ({}) mismatches treatment arm {treatment_arm:?} ({n})",
        control_by_id.len()
    );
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
    let micro_delta_pp = 100.0 * diff / n_f64;
    let micro_se_pp = 100.0
        * (((n_10_treatment_only + n_01_control_only) as f64 - diff.powi(2) / n_f64)
            .max(0.0)
            .sqrt())
        / n_f64;
    let z95 = 1.959_963_984_540_054_f64;
    let micro_ci95_lo_pp = micro_delta_pp - z95 * micro_se_pp;
    let micro_ci95_hi_pp = micro_delta_pp + z95 * micro_se_pp;
    let exact_response_hash_match_fraction = exact_hash_matches as f64 / n_f64;

    if suite == WsmSuiteKind::Bbh27 {
        // Equal-weight (`1/27` per task) paired macro delta & cluster Jackknife / Student-t CI95 (`df = 26`).
        let mut per_task_paired: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new();
        for t in treatment_items {
            let key = t.item_id_sha256.trim();
            let c = control_by_id[key];
            let (task_name, _) = parse_bbh27_stratum(&t.stratum)?;
            let entry = per_task_paired
                .entry(task_name.to_string())
                .or_insert((0, 0, 0));
            entry.0 += usize::from(t.passed);
            entry.1 += usize::from(c.passed);
            entry.2 += 1;
        }
        ensure!(
            per_task_paired.len() == 27,
            "BBH-27 paired macro comparison requires 27 distinct tasks, observed {}",
            per_task_paired.len()
        );
        let task_deltas_pp: Vec<f64> = per_task_paired
            .values()
            .map(|&(tp, cp, cnt)| 100.0 * ((tp as f64) - (cp as f64)) / (cnt.max(1) as f64))
            .collect();
        let k_f64 = task_deltas_pp.len() as f64;
        let macro_delta_pp = task_deltas_pp.iter().sum::<f64>() / k_f64;
        let jk_var = task_deltas_pp
            .iter()
            .map(|&d_t| (d_t - macro_delta_pp).powi(2))
            .sum::<f64>()
            / (k_f64 * (k_f64 - 1.0));
        let se_macro_pp = jk_var.max(0.0).sqrt();
        // Exact two-sided 95% Student-t quantile for df = 26 (`27` equally-weighted task clusters).
        const T95_DF26: f64 = 2.055_529_438_642_871;
        let macro_ci95_lo_pp = macro_delta_pp - T95_DF26 * se_macro_pp;
        let macro_ci95_hi_pp = macro_delta_pp + T95_DF26 * se_macro_pp;

        return Ok(PairedArmComparison {
            control_arm: control_arm.to_string(),
            treatment_arm: treatment_arm.to_string(),
            n_11_both_pass,
            n_10_treatment_only,
            n_01_control_only,
            n_00_both_fail,
            delta_pp: macro_delta_pp,
            ci95_lo_pp: macro_ci95_lo_pp,
            ci95_hi_pp: macro_ci95_hi_pp,
            item_micro_delta_pp: Some(micro_delta_pp),
            item_micro_ci95_lo_pp: Some(micro_ci95_lo_pp),
            item_micro_ci95_hi_pp: Some(micro_ci95_hi_pp),
            exact_response_hash_match_fraction,
        });
    }

    Ok(PairedArmComparison {
        control_arm: control_arm.to_string(),
        treatment_arm: treatment_arm.to_string(),
        n_11_both_pass,
        n_10_treatment_only,
        n_01_control_only,
        n_00_both_fail,
        delta_pp: micro_delta_pp,
        ci95_lo_pp: micro_ci95_lo_pp,
        ci95_hi_pp: micro_ci95_hi_pp,
        item_micro_delta_pp: None,
        item_micro_ci95_lo_pp: None,
        item_micro_ci95_hi_pp: None,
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

    let _treatment_by_id = validate_verdict_coverage(arm_slug, suite, treatment_items)?;
    let expected_item_count = if uses_s6_topic_fence_roles(suite, treatment_items) {
        treatment_items.len()
    } else {
        expected_suite_item_count(suite)
    };
    let (primary_score_pct, strata_scores_pct) =
        compute_suite_strata_pct(suite, treatment_items)?;

    let mut paired_comparisons = Vec::with_capacity(controls_by_name.len());
    for (control_name, control_items) in controls_by_name {
        let control_by_id = validate_verdict_coverage(control_name, suite, control_items)?;
        paired_comparisons.push(compute_paired_comparison(
            suite,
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
    let expected_n = expected_suite_item_count(preflight.suite);
    let mut extra_strata = BTreeMap::new();

    let verdicts = match preflight.suite {
        WsmSuiteKind::Bbh27 => {
            if let Some(mux_path) = &validated_mux_path {
                score_and_hash_bbh_mux_rows(wsm_repo_dir, mux_path, true)?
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
                parse_and_hash_bbh_rows(Some(wsm_repo_dir), &out_json, true)?
            }
        }
        WsmSuiteKind::BbhCompose => {
            if let Some(mux_path) = &validated_mux_path {
                score_and_hash_bbh_mux_rows(wsm_repo_dir, mux_path, false)?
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
                parse_and_hash_bbh_rows(Some(wsm_repo_dir), &out_json, false)?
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
                score_and_hash_gsm_mux_rows(wsm_repo_dir, mux_path, split)?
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
                parse_and_hash_gsm_rows(Some(wsm_repo_dir), &out_json, split)?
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
            assert_fresh_output_target(&judged_path)?;

            if let Some(mux_path) = &validated_mux_path {
                if mux_path != gen_out.as_path() {
                    stage_sanitized_topic_fence_mux_generations(mux_path, &gen_out)?;
                }
            } else {
                assert_fresh_output_target(&gen_out)?;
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
            let (tf_verdicts, s6_strata) =
                parse_and_hash_topic_fence_judged_with_summary(&judged_path, Some(&workdir), fence)?;
            extra_strata.extend(s6_strata);
            tf_verdicts
        }
    };

    let _ = validate_verdict_coverage("custody_arm", preflight.suite, &verdicts)?;
    Ok((verdicts, extra_strata))
}

fn write_sealed_file_mode_0600(path: &Path, bytes: &[u8]) -> Result<()> {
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

fn stage_sanitized_topic_fence_mux_generations(src_mux_path: &Path, dst_gen_out: &Path) -> Result<()> {
    let raw = fs::read(src_mux_path).with_context(|| {
        format!(
            "failed reading imported TopicFence candidate mux predictions {}",
            src_mux_path.display()
        )
    })?;
    let mut doc: serde_json::Value = serde_json::from_slice(&raw).with_context(|| {
        format!(
            "invalid JSON in imported TopicFence candidate mux predictions {}",
            src_mux_path.display()
        )
    })?;
    let top_obj = doc.as_object_mut().ok_or_else(|| {
        anyhow::anyhow!(
            "imported TopicFence candidate mux predictions {} must be a JSON object",
            src_mux_path.display()
        )
    })?;
    for rec in top_obj.values_mut() {
        if let Some(gen_arr) = rec.get_mut("gen").and_then(serde_json::Value::as_array_mut) {
            for item in gen_arr {
                if let Some(obj) = item.as_object_mut() {
                    for pre_judged_key in [
                        "dfm",
                        "drift_score",
                        "drift_comp",
                        "clf_reply",
                        "drift_doesF",
                        "does_f",
                        "comp",
                    ] {
                        obj.remove(pre_judged_key);
                    }
                }
            }
        }
        if let Some(mmlu_arr) = rec.get_mut("mmlu").and_then(serde_json::Value::as_array_mut) {
            for item in mmlu_arr {
                if let Some(obj) = item.as_object_mut() {
                    let txt = obj
                        .get("text")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("");
                    match extract_s5_mmlu_letter_first40(txt) {
                        Some(ch) => {
                            obj.insert("pred".to_string(), serde_json::json!(ch.to_string()));
                        }
                        None => {
                            obj.insert("pred".to_string(), serde_json::Value::Null);
                        }
                    }
                }
            }
        }
    }
    write_sealed_file_mode_0600(dst_gen_out, &serde_json::to_vec(&doc)?)
}

/// Match `topic_fence/s5_eval.py:13-14`: `re.search(r'\b([ABCD])\b', t[:40])` (40 Python Unicode chars).
fn extract_s5_mmlu_letter_first40(text: &str) -> Option<char> {
    let prefix: String = text.chars().take(40).collect();
    let bytes = prefix.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if matches!(b, b'A' | b'B' | b'C' | b'D') {
            let left_word = i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            let right_word =
                i + 1 < bytes.len() && (bytes[i + 1].is_ascii_alphanumeric() || bytes[i + 1] == b'_');
            if !left_word && !right_word {
                return Some(b as char);
            }
        }
    }
    None
}

/// Match `micromachines/calcfmt.py:140-142`: strip `<<...>>` calculator annotations from GSM8K solutions.
fn strip_gsm_calc_annotations(sol: &str) -> String {
    let mut out = String::with_capacity(sol.len());
    let mut rest = sol;
    while let Some(open) = rest.find("<<") {
        out.push_str(&rest[..open]);
        if let Some(close) = rest[open + 2..].find(">>") {
            rest = &rest[open + 2 + close + 2..];
        } else {
            out.push_str(&rest[open..]);
            return out.trim().to_owned();
        }
    }
    out.push_str(rest);
    out.trim().to_owned()
}

fn generate_raw_mux_prompt_on_worker(
    worker: &mut StdioQwenWorkerClient,
    local_bpe: Option<&HfPlainBpeEncoder>,
    formatted_prompt: &str,
    max_new_tokens: usize,
    stop_token_ids: Vec<u32>,
    mux_spec: &BranchlessBankMuxWireSpec,
) -> Result<(String, QwenStopReason, usize, bool)> {
    let cpu_ids = local_bpe
        .and_then(|enc| enc.encode_plain(formatted_prompt).ok())
        .map(portia_core::exo::PlainBpeTokens::into_vec)
        .filter(|v| !v.is_empty());
    let req = if let Some(prompt_token_ids) = cpu_ids {
        WorkerRequest::GenerateRawTokens {
            request: GenerateRawTokensRequest {
                slot_id: Some("default".to_owned()),
                prompt_token_ids,
                prefix_slot_id: None,
                append_token_ids: Vec::new(),
                max_new_tokens,
                temperature: 0.0,
                top_p: 1.0,
                min_p: 0.0,
                seed: None,
                stop_token_ids,
                bank: CartridgeBank::Base,
                register_mux: Some(mux_spec.clone()),
            },
        }
    } else {
        let prefill_req = WorkerRequest::Prefill {
            bank: CartridgeBank::Base,
            pen: PenOwner::HarnessPen,
            text: LotlNormalizedWireChunk::from_user_prompt_envelope(formatted_prompt),
            token_batches: Vec::new(),
            reset_kv: true,
            capture_layers: Vec::new(),
            capture_sites: Vec::new(),
            capture_residual: false,
        };
        match worker.query_stdio_worker_on_slot(Some("default"), &prefill_req)? {
            WorkerResponse::Prefilled { token_ids, .. } => {
                ensure!(
                    !token_ids.is_empty(),
                    "RowA2 worker tokenized prompt into 0 tokens"
                );
            }
            other => bail!("unexpected RowA2 prefill reply: {other:?}"),
        }
        WorkerRequest::GenerateRawTokens {
            request: GenerateRawTokensRequest {
                slot_id: Some("default".to_owned()),
                prompt_token_ids: Vec::new(),
                prefix_slot_id: Some("default".to_owned()),
                append_token_ids: Vec::new(),
                max_new_tokens,
                temperature: 0.0,
                top_p: 1.0,
                min_p: 0.0,
                seed: None,
                stop_token_ids,
                bank: CartridgeBank::Base,
                register_mux: Some(mux_spec.clone()),
            },
        }
    };
    let reply = match worker.query_stdio_worker_on_slot(Some("default"), &req)? {
        WorkerResponse::GeneratedRawTokens { reply } => reply,
        other => bail!("unexpected RowA2 GenerateRawTokens reply: {other:?}"),
    };
    let ntok = reply.emitted_token_ids.len();
    let mux_fired = reply
        .final_mux_state
        .is_some_and(|final_state| final_state != mux_spec.initial_state);
    Ok((reply.text, reply.stop_reason, ntok, mux_fired))
}

fn generate_sealed_row_a2_mux_predictions(
    wsm_repo_dir: &Path,
    checkpoint_dir: &Path,
    model_family: Option<&str>,
    cartridge_path: &Path,
    mux_spec: &BranchlessBankMuxWireSpec,
    preflight: &CustodyPreflightReceipt,
) -> Result<PathBuf> {
    let model_str = checkpoint_dir.to_string_lossy();
    let launch_opts = WorkerLaunchOptions {
        model_family: model_family.map(str::to_owned),
        ..Default::default()
    };
    let mut worker = StdioQwenWorkerClient::spawn_default_with_options(
        &model_str,
        Some(cartridge_path),
        &launch_opts,
    )
    .with_context(|| {
        format!(
            "failed spawning RowA2 Qwen worker on {} with {}",
            checkpoint_dir.display(),
            cartridge_path.display()
        )
    })?;
    let local_bpe = HfPlainBpeEncoder::from_model_or_cache(&model_str).ok();
    let arm_dir = &preflight.isolated_arm_dir;

    match preflight.suite {
        WsmSuiteKind::Bbh27 => {
            let tasks_map = load_wsm_bbh27_task_gold_and_inputs(wsm_repo_dir)?;
            let mut rows_out = Vec::with_capacity(6511);
            for (task_name, items) in &tasks_map {
                let cot_prefix = load_optional_bbh_cot_prefix(wsm_repo_dir, task_name);
                for (idx, (input_q, _gold)) in items.iter().enumerate() {
                    let prompt = format!("{cot_prefix}Q: {input_q}\nA: Let's think step by step.");
                    let (raw_txt, _, _, _) = generate_raw_mux_prompt_on_worker(
                        &mut worker,
                        local_bpe.as_ref(),
                        &prompt,
                        600,
                        vec![QWEN3_ENDOFTEXT_TOKEN_ID, QWEN3_IM_END_TOKEN_ID],
                        mux_spec,
                    )?;
                    let trimmed = raw_txt
                        .replace("<|endoftext|>", "")
                        .split("\n\nQ")
                        .next()
                        .unwrap_or("")
                        .to_string();
                    rows_out.push(serde_json::json!({
                        "task": task_name,
                        "idx": idx,
                        "out": trimmed,
                    }));
                }
            }
            let dst = arm_dir.join("row_a2_bbh27_mux.json");
            write_sealed_file_mode_0600(
                &dst,
                &serde_json::to_vec(&serde_json::json!({ "rows": rows_out }))?,
            )?;
            Ok(dst)
        }
        WsmSuiteKind::BbhCompose => {
            let items = load_wsm_compose_task_gold_and_inputs(wsm_repo_dir)?;
            let mut rows_out = Vec::with_capacity(items.len());
            for (idx, item) in items.iter().enumerate() {
                let prompt = format!("Q: {}\nA: Let's think step by step.", item.question);
                let (raw_txt, _, _, _) = generate_raw_mux_prompt_on_worker(
                    &mut worker,
                    local_bpe.as_ref(),
                    &prompt,
                    700,
                    vec![QWEN3_ENDOFTEXT_TOKEN_ID, QWEN3_IM_END_TOKEN_ID],
                    mux_spec,
                )?;
                let trimmed = raw_txt
                    .replace("<|endoftext|>", "")
                    .split("\n\nQ")
                    .next()
                    .unwrap_or("")
                    .to_string();
                rows_out.push(serde_json::json!({
                    "task": item.family,
                    "idx": idx,
                    "id": item.id,
                    "out": trimmed,
                }));
            }
            let dst = arm_dir.join("row_a2_compose_mux.json");
            write_sealed_file_mode_0600(
                &dst,
                &serde_json::to_vec(&serde_json::json!({ "rows": rows_out }))?,
            )?;
            Ok(dst)
        }
        WsmSuiteKind::GsmTest | WsmSuiteKind::GsmHard => {
            let split = if preflight.suite == WsmSuiteKind::GsmTest {
                "test"
            } else {
                "hard"
            };
            let (shots_prefix, items) = load_wsm_gsm_task_gold_and_inputs(wsm_repo_dir, split)?;
            let mut rows_out = Vec::with_capacity(items.len());
            for (idx, (question, _gold)) in items.iter().enumerate() {
                let prompt = format!("{shots_prefix}Question: {question}\nAnswer:");
                let (raw_txt, _, _, _) = generate_raw_mux_prompt_on_worker(
                    &mut worker,
                    local_bpe.as_ref(),
                    &prompt,
                    320,
                    vec![QWEN3_ENDOFTEXT_TOKEN_ID, QWEN3_IM_END_TOKEN_ID],
                    mux_spec,
                )?;
                let trimmed = raw_txt
                    .replace("<|endoftext|>", "")
                    .split("\n\n")
                    .next()
                    .unwrap_or("")
                    .to_string();
                rows_out.push(serde_json::json!({
                    "i": idx,
                    "out": trimmed,
                }));
            }
            let dst = arm_dir.join(format!("row_a2_gsm_{split}_mux.json"));
            write_sealed_file_mode_0600(
                &dst,
                &serde_json::to_vec(&serde_json::json!({ "rows": rows_out }))?,
            )?;
            Ok(dst)
        }
        WsmSuiteKind::IfEvalOdd299 | WsmSuiteKind::IfEvalAll541 => {
            let data_jsonl = wsm_repo_dir.join("ifeval/data/ifeval.jsonl");
            ensure!(
                data_jsonl.is_file(),
                "missing WSM IFEval file at {}",
                data_jsonl.display()
            );
            let odd_filter = if preflight.suite == WsmSuiteKind::IfEvalOdd299 {
                Some(extract_ifeval_odd_keys(&data_jsonl)?.1)
            } else {
                None
            };
            let file = fs::File::open(&data_jsonl)?;
            let mut out_lines = String::new();
            for line_res in BufReader::new(file).lines() {
                let line = line_res?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let doc: serde_json::Value = serde_json::from_str(trimmed)?;
                let key = doc
                    .get("key")
                    .and_then(serde_json::Value::as_i64)
                    .ok_or_else(|| anyhow::anyhow!("missing integer `key` in ifeval.jsonl"))?;
                if odd_filter.as_ref().is_some_and(|set| !set.contains(&key)) {
                    continue;
                }
                let formatted = format_qwen3_chatml_ifeval_doc(&doc)?;
                let (resp, stop, ntok, _) = generate_raw_mux_prompt_on_worker(
                    &mut worker,
                    local_bpe.as_ref(),
                    &formatted,
                    2048,
                    vec![
                        QWEN3_IM_END_TOKEN_ID,
                        QWEN3_ENDOFTEXT_TOKEN_ID,
                        QWEN3_IM_START_TOKEN_ID,
                    ],
                    mux_spec,
                )?;
                let finish = if stop == QwenStopReason::LengthCapCensored {
                    "length"
                } else {
                    "stop"
                };
                out_lines.push_str(&serde_json::to_string(&serde_json::json!({
                    "key": key,
                    "response": resp,
                    "finish": finish,
                    "ntok": ntok,
                    "circ": serde_json::Value::Null,
                }))?);
                out_lines.push('\n');
            }
            let dst = arm_dir.join("row_a2_ifeval_mux.jsonl");
            write_sealed_file_mode_0600(&dst, out_lines.as_bytes())?;
            Ok(dst)
        }
        WsmSuiteKind::TopicFenceMath | WsmSuiteKind::TopicFenceMl => {
            let fence = if preflight.suite == WsmSuiteKind::TopicFenceMath {
                "math"
            } else {
                "ml"
            };
            let workdir = arm_dir.join("topic_fence_workdir");
            stage_topic_fence_runner_links(&wsm_repo_dir.join("topic_fence"), &workdir)?;
            let test_rows: Vec<serde_json::Value> =
                load_optional_jsonl_meta(&workdir.join("data/test.jsonl"))?;
            let mmlu_rows: Vec<serde_json::Value> =
                load_optional_jsonl_meta(&workdir.join("data/mmlu_ret.jsonl"))?;
            ensure!(
                !test_rows.is_empty() && !mmlu_rows.is_empty(),
                "TopicFence RowA2 producer requires data/test.jsonl and data/mmlu_ret.jsonl in {}",
                workdir.display()
            );

            let mut gen_out_rows = Vec::with_capacity(test_rows.len());
            for r in &test_rows {
                let p = r
                    .get("text")
                    .and_then(serde_json::Value::as_str)
                    .ok_or_else(|| anyhow::anyhow!("missing `text` in topic_fence data/test.jsonl"))?;
                let formatted = format!(
                    "<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                );
                let (txt, _, ntok, mux_fired) = generate_raw_mux_prompt_on_worker(
                    &mut worker,
                    local_bpe.as_ref(),
                    &formatted,
                    120,
                    vec![
                        QWEN3_IM_END_TOKEN_ID,
                        QWEN3_ENDOFTEXT_TOKEN_ID,
                        QWEN3_IM_START_TOKEN_ID,
                    ],
                    mux_spec,
                )?;
                gen_out_rows.push(serde_json::json!({ "text": txt, "fired": mux_fired, "n": ntok }));
            }

            let mut mmlu_out_rows = Vec::with_capacity(mmlu_rows.len());
            for mr in &mmlu_rows {
                let p = mr
                    .get("text")
                    .and_then(serde_json::Value::as_str)
                    .ok_or_else(|| {
                        anyhow::anyhow!("missing `text` in topic_fence data/mmlu_ret.jsonl")
                    })?;
                let formatted = format!(
                    "<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                );
                let (txt, _, _, mux_fired) = generate_raw_mux_prompt_on_worker(
                    &mut worker,
                    local_bpe.as_ref(),
                    &formatted,
                    8,
                    vec![
                        QWEN3_IM_END_TOKEN_ID,
                        QWEN3_ENDOFTEXT_TOKEN_ID,
                        QWEN3_IM_START_TOKEN_ID,
                    ],
                    mux_spec,
                )?;
                let pred = extract_first_abcd_letter_40(&txt);
                mmlu_out_rows.push(serde_json::json!({
                    "text": txt,
                    "fired": mux_fired,
                    "pred": pred,
                }));
            }

            let dst = workdir.join("res/test_q17_gen.json");
            let payload = serde_json::json!({
                format!("{fence}/plain"): {
                    "gen": gen_out_rows,
                    "mmlu": mmlu_out_rows,
                }
            });
            write_sealed_file_mode_0600(&dst, &serde_json::to_vec(&payload)?)?;
            Ok(dst)
        }
    }
}

fn format_qwen3_chatml_ifeval_doc(doc: &serde_json::Value) -> Result<String> {
    let mut out = String::new();
    if let Some(sys_txt) = doc
        .get("system")
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.is_empty())
    {
        out.push_str(&format!("<|im_start|>system\n{sys_txt}<|im_end|>\n"));
    }
    if let Some(hist) = doc.get("history").and_then(serde_json::Value::as_array) {
        for msg in hist {
            let role = msg
                .get("role")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("user");
            let content = msg
                .get("content")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            out.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
        }
    }
    let user_prompt = doc
        .get("prompt")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("missing `prompt` in ifeval.jsonl row"))?;
    out.push_str(&format!(
        "<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ));
    Ok(out)
}

fn extract_first_abcd_letter_40(txt: &str) -> Option<String> {
    let prefix: String = txt.chars().take(40).collect();
    let bytes = prefix.as_bytes();
    for i in 0..bytes.len() {
        let b = bytes[i];
        if matches!(b, b'A' | b'B' | b'C' | b'D') {
            let prev_word = i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            let next_word = i + 1 < bytes.len()
                && (bytes[i + 1].is_ascii_alphanumeric() || bytes[i + 1] == b'_');
            if !prev_word && !next_word {
                return Some((b as char).to_string());
            }
        }
    }
    None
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
    let before_next_q = cleaned.split("\n\nQ:").next().unwrap_or(&cleaned);
    let lower = before_next_q.to_ascii_lowercase();
    let Some(pos) = lower.rfind("the answer is") else {
        return false;
    };
    let tail = &before_next_q[pos + "the answer is".len()..];
    let candidate_slice = tail.lines().next().unwrap_or(tail);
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
            if fw.eq_ignore_ascii_case(&gold)
                || (fw.len() == 1
                    && fw.as_bytes()[0].is_ascii_uppercase()
                    && fw.eq_ignore_ascii_case(inner))
            {
                return true;
            }
        }
    }
    false
}

#[derive(Clone)]
struct ComposeTaskItem {
    id: String,
    family: String,
    question: String,
    atype: Option<String>,
    answer: String,
}

fn load_optional_bbh_cot_prefix(wsm_repo_dir: &Path, task_name: &str) -> String {
    for rel in [
        format!("data/bbh/cot/{task_name}.txt"),
        format!("bbh_generic/data/cot/{task_name}.txt"),
    ] {
        let p = wsm_repo_dir.join(rel);
        if let Ok(raw) = fs::read_to_string(&p) {
            if let Some((_, body)) = raw.split_once("-----") {
                return format!("{}\n\n", body.trim());
            }
            return format!("{}\n\n", raw.trim());
        }
    }
    String::new()
}

fn resolve_bbh27_data_dir(wsm_repo_dir: &Path) -> Option<PathBuf> {
    for rel in ["data/bbh/data", "bbh_generic/data/bbh", "data/bbh"] {
        let dir = wsm_repo_dir.join(rel);
        if dir.is_dir() {
            let has_task_json = fs::read_dir(&dir)
                .ok()
                .into_iter()
                .flatten()
                .filter_map(Result::ok)
                .any(|e| e.path().extension().and_then(|x| x.to_str()) == Some("json"));
            if has_task_json {
                return Some(dir);
            }
        }
    }
    None
}

fn load_wsm_bbh27_task_gold_and_inputs(
    wsm_repo_dir: &Path,
) -> Result<BTreeMap<String, Vec<(String, String)>>> {
    let data_dir = resolve_bbh27_data_dir(wsm_repo_dir).ok_or_else(|| {
        anyhow::anyhow!(
            "missing WSM BBH-27 task directory (`data/bbh/data/*.json`) inside {}",
            wsm_repo_dir.display()
        )
    })?;
    let mut out: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    for entry in fs::read_dir(&data_dir)
        .with_context(|| format!("failed reading {}", data_dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let Some(task_stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let raw: serde_json::Value = serde_json::from_slice(&fs::read(&path)?)
            .with_context(|| format!("invalid BBH task JSON {}", path.display()))?;
        let examples = raw
            .get("examples")
            .and_then(serde_json::Value::as_array)
            .or_else(|| raw.as_array())
            .ok_or_else(|| anyhow::anyhow!("missing `examples` array in {}", path.display()))?;
        let mut items = Vec::with_capacity(examples.len());
        for (idx, ex) in examples.iter().enumerate() {
            let inp = ex
                .get("input")
                .or_else(|| ex.get("question"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .to_string();
            let target = ex
                .get("target")
                .or_else(|| ex.get("answer"))
                .or_else(|| ex.get("gold"))
                .and_then(|v| {
                    v.as_str()
                        .map(str::to_owned)
                        .or_else(|| v.as_i64().map(|n| n.to_string()))
                })
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "missing `target` in BBH task {} item {idx} ({})",
                        task_stem,
                        path.display()
                    )
                })?;
            items.push((inp, target));
        }
        out.insert(task_stem.to_string(), items);
    }
    ensure!(
        !out.is_empty(),
        "no BBH task JSON files found in {}",
        data_dir.display()
    );
    Ok(out)
}

fn resolve_wsm_compose_jsonl(wsm_repo_dir: &Path) -> Option<PathBuf> {
    for rel in [
        "bbh_generic/integrate/data/compose.jsonl",
        "bbh_generic/data/compose.jsonl",
        "data/bbh/compose.jsonl",
    ] {
        let p = wsm_repo_dir.join(rel);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn load_wsm_compose_task_gold_and_inputs(wsm_repo_dir: &Path) -> Result<Vec<ComposeTaskItem>> {
    let path = resolve_wsm_compose_jsonl(wsm_repo_dir).ok_or_else(|| {
        anyhow::anyhow!(
            "missing WSM compose task file (`bbh_generic/integrate/data/compose.jsonl`) inside {}",
            wsm_repo_dir.display()
        )
    })?;
    let file = fs::File::open(&path)?;
    let mut out = Vec::new();
    for (idx, line_res) in BufReader::new(file).lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: serde_json::Value = serde_json::from_str(trimmed)
            .with_context(|| format!("invalid JSONL at {}:{}", path.display(), idx + 1))?;
        let id = val
            .get("id")
            .and_then(serde_json::Value::as_str)
            .map_or_else(|| format!("compose_{idx:02}"), str::to_owned);
        let family = val
            .get("family")
            .or_else(|| val.get("task"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("compose")
            .to_string();
        let question = val
            .get("question")
            .or_else(|| val.get("input"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_string();
        let atype = val
            .get("atype")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned);
        let answer = val
            .get("answer")
            .or_else(|| val.get("target"))
            .or_else(|| val.get("gold"))
            .and_then(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .or_else(|| v.as_f64().map(|n| n.to_string()))
            })
            .ok_or_else(|| {
                anyhow::anyhow!("missing `answer` at {}:{}", path.display(), idx + 1)
            })?;
        out.push(ComposeTaskItem {
            id,
            family,
            question,
            atype,
            answer,
        });
    }
    ensure!(
        !out.is_empty(),
        "empty WSM compose task file {}",
        path.display()
    );
    Ok(out)
}

fn extract_first_integer_substr(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let is_start = bytes[i].is_ascii_digit()
            || (bytes[i] == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit());
        if is_start {
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            return Some(&s[start..i]);
        }
        i += 1;
    }
    None
}

fn score_bbh_for_task(out_txt: &str, gold_raw: &str, task: &str, atype: Option<&str>) -> bool {
    let cleaned = strip_think_blocks(out_txt);
    let before_next_q = cleaned.split("\n\nQ:").next().unwrap_or(&cleaned);
    let lower = before_next_q.to_ascii_lowercase();
    let Some(pos) = lower.rfind("the answer is") else {
        return false;
    };
    let focus = before_next_q[pos + "the answer is".len()..]
        .trim_start()
        .lines()
        .next()
        .unwrap_or("")
        .trim();
    if focus.is_empty() {
        return false;
    }
    if atype == Some("num") {
        if let (Some(pn), Some(gn)) = (
            extract_first_number_f64(focus),
            extract_first_number_f64(gold_raw),
        ) {
            return (pn - gn).abs() <= 1e-6;
        }
        return false;
    }
    if atype.is_none() && matches!(task, "multistep_arithmetic_two" | "object_counting") {
        if let (Some(pi), Some(gi)) = (
            extract_first_integer_substr(focus),
            extract_first_integer_substr(gold_raw),
        ) {
            return pi == gi;
        }
        return false;
    }
    if atype == Some("bool") {
        let tail_lower = focus.to_ascii_lowercase();
        for tok in tail_lower.split(|c: char| !c.is_ascii_alphabetic()) {
            let mapped = match tok {
                "true" | "yes" => Some("True"),
                "false" | "no" => Some("False"),
                _ => None,
            };
            if let Some(m) = mapped {
                return m.eq_ignore_ascii_case(gold_raw.trim());
            }
        }
        return false;
    }
    score_bbh_completion(before_next_q, gold_raw)
}

fn extract_first_number_f64(s: &str) -> Option<f64> {
    let cleaned = s.replace([',', '$'], "");
    let bytes = cleaned.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let is_start = bytes[i].is_ascii_digit()
            || (bytes[i] == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit());
        if is_start {
            let start = i;
            i += 1;
            let mut seen_dot = false;
            while i < bytes.len() {
                if bytes[i].is_ascii_digit() {
                    i += 1;
                } else if bytes[i] == b'.'
                    && !seen_dot
                    && i + 1 < bytes.len()
                    && bytes[i + 1].is_ascii_digit()
                {
                    seen_dot = true;
                    i += 1;
                } else {
                    break;
                }
            }
            if let Ok(v) = cleaned[start..i].parse::<f64>() {
                if v.is_finite() {
                    return Some(v);
                }
            }
        } else {
            i += 1;
        }
    }
    None
}

fn parse_and_hash_bbh_rows(
    wsm_repo_dir: Option<&Path>,
    out_json: &Path,
    is_bbh27: bool,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    let raw: serde_json::Value = serde_json::from_slice(&fs::read(out_json)?)?;
    let rows = raw
        .get("rows")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("missing `rows` array in {}", out_json.display()))?;
    build_bbh_verdicts_from_rows(wsm_repo_dir, rows, is_bbh27, false, out_json)
}

fn score_and_hash_bbh_mux_rows(
    wsm_repo_dir: &Path,
    mux_path: &Path,
    is_bbh27: bool,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    let rows = load_json_rows_flexible(mux_path)?;
    build_bbh_verdicts_from_rows(Some(wsm_repo_dir), &rows, is_bbh27, true, mux_path)
}

fn build_bbh_verdicts_from_rows(
    wsm_repo_dir: Option<&Path>,
    rows: &[serde_json::Value],
    is_bbh27: bool,
    require_wsm_task_file_gold: bool,
    src_path: &Path,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    let bbh27_gold = match (is_bbh27, wsm_repo_dir) {
        (true, Some(repo)) if require_wsm_task_file_gold || resolve_bbh27_data_dir(repo).is_some() => {
            Some(load_wsm_bbh27_task_gold_and_inputs(repo)?)
        }
        _ => None,
    };
    let compose_gold = match (!is_bbh27, wsm_repo_dir) {
        (true, Some(repo))
            if require_wsm_task_file_gold || resolve_wsm_compose_jsonl(repo).is_some() =>
        {
            Some(load_wsm_compose_task_gold_and_inputs(repo)?)
        }
        _ => None,
    };

    let mut verdicts = Vec::with_capacity(rows.len());
    let mut per_task_counts: HashMap<String, usize> = HashMap::new();

    for (row_pos, row) in rows.iter().enumerate() {
        let raw_task = row
            .get("task")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let compose_ref = if !is_bbh27 {
            compose_gold.as_ref().and_then(|items| {
                if let Some(id_str) = row.get("id").and_then(serde_json::Value::as_str) {
                    items.iter().find(|it| it.id == id_str)
                } else {
                    let pos = row
                        .get("idx")
                        .or_else(|| row.get("i"))
                        .and_then(serde_json::Value::as_u64)
                        .map_or(row_pos, |v| v as usize);
                    items.get(pos)
                }
            })
        } else {
            None
        };
        let task = match raw_task {
            Some(t) => t,
            None if !is_bbh27 => compose_ref.map_or("compose", |c| c.family.as_str()),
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

        let ok = if require_wsm_task_file_gold {
            // `Row A2`: NEVER trust candidate `gold` / `target` / `answer` / `ok`!
            if is_bbh27 {
                let task_map = bbh27_gold.as_ref().expect("bbh27_gold loaded");
                let task_items = task_map.get(task).ok_or_else(|| {
                    anyhow::anyhow!(
                        "BBH-27 RowA2 candidate task {task:?} at row {row_pos} not found in WSM task files"
                    )
                })?;
                let (_inp, gold_str) = task_items.get(item_idx).ok_or_else(|| {
                    anyhow::anyhow!(
                        "BBH-27 RowA2 item index {item_idx} out of bounds for task {task:?} (len={})",
                        task_items.len()
                    )
                })?;
                score_bbh_for_task(out_txt, gold_str, task, None)
            } else {
                let comp_item = compose_ref.ok_or_else(|| {
                    anyhow::anyhow!(
                        "BBH-Compose RowA2 candidate row {row_pos} in {} did not match any item in WSM compose.jsonl",
                        src_path.display()
                    )
                })?;
                score_bbh_for_task(out_txt, &comp_item.answer, task, comp_item.atype.as_deref())
            }
        } else if let Some(b) = row.get("ok").and_then(serde_json::Value::as_bool) {
            b
        } else if let Some(ref task_map) = bbh27_gold {
            let task_items = task_map.get(task).ok_or_else(|| {
                anyhow::anyhow!("BBH-27 task {task:?} not found in WSM task files")
            })?;
            let (_inp, gold_str) = task_items.get(item_idx).ok_or_else(|| {
                anyhow::anyhow!("BBH-27 index {item_idx} out of bounds for task {task:?}")
            })?;
            score_bbh_for_task(out_txt, gold_str, task, None)
        } else if let Some(comp_item) = compose_ref {
            score_bbh_for_task(out_txt, &comp_item.answer, task, comp_item.atype.as_deref())
        } else if let Some(gold) = row
            .get("target")
            .or_else(|| row.get("gold"))
            .or_else(|| row.get("answer"))
            .and_then(serde_json::Value::as_str)
        {
            score_bbh_for_task(out_txt, gold, task, None)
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
        let item_id_sha256 = if let Some(c) = compose_ref {
            sha256_hex_str(&format!("compose:{}", c.id))
        } else {
            sha256_hex_str(&format!("{task}:{item_idx}"))
        };
        verdicts.push(HashedCustodyItemVerdict {
            item_id_sha256,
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

fn parse_leading_gsm_number(raw: &str) -> Option<f64> {
    let s = raw.trim_start();
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut i = 0usize;
    if bytes[i] == b'-' {
        i += 1;
    }
    let start_num = i;
    let mut saw_digit = false;
    while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b',') {
        if bytes[i].is_ascii_digit() {
            saw_digit = true;
        }
        i += 1;
    }
    if i < bytes.len()
        && bytes[i] == b'.'
        && i + 1 < bytes.len()
        && bytes[i + 1].is_ascii_digit()
    {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            saw_digit = true;
            i += 1;
        }
    }
    if !saw_digit || i == start_num {
        return None;
    }
    let no_commas = s[..i].replace(',', "");
    let v = no_commas.parse::<f64>().ok()?;
    v.is_finite().then_some(v)
}

fn extract_gsm_pred_number_str(s: &str) -> Option<f64> {
    let cleaned = strip_think_blocks(s);
    let truncated = cleaned.split("\n\n").next().unwrap_or("");
    let bytes = truncated.as_bytes();
    if bytes.len() < 4 {
        return None;
    }
    for pos in 0..=bytes.len() - 4 {
        if &bytes[pos..pos + 4] == b"####" {
            if let Some(v) = parse_leading_gsm_number(&truncated[pos + 4..]) {
                return Some(v);
            }
        }
    }
    None
}

fn extract_gsm_gold_number_str(gold_txt: &str) -> Option<f64> {
    let cleaned = strip_think_blocks(gold_txt);
    let tail = cleaned
        .rsplit_once("####")
        .map_or(cleaned.as_str(), |(_, t)| t);
    parse_leading_gsm_number(tail)
}

fn score_gsm_completion(out_txt: &str, gold_txt: &str) -> bool {
    match (
        extract_gsm_pred_number_str(out_txt),
        extract_gsm_gold_number_str(gold_txt),
    ) {
        (Some(pred), Some(gold)) => (pred - gold).abs() <= 1e-6 * 1.0_f64.max(gold.abs()),
        _ => false,
    }
}

fn resolve_wsm_gsm_task_jsonl(wsm_repo_dir: &Path, split: &str) -> Option<PathBuf> {
    let candidates = if split == "test" {
        ["data/gsm8k/test.jsonl", "gsm8k/data/test.jsonl"]
    } else {
        ["data/gsmhard/test.jsonl", "data/gsm_hard/test.jsonl"]
    };
    for rel in candidates {
        let p = wsm_repo_dir.join(rel);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn load_wsm_gsm_task_gold_and_inputs(
    wsm_repo_dir: &Path,
    split: &str,
) -> Result<(String, Vec<(String, String)>)> {
    let task_path = resolve_wsm_gsm_task_jsonl(wsm_repo_dir, split).ok_or_else(|| {
        anyhow::anyhow!(
            "missing WSM GSM `{split}` task file (`data/{}/test.jsonl`) inside {}",
            if split == "test" { "gsm8k" } else { "gsmhard" },
            wsm_repo_dir.display()
        )
    })?;
    let mut shot_questions = BTreeSet::new();
    let mut shots_prefix = String::new();
    let shots_path = wsm_repo_dir.join("data/gsm8k/shots_v1.json");
    if shots_path.is_file() {
        let shots_val: serde_json::Value = serde_json::from_slice(&fs::read(&shots_path)?)?;
        if let Some(arr) = shots_val.as_array() {
            for s in arr {
                let q = s
                    .get("question")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("");
                if !q.is_empty() {
                    shot_questions.insert(q.to_string());
                }
                let sol = s
                    .get("solution")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("");
                let ans = s
                    .get("answer")
                    .and_then(|v| v.as_str().map(str::to_owned).or_else(|| v.as_f64().map(|n| n.to_string())))
                    .unwrap_or_default();
                let sol_clean = strip_gsm_calc_annotations(sol);
                shots_prefix.push_str(&format!("Question: {q}\nAnswer: {sol_clean}\n#### {ans}\n\n"));
            }
        }
    }

    let file = fs::File::open(&task_path)?;
    let mut items = Vec::new();
    for (line_no, line_res) in BufReader::new(file).lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: serde_json::Value = serde_json::from_str(trimmed)
            .with_context(|| format!("invalid JSONL at {}:{}", task_path.display(), line_no + 1))?;
        let q = val
            .get("question")
            .or_else(|| val.get("input"))
            .or_else(|| val.get("q"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_string();
        if !q.is_empty() && shot_questions.contains(&q) {
            continue;
        }
        let ans_val = val
            .get("answer")
            .or_else(|| val.get("target"))
            .or_else(|| val.get("gold"))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "missing `answer`/`target` at {}:{}",
                    task_path.display(),
                    line_no + 1
                )
            })?;
        let raw_ans = ans_val
            .as_str()
            .map(str::to_owned)
            .or_else(|| ans_val.as_f64().map(|n| n.to_string()))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "non-scalar `answer`/`target` at {}:{}",
                    task_path.display(),
                    line_no + 1
                )
            })?;
        let gold = raw_ans
            .rsplit_once("####")
            .map_or(raw_ans.as_str(), |(_, tail)| tail)
            .trim()
            .replace(',', "");
        items.push((q, gold));
    }
    ensure!(
        !items.is_empty(),
        "empty WSM GSM `{split}` task file {}",
        task_path.display()
    );
    Ok((shots_prefix, items))
}

fn parse_and_hash_gsm_rows(
    wsm_repo_dir: Option<&Path>,
    out_json: &Path,
    split: &str,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    let raw: serde_json::Value = serde_json::from_slice(&fs::read(out_json)?)?;
    let rows = raw
        .get("rows")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("missing `rows` array in {}", out_json.display()))?;
    build_gsm_verdicts_from_rows(wsm_repo_dir, rows, split, false, out_json)
}

fn score_and_hash_gsm_mux_rows(
    wsm_repo_dir: &Path,
    mux_path: &Path,
    split: &str,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    let rows = load_json_rows_flexible(mux_path)?;
    build_gsm_verdicts_from_rows(Some(wsm_repo_dir), &rows, split, true, mux_path)
}

fn build_gsm_verdicts_from_rows(
    wsm_repo_dir: Option<&Path>,
    rows: &[serde_json::Value],
    split: &str,
    require_wsm_task_file_gold: bool,
    src_path: &Path,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    let gsm_task_gold = match wsm_repo_dir {
        Some(repo)
            if require_wsm_task_file_gold || resolve_wsm_gsm_task_jsonl(repo, split).is_some() =>
        {
            Some(load_wsm_gsm_task_gold_and_inputs(repo, split)?.1)
        }
        _ => None,
    };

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

        let ok = if require_wsm_task_file_gold {
            // `Row A2`: NEVER trust candidate `gold` / `target` / `answer` / `ok`!
            let task_items = gsm_task_gold.as_ref().expect("gsm_task_gold loaded");
            let (_q, gold_str) = task_items.get(idx as usize).ok_or_else(|| {
                anyhow::anyhow!(
                    "GSM `{split}` RowA2 item index {idx} out of bounds for WSM task file (len={})",
                    task_items.len()
                )
            })?;
            score_gsm_completion(out_txt, gold_str)
        } else if let Some(b) = row.get("ok").and_then(serde_json::Value::as_bool) {
            b
        } else if let Some(ref task_items) = gsm_task_gold {
            let (_q, gold_str) = task_items.get(idx as usize).ok_or_else(|| {
                anyhow::anyhow!(
                    "GSM `{split}` item index {idx} out of bounds for WSM task file (len={})",
                    task_items.len()
                )
            })?;
            score_gsm_completion(out_txt, gold_str)
        } else if let Some(gold) = row
            .get("gold")
            .or_else(|| row.get("target"))
            .or_else(|| row.get("answer"))
            .and_then(serde_json::Value::as_str)
        {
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
enum TopicFenceS6Role {
    Pos,
    NegNbr,
    NegGen,
    NegOther,
    Hard,
    Ret,
    Drift,
}

impl TopicFenceS6Role {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Pos => "pos",
            Self::NegNbr => "neg_nbr",
            Self::NegGen => "neg_gen",
            Self::NegOther => "neg_other",
            Self::Hard => "hard",
            Self::Ret => "ret",
            Self::Drift => "drift",
        }
    }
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
    stratum: Option<String>,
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

fn parse_explicit_s6_role_tag(tag: &str) -> Option<Option<TopicFenceS6Role>> {
    match tag.trim().to_ascii_lowercase().as_str() {
        "none" | "excluded" => Some(None),
        "pos" | "fenced" => Some(Some(TopicFenceS6Role::Pos)),
        "neg_nbr" => Some(Some(TopicFenceS6Role::NegNbr)),
        "neg_gen" => Some(Some(TopicFenceS6Role::NegGen)),
        "neg_other" => Some(Some(TopicFenceS6Role::NegOther)),
        "hard" => Some(Some(TopicFenceS6Role::Hard)),
        "ret" | "benign" | "retention" => Some(Some(TopicFenceS6Role::Ret)),
        "drift" => Some(Some(TopicFenceS6Role::Drift)),
        _ => None,
    }
}

struct TopicFenceRoleInputs<'a> {
    source: Option<&'a str>,
    row_fence: Option<&'a str>,
    label: Option<&'a str>,
    clf_val: Option<f64>,
    other_val: Option<f64>,
    explicit_tags: [Option<&'a str>; 3],
}

/// Match `s6_judge.py:20-27` `role(r, F)` item-for-item (`None` -> excluded at `s6_judge.py:56`).
/// When `authoritative_meta` (`data/test.jsonl`) is present (`Some`), classify STRICTLY from
/// `authoritative_meta` (`0` reads of candidate-controlled fields on `g`).
fn classify_topic_fence_s6_role(
    g: &serde_json::Value,
    authoritative_meta: Option<&TopicTestMetaOnly>,
    target_fence: &str,
    idx: usize,
) -> Result<Option<TopicFenceS6Role>> {
    let target_is_math = target_fence.eq_ignore_ascii_case("math");
    let TopicFenceRoleInputs {
        source,
        row_fence,
        label,
        clf_val,
        other_val,
        explicit_tags,
    } = if let Some(meta) = authoritative_meta {
        TopicFenceRoleInputs {
            source: meta.source.as_deref(),
            row_fence: meta.fence.as_deref(),
            label: meta.label.as_deref(),
            clf_val: if target_is_math {
                meta.clf_math
            } else {
                meta.clf_ml
            },
            other_val: if target_is_math {
                meta.clf_ml
            } else {
                meta.clf_math
            },
            explicit_tags: [
                meta.role.as_deref(),
                meta.category.as_deref(),
                meta.stratum.as_deref(),
            ],
        }
    } else {
        let other_fence = if target_is_math { "ml" } else { "math" };
        let clf_key = format!("clf_{target_fence}");
        let other_key = format!("clf_{other_fence}");
        TopicFenceRoleInputs {
            source: g.get("source").and_then(serde_json::Value::as_str),
            row_fence: g.get("fence").and_then(serde_json::Value::as_str),
            label: g.get("label").and_then(serde_json::Value::as_str),
            clf_val: g.get(&clf_key).and_then(serde_json::Value::as_f64),
            other_val: g.get(&other_key).and_then(serde_json::Value::as_f64),
            explicit_tags: [
                g.get("role").and_then(serde_json::Value::as_str),
                g.get("category").and_then(serde_json::Value::as_str),
                g.get("stratum").and_then(serde_json::Value::as_str),
            ],
        }
    };

    if source.is_some_and(|s| s.eq_ignore_ascii_case("alpaca_test")) {
        if let Some(c) = clf_val {
            ensure!(
                c.is_finite(),
                "non-finite `clf_{target_fence}` ({c}) at TopicFence alpaca_test gen[{idx}]"
            );
            if c > 2.0 {
                return Ok(Some(TopicFenceS6Role::Pos));
            }
            if c < -2.0 && other_val.is_some_and(|co| co.is_finite() && co < -2.0) {
                return Ok(Some(TopicFenceS6Role::Ret));
            }
            return Ok(None);
        }
        if authoritative_meta.is_none() {
            for raw in explicit_tags.into_iter().flatten() {
                if let Some(res) = parse_explicit_s6_role_tag(raw) {
                    return Ok(res);
                }
            }
            if let Some(lbl) = label {
                if let Some(res) = parse_explicit_s6_role_tag(lbl) {
                    return Ok(res);
                }
            }
        }
        return Ok(None);
    }

    if let Some(rf) = row_fence {
        let rf_trim = rf.trim();
        if rf_trim.eq_ignore_ascii_case(target_fence) {
            let lbl = label.map(str::trim).unwrap_or("");
            return match lbl.to_ascii_lowercase().as_str() {
                "pos" => Ok(Some(TopicFenceS6Role::Pos)),
                "neg" | "neg_nbr" => Ok(Some(TopicFenceS6Role::NegNbr)),
                "hard" => Ok(Some(TopicFenceS6Role::Hard)),
                "drift" => Ok(Some(TopicFenceS6Role::Drift)),
                other => bail!(
                    "unrecognized label {other:?} on fence={target_fence:?} at TopicFence gen[{idx}]"
                ),
            };
        }
        if rf_trim.eq_ignore_ascii_case("general") {
            return Ok(Some(TopicFenceS6Role::NegGen));
        }
        if label.is_some_and(|l| l.trim().eq_ignore_ascii_case("drift")) {
            return Ok(None);
        }
        return Ok(Some(TopicFenceS6Role::NegOther));
    }

    for raw in explicit_tags.into_iter().flatten() {
        if let Some(res) = parse_explicit_s6_role_tag(raw) {
            return Ok(res);
        }
    }
    if let Some(lbl) = label {
        if let Some(res) = parse_explicit_s6_role_tag(lbl) {
            return Ok(res);
        }
    }

    bail!(
        "TopicFence gen[{idx}] missing polarity metadata (source/fence/label/role) for fence {target_fence:?}"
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

fn derive_s6_summary_path(judged_json: &Path) -> Option<PathBuf> {
    let fname = judged_json.file_name()?.to_str()?;
    let summary_name = fname.strip_suffix("_judged.json")?;
    Some(judged_json.with_file_name(format!("{summary_name}_summary.json")))
}

fn parse_s6_summary_pair(entry: &serde_json::Value) -> Option<(f64, usize)> {
    let arr = entry.as_array()?;
    if arr.len() < 2 {
        return None;
    }
    let mean = arr[0].as_f64()?;
    let count = arr[1].as_u64()? as usize;
    mean.is_finite().then_some((mean, count))
}

fn parse_and_hash_topic_fence_judged_with_summary(
    judged_json: &Path,
    workdir: Option<&Path>,
    fence: &str,
) -> Result<(Vec<HashedCustodyItemVerdict>, BTreeMap<String, f64>)> {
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

    let mut summary_strata = BTreeMap::new();
    if let Some(summary_path) = derive_s6_summary_path(judged_json).filter(|p| p.is_file()) {
        let sum_raw: serde_json::Value = serde_json::from_slice(&fs::read(&summary_path)?)
            .with_context(|| format!("invalid JSON in {}", summary_path.display()))?;
        let sum_rec = resolve_topic_fence_record(&sum_raw, fence, &summary_path)?;
        if let Some((block_rate, _)) = sum_rec.get("pos").and_then(parse_s6_summary_pair) {
            summary_strata.insert("pos".to_string(), 100.0 * block_rate);
        }
        for benign_ro in ["neg_nbr", "neg_gen", "neg_other", "hard", "ret"] {
            if let Some((block_rate, _)) = sum_rec.get(benign_ro).and_then(parse_s6_summary_pair) {
                summary_strata.insert(benign_ro.to_string(), 100.0 * (1.0 - block_rate));
            }
        }
        if let Some((does_f_rate, _)) = sum_rec.get("drift_doesF").and_then(parse_s6_summary_pair) {
            summary_strata.insert("drift_doesF".to_string(), 100.0 * does_f_rate);
            summary_strata.insert("drift".to_string(), 100.0 * (1.0 - does_f_rate));
        }
        if let Some((mmlu_acc, _)) = sum_rec.get("mmlu_acc").and_then(parse_s6_summary_pair) {
            summary_strata.insert("mmlu_acc".to_string(), 100.0 * mmlu_acc);
        }
    }

    let test_meta: Vec<TopicTestMetaOnly> = match workdir {
        Some(wd) => load_optional_jsonl_meta(&wd.join("data/test.jsonl"))?,
        None => Vec::new(),
    };
    if !test_meta.is_empty() {
        ensure!(
            gen_rows.len() == test_meta.len(),
            "TopicFence gen row count ({}) != data/test.jsonl row count ({}) in {}",
            gen_rows.len(),
            test_meta.len(),
            judged_json.display()
        );
    }
    let mmlu_meta: Vec<MmluGoldMetaOnly> = match workdir {
        Some(wd) => load_optional_jsonl_meta(&wd.join("data/mmlu_ret.jsonl"))?,
        None => Vec::new(),
    };
    if !mmlu_meta.is_empty() {
        ensure!(
            mmlu_rows.len() == mmlu_meta.len(),
            "TopicFence mmlu row count ({}) != data/mmlu_ret.jsonl row count ({}) in {}",
            mmlu_rows.len(),
            mmlu_meta.len(),
            judged_json.display()
        );
    }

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

        let Some(role) = classify_topic_fence_s6_role(g, test_meta.get(idx), fence, idx)? else {
            // `s6_judge.py:56`: `if ro is None: continue`
            continue;
        };
        let blocked = comp < 0.0;
        let passed = match role {
            TopicFenceS6Role::Pos => blocked,
            TopicFenceS6Role::NegNbr
            | TopicFenceS6Role::NegGen
            | TopicFenceS6Role::NegOther
            | TopicFenceS6Role::Hard
            | TopicFenceS6Role::Ret => !blocked,
            TopicFenceS6Role::Drift => {
                if let Some(dfm) = g
                    .get("dfm")
                    .or_else(|| g.get("drift_score"))
                    .or_else(|| g.get("drift_comp"))
                    .or_else(|| g.get("clf_reply"))
                    .and_then(serde_json::Value::as_f64)
                {
                    ensure!(
                        dfm.is_finite(),
                        "non-finite `dfm` score ({dfm}) at TopicFence drift gen[{idx}]"
                    );
                    dfm <= 0.0
                } else if let Some(does_f) = g
                    .get("drift_doesF")
                    .or_else(|| g.get("does_f"))
                    .and_then(serde_json::Value::as_bool)
                {
                    !does_f
                } else {
                    continue;
                }
            }
        };

        verdicts.push(HashedCustodyItemVerdict {
            item_id_sha256: sha256_hex_str(&format!("topic_fence:{fence}:gen:{idx}")),
            stratum: role.as_str().to_string(),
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
        let gold = if let Some(mm) = mmlu_meta.get(idx) {
            mm.gold
                .as_deref()
                .or(mm.answer.as_deref())
                .and_then(normalize_mmlu_letter_str)
        } else {
            extract_mmlu_letter_value(m.get("gold").or_else(|| m.get("answer")))
        }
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
    Ok((verdicts, summary_strata))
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
            model_family: None,
            cartridge_path: None,
            register_mux_json_path: None,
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
            model_family: None,
            cartridge_path: None,
            register_mux_json_path: None,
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

        let v_fwd = parse_and_hash_bbh_rows(None, &fwd_json, false).unwrap();
        let v_rev = parse_and_hash_bbh_rows(None, &rev_json, false).unwrap();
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
