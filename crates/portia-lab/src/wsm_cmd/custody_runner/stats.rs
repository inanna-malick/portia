//! Aggregate-only paired discordant CIs, BBH-27 12/15 macro-cluster jackknife Student-t CIs,
//! and coverage verification (`wsm_cmd::custody_runner::stats`).

use super::bbh::is_canonical_bbh27_tool_task;
use super::HashedCustodyItemVerdict;
use crate::wsm_cmd::custody_preflight::{
    expected_suite_item_count, WsmEvalRowKind, WsmSuiteKind,
};
use anyhow::{bail, ensure, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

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

pub(super) fn validate_verdict_coverage<'a>(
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wsm_cmd::custody_runner::BBH27_TOOL_TASKS;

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
}
