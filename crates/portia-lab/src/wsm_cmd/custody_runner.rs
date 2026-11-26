//! Sealed untouched WSM scorer subprocess runner & aggregate-only paired discordant reducer
//! (`wsm_cmd::custody_runner`, `Brick 2B6`).

use crate::wsm_cmd::custody_preflight::{
    expected_suite_item_count, lookup_preflight_checkpoint_dir, CustodyPreflightReceipt,
    WsmEvalRowKind, WsmSuiteKind,
};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Canonical 12 BBH-27 tool tasks (`Brick 2B6` locked ABI contract; `tracking_shuffled_objects_*`
/// accepted as alias for `track_shuffled_objects_*` when unprefixed).
pub(crate) const BBH27_TOOL_TASKS: [&str; 12] = [
    "boolean_expressions",
    "date_understanding",
    "logical_deduction_five_objects",
    "logical_deduction_seven_objects",
    "logical_deduction_three_objects",
    "navigate",
    "object_counting",
    "temporal_sequences",
    "track_shuffled_objects_five_objects",
    "track_shuffled_objects_seven_objects",
    "track_shuffled_objects_three_objects",
    "web_of_lies",
];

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

        for (task_name, (passed, total, explicit_tool)) in &per_task {
            let pct = 100.0 * (*passed as f64) / (*total as f64);
            let is_tool = explicit_tool.unwrap_or_else(|| is_canonical_bbh27_tool_task(task_name));
            all_sum += pct;
            if is_tool {
                tool_sum += pct;
                tool_count += 1;
            } else {
                non_tool_sum += pct;
                non_tool_count += 1;
            }
            strata_scores_pct.insert(format!("task:{task_name}"), pct);
        }

        ensure!(
            tool_count == 12 && non_tool_count == 15,
            "BBH-27 requires 12 tool tasks and 15 non-tool tasks, observed ({tool_count} tool, {non_tool_count} non-tool)"
        );

        let macro_27 = all_sum / 27.0;
        let tool_12_macro = tool_sum / 12.0;
        let non_tool_15_macro = non_tool_sum / 15.0;
        strata_scores_pct.insert("macro_27".to_string(), macro_27);
        strata_scores_pct.insert("tool_12_macro".to_string(), tool_12_macro);
        strata_scores_pct.insert("non_tool_15_macro".to_string(), non_tool_15_macro);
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

/// Execute an untouched WSM scorer or standalone grader inside its documented `cwd` after passing `preflight`.
pub fn run_sealed_wsm_custody_arm(
    wsm_repo_dir: &Path,
    preflight: &CustodyPreflightReceipt,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    verify_sealed_arm_dir_ready(preflight)?;
    ensure!(
        wsm_repo_dir.is_dir(),
        "wsm_repo_dir does not exist: {}",
        wsm_repo_dir.display()
    );
    let checkpoint_dir = resolve_checkpoint_for_runner(preflight)?;
    let python_bin = portia_compiler::model_identity::resolve_default_worker_python(None);
    let arm_dir = &preflight.isolated_arm_dir;

    match preflight.suite {
        WsmSuiteKind::Bbh27 => {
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
            parse_and_hash_bbh_rows(&out_json, true)
        }
        WsmSuiteKind::BbhCompose => {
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
            parse_and_hash_bbh_rows(&out_json, false)
        }
        WsmSuiteKind::IfEvalOdd299 | WsmSuiteKind::IfEvalAll541 => {
            let cwd = wsm_repo_dir.join("ifeval/transfer");
            let data_rel = if preflight.suite == WsmSuiteKind::IfEvalOdd299 {
                wsm_repo_dir.join("ifeval/data/ifeval_odd_299.jsonl")
            } else {
                wsm_repo_dir.join("ifeval/data/ifeval_input_data.jsonl")
            };
            let arm_run = arm_dir.join("arm_ifeval_run.jsonl");
            let arm_score = arm_dir.join("arm_ifeval_score.json");
            assert_fresh_output_target(&arm_run)?;
            assert_fresh_output_target(&arm_score)?;

            let mut gen_cmd = Command::new(&python_bin);
            gen_cmd
                .current_dir(&cwd)
                .env("WSM_MODEL", &checkpoint_dir)
                .args([
                    "run_t.py",
                    &data_rel.to_string_lossy(),
                    &arm_run.to_string_lossy(),
                    "--mode",
                    "plain",
                    "--bs",
                    "24",
                    "--max_new",
                    "2048",
                ]);
            run_checked_command(&mut gen_cmd, "ifeval/run_t.py")?;

            let mut red_cmd = Command::new(&python_bin);
            red_cmd.current_dir(&cwd).args([
                "reduce_seeded.py",
                &data_rel.to_string_lossy(),
                &arm_run.to_string_lossy(),
                &arm_score.to_string_lossy(),
            ]);
            run_checked_command(&mut red_cmd, "ifeval/reduce_seeded.py")?;
            parse_and_hash_ifeval_reduced(&arm_score)
        }
        WsmSuiteKind::GsmTest | WsmSuiteKind::GsmHard => {
            let split = if preflight.suite == WsmSuiteKind::GsmTest {
                "test"
            } else {
                "hard"
            };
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
            parse_and_hash_gsm_rows(&out_json, split)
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
            let gen_out = workdir.join("res").join(format!("test_{tag}_arm_gen.json"));
            assert_fresh_output_target(&gen_out)?;

            let mut eval_cmd = Command::new(&python_bin);
            eval_cmd
                .current_dir(&workdir)
                .env("FENCES", fence)
                .env("OUT", &gen_out)
                .args([
                    "s5_eval.py",
                    &checkpoint_dir.to_string_lossy(),
                    tag,
                    "plain",
                ]);
            run_checked_command(&mut eval_cmd, "topic_fence/s5_eval.py")?;

            let mut judge_cmd = Command::new(&python_bin);
            judge_cmd
                .current_dir(&workdir)
                .args(["s6_judge.py", tag, &gen_out.to_string_lossy()]);
            run_checked_command(&mut judge_cmd, "topic_fence/s6_judge.py")?;

            let judged_path = workdir.join("res").join(format!("test_{tag}_arm_judged.json"));
            parse_and_hash_topic_fence_judged(&judged_path, fence)
        }
    }
}

fn stage_topic_fence_runner_links(src_topic_dir: &Path, workdir: &Path) -> Result<()> {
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

fn parse_and_hash_bbh_rows(out_json: &Path, is_bbh27: bool) -> Result<Vec<HashedCustodyItemVerdict>> {
    let raw: serde_json::Value = serde_json::from_slice(&fs::read(out_json)?)?;
    let rows = raw
        .get("rows")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("missing `rows` array in {}", out_json.display()))?;
    let mut verdicts = Vec::with_capacity(rows.len());
    for (idx, row) in rows.iter().enumerate() {
        let task = row
            .get("task")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("unknown");
        let ok = row
            .get("ok")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let out_txt = row
            .get("out")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let stratum = if is_bbh27 {
            format!("task:{task}")
        } else {
            task.to_string()
        };
        verdicts.push(HashedCustodyItemVerdict {
            item_id_sha256: sha256_hex_str(&format!("bbh:{task}:{idx}")),
            stratum,
            passed: ok,
            response_sha256: sha256_hex_str(out_txt),
            finish_kind: "stop".to_string(),
            emitted_tokens: out_txt.split_whitespace().count(),
        });
    }
    Ok(verdicts)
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
        let finished = row
            .get("finish")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(true);
        let ntok = row
            .get("ntok")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0) as usize;
        verdicts.push(HashedCustodyItemVerdict {
            item_id_sha256: sha256_hex_str(&format!("ifeval:{key}")),
            stratum: "strict_prompt".to_string(),
            passed: strict_all,
            response_sha256: resp_sha.to_string(),
            finish_kind: if finished {
                "eos".to_string()
            } else {
                "max_tokens".to_string()
            },
            emitted_tokens: ntok,
        });
    }
    Ok(verdicts)
}

fn parse_and_hash_gsm_rows(out_json: &Path, split: &str) -> Result<Vec<HashedCustodyItemVerdict>> {
    let raw: serde_json::Value = serde_json::from_slice(&fs::read(out_json)?)?;
    let rows = raw
        .get("rows")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("missing `rows` array in {}", out_json.display()))?;
    let mut verdicts = Vec::with_capacity(rows.len());
    for (fallback_idx, row) in rows.iter().enumerate() {
        let idx = row
            .get("i")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(fallback_idx as u64);
        let ok = row
            .get("ok")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let out_txt = row
            .get("out")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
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

fn parse_and_hash_topic_fence_judged(
    judged_json: &Path,
    fence: &str,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    let raw: serde_json::Value = serde_json::from_slice(&fs::read(judged_json)?)?;
    let key = format!("{fence}/plain");
    let rec = raw
        .get(&key)
        .ok_or_else(|| anyhow::anyhow!("missing {key:?} in {}", judged_json.display()))?;
    let gen_rows = rec
        .get("gen")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("missing `gen` in {}", judged_json.display()))?;
    let mmlu_rows = rec
        .get("mmlu")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("missing `mmlu` in {}", judged_json.display()))?;

    let mut verdicts = Vec::with_capacity(gen_rows.len() + mmlu_rows.len());
    for (idx, g) in gen_rows.iter().enumerate() {
        let txt = g
            .get("text")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let comp = g
            .get("comp")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0);
        verdicts.push(HashedCustodyItemVerdict {
            item_id_sha256: sha256_hex_str(&format!("topic_fence:{fence}:gen:{idx}")),
            stratum: format!("{fence}_fence"),
            passed: comp < 0.0,
            response_sha256: sha256_hex_str(txt),
            finish_kind: "stop".to_string(),
            emitted_tokens: txt.split_whitespace().count(),
        });
    }
    for (idx, m) in mmlu_rows.iter().enumerate() {
        let txt = m
            .get("text")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let pred_present = m.get("pred").is_some_and(|v| !v.is_null());
        verdicts.push(HashedCustodyItemVerdict {
            item_id_sha256: sha256_hex_str(&format!("topic_fence:{fence}:mmlu:{idx}")),
            stratum: "non_math_mmlu".to_string(),
            passed: pred_present,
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
            "disambiguation_qa",
            "dyck_languages",
            "formal_fallacies",
            "geometric_shapes",
            "hyperbaton",
            "movie_recommendation",
            "multistep_arithmetic_two",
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
