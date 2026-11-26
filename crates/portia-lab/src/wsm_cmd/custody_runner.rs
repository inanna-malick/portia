//! Sealed untouched WSM scorer subprocess runner & aggregate-only paired discordant reducer
//! (`wsm_cmd::custody_runner`, `Brick 2B6`).

use crate::wsm_cmd::custody_preflight::{CustodyPreflightReceipt, WsmEvalRowKind, WsmSuiteKind};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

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

/// Compute aggregate rates, exact coverage checks, and paired discordant CIs from hashed item verdicts.
pub fn reduce_paired_custody_aggregates(
    _suite: WsmSuiteKind,
    _row_kind: WsmEvalRowKind,
    _arm_slug: &str,
    _treatment_items: &[HashedCustodyItemVerdict],
    _controls_by_name: &BTreeMap<String, Vec<HashedCustodyItemVerdict>>,
    _elapsed_gpu_seconds: f64,
) -> Result<CustodyAggregateReport> {
    todo!("Brick 2B6: aggregate-only paired discordant reducer & BBH 27-task / 12-tool / 15-non-tool strata")
}

/// Execute an untouched WSM scorer or standalone grader inside its documented `cwd` after passing `preflight`.
pub fn run_sealed_wsm_custody_arm(
    _wsm_repo_dir: &Path,
    _preflight: &CustodyPreflightReceipt,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    todo!("Brick 2B6: sealed WSM subprocess execution & in-custody hashed item extraction")
}
