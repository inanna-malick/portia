//! Separate-container `/tests/test.sh` + `grader.py` runner and fail-closed `reward.json` /
//! `reward.txt` parser (`ADR-04`).

use super::error::GymVerifierError;
use super::manifest::DeepSweTaskSpec;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Strict binary/fractional verifier verdict (`reward == -1` crash sentinel is rejected as
/// [`GymVerifierError::CrashSentinel`], never silently coerced to `Failed`, `ADR-04`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GymVerifierVerdict {
    Passed,
    Failed,
}

/// Complete grading receipt from a separate verifier container run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GymVerifierReceipt {
    pub task_id: String,
    pub verdict: GymVerifierVerdict,
    pub reward: f64,
    pub exit_code: Option<i32>,
    pub duration_ms: u64,
    pub verifier_stdout_tail: String,
    pub verifier_stderr_tail: String,
}

/// Parse `reward.json` or `reward.txt` strictly, failing closed with [`GymVerifierError::CrashSentinel`]
/// when `reward < 0.0` (`reward = -1`).
pub fn parse_verifier_reward_strict(
    _task_id: &str,
    _reward_json: Option<&str>,
    _reward_txt: Option<&str>,
    _stderr_tail: &str,
) -> Result<(GymVerifierVerdict, f64), GymVerifierError> {
    todo!("@scaffold: Station 3")
}

/// Mount `patch_path` into a fresh `--network none` verifier container, run `/tests/test.sh`,
/// parse `reward.json` / `reward.txt`, and remove the verifier container (`0` `docker rmi`).
pub async fn run_separate_verifier_container(
    _task: &DeepSweTaskSpec,
    _patch_path: &Path,
) -> Result<GymVerifierReceipt, GymVerifierError> {
    todo!("@scaffold: Station 3")
}
