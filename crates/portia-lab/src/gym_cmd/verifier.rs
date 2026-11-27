//! Separate-container `/tests/test.sh` + `grader.py` runner and fail-closed `reward.json` /
//! `reward.txt` parser (`ADR-04`).

use super::error::{GymError, GymVerifierError};
use super::manifest::{
    compute_base_image_sha16, compute_tests_dir_sha16, format_cached_verifier_image_tag,
    parse_synthesized_verifier_image_digests, resolve_deepswe_task_tests_dir, DeepSweTaskSpec,
    HeldOutVerifierSpec,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tokio::process::Command;

static VERIFIER_RUN_SEQ: AtomicU64 = AtomicU64::new(1);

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

/// Failed or non-passing test case extracted from a `DeepSWE` `ctrf.json` report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CtrfFailedTest {
    pub name: String,
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

/// Extract non-passing (`status != "passed"`) test entries from a `ctrf.json` artifact.
pub fn extract_ctrf_failed_tests(ctrf_json: &str) -> Result<Vec<CtrfFailedTest>, GymVerifierError> {
    let trimmed = ctrf_json.trim();
    if trimmed.is_empty() {
        return Err(GymVerifierError::MalformedReward {
            task_id: "<ctrf>".to_string(),
            detail: "ctrf.json is empty (0 bytes)".to_string(),
        });
    }
    let root: serde_json::Value =
        serde_json::from_str(trimmed).map_err(|err| GymVerifierError::MalformedReward {
            task_id: "<ctrf>".to_string(),
            detail: format!("invalid ctrf.json: {err}"),
        })?;
    let tests_arr = root
        .get("results")
        .and_then(|r| r.get("tests"))
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| GymVerifierError::MalformedReward {
            task_id: "<ctrf>".to_string(),
            detail: "ctrf.json missing `results.tests` array".to_string(),
        })?;

    let mut failed = Vec::new();
    for item in tests_arr {
        let name = item
            .get("name")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("<unnamed>")
            .to_string();
        let status = item
            .get("status")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("other")
            .to_string();
        if status != "passed" {
            let message = item
                .get("message")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned);
            failed.push(CtrfFailedTest {
                name,
                status,
                message,
            });
        }
    }
    Ok(failed)
}

fn is_truthy_apply_failed(val: &serde_json::Value) -> bool {
    match val {
        serde_json::Value::Bool(b) => *b,
        serde_json::Value::Number(n) => n
            .as_i64()
            .map_or_else(|| n.as_f64().is_some_and(|f| f != 0.0), |i| i != 0),
        serde_json::Value::String(s) => matches!(s.trim(), "1" | "true" | "TRUE"),
        _ => false,
    }
}

fn classify_unit_reward(
    task_id: &str,
    reward: f64,
    stderr_tail: &str,
) -> Result<(GymVerifierVerdict, f64), GymVerifierError> {
    if !reward.is_finite() {
        return Err(GymVerifierError::MalformedReward {
            task_id: task_id.to_string(),
            detail: format!("non-finite reward scalar {reward}"),
        });
    }
    if reward < 0.0 {
        return Err(GymVerifierError::CrashSentinel {
            task_id: task_id.to_string(),
            stderr_preview: stderr_tail.to_string(),
        });
    }
    if reward > 1.0 + 1e-9 {
        return Err(GymVerifierError::MalformedReward {
            task_id: task_id.to_string(),
            detail: format!("reward {reward} exceeds upper bound 1.0"),
        });
    }
    if (reward - 1.0).abs() <= 1e-9 {
        Ok((GymVerifierVerdict::Passed, 1.0))
    } else {
        Ok((GymVerifierVerdict::Failed, reward.max(0.0)))
    }
}

/// Parse `reward.json` or `reward.txt` strictly, failing closed with [`GymVerifierError::CrashSentinel`]
/// when `reward < 0.0` (`reward = -1`).
pub fn parse_verifier_reward_strict(
    task_id: &str,
    reward_json: Option<&str>,
    reward_txt: Option<&str>,
    stderr_tail: &str,
) -> Result<(GymVerifierVerdict, f64), GymVerifierError> {
    if let Some(raw_txt) = reward_txt {
        let trimmed = raw_txt.trim();
        if !trimmed.is_empty() {
            let first_line = trimmed
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty())
                .unwrap_or("");
            let parsed_txt: f64 =
                first_line
                    .parse()
                    .map_err(|err| GymVerifierError::MalformedReward {
                        task_id: task_id.to_string(),
                        detail: format!("invalid reward.txt {trimmed:?}: {err}"),
                    })?;
            if !parsed_txt.is_finite() {
                return Err(GymVerifierError::MalformedReward {
                    task_id: task_id.to_string(),
                    detail: format!("non-finite reward.txt {trimmed:?}"),
                });
            }
            if parsed_txt < 0.0 {
                return Err(GymVerifierError::CrashSentinel {
                    task_id: task_id.to_string(),
                    stderr_preview: stderr_tail.to_string(),
                });
            }
            if reward_json.is_none() {
                return classify_unit_reward(task_id, parsed_txt, stderr_tail);
            }
        } else if reward_json.is_none() {
            return Err(GymVerifierError::MalformedReward {
                task_id: task_id.to_string(),
                detail: "reward.txt is empty (0 bytes)".to_string(),
            });
        }
    }

    let Some(raw_json) = reward_json else {
        return Err(GymVerifierError::MalformedReward {
            task_id: task_id.to_string(),
            detail: "missing both reward.json and reward.txt".to_string(),
        });
    };

    let trimmed_json = raw_json.trim();
    if trimmed_json.is_empty() {
        return Err(GymVerifierError::MalformedReward {
            task_id: task_id.to_string(),
            detail: "reward.json is empty (0 bytes)".to_string(),
        });
    }

    let val: serde_json::Value =
        serde_json::from_str(trimmed_json).map_err(|err| GymVerifierError::MalformedReward {
            task_id: task_id.to_string(),
            detail: format!("invalid JSON in reward.json: {err}"),
        })?;
    let Some(obj) = val.as_object() else {
        return Err(GymVerifierError::MalformedReward {
            task_id: task_id.to_string(),
            detail: "reward.json root value must be a JSON object".to_string(),
        });
    };
    let Some(reward_val) = obj.get("reward").and_then(serde_json::Value::as_f64) else {
        return Err(GymVerifierError::MalformedReward {
            task_id: task_id.to_string(),
            detail: "reward.json missing numeric `reward` field".to_string(),
        });
    };

    if reward_val < 0.0 {
        return Err(GymVerifierError::CrashSentinel {
            task_id: task_id.to_string(),
            stderr_preview: stderr_tail.to_string(),
        });
    }

    let apply_failed = obj
        .get("apply_failed")
        .is_some_and(is_truthy_apply_failed);
    if apply_failed {
        if reward_val > 0.0 {
            return Err(GymVerifierError::MalformedReward {
                task_id: task_id.to_string(),
                detail: format!(
                    "contradictory reward.json: apply_failed=true with positive reward={reward_val}"
                ),
            });
        }
        return Ok((GymVerifierVerdict::Failed, 0.0));
    }

    classify_unit_reward(task_id, reward_val, stderr_tail)
}

fn tail_chars(text: &str, max_chars: usize) -> String {
    let total = text.chars().count();
    if total <= max_chars {
        return text.to_string();
    }
    text.chars().skip(total - max_chars).collect()
}

/// Compute the canonical verifier image cache tag binding `task_id`, `base_task_image`, and the
/// recursive content digest of `tests_dir` so changing either `tests/` or `base_task_image`
/// invalidates stale cached verifier images.
pub fn verifier_image_cache_tag_for_tests_dir(
    task_id: &str,
    base_task_image: &str,
    tests_dir: &Path,
) -> Result<String, GymVerifierError> {
    if base_task_image.trim().is_empty() {
        return Err(GymVerifierError::ContainerExec {
            task_id: task_id.to_string(),
            detail: "base_task_image must not be empty when synthesizing verifier cache tag"
                .to_string(),
        });
    }
    let sha16 =
        compute_tests_dir_sha16(tests_dir).map_err(|err| GymVerifierError::ContainerExec {
            task_id: task_id.to_string(),
            detail: err.to_string(),
        })?;
    Ok(format_cached_verifier_image_tag(
        task_id,
        base_task_image,
        &sha16,
    ))
}

fn verify_resolved_tests_dir_matches_spec(
    task_id: &str,
    base_task_image: &str,
    expected_tests_sha16: Option<&str>,
    verifier_image: Option<&str>,
    candidate_tests: &Path,
) -> Result<String, GymVerifierError> {
    let actual_sha16 = compute_tests_dir_sha16(candidate_tests).map_err(|err| {
        GymVerifierError::ContainerExec {
            task_id: task_id.to_string(),
            detail: err.to_string(),
        }
    })?;

    let parsed_tag =
        verifier_image.and_then(|img| parse_synthesized_verifier_image_digests(task_id, img));

    if let Some((_, Some(ref tag_base_sha16))) = parsed_tag {
        let actual_base_sha16 = compute_base_image_sha16(base_task_image);
        if !actual_base_sha16.eq_ignore_ascii_case(tag_base_sha16) {
            return Err(GymVerifierError::ContainerExec {
                task_id: task_id.to_string(),
                detail: format!(
                    "verifier_image {verifier_image:?} base-image digest {tag_base_sha16:?} does not match base_task_image {base_task_image:?} ({actual_base_sha16:?})"
                ),
            });
        }
    }

    let eff_expected = expected_tests_sha16
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| parsed_tag.as_ref().map(|(t, _)| t.as_str()));

    if let Some(expected) = eff_expected {
        if !actual_sha16.eq_ignore_ascii_case(expected) {
            return Err(GymVerifierError::ContainerExec {
                task_id: task_id.to_string(),
                detail: format!(
                    "resolved tests directory {} digest mismatch: expected tests_dir_sha16={expected:?}, got {actual_sha16:?}",
                    candidate_tests.display()
                ),
            });
        }
    }
    Ok(actual_sha16)
}

/// Build (if not already present locally) the cached verifier image
/// `portia-deepswe-verifier:<task_id>-<tests_sha16>-<base_sha16>` (`0` `docker rmi`, `ADR-04`).
pub async fn ensure_cached_verifier_image(
    task_id: &str,
    task_image: &str,
    tests_dir: &Path,
) -> Result<String, GymVerifierError> {
    let image_tag = verifier_image_cache_tag_for_tests_dir(task_id, task_image, tests_dir)?;

    let inspect = Command::new("docker")
        .args(["image", "inspect", &image_tag])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .await
        .map_err(|err| GymVerifierError::ContainerExec {
            task_id: task_id.to_string(),
            detail: format!("`docker image inspect` failed: {err}"),
        })?;

    if inspect.success() {
        return Ok(image_tag);
    }

    let dockerfile_path = tests_dir.join("Dockerfile");
    let build_out = if dockerfile_path.is_file() {
        Command::new("docker")
            .args([
                "build",
                "-t",
                &image_tag,
                "-f",
                &dockerfile_path.display().to_string(),
                &tests_dir.display().to_string(),
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .await
    } else {
        let synthetic_df = format!(
            "FROM {task_image}\nCOPY . /tests/\nRUN chmod +x /tests/test.sh\n"
        );
        let mut child = Command::new("docker")
            .args([
                "build",
                "-t",
                &image_tag,
                "-f",
                "-",
                &tests_dir.display().to_string(),
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|err| GymVerifierError::ContainerExec {
                task_id: task_id.to_string(),
                detail: format!("failed spawning `docker build`: {err}"),
            })?;
        if let Some(mut stdin) = child.stdin.take() {
            use tokio::io::AsyncWriteExt;
            let _ = stdin.write_all(synthetic_df.as_bytes()).await;
        }
        child.wait_with_output().await
    }
    .map_err(|err| GymVerifierError::ContainerExec {
        task_id: task_id.to_string(),
        detail: format!("`docker build` I/O error: {err}"),
    })?;

    if !build_out.status.success() {
        let stderr_txt = String::from_utf8_lossy(&build_out.stderr);
        return Err(GymVerifierError::ContainerExec {
            task_id: task_id.to_string(),
            detail: format!(
                "`docker build -t {image_tag}` failed ({:?}): {}",
                build_out.status.code(),
                tail_chars(&stderr_txt, 2048)
            ),
        });
    }

    Ok(image_tag)
}

const VERIFIER_CONTAINER_RM_TIMEOUT: Duration = Duration::from_secs(30);

struct VerifierContainerDropGuard {
    container_name: String,
    disarmed: bool,
}

impl VerifierContainerDropGuard {
    fn new(container_name: String) -> Self {
        Self {
            container_name,
            disarmed: false,
        }
    }

    async fn disarm_and_remove(&mut self) {
        self.disarmed = true;
        let _ = tokio::time::timeout(
            VERIFIER_CONTAINER_RM_TIMEOUT,
            Command::new("docker")
                .args(["rm", "-f", "-v", &self.container_name])
                .kill_on_drop(true)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status(),
        )
        .await;
    }
}

impl Drop for VerifierContainerDropGuard {
    fn drop(&mut self) {
        if !self.disarmed && !self.container_name.trim().is_empty() {
            let cid = self.container_name.clone();
            let handle = std::thread::spawn(move || {
                let _ = std::process::Command::new("docker")
                    .args(["rm", "-f", "-v", &cid])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            });
            let _ = handle.join();
        }
    }
}

/// Resolve the effective `DeepSWE` checkout/tasks directory from `--deepswe-tasks-dir` (when
/// provided) or `PORTIA_DEEPSWE_TASKS_DIR`.
#[must_use]
pub fn resolve_effective_deepswe_tasks_dir(deepswe_tasks_dir: Option<&Path>) -> Option<PathBuf> {
    if let Some(explicit) = deepswe_tasks_dir.filter(|p| !p.as_os_str().is_empty()) {
        return Some(explicit.to_path_buf());
    }
    let raw = std::env::var("PORTIA_DEEPSWE_TASKS_DIR").ok()?;
    let trimmed = raw.trim();
    (!trimmed.is_empty()).then(|| PathBuf::from(trimmed))
}

async fn docker_image_exists_locally(image_ref: &str) -> Result<bool, String> {
    let out = Command::new("docker")
        .args(["image", "inspect", image_ref])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .await
        .map_err(|err| format!("failed invoking `docker image inspect {image_ref}`: {err}"))?;
    Ok(out.status.success())
}

/// Episode-0 fail-closed container & verifier preflight (`ADR-04`):
/// for every selected task, verify `docker image inspect <task_image>` succeeds AND ensure its
/// `verifier_image` either already exists locally OR builds right now via
/// [`ensure_cached_verifier_image`] from `--deepswe-tasks-dir` / `PORTIA_DEEPSWE_TASKS_DIR`.
pub async fn preflight_gym_containers(
    selected_tasks: &[DeepSweTaskSpec],
    deepswe_tasks_dir: Option<&Path>,
) -> Result<(), GymError> {
    let eff_tasks_dir = resolve_effective_deepswe_tasks_dir(deepswe_tasks_dir);
    let mut verified_images = BTreeSet::new();

    for task in selected_tasks {
        task.validate()?;

        let resolved_tests = eff_tasks_dir
            .as_deref()
            .and_then(|root| resolve_deepswe_task_tests_dir(root, &task.task_id));

        if let Some(ref tests_dir) = resolved_tests {
            let test_sh = tests_dir.join("test.sh");
            if !test_sh.is_file() {
                return Err(GymVerifierError::ContainerExec {
                    task_id: task.task_id.clone(),
                    detail: format!(
                        "Episode-0 preflight failed: missing verifier entrypoint {}",
                        test_sh.display()
                    ),
                }
                .into());
            }
            let verifier_spec = task.held_out_verifier_spec();
            verify_resolved_tests_dir_matches_spec(
                &task.task_id,
                &task.task_image,
                verifier_spec.tests_dir_sha16.as_deref(),
                task.verifier_image.as_deref(),
                tests_dir,
            )
            .map_err(|err| match err {
                GymVerifierError::ContainerExec { task_id, detail } => {
                    GymVerifierError::ContainerExec {
                        task_id,
                        detail: format!("Episode-0 preflight failed: {detail}"),
                    }
                }
                other => other,
            })?;
        } else {
            if let Some(explicit_dir) = deepswe_tasks_dir.filter(|p| !p.as_os_str().is_empty()) {
                return Err(GymVerifierError::ContainerExec {
                    task_id: task.task_id.clone(),
                    detail: format!(
                        "Episode-0 preflight failed: `--deepswe-tasks-dir {}` contains neither `{}/tests` nor `tasks/{}/tests`",
                        explicit_dir.display(),
                        task.task_id,
                        task.task_id
                    ),
                }
                .into());
            }
            if task
                .verifier_image
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .is_none()
            {
                return Err(GymVerifierError::ContainerExec {
                    task_id: task.task_id.clone(),
                    detail: format!(
                        "Episode-0 preflight failed: verifier_image is None for {:?} and neither `--deepswe-tasks-dir` nor `PORTIA_DEEPSWE_TASKS_DIR` resolved `{}/tests` (refusing to fall back to agent task_image {:?})",
                        task.task_id, task.task_id, task.task_image
                    ),
                }
                .into());
            }
        }

        if !verified_images.contains(&task.task_image) {
            match docker_image_exists_locally(&task.task_image).await {
                Ok(true) => {
                    verified_images.insert(task.task_image.clone());
                }
                Ok(false) => {
                    return Err(GymVerifierError::ContainerExec {
                        task_id: task.task_id.clone(),
                        detail: format!(
                            "Episode-0 preflight failed: task_image {:?} is not present locally (`docker image inspect` failed)",
                            task.task_image
                        ),
                    }
                    .into());
                }
                Err(detail) => {
                    return Err(GymVerifierError::ContainerExec {
                        task_id: task.task_id.clone(),
                        detail: format!("Episode-0 preflight failed: {detail}"),
                    }
                    .into());
                }
            }
        }

        let resolved_tests = eff_tasks_dir
            .as_deref()
            .and_then(|root| resolve_deepswe_task_tests_dir(root, &task.task_id));

        if let Some(tests_dir) = resolved_tests {
            let test_sh = tests_dir.join("test.sh");
            if !test_sh.is_file() {
                return Err(GymVerifierError::ContainerExec {
                    task_id: task.task_id.clone(),
                    detail: format!(
                        "Episode-0 preflight failed: missing verifier entrypoint {}",
                        test_sh.display()
                    ),
                }
                .into());
            }
            let built_tag =
                ensure_cached_verifier_image(&task.task_id, &task.task_image, &tests_dir).await?;
            verified_images.insert(built_tag);
            continue;
        }

        if let Some(explicit_dir) = deepswe_tasks_dir.filter(|p| !p.as_os_str().is_empty()) {
            return Err(GymVerifierError::ContainerExec {
                task_id: task.task_id.clone(),
                detail: format!(
                    "Episode-0 preflight failed: `--deepswe-tasks-dir {}` contains neither `{}/tests` nor `tasks/{}/tests`",
                    explicit_dir.display(),
                    task.task_id,
                    task.task_id
                ),
            }
            .into());
        }

        match task.verifier_image.as_deref() {
            Some(v_img) => {
                if !verified_images.contains(v_img) {
                    let exists = docker_image_exists_locally(v_img).await.map_err(|detail| {
                        GymVerifierError::ContainerExec {
                            task_id: task.task_id.clone(),
                            detail: format!("Episode-0 preflight failed: {detail}"),
                        }
                    })?;
                    if !exists {
                        return Err(GymVerifierError::ContainerExec {
                            task_id: task.task_id.clone(),
                            detail: format!(
                                "Episode-0 preflight failed: verifier_image {v_img:?} is missing locally and no DeepSWE `tests/` directory was resolved (pass `--deepswe-tasks-dir <PATH>` or set `PORTIA_DEEPSWE_TASKS_DIR`)"
                            ),
                        }
                        .into());
                    }
                    verified_images.insert(v_img.to_string());
                }
            }
            None => {
                return Err(GymVerifierError::ContainerExec {
                    task_id: task.task_id.clone(),
                    detail: format!(
                        "Episode-0 preflight failed: verifier_image is None for {:?} and neither `--deepswe-tasks-dir` nor `PORTIA_DEEPSWE_TASKS_DIR` resolved `{}/tests` (refusing to fall back to agent task_image {:?})",
                        task.task_id, task.task_id, task.task_image
                    ),
                }
                .into());
            }
        }
    }

    Ok(())
}

/// Mount `patch_path` into a fresh `--network none` verifier container, run `/tests/test.sh`,
/// parse `reward.json` / `reward.txt`, and remove the verifier container (`0` `docker rmi`).
pub async fn run_separate_verifier_container(
    task: &HeldOutVerifierSpec,
    patch_path: &Path,
) -> Result<GymVerifierReceipt, GymVerifierError> {
    run_separate_verifier_container_with_tasks_dir(task, patch_path, None).await
}

/// Variant of [`run_separate_verifier_container`] accepting an optional explicit
/// `--deepswe-tasks-dir` override (falling back to `PORTIA_DEEPSWE_TASKS_DIR`).
pub async fn run_separate_verifier_container_with_tasks_dir(
    task: &HeldOutVerifierSpec,
    patch_path: &Path,
    deepswe_tasks_dir: Option<&Path>,
) -> Result<GymVerifierReceipt, GymVerifierError> {
    if task.workdir != "/app" {
        return Err(GymVerifierError::ContainerExec {
            task_id: task.task_id.clone(),
            detail: format!("verifier requires workdir == \"/app\", got {:?}", task.workdir),
        });
    }

    let patch_meta =
        std::fs::metadata(patch_path).map_err(|err| GymVerifierError::ContainerExec {
            task_id: task.task_id.clone(),
            detail: format!(
                "missing submitted patch artifact {} (refusing to substitute empty patch): {err}",
                patch_path.display()
            ),
        })?;
    if !patch_meta.is_file() {
        return Err(GymVerifierError::ContainerExec {
            task_id: task.task_id.clone(),
            detail: format!(
                "submitted patch artifact {} is not a regular file (refusing to substitute empty patch)",
                patch_path.display()
            ),
        });
    }

    let resolved_tests_dir = resolve_effective_deepswe_tasks_dir(deepswe_tasks_dir)
        .and_then(|tasks_root| resolve_deepswe_task_tests_dir(&tasks_root, &task.task_id));

    let effective_image = if let Some(candidate_tests) = resolved_tests_dir {
        verify_resolved_tests_dir_matches_spec(
            &task.task_id,
            &task.base_task_image,
            task.tests_dir_sha16.as_deref(),
            task.verifier_image.as_deref(),
            &candidate_tests,
        )?;
        ensure_cached_verifier_image(&task.task_id, &task.base_task_image, &candidate_tests).await?
    } else {
        if let Some(explicit_dir) = deepswe_tasks_dir.filter(|p| !p.as_os_str().is_empty()) {
            return Err(GymVerifierError::ContainerExec {
                task_id: task.task_id.clone(),
                detail: format!(
                    "`--deepswe-tasks-dir {}` contains neither `{}/tests` nor `tasks/{}/tests`",
                    explicit_dir.display(),
                    task.task_id,
                    task.task_id
                ),
            });
        }
        match task
            .verifier_image
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(v_img) => {
                if let Some((tag_tests_sha16, tag_base_opt)) =
                    parse_synthesized_verifier_image_digests(&task.task_id, v_img)
                {
                    if let Some(expected_tests) = task
                        .tests_dir_sha16
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        if !tag_tests_sha16.eq_ignore_ascii_case(expected_tests) {
                            return Err(GymVerifierError::ContainerExec {
                                task_id: task.task_id.clone(),
                                detail: format!(
                                    "verifier_image {v_img:?} tests digest {tag_tests_sha16:?} does not match expected tests_dir_sha16={expected_tests:?}"
                                ),
                            });
                        }
                    }
                    if let Some(tag_base_sha16) = tag_base_opt {
                        let actual_base_sha16 = compute_base_image_sha16(&task.base_task_image);
                        if !actual_base_sha16.eq_ignore_ascii_case(&tag_base_sha16) {
                            return Err(GymVerifierError::ContainerExec {
                                task_id: task.task_id.clone(),
                                detail: format!(
                                    "verifier_image {v_img:?} base-image digest {tag_base_sha16:?} does not match base_task_image {:?} ({actual_base_sha16:?})",
                                    task.base_task_image
                                ),
                            });
                        }
                    }
                }
                v_img.to_owned()
            }
            None => {
                return Err(GymVerifierError::ContainerExec {
                    task_id: task.task_id.clone(),
                    detail: format!(
                        "verifier_image is None for {:?} and neither `--deepswe-tasks-dir` nor `PORTIA_DEEPSWE_TASKS_DIR` resolved `{}/tests` (refusing to fall back to agent base_task_image {:?})",
                        task.task_id, task.task_id, task.base_task_image
                    ),
                });
            }
        }
    };

    let staging = tempfile::tempdir().map_err(|err| GymVerifierError::ContainerExec {
        task_id: task.task_id.clone(),
        detail: format!("failed creating verifier staging tempdir: {err}"),
    })?;
    let artifacts_dir = staging.path().join("artifacts");
    let verifier_dir = staging.path().join("verifier");
    std::fs::create_dir_all(&artifacts_dir).map_err(|err| GymVerifierError::ContainerExec {
        task_id: task.task_id.clone(),
        detail: format!("create_dir_all(artifacts): {err}"),
    })?;
    std::fs::create_dir_all(&verifier_dir).map_err(|err| GymVerifierError::ContainerExec {
        task_id: task.task_id.clone(),
        detail: format!("create_dir_all(verifier): {err}"),
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(staging.path(), std::fs::Permissions::from_mode(0o755));
        let _ = std::fs::set_permissions(&artifacts_dir, std::fs::Permissions::from_mode(0o755));
    }

    let staged_patch = artifacts_dir.join("model.patch");
    std::fs::copy(patch_path, &staged_patch).map_err(|err| GymVerifierError::ContainerExec {
        task_id: task.task_id.clone(),
        detail: format!("failed staging {}: {err}", patch_path.display()),
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&staged_patch, std::fs::Permissions::from_mode(0o644));
    }

    let seq = VERIFIER_RUN_SEQ.fetch_add(1, Ordering::Relaxed);
    let sanitized_id: String = task
        .task_id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '-' })
        .take(36)
        .collect();
    let container_name = format!("portia-verifier-{sanitized_id}-{}-{seq}", std::process::id());
    let cpus_arg = task.cpus.max(1).to_string();
    let mem_arg = format!("{}m", task.memory_mb.max(256));
    let artifacts_mount = format!("{}:/logs/artifacts:ro", artifacts_dir.display());

    let started = Instant::now();
    let mut rm_guard = VerifierContainerDropGuard::new(container_name.clone());
    let run_fut = Command::new("docker")
        .args([
            "run",
            "--name",
            &container_name,
            "--network",
            "none",
            "--cpus",
            &cpus_arg,
            "--memory",
            &mem_arg,
            "-w",
            "/app",
            "-v",
            &artifacts_mount,
            &effective_image,
            "/bin/bash",
            "-c",
            "mkdir -p /logs/verifier && exec /bin/bash /tests/test.sh",
        ])
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output();

    let timeout_dur = Duration::from_secs(task.verifier_timeout_secs.max(1));
    let output_res = tokio::time::timeout(timeout_dur, run_fut).await;

    // Copy verifier artifacts (`reward.json`, `reward.txt`, `ctrf.json`) out of internal `/logs/verifier`
    // before removing the container so host `/tmp` never receives `root:root` nested directories!
    if matches!(output_res, Ok(Ok(_))) {
        for rel_artifact in ["reward.json", "reward.txt", "ctrf.json"] {
            let src_spec = format!("{container_name}:/logs/verifier/{rel_artifact}");
            let dst_path = verifier_dir.join(rel_artifact);
            let _ = tokio::time::timeout(
                Duration::from_secs(10),
                Command::new("docker")
                    .args(["cp", &src_spec, &dst_path.to_string_lossy()])
                    .kill_on_drop(true)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status(),
            )
            .await;
        }
    }

    // Always remove the verifier container (`0` `docker rmi`).
    rm_guard.disarm_and_remove().await;

    let out = match output_res {
        Ok(Ok(o)) => o,
        Ok(Err(err)) => {
            return Err(GymVerifierError::ContainerExec {
                task_id: task.task_id.clone(),
                detail: format!("`docker run` verifier failed: {err}"),
            });
        }
        Err(_) => {
            return Err(GymVerifierError::ContainerExec {
                task_id: task.task_id.clone(),
                detail: format!(
                    "verifier container timed out after {} s",
                    task.verifier_timeout_secs
                ),
            });
        }
    };

    let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let stdout_full = String::from_utf8_lossy(&out.stdout);
    let stderr_full = String::from_utf8_lossy(&out.stderr);
    let verifier_stdout_tail = tail_chars(&stdout_full, 4096);
    let mut verifier_stderr_tail = tail_chars(&stderr_full, 4096);

    let ctrf_path = verifier_dir.join("ctrf.json");
    if let Ok(raw_ctrf) = std::fs::read_to_string(&ctrf_path) {
        if let Ok(failed_tests) = extract_ctrf_failed_tests(&raw_ctrf) {
            if !failed_tests.is_empty() {
                let names: Vec<&str> = failed_tests.iter().take(16).map(|t| t.name.as_str()).collect();
                let summary = format!(
                    "\n[ctrf_failed_tests ({} total)]: {}",
                    failed_tests.len(),
                    names.join(", ")
                );
                verifier_stderr_tail.push_str(&summary);
            }
        }
    }

    let reward_json = std::fs::read_to_string(verifier_dir.join("reward.json")).ok();
    let reward_txt = std::fs::read_to_string(verifier_dir.join("reward.txt")).ok();

    let (verdict, reward) = parse_verifier_reward_strict(
        &task.task_id,
        reward_json.as_deref(),
        reward_txt.as_deref(),
        &verifier_stderr_tail,
    )?;

    Ok(GymVerifierReceipt {
        task_id: task.task_id.clone(),
        verdict,
        reward,
        exit_code: out.status.code(),
        duration_ms,
        verifier_stdout_tail,
        verifier_stderr_tail,
    })
}
