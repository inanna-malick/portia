//! Multi-arm `stock / sham / patch` A/B evaluation (`portia-lab gym --patch-eval-spec <SPEC.json>`, `D-09`).

use crate::gym_cmd::{
    run_gym_command, GymError, GymRunConfig, GymSuiteFilter, GymSweepReport,
};
use crate::lab_cli::write_json_atomic_persist;
use portia_compiler::model_identity::resolve_default_worker_python;
use portia_core::exo::D1ExperimentArm;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};

pub const GYM_PATCH_EVAL_SCHEMA_VERSION: &str = "portia-gym-patch-eval-v1";

/// Single arm inside a containerized `DeepSWE` [`GymPatchEvalSpec`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GymPatchEvalArmSpec {
    /// Arm display/file identifier (e.g. `"stock"`, `"sham_seed1"`, `"patch"`).
    pub name: String,
    /// Explicit closed-universe `D1` experiment arm (`stock | sham | patch | exomonad`).
    pub arm: D1ExperimentArm,
    /// Optional cartridge manifest JSON path (`None` = unpatched stock `Base W_0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cartridge: Option<PathBuf>,
}

/// Declarative multi-arm A/B evaluation manifest accepted by `portia-lab gym --patch-eval-spec`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GymPatchEvalSpec {
    #[serde(default = "default_spec_schema")]
    pub schema_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_json: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suite: Option<GymSuiteFilter>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub arms: Vec<GymPatchEvalArmSpec>,
}

fn default_spec_schema() -> String {
    GYM_PATCH_EVAL_SCHEMA_VERSION.to_string()
}

/// Summary row for a single evaluated arm in [`GymPatchEvalComparisonReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GymPatchEvalArmSummary {
    pub arm: String,
    pub canonical_bundle_arm: D1ExperimentArm,
    pub total_tasks: usize,
    pub passed_tasks: usize,
    pub pass_rate: f64,
    pub delta_vs_stock: f64,
    pub report: GymSweepReport,
}

/// Multi-arm `stock / sham / patch` comparison report emitted by [`run_gym_patch_eval_spec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GymPatchEvalComparisonReport {
    pub schema_version: String,
    pub model: String,
    pub suite: GymSuiteFilter,
    pub arms: Vec<GymPatchEvalArmSummary>,
    pub per_task_verdicts: BTreeMap<String, BTreeMap<String, bool>>,
}

/// Sanitize an arm display name into a filesystem-safe per-arm directory slug (`rejecting empty`,
/// `"."`, and `".."` names fail-closed).
pub fn sanitize_patch_eval_arm_dir_name(raw_name: &str) -> Result<String, GymError> {
    let trimmed = raw_name.trim();
    if trimmed.is_empty() || trimmed == "." || trimmed == ".." {
        return Err(GymError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("invalid patch-eval-spec arm name {raw_name:?}"),
        )));
    }
    let slug: String = trimmed
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if slug.is_empty() || slug == "." || slug == ".." {
        return Err(GymError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("invalid sanitized patch-eval-spec arm directory name for {raw_name:?}"),
        )));
    }
    Ok(slug)
}

fn namespace_optional_file_for_arm(path_opt: Option<&Path>, sanitized_arm: &str) -> Option<PathBuf> {
    path_opt.map(|p| {
        let parent = p
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let fname = p.file_name().unwrap_or_else(|| OsStr::new("artifact"));
        parent.join("arms").join(sanitized_arm).join(fname)
    })
}

fn namespace_optional_dir_for_arm(dir_opt: Option<&Path>, sanitized_arm: &str) -> Option<PathBuf> {
    dir_opt.map(|d| d.join("arms").join(sanitized_arm))
}

/// Build an isolated per-arm [`GymRunConfig`] placing `out_json` at
/// `<parent>/arms/<sanitized_arm_name>/report.json` (isolating `gym_patches/<task_id>/model.patch`
/// and `vcs_replay.jj.tar.gz`) and namespacing optional trace/bundle outputs per arm.
pub fn derive_patch_eval_arm_config(
    base_cfg: &GymRunConfig,
    arm_spec: &GymPatchEvalArmSpec,
    eff_model: &str,
    eff_suite: &GymSuiteFilter,
    eff_manifest: Option<&Path>,
) -> Result<GymRunConfig, GymError> {
    let sanitized = sanitize_patch_eval_arm_dir_name(&arm_spec.name)?;
    let mut arm_cfg = base_cfg.clone();
    arm_cfg.model = eff_model.to_string();
    arm_cfg.suite = eff_suite.clone();
    arm_cfg.manifest_json = eff_manifest.map(Path::to_path_buf);
    arm_cfg.cartridge.clone_from(&arm_spec.cartridge);
    arm_cfg.arm = arm_spec.arm;

    if let Some(ref root_out) = base_cfg.out_json {
        let parent = root_out
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        arm_cfg.out_json = Some(parent.join("arms").join(&sanitized).join("report.json"));
    }
    arm_cfg.turns_stream_jsonl =
        namespace_optional_file_for_arm(base_cfg.turns_stream_jsonl.as_deref(), &sanitized);
    arm_cfg.sqlite_trace_db =
        namespace_optional_file_for_arm(base_cfg.sqlite_trace_db.as_deref(), &sanitized);
    arm_cfg.failures_jsonl =
        namespace_optional_file_for_arm(base_cfg.failures_jsonl.as_deref(), &sanitized);
    arm_cfg.trace_jsonl =
        namespace_optional_file_for_arm(base_cfg.trace_jsonl.as_deref(), &sanitized);
    arm_cfg.capture_bundle_dir =
        namespace_optional_dir_for_arm(base_cfg.capture_bundle_dir.as_deref(), &sanitized);
    arm_cfg.visit48_sidecar_dir =
        namespace_optional_dir_for_arm(base_cfg.visit48_sidecar_dir.as_deref(), &sanitized);
    if let Some(ref sweep) = base_cfg.sweep_id {
        let trimmed = sweep.trim();
        if !trimmed.is_empty() {
            arm_cfg.sweep_id = Some(format!("{trimmed}_{sanitized}"));
        }
    }
    Ok(arm_cfg)
}

/// Execute `portia-lab gym --patch-eval-spec <SPEC.json>`.
///
/// If `<SPEC.json>` is a prompt-level `inkling_lab` `PatchEvalSpecManifest` (contains `"prompts"` or
/// `"overlays"` without `"arms"`), delegates directly to `python -m inkling_lab eval-patch`;
/// otherwise runs each containerized `DeepSWE` arm through [`run_gym_command`] in its own isolated
/// `<parent>/arms/<sanitized_arm_name>/` artifact subdirectory and assembles a paired A/B comparison report.
pub fn run_gym_patch_eval_spec(
    spec_path: &Path,
    base_cfg: &GymRunConfig,
) -> Result<serde_json::Value, GymError> {
    let raw_txt = std::fs::read_to_string(spec_path)?;
    let raw_val: serde_json::Value = serde_json::from_str(&raw_txt)?;

    // Delegate prompt-level Ticket-2 `PatchEvalSpecManifest` JSONs cleanly to `python -m inkling_lab eval-patch`:
    if raw_val.get("arms").is_none()
        && (raw_val.get("overlays").is_some() || raw_val.get("prompts").is_some())
    {
        let scripts_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts");
        let py_bin = resolve_default_worker_python(Some(&scripts_dir.join("inkling_lab/__main__.py")));
        let out_dir = base_cfg
            .capture_bundle_dir
            .clone()
            .or_else(|| {
                base_cfg
                    .out_json
                    .as_deref()
                    .and_then(Path::parent)
                    .filter(|p| !p.as_os_str().is_empty())
                    .map(|p| p.join("patch_eval_bundle"))
            })
            .unwrap_or_else(|| std::env::temp_dir().join("portia_patch_eval_bundle"));
        std::fs::create_dir_all(&out_dir)?;

        let mut cmd = std::process::Command::new(&py_bin);
        cmd.current_dir(&scripts_dir).args([
            "-m",
            "inkling_lab",
            "eval-patch",
            "--spec",
            &spec_path.to_string_lossy(),
            "--out-dir",
            &out_dir.to_string_lossy(),
        ]);
        if let Some(ref url) = base_cfg.worker_url {
            if !url.trim().is_empty() {
                cmd.args(["--worker-url", url.trim()]);
            }
        }
        let output = cmd.output()?;
        if !output.status.success() {
            return Err(GymError::Io(std::io::Error::other(format!(
                "`python -m inkling_lab eval-patch` failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ))));
        }
        let parsed: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap_or_else(|_| {
            serde_json::json!({
                "status": "completed",
                "bundle_dir": out_dir,
                "stdout": String::from_utf8_lossy(&output.stdout).trim(),
            })
        });
        if let Some(ref out_p) = base_cfg.out_json {
            write_json_atomic_persist(out_p, &parsed)
                .map_err(|e| GymError::Io(std::io::Error::other(e.to_string())))?;
        }
        return Ok(parsed);
    }

    let spec: GymPatchEvalSpec = serde_json::from_value(raw_val)?;
    if spec.arms.is_empty() {
        return Err(GymError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "patch-eval-spec `arms` array must contain at least 1 arm",
        )));
    }

    let eff_model = spec.model.unwrap_or_else(|| base_cfg.model.clone());
    let eff_suite = spec.suite.unwrap_or_else(|| base_cfg.suite.clone());
    let eff_manifest = spec.manifest_json.or_else(|| base_cfg.manifest_json.clone());

    let mut seen_arm_dirs = BTreeSet::new();
    for arm_spec in &spec.arms {
        let slug = sanitize_patch_eval_arm_dir_name(&arm_spec.name)?;
        if !seen_arm_dirs.insert(slug.clone()) {
            return Err(GymError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "duplicate patch-eval-spec arm directory slug {slug:?} (from arm name {:?})",
                    arm_spec.name
                ),
            )));
        }
    }

    let mut raw_arm_reports: Vec<(GymPatchEvalArmSpec, GymSweepReport)> =
        Vec::with_capacity(spec.arms.len());
    let mut stock_rate_opt: Option<f64> = None;
    let mut per_task_verdicts: BTreeMap<String, BTreeMap<String, bool>> = BTreeMap::new();

    for arm_spec in spec.arms {
        let arm_cfg = derive_patch_eval_arm_config(
            base_cfg,
            &arm_spec,
            &eff_model,
            &eff_suite,
            eff_manifest.as_deref(),
        )?;

        let rep = run_gym_command(&arm_cfg)?;
        if arm_spec.arm == D1ExperimentArm::Stock && stock_rate_opt.is_none() {
            stock_rate_opt = Some(rep.pass_rate);
        }
        for ep in &rep.episodes {
            let passed = ep
                .verifier_receipt
                .as_ref()
                .is_some_and(|vr| vr.verdict == crate::gym_cmd::GymVerifierVerdict::Passed);
            per_task_verdicts
                .entry(ep.task_id.clone())
                .or_default()
                .insert(arm_spec.name.clone(), passed);
        }
        raw_arm_reports.push((arm_spec, rep));
    }

    let baseline_rate = stock_rate_opt
        .or_else(|| raw_arm_reports.first().map(|(_, r)| r.pass_rate))
        .unwrap_or(0.0);

    let arm_summaries = raw_arm_reports
        .into_iter()
        .map(|(arm_spec, rep)| GymPatchEvalArmSummary {
            arm: arm_spec.name,
            canonical_bundle_arm: arm_spec.arm,
            total_tasks: rep.total_tasks,
            passed_tasks: rep.passed_tasks,
            pass_rate: rep.pass_rate,
            delta_vs_stock: rep.pass_rate - baseline_rate,
            report: rep,
        })
        .collect();

    let comp = GymPatchEvalComparisonReport {
        schema_version: GYM_PATCH_EVAL_SCHEMA_VERSION.to_string(),
        model: eff_model,
        suite: eff_suite,
        arms: arm_summaries,
        per_task_verdicts,
    };
    let val = serde_json::to_value(&comp)?;
    if let Some(ref out_p) = base_cfg.out_json {
        write_json_atomic_persist(out_p, &comp)
            .map_err(|e| GymError::Io(std::io::Error::other(e.to_string())))?;
    }
    Ok(val)
}
