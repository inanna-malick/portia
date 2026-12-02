//! Multi-arm `stock / sham / patch` A/B evaluation (`portia-lab gym --patch-eval-spec <SPEC.json>`, `D-09`).

use crate::gym_cmd::{
    read_gym_tokenizer, run_gym_command_with_binding, GymError, GymRunConfig, GymSuiteFilter,
    GymSweepReport,
};
use crate::lab_cli::{episodes_jsonl_path_for_out_json, write_json_atomic_persist};
use portia_compiler::model_identity::{
    normalize_model_identifier, WorkerLaunchOptions,
};
use portia_core::exo::{CartridgeRequestSpec, D1ExperimentArm};
use portia_core::{ModelFamily, TmlReasoningEffort};
use portia_runtime::resolve_and_inspect_worker_cartridge;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};

pub const GYM_PATCH_EVAL_SCHEMA_VERSION: &str = "portia-gym-patch-eval-v1";
pub const PATCH_EVAL_ARM_BINDING_FILENAME: &str = "arm_run_binding.json";

/// A gym binding describes the mounted file or the stock model.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "StoredCartridge", into = "StoredCartridge")]
pub enum GymBoundCartridge {
    Stock,
    Manifest { path: PathBuf, sha256: String },
}

#[derive(Serialize, Deserialize)]
struct StoredCartridge {
    cartridge_spec: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cartridge_sha256: Option<String>,
}

impl GymBoundCartridge {
    pub(crate) fn sha256(&self) -> Option<&str> {
        match self {
            Self::Stock => None,
            Self::Manifest { sha256, .. } => Some(sha256),
        }
    }
}

impl TryFrom<StoredCartridge> for GymBoundCartridge {
    type Error = std::io::Error;

    fn try_from(stored: StoredCartridge) -> Result<Self, Self::Error> {
        let invalid = || std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid gym cartridge binding");
        match (stored.cartridge_spec.as_str(), stored.cartridge_sha256) {
            ("none", None) => Ok(Self::Stock),
            ("none" | "", _) | (_, None) => Err(invalid()),
            (path, Some(sha256)) if sha256.len() == 64 && sha256.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) => {
                Ok(Self::Manifest { path: path.into(), sha256 })
            }
            (_, Some(_)) => Err(invalid()),
        }
    }
}

impl From<GymBoundCartridge> for StoredCartridge {
    fn from(binding: GymBoundCartridge) -> Self {
        match binding {
            GymBoundCartridge::Stock => Self { cartridge_spec: "none".into(), cartridge_sha256: None },
            GymBoundCartridge::Manifest { path, sha256 } => Self {
                cartridge_spec: path.to_string_lossy().into_owned(), cartridge_sha256: Some(sha256)
            },
        }
    }
}

/// Effective configuration persisted alongside every gym ledger, including each named A/B arm.
/// Resume validates the binding before reading a completed result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchEvalArmBinding {
    pub model: String,
    pub checkpoint_revision: Option<String>,
    pub suite: GymSuiteFilter,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arm_name: Option<String>,
    pub canonical_bundle_arm: D1ExperimentArm,
    #[serde(flatten)]
    pub cartridge: GymBoundCartridge,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_sha256: Option<String>,
    pub seed: u64,
    pub effort: TmlReasoningEffort,
    #[serde(default)]
    pub wire_profile: portia_core::exo::ExoWireProfile,
    #[serde(default)]
    pub sampling: portia_core::ExoSamplingParams,
    #[serde(default)]
    pub thinking_budget_policy: portia_core::ThinkingBudgetPolicy,

    pub max_turns: u32,
    pub catastrophe_max_turns: u32,
    pub max_orient_thinking_tokens: usize,
    pub max_plan_gear_tokens: usize,
    pub max_tool_payload_tokens: usize,
    pub soft_fold_context_tokens: usize,
    pub hard_fold_context_tokens: usize,
    pub doorway_charter_max_tokens: usize,
    pub agent_timeout_secs_override: Option<u64>,
    pub mine_siblings_k: usize,
    pub tokenizer_sha256: Option<String>,
}

impl PatchEvalArmBinding {
    /// Resolve the same effective cartridge as worker startup, including environment and model defaults.
    /// A standalone report has no named A/B arm.
    pub fn from_config(cfg: &GymRunConfig, arm_name: Option<&str>) -> Result<Self, GymError> {
        let manifest_path = cfg.manifest_json.as_deref().ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "gym binding requires a task manifest",
            )
        })?;
        let manifest_sha256 = hex::encode(Sha256::digest(std::fs::read(manifest_path)?));
        Self::from_manifest_digest(cfg, arm_name, manifest_sha256)
    }

    pub(crate) fn from_manifest_digest(
        cfg: &GymRunConfig,
        arm_name: Option<&str>,
        manifest_sha256: String,
    ) -> Result<Self, GymError> {
        if let Some(name) = arm_name {
            sanitize_patch_eval_arm_dir_name(name)?;
        }
        let options = WorkerLaunchOptions {
            model_family: Some(ModelFamily::INKLING_2_MINI_ID.to_owned()),
            ..WorkerLaunchOptions::default()
        };
        let cartridge = resolve_and_inspect_worker_cartridge(
            &cfg.model,
            &cfg.cartridge,
            &options,
        )?;
        let checkpoint_revision = cartridge.provenance().checkpoint_revision.clone();
        let cartridge_spec = cartridge
            .report_cartridge_path()
            .unwrap_or_else(|| "none".to_owned());
        let tokenizer_sha256 = read_gym_tokenizer(&cfg.model, cfg.tokenizer_json.as_deref())?
            .map(|(_, bytes)| hex::encode(Sha256::digest(bytes)));
        let scheduler = cfg.scheduler_config();
        let profile = scheduler.resource_profile;
        Ok(Self {
            model: normalize_model_identifier(&cfg.model),
            checkpoint_revision,
            suite: cfg.suite.clone(),
            arm_name: arm_name.map(str::to_owned),
            canonical_bundle_arm: cfg.arm,
            cartridge: StoredCartridge { cartridge_spec, cartridge_sha256: cartridge.expected_sha256 }.try_into()?,
            manifest_sha256: Some(manifest_sha256),
            seed: cfg.seed,
            effort: cfg.effort,
            wire_profile: cfg.wire_profile,
            sampling: cfg.sampling.clone(),
            thinking_budget_policy: cfg.thinking_budget_policy,
            max_turns: scheduler.max_total_turns,
            catastrophe_max_turns: profile.breakpoints.catastrophe_max_turns,
            max_orient_thinking_tokens: profile.max_orient_thinking_tokens,
            max_plan_gear_tokens: profile.max_plan_gear_tokens,
            max_tool_payload_tokens: profile.max_tool_payload_tokens,
            soft_fold_context_tokens: scheduler.soft_fold_context_tokens,
            hard_fold_context_tokens: scheduler.hard_fold_context_tokens,
            doorway_charter_max_tokens: profile.doorway_charter_max_tokens,
            agent_timeout_secs_override: cfg.agent_timeout_secs_override,
            mine_siblings_k: cfg.mine_siblings_k,
            tokenizer_sha256,
        })
    }

    fn binding_path(&self, out: &Path) -> PathBuf {
        // A standalone invocation targeting an A/B report must consult its original binding.
        // Otherwise two stale sidecars could independently claim the same ledger.
        if self.arm_name.is_some()
            || (out.file_name().is_some_and(|name| name == "report.json")
                && out.parent().and_then(Path::parent).and_then(Path::file_name)
                    .is_some_and(|name| name == "arms"))
        {
            return out.with_file_name(PATCH_EVAL_ARM_BINDING_FILENAME);
        }
        let mut path = out.as_os_str().to_owned();
        path.push(".run_binding.json");
        PathBuf::from(path)
    }

    /// Fail before using, replacing or labeling any nonempty ledger or summary.
    /// An earlier partial binding cannot establish the missing settings of existing results.
    fn validate_existing(&self, out: &Path, resume: bool) -> Result<bool, GymError> {
        let path = self.binding_path(out);
        let matches = match std::fs::read(&path) {
            Ok(bytes) => serde_json::from_slice::<Self>(&bytes).is_ok_and(|mut stored| {
                // Completed results can travel without the model's tokenizer cache. Any pending
                // generation still requires a tokenizer matching the binding before worker launch.
                if resume && self.tokenizer_sha256.is_none() {
                    stored.tokenizer_sha256 = None;
                }
                stored == *self
            }),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => false,
            Err(err) => return Err(err.into()),
        };
        if !matches {
            for result in [out.to_owned(), episodes_jsonl_path_for_out_json(out)] {
                match std::fs::metadata(&result) {
                    Ok(meta) if meta.len() > 0 => {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            format!(
                                "cannot use {}: run binding {} is missing or differs in model, cartridge, task manifest, or generation settings",
                                result.display(), path.display()
                            ),
                        ).into());
                    }
                    Ok(_) => {}
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                    Err(err) => return Err(err.into()),
                }
            }
        }
        Ok(matches)
    }

    /// Serialize writers for a report across binding creation, ledger updates and final publication.
    pub(crate) fn reserve(&self, out: &Path, resume: bool) -> Result<std::fs::File, GymError> {
        self.validate_existing(out, resume)?;
        let binding_path = self.binding_path(out);
        let mut lock_path = out.as_os_str().to_owned();
        lock_path.push(".run.lock");
        if let Some(parent) = out.parent().filter(|dir| !dir.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let lock = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(lock_path)?;
        lock.try_lock().map_err(|err| {
            std::io::Error::other(format!("cannot lock gym report {}: {err}", out.display()))
        })?;
        if !self.validate_existing(out, resume)? {
            write_json_atomic_persist(&binding_path, self)
                .map_err(|e| GymError::Io(std::io::Error::other(e.to_string())))?;
        }
        Ok(lock)
    }
}

/// Single arm inside a containerized `DeepSWE` [`GymPatchEvalSpec`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GymPatchEvalArmSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wire_profile: Option<portia_core::exo::ExoWireProfile>,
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
    #[serde(flatten)]
    pub cartridge: GymBoundCartridge,
    pub total_tasks: usize,
    pub passed_tasks: usize,
    pub errored_tasks: usize,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_sha256: Option<String>,
    pub arms: Vec<GymPatchEvalArmSummary>,
    pub per_task_verdicts: BTreeMap<String, BTreeMap<String, bool>>,
    #[serde(default)]
    pub per_task_outcomes: BTreeMap<String, BTreeMap<String, String>>,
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
    let cart_spec = CartridgeRequestSpec::from_optional_cli_path(arm_spec.cartridge.as_deref());
    // B9: Bind `Stock` strictly to unpatched `Base W_0` (`"none"`, never `AutoDefaultForModel`
    // which honors `PORTIA_CARTRIDGE_MANIFEST`!), and reject conflicting arm/cartridge declarations.
    let resolved_cartridge = match (arm_spec.arm, &cart_spec) {
        (D1ExperimentArm::Stock, CartridgeRequestSpec::ExplicitFile(p)) => {
            return Err(GymError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "conflicting patch-eval-spec arm {:?}: `stock` arm cannot specify an explicit cartridge file {} (B9)",
                    arm_spec.name,
                    p.display()
                ),
            )));
        }
        (
            D1ExperimentArm::Stock,
            CartridgeRequestSpec::AutoDefaultForModel | CartridgeRequestSpec::UnpatchedBase,
        ) => CartridgeRequestSpec::UnpatchedBase,
        (
            D1ExperimentArm::Sham | D1ExperimentArm::Patch,
            CartridgeRequestSpec::AutoDefaultForModel | CartridgeRequestSpec::UnpatchedBase,
        ) => {
            return Err(GymError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "patch-eval-spec `{}` arm {:?} requires an explicit cartridge file path (B9)",
                    arm_spec.arm.as_str(),
                    arm_spec.name
                ),
            )));
        }
        (_, _) => cart_spec,
    };

    let mut arm_cfg = base_cfg.clone();
    arm_cfg.model = eff_model.to_string();
    arm_cfg.suite = eff_suite.clone();
    arm_cfg.manifest_json = eff_manifest.map(Path::to_path_buf);
    arm_cfg.cartridge = resolved_cartridge;
    arm_cfg.arm = arm_spec.arm;
    arm_cfg.wire_profile = arm_spec.wire_profile.unwrap_or(base_cfg.wire_profile);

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
/// otherwise runs each containerized `DeepSWE` arm through [`crate::gym_cmd::run_gym_command`] in its own isolated
/// `<parent>/arms/<sanitized_arm_name>/` artifact subdirectory and assembles a paired A/B comparison report.
pub fn run_gym_patch_eval_spec(
    spec_path: &Path,
    base_cfg: &GymRunConfig,
) -> Result<serde_json::Value, GymError> {
    let raw_txt = std::fs::read_to_string(spec_path)?;
    let raw_val: serde_json::Value = serde_json::from_str(&raw_txt)?;

    // Delegate prompt-level `inkling_lab` `PatchEvalSpecManifest` JSONs (`arms` mapping + `tasks_or_prompts`,
    // or legacy `overlays`/`prompts` without `arms`) cleanly to `python -m inkling_lab eval-patch`:
    let raw_schema_ver = raw_val
        .get("schema_version")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    let is_python_prompt_manifest = (raw_schema_ver != GYM_PATCH_EVAL_SCHEMA_VERSION
        && (raw_val.get("tasks_or_prompts").is_some()
            || raw_val.get("arms").is_some_and(serde_json::Value::is_object)))
        || (raw_val.get("arms").is_none()
            && (raw_val.get("overlays").is_some() || raw_val.get("prompts").is_some()));
    if is_python_prompt_manifest {
        let backend = portia_compiler::cartridge_compile::gpu_fit::FitterBackend::discover_entry("inkling_lab/__main__.py")
            .map_err(std::io::Error::other)?;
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

        let mut cmd = backend.command().map_err(std::io::Error::other)?;
        cmd.args([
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
    if spec.schema_version != GYM_PATCH_EVAL_SCHEMA_VERSION {
        return Err(GymError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "unsupported GymPatchEvalSpec schema_version {:?} (expected {:?})",
                spec.schema_version, GYM_PATCH_EVAL_SCHEMA_VERSION
            ),
        )));
    }
    if spec.arms.is_empty() {
        return Err(GymError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "patch-eval-spec `arms` array must contain at least 1 arm",
        )));
    }
    // B9: Require a unique `stock` reference arm so `delta_vs_stock` never silently substitutes a non-stock arm.
    let stock_arm_count = spec
        .arms
        .iter()
        .filter(|a| a.arm == D1ExperimentArm::Stock)
        .count();
    if stock_arm_count != 1 {
        return Err(GymError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "patch-eval-spec requires exactly 1 `stock` reference arm, got {stock_arm_count} (B9)"
            ),
        )));
    }

    let eff_model = spec.model.unwrap_or_else(|| base_cfg.model.clone());
    let eff_suite = spec.suite.unwrap_or_else(|| base_cfg.suite.clone());
    let eff_manifest = spec.manifest_json.or_else(|| base_cfg.manifest_json.clone());
    let manifest_path = eff_manifest.as_deref().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "gym patch evaluation requires a task manifest",
        )
    })?;
    let manifest_sha256 = hex::encode(Sha256::digest(std::fs::read(manifest_path)?));
    let mut seen_arm_dirs = BTreeSet::new();
    let mut prepared_arms = Vec::with_capacity(spec.arms.len());
    for arm_spec in spec.arms {
        let slug = sanitize_patch_eval_arm_dir_name(&arm_spec.name)?;
        if !seen_arm_dirs.insert(slug.clone()) {
            return Err(GymError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("duplicate patch-eval-spec arm directory slug {slug:?} (from arm name {:?})", arm_spec.name),
            )));
        }
        let arm_cfg = derive_patch_eval_arm_config(
            base_cfg,
            &arm_spec,
            &eff_model,
            &eff_suite,
            eff_manifest.as_deref(),
        )?;
        let binding = PatchEvalArmBinding::from_manifest_digest(
            &arm_cfg,
            Some(&arm_spec.name),
            manifest_sha256.clone(),
        )?;
        if let Some(out) = &arm_cfg.out_json {
            binding.validate_existing(out, arm_cfg.resume)?;
        }
        prepared_arms.push((arm_spec, arm_cfg, binding));
    }

    let mut raw_arm_reports: Vec<(
        GymPatchEvalArmSpec,
        GymBoundCartridge,
        GymSweepReport,
    )> = Vec::with_capacity(prepared_arms.len());
    let mut stock_rate_opt: Option<f64> = None;
    let mut per_task_verdicts: BTreeMap<String, BTreeMap<String, bool>> = BTreeMap::new();
    let mut per_task_outcomes: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();

    for (arm_spec, arm_cfg, binding) in prepared_arms {
        let rep = run_gym_command_with_binding(&arm_cfg, Some(&binding))?;
        let cartridge = binding.cartridge;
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
            per_task_outcomes
                .entry(ep.task_id.clone())
                .or_default()
                .insert(
                    arm_spec.name.clone(),
                    if passed {
                        "passed".to_string()
                    } else {
                        "failed".to_string()
                    },
                );
        }
        for err_rec in &rep.errored_tasks {
            per_task_outcomes
                .entry(err_rec.task_id.clone())
                .or_default()
                .insert(
                    arm_spec.name.clone(),
                    format!("infra_error:{}", err_rec.error),
                );
        }
        raw_arm_reports.push((arm_spec, cartridge, rep));
    }

    let baseline_rate = stock_rate_opt.ok_or_else(|| {
        GymError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "missing `stock` baseline arm report (B9)",
        ))
    })?;

    let arm_summaries = raw_arm_reports
        .into_iter()
        .map(|(arm_spec, cartridge, rep)| GymPatchEvalArmSummary {
            arm: arm_spec.name,
            canonical_bundle_arm: arm_spec.arm,
            cartridge,
            total_tasks: rep.total_tasks,
            passed_tasks: rep.passed_tasks,
            errored_tasks: rep.errored_tasks.len(),
            pass_rate: rep.pass_rate,
            delta_vs_stock: rep.pass_rate - baseline_rate,
            report: rep,
        })
        .collect();

    let comp = GymPatchEvalComparisonReport {
        schema_version: GYM_PATCH_EVAL_SCHEMA_VERSION.to_string(),
        model: eff_model,
        suite: eff_suite,
        manifest_sha256: Some(manifest_sha256),
        arms: arm_summaries,
        per_task_verdicts,
        per_task_outcomes,
    };
    let val = serde_json::to_value(&comp)?;
    if let Some(ref out_p) = base_cfg.out_json {
        write_json_atomic_persist(out_p, &comp)
            .map_err(|e| GymError::Io(std::io::Error::other(e.to_string())))?;
    }
    Ok(val)
}
