//! Offline `DeepSWE v1.1` task manifest schema, frozen `Dev-30` / `Canary-5` selectors,
//! and `--import-from-deepswe` importer (`ADR-04`).

use super::error::GymManifestError;
use super::partition::{canonical_deepswe_113_vault, extract_repo_slug};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// Schema version tag written into imported [`DeepSweTaskManifest`] JSON files.
pub const DEEPSWE_MANIFEST_SCHEMA_VERSION: &str = "portia-deepswe-manifest-v1";

/// Frozen SHA-256 of `"\n".join(sorted(dev_task_ids))` for the repo-disjoint 30-task
/// `DeepSWE v1.1` dev split (`canonical_deepswe_113_vault()`, `seed = 42`, `0` repo leakage).
pub const FROZEN_DEEPSWE_DEV30_SHA256: &str =
    "02bbdc756141b29f1f2e86cbd8aa86b8e67bdda47f258c28f7a63e6b25641497";

/// Canonical 5-task canary subset covering Python, Rust/TS, and XML repositories (`ADR-04`).
pub const CANARY_5_TASK_IDS: [&str; 5] = [
    "boa-hierarchical-evaluation-cancellation",
    "bandit-incremental-cache-control",
    "mashumaro-flattened-dataclass-fields",
    "aiomonitor-task-snapshots-diff",
    "etree-xml-diff-patch",
];

/// Suite filter passed via `portia-lab gym --suite <filter>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum GymSuiteFilter {
    Canary5,
    Dev30,
    Blind83,
    LeaveRepoOutFold(u8),
    SingleTask(String),
}

impl GymSuiteFilter {
    #[must_use]
    pub fn parse_cli(raw: &str) -> Self {
        let trimmed = raw.trim();
        match trimmed {
            "canary5" | "canary-5" => Self::Canary5,
            "dev30" | "dev-30" => Self::Dev30,
            "blind83" | "blind-83" => Self::Blind83,
            other => {
                if let Some(fold_str) = other
                    .strip_prefix("fold-")
                    .or_else(|| other.strip_prefix("fold"))
                {
                    if let Ok(f) = fold_str.parse::<u8>() {
                        if usize::from(f) < super::partition::LEAVE_REPO_OUT_FOLD_COUNT {
                            return Self::LeaveRepoOutFold(f);
                        }
                    }
                }
                Self::SingleTask(other.to_string())
            }
        }
    }

    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Canary5 => "canary5".to_string(),
            Self::Dev30 => "dev30".to_string(),
            Self::Blind83 => "blind83".to_string(),
            Self::LeaveRepoOutFold(f) => format!("fold-{f}"),
            Self::SingleTask(id) => id.clone(),
        }
    }
}

/// Containerized `DeepSWE v1.1` task specification (`WORKDIR /app`, `--network none`, `ADR-04`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeepSweTaskSpec {
    pub task_id: String,
    pub task_image: String,
    pub verifier_image: Option<String>,
    pub workdir: String,
    pub base_git_rev: Option<String>,
    pub instruction_markdown: String,
    pub agent_timeout_secs: u64,
    pub verifier_timeout_secs: u64,
    pub cpus: u32,
    pub memory_mb: u64,
}

impl DeepSweTaskSpec {
    pub fn validate(&self) -> Result<(), GymManifestError> {
        if self.task_id.trim().is_empty() {
            return Err(GymManifestError::InvalidTaskContract {
                task_id: self.task_id.clone(),
                detail: "task_id must not be empty".to_string(),
            });
        }
        if self.workdir != "/app" {
            return Err(GymManifestError::InvalidTaskContract {
                task_id: self.task_id.clone(),
                detail: format!("workdir must be \"/app\", got {:?}", self.workdir),
            });
        }
        if self.task_image.trim().is_empty() {
            return Err(GymManifestError::InvalidTaskContract {
                task_id: self.task_id.clone(),
                detail: "task_image must not be empty".to_string(),
            });
        }
        if self.instruction_markdown.trim().is_empty() {
            return Err(GymManifestError::InvalidTaskContract {
                task_id: self.task_id.clone(),
                detail: "instruction_markdown must not be empty".to_string(),
            });
        }
        if self.cpus == 0 || self.memory_mb == 0 {
            return Err(GymManifestError::InvalidTaskContract {
                task_id: self.task_id.clone(),
                detail: format!(
                    "cpus ({}) and memory_mb ({}) must be > 0",
                    self.cpus, self.memory_mb
                ),
            });
        }
        if self.agent_timeout_secs == 0 || self.verifier_timeout_secs == 0 {
            return Err(GymManifestError::InvalidTaskContract {
                task_id: self.task_id.clone(),
                detail: "agent_timeout_secs and verifier_timeout_secs must be > 0".to_string(),
            });
        }
        if let Some(rev) = &self.base_git_rev {
            if rev.trim().is_empty() || !rev.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(GymManifestError::InvalidTaskContract {
                    task_id: self.task_id.clone(),
                    detail: format!("base_git_rev {rev:?} must be non-empty ASCII hex"),
                });
            }
        }
        Ok(())
    }

    /// Project strictly the agent-visible subset of this task (`∀` parametricity: omits
    /// `verifier_image`, `tests_dir_sha16`, `verifier_timeout_secs`, `fail_to_pass`, and
    /// `pass_to_pass` so held-out test metadata cannot enter the `ActorScheduler` turn loop).
    #[must_use]
    pub fn agent_visible_spec(&self) -> AgentVisibleTaskSpec {
        AgentVisibleTaskSpec {
            task_id: self.task_id.clone(),
            repo: extract_repo_slug(&self.task_id),
            base_commit: self.base_git_rev.clone(),
            agent_image: self.task_image.clone(),
            workdir: self.workdir.clone(),
            user_prompt: self.instruction_markdown.clone(),
            agent_timeout_secs: self.agent_timeout_secs,
            cpus: self.cpus,
            memory_mb: self.memory_mb,
        }
    }

    /// Project the held-out verifier subset of this task consumed exclusively by `verifier.rs`
    /// after episode finalization (omitting `user_prompt` and agent turn parameters).
    #[must_use]
    pub fn held_out_verifier_spec(&self) -> HeldOutVerifierSpec {
        let prefix = format!("portia-deepswe-verifier:{}-", self.task_id);
        let tests_dir_sha16 = self
            .verifier_image
            .as_deref()
            .and_then(|img| img.strip_prefix(&prefix))
            .filter(|s| s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit()))
            .map(str::to_owned);
        HeldOutVerifierSpec {
            task_id: self.task_id.clone(),
            base_task_image: self.task_image.clone(),
            verifier_image: self.verifier_image.clone(),
            tests_dir_sha16,
            fail_to_pass: Vec::new(),
            pass_to_pass: Vec::new(),
            workdir: self.workdir.clone(),
            verifier_timeout_secs: self.verifier_timeout_secs,
            cpus: self.cpus,
            memory_mb: self.memory_mb,
        }
    }

    /// Split into disjoint `(AgentVisibleTaskSpec, HeldOutVerifierSpec)` projections at the
    /// runner boundary (`AgentVisibleTaskSpec ⊥ HeldOutVerifierSpec`).
    #[must_use]
    pub fn split_agent_and_verifier(&self) -> (AgentVisibleTaskSpec, HeldOutVerifierSpec) {
        (self.agent_visible_spec(), self.held_out_verifier_spec())
    }
}

/// Agent-visible projection of a `DeepSWE` task passed into the `ActorScheduler` turn loop.
///
/// By parametricity, omits `verifier_image`, `tests_dir_sha16`, `verifier_timeout_secs`,
/// `fail_to_pass`, and `pass_to_pass` so held-out test metadata cannot leak into the episode loop.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentVisibleTaskSpec {
    pub task_id: String,
    pub repo: String,
    pub base_commit: Option<String>,
    pub agent_image: String,
    pub workdir: String,
    pub user_prompt: String,
    pub agent_timeout_secs: u64,
    pub cpus: u32,
    pub memory_mb: u64,
}

/// Held-out verifier projection of a `DeepSWE` task passed exclusively to `verifier.rs` after
/// episode completion (`AgentVisibleTaskSpec ⊥ HeldOutVerifierSpec`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeldOutVerifierSpec {
    pub task_id: String,
    pub base_task_image: String,
    pub verifier_image: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tests_dir_sha16: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fail_to_pass: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pass_to_pass: Vec<String>,
    pub workdir: String,
    pub verifier_timeout_secs: u64,
    pub cpus: u32,
    pub memory_mb: u64,
}

/// Frozen JSON manifest of imported `DeepSWE v1.1` tasks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeepSweTaskManifest {
    pub schema_version: String,
    pub split_sha256: String,
    pub tasks: Vec<DeepSweTaskSpec>,
}

impl DeepSweTaskManifest {
    /// Filter tasks according to `suite` with `Blind-83` sealed by default.
    pub fn select_tasks(
        &self,
        suite: &GymSuiteFilter,
    ) -> Result<Vec<DeepSweTaskSpec>, GymManifestError> {
        self.select_tasks_with_vault_guard(suite, false)
    }

    /// Filter tasks according to `suite`, enforcing `--unseal-blind-83` on `Blind-83` requests
    /// and failing closed on empty selection.
    pub fn select_tasks_with_vault_guard(
        &self,
        suite: &GymSuiteFilter,
        unseal_blind_83: bool,
    ) -> Result<Vec<DeepSweTaskSpec>, GymManifestError> {
        let vault = canonical_deepswe_113_vault();
        let selected: Vec<DeepSweTaskSpec> = match suite {
            GymSuiteFilter::Canary5 => CANARY_5_TASK_IDS
                .iter()
                .filter_map(|&cid| self.tasks.iter().find(|t| t.task_id == cid).cloned())
                .collect(),
            GymSuiteFilter::Dev30 => self
                .tasks
                .iter()
                .filter(|t| vault.dev_task_ids.contains(&t.task_id))
                .cloned()
                .collect(),
            GymSuiteFilter::Blind83 => {
                vault.check_blind_vault_guard("blind83", true, unseal_blind_83)?;
                self.tasks
                    .iter()
                    .filter(|t| vault.blind_vault_task_ids.contains(&t.task_id))
                    .cloned()
                    .collect()
            }
            GymSuiteFilter::LeaveRepoOutFold(fold_idx) => {
                let (_, val_ids) = vault.leave_repo_out_split(usize::from(*fold_idx));
                self.tasks
                    .iter()
                    .filter(|t| val_ids.contains(&t.task_id))
                    .cloned()
                    .collect()
            }
            GymSuiteFilter::SingleTask(target) => {
                vault.check_blind_vault_guard(target, false, unseal_blind_83)?;
                self.tasks
                    .iter()
                    .filter(|t| &t.task_id == target)
                    .cloned()
                    .collect()
            }
        };

        if selected.is_empty() {
            return Err(GymManifestError::EmptySuiteSelection {
                filter: suite.label(),
            });
        }
        Ok(selected)
    }
}

#[derive(Debug, Deserialize)]
struct RawSplitsJson {
    dev_task_ids: Vec<String>,
    #[serde(default)]
    blind_vault_task_ids: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
struct RawMetadataSection {
    #[serde(default)]
    task_id: Option<String>,
    #[serde(default)]
    base_commit_hash: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct RawAgentSection {
    #[serde(default)]
    network_mode: Option<String>,
    #[serde(default)]
    timeout_sec: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
struct RawVerifierEnvSection {
    #[serde(default)]
    cpus: Option<u32>,
    #[serde(default)]
    memory_mb: Option<u64>,
}

#[derive(Debug, Default, Deserialize)]
struct RawVerifierSection {
    #[serde(default)]
    network_mode: Option<String>,
    #[serde(default)]
    timeout_sec: Option<f64>,
    #[serde(default)]
    environment: Option<RawVerifierEnvSection>,
}

#[derive(Debug, Default, Deserialize)]
struct RawEnvironmentSection {
    #[serde(default)]
    docker_image: Option<String>,
    #[serde(default)]
    workdir: Option<String>,
    #[serde(default)]
    cpus: Option<u32>,
    #[serde(default)]
    memory_mb: Option<u64>,
}

#[derive(Debug, Default, Deserialize)]
struct RawTaskToml {
    #[serde(default)]
    metadata: RawMetadataSection,
    #[serde(default)]
    agent: RawAgentSection,
    #[serde(default)]
    verifier: RawVerifierSection,
    #[serde(default)]
    environment: RawEnvironmentSection,
}

fn is_airgapped_network_mode(mode: &str) -> bool {
    matches!(mode.trim(), "no-network" | "none")
}

/// Resolve `<task_id>/tests` canonically across both `<root>/<task_id>/tests` (when `root` points
/// directly at `<deepswe_root>/tasks`) and `<root>/tasks/<task_id>/tests` (when `root` points at
/// `<deepswe_root>`).
#[must_use]
pub fn resolve_deepswe_task_tests_dir(root: &Path, task_id: &str) -> Option<PathBuf> {
    let trimmed = task_id.trim();
    if trimmed.is_empty()
        || trimmed == "."
        || trimmed == ".."
        || trimmed.contains('/')
        || trimmed.contains('\\')
    {
        return None;
    }
    let direct = root.join(trimmed).join("tests");
    if direct.is_dir() {
        return Some(direct);
    }
    let nested = root.join("tasks").join(trimmed).join("tests");
    if nested.is_dir() {
        return Some(nested);
    }
    None
}

fn collect_tests_files_recursive(
    base: &Path,
    dir: &Path,
    out: &mut Vec<(String, PathBuf)>,
) -> Result<(), GymManifestError> {
    let rd = std::fs::read_dir(dir).map_err(|source| GymManifestError::Io {
        path: dir.display().to_string(),
        source,
    })?;
    for entry_res in rd {
        let entry = entry_res.map_err(|source| GymManifestError::Io {
            path: dir.display().to_string(),
            source,
        })?;
        let path = entry.path();
        if path.is_dir() {
            collect_tests_files_recursive(base, &path, out)?;
        } else if path.is_file() {
            let rel = path.strip_prefix(base).unwrap_or(&path);
            let rel_key = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            out.push((rel_key, path));
        }
    }
    Ok(())
}

/// Compute a deterministic 16-hex-char content digest recursively over all files under
/// `<task>/tests/` (sorted by normalized relative path) for verifier image caching.
pub fn compute_tests_dir_sha16(tests_dir: &Path) -> Result<String, GymManifestError> {
    let mut files = Vec::new();
    collect_tests_files_recursive(tests_dir, tests_dir, &mut files)?;
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut hasher = Sha256::new();
    for (rel_path, path) in files {
        let bytes = std::fs::read(&path).map_err(|source| GymManifestError::Io {
            path: path.display().to_string(),
            source,
        })?;
        hasher.update(rel_path.as_bytes());
        hasher.update([0u8]);
        hasher.update((bytes.len() as u64).to_be_bytes());
        hasher.update(&bytes);
    }
    let hex_full = hex::encode(hasher.finalize());
    Ok(hex_full[..16].to_string())
}

/// Compute the canonical SHA-256 of sorted `dev_task_ids` (`"\n".join(sorted(ids))`).
#[must_use]
pub fn compute_dev_split_sha256(dev_task_ids: &[String]) -> String {
    let mut sorted = dev_task_ids.to_vec();
    sorted.sort();
    let joined = sorted.join("\n");
    hex::encode(Sha256::digest(joined.as_bytes()))
}

/// Import a `DeepSWE v1.1` checkout directory (either a 30-task `Dev-30` checkout or a full
/// 113-task `Dev-30 ⊥ Blind-83` checkout verified against [`canonical_deepswe_113_vault`])
/// into a validated [`DeepSweTaskManifest`].
pub fn import_deepswe_manifest(
    deepswe_root: &Path,
    split_json: Option<&Path>,
) -> Result<DeepSweTaskManifest, GymManifestError> {
    let vault = canonical_deepswe_113_vault();
    let fallback_tasks_dir = if deepswe_root.join("tasks").is_dir() {
        deepswe_root.join("tasks")
    } else {
        deepswe_root.to_path_buf()
    };

    let resolved_split_path = match split_json {
        Some(p) => Some(p.to_path_buf()),
        None => {
            let direct = deepswe_root.join("splits.json");
            let nested = deepswe_root.join("configs").join("splits.json");
            if direct.is_file() {
                Some(direct)
            } else if nested.is_file() {
                Some(nested)
            } else {
                None
            }
        }
    };

    let (actual_digest, mut sorted_ids) = if let Some(ref split_path) = resolved_split_path {
        let raw_splits =
            std::fs::read_to_string(split_path).map_err(|source| GymManifestError::Io {
                path: split_path.display().to_string(),
                source,
            })?;
        let parsed_splits: RawSplitsJson =
            serde_json::from_str(&raw_splits).map_err(|err| GymManifestError::Parse {
                path: split_path.display().to_string(),
                detail: err.to_string(),
            })?;

        let digest = compute_dev_split_sha256(&parsed_splits.dev_task_ids);
        if digest != FROZEN_DEEPSWE_DEV30_SHA256 {
            return Err(GymManifestError::Dev30SplitDigestMismatch {
                expected: FROZEN_DEEPSWE_DEV30_SHA256.to_string(),
                actual: digest,
            });
        }

        let mut ids = parsed_splits.dev_task_ids;
        if !parsed_splits.blind_vault_task_ids.is_empty() {
            for bid in parsed_splits.blind_vault_task_ids {
                if !vault.blind_vault_task_ids.contains(&bid) {
                    return Err(GymManifestError::InvalidTaskContract {
                        task_id: bid,
                        detail: "blind_vault_task_ids entry does not match canonical Blind-83 vault"
                            .to_string(),
                    });
                }
                ids.push(bid);
            }
        } else if vault
            .blind_vault_task_ids
            .iter()
            .all(|bid| fallback_tasks_dir.join(bid).join("task.toml").is_file())
        {
            ids.extend(vault.blind_vault_task_ids.iter().cloned());
        }
        ids.sort();
        ids.dedup();
        (digest, ids)
    } else {
        let all_dev_present = vault
            .dev_task_ids
            .iter()
            .all(|did| fallback_tasks_dir.join(did).join("task.toml").is_file());
        if !all_dev_present {
            let missing_split = deepswe_root.join("splits.json");
            let err = std::fs::read_to_string(&missing_split).expect_err("missing splits.json");
            return Err(GymManifestError::Io {
                path: missing_split.display().to_string(),
                source: err,
            });
        }
        let digest = compute_dev_split_sha256(&vault.dev_task_ids);
        let mut ids = vault.dev_task_ids.clone();
        if vault
            .blind_vault_task_ids
            .iter()
            .all(|bid| fallback_tasks_dir.join(bid).join("task.toml").is_file())
        {
            ids.extend(vault.blind_vault_task_ids.iter().cloned());
        }
        ids.sort();
        ids.dedup();
        (digest, ids)
    };
    sorted_ids.sort();

    let mut tasks = Vec::with_capacity(sorted_ids.len());
    for task_id in sorted_ids {
        let tests_dir = resolve_deepswe_task_tests_dir(deepswe_root, &task_id)
            .unwrap_or_else(|| fallback_tasks_dir.join(&task_id).join("tests"));
        let task_dir = tests_dir
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| fallback_tasks_dir.join(&task_id));
        let toml_path = task_dir.join("task.toml");
        let instruction_path = task_dir.join("instruction.md");
        let test_sh_path = tests_dir.join("test.sh");

        let raw_toml = std::fs::read_to_string(&toml_path).map_err(|source| {
            GymManifestError::Io {
                path: toml_path.display().to_string(),
                source,
            }
        })?;
        let parsed_toml: RawTaskToml =
            toml::from_str(&raw_toml).map_err(|err| GymManifestError::Parse {
                path: toml_path.display().to_string(),
                detail: err.to_string(),
            })?;

        if let Some(meta_id) = &parsed_toml.metadata.task_id {
            if meta_id != &task_id {
                return Err(GymManifestError::InvalidTaskContract {
                    task_id: task_id.clone(),
                    detail: format!(
                        "task.toml metadata.task_id {meta_id:?} does not match directory {task_id:?}"
                    ),
                });
            }
        }

        let agent_net = parsed_toml
            .agent
            .network_mode
            .as_deref()
            .unwrap_or("");
        if !is_airgapped_network_mode(agent_net) {
            return Err(GymManifestError::InvalidTaskContract {
                task_id: task_id.clone(),
                detail: format!(
                    "agent.network_mode must be \"no-network\" or \"none\" (--network none), got {agent_net:?}"
                ),
            });
        }

        if let Some(ver_net) = parsed_toml.verifier.network_mode.as_deref() {
            if !is_airgapped_network_mode(ver_net) {
                return Err(GymManifestError::InvalidTaskContract {
                    task_id: task_id.clone(),
                    detail: format!(
                        "verifier.network_mode must be \"no-network\" or \"none\" (--network none), got {ver_net:?}"
                    ),
                });
            }
        }

        let workdir = parsed_toml
            .environment
            .workdir
            .unwrap_or_else(|| "/app".to_string());
        if workdir != "/app" {
            return Err(GymManifestError::InvalidTaskContract {
                task_id: task_id.clone(),
                detail: format!("task workdir must be \"/app\", got {workdir:?}"),
            });
        }

        let task_image = parsed_toml
            .environment
            .docker_image
            .unwrap_or_default();
        if task_image.trim().is_empty() {
            return Err(GymManifestError::InvalidTaskContract {
                task_id: task_id.clone(),
                detail: "environment.docker_image missing or empty in task.toml".to_string(),
            });
        }

        let instruction_markdown =
            std::fs::read_to_string(&instruction_path).map_err(|source| GymManifestError::Io {
                path: instruction_path.display().to_string(),
                source,
            })?;

        if !test_sh_path.is_file() {
            return Err(GymManifestError::InvalidTaskContract {
                task_id: task_id.clone(),
                detail: format!("missing verifier script {}", test_sh_path.display()),
            });
        }

        let sha16 = compute_tests_dir_sha16(&tests_dir)?;
        let verifier_image = Some(format!("portia-deepswe-verifier:{task_id}-{sha16}"));

        let agent_timeout_secs = parsed_toml
            .agent
            .timeout_sec
            .filter(|v| v.is_finite() && *v > 0.0)
            .map_or(10_800, |v| v.round() as u64);
        let verifier_timeout_secs = parsed_toml
            .verifier
            .timeout_sec
            .filter(|v| v.is_finite() && *v > 0.0)
            .map_or(1_800, |v| v.round() as u64);

        let cpus = parsed_toml
            .environment
            .cpus
            .or_else(|| parsed_toml.verifier.environment.as_ref().and_then(|e| e.cpus))
            .unwrap_or(2);
        let memory_mb = parsed_toml
            .environment
            .memory_mb
            .or_else(|| {
                parsed_toml
                    .verifier
                    .environment
                    .as_ref()
                    .and_then(|e| e.memory_mb)
            })
            .unwrap_or(8_192);

        let spec = DeepSweTaskSpec {
            task_id,
            task_image,
            verifier_image,
            workdir,
            base_git_rev: parsed_toml.metadata.base_commit_hash,
            instruction_markdown,
            agent_timeout_secs,
            verifier_timeout_secs,
            cpus,
            memory_mb,
        };
        spec.validate()?;
        tasks.push(spec);
    }

    Ok(DeepSweTaskManifest {
        schema_version: DEEPSWE_MANIFEST_SCHEMA_VERSION.to_string(),
        split_sha256: actual_digest,
        tasks,
    })
}

/// Load and validate a pre-imported [`DeepSweTaskManifest`] JSON file, recomputing task-list
/// digests and canonical [`canonical_deepswe_113_vault`] membership rather than trusting the
/// JSON `split_sha256` header string alone.
pub fn load_gym_manifest_json(path: &Path) -> Result<DeepSweTaskManifest, GymManifestError> {
    let raw = std::fs::read_to_string(path).map_err(|source| GymManifestError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let manifest: DeepSweTaskManifest =
        serde_json::from_str(&raw).map_err(|err| GymManifestError::Parse {
            path: path.display().to_string(),
            detail: err.to_string(),
        })?;
    if manifest.tasks.is_empty() {
        return Err(GymManifestError::EmptySuiteSelection {
            filter: "manifest.tasks".to_string(),
        });
    }

    let vault = canonical_deepswe_113_vault();
    let mut seen_ids = std::collections::BTreeSet::new();
    let mut all_ids = Vec::with_capacity(manifest.tasks.len());
    let mut dev_ids_in_manifest = Vec::new();

    for task in &manifest.tasks {
        task.validate()?;
        if !seen_ids.insert(task.task_id.clone()) {
            return Err(GymManifestError::InvalidTaskContract {
                task_id: task.task_id.clone(),
                detail: "duplicate task_id in manifest".to_string(),
            });
        }
        let in_canonical_113 = super::partition::ALL_DEEPSWE_113_TASK_IDS
            .contains(&task.task_id.as_str());
        let in_dev = vault.dev_task_ids.contains(&task.task_id);
        let in_blind = vault.blind_vault_task_ids.contains(&task.task_id);
        if !in_canonical_113 || (!in_dev && !in_blind) {
            return Err(GymManifestError::InvalidTaskContract {
                task_id: task.task_id.clone(),
                detail: "task_id is not a member of canonical DeepSWE-113 (Dev-30 ∪ Blind-83)"
                    .to_string(),
            });
        }
        if in_dev {
            dev_ids_in_manifest.push(task.task_id.clone());
        }
        all_ids.push(task.task_id.clone());
    }

    let exact_tasks_sha = compute_dev_split_sha256(&all_ids);
    let all_in_dev = dev_ids_in_manifest.len() == manifest.tasks.len();
    let split_valid = if manifest.tasks.len() <= 30 {
        (manifest.split_sha256 == FROZEN_DEEPSWE_DEV30_SHA256 && all_in_dev)
            || manifest.split_sha256 == exact_tasks_sha
    } else {
        (manifest.split_sha256 == FROZEN_DEEPSWE_DEV30_SHA256
            && compute_dev_split_sha256(&dev_ids_in_manifest) == FROZEN_DEEPSWE_DEV30_SHA256)
            || manifest.split_sha256 == exact_tasks_sha
    };
    if !split_valid {
        let expected = if manifest.split_sha256 == FROZEN_DEEPSWE_DEV30_SHA256
            && manifest.tasks.len() > 30
        {
            FROZEN_DEEPSWE_DEV30_SHA256.to_string()
        } else {
            exact_tasks_sha
        };
        return Err(GymManifestError::Dev30SplitDigestMismatch {
            expected,
            actual: manifest.split_sha256,
        });
    }

    Ok(manifest)
}
