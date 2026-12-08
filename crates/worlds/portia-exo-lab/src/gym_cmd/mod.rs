//! `portia-lab gym` — Pure-Rust `DeepSWE v1.1` Containerized `Exo` Benchmark Runner (`ADR-04`).

pub mod error;
pub mod finalizer;
pub mod forensics;
pub mod manifest;
pub mod partition;
pub mod trace_deck;
pub mod verifier;

pub use error::{GymError, GymFinalizerError, GymManifestError, GymVerifierError};
pub use finalizer::{
    archive_local_jj_replay, reset_container_workspace_to_base_rev,
    reset_local_git_workspace_to_base_rev, restore_jj_replay_archive, sanitize_unified_git_patch,
    FinalizedPatchReceipt, GymEpisodeFinalizer, JJ_REPLAY_ARCHIVE_FILENAME, MAX_PATCH_FILE_BYTES,
};
pub use forensics::{build_gym_forensic_packet, GymEpisodeForensicPacket};
pub use manifest::{
    compute_dev_split_sha256, compute_tests_dir_sha16, import_deepswe_manifest,
    load_gym_manifest_json, resolve_deepswe_task_tests_dir, AgentVisibleTaskSpec,
    DeepSweTaskManifest, DeepSweTaskSpec, GymSuiteFilter, HeldOutVerifierSpec,
    DEEPSWE_MANIFEST_SCHEMA_VERSION,
};
pub use partition::{
    all_deepswe_113_task_ids, canary_5_task_ids, canonical_deepswe_113_vault,
    classify_repo_ecosystem, extract_repo_slug, frozen_deepswe_dev30_sha256,
    partition_tasks_leave_repo_out, RepoDisjointVaultPartition, RepoEcosystem,
    DEFAULT_VAULT_SPLIT_SEED, LEAVE_REPO_OUT_FOLD_COUNT,
};
pub use trace_deck::{
    append_mined_siblings_to_phenomenon_vault, append_orthonormal_visit41_direction,
    append_orthonormal_visit41_direction_whitened, backfill_episode_h0_pass_parquet,
    bisect_jj_milestones, build_deflation_wire_spec_safetensors,
    cleanup_episode_staging_bundle_dir, compute_k_div_first_diff, detect_turn_first_unforced_locus,
    episode_staging_bundle_dir, extract_jj_milestones_from_turns,
    finalize_and_merge_staged_episode_d1_bundle, load_turn_records_from_jsonl_file,
    mine_visit41_siblings_at_turn, SiblingDiscovery, SiblingMiningRequest,
    persist_deflation_basis_safetensors, read_deflation_basis_safetensors, visit41_site_coord,
    write_episode_anchors_parquet, ExoEpisodeRow, GymTraceDeck, JjBisectOutcome, JjMilestoneNode,
    MinedSiblingRollout, RecordedVcsCoordinate, SiblingMiningReceipt, Visit41WhiteningSpec,
};
pub use verifier::{
    ensure_cached_verifier_image, extract_ctrf_failed_tests, parse_verifier_reward_strict,
    preflight_gym_containers, resolve_effective_deepswe_tasks_dir, run_separate_verifier_container,
    run_separate_verifier_container_with_tasks_dir, CtrfFailedTest, GymVerifierReceipt,
    GymVerifierVerdict,
};

use crate::lab_cli::gym_cli::{
    assemble_gym_sweep_report, episodes_jsonl_path_for_out_json, execute_fault_isolated_gym_tasks,
    load_resumable_completed_episodes, write_json_atomic_persist,
};
use crate::worker_pool::{prewarm_workers, run_on_lab_runtime, worker_slot_trace_jsonl};
use lark_bpe_proptest::TokenizerHarness;
use portia_compiler::model_identity::WorkerLaunchOptions;
use portia_compiler::numerics::hf_cache::find_latest_hf_snapshot;
use portia_core::coords::VisitStepIndex;
use portia_core::exo::{
    CartridgeRequestSpec, D1ExperimentArm, ExoAnchorKind, ReplaySuffixSpan,
    SnapshotId, WorkerEndpointSpec,
};
use portia_core::relay::protocol::inkling_exo_isa::InklingDiscoveryArm;
use portia_core::{CoreProtocolError, ModelFamily, TmlReasoningEffort};
use portia_exo::scheduler::{
    ActorNodeId, ActorScheduler, ActorSchedulerConfig, ActorTurnStreamRecord, SchedulerRunReceipt,
};
use portia_exo::{
    advance, flatten_token_tape, outcome_to_transition_event, resolve_tokenizer_json_for_model,
    ActorId, ContainerGuestClient, ContextNode, ExoEpistemicState, ExoToolCall, ExoToolOutcome,
    GuestExecPort, HfPlainBpeEncoder, JjSandbox, PlainBpeEncoder, WorkspaceLease, WorktreePosture,
};
use portia_runtime::{
    connect_configured_http_worker, is_http_worker_url, is_remote_worker_target,
    resolve_default_cartridge_label_for_model, spawn_configured_worker, ConfiguredWorkerClient,
    SharedStdioWorkerHandle, WorkerTransport,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::process::Command;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

/// Schema version tag emitted in [`GymSweepReport`].
pub const GYM_SWEEP_REPORT_SCHEMA_VERSION: &str = "portia-gym-report-v1";

/// Required dereferenced static-`musl` ELF binaries inside `/opt/exo/bin` (`0` symlinks, `0` `PT_INTERP`).
pub const REQUIRED_EXO_STATIC_BINS: [&str; 4] = ["portia-exo-guest", "jj", "rg", "fd"];

const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
const ELF_PT_INTERP: u32 = 3;

static GYM_CONTAINER_SEQ: AtomicU64 = AtomicU64::new(1);

/// Default `max_total_turns` budget shared across `root` and forked `SpecTester` / `Implementer` /
/// `Reviewer` actors (`ADR-04`).
pub const DEFAULT_GYM_MAX_TURNS: usize = 200;

const fn default_gym_seed() -> u64 {
    DEFAULT_VAULT_SPLIT_SEED
}

/// CLI execution configuration for `portia-lab gym`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GymRunConfig {
    pub manifest_json: Option<PathBuf>,
    pub import_from_deepswe: Option<PathBuf>,
    pub deepswe_split_json: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deepswe_tasks_dir: Option<PathBuf>,
    pub suite: GymSuiteFilter,
    pub model: String,
    #[serde(default, deserialize_with = "CartridgeRequestSpec::deserialize_persisted")]
    pub cartridge: CartridgeRequestSpec,
    pub worker_cmd: Option<String>,
    #[serde(default)]
    pub worker_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_json: Option<PathBuf>,
    pub effort: TmlReasoningEffort,
    #[serde(default)]
    pub wire_profile: portia_core::exo::ExoWireProfile,
    #[serde(default)]
    pub sampling: portia_core::ExoSamplingParams,
    #[serde(default)]
    pub thinking_budget_policy: portia_core::ThinkingBudgetPolicy,

    pub max_turns: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_timeout_secs_override: Option<u64>,
    pub jobs: usize,
    pub out_json: Option<PathBuf>,
    pub failures_jsonl: Option<PathBuf>,
    pub trace_jsonl: Option<PathBuf>,
    pub visit48_sidecar_dir: Option<PathBuf>,
    #[serde(default)]
    pub capture_bundle_dir: Option<PathBuf>,
    #[serde(default)]
    pub unseal_blind_83: bool,
    #[serde(default)]
    pub turns_stream_jsonl: Option<PathBuf>,
    #[serde(default)]
    pub sqlite_trace_db: Option<PathBuf>,
    #[serde(default)]
    pub mine_siblings_k: usize,
    #[serde(default = "default_gym_seed")]
    pub seed: u64,
    #[serde(default)]
    pub resume: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sweep_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub patch_eval_spec: Option<PathBuf>,
    #[serde(default)]
    pub arm: D1ExperimentArm,
}

impl GymRunConfig {
    pub(crate) fn scheduler_config(&self) -> ActorSchedulerConfig {
        let mut cfg = ActorSchedulerConfig::default();
        cfg.resource_profile.thinking_budget_policy = self.thinking_budget_policy;
        if self.wire_profile == portia_core::exo::ExoWireProfile::TmlNativeTools
            && cfg.resource_profile.max_orient_thinking_tokens
                == portia_core::exo::DEFAULT_MAX_ORIENT_THINKING_TOKENS
        {
            cfg.resource_profile.max_orient_thinking_tokens =
                portia_core::exo::DEFAULT_EXO_MAX_TURN_TOKENS;
        }
        let prelim = ActorSchedulerConfig {
            wire_profile: self.wire_profile,
            sampling: self.sampling.clone(),
            max_total_turns: u32::try_from(self.max_turns.max(1)).unwrap_or(u32::MAX),
            ..cfg
        };
        let eff_sampling = prelim.effective_sampling();
        ActorSchedulerConfig {
            sampling: eff_sampling,
            ..prelim
        }
    }

    pub fn worker_endpoint_spec(&self) -> Result<WorkerEndpointSpec, CoreProtocolError> {
        WorkerEndpointSpec::try_from_cli(self.worker_url.as_deref(), self.worker_cmd.as_deref())
    }
}

impl Default for GymRunConfig {
    fn default() -> Self {
        Self {
            manifest_json: None,
            import_from_deepswe: None,
            deepswe_split_json: None,
            deepswe_tasks_dir: None,
            suite: GymSuiteFilter::Canary5,
            model: ModelFamily::INKLING_2_MINI_ID.to_string(),
            cartridge: CartridgeRequestSpec::AutoDefaultForModel,
            worker_cmd: None,
            worker_url: None,
            tokenizer_json: None,
            effort: TmlReasoningEffort::XHigh099,
            wire_profile: Default::default(),
            thinking_budget_policy: portia_core::ThinkingBudgetPolicy::ForceCloseAtBudget,
            sampling: Default::default(),
            max_turns: DEFAULT_GYM_MAX_TURNS,
            agent_timeout_secs_override: None,
            jobs: 1,
            out_json: None,
            failures_jsonl: None,
            trace_jsonl: None,
            visit48_sidecar_dir: None,
            capture_bundle_dir: None,
            unseal_blind_83: false,
            turns_stream_jsonl: None,
            sqlite_trace_db: None,
            mine_siblings_k: 0,
            seed: DEFAULT_VAULT_SPLIT_SEED,
            resume: false,
            sweep_id: None,
            patch_eval_spec: None,
            arm: D1ExperimentArm::Stock,
        }
    }
}

/// Structured record of an episode task that encountered an infrastructure/runtime error without
/// aborting sibling tasks in a fault-isolated `portia-lab gym` sweep.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GymTaskErrorRecord {
    pub task_id: String,
    pub error: String,
}

/// Aggregate `portia-lab gym` sweep report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GymSweepReport {
    pub schema_version: String,
    pub model: String,
    pub suite: GymSuiteFilter,
    pub total_tasks: usize,
    pub passed_tasks: usize,
    pub pass_rate: f64,
    pub episodes: Vec<GymEpisodeForensicPacket>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub errored_tasks: Vec<GymTaskErrorRecord>,
}

/// Underscore-free 8-hex run/sweep lease token (`R-4a`) ensuring Python's
/// `_infer_job_slot_prefix` (`sid[:sid.index("_") + 1]`) isolates concurrent sweeps and jobs
/// without colliding at `"job0_"` or `"flight_"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SweepLeaseId(String);

impl SweepLeaseId {
    /// Construct an underscore-free 8-char lowercase hex lease from an optional seed or random UUIDv4.
    #[must_use]
    pub fn from_seed_or_random(seed: Option<&str>) -> Self {
        let hex8 = match seed.map(str::trim).filter(|s| !s.is_empty()) {
            Some(s) if s.len() == 8 && s.bytes().all(|b| b.is_ascii_hexdigit()) => {
                s.to_ascii_lowercase()
            }
            Some(s) => {
                use sha2::{Digest, Sha256};
                let digest = hex::encode(Sha256::digest(s.as_bytes()));
                digest[..8].to_string()
            }
            None => Uuid::new_v4().simple().to_string()[..8].to_string(),
        };
        Self(hex8)
    }

    #[must_use]
    pub fn as_hex8(&self) -> &str {
        &self.0
    }

    /// Underscore-free job prefix `s-{hex8}-j{slot}` (`resolve_actor_kv_slot` -> `s-{hex8}-j{slot}_{actor}`).
    #[must_use]
    pub fn gym_job_slot_prefix(&self, slot: usize) -> String {
        format!("s-{}-j{slot}", self.0)
    }

    /// Root KV slot ID `s-{hex8}-j{slot}_root` matching `resolve_actor_kv_slot`.
    #[must_use]
    pub fn gym_job_root_slot(&self, slot: usize) -> String {
        format!("s-{}-j{slot}_root", self.0)
    }

    /// Underscore-free flight prefix `f-{hex8}` (`resolve_actor_kv_slot` -> `f-{hex8}_{actor}`).
    #[must_use]
    pub fn flight_slot_prefix(&self) -> String {
        format!("f-{}", self.0)
    }
}

mod execution;
pub(crate) use execution::{read_gym_tokenizer, run_gym_command_with_binding};
pub use execution::{
    cleanup_episode_kv_slots, is_turn_kv_slot_live_for_mining,
    is_verified_nonempty_diff_sibling_outcome, resolve_and_verify_exo_static_bins_dir,
    resolve_and_verify_exo_static_bins_dir_with_env, resolve_plain_bpe_encoder,
    resolve_plain_bpe_encoder_for_model, run_actor_scheduler_gym_episode,
    run_actor_scheduler_gym_episode_with_options, run_gym_command, run_single_gym_task_with_worker,
    stage_static_exo_bins_dir, verify_exo_static_bins_dir, verify_static_elf_binary,
    GymEpisodeExecOptions,
};
