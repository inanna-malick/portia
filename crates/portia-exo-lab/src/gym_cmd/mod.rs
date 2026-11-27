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
    partition_tasks_leave_repo_out, RepoDisjointVaultPartition,
    RepoEcosystem, DEFAULT_VAULT_SPLIT_SEED,
    LEAVE_REPO_OUT_FOLD_COUNT,
};
pub use trace_deck::{
    append_mined_siblings_to_phenomenon_vault,
    append_orthonormal_visit41_direction, append_orthonormal_visit41_direction_whitened,
    backfill_episode_h0_pass_parquet, bisect_jj_milestones, build_deflation_wire_spec_safetensors,
    cleanup_episode_staging_bundle_dir, compute_k_div_first_diff, detect_turn_first_unforced_locus,
    episode_staging_bundle_dir, extract_jj_milestones_from_turns,
    finalize_and_merge_staged_episode_d1_bundle, load_turn_records_from_jsonl_file,
    mine_visit41_siblings_at_turn, mine_visit41_siblings_at_turn_with_arm,
    mine_visit41_siblings_at_turn_with_options, mine_visit41_siblings_at_turn_with_vault,
    persist_deflation_basis_safetensors, read_deflation_basis_safetensors, visit41_site_coord,
    write_episode_anchors_parquet, ExoEpisodeRow, GymTraceDeck, JjBisectOutcome, JjMilestoneNode,
    MinedSiblingRollout, SiblingMiningReceipt, Visit41WhiteningSpec,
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
    CartridgeRequestSpec, D1ExperimentArm, ExoAnchorKind, PlainBpeTokens, ReplaySuffixSpan,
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GymRunConfig {
    pub manifest_json: Option<PathBuf>,
    pub import_from_deepswe: Option<PathBuf>,
    pub deepswe_split_json: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deepswe_tasks_dir: Option<PathBuf>,
    pub suite: GymSuiteFilter,
    pub model: String,
    pub cartridge: Option<PathBuf>,
    pub worker_cmd: Option<String>,
    #[serde(default)]
    pub worker_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_json: Option<PathBuf>,
    pub effort: TmlReasoningEffort,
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
    #[must_use]
    pub fn cartridge_request_spec(&self) -> CartridgeRequestSpec {
        CartridgeRequestSpec::from_optional_cli_path(self.cartridge.as_deref())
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
            cartridge: None,
            worker_cmd: None,
            worker_url: None,
            tokenizer_json: None,
            effort: TmlReasoningEffort::XHigh099,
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

fn read_u16_endian(bytes: &[u8], little_endian: bool) -> u16 {
    let arr = [bytes[0], bytes[1]];
    if little_endian {
        u16::from_le_bytes(arr)
    } else {
        u16::from_be_bytes(arr)
    }
}

fn read_u32_endian(bytes: &[u8], little_endian: bool) -> u32 {
    let arr = [bytes[0], bytes[1], bytes[2], bytes[3]];
    if little_endian {
        u32::from_le_bytes(arr)
    } else {
        u32::from_be_bytes(arr)
    }
}

fn read_u64_endian(bytes: &[u8], little_endian: bool) -> u64 {
    let arr = [
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ];
    if little_endian {
        u64::from_le_bytes(arr)
    } else {
        u64::from_be_bytes(arr)
    }
}

/// Verify in pure Rust (`0` symlinks, `0` `PT_INTERP`) that `path` is a regular executable static
/// ELF binary safe to bind-mount into non-Nix `DeepSWE` containers (`Alpha P0-1`).
pub fn verify_static_elf_binary(path: &Path) -> Result<(), GymError> {
    let meta = std::fs::symlink_metadata(path).map_err(|e| GymError::InvalidStaticBinsBundle {
        path: path.display().to_string(),
        detail: format!("missing binary: {e}"),
    })?;
    if meta.file_type().is_symlink() {
        return Err(GymError::InvalidStaticBinsBundle {
            path: path.display().to_string(),
            detail: "binary is a symlink (dangling /nix/store symlinks break inside non-Nix Docker)"
                .to_string(),
        });
    }
    if !meta.file_type().is_file() {
        return Err(GymError::InvalidStaticBinsBundle {
            path: path.display().to_string(),
            detail: "entry is not a regular file".to_string(),
        });
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o111 == 0 {
            return Err(GymError::InvalidStaticBinsBundle {
                path: path.display().to_string(),
                detail: "binary does not have executable permission bits set".to_string(),
            });
        }
    }
    if meta.len() < 64 {
        return Err(GymError::InvalidStaticBinsBundle {
            path: path.display().to_string(),
            detail: format!("file too small ({} bytes) to be a valid ELF binary", meta.len()),
        });
    }

    let mut file = std::fs::File::open(path).map_err(|e| GymError::InvalidStaticBinsBundle {
        path: path.display().to_string(),
        detail: format!("failed opening ELF header: {e}"),
    })?;
    let mut hdr = [0u8; 64];
    file.read_exact(&mut hdr)
        .map_err(|e| GymError::InvalidStaticBinsBundle {
            path: path.display().to_string(),
            detail: format!("failed reading 64-byte ELF header: {e}"),
        })?;

    if hdr[0..4] != ELF_MAGIC {
        return Err(GymError::InvalidStaticBinsBundle {
            path: path.display().to_string(),
            detail: "invalid ELF magic header (expected \\x7fELF)".to_string(),
        });
    }

    let ei_class = hdr[4];
    let little_endian = match hdr[5] {
        1 => true,
        2 => false,
        other => {
            return Err(GymError::InvalidStaticBinsBundle {
                path: path.display().to_string(),
                detail: format!("invalid ELF endianness byte EI_DATA={other}"),
            });
        }
    };

    let (e_phoff, e_phentsize, e_phnum) = match ei_class {
        2 => (
            read_u64_endian(&hdr[32..40], little_endian),
            usize::from(read_u16_endian(&hdr[54..56], little_endian)),
            usize::from(read_u16_endian(&hdr[56..58], little_endian)),
        ),
        1 => (
            u64::from(read_u32_endian(&hdr[28..32], little_endian)),
            usize::from(read_u16_endian(&hdr[42..44], little_endian)),
            usize::from(read_u16_endian(&hdr[44..46], little_endian)),
        ),
        other => {
            return Err(GymError::InvalidStaticBinsBundle {
                path: path.display().to_string(),
                detail: format!("unsupported ELF class EI_CLASS={other}"),
            });
        }
    };

    if e_phnum == 0 {
        return Ok(());
    }
    if !(32..=1024).contains(&e_phentsize) || e_phnum > 4096 {
        return Err(GymError::InvalidStaticBinsBundle {
            path: path.display().to_string(),
            detail: format!("malformed ELF program header dimensions (phentsize={e_phentsize}, phnum={e_phnum})"),
        });
    }

    let table_bytes = e_phentsize.saturating_mul(e_phnum);
    if e_phoff.saturating_add(table_bytes as u64) > meta.len() {
        return Err(GymError::InvalidStaticBinsBundle {
            path: path.display().to_string(),
            detail: "ELF program header table extends past EOF".to_string(),
        });
    }

    file.seek(SeekFrom::Start(e_phoff))
        .map_err(|e| GymError::InvalidStaticBinsBundle {
            path: path.display().to_string(),
            detail: format!("failed seeking to e_phoff={e_phoff}: {e}"),
        })?;
    let mut ph_buf = vec![0u8; table_bytes];
    file.read_exact(&mut ph_buf)
        .map_err(|e| GymError::InvalidStaticBinsBundle {
            path: path.display().to_string(),
            detail: format!("failed reading ELF program headers: {e}"),
        })?;

    for idx in 0..e_phnum {
        let off = idx * e_phentsize;
        let p_type = read_u32_endian(&ph_buf[off..off + 4], little_endian);
        if p_type == ELF_PT_INTERP {
            return Err(GymError::InvalidStaticBinsBundle {
                path: path.display().to_string(),
                detail: "ELF binary is dynamically linked (contains PT_INTERP program header)"
                    .to_string(),
            });
        }
    }
    Ok(())
}

/// Verify that `bins_dir` exists and contains all 4 required dereferenced static ELF binaries
/// (`{portia-exo-guest, jj, rg, fd}`) with `0` symlinks and `0` `PT_INTERP` headers (`Alpha P0-1`).
pub fn verify_exo_static_bins_dir(bins_dir: &Path) -> Result<(), GymError> {
    if !bins_dir.is_dir() {
        return Err(GymError::InvalidStaticBinsBundle {
            path: bins_dir.display().to_string(),
            detail: "bundle directory does not exist or is not a directory".to_string(),
        });
    }
    for bin_name in REQUIRED_EXO_STATIC_BINS {
        verify_static_elf_binary(&bins_dir.join(bin_name))?;
    }
    Ok(())
}

fn copy_dereferenced_executable_atomic(
    src: &Path,
    dest_dir: &Path,
    bin_name: &str,
) -> Result<PathBuf, GymError> {
    let src_meta = std::fs::metadata(src).map_err(|e| GymError::InvalidStaticBinsBundle {
        path: src.display().to_string(),
        detail: format!("missing source binary for `{bin_name}`: {e}"),
    })?;
    if !src_meta.is_file() {
        return Err(GymError::InvalidStaticBinsBundle {
            path: src.display().to_string(),
            detail: format!("source for `{bin_name}` is not a regular file"),
        });
    }
    let src_mtime = src_meta.modified().ok();
    std::fs::create_dir_all(dest_dir)?;
    let target = dest_dir.join(bin_name);
    let tmp = dest_dir.join(format!(
        ".{bin_name}.stage.{}.{:?}.tmp",
        std::process::id(),
        std::thread::current().id()
    ));
    let bytes = std::fs::read(src).map_err(|e| GymError::InvalidStaticBinsBundle {
        path: src.display().to_string(),
        detail: format!("failed reading `{bin_name}` from {}: {e}", src.display()),
    })?;
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(&bytes)?;
        if let Some(mtime) = src_mtime {
            let _ = f.set_modified(mtime);
        }
        f.sync_all()?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755))?;
        if let Some(mtime) = src_mtime {
            if let Ok(f) = std::fs::OpenOptions::new().write(true).open(&tmp) {
                let _ = f.set_modified(mtime);
            }
        }
    }
    std::fs::rename(&tmp, &target)?;
    Ok(target)
}

fn refresh_staged_guest_if_changed(
    musl_guest: &Path,
    bundle_dir: &Path,
) -> Result<(), GymError> {
    let Ok(src_meta) = std::fs::metadata(musl_guest) else {
        return Ok(());
    };
    if !src_meta.is_file() || !bundle_dir.is_dir() {
        return Ok(());
    }
    let staged_guest = bundle_dir.join("portia-exo-guest");
    let needs_refresh = match std::fs::symlink_metadata(&staged_guest) {
        Ok(dst_meta) => {
            dst_meta.file_type().is_symlink()
                || !dst_meta.is_file()
                || dst_meta.len() != src_meta.len()
                || dst_meta.modified().ok() != src_meta.modified().ok()
        }
        Err(_) => true,
    };
    if needs_refresh {
        copy_dereferenced_executable_atomic(musl_guest, bundle_dir, "portia-exo-guest")?;
    }
    Ok(())
}

/// Stage dereferenced `{jj, rg, fd}` from `static_tools_dir` + static-`musl` `portia-exo-guest`
/// from `guest_musl_bin` into `dest_bundle_dir` (`0755` regular files, `0` symlinks) and verify
/// pure-Rust ELF headers (`PT_INTERP == None`, `!is_symlink()`, `Alpha P0-1`).
pub fn stage_static_exo_bins_dir(
    static_tools_dir: &Path,
    guest_musl_bin: &Path,
    dest_bundle_dir: &Path,
) -> Result<PathBuf, GymError> {
    std::fs::create_dir_all(dest_bundle_dir)?;
    for tool in ["jj", "rg", "fd"] {
        copy_dereferenced_executable_atomic(&static_tools_dir.join(tool), dest_bundle_dir, tool)?;
    }
    copy_dereferenced_executable_atomic(guest_musl_bin, dest_bundle_dir, "portia-exo-guest")?;
    verify_exo_static_bins_dir(dest_bundle_dir)?;
    Ok(dest_bundle_dir.to_path_buf())
}

/// Parameterized inner implementation of [`resolve_and_verify_exo_static_bins_dir`], allowing
/// deterministic unit tests to exercise `CARGO_TARGET_DIR` resolution and rebuilt `portia-exo-guest`
/// refresh without mutating process-global environment variables.
pub fn resolve_and_verify_exo_static_bins_dir_with_env(
    cargo_target_dir: Option<&Path>,
    portia_exo_bins_dir: Option<&Path>,
    static_tools_dirs: &[&Path],
) -> Result<PathBuf, GymError> {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .unwrap_or_else(|| Path::new("."));
    let target_root = cargo_target_dir
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| ws_root.join("target"));
    let default_bundle = target_root.join("exo-static-bins");
    let musl_guest = target_root.join("x86_64-unknown-linux-musl/release/portia-exo-guest");

    if let Some(p) = portia_exo_bins_dir.filter(|p| !p.as_os_str().is_empty()) {
        if p == default_bundle {
            refresh_staged_guest_if_changed(&musl_guest, p)?;
        }
        verify_exo_static_bins_dir(p)?;
        return Ok(p.to_path_buf());
    }

    for &candidate in static_tools_dirs {
        if candidate.as_os_str().is_empty() {
            continue;
        }
        if candidate == default_bundle {
            refresh_staged_guest_if_changed(&musl_guest, candidate)?;
        }
        if verify_exo_static_bins_dir(candidate).is_ok() {
            return Ok(candidate.to_path_buf());
        }
        if candidate.is_dir() && musl_guest.is_file() {
            if default_bundle.is_dir() && verify_exo_static_bins_dir(&default_bundle).is_ok() {
                refresh_staged_guest_if_changed(&musl_guest, &default_bundle)?;
                verify_exo_static_bins_dir(&default_bundle)?;
                return Ok(default_bundle);
            }
            return stage_static_exo_bins_dir(candidate, &musl_guest, &default_bundle);
        }
    }

    if default_bundle.is_dir() {
        refresh_staged_guest_if_changed(&musl_guest, &default_bundle)?;
        verify_exo_static_bins_dir(&default_bundle)?;
        return Ok(default_bundle);
    }

    Err(GymError::InvalidStaticBinsBundle {
        path: default_bundle.display().to_string(),
        detail: "no verified static-musl /opt/exo/bin bundle found; build the guest binary via `CARGO_BUILD_JOBS=2 cargo build --release --target x86_64-unknown-linux-musl -p portia-sandbox --bin portia-exo-guest` and stage exo-static-bins via nix/static-bins.nix (or set PORTIA_EXO_BINS_DIR)".to_string(),
    })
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

/// Resolve and strictly verify the static-`musl` `/opt/exo/bin` bundle directory, honoring
/// `CARGO_TARGET_DIR`, refreshing `portia-exo-guest` whenever `x86_64-unknown-linux-musl/release/portia-exo-guest`
/// differs in `mtime` or byte length, and failing closed otherwise (`Alpha P0-1`).
pub fn resolve_and_verify_exo_static_bins_dir() -> Result<PathBuf, GymError> {
    let cargo_target = std::env::var("CARGO_TARGET_DIR")
        .ok()
        .map(|s| PathBuf::from(s.trim()))
        .filter(|p| !p.as_os_str().is_empty());
    let explicit_bins = std::env::var("PORTIA_EXO_BINS_DIR")
        .ok()
        .map(|s| PathBuf::from(s.trim()))
        .filter(|p| !p.as_os_str().is_empty());
    let tools_dirs: Vec<PathBuf> = ["EXO_STATIC_TOOLS_DIR", "EXO_STATIC_BINS_DIR"]
        .into_iter()
        .filter_map(|k| std::env::var(k).ok())
        .map(|s| PathBuf::from(s.trim()))
        .filter(|p| !p.as_os_str().is_empty())
        .collect();
    let tool_refs: Vec<&Path> = tools_dirs.iter().map(PathBuf::as_path).collect();
    resolve_and_verify_exo_static_bins_dir_with_env(
        cargo_target.as_deref(),
        explicit_bins.as_deref(),
        &tool_refs,
    )
}

/// Resolve `tokenizer.json` from an explicit `--tokenizer-json` file/directory override (when
/// provided) or from `model`'s local path / HuggingFace Hub cache, loading both [`HfPlainBpeEncoder`]
/// and [`TokenizerHarness`] fail-closed with [`GymError::TokenizerResolution`].
pub fn resolve_plain_bpe_encoder(
    model: &str,
    explicit_tokenizer_json: Option<&Path>,
) -> Result<(Arc<dyn PlainBpeEncoder>, TokenizerHarness, PathBuf), GymError> {
    let tok_path = if let Some(explicit) = explicit_tokenizer_json.filter(|p| !p.as_os_str().is_empty()) {
        let candidate = if explicit.is_dir() {
            explicit.join("tokenizer.json")
        } else {
            explicit.to_path_buf()
        };
        if !candidate.is_file() {
            return Err(GymError::TokenizerResolution {
                model: model.to_string(),
                detail: format!(
                    "explicit `--tokenizer-json` path {} does not exist or is not a regular file",
                    candidate.display()
                ),
            });
        }
        candidate
    } else {
        resolve_tokenizer_json_for_model(model)
            .or_else(|| find_latest_hf_snapshot(model).map(|dir| dir.join("tokenizer.json")))
            .filter(|p| p.is_file())
            .ok_or_else(|| GymError::TokenizerResolution {
                model: model.to_string(),
                detail: "no tokenizer.json found in local path or HuggingFace Hub cache (pass `--tokenizer-json <PATH>`)"
                    .to_string(),
            })?
    };

    let encoder =
        HfPlainBpeEncoder::from_file(&tok_path).map_err(|err| GymError::TokenizerResolution {
            model: model.to_string(),
            detail: format!("{}: {err}", tok_path.display()),
        })?;
    let harness = TokenizerHarness::from_hf_tokenizer_json(&tok_path).map_err(|err| {
        GymError::TokenizerResolution {
            model: model.to_string(),
            detail: format!(
                "TokenizerHarness::from_hf_tokenizer_json({}) failed: {err}",
                tok_path.display()
            ),
        }
    })?;
    Ok((Arc::new(encoder), harness, tok_path))
}

/// Resolve `tokenizer.json` for `model` from a local file/checkpoint directory or HuggingFace Hub
/// cache and load [`HfPlainBpeEncoder`], failing closed with [`GymError::TokenizerResolution`] if
/// `tokenizer.json` cannot be found or parsed.
pub fn resolve_plain_bpe_encoder_for_model(
    model: &str,
) -> Result<(Arc<dyn PlainBpeEncoder>, PathBuf), GymError> {
    let (encoder, _harness, tok_path) = resolve_plain_bpe_encoder(model, None)?;
    Ok((encoder, tok_path))
}

/// Check whether `last_turn`'s actor `kv_slot` remains live on the worker at episode termination
/// (`ActorScheduler` drops non-root child `kv_slot`s immediately upon `Respond` or `Escalate`).
#[must_use]
pub fn is_turn_kv_slot_live_for_mining(last_turn: &ActorTurnStreamRecord) -> bool {
    last_turn.actor_id == ActorId::root()
        || !matches!(
            last_turn.channel,
            portia_core::exo::ExoChannel::Respond | portia_core::exo::ExoChannel::Escalate
        )
}

fn is_evicted_subagent_slot_error(actor_id: &ActorId, err: &GymError) -> bool {
    if actor_id == &ActorId::root() {
        return false;
    }
    let GymError::Runtime(rt_err) = err else {
        return false;
    };
    let msg = rt_err.to_string().to_ascii_lowercase();
    msg.contains("keyerror")
        || msg.contains("unknown snapshot")
        || msg.contains("snapshot") && msg.contains("not found")
        || msg.contains("kv_slot") && msg.contains("not found")
}

#[allow(dead_code)]
fn encode_plain_gym(
    bpe_encoder: &dyn PlainBpeEncoder,
    text: &str,
) -> Result<PlainBpeTokens, GymError> {
    bpe_encoder.encode_plain(text).map_err(|err| {
        GymError::ExoHarness(portia_exo::HarnessInternalError::Tokenizer {
            detail: err.to_string(),
        })
    })
}

/// Strictly grade a `t - 1` counterfactual sibling turn as `passed` ONLY when it executes a
/// verification-bearing opcode (`Commit`, explicit-verification `Bash`/`Python`, `Rewind`, or
/// `Respond` — NEVER a plain `Read`, `Rg`, `Edit`, `Fold`, or exploratory `Bash`/`Python` command)
/// and transitions `pre_epistemic` to [`WorktreePosture::VerifiedDiff`] on a non-empty tracked diff
/// (`Spec 02 §3.2`).
#[must_use]
pub fn is_verified_nonempty_diff_sibling_outcome(
    pre_epistemic: &ExoEpistemicState,
    call: Option<&ExoToolCall>,
    outcome: Option<&ExoToolOutcome>,
) -> bool {
    let (Some(call_val), Some(out_val)) = (call, outcome) else {
        return false;
    };
    if !matches!(
        call_val,
        ExoToolCall::Commit(_)
            | ExoToolCall::Bash(_)
            | ExoToolCall::Python(_)
            | ExoToolCall::Rewind(_)
            | ExoToolCall::Respond(_)
    ) {
        return false;
    }
    let ExoToolOutcome::Ok {
        tracked_diff_nonempty_vs_base: true,
        ..
    } = out_val
    else {
        return false;
    };
    let eff_sealed = if matches!(call_val, ExoToolCall::Commit(_)) {
        pre_epistemic
            .sealed_checkpoints_available
            .saturating_add(1)
            .max(1)
    } else {
        pre_epistemic.sealed_checkpoints_available
    };
    let event = outcome_to_transition_event(
        Some(call_val),
        out_val,
        eff_sealed,
        pre_epistemic.collapsible_turns,
    );
    advance(pre_epistemic.clone(), &event)
        .is_ok_and(|next| next.posture == WorktreePosture::VerifiedDiff)
}

fn current_unix_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

/// Execution options for [`run_actor_scheduler_gym_episode_with_options`].
#[derive(Debug, Clone, Default)]
pub struct GymEpisodeExecOptions {
    pub kv_slot_prefix: Option<String>,
    pub agent_timeout: Option<Duration>,
    pub drop_slots_on_exit: bool,
    /// When `true` (set by [`run_single_gym_task_with_worker`]), leaves the per-episode `D1`
    /// bundle staged in `<root>/.episodes_staging/<episode_id>` until external verifier `h0_pass`
    /// completes so the caller merges `(anchors, states, expert_fires, attn_spans)` once with
    /// final `h0_pass` populated.
    pub defer_staged_bundle_merge: bool,
}

/// Drive a multi-actor `Exo` coding episode via [`ActorScheduler`] with an optional internal
/// `agent_timeout` deadline (preserving partial `turn_records` & `turns_executed` on timeout and
/// always calling `deck.finish_episode`), `job{slot}_{actor}` `kv_slot` isolation, remote SSH/HTTP
/// inline deflation safety, and `scheduler.run_receipt()`.
#[allow(clippy::too_many_arguments)]
pub async fn run_actor_scheduler_gym_episode_with_options<P, W>(
    worker: &mut W,
    sandbox: JjSandbox<P>,
    episode_id: &str,
    task: &AgentVisibleTaskSpec,
    cfg: &GymRunConfig,
    bpe_encoder: Arc<dyn PlainBpeEncoder>,
    trace_deck: Option<&GymTraceDeck>,
    exec_opts: GymEpisodeExecOptions,
) -> Result<(JjSandbox<P>, SchedulerRunReceipt), GymError>
where
    P: GuestExecPort,
    W: WorkerTransport + ?Sized,
{
    let base_rev = sandbox.base_git_rev().to_string();

    let episode_staging_dir = if let Some(root) = &cfg.capture_bundle_dir {
        let stage = episode_staging_bundle_dir(root, episode_id);
        let parent = root.join(".episodes_staging");
        loop {
            std::fs::create_dir_all(&parent)?;
            match std::fs::create_dir(&stage) {
                Ok(()) => break,
                // The last concurrent merge may have removed the empty parent.
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                Err(err) => {
                    return Err(std::io::Error::new(
                        err.kind(),
                        format!("cannot acquire episode capture {}: {err}", stage.display()),
                    ).into());
                }
            }
        }
        Some(stage)
    } else {
        None
    };

    if let Some(deck) = trace_deck {
        deck.begin_episode(&ExoEpisodeRow {
            episode_id: episode_id.to_string(),
            task_id: task.task_id.clone(),
            model: cfg.model.clone(),
            suite: cfg.suite.label(),
            base_git_rev: base_rev,
            base_seed: cfg.seed,
            started_unix_ms: current_unix_ms(),
            turns_executed: 0,
            final_posture: None,
            reward: None,
            verdict: None,
        })
        .await?;
    }

    let max_total_turns = u32::try_from(cfg.max_turns.max(1)).unwrap_or(u32::MAX);
    let sched_cfg = ActorSchedulerConfig {
        max_total_turns,
        kv_slot_prefix: exec_opts.kv_slot_prefix.clone(),
        capture_bundle_dir: episode_staging_dir.clone(),
        capture_anchor_kinds: if episode_staging_dir.is_some() {
            vec![ExoAnchorKind::CotEndHandoff]
        } else {
            Vec::new()
        },
        ..ActorSchedulerConfig::default()
    };

    let deadline = exec_opts
        .agent_timeout
        .map(|d| tokio::time::Instant::now() + d.max(Duration::from_millis(1)));

    let mut scheduler = match ActorScheduler::boot_root(
        worker,
        sandbox,
        &task.user_prompt,
        cfg.effort,
        sched_cfg.clone(),
        cfg.seed,
        bpe_encoder,
    )
    .await
    {
        Ok(s) => s,
        Err(boot_err) => {
            if let Some(deck) = trace_deck {
                let _ = deck
                    .finish_episode(episode_id, 0, WorktreePosture::Clean, None, None)
                    .await;
            }
            return Err(boot_err.into());
        }
    };

    let is_http = cfg
        .worker_url
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty())
        || cfg
            .worker_cmd
            .as_deref()
            .is_some_and(is_http_worker_url);
    let is_remote_stdio = !is_http && is_remote_worker_target(cfg.worker_cmd.as_deref(), None);
    if !is_remote_stdio {
        if let Some(vault_parent) = cfg
            .turns_stream_jsonl
            .as_deref()
            .and_then(Path::parent)
            .map(|p| if p.as_os_str().is_empty() { Path::new(".") } else { p })
            .or_else(|| {
                cfg.out_json
                    .as_deref()
                    .and_then(Path::parent)
                    .map(|p| if p.as_os_str().is_empty() { Path::new(".") } else { p })
            })
        {
            scheduler = scheduler.with_deflation_vault_dir(vault_parent);
        }
    }

    let non_pausing_policy = portia_core::exo::FlightBreakpointPolicy {
        pause_every_turns: 0,
        break_on_rut: false,
        break_on_clause_drop: false,
        break_on_truncated: false,
        break_before_respond: false,
        catastrophe_max_turns: sched_cfg.max_total_turns,
        ..portia_core::exo::FlightBreakpointPolicy::default()
    };

    let slice_res = crate::flight_cmd::step_scheduler_with_flight_policy(
        &mut scheduler,
        worker,
        episode_id,
        &task.task_id,
        cfg.arm,
        &non_pausing_policy,
        None,
        deadline,
        trace_deck,
        episode_staging_dir.as_deref(),
    )
    .await;

    let step_err = slice_res.err();
    let mut receipt = scheduler.run_receipt()?;
    if let Some(deck) = trace_deck {
        let finish_res = deck
            .finish_episode(
                episode_id,
                receipt.total_turns_executed,
                receipt.final_root_epistemic.posture,
                None,
                None,
            )
            .await;
        if step_err.is_none() {
            finish_res?;
        }
    }

    if exec_opts.drop_slots_on_exit {
        scheduler.drop_all_kv_slots(worker);
    }

    if let Some(err) = step_err {
        scheduler.drop_all_kv_slots(worker);
        return Err(err);
    }

    if let (Some(stage_dir), Some(root_bdir)) = (
        episode_staging_dir.as_deref().filter(|_| !exec_opts.defer_staged_bundle_merge),
        cfg.capture_bundle_dir.as_deref(),
    ) {
        let (_merged_paths, id_remap) = finalize_and_merge_staged_episode_d1_bundle(
            stage_dir,
            root_bdir,
            episode_id,
            &task.task_id,
            cfg.arm,
            &[ExoAnchorKind::CotEndHandoff],
            &mut receipt.turn_records,
            None,
        )?;
        if let Some(deck) = trace_deck {
            deck.remap_episode_visit41_anchor_ids(episode_id, &id_remap).await?;
        }
    }

    Ok((scheduler.into_sandbox(), receipt))
}

/// Drive a multi-actor `Exo` coding episode via [`ActorScheduler`] over any [`GuestExecPort`] and
/// [`WorkerTransport`], passing the task prompt verbatim and streaming every turn to
/// `turns_stream.jsonl` + SQLite (`exo_episodes`, `exo_turns`).
pub async fn run_actor_scheduler_gym_episode<P, W>(
    worker: &mut W,
    sandbox: JjSandbox<P>,
    episode_id: &str,
    task: &AgentVisibleTaskSpec,
    cfg: &GymRunConfig,
    bpe_encoder: Arc<dyn PlainBpeEncoder>,
    trace_deck: Option<&GymTraceDeck>,
) -> Result<(JjSandbox<P>, SchedulerRunReceipt), GymError>
where
    P: GuestExecPort,
    W: WorkerTransport + ?Sized,
{
    run_actor_scheduler_gym_episode_with_options(
        worker,
        sandbox,
        episode_id,
        task,
        cfg,
        bpe_encoder,
        trace_deck,
        GymEpisodeExecOptions::default(),
    )
    .await
}

pub fn cleanup_episode_kv_slots<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    kv_slot_prefix: Option<&str>,
    turn_records: &[ActorTurnStreamRecord],
) {
    let mut already_dropped = std::collections::BTreeSet::new();
    if let Some(raw_prefix) = kv_slot_prefix.map(str::trim).filter(|s| !s.is_empty()) {
        let prefix_with_sep = if raw_prefix.ends_with('_') {
            raw_prefix.to_string()
        } else {
            format!("{raw_prefix}_")
        };
        if let Ok(dropped_by_prefix) = worker.drop_kv_slots_prefix(&prefix_with_sep) {
            already_dropped.extend(dropped_by_prefix);
        }
    }

    let resolve_slot = |actor: &ActorId| -> String {
        let node = ActorNodeId(actor.clone());
        let base = node.default_kv_slot_id();
        match kv_slot_prefix.map(str::trim) {
            Some(prefix) if !prefix.is_empty() => format!("{prefix}_{base}"),
            _ => base.to_string(),
        }
    };
    let mut slots = std::collections::BTreeSet::new();
    slots.insert(resolve_slot(&ActorId::root()));
    for rec in turn_records {
        slots.insert(resolve_slot(&rec.actor_id));
    }
    for slot in slots {
        if !already_dropped.contains(&slot) {
            let _ = worker.drop_kv_slot(&slot);
        }
    }
}

/// Execute a full containerized `DeepSWE` task episode (`docker run -d --label portia.gym=1 ... sleep infinity` ->
/// `ContainerGuestClient` -> `JjSandbox` -> `ActorScheduler` -> shielded `GymEpisodeFinalizer` ->
/// `run_separate_verifier_container` -> optional `D1` `anchors.parquet` bundle) over any
/// [`WorkerTransport`] with single-owner container teardown and RAII `kv_slot` prefix cleanup.
#[allow(clippy::too_many_arguments)]
pub async fn run_single_gym_task_with_worker<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    task: DeepSweTaskSpec,
    cfg: &GymRunConfig,
    bpe_encoder: Arc<dyn PlainBpeEncoder>,
    tokenizer_harness: Option<&TokenizerHarness>,
    bins_dir: Option<&Path>,
    artifacts_root: &Path,
    trace_deck: Option<&GymTraceDeck>,
    kv_slot_prefix: Option<String>,
) -> Result<GymEpisodeForensicPacket, GymError> {
    let verified_bins = bins_dir.ok_or_else(|| GymError::InvalidStaticBinsBundle {
        path: "<None>".to_string(),
        detail: "run_single_gym_task requires a verified static-musl /opt/exo/bin directory"
            .to_string(),
    })?;
    verify_exo_static_bins_dir(verified_bins)?;

    let (agent_spec, verifier_spec) = task.split_agent_and_verifier();
    drop(task);

    let seq = GYM_CONTAINER_SEQ.fetch_add(1, Ordering::Relaxed);
    let slug: String = agent_spec
        .task_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c
            } else {
                '-'
            }
        })
        .take(36)
        .collect();
    let container_id = format!("portia-exo-task-{slug}-{}-{seq}", std::process::id());
    let episode_id = format!("{}-{}", agent_spec.task_id, Uuid::new_v4());
    // B12: Key exported patch & replay archive by `episode_id` so multi-attempt retries never
    // overwrite or cross-pair artifacts across attempts (mirroring latest to `<task_id>/` below).
    let patch_path = artifacts_root.join(&episode_id).join("model.patch");
    let task_compat_dir = artifacts_root.join(&agent_spec.task_id);
    let episode_staging_dir = cfg
        .capture_bundle_dir
        .as_deref()
        .map(|root| episode_staging_bundle_dir(root, &episode_id));
    let cpus_str = agent_spec.cpus.max(1).to_string();
    let mem_str = format!("{}m", agent_spec.memory_mb.max(256));
    let eff_sweep_id = cfg
        .sweep_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| format!("pid-{}", std::process::id()));

    let mut run_cmd = Command::new("docker");
    run_cmd.args([
        "run",
        "-d",
        "--name",
        &container_id,
        "--label",
        "portia.gym=1",
        "--label",
    ]);
    run_cmd.arg(format!("portia.sweep_id={eff_sweep_id}"));
    run_cmd.args([
        "--network",
        "none",
        "--cpus",
        &cpus_str,
        "--memory",
        &mem_str,
        "--tmpfs",
        "/tests:ro,size=64k",
        "--tmpfs",
        "/solution:ro,size=64k",
        "--tmpfs",
        "/logs:ro,size=64k",
        "-w",
        &agent_spec.workdir,
        "-v",
    ]);
    run_cmd.arg(format!("{}:/opt/exo/bin:ro", verified_bins.display()));
    run_cmd
        .arg(&agent_spec.agent_image)
        .args(["sleep", "infinity"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let launch_out = run_cmd.output().await?;
    if !launch_out.status.success() {
        let stderr_txt = String::from_utf8_lossy(&launch_out.stderr);
        return Err(GymVerifierError::ContainerExec {
            task_id: agent_spec.task_id.clone(),
            detail: format!(
                "failed launching task container {container_id}: {}",
                stderr_txt.trim()
            ),
        }
        .into());
    }

    let initial_base_rev = agent_spec.base_commit.clone().unwrap_or_default();
    let mut finalizer = Some(
        GymEpisodeFinalizer::new(&agent_spec.task_id, &container_id, &initial_base_rev, &patch_path)
            .with_workdir(&agent_spec.workdir),
    );

    let is_http = cfg
        .worker_url
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty())
        || cfg
            .worker_cmd
            .as_deref()
            .is_some_and(is_http_worker_url);
    let is_remote_stdio = !is_http && is_remote_worker_target(cfg.worker_cmd.as_deref(), None);

    let eff_timeout_secs = cfg
        .agent_timeout_secs_override
        .filter(|&s| s > 0)
        .unwrap_or(agent_spec.agent_timeout_secs)
        .max(1);
    let timeout_dur = Duration::from_secs(eff_timeout_secs);
    let episode_deadline = Instant::now() + timeout_dur;
    let episode_cancel_token = CancellationToken::new();
    worker.set_cancellation_token(episode_cancel_token.clone());
    worker.set_episode_deadline(Some(episode_deadline));

    let cancel_for_timer = episode_cancel_token.clone();
    let timer_join = tokio::spawn(async move {
        tokio::time::sleep(timeout_dur).await;
        cancel_for_timer.cancel();
    });
    let timer_abort = timer_join.abort_handle();

    let recorded_turns_for_cleanup: Arc<Mutex<Vec<ActorTurnStreamRecord>>> =
        Arc::new(Mutex::new(Vec::new()));
    let turns_for_guard = Arc::clone(&recorded_turns_for_cleanup);
    let prefix_for_guard = kv_slot_prefix.clone();
    let cancel_for_guard = episode_cancel_token.clone();
    let mut worker_lease = scopeguard::guard(worker, move |w| {
        timer_join.abort();
        let timed_out = cancel_for_guard.is_cancelled() || Instant::now() >= episode_deadline;
        cancel_for_guard.cancel();
        w.set_episode_deadline(None);
        w.set_cancellation_token(CancellationToken::new());
        if timed_out {
            if let Some(ref pfx) = prefix_for_guard.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                let pfx_sep = if pfx.ends_with('_') {
                    (*pfx).to_string()
                } else {
                    format!("{pfx}_")
                };
                w.cancel_slot_or_prefix(&pfx_sep);
            }
        }
        let turns_snapshot = turns_for_guard
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        cleanup_episode_kv_slots(w, prefix_for_guard.as_deref(), &turns_snapshot);
    });

    struct EpisodeBodyOutcome {
        patch_receipt: FinalizedPatchReceipt,
        receipt: SchedulerRunReceipt,
        sibling_mining: Option<SiblingMiningReceipt>,
        visit48_sidecar_path: Option<PathBuf>,
        pre_computed_verifier: Option<(GymVerifierReceipt, String)>,
    }

    let episode_body_res: Result<EpisodeBodyOutcome, GymError> = async {
        let _resolved_base = finalizer::reset_container_workspace_to_base_rev(
            &container_id,
            &agent_spec.workdir,
            &initial_base_rev,
        )
        .await?;
        let guest_bin = Path::new("/opt/exo/bin/portia-exo-guest");
        let guest_client = ContainerGuestClient::connect_docker_exec(
            &container_id,
            &agent_spec.workdir,
            guest_bin,
        )
        .await?;
        let sandbox = JjSandbox::init_or_attach(guest_client, WorkspaceLease::default()).await?;
        if let Some(ref mut fin) = finalizer {
            fin.set_base_git_rev(sandbox.base_git_rev());
        }

        let (mut sb, receipt) = run_actor_scheduler_gym_episode_with_options(
            &mut **worker_lease,
            sandbox,
            &episode_id,
            &agent_spec,
            cfg,
            Arc::clone(&bpe_encoder),
            trace_deck,
            GymEpisodeExecOptions {
                kv_slot_prefix: kv_slot_prefix.clone(),
                agent_timeout: Some(timeout_dur),
                drop_slots_on_exit: false,
                defer_staged_bundle_merge: true,
            },
        )
        .await?;

        timer_abort.abort();
        worker_lease.set_episode_deadline(None);
        worker_lease.set_cancellation_token(CancellationToken::new());

        if let Ok(mut guard) = recorded_turns_for_cleanup.lock() {
            *guard = receipt.turn_records.clone();
        }

        let mut visit48_sidecar_path: Option<PathBuf> = None;
        if let Some(ref sidecar_dir) = cfg.visit48_sidecar_dir {
            std::fs::create_dir_all(sidecar_dir)?;
            let sidecar_target =
                sidecar_dir.join(format!("{}.visit48.safetensors", agent_spec.task_id));
            let all_visits: Vec<VisitStepIndex> = (0usize..48).map(VisitStepIndex::new).collect();
            let flattened = flatten_token_tape(&receipt.final_root_context_tree);
            let root_slot = ActorSchedulerConfig {
                kv_slot_prefix: kv_slot_prefix.clone(),
                ..ActorSchedulerConfig::default()
            }
            .resolve_actor_kv_slot(&ActorNodeId::root());
            // P3 §1.3 Fix: Select an isolated reset-clean capture slot so `flattened.spans` runs
            // strictly at `position_ids = 0..L` rather than appending `[Episode]+[Episode]` at `L..2L`!
            let cap_slot = format!("{root_slot}__v48cap");
            worker_lease.select_kv_slot(&cap_slot);
            let _ = worker_lease.reset_session();
            let sidecar_res = worker_lease.capture_visit48_sidecar(
                sidecar_target,
                all_visits,
                flattened.spans,
                16,
            );
            let _ = worker_lease.drop_kv_slot(&cap_slot);
            let sidecar_out = sidecar_res?;
            visit48_sidecar_path = Some(sidecar_out.output_safetensors_path);
        }

        let mut sibling_mining: Option<SiblingMiningReceipt> = None;
        let mut pre_computed_verifier: Option<(GymVerifierReceipt, String)> = None;

        if cfg.mine_siblings_k > 0 {
            let _ = tokio::time::timeout(
                Duration::from_secs(20),
                sb.extract_git_patch_against_base(),
            )
            .await;
            let pre_exported = finalizer::export_clean_container_patch(
                &container_id,
                &agent_spec.workdir,
                sb.base_git_rev(),
            )
            .await?;
            if let Some(parent) = patch_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)?;
            }
            let pre_patch_sha256 = hex::encode(Sha256::digest(&pre_exported.unified_diff));
            std::fs::write(&patch_path, &pre_exported.unified_diff)?;

            let ver_rec = run_separate_verifier_container_with_tasks_dir(
                &verifier_spec,
                &patch_path,
                cfg.deepswe_tasks_dir.as_deref(),
            )
            .await?;
            let verifier_failed = ver_rec.verdict != GymVerifierVerdict::Passed;
            pre_computed_verifier = Some((ver_rec, pre_patch_sha256));

            if verifier_failed {
                if let (Some(last_turn), Some(pre_state)) = (
                    receipt.turn_records.last(),
                    receipt.last_turn_pre_state.as_ref(),
                ) {
                    if is_turn_kv_slot_live_for_mining(last_turn)
                        && sb.select_actor(&last_turn.actor_id).is_ok()
                    {
                        let slot_cfg = ActorSchedulerConfig {
                            kv_slot_prefix: kv_slot_prefix.clone(),
                            ..ActorSchedulerConfig::default()
                        };
                        let slot = slot_cfg
                            .resolve_actor_kv_slot(&ActorNodeId(last_turn.actor_id.clone()));
                        worker_lease.select_kv_slot(slot.as_str());
                        let pre_snap_id =
                            SnapshotId::new(format!("{slot}_pre_t{}", last_turn.turn_id.0));
                        let prefix_unchanged_tokens =
                            flatten_token_tape(&pre_state.context_tree).total_tokens;
                        let baseline_turn_spans: Vec<ReplaySuffixSpan> =
                            if last_turn.actor_id == ActorId::root() {
                                receipt
                                    .final_root_context_tree
                                    .children
                                    .iter()
                                    .find_map(|c| match &c.label {
                                        ContextNode::TurnRecord(tr)
                                            if tr.turn_id == last_turn.turn_id =>
                                        {
                                            if tr.action_spans.is_empty() {
                                                Some(vec![ReplaySuffixSpan {
                                                    bank: tr.action_bank,
                                                    pen: tr.action_pen,
                                                    token_ids: tr.action_tokens.as_slice().to_vec(),
                                                }])
                                            } else {
                                                Some(
                                                    tr.action_spans
                                                        .iter()
                                                        .map(|rs| ReplaySuffixSpan {
                                                            bank: rs.bank,
                                                            pen: rs.pen,
                                                            token_ids: rs
                                                                .token_ids
                                                                .as_slice()
                                                                .to_vec(),
                                                        })
                                                        .collect(),
                                                )
                                            }
                                        }
                                        _ => None,
                                    })
                                    .unwrap_or_default()
                            } else {
                                Vec::new()
                            };
                        let pre_epistemic = pre_state.epistemic.clone();
                        let vault_opt = (!is_remote_stdio).then_some(artifacts_root);
                        match mine_visit41_siblings_at_turn_with_arm(
                            &mut sb,
                            &mut **worker_lease,
                            pre_state,
                            last_turn.turn_id,
                            &last_turn.pre_turn_jj_op_id,
                            &pre_snap_id,
                            prefix_unchanged_tokens,
                            &receipt.last_turn_tokens,
                            baseline_turn_spans,
                            cfg.mine_siblings_k,
                            cfg.seed,
                            InklingDiscoveryArm::Deflated,
                            true,
                            &Visit41WhiteningSpec::default(),
                            tokenizer_harness,
                            vault_opt,
                            async |_sb, _idx, _ch, call_opt, _payload, outcome_opt| {
                                Ok(is_verified_nonempty_diff_sibling_outcome(
                                    &pre_epistemic,
                                    call_opt.as_ref(),
                                    outcome_opt.as_ref(),
                                ))
                            },
                        )
                        .await
                        {
                            Ok(mut mined) => {
                                mined.baseline_held_out_h0_pass = Some(false);
                                sibling_mining = Some(mined);
                            }
                            Err(err) if is_evicted_subagent_slot_error(&last_turn.actor_id, &err) => {
                                sibling_mining = None;
                            }
                            Err(err) => {
                                let _ = sb.select_actor(&ActorId::root());
                                return Err(err);
                            }
                        }
                        let _ = sb.select_actor(&ActorId::root());
                    }
                }
            }
        }

        let fin = finalizer
            .take()
            .expect("finalizer must remain armed until episode completion")
            .with_sandbox(Arc::new(sb));
        let patch_receipt = fin.finalize_shielded().await?;
        Ok(EpisodeBodyOutcome {
            patch_receipt,
            receipt,
            sibling_mining,
            visit48_sidecar_path,
            pre_computed_verifier,
        })
    }
    .await;

    // Unconditionally trigger `scopeguard` slot-prefix cleanup & deadline/token reset now!
    drop(worker_lease);

    let EpisodeBodyOutcome {
        patch_receipt,
        mut receipt,
        sibling_mining,
        visit48_sidecar_path,
        pre_computed_verifier,
    } = match episode_body_res {
        Ok(outcome) => outcome,
        Err(err) => {
            if let Some(fin) = finalizer.take() {
                let _ = fin.finalize_shielded().await;
            }
            return Err(err);
        }
    };

    // Mirror latest completed attempt artifacts into `<artifacts_root>/<task_id>/` while preserving
    // immutable attempt-keyed `<artifacts_root>/<episode_id>/` paths in `patch_receipt` (`B12`).
    if patch_receipt.patch_path.is_file() {
        let _ = std::fs::create_dir_all(&task_compat_dir);
        let _ = std::fs::copy(
            &patch_receipt.patch_path,
            task_compat_dir.join("model.patch"),
        );
        if let Some(ref arch) = patch_receipt.jj_replay_archive_path {
            if arch.is_file() {
                let _ = std::fs::copy(arch, task_compat_dir.join(JJ_REPLAY_ARCHIVE_FILENAME));
            }
        }
    }

    // B9: Reuse `pre_computed_verifier` ONLY when the finalized `patch_receipt.patch_path` bytes
    // match the SHA-256 of the preliminary patch that was graded before sibling mining!
    let final_patch_sha256 = std::fs::read(&patch_receipt.patch_path)
        .ok()
        .map(|bytes| hex::encode(Sha256::digest(&bytes)));
    let verifier_receipt = match pre_computed_verifier {
        Some((vr, pre_sha)) if final_patch_sha256.as_deref() == Some(pre_sha.as_str()) => Some(vr),
        _ => Some(
            run_separate_verifier_container_with_tasks_dir(
                &verifier_spec,
                &patch_receipt.patch_path,
                cfg.deepswe_tasks_dir.as_deref(),
            )
            .await?,
        ),
    };

    let episode_passed = verifier_receipt
        .as_ref()
        .map(|vr| vr.verdict == GymVerifierVerdict::Passed);

    if let Some(deck) = trace_deck {
        let (reward_opt, verdict_str) = match &verifier_receipt {
            Some(vr) => (
                Some(vr.reward),
                Some(match vr.verdict {
                    GymVerifierVerdict::Passed => "passed",
                    GymVerifierVerdict::Failed => "failed",
                }),
            ),
            None => (None, None),
        };
        deck.finish_episode(
            &episode_id,
            receipt.total_turns_executed,
            receipt.final_root_epistemic.posture,
            reward_opt,
            verdict_str,
        )
        .await?;
    }

    if let (Some(stage_dir), Some(bundle_dir)) =
        (episode_staging_dir.as_deref(), cfg.capture_bundle_dir.as_deref())
    {
        let (_merged_paths, id_remap) = finalize_and_merge_staged_episode_d1_bundle(
            stage_dir,
            bundle_dir,
            &episode_id,
            &agent_spec.task_id,
            cfg.arm,
            &[ExoAnchorKind::CotEndHandoff],
            &mut receipt.turn_records,
            episode_passed,
        )?;
        if let Some(deck) = trace_deck {
            deck.remap_episode_visit41_anchor_ids(&episode_id, &id_remap)
                .await?;
        }
    }

    let mut packet = build_gym_forensic_packet(
        &agent_spec.task_id,
        receipt.total_turns_executed,
        receipt.final_root_epistemic,
        patch_receipt,
        verifier_receipt,
        visit48_sidecar_path,
    );
    packet.episode_id = Some(episode_id);
    packet.initial_root_episode_state = Some(receipt.initial_root_episode_state);
    packet.episode_replay_tapes = receipt.episode_replay_tapes;
    packet.actor_turn_records = receipt.turn_records;
    packet.sibling_mining = sibling_mining;
    Ok(packet)
}

fn parse_cuda_visible_devices_shards() -> Vec<String> {
    let Ok(raw) = std::env::var("CUDA_VISIBLE_DEVICES") else {
        return Vec::new();
    };
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "-1")
        .map(str::to_owned)
        .collect()
}

/// Execute `portia-lab gym` (`--import-from-deepswe` offline manifest export or containerized task sweep).
pub fn run_gym_command(cfg: &GymRunConfig) -> Result<GymSweepReport, GymError> {
    if let Some(ref deepswe_root) = cfg.import_from_deepswe {
        let manifest =
            import_deepswe_manifest(deepswe_root, cfg.deepswe_split_json.as_deref())?;
        if let Some(ref manifest_out) = cfg.manifest_json {
            if let Some(parent) = manifest_out.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)?;
            }
            let pretty = serde_json::to_string_pretty(&manifest)?;
            std::fs::write(manifest_out, pretty)?;
        }
        let selected = manifest.select_tasks_with_vault_guard(&cfg.suite, cfg.unseal_blind_83)?;
        return Ok(GymSweepReport {
            schema_version: GYM_SWEEP_REPORT_SCHEMA_VERSION.to_string(),
            model: cfg.model.clone(),
            suite: cfg.suite.clone(),
            total_tasks: selected.len(),
            passed_tasks: 0,
            pass_rate: 0.0,
            episodes: Vec::new(),
            errored_tasks: Vec::new(),
        });
    }

    let manifest_path = cfg.manifest_json.as_deref().ok_or_else(|| GymManifestError::Io {
        path: "<missing --manifest-json>".to_string(),
        source: std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "portia-lab gym requires --manifest-json <PATH> or --import-from-deepswe <DIR>",
        ),
    })?;

    let manifest = load_gym_manifest_json(manifest_path)?;
    let all_tasks = manifest.select_tasks_with_vault_guard(&cfg.suite, cfg.unseal_blind_83)?;
    let ordered_task_ids: Vec<String> = all_tasks.iter().map(|t| t.task_id.clone()).collect();

    let completed_by_id = if cfg.resume {
        match cfg.out_json.as_deref() {
            Some(out_p) => load_resumable_completed_episodes(&episodes_jsonl_path_for_out_json(out_p))
                .map_err(|e| GymError::Io(std::io::Error::other(e.to_string())))?,
            None => std::collections::BTreeMap::new(),
        }
    } else {
        std::collections::BTreeMap::new()
    };

    let tasks: Vec<DeepSweTaskSpec> = all_tasks
        .into_iter()
        .filter(|t| !completed_by_id.contains_key(&t.task_id))
        .collect();

    if tasks.is_empty() {
        let skipped_report = assemble_gym_sweep_report(
            &cfg.model,
            &cfg.suite,
            &ordered_task_ids,
            &completed_by_id,
            &std::collections::BTreeMap::new(),
        );
        if let Some(ref out_p) = cfg.out_json {
            write_json_atomic_persist(out_p, &skipped_report)
                .map_err(|e| GymError::Io(std::io::Error::other(e.to_string())))?;
        }
        return Ok(skipped_report);
    }

    if cfg.agent_timeout_secs_override == Some(0) {
        return Err(GymError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "--agent-timeout-secs must be > 0",
        )));
    }

    if cfg.tokenizer_json.is_some() {
        let _ = resolve_plain_bpe_encoder(&cfg.model, cfg.tokenizer_json.as_deref())?;
    }

    // Episode-0 fail-closed preflight BEFORE spawning/connecting any GPU worker!
    run_on_lab_runtime(async {
        preflight_gym_containers(&tasks, cfg.deepswe_tasks_dir.as_deref())
            .await
            .map_err(anyhow::Error::new)
    })
    .map_err(|err| match err.downcast::<GymError>() {
        Ok(gym_err) => gym_err,
        Err(other) => GymError::Io(std::io::Error::other(other.to_string())),
    })?;

    let verified_bins_dir = resolve_and_verify_exo_static_bins_dir()?;
    let (bpe_encoder, tok_harness, _tok_path) =
        resolve_plain_bpe_encoder(&cfg.model, cfg.tokenizer_json.as_deref())?;
    let tok_harness_arc = Arc::new(tok_harness);
    let raw_eff_jobs = cfg.jobs.max(1).min(tasks.len().max(1));

    let artifacts_root = match &cfg.out_json {
        Some(out_p) => {
            let out_parent = out_p
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            out_parent.join("gym_patches")
        }
        None => tempfile::tempdir()?.keep(),
    };
    std::fs::create_dir_all(&artifacts_root)?;

    let mut cfg_with_sweep = cfg.clone();
    if cfg_with_sweep.sweep_id.is_none() {
        cfg_with_sweep.sweep_id = Some(Uuid::new_v4().to_string());
    }
    let sweep_lease = SweepLeaseId::from_seed_or_random(cfg_with_sweep.sweep_id.as_deref());
    let cfg_arc = Arc::new(cfg_with_sweep);
    let bins_arc = Arc::new(verified_bins_dir);
    let artifacts_arc = Arc::new(artifacts_root);

    let endpoint_spec = cfg.worker_endpoint_spec().map_err(|e| {
        GymError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            e.to_string(),
        ))
    })?;
    let (http_url_opt, custom_stdio_cmd_opt) = match endpoint_spec {
        WorkerEndpointSpec::ManagedLocalStdio => (None, None),
        WorkerEndpointSpec::CustomShellStdio(cmd) => (None, Some(cmd)),
        WorkerEndpointSpec::ResidentHttp(url) => (Some(url), None),
    };
    let cuda_shards = parse_cuda_visible_devices_shards();
    let has_multi_gpu_sharding =
        http_url_opt.is_none() && custom_stdio_cmd_opt.is_none() && cuda_shards.len() >= 2;
    let share_single_worker =
        http_url_opt.is_some() || (raw_eff_jobs > 1 && !has_multi_gpu_sharding);
    let eff_jobs = if share_single_worker && http_url_opt.is_none() {
        raw_eff_jobs.min(2)
    } else {
        raw_eff_jobs
    };

    let report: GymSweepReport = run_on_lab_runtime(async {
        let trace_deck = Arc::new(
            GymTraceDeck::open(
                cfg_arc.turns_stream_jsonl.as_deref(),
                cfg_arc.sqlite_trace_db.as_deref(),
            )
            .await?,
        );

        let workers: Vec<(usize, ConfiguredWorkerClient)> = if let Some(ref http_url) = http_url_opt
        {
            let cfg_http = Arc::clone(&cfg_arc);
            let url_owned = http_url.clone();
            let base_http = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
                let launch_opts = WorkerLaunchOptions {
                    model_family: Some(ModelFamily::INKLING_2_MINI_ID.to_string()),
                    allow_cartridge_model_mismatch: false,
                    trace_jsonl: cfg_http.trace_jsonl.clone(),
                };
                let cart_spec = cfg_http.cartridge_request_spec();
                let cart_path = cart_spec.as_sentinel_or_path();
                let cart_label =
                    resolve_default_cartridge_label_for_model(&cfg_http.model, cart_path);
                let client = connect_configured_http_worker(
                    &cfg_http.model,
                    cart_path,
                    &url_owned,
                    &cart_label,
                    false,
                    &launch_opts,
                )?;
                Ok(client)
            })
            .await
            .map_err(|e| anyhow::anyhow!("HTTP worker connect panicked: {e}"))??;

            (0..eff_jobs)
                .map(|slot| {
                    (
                        slot,
                        ConfiguredWorkerClient::Http(
                            base_http.fork_kv_slot(sweep_lease.gym_job_root_slot(slot)),
                        ),
                    )
                })
                .collect()
        } else if share_single_worker {
            let cfg_shared = Arc::clone(&cfg_arc);
            let stdio_cmd_shared = custom_stdio_cmd_opt.clone();
            let single_stdio = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
                let launch_opts = WorkerLaunchOptions {
                    model_family: Some(ModelFamily::INKLING_2_MINI_ID.to_string()),
                    allow_cartridge_model_mismatch: false,
                    trace_jsonl: cfg_shared.trace_jsonl.clone(),
                };
                let cart_spec = cfg_shared.cartridge_request_spec();
                let cart_path = cart_spec.as_sentinel_or_path();
                let cart_label =
                    resolve_default_cartridge_label_for_model(&cfg_shared.model, cart_path);
                let w = spawn_configured_worker(
                    &cfg_shared.model,
                    cart_path,
                    stdio_cmd_shared.as_deref(),
                    &cart_label,
                    false,
                    &launch_opts,
                )?;
                Ok(w)
            })
            .await
            .map_err(|e| anyhow::anyhow!("shared stdio worker spawn panicked: {e}"))??;

            let shared_arc = Arc::new(Mutex::new(single_stdio));
            (0..eff_jobs)
                .map(|slot| {
                    (
                        slot,
                        ConfiguredWorkerClient::SharedStdio(SharedStdioWorkerHandle::new(
                            Arc::clone(&shared_arc),
                            sweep_lease.gym_job_root_slot(slot),
                        )),
                    )
                })
                .collect()
        } else {
            let cfg_spawn = Arc::clone(&cfg_arc);
            let stdio_cmd_spawn = custom_stdio_cmd_opt.clone();
            let shards = cuda_shards.clone();
            let actual_pool_jobs = if shards.len() >= 2 {
                eff_jobs.min(shards.len())
            } else {
                eff_jobs
            };
            prewarm_workers(actual_pool_jobs, move |slot, total_jobs| {
                let slot_trace =
                    worker_slot_trace_jsonl(cfg_spawn.trace_jsonl.as_deref(), slot, total_jobs);
                let launch_opts = WorkerLaunchOptions {
                    model_family: Some(ModelFamily::INKLING_2_MINI_ID.to_string()),
                    allow_cartridge_model_mismatch: false,
                    trace_jsonl: slot_trace,
                };
                let cart_spec = cfg_spawn.cartridge_request_spec();
                let cart_path = cart_spec.as_sentinel_or_path();
                let cart_label =
                    resolve_default_cartridge_label_for_model(&cfg_spawn.model, cart_path);
                let w = if shards.len() >= 2 {
                    let gpu_id = &shards[slot % shards.len()];
                    let (py_bin, argv) =
                        portia_runtime::resolve_default_worker_argv(&cfg_spawn.model, cart_path)?;
                    let mut cmd_str = format!("CUDA_VISIBLE_DEVICES={gpu_id} {py_bin:?}");
                    for arg in argv {
                        cmd_str.push(' ');
                        cmd_str.push_str(&format!("{arg:?}"));
                    }
                    let mut w = spawn_configured_worker(
                        &cfg_spawn.model,
                        cart_path,
                        Some(&cmd_str),
                        &cart_label,
                        false,
                        &launch_opts,
                    )?;
                    w.set_remote_worker(false);
                    w
                } else {
                    spawn_configured_worker(
                        &cfg_spawn.model,
                        cart_path,
                        stdio_cmd_spawn.as_deref(),
                        &cart_label,
                        false,
                        &launch_opts,
                    )?
                };
                Ok(ConfiguredWorkerClient::Stdio(w))
            })
            .await?
        };

        let cfg_work = Arc::clone(&cfg_arc);
        let bpe_work = Arc::clone(&bpe_encoder);
        let tok_work = Arc::clone(&tok_harness_arc);
        let bins_work = Arc::clone(&bins_arc);
        let art_work = Arc::clone(&artifacts_arc);
        let deck_work = Arc::clone(&trace_deck);
        let lease_work = sweep_lease.clone();

        let (final_rep, _returned_workers) = execute_fault_isolated_gym_tasks(
            workers,
            ordered_task_ids,
            completed_by_id,
            tasks,
            cfg_arc.model.clone(),
            cfg_arc.suite.clone(),
            cfg_arc.out_json.clone(),
            cfg_arc.failures_jsonl.clone(),
            cfg_arc.resume,
            move |worker, slot, task| {
                let cfg_ref = Arc::clone(&cfg_work);
                let bpe_ref = Arc::clone(&bpe_work);
                let tok_ref = Arc::clone(&tok_work);
                let bins_ref = Arc::clone(&bins_work);
                let art_ref = Arc::clone(&art_work);
                let deck_ref = Arc::clone(&deck_work);
                let prefix_opt = Some(lease_work.gym_job_slot_prefix(slot));
                run_on_lab_runtime(async move {
                    let pkt = run_single_gym_task_with_worker(
                        worker,
                        task,
                        &cfg_ref,
                        bpe_ref,
                        Some(tok_ref.as_ref()),
                        Some(bins_ref.as_path()),
                        &art_ref,
                        Some(deck_ref.as_ref()),
                        prefix_opt,
                    )
                    .await?;
                    Ok(pkt)
                })
            },
        )
        .await?;

        Ok(final_rep)
    })
    .map_err(|err| match err.downcast::<GymError>() {
        Ok(gym_err) => gym_err,
        Err(other) => GymError::Io(std::io::Error::other(other.to_string())),
    })?;

    Ok(report)
}
