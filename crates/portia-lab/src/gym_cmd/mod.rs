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
    archive_local_jj_replay, restore_jj_replay_archive, FinalizedPatchReceipt, GymEpisodeFinalizer,
    JJ_REPLAY_ARCHIVE_FILENAME,
};
pub use forensics::{build_gym_forensic_packet, GymEpisodeForensicPacket};
pub use manifest::{
    compute_dev_split_sha256, compute_tests_dir_sha16, import_deepswe_manifest,
    load_gym_manifest_json, DeepSweTaskManifest, DeepSweTaskSpec, GymSuiteFilter,
    CANARY_5_TASK_IDS, DEEPSWE_MANIFEST_SCHEMA_VERSION, FROZEN_DEEPSWE_DEV30_SHA256,
};
pub use partition::{
    canonical_deepswe_113_vault, classify_repo_ecosystem, extract_repo_slug,
    partition_tasks_leave_repo_out, rewrite_prompt_git_to_jj, RepoDisjointVaultPartition,
    RepoEcosystem, ALL_DEEPSWE_113_TASK_IDS, DEFAULT_VAULT_SPLIT_SEED, EXO_JJ_WORKSPACE_GUIDANCE,
    LEAVE_REPO_OUT_FOLD_COUNT,
};
pub use trace_deck::{
    append_orthonormal_visit41_direction, append_orthonormal_visit41_direction_whitened,
    bisect_jj_milestones, build_deflation_wire_spec_safetensors, compute_k_div_first_diff,
    detect_turn_first_unforced_locus, extract_jj_milestones_from_turns,
    mine_visit41_siblings_at_turn, mine_visit41_siblings_at_turn_with_options,
    mine_visit41_siblings_at_turn_with_vault, persist_deflation_basis_safetensors,
    read_deflation_basis_safetensors, visit41_site_coord, write_episode_anchors_parquet,
    ExoEpisodeRow, GymTraceDeck, JjBisectOutcome, JjMilestoneNode, MinedSiblingRollout,
    SiblingMiningReceipt, Visit41WhiteningSpec,
};
pub use verifier::{
    ensure_cached_verifier_image, extract_ctrf_failed_tests, parse_verifier_reward_strict,
    run_separate_verifier_container, CtrfFailedTest, GymVerifierReceipt, GymVerifierVerdict,
};

use crate::worker_pool::{
    prewarm_workers, run_on_lab_runtime, run_with_prewarmed_workers, worker_slot_trace_jsonl,
};
use lark_bpe_proptest::TokenizerHarness;
use portia_compiler::model_identity::WorkerLaunchOptions;
use portia_compiler::numerics::hf_cache::find_latest_hf_snapshot;
use portia_core::coords::VisitStepIndex;
use portia_core::exo::{ExoAnchorKind, PlainBpeTokens, SnapshotId};
use portia_core::TmlReasoningEffort;
use portia_exo::scheduler::{
    ActorNodeId, ActorScheduler, ActorSchedulerConfig, ActorTurnStreamRecord, SchedulerRunReceipt,
};
use portia_exo::{
    advance, flatten_token_tape, resolve_tokenizer_json_for_model, ActorId, ContainerGuestClient,
    ExoEpistemicState, ExoToolCall, ExoToolOutcome, ExoTransitionEvent, GuestExecPort,
    HfPlainBpeEncoder, JjSandbox, PlainBpeEncoder, WorkspaceLease, WorktreePosture,
};
use portia_runtime::{
    connect_configured_http_worker, is_http_worker_url, is_remote_worker_target,
    resolve_default_cartridge_label_for_model, spawn_configured_worker, ConfiguredWorkerClient,
    SharedStdioWorkerHandle, WorkerTransport,
};
use serde::{Deserialize, Serialize};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::process::Command;

/// Schema version tag emitted in [`GymSweepReport`].
pub const GYM_SWEEP_REPORT_SCHEMA_VERSION: &str = "portia-gym-report-v1";

/// Required dereferenced static-`musl` ELF binaries inside `/opt/exo/bin` (`0` symlinks, `0` `PT_INTERP`).
pub const REQUIRED_EXO_STATIC_BINS: [&str; 4] = ["portia-exo-guest", "jj", "rg", "fd"];

const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
const ELF_PT_INTERP: u32 = 3;

static GYM_CONTAINER_SEQ: AtomicU64 = AtomicU64::new(1);

const fn default_gym_seed() -> u64 {
    DEFAULT_VAULT_SPLIT_SEED
}

/// CLI execution configuration for `portia-lab gym`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GymRunConfig {
    pub manifest_json: Option<PathBuf>,
    pub import_from_deepswe: Option<PathBuf>,
    pub deepswe_split_json: Option<PathBuf>,
    pub suite: GymSuiteFilter,
    pub model: String,
    pub cartridge: Option<PathBuf>,
    pub worker_cmd: Option<String>,
    #[serde(default)]
    pub worker_url: Option<String>,
    pub effort: TmlReasoningEffort,
    pub max_turns: usize,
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
}

impl Default for GymRunConfig {
    fn default() -> Self {
        Self {
            manifest_json: None,
            import_from_deepswe: None,
            deepswe_split_json: None,
            suite: GymSuiteFilter::Canary5,
            model: "thinkingmachines/Inkling-2-Mini".to_string(),
            cartridge: None,
            worker_cmd: None,
            worker_url: None,
            effort: TmlReasoningEffort::XHigh099,
            max_turns: 40,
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
        }
    }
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
    if !src.is_file() {
        return Err(GymError::InvalidStaticBinsBundle {
            path: src.display().to_string(),
            detail: format!("missing source binary for `{bin_name}`"),
        });
    }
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
        f.sync_all()?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755))?;
    }
    std::fs::rename(&tmp, &target)?;
    Ok(target)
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

/// Resolve and strictly verify the static-`musl` `/opt/exo/bin` bundle directory, auto-staging into
/// `target/exo-static-bins` when `EXO_STATIC_TOOLS_DIR` / `EXO_STATIC_BINS_DIR` and
/// `target/x86_64-unknown-linux-musl/release/portia-exo-guest` are available, and failing closed
/// otherwise (`Alpha P0-1`).
pub fn resolve_and_verify_exo_static_bins_dir() -> Result<PathBuf, GymError> {
    if let Ok(raw) = std::env::var("PORTIA_EXO_BINS_DIR") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            verify_exo_static_bins_dir(&p)?;
            return Ok(p);
        }
    }

    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .unwrap_or_else(|| Path::new("."));
    let default_bundle = ws_root.join("target/exo-static-bins");
    let musl_guest = ws_root.join("target/x86_64-unknown-linux-musl/release/portia-exo-guest");

    for env_key in ["EXO_STATIC_TOOLS_DIR", "EXO_STATIC_BINS_DIR"] {
        if let Ok(raw) = std::env::var(env_key) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                let candidate = PathBuf::from(trimmed);
                if verify_exo_static_bins_dir(&candidate).is_ok() {
                    return Ok(candidate);
                }
                if candidate.is_dir() && musl_guest.is_file() {
                    return stage_static_exo_bins_dir(&candidate, &musl_guest, &default_bundle);
                }
            }
        }
    }

    if default_bundle.is_dir() {
        verify_exo_static_bins_dir(&default_bundle)?;
        return Ok(default_bundle);
    }

    Err(GymError::InvalidStaticBinsBundle {
        path: default_bundle.display().to_string(),
        detail: "no verified static-musl /opt/exo/bin bundle found; set PORTIA_EXO_BINS_DIR or stage target/exo-static-bins via nix/static-bins.nix".to_string(),
    })
}

/// Resolve `tokenizer.json` for `model` from a local file/checkpoint directory or HuggingFace Hub
/// cache and load [`HfPlainBpeEncoder`], failing closed with [`GymError::TokenizerResolution`] if
/// `tokenizer.json` cannot be found or parsed.
pub fn resolve_plain_bpe_encoder_for_model(
    model: &str,
) -> Result<(Arc<dyn PlainBpeEncoder>, PathBuf), GymError> {
    let tok_path = resolve_tokenizer_json_for_model(model)
        .or_else(|| find_latest_hf_snapshot(model).map(|dir| dir.join("tokenizer.json")))
        .filter(|p| p.is_file())
        .ok_or_else(|| GymError::TokenizerResolution {
            model: model.to_string(),
            detail: "no tokenizer.json found in local path or HuggingFace Hub cache".to_string(),
        })?;
    let encoder =
        HfPlainBpeEncoder::from_file(&tok_path).map_err(|err| GymError::TokenizerResolution {
            model: model.to_string(),
            detail: err.to_string(),
        })?;
    Ok((Arc::new(encoder), tok_path))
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

fn outcome_to_transition_event(
    call: &ExoToolCall,
    outcome: &ExoToolOutcome,
    sealed_checkpoints: u32,
    collapsible_turns: u32,
) -> ExoTransitionEvent {
    match outcome {
        ExoToolOutcome::ModelError { channel, .. } => ExoTransitionEvent::ModelVisibleError {
            channel: *channel,
        },
        ExoToolOutcome::Ok {
            tracked_tree_mutated,
            tracked_diff_nonempty_vs_base,
            verification_passed,
            ..
        } => match call {
            ExoToolCall::Read(_) => ExoTransitionEvent::ReadCompleted,
            ExoToolCall::Rg(_) => ExoTransitionEvent::RgCompleted,
            ExoToolCall::Edit(_) => ExoTransitionEvent::EditApplied {
                tracked_diff_nonempty_vs_base: *tracked_diff_nonempty_vs_base,
            },
            ExoToolCall::Bash(_) => ExoTransitionEvent::BashCompleted {
                exit_ok: outcome.command_succeeded(),
                tracked_tree_mutated_during_cmd: *tracked_tree_mutated,
                tracked_diff_nonempty_vs_base: *tracked_diff_nonempty_vs_base,
            },
            ExoToolCall::Python(_) => ExoTransitionEvent::PythonCompleted {
                exit_ok: outcome.command_succeeded(),
                tracked_tree_mutated_during_cmd: *tracked_tree_mutated,
                tracked_diff_nonempty_vs_base: *tracked_diff_nonempty_vs_base,
            },
            ExoToolCall::Fold(_) => ExoTransitionEvent::FoldCompleted {
                remaining_collapsible_turns: collapsible_turns,
            },
            ExoToolCall::Commit(_) => ExoTransitionEvent::CommitSealed {
                tracked_diff_nonempty_vs_base: *tracked_diff_nonempty_vs_base,
                sealed_checkpoints_available: sealed_checkpoints,
            },
            ExoToolCall::Rewind(_) => ExoTransitionEvent::RewindRestored {
                restored_posture: if !*tracked_diff_nonempty_vs_base {
                    WorktreePosture::Clean
                } else if *verification_passed {
                    WorktreePosture::VerifiedDiff
                } else {
                    WorktreePosture::DirtyUnverified
                },
                sealed_checkpoints_available: sealed_checkpoints,
                remaining_collapsible_turns: collapsible_turns,
            },
            ExoToolCall::Fork(req) => ExoTransitionEvent::ForkSpawned {
                spawned_children: u32::try_from(req.subtasks.as_slice().len()).unwrap_or(1),
            },
            ExoToolCall::MsgSubagent(_) => ExoTransitionEvent::MsgSubagentSent,
            ExoToolCall::MsgParent(_) => ExoTransitionEvent::MsgParentSent,
            ExoToolCall::Escalate(_) => ExoTransitionEvent::Escalated,
            ExoToolCall::Respond(_) => ExoTransitionEvent::RespondSubmitted,
        },
    }
}

/// Strictly grade a `t - 1` counterfactual sibling turn as `passed` ONLY when it executes a
/// verification-bearing opcode (`Commit`, `Bash`, `Python`, `Rewind`, or `Respond` — NEVER a plain
/// `Read`, `Rg`, `Edit`, or `Fold`) and transitions `pre_epistemic` to
/// [`WorktreePosture::VerifiedDiff`] on a non-empty tracked diff (`Spec 02 §3.2`).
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
        call_val,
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
    task: &DeepSweTaskSpec,
    cfg: &GymRunConfig,
    bpe_encoder: Arc<dyn PlainBpeEncoder>,
    trace_deck: Option<&GymTraceDeck>,
    exec_opts: GymEpisodeExecOptions,
) -> Result<(JjSandbox<P>, SchedulerRunReceipt), GymError>
where
    P: GuestExecPort,
    W: WorkerTransport + ?Sized,
{
    let rewritten_goal = rewrite_prompt_git_to_jj(&task.instruction_markdown);
    let base_rev = sandbox.base_git_rev().to_string();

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
        capture_bundle_dir: cfg.capture_bundle_dir.clone(),
        capture_anchor_kinds: if cfg.capture_bundle_dir.is_some() {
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
        &rewritten_goal,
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

    let is_remote = is_remote_worker_target(cfg.worker_cmd.as_deref(), cfg.worker_url.as_deref());
    if !is_remote {
        if let Some(vault_parent) = cfg
            .turns_stream_jsonl
            .as_deref()
            .and_then(Path::parent)
            .filter(|p| !p.as_os_str().is_empty())
            .or_else(|| {
                cfg.out_json
                    .as_deref()
                    .and_then(Path::parent)
                    .filter(|p| !p.as_os_str().is_empty())
            })
        {
            scheduler = scheduler.with_deflation_vault_dir(vault_parent);
        }
    }

    let mut step_err: Option<GymError> = None;
    while !scheduler.is_root_terminal()
        && scheduler.total_turns_executed() < sched_cfg.max_total_turns
    {
        if let Some(dl) = deadline {
            if tokio::time::Instant::now() >= dl {
                break;
            }
        }
        let prev_count = scheduler.turn_records().len();

        let step_res: Result<bool, GymError> = async {
            let batched = match deadline {
                Some(dl) => {
                    let rem = dl.saturating_duration_since(tokio::time::Instant::now());
                    if rem.is_zero() {
                        return Ok(false);
                    }
                    match tokio::time::timeout(rem, scheduler.step_runnable_siblings_batched(worker))
                        .await
                    {
                        Ok(res) => res?,
                        Err(_) => return Ok(false),
                    }
                }
                None => scheduler.step_runnable_siblings_batched(worker).await?,
            };

            if !batched.is_empty() {
                return Ok(true);
            }

            match deadline {
                Some(dl) => {
                    let rem = dl.saturating_duration_since(tokio::time::Instant::now());
                    if rem.is_zero() {
                        return Ok(false);
                    }
                    match tokio::time::timeout(rem, scheduler.step_next_turn(worker)).await {
                        Ok(res) => Ok(res?.is_some()),
                        Err(_) => Ok(false),
                    }
                }
                None => Ok(scheduler.step_next_turn(worker).await?.is_some()),
            }
        }
        .await;

        if let Some(deck) = trace_deck {
            if scheduler.turn_records().len() > prev_count {
                let records: Vec<ActorTurnStreamRecord> =
                    scheduler.turn_records()[prev_count..].to_vec();
                for rec in &records {
                    if let Err(e) = deck.record_turn(episode_id, rec).await {
                        step_err = Some(e);
                        break;
                    }
                }
            }
        }

        if step_err.is_some() {
            break;
        }
        match step_res {
            Ok(true) => {}
            Ok(false) => break,
            Err(err) => {
                step_err = Some(err);
                break;
            }
        }
    }

    let receipt = scheduler.run_receipt()?;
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

    Ok((scheduler.into_sandbox(), receipt))
}

/// Drive a multi-actor `Exo` coding episode via [`ActorScheduler`] over any [`GuestExecPort`] and
/// [`WorkerTransport`], rewriting trailing Git instructions to `jj` and streaming every turn to
/// `turns_stream.jsonl` + SQLite (`exo_episodes`, `exo_turns`).
pub async fn run_actor_scheduler_gym_episode<P, W>(
    worker: &mut W,
    sandbox: JjSandbox<P>,
    episode_id: &str,
    task: &DeepSweTaskSpec,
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

fn drop_episode_kv_slots<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    kv_slot_prefix: Option<&str>,
    turn_records: &[ActorTurnStreamRecord],
) {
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
        let _ = worker.drop_kv_slot(&slot);
    }
}

/// Execute a full containerized `DeepSWE` task episode (`docker run -d --rm --network none` ->
/// `ContainerGuestClient` -> `JjSandbox` -> `ActorScheduler` -> shielded `GymEpisodeFinalizer` ->
/// `run_separate_verifier_container` -> optional `D1` `anchors.parquet` bundle) over any
/// [`WorkerTransport`].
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

    let seq = GYM_CONTAINER_SEQ.fetch_add(1, Ordering::Relaxed);
    let slug: String = task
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
    let episode_id = format!("{}-{seq}", task.task_id);
    let patch_path = artifacts_root.join(&task.task_id).join("model.patch");

    let cpus_str = task.cpus.max(1).to_string();
    let mem_str = format!("{}m", task.memory_mb.max(256));
    let sleep_secs = task.agent_timeout_secs.saturating_add(300).to_string();

    let mut run_cmd = Command::new("docker");
    run_cmd.args([
        "run",
        "-d",
        "--rm",
        "--name",
        &container_id,
        "--network",
        "none",
        "--cpus",
        &cpus_str,
        "--memory",
        &mem_str,
        "-w",
        &task.workdir,
        "-v",
    ]);
    run_cmd.arg(format!("{}:/opt/exo/bin:ro", verified_bins.display()));
    run_cmd
        .arg(&task.task_image)
        .args(["sleep", &sleep_secs])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let launch_out = run_cmd.output().await?;
    if !launch_out.status.success() {
        let stderr_txt = String::from_utf8_lossy(&launch_out.stderr);
        return Err(GymVerifierError::ContainerExec {
            task_id: task.task_id.clone(),
            detail: format!(
                "failed launching task container {container_id}: {}",
                stderr_txt.trim()
            ),
        }
        .into());
    }

    let initial_base_rev = task.base_git_rev.clone().unwrap_or_default();
    let mut finalizer = Some(
        GymEpisodeFinalizer::new(&task.task_id, &container_id, &initial_base_rev, &patch_path)
            .with_workdir(&task.workdir),
    );

    let is_remote = is_remote_worker_target(cfg.worker_cmd.as_deref(), cfg.worker_url.as_deref());

    let episode_body_res: Result<(FinalizedPatchReceipt, SchedulerRunReceipt, Option<SiblingMiningReceipt>, Option<PathBuf>), GymError> = async {
        let guest_bin = Path::new("/opt/exo/bin/portia-exo-guest");
        let guest_client =
            ContainerGuestClient::connect_docker_exec(&container_id, &task.workdir, guest_bin)
                .await?;
        let sandbox = JjSandbox::init_or_attach(guest_client, WorkspaceLease::default()).await?;
        if initial_base_rev.is_empty() {
            if let Some(ref mut fin) = finalizer {
                fin.set_base_git_rev(sandbox.base_git_rev());
            }
        }

        let timeout_dur = Duration::from_secs(task.agent_timeout_secs.max(1));
        let (mut sb, receipt) = run_actor_scheduler_gym_episode_with_options(
            worker,
            sandbox,
            &episode_id,
            &task,
            cfg,
            Arc::clone(&bpe_encoder),
            trace_deck,
            GymEpisodeExecOptions {
                kv_slot_prefix: kv_slot_prefix.clone(),
                agent_timeout: Some(timeout_dur),
                drop_slots_on_exit: false,
            },
        )
        .await?;

        let mut sibling_mining: Option<SiblingMiningReceipt> = None;
        if cfg.mine_siblings_k > 0 {
            if let (Some(last_turn), Some(pre_state)) = (
                receipt.turn_records.last(),
                receipt.last_turn_pre_state.as_ref(),
            ) {
                if !last_turn.outcome_ok
                    || last_turn.posture_after != WorktreePosture::VerifiedDiff
                {
                    let _ = sb.select_actor(&last_turn.actor_id);
                    let slot_cfg = ActorSchedulerConfig {
                        kv_slot_prefix: kv_slot_prefix.clone(),
                        ..ActorSchedulerConfig::default()
                    };
                    let slot = slot_cfg.resolve_actor_kv_slot(&ActorNodeId(last_turn.actor_id.clone()));
                    worker.select_kv_slot(slot.as_str());
                    let pre_snap_id = SnapshotId::new(format!("{slot}_pre_t{}", last_turn.turn_id.0));
                    let prefix_unchanged_tokens =
                        flatten_token_tape(&pre_state.context_tree).total_tokens;
                    let pre_epistemic = pre_state.epistemic.clone();
                    let vault_opt = (!is_remote).then_some(artifacts_root);
                    let mined = mine_visit41_siblings_at_turn_with_vault(
                        &mut sb,
                        worker,
                        pre_state,
                        last_turn.turn_id,
                        &last_turn.pre_turn_jj_op_id,
                        &pre_snap_id,
                        prefix_unchanged_tokens,
                        &receipt.last_turn_tokens,
                        cfg.mine_siblings_k,
                        cfg.seed,
                        &Visit41WhiteningSpec::default(),
                        tokenizer_harness,
                        vault_opt,
                        move |_idx, _ch, call_opt, _payload, outcome_opt, _ws_root| {
                            let verified = is_verified_nonempty_diff_sibling_outcome(
                                &pre_epistemic,
                                call_opt.as_ref(),
                                outcome_opt.as_ref(),
                            );
                            async move { Ok(verified) }
                        },
                    )
                    .await?;
                    let _ = sb.select_actor(&ActorId::root());
                    sibling_mining = Some(mined);
                }
            }
        }

        let mut visit48_sidecar_path: Option<PathBuf> = None;
        if let Some(ref sidecar_dir) = cfg.visit48_sidecar_dir {
            std::fs::create_dir_all(sidecar_dir)?;
            let sidecar_target = sidecar_dir.join(format!("{}.visit48.safetensors", task.task_id));
            let all_visits: Vec<VisitStepIndex> = (0usize..48).map(VisitStepIndex::new).collect();
            let flattened = flatten_token_tape(&receipt.final_root_context_tree);
            let root_slot = ActorSchedulerConfig {
                kv_slot_prefix: kv_slot_prefix.clone(),
                ..ActorSchedulerConfig::default()
            }
            .resolve_actor_kv_slot(&ActorNodeId::root());
            worker.select_kv_slot(root_slot.as_str());
            let sidecar_out = worker.capture_visit48_sidecar(
                sidecar_target,
                all_visits,
                flattened.spans,
                16,
            )?;
            visit48_sidecar_path = Some(sidecar_out.output_safetensors_path);
        }

        drop_episode_kv_slots(worker, kv_slot_prefix.as_deref(), &receipt.turn_records);

        let fin = finalizer
            .take()
            .expect("finalizer must remain armed until episode completion")
            .with_sandbox(Arc::new(sb));
        let patch_receipt = fin.finalize_shielded().await?;
        Ok((patch_receipt, receipt, sibling_mining, visit48_sidecar_path))
    }
    .await;

    let (patch_receipt, receipt, sibling_mining, visit48_sidecar_path) = match episode_body_res {
        Ok(tuple) => tuple,
        Err(err) => {
            drop_episode_kv_slots(worker, kv_slot_prefix.as_deref(), &[]);
            if let Some(fin) = finalizer.take() {
                let _ = fin.finalize_shielded().await;
            }
            return Err(err);
        }
    };

    let verifier_receipt =
        Some(run_separate_verifier_container(&task, &patch_receipt.patch_path).await?);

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

    if let Some(ref bundle_dir) = cfg.capture_bundle_dir {
        let arm_label = cfg
            .cartridge
            .as_deref()
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str())
            .unwrap_or("base");
        write_episode_anchors_parquet(
            bundle_dir,
            &episode_id,
            &task.task_id,
            arm_label,
            &[ExoAnchorKind::CotEndHandoff],
            &receipt.turn_records,
            episode_passed,
        )?;
    }

    let mut packet = build_gym_forensic_packet(
        &task.task_id,
        receipt.total_turns_executed,
        receipt.final_root_epistemic,
        patch_receipt,
        verifier_receipt,
        visit48_sidecar_path,
    );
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
    let tasks = manifest.select_tasks_with_vault_guard(&cfg.suite, cfg.unseal_blind_83)?;
    let verified_bins_dir = resolve_and_verify_exo_static_bins_dir()?;
    let (bpe_encoder, tok_path) = resolve_plain_bpe_encoder_for_model(&cfg.model)?;
    let tok_harness_arc = Arc::new(TokenizerHarness::from_hf_tokenizer_json(&tok_path).ok());
    let eff_jobs = cfg.jobs.max(1).min(tasks.len().max(1));

    let artifacts_temp = tempfile::tempdir()?;
    let artifacts_root = match &cfg.out_json {
        Some(out_p) => out_p
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map_or_else(|| artifacts_temp.path().to_path_buf(), |p| p.join("gym_patches")),
        None => artifacts_temp.path().to_path_buf(),
    };
    std::fs::create_dir_all(&artifacts_root)?;

    let cfg_arc = Arc::new(cfg.clone());
    let bins_arc = Arc::new(verified_bins_dir);
    let artifacts_arc = Arc::new(artifacts_root);

    let http_url_opt = cfg
        .worker_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| {
            cfg.worker_cmd
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty() && is_http_worker_url(s))
                .map(str::to_owned)
        });
    let cuda_shards = parse_cuda_visible_devices_shards();
    let has_multi_gpu_sharding =
        http_url_opt.is_none() && cfg.worker_cmd.is_none() && cuda_shards.len() >= 2;
    let share_single_worker = http_url_opt.is_some() || (eff_jobs > 1 && !has_multi_gpu_sharding);

    let episodes: Vec<GymEpisodeForensicPacket> = run_on_lab_runtime(async {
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
                    model_family: Some("inkling".to_string()),
                    allow_cartridge_model_mismatch: false,
                    trace_jsonl: cfg_http.trace_jsonl.clone(),
                };
                let cart_label = resolve_default_cartridge_label_for_model(
                    &cfg_http.model,
                    cfg_http.cartridge.as_deref(),
                );
                let client = connect_configured_http_worker(
                    &cfg_http.model,
                    cfg_http.cartridge.as_deref(),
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
                            base_http.fork_kv_slot(format!("job{slot}_root")),
                        ),
                    )
                })
                .collect()
        } else if share_single_worker {
            let cfg_shared = Arc::clone(&cfg_arc);
            let single_stdio = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
                let launch_opts = WorkerLaunchOptions {
                    model_family: Some("inkling".to_string()),
                    allow_cartridge_model_mismatch: false,
                    trace_jsonl: cfg_shared.trace_jsonl.clone(),
                };
                let cart_label = resolve_default_cartridge_label_for_model(
                    &cfg_shared.model,
                    cfg_shared.cartridge.as_deref(),
                );
                let w = spawn_configured_worker(
                    &cfg_shared.model,
                    cfg_shared.cartridge.as_deref(),
                    cfg_shared.worker_cmd.as_deref(),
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
                            format!("job{slot}_root"),
                        )),
                    )
                })
                .collect()
        } else {
            let cfg_spawn = Arc::clone(&cfg_arc);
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
                    model_family: Some("inkling".to_string()),
                    allow_cartridge_model_mismatch: false,
                    trace_jsonl: slot_trace,
                };
                let cart_label = resolve_default_cartridge_label_for_model(
                    &cfg_spawn.model,
                    cfg_spawn.cartridge.as_deref(),
                );
                let w = if shards.len() >= 2 {
                    let gpu_id = &shards[slot % shards.len()];
                    let (py_bin, argv) = portia_runtime::resolve_default_worker_argv(
                        &cfg_spawn.model,
                        cfg_spawn.cartridge.as_deref(),
                    )?;
                    let mut cmd_str = format!("CUDA_VISIBLE_DEVICES={gpu_id} {py_bin:?}");
                    for arg in argv {
                        cmd_str.push(' ');
                        cmd_str.push_str(&format!("{arg:?}"));
                    }
                    let mut w = spawn_configured_worker(
                        &cfg_spawn.model,
                        cfg_spawn.cartridge.as_deref(),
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
                        cfg_spawn.cartridge.as_deref(),
                        cfg_spawn.worker_cmd.as_deref(),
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
        let use_slot_prefix = share_single_worker || eff_jobs > 1;

        let (results, _returned_workers) =
            run_with_prewarmed_workers(workers, tasks, move |worker, slot, task| {
                let cfg_ref = Arc::clone(&cfg_work);
                let bpe_ref = Arc::clone(&bpe_work);
                let tok_ref = Arc::clone(&tok_work);
                let bins_ref = Arc::clone(&bins_work);
                let art_ref = Arc::clone(&art_work);
                let deck_ref = Arc::clone(&deck_work);
                let prefix_opt = use_slot_prefix.then(|| format!("job{slot}"));
                run_on_lab_runtime(async move {
                    let pkt = run_single_gym_task_with_worker(
                        worker,
                        task,
                        &cfg_ref,
                        bpe_ref,
                        tok_ref.as_ref().as_ref(),
                        Some(bins_ref.as_path()),
                        &art_ref,
                        Some(deck_ref.as_ref()),
                        prefix_opt,
                    )
                    .await?;
                    Ok(pkt)
                })
            })
            .await?;

        Ok(results)
    })
    .map_err(|err| match err.downcast::<GymError>() {
        Ok(gym_err) => gym_err,
        Err(other) => GymError::Io(std::io::Error::other(other.to_string())),
    })?;

    if let Some(ref fail_path) = cfg.failures_jsonl {
        if let Some(parent) = fail_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let mut f = std::fs::File::create(fail_path)?;
        for pkt in &episodes {
            let is_pass = pkt
                .verifier_receipt
                .as_ref()
                .is_some_and(|r| r.verdict == GymVerifierVerdict::Passed);
            if !is_pass {
                let line = serde_json::to_string(pkt)?;
                writeln!(f, "{line}")?;
            }
        }
    }

    let total_tasks = episodes.len();
    let passed_tasks = episodes
        .iter()
        .filter(|pkt| {
            pkt.verifier_receipt
                .as_ref()
                .is_some_and(|r| r.verdict == GymVerifierVerdict::Passed)
        })
        .count();
    let pass_rate = if total_tasks == 0 {
        0.0
    } else {
        passed_tasks as f64 / total_tasks as f64
    };

    Ok(GymSweepReport {
        schema_version: GYM_SWEEP_REPORT_SCHEMA_VERSION.to_string(),
        model: cfg.model.clone(),
        suite: cfg.suite.clone(),
        total_tasks,
        passed_tasks,
        pass_rate,
        episodes,
    })
}
