//! Fault-isolated `portia-lab gym` checkpoint ledger (`<out_json>.episodes.jsonl`), atomic
//! `tempfile::NamedTempFile` summary persistence, and `--resume` completed-task skip orchestration.

use crate::gym_cmd::{
    import_deepswe_manifest, DeepSweTaskSpec, GymEpisodeForensicPacket, GymRunConfig,
    GymSuiteFilter, GymSweepReport, GymTaskErrorRecord, GymVerifierVerdict,
    GYM_SWEEP_REPORT_SCHEMA_VERSION,
};
use crate::worker_pool::run_with_prewarmed_workers_isolated;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

/// Exhaustive CLI dispatch mode for `portia-lab gym`, rejecting conflicting flag combinations
/// (`--import-from-deepswe` with `--patch-eval-spec`, simultaneous `--worker-url` + `--worker-cmd`)
/// fail-closed at the CLI boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GymCommandMode {
    ImportDeepSwe {
        import_from_deepswe: PathBuf,
        deepswe_split_json: Option<PathBuf>,
        manifest_out: Option<PathBuf>,
        suite: GymSuiteFilter,
        unseal_blind_83: bool,
        model: String,
        out_json: Option<PathBuf>,
    },
    PatchEvalAb {
        patch_eval_spec: PathBuf,
        base_config: Box<GymRunConfig>,
    },
    SuiteSweep(Box<GymRunConfig>),
}

impl GymCommandMode {
    pub fn try_from_config(cfg: GymRunConfig) -> Result<Self> {
        let _ = cfg
            .worker_endpoint_spec()
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        if let Some(secs) = cfg.agent_timeout_secs_override {
            if secs == 0 {
                bail!("--agent-timeout-secs must be > 0");
            }
        }
        match (&cfg.import_from_deepswe, &cfg.patch_eval_spec) {
            (Some(_), Some(_)) => {
                bail!(
                    "conflicting gym flags: --import-from-deepswe cannot be combined with --patch-eval-spec"
                );
            }
            (Some(import_dir), None) => {
                if cfg.resume {
                    bail!("--import-from-deepswe cannot be combined with --resume");
                }
                Ok(Self::ImportDeepSwe {
                    import_from_deepswe: import_dir.clone(),
                    deepswe_split_json: cfg.deepswe_split_json,
                    manifest_out: cfg.manifest_json,
                    suite: cfg.suite,
                    unseal_blind_83: cfg.unseal_blind_83,
                    model: cfg.model,
                    out_json: cfg.out_json,
                })
            }
            (None, Some(spec_path)) => {
                let spec_owned = spec_path.clone();
                let mut base_cfg = cfg;
                base_cfg.patch_eval_spec = Some(spec_owned.clone());
                Ok(Self::PatchEvalAb {
                    patch_eval_spec: spec_owned,
                    base_config: Box::new(base_cfg),
                })
            }
            (None, None) => {
                if cfg.manifest_json.is_none() {
                    bail!(
                        "portia-lab gym requires --manifest-json <PATH>, --import-from-deepswe <DIR>, or --patch-eval-spec <SPEC.json>"
                    );
                }
                Ok(Self::SuiteSweep(Box::new(cfg)))
            }
        }
    }
}

/// Incremental per-task ledger line appended to `<out_json>.episodes.jsonl` after every task
/// finishes (`Ok` or `Err`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum GymEpisodeLedgerRecord {
    Completed {
        task_id: String,
        episode: Box<GymEpisodeForensicPacket>,
    },
    Errored {
        task_id: String,
        error: String,
    },
}

impl GymEpisodeLedgerRecord {
    #[must_use]
    pub fn task_id(&self) -> &str {
        match self {
            Self::Completed { task_id, .. } | Self::Errored { task_id, .. } => task_id,
        }
    }
}

/// Derive the canonical incremental JSONL ledger path (`<out_json>.episodes.jsonl`) for `out_json`.
#[must_use]
pub fn episodes_jsonl_path_for_out_json(out_json: &Path) -> PathBuf {
    let mut os = out_json.as_os_str().to_os_string();
    os.push(".episodes.jsonl");
    PathBuf::from(os)
}

/// Atomically serialize `value` as pretty JSON into `dest_path` via `tempfile::NamedTempFile` +
/// `.persist(dest_path)` so crashed sweeps never leave truncated JSON reports.
pub fn write_json_atomic_persist<T: Serialize>(dest_path: &Path, value: &T) -> Result<()> {
    let parent = dest_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)
        .with_context(|| format!("create_dir_all({}) failed", parent.display()))?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)
        .with_context(|| format!("NamedTempFile::new_in({}) failed", parent.display()))?;
    let mut rendered = serde_json::to_string_pretty(value)?;
    rendered.push('\n');
    tmp.write_all(rendered.as_bytes())?;
    tmp.as_file().sync_all()?;
    tmp.persist(dest_path)
        .map_err(|e| anyhow::Error::new(e.error))
        .with_context(|| format!("atomic persist to {} failed", dest_path.display()))?;
    Ok(())
}

/// Load already-completed `task_id -> GymEpisodeForensicPacket` entries from `<out_json>.episodes.jsonl`
/// when `--resume` is active (ignoring previously errored tasks so `--resume` retries them cleanly).
pub fn load_resumable_completed_episodes(
    ledger_path: &Path,
) -> Result<BTreeMap<String, GymEpisodeForensicPacket>> {
    if !ledger_path.is_file() {
        return Ok(BTreeMap::new());
    }
    let file = std::fs::File::open(ledger_path)
        .with_context(|| format!("failed opening {}", ledger_path.display()))?;
    let reader = BufReader::new(file);
    let mut completed = BTreeMap::new();
    for (line_no, line_res) in reader.lines().enumerate() {
        let line = line_res.with_context(|| {
            format!(
                "failed reading line {} of {}",
                line_no + 1,
                ledger_path.display()
            )
        })?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: GymEpisodeLedgerRecord = serde_json::from_str(trimmed).with_context(|| {
            format!(
                "invalid GymEpisodeLedgerRecord at {}:{}: {trimmed}",
                ledger_path.display(),
                line_no + 1
            )
        })?;
        if let GymEpisodeLedgerRecord::Completed { task_id, episode } = rec {
            completed.insert(task_id, *episode);
        }
    }
    Ok(completed)
}

fn append_ledger_record(ledger_path: &Path, rec: &GymEpisodeLedgerRecord) -> Result<()> {
    if let Some(parent) = ledger_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(ledger_path)
        .with_context(|| format!("failed opening ledger {}", ledger_path.display()))?;
    let line = serde_json::to_string(rec)?;
    writeln!(f, "{line}")?;
    f.sync_data()?;
    Ok(())
}

/// Assemble a canonical [`GymSweepReport`] ordered according to `ordered_task_ids`.
#[must_use]
pub fn assemble_gym_sweep_report(
    model: &str,
    suite: &GymSuiteFilter,
    ordered_task_ids: &[String],
    completed_by_id: &BTreeMap<String, GymEpisodeForensicPacket>,
    errored_by_id: &BTreeMap<String, String>,
) -> GymSweepReport {
    let mut episodes = Vec::with_capacity(completed_by_id.len());
    let mut errored_tasks = Vec::with_capacity(errored_by_id.len());
    for tid in ordered_task_ids {
        if let Some(pkt) = completed_by_id.get(tid) {
            episodes.push(pkt.clone());
        } else if let Some(err_msg) = errored_by_id.get(tid) {
            errored_tasks.push(GymTaskErrorRecord {
                task_id: tid.clone(),
                error: err_msg.clone(),
            });
        }
    }
    let total_tasks = episodes.len() + errored_tasks.len();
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
    GymSweepReport {
        schema_version: GYM_SWEEP_REPORT_SCHEMA_VERSION.to_string(),
        model: model.to_string(),
        suite: suite.clone(),
        total_tasks,
        passed_tasks,
        pass_rate,
        episodes,
        errored_tasks,
    }
}

/// Drive a fault-isolated `portia-lab gym` task sweep over `pending_tasks`, writing incremental
/// `<out_json>.episodes.jsonl` records and atomic `<out_json>` checkpoint summaries after every
/// completed or errored task.
#[allow(clippy::too_many_arguments)]
pub async fn execute_fault_isolated_gym_tasks<W, TaskFn>(
    workers: Vec<(usize, W)>,
    ordered_task_ids: Vec<String>,
    mut completed_by_id: BTreeMap<String, GymEpisodeForensicPacket>,
    pending_tasks: Vec<DeepSweTaskSpec>,
    model: String,
    suite: GymSuiteFilter,
    out_json: Option<PathBuf>,
    failures_jsonl: Option<PathBuf>,
    resume: bool,
    task_fn: TaskFn,
) -> Result<(GymSweepReport, Vec<(usize, W)>)>
where
    W: Send + 'static,
    TaskFn: Fn(&mut W, usize, DeepSweTaskSpec) -> Result<GymEpisodeForensicPacket>
        + Send
        + Sync
        + 'static,
{
    let ledger_path = out_json.as_deref().map(episodes_jsonl_path_for_out_json);
    if !resume {
        if let Some(ref lp) = ledger_path {
            if lp.exists() {
                let _ = std::fs::remove_file(lp);
            }
        }
    }

    let pending_ids: Vec<String> = pending_tasks.iter().map(|t| t.task_id.clone()).collect();
    let mut errored_by_id: BTreeMap<String, String> = BTreeMap::new();

    let (_raw_results, returned_workers) = if pending_tasks.is_empty() {
        (Vec::new(), workers)
    } else {
        run_with_prewarmed_workers_isolated(
            workers,
            pending_tasks,
            task_fn,
            |idx, res| {
                let task_id = pending_ids[idx].clone();
                match res {
                    Ok(pkt) => {
                        errored_by_id.remove(&task_id);
                        completed_by_id.insert(task_id.clone(), pkt.clone());
                        if let Some(ref lp) = ledger_path {
                            append_ledger_record(
                                lp,
                                &GymEpisodeLedgerRecord::Completed {
                                    task_id,
                                    episode: Box::new(pkt.clone()),
                                },
                            )?;
                        }
                    }
                    Err(err) => {
                        let err_str = format!("{err:#}");
                        errored_by_id.insert(task_id.clone(), err_str.clone());
                        if let Some(ref lp) = ledger_path {
                            append_ledger_record(
                                lp,
                                &GymEpisodeLedgerRecord::Errored {
                                    task_id,
                                    error: err_str,
                                },
                            )?;
                        }
                    }
                }
                if let Some(ref out_p) = out_json {
                    let snap = assemble_gym_sweep_report(
                        &model,
                        &suite,
                        &ordered_task_ids,
                        &completed_by_id,
                        &errored_by_id,
                    );
                    write_json_atomic_persist(out_p, &snap)?;
                }
                Ok(())
            },
        )
        .await?
    };

    let final_report = assemble_gym_sweep_report(
        &model,
        &suite,
        &ordered_task_ids,
        &completed_by_id,
        &errored_by_id,
    );
    if let Some(ref out_p) = out_json {
        write_json_atomic_persist(out_p, &final_report)?;
    }

    if let Some(ref fail_path) = failures_jsonl {
        if let Some(parent) = fail_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let mut f = std::fs::File::create(fail_path)?;
        for pkt in &final_report.episodes {
            let is_pass = pkt
                .verifier_receipt
                .as_ref()
                .is_some_and(|r| r.verdict == GymVerifierVerdict::Passed);
            if !is_pass {
                writeln!(f, "{}", serde_json::to_string(pkt)?)?;
            }
        }
        for err_rec in &final_report.errored_tasks {
            writeln!(
                f,
                "{}",
                serde_json::to_string(&GymEpisodeLedgerRecord::Errored {
                    task_id: err_rec.task_id.clone(),
                    error: err_rec.error.clone(),
                })?
            )?;
        }
    }

    Ok((final_report, returned_workers))
}

/// Execute a validated [`GymCommandMode`] and print the final JSON report.
pub fn execute_gym_command_mode(mode: GymCommandMode) -> Result<()> {
    match mode {
        GymCommandMode::ImportDeepSwe {
            import_from_deepswe,
            deepswe_split_json,
            manifest_out,
            suite,
            unseal_blind_83,
            model,
            out_json,
        } => {
            let manifest =
                import_deepswe_manifest(&import_from_deepswe, deepswe_split_json.as_deref())?;
            if let Some(ref manifest_path) = manifest_out {
                write_json_atomic_persist(manifest_path, &manifest)?;
            }
            let selected = manifest.select_tasks_with_vault_guard(&suite, unseal_blind_83)?;
            let report = GymSweepReport {
                schema_version: GYM_SWEEP_REPORT_SCHEMA_VERSION.to_string(),
                model,
                suite,
                total_tasks: selected.len(),
                passed_tasks: 0,
                pass_rate: 0.0,
                episodes: Vec::new(),
                errored_tasks: Vec::new(),
            };
            if let Some(ref path) = out_json {
                write_json_atomic_persist(path, &report)?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        GymCommandMode::PatchEvalAb {
            patch_eval_spec,
            base_config,
        } => {
            let val = crate::flight_cmd::run_gym_patch_eval_spec(&patch_eval_spec, &base_config)?;
            println!("{}", serde_json::to_string_pretty(&val)?);
            Ok(())
        }
        GymCommandMode::SuiteSweep(cfg) => {
            let out_json = cfg.out_json.clone();
            let report = crate::gym_cmd::run_gym_command(&cfg)?;
            if let Some(ref path) = out_json {
                write_json_atomic_persist(path, &report)?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
    }
}

/// Execute `portia-lab gym` from CLI arguments and print the final JSON report.
pub fn execute_gym_cli_command(cfg: GymRunConfig) -> Result<()> {
    let mode = GymCommandMode::try_from_config(cfg)?;
    execute_gym_command_mode(mode)
}
