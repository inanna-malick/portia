//! Fault-isolated `portia-lab gym` checkpoint ledger (`<out_json>.episodes.jsonl`), atomic
//! `tempfile::NamedTempFile` summary persistence, and `--resume` completed-task skip orchestration.

use crate::gym_cmd::forensics::{consistent_attempt_id, deserialize_attempt_id};
use crate::gym_cmd::manifest::import_deepswe_manifest_with_vault_guard;
use crate::gym_cmd::{
    canary_5_task_ids, canonical_deepswe_113_vault, DeepSweTaskSpec, GymEpisodeForensicPacket,
    GymRunConfig, GymSuiteFilter, GymSweepReport, GymTaskErrorRecord, GymVerifierVerdict,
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
/// finishes (`Ok` or `Err`), preserving the episode `attempt_id` UUID when available.
#[derive(Debug, Clone, PartialEq)]
pub enum GymEpisodeLedgerRecord {
    Completed {
        task_id: String,
        episode: Box<GymEpisodeForensicPacket>,
    },
    Errored {
        task_id: String,
        attempt_id: Option<String>,
        error: String,
    },
}

impl Serialize for GymEpisodeLedgerRecord {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        match self {
            Self::Completed { task_id, episode } => {
                episode
                    .validate_task_id(Some(task_id))
                    .map_err(serde::ser::Error::custom)?;
                let aid = episode
                    .episode_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let len = if aid.is_some() { 4 } else { 3 };
                let mut map = serializer.serialize_map(Some(len))?;
                map.serialize_entry("status", "completed")?;
                map.serialize_entry("task_id", task_id)?;
                if let Some(attempt_id) = aid {
                    map.serialize_entry("attempt_id", attempt_id)?;
                }
                map.serialize_entry("episode", episode)?;
                map.end()
            }
            Self::Errored {
                task_id,
                attempt_id,
                error,
            } => {
                let aid = attempt_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let len = if aid.is_some() { 4 } else { 3 };
                let mut map = serializer.serialize_map(Some(len))?;
                map.serialize_entry("status", "errored")?;
                map.serialize_entry("task_id", task_id)?;
                if let Some(id) = aid {
                    map.serialize_entry("attempt_id", id)?;
                }
                map.serialize_entry("error", error)?;
                map.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for GymEpisodeLedgerRecord {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct RawLedgerRecord {
            status: String,
            task_id: Option<String>,
            #[serde(flatten, deserialize_with = "deserialize_attempt_id")]
            attempt_id: Option<String>,
            #[serde(default)]
            episode: Option<Box<GymEpisodeForensicPacket>>,
            #[serde(default)]
            error: Option<String>,
        }

        let raw = RawLedgerRecord::deserialize(deserializer)?;
        if let Some(ep) = raw.episode.as_ref() {
            ep.validate_task_id(raw.task_id.as_deref())
                .map_err(serde::de::Error::custom)?;
        }
        let inner_id = raw.episode.as_ref().and_then(|ep| ep.episode_id.as_deref());
        let attempt_id = consistent_attempt_id([inner_id, raw.attempt_id.as_deref()])
            .map_err(serde::de::Error::custom)?
            .map(str::to_owned);
        match raw.status.as_str() {
            "completed" => {
                let mut ep = raw
                    .episode
                    .ok_or_else(|| serde::de::Error::missing_field("episode"))?;
                ep.episode_id = attempt_id;
                Ok(Self::Completed {
                    task_id: ep.task_id.clone(),
                    episode: ep,
                })
            }
            "errored" => {
                let error = raw
                    .error
                    .ok_or_else(|| serde::de::Error::missing_field("error"))?;
                Ok(Self::Errored {
                    task_id: raw
                        .task_id
                        .ok_or_else(|| serde::de::Error::missing_field("task_id"))?,
                    attempt_id,
                    error,
                })
            }
            other => Err(serde::de::Error::unknown_variant(
                other,
                &["completed", "errored"],
            )),
        }
    }
}

impl GymEpisodeLedgerRecord {
    #[must_use]
    pub fn task_id(&self) -> &str {
        match self {
            Self::Completed { episode, .. } => &episode.task_id,
            Self::Errored { task_id, .. } => task_id,
        }
    }

    #[must_use]
    pub fn attempt_id(&self) -> Option<&str> {
        match self {
            Self::Completed { episode, .. } => episode
                .episode_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty()),
            Self::Errored { attempt_id, .. } => attempt_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty()),
        }
    }
}

/// Extract an episode `attempt_id` (`<task_id>-<uuid>` or explicit `attempt_id=`/`episode_id=`)
/// from a formatted task error chain when available.
#[must_use]
pub fn extract_attempt_id_from_error_text(task_id: &str, err_text: &str) -> Option<String> {
    for key in ["attempt_id=", "attempt_id:", "episode_id=", "episode_id:"] {
        let mut search_from = 0usize;
        while let Some(rel_idx) = err_text[search_from..].find(key) {
            let abs_idx = search_from + rel_idx;
            let boundary_ok = err_text[..abs_idx]
                .chars()
                .next_back()
                .is_none_or(|c| !c.is_ascii_alphanumeric() && c != '_');
            let after = &err_text[abs_idx + key.len()..];
            search_from = abs_idx + key.len();
            if !boundary_ok {
                continue;
            }
            let trimmed_start = after.trim_start_matches([' ', '\t', '"', '\'']);
            let token: String = trimmed_start
                .chars()
                .take_while(|c| {
                    !c.is_whitespace()
                        && !matches!(c, '"' | '\'' | ',' | ';' | ')' | ']' | '}')
                })
                .collect();
            let clean = token.trim_end_matches(':');
            if !clean.is_empty() && clean != "<None>" && !clean.eq_ignore_ascii_case("null") {
                return Some(clean.to_string());
            }
        }
    }

    let trimmed_tid = task_id.trim();
    if !trimmed_tid.is_empty() {
        let prefix = format!("{trimmed_tid}-");
        let mut search_from = 0usize;
        while let Some(rel_idx) = err_text[search_from..].find(&prefix) {
            let abs_idx = search_from + rel_idx;
            let boundary_ok = err_text[..abs_idx]
                .chars()
                .next_back()
                .is_none_or(|c| !c.is_ascii_alphanumeric() && c != '_' && c != '-');
            let after_prefix = &err_text[abs_idx + prefix.len()..];
            search_from = abs_idx + prefix.len();
            if !boundary_ok || after_prefix.len() < 36 || !after_prefix.is_char_boundary(36) {
                continue;
            }
            let cand_uuid = &after_prefix[..36];
            let trailing_ok = after_prefix[36..]
                .chars()
                .next()
                .is_none_or(|c| !c.is_ascii_alphanumeric() && c != '-');
            if trailing_ok && uuid::Uuid::try_parse(cand_uuid).is_ok() {
                return Some(format!("{prefix}{cand_uuid}"));
            }
        }
    }
    None
}

fn expected_suite_task_count(suite: &GymSuiteFilter) -> usize {
    match suite {
        GymSuiteFilter::Canary5 => canary_5_task_ids().len(),
        GymSuiteFilter::Dev30 => canonical_deepswe_113_vault().dev_task_ids.len(),
        GymSuiteFilter::Blind83 => canonical_deepswe_113_vault().blind_vault_task_ids.len(),
        GymSuiteFilter::LeaveRepoOutFold(fold_idx) => {
            canonical_deepswe_113_vault()
                .leave_repo_out_split(usize::from(*fold_idx))
                .1
                .len()
        }
        GymSuiteFilter::SingleTask(_) => 1,
    }
}

/// Derive the canonical incremental JSONL ledger path (`<out_json>.episodes.jsonl`) for `out_json`.
#[must_use]
pub fn episodes_jsonl_path_for_out_json(out_json: &Path) -> PathBuf {
    let mut os = out_json.as_os_str().to_os_string();
    os.push(".episodes.jsonl");
    PathBuf::from(os)
}

pub use portia_arch::report::write_json_atomic_persist;

/// Load already-completed `task_id -> GymEpisodeForensicPacket` entries from `<out_json>.episodes.jsonl`
/// when `--resume` is active (ignoring previously errored tasks so `--resume` retries them cleanly).
pub fn load_resumable_completed_episodes(
    ledger_path: &Path,
) -> Result<BTreeMap<String, GymEpisodeForensicPacket>> {
    let file = match std::fs::File::open(ledger_path) {
        Ok(file) => file,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
        Err(err) => {
            return Err(err).with_context(|| format!("failed opening {}", ledger_path.display()))
        }
    };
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
        let rec: GymEpisodeLedgerRecord = serde_json::from_str(trimmed).map_err(|err| {
            anyhow::anyhow!(
                "invalid GymEpisodeLedgerRecord at {}:{}: {err}",
                ledger_path.display(),
                line_no + 1
            )
        })?;
        if let GymEpisodeLedgerRecord::Completed { episode, .. } = rec {
            completed.insert(episode.task_id.clone(), *episode);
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
    let total_tasks = ordered_task_ids
        .len()
        .max(episodes.len() + errored_tasks.len())
        .max(expected_suite_task_count(suite));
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
    let expected_total = expected_suite_task_count(&suite);
    if ordered_task_ids.len() != expected_total {
        bail!(
            "suite {:?} requires {} task(s), but ordered_task_ids has {}",
            suite.label(),
            expected_total,
            ordered_task_ids.len()
        );
    }

    for (task_id, packet) in &completed_by_id {
        packet
            .validate_task_id(Some(task_id))
            .map_err(anyhow::Error::msg)?;
    }
    let ledger_path = out_json.as_deref().map(episodes_jsonl_path_for_out_json);
    if !resume {
        if let Some(ref lp) = ledger_path {
            if let Err(err) = std::fs::remove_file(lp) {
                if err.kind() != std::io::ErrorKind::NotFound {
                    return Err(err)
                        .with_context(|| format!("failed clearing ledger {}", lp.display()));
                }
            }
        }
    }

    let pending_ids: Vec<String> = pending_tasks.iter().map(|t| t.task_id.clone()).collect();
    let mut errored_by_id: BTreeMap<String, String> = BTreeMap::new();
    let mut errored_attempt_by_id: BTreeMap<String, Option<String>> = BTreeMap::new();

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
                        pkt.validate_task_id(Some(&task_id))
                            .map_err(anyhow::Error::msg)?;
                        errored_by_id.remove(&task_id);
                        errored_attempt_by_id.remove(&task_id);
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
                        let attempt_id = extract_attempt_id_from_error_text(&task_id, &err_str);
                        errored_by_id.insert(task_id.clone(), err_str.clone());
                        errored_attempt_by_id.insert(task_id.clone(), attempt_id.clone());
                        if let Some(ref lp) = ledger_path {
                            append_ledger_record(
                                lp,
                                &GymEpisodeLedgerRecord::Errored {
                                    task_id,
                                    attempt_id,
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
            let attempt_id = errored_attempt_by_id
                .get(&err_rec.task_id)
                .and_then(Clone::clone);
            writeln!(
                f,
                "{}",
                serde_json::to_string(&GymEpisodeLedgerRecord::Errored {
                    task_id: err_rec.task_id.clone(),
                    attempt_id,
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
            let vault = canonical_deepswe_113_vault();
            match &suite {
                GymSuiteFilter::Blind83 => {
                    vault.check_blind_vault_guard("blind83", true, unseal_blind_83)?;
                }
                GymSuiteFilter::SingleTask(target) => {
                    vault.check_blind_vault_guard(target, false, unseal_blind_83)?;
                }
                GymSuiteFilter::Canary5
                | GymSuiteFilter::Dev30
                | GymSuiteFilter::LeaveRepoOutFold(_) => {}
            }
            let manifest = import_deepswe_manifest_with_vault_guard(
                &import_from_deepswe,
                deepswe_split_json.as_deref(),
                unseal_blind_83,
            )?;
            let selected = manifest.select_tasks_with_vault_guard(&suite, unseal_blind_83)?;
            if let Some(ref manifest_path) = manifest_out {
                write_json_atomic_persist(manifest_path, &manifest)?;
            }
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
            let report = crate::gym_cmd::run_gym_command(&cfg)?;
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
