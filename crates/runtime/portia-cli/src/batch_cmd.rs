//! Warm-worker multi-task JSONL batch runner (`portia-cli batch`) that spawns a single
//! [`StdioQwenWorkerClient`], opens a fresh [`LiveSqlSessionDriver`] per task, resets session
//! KV/DeltaNet state between tasks, and streams one [`BatchTaskReceipt`] JSON line per task.

use crate::worker::{
    attach_session_error, run_headless_worker_session_with_widget_into, summarize_session_outcome,
    SessionSummaryReceipt,
};
use crate::{read_interactive_ask_reply_from_reader_with_mode, WorkerRuntimeArgs};
use anyhow::{bail, Context, Result};
use portia_core::{SessionPolicyError, SessionWritePolicy};
use portia_rpc::open_local_session_driver_with_policy;
use portia_sql::scrub_db_url_error;
use serde::{Deserialize, Serialize};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

/// One task line read from `--tasks-jsonl` in `portia-cli batch`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchTaskSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub case_id: Option<String>,
    pub db: String,
    pub prompt: String,
    #[serde(default)]
    pub read_only: Option<bool>,
    #[serde(default)]
    pub yolo: Option<bool>,
    #[serde(default)]
    pub isolate_copy: Option<bool>,
    #[serde(default)]
    pub ask_reply: Option<String>,
    #[serde(default)]
    pub max_turns: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trace_jsonl: Option<PathBuf>,
}

impl BatchTaskSpec {
    /// Reject conflicting read-only and pre-authorized write flags.
    pub fn validate_write_policy(&self) -> std::result::Result<SessionWritePolicy, SessionPolicyError> {
        self.resolve_write_policy(SessionWritePolicy::ConfirmWrites)
    }

    /// Resolve effective [`SessionWritePolicy`] against batch-level `default_policy`, failing
    /// closed on contradictory per-task or inherited flags.
    pub fn resolve_write_policy(
        &self,
        default_policy: SessionWritePolicy,
    ) -> std::result::Result<SessionWritePolicy, SessionPolicyError> {
        let eff_read_only = self.read_only.unwrap_or(default_policy.is_read_only());
        let eff_yolo = match self.yolo {
            Some(y) => y,
            None if eff_read_only => false,
            None => default_policy.is_yolo(),
        };
        SessionWritePolicy::try_from_dto_flags(eff_read_only, eff_yolo)
    }
}

/// One JSONL output line emitted by `portia-cli batch`, flattening [`SessionSummaryReceipt`]
/// alongside optional `case_id` and `error` metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchTaskReceipt {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub case_id: Option<String>,
    pub db: String,
    #[serde(flatten)]
    pub summary: SessionSummaryReceipt,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Parse non-empty JSONL lines from `tasks_jsonl` into typed [`BatchTaskSpec`] records.
pub fn read_batch_task_specs(tasks_jsonl: &Path) -> Result<Vec<BatchTaskSpec>> {
    let file = std::fs::File::open(tasks_jsonl)
        .with_context(|| format!("failed to open batch tasks JSONL {:?}", tasks_jsonl))?;
    let reader = io::BufReader::new(file);
    let mut specs = Vec::new();
    for (idx, line_res) in reader.lines().enumerate() {
        let line = line_res.with_context(|| {
            format!(
                "failed reading line {} of batch tasks JSONL {:?}",
                idx + 1,
                tasks_jsonl
            )
        })?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let spec: BatchTaskSpec = serde_json::from_str(trimmed).with_context(|| {
            format!(
                "invalid BatchTaskSpec JSON on line {} of {:?}",
                idx + 1,
                tasks_jsonl
            )
        })?;
        spec.validate_write_policy().with_context(|| {
            format!(
                "invalid write policy in BatchTaskSpec on line {} of {:?}",
                idx + 1,
                tasks_jsonl
            )
        })?;
        specs.push(spec);
    }
    Ok(specs)
}

/// Execute all tasks in `tasks_jsonl` against a single warm [`StdioQwenWorkerClient`], writing
/// one [`BatchTaskReceipt`] JSON line per task to `out_jsonl` (or `stdout` when `None`).
pub fn run_batch_command(
    tasks_jsonl: &Path,
    out_jsonl: Option<&Path>,
    runtime: WorkerRuntimeArgs,
) -> Result<Vec<BatchTaskReceipt>> {
    let default_write_policy = runtime.policy.write_policy()?;
    let specs = read_batch_task_specs(tasks_jsonl)?;
    if specs.is_empty() {
        bail!("batch tasks file {:?} contains 0 task lines", tasks_jsonl);
    }
    let cwd = std::env::current_dir().context("failed resolving current working directory")?;
    let mut worker = runtime.resolve_worker(&cwd)?.spawn(default_write_policy)?;

    let mut out_file = match out_jsonl {
        Some(path) => {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            Some(
                std::fs::File::create(path)
                    .with_context(|| format!("failed to create batch output {:?}", path))?,
            )
        }
        None => None,
    };

    let mut receipts = Vec::with_capacity(specs.len());
    for spec in specs {
        let effective_trace = spec.trace_jsonl.as_ref().or(runtime.trace_jsonl.as_ref());
        match effective_trace {
            Some(trace_path) => worker.set_trace_jsonl(trace_path)?,
            None => worker.clear_trace_jsonl(),
        }

        let task_policy = spec.resolve_write_policy(default_write_policy)?;
        let isolate_copy = spec.isolate_copy.unwrap_or(runtime.policy.isolate_copy);
        let max_turns = spec.max_turns.unwrap_or(runtime.max_turns);

        let resolved_ask_reply: Option<String> = match spec.ask_reply.as_deref() {
            Some(raw) => Some(raw.trim().to_string()),
            None => runtime.ask_reply.as_deref().map(|s| s.trim().to_string()),
        };

        let raw_db_str = spec.db.trim().to_string();
        let mut driver =
            open_local_session_driver_with_policy(&raw_db_str, &cwd, isolate_copy, task_policy)
                .with_context(|| {
                format!(
                    "failed opening database {:?}",
                    portia_sql::redact_db_url_credentials(&raw_db_str)
                )
            })
            .map_err(|e| scrub_db_url_error(e, &raw_db_str))?;
        let display_db = driver.backend().source_db_display().clone();

        let db_ver_before = driver.db_version();
        let mut transcript_events = Vec::new();
        let ask_cb = |widget: crate::driver::AskInteractionMode, q: &str| -> Result<portia_core::SessionInterruptReply> {
            let stdin = io::stdin();
            let mut lock = stdin.lock();
            read_interactive_ask_reply_from_reader_with_mode(
                &mut lock,
                q,
                resolved_ask_reply.as_deref(),
                &widget,
            )
        };

        // `run_headless_worker_session_with_widget_into` passes `reset_model_session = true`, syncing
        // the new driver's schema context and calling `worker.reset_session()` before prefilling.
        let session_res = run_headless_worker_session_with_widget_into(
            &mut driver,
            &mut worker,
            &spec.prompt,
            max_turns,
            &mut transcript_events,
            ask_cb,
        );

        let mut summary = summarize_session_outcome(
            &transcript_events,
            session_res.is_err(),
            db_ver_before,
            driver.db_version(),
        );
        let scrubbed_err = session_res
            .err()
            .map(|e| scrub_db_url_error(e, &raw_db_str));
        attach_session_error(&mut summary, scrubbed_err.as_ref());
        summary.provenance = worker.provenance.clone();

        let receipt = BatchTaskReceipt {
            case_id: spec.case_id,
            db: display_db.to_string(),
            summary,
            error: scrubbed_err.map(|e| format!("{e:#}")),
        };

        let mut line_json = serde_json::to_string(&receipt)?;
        line_json.push('\n');
        if let Some(ref mut f) = out_file {
            f.write_all(line_json.as_bytes())?;
            f.flush()?;
        } else {
            let stdout = io::stdout();
            let mut lock = stdout.lock();
            lock.write_all(line_json.as_bytes())?;
            lock.flush()?;
        }

        receipts.push(receipt);
    }

    Ok(receipts)
}
