//! Physical worker allocation shared by the scheduler and capture runner.

use super::WorkerSharing;
use anyhow::{ensure, Result};

type QwenSlots = Vec<(usize, portia_runtime::SharedStdioWorkerHandle)>;

pub(super) fn wants_frontier(
    sharing: WorkerSharing,
    requested_jobs: Option<usize>,
    max_runnable_lanes: usize,
) -> bool {
    match sharing {
        WorkerSharing::FrontierBatch => true,
        WorkerSharing::Auto => requested_jobs.unwrap_or(max_runnable_lanes).min(max_runnable_lanes) > 1,
        WorkerSharing::SharedVram | WorkerSharing::ProcessPerJob => false,
    }
}

/// Share a capable worker; workers without isolated slots use independent processes.
pub async fn prewarm_qwen_slots<F>(
    requested_jobs: Option<usize>,
    max_runnable_lanes: usize,
    sharing: WorkerSharing,
    max_batch_size: Option<usize>,
    trace: Option<std::path::PathBuf>,
    spawn: F,
) -> Result<(QwenSlots, Option<portia_runtime::FrontierStdioWorker>)>
where
    F: Fn(usize, usize) -> Result<portia_runtime::PhysicalQwenWorker> + Send + Sync + 'static,
{
    use crate::worker_pool::{prewarm_workers, worker_slot_trace_jsonl};
    use portia_runtime::{FrontierStdioWorker, SharedStdioWorkerHandle};
    use std::sync::Arc;

    ensure!(requested_jobs != Some(0), "worker count must be positive");
    ensure!(max_batch_size != Some(0), "frontier batch size must be positive");
    if max_runnable_lanes == 0 {
        return Ok((Vec::new(), None));
    }
    let mut jobs = requested_jobs.unwrap_or(1).min(max_runnable_lanes);
    let spawn = Arc::new(spawn);
    let mut slots = Vec::with_capacity(jobs);
    let mut frontier = None;
    if sharing != WorkerSharing::ProcessPerJob {
        let first_spawn = Arc::clone(&spawn);
        // With an omitted count, use the base trace for the physical handshake.
        // Per-slot trace paths are assigned separately after reading its width.
        let first = tokio::task::spawn_blocking(move || first_spawn(0, jobs)).await??;
        let shared = first.provenance().measured_hello.is_some_and(|hello|
            hello.capabilities.contains("isolated_kv_slots"));
        ensure!(shared || !first.is_http(), "resident Qwen worker must advertise isolated_kv_slots");
        if shared && wants_frontier(sharing, requested_jobs, max_runnable_lanes) {
            frontier = FrontierStdioWorker::new(first.clone(), jobs, max_batch_size)?;
        }
        ensure!(sharing != WorkerSharing::FrontierBatch || frontier.is_some(),
            "--worker-sharing frontier-batch requires a worker advertising frontier_slot_batch and isolated_kv_slots");
        if let Some(batch) = &frontier {
            if requested_jobs.is_none() {
                jobs = batch.effective_max_batch_size().min(max_runnable_lanes);
            }
            slots.extend((0..jobs).map(|job| (job, batch.qwen_job(job))));
        } else if shared {
            slots.extend((0..jobs).map(|job| (job, SharedStdioWorkerHandle::qwen_job(first.clone(), job))));
        } else {
            slots.push((0, SharedStdioWorkerHandle::new(first, "default")));
        }
    }
    let allocated = slots.len();
    for (offset, worker) in prewarm_workers(jobs - allocated, move |offset, _| spawn(allocated + offset, jobs)).await? {
        slots.push((allocated + offset, SharedStdioWorkerHandle::new(worker, "default")));
    }
    for (job, slot) in &slots {
        if let Some(path) = worker_slot_trace_jsonl(trace.as_deref(), *job, jobs) {
            slot.set_trace_jsonl(&path)?;
            slot.trace_record(serde_json::json!({
                "event": "worker_slot_ready", "kv_slot": slot.kv_slot(),
                "worker_pid": slot.physical().worker_pid(),
            }))?;
        }
    }
    Ok((slots, frontier))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_requested_jobs_is_rejected_even_when_no_lanes_are_runnable() {
        let result = crate::worker_pool::run_on_lab_runtime(prewarm_qwen_slots(
            Some(0),
            0,
            WorkerSharing::Auto,
            None,
            None,
            |_, _| panic!("invalid jobs must not start a worker"),
        ));
        let Err(error) = result else { panic!("zero jobs was accepted") };
        assert_eq!(error.to_string(), "worker count must be positive");
    }

    #[test]
    fn omitted_jobs_negotiates_only_for_frontier_or_parallel_auto() {
        assert!(wants_frontier(WorkerSharing::Auto, None, 8));
        assert!(!wants_frontier(WorkerSharing::Auto, Some(1), 8));
        assert!(!wants_frontier(WorkerSharing::Auto, None, 1));
        assert!(wants_frontier(WorkerSharing::Auto, Some(2), 8));
        assert!(wants_frontier(WorkerSharing::FrontierBatch, Some(1), 1));
        assert!(!wants_frontier(WorkerSharing::SharedVram, None, 8));
        assert!(!wants_frontier(WorkerSharing::ProcessPerJob, None, 8));
    }
}
