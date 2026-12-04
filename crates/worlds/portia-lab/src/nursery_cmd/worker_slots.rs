//! Physical worker allocation shared by the scheduler and capture runner.

use super::WorkerSharing;
use anyhow::{ensure, Result};

type QwenSlots = Vec<(usize, portia_runtime::SharedStdioWorkerHandle)>;

/// Share a capable worker; workers without isolated slots use independent processes.
pub async fn prewarm_qwen_slots<F>(
    jobs: usize,
    sharing: WorkerSharing,
    max_batch_size: Option<usize>,
    trace: Option<std::path::PathBuf>,
    spawn: F,
) -> Result<(QwenSlots, Option<portia_runtime::FrontierStdioWorker>)>
where
    F: Fn(usize, usize) -> Result<portia_runtime::StdioQwenWorkerClient> + Send + Sync + 'static,
{
    use crate::worker_pool::{prewarm_workers, worker_slot_trace_jsonl};
    use portia_runtime::{FrontierStdioWorker, SharedStdioWorkerHandle};
    use std::sync::{Arc, Mutex};

    ensure!(max_batch_size != Some(0), "frontier batch size must be positive");
    if jobs == 0 {
        return Ok((Vec::new(), None));
    }
    let spawn = Arc::new(spawn);
    let mut slots = Vec::with_capacity(jobs);
    let mut frontier = None;
    if sharing != WorkerSharing::ProcessPerJob {
        let first_spawn = Arc::clone(&spawn);
        let first = tokio::task::spawn_blocking(move || first_spawn(0, jobs)).await??;
        let shared = first.measured_hello().is_some_and(|hello|
            hello.capabilities.contains("isolated_kv_slots"));
        let first = Arc::new(Mutex::new(first));
        if shared && (sharing == WorkerSharing::FrontierBatch || (sharing == WorkerSharing::Auto && jobs >= 2)) {
            frontier = FrontierStdioWorker::new(Arc::clone(&first), jobs, max_batch_size)?;
        }
        ensure!(sharing != WorkerSharing::FrontierBatch || frontier.is_some(),
            "--worker-sharing frontier-batch requires a worker advertising frontier_slot_batch and isolated_kv_slots");
        if let Some(batch) = &frontier {
            slots.extend((0..jobs).map(|job| (job, batch.qwen_job(job))));
        } else if shared {
            slots.extend((0..jobs).map(|job| (job, SharedStdioWorkerHandle::qwen_job(Arc::clone(&first), job))));
        } else {
            slots.push((0, SharedStdioWorkerHandle::new(first, "default")));
        }
    }
    let allocated = slots.len();
    for (offset, worker) in prewarm_workers(jobs - allocated, move |offset, _| spawn(allocated + offset, jobs)).await? {
        slots.push((allocated + offset, SharedStdioWorkerHandle::new(Arc::new(Mutex::new(worker)), "default")));
    }
    for (job, slot) in &slots {
        if let Some(path) = worker_slot_trace_jsonl(trace.as_deref(), *job, jobs) {
            slot.set_trace_jsonl(&path)?;
            slot.trace_record(serde_json::json!({
                "event": "worker_slot_ready", "kv_slot": slot.kv_slot(),
                "worker_pid": slot.with_physical(|worker| worker.worker_pid()),
            }))?;
        }
    }
    Ok((slots, frontier))
}
