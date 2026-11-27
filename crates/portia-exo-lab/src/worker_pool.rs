//! Idiomatic `tokio` + `futures` pre-warmed worker pool and runtime execution helpers (`portia-lab`).
//!
//! Replaces bespoke `std::thread::scope` + multi-`Mutex` queues across `nursery` scenario-tree
//! evaluation, `oracle-capture` parallel harvesting, and `synth_user` 3-stance sampling with:
//! 1. **Concurrent Pre-Warm Barrier ([`prewarm_workers`]):** Spawns all `0..jobs` worker slots in
//!    parallel via [`tokio::task::spawn_blocking`] + [`futures::stream::StreamExt::buffered`] and
//!    fails fast before any work item runs — preventing fast-booting slots from solo-draining the
//!    queue while sibling GPU workers are still loading weights.
//! 2. **RAII Async Checkout Pool ([`run_with_prewarmed_workers`]):** Leases an idle `(slot, W)`
//!    worker over `tokio::sync::mpsc`, runs blocking episode I/O on Tokio's blocking pool, returns
//!    the worker on drop, and preserves exact `0..items.len()` canonical order via
//!    [`futures::stream::StreamExt::buffered`] + [`futures::stream::TryStreamExt::try_collect`].

use anyhow::{anyhow, Context, Result};
use futures::stream::{self, StreamExt, TryStreamExt};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use tokio::sync::{mpsc, Mutex};

fn shared_lab_runtime() -> Result<&'static tokio::runtime::Runtime> {
    static LAB_RUNTIME: OnceLock<std::result::Result<tokio::runtime::Runtime, String>> =
        OnceLock::new();
    match LAB_RUNTIME.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .map_err(|err| format!("{err:#}"))
    }) {
        Ok(rt) => Ok(rt),
        Err(msg) => Err(anyhow!(
            "failed to build shared portia-lab tokio multi-thread runtime: {msg}"
        )),
    }
}

/// Drive an `async` `portia-lab` workflow to completion on the shared multi-threaded `tokio`
/// runtime (preserving `reqwest::Client` connection pooling and avoiding per-call threadpool
/// churn), safely handling both synchronous callers and nested `spawn_blocking` / multi-thread contexts.
pub(crate) fn run_on_lab_runtime<T, F>(fut: F) -> Result<T>
where
    F: Future<Output = Result<T>>,
{
    match tokio::runtime::Handle::try_current() {
        Ok(handle)
            if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread =>
        {
            tokio::task::block_in_place(|| handle.block_on(fut))
        }
        _ => Ok(shared_lab_runtime()?.block_on(fut)?),
    }
}

/// Derive a per-slot `--trace-jsonl` path (`<stem>.worker<slot>.<ext>`) when `jobs > 1` so
/// concurrent worker processes never interleave writes to the same JSONL file.
pub(crate) fn worker_slot_trace_jsonl(
    base: Option<&Path>,
    slot: usize,
    jobs: usize,
) -> Option<PathBuf> {
    let base = base?;
    if jobs <= 1 {
        return Some(base.to_path_buf());
    }
    let stem = base.file_stem().and_then(|s| s.to_str()).unwrap_or("trace");
    let file_name = match base.extension().and_then(|e| e.to_str()) {
        Some(ext) if !ext.is_empty() => format!("{stem}.worker{slot}.{ext}"),
        _ => format!("{stem}.worker{slot}.jsonl"),
    };
    Some(base.with_file_name(file_name))
}

struct CheckedOutWorker<W: Send + 'static> {
    entry: Option<(usize, W)>,
    return_tx: mpsc::UnboundedSender<(usize, W)>,
}

impl<W: Send + 'static> Drop for CheckedOutWorker<W> {
    fn drop(&mut self) {
        if let Some(entry) = self.entry.take() {
            let _ = self.return_tx.send(entry);
        }
    }
}

/// Pre-warm `jobs` worker slots concurrently (`0..jobs`) in exact slot order, failing fast if any
/// worker fails initialization before episode execution begins.
pub(crate) async fn prewarm_workers<W, Spawn>(
    jobs: usize,
    spawn_slot: Spawn,
) -> Result<Vec<(usize, W)>>
where
    W: Send + 'static,
    Spawn: Fn(usize, usize) -> Result<W> + Send + Sync + 'static,
{
    if jobs == 0 {
        return Ok(Vec::new());
    }
    let spawn_slot = Arc::new(spawn_slot);
    stream::iter(0..jobs)
        .map(|slot| {
            let spawn_slot = Arc::clone(&spawn_slot);
            async move {
                let worker = tokio::task::spawn_blocking(move || spawn_slot(slot, jobs))
                    .await
                    .context("worker pre-warm task panicked")??;
                Ok::<(usize, W), anyhow::Error>((slot, worker))
            }
        })
        .buffered(jobs)
        .try_collect()
        .await
}

/// Execute `items` across `workers` (`jobs = workers.len()`) with bounded concurrency, returning
/// `(ordered_outputs, returned_workers_sorted_by_slot)`.
pub(crate) async fn run_with_prewarmed_workers<W, In, Out, WorkFn>(
    workers: Vec<(usize, W)>,
    items: Vec<In>,
    work_fn: WorkFn,
) -> Result<(Vec<Out>, Vec<(usize, W)>)>
where
    W: Send + 'static,
    In: Send + 'static,
    Out: Send + 'static,
    WorkFn: Fn(&mut W, usize, In) -> Result<Out> + Send + Sync + 'static,
{
    let jobs = workers.len();
    if items.is_empty() || jobs == 0 {
        return Ok((Vec::new(), workers));
    }

    let (tx, rx) = mpsc::unbounded_channel::<(usize, W)>();
    for entry in workers {
        tx.send(entry)
            .map_err(|_| anyhow!("worker checkout channel closed during initialization"))?;
    }
    let rx = Arc::new(Mutex::new(rx));
    let work_fn = Arc::new(work_fn);

    let outputs: Vec<Out> = stream::iter(items)
        .map(|item| {
            let rx = Arc::clone(&rx);
            let tx = tx.clone();
            let work_fn = Arc::clone(&work_fn);
            async move {
                let entry = rx
                    .lock()
                    .await
                    .recv()
                    .await
                    .ok_or_else(|| anyhow!("worker checkout pool closed unexpectedly"))?;
                let mut lease = CheckedOutWorker {
                    entry: Some(entry),
                    return_tx: tx,
                };
                let (returned_lease, result) = tokio::task::spawn_blocking(move || {
                    let (slot, worker) = lease
                        .entry
                        .as_mut()
                        .expect("checked-out worker slot must be populated");
                    let res = work_fn(worker, *slot, item);
                    (lease, res)
                })
                .await
                .context("worker execution task panicked")?;
                drop(returned_lease);
                result
            }
        })
        .buffered(jobs)
        .try_collect()
        .await?;

    drop(tx);
    let mut rx_guard = rx.lock().await;
    let mut returned = Vec::with_capacity(jobs);
    while let Ok(entry) = rx_guard.try_recv() {
        returned.push(entry);
    }
    returned.sort_by_key(|(slot, _)| *slot);
    Ok((outputs, returned))
}

/// Execute `items` across `workers` (`jobs = workers.len()`) with fault-isolated bounded
/// concurrency (`futures::stream::StreamExt::buffer_unordered`), invoking `on_item_complete`
/// immediately as each `(idx, Result<Out, anyhow::Error>)` completes and NEVER aborting sibling
/// tasks when one task errors or panics.
pub(crate) async fn run_with_prewarmed_workers_isolated<W, In, Out, WorkFn, OnComplete>(
    workers: Vec<(usize, W)>,
    items: Vec<In>,
    work_fn: WorkFn,
    mut on_item_complete: OnComplete,
) -> Result<(Vec<(usize, Result<Out>)>, Vec<(usize, W)>)>
where
    W: Send + 'static,
    In: Send + 'static,
    Out: Send + 'static,
    WorkFn: Fn(&mut W, usize, In) -> Result<Out> + Send + Sync + 'static,
    OnComplete: FnMut(usize, &Result<Out>) -> Result<()>,
{
    let jobs = workers.len();
    if items.is_empty() || jobs == 0 {
        return Ok((Vec::new(), workers));
    }

    let total_items = items.len();
    let (tx, rx) = mpsc::unbounded_channel::<(usize, W)>();
    for entry in workers {
        tx.send(entry)
            .map_err(|_| anyhow!("worker checkout channel closed during initialization"))?;
    }
    let rx = Arc::new(Mutex::new(rx));
    let work_fn = Arc::new(work_fn);

    let mut unordered = stream::iter(items.into_iter().enumerate())
        .map(|(idx, item)| {
            let rx = Arc::clone(&rx);
            let tx = tx.clone();
            let work_fn = Arc::clone(&work_fn);
            async move {
                let Some(entry) = rx.lock().await.recv().await else {
                    return (
                        idx,
                        Err(anyhow!("worker checkout pool closed unexpectedly")),
                    );
                };
                let mut lease = CheckedOutWorker {
                    entry: Some(entry),
                    return_tx: tx,
                };
                let res = match tokio::task::spawn_blocking(move || {
                    let (slot, worker) = lease
                        .entry
                        .as_mut()
                        .expect("checked-out worker slot must be populated");
                    let out = work_fn(worker, *slot, item);
                    (lease, out)
                })
                .await
                {
                    Ok((returned_lease, out)) => {
                        drop(returned_lease);
                        out
                    }
                    Err(join_err) => Err(anyhow!("worker execution task panicked: {join_err}")),
                };
                (idx, res)
            }
        })
        .buffer_unordered(jobs);

    let mut collected = Vec::with_capacity(total_items);
    while let Some((idx, res)) = unordered.next().await {
        on_item_complete(idx, &res)?;
        collected.push((idx, res));
    }
    drop(unordered);
    collected.sort_by_key(|(idx, _)| *idx);

    drop(tx);
    let mut rx_guard = rx.lock().await;
    let mut returned = Vec::with_capacity(jobs);
    while let Ok(entry) = rx_guard.try_recv() {
        returned.push(entry);
    }
    returned.sort_by_key(|(slot, _)| *slot);
    Ok((collected, returned))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    #[test]
    fn prewarmed_pool_waits_for_slow_booting_slot_and_preserves_canonical_order() {
        let ready_count = Arc::new(AtomicUsize::new(0));
        let ready_probe = Arc::clone(&ready_count);

        let (outputs, returned) = run_on_lab_runtime(async move {
            let workers = prewarm_workers(3, move |slot, _jobs| {
                if slot == 0 {
                    std::thread::sleep(Duration::from_millis(25));
                }
                ready_count.fetch_add(1, Ordering::SeqCst);
                Ok(slot * 100)
            })
            .await?;

            // All 3 slots must be warm BEFORE the first item executes.
            assert_eq!(ready_probe.load(Ordering::SeqCst), 3);

            run_with_prewarmed_workers(workers, (0usize..12).collect(), move |state, slot, item| {
                // Nested `run_on_lab_runtime` inside `spawn_blocking` must also succeed cleanly.
                let echoed = run_on_lab_runtime(async move { Ok(item) })?;
                *state += 1;
                let _ = slot;
                Ok(echoed * 10)
            })
            .await
        })
        .expect("pool execution");

        assert_eq!(outputs, (0usize..12).map(|i| i * 10).collect::<Vec<_>>());
        assert_eq!(returned.len(), 3);
        let total_processed: usize = returned
            .iter()
            .map(|(slot, state)| *state - slot * 100)
            .sum();
        assert_eq!(total_processed, 12);
    }
}
