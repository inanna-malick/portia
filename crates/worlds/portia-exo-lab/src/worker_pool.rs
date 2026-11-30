//! Prewarm all lab worker slots before dispatch, refill on completion, and return fixed-list
//! outputs in canonical order. The same pool supports dynamically released scenario nodes
//! and fault-isolated gym attempts. Blocking work returns its worker lease even on panic.

use anyhow::{anyhow, Context, Result};
use futures::stream::{self, FuturesUnordered, StreamExt, TryStreamExt};
use std::collections::VecDeque;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use tokio::sync::mpsc;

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
pub fn run_on_lab_runtime<T, F>(fut: F) -> Result<T>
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
pub fn worker_slot_trace_jsonl(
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
pub async fn prewarm_workers<W, Spawn>(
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
    let mut workers: Vec<_> = stream::iter(0..jobs)
        .map(|slot| {
            let spawn_slot = Arc::clone(&spawn_slot);
            async move {
                let worker = tokio::task::spawn_blocking(move || spawn_slot(slot, jobs))
                    .await
                    .context("worker pre-warm task panicked")??;
                Ok::<(usize, W), anyhow::Error>((slot, worker))
            }
        })
        .buffer_unordered(jobs)
        .try_collect()
        .await?;
    workers.sort_unstable_by_key(|(slot, _)| *slot);
    Ok(workers)
}

/// Drive a ready queue to exhaustion. Each completion returns its slot to the pool and lets
/// the caller release new work. The dispatch index identifies static inputs even when
/// completions arrive out of order. A callback error stops further dispatch.
pub async fn run_with_ready_workers<W, In, Out>(
    workers: Vec<(usize, W)>,
    mut ready: VecDeque<In>,
    work_fn: impl Fn(&mut W, usize, In) -> Result<Out> + Send + Sync + 'static,
    mut on_complete: impl FnMut(usize, Result<Out>, &mut VecDeque<In>) -> Result<()>,
) -> Result<Vec<(usize, W)>>
where
    W: Send + 'static,
    In: Send + 'static,
    Out: Send + 'static,
{
    let jobs = workers.len();
    if jobs == 0 || ready.is_empty() {
        return Ok(workers);
    }
    let (tx, mut idle) = mpsc::unbounded_channel();
    for entry in workers {
        tx.send(entry)
            .map_err(|_| anyhow!("worker pool closed during initialization"))?;
    }
    let work_fn = Arc::new(work_fn);
    let mut pending = FuturesUnordered::new();
    let mut dispatch_index = 0;
    loop {
        while pending.len() < jobs {
            let Some(item) = ready.pop_front() else { break };
            let entry = idle
                .try_recv()
                .context("completed worker did not return its slot")?;
            let mut lease = CheckedOutWorker {
                entry: Some(entry),
                return_tx: tx.clone(),
            };
            let execute = Arc::clone(&work_fn);
            let index = dispatch_index;
            dispatch_index += 1;
            let handle = tokio::task::spawn_blocking(move || {
                let (slot, worker) = lease.entry.as_mut().expect("worker is checked out");
                execute(worker, *slot, item)
            });
            pending.push(async move {
                (
                    index,
                    handle
                        .await
                        .context("worker execution task panicked")
                        .and_then(|r| r),
                )
            });
        }

        let Some((index, result)) = pending.next().await else {
            break;
        };
        on_complete(index, result, &mut ready)?;
    }
    let mut returned = Vec::with_capacity(jobs);
    while let Ok(entry) = idle.try_recv() {
        returned.push(entry);
    }
    returned.sort_by_key(|(slot, _)| *slot);
    Ok(returned)
}

/// Execute a fixed list, refilling slots in completion order and returning outputs in input order.
pub async fn run_with_prewarmed_workers<W, In, Out, WorkFn>(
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
    let mut outputs = Vec::with_capacity(items.len());
    let workers = run_with_ready_workers(workers, items.into(), work_fn, |index, result, _| {
        outputs.push((index, result?));
        Ok(())
    })
    .await?;
    outputs.sort_unstable_by_key(|(index, _)| *index);
    Ok((
        outputs.into_iter().map(|(_, output)| output).collect(),
        workers,
    ))
}

/// Execute a fixed list, delivering errors and panics to the callback without aborting siblings.
pub async fn run_with_prewarmed_workers_isolated<W, In, Out, WorkFn, OnComplete>(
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
    let mut outputs = Vec::with_capacity(items.len());
    let workers = run_with_ready_workers(workers, items.into(), work_fn, |index, result, _| {
        on_item_complete(index, &result)?;
        outputs.push((index, result));
        Ok(())
    })
    .await?;
    outputs.sort_unstable_by_key(|(index, _)| *index);
    Ok((outputs, workers))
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
    #[test]
    fn blocked_first_item_leaves_other_slot_free_to_drain_the_queue() {
        let (release, gate) = std::sync::mpsc::channel();
        let gate = std::sync::Mutex::new(gate);
        let (outputs, workers) = run_on_lab_runtime(run_with_prewarmed_workers(
            vec![(0, Vec::new()), (1, Vec::new())],
            vec![0, 1, 2, 3],
            move |seen, _, item| {
                if item == 0 {
                    gate.lock().unwrap().recv_timeout(Duration::from_secs(5))?;
                } else if item == 3 {
                    release.send(())?;
                }
                seen.push(item);
                Ok(item)
            },
        ))
        .unwrap();
        assert_eq!(outputs, [0, 1, 2, 3]);
        assert_eq!(workers, [(0, vec![0]), (1, vec![1, 2, 3])]);
    }

    #[test]
    fn isolated_pool_returns_the_panicking_slot_and_continues() {
        let (outputs, workers) = run_on_lab_runtime(run_with_prewarmed_workers_isolated(
            vec![(0, 0)],
            vec![0, 1],
            |state, _, item| {
                *state += 1;
                if item == 0 {
                    panic!("deliberate worker failure")
                }
                Ok(item)
            },
            |_, _| Ok(()),
        ))
        .unwrap();
        assert!(outputs[0].1.is_err());
        assert_eq!(outputs[1].1.as_ref().unwrap(), &1);
        assert_eq!(workers, [(0, 2)]);
    }
}
