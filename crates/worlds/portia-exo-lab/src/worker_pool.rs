//! Prewarm all lab worker slots before dispatch, refill on completion, and return fixed-list
//! outputs in canonical order. The same pool supports dynamically released scenario nodes
//! and fault-isolated gym attempts. Blocking work returns its worker lease even on panic.

use anyhow::{anyhow, Context, Result};
use futures::stream::{self, FuturesUnordered, StreamExt, TryStreamExt};
use futures::FutureExt;
use std::collections::VecDeque;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use tokio::sync::oneshot;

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
        Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(|| handle.block_on(fut))
        }
        _ => Ok(shared_lab_runtime()?.block_on(fut)?),
    }
}

/// Derive a per-slot `--trace-jsonl` path (`<stem>.worker<slot>.<ext>`) when `jobs > 1` so
/// concurrent worker processes never interleave writes to the same JSONL file.
pub fn worker_slot_trace_jsonl(base: Option<&Path>, slot: usize, jobs: usize) -> Option<PathBuf> {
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
    return_tx: Option<oneshot::Sender<(usize, W)>>,
}

impl<W: Send + 'static> Drop for CheckedOutWorker<W> {
    fn drop(&mut self) {
        if let (Some(entry), Some(tx)) = (self.entry.take(), self.return_tx.take()) {
            let _ = tx.send(entry);
        }
    }
}

/// Pre-warm `jobs` worker slots concurrently (`0..jobs`) in exact slot order, failing fast if any
/// worker fails initialization before episode execution begins.
pub async fn prewarm_workers<W, Spawn>(jobs: usize, spawn_slot: Spawn) -> Result<Vec<(usize, W)>>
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
    affinity: Option<fn(&In, usize, &W) -> bool>,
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
    let mut available = VecDeque::from(workers);
    let work_fn = Arc::new(work_fn);
    let mut pending = FuturesUnordered::new();
    let mut dispatch_index = 0;
    loop {
        while pending.len() < jobs && !ready.is_empty() {
            // Match across all ready items and idle leases before spending a resident
            // worker on unrelated work. When no match is possible keep both FIFO orders.
            let (job, lease) = affinity
                .and_then(|matches| {
                    ready.iter().enumerate().find_map(|(job, item)| {
                        available
                            .iter()
                            .position(|(slot, worker)| matches(item, *slot, worker))
                            .map(|lease| (job, lease))
                    })
                })
                .unwrap_or((0, 0));
            let item = ready.remove(job).context("missing ready job")?;
            let entry = available
                .remove(lease)
                .context("completed worker did not return its slot")?;
            let (tx, returned) = oneshot::channel();
            let mut lease = CheckedOutWorker {
                entry: Some(entry),
                return_tx: Some(tx),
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
                    returned.await,
                )
            });
        }

        let Some(mut completion) = pending.next().await else {
            break;
        };
        // Release the descendants and the exact worker that produced them together.
        // Drain already-finished peers before matching leases to newly ready jobs.
        loop {
            let (index, result, entry) = completion;
            available.push_back(entry.context("completed worker did not return its lease")?);
            on_complete(index, result, &mut ready)?;
            let Some(next) = pending.next().now_or_never().flatten() else {
                break;
            };
            completion = next;
        }
    }
    let mut returned: Vec<_> = available.into();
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
    let workers =
        run_with_ready_workers(workers, items.into(), None, work_fn, |index, result, _| {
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
    let workers =
        run_with_ready_workers(workers, items.into(), None, work_fn, |index, result, _| {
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
    fn affinity_claims_a_resident_lease_even_behind_unrelated_ready_work() {
        let mut done = Vec::new();
        run_on_lab_runtime(run_with_ready_workers(
            vec![(0, Some(10)), (1, Some(11))],
            [None, Some(11), Some(10)].into(),
            Some(|parent, _, resident| parent.is_some() && parent == resident),
            |resident, slot, parent| {
                let old = resident.take();
                Ok((slot, parent, old))
            },
            |index, result, _| {
                done.push((index, result?));
                Ok(())
            },
        ))
        .unwrap();
        done.sort_by_key(|(index, _)| *index);
        assert_eq!(done[0].1, (1, Some(11), Some(11)));
        assert_eq!(done[1].1, (0, Some(10), Some(10)));
        assert!(done[2].1 .1.is_none());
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
