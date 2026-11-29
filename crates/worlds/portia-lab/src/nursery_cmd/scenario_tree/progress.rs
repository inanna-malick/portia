//! Completion-driven telemetry for one BFS wave; never owns workers or node outcomes.

use portia_nursery::procedural_sql::NodeEvalVerdict;
use serde::Serialize;
use std::collections::BTreeMap;
use std::future::Future;
use std::path::Path;
use std::time::{Duration, Instant};
use tokio::sync::mpsc::{self, UnboundedSender};

enum Event {
    Started {
        slot: usize,
        episode: usize,
        node: usize,
        at: Instant,
    },
    Finished {
        slot: usize,
        counts: Option<(bool, bool)>,
        at: Instant,
    },
}

pub(super) struct SlotEvents(Option<UnboundedSender<Event>>);

impl SlotEvents {
    pub(super) fn started(&self, slot: usize, episode: usize, node: usize) {
        if let Some(tx) = &self.0 {
            let _ = tx.send(Event::Started {
                slot,
                episode,
                node,
                at: Instant::now(),
            });
        }
    }

    pub(super) fn finished(&self, slot: usize, verdict: Option<&NodeEvalVerdict>) {
        if let Some(tx) = &self.0 {
            let counts = verdict.map(|grade| {
                (
                    grade.is_pass(),
                    matches!(grade, NodeEvalVerdict::Failed { .. }),
                )
            });
            let _ = tx.send(Event::Finished {
                slot,
                counts,
                at: Instant::now(),
            });
        }
    }
}

#[derive(Serialize)]
struct Tick {
    depth: usize,
    done: usize,
    total_in_depth: usize,
    passed: usize,
    failed: usize,
    elapsed_s: u64,
    active: String,
}

impl Tick {
    fn emit(&self, path: Option<&Path>) {
        eprintln!(
            "[nursery] depth={} progress={}/{} passed={} failed={} elapsed={}s active={}",
            self.depth,
            self.done,
            self.total_in_depth,
            self.passed,
            self.failed,
            self.elapsed_s,
            self.active
        );
        if let Some(path) = path {
            if path
                .parent()
                .is_some_and(|parent| !parent.as_os_str().is_empty() && !parent.is_dir())
            {
                return;
            }
            if let Err(err) = crate::write_json_atomic_persist(path, self) {
                eprintln!("[nursery] could not write {}: {err:#}", path.display());
            }
        }
    }
}

struct Wave {
    started: Instant,
    last_tick: Instant,
    done: usize,
    passed: usize,
    failed: usize,
    active: BTreeMap<usize, (Instant, usize, usize)>,
}

impl Wave {
    fn new(started: Instant) -> Self {
        Self {
            started,
            last_tick: started,
            done: 0,
            passed: 0,
            failed: 0,
            active: BTreeMap::new(),
        }
    }

    fn record(&mut self, depth: usize, total_in_depth: usize, event: Event) -> Option<Tick> {
        let now = match event {
            Event::Started {
                slot,
                episode,
                node,
                at,
            } => {
                self.active.insert(slot, (at, episode, node));
                return None;
            }
            Event::Finished { slot, counts, at } => {
                self.active.remove(&slot);
                let (passed, failed) = counts?;
                self.done += 1;
                self.passed += usize::from(passed);
                self.failed += usize::from(failed);
                at
            }
        };
        if !self.done.is_multiple_of(10)
            && now.duration_since(self.last_tick) < Duration::from_secs(60)
        {
            return None;
        }
        self.last_tick = now;
        let mut active: Vec<_> = self.active.values().copied().collect();
        active.sort_unstable();
        let slots: Vec<_> = active
            .into_iter()
            .take(4)
            .map(|(since, ep, nid)| {
                format!("(ep{ep}.n{nid} {}s)", now.duration_since(since).as_secs())
            })
            .collect();
        Some(Tick {
            depth,
            total_in_depth,
            done: self.done,
            passed: self.passed,
            failed: self.failed,
            elapsed_s: now.duration_since(self.started).as_secs(),
            active: if slots.is_empty() {
                "-".into()
            } else {
                slots.join(" ")
            },
        })
    }
}

pub(super) fn wave(
    depth: usize,
    total: usize,
    path: Option<&Path>,
) -> (SlotEvents, impl Future<Output = anyhow::Result<()>> + '_) {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let mut state = Wave::new(Instant::now());
    let observe = async move {
        while let Some(event) = rx.recv().await {
            if let Some(tick) = state.record(depth, total, event) {
                let path = path.map(Path::to_path_buf);
                if let Err(err) =
                    tokio::task::spawn_blocking(move || tick.emit(path.as_deref())).await
                {
                    eprintln!("[nursery] progress reporter: {err}");
                }
            }
        }
        Ok(())
    };
    (SlotEvents((total > 1).then_some(tx)), observe)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ticks_on_tenths_or_first_completion_after_sixty_seconds() {
        let start = Instant::now();
        let mut state = Wave::new(start);
        let mut finish = |seconds| {
            state.record(
                1,
                20,
                Event::Finished {
                    slot: 0,
                    counts: Some((true, false)),
                    at: start + Duration::from_secs(seconds),
                },
            )
        };
        assert!(finish(59).is_none());
        assert_eq!(finish(60).unwrap().done, 2);
        for _ in 3..10 {
            assert!(finish(119).is_none());
        }
        assert_eq!(finish(119).unwrap().done, 10);
        assert!(finish(178).is_none());
        let tick = finish(179).unwrap();
        assert_eq!(
            (tick.done, tick.passed, tick.failed, tick.elapsed_s),
            (12, 12, 0, 179)
        );
        assert_eq!(tick.active, "-");
    }

    #[test]
    fn shows_only_four_oldest_still_running_nodes() {
        let start = Instant::now();
        let mut state = Wave::new(start);
        for (slot, seconds) in [40, 0, 10, 20, 5, 30].into_iter().enumerate() {
            assert!(state
                .record(
                    2,
                    15,
                    Event::Started {
                        slot,
                        episode: slot + 1,
                        node: slot,
                        at: start + Duration::from_secs(seconds),
                    }
                )
                .is_none());
        }
        let tick = state
            .record(
                2,
                15,
                Event::Finished {
                    slot: 1,
                    counts: Some((false, true)),
                    at: start + Duration::from_secs(60),
                },
            )
            .unwrap();
        assert_eq!(
            tick.active,
            "(ep5.n4 55s) (ep3.n2 50s) (ep4.n3 40s) (ep6.n5 30s)"
        );
        assert_eq!((tick.passed, tick.failed, tick.done), (0, 1, 1));
    }

    #[tokio::test]
    async fn sidecar_is_written_only_on_multi_node_ticks() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("report.json.progress");
        for total in [1, 9, 10] {
            let (events, observe) = wave(1, total, Some(&path));
            for node in 0..total {
                events.started(0, 2, node);
                events.finished(
                    0,
                    Some(&NodeEvalVerdict::Ungraded {
                        reason: String::new(),
                    }),
                );
            }
            drop(events);
            observe.await.unwrap();
            assert_eq!(path.exists(), total == 10);
        }
        let tick: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(tick["done"], 10);
        assert_eq!(tick["total_in_depth"], 10);
        assert_eq!(tick["passed"], 0);
        assert_eq!(tick["failed"], 0);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }
}
