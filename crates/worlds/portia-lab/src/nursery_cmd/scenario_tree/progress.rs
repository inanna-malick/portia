//! Completion-driven telemetry. The sweep sends ordered wave boundaries but never waits for I/O between waves.

mod sidecar;
pub use sidecar::ProgressSidecar;

use portia_nursery::procedural_sql::NodeEvalVerdict;
use serde::Serialize;
use std::collections::BTreeMap;
use std::sync::mpsc::{self, Sender};
use std::thread;
use std::time::{Duration, Instant};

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

enum Message {
    Begin {
        depth: usize,
        total: usize,
        at: Instant,
    },
    Slot(Event),
    Stop,
}

pub(super) struct SweepProgress(Sender<Message>);

impl SweepProgress {
    pub(super) fn wave(&self, depth: usize, total: usize) -> SlotEvents {
        SlotEvents((total > 1).then(|| {
            let _ = self.0.send(Message::Begin {
                depth,
                total,
                at: Instant::now(),
            });
            self.0.clone()
        }))
    }
}

pub(super) struct SlotEvents(Option<Sender<Message>>);

impl SlotEvents {
    pub(super) fn started(&self, slot: usize, episode: usize, node: usize) {
        if let Some(tx) = &self.0 {
            let _ = tx.send(Message::Slot(Event::Started {
                slot,
                episode,
                node,
                at: Instant::now(),
            }));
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
            let _ = tx.send(Message::Slot(Event::Finished {
                slot,
                counts,
                at: Instant::now(),
            }));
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
    fn emit(&self) {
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
    }
}

struct Wave {
    started: Instant,
    clock: Instant,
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
            clock: started,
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
                self.clock = self.clock.max(at);
                self.active.insert(slot, (at, episode, node));
                return None;
            }
            Event::Finished { slot, counts, at } => {
                self.clock = self.clock.max(at);
                self.active.remove(&slot);
                let (passed, failed) = counts?;
                self.done += 1;
                self.passed += usize::from(passed);
                self.failed += usize::from(failed);
                self.clock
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

pub(super) fn observe<T>(
    sidecar: Option<&ProgressSidecar>,
    run: impl FnOnce(&SweepProgress) -> T,
) -> T {
    with_sinks(Tick::emit, sidecar.map(ProgressSidecar::writer), run)
}

fn with_sinks<T>(
    mut emit: impl FnMut(&Tick) + Send,
    write: Option<impl FnMut(Tick) + Send>,
    run: impl FnOnce(&SweepProgress) -> T,
) -> T {
    thread::scope(|scope| {
        let writer = write.map(|write| {
            let (send, ticks) = mpsc::channel();
            scope.spawn(move || ticks.into_iter().for_each(write));
            send
        });
        let (send, messages) = mpsc::channel();
        scope.spawn(move || {
            let mut current = None;
            for message in messages {
                match message {
                    Message::Begin { depth, total, at } => {
                        current = Some((depth, total, Wave::new(at)))
                    }
                    Message::Slot(event) => {
                        if let Some((depth, total, wave)) = &mut current {
                            if let Some(tick) = wave.record(*depth, *total, event) {
                                emit(&tick);
                                if let Some(send) = &writer {
                                    let _ = send.send(tick);
                                }
                            }
                        }
                    }
                    Message::Stop => break,
                }
            }
        });
        let progress = SweepProgress(send);
        let outcome = run(&progress);
        let _ = progress.0.send(Message::Stop);
        outcome
    })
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

    #[test]
    fn reordered_completions_cannot_rewind_elapsed_or_cadence() {
        let start = Instant::now();
        let mut wave = Wave::new(start);
        let mut finish = |slot, seconds| {
            wave.record(
                1,
                20,
                Event::Finished {
                    at: start + Duration::from_secs(seconds),
                    slot,
                    counts: Some((true, false)),
                },
            )
        };
        for _ in 0..8 {
            assert!(finish(0, 50).is_none());
        }
        assert_eq!(finish(0, 120).unwrap().elapsed_s, 120);
        assert_eq!(finish(1, 119).unwrap().elapsed_s, 120);
        assert!(finish(0, 179).is_none());
        assert_eq!(finish(1, 180).unwrap().elapsed_s, 180);
    }

    #[test]
    fn blocked_writer_does_not_block_later_ticks_or_next_wave() {
        let (entered, waiting) = mpsc::channel();
        let (resume, gate) = mpsc::channel();
        let (emitted, stderr) = mpsc::channel();
        let timeout = Duration::from_secs(5);
        with_sinks(
            move |tick| emitted.send((tick.depth, tick.done)).unwrap(),
            Some(move |tick: Tick| {
                if (tick.depth, tick.done) == (1, 10) {
                    entered.send(()).unwrap();
                    gate.recv().unwrap();
                }
            }),
            move |sweep| {
                let slots = sweep.wave(1, 20);
                for _ in 0..10 {
                    slots.finished(0, Some(&NodeEvalVerdict::Perfect));
                }
                waiting.recv_timeout(timeout).unwrap();
                for _ in 10..20 {
                    slots.finished(0, Some(&NodeEvalVerdict::Perfect));
                }
                let slots = sweep.wave(2, 10);
                for _ in 0..10 {
                    slots.finished(0, Some(&NodeEvalVerdict::Perfect));
                }
                for expected in [(1, 10), (1, 20), (2, 10)] {
                    assert_eq!(stderr.recv_timeout(timeout).unwrap(), expected);
                }
                resume.send(()).unwrap();
            },
        );
    }

    fn run_wave(sidecar: &ProgressSidecar, total: usize) {
        observe(Some(sidecar), |sweep| {
            let events = sweep.wave(1, total);
            for node in 0..total {
                events.started(0, 2, node);
                events.finished(
                    0,
                    Some(&NodeEvalVerdict::Ungraded {
                        reason: String::new(),
                    }),
                );
            }
        });
    }

    #[test]
    fn sidecar_is_written_only_on_multi_node_ticks() {
        let dir = tempfile::tempdir().unwrap();
        let report = dir.path().join("missing/parent/report.json");
        let path = report.with_added_extension("progress");
        let sidecar = ProgressSidecar::prepare(
            &report,
            [("--out-md", None), ("--failures-jsonl", None)],
            [],
        )
        .unwrap()
        .unwrap();
        for total in [1, 9, 10] {
            run_wave(&sidecar, total);
            assert_eq!(path.exists(), total == 10);
        }
        let tick: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(tick["done"], 10);
        assert_eq!(tick["total_in_depth"], 10);
        assert_eq!(tick["passed"], 0);
        assert_eq!(tick["failed"], 0);
        run_wave(&sidecar, 20);
        let tick: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(tick["done"], 20);
        sidecar.cleanup();
        assert_eq!(
            std::fs::read_dir(path.parent().unwrap()).unwrap().count(),
            0
        );
    }

    #[test]
    fn only_the_inode_published_by_this_run_may_be_overwritten_or_removed() {
        let dir = tempfile::tempdir().unwrap();
        let report = dir.path().join("report.json");
        let path = report.with_added_extension("progress");
        let sidecar = ProgressSidecar::prepare(
            &report,
            [("--out-md", None), ("--failures-jsonl", None)],
            [],
        )
        .unwrap()
        .unwrap();
        std::fs::write(&path, "pre-existing").unwrap();
        run_wave(&sidecar, 10);
        sidecar.cleanup();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "pre-existing");
        std::fs::remove_file(&path).unwrap();
        run_wave(&sidecar, 10);
        std::fs::rename(&path, dir.path().join("old")).unwrap();
        std::fs::write(&path, "replacement").unwrap();
        run_wave(&sidecar, 20);
        sidecar.cleanup();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "replacement");
        assert!(ProgressSidecar::prepare(
            &report,
            [("--out-md", None), ("--failures-jsonl", None)],
            [path.as_path()]
        )
        .unwrap()
        .is_none());
    }
}
