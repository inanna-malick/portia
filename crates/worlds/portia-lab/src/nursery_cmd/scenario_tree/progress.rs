//! Completion-driven telemetry tracks each depth independently while trees advance concurrently.

use portia_nursery::procedural_sql::NodeEvalVerdict;
use serde::Serialize;
use std::collections::BTreeMap;
use std::io::{self, Write};
use std::path::Path;
use std::sync::mpsc::{self, Sender};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProgressOutcome {
    NoVerdict,
    Passed,
    Failed,
    Ungraded,
}

impl From<Option<&NodeEvalVerdict>> for ProgressOutcome {
    fn from(verdict: Option<&NodeEvalVerdict>) -> Self {
        match verdict {
            None => Self::NoVerdict,
            Some(NodeEvalVerdict::Perfect | NodeEvalVerdict::Cleared { .. }) => Self::Passed,
            Some(NodeEvalVerdict::Failed { .. }) => Self::Failed,
            Some(NodeEvalVerdict::NeedsReview | NodeEvalVerdict::Ungraded { .. }) => Self::Ungraded,
        }
    }
}

enum Event {
    Started {
        slot: usize,
        episode: usize,
        node: usize,
        at: Instant,
    },
    Finished {
        slot: usize,
        outcome: ProgressOutcome,
        at: Instant,
    },
}

enum Message {
    Scheduled {
        depth: usize,
        count: usize,
        at: Instant,
    },
    Slot(usize, Event),
    Line(String),
    Stop,
}

pub(super) struct SweepProgress(Sender<Message>);

impl SweepProgress {
    pub(super) fn line(&self, text: String) {
        let _ = self.0.send(Message::Line(text));
    }

    pub(super) fn wave(&self, depth: usize, total: usize) -> SlotEvents {
        let slots = SlotEvents {
            depth,
            tx: self.0.clone(),
        };
        slots.add(total);
        slots
    }
}

pub(super) struct SlotEvents {
    depth: usize,
    tx: Sender<Message>,
}

impl SlotEvents {
    pub(super) fn add(&self, count: usize) {
        if count > 0 {
            let _ = self.tx.send(Message::Scheduled {
                depth: self.depth,
                count,
                at: Instant::now(),
            });
        }
    }

    pub(super) fn started(&self, slot: usize, episode: usize, node: usize) {
        let _ = self.tx.send(Message::Slot(
            self.depth,
            Event::Started {
                slot,
                episode,
                node,
                at: Instant::now(),
            },
        ));
    }

    pub(super) fn finished(&self, slot: usize, verdict: Option<&NodeEvalVerdict>) {
        let _ = self.tx.send(Message::Slot(
            self.depth,
            Event::Finished {
                slot,
                outcome: verdict.into(),
                at: Instant::now(),
            },
        ));
    }
}

#[derive(Serialize)]
#[serde(tag = "status", rename = "running")]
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
    fn line(&self) -> String {
        format!(
            "[nursery] depth={} progress={}/{} passed={} failed={} elapsed={}s active={}",
            self.depth,
            self.done,
            self.total_in_depth,
            self.passed,
            self.failed,
            self.elapsed_s,
            self.active
        )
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
            Event::Finished { slot, outcome, at } => {
                self.clock = self.clock.max(at);
                self.active.remove(&slot);
                match outcome {
                    ProgressOutcome::NoVerdict => return None,
                    ProgressOutcome::Passed => self.passed += 1,
                    ProgressOutcome::Failed => self.failed += 1,
                    ProgressOutcome::Ungraded => {}
                }
                self.done += 1;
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

pub(super) fn observe<T>(progress_file: Option<&Path>, run: impl FnOnce(&SweepProgress) -> T) -> T {
    let write = progress_file.map(|path| {
        move |tick: Tick| {
            crate::write_json_atomic_persist(path, &tick)
                .map_err(|err| format!("[nursery] could not publish {}: {err:#}", path.display()))
        }
    });
    with_sinks(|line| writeln!(io::stderr().lock(), "{line}"), write, run)
}

fn with_sinks<T>(
    mut emit: impl FnMut(String) -> io::Result<()> + Send,
    write: Option<impl FnMut(Tick) -> Result<(), String> + Send>,
    run: impl FnOnce(&SweepProgress) -> T,
) -> T {
    thread::scope(|scope| {
        let (stderr, lines) = mpsc::channel();
        scope.spawn(move || {
            for line in lines {
                let _ = emit(line);
            }
        });
        let writer = write.map(|mut write| {
            let (send, ticks) = mpsc::channel();
            let warnings = stderr.clone();
            scope.spawn(move || {
                for tick in ticks {
                    if let Err(warning) = write(tick) {
                        let _ = warnings.send(warning);
                    }
                }
            });
            send
        });
        let (send, messages) = mpsc::channel();
        scope.spawn(move || {
            let mut waves = BTreeMap::new();
            for message in messages {
                match message {
                    Message::Scheduled { depth, count, at } => {
                        let (total, _) = waves.entry(depth).or_insert_with(|| (0, Wave::new(at)));
                        *total += count;
                    }
                    Message::Slot(depth, event) => {
                        if let Some((total, wave)) = waves.get_mut(&depth) {
                            if let Some(tick) = wave.record(depth, *total, event) {
                                let _ = stderr.send(tick.line());
                                if let Some(send) = &writer {
                                    let _ = send.send(tick);
                                }
                            }
                        }
                    }
                    Message::Line(text) => {
                        let _ = stderr.send(text);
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
    fn every_outcome_releases_the_slot_and_counts_one_or_zero_verdicts() {
        use portia_nursery::procedural_sql::OracleFailure;

        let start = Instant::now();
        for (verdict, expected) in [
            (None, (0, 0, 0)),
            (Some(NodeEvalVerdict::Perfect), (1, 1, 0)),
            (
                Some(NodeEvalVerdict::Cleared {
                    codes: Default::default(),
                }),
                (1, 1, 0),
            ),
            (
                Some(NodeEvalVerdict::Failed {
                    failure: OracleFailure::EmptyTrace,
                }),
                (1, 0, 1),
            ),
            (
                Some(NodeEvalVerdict::Ungraded {
                    reason: String::new(),
                }),
                (1, 0, 0),
            ),
        ] {
            let mut wave = Wave::new(start);
            wave.record(
                0,
                1,
                Event::Started {
                    slot: 0,
                    episode: 0,
                    node: 0,
                    at: start,
                },
            );
            let tick = wave.record(
                0,
                1,
                Event::Finished {
                    slot: 0,
                    outcome: verdict.as_ref().into(),
                    at: start + Duration::from_secs(60),
                },
            );
            assert!(wave.active.is_empty());
            assert_eq!((wave.done, wave.passed, wave.failed), expected);
            assert_eq!(tick.is_some(), verdict.is_some());
        }
    }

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
                    outcome: ProgressOutcome::Passed,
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
                    outcome: ProgressOutcome::Failed,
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
                    outcome: ProgressOutcome::Passed,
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
    fn interleaved_depths_keep_separate_totals_and_running_slots() {
        let mut ticks = Vec::new();
        with_sinks(
            |_| Ok(()),
            Some(|tick: Tick| {
                ticks.push((tick.depth, tick.done, tick.total_in_depth, tick.active));
                Ok(())
            }),
            |sweep| {
                let roots = sweep.wave(0, 11);
                roots.started(0, 3, 0);
                let children = sweep.wave(1, 5);
                children.add(5);
                for _ in 0..10 {
                    children.finished(1, Some(&NodeEvalVerdict::Perfect));
                    roots.finished(1, Some(&NodeEvalVerdict::Perfect));
                }
            },
        );
        assert_eq!(ticks.len(), 2);
        assert_eq!(
            (ticks[0].0, ticks[0].1, ticks[0].2, ticks[0].3.as_str()),
            (1, 10, 10, "-")
        );
        assert_eq!((ticks[1].0, ticks[1].1, ticks[1].2), (0, 10, 11));
        assert!(ticks[1].3.contains("ep3.n0"));
    }

    #[test]
    fn blocked_writer_does_not_block_later_ticks_or_next_wave() {
        let (entered, waiting) = mpsc::channel();
        let (resume, gate) = mpsc::channel();
        let (emitted, stderr) = mpsc::channel();
        let timeout = Duration::from_secs(5);
        with_sinks(
            move |line| {
                emitted.send(line).unwrap();
                Ok(())
            },
            Some(move |tick: Tick| {
                if (tick.depth, tick.done) == (1, 10) {
                    entered.send(()).unwrap();
                    gate.recv().unwrap();
                }
                Ok(())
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
                for (depth, done, total) in [(1, 10, 20), (1, 20, 20), (2, 10, 10)] {
                    let line = stderr.recv_timeout(timeout).unwrap();
                    assert!(line
                        .starts_with(&format!("[nursery] depth={depth} progress={done}/{total} ")));
                }
                resume.send(()).unwrap();
            },
        );
    }

    fn run_wave(path: &Path, total: usize) {
        observe(Some(path), |sweep| {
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
    fn progress_ticks_create_missing_parents_and_replace_prior_snapshots() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("missing/parent/watch");
        for total in [1, 9, 10] {
            run_wave(&path, total);
            assert_eq!(path.exists(), total == 10);
        }
        let prior_snapshot = std::fs::File::open(&path).unwrap();
        run_wave(&path, 20);
        let tick: serde_json::Value = serde_json::from_reader(prior_snapshot).unwrap();
        assert_eq!(tick["status"], "running");
        assert_eq!(tick["done"], 10);
        assert_eq!(tick["total_in_depth"], 10);
        assert_eq!(tick["passed"], 0);
        assert_eq!(tick["failed"], 0);
        let tick: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(tick["done"], 20);
        assert_eq!(
            std::fs::read_dir(path.parent().unwrap()).unwrap().count(),
            1
        );
    }

    #[test]
    fn stalled_then_broken_stderr_does_not_stop_progress_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("progress");
        let (entered, stalled) = mpsc::channel();
        let (resume, gate) = mpsc::channel();
        let (published, snapshots) = mpsc::channel();
        let timeout = Duration::from_secs(5);
        with_sinks(
            move |line| {
                if line.contains("progress=10/20") {
                    entered.send(()).unwrap();
                    gate.recv_timeout(timeout).unwrap();
                }
                Err(io::ErrorKind::BrokenPipe.into())
            },
            Some(|tick: Tick| {
                crate::write_json_atomic_persist(&path, &tick).unwrap();
                published.send((tick.depth, tick.done)).unwrap();
                Ok(())
            }),
            |sweep| {
                let slots = sweep.wave(1, 20);
                for _ in 0..10 {
                    slots.finished(0, Some(&NodeEvalVerdict::Perfect));
                }
                stalled.recv_timeout(timeout).unwrap();
                for _ in 10..20 {
                    slots.finished(0, Some(&NodeEvalVerdict::Perfect));
                }
                for done in [10, 20] {
                    assert_eq!(snapshots.recv_timeout(timeout).unwrap(), (1, done));
                }
                resume.send(()).unwrap();
                let slots = sweep.wave(2, 10);
                for _ in 0..10 {
                    slots.finished(0, Some(&NodeEvalVerdict::Perfect));
                }
                assert_eq!(snapshots.recv_timeout(timeout).unwrap(), (2, 10));
            },
        );
    }
}
