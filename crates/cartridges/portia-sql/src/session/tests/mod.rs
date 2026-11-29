//! Modular `LiveSqlSessionDriver`, `DriverObservation`, `<tool_response>` wire,
//! and stateful shadow-model `proptest` suites.

mod driver;
mod protocol;
mod stateful_proptest;

use crate::backend::SqlCancellation;
use std::sync::atomic::{AtomicUsize, Ordering};

pub(super) struct InterruptOnSecondPoll<'a> {
    view: &'a dyn SqlCancellation,
    handle: super::DriverInterruptHandle,
    polls: AtomicUsize,
}

impl<'a> InterruptOnSecondPoll<'a> {
    pub(super) fn new(view: &'a dyn SqlCancellation, handle: super::DriverInterruptHandle) -> Self {
        Self { view, handle, polls: AtomicUsize::new(0) }
    }

    pub(super) fn poll_count(&self) -> usize {
        self.polls.load(Ordering::Relaxed)
    }
}

impl SqlCancellation for InterruptOnSecondPoll<'_> {
    fn is_cancelled(&self) -> bool {
        if self.polls.fetch_add(1, Ordering::Relaxed) == 1 {
            self.handle.interrupt();
        }
        self.view.is_cancelled()
    }
}
