//! Viewport scroll state (`PaneScrollViewport`), drawer visibility (`SidebarMode`),
//! and Single-Pen schedule verification status (`PenScheduleVerification`).

use serde::{Deserialize, Serialize};

/// Right-hand drawer configuration for `portia-cli tui`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SidebarMode {
    /// Clean 100% full-width conversation & SQL workspace.
    #[default]
    Hidden,
    /// Power-user BPE token & `CartridgeBank` boundary inspector (`Ctrl+T` / `/trace`).
    RawTokenTrace,
}

impl SidebarMode {
    #[inline]
    #[must_use]
    pub const fn is_visible(self) -> bool {
        match self {
            Self::Hidden => false,
            Self::RawTokenTrace => true,
        }
    }
}

/// Explicit scroll viewport state for the Two-Pane TUI (replacing the overloaded
/// `0 == auto-bottom` sentinel).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PaneScrollViewport {
    /// When `true`, viewport automatically tracks `total_rows.saturating_sub(visible_rows)`.
    pub follow_tail: bool,
    /// Explicit top row offset when `follow_tail == false`.
    pub top_offset: usize,
}

impl Default for PaneScrollViewport {
    fn default() -> Self {
        Self::new_follow_tail()
    }
}

impl PaneScrollViewport {
    #[must_use]
    pub const fn new_follow_tail() -> Self {
        Self {
            follow_tail: true,
            top_offset: 0,
        }
    }

    #[must_use]
    pub fn resolve_top_offset(&self, total_rows: usize, visible_rows: usize) -> usize {
        let max_offset = total_rows.saturating_sub(visible_rows);
        if self.follow_tail {
            max_offset
        } else {
            self.top_offset.min(max_offset)
        }
    }

    pub fn scroll_up(&mut self, step: usize, total_rows: usize, visible_rows: usize) {
        let current = self.resolve_top_offset(total_rows, visible_rows);
        self.follow_tail = false;
        self.top_offset = current.saturating_sub(step);
    }

    pub fn scroll_down(&mut self, step: usize, total_rows: usize, visible_rows: usize) {
        let max_offset = total_rows.saturating_sub(visible_rows);
        let current = self.resolve_top_offset(total_rows, visible_rows);
        let next = (current + step).min(max_offset);
        self.top_offset = next;
        self.follow_tail = next >= max_offset;
    }
}

/// Closed 3-state verification lifecycle for Single-Pen schedule auditing on an assistant turn
/// (`|Type| == |ValidStates|`: never claims `Verified` while a streaming turn is still in flight).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PenScheduleVerification {
    Pending,
    Verified,
    Failed,
}

impl PenScheduleVerification {
    #[inline]
    #[must_use]
    pub const fn from_check(ok: bool) -> Self {
        if ok {
            Self::Verified
        } else {
            Self::Failed
        }
    }
}
