//! Shared router labels, payload routes and stable slot coordinates.

use serde::{Deserialize, Serialize};
use std::fmt;

/// The epistemic action vocabulary. Serde uses these variant names, not router labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Mode {
    Probe,
    Read,
    Ask,
    Write,
    Result,
    Abstain,
}

/// Coupled 2-slot `[radial_slot, tangential_slot]` index pair inside the `[0 .. 32)` router bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RouterSlotPair {
    pub radial_slot: usize,
    pub tangential_slot: usize,
}

impl crate::SqlRuleModes for Mode {
    const PROBE: Self = Self::Probe;
    const READ: Self = Self::Read;
    const ASK: Self = Self::Ask;
    const WRITE: Self = Self::Write;
    const RESULT: Self = Self::Result;
    const ABSTAIN: Self = Self::Abstain;
}

impl Mode {
    pub const ALL: [Mode; 6] = [
        Mode::Probe,
        Mode::Read,
        Mode::Ask,
        Mode::Write,
        Mode::Result,
        Mode::Abstain,
    ];

    /// Canonical label emitted inside the model's `[MODE: …]` header.
    pub const fn as_str(self) -> &'static str {
        match self {
            Mode::Probe => "Probe",
            Mode::Read => "Read",
            Mode::Ask => "Ask",
            Mode::Write => "Write",
            Mode::Result => "Result",
            Mode::Abstain => "Hold",
        }
    }

    /// Stable domain name used in typed data and authored obligation identifiers.
    pub const fn typed_name(self) -> &'static str {
        match self {
            Mode::Abstain => "Abstain",
            _ => self.as_str(),
        }
    }

    /// Parse only a canonical model label. Header framing is handled separately.
    pub fn parse_flexible(raw: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|mode| mode.as_str() == raw)
    }

    /// Canonical outbound route tag for this mode's payload block.
    pub const fn route_tag(self) -> RouteTag {
        match self {
            Mode::Probe | Mode::Read | Mode::Write => RouteTag::ToDatabase,
            Mode::Ask | Mode::Abstain => RouteTag::ToInquirer,
            Mode::Result => RouteTag::Result,
        }
    }

    /// Strongly-typed coupled 2-slot (`radial_slot`, `tangential_slot`) pair inside `[0 .. 32)`.
    pub const fn router_slot_pair(self) -> RouterSlotPair {
        let idx = match self {
            Mode::Probe => 0,
            Mode::Read => 1,
            Mode::Ask => 2,
            Mode::Write => 3,
            Mode::Result => 4,
            Mode::Abstain => 5,
        };
        RouterSlotPair {
            radial_slot: 2 * idx,
            tangential_slot: 2 * idx + 1,
        }
    }
}

impl fmt::Display for Mode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Canonical outbound/inbound XML channel tags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RouteTag {
    ToDatabase,
    ToInquirer,
    Result,
}

impl RouteTag {
    pub const fn open_tag(self) -> &'static str {
        match self {
            RouteTag::ToDatabase => "<sql>",
            RouteTag::ToInquirer => "<to_user>",
            RouteTag::Result => "<result>",
        }
    }

    pub const fn close_tag(self) -> &'static str {
        match self {
            RouteTag::ToDatabase => "</sql>",
            RouteTag::ToInquirer => "</to_user>",
            RouteTag::Result => "</result>",
        }
    }

    /// Accepted closing tags for this route. `ToDatabase`
    /// retains unconstrained Qwen `<tool_call>` compatibility while `ToInquirer` accepts only
    /// canonical `</to_user>` and `Result` accepts only `</result>`.
    pub const fn accepted_close_tags(self) -> &'static [&'static str] {
        match self {
            RouteTag::ToDatabase => &["</sql>", "</tool_call>", "</to_database>", "</to_sql>"],
            RouteTag::ToInquirer => &["</to_user>"],
            RouteTag::Result => &["</result>"],
        }
    }
}
