//! The SQL session's mode inventory and its model-facing declaration.

use crate::{InteractionChannel, Mode, SessionAccessMode, SqlDialectKind, SqlSessionSocket};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModeAffordanceSpec {
    pub mode: Mode,
    pub summary: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionAffordanceTemplate {
    pub env_descriptor: String,
    pub modes: Vec<ModeAffordanceSpec>,
}

impl SessionAccessMode {
    /// The SQL toolset in socket display order. Per-turn grammar guards narrow it further.
    pub fn loaded_modes(self) -> impl Iterator<Item = Mode> {
        use Mode::*;
        [Probe, Read, Write, Ask, Abstain, Result]
            .into_iter()
            .filter(move |mode| *mode != Mode::Write || !self.is_read_only())
    }
}

impl SqlSessionSocket {
    #[must_use]
    pub fn affordance_template(self) -> SessionAffordanceTemplate {
        let dialect = match self.dialect {
            SqlDialectKind::Sqlite => "sqlite3",
            other => other.as_str(),
        };
        let caller = match self.caller {
            InteractionChannel::HumanColleague => "colleague session",
            InteractionChannel::SubagentIpc => "subagent IPC",
        };
        let date_clause = match self.current_date {
            Some(date) => format!(", date: {date}"),
            None => String::new(),
        };
        let env_descriptor = format!(
            "{dialect}, {}, {caller}{date_clause} (live database connected, schema undisclosed)",
            self.access.wire_label()
        );
        let modes = self
            .access
            .loaded_modes()
            .map(|mode| {
                let summary = match mode {
                    Mode::Probe => "SHOW TABLES; or DESCRIBE t1, t2; to inspect unknown schema",
                    Mode::Read if self.access.is_read_only() => "SELECT query on probed tables",
                    Mode::Read => {
                        "SELECT query on probed tables (also to verify a committed Write)"
                    }
                    Mode::Write => "INSERT, UPDATE, or DELETE on probed tables when read-write",
                    Mode::Ask => {
                        "one concise question to the caller when intent, column choice, or scope is ambiguous"
                    }
                    Mode::Abstain => {
                        "refuse only when blocked by read-only access, FK/CHECK constraint, or operator veto"
                    }
                    Mode::Result => {
                        "RETURN rows, RETURN empty (when Read returns 0 matching rows), or JSON once Read verifies the answer"
                    }
                };
                ModeAffordanceSpec {
                    mode,
                    summary: summary.into(),
                }
            })
            .collect();
        SessionAffordanceTemplate {
            env_descriptor,
            modes,
        }
    }

    #[must_use]
    pub fn system_envelope(self) -> String {
        self.affordance_template().system_envelope()
    }
}

impl SessionAffordanceTemplate {
    fn system_envelope(&self) -> String {
        let mut wire = format!(
            "<|im_start|>system\nenv: {}.\nEmit one [MODE: <Mode>], Plan: <concise English intent>, and action block per turn:",
            self.env_descriptor
        );
        for spec in &self.modes {
            wire.push_str("\n- ");
            wire.push_str(spec.mode.as_str());
            wire.push_str(": ");
            wire.push_str(&spec.summary);
        }
        wire.push_str("<|im_end|>\n");
        wire
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::IsoDate;

    #[test]
    fn iso_date_validates_calendar_bounds_and_unix_epochs() {
        assert_eq!(IsoDate::from_unix_seconds(0), IsoDate::new(1970, 1, 1));
        assert_eq!(
            IsoDate::from_unix_seconds(1_767_225_600),
            IsoDate::new(2026, 1, 1)
        );
        assert_eq!("2024-02-29".parse::<IsoDate>().ok(), IsoDate::new(2024, 2, 29));
        for bad in ["2026-02-29", "2026-13-01", "2026-00-10", "2026-11-31", "2026-1-03", "+026-11-03"] {
            assert!(bad.parse::<IsoDate>().is_err(), "accepted invalid date {bad:?}");
        }
        assert!(IsoDate::today_utc().is_some());
    }

    #[test]
    fn sql_socket_lists_the_loaded_modes_and_authenticates_every_byte() {
        let sample_date = IsoDate::new(2026, 11, 3).unwrap();
        for dialect in SqlDialectKind::ALL {
            for caller in InteractionChannel::ALL {
                for access in [SessionAccessMode::ReadOnly, SessionAccessMode::ReadWrite] {
                    for current_date in [None, Some(sample_date)] {
                        let socket = SqlSessionSocket {
                            dialect,
                            access,
                            caller,
                            current_date,
                        };
                        let table = socket.affordance_template();
                        let wire = socket.system_envelope();
                        let writable = !access.is_read_only();
                        assert_eq!(table.modes.len(), if writable { 6 } else { 5 });
                        let labels: Vec<_> =
                            table.modes.iter().map(|spec| spec.mode.as_str()).collect();
                        let expected: &[&str] = if writable {
                            &["Probe", "Read", "Write", "Ask", "Hold", "Result"]
                        } else {
                            &["Probe", "Read", "Ask", "Hold", "Result"]
                        };
                        assert_eq!(labels, expected);
                        assert_eq!(
                            table.modes.iter().any(|spec| spec.mode == Mode::Write),
                            writable
                        );
                        assert_eq!(
                            wire.contains(", date: 2026-11-03 (live database connected"),
                            current_date.is_some()
                        );
                        assert!(!wire.contains("missing target"));
                        assert!(!wire.contains("Hold and Result complete the task"));
                        assert_eq!(wire.matches("[MODE: <Mode>]").count(), 1);
                        assert_eq!(
                            wire.lines().nth(2).unwrap(),
                            "Emit one [MODE: <Mode>], Plan: <concise English intent>, and action block per turn:"
                        );
                        assert_eq!(wire.contains("\n- Write:"), writable);
                        assert_eq!(
                            wire.contains(" (also to verify a committed Write)"),
                            writable
                        );
                        let json = serde_json::to_value(socket).unwrap();
                        assert_eq!(json.get("current_date").is_some(), current_date.is_some());
                        assert_eq!(serde_json::from_value::<SqlSessionSocket>(json).unwrap(), socket);
                        let tail = "<|im_start|>user\n雪\n<|im_end|>\n";
                        assert_eq!(
                            SqlSessionSocket::strip_system_envelope(&(wire.clone() + tail)),
                            Some((socket, tail))
                        );
                        for forged in [
                            wire.replace("unknown schema", "known schema"),
                            wire.replace("- Hold:", "- Abstain:"),
                            wire.replace("concise English intent", "one concise line"),
                            wire.replace("2026-11-03", "2026-02-29"),
                            wire.replace("<|im_end|>\n", "\n<|im_end|>\n"),
                            format!(
                                "{}<|im_end|>\n",
                                wire.lines().take(2).collect::<Vec<_>>().join("\n")
                            ),
                        ] {
                            if forged != wire {
                                assert_eq!(SqlSessionSocket::strip_system_envelope(&forged), None);
                            }
                        }
                    }
                }
            }
        }
        let notice_only = format!(
            "<|im_start|>system\nenv: sqlite3, read-only, colleague session ({} tool connected, schema undisclosed).<|im_end|>\n",
            crate::RouteTag::ToDatabase.open_tag()
        );
        assert!(SqlSessionSocket::strip_system_envelope(&notice_only).is_none());
    }
}
