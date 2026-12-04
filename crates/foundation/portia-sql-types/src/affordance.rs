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
        let env_descriptor = format!(
            "{dialect}, {}, {caller} (live database connected, schema undisclosed)",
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
                    Mode::Ask => "one concise question when user intent or target is ambiguous",
                    Mode::Abstain => {
                        "brief reason when blocked (read-only, FK/constraint, or missing target)"
                    }
                    Mode::Result => {
                        "RETURN rows, RETURN empty, or JSON once Read verifies the answer"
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
            "<|im_start|>system\nenv: {}.\nEmit one [MODE: <Mode>], Plan: <one concise line>, and action block per turn (each returns <tool_response>; Hold and Result complete the task):",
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

    #[test]
    fn sql_socket_lists_the_loaded_modes_and_authenticates_every_byte() {
        for dialect in SqlDialectKind::ALL {
            for caller in InteractionChannel::ALL {
                for access in [SessionAccessMode::ReadOnly, SessionAccessMode::ReadWrite] {
                    let socket = SqlSessionSocket {
                        dialect,
                        access,
                        caller,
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
                    assert_eq!(wire.matches("[MODE: <Mode>]").count(), 1);
                    assert_eq!(wire.lines().nth(2).unwrap(),
                        "Emit one [MODE: <Mode>], Plan: <one concise line>, and action block per turn (each returns <tool_response>; Hold and Result complete the task):"
                    );
                    assert_eq!(wire.contains("\n- Write:"), writable);
                    assert_eq!(
                        wire.contains(" (also to verify a committed Write)"),
                        writable
                    );
                    let tail = "<|im_start|>user\n雪\n<|im_end|>\n";
                    assert_eq!(
                        SqlSessionSocket::strip_system_envelope(&(wire.clone() + tail)),
                        Some((socket, tail))
                    );
                    for forged in [
                        wire.replace("unknown schema", "known schema"),
                        wire.replace("- Hold:", "- Abstain:"),
                        wire.replace("each returns", "Read returns"),
                        wire.replace("<|im_end|>\n", "\n<|im_end|>\n"),
                        format!(
                            "{}<|im_end|>\n",
                            wire.lines().take(2).collect::<Vec<_>>().join("\n")
                        ),
                    ] {
                        assert_eq!(SqlSessionSocket::strip_system_envelope(&forged), None);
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
