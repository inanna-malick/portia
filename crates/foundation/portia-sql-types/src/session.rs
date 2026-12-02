//! Physical SQL session facts shared by live environments, prompt rendering and recorded histories.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unrecognized channel {0:?}; expected colleague or subagent")]
pub struct UnknownCaller(pub String);
use serde::{Deserialize, Serialize};
use std::{fmt, str::FromStr};

/// Communication channel governing whether prompts, interrupts, and terminal-prose grading model a
/// human workplace colleague (`HumanColleague`) or an orchestrating parent LLM delegating tasks
/// to a SQL subagent over IPC (`SubagentIpc`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum InteractionChannel {
    #[default]
    #[serde(alias = "colleague")]
    HumanColleague,
    #[serde(alias = "subagent")]
    SubagentIpc,
}

impl InteractionChannel {
    pub const ALL: [Self; 2] = [Self::HumanColleague, Self::SubagentIpc];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HumanColleague => "human_colleague",
            Self::SubagentIpc => "subagent_ipc",
        }
    }

    #[must_use]
    pub const fn cli_slug(self) -> &'static str {
        match self {
            Self::HumanColleague => "colleague",
            Self::SubagentIpc => "subagent",
        }
    }

    #[must_use]
    pub const fn is_subagent(self) -> bool {
        matches!(self, Self::SubagentIpc)
    }

    #[must_use]
    pub const fn is_human_colleague(&self) -> bool {
        matches!(self, Self::HumanColleague)
    }
}

impl fmt::Display for InteractionChannel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.cli_slug())
    }
}

impl FromStr for InteractionChannel {
    type Err = UnknownCaller;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "colleague" | "human_colleague" | "human-colleague" => Ok(Self::HumanColleague),
            "subagent" | "subagent_ipc" | "subagent-ipc" | "ipc" => Ok(Self::SubagentIpc),
            other => Err(UnknownCaller(other.to_owned())),
        }
    }
}

/// Database connection write-permission mode currently enforced by a session.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum SessionAccessMode {
    #[default]
    ReadWrite,
    ReadOnly,
}

impl SessionAccessMode {
    /// Read typed observation access and old read-only flags. The old false
    /// default also appeared on Ask and other nondisclosing turns.
    pub fn deserialize_observed<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Self>, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Observed {
            Mode(SessionAccessMode),
            LegacyReadOnly(bool),
        }
        Ok(match Option::<Observed>::deserialize(deserializer)? {
            Some(Observed::Mode(mode)) => Some(mode),
            Some(Observed::LegacyReadOnly(true)) => Some(Self::ReadOnly),
            Some(Observed::LegacyReadOnly(false)) | None => None,
        })
    }

    #[must_use]
    pub const fn is_read_only(self) -> bool {
        matches!(self, Self::ReadOnly)
    }
}

/// Canonical SQL backend dialect supported by the SQL session driver.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SqlDialectKind {
    Sqlite,
    Postgres,
    MySql,
}

impl SqlDialectKind {
    pub const ALL: [Self; 3] = [Self::Sqlite, Self::Postgres, Self::MySql];

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sqlite => "sqlite",
            Self::Postgres => "postgres",
            Self::MySql => "mysql",
        }
    }

    #[inline]
    #[must_use]
    pub const fn text_cast_type(self) -> &'static str {
        match self {
            Self::Sqlite | Self::Postgres => "TEXT",
            Self::MySql => "CHAR",
        }
    }

    #[inline]
    #[must_use]
    pub const fn bigint_cast_type(self) -> &'static str {
        match self {
            Self::Sqlite | Self::Postgres => "BIGINT",
            Self::MySql => "SIGNED",
        }
    }

    #[must_use]
    pub fn quote_ident(self, ident: &str) -> String {
        match self {
            Self::Sqlite | Self::Postgres => Self::quote_ansi_ident(ident),
            Self::MySql => format!("`{}`", ident.replace('`', "``")),
        }
    }

    /// Portable ANSI SQL identifier quoting (`"ident"` with internal `"` doubled), accepted by
    /// SQLite, PostgreSQL, and `SqlxMultiDbBackend` MySQL pools (`ANSI_QUOTES` enabled on connect).
    #[must_use]
    pub fn quote_ansi_ident(ident: &str) -> String {
        format!("\"{}\"", ident.replace('"', "\"\""))
    }
}

impl fmt::Display for SqlDialectKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Physical SQL session metadata available before the first model action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SqlSessionSocket {
    pub dialect: SqlDialectKind,
    pub access: SessionAccessMode,
    pub caller: InteractionChannel,
}

const SQL_TOOL_NOTICE: &str = " (<sql> tool connected, schema undisclosed)";

impl SqlSessionSocket {
    /// Match only the finite, physical Byte-0 descriptor grammar.
    pub fn strip_system_envelope(wire: &str) -> Option<(Self, &str)> {
        let (line, suffix) = wire.strip_prefix("<|im_start|>system\nenv: ")?.split_once(".<|im_end|>\n")?;
        let descriptor = line.strip_suffix(SQL_TOOL_NOTICE)
            .or_else(|| line.strip_suffix(" (schema undisclosed)"))?;
        let (dialect, tail) = descriptor.split_once(", ")?;
        let (access, caller) = tail.split_once(", ")?;
        let dialect = match dialect {
            "sqlite3" => SqlDialectKind::Sqlite,
            "postgres" => SqlDialectKind::Postgres,
            "mysql" => SqlDialectKind::MySql,
            _ => return None,
        };
        let access = match access {
            "read-write" => SessionAccessMode::ReadWrite,
            "read-only" => SessionAccessMode::ReadOnly,
            _ => return None,
        };
        let caller = match caller {
            "colleague session" => InteractionChannel::HumanColleague,
            "subagent IPC" => InteractionChannel::SubagentIpc,
            _ => return None,
        };
        Some((
            Self {
                dialect,
                access,
                caller,
            },
            suffix,
        ))
    }

    #[must_use]
    pub fn system_envelope(self) -> String {
        let dialect = match self.dialect {
            SqlDialectKind::Sqlite => "sqlite3",
            other => other.as_str(),
        };
        let caller = match self.caller {
            InteractionChannel::HumanColleague => "colleague session",
            InteractionChannel::SubagentIpc => "subagent IPC",
        };
        format!(
            "<|im_start|>system\nenv: {dialect}, {}, {caller}{SQL_TOOL_NOTICE}.<|im_end|>\n",
            self.access.wire_label()
        )
    }
}

impl SessionAccessMode {
    #[must_use]
    pub const fn wire_label(self) -> &'static str {
        match self {
            Self::ReadOnly => "read-only",
            Self::ReadWrite => "read-write",
        }
    }
}
