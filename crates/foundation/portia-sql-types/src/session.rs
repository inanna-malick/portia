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

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("invalid ISO calendar date {0:?}; expected valid YYYY-MM-DD")]
pub struct InvalidIsoDate(pub String);

/// Validated proleptic Gregorian `YYYY-MM-DD` calendar date (`0000..=9999`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct IsoDate {
    year: u16,
    month: u8,
    day: u8,
}

impl IsoDate {
    #[must_use]
    pub const fn new(year: u16, month: u8, day: u8) -> Option<Self> {
        if year > 9999 || month < 1 || month > 12 {
            return None;
        }
        let leap = (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400);
        let max_day = match month {
            1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
            4 | 6 | 9 | 11 => 30,
            2 if leap => 29,
            2 => 28,
            _ => return None,
        };
        if day < 1 || day > max_day {
            return None;
        }
        Some(Self { year, month, day })
    }

    #[must_use]
    pub const fn year(self) -> u16 {
        self.year
    }

    #[must_use]
    pub const fn month(self) -> u8 {
        self.month
    }

    #[must_use]
    pub const fn day(self) -> u8 {
        self.day
    }

    #[must_use]
    pub const fn from_unix_seconds(secs: i64) -> Option<Self> {
        let z = secs.div_euclid(86_400) + 719_468;
        let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
        let doe = (z - era * 146_097) as u64;
        let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
        let y = (yoe as i64) + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = doy - (153 * mp + 2) / 5 + 1;
        let m = if mp < 10 { mp + 3 } else { mp - 9 };
        let year = y + (m <= 2) as i64;
        if year < 0 || year > 9999 {
            return None;
        }
        Self::new(year as u16, m as u8, d as u8)
    }

    #[must_use]
    pub fn today_utc() -> Option<Self> {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?
            .as_secs();
        Self::from_unix_seconds(i64::try_from(secs).ok()?)
    }
}

impl fmt::Display for IsoDate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }
}

impl FromStr for IsoDate {
    type Err = InvalidIsoDate;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let b = raw.as_bytes();
        if b.len() != 10
            || b[4] != b'-'
            || b[7] != b'-'
            || !b[..4].iter().all(u8::is_ascii_digit)
            || !b[5..7].iter().all(u8::is_ascii_digit)
            || !b[8..10].iter().all(u8::is_ascii_digit)
        {
            return Err(InvalidIsoDate(raw.to_owned()));
        }
        let year = raw[..4].parse::<u16>().map_err(|_| InvalidIsoDate(raw.to_owned()))?;
        let month = raw[5..7].parse::<u8>().map_err(|_| InvalidIsoDate(raw.to_owned()))?;
        let day = raw[8..10].parse::<u8>().map_err(|_| InvalidIsoDate(raw.to_owned()))?;
        Self::new(year, month, day).ok_or_else(|| InvalidIsoDate(raw.to_owned()))
    }
}

impl Serialize for IsoDate {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for IsoDate {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        raw.parse().map_err(serde::de::Error::custom)
    }
}

/// Physical SQL session metadata available before the first model action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SqlSessionSocket {
    pub dialect: SqlDialectKind,
    pub access: SessionAccessMode,
    pub caller: InteractionChannel,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current_date: Option<IsoDate>,
}

impl SqlSessionSocket {
    #[must_use]
    pub const fn new(
        dialect: SqlDialectKind,
        access: SessionAccessMode,
        caller: InteractionChannel,
    ) -> Self {
        Self {
            dialect,
            access,
            caller,
            current_date: None,
        }
    }

    #[must_use]
    pub const fn with_current_date(mut self, current_date: Option<IsoDate>) -> Self {
        self.current_date = current_date;
        self
    }

    /// Match only the finite, physical Byte-0 descriptor grammar.
    pub fn strip_system_envelope(wire: &str) -> Option<(Self, &str)> {
        let (line, _) = wire.strip_prefix("<|im_start|>system\nenv: ")?.split_once('\n')?;
        let (descriptor, _) = line.split_once(" (")?;
        let (dialect, tail) = descriptor.split_once(", ")?;
        let (access, tail) = tail.split_once(", ")?;
        let (caller, current_date) = match tail.split_once(", ") {
            Some((caller, date_clause)) => (
                caller,
                Some(date_clause.strip_prefix("date: ")?.parse::<IsoDate>().ok()?),
            ),
            None => (tail, None),
        };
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
        let socket = Self {
            dialect,
            access,
            caller,
            current_date,
        };
        Some((socket, wire.strip_prefix(&socket.system_envelope())?))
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
