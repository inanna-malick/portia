//! Dialect-aware SQL/AST identifier newtype (`TableName`) preserving wire display casing.

use portia_sql::SqlDialectKind;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};

/// Identifier case-comparison semantics for [`TableName`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum IdentifierCaseSemantics {
    /// ASCII case-insensitive folding (SQLite identifiers and default wire/AST deserialization).
    #[default]
    SqliteFolded,
    /// Exact byte-preserving case distinction (quoted PostgreSQL / MySQL identifiers).
    ExactCase,
}

impl IdentifierCaseSemantics {
    #[must_use]
    pub const fn for_dialect(dialect: SqlDialectKind) -> Self {
        match dialect {
            SqlDialectKind::Sqlite => Self::SqliteFolded,
            SqlDialectKind::Postgres | SqlDialectKind::MySql => Self::ExactCase,
        }
    }
}

/// SQL/AST table or object identifier carrying [`IdentifierCaseSemantics`] while serializing as a plain wire string.
#[derive(Debug, Clone, Default)]
pub struct TableName {
    raw: String,
    case: IdentifierCaseSemantics,
}

impl TableName {
    /// Construct an ASCII case-folded identifier (SQLite default and Rust AST symbol keys).
    #[must_use]
    pub fn new(raw: impl Into<String>) -> Self {
        Self {
            raw: raw.into(),
            case: IdentifierCaseSemantics::SqliteFolded,
        }
    }

    /// Construct an identifier governed by `dialect`'s case-comparison rules.
    #[must_use]
    pub fn for_dialect(raw: impl Into<String>, dialect: SqlDialectKind) -> Self {
        Self {
            raw: raw.into(),
            case: IdentifierCaseSemantics::for_dialect(dialect),
        }
    }

    #[must_use]
    pub const fn case_semantics(&self) -> IdentifierCaseSemantics {
        self.case
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.raw
    }

    #[must_use]
    pub fn into_inner(self) -> String {
        self.raw
    }
}

impl Serialize for TableName {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.raw)
    }
}

impl<'de> Deserialize<'de> for TableName {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Ok(Self::new(raw))
    }
}

impl PartialEq for TableName {
    fn eq(&self, other: &Self) -> bool {
        if self.case != other.case {
            return false;
        }
        match self.case {
            IdentifierCaseSemantics::SqliteFolded => self.raw.eq_ignore_ascii_case(&other.raw),
            IdentifierCaseSemantics::ExactCase => self.raw == other.raw,
        }
    }
}

impl Eq for TableName {}

impl PartialOrd for TableName {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TableName {
    fn cmp(&self, other: &Self) -> Ordering {
        match self.case.cmp(&other.case) {
            Ordering::Equal => match self.case {
                IdentifierCaseSemantics::SqliteFolded => self
                    .raw
                    .bytes()
                    .map(|b| b.to_ascii_lowercase())
                    .cmp(other.raw.bytes().map(|b| b.to_ascii_lowercase())),
                IdentifierCaseSemantics::ExactCase => self.raw.as_bytes().cmp(other.raw.as_bytes()),
            },
            non_eq => non_eq,
        }
    }
}

impl Hash for TableName {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self.case {
            IdentifierCaseSemantics::SqliteFolded => {
                state.write_u8(0);
                for b in self.raw.bytes() {
                    state.write_u8(b.to_ascii_lowercase());
                }
            }
            IdentifierCaseSemantics::ExactCase => {
                state.write_u8(1);
                state.write(self.raw.as_bytes());
            }
        }
        state.write_u8(0xff);
    }
}

impl fmt::Display for TableName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.raw)
    }
}

impl AsRef<str> for TableName {
    fn as_ref(&self) -> &str {
        &self.raw
    }
}

impl From<&str> for TableName {
    fn from(s: &str) -> Self {
        Self::new(s)
    }
}

impl From<&String> for TableName {
    fn from(s: &String) -> Self {
        Self::new(s.clone())
    }
}

impl From<String> for TableName {
    fn from(s: String) -> Self {
        Self::new(s)
    }
}

impl PartialEq<str> for TableName {
    fn eq(&self, other: &str) -> bool {
        match self.case {
            IdentifierCaseSemantics::SqliteFolded => self.raw.eq_ignore_ascii_case(other),
            IdentifierCaseSemantics::ExactCase => self.raw == other,
        }
    }
}

impl PartialEq<&str> for TableName {
    fn eq(&self, other: &&str) -> bool {
        self == *other
    }
}

#[cfg(test)]
mod tests {
    use super::{IdentifierCaseSemantics, TableName};
    use portia_sql::SqlDialectKind;
    use std::collections::{BTreeMap, BTreeSet};

    #[test]
    fn table_name_folds_ascii_case_for_sqlite_while_preserving_wire_casing() {
        let mut versions = BTreeMap::new();
        versions.insert(TableName::for_dialect("Alpine_Wallets", SqlDialectKind::Sqlite), 3_u64);
        assert_eq!(versions.get(&TableName::from("alpine_wallets")), Some(&3));
        assert_eq!(versions.get(&TableName::from("ALPINE_WALLETS")), Some(&3));
        assert_eq!(
            serde_json::to_string(&versions).unwrap(),
            r#"{"Alpine_Wallets":3}"#
        );

        let mut set = BTreeSet::new();
        assert!(set.insert(TableName::from("Wallets")));
        assert!(!set.insert(TableName::from("wallets")));
        assert_eq!(set.iter().next().unwrap().as_str(), "Wallets");
    }

    #[test]
    fn table_name_preserves_distinct_case_entries_on_postgres_and_mysql() {
        for dialect in [SqlDialectKind::Postgres, SqlDialectKind::MySql] {
            let upper = TableName::for_dialect("Items", dialect);
            let lower = TableName::for_dialect("items", dialect);
            assert_eq!(upper.case_semantics(), IdentifierCaseSemantics::ExactCase);
            assert_ne!(upper, lower);

            let mut versions = BTreeMap::new();
            versions.insert(upper.clone(), 1_u64);
            versions.insert(lower.clone(), 2_u64);
            assert_eq!(versions.len(), 2);
            assert_eq!(versions.get(&upper), Some(&1));
            assert_eq!(versions.get(&lower), Some(&2));
            assert_eq!(
                serde_json::to_string(&versions).unwrap(),
                r#"{"Items":1,"items":2}"#
            );
        }

        let mut sqlite_versions = BTreeMap::new();
        sqlite_versions.insert(TableName::for_dialect("Items", SqlDialectKind::Sqlite), 1_u64);
        sqlite_versions.insert(TableName::for_dialect("items", SqlDialectKind::Sqlite), 2_u64);
        assert_eq!(sqlite_versions.len(), 1);
        assert_eq!(
            sqlite_versions.get(&TableName::for_dialect("ITEMS", SqlDialectKind::Sqlite)),
            Some(&2)
        );
    }
}
