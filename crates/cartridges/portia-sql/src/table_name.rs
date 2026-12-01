//! Dialect-aware SQL/AST identifier algebra (`TableName` + `IdentifierCaseSemantics`)
//! preserving wire display casing while enforcing exact vs. folded comparison per [`SqlDialectKind`].

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sqlparser::ast::{Ident, ObjectName};

use crate::backend::SqlDialectKind;

/// Identifier case-comparison semantics for [`TableName`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum IdentifierCaseSemantics {
    /// ASCII case-insensitive folding (SQLite identifiers and default wire/AST deserialization).
    #[default]
    SqliteFolded,
    /// Exact byte-preserving case distinction (PostgreSQL / MySQL catalog identifiers).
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

/// SQL identifier with its comparison law. A bare wire string denotes an ASCII-folded name.
#[derive(Debug, Clone, Default)]
pub struct TableName {
    raw: String,
    case: IdentifierCaseSemantics,
}

impl TableName {
    pub(crate) fn escaped_probe_ident(raw: &str) -> Option<String> {
        raw.contains(['\r', '\n']).then(|| Self::escape_wire_ident(raw))
    }

    pub(crate) fn escape_wire_ident(raw: &str) -> String {
        let escaped = raw.replace('\\', "\\\\").replace('\r', "\\r").replace('\n', "\\n");
        format!("E{}", SqlDialectKind::quote_ansi_ident(&escaped))
    }

    pub(crate) fn decode_escaped_probe_ident(quoted_value: &str) -> Option<String> {
        if quoted_value.contains(['\r', '\n']) { return None; }
        let mut chars = quoted_value.chars();
        let mut raw = String::new();
        while let Some(ch) = chars.next() {
            raw.push(if ch == '\\' {
                match chars.next()? { '\\' => '\\', 'r' => '\r', 'n' => '\n', _ => return None }
            } else { ch });
        }
        raw.contains(['\r', '\n']).then_some(raw)
    }

    /// Construct an ASCII case-folded identifier (SQLite default and Rust AST symbol keys).
    #[must_use]
    pub fn new(raw: impl Into<String>) -> Self {
        Self {
            raw: raw.into(),
            case: IdentifierCaseSemantics::SqliteFolded,
        }
    }

    /// Construct a catalog identifier governed by `dialect`'s case-comparison rules.
    #[must_use]
    pub fn for_dialect(raw: impl Into<String>, dialect: SqlDialectKind) -> Self {
        Self {
            raw: raw.into(),
            case: IdentifierCaseSemantics::for_dialect(dialect),
        }
    }

    /// Resolve a tokenized/parsed identifier `(value, quote_style)` under `dialect`:
    /// - Unquoted identifiers fold lowercase on `Sqlite | Postgres` and preserve exact case on `MySql`.
    /// - Quoted identifiers preserve exact case on all dialects, paired with `IdentifierCaseSemantics::for_dialect(dialect)`.
    #[must_use]
    pub fn from_value_and_quote_style(
        value: &str,
        quote_style: Option<char>,
        dialect: SqlDialectKind,
    ) -> Self {
        let normalized = match (quote_style, dialect) {
            (None, SqlDialectKind::Sqlite | SqlDialectKind::Postgres) => value.to_ascii_lowercase(),
            (None, SqlDialectKind::MySql) | (Some(_), _) => value.to_string(),
        };
        Self {
            raw: normalized,
            case: IdentifierCaseSemantics::for_dialect(dialect),
        }
    }

    /// Resolve a `sqlparser::ast::Ident` under `dialect`.
    #[must_use]
    pub fn from_ast_ident(ident: &Ident, dialect: SqlDialectKind) -> Self {
        Self::from_value_and_quote_style(&ident.value, ident.quote_style, dialect)
    }

    /// Resolve the leaf table identifier of a `sqlparser::ast::ObjectName` under `dialect`.
    #[must_use]
    pub fn from_object_name_leaf(name: &ObjectName, dialect: SqlDialectKind) -> Self {
        match name.0.last() {
            Some(ident) => Self::from_ast_ident(ident, dialect),
            None => Self::for_dialect(String::new(), dialect),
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
        match self.case {
            IdentifierCaseSemantics::SqliteFolded => serializer.serialize_str(&self.raw),
            IdentifierCaseSemantics::ExactCase => {
                use serde::ser::SerializeStruct;
                let mut record = serializer.serialize_struct("ExactTableName", 1)?;
                record.serialize_field("exact", &self.raw)?;
                record.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for TableName {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged, deny_unknown_fields)]
        enum Wire {
            Folded(String),
            Exact { exact: String },
        }
        Ok(match Wire::deserialize(deserializer)? {
            Wire::Folded(raw) => Self::new(raw),
            Wire::Exact { exact: raw } => Self { raw, case: IdentifierCaseSemantics::ExactCase },
        })
    }
}

/// JSON object keys cannot carry a structured identifier. Folded maps retain
/// the standard SQLite wire. Exact or mixed maps carry the identifier at each entry.
pub(crate) mod versions_wire {
    use super::{IdentifierCaseSemantics, TableName};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::collections::BTreeMap;

    pub(crate) fn serialize<S: Serializer>(versions: &BTreeMap<TableName, u64>, serializer: S) -> Result<S::Ok, S::Error> {
        if versions.keys().all(|name| name.case_semantics() == IdentifierCaseSemantics::SqliteFolded) {
            versions.serialize(serializer)
        } else {
            serializer.collect_seq(versions)
        }
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<BTreeMap<TableName, u64>, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Wire {
            Folded(BTreeMap<String, u64>),
            Entries(Vec<(TableName, u64)>),
        }
        let entries = match Wire::deserialize(deserializer)? {
            Wire::Folded(map) => map.into_iter().map(|(raw, value)| (TableName::new(raw), value)).collect(),
            Wire::Entries(entries) => entries,
        };
        let mut versions = BTreeMap::new();
        for (name, version) in entries {
            if versions.insert(name, version).is_some() {
                return Err(serde::de::Error::custom("duplicate table version identity"));
            }
        }
        Ok(versions)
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
    use std::collections::{BTreeMap, BTreeSet};

    use sqlparser::ast::Ident;

    use super::{IdentifierCaseSemantics, TableName};
    use crate::SqlDialectKind;

    #[test]
    fn table_name_folds_ascii_case_for_sqlite_while_preserving_wire_casing() {
        let mut versions = BTreeMap::new();
        versions.insert(
            TableName::for_dialect("Alpine_Wallets", SqlDialectKind::Sqlite),
            3_u64,
        );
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
            assert_eq!(serde_json::from_value::<TableName>(serde_json::json!({"exact":"Items"})).unwrap(), upper);
            assert_eq!(serde_json::from_value::<TableName>(serde_json::json!({"exact":"items"})).unwrap(), lower);
        }

        let mut sqlite_versions = BTreeMap::new();
        sqlite_versions.insert(
            TableName::for_dialect("Items", SqlDialectKind::Sqlite),
            1_u64,
        );
        sqlite_versions.insert(
            TableName::for_dialect("items", SqlDialectKind::Sqlite),
            2_u64,
        );
        assert_eq!(sqlite_versions.len(), 1);
        assert_eq!(
            sqlite_versions.get(&TableName::for_dialect("ITEMS", SqlDialectKind::Sqlite)),
            Some(&2)
        );
    }

    #[test]
    fn version_wire_preserves_homonyms_and_the_case_law_even_for_identical_spelling() {
        #[derive(Debug, PartialEq, serde::Serialize, serde::Deserialize)]
        struct Versions(#[serde(with = "super::versions_wire")] BTreeMap<TableName, u64>);
        let folded = TableName::new("Items");
        let legacy: Versions = serde_json::from_str(r#"{"Items":3}"#).unwrap();
        assert_eq!(legacy.0[&TableName::new("ITEMS")], 3);
        assert_eq!(serde_json::to_string(&legacy).unwrap(), r#"{"Items":3}"#);
        let values = Versions(BTreeMap::from([
            (folded, 3),
            (TableName::for_dialect("Items", SqlDialectKind::Postgres), 1),
            (TableName::for_dialect("items", SqlDialectKind::Postgres), 2),
        ]));
        let json = serde_json::to_string(&values).unwrap();
        assert_eq!(serde_json::from_str::<Versions>(&json).unwrap(), values);
        assert!(serde_json::from_str::<Versions>(r#"{"Items":1,"items":2}"#).is_err());
        let pg_ident = sqlparser::ast::Ident::new("ÄBO");
        assert_eq!(TableName::from_ast_ident(&pg_ident, SqlDialectKind::Postgres).as_str(), "Äbo");
    }

    #[test]
    fn from_ast_ident_obeys_postgres_folding_vs_mysql_exact_unquoted_case() {
        let unquoted_mixed = Ident::new("Items");
        let quoted_mixed = Ident::with_quote('"', "Items");

        // PostgreSQL folds unquoted `Items` -> `"items"`, keeps quoted `"Items"` -> `"Items"`.
        let pg_unquoted = TableName::from_ast_ident(&unquoted_mixed, SqlDialectKind::Postgres);
        let pg_quoted = TableName::from_ast_ident(&quoted_mixed, SqlDialectKind::Postgres);
        assert_eq!(pg_unquoted.as_str(), "items");
        assert_eq!(pg_quoted.as_str(), "Items");
        assert_ne!(pg_unquoted, pg_quoted);
        assert_eq!(
            pg_unquoted,
            TableName::for_dialect("items", SqlDialectKind::Postgres)
        );
        assert_eq!(
            pg_quoted,
            TableName::for_dialect("Items", SqlDialectKind::Postgres)
        );

        // MySQL (`lower_case_table_names = 0`) preserves exact case on both unquoted and quoted.
        let my_unquoted = TableName::from_ast_ident(&unquoted_mixed, SqlDialectKind::MySql);
        let my_quoted = TableName::from_ast_ident(&quoted_mixed, SqlDialectKind::MySql);
        assert_eq!(my_unquoted.as_str(), "Items");
        assert_eq!(my_quoted.as_str(), "Items");
        assert_eq!(my_unquoted, my_quoted);
        assert_ne!(
            my_unquoted,
            TableName::for_dialect("items", SqlDialectKind::MySql)
        );

        // SQLite folds unquoted to lowercase and matches case-insensitively against quoted.
        let sq_unquoted = TableName::from_ast_ident(&unquoted_mixed, SqlDialectKind::Sqlite);
        let sq_quoted = TableName::from_ast_ident(&quoted_mixed, SqlDialectKind::Sqlite);
        assert_eq!(sq_unquoted.as_str(), "items");
        assert_eq!(sq_quoted.as_str(), "Items");
        assert_eq!(sq_unquoted, sq_quoted);
    }
}
