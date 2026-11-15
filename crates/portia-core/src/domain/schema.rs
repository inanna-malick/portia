//! Canonical relational schema descriptors (`CanonicalSqlType`, `ColumnConstraint`, `ColumnSchema`,
//! `TableSchema`, `ForeignKeyDeleteRule`, `ForeignKeyEdge`).

use super::benchmark_decoys::{is_quarantined_decoy_column_name, ColumnAliasClass};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;

/// Canonical 7-type context-window column vocabulary shared across SQLite, PostgreSQL, and MySQL.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CanonicalSqlType {
    Integer,
    Real,
    Boolean,
    Json,
    Timestamp,
    Blob,
    Text,
}

impl CanonicalSqlType {
    pub const ALL: [Self; 7] = [
        Self::Integer,
        Self::Real,
        Self::Boolean,
        Self::Json,
        Self::Timestamp,
        Self::Blob,
        Self::Text,
    ];

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Integer => "INTEGER",
            Self::Real => "REAL",
            Self::Boolean => "BOOLEAN",
            Self::Json => "JSON",
            Self::Timestamp => "TIMESTAMP",
            Self::Blob => "BLOB",
            Self::Text => "TEXT",
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_numeric(self) -> bool {
        matches!(self, Self::Integer | Self::Real)
    }
}

impl fmt::Display for CanonicalSqlType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl From<&str> for CanonicalSqlType {
    fn from(raw: &str) -> Self {
        normalize_sql_type_name(raw)
    }
}

impl From<String> for CanonicalSqlType {
    fn from(raw: String) -> Self {
        normalize_sql_type_name(&raw)
    }
}

impl Serialize for CanonicalSqlType {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for CanonicalSqlType {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Ok(normalize_sql_type_name(&raw))
    }
}

/// Normalize any raw SQL column type declaration into [`CanonicalSqlType`].
#[must_use]
pub fn normalize_sql_type_name(raw: &str) -> CanonicalSqlType {
    let base = raw
        .trim()
        .split('(')
        .next()
        .unwrap_or("")
        .trim()
        .trim_end_matches("[]")
        .trim()
        .to_ascii_uppercase();
    let head = base
        .strip_suffix(" UNSIGNED")
        .or_else(|| base.strip_suffix(" ZEROFILL"))
        .unwrap_or(&base)
        .trim();
    match head {
        "INT" | "INT2" | "INT4" | "INT8" | "INTEGER" | "TINYINT" | "SMALLINT" | "MEDIUMINT"
        | "BIGINT" | "SERIAL" | "SMALLSERIAL" | "BIGSERIAL" | "SERIAL2" | "SERIAL4"
        | "SERIAL8" | "OID" | "YEAR" => CanonicalSqlType::Integer,
        "REAL" | "FLOAT" | "FLOAT4" | "FLOAT8" | "DOUBLE" | "DOUBLE PRECISION" | "NUMERIC"
        | "DECIMAL" | "DEC" | "FIXED" | "MONEY" => CanonicalSqlType::Real,
        "BOOL" | "BOOLEAN" => CanonicalSqlType::Boolean,
        "JSON" | "JSONB" => CanonicalSqlType::Json,
        "DATE" | "TIME" | "TIMETZ" | "DATETIME" | "TIMESTAMP" | "TIMESTAMPTZ"
        | "TIMESTAMP WITH TIME ZONE" | "TIMESTAMP WITHOUT TIME ZONE" | "TIME WITH TIME ZONE"
        | "TIME WITHOUT TIME ZONE" | "INTERVAL" => CanonicalSqlType::Timestamp,
        "BLOB" | "TINYBLOB" | "MEDIUMBLOB" | "LONGBLOB" | "BYTEA" | "BINARY" | "VARBINARY"
        | "BIT VARYING" | "VARBIT" | "BIT" => CanonicalSqlType::Blob,
        _ if head.contains("INT") => CanonicalSqlType::Integer,
        _ if head.contains("BOOL") => CanonicalSqlType::Boolean,
        _ if head.contains("JSON") => CanonicalSqlType::Json,
        _ if head.contains("BLOB") || head.contains("BYTEA") || head.contains("BINARY") => {
            CanonicalSqlType::Blob
        }
        _ if head.contains("TIME") || head.contains("DATE") => CanonicalSqlType::Timestamp,
        _ if ["FLOAT", "DOUBLE", "REAL", "NUMERIC", "DECIMAL"]
            .iter()
            .any(|k| head.contains(k)) =>
        {
            CanonicalSqlType::Real
        }
        _ => CanonicalSqlType::Text,
    }
}

/// Closed 3-state relational nullability & primary-key constraint (`|Type| == |ValidStates|`).
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ColumnConstraint {
    #[default]
    Nullable,
    NotNull,
    PrimaryKey,
}

impl ColumnConstraint {
    #[inline]
    #[must_use]
    pub const fn is_primary_key(self) -> bool {
        matches!(self, Self::PrimaryKey)
    }

    #[inline]
    #[must_use]
    pub const fn is_not_null(self) -> bool {
        matches!(self, Self::NotNull | Self::PrimaryKey)
    }

    #[inline]
    #[must_use]
    pub const fn is_nullable(self) -> bool {
        matches!(self, Self::Nullable)
    }

    #[inline]
    #[must_use]
    pub const fn from_pk_and_notnull(is_pk: bool, notnull: bool) -> Self {
        if is_pk {
            Self::PrimaryKey
        } else if notnull {
            Self::NotNull
        } else {
            Self::Nullable
        }
    }
}

/// Canonical physical column schema descriptor across SQLite, PostgreSQL, and MySQL.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ColumnSchema {
    #[serde(default)]
    pub cid: i64,
    pub name: String,
    pub col_type: CanonicalSqlType,
    #[serde(default)]
    pub constraint: ColumnConstraint,
}

impl ColumnSchema {
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        col_type: impl Into<CanonicalSqlType>,
        constraint: ColumnConstraint,
    ) -> Self {
        Self {
            cid: 0,
            name: name.into(),
            col_type: col_type.into(),
            constraint,
        }
    }

    #[must_use]
    pub fn with_cid(
        cid: i64,
        name: impl Into<String>,
        col_type: impl Into<CanonicalSqlType>,
        constraint: ColumnConstraint,
    ) -> Self {
        Self {
            cid,
            name: name.into(),
            col_type: col_type.into(),
            constraint,
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_primary_key(&self) -> bool {
        self.constraint.is_primary_key()
    }

    #[inline]
    #[must_use]
    pub const fn notnull(&self) -> bool {
        self.constraint.is_not_null()
    }

    #[inline]
    #[must_use]
    pub const fn nullable(&self) -> bool {
        self.constraint.is_nullable()
    }

    /// Synthetic nursery test-oracle decoy classification (`benchmark_decoys::ColumnAliasClass`).
    #[must_use]
    pub fn alias_class(&self) -> ColumnAliasClass {
        ColumnAliasClass::classify_column_name(&self.name)
    }
}

/// Canonical physical SQLite table schema descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableSchema {
    pub table_name: String,
    pub columns: Vec<ColumnSchema>,
    #[serde(default)]
    pub row_count: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub foreign_keys: Vec<ForeignKeyEdge>,
}

impl TableSchema {
    #[must_use]
    pub fn new(table_name: impl Into<String>, columns: Vec<ColumnSchema>) -> Self {
        Self {
            table_name: table_name.into(),
            columns,
            row_count: 0,
            foreign_keys: Vec::new(),
        }
    }

    #[must_use]
    pub fn with_row_count(mut self, row_count: usize) -> Self {
        self.row_count = row_count;
        self
    }

    #[must_use]
    pub fn with_foreign_keys(mut self, foreign_keys: Vec<ForeignKeyEdge>) -> Self {
        self.foreign_keys = foreign_keys;
        self
    }

    #[must_use]
    pub fn column_name_set(&self) -> std::collections::BTreeSet<String> {
        self.columns.iter().map(|c| c.name.clone()).collect()
    }

    #[must_use]
    pub fn column_names(&self) -> Vec<String> {
        self.columns.iter().map(|c| c.name.clone()).collect()
    }

    #[must_use]
    pub fn primary_key_column(&self) -> Option<&str> {
        self.columns
            .iter()
            .find(|c| c.is_primary_key())
            .map(|c| c.name.as_str())
    }

    /// Filter non-decoy columns for opt-in synthetic nursery test-oracle checks.
    #[must_use]
    pub fn live_columns(&self) -> Vec<&ColumnSchema> {
        self.columns
            .iter()
            .filter(|c| !is_quarantined_decoy_column_name(&c.name))
            .collect()
    }

    /// Filter synthetic decoy columns for opt-in nursery test-oracle checks.
    #[must_use]
    pub fn decoy_columns(&self) -> Vec<&ColumnSchema> {
        self.columns
            .iter()
            .filter(|c| is_quarantined_decoy_column_name(&c.name))
            .collect()
    }

    /// Return a copy omitting synthetic benchmark decoy columns (`benchmark_decoys`).
    #[must_use]
    pub fn without_quarantined_decoys(&self) -> Self {
        let columns = self
            .columns
            .iter()
            .filter(|c| c.is_primary_key() || !is_quarantined_decoy_column_name(&c.name))
            .cloned()
            .collect();
        Self {
            table_name: self.table_name.clone(),
            columns,
            row_count: self.row_count,
            foreign_keys: self.foreign_keys.clone(),
        }
    }
}

/// Referential integrity action on a [`ForeignKeyEdge`]: exactly the five actions SQLite accepts
/// after `ON DELETE` (`PRAGMA foreign_key_list` column 6), so an observed rule is never guessed and
/// never collapsed onto a neighbouring one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ForeignKeyDeleteRule {
    Cascade,
    Restrict,
    SetNull,
    SetDefault,
    NoAction,
}

impl ForeignKeyDeleteRule {
    #[inline]
    pub const fn as_sql_str(self) -> &'static str {
        match self {
            ForeignKeyDeleteRule::Cascade => "ON DELETE CASCADE",
            ForeignKeyDeleteRule::Restrict => "ON DELETE RESTRICT",
            ForeignKeyDeleteRule::SetNull => "ON DELETE SET NULL",
            ForeignKeyDeleteRule::SetDefault => "ON DELETE SET DEFAULT",
            ForeignKeyDeleteRule::NoAction => "ON DELETE NO ACTION",
        }
    }

    /// Parse the exact spelling SQLite reports in `PRAGMA foreign_key_list` column 6.
    ///
    /// `None` means "not a referential action SQLite can emit", i.e. a corrupt/foreign pragma row —
    /// the caller must surface it rather than substitute a default.
    #[must_use]
    pub fn parse_sqlite_spelling(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "CASCADE" => Some(ForeignKeyDeleteRule::Cascade),
            "RESTRICT" => Some(ForeignKeyDeleteRule::Restrict),
            "SET NULL" => Some(ForeignKeyDeleteRule::SetNull),
            "SET DEFAULT" => Some(ForeignKeyDeleteRule::SetDefault),
            "NO ACTION" => Some(ForeignKeyDeleteRule::NoAction),
            _ => None,
        }
    }
}

/// Directed foreign-key dependency edge between a child table and a parent table.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ForeignKeyEdge {
    pub child_table: String,
    pub child_fk_column: String,
    pub parent_table: String,
    pub parent_pk_column: String,
    pub on_delete: ForeignKeyDeleteRule,
}

impl ForeignKeyEdge {
    /// Canonical `ON <parent_table>.<parent_col> = <child_table>.<child_col>` clause for a
    /// `FROM <base_table> JOIN <join_table> ON ...` query.
    pub fn canonical_on_condition(&self, base_table: &str) -> String {
        if base_table.eq_ignore_ascii_case(&self.parent_table) {
            format!(
                "{}.{} = {}.{}",
                self.parent_table, self.parent_pk_column, self.child_table, self.child_fk_column
            )
        } else {
            format!(
                "{}.{} = {}.{}",
                self.child_table, self.child_fk_column, self.parent_table, self.parent_pk_column
            )
        }
    }
}
