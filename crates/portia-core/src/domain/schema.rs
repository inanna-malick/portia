//! Canonical relational schema descriptors (`CanonicalSqlType`, `ColumnConstraint`, `ColumnSchema`,
//! `TableSchema`, `ForeignKeyDeleteRule`, `ForeignKeyEdge`).

use super::benchmark_decoys::{is_quarantined_decoy_column_name, ColumnAliasClass};
use super::foreign_key::ForeignKeyEdge;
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

/// Closed 5-state column default, identity, and computed-expression generation policy across
/// SQLite, PostgreSQL, and MySQL (`|Type| == |ValidStates|`; replaces lossy `has_default: bool`).
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ColumnGenerationPolicy {
    /// Ordinary base column with no server default or auto-generation.
    #[default]
    None,
    /// Explicit `DEFAULT <expr>` (including PostgreSQL `SERIAL` sequence defaults and MySQL `DEFAULT_GENERATED`).
    DefaultExpr,
    /// Server-generated identity permitting explicit override (`PostgreSQL GENERATED BY DEFAULT AS IDENTITY`,
    /// MySQL `AUTO_INCREMENT`, and SQLite non-`WITHOUT ROWID` single-column `INTEGER PRIMARY KEY`).
    GeneratedByDefaultIdentity,
    /// Strict `PostgreSQL GENERATED ALWAYS AS IDENTITY` (omitted in ordinary `INSERT` and forbidden in
    /// explicit `INSERT` / positional `VALUES` / `UPDATE SET` without `OVERRIDING SYSTEM VALUE`).
    GeneratedAlwaysIdentity,
    /// Virtual or stored computed expression column (`GENERATED ALWAYS AS (expr) VIRTUAL|STORED` across
    /// PostgreSQL, MySQL, and SQLite `PRAGMA table_xinfo` `hidden IN (2, 3)`): forbidden in `INSERT` and `UPDATE`.
    GeneratedExpression { stored: bool },
}

impl ColumnGenerationPolicy {
    /// True when an `INSERT` statement may omit this column (`DefaultExpr`, `Generated*`).
    #[inline]
    #[must_use]
    pub const fn is_omittable_in_insert(self) -> bool {
        !matches!(self, Self::None)
    }

    /// True when a primary-key column MUST appear explicitly in every `INSERT` column list.
    #[inline]
    #[must_use]
    pub const fn requires_explicit_pk_insert(self) -> bool {
        matches!(self, Self::None)
    }

    /// True when an explicit `INSERT INTO t (col, ...) VALUES (<val>, ...)` may assign a literal value.
    #[inline]
    #[must_use]
    pub const fn allows_explicit_insert_value(self) -> bool {
        matches!(
            self,
            Self::None | Self::DefaultExpr | Self::GeneratedByDefaultIdentity
        )
    }

    /// True when column presence forbids un-columned positional `INSERT INTO t VALUES (...)` tuples.
    #[inline]
    #[must_use]
    pub const fn forbids_positional_insert_values(self) -> bool {
        matches!(
            self,
            Self::GeneratedAlwaysIdentity | Self::GeneratedExpression { .. }
        )
    }

    /// True when `UPDATE t SET col = <expr>` is legal in standard ANSI DML.
    #[inline]
    #[must_use]
    pub const fn allows_update_assignment(self) -> bool {
        matches!(
            self,
            Self::None | Self::DefaultExpr | Self::GeneratedByDefaultIdentity
        )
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
    #[serde(default)]
    pub generation: ColumnGenerationPolicy,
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
            generation: ColumnGenerationPolicy::None,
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
            generation: ColumnGenerationPolicy::None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_generation(mut self, generation: ColumnGenerationPolicy) -> Self {
        self.generation = generation;
        self
    }

    #[inline]
    #[must_use]
    pub const fn is_omittable_in_insert(&self) -> bool {
        self.generation.is_omittable_in_insert()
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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelationKind {
    #[default]
    BaseTable,
    View,
}

/// Catalog descriptor for a readable relation across SQLite, PostgreSQL, and MySQL.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableSchema {
    #[serde(default)]
    pub relation_kind: RelationKind,
    pub table_name: String,
    pub columns: Vec<ColumnSchema>,
    #[serde(default)]
    pub row_count: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub foreign_keys: Vec<ForeignKeyEdge>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub referenced_by: Vec<ForeignKeyEdge>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub check_constraints: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unique_constraints: Vec<Vec<String>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub triggers: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub view_definition: Option<String>,
}

impl TableSchema {
    #[must_use]
    pub fn new(table_name: impl Into<String>, columns: Vec<ColumnSchema>) -> Self {
        Self {
            relation_kind: RelationKind::BaseTable,
            table_name: table_name.into(),
            columns,
            row_count: 0,
            foreign_keys: Vec::new(),
            referenced_by: Vec::new(),
            check_constraints: Vec::new(),
            unique_constraints: Vec::new(),
            triggers: Vec::new(),
            view_definition: None,
        }
    }

    #[must_use]
    pub fn with_relation_kind(mut self, kind: RelationKind) -> Self {
        self.relation_kind = kind;
        self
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
    pub fn with_referenced_by(mut self, referenced_by: Vec<ForeignKeyEdge>) -> Self {
        self.referenced_by = referenced_by;
        self
    }

    #[must_use]
    pub fn with_check_constraints(mut self, check_constraints: Vec<String>) -> Self {
        self.check_constraints = check_constraints;
        self
    }

    #[must_use]
    pub fn with_unique_constraints(mut self, unique_constraints: Vec<Vec<String>>) -> Self {
        self.unique_constraints = unique_constraints;
        self
    }

    #[must_use]
    pub fn with_triggers(mut self, triggers: Vec<String>) -> Self {
        self.triggers = triggers;
        self
    }

    #[must_use]
    pub fn with_view_definition(mut self, view_definition: Option<String>) -> Self {
        self.view_definition = view_definition;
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
            relation_kind: self.relation_kind,
            table_name: self.table_name.clone(),
            columns,
            row_count: self.row_count,
            foreign_keys: self.foreign_keys.clone(),
            referenced_by: self.referenced_by.clone(),
            check_constraints: self.check_constraints.clone(),
            unique_constraints: self.unique_constraints.clone(),
            triggers: self.triggers.clone(),
            view_definition: self.view_definition.clone(),
        }
    }
}
