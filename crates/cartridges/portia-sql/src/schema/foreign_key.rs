//! Referential integrity actions (`ForeignKeyDeleteRule`) and directed foreign-key edges (`ForeignKeyEdge`).

use serde::{Deserialize, Serialize};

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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constraint_id: Option<String>,
    #[serde(default)]
    pub column_order: usize,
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
