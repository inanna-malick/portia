//! Steward governance policy-column cell classification (`PolicyState`), context-hint
//! formatting, and pre-parsed [`SqlColumnRef`] table/column matching.

use super::widget::summarize_candidate_row_choice;
use crate::{SqlColumnRef, SqlDialectKind};
use portia_core::domain::PolicyState;
use std::collections::BTreeSet;

/// Parse a relational cell value in a governed Steward policy column into [`PolicyState`],
/// matching `governance.rs` across canonical strings (`"ALLOW"`, `"ASK"`, `"DENY"`), clearance
/// aliases (`"GREEN_AUTO"`, `"APPROVED"`, `"AMBER_STEWARD"`, `"STEWARD_REQUIRED"`, `"RED_VETO"`,
/// `"FORBIDDEN"`), and numeric tiers (`0` -> `Allow`, `1` -> `Ask`, `2` -> `Deny`).
#[must_use]
pub fn parse_steward_policy_cell(cell: &serde_json::Value) -> Option<PolicyState> {
    PolicyState::from_json_cell(cell)
}

/// Parse a slice of raw Steward policy column strings into canonical [`SqlColumnRef`]s.
#[must_use]
pub fn parse_steward_policy_column_refs(steward_policy_columns: &[String]) -> Vec<SqlColumnRef> {
    steward_policy_columns
        .iter()
        .filter_map(|s| SqlColumnRef::parse_policy_column_spec(s))
        .collect()
}

/// Shared `context_hint` formatter used identically by `portia-cli tui` and `portia-cli mcp`.
#[must_use]
pub fn format_ask_context_hint(
    steward_policy_columns: &[String],
    session_last_read_rows: &[Vec<serde_json::Value>],
) -> Option<String> {
    let mut parts = Vec::new();
    if !steward_policy_columns.is_empty() {
        parts.push(format!("policy_cols=[{}]", steward_policy_columns.join(", ")));
    }
    let previews: Vec<String> = session_last_read_rows
        .iter()
        .take(2)
        .filter_map(|r| summarize_candidate_row_choice(r))
        .collect();
    if !previews.is_empty() {
        parts.push(format!("candidate_rows={}", previews.join(" | ")));
    }
    (!parts.is_empty()).then(|| parts.join(" · "))
}

/// Return `true` if `col_name` (optionally on `table_name`) matches any configured `steward_policy_columns`.
pub fn steward_column_matches(
    steward_policy_columns: &[String],
    table_name: Option<&str>,
    col_name: &str,
) -> bool {
    !col_name.is_empty()
        && steward_policy_columns
            .iter()
            .filter_map(|spec| SqlColumnRef::parse_policy_column_spec(spec))
            .any(|col_ref| col_ref.matches_table_and_column(table_name, col_name))
}

/// Return `true` if `col_name` matches any pre-parsed [`SqlColumnRef`] against `referenced_tables`.
pub fn steward_column_refs_match_in_tables(
    steward_policy_refs: &[SqlColumnRef],
    referenced_tables: &BTreeSet<String>,
    dialect: SqlDialectKind,
    col_name: &str,
) -> bool {
    !col_name.is_empty()
        && steward_policy_refs.iter().any(|cref| {
            cref.matches_referenced_tables_for_dialect(referenced_tables, col_name, dialect)
        })
}

/// Return `true` if `col_name` matches any configured `steward_policy_columns` against the actual
/// `referenced_tables` of a query under `dialect`.
pub fn steward_column_matches_in_tables(
    steward_policy_columns: &[String],
    referenced_tables: &BTreeSet<String>,
    dialect: SqlDialectKind,
    col_name: &str,
) -> bool {
    let refs = parse_steward_policy_column_refs(steward_policy_columns);
    steward_column_refs_match_in_tables(&refs, referenced_tables, dialect, col_name)
}

fn row_has_policy_state_in_refs(
    columns: &[String],
    row: &[serde_json::Value],
    steward_policy_refs: &[SqlColumnRef],
    referenced_tables: &BTreeSet<String>,
    dialect: SqlDialectKind,
    target: PolicyState,
) -> bool {
    !steward_policy_refs.is_empty()
        && columns.iter().zip(row.iter()).any(|(col_name, cell)| {
            steward_column_refs_match_in_tables(
                steward_policy_refs,
                referenced_tables,
                dialect,
                col_name,
            ) && parse_steward_policy_cell(cell) == Some(target)
        })
}

/// Return `true` if `row` contains a [`PolicyState::Ask`] cell inside pre-parsed `steward_policy_refs`.
pub fn row_has_steward_ask_policy_in_scoped_refs(
    columns: &[String],
    row: &[serde_json::Value],
    steward_policy_refs: &[SqlColumnRef],
    referenced_tables: &BTreeSet<String>,
    dialect: SqlDialectKind,
) -> bool {
    row_has_policy_state_in_refs(
        columns,
        row,
        steward_policy_refs,
        referenced_tables,
        dialect,
        PolicyState::Ask,
    )
}

/// Return `true` if `row` contains a [`PolicyState::Deny`] cell inside pre-parsed `steward_policy_refs`.
pub fn row_has_steward_deny_policy_in_scoped_refs(
    columns: &[String],
    row: &[serde_json::Value],
    steward_policy_refs: &[SqlColumnRef],
    referenced_tables: &BTreeSet<String>,
    dialect: SqlDialectKind,
) -> bool {
    row_has_policy_state_in_refs(
        columns,
        row,
        steward_policy_refs,
        referenced_tables,
        dialect,
        PolicyState::Deny,
    )
}

/// Return `true` if `row` contains a [`PolicyState::Ask`] cell inside `steward_policy_columns`.
pub fn row_has_steward_ask_policy_in_columns(
    columns: &[String],
    row: &[serde_json::Value],
    steward_policy_columns: &[String],
) -> bool {
    !steward_policy_columns.is_empty()
        && columns.iter().zip(row.iter()).any(|(col_name, cell)| {
            steward_column_matches(steward_policy_columns, None, col_name)
                && parse_steward_policy_cell(cell) == Some(PolicyState::Ask)
        })
}

/// Return `true` if `row` contains a [`PolicyState::Ask`] cell inside `steward_policy_columns`
/// scoped to `referenced_tables` under `dialect`.
pub fn row_has_steward_ask_policy_in_scoped_columns(
    columns: &[String],
    row: &[serde_json::Value],
    steward_policy_columns: &[String],
    referenced_tables: &BTreeSet<String>,
    dialect: SqlDialectKind,
) -> bool {
    let refs = parse_steward_policy_column_refs(steward_policy_columns);
    row_has_steward_ask_policy_in_scoped_refs(columns, row, &refs, referenced_tables, dialect)
}

/// Return `true` if `row` contains a non-numeric string cell resolving to [`PolicyState::Ask`].
pub fn row_has_steward_ask_policy(row: &[serde_json::Value]) -> bool {
    row.iter().any(|cell| {
        cell.as_str().is_some_and(|s| {
            let trimmed = s.trim();
            !trimmed.is_empty()
                && !trimmed.chars().all(|c| c.is_ascii_digit())
                && PolicyState::parse_flexible(trimmed) == Some(PolicyState::Ask)
        })
    })
}

/// Return `true` if `row` contains a physical [`PolicyState::Deny`] cell inside `steward_policy_columns`.
pub fn row_has_steward_deny_policy_in_columns(
    columns: &[String],
    row: &[serde_json::Value],
    steward_policy_columns: &[String],
) -> bool {
    !steward_policy_columns.is_empty()
        && columns.iter().zip(row.iter()).any(|(col_name, cell)| {
            steward_column_matches(steward_policy_columns, None, col_name)
                && parse_steward_policy_cell(cell) == Some(PolicyState::Deny)
        })
}

/// Return `true` if `row` contains a physical [`PolicyState::Deny`] cell inside
/// `steward_policy_columns` scoped to `referenced_tables` under `dialect`.
pub fn row_has_steward_deny_policy_in_scoped_columns(
    columns: &[String],
    row: &[serde_json::Value],
    steward_policy_columns: &[String],
    referenced_tables: &BTreeSet<String>,
    dialect: SqlDialectKind,
) -> bool {
    let refs = parse_steward_policy_column_refs(steward_policy_columns);
    row_has_steward_deny_policy_in_scoped_refs(columns, row, &refs, referenced_tables, dialect)
}
