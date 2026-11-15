//! Steward governance policy-column cell classification (`PolicyState`), context-hint
//! formatting, and multi-row candidate clarification matching.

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
            .filter_map(|spec| SqlColumnRef::parse_sql_binding(spec))
            .any(|col_ref| col_ref.matches_table_and_column(table_name, col_name))
}

/// Return `true` if `col_name` matches any configured `steward_policy_columns` against the actual
/// `referenced_tables` of a query under `dialect` (`wallets.tier` never false-matches `products.tier`,
/// and `"Items".tier` never false-matches `"items"` on `Postgres | MySql`).
pub fn steward_column_matches_in_tables(
    steward_policy_columns: &[String],
    referenced_tables: &BTreeSet<String>,
    dialect: SqlDialectKind,
    col_name: &str,
) -> bool {
    !col_name.is_empty()
        && steward_policy_columns.iter().any(|spec| {
            match SqlColumnRef::parse_sql_binding(spec) {
                Some(col_ref) => match &col_ref.table_qualifier {
                    None => col_ref.matches_table_and_column_for_dialect("", col_name, dialect),
                    Some(_) => referenced_tables.iter().any(|tbl| {
                        col_ref.matches_table_and_column_for_dialect(tbl, col_name, dialect)
                    }),
                },
                None => col_name.eq_ignore_ascii_case(spec.trim()),
            }
        })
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
    !steward_policy_columns.is_empty()
        && columns.iter().zip(row.iter()).any(|(col_name, cell)| {
            steward_column_matches_in_tables(
                steward_policy_columns,
                referenced_tables,
                dialect,
                col_name,
            ) && parse_steward_policy_cell(cell) == Some(PolicyState::Ask)
        })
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
    !steward_policy_columns.is_empty()
        && columns.iter().zip(row.iter()).any(|(col_name, cell)| {
            steward_column_matches_in_tables(
                steward_policy_columns,
                referenced_tables,
                dialect,
                col_name,
            ) && parse_steward_policy_cell(cell) == Some(PolicyState::Deny)
        })
}

fn contains_standalone_token_lower(haystack_lower: &str, needle_lower: &str) -> bool {
    !needle_lower.is_empty()
        && haystack_lower.match_indices(needle_lower).any(|(idx, _)| {
            let before_ok = haystack_lower[..idx]
                .chars()
                .next_back()
                .is_none_or(|c| !c.is_ascii_alphanumeric() && c != '_');
            let after_ok = haystack_lower[idx + needle_lower.len()..]
                .chars()
                .next()
                .is_none_or(|c| !c.is_ascii_alphanumeric() && c != '_');
            before_ok && after_ok
        })
}

/// Determine whether a clarification reply selects a [`PolicyState::Ask`] row using `steward_policy_columns`.
pub fn resolve_clarification_steward_ask_from_rows_with_columns(
    clarification: &str,
    columns: &[String],
    candidate_rows: &[Vec<serde_json::Value>],
    steward_policy_columns: &[String],
) -> Option<bool> {
    if steward_policy_columns.is_empty() {
        return None;
    }
    resolve_clarification_steward_ask_from_rows_inner(
        clarification,
        candidate_rows,
        |row| {
            if columns.is_empty() {
                row_has_steward_ask_policy(row)
            } else {
                row_has_steward_ask_policy_in_columns(columns, row, steward_policy_columns)
            }
        },
        false,
    )
}

/// Determine whether a clarification reply selects a [`PolicyState::Ask`] row using
/// `steward_policy_columns` scoped to `referenced_tables` under `dialect`.
pub fn resolve_clarification_steward_ask_from_rows_with_scoped_columns(
    clarification: &str,
    columns: &[String],
    candidate_rows: &[Vec<serde_json::Value>],
    steward_policy_columns: &[String],
    referenced_tables: &BTreeSet<String>,
    dialect: SqlDialectKind,
) -> Option<bool> {
    if steward_policy_columns.is_empty() {
        return None;
    }
    resolve_clarification_steward_ask_from_rows_inner(
        clarification,
        candidate_rows,
        |row| {
            if columns.is_empty() {
                row_has_steward_ask_policy(row)
            } else {
                row_has_steward_ask_policy_in_scoped_columns(
                    columns,
                    row,
                    steward_policy_columns,
                    referenced_tables,
                    dialect,
                )
            }
        },
        false,
    )
}

/// Determine whether a clarification reply selects a [`PolicyState::Ask`] row across `candidate_rows`.
pub fn resolve_clarification_steward_ask_from_rows(
    clarification: &str,
    candidate_rows: &[Vec<serde_json::Value>],
) -> Option<bool> {
    resolve_clarification_steward_ask_from_rows_inner(
        clarification,
        candidate_rows,
        row_has_steward_ask_policy,
        true,
    )
}

fn is_generic_status_or_policy_token(s: &str) -> bool {
    (!s.chars().all(|c| c.is_ascii_digit()) && PolicyState::parse_flexible(s).is_some())
        || matches!(
            s.to_ascii_uppercase().as_str(),
            "CLEAR" | "LOCKED" | "ACTIVE" | "ARCHIVED"
        )
}

fn resolve_clarification_steward_ask_from_rows_inner<F>(
    clarification: &str,
    candidate_rows: &[Vec<serde_json::Value>],
    row_is_ask: F,
    allow_raw_token_fallback: bool,
) -> Option<bool>
where
    F: Fn(&[serde_json::Value]) -> bool,
{
    let clar_trimmed = clarification.trim();
    if clar_trimmed.is_empty() {
        return None;
    }
    let clar_low = clar_trimmed.to_ascii_lowercase();

    let mut matched_indices: Vec<usize> = candidate_rows
        .iter()
        .enumerate()
        .filter_map(|(idx, row)| {
            let summary = summarize_candidate_row_choice(row)?;
            clar_low.contains(&summary.to_ascii_lowercase()).then_some(idx)
        })
        .collect();

    if matched_indices.is_empty() {
        for (idx, row) in candidate_rows.iter().enumerate() {
            let key_str = match row.first() {
                Some(serde_json::Value::String(s)) => s.trim().to_string(),
                Some(serde_json::Value::Number(n)) => n.to_string(),
                _ => String::new(),
            };
            if !key_str.is_empty()
                && contains_standalone_token_lower(&clar_low, &key_str.to_ascii_lowercase())
            {
                matched_indices.push(idx);
            }
        }
    }

    if matched_indices.is_empty() && candidate_rows.len() >= 2 {
        for (idx, row) in candidate_rows.iter().enumerate() {
            let has_unique = row.iter().skip(1).any(|cell| {
                let Some(s) = cell.as_str().map(str::trim) else {
                    return false;
                };
                if s.is_empty() || is_generic_status_or_policy_token(s) {
                    return false;
                }
                let s_low = s.to_ascii_lowercase();
                if contains_standalone_token_lower(&clar_low, &s_low)
                    && candidate_rows
                        .iter()
                        .filter(|r| {
                            r.iter().any(|c| {
                                c.as_str().is_some_and(|cs| cs.trim().eq_ignore_ascii_case(s))
                            })
                        })
                        .count()
                        == 1
                {
                    return true;
                }
                s_low
                    .split(|c: char| !c.is_ascii_alphanumeric())
                    .filter(|stem| stem.len() >= 3 && !stem.chars().all(|c| c.is_ascii_digit()))
                    .any(|stem| {
                        contains_standalone_token_lower(&clar_low, stem)
                            && candidate_rows
                                .iter()
                                .filter(|r| {
                                    r.iter().any(|c| {
                                        c.as_str().is_some_and(|cs| {
                                            cs.to_ascii_lowercase()
                                                .split(|ch: char| !ch.is_ascii_alphanumeric())
                                                .any(|part| part == stem)
                                        })
                                    })
                                })
                                .count()
                                == 1
                    })
            });
            if has_unique {
                matched_indices.push(idx);
            }
        }
    }

    if !matched_indices.is_empty() {
        return Some(matched_indices.into_iter().any(|idx| row_is_ask(&candidate_rows[idx])));
    }
    if allow_raw_token_fallback {
        let (has_ask, has_allow) = (
            contains_standalone_token_lower(&clar_low, "ask"),
            contains_standalone_token_lower(&clar_low, "allow"),
        );
        if has_ask != has_allow {
            return Some(has_ask);
        }
    }
    None
}
