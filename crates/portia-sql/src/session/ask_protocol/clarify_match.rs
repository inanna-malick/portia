//! Multi-row candidate clarification matching against Steward `ASK` policy cells.

use super::policy_match::{
    parse_steward_policy_column_refs, row_has_steward_ask_policy,
    row_has_steward_ask_policy_in_columns, row_has_steward_ask_policy_in_scoped_refs,
};
use super::widget::summarize_candidate_row_choice;
use crate::{SqlColumnRef, SqlDialectKind};
use portia_core::domain::PolicyState;
use std::collections::BTreeSet;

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
/// pre-parsed `steward_policy_refs` scoped to `referenced_tables` under `dialect`.
pub fn resolve_clarification_steward_ask_from_rows_with_scoped_refs(
    clarification: &str,
    columns: &[String],
    candidate_rows: &[Vec<serde_json::Value>],
    steward_policy_refs: &[SqlColumnRef],
    referenced_tables: &BTreeSet<String>,
    dialect: SqlDialectKind,
) -> Option<bool> {
    if steward_policy_refs.is_empty() {
        return None;
    }
    resolve_clarification_steward_ask_from_rows_inner(
        clarification,
        candidate_rows,
        |row| {
            if columns.is_empty() {
                row_has_steward_ask_policy(row)
            } else {
                row_has_steward_ask_policy_in_scoped_refs(
                    columns,
                    row,
                    steward_policy_refs,
                    referenced_tables,
                    dialect,
                )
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
    let refs = parse_steward_policy_column_refs(steward_policy_columns);
    resolve_clarification_steward_ask_from_rows_with_scoped_refs(
        clarification,
        columns,
        candidate_rows,
        &refs,
        referenced_tables,
        dialect,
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
