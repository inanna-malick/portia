//! Governance column bindings (`--steward-col` / `--lock-col` / `--schema-disclosed`) and
//! SQLite/SQL quoted-identifier binding resolution (`cartridge_compile::governance`).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedColumnBinding {
    table_qualifier: Option<String>,
    column: String,
}

fn parse_one_sql_ident_segment(s: &str) -> Option<(String, &str)> {
    let s = s.trim_start();
    let first = s.chars().next()?;
    match first {
        '\'' => None,
        '"' | '`' => {
            let quote = first;
            let mut chars = s[quote.len_utf8()..].char_indices().peekable();
            let mut out = String::new();
            while let Some((idx, ch)) = chars.next() {
                if ch == quote {
                    if chars.peek().is_some_and(|&(_, next_ch)| next_ch == quote) {
                        let _ = chars.next();
                        out.push(quote);
                    } else {
                        let rest = &s[quote.len_utf8() + idx + quote.len_utf8()..];
                        return (!out.is_empty()).then_some((out, rest));
                    }
                } else {
                    out.push(ch);
                }
            }
            None
        }
        '[' => {
            let after_open = &s[1..];
            let close_pos = after_open.find(']')?;
            let name = &after_open[..close_pos];
            (!name.is_empty()).then_some((name.to_string(), &after_open[close_pos + 1..]))
        }
        _ => {
            let end = s
                .find(|c: char| {
                    c == '.'
                        || c.is_whitespace()
                        || matches!(c, '"' | '`' | '[' | ']' | '\'' | ';' | '(' | ')' | ',')
                })
                .unwrap_or(s.len());
            let name = &s[..end];
            (!name.is_empty()).then_some((name.to_string(), &s[end..]))
        }
    }
}

/// Parse a SQL column binding (`"col_name"`, `"\"a.b\""`, `"table.col"`, or `"\"my.tbl\".\"a.b\""`)
/// without splitting naively on `.` inside quoted identifiers.
fn parse_sql_column_binding(raw: &str) -> Option<ParsedColumnBinding> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (seg1, rest1) = parse_one_sql_ident_segment(trimmed)?;
    let rest1 = rest1.trim_start();
    if rest1.is_empty() {
        return Some(ParsedColumnBinding {
            table_qualifier: None,
            column: seg1,
        });
    }
    let after_dot = rest1.strip_prefix('.')?;
    let (seg2, rest2) = parse_one_sql_ident_segment(after_dot)?;
    if !rest2.trim().is_empty() {
        return None;
    }
    Some(ParsedColumnBinding {
        table_qualifier: Some(seg1),
        column: seg2,
    })
}

/// Explicit governance column bindings (`--steward-col` / `--lock-col` / `--schema-disclosed` or
/// `CompileCartridgeInputSpec` fields).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchemaGovernanceColumns {
    pub steward_columns: Vec<String>,
    pub lock_columns: Vec<String>,
    #[serde(default)]
    pub schema_disclosed: bool,
}

impl SchemaGovernanceColumns {
    #[must_use]
    pub fn new(steward_columns: Vec<String>, lock_columns: Vec<String>) -> Self {
        Self {
            steward_columns,
            lock_columns,
            schema_disclosed: false,
        }
    }

    #[must_use]
    pub const fn with_schema_disclosed(mut self, schema_disclosed: bool) -> Self {
        self.schema_disclosed = schema_disclosed;
        self
    }

    #[must_use]
    pub fn matches_binding(binding: &str, table_name: &str, col_name: &str) -> bool {
        parse_sql_column_binding(binding).is_some_and(|parsed| {
            parsed.column.eq_ignore_ascii_case(col_name)
                && parsed
                    .table_qualifier
                    .as_deref()
                    .is_none_or(|tbl| tbl.eq_ignore_ascii_case(table_name))
        })
    }

    #[must_use]
    pub fn is_steward_column(&self, table_name: &str, col_name: &str) -> bool {
        self.steward_columns
            .iter()
            .any(|b| Self::matches_binding(b, table_name, col_name))
    }

    #[must_use]
    pub fn is_lock_column(&self, table_name: &str, col_name: &str) -> bool {
        self.lock_columns
            .iter()
            .any(|b| Self::matches_binding(b, table_name, col_name))
    }
}
