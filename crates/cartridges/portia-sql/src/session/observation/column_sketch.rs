//! Column value summaries for sampled DESCRIBE rows.

use crate::schema::{CanonicalSqlType, ColumnGenerationPolicy, ColumnSchema};
use std::collections::{BTreeSet, HashSet};

const SKETCH_MAX_INLINE_DISTINCT: usize = 6;
const SKETCH_MAX_SAMPLE_STR_CHARS: usize = 48;

fn quote_sql_sketch_str(raw: &str, max_chars: usize) -> String {
    let sanitized: String = raw
        .chars()
        .map(|c| match c {
            '\n' | '\r' | '\t' => ' ',
            '\0' => '\u{fffd}',
            other => other,
        })
        .collect();
    let char_count = sanitized.chars().count();
    let clipped = if char_count > max_chars {
        let keep = max_chars.saturating_sub(3);
        let prefix: String = sanitized.chars().take(keep).collect();
        format!("{prefix}...")
    } else {
        sanitized
    };
    format!("'{}'", clipped.replace('\'', "''"))
}

fn format_number_compact(n: f64) -> String {
    if n.is_finite() && n.fract() == 0.0 && n.abs() < (i64::MAX as f64) {
        format!("{}", n as i64)
    } else {
        format!("{n}")
    }
}

pub(super) fn summarize_column_sketch(
    col: &ColumnSchema,
    col_idx: usize,
    sample_rows: Option<&[Vec<serde_json::Value>]>,
    mut key_roles: Vec<String>,
) -> Option<String> {
    let gen_prefix = match col.generation {
        ColumnGenerationPolicy::GeneratedExpression { stored: true } => {
            Some("generated stored (read-only)")
        }
        ColumnGenerationPolicy::GeneratedExpression { stored: false } => {
            Some("generated virtual (read-only)")
        }
        ColumnGenerationPolicy::DefaultExpr if col.default_expression.is_none() => Some("has default"),
        ColumnGenerationPolicy::None
        | ColumnGenerationPolicy::DefaultExpr
        | ColumnGenerationPolicy::GeneratedByDefaultIdentity
        | ColumnGenerationPolicy::GeneratedAlwaysIdentity => None,
    };

    if !key_roles.is_empty() {
        key_roles.extend(gen_prefix.map(str::to_owned));
        if let Some(rows) = sample_rows {
            let mut distinct = HashSet::new();
            let mut nulls = 0;
            for value in rows.iter().filter_map(|row| row.get(col_idx)) {
                if value.is_null() {
                    nulls += 1;
                } else {
                    distinct.insert(value);
                }
            }
            key_roles.push(format!("{} distinct", distinct.len()));
            let unit = if nulls == 1 { "null" } else { "nulls" };
            key_roles.push(format!("{nulls} {unit}"));
        }
        return Some(key_roles.join(", "));
    }

    let Some(sample_rows) = sample_rows.filter(|rows| !rows.is_empty()) else {
        return gen_prefix.map(str::to_string);
    };

    let mut null_count = 0usize;
    let mut non_null: Vec<&serde_json::Value> = Vec::with_capacity(sample_rows.len());
    for row in sample_rows {
        match row.get(col_idx) {
            None | Some(serde_json::Value::Null) => null_count += 1,
            Some(v) => non_null.push(v),
        }
    }

    let null_suffix = if null_count > 0 {
        format!(", {null_count} nulls")
    } else {
        String::new()
    };

    let stats = if col.col_type == CanonicalSqlType::Blob {
        format!("blob{null_suffix}")
    } else if non_null.is_empty() {
        format!("all NULL ({null_count} nulls)")
    } else {
        match col.col_type {
            CanonicalSqlType::Integer => {
                let mut distinct_ints: BTreeSet<i128> = BTreeSet::new();
                let mut fallback_reals: Vec<f64> = Vec::new();
                for v in &non_null {
                    if let Some(i) = v.as_i64() {
                        distinct_ints.insert(i128::from(i));
                    } else if let Some(u) = v.as_u64() {
                        distinct_ints.insert(i128::from(u));
                    } else if let Some(f) = v.as_f64() {
                        fallback_reals.push(f);
                    } else if let Some(s) = v.as_str().and_then(|s| s.parse::<i128>().ok()) {
                        distinct_ints.insert(s);
                    }
                }
                if !distinct_ints.is_empty() && fallback_reals.is_empty() {
                    let n_dist = distinct_ints.len();
                    if n_dist <= SKETCH_MAX_INLINE_DISTINCT {
                        let vals: Vec<String> =
                            distinct_ints.iter().map(ToString::to_string).collect();
                        format!("vals: {}{null_suffix}", vals.join(", "))
                    } else {
                        let lo = distinct_ints.first().expect("non-empty");
                        let hi = distinct_ints.last().expect("non-empty");
                        format!("range: {lo}..{hi} ({n_dist} distinct{null_suffix})")
                    }
                } else {
                    summarize_real_values(&non_null, &null_suffix)
                }
            }
            CanonicalSqlType::Real => summarize_real_values(&non_null, &null_suffix),
            CanonicalSqlType::Boolean => {
                let mut distinct_bools: BTreeSet<bool> = BTreeSet::new();
                for v in &non_null {
                    if let Some(b) = v.as_bool() {
                        distinct_bools.insert(b);
                    } else if let Some(i) = v.as_i64() {
                        distinct_bools.insert(i != 0);
                    }
                }
                let vals: Vec<&str> = distinct_bools
                    .into_iter()
                    .map(|b| if b { "true" } else { "false" })
                    .collect();
                if vals.is_empty() {
                    summarize_text_values(&non_null, &null_suffix)
                } else {
                    format!("vals: {}{null_suffix}", vals.join(", "))
                }
            }
            CanonicalSqlType::Text | CanonicalSqlType::Timestamp | CanonicalSqlType::Json => {
                summarize_text_values(&non_null, &null_suffix)
            }
            CanonicalSqlType::Blob => unreachable!("handled above"),
        }
    };

    Some(match gen_prefix {
        Some(prefix) => format!("{prefix}; {stats}"),
        None => stats,
    })
}

fn summarize_real_values(non_null: &[&serde_json::Value], null_suffix: &str) -> String {
    let mut nums: Vec<f64> = Vec::with_capacity(non_null.len());
    let mut distinct_bits: BTreeSet<u64> = BTreeSet::new();
    for v in non_null {
        let parsed = v
            .as_f64()
            .or_else(|| v.as_str().and_then(|s| s.parse::<f64>().ok()));
        if let Some(f) = parsed.filter(|f| f.is_finite()) {
            let norm = if f == 0.0 { 0.0 } else { f };
            if distinct_bits.insert(norm.to_bits()) {
                nums.push(norm);
            }
        }
    }
    if nums.is_empty() {
        return summarize_text_values(non_null, null_suffix);
    }
    nums.sort_by(|a, b| a.total_cmp(b));
    let n_dist = nums.len();
    if n_dist <= SKETCH_MAX_INLINE_DISTINCT {
        let vals: Vec<String> = nums.into_iter().map(format_number_compact).collect();
        format!("vals: {}{null_suffix}", vals.join(", "))
    } else {
        let lo = format_number_compact(nums[0]);
        let hi = format_number_compact(nums[n_dist - 1]);
        format!("range: {lo}..{hi} ({n_dist} distinct{null_suffix})")
    }
}

fn summarize_text_values(non_null: &[&serde_json::Value], null_suffix: &str) -> String {
    let mut distinct: BTreeSet<String> = BTreeSet::new();
    let mut first_sample: Option<String> = None;
    let mut max_char_len = 0usize;
    for v in non_null {
        let s = match v {
            serde_json::Value::String(s) => s.clone(),
            serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_)
            | serde_json::Value::Array(_) | serde_json::Value::Object(_) => v.to_string(),
        };
        let clen = s.chars().count();
        if clen > max_char_len {
            max_char_len = clen;
        }
        if first_sample.is_none() {
            first_sample = Some(s.clone());
        }
        distinct.insert(s);
    }
    let n_dist = distinct.len();
    if n_dist <= SKETCH_MAX_INLINE_DISTINCT && max_char_len <= SKETCH_MAX_SAMPLE_STR_CHARS {
        let vals: Vec<String> = distinct
            .iter()
            .map(|s| quote_sql_sketch_str(s, SKETCH_MAX_SAMPLE_STR_CHARS))
            .collect();
        format!("vals: {}{null_suffix}", vals.join(", "))
    } else {
        let sample = first_sample.unwrap_or_default();
        let quoted = quote_sql_sketch_str(&sample, SKETCH_MAX_SAMPLE_STR_CHARS);
        format!("e.g. {quoted} ({n_dist} distinct{null_suffix})")
    }
}
