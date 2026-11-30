//! Sympathetic `.sql` schema catalog (`SHOW TABLES;`), `S2_ddl_sketch` (`DESCRIBE ...;`),
//! and foreign-key constraint diagnostic formatters (`sketch_ddl`).

use crate::backend::{SqlDialectKind, SqlQueryBudget, SqlxMultiDbBackend};
use crate::grammar_trie::is_portable_sql_reserved_keyword;
use crate::schema::{
    CanonicalSqlType, ColumnConstraint, ColumnGenerationPolicy, ColumnSchema, ForeignKeyDeleteRule,
    ForeignKeyEdge, RelationKind, TableRowCount, TableSchema,
};
use crate::SqlWriteOp;
use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

const SKETCH_SAMPLE_ROW_LIMIT: usize = 2_000;
const SKETCH_SAMPLE_MAX_BYTES: usize = 2 * 1024 * 1024;
const SKETCH_MAX_INLINE_DISTINCT: usize = 6;
const SKETCH_MAX_SAMPLE_STR_CHARS: usize = 48;

#[must_use]
pub fn format_ddl_ident(ident: &str) -> String {
    let is_bare_lower = !ident.is_empty()
        && ident.bytes().enumerate().all(|(i, b)| {
            b == b'_' || b.is_ascii_lowercase() || (i > 0 && b.is_ascii_digit())
        })
        && !is_portable_sql_reserved_keyword(ident);
    if is_bare_lower {
        ident.to_string()
    } else {
        SqlDialectKind::quote_ansi_ident(ident)
    }
}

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

fn summarize_column_sketch(
    col: &ColumnSchema,
    col_idx: usize,
    sample_rows: &[Vec<serde_json::Value>],
) -> Option<String> {
    let gen_prefix = match col.generation {
        ColumnGenerationPolicy::GeneratedExpression { stored: true } => {
            Some("generated stored (read-only)")
        }
        ColumnGenerationPolicy::GeneratedExpression { stored: false } => {
            Some("generated virtual (read-only)")
        }
        ColumnGenerationPolicy::None
        | ColumnGenerationPolicy::DefaultExpr
        | ColumnGenerationPolicy::GeneratedByDefaultIdentity
        | ColumnGenerationPolicy::GeneratedAlwaysIdentity => None,
    };

    if sample_rows.is_empty() {
        return gen_prefix.map(str::to_string);
    }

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

fn primary_key_names(schema: &TableSchema, encode: fn(&str) -> String) -> Vec<String> {
    let mut key: Vec<_> = schema.columns.iter().filter(|col| col.is_primary_key()).collect();
    key.sort_by_key(|col| col.primary_key_ordinal.unwrap_or(usize::MAX));
    key.into_iter().map(|col| encode(&col.name)).collect()
}

/// Render Turn-0 `SHOW TABLES;` as a compact `.sql` catalog comment block (`1` line per relation).
#[must_use]
pub fn render_show_tables_catalog_sql(schemas: &[TableSchema]) -> String {
    let mut sorted: Vec<&TableSchema> = schemas.iter().collect();
    sorted.sort_by(|a, b| a.table_name.cmp(&b.table_name));
    render_catalog_rows(&sorted)
}

pub const MAX_SHOW_TABLES_PAGE_ROWS: usize = 40;
pub const MAX_SHOW_TABLES_OFFSET: usize = 100_000;

fn matches_catalog_like(name: &str, pattern: &str) -> bool {
    let name: Vec<char> = name.chars().collect();
    let mut matches = vec![false; name.len() + 1];
    matches[0] = true;
    for symbol in pattern.chars() {
        if symbol == '%' {
            for index in 1..matches.len() { matches[index] |= matches[index - 1]; }
        } else {
            for index in (1..matches.len()).rev() {
                matches[index] = matches[index - 1] && (symbol == '_' ||
                    symbol.to_lowercase().eq(name[index - 1].to_lowercase()));
            }
            matches[0] = false;
        }
    }
    matches[name.len()]
}

fn matching_catalog<'a>(schemas: &'a [TableSchema], like_pattern: Option<&str>) -> Vec<&'a TableSchema> {
    let mut matching: Vec<_> = schemas.iter().filter(|schema| like_pattern.is_none_or(|pat|
        matches_catalog_like(&schema.table_name, pat))).collect();
    matching.sort_by(|left, right| left.table_name.cmp(&right.table_name));
    matching
}

fn catalog_command(like_pattern: Option<&str>, limit: Option<usize>) -> String {
    let mut command = String::from("SHOW TABLES");
    if let Some(pattern) = like_pattern { command.push_str(&format!(" LIKE '{}'", pattern.replace('\'', "''"))); }
    if let Some(limit) = limit { command.push_str(&format!(" LIMIT {limit}")); }
    command
}

fn catalog_footers(command: &str, filtered: bool, start: usize, end: usize, total: usize) -> [String; 2] {
    let continuation = if end == total { String::new() } else if end > MAX_SHOW_TABLES_OFFSET {
        format!("{} remaining; SHOW TABLES LIKE '%pattern%';", total - end)
    } else { format!("{command} OFFSET {end};") };
    let hint = if !continuation.is_empty() {
        format!("\n-- (showing {}..{end} of {total} tables; {continuation})", start + 1)
    } else if start > 0 || filtered {
        format!("\n-- (showing {}..{end} of {total} tables)", start + 1)
    } else { String::new() };
    let short = if continuation.is_empty() { String::new() } else { format!("\n-- {continuation}") };
    [hint, short]
}

// Keep page membership and displayed columns independent of both the qualifier and digit count.
const MAX_ROW_COUNT_TOKEN_BYTES: usize = 22; // ">=" and the twenty decimal digits of u64::MAX

fn count_width_reserve(count: TableRowCount) -> usize {
    MAX_ROW_COUNT_TOKEN_BYTES - count.to_string().len()
}

pub fn render_show_tables_catalog_sql_paged(
    schemas: &[TableSchema], like_pattern: Option<&str>, limit: Option<usize>, offset: Option<usize>,
) -> Result<(String, Vec<String>, bool), &'static str> {
    let matching = matching_catalog(schemas, like_pattern);
    let total = matching.len();
    let offset = offset.unwrap_or(0);
    let start = offset.min(total);
    let command = catalog_command(like_pattern, limit);
    if start == total {
        let body = if total > 0 {
            format!("-- (OFFSET {offset} is past the last of {total} matching tables; use {command};)")
        } else if like_pattern.is_some() || offset > 0 {
            format!("-- (0 matching tables; {} total tables — use SHOW TABLES; or another LIKE pattern)", schemas.len())
        } else { "-- (0 tables)".into() };
        return Ok((body, Vec::new(), false));
    }
    let mut rows = Vec::new();
    let mut used = super::wire::framed_size("");
    let mut footer = String::new();
    let mut names = Vec::new();
    let wire_len = |text: &str| portia_core::sanitize_tool_response_text_for_wire(text).len();
    for schema in matching[start..].iter().take(limit.unwrap_or(MAX_SHOW_TABLES_PAGE_ROWS).clamp(1, MAX_SHOW_TABLES_PAGE_ROWS)) {
        let end = start + names.len() + 1;
        let footers = catalog_footers(&command, like_pattern.is_some(), start, end, total);
        let count_reserve = if schema.relation_kind == RelationKind::BaseTable {
            count_width_reserve(schema.row_count)
        } else { 0 };
        let fit = |row: String| {
            let size = used + usize::from(!names.is_empty()) + wire_len(&row) + count_reserve;
            footers.iter().find(|suffix| size + wire_len(suffix) <= super::MAX_WIRE_PROBE_BYTES)
                .map(|suffix| (row, size, suffix.clone()))
        };
        let mut options = catalog_row_options(schema, schema.row_count, CatalogPreview::Stable);
        let (metadata, _) = options.pop().expect("catalog always includes a metadata-only row");
        let (row, size, hint) = match fit(metadata) {
            Some(entry) => entry,
            None if !names.is_empty() => break,
            None => (schema.relation_kind == RelationKind::BaseTable)
                .then(|| { options.clear(); fit(compact_base_row(schema, schema.row_count)) }).flatten()
                .ok_or("SHOW TABLES entry exceeds the probe wire budget; narrow LIKE or OFFSET past this table")?,
        };
        used = size;
        rows.push((row, options.pop()));
        footer = hint;
        names.push(schema.table_name.clone());
    }
    let mut spare = super::MAX_WIRE_PROBE_BYTES - used - wire_len(&footer);
    let mut body = rows.into_iter().map(|(row, preview)| {
        if let Some((preview, _)) = preview {
            let extra = wire_len(&preview) - wire_len(&row);
            if extra <= spare { spare -= extra; return preview; }
        }
        row
    }).collect::<Vec<_>>().join("\n");
    body.push_str(&footer);
    let has_more = start + names.len() < total;
    Ok((body, names, has_more))
}

fn catalog_table_ident(name: &str) -> String {
    crate::TableName::escaped_probe_ident(name).unwrap_or_else(|| format_ddl_ident(name))
}

/// Schema evidence disclosed by one catalog line, not a DESCRIBE permission.
pub struct WitnessedCatalogEntry<'a> {
    pub schema: &'a TableSchema,
    pub key_identifiers: Vec<&'a str>,
    pub preview_columns: Vec<&'a str>,
}

fn compact_base_row(schema: &TableSchema, count: TableRowCount) -> String {
    format!("-- {} ({count} rows; fk/pk metadata omitted due to wire budget)", catalog_table_ident(&schema.table_name))
}

/// Match only exact renderings, using the row count on the recorded wire, not today's count.
pub fn witnessed_catalog_entries<'a>(body: &str, schemas: &'a [TableSchema]) -> Vec<WitnessedCatalogEntry<'a>> {
    catalog_entries(body, schemas, &[CatalogPreview::Stable])
}

fn catalog_entries<'a>(body: &str, schemas: &'a [TableSchema], layouts: &[CatalogPreview]) -> Vec<WitnessedCatalogEntry<'a>> {
    let entries: BTreeSet<_> = body.lines().collect();
    schemas.iter().filter_map(|schema| {
        let prefix = format!("-- {} (", catalog_table_ident(&schema.table_name));
        let line = *entries.range(prefix.as_str()..).next()?;
        witnessed_catalog_row(line, schema, schemas, layouts)
    }).collect()
}

pub fn legacy_catalog_entries<'a>(body: &str, schemas: &'a [TableSchema], dialect: SqlDialectKind) -> Vec<WitnessedCatalogEntry<'a>> {
    let mut entries = catalog_entries(body, schemas, &recorded_previews(dialect));
    let lines: BTreeSet<_> = body.lines().collect();
    entries.extend(schemas.iter().filter(|schema| lines.contains(format!("-- {}", catalog_table_ident(&schema.table_name)).as_str()))
        .map(|schema| WitnessedCatalogEntry { schema, key_identifiers: vec![], preview_columns: vec![] }));
    entries
}

fn witnessed_catalog_row<'a>(line: &str, schema: &'a TableSchema, schemas: &[TableSchema], layouts: &[CatalogPreview]) -> Option<WitnessedCatalogEntry<'a>> {
    let details = line.strip_prefix(&format!("-- {} (", catalog_table_ident(&schema.table_name)))?;
    let base = schema.relation_kind == RelationKind::BaseTable;
    let count = if base {
        TableRowCount::from_wire_token(details.split_once(' ')?.0)?
    } else {
        TableRowCount::Unknown
    };
    if base && line == compact_base_row(schema, count) {
        return Some(WitnessedCatalogEntry { schema, key_identifiers: vec![], preview_columns: vec![] });
    }
    let (layout, preview_columns) = layouts.iter().find_map(|&layout| {
        if base && layout != CatalogPreview::Stable && !matches!(count, TableRowCount::Exact(_)) {
            return None; // Historical layouts emitted bare decimal counts only.
        }
        catalog_row_options(schema, count, layout).into_iter().find(|(row, _)| row == line)
            .map(|(_, columns)| (layout, columns))
    })?;
    let unambiguous = |owner: Option<&TableSchema>, name: &str| {
        if !matches!(layout, CatalogPreview::OriginalV53(_)) || !(name.contains(['\r', '\n']) || name.contains(r"\r") || name.contains(r"\n")) {
            return true;
        }
        let token = legacy_key_ident(name);
        !owner.is_some_and(|table| table.columns.iter().any(|col| col.name != name && legacy_key_ident(&col.name) == token))
    };
    let mut key_identifiers = Vec::new();
    if base {
        key_identifiers.extend(schema.columns.iter().filter(|col| col.is_primary_key() && unambiguous(Some(schema), &col.name)).map(|col| col.name.as_str()));
        for fk in &schema.foreign_keys {
            if unambiguous(Some(schema), &fk.child_fk_column) { key_identifiers.push(&fk.child_fk_column); }
            key_identifiers.push(&fk.parent_table);
            let parent = if let CatalogPreview::OriginalV53(dialect) = layout {
                let target = crate::TableName::for_dialect(&fk.parent_table, dialect);
                schemas.iter().find(|table| crate::TableName::for_dialect(&table.table_name, dialect) == target)
            } else { None };
            if unambiguous(parent, &fk.parent_pk_column) { key_identifiers.push(&fk.parent_pk_column); }
        }
    }
    Some(WitnessedCatalogEntry { schema, key_identifiers, preview_columns })
}

pub fn witnessed_catalog_page<'a>(body: &str, schemas: &'a [TableSchema], like_pattern: Option<&str>, limit: Option<usize>, offset: Option<usize>, dialect: SqlDialectKind) -> Option<Vec<WitnessedCatalogEntry<'a>>> {
    if super::wire::framed_size(body) > super::MAX_WIRE_PROBE_BYTES { return None; }
    let matching = matching_catalog(schemas, like_pattern);
    let start = offset.unwrap_or(0).min(matching.len());
    if start == matching.len() {
        let (empty, _, _) = render_show_tables_catalog_sql_paged(schemas, like_pattern, limit, offset).ok()?;
        return (empty == body).then(Vec::new);
    }
    let command = catalog_command(like_pattern, limit);
    let mut entries = Vec::new();
    let mut rest = body;
    for schema in matching[start..].iter().take(limit.unwrap_or(MAX_SHOW_TABLES_PAGE_ROWS).clamp(1, MAX_SHOW_TABLES_PAGE_ROWS)) {
        let (line, suffix) = rest.split_at(rest.find('\n').unwrap_or(rest.len()));
        entries.push(witnessed_catalog_row(line, schema, schemas, &recorded_previews(dialect))?);
        let footers = catalog_footers(&command, like_pattern.is_some(), start, start + entries.len(), matching.len());
        if footers.iter().any(|footer| footer == suffix) { return Some(entries); }
        rest = suffix.strip_prefix('\n')?;
    }
    None
}

fn render_catalog_rows(sorted: &[&TableSchema]) -> String {
    if sorted.is_empty() { return "-- (0 tables)".into(); }

    sorted.iter().filter_map(|sc| catalog_row_options(sc, sc.row_count, CatalogPreview::Stable).into_iter().next())
        .map(|(row, _)| row).collect::<Vec<_>>().join("\n")
}

const CATALOG_LINE_BUDGET: usize = 256;

#[derive(Clone, Copy, PartialEq, Eq)]
enum CatalogPreview { Stable, DecimalCounts, OriginalV53(SqlDialectKind), FirstReservedWidth, BeforeEscapedKeys }

fn recorded_previews(dialect: SqlDialectKind) -> [CatalogPreview; 5] {
    [CatalogPreview::OriginalV53(dialect), CatalogPreview::Stable, CatalogPreview::DecimalCounts,
        CatalogPreview::BeforeEscapedKeys, CatalogPreview::FirstReservedWidth]
}

fn catalog_key_ident(name: &str) -> String {
    if name.contains(r"\r") || name.contains(r"\n") { crate::TableName::escape_wire_ident(name) } else { catalog_table_ident(name) }
}

fn legacy_key_ident(name: &str) -> String {
    format_ddl_ident(name).replace('\r', r"\r").replace('\n', r"\n")
}

fn preview_spelling_survives_framing(name: &str) -> bool {
    let spelling = format_ddl_ident(name);
    portia_core::sanitize_tool_response_text_for_wire(&spelling) == spelling
}

/// Most informative first. Both replay and pagination use the same finite set of row shapes.
fn catalog_row_options(sc: &TableSchema, count: TableRowCount, layout: CatalogPreview) -> Vec<(String, Vec<&str>)> {
    let tname = catalog_table_ident(&sc.table_name);
    let view = sc.relation_kind == RelationKind::View;
    let prefix = if view { format!("-- {tname} (view") } else {
        let key_ident = match layout {
            CatalogPreview::Stable | CatalogPreview::DecimalCounts => catalog_key_ident,
            CatalogPreview::OriginalV53(_) => legacy_key_ident,
            CatalogPreview::FirstReservedWidth | CatalogPreview::BeforeEscapedKeys => catalog_table_ident,
        };
        let pk_cols = primary_key_names(sc, key_ident);
        let pk_part = match pk_cols.as_slice() {
            [] => String::new(),
            [single] => format!(", pk: {single}"),
            many => format!(", pk: ({})", many.join(", ")),
        };
        let fk_part = if sc.foreign_keys.is_empty() {
            String::new()
        } else {
            let edges: Vec<String> = sc
                .foreign_keys
                .iter()
                .map(|fk| {
                    format!(
                        "{} -> {}.{}",
                        key_ident(&fk.child_fk_column),
                        catalog_table_ident(&fk.parent_table),
                        key_ident(&fk.parent_pk_column)
                    )
                })
                .collect();
            format!(", fk: {}", edges.join(", "))
        };
        format!("-- {tname} ({count} rows{pk_part}{fk_part}")
    };
    let mut options = Vec::with_capacity(2);
    let original = matches!(layout, CatalogPreview::OriginalV53(_));
    let reserve = if view || original { 0 } else if layout == CatalogPreview::Stable {
        count_width_reserve(count)
    } else {
        20 - count.to_string().len()
    };
    if prefix.len() + reserve < CATALOG_LINE_BUDGET {
        let fk_columns: BTreeSet<_> = sc.foreign_keys.iter().map(|fk| fk.child_fk_column.as_str()).collect();
        let mut columns: Vec<_> = sc.columns.iter().filter(|col| view || (!col.is_primary_key() && !fk_columns.contains(col.name.as_str())))
            .map(|col| col.name.as_str()).collect();
        let total = columns.len();
        if !original {
            columns.retain(|name| !name.contains(['\r', '\n']) && !name.trim().is_empty() &&
                (layout == CatalogPreview::FirstReservedWidth || preview_spelling_survives_framing(name)));
        }
        let total = if layout == CatalogPreview::FirstReservedWidth { columns.len() } else { total };
        let mut preview = format!("{prefix}, cols: ");
        let mut best = None;
        for (index, col) in columns.iter().enumerate() {
            if index != 0 { preview.push_str(", "); }
            preview.push_str(&catalog_table_ident(col));
            let bytes = reserve + portia_core::sanitize_tool_response_text_for_wire(&preview).len();
            if bytes + 1 > CATALOG_LINE_BUDGET { break; }
            let remaining = total - index - 1;
            let tail = if remaining == 0 { ")".into() } else if view { continue; } else { format!(", +{remaining} more)") };
            if bytes + tail.len() <= CATALOG_LINE_BUDGET {
                best = Some((format!("{preview}{tail}"), index + 1));
            }
        }
        if let Some((row, shown)) = best { options.push((row, columns[..shown].to_vec())); }
    }
    options.push((format!("{prefix})"), vec![]));
    options
}

fn sample_table_for_sketch(
    backend: &SqlxMultiDbBackend,
    schema: &TableSchema,
) -> (TableRowCount, Vec<Vec<serde_json::Value>>) {
    if schema.relation_kind != RelationKind::BaseTable || schema.columns.is_empty() {
        return (schema.row_count, Vec::new());
    }
    let dialect = backend.dialect();
    let projected: Vec<String> = schema
        .columns
        .iter()
        .map(|c| dialect.quote_ident(&c.name))
        .collect();
    let sample_sql = format!(
        "SELECT {} FROM {} LIMIT {}",
        projected.join(", "),
        dialect.quote_ident(&schema.table_name),
        SKETCH_SAMPLE_ROW_LIMIT
    );
    let budget = SqlQueryBudget {
        max_materialized_rows: SKETCH_SAMPLE_ROW_LIMIT + 1,
        max_materialized_bytes: SKETCH_SAMPLE_MAX_BYTES,
        max_elapsed: Duration::from_secs(2),
    };
    let Ok(outcome) = backend.query_readonly(&sample_sql, budget, None) else {
        return (schema.row_count, Vec::new());
    };
    let sampled = outcome.rows.len() as u64;
    let total = if outcome.rows.len() < SKETCH_SAMPLE_ROW_LIMIT && outcome.limit_hit.is_none() {
        TableRowCount::Exact(sampled)
    } else {
        let count_sql = format!(
            "SELECT COUNT(*) FROM {}",
            dialect.quote_ident(&schema.table_name)
        );
        backend
            .query_readonly(&count_sql, budget, None)
            .ok()
            .filter(|count| count.limit_hit.is_none())
            .and_then(|count| count.rows.first()?.first()?.as_u64())
            .map(TableRowCount::Exact)
            .unwrap_or_else(|| partial_sample_count(schema.row_count, sampled))
    };
    (total, outcome.rows)
}

fn partial_sample_count(catalog: TableRowCount, sampled: u64) -> TableRowCount {
    let lower_bound = match catalog {
        TableRowCount::Exact(n) | TableRowCount::AtLeast(n) => sampled.max(n),
        TableRowCount::Unknown | TableRowCount::Estimate(_) => sampled,
    };
    TableRowCount::AtLeast(lower_bound)
}

#[test]
fn partial_sample_count_only_carries_proven_lower_bounds() {
    use TableRowCount::{AtLeast, Estimate, Exact, Unknown};
    assert_eq!(partial_sample_count(Estimate(50), 4), AtLeast(4));
    assert_eq!(partial_sample_count(Unknown, 4), AtLeast(4));
    assert_eq!(partial_sample_count(AtLeast(12), 4), AtLeast(12));
    assert_eq!(partial_sample_count(Exact(3), 4), AtLeast(4));
    assert_eq!(partial_sample_count(Estimate(50), 0), AtLeast(0));
    assert_eq!(partial_sample_count(AtLeast(7), 0), AtLeast(7));
}

/// Render `DESCRIBE <table>;` as canonical `CREATE TABLE` / `CREATE VIEW` DDL spliced with
/// `S2_ddl_sketch` inline SQL comments and trailing table-level `UNIQUE`/`CHECK`/`FOREIGN KEY` lines.
#[must_use]
pub fn render_describe_table_ddl_sketch(
    backend: Option<&SqlxMultiDbBackend>,
    schema: &TableSchema,
) -> String {
    let tname = format_ddl_ident(&schema.table_name);
    if schema.relation_kind == RelationKind::View {
        let col_summary: Vec<String> = schema
            .columns
            .iter()
            .map(|c| format!("{} {}", format_ddl_ident(&c.name), c.col_type.as_str()))
            .collect();
        if let Some(def) = schema
            .view_definition
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let clean_def = def.trim_end_matches(';').trim_end();
            return format!(
                "-- view: {tname} (columns: {})\n{clean_def};",
                col_summary.join(", ")
            );
        }
        return format!("-- view: {tname} (columns: {})", col_summary.join(", "));
    }

    let (total_rows, sample_rows) = match backend {
        Some(db) => sample_table_for_sketch(db, schema),
        None => (schema.row_count, Vec::new()),
    };
    let items = describe_items(schema, &sample_rows);
    let mut out = format!("-- table: {tname} ({total_rows} rows)\nCREATE TABLE {tname} (\n");
    if items.is_empty() { out.push('\n'); }
    for (decl, comment) in items {
        out.push_str(&decl);
        if let Some(comment) = comment { out.push_str("  -- "); out.push_str(&comment); }
        out.push('\n');
    }
    out.push_str(&describe_trailer(schema));
    out
}

fn describe_items(schema: &TableSchema, sample_rows: &[Vec<serde_json::Value>]) -> Vec<(String, Option<String>)> {
    let pk_cols = primary_key_names(schema, format_ddl_ident);
    let composite_pk = pk_cols.len() > 1;

    let mut items: Vec<(String, Option<String>)> = Vec::with_capacity(
        schema.columns.len()
            + usize::from(composite_pk)
            + schema.unique_constraints.len()
            + schema.check_constraints.len()
            + schema.foreign_keys.len(),
    );

    for (col_idx, col) in schema.columns.iter().enumerate() {
        let name = format_ddl_ident(&col.name);
        let mut decl = format!("{name} {}", col.col_type.as_str());
        if col.is_primary_key() && !composite_pk {
            decl.push_str(" PRIMARY KEY");
        } else if !col.nullable() {
            decl.push_str(" NOT NULL");
        }
        if matches!(col.generation, ColumnGenerationPolicy::GeneratedAlwaysIdentity) {
            decl.push_str(" GENERATED ALWAYS AS IDENTITY");
        }
        let mut sketch = summarize_column_sketch(col, col_idx, sample_rows);
        if composite_pk && col.is_primary_key() {
            if let Some(index) = pk_cols.iter().position(|pk| pk == &name) {
                let marker = format!("pk {}/{}", index + 1, pk_cols.len());
                sketch = Some(match sketch { Some(stats) => format!("{marker}, {stats}"), None => marker });
            }
        }
        items.push((decl, sketch));
    }

    if composite_pk {
        items.push((format!("PRIMARY KEY ({})", pk_cols.join(", ")), None));
    }

    for uq in &schema.unique_constraints {
        if !uq.is_empty() {
            let cols: Vec<String> = uq.iter().map(|c| format_ddl_ident(c)).collect();
            items.push((format!("UNIQUE ({})", cols.join(", ")), None));
        }
    }

    for chk in &schema.check_constraints {
        let trimmed = chk.trim();
        if !trimmed.is_empty() {
            let clause = if trimmed.get(..5).is_some_and(|p| p.eq_ignore_ascii_case("CHECK"))
                && trimmed[5..]
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_whitespace() || c == '(')
            {
                trimmed.to_string()
            } else {
                format!("CHECK ({trimmed})")
            };
            items.push((clause, None));
        }
    }

    let mut groups = BTreeMap::new();
    for (index, fk) in schema.foreign_keys.iter().enumerate() {
        let key = (fk.constraint_id.as_deref(), fk.constraint_id.is_none().then_some(index));
        groups.entry(key).or_insert_with(Vec::new).push(fk);
    }
    for mut group in groups.into_values() {
        group.sort_by_key(|edge| edge.column_order);
        let fk = group[0];
        let base_fk = format!(
            "FOREIGN KEY ({}) REFERENCES {}({})",
            group.iter().map(|edge| format_ddl_ident(&edge.child_fk_column)).collect::<Vec<_>>().join(", "),
            format_ddl_ident(&fk.parent_table),
            group.iter().map(|edge| format_ddl_ident(&edge.parent_pk_column)).collect::<Vec<_>>().join(", "),
        );
        let clause = match fk.on_delete {
            ForeignKeyDeleteRule::NoAction => base_fk,
            ForeignKeyDeleteRule::Cascade | ForeignKeyDeleteRule::Restrict
            | ForeignKeyDeleteRule::SetNull | ForeignKeyDeleteRule::SetDefault => format!("{base_fk} {}", fk.on_delete.as_sql_str()),
        };
        items.push((clause, None));
    }

    let total_items = items.len();
    items.into_iter().enumerate().map(|(idx, (sql_decl, comment))| {
        let comma = if idx + 1 < total_items { "," } else { "" };
        (format!("  {sql_decl}{comma}"), comment)
    }).collect()
}

fn describe_trailer(schema: &TableSchema) -> String {
    let mut out = String::from(");");
    if !schema.referenced_by.is_empty() {
        let incoming: Vec<String> = schema
            .referenced_by
            .iter()
            .map(format_incoming_fk_ref)
            .collect();
        out.push_str(&format!("\n-- referenced_by: {}", incoming.join(", ")));
    }
    if !schema.triggers.is_empty() {
        out.push_str(&format!("\n-- triggers: {}", schema.triggers.join(", ")));
    }
    out
}

fn format_incoming_fk_ref(fk: &ForeignKeyEdge) -> String {
    let base = format!(
        "{}.{} -> {}",
        format_ddl_ident(&fk.child_table),
        format_ddl_ident(&fk.child_fk_column),
        format_ddl_ident(&fk.parent_pk_column),
    );
    match fk.on_delete {
        ForeignKeyDeleteRule::NoAction => base,
        ForeignKeyDeleteRule::Cascade | ForeignKeyDeleteRule::Restrict
        | ForeignKeyDeleteRule::SetNull | ForeignKeyDeleteRule::SetDefault => format!("{base} ({})", fk.on_delete.as_sql_str()),
    }
}

/// DDL body budget, leaving room for tool-response framing.
pub const DESCRIBE_BODY_BYTES: usize = super::MAX_WIRE_PROBE_BYTES - 512;

/// Recover the requested prefix whose DDL headers were actually present in a recorded batch.
/// Only single-statement legacy batches can lack the omission notice for a partial prefix.
#[must_use]
pub fn witnessed_describe_prefix(body: &str, targets: &[&TableSchema], bound_sql: &str, dialect: SqlDialectKind) -> usize {
    if portia_core::sanitize_tool_response_text_for_wire(body).len() > DESCRIBE_BODY_BYTES { return 0; }
    let mut rest = body;
    for (index, schema) in targets.iter().enumerate() {
        let Some(after) = consume_describe_block(rest, schema) else { return 0; };
        let emitted = index + 1;
        if after.is_empty() {
            return if emitted == targets.len() || crate::bound_sql::is_single_probe_statement(bound_sql, dialect) { emitted } else { 0 };
        }
        let Some(next) = after.strip_prefix("\n\n") else { return 0; };
        let omitted = targets.len() - emitted;
        if omitted > 0 && next == format!("-- ({omitted} DESCRIBE blocks omitted due to wire budget)") { return emitted; }
        rest = next;
    }
    0
}

fn consume_describe_block<'a>(body: &'a str, schema: &TableSchema) -> Option<&'a str> {
    if schema.relation_kind == RelationKind::View {
        return body.strip_prefix(&render_describe_table_ddl_sketch(None, schema));
    }
    let name = format_ddl_ident(&schema.table_name);
    let (count, ddl) = body.strip_prefix(&format!("-- table: {name} ("))?.split_once(" rows)\n")?;
    TableRowCount::from_wire_token(count)?;
    let mut rest = ddl.strip_prefix(&format!("CREATE TABLE {name} (\n"))?;
    let items = describe_items(schema, &[]);
    if items.is_empty() { rest = rest.strip_prefix('\n')?; }
    for (index, (declaration, _)) in items.into_iter().enumerate() {
        rest = rest.strip_prefix(&declaration)?;
        if index < schema.columns.len() {
            if let Some(sketch) = rest.strip_prefix("  -- ") {
                rest = &sketch[sketch.find('\n')?..];
            }
        }
        rest = rest.strip_prefix('\n')?;
    }
    rest.strip_prefix(&describe_trailer(schema))
}

/// Render the longest complete prefix that fits, including a notice for any omitted suffix.
#[must_use]
pub fn render_describe_tables_ddl_sketch(
    backend: Option<&SqlxMultiDbBackend>,
    schemas: &[&TableSchema],
    max_bytes: usize,
) -> (String, usize) {
    let mut blocks = Vec::with_capacity(schemas.len());
    let mut used = 0usize;
    for (idx, sc) in schemas.iter().enumerate() {
        let block = render_describe_table_ddl_sketch(backend, sc);
        let sep = if idx == 0 { 0 } else { 2 };
        let size = portia_core::sanitize_tool_response_text_for_wire(&block).len();
        if used + sep + size > max_bytes {
            break;
        }
        used += sep + size;
        blocks.push(block);
    }
    while blocks.len() < schemas.len() {
        let emitted = blocks.len();
        let notice = format!("-- ({} DESCRIBE blocks omitted due to wire budget)", schemas.len() - emitted);
        if used + usize::from(emitted > 0) * 2 + notice.len() <= max_bytes {
            blocks.push(notice);
            return (blocks.join("\n\n"), emitted);
        }
        let Some(last) = blocks.pop() else { return (String::new(), 0); };
        used -= portia_core::sanitize_tool_response_text_for_wire(&last).len() + usize::from(!blocks.is_empty()) * 2;
    }
    (blocks.join("\n\n"), blocks.len())
}

/// Reconstruct a fallback `TableSchema` from synthetic `DriverObservation::ok_probe` rows when
/// no live backend rendered `probe_wire_sql`.
#[must_use]
pub(super) fn synthesize_fallback_probe_sql(
    columns: &[String],
    rows: &[Vec<serde_json::Value>],
    constraints: Option<&super::envelope::ProbeTableConstraints>,
) -> String {
    if columns.len() == 1 && columns[0] == "table_name" {
        if rows.is_empty() {
            return "-- (0 tables)".to_string();
        }
        return rows
            .iter()
            .filter_map(|r| r.first()?.as_str())
            .map(|name| format!("-- {}", catalog_table_ident(name)))
            .collect::<Vec<_>>()
            .join("\n");
    }
    let mut parsed_cols = Vec::with_capacity(rows.len());
    for row in rows {
        if row.len() >= 5 {
            let cid = row[0].as_i64().unwrap_or(0);
            let name = row[1].as_str().unwrap_or("col").to_string();
            let col_type = CanonicalSqlType::from(row[2].as_str().unwrap_or("TEXT"));
            let notnull = row[3].as_i64().unwrap_or(0) != 0;
            let pk = row[4].as_i64().unwrap_or(0) != 0;
            let has_default = row.get(5).and_then(|v| v.as_i64()).unwrap_or(0) != 0;
            let mut col = ColumnSchema::with_cid(
                cid,
                name,
                col_type,
                ColumnConstraint::from_pk_and_notnull(pk, notnull),
            );
            if has_default {
                col = col.with_generation(ColumnGenerationPolicy::DefaultExpr);
            }
            parsed_cols.push(col);
        }
    }
    let table_name = constraints
        .and_then(|c| {
            c.foreign_keys
                .first()
                .map(|fk| fk.child_table.as_str())
                .or_else(|| c.referenced_by.first().map(|fk| fk.parent_table.as_str()))
        })
        .unwrap_or("probed_table");
    let mut sc = TableSchema::new(table_name, parsed_cols);
    if let Some(c) = constraints {
        sc = sc
            .with_relation_kind(c.relation_kind)
            .with_foreign_keys(c.foreign_keys.clone())
            .with_referenced_by(c.referenced_by.clone())
            .with_check_constraints(c.check_constraints.clone())
            .with_unique_constraints(c.unique_constraints.clone())
            .with_triggers(c.triggers.clone())
            .with_view_definition(c.view_definition.clone());
    }
    render_describe_table_ddl_sketch(None, &sc)
}

/// Build sympathetic foreign-key constraint diagnostics from cached [`TableSchema`] edges when a
/// `Mode::Write` statement fails with a foreign-key violation (such as SQLite's mute
/// `"FOREIGN KEY constraint failed"`).
#[must_use]
pub fn format_fk_violation_hint(
    target_schema: &TableSchema,
    op: Option<SqlWriteOp>,
) -> Option<String> {
    let include_outgoing = matches!(op, None | Some(SqlWriteOp::Insert | SqlWriteOp::Update));
    let include_incoming = matches!(op, None | Some(SqlWriteOp::Delete | SqlWriteOp::Update));

    let mut parts = Vec::new();
    if include_incoming && !target_schema.referenced_by.is_empty() {
        let refs: Vec<String> = target_schema
            .referenced_by
            .iter()
            .map(|fk| {
                format!(
                    "{}.{} -> {}",
                    format_ddl_ident(&fk.child_table),
                    format_ddl_ident(&fk.child_fk_column),
                    format_ddl_ident(&fk.parent_pk_column),
                )
            })
            .collect();
        parts.push(format!("referenced by {}", refs.join(", ")));
    }
    if include_outgoing && !target_schema.foreign_keys.is_empty() {
        let outs: Vec<String> = target_schema
            .foreign_keys
            .iter()
            .map(|fk| {
                format!(
                    "outgoing fk {} -> {}.{}",
                    format_ddl_ident(&fk.child_fk_column),
                    format_ddl_ident(&fk.parent_table),
                    format_ddl_ident(&fk.parent_pk_column),
                )
            })
            .collect();
        parts.push(outs.join(", "));
    }
    if parts.is_empty() {
        None
    } else {
        Some(format!("({})", parts.join("; ")))
    }
}
