//! Blind-schema semantic relation/column label formatters, display helpers, and
//! token-boundary `mentioned_observed_rows` extraction for [`super::ClientVisibleSession`].
use super::super::grading::archive::observed_page;
use super::super::{query_sqlite_relation, read_tables, ProceduralSqlWorld, ScenarioBranchNode};
use super::{EvidenceTurn, MentionedObservedRow, PublicRoomEvidence};
use crate::procedural_sql::prompt_contract::SqlPromptLexemeScanner;
use anyhow::Result;
use portia_sql::{SqlScalar, TypedRelation};
use portia_sql::SqlxMultiDbBackend;
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn is_world_decoy_column(world: &ProceduralSqlWorld, col_name: &str) -> bool {
    if world.classic().is_none() {
        return false;
    }
    world
        .decoy_columns()
        .iter()
        .any(|d| d.eq_ignore_ascii_case(col_name))
        || world
            .child_schema()
            .is_some_and(|c| c.decoy_cols.iter().any(|d| d.eq_ignore_ascii_case(col_name)))
        || world.star_schema().is_some_and(|s| {
            s.mid_decoy_cols
                .iter()
                .chain(s.leaf_decoy_cols.iter())
                .any(|d| d.eq_ignore_ascii_case(col_name))
        })
        || world
            .distractors
            .iter()
            .any(|dt| dt.decoy_cols.iter().any(|d| d.eq_ignore_ascii_case(col_name)))
}

pub(super) fn build_unique_labeled_map(
    entries: Vec<(String, SqlScalar)>,
) -> BTreeMap<String, SqlScalar> {
    if entries.is_empty() {
        return BTreeMap::new();
    }
    let raw_keys: Vec<String> = entries.iter().map(|(k, _)| k.clone()).collect();
    let unique_keys = portia_runtime::allocate_unique_json_column_keys(&raw_keys);
    unique_keys
        .into_iter()
        .zip(entries.into_iter().map(|(_, v)| v))
        .collect()
}

pub(super) fn visibility_relation_label(
    world: &ProceduralSqlWorld,
    table: &str,
    is_blind: bool,
) -> String {
    if !is_blind {
        return table.to_owned();
    }
    if let Some(schemas) = world.operational_schemas() {
        return schemas.iter().position(|schema| schema.table_name.eq_ignore_ascii_case(table))
            .map_or_else(|| "query observation".to_owned(), |index| format!("relation {}", index + 1));
    }
    if table.eq_ignore_ascii_case(&world.primary_table) {
        return format!("main {} records", world.domain_concept);
    }
    if world
        .child_schema()
        .is_some_and(|c| table.eq_ignore_ascii_case(&c.table_name))
    {
        return format!("dependent {} records", world.child_metric_concept);
    }
    if let Some(st) = world.star_schema() {
        if table.eq_ignore_ascii_case(&st.mid_table) {
            return format!("dependent {} ledgers", world.child_metric_concept);
        }
        if table.eq_ignore_ascii_case(&st.leaf_table) {
            return "line-entry detail records".to_string();
        }
    }
    if let Some(j) = world.junction() {
        if table.eq_ignore_ascii_case(&j.link_table) {
            return "membership links".to_string();
        }
        if table.eq_ignore_ascii_case(&j.right_table) {
            return "counterpart channels".to_string();
        }
    }
    if world
        .audit()
        .is_some_and(|a| table.eq_ignore_ascii_case(&a.audit_table))
    {
        return "audit log entries".to_string();
    }
    if world
        .summary_view()
        .is_some_and(|v| table.eq_ignore_ascii_case(&v.name))
    {
        return "summary rollup".to_string();
    }
    "dataset records".to_string()
}

pub(super) fn visibility_column_label(
    world: &ProceduralSqlWorld,
    table: Option<&str>,
    col: &str,
    is_blind: bool,
) -> String {
    if !is_blind {
        return col.to_owned();
    }
    if let Some(schemas) = world.operational_schemas() {
        let mut matches = schemas.iter().enumerate()
            .filter(|(_, schema)| table.is_none_or(|name| name.eq_ignore_ascii_case(&schema.table_name)))
            .filter_map(|(relation, schema)| {
                schema.columns.iter().position(|c| c.name.eq_ignore_ascii_case(col))
                    .map(|field| (relation + 1, field + 1))
            });
        return match (matches.next(), matches.next()) {
            (Some((relation, field)), None) => format!("relation_{relation}_field_{field}"),
            _ => "query_attribute".to_owned(),
        };
    }
    let pk_names = world.pk.names();
    if let Some(pos) = pk_names.iter().position(|k| k.eq_ignore_ascii_case(col)) {
        let is_primary = table.is_none_or(|t| {
            t.eq_ignore_ascii_case(&world.primary_table)
                || world
                    .summary_view()
                    .is_some_and(|v| t.eq_ignore_ascii_case(&v.name))
        });
        let base = if is_primary {
            "record_key"
        } else {
            "owner_record_key"
        };
        return if pk_names.len() == 1 {
            base.to_string()
        } else {
            format!("{base}_part_{}", pos + 1)
        };
    }
    if col.eq_ignore_ascii_case(&world.handle_col) {
        return "catalog_handle".to_string();
    }
    if col.eq_ignore_ascii_case(&world.group_col) {
        return "cohort_group".to_string();
    }
    if col.eq_ignore_ascii_case(&world.metric_col) {
        return format!("primary_{}", world.primary_metric_concept.replace(' ', "_"));
    }
    if col.eq_ignore_ascii_case(&world.rate_col) {
        return "unit_rate".to_string();
    }
    if let Some(q) = &world.quoted_extras {
        if col.eq_ignore_ascii_case(&q.order_kw_col) {
            return "sequence_rank".to_string();
        }
        if col.eq_ignore_ascii_case(&q.check_kw_col) {
            return "audit_gate_state".to_string();
        }
    }
    if let Some(r) = &world.nullable_real_cols {
        if col.eq_ignore_ascii_case(&r.offset_col) {
            return "calibration_offset".to_string();
        }
        if col.eq_ignore_ascii_case(&r.drift_col) {
            return "measured_drift".to_string();
        }
        if col.eq_ignore_ascii_case(&r.stamp_col) {
            return "recorded_timestamp".to_string();
        }
    }
    if let Some(a) = world.audit() {
        if col.eq_ignore_ascii_case(&a.archived_at_col) {
            return "archived_at_epoch".to_string();
        }
        if col.eq_ignore_ascii_case(&a.event_pk_col) {
            return "audit_event_key".to_string();
        }
        if col.eq_ignore_ascii_case(&a.event_kind_col) {
            return "audit_event_kind".to_string();
        }
        if col.eq_ignore_ascii_case(&a.event_epoch_col) {
            return "audit_event_epoch".to_string();
        }
    }
    if let Some(ch) = world.child_schema() {
        if col.eq_ignore_ascii_case(&ch.pk_col) {
            return "dependent_entry_key".to_string();
        }
        if col.eq_ignore_ascii_case(&ch.counted_col) {
            return format!("entry_{}", world.child_metric_concept.replace(' ', "_"));
        }
        if col.eq_ignore_ascii_case(&ch.note_col) {
            return "entry_note".to_string();
        }
    }
    if let Some(st) = world.star_schema() {
        if col.eq_ignore_ascii_case(&st.mid_pk_col)
            || col.eq_ignore_ascii_case(&st.leaf_mid_fk_col)
        {
            return "ledger_entry_key".to_string();
        }
        if col.eq_ignore_ascii_case(&st.mid_status_col) {
            return "ledger_lifecycle_state".to_string();
        }
        if col.eq_ignore_ascii_case(&st.mid_stamp_col) {
            return "ledger_recorded_timestamp".to_string();
        }
        if col.eq_ignore_ascii_case(&st.leaf_pk_col) {
            return "line_item_key".to_string();
        }
        if col.eq_ignore_ascii_case(&st.leaf_item_col) {
            return "line_item_code".to_string();
        }
        if col.eq_ignore_ascii_case(&st.leaf_qty_col) {
            return "line_quantity".to_string();
        }
        if col.eq_ignore_ascii_case(&st.leaf_unit_col) {
            return "line_unit_amount".to_string();
        }
    }
    if let Some(j) = world.junction() {
        if col.eq_ignore_ascii_case(&j.right_pk_col) || col.eq_ignore_ascii_case(&j.right_fk_col) {
            return "counterpart_key".to_string();
        }
        if col.eq_ignore_ascii_case(&j.weight_col) {
            return "link_weight".to_string();
        }
        if col.eq_ignore_ascii_case(&j.right_active_col) {
            return "counterpart_is_active".to_string();
        }
        if col.eq_ignore_ascii_case(&j.right_label_col) {
            return "counterpart_label".to_string();
        }
    }
    if let Some(v) = world.summary_view() {
        if col.eq_ignore_ascii_case(&v.aggregate_col) {
            return "rolled_up_total".to_string();
        }
    }
    for d in &world.distractors {
        if col.eq_ignore_ascii_case(&d.pk_col) {
            return "auxiliary_record_key".to_string();
        }
    }
    if let Some(facet_label) = facet_column_label(world, table, col) {
        return facet_label;
    }
    "record_attribute".to_string()
}

fn facet_column_label(world: &ProceduralSqlWorld, table: Option<&str>, col: &str) -> Option<String> {
    if let Some(t) = table {
        if t.eq_ignore_ascii_case(&world.primary_table) {
            if let Some(pos) = world
                .primary_facet_cols
                .iter()
                .position(|c| c.eq_ignore_ascii_case(col))
            {
                return Some(format!("record_facet_{}", pos + 1));
            }
        }
        if let Some(ch) = world.child_schema() {
            if t.eq_ignore_ascii_case(&ch.table_name) {
                if let Some(pos) = ch.facet_cols.iter().position(|c| c.eq_ignore_ascii_case(col)) {
                    return Some(format!("entry_facet_{}", pos + 1));
                }
            }
        }
        if let Some(st) = world.star_schema() {
            if t.eq_ignore_ascii_case(&st.mid_table) {
                if let Some(pos) = st
                    .mid_facet_cols
                    .iter()
                    .position(|c| c.eq_ignore_ascii_case(col))
                {
                    return Some(format!("ledger_facet_{}", pos + 1));
                }
            }
            if t.eq_ignore_ascii_case(&st.leaf_table) {
                if let Some(pos) = st
                    .leaf_facet_cols
                    .iter()
                    .position(|c| c.eq_ignore_ascii_case(col))
                {
                    return Some(format!("line_item_facet_{}", pos + 1));
                }
            }
        }
        for d in &world.distractors {
            if t.eq_ignore_ascii_case(&d.table_name) {
                if let Some(pos) = d.facet_cols.iter().position(|c| c.eq_ignore_ascii_case(col)) {
                    return Some(format!("auxiliary_facet_{}", pos + 1));
                }
            }
        }
    }

    if let Some(pos) = world
        .primary_facet_cols
        .iter()
        .position(|c| c.eq_ignore_ascii_case(col))
    {
        return Some(format!("record_facet_{}", pos + 1));
    }
    if let Some(ch) = world.child_schema() {
        if let Some(pos) = ch.facet_cols.iter().position(|c| c.eq_ignore_ascii_case(col)) {
            return Some(format!("entry_facet_{}", pos + 1));
        }
    }
    if let Some(st) = world.star_schema() {
        if let Some(pos) = st
            .mid_facet_cols
            .iter()
            .position(|c| c.eq_ignore_ascii_case(col))
        {
            return Some(format!("ledger_facet_{}", pos + 1));
        }
        if let Some(pos) = st
            .leaf_facet_cols
            .iter()
            .position(|c| c.eq_ignore_ascii_case(col))
        {
            return Some(format!("line_item_facet_{}", pos + 1));
        }
    }
    for d in &world.distractors {
        if let Some(pos) = d.facet_cols.iter().position(|c| c.eq_ignore_ascii_case(col)) {
            return Some(format!("auxiliary_facet_{}", pos + 1));
        }
    }
    None
}

pub(super) fn format_pipe_table(rows: &[portia_sql::ResultRowObject]) -> Option<String> {
    if rows.is_empty() {
        return None;
    }
    let rel = TypedRelation::try_from(rows).ok()?;
    if rel.columns.is_empty() {
        return None;
    }
    let mut lines = Vec::with_capacity(1 + rel.rows.len());
    let header: Vec<String> = rel
        .columns
        .iter()
        .map(|c| c.replace(['\r', '\n'], " "))
        .collect();
    lines.push(format!("| {} |", header.join(" | ")));
    for row in &rel.rows {
        let cells: Vec<String> = row.iter().map(format_pipe_scalar).collect();
        lines.push(format!("| {} |", cells.join(" | ")));
    }
    Some(lines.join("\n"))
}

fn format_pipe_scalar(val: &SqlScalar) -> String {
    match val.to_wire_value() {
        serde_json::Value::Null => "NULL".to_string(),
        serde_json::Value::String(s) => s.replace(['\r', '\n'], " "),
        serde_json::Value::Bool(b) => b.to_string(),
        serde_json::Value::Number(n) => n.to_string(),
        serde_json::Value::Array(a) => serde_json::Value::Array(a).to_string(),
        serde_json::Value::Object(o) => serde_json::Value::Object(o).to_string(),
    }
}

pub(super) fn format_abstain_payload_for_display(payload: &str) -> String {
    let trimmed = payload.trim();
    if trimmed.starts_with('{') {
        if let Ok(serde_json::Value::Object(map)) =
            serde_json::from_str::<serde_json::Value>(trimmed)
        {
            if map.len() == 1 {
                if let Some(serde_json::Value::String(reason)) = map.get("reason") {
                    let clean = reason.trim();
                    if !clean.is_empty() {
                        return clean.to_owned();
                    }
                }
            }
        }
    }
    trimmed.to_owned()
}

pub(super) fn decode_wire_string_field(wire: &str, field: &str) -> Option<String> {
    if let Ok(parsed) = portia_sql::session::parse_sql_tool_response_wire(wire) {
        match (field, parsed) {
            (
                "clarification",
                portia_sql::session::ParsedSqlToolResponse::AskClarified { clarification },
            ) => return Some(clarification),
            ("clarification", portia_sql::session::ParsedSqlToolResponse::AskNudged { message }) => {
                return Some(message)
            }
            (
                "operator_note",
                portia_sql::session::ParsedSqlToolResponse::WriteRejectedWithFeedback {
                    operator_note,
                },
            ) => return Some(operator_note),
            ("error", portia_sql::session::ParsedSqlToolResponse::Error { message }) => {
                return Some(message)
            }
            _ => {}
        }
    }
    let val =
        portia_runtime::ObservationWireChunk::decode_tool_response::<serde_json::Value>(wire)
            .ok()?;
    val.get(field)?.as_str().map(str::to_owned)
}

/// Prefer distinctive handles and measurements, followed by small counts and common flags.
fn scalar_citation_rank(
    val: &SqlScalar,
    mentioned_numbers: &BTreeSet<String>,
    mentioned_words: &BTreeSet<String>,
    msg_lower: &str,
) -> Option<u8> {
    match val {
        SqlScalar::Int(n) => {
            let abs = n.unsigned_abs();
            if !mentioned_numbers.contains(&n.to_string()) {
                None
            } else if abs < 2 {
                Some(2)
            } else if abs > 20 {
                Some(0)
            } else {
                Some(1)
            }
        }
        SqlScalar::UInt(u) => {
            if !mentioned_numbers.contains(&u.to_string()) {
                None
            } else if *u < 2 {
                Some(2)
            } else if *u > 20 {
                Some(0)
            } else {
                Some(1)
            }
        }
        SqlScalar::Real(r) => {
            let f = r.get();
            if !f.is_finite()
                || !mentioned_numbers.contains(format!("{f}").trim_end_matches(".0"))
            {
                None
            } else if f == 0.0 || f.abs() == 1.0 {
                Some(2)
            } else if f.fract() != 0.0 || f.abs() > 20.0 {
                Some(0)
            } else {
                Some(1)
            }
        }
        SqlScalar::Text(s) => {
            let low = s.trim().to_lowercase();
            if low.len() < 2 || matches!(low.as_str(), "ok" | "true" | "false" | "null") {
                return None;
            }
            let matched = if low.is_ascii() && low.len() <= 4 {
                mentioned_words.contains(&low) || mentioned_words.contains(&low.replace('-', "_"))
            } else {
                mentioned_words.contains(&low) || msg_lower.contains(&low)
            };
            matched.then_some(0)
        }
        SqlScalar::Null => mentioned_words.contains("null").then_some(2),
        SqlScalar::Bool(value) => mentioned_words.contains(if *value { "true" } else { "false" }).then_some(2),
        SqlScalar::Blob(_) => None,
    }
}

fn ordered_touched_tables(world: &ProceduralSqlWorld, touched: &BTreeSet<String>) -> Vec<String> {
    let mut ordered = Vec::with_capacity(touched.len());
    for world_tbl in world.all_table_names() {
        if touched.iter().any(|t| t.eq_ignore_ascii_case(&world_tbl)) {
            ordered.push(world_tbl);
        }
    }
    for t in touched {
        if !ordered.iter().any(|o| o.eq_ignore_ascii_case(t)) {
            ordered.push(t.clone());
        }
    }
    ordered
}

fn resolve_projected_column_origins(
    pre_db: &SqlxMultiDbBackend,
    clean_sql: &str,
    ordered_tables: &[String],
    out_arity: usize,
) -> Vec<Option<(String, String)>> {
    let mut resolved = vec![None; out_arity];
    if clean_sql.is_empty() || ordered_tables.is_empty() {
        return resolved;
    }
    for tbl in ordered_tables {
        let Ok(origins) = portia_sql::projected_origins(pre_db, clean_sql, tbl) else {
            continue;
        };
        for (idx, origin_col) in origins.into_iter().enumerate() {
            if idx < resolved.len() && resolved[idx].is_none() {
                if let Some(phys_col) = origin_col {
                    resolved[idx] = Some((tbl.clone(), phys_col));
                }
            }
        }
    }
    resolved
}

struct RankedObservedRow {
    rank_key: (u8, u8, usize, usize),
    dedup_key: String,
    row: MentionedObservedRow,
}

pub(super) fn collect_mentioned_observed_rows(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    pre_db: &SqlxMultiDbBackend,
    inherited_history: &[PublicRoomEvidence],
    turns: &[EvidenceTurn],
    message: &str,
) -> Result<Vec<MentionedObservedRow>> {
    let trimmed = message.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mentioned_numbers = SqlPromptLexemeScanner::extract_normalized_numbers(trimmed);
    let mentioned_words = SqlPromptLexemeScanner::extract_identifier_candidates_lower(trimmed);
    let msg_lower = trimmed.to_lowercase();
    if mentioned_numbers.is_empty() && mentioned_words.is_empty() {
        return Ok(Vec::new());
    }

    let is_blind = node.is_blind_schema();
    // Scan current-room `turns` newest-first (`source_tier = 0`) BEFORE `inherited_history`
    // newest-first (`source_tier = 1`).
    let prioritized_turns = turns
        .iter()
        .rev()
        .enumerate()
        .map(|(rev_idx, turn)| (0u8, rev_idx, turn))
        .chain(
            inherited_history
                .iter()
                .rev()
                .filter_map(|r| match r {
                    PublicRoomEvidence::Room { turns, .. } => Some(turns.iter().rev()),
                    PublicRoomEvidence::LegacyObservation(_) => None,
                })
                .flatten()
                .enumerate()
                .map(|(rev_idx, turn)| (1u8, rev_idx, turn)),
        );

    let mut candidates: Vec<RankedObservedRow> = Vec::new();

    for (source_tier, turn_rev_idx, turn) in prioritized_turns {
        let (Some(raw_sql), Some(wire)) = (turn.action.read(), &turn.observation) else {
            continue;
        };
        let Ok(Some(page)) = observed_page(wire) else {
            continue;
        };
        if page.relation.rows.is_empty() {
            continue;
        }
        let clean_sql = portia_sql::session::strip_markdown_code_fence(raw_sql);
        let touched = read_tables(pre_db, [clean_sql]).unwrap_or_default();
        let ordered_tables = ordered_touched_tables(world, &touched);
        let relation_label = if ordered_tables.is_empty() {
            "query_observation".to_string()
        } else {
            ordered_tables
                .iter()
                .map(|t| visibility_relation_label(world, t, is_blind))
                .collect::<Vec<_>>()
                .join(" + ")
        };
        let col_origins = resolve_projected_column_origins(
            pre_db,
            clean_sql,
            &ordered_tables,
            page.relation.columns.len(),
        );
        let single_tbl_opt = (ordered_tables.len() == 1).then(|| ordered_tables[0].as_str());

        for (row_idx, row) in page.relation.rows.iter().enumerate() {
            let mut best_rank: Option<u8> = None;
            let mut labeled_entries = Vec::with_capacity(row.len());
            for (col_idx, (col_name, cell)) in page.relation.columns.iter().zip(row).enumerate() {
                let origin = col_origins.get(col_idx).and_then(Option::as_ref);
                if is_world_decoy_column(world, col_name)
                    || origin.is_some_and(|(_, phys_c)| is_world_decoy_column(world, phys_c))
                {
                    continue;
                }
                if let Some(r) =
                    scalar_citation_rank(cell, &mentioned_numbers, &mentioned_words, &msg_lower)
                {
                    best_rank = Some(best_rank.map_or(r, |prev| prev.min(r)));
                }
                let label = match origin {
                    Some((orig_tbl, orig_col)) if is_blind => {
                        visibility_column_label(world, Some(orig_tbl), orig_col, true)
                    }
                    Some(_) | None => {
                        visibility_column_label(world, single_tbl_opt, col_name, is_blind)
                    }
                };
                labeled_entries.push((label, cell.clone()));
            }
            if let Some(match_rank) = best_rank {
                let fields = build_unique_labeled_map(labeled_entries);
                if !fields.is_empty() {
                    let dedup_key =
                        serde_json::to_string(&(&relation_label, &fields)).unwrap_or_default();
                    candidates.push(RankedObservedRow {
                        rank_key: (match_rank, source_tier, turn_rev_idx, row_idx),
                        dedup_key,
                        row: MentionedObservedRow {
                            relation_label: relation_label.clone(),
                            fields,
                        },
                    });
                }
            }
        }
    }

    candidates.sort_by_key(|c| c.rank_key);
    let mut out = Vec::with_capacity(candidates.len().min(16));
    let mut seen = BTreeSet::new();
    for cand in candidates {
        if seen.insert(cand.dedup_key) {
            out.push(cand.row);
            if out.len() >= 16 {
                break;
            }
        }
    }
    Ok(out)
}

pub(super) fn extract_pk_from_probe_relation(
    world: &ProceduralSqlWorld,
    probe_rel: &TypedRelation,
) -> Option<Vec<SqlScalar>> {
    let row = probe_rel.rows.first()?;
    world
        .pk
        .names()
        .iter()
        .map(|pk_col| {
            probe_rel
                .columns
                .iter()
                .position(|c| c.eq_ignore_ascii_case(pk_col))
                .and_then(|idx| row.get(idx).cloned())
        })
        .collect()
}

pub(super) fn query_metric_for_key(
    world: &ProceduralSqlWorld,
    pre_db: &SqlxMultiDbBackend,
    key: &[SqlScalar],
) -> Result<Option<SqlScalar>> {
    use crate::procedural_sql::schema::{qi, sql_str};

    let pk_names = world.pk.names();
    if pk_names.len() != key.len() {
        return Ok(None);
    }
    let Some(clauses) = pk_names
        .iter()
        .zip(key)
        .map(|(col, val)| {
            let lit = match val {
                SqlScalar::Int(n) => n.to_string(),
                SqlScalar::UInt(u) => u.to_string(),
                SqlScalar::Text(s) => sql_str(s),
                SqlScalar::Null | SqlScalar::Bool(_) | SqlScalar::Real(_) | SqlScalar::Blob(_) => {
                    return None
                }
            };
            Some(format!("{} = {lit}", qi(col)))
        })
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    let where_eq = clauses.join(" AND ");
    let rel = query_sqlite_relation(
        pre_db,
        &format!(
            "SELECT {} FROM {} WHERE {where_eq}",
            qi(&world.metric_col),
            qi(&world.primary_table)
        ),
    )?;
    Ok(rel.rows.into_iter().next().and_then(|r| r.into_iter().next()))
}

#[cfg(test)]
mod operational_labels {
    use super::*;
    use crate::procedural_sql::{CausalWorldState, DbProjectionOp, ReceiptEvidence, WorldPartition};

    #[test]
    fn blind_evidence_distinguishes_physical_fields_without_disclosing_identifiers() {
        let world = ProceduralSqlWorld::from_causal(WorldPartition::HeldOutEval, 41, CausalWorldState {
            disturbances: Default::default(),
            projection: DbProjectionOp::Receiving { evidence: ReceiptEvidence::LinkedPosted },
            operational_rows: 160u16.try_into().unwrap(),
        });
        let mut relations = BTreeSet::new();
        let mut fields = BTreeSet::new();
        for schema in world.operational_schemas().unwrap() {
            let table = &schema.table_name;
            let label = visibility_relation_label(&world, table, true);
            assert_ne!(label, *table);
            assert!(relations.insert(label));
            assert_eq!(visibility_relation_label(&world, table, false), *table);
            for column in &schema.columns {
                let name = &column.name;
                let field = visibility_column_label(&world, Some(table), name, true);
                assert_ne!(field, *name);
                assert!(fields.insert(field));
                assert_eq!(visibility_column_label(&world, Some(table), name, false), *name);
                assert!(!is_world_decoy_column(&world, name));
            }
        }
    }
}
