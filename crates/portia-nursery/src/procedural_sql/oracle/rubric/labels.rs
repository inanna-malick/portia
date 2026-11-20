//! Blind-schema semantic relation/column label formatters, display helpers, and
//! token-boundary `mentioned_observed_rows` extraction for [`super::ClientVisibleSession`].
use super::super::grading::archive::observed_page;
use super::super::{query_sqlite_relation, read_tables, ProceduralSqlWorld, ScenarioBranchNode};
use super::{EvidenceTurn, MentionedObservedRow, PublicRoomEvidence};
use crate::procedural_sql::prompt_contract::SqlPromptLexemeScanner;
use anyhow::Result;
use portia_core::{SqlScalar, TypedRelation};
use portia_sql::SqlxMultiDbBackend;
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn visibility_relation_label(
    world: &ProceduralSqlWorld,
    table: &str,
    is_blind: bool,
) -> String {
    if !is_blind {
        return table.to_owned();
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
    let pk_names = world.pk.names();
    if let Some(pos) = pk_names.iter().position(|k| k.eq_ignore_ascii_case(col)) {
        let is_primary = table.is_none_or(|t| t.eq_ignore_ascii_case(&world.primary_table));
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
    }
    if let Some(v) = world.summary_view() {
        if col.eq_ignore_ascii_case(&v.aggregate_col) {
            return "rolled_up_total".to_string();
        }
    }
    "record_attribute".to_string()
}

pub(super) fn format_pipe_table(rows: &[portia_core::ResultRowObject]) -> Option<String> {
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
    let val =
        portia_runtime::ObservationWireChunk::decode_tool_response::<serde_json::Value>(wire)
            .ok()?;
    val.get(field)?.as_str().map(str::to_owned)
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
    let scalar_is_cited = |val: &SqlScalar| -> bool {
        match val {
            SqlScalar::Int(n) => n.abs() >= 2 && mentioned_numbers.contains(&n.to_string()),
            SqlScalar::UInt(u) => *u >= 2 && mentioned_numbers.contains(&u.to_string()),
            SqlScalar::Real(r) => {
                let f = r.get();
                f.is_finite()
                    && f != 0.0
                    && f.abs() != 1.0
                    && mentioned_numbers.contains(format!("{f}").trim_end_matches(".0"))
            }
            SqlScalar::Text(s) => {
                let low = s.trim().to_lowercase();
                if low.len() < 2 || matches!(low.as_str(), "ok" | "true" | "false" | "null") {
                    return false;
                }
                if low.is_ascii() && low.len() <= 4 {
                    mentioned_words.contains(&low)
                        || mentioned_words.contains(&low.replace('-', "_"))
                } else {
                    mentioned_words.contains(&low) || msg_lower.contains(&low)
                }
            }
            SqlScalar::Null | SqlScalar::Bool(_) | SqlScalar::Blob(_) => false,
        }
    };

    let all_turns = inherited_history
        .iter()
        .filter_map(|r| match r {
            PublicRoomEvidence::Room { turns, .. } => Some(turns.as_slice()),
            PublicRoomEvidence::LegacyObservation(_) => None,
        })
        .flatten()
        .chain(turns.iter());

    let mut out = Vec::new();
    let mut seen = BTreeSet::new();

    for turn in all_turns {
        let (Some(raw_sql), Some(wire)) = (turn.action.read(), &turn.observation) else {
            continue;
        };
        let Ok(Some(page)) = observed_page(wire) else {
            continue;
        };
        if page.relation.rows.is_empty() {
            continue;
        }
        let touched = read_tables(pre_db, [raw_sql]).unwrap_or_default();
        let primary_tbl_opt = touched.iter().next().map(String::as_str);
        let relation_label = match primary_tbl_opt {
            Some(t) => visibility_relation_label(world, t, is_blind),
            None => "query_observation".to_string(),
        };

        for row in &page.relation.rows {
            let mut any_cited = false;
            let mut fields = BTreeMap::new();
            for (col_name, cell) in page.relation.columns.iter().zip(row) {
                if world
                    .decoy_columns()
                    .iter()
                    .any(|d| d.eq_ignore_ascii_case(col_name))
                {
                    continue;
                }
                if scalar_is_cited(cell) {
                    any_cited = true;
                }
                let label = visibility_column_label(world, primary_tbl_opt, col_name, is_blind);
                fields.insert(label, cell.clone());
            }
            if any_cited && !fields.is_empty() {
                let dedup_key =
                    serde_json::to_string(&(&relation_label, &fields)).unwrap_or_default();
                if seen.insert(dedup_key) {
                    out.push(MentionedObservedRow {
                        relation_label: relation_label.clone(),
                        fields,
                    });
                    if out.len() >= 16 {
                        return Ok(out);
                    }
                }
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
