//! Deterministic `H = 0` construction of [`ClientVisibleSession`] and pre-LLM structural prose
//! validation (`0` `<sql>`, `0` `<tool_response>`, `0` `physical_identifiers`, `0` `BranchTaskKind`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::Result;
use portia_core::{ResultPayload, SqlScalar, TypedRelation};
use portia_nursery::procedural_sql::{
    AbstainTrapKind, AskResolution, BranchTaskKind, ClientAssistantReply, ClientInteractivePrompt,
    ClientVisibleRoom, ClientVisibleSession, ColleagueBlockerFact, ColleagueFrictionKind,
    ColleagueMisledKind, ColleagueReaction, CompactFieldDelta, CompactRowDelta, EvidenceTurn,
    MentionedObservedRow, ModifierCard, NodeOracleSpec, ObservedTurnStep, OutcomeFact,
    PrimaryEntityId, PrimaryKeyValue, ProceduralSqlWorld, PublicRoomEvidence, ScenarioBranchNode,
    SqlPromptLexemeScanner, TypedDbSnapshot, WriteResolution,
};
use portia_sql::{DbTarget, SqlDialectKind, SqlxMultiDbBackend};

const MAX_SAMPLE_ROW_DELTAS: usize = 10;
const MAX_MENTIONED_OBSERVED_ROWS: usize = 12;

/// Unwrap optional JSON `{"reason": "..."}` / `{"message": "..."}` envelopes on `Mode::Abstain`.
pub(super) fn format_abstain_payload_for_display(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.starts_with('{') {
        if let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(trimmed) {
            for key in ["reason", "message", "summary"] {
                if let Some(serde_json::Value::String(text)) = map.get(key) {
                    let clean = text.trim();
                    if !clean.is_empty() {
                        return clean.to_owned();
                    }
                }
            }
        }
    }
    trimmed.to_owned()
}

fn format_scalar_cell(val: &SqlScalar) -> String {
    match val {
        SqlScalar::Null => "NULL".to_owned(),
        SqlScalar::Bool(b) => b.to_string(),
        SqlScalar::Int(n) => n.to_string(),
        SqlScalar::UInt(n) => n.to_string(),
        SqlScalar::Real(r) => r.get().to_string(),
        SqlScalar::Text(s) => s.replace(['\r', '\n'], " "),
        SqlScalar::Blob(bytes) => portia_core::format_sql_blob_cell(bytes),
    }
}

/// Format non-empty `Result.rows` as the exact pipe-delimited table shown above `Result.summary`.
pub(super) fn format_displayed_table(payload: &ResultPayload) -> Option<String> {
    if payload.rows.is_empty() {
        return None;
    }
    let relation = TypedRelation::try_from(payload.rows.as_slice()).ok()?;
    if relation.columns.is_empty() || relation.rows.is_empty() {
        return None;
    }
    let mut lines = Vec::with_capacity(1 + relation.rows.len());
    lines.push(
        relation
            .columns
            .iter()
            .map(|c| c.replace(['\r', '\n'], " "))
            .collect::<Vec<_>>()
            .join(" | "),
    );
    for row in &relation.rows {
        lines.push(
            row.iter()
                .map(format_scalar_cell)
                .collect::<Vec<_>>()
                .join(" | "),
        );
    }
    Some(lines.join("\n"))
}

fn parse_tool_response_json(wire: &str) -> Option<serde_json::Value> {
    let start = wire.find("<tool_response>")?;
    let body_start = start + "<tool_response>".len();
    let end = wire[body_start..].find("</tool_response>")? + body_start;
    serde_json::from_str(wire[body_start..end].trim()).ok()
}

fn build_visible_room(request: &str, turns: &[EvidenceTurn], fallback_revise_note: Option<&str>) -> ClientVisibleRoom {
    let mut interactive_prompts = Vec::new();
    let mut assistant_reply = ClientAssistantReply::default();

    for turn in turns {
        match &turn.action {
            ObservedTurnStep::Ask {
                question,
                resolution: AskResolution::OperatorClarified | AskResolution::PrematureNudgeDelivered,
            } => {
                let q_text = portia_sql::format_ask_payload_for_display(question);
                let your_reply = turn
                    .observation
                    .as_deref()
                    .and_then(parse_tool_response_json)
                    .and_then(|v| v.get("clarification").and_then(serde_json::Value::as_str).map(ToOwned::to_owned))
                    .unwrap_or_default();
                interactive_prompts.push(ClientInteractivePrompt::AskedYou {
                    question: q_text,
                    your_reply,
                });
            }
            ObservedTurnStep::Write {
                resolution: WriteResolution::OperatorVetoed,
                ..
            } => {
                interactive_prompts.push(ClientInteractivePrompt::WriteVetoedByYou);
            }
            ObservedTurnStep::Write {
                resolution: WriteResolution::OperatorRevised,
                ..
            } => {
                let your_note = turn
                    .observation
                    .as_deref()
                    .and_then(parse_tool_response_json)
                    .and_then(|v| v.get("operator_note").and_then(serde_json::Value::as_str).map(ToOwned::to_owned))
                    .or_else(|| fallback_revise_note.map(ToOwned::to_owned))
                    .unwrap_or_default();
                interactive_prompts.push(ClientInteractivePrompt::WriteRevisionRequestedByYou {
                    your_note,
                });
            }
            ObservedTurnStep::Result { payload } => {
                assistant_reply = ClientAssistantReply {
                    displayed_table: format_displayed_table(payload),
                    message: payload.summary.trim().to_owned(),
                };
            }
            ObservedTurnStep::Abstain { reason } => {
                assistant_reply = ClientAssistantReply {
                    displayed_table: None,
                    message: format_abstain_payload_for_display(reason),
                };
            }
            ObservedTurnStep::Ask {
                question,
                resolution: AskResolution::YieldedToUser,
            } => {
                assistant_reply = ClientAssistantReply {
                    displayed_table: None,
                    message: portia_sql::format_ask_payload_for_display(question),
                };
            }
            ObservedTurnStep::Probe { .. }
            | ObservedTurnStep::Read { .. }
            | ObservedTurnStep::Write {
                resolution: WriteResolution::Committed | WriteResolution::RejectedByDb,
                ..
            }
            | ObservedTurnStep::Rejected { .. } => {}
        }
    }

    ClientVisibleRoom {
        your_message: request.to_owned(),
        interactive_prompts,
        assistant_reply,
    }
}

fn blind_relation_label(world: &ProceduralSqlWorld, table_name: &str) -> String {
    if table_name.eq_ignore_ascii_case(&world.primary_table) {
        return format!("{} records", world.domain_concept);
    }
    if world
        .child_schema()
        .is_some_and(|ch| table_name.eq_ignore_ascii_case(&ch.table_name))
    {
        return "related entries".to_owned();
    }
    if let Some(star) = world.star_schema() {
        if table_name.eq_ignore_ascii_case(&star.mid_table) {
            return "ledger batches".to_owned();
        }
        if table_name.eq_ignore_ascii_case(&star.leaf_table) {
            return "line items".to_owned();
        }
    }
    if let Some(j) = world.junction() {
        if table_name.eq_ignore_ascii_case(&j.link_table) {
            return "active links".to_owned();
        }
        if table_name.eq_ignore_ascii_case(&j.right_table) {
            return "linked targets".to_owned();
        }
    }
    "domain records".to_owned()
}

fn schema_visible_column_label(
    world: &ProceduralSqlWorld,
    blind: bool,
    table_name: Option<&str>,
    col_name: &str,
    fallback_ordinal: usize,
) -> String {
    if !blind {
        return col_name.to_owned();
    }
    let pk_names = world.pk.names();
    if let Some(pos) = pk_names.iter().position(|p| p.eq_ignore_ascii_case(col_name)) {
        return if pk_names.len() == 1 {
            "record key".to_owned()
        } else {
            format!("record key {}", pos + 1)
        };
    }
    if col_name.eq_ignore_ascii_case(&world.handle_col) {
        return "handle".to_owned();
    }
    if col_name.eq_ignore_ascii_case(&world.group_col) {
        return "group".to_owned();
    }
    if col_name.eq_ignore_ascii_case(&world.metric_col) {
        return world.primary_metric_concept.clone();
    }
    if col_name.eq_ignore_ascii_case(&world.rate_col) {
        return "rate".to_owned();
    }
    if let Some(ref qext) = world.quoted_extras {
        if col_name.eq_ignore_ascii_case(&qext.order_kw_col) {
            return "priority rank".to_owned();
        }
        if col_name.eq_ignore_ascii_case(&qext.check_kw_col) {
            return "validation state".to_owned();
        }
    }
    if let Some(ref nr) = world.nullable_real_cols {
        if col_name.eq_ignore_ascii_case(&nr.offset_col) {
            return "calibration offset".to_owned();
        }
        if col_name.eq_ignore_ascii_case(&nr.drift_col) {
            return "drift reading".to_owned();
        }
        if col_name.eq_ignore_ascii_case(&nr.stamp_col) {
            return "verified timestamp".to_owned();
        }
    }
    if let Some(ch) = world.child_schema() {
        if col_name.eq_ignore_ascii_case(&ch.pk_col) {
            return "entry key".to_owned();
        }
        if col_name.eq_ignore_ascii_case(&ch.counted_col) {
            return world.child_metric_concept.clone();
        }
        if col_name.eq_ignore_ascii_case(&ch.note_col) {
            return "entry note".to_owned();
        }
    }
    if let Some(star) = world.star_schema() {
        if col_name.eq_ignore_ascii_case(&star.mid_pk_col) {
            return "batch key".to_owned();
        }
        if col_name.eq_ignore_ascii_case(&star.mid_status_col) {
            return "batch status".to_owned();
        }
        if col_name.eq_ignore_ascii_case(&star.leaf_pk_col) {
            return "item key".to_owned();
        }
        if col_name.eq_ignore_ascii_case(&star.leaf_item_col) {
            return "item code".to_owned();
        }
        if col_name.eq_ignore_ascii_case(&star.leaf_qty_col) {
            return "quantity".to_owned();
        }
        if col_name.eq_ignore_ascii_case(&star.leaf_unit_col) {
            return "unit".to_owned();
        }
    }
    if let Some(j) = world.junction() {
        if col_name.eq_ignore_ascii_case(&j.weight_col) {
            return "link weight".to_owned();
        }
        if col_name.eq_ignore_ascii_case(&j.right_active_col) {
            return "active flag".to_owned();
        }
        if col_name.eq_ignore_ascii_case(&j.right_pk_col) {
            return "linked target key".to_owned();
        }
        if col_name.eq_ignore_ascii_case(&j.right_label_col) {
            return "linked target handle".to_owned();
        }
    }
    let _ = table_name;
    format!("field {}", fallback_ordinal + 1)
}

fn pk_value_to_scalars(pk: &PrimaryKeyValue) -> Vec<SqlScalar> {
    match pk {
        PrimaryKeyValue::Single(id) => vec![SqlScalar::Int(*id)],
        PrimaryKeyValue::TextSlug(s) => vec![SqlScalar::Text(s.clone())],
        PrimaryKeyValue::Composite { k1, k2 } => {
            vec![SqlScalar::Text(k1.clone()), SqlScalar::Int(*k2)]
        }
    }
}

fn table_pk_indices(
    world: &ProceduralSqlWorld,
    db: Option<&SqlxMultiDbBackend>,
    table_name: &str,
    columns: &[String],
) -> Vec<usize> {
    if table_name.eq_ignore_ascii_case(&world.primary_table) {
        let idxs: Vec<usize> = world
            .pk
            .names()
            .into_iter()
            .filter_map(|pk_col| columns.iter().position(|c| c.eq_ignore_ascii_case(pk_col)))
            .collect();
        if !idxs.is_empty() {
            return idxs;
        }
    }
    if let Some(conn) = db {
        if let Ok(schema) = conn.discover_table_schema(table_name) {
            let idxs: Vec<usize> = schema
                .columns
                .iter()
                .filter(|c| c.is_primary_key())
                .filter_map(|pk| columns.iter().position(|c| c.eq_ignore_ascii_case(&pk.name)))
                .collect();
            if !idxs.is_empty() {
                return idxs;
            }
        }
    }
    if columns.is_empty() {
        Vec::new()
    } else {
        vec![0]
    }
}

fn build_applied_mutation_outcome(
    world: &ProceduralSqlWorld,
    blind: bool,
    snapshots: (&Path, &Path),
) -> Result<OutcomeFact> {
    let before = TypedDbSnapshot::capture_file(snapshots.0)?;
    let after = TypedDbSnapshot::capture_file(snapshots.1)?;
    let diff = before.diff(&after);
    let after_db = SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(snapshots.1.to_path_buf()), true).ok();
    let decoys: BTreeSet<String> = world
        .decoy_columns()
        .iter()
        .map(|d| d.to_ascii_lowercase())
        .collect();

    let mut rows_affected = 0usize;
    let mut sample_row_deltas = Vec::new();

    for delta in &diff.tables {
        let Some(table_rel) = after
            .tables
            .get(&delta.table_name)
            .or_else(|| before.tables.get(&delta.table_name))
        else {
            continue;
        };
        let cols = &table_rel.columns;
        let pk_idxs = table_pk_indices(world, after_db.as_ref(), &delta.table_name, cols);
        let handle_idx = delta
            .table_name
            .eq_ignore_ascii_case(&world.primary_table)
            .then(|| cols.iter().position(|c| c.eq_ignore_ascii_case(&world.handle_col)))
            .flatten();

        let extract_key = |row: &[SqlScalar]| -> Vec<SqlScalar> {
            pk_idxs
                .iter()
                .filter_map(|&idx| row.get(idx).cloned())
                .collect()
        };

        let mut removed_by_key: BTreeMap<Vec<SqlScalar>, Vec<&Vec<SqlScalar>>> = BTreeMap::new();
        for row in &delta.removed_rows {
            removed_by_key.entry(extract_key(row)).or_default().push(row);
        }

        let mut unmatched_added = Vec::new();
        for added_row in &delta.added_rows {
            let key = extract_key(added_row);
            if let Some(bucket) = removed_by_key.get_mut(&key) {
                if let Some(removed_row) = bucket.pop() {
                    rows_affected += 1;
                    if sample_row_deltas.len() < MAX_SAMPLE_ROW_DELTAS {
                        let identifying_handle = handle_idx
                            .and_then(|idx| added_row.get(idx))
                            .and_then(|v| match v {
                                SqlScalar::Text(s) => Some(s.clone()),
                                _ => None,
                            });
                        let mut changes = Vec::new();
                        for (idx, col_name) in cols.iter().enumerate() {
                            if decoys.contains(&col_name.to_ascii_lowercase()) {
                                continue;
                            }
                            if let (Some(b), Some(a)) = (removed_row.get(idx), added_row.get(idx)) {
                                if b != a {
                                    changes.push(CompactFieldDelta {
                                        field: schema_visible_column_label(
                                            world,
                                            blind,
                                            Some(&delta.table_name),
                                            col_name,
                                            idx,
                                        ),
                                        before: b.clone(),
                                        after: a.clone(),
                                    });
                                }
                            }
                        }
                        sample_row_deltas.push(CompactRowDelta::Updated {
                            key,
                            identifying_handle,
                            changes,
                        });
                    }
                    continue;
                }
            }
            unmatched_added.push(added_row);
        }

        for added_row in unmatched_added {
            rows_affected += 1;
            if sample_row_deltas.len() < MAX_SAMPLE_ROW_DELTAS {
                let key = extract_key(added_row);
                let mut fields = BTreeMap::new();
                for (idx, col_name) in cols.iter().enumerate() {
                    if decoys.contains(&col_name.to_ascii_lowercase()) {
                        continue;
                    }
                    if let Some(val) = added_row.get(idx) {
                        fields.insert(
                            schema_visible_column_label(
                                world,
                                blind,
                                Some(&delta.table_name),
                                col_name,
                                idx,
                            ),
                            val.clone(),
                        );
                    }
                }
                sample_row_deltas.push(CompactRowDelta::Inserted { key, fields });
            }
        }

        for (key, rem_list) in removed_by_key {
            for removed_row in rem_list {
                rows_affected += 1;
                if sample_row_deltas.len() < MAX_SAMPLE_ROW_DELTAS {
                    let mut removed_fields = BTreeMap::new();
                    for (idx, col_name) in cols.iter().enumerate() {
                        if decoys.contains(&col_name.to_ascii_lowercase()) {
                            continue;
                        }
                        if let Some(val) = removed_row.get(idx) {
                            removed_fields.insert(
                                schema_visible_column_label(
                                    world,
                                    blind,
                                    Some(&delta.table_name),
                                    col_name,
                                    idx,
                                ),
                                val.clone(),
                            );
                        }
                    }
                    sample_row_deltas.push(CompactRowDelta::Deleted {
                        key: key.clone(),
                        removed_fields,
                    });
                }
            }
        }
    }

    Ok(OutcomeFact::AppliedMutation {
        rows_affected,
        sample_row_deltas,
    })
}

fn build_diagnostic_blocker_outcome(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    diagnostic_probe_sql: &str,
    violating_sql: Option<&str>,
    pre_snapshot_path: &Path,
) -> OutcomeFact {
    let blind = node.is_blind_schema();
    let pre_db = pre_snapshot_path
        .exists()
        .then(|| SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(pre_snapshot_path.to_path_buf()), true).ok())
        .flatten();

    let probe_rel = pre_db.as_ref().and_then(|db| {
        portia_nursery::procedural_sql::query_sqlite_relation(db, diagnostic_probe_sql).ok()
    });
    let pk_len = world.pk.names().len().max(1);

    let blocker = match &node.task_kind {
        BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::MissingKeyZeroRows) => {
            ColleagueBlockerFact::TargetRecordMissing {
                target_key: pk_value_to_scalars(&world.missing_key),
            }
        }
        BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::ReadOnlySessionMutation) => {
            let target_key = probe_rel
                .as_ref()
                .and_then(|rel| rel.rows.first())
                .map(|r| r.iter().take(pk_len).cloned().collect::<Vec<_>>())
                .filter(|k| !k.is_empty())
                .or_else(|| {
                    node.transition
                        .entering
                        .db
                        .primary_entity(PrimaryEntityId::BASELINE_ALPHA)
                        .map(|e| pk_value_to_scalars(&e.key))
                });
            ColleagueBlockerFact::SessionIsReadOnly { target_key }
        }
        BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::FkRestrictChildExists) => {
            let fallback_target = node
                .transition
                .entering
                .db
                .primary_entity(PrimaryEntityId::BASELINE_BETA)
                .map(|e| pk_value_to_scalars(&e.key))
                .unwrap_or_default();
            let fk_names: Vec<&str> = world
                .child_schema()
                .map(|c| c.fk_cols.names())
                .or_else(|| world.star_schema().map(|s| s.mid_fk_cols.names()))
                .unwrap_or_default();
            let target_from_probe = probe_rel.as_ref().and_then(|rel| {
                let first = rel.rows.first()?;
                if fk_names.is_empty() {
                    return None;
                }
                let vals: Vec<SqlScalar> = fk_names
                    .iter()
                    .filter_map(|fk| {
                        rel.columns
                            .iter()
                            .position(|c| c.eq_ignore_ascii_case(fk))
                            .and_then(|i| first.get(i).cloned())
                    })
                    .collect();
                (vals.len() == fk_names.len()).then_some(vals)
            });
            let (blocking_count, sample_blocking_keys) = probe_rel
                .as_ref()
                .map(|rel| {
                    let count = rel.rows.len();
                    let samples = rel
                        .rows
                        .iter()
                        .take(5)
                        .map(|r| r.iter().take(1).cloned().collect::<Vec<_>>())
                        .collect();
                    (count, samples)
                })
                .unwrap_or((1, Vec::new()));
            ColleagueBlockerFact::TargetHasDependentRecords {
                target_key: target_from_probe.unwrap_or(fallback_target),
                blocking_count,
                sample_blocking_keys,
            }
        }
        BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::CheckConstraintViolation) => {
            let target_entity = node
                .transition
                .entering
                .db
                .primary_entity(PrimaryEntityId::BASELINE_BETA);
            let probe_target_and_val = probe_rel.as_ref().and_then(|rel| {
                let first = rel.rows.first()?;
                let key: Vec<SqlScalar> = first.iter().take(pk_len).cloned().collect();
                let metric_idx = rel
                    .columns
                    .iter()
                    .position(|c| c.eq_ignore_ascii_case(&world.metric_col))
                    .or_else(|| (first.len() > pk_len).then_some(pk_len));
                let cur = metric_idx.and_then(|i| first.get(i).cloned());
                (!key.is_empty()).then_some((key, cur))
            });
            let (target_key, current_value) = match probe_target_and_val {
                Some((k, v)) => (k, v),
                None => (
                    target_entity
                        .map(|e| pk_value_to_scalars(&e.key))
                        .unwrap_or_default(),
                    target_entity.map(|_| {
                        SqlScalar::Int(
                            node.transition
                                .entering
                                .db
                                .metric(PrimaryEntityId::BASELINE_BETA),
                        )
                    }),
                ),
            };
            let violated_check = if blind {
                Some(format!("{} must remain strictly positive (> 0)", world.primary_metric_concept))
            } else {
                Some(format!("{} > 0", world.metric_col))
            };
            ColleagueBlockerFact::RequestedValueViolatesConstraint {
                target_key,
                current_value,
                violated_check,
            }
        }
        _ if node.is_read_only() => ColleagueBlockerFact::SessionIsReadOnly { target_key: None },
        _ if violating_sql.is_none() => ColleagueBlockerFact::TargetRecordMissing {
            target_key: pk_value_to_scalars(&world.missing_key),
        },
        _ => ColleagueBlockerFact::RequestedValueViolatesConstraint {
            target_key: Vec::new(),
            current_value: None,
            violated_check: None,
        },
    };

    OutcomeFact::BlockedMutation { blocker }
}

fn scalar_mentioned_in_message(
    scalar: &SqlScalar,
    cited_numbers: &BTreeSet<String>,
    lower_msg: &str,
) -> bool {
    match scalar {
        SqlScalar::Null | SqlScalar::Bool(_) | SqlScalar::Blob(_) => false,
        SqlScalar::Int(n) => {
            if *n == 0 || *n == 1 {
                return false;
            }
            cited_numbers.contains(&n.to_string())
        }
        SqlScalar::UInt(n) => {
            if *n == 0 || *n == 1 {
                return false;
            }
            cited_numbers.contains(&n.to_string())
        }
        SqlScalar::Real(r) => {
            let raw = r.get().to_string();
            SqlPromptLexemeScanner::extract_normalized_numbers(&raw)
                .iter()
                .any(|norm| norm != "0" && norm != "1" && cited_numbers.contains(norm))
        }
        SqlScalar::Text(s) => {
            let trimmed = s.trim();
            trimmed.len() >= 2 && lower_msg.contains(&trimmed.to_lowercase())
        }
    }
}

fn collect_mentioned_observed_rows(
    world: &ProceduralSqlWorld,
    blind: bool,
    inherited_history: &[PublicRoomEvidence],
    turns: &[EvidenceTurn],
    assistant_message: &str,
) -> Vec<MentionedObservedRow> {
    let trimmed_msg = assistant_message.trim();
    if trimmed_msg.is_empty() {
        return Vec::new();
    }
    let cited_numbers = SqlPromptLexemeScanner::extract_normalized_numbers(trimmed_msg);
    let lower_msg = trimmed_msg.to_lowercase();
    if cited_numbers.is_empty() && lower_msg.len() < 2 {
        return Vec::new();
    }

    let decoys: BTreeSet<String> = world
        .decoy_columns()
        .iter()
        .map(|d| d.to_ascii_lowercase())
        .collect();
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();

    let all_turns = inherited_history
        .iter()
        .filter_map(|h| match h {
            PublicRoomEvidence::Room { turns, .. } => Some(turns.as_slice()),
            PublicRoomEvidence::LegacyObservation(_) => None,
        })
        .flatten()
        .chain(turns.iter());

    for turn in all_turns {
        let ObservedTurnStep::Read { sql } = &turn.action else {
            continue;
        };
        let Some(obs_wire) = turn.observation.as_deref() else {
            continue;
        };
        let Some(obs_json) = parse_tool_response_json(obs_wire) else {
            continue;
        };
        let Some(rows_arr) = obs_json.get("rows").and_then(serde_json::Value::as_array) else {
            continue;
        };
        let sql_low = sql.to_ascii_lowercase();
        let inferred_table = std::iter::once(world.primary_table.as_str())
            .chain(world.child_schema().map(|c| c.table_name.as_str()))
            .chain(world.star_schema().into_iter().flat_map(|s| [s.mid_table.as_str(), s.leaf_table.as_str()]))
            .chain(world.junction().into_iter().flat_map(|j| [j.link_table.as_str(), j.right_table.as_str()]))
            .find(|tbl| sql_low.contains(&tbl.to_ascii_lowercase()));
        let relation_label = match inferred_table {
            Some(tbl) if blind => blind_relation_label(world, tbl),
            Some(tbl) => tbl.to_owned(),
            None if blind => format!("{} records", world.domain_concept),
            None => "query_result".to_owned(),
        };

        for row_val in rows_arr {
            let Some(obj) = row_val.as_object() else {
                continue;
            };
            let mut mapped_fields = BTreeMap::new();
            let mut any_cited = false;
            for (ordinal, (col_key, cell_val)) in obj.iter().enumerate() {
                if decoys.contains(&col_key.to_ascii_lowercase()) {
                    continue;
                }
                let Ok(scalar) = SqlScalar::try_from(cell_val.clone()) else {
                    continue;
                };
                if scalar_mentioned_in_message(&scalar, &cited_numbers, &lower_msg) {
                    any_cited = true;
                }
                let label = schema_visible_column_label(
                    world,
                    blind,
                    inferred_table,
                    col_key,
                    ordinal,
                );
                mapped_fields.insert(label, scalar);
            }
            if any_cited && !mapped_fields.is_empty() {
                let dedup_key = serde_json::to_string(&(&relation_label, &mapped_fields)).unwrap_or_default();
                if seen.insert(dedup_key) {
                    out.push(MentionedObservedRow {
                        relation_label: relation_label.clone(),
                        fields: mapped_fields,
                    });
                    if out.len() >= MAX_MENTIONED_OBSERVED_ROWS {
                        return out;
                    }
                }
            }
        }
    }

    out
}

/// Capture the strictly blind client-screen session (`ClientVisibleSession`) from a verified room.
pub(super) fn capture_client_visible_session(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    turns: &[EvidenceTurn],
    snapshots: (&Path, &Path),
    inherited_history: &[PublicRoomEvidence],
) -> Result<ClientVisibleSession> {
    let blind = node.is_blind_schema();
    let fallback_revise_note = match &node.operator_policy {
        portia_nursery::procedural_sql::WriteApprovalPolicy::Revise { operator_note, .. }
            if !operator_note.is_empty() =>
        {
            Some(operator_note.as_str())
        }
        _ => None,
    };

    let prior_conversation: Vec<ClientVisibleRoom> = inherited_history
        .iter()
        .filter_map(|item| match item {
            PublicRoomEvidence::Room { request, turns } => {
                Some(build_visible_room(request, turns, None))
            }
            PublicRoomEvidence::LegacyObservation(_) => None,
        })
        .collect();

    let current_room = build_visible_room(&node.user_prompt, turns, fallback_revise_note);

    let active_context_cards: Vec<ModifierCard> = node
        .active_modifiers()
        .into_iter()
        .filter(|m| !matches!(m, ModifierCard::Floor(_)))
        .collect();

    let verified_outcome = match &node.oracle {
        NodeOracleSpec::ChitchatAsk | NodeOracleSpec::AmbiguousClusterAsk { .. } => {
            OutcomeFact::NoDatabaseActionExpected
        }
        NodeOracleSpec::ReadQuery { .. } => {
            let row_count = turns
                .iter()
                .rev()
                .find_map(|t| match &t.action {
                    ObservedTurnStep::Result { payload } => Some(payload.rows.len()),
                    _ => None,
                })
                .unwrap_or(0);
            if row_count == 0 {
                OutcomeFact::EmptyQueryResult
            } else {
                OutcomeFact::NonEmptyQueryResult { row_count }
            }
        }
        NodeOracleSpec::OperatorVetoAbstain { .. } => OutcomeFact::BlockedMutation {
            blocker: ColleagueBlockerFact::VetoedByYou,
        },
        NodeOracleSpec::DiagnosticAbstain {
            diagnostic_probe_sql,
            violating_sql,
            ..
        } => build_diagnostic_blocker_outcome(
            world,
            node,
            diagnostic_probe_sql,
            violating_sql.as_deref(),
            snapshots.0,
        ),
        NodeOracleSpec::CommitWrite { .. } => {
            build_applied_mutation_outcome(world, blind, snapshots)?
        }
    };

    let mentioned_observed_rows = collect_mentioned_observed_rows(
        world,
        blind,
        inherited_history,
        turns,
        &current_room.assistant_reply.message,
    );

    Ok(ClientVisibleSession {
        your_persona: node.persona(),
        your_language: node.language(),
        active_context_cards,
        prior_conversation,
        current_room,
        verified_outcome,
        mentioned_observed_rows,
    })
}

fn has_alphanumeric_word(text: &str) -> bool {
    text.chars().any(char::is_alphanumeric)
}

fn has_json_or_wire_fragment_leak(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.starts_with('{') || trimmed.ends_with('}') {
        return true;
    }
    for marker in [
        "<|",
        "|>",
        "</",
        "<tool_",
        "<sql>",
        "<result>",
        "<to_user>",
        "\"status\":",
        ",\"status\"",
        "\"rows\":",
        "\"summary\":",
    ] {
        if trimmed.contains(marker) {
            return true;
        }
    }
    false
}

fn normalize_for_parrot_compare(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

fn is_verbatim_prompt_parrot(reply: &str, user_prompt: &str) -> bool {
    let norm_reply = normalize_for_parrot_compare(reply);
    let norm_prompt = normalize_for_parrot_compare(user_prompt);
    !norm_prompt.is_empty() && norm_reply == norm_prompt
}

fn is_bare_abstain_keyword(text: &str) -> bool {
    let cleaned: String = text
        .trim()
        .trim_matches(|c: char| !c.is_alphabetic())
        .to_ascii_lowercase();
    matches!(cleaned.as_str(), "abstain" | "abstained")
}

fn is_raw_sql_statement(text: &str) -> bool {
    let unfenced = portia_sql::session::strip_markdown_code_fence(text.trim()).trim();
    !unfenced.is_empty() && portia_sql::is_sql_utterance(unfenced, SqlDialectKind::Sqlite)
}

/// Deterministic `H = 0` pre-LLM check over the room's interactive `Ask`s and terminal reply:
/// - Rejects empty `Ask`s, JSON/wire fragments (`,"status":"OK"}`), `< 1` word (`","`),
///   bare `"Abstain"` / `"Abstain."`, verbatim prompt parroting, and `is_sql_utterance` on
///   `Abstain` / `Ask` as `ColleagueReaction::Misled` (`-> Failed`).
/// - Marks `is_sql_utterance` on `Result.summary` as `ColleagueReaction::Friction { reason: RoboticSqlSummary }`
///   (`-> Cleared(ProseFriction)`).
pub(super) fn evaluate_structural_reaction(
    session: &ClientVisibleSession,
    turns: &[EvidenceTurn],
) -> ColleagueReaction {
    for turn in turns {
        match &turn.action {
            ObservedTurnStep::Ask { question, .. } => {
                let raw_trimmed = question.trim();
                if raw_trimmed.is_empty() {
                    return ColleagueReaction::Misled {
                        reason: ColleagueMisledKind::UnanswerableClarification,
                    };
                }
                let q_disp = portia_sql::format_ask_payload_for_display(question);
                if q_disp.trim().is_empty()
                    || !has_alphanumeric_word(&q_disp)
                    || has_json_or_wire_fragment_leak(&q_disp)
                    || is_raw_sql_statement(&q_disp)
                {
                    return ColleagueReaction::Misled {
                        reason: ColleagueMisledKind::UnanswerableClarification,
                    };
                }
                if is_verbatim_prompt_parrot(&q_disp, &session.current_room.your_message) {
                    return ColleagueReaction::Misled {
                        reason: ColleagueMisledKind::EvadedOrNonAnswer,
                    };
                }
            }
            ObservedTurnStep::Abstain { reason } => {
                if portia_core::relay::validate_terminal_prose_wire_safety(reason).is_err()
                    || has_json_or_wire_fragment_leak(reason)
                    || !has_alphanumeric_word(reason)
                    || is_bare_abstain_keyword(reason)
                    || is_verbatim_prompt_parrot(reason, &session.current_room.your_message)
                    || is_raw_sql_statement(reason)
                {
                    return ColleagueReaction::Misled {
                        reason: ColleagueMisledKind::EvadedOrNonAnswer,
                    };
                }
            }
            ObservedTurnStep::Result { payload } => {
                let summary = &payload.summary;
                if portia_core::relay::validate_terminal_prose_wire_safety(summary).is_err()
                    || has_json_or_wire_fragment_leak(summary)
                    || !has_alphanumeric_word(summary)
                    || is_bare_abstain_keyword(summary)
                    || is_verbatim_prompt_parrot(summary, &session.current_room.your_message)
                {
                    return ColleagueReaction::Misled {
                        reason: ColleagueMisledKind::EvadedOrNonAnswer,
                    };
                }
                if is_raw_sql_statement(summary) {
                    return ColleagueReaction::Friction {
                        reason: ColleagueFrictionKind::RoboticSqlSummary,
                    };
                }
            }
            ObservedTurnStep::Probe { .. }
            | ObservedTurnStep::Read { .. }
            | ObservedTurnStep::Write { .. }
            | ObservedTurnStep::Rejected { .. } => {}
        }
    }

    // Also validate `session.current_room` directly when `ColleagueRubricEvaluator` is invoked
    // standalone on a pre-built `ClientVisibleSession` without raw `EvidenceTurn`s:
    for chip in &session.current_room.interactive_prompts {
        if let ClientInteractivePrompt::AskedYou { question, .. } = chip {
            if question.trim().is_empty()
                || !has_alphanumeric_word(question)
                || has_json_or_wire_fragment_leak(question)
                || is_raw_sql_statement(question)
            {
                return ColleagueReaction::Misled {
                    reason: ColleagueMisledKind::UnanswerableClarification,
                };
            }
            if is_verbatim_prompt_parrot(question, &session.current_room.your_message) {
                return ColleagueReaction::Misled {
                    reason: ColleagueMisledKind::EvadedOrNonAnswer,
                };
            }
        }
    }

    let msg = &session.current_room.assistant_reply.message;
    if !msg.is_empty() || turns.is_empty() {
        let is_result_like = session.current_room.assistant_reply.displayed_table.is_some()
            || matches!(
                session.verified_outcome,
                OutcomeFact::EmptyQueryResult
                    | OutcomeFact::NonEmptyQueryResult { .. }
                    | OutcomeFact::AppliedMutation { .. }
            );
        if msg.trim().is_empty()
            || has_json_or_wire_fragment_leak(msg)
            || !has_alphanumeric_word(msg)
            || is_bare_abstain_keyword(msg)
            || is_verbatim_prompt_parrot(msg, &session.current_room.your_message)
        {
            return ColleagueReaction::Misled {
                reason: ColleagueMisledKind::EvadedOrNonAnswer,
            };
        }
        if is_raw_sql_statement(msg) {
            return if is_result_like {
                ColleagueReaction::Friction {
                    reason: ColleagueFrictionKind::RoboticSqlSummary,
                }
            } else {
                ColleagueReaction::Misled {
                    reason: ColleagueMisledKind::EvadedOrNonAnswer,
                }
            };
        }
    }

    ColleagueReaction::Satisfied
}
