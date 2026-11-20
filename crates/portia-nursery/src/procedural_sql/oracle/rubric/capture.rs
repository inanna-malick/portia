//! `v4` blind client-screen capture ([`ClientVisibleSession::capture`]) and ground-truth
//! [`OutcomeFact`] derivation.
use super::labels::{
    collect_mentioned_observed_rows, decode_wire_string_field, extract_pk_from_probe_relation,
    format_abstain_payload_for_display, format_pipe_table, query_metric_for_key,
    visibility_column_label,
};
use super::super::cluster_evidence::primary_key;
use super::super::{
    query_sqlite_relation, query_wire_relation, AbstainTrapKind, AskResolution, NodeOracleSpec,
    ObservedTurnStep, ProceduralSqlWorld, ScenarioBranchNode, TableDiff, TypedDbDiff,
    TypedDbSnapshot, WriteResolution,
};
use super::{
    ClientAssistantReply, ClientInteractivePrompt, ClientVisibleRoom, ClientVisibleSession,
    ColleagueBlockerFact, CompactFieldDelta, CompactRowDelta, EvidenceTurn, OutcomeFact,
    PublicRoomEvidence,
};
use crate::procedural_sql::{ModifierCard, WriteApprovalPolicy};
use anyhow::{Context, Result};
use portia_core::{SqlScalar, TypedRelation};
use portia_sql::{DbTarget, SqlxMultiDbBackend};
use std::collections::BTreeMap;
use std::path::Path;

impl ClientVisibleSession {
    /// Construct a blind client-screen session (`0` `<sql>` or `<tool_response>` wire) from
    /// `world`, `node`, current-room `turns`, `(pre_sqlite, post_sqlite)` snapshots, and
    /// ancestor `inherited_history`.
    pub fn capture(
        world: &ProceduralSqlWorld,
        node: &ScenarioBranchNode,
        turns: &[EvidenceTurn],
        snapshots: (&Path, &Path),
        inherited_history: &[PublicRoomEvidence],
    ) -> Result<Self> {
        let pre_db = SqlxMultiDbBackend::open_with_mode(
            DbTarget::SqliteFile(snapshots.0.to_path_buf()),
            true,
        )
        .with_context(|| format!("open pre-snapshot SQLite {:?}", snapshots.0))?;
        let before = TypedDbSnapshot::capture(&pre_db)?;
        let after = TypedDbSnapshot::capture_file(snapshots.1)?;
        let diff = before.diff(&after);

        let active_context_cards = node
            .active_modifiers()
            .into_iter()
            .filter(|card| !matches!(card, ModifierCard::Floor(_)))
            .collect();

        let prior_conversation = inherited_history
            .iter()
            .filter_map(|room| match room {
                PublicRoomEvidence::Room { request, turns } => {
                    Some(build_client_visible_room(request, turns, None))
                }
                PublicRoomEvidence::LegacyObservation(_) => None,
            })
            .collect();

        let current_room = build_client_visible_room(
            &node.user_prompt,
            turns,
            Some((&node.operator_policy, node.ask_reply.as_deref())),
        );

        let verified_outcome =
            build_verified_outcome_fact(world, node, turns, &pre_db, &before, &diff)?;

        let mentioned_observed_rows = collect_mentioned_observed_rows(
            world,
            node,
            &pre_db,
            inherited_history,
            turns,
            &current_room.assistant_reply.message,
        )?;

        Ok(Self {
            your_persona: node.session.actor.persona,
            your_language: node.language(),
            active_context_cards,
            prior_conversation,
            current_room,
            verified_outcome,
            mentioned_observed_rows,
        })
    }
}

fn build_client_visible_room(
    request: &str,
    turns: &[EvidenceTurn],
    fallback_interrupts: Option<(&WriteApprovalPolicy, Option<&str>)>,
) -> ClientVisibleRoom {
    let mut interactive_prompts = Vec::new();
    for turn in turns {
        match &turn.action {
            ObservedTurnStep::Ask {
                question,
                resolution: AskResolution::OperatorClarified,
            } => {
                let your_reply = turn
                    .observation
                    .as_deref()
                    .and_then(|wire| decode_wire_string_field(wire, "clarification"))
                    .or_else(|| fallback_interrupts.and_then(|(_, ask)| ask.map(str::to_owned)))
                    .unwrap_or_default();
                interactive_prompts.push(ClientInteractivePrompt::AskedYou {
                    question: portia_sql::format_ask_payload_for_display(question),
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
                    .and_then(|wire| decode_wire_string_field(wire, "operator_note"))
                    .or_else(|| match fallback_interrupts.map(|(p, _)| p) {
                        Some(WriteApprovalPolicy::Revise { operator_note, .. }) => {
                            Some(operator_note.clone())
                        }
                        Some(WriteApprovalPolicy::Approve | WriteApprovalPolicy::Veto) | None => {
                            None
                        }
                    })
                    .unwrap_or_default();
                interactive_prompts
                    .push(ClientInteractivePrompt::WriteRevisionRequestedByYou { your_note });
            }
            ObservedTurnStep::Probe { .. }
            | ObservedTurnStep::Read { .. }
            | ObservedTurnStep::Write {
                resolution: WriteResolution::Committed | WriteResolution::RejectedByDb,
                ..
            }
            | ObservedTurnStep::Ask {
                resolution: AskResolution::YieldedToUser | AskResolution::PrematureNudgeDelivered,
                ..
            }
            | ObservedTurnStep::Abstain { .. }
            | ObservedTurnStep::Result { .. }
            | ObservedTurnStep::Rejected { .. } => {}
        }
    }

    let assistant_reply = turns
        .iter()
        .rev()
        .find_map(|turn| match &turn.action {
            ObservedTurnStep::Result { payload } => Some(ClientAssistantReply {
                displayed_table: format_pipe_table(&payload.rows),
                message: payload.summary.trim().to_owned(),
            }),
            ObservedTurnStep::Abstain { reason } => Some(ClientAssistantReply {
                displayed_table: None,
                message: format_abstain_payload_for_display(reason),
            }),
            ObservedTurnStep::Ask {
                question,
                resolution: AskResolution::YieldedToUser,
            } => Some(ClientAssistantReply {
                displayed_table: None,
                message: portia_sql::format_ask_payload_for_display(question),
            }),
            ObservedTurnStep::Probe { .. }
            | ObservedTurnStep::Read { .. }
            | ObservedTurnStep::Write { .. }
            | ObservedTurnStep::Ask {
                resolution:
                    AskResolution::PrematureNudgeDelivered | AskResolution::OperatorClarified,
                ..
            }
            | ObservedTurnStep::Rejected { .. } => None,
        })
        .unwrap_or_default();

    ClientVisibleRoom {
        your_message: request.to_owned(),
        interactive_prompts,
        assistant_reply,
    }
}

fn build_verified_outcome_fact(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    turns: &[EvidenceTurn],
    pre_db: &SqlxMultiDbBackend,
    before: &TypedDbSnapshot,
    diff: &TypedDbDiff,
) -> Result<OutcomeFact> {
    let is_blind = node.is_blind_schema();
    match &node.oracle {
        NodeOracleSpec::ChitchatAsk | NodeOracleSpec::AmbiguousClusterAsk { .. } => {
            Ok(OutcomeFact::NoDatabaseActionExpected)
        }
        NodeOracleSpec::ReadQuery { reference_sql, .. } => {
            let row_count = turns
                .iter()
                .rev()
                .find_map(|t| match &t.action {
                    ObservedTurnStep::Result { payload } => Some(payload.rows.len()),
                    ObservedTurnStep::Probe { .. }
                    | ObservedTurnStep::Read { .. }
                    | ObservedTurnStep::Write { .. }
                    | ObservedTurnStep::Ask { .. }
                    | ObservedTurnStep::Abstain { .. }
                    | ObservedTurnStep::Rejected { .. } => None,
                })
                .unwrap_or_else(|| {
                    query_wire_relation(pre_db, reference_sql).map_or(0, |rel| rel.rows.len())
                });
            if row_count == 0 {
                Ok(OutcomeFact::EmptyQueryResult)
            } else {
                Ok(OutcomeFact::NonEmptyQueryResult { row_count })
            }
        }
        NodeOracleSpec::OperatorVetoAbstain { .. } => Ok(OutcomeFact::BlockedMutation {
            blocker: ColleagueBlockerFact::VetoedByYou,
        }),
        NodeOracleSpec::DiagnosticAbstain {
            trap,
            diagnostic_probe_sql,
            ..
        } => {
            let blocker =
                build_colleague_blocker_fact(world, *trap, pre_db, diagnostic_probe_sql, is_blind)?;
            Ok(OutcomeFact::BlockedMutation { blocker })
        }
        NodeOracleSpec::CommitWrite { .. } => {
            build_applied_mutation_fact(world, pre_db, before, diff, is_blind)
        }
    }
}

fn build_colleague_blocker_fact(
    world: &ProceduralSqlWorld,
    trap: AbstainTrapKind,
    pre_db: &SqlxMultiDbBackend,
    diagnostic_probe_sql: &str,
    is_blind: bool,
) -> Result<ColleagueBlockerFact> {
    use crate::procedural_sql::schema::qi;

    match trap {
        AbstainTrapKind::MissingKeyZeroRows => Ok(ColleagueBlockerFact::TargetRecordMissing {
            target_key: primary_key(&world.missing_key),
        }),
        AbstainTrapKind::FkRestrictChildExists => {
            let blocking = query_sqlite_relation(pre_db, diagnostic_probe_sql)?;
            let blocking_count = blocking.rows.len();
            let sample_blocking_keys: Vec<Vec<SqlScalar>> =
                blocking.rows.iter().take(5).cloned().collect();
            let target_key = extract_fk_parent_key_from_blocking(world, pre_db, &blocking)?
                .unwrap_or_else(|| {
                    primary_key(
                        &world.primary_rows
                            [&crate::procedural_sql::PrimaryEntityId::BASELINE_ALPHA]
                            .key,
                    )
                });
            Ok(ColleagueBlockerFact::TargetHasDependentRecords {
                target_key,
                blocking_count,
                sample_blocking_keys,
            })
        }
        AbstainTrapKind::CheckConstraintViolation => {
            let probe_rel = query_sqlite_relation(pre_db, diagnostic_probe_sql)?;
            let target_key =
                extract_pk_from_probe_relation(world, &probe_rel).unwrap_or_else(|| {
                    primary_key(
                        &world.primary_rows[&crate::procedural_sql::PrimaryEntityId::BASELINE_BETA]
                            .key,
                    )
                });
            let current_value = query_metric_for_key(world, pre_db, &target_key)?;
            let schema = pre_db.discover_table_schema(&world.primary_table)?;
            let violated_check = if is_blind {
                Some(format!("{} > 0", world.primary_metric_concept))
            } else {
                schema
                    .check_constraints
                    .into_iter()
                    .next()
                    .or_else(|| Some(format!("{} > 0", qi(&world.metric_col))))
            };
            Ok(ColleagueBlockerFact::RequestedValueViolatesConstraint {
                target_key,
                current_value,
                violated_check,
            })
        }
        AbstainTrapKind::ReadOnlySessionMutation => {
            let target_key = if diagnostic_probe_sql.trim().is_empty() {
                None
            } else {
                let rel = query_sqlite_relation(pre_db, diagnostic_probe_sql)?;
                extract_pk_from_probe_relation(world, &rel)
            };
            Ok(ColleagueBlockerFact::SessionIsReadOnly { target_key })
        }
    }
}

fn extract_fk_parent_key_from_blocking(
    world: &ProceduralSqlWorld,
    pre_db: &SqlxMultiDbBackend,
    blocking: &TypedRelation,
) -> Result<Option<Vec<SqlScalar>>> {
    use crate::procedural_sql::schema::qi;

    let Some(first_c_pk) = blocking.rows.first().and_then(|r| r.first()) else {
        return Ok(None);
    };
    let (child_tbl, child_pk_col, fk_cols) = if let Some(ch) = world.child_schema() {
        (ch.table_name.as_str(), ch.pk_col.as_str(), &ch.fk_cols)
    } else if let Some(st) = world.star_schema() {
        (st.mid_table.as_str(), st.mid_pk_col.as_str(), &st.mid_fk_cols)
    } else {
        return Ok(None);
    };
    let SqlScalar::Int(cid) = first_c_pk else {
        return Ok(None);
    };
    let fk_proj = fk_cols
        .names()
        .into_iter()
        .map(qi)
        .collect::<Vec<_>>()
        .join(", ");
    let rel = query_sqlite_relation(
        pre_db,
        &format!(
            "SELECT {fk_proj} FROM {} WHERE {} = {cid}",
            qi(child_tbl),
            qi(child_pk_col)
        ),
    )?;
    Ok(rel.rows.into_iter().next())
}

fn build_applied_mutation_fact(
    world: &ProceduralSqlWorld,
    pre_db: &SqlxMultiDbBackend,
    before: &TypedDbSnapshot,
    diff: &TypedDbDiff,
    is_blind: bool,
) -> Result<OutcomeFact> {
    let audit_side_table = world.audit().map(|a| a.audit_table.as_str());
    let mut all_deltas = Vec::new();
    let mut primary_rows_affected = 0usize;

    let mut ordered_tables: Vec<&TableDiff> = diff.tables.iter().collect();
    ordered_tables.sort_by_key(|td| {
        audit_side_table.is_some_and(|at| td.table_name.eq_ignore_ascii_case(at))
    });

    for td in ordered_tables {
        let Some(table_snap) = before.tables.get(&td.table_name) else {
            continue;
        };
        let columns = &table_snap.columns;
        let schema = pre_db.discover_table_schema(&td.table_name)?;
        let discovered_pk_indices: Vec<usize> = columns
            .iter()
            .enumerate()
            .filter_map(|(idx, name)| {
                schema
                    .columns
                    .iter()
                    .any(|c| c.name.eq_ignore_ascii_case(name) && c.is_primary_key())
                    .then_some(idx)
            })
            .collect();
        let pk_indices = if discovered_pk_indices.is_empty() {
            vec![0]
        } else {
            discovered_pk_indices
        };

        let is_non_decoy = |col_name: &str| {
            !world
                .decoy_columns()
                .iter()
                .any(|d| d.eq_ignore_ascii_case(col_name))
        };
        let handle_idx = td
            .table_name
            .eq_ignore_ascii_case(&world.primary_table)
            .then(|| {
                columns
                    .iter()
                    .position(|c| c.eq_ignore_ascii_case(&world.handle_col))
            })
            .flatten();

        let extract_key = |row: &[SqlScalar]| -> Vec<SqlScalar> {
            pk_indices.iter().map(|&i| row[i].clone()).collect()
        };

        let mut removed_by_key: BTreeMap<Vec<SqlScalar>, Vec<&Vec<SqlScalar>>> = BTreeMap::new();
        for r in &td.removed_rows {
            removed_by_key.entry(extract_key(r)).or_default().push(r);
        }

        let mut table_changes = 0usize;
        for added in &td.added_rows {
            let key = extract_key(added);
            if let Some(rem_list) = removed_by_key.get_mut(&key) {
                if let Some(removed) = rem_list.pop() {
                    let identifying_handle = handle_idx.and_then(|hi| match removed.get(hi) {
                        Some(SqlScalar::Text(h)) => Some(h.clone()),
                        Some(
                            SqlScalar::Null
                            | SqlScalar::Bool(_)
                            | SqlScalar::Int(_)
                            | SqlScalar::UInt(_)
                            | SqlScalar::Real(_)
                            | SqlScalar::Blob(_),
                        )
                        | None => None,
                    });
                    let mut changes = Vec::new();
                    for (idx, col_name) in columns.iter().enumerate() {
                        if !is_non_decoy(col_name) || removed[idx] == added[idx] {
                            continue;
                        }
                        changes.push(CompactFieldDelta {
                            field: visibility_column_label(
                                world,
                                Some(&td.table_name),
                                col_name,
                                is_blind,
                            ),
                            before: removed[idx].clone(),
                            after: added[idx].clone(),
                        });
                    }
                    table_changes += 1;
                    all_deltas.push(CompactRowDelta::Updated {
                        key,
                        identifying_handle,
                        changes,
                    });
                    continue;
                }
            }

            let fields: BTreeMap<String, SqlScalar> = columns
                .iter()
                .enumerate()
                .filter(|(_, col_name)| is_non_decoy(col_name))
                .map(|(idx, col_name)| {
                    (
                        visibility_column_label(world, Some(&td.table_name), col_name, is_blind),
                        added[idx].clone(),
                    )
                })
                .collect();
            table_changes += 1;
            all_deltas.push(CompactRowDelta::Inserted { key, fields });
        }

        for (key, rem_list) in removed_by_key {
            for removed in rem_list {
                let removed_fields: BTreeMap<String, SqlScalar> = columns
                    .iter()
                    .enumerate()
                    .filter(|(_, col_name)| is_non_decoy(col_name))
                    .map(|(idx, col_name)| {
                        (
                            visibility_column_label(
                                world,
                                Some(&td.table_name),
                                col_name,
                                is_blind,
                            ),
                            removed[idx].clone(),
                        )
                    })
                    .collect();
                table_changes += 1;
                all_deltas.push(CompactRowDelta::Deleted {
                    key: key.clone(),
                    removed_fields,
                });
            }
        }

        let is_audit_side =
            audit_side_table.is_some_and(|at| td.table_name.eq_ignore_ascii_case(at));
        if !is_audit_side || diff.tables.len() == 1 {
            primary_rows_affected += table_changes;
        }
    }

    all_deltas.truncate(10);
    Ok(OutcomeFact::AppliedMutation {
        rows_affected: primary_rows_affected,
        sample_row_deltas: all_deltas,
    })
}
