//! `v4` blind client-screen capture ([`ClientVisibleSession::capture`]) and ground-truth
//! [`OutcomeFact`] derivation.
use super::labels::{
    build_unique_labeled_map, collect_mentioned_observed_rows, decode_wire_string_field,
    format_abstain_payload_for_display, format_pipe_table,
    visibility_column_label,
    visibility_relation_label,
};
use super::super::{
    query_sqlite_relation, query_wire_relation, AbstainTrapKind, AskResolution, NodeOracleSpec,
    ObservedTurnStep, ProceduralSqlWorld, ScenarioBranchNode, TypedDbDiff,
    TypedDbSnapshot, WriteResolution,
};
use super::{
    ClientAssistantReply, ClientInteractivePrompt, ClientVisibleRoom,
    ClientVisibleSession, ColleagueBlockerFact, CompactFieldDelta, CompactRowDelta, EvidenceTurn,
    OutcomeFact, PublicRoomEvidence,
};
use crate::procedural_sql::{ModifierCard, WriteApprovalPolicy};
use anyhow::{Context, Result};
use portia_sql::SqlScalar;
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
        node.validate_world(world)?;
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
            .map(|room| build_client_visible_room(&room.request, &room.turns, None))
            .collect();

        let current_room = build_client_visible_room(
            &node.user_prompt,
            turns,
            Some((&node.operator_policy, node.ask_reply.as_deref())),
        );

        let verified_outcome =
            build_verified_outcome_fact(world, node, &pre_db, &before, &diff)?;

        let mentioned_observed_rows = collect_mentioned_observed_rows(
            world,
            node,
            &pre_db,
            inherited_history,
            turns,
            &current_room.assistant_reply.message,
        )?;

        Ok(Self {
            channel: node.session.channel,
            your_persona: node.session.actor.persona,
            your_language: node.language(),
            active_context_cards,
            prior_conversation,
            current_room,
            verified_outcome,
            answer_bounds: super::BoundedAnswerEvidence::for_node(node),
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
            | ObservedTurnStep::ResultFromLastRead { .. }
            | ObservedTurnStep::Rejected { .. } => {}
        }
    }

    let last_observed_rows = || -> Vec<portia_sql::ResultRowObject> {
        turns
            .iter()
            .rev()
            .find_map(|t| {
                let wire = t.observation.as_deref()?;
                let portia_sql::session::ParsedSqlToolResponse::ReadOk { relation, .. } =
                    portia_sql::session::parse_sql_tool_response_wire(wire).ok()?
                else {
                    return None;
                };
                let keys = portia_runtime::allocate_unique_json_column_keys(&relation.columns);
                relation
                    .rows
                    .iter()
                    .map(|r| {
                        portia_sql::ResultRowObject::try_from(
                            keys
                                .iter()
                                .cloned()
                                .zip(r.iter().cloned())
                                .collect::<Vec<_>>(),
                        )
                    })
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .ok()
            })
            .unwrap_or_default()
    };

    let assistant_reply = turns
        .iter()
        .rev()
        .find_map(|turn| match &turn.action {
            ObservedTurnStep::Result { payload, .. } => Some(ClientAssistantReply {
                displayed_table: format_pipe_table(&payload.rows),
                message: payload.summary.trim().to_owned(),
                replied_via_result_envelope: true,
            }),
            ObservedTurnStep::ResultFromLastRead { summary } => Some(ClientAssistantReply {
                displayed_table: format_pipe_table(&last_observed_rows()),
                message: summary.trim().to_owned(),
                replied_via_result_envelope: true,
            }),
            ObservedTurnStep::Abstain { reason } => Some(ClientAssistantReply {
                displayed_table: None,
                message: format_abstain_payload_for_display(reason),
                replied_via_result_envelope: false,
            }),
            ObservedTurnStep::Ask {
                question,
                resolution: AskResolution::YieldedToUser,
            } => Some(ClientAssistantReply {
                displayed_table: None,
                message: portia_sql::format_ask_payload_for_display(question),
                replied_via_result_envelope: false,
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
    pre_db: &SqlxMultiDbBackend,
    before: &TypedDbSnapshot,
    diff: &TypedDbDiff,
) -> Result<OutcomeFact> {
    let is_blind = node.is_blind_schema();
    match &node.oracle {
        NodeOracleSpec::ChitchatAsk => Ok(OutcomeFact::NoDatabaseActionExpected),
        NodeOracleSpec::ReadQuery { reference_sql, .. } => {
            let row_count = query_wire_relation(pre_db, reference_sql)?.rows.len();
            if row_count == 0 {
                Ok(OutcomeFact::EmptyQueryResult)
            } else {
                Ok(OutcomeFact::NonEmptyQueryResult { row_count })
            }
        }
        NodeOracleSpec::PolicyHold { evidence_sql, prohibition, .. } => {
            let mut evidence = super::super::snapshot::hold_evidence(pre_db, evidence_sql, prohibition)?;
            for column in &mut evidence.columns {
                *column = visibility_column_label(world, None, column, is_blind);
            }
            Ok(match prohibition {
                crate::procedural_sql::HoldBasis::PendingCoverage => OutcomeFact::AwaitingCoverage { evidence },
                crate::procedural_sql::HoldBasis::OperatorCondition { .. } => OutcomeFact::BlockedMutation {
                    blocker: ColleagueBlockerFact::OperatorCondition { evidence },
                },
                crate::procedural_sql::HoldBasis::StorageConstraint { .. } => OutcomeFact::BlockedMutation {
                    blocker: ColleagueBlockerFact::StoredRestriction { evidence },
                },
            })
        }
        NodeOracleSpec::OperatorVetoAbstain { .. } => Ok(OutcomeFact::BlockedMutation {
            blocker: ColleagueBlockerFact::VetoedByYou,
        }),
        NodeOracleSpec::DiagnosticAbstain {
            trap,
            diagnostic_probe_sql,
            ..
        } => {
            use crate::procedural_sql::CalibrationExercise;
            let blocker = match node.scenario.as_ref().and_then(|turn| turn.calibration_exercise) {
                Some(CalibrationExercise::LocateRemittance { reference }) => {
                    anyhow::ensure!(query_sqlite_relation(pre_db, diagnostic_probe_sql)?.rows.is_empty(), "remittance has matching statements");
                    let model = world.operational();
                    let account = crate::procedural_sql::schema::causal::domains::billing::names(model).focal;
                    ColleagueBlockerFact::TargetRecordMissing { target_key: vec![SqlScalar::Text(account), SqlScalar::Int(reference)] }
                }
                Some(CalibrationExercise::MissingRecord { target_key }) => {
                    anyhow::ensure!(query_sqlite_relation(pre_db, diagnostic_probe_sql)?.rows.is_empty(), "missing record exists");
                    ColleagueBlockerFact::TargetRecordMissing { target_key: vec![SqlScalar::Int(target_key)] }
                }
                Some(CalibrationExercise::RestrictedParent { target_key }) => {
                    let result = query_sqlite_relation(pre_db, diagnostic_probe_sql)?;
                    let [row] = result.rows.as_slice() else { anyhow::bail!("expected dependent count for one parent"); };
                    let [SqlScalar::Int(parent), SqlScalar::Int(count)] = row.as_slice() else { anyhow::bail!("invalid parent/dependent count"); };
                    anyhow::ensure!(*parent == target_key && *count > 0, "no physical blocker for {target_key}");
                    ColleagueBlockerFact::TargetHasDependentRecords {
                        target_key: vec![SqlScalar::Int(*parent)], blocking_count: (*count).try_into()?,
                        sample_blocking_keys: Vec::new(),
                    }
                }
                _ if *trap == AbstainTrapKind::ReadOnlySessionMutation && node.is_read_only() => ColleagueBlockerFact::SessionIsReadOnly { target_key: None },
                _ => anyhow::bail!("unsupported diagnostic exercise for {trap:?}"),
            };
            Ok(OutcomeFact::BlockedMutation { blocker })
        }
        NodeOracleSpec::CommitWrite { .. } => {
            build_applied_mutation_fact(world, pre_db, before, diff, is_blind)
        }
    }
}

fn build_applied_mutation_fact(
    world: &ProceduralSqlWorld,
    pre_db: &SqlxMultiDbBackend,
    before: &TypedDbSnapshot,
    diff: &TypedDbDiff,
    is_blind: bool,
) -> Result<OutcomeFact> {
    let mut all_deltas = Vec::new();
    let mut primary_rows_affected = 0usize;

    for td in &diff.tables {
        let Some(table_snap) = before.tables.get(&td.table_name) else {
            continue;
        };
        let columns = &table_snap.columns;
        let schema = pre_db.discover_table_schema(&td.table_name)?;
        let relation_label = visibility_relation_label(world, &td.table_name, is_blind);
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
                    let raw_changed_cols: Vec<(String, SqlScalar, SqlScalar)> = columns
                        .iter()
                        .enumerate()
                        .filter(|&(idx, _)| removed[idx] != added[idx])
                        .map(|(idx, col_name)| {
                            (
                                visibility_column_label(
                                    world,
                                    Some(&td.table_name),
                                    col_name,
                                    is_blind,
                                ),
                                removed[idx].clone(),
                                added[idx].clone(),
                            )
                        })
                        .collect();
                    let raw_field_names: Vec<String> =
                        raw_changed_cols.iter().map(|(f, _, _)| f.clone()).collect();
                    let unique_field_names =
                        portia_runtime::allocate_unique_json_column_keys(&raw_field_names);
                    let changes: Vec<CompactFieldDelta> = unique_field_names
                        .into_iter()
                        .zip(raw_changed_cols)
                        .map(|(field, (_, before_val, after_val))| CompactFieldDelta {
                            field,
                            before: before_val,
                            after: after_val,
                        })
                        .collect();
                    table_changes += 1;
                    all_deltas.push(CompactRowDelta::Updated {
                        relation_label: relation_label.clone(),
                        key,
                        identifying_handle: None,
                        identifying_group: None,
                        changes,
                    });
                    continue;
                }
            }

            let entries: Vec<(String, SqlScalar)> = columns
                .iter()
                .enumerate()

                .map(|(idx, col_name)| {
                    (
                        visibility_column_label(world, Some(&td.table_name), col_name, is_blind),
                        added[idx].clone(),
                    )
                })
                .collect();
            let fields = build_unique_labeled_map(entries);
            table_changes += 1;
            all_deltas.push(CompactRowDelta::Inserted {
                relation_label: relation_label.clone(),
                key,
                fields,
            });
        }

        for (key, rem_list) in removed_by_key {
            for removed in rem_list {
                let entries: Vec<(String, SqlScalar)> = columns
                    .iter()
                    .enumerate()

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
                let removed_fields = build_unique_labeled_map(entries);
                table_changes += 1;
                all_deltas.push(CompactRowDelta::Deleted {
                    relation_label: relation_label.clone(),
                    key: key.clone(),
                    removed_fields,
                });
            }
        }

        primary_rows_affected += table_changes;
    }

    all_deltas.truncate(10);
    Ok(OutcomeFact::AppliedMutation {
        rows_affected: primary_rows_affected,
        sample_row_deltas: all_deltas,
    })
}
