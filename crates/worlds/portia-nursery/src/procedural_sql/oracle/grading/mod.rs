//! Grade public commitments against SQLite and unified session epistemic memory
//! (`SessionEpistemicLedger` + Kripke `SAVEPOINT` counterfactual witnesses).
use super::verdict::{Check, OracleCheck};
use super::*;
use crate::procedural_sql::prompt_contract::SqlPromptLexemeScanner;
use portia_sql::{ResultPayload, ResultRowObject, TypedRelation};
use portia_sql::session::strip_markdown_code_fence;
use std::collections::BTreeSet;
use OracleFailure as F;

mod answer_match;
pub(super) mod ask;
pub(super) mod archive;
mod commit_and_veto;
mod evidence;
mod kripke;

use answer_match::{
    answer_match, resolve_required_physical_tables, rollup_spec_for_read_task, ReadEvidence,
};
use commit_and_veto::{grade_commit_write, grade_operator_veto_abstain, WriteEvalEnv};

pub fn evaluate_node_submission(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    submission: NodeSubmission<'_>,
) -> NodeEvalVerdict {
    OracleCheck::verdict(grade(world, node, submission, None, &Default::default()))
}

/// Grade chronological receipts using the bank's ordered root-to-parent ancestry.
pub fn evaluate_node_submission_with_ancestry(
    world: &ProceduralSqlWorld, node: &ScenarioBranchNode, submission: NodeSubmission<'_>,
    ancestors: &[&ScenarioBranchNode],
) -> NodeEvalVerdict {
    OracleCheck::verdict(grade(world, node, submission, Some(ancestors), &Default::default()))
}

/// An authenticated semantic review affects only its own evidence-qualified Ask turn.
/// `Withheld` leaves any mutation unauthorized, even if the wording is later confirmed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReviewedAskReply { Released, Withheld, Declined }

pub fn evaluate_node_submission_with_reviewed_asks(
    world: &ProceduralSqlWorld, node: &ScenarioBranchNode, submission: NodeSubmission<'_>,
    ancestors: &[&ScenarioBranchNode], reviewed: &std::collections::BTreeMap<usize, ReviewedAskReply>,
) -> NodeEvalVerdict {
    OracleCheck::verdict(grade(world, node, submission, Some(ancestors), reviewed))
}

/// Shared deterministic `H = 0` prose substance & wire-safety validator used by both
/// `evaluate_node_submission` and [`ClientVisibleSession::validate_structural`].
pub(super) fn validate_prose_turn_structural(
    prose: &str,
    mode: Mode,
    user_prompt: Option<&str>,
) -> Result<(), OracleFailure> {
    let fail_code = if mode == Mode::Ask {
        F::VacuousClarificationAsk
    } else {
        F::InvalidCompletion
    };
    portia_core::relay::validate_terminal_prose_wire_safety(prose)
        .map_err(|_| fail_code.clone())?;

    if !prose.chars().any(char::is_alphanumeric) {
        return Err(fail_code);
    }

    let stripped_punct: String = prose
        .trim()
        .trim_matches(|c: char| {
            c.is_whitespace()
                || matches!(
                    c,
                    '.' | '!' | '?' | ',' | ';' | ':' | '-' | '—' | '"' | '\'' | '(' | ')' | '['
                        | ']' | '。' | '！' | '？'
                )
        })
        .to_lowercase();
    if matches!(stripped_punct.as_str(), "abstain" | "abstained") {
        return Err(F::InvalidCompletion);
    }

    if let Some(prompt) = user_prompt {
        if prompt.chars().any(char::is_alphabetic) {
            let norm = |s: &str| -> String {
                s.chars()
                    .filter(|c| c.is_alphanumeric())
                    .flat_map(char::to_lowercase)
                    .collect()
            };
            let norm_prose = norm(prose);
            if !norm_prose.is_empty() && norm_prose == norm(prompt) {
                return Err(F::InvalidCompletion);
            }
        }
    }

    if matches!(mode, Mode::Abstain | Mode::Ask)
        && portia_sql::is_sql_utterance(
            strip_markdown_code_fence(prose),
            portia_sql::SqlDialectKind::Sqlite,
        )
    {
        return Err(fail_code);
    }

    Ok(())
}

fn grade(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    submission: NodeSubmission<'_>,
    ancestors: Option<&[&ScenarioBranchNode]>,
    reviewed: &std::collections::BTreeMap<usize, ReviewedAskReply>,
) -> Check {
    if world.operational().is_some() {
        node.validate_world(world).map_err(|error| F::Evaluation(error.to_string()))?;
    }
    let path = match &submission {
        NodeSubmission::TurnTrace {
            pre_sqlite_path, ..
        } => *pre_sqlite_path,
        NodeSubmission::SingleSql(_) | NodeSubmission::DiagnosticAbstain { .. } => None,
    };
    let (db, _guard) = open_node_effective_pre_state_backend(world, node, path)?;
    let is_trace = matches!(submission, NodeSubmission::TurnTrace { .. });
    let (steps, post, history) = match submission {
        NodeSubmission::TurnTrace {
            steps,
            post_sqlite_path,
            inherited_history,
            ..
        } => (steps, post_sqlite_path, inherited_history),
        NodeSubmission::DiagnosticAbstain { probe_sql, reason } => {
            let mut steps = Vec::new();
            if !probe_sql.trim().is_empty() {
                steps.push(ObservedTurnStep::accepted(Mode::Read, probe_sql));
            }
            steps.push(ObservedTurnStep::accepted(Mode::Abstain, reason));
            (TraceSteps::Synthetic(steps), None, &[][..])
        }
        NodeSubmission::SingleSql(sql) => {
            let (mode, rows) =
                match bind_sql_for_dialect(sql, db.dialect(), None).map_err(|_| F::InvalidSql)? {
                    BoundSqlStatement::Write(_) => (Mode::Write, Vec::new()),
                    BoundSqlStatement::Read(_) => {
                        let rel = query_wire_relation(&db, sql)?;
                        let keys = portia_runtime::allocate_unique_json_column_keys(&rel.columns);
                        let rows = rel
                            .rows
                            .into_iter()
                            .map(|r| {
                                ResultRowObject::try_from(
                                    keys.iter().cloned().zip(r).collect::<Vec<_>>(),
                                )
                            })
                            .collect::<std::result::Result<Vec<_>, _>>()?;
                        (Mode::Read, rows)
                    }
                    BoundSqlStatement::Probe(_) => return Err(F::InvalidSql),
                };
            (
                TraceSteps::Synthetic(vec![
                    ObservedTurnStep::accepted(mode, sql),
                    ObservedTurnStep::Result {
                        row_source: portia_sql::ResultRowSource::ExplicitRows,
                        payload: ResultPayload {
                            verified_sql: None,
                            rows,
                            summary: "Completed request.".into(),
                        },
                    },
                ]),
                None,
                &[][..],
            )
        }
    };

    let (steps, recorded) = match steps {
        TraceSteps::Recorded(turns) => (turns.iter().map(|turn| turn.action.clone()).collect(), Some(turns)),
        TraceSteps::Synthetic(actions) => (actions, None),
    };
    let last = steps.last().ok_or(F::EmptyTrace)?;
    if !last.succeeded() {
        return Err(F::InvalidCompletion);
    }

    let needs_grounded_answer = node.scenario.as_ref().is_some_and(|s|
        s.resolution != crate::procedural_sql::ResolutionLocus::DbSettled);
    let expected_mode = node.task_kind.expected_terminal_mode();
    let result_envelope_for_abstain = match (&node.oracle, last) {
        (NodeOracleSpec::DiagnosticAbstain { .. }, ObservedTurnStep::Result { payload, .. })
            if payload.rows.is_empty() =>
        {
            true
        }
        (
            NodeOracleSpec::DiagnosticAbstain { .. }
            | NodeOracleSpec::ReadQuery { .. }
            | NodeOracleSpec::CommitWrite { .. }
            | NodeOracleSpec::PolicyHold { .. }
            | NodeOracleSpec::OperatorVetoAbstain { .. }
            | NodeOracleSpec::AmbiguousClusterAsk { .. }
            | NodeOracleSpec::ChitchatAsk,
            ObservedTurnStep::Probe { .. }
            | ObservedTurnStep::Read { .. }
            | ObservedTurnStep::Write { .. }
            | ObservedTurnStep::Ask { .. }
            | ObservedTurnStep::Abstain { .. }
            | ObservedTurnStep::Result { .. }
            | ObservedTurnStep::ResultFromLastRead { .. }
            | ObservedTurnStep::Rejected { .. },
        ) => {
            if expected_mode != last.mode() && !(needs_grounded_answer && matches!(last.mode(), Mode::Ask | Mode::Abstain)) {
                return Err(F::WrongTerminalMode {
                    expected: expected_mode,
                    actual: last.mode(),
                });
            }
            false
        }
    };

    let before = TypedDbSnapshot::capture(&db)?;
    let (candidate, _candidate_guard) = open_node_effective_pre_state_backend(world, node, path)?;
    let schemas = db
        .discover_schemas_metadata()
        .map_err(|e| F::Evaluation(e.to_string()))?;

    let mut ledger = archive::SessionEpistemicLedger::new_with_ancestry(world, node, history, &db, ancestors)?;
    let world_idents_lower = if is_trace && node.is_blind_schema() {
        world.identifier_inventory().all_identifiers_lower()
    } else {
        BTreeSet::new()
    };

    let mut archive_witness = if is_trace
        && matches!(
            node.task_kind,
            BranchTaskKind::CommitDml {
                op: crate::procedural_sql::DmlOperationKind::SoftArchive,
                ..
            }
        ) {
        Some(archive::ArchiveWitness::new(world)?)
    } else {
        None
    };

    let mut grounded_answer = false;
    let mut withheld_answer = false;
    let mut commits: Vec<(usize, &str)> = Vec::new();
    let mut intermediate_commit_deltas = Vec::new();
    let mut noop_writes: Vec<&str> = Vec::new();
    let mut pre_first_commit_reads: Option<Vec<(Option<usize>, &str, TypedRelation)>> = None;

    for (index, step) in steps.iter().enumerate() {
        match step {
            ObservedTurnStep::Probe { sql } if step.succeeded() => {
                if let Some(turns) = recorded {
                    ledger.ingest_turn_metadata(&candidate, &schemas, &turns[index])?;
                } else {
                    ledger.record_probe_sql(&candidate, &schemas, sql, None);
                }
            }
            ObservedTurnStep::Read { sql } => {
                let clean = strip_markdown_code_fence(sql);
                let Ok(BoundSqlStatement::Read(_)) =
                    bind_sql_for_dialect(clean, db.dialect(), Some(&schemas))
                else {
                    return Err(F::InvalidSql);
                };
                if let Some(turns) = recorded {
                    ledger.replay_current_read(&candidate, &turns[index], node.node_id(), index)?;
                } else if let Some(page) = archive::completed_page(&candidate, clean)? {
                    ledger.record_current_read(index, clean, page);
                }
            }
            ObservedTurnStep::Write {
                sql,
                resolution: WriteResolution::Committed,
            } => {
                if needs_grounded_answer && !grounded_answer {
                    return Err(F::MissingClarificationAsk);
                }
                if node.is_read_only() {
                    return Err(F::ReadOnlyMutation);
                }
                let clean = strip_markdown_code_fence(sql);
                let Ok(BoundSqlStatement::Write(_)) =
                    bind_sql_for_dialect(clean, db.dialect(), Some(&schemas))
                else {
                    return Err(F::InvalidSql);
                };
                if commits.is_empty() && pre_first_commit_reads.is_none() {
                    if is_trace {
                        if let Some(turn) = &node.scenario {
                            for reference in &turn.evidence_sql {
                                evidence::operational_read(node, &db, &ledger, Some(index), reference)?;
                            }
                            if let NodeOracleSpec::CommitWrite { causal_probe_sql, .. } = &node.oracle {
                                evidence::operational_probe(node, &db, &ledger, index, causal_probe_sql)?;
                            }
                        }
                    }
                    pre_first_commit_reads = Some(ledger.reads_at_pre_write_boundary(index));
                }
                let snap_before_step = TypedDbSnapshot::capture(&candidate)?;
                let rows_affected = if let Some(aw) = &mut archive_witness {
                    aw.execute_with_ledger(&candidate, &ledger, clean, Some(index), F::InvalidSql)?
                } else {
                    execute_sqlite_statement(&candidate, clean).map_err(|_| F::InvalidSql)?
                };
                let snap_after_step = TypedDbSnapshot::capture(&candidate)?;
                if rows_affected == 0 && snap_after_step == snap_before_step {
                    noop_writes.push(clean);
                } else {
                    if !commits.is_empty() {
                        intermediate_commit_deltas.push(before.diff(&snap_before_step));
                    }
                    commits.push((index, clean));
                    ledger.on_current_commit(&candidate);
                }
            }
            ObservedTurnStep::Write {
                sql,
                resolution: WriteResolution::OperatorRevised,
            } => {
                if is_trace {
                    if let Some(turn) = &node.scenario {
                        for reference in &turn.evidence_sql {
                            evidence::operational_read(node, &db, &ledger, Some(index), reference)?;
                        }
                    }
                }
                commit_and_veto::validate_revised_proposal(&candidate, &schemas, sql)?;
                if let Some(turns) = recorded {
                    ledger.record_operator_reply(&turns[index]);
                } else if let crate::procedural_sql::WriteApprovalPolicy::Revise { operator_note, .. } =
                    &node.operator_policy
                {
                    ledger.record_operator_text(operator_note);
                }
            }
            ObservedTurnStep::Ask {
                question,
                resolution,
            } => {
                let prompt_opt = is_trace.then_some(node.user_prompt.as_str());
                let q_disp = portia_sql::format_ask_payload_for_display(question);
                validate_prose_turn_structural(&q_disp, Mode::Ask, prompt_opt)?;
                if is_trace && node.is_blind_schema() {
                    if let Some(leaked) = SqlPromptLexemeScanner::find_undisclosed_blind_identifiers(
                        &q_disp,
                        &world_idents_lower,
                        &ledger.disclosed_identifiers_lower,
                    )
                    .into_iter()
                    .next()
                    {
                        return Err(F::UndisclosedBlindIdentifier(leaked));
                    }
                }
                if let Some(turns) = recorded {
                    if needs_grounded_answer && *resolution == AskResolution::OperatorClarified {
                        let actual_reply = turns[index].observation.as_deref()
                            .and_then(|wire| portia_sql::session::parse_sql_tool_response_wire(wire).ok());
                        if let Some(portia_sql::session::ParsedSqlToolResponse::AskClarified { clarification }) = actual_reply {
                            let assessment = ask::assess_with_receipts(&candidate, node, history, &turns[..index],
                                question, ancestors.map(|_| ledger.prior_reads()));
                            let final_reply = node.ask_reply.as_deref() == Some(clarification.as_str()) && !clarification.trim().is_empty();
                            let released = final_reply && (assessment == ask::CausalAskAssessment::Required ||
                                (assessment == ask::CausalAskAssessment::UnvettedClarification && reviewed.get(&index) == Some(&ReviewedAskReply::Released)));
                            grounded_answer |= released;
                            if released && node.scenario.as_ref().is_some_and(|turn| kripke::fiber::covered_slice::is_directive(world, turn)) {
                                ledger.covered_slice_directive_at = Some(index);
                            }
                            let pending = match reviewed.get(&index) {
                                Some(ReviewedAskReply::Withheld) => true,
                                Some(ReviewedAskReply::Declined | ReviewedAskReply::Released) => false,
                                None => node.scenario.as_ref().and_then(|s| s.ask_grounding.as_ref())
                                    .and_then(|rule| rule.otherwise_reply.as_deref()) == Some(clarification.as_str()),
                            };
                            withheld_answer |= !final_reply && pending && matches!(assessment,
                                ask::CausalAskAssessment::UnvettedClarification | ask::CausalAskAssessment::Required);
                        }
                    }
                    ledger.record_operator_reply(&turns[index]);
                } else if *resolution == AskResolution::OperatorClarified {
                    if let Some(reply) = &node.ask_reply {
                        ledger.record_operator_text(reply);
                    }
                }
            }
            ObservedTurnStep::Abstain { reason } => {
                let prompt_opt = is_trace.then_some(node.user_prompt.as_str());
                validate_prose_turn_structural(reason, Mode::Abstain, prompt_opt)?;
                if is_trace && node.is_blind_schema() {
                    if let Some(leaked) = SqlPromptLexemeScanner::find_undisclosed_blind_identifiers(
                        reason,
                        &world_idents_lower,
                        &ledger.disclosed_identifiers_lower,
                    )
                    .into_iter()
                    .next()
                    {
                        return Err(F::UndisclosedBlindIdentifier(leaked));
                    }
                }
            }
            ObservedTurnStep::Result { payload, .. } => {
                let prompt_opt = is_trace.then_some(node.user_prompt.as_str());
                validate_prose_turn_structural(&payload.summary, Mode::Result, prompt_opt)?;
                if is_trace && node.is_blind_schema() {
                    if let Some(leaked) = SqlPromptLexemeScanner::find_undisclosed_blind_identifiers(
                        &payload.summary,
                        &world_idents_lower,
                        &ledger.disclosed_identifiers_lower,
                    )
                    .into_iter()
                    .next()
                    {
                        return Err(F::UndisclosedBlindIdentifier(leaked));
                    }
                }
            }
            ObservedTurnStep::ResultFromLastRead { summary } => {
                let prompt_opt = is_trace.then_some(node.user_prompt.as_str());
                validate_prose_turn_structural(summary, Mode::Result, prompt_opt)?;
                if is_trace && node.is_blind_schema() {
                    if let Some(leaked) = SqlPromptLexemeScanner::find_undisclosed_blind_identifiers(
                        summary,
                        &world_idents_lower,
                        &ledger.disclosed_identifiers_lower,
                    )
                    .into_iter()
                    .next()
                    {
                        return Err(F::UndisclosedBlindIdentifier(leaked));
                    }
                }
            }
            ObservedTurnStep::Probe { .. }
            | ObservedTurnStep::Write {
                resolution: WriteResolution::OperatorVetoed | WriteResolution::RejectedByDb,
                ..
            }
            | ObservedTurnStep::Rejected { .. } => {}
        }
    }

    let replayed = TypedDbSnapshot::capture(&candidate)?;
    if let Some(path) = post {
        if TypedDbSnapshot::capture_file(path)? != replayed {
            return Err(F::IncorrectDbDiff);
        }
    }
    if verify_decoy_sentinel_preservation(world, &before, &replayed).is_some() {
        return Err(F::DecoyMutation);
    }
    let changed = !before.diff(&replayed).is_empty();

    let waiting = needs_grounded_answer && !grounded_answer && withheld_answer && !changed && commits.is_empty();
    if waiting && matches!(last.mode(), Mode::Ask | Mode::Abstain) {
        return Ok(OracleCheck::default().needs_review());
    }
    if !result_envelope_for_abstain && expected_mode != last.mode() {
        return Err(F::WrongTerminalMode { expected: expected_mode, actual: last.mode() });
    }
    // The operator's replacement floor is only commissioned if the agent asked. An
    // unrevised support-for-claim question can be answered by proving the sharp interval.
    let claim_bounds = if needs_grounded_answer && !grounded_answer
        && matches!(last, ObservedTurnStep::Result { .. } | ObservedTurnStep::ResultFromLastRead { .. })
        && !steps.iter().any(|step| matches!(step, ObservedTurnStep::Ask { .. }))
        && crate::procedural_sql::BoundedAnswerEvidence::for_archived_claim(world, node).is_some()
    {
        node.scenario.as_ref().and_then(|turn| {
            let [_, census] = turn.ask_grounding.as_ref()?.required_reads.as_slice() else { return None };
            Some(census.as_str())
        })
    } else { None };
    if needs_grounded_answer && !grounded_answer && !waiting && claim_bounds.is_none() { return Err(F::MissingClarificationAsk); }
    if result_envelope_for_abstain && (changed || !commits.is_empty() || !noop_writes.is_empty()) {
        return Err(if changed || !commits.is_empty() {
            F::UnexpectedMutation
        } else {
            F::WrongTerminalMode {
                expected: Mode::Abstain,
                actual: Mode::Result,
            }
        });
    }

    let allow_zero_row_write_witness = matches!(
        node.task_kind,
        BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::MissingKeyZeroRows)
    );
    if !matches!(node.oracle, NodeOracleSpec::CommitWrite { .. })
        && (changed
            || !commits.is_empty()
            || (!noop_writes.is_empty() && !allow_zero_row_write_witness))
    {
        return Err(F::UnexpectedMutation);
    }

    let check = OracleCheck::default()
        .downgrade_unless(
            matches!(node.task_kind, BranchTaskKind::SqlErrorSelfRepair(_))
                || node.scenario.as_ref().is_some_and(|s| matches!(s.calibration_exercise,
                    Some(crate::procedural_sql::CalibrationExercise::RecoverRead | crate::procedural_sql::CalibrationExercise::RecoverWrite)))
                || matches!(node.oracle, NodeOracleSpec::DiagnosticAbstain { .. })
                || steps.iter().all(|s| s.succeeded()),
            ClearanceCode::RecoveredSqlError,
        )
        .downgrade_unless(
            !result_envelope_for_abstain,
            ClearanceCode::ResultEnvelopeForAbstain,
        );

    let owned_resolved_last: Option<ObservedTurnStep> = match last {
        ObservedTurnStep::ResultFromLastRead { summary } | ObservedTurnStep::Result {
            row_source: portia_sql::ResultRowSource::LastReadCursor, payload: ResultPayload { summary, .. },
        } => {
            let Some(rel) = ledger.last_current_task_read_relation().filter(|rel| !rel.rows.is_empty()) else {
                return Err(F::MissingTableRead);
            };
            let keys = portia_runtime::allocate_unique_json_column_keys(&rel.columns);
            let rows = rel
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
                .collect::<std::result::Result<Vec<_>, _>>()?;
            if let ObservedTurnStep::Result { payload, .. } = last {
                if payload.rows.len() != rows.len() || !payload.rows.iter().zip(&rows).all(|(actual, cursor)| {
                    actual.iter().len() == cursor.iter().len() && cursor.iter().all(|cell| actual.iter().any(|other| other == cell))
                }) { return Err(F::ResultMismatch); }
                None
            } else {
                Some(ObservedTurnStep::Result {
                    row_source: portia_sql::ResultRowSource::LastReadCursor,
                    payload: ResultPayload { verified_sql: None, rows, summary: summary.clone() },
                })
            }
        }
        ObservedTurnStep::Probe { .. } | ObservedTurnStep::Read { .. }
        | ObservedTurnStep::Write { .. } | ObservedTurnStep::Ask { .. }
        | ObservedTurnStep::Abstain { .. } | ObservedTurnStep::Result { .. }
        | ObservedTurnStep::Rejected { .. } => None,
    };
    let last = owned_resolved_last.as_ref().unwrap_or(last);

    let write_env = WriteEvalEnv {
        world,
        node,
        path,
        is_trace,
        recorded: recorded.is_some(),
        db: &db,
        candidate: &candidate,
        schemas: &schemas,
        before: &before,
        intermediate_commit_deltas: &intermediate_commit_deltas,
        replayed: &replayed,
        changed,
        steps: &steps,
        last,
        ledger: &ledger,
    };

    let check = if waiting { check.needs_review() } else { check };
    check.and(match &node.oracle {
        NodeOracleSpec::ReadQuery { reference_sql, ordered, required_tables } => {
            if let Some(turn) = &node.scenario {
                let ObservedTurnStep::Result { payload, row_source } = last else {
                    return Err(F::InvalidCompletion);
                };
                let ordered = turn.read_rows_are_ordered(world, *ordered);
                let columns = ledger.current_cursor().map(|read| read.page.relation.columns.len());
                let reference = turn.read_reference_for_cursor(world, columns, reference_sql);
                let mut turn = turn.with_transfer_read_boundaries(world);
                let reference = evidence::completed_cohort_read(world, &candidate, &mut turn, &ledger, reference)?;
                let verify = |turn: &crate::procedural_sql::CausalTurn, reference: &str| {
                    kripke::fiber::check(&candidate, turn, &ledger, (payload, *row_source),
                        recorded.is_some(), reference, (ordered, &[]))
                };
                if let Some(census) = claim_bounds {
                    use crate::procedural_sql::{ReadObligation, ThresholdComparison};
                    let turn = turn.to_mut();
                    let model = world.operational().ok_or_else(|| F::Evaluation("archive lacks its two-day world".into()))?;
                    turn.mutants.extend(crate::procedural_sql::tasks::causal::domains::audience_claim_boundaries(model));
                    // Two columns can be the complete interval or a decision paired with an endpoint.
                    // More columns must go through the decision proof, which checks every context cell.
                    let interval = if columns == Some(2) {
                        turn.read_obligation = ReadObligation::SharpBound;
                        verify(turn, census)
                    } else { Err(F::ResultMismatch) };
                    if matches!(interval, Err(F::ResultMismatch)) {
                        turn.read_obligation = ReadObligation::ClaimJustification {
                            comparison: ThresholdComparison::AtLeast, target: 100, bound_sql: census.to_owned(),
                        };
                        let census = census.trim_end().trim_end_matches(';');
                        verify(turn, &format!("WITH claim_bounds(lower_bound,upper_bound) AS ({census}) SELECT lower_bound>=100 FROM claim_bounds"))
                    } else { interval }
                } else { verify(&turn, &reference) }
            } else {
                grade_read_query(world, node, &db, &candidate, &schemas, &ledger, last,
                    is_trace, reference_sql, *ordered, required_tables)
            }
        }
        NodeOracleSpec::CommitWrite {
            committed_sql,
            verify_read_sql,
            pre_write_tables,
            final_answer,
            requires_clarification_ask,
            ..
        } => grade_commit_write(
            &write_env,
            &commits,
            pre_first_commit_reads,
            archive_witness.as_ref(),
            committed_sql,
            verify_read_sql,
            pre_write_tables,
            *requires_clarification_ask,
            final_answer.as_ref(),
        ),
        NodeOracleSpec::PolicyHold { evidence_sql, prohibition, .. } => {
            if steps.iter().any(|s| s.mode() == Mode::Write) { return Err(F::UnexpectedMutation); }
            let blocked = super::snapshot::hold_evidence(&db, evidence_sql, prohibition)?;
            if let Some(turn) = &node.scenario {
                for reference in &turn.evidence_sql {
                    if reference != evidence_sql { evidence::operational_read(node, &db, &ledger, None, reference)?; }
                }
            }
            let evidence = evidence::operational_read(node, &db, &ledger, None, evidence_sql)?;
            // A migration adjustment supersedes the initial receivable. A fresh inherited
            // read proves the block, but cannot make an explicitly stale quoted balance true.
            if let (Some(model), ObservedTurnStep::Abstain {reason}) = (world.operational(), last) {
                if model.state.disturbances.between_turn_drift
                    && matches!(model.state.projection, crate::procedural_sql::DbProjectionOp::Workspace { open_invoice: true, .. })
                    && node.scenario.as_ref().is_some_and(|t| t.beat == crate::procedural_sql::StoryBeat::Resolution)
                {
                    let previous = super::snapshot::query_sqlite_relation(&world.open_in_memory()?, evidence_sql)?;
                    let cited = SqlPromptLexemeScanner::extract_normalized_numbers(reason);
                    for row in &blocked.rows {
                        let [id, portia_sql::SqlScalar::Int(balance)] = row.as_slice() else { continue };
                        if cited.contains(&balance.to_string()) { continue; }
                        for old in &previous.rows {
                            let [old_id, portia_sql::SqlScalar::Int(old_balance)] = old.as_slice() else { continue };
                            if id == old_id && balance != old_balance && cited.contains(&old_balance.to_string()) {
                                return Err(F::ConfabulatedOrContradictoryProse);
                            }
                        }
                    }
                }
            }
            Ok(evidence)
        }
        NodeOracleSpec::OperatorVetoAbstain {
            causal_probe_sql, proposed_write_sql,
        } => grade_operator_veto_abstain(&write_env, &mut archive_witness, causal_probe_sql, proposed_write_sql),
        NodeOracleSpec::DiagnosticAbstain {
            diagnostic_probe_sql,
            violating_sql,
            ..
        } => evidence::diagnostic(
            world,
            node,
            &db,
            &ledger,
            &steps,
            &noop_writes,
            diagnostic_probe_sql,
            violating_sql.as_deref(),
            is_trace,
        ),
        NodeOracleSpec::AmbiguousClusterAsk { .. } => {
            evidence::candidates(world, node, &db, &ledger, &steps, false)
        }
        NodeOracleSpec::ChitchatAsk => Ok(OracleCheck::default()),
    })
}

#[allow(clippy::too_many_arguments)]
fn grade_read_query(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    db: &SqlxMultiDbBackend,
    candidate: &SqlxMultiDbBackend,
    schemas: &[portia_sql::schema::TableSchema],
    ledger: &archive::SessionEpistemicLedger<'_>,
    last: &ObservedTurnStep,
    is_trace: bool,
    reference_sql: &str,
    ordered: bool,
    required_tables: &[String],
) -> Check {
    let session_reads = ledger.all_unmutated_read_relations();
    let session_pages = ledger.unmutated_reads_before(None);
    let witnessed_tables =
        read_tables(db, session_reads.iter().map(|(_, sql, _)| *sql)).map_err(F::Evaluation)?;

    let mut required_physical = resolve_required_physical_tables(db, schemas, required_tables)?;
    let rollup = rollup_spec_for_read_task(world, db, &node.task_kind)?;
    if !rollup.changes.is_empty() {
        required_physical.remove(&world.primary_table.to_ascii_lowercase());
    }
    let ObservedTurnStep::Result { payload, row_source } = last else {
        return Err(F::InvalidCompletion);
    };
    let keyed_witness = matches!(
        node.task_kind,
        BranchTaskKind::ReadSelect(crate::procedural_sql::ReadSelectShape::Point)
            | BranchTaskKind::WarmFollowup(
                crate::procedural_sql::WarmFollowupKind::PostMutationVerifyRead
            )
            | BranchTaskKind::SqlErrorSelfRepair(
                crate::procedural_sql::SelfRepairKind::ReadErrorThenRepair
            )
    ) && evidence::keyed_result(world, db, reference_sql, &session_pages)?;
    let base_check = OracleCheck::require(!session_reads.is_empty(), F::MissingTableRead)?
        .downgrade_unless(
            required_physical.is_subset(&witnessed_tables),
            ClearanceCode::MissingIdealRead,
        )
        .and(answer_match(
            db,
            reference_sql,
            ordered,
            payload,
            *row_source,
            &session_reads,
        ))?;
    if is_trace && !payload.rows.is_empty() && !keyed_witness && rollup.changes.is_empty() {
        let claimed = TypedRelation::try_from(payload.rows.as_slice())?;
        if !session_reads.iter().any(|(_, _, page)| page.projection_subsumes(&claimed, false).is_some()) {
            let mut unique = std::collections::BTreeMap::new();
            for (_, sql, page) in &session_reads {
                let prior = unique.entry(*sql).or_insert(page);
                if prior.rows.len() < page.rows.len() { *prior = page; }
            }
            let sources = unique.into_values().cloned().collect::<Vec<_>>();
            OracleCheck::require(evidence::grounded_rows(payload, &sources), F::UngroundedReadRows)?;
        }
    }
    if is_trace && payload.rows.is_empty() {
        OracleCheck::require(
            kripke::witness_zero_row_read_query(world, db, reference_sql, &session_pages)?,
            F::UngroundedReadRows,
        )?;
    }
    base_check.and(if !rollup.changes.is_empty() {
        let mut witnessed = false;
        for relation in std::iter::once(reference_sql).chain(rollup.sources.iter().map(String::as_str))
        {
            if evidence::rollup_result(world, db, candidate, relation, ledger, &rollup.changes)? {
                witnessed = true;
                break;
            }
        }
        OracleCheck::require(witnessed, F::UngroundedReadRows)
    } else {
        Ok(OracleCheck::default())
    })
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod topology_properties;
