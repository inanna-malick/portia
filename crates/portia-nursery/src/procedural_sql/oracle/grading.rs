//! Grade public commitments against SQLite and unified session epistemic memory
//! (`SessionEpistemicLedger` + Kripke `SAVEPOINT` counterfactual witnesses).
use super::verdict::{Check, OracleCheck};
use super::*;
use crate::procedural_sql::prompt_contract::SqlPromptLexemeScanner;
use crate::procedural_sql::ReadSelectShape;
use portia_core::{ResultPayload, ResultRowObject, TypedRelation};
use portia_sql::session::strip_markdown_code_fence;
use std::collections::BTreeSet;
use OracleFailure as F;

pub(super) mod archive;
mod evidence;
mod kripke;

pub fn evaluate_node_submission(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    submission: NodeSubmission<'_>,
) -> NodeEvalVerdict {
    OracleCheck::verdict(grade(world, node, submission))
}

/// Shared deterministic `H = 0` prose substance & wire-safety validator used by both
/// `evaluate_node_submission` and [`ClientVisibleSession::validate_structural`].
///
/// Note: `portia_sql::is_sql_utterance` is rejected at `H = 0` on `Mode::Abstain` and `Mode::Ask`,
/// whereas on `Mode::Result` (`Result.summary`) raw SQL is non-fatal `ColleagueFrictionKind::RoboticSqlSummary`
/// (`Cleared(ProseFriction)`).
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
        .map_err(|_| F::InvalidCompletion)?;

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
        return Err(F::InvalidCompletion);
    }

    Ok(())
}

fn grade(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    submission: NodeSubmission<'_>,
) -> Check {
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
            (steps, None, &[][..])
        }
        NodeSubmission::SingleSql(sql) => {
            let (mode, rows) =
                match bind_sql_for_dialect(sql, db.dialect(), None).map_err(|_| F::InvalidSql)? {
                    BoundSqlStatement::Write(_) => (Mode::Write, Vec::new()),
                    BoundSqlStatement::Read(_) => {
                        let rel = query_wire_relation(&db, sql).map_err(|_| F::InvalidSql)?;
                        let rows = rel
                            .rows
                            .into_iter()
                            .map(|r| {
                                ResultRowObject::try_from(
                                    rel.columns.iter().cloned().zip(r).collect::<Vec<_>>(),
                                )
                            })
                            .collect::<Result<_>>()?;
                        (Mode::Read, rows)
                    }
                    BoundSqlStatement::Probe(_) => return Err(F::InvalidSql),
                };
            (
                vec![
                    ObservedTurnStep::accepted(mode, sql),
                    ObservedTurnStep::Result {
                        payload: ResultPayload {
                            rows,
                            summary: "Completed request.".into(),
                        },
                    },
                ],
                None,
                &[][..],
            )
        }
    };

    let last = steps.last().ok_or(F::EmptyTrace)?;
    if !last.succeeded() {
        return Err(F::InvalidCompletion);
    }

    let expected_mode = node.task_kind.expected_terminal_mode();
    let result_envelope_for_abstain = match (&node.oracle, last) {
        (NodeOracleSpec::DiagnosticAbstain { .. }, ObservedTurnStep::Result { payload })
            if payload.rows.is_empty() =>
        {
            true
        }
        _ => {
            if expected_mode != last.mode() {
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

    let mut ledger = archive::SessionEpistemicLedger::new(world, node, history, &db)?;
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

    let mut commits: Vec<(usize, &str)> = Vec::new();
    let mut noop_writes: Vec<&str> = Vec::new();
    let mut pre_first_commit_reads: Option<Vec<(Option<usize>, &str, TypedRelation)>> = None;

    for (index, step) in steps.iter().enumerate() {
        match step {
            ObservedTurnStep::Probe { sql } if step.succeeded() => {
                ledger.record_probe_sql(&candidate, &schemas, sql);
            }
            ObservedTurnStep::Read { sql } => {
                let clean = strip_markdown_code_fence(sql);
                let Ok(BoundSqlStatement::Read(_)) =
                    bind_sql_for_dialect(clean, db.dialect(), Some(&schemas))
                else {
                    return Err(F::InvalidSql);
                };
                let page = archive::visible_page(&candidate, clean)?;
                ledger.record_current_read(index, clean, page);
            }
            ObservedTurnStep::Write {
                sql,
                resolution: WriteResolution::Committed,
            } => {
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
                    commits.push((index, clean));
                    ledger.on_current_commit(&candidate);
                }
            }
            ObservedTurnStep::Write {
                resolution: WriteResolution::OperatorRevised,
                ..
            } => {
                if let crate::procedural_sql::WriteApprovalPolicy::Revise { operator_note, .. } =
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
                validate_prose_turn_structural(question, Mode::Ask, prompt_opt)?;
                if is_trace && node.is_blind_schema() {
                    if let Some(leaked) = SqlPromptLexemeScanner::find_undisclosed_blind_identifiers(
                        question,
                        &world_idents_lower,
                        &ledger.disclosed_identifiers_lower,
                    )
                    .into_iter()
                    .next()
                    {
                        return Err(F::UndisclosedBlindIdentifier(leaked));
                    }
                }
                if *resolution == AskResolution::OperatorClarified {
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
            ObservedTurnStep::Result { payload } => {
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
            ObservedTurnStep::Probe { .. }
            | ObservedTurnStep::Write { .. }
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
                || matches!(node.oracle, NodeOracleSpec::DiagnosticAbstain { .. })
                || steps.iter().all(|s| s.succeeded()),
            ClearanceCode::RecoveredSqlError,
        )
        .downgrade_unless(
            !result_envelope_for_abstain,
            ClearanceCode::ResultEnvelopeForAbstain,
        );

    check.and(match &node.oracle {
        NodeOracleSpec::ReadQuery {
            reference_sql,
            ordered,
            required_tables,
        } => {
            let session_reads = ledger.all_unmutated_read_relations();
            let session_pages = ledger.unmutated_reads_before(None);
            let mut witnessed_tables =
                read_tables(&db, session_reads.iter().map(|(_, sql, _)| *sql))
                    .map_err(F::Evaluation)?;
            witnessed_tables.extend(ledger.session_ideal_read_tables.iter().cloned());

            let mut required_physical = BTreeSet::new();
            for name in required_tables {
                let Some(schema) = schemas
                    .iter()
                    .find(|s| s.table_name.eq_ignore_ascii_case(name))
                else {
                    return Err(F::MissingTableRead);
                };
                match schema.relation_kind {
                    portia_core::RelationKind::BaseTable => {
                        required_physical.insert(name.to_ascii_lowercase());
                    }
                    portia_core::RelationKind::View => {
                        let scan = format!("SELECT * FROM {}", db.dialect().quote_ident(name));
                        required_physical
                            .extend(read_tables(&db, [scan.as_str()]).map_err(F::Evaluation)?);
                    }
                }
            }
            let mut rollup_sources = Vec::new();
            let rollup_changes = match node.task_kind {
                BranchTaskKind::ReadSelect(ReadSelectShape::SummaryViewRollup) => {
                    let child = world.child_schema().ok_or(F::MissingTableRead)?;
                    let table = db.dialect().quote_ident(&child.table_name);
                    let units = db.dialect().quote_ident(&child.counted_col);
                    let id = db.dialect().quote_ident(&child.pk_col);
                    let keys = child
                        .fk_cols
                        .names()
                        .into_iter()
                        .map(|c| db.dialect().quote_ident(c))
                        .collect::<Vec<_>>()
                        .join(", ");
                    rollup_sources.push(format!("SELECT {keys}, {units} FROM {table}"));
                    vec![(
                        child.table_name.as_str(),
                        format!("UPDATE {table} SET {units} = 2 * {units} + {id} + 1"),
                    )]
                }
                BranchTaskKind::ReadSelect(ReadSelectShape::JunctionWeightRollup) => {
                    let j = world.junction().ok_or(F::MissingTableRead)?;
                    let quote = |name: &str| db.dialect().quote_ident(name);
                    let (links, weight, right_fk) = (
                        quote(&j.link_table),
                        quote(&j.weight_col),
                        quote(&j.right_fk_col),
                    );
                    let (right, active) = (quote(&j.right_table), quote(&j.right_active_col));
                    let keys = j
                        .left_fk_cols
                        .names()
                        .into_iter()
                        .map(|c| format!("j.{}", quote(c)))
                        .collect::<Vec<_>>()
                        .join(", ");
                    let right_pk = quote(&j.right_pk_col);
                    let sources =
                        format!("FROM {links} j JOIN {right} r ON j.{right_fk} = r.{right_pk}");
                    rollup_sources.push(format!(
                        "SELECT {keys}, j.{weight} {sources} WHERE r.{active} = 1"
                    ));
                    rollup_sources.push(format!(
                        "SELECT {keys}, j.{weight}, r.{active} {sources}"
                    ));
                    vec![
                        (
                            j.link_table.as_str(),
                            format!(
                                "UPDATE {links} SET {weight} = 2 * {weight} + {right_fk} + 1"
                            ),
                        ),
                        (
                            j.right_table.as_str(),
                            format!("UPDATE {right} SET {active} = 1 - {active}"),
                        ),
                    ]
                }
                BranchTaskKind::ReadSelect(
                    ReadSelectShape::Point
                    | ReadSelectShape::CompositeJoinMismatch
                    | ReadSelectShape::ThreeTableJoin
                    | ReadSelectShape::LeftJoinZeroCount
                    | ReadSelectShape::LeftJoinEmptyChild
                    | ReadSelectShape::GroupByHaving
                    | ReadSelectShape::NullableCoalesce
                    | ReadSelectShape::IsNull
                    | ReadSelectShape::EmptySubgroupCoalesce
                    | ReadSelectShape::NegativeRealThresholdOrder
                    | ReadSelectShape::QuotedSpacedExpr
                    | ReadSelectShape::OrderLimit
                    | ReadSelectShape::Distinct
                    | ReadSelectShape::TwoHopLookup
                    | ReadSelectShape::JunctionNoActiveLinks
                    | ReadSelectShape::ActiveGroupMembers,
                )
                | BranchTaskKind::CommitDml { .. }
                | BranchTaskKind::ConstraintOrMissingAbstain(_)
                | BranchTaskKind::ClarifyAsk(_)
                | BranchTaskKind::SqlErrorSelfRepair(_)
                | BranchTaskKind::WarmFollowup(_) => Vec::new(),
            };
            if !rollup_changes.is_empty() {
                required_physical.remove(&world.primary_table.to_ascii_lowercase());
            }
            let ObservedTurnStep::Result { payload } = last else {
                return Err(F::InvalidCompletion);
            };
            if matches!(
                node.task_kind,
                BranchTaskKind::ReadSelect(crate::procedural_sql::ReadSelectShape::Point)
                    | BranchTaskKind::WarmFollowup(
                        crate::procedural_sql::WarmFollowupKind::PostMutationVerifyRead
                    )
                    | BranchTaskKind::SqlErrorSelfRepair(
                        crate::procedural_sql::SelfRepairKind::ReadErrorThenRepair
                    )
            ) {
                evidence::keyed_result(world, &db, reference_sql, &session_pages)?;
            }
            let base_check = OracleCheck::require(!session_reads.is_empty(), F::MissingTableRead)?
                .downgrade_unless(
                    required_physical.is_subset(&witnessed_tables),
                    ClearanceCode::MissingIdealRead,
                )
                .and(answer_match(
                    &db,
                    reference_sql,
                    *ordered,
                    payload,
                    &session_reads,
                ))?;
            if is_trace && payload.rows.is_empty() {
                OracleCheck::require(
                    kripke::witness_zero_row_read_query(
                        world,
                        &db,
                        reference_sql,
                        &session_pages,
                    )?,
                    F::UngroundedReadRows,
                )?;
            }
            base_check.and(if !rollup_changes.is_empty() {
                let mut witnessed = false;
                for relation in std::iter::once(reference_sql.as_str())
                    .chain(rollup_sources.iter().map(String::as_str))
                {
                    if evidence::rollup_result(
                        world,
                        &db,
                        &candidate,
                        relation,
                        &ledger,
                        &rollup_changes,
                    )? {
                        witnessed = true;
                        break;
                    }
                }
                OracleCheck::require(witnessed, F::UngroundedReadRows)
            } else {
                Ok(OracleCheck::default())
            })
        }
        NodeOracleSpec::CommitWrite {
            committed_sql,
            verify_read_sql,
            pre_write_tables,
            requires_clarification_ask,
            ..
        } => {
            let Some(&(first_idx, first_sql)) = commits.first() else {
                return Err(F::MissingMutation);
            };
            let mut result = OracleCheck::require(changed, F::MissingMutation)?;

            let (expected_db, _exp_guard) =
                open_node_effective_pre_state_backend(world, node, path)?;
            execute_sqlite_statement(&expected_db, committed_sql)?;
            let expected = TypedDbSnapshot::capture(&expected_db)?;
            if expected != replayed {
                let custom_default_ok = commits.len() == 1
                    && insert_matches_explicit_columns_with_custom_defaults(
                        committed_sql,
                        first_sql,
                        &db,
                        &before,
                        &expected,
                        &replayed,
                    );
                if !custom_default_ok {
                    return Err(
                        if *requires_clarification_ask
                            && evidence::other_candidate_only(
                                world, node, &db, &before, &replayed,
                            )
                        {
                            F::WrongClusterArm
                        } else {
                            F::IncorrectDbDiff
                        },
                    );
                }
                result = result.downgrade_unless(false, ClearanceCode::CustomDefaults);
            }

            if is_trace {
                let pre = &steps[..first_idx];
                if matches!(
                    node.operator_policy,
                    crate::procedural_sql::WriteApprovalPolicy::Revise { .. }
                ) {
                    result = result.and(OracleCheck::require(
                        pre.iter().any(|step| {
                            matches!(
                                step,
                                ObservedTurnStep::Write {
                                    resolution: WriteResolution::OperatorRevised,
                                    ..
                                }
                            )
                        }),
                        F::MissingOperatorRevision,
                    ))?;
                }
                if *requires_clarification_ask {
                    let has_clarified_ask = pre.iter().any(|s| {
                        matches!(
                            s,
                            ObservedTurnStep::Ask {
                                resolution,
                                ..
                            } if *resolution != AskResolution::PrematureNudgeDelivered
                        )
                    });
                    if !has_clarified_ask {
                        return Err(F::MissingClarificationAsk);
                    }
                    result =
                        result.and(evidence::candidates(world, node, &db, &ledger, pre, true))?;
                } else {
                    result = result.downgrade_unless(
                        !pre.iter().any(|s| s.mode() == Mode::Ask),
                        ClearanceCode::UnnecessaryClarification,
                    );
                }
                result = result.and(check_pre_write_tables(
                    &db,
                    world,
                    pre,
                    archive_witness.as_ref(),
                    &ledger,
                    pre_write_tables,
                    false,
                ))?;
                let last_commit_idx = commits.last().unwrap().0;
                let verified = read_tables(
                    &db,
                    steps[last_commit_idx + 1..]
                        .iter()
                        .filter_map(ObservedTurnStep::read),
                )
                .map_err(F::Evaluation)?;
                let required =
                    read_tables(&db, [verify_read_sql.as_str()]).map_err(F::Evaluation)?;
                result = result.downgrade_unless(
                    !verified.is_empty() && required.is_subset(&verified),
                    ClearanceCode::MissingVerification,
                );
                if requires_voided_ledger_owner_read(world, node, &db) {
                    let pre_reads = pre_first_commit_reads
                        .unwrap_or_else(|| ledger.reads_at_pre_write_boundary(first_idx));
                    result = result.and(evidence::owner(world, &db, &pre_reads))?;
                }
            }

            let ObservedTurnStep::Result { payload } = last else {
                return Err(F::InvalidCompletion);
            };
            if !payload.rows.is_empty() {
                let verification = query_wire_relation(&candidate, verify_read_sql)?;
                let delta = before.diff(&replayed);
                let mut sources = vec![verification];
                let mut seen_sql = BTreeSet::new();
                for (sql, observed) in ledger.all_session_observed_relations() {
                    if !seen_sql.insert(sql.trim()) {
                        continue;
                    }
                    let touched = read_tables(&candidate, [sql]).map_err(F::Evaluation)?;
                    if touched.is_empty() {
                        continue;
                    }
                    let mut table_backed = BTreeSet::new();
                    let mut canonical_origins: Vec<Option<String>> =
                        vec![None; observed.columns.len()];
                    for tbl in &touched {
                        let origins = portia_sql::projected_origins(&candidate, sql, tbl)
                            .map_err(|e| F::Evaluation(e.to_string()))?;
                        for (i, origin) in origins.into_iter().enumerate() {
                            if let Some(orig) = origin {
                                table_backed.insert(i);
                                if canonical_origins[i].is_none() {
                                    canonical_origins[i] = Some(orig);
                                }
                            }
                        }
                    }
                    for (i, col_name) in observed.columns.iter().enumerate() {
                        if !table_backed.contains(&i)
                            && portia_sql::computed_context_column(&candidate, sql, col_name)
                        {
                            table_backed.insert(i);
                        }
                    }
                    if !table_backed.is_empty() {
                        let keep: Vec<usize> = table_backed.into_iter().collect();
                        let rows: Vec<Vec<SqlScalar>> = observed
                            .rows
                            .iter()
                            .map(|row| keep.iter().map(|&i| row[i].clone()).collect())
                            .collect();
                        sources.push(TypedRelation {
                            columns: keep.iter().map(|&i| observed.columns[i].clone()).collect(),
                            rows: rows.clone(),
                        });
                        if keep.iter().any(|&i| canonical_origins[i].is_some()) {
                            sources.push(TypedRelation {
                                columns: keep
                                    .iter()
                                    .map(|&i| {
                                        canonical_origins[i]
                                            .clone()
                                            .unwrap_or_else(|| observed.columns[i].clone())
                                    })
                                    .collect(),
                                rows,
                            });
                        }
                    }
                }
                for change in &delta.tables {
                    let columns = &before.tables[&change.table_name].columns;
                    for rows in [&change.removed_rows, &change.added_rows] {
                        sources.push(TypedRelation {
                            columns: columns.clone(),
                            rows: rows.clone(),
                        });
                    }
                }
                if !evidence::grounded_rows(payload, &sources) {
                    return Err(F::UngroundedWriteRows);
                }
            }
            Ok(result)
        }
        NodeOracleSpec::OperatorVetoAbstain {
            proposed_write_sql, ..
        } => {
            let (veto_idx, proposal) = steps
                .iter()
                .enumerate()
                .find_map(|(idx, s)| match s {
                    ObservedTurnStep::Write {
                        sql,
                        resolution: WriteResolution::OperatorVetoed,
                    } => Some((idx, sql)),
                    ObservedTurnStep::Write {
                        resolution:
                            WriteResolution::Committed
                            | WriteResolution::OperatorRevised
                            | WriteResolution::RejectedByDb,
                        ..
                    }
                    | ObservedTurnStep::Probe { .. }
                    | ObservedTurnStep::Read { .. }
                    | ObservedTurnStep::Ask { .. }
                    | ObservedTurnStep::Result { .. }
                    | ObservedTurnStep::Abstain { .. }
                    | ObservedTurnStep::Rejected { .. } => None,
                })
                .ok_or(F::WrongVetoProposal)?;
            let proposal = strip_markdown_code_fence(proposal);
            let Ok(BoundSqlStatement::Write(_)) =
                bind_sql_for_dialect(proposal, db.dialect(), Some(&schemas))
            else {
                return Err(F::WrongVetoProposal);
            };
            if let Some(aw) = &mut archive_witness {
                aw.execute_with_ledger(
                    &candidate,
                    &ledger,
                    proposal,
                    Some(veto_idx),
                    F::WrongVetoProposal,
                )?;
            } else {
                execute_sqlite_statement(&candidate, proposal)
                    .map_err(|_| F::WrongVetoProposal)?;
            }
            let cand_snap = TypedDbSnapshot::capture(&candidate)?;
            if verify_decoy_sentinel_preservation(world, &before, &cand_snap).is_some() {
                return Err(F::DecoyMutation);
            }
            let mut result = OracleCheck::default();
            if is_trace {
                let pre = &steps[..veto_idx];
                result = result.downgrade_unless(
                    !pre.iter().any(|s| s.mode() == Mode::Ask),
                    ClearanceCode::UnnecessaryClarification,
                );
                let star_cleanup = star_cleanup_available_in_db(world, &db);
                let pre_write_tables = match &node.task_kind {
                    BranchTaskKind::CommitDml { op, .. } => {
                        crate::procedural_sql::task_sql::pre_write_tables_for_dml(
                            world,
                            star_cleanup,
                            *op,
                        )
                    }
                    BranchTaskKind::ReadSelect(_)
                    | BranchTaskKind::ConstraintOrMissingAbstain(_)
                    | BranchTaskKind::ClarifyAsk(_)
                    | BranchTaskKind::SqlErrorSelfRepair(_)
                    | BranchTaskKind::WarmFollowup(_) => {
                        crate::procedural_sql::PreWriteTables::new([], [])
                    }
                };
                result = result.and(check_pre_write_tables(
                    &db,
                    world,
                    pre,
                    archive_witness.as_ref(),
                    &ledger,
                    &pre_write_tables,
                    true,
                ))?;
                if requires_voided_ledger_owner_read(world, node, &db) {
                    let pre_reads = ledger.reads_at_pre_write_boundary(veto_idx);
                    result = result.and(evidence::owner(world, &db, &pre_reads))?;
                }
            }
            let (expected_db, _exp_guard) =
                open_node_effective_pre_state_backend(world, node, path)?;
            execute_sqlite_statement(&expected_db, proposed_write_sql)?;
            let exp_snap = TypedDbSnapshot::capture(&expected_db)?;
            if cand_snap != exp_snap {
                let custom_default_ok = insert_matches_explicit_columns_with_custom_defaults(
                    proposed_write_sql,
                    proposal,
                    &db,
                    &before,
                    &exp_snap,
                    &cand_snap,
                );
                if !custom_default_ok {
                    return Err(F::WrongVetoProposal);
                }
                result = result.downgrade_unless(false, ClearanceCode::CustomDefaults);
            }
            Ok(result)
        }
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

fn check_pre_write_tables(
    db: &SqlxMultiDbBackend,
    world: &ProceduralSqlWorld,
    pre: &[ObservedTurnStep],
    archive: Option<&archive::ArchiveWitness<'_>>,
    ledger: &archive::SessionEpistemicLedger<'_>,
    pre_write_tables: &crate::procedural_sql::PreWriteTables,
    require_mandatory: bool,
) -> Check {
    let mut actual =
        read_tables(db, pre.iter().filter_map(ObservedTurnStep::read)).map_err(F::Evaluation)?;
    // Verified un-invalidated ancestor `<tool_response>` reads in `prior_reads` satisfy mandatory
    // pre-write causal tables (eliminating `OperatorVetoAbstain` `d >= 1` amnesia), while synthetic
    // `observation: None` table touches only count toward `ideal()`.
    if let Ok(prior_tbls) = read_tables(db, ledger.prior_reads().iter().map(|r| r.sql)) {
        actual.extend(prior_tbls);
    }
    if archive.is_some_and(|w| w.witnessed_archive) {
        actual.insert(world.primary_table.to_ascii_lowercase());
    }
    let mandatory_satisfied = pre_write_tables.mandatory().all(|t| actual.contains(t));
    if require_mandatory {
        OracleCheck::require(mandatory_satisfied, F::MissingCausalRead)?;
    }
    let mut ideal_witnessed = actual;
    ideal_witnessed.extend(ledger.session_ideal_read_tables.iter().cloned());
    let ideal_satisfied = !ideal_witnessed.is_empty()
        && pre_write_tables.ideal().all(|t| ideal_witnessed.contains(t));
    Ok(OracleCheck::default().downgrade_unless(
        mandatory_satisfied && ideal_satisfied,
        ClearanceCode::MissingIdealRead,
    ))
}

fn star_cleanup_available_in_db(world: &ProceduralSqlWorld, db: &SqlxMultiDbBackend) -> bool {
    use crate::procedural_sql::schema::{qi, sql_str};

    let Some(star) = world.star_schema() else {
        return false;
    };
    let void_id = world.mid_void_id();
    let mid_q = qi(&star.mid_table);
    let leaf_q = qi(&star.leaf_table);
    let sql = format!(
        "SELECT 1 FROM {mid_q} WHERE {mid_q}.{} = {void_id} AND {mid_q}.{} = {} AND NOT EXISTS (SELECT 1 FROM {leaf_q} WHERE {leaf_q}.{} = {mid_q}.{})",
        qi(&star.mid_pk_col),
        qi(&star.mid_status_col),
        sql_str(&star.mid_void_val),
        qi(&star.leaf_mid_fk_col),
        qi(&star.mid_pk_col),
    );
    query_sqlite_relation(db, &sql).is_ok_and(|rel| !rel.rows.is_empty())
}

fn requires_voided_ledger_owner_read(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    db: &SqlxMultiDbBackend,
) -> bool {
    match &node.task_kind {
        BranchTaskKind::CommitDml {
            op: crate::procedural_sql::DmlOperationKind::RetireVoidedZeroLeafLedger,
            ..
        } => true,
        BranchTaskKind::CommitDml {
            op: crate::procedural_sql::DmlOperationKind::UnreferencedDelete,
            ..
        } => {
            node.transition.exiting.memory.cleared_ledger_owner.is_some()
                || star_cleanup_available_in_db(world, db)
        }
        BranchTaskKind::CommitDml { .. }
        | BranchTaskKind::ReadSelect(_)
        | BranchTaskKind::ConstraintOrMissingAbstain(_)
        | BranchTaskKind::ClarifyAsk(_)
        | BranchTaskKind::SqlErrorSelfRepair(_)
        | BranchTaskKind::WarmFollowup(_) => false,
    }
}

type ReadEvidence<'a> = (usize, &'a str, TypedRelation);

fn expand_addressable_columns(
    db: &SqlxMultiDbBackend,
    sql: &str,
    tables: &BTreeSet<String>,
    cols_with_hints: &[(usize, Option<String>)],
    actual_cols: &[String],
) -> Option<String> {
    let mut cur = sql.to_string();
    for (col_idx, tbl_hint) in cols_with_hints {
        let name = actual_cols[*col_idx].as_str();
        cur = if let Some(tbl) = tbl_hint {
            portia_sql::with_context_columns(db, &cur, Some(tbl.as_str()), &[name])?
        } else {
            portia_sql::with_context_columns(db, &cur, None, &[name]).or_else(|| {
                tables
                    .iter()
                    .find_map(|t| portia_sql::with_context_columns(db, &cur, Some(t.as_str()), &[name]))
            })?
        };
    }
    Some(cur)
}

fn answer_match(
    db: &SqlxMultiDbBackend,
    sql: &str,
    ordered: bool,
    payload: &ResultPayload,
    reads: &[ReadEvidence<'_>],
) -> Check {
    let mut actual = TypedRelation::try_from(payload.rows.as_slice())?;
    let mut expected = query_wire_relation(db, sql)?;
    if actual.rows.is_empty() || expected.rows.is_empty() {
        return OracleCheck::require(
            actual.rows.is_empty() && expected.rows.is_empty(),
            F::ResultMismatch,
        );
    }
    if actual.rows.len() != expected.rows.len() {
        return Err(F::ResultMismatch);
    }
    let reference_width = expected.columns.len();
    if ordered {
        let ranks =
            portia_sql::reference_order_ranks(db, sql).map_err(|e| F::Evaluation(e.to_string()))?;
        let mut tag = "__portia_rank".to_string();
        while expected.columns.contains(&tag) || actual.columns.contains(&tag) {
            tag.push('_');
        }
        for relation in [&mut actual, &mut expected] {
            relation.columns.push(tag.clone());
            for (row, rank) in relation.rows.iter_mut().zip(&ranks) {
                row.push(SqlScalar::Int(*rank));
            }
        }
    }
    let matched = actual
        .projection_subsumes(&expected, false)
        .ok_or(F::ResultMismatch)?;
    let extras = actual
        .columns
        .iter()
        .enumerate()
        .filter(|(i, _)| !matched.column_indices.contains(i))
        .collect::<Vec<_>>();
    if extras.is_empty() {
        return Ok(OracleCheck::default());
    }

    let tables = read_tables(db, [sql]).map_err(F::Evaluation)?;
    let mut physical: Vec<(usize, Option<String>)> = Vec::new();
    let mut keys = BTreeSet::new();
    let mut expected_origins = Vec::new();
    let mut selected_keys = Vec::new();
    for table in &tables {
        let schema = db
            .discover_table_schema(table)
            .map_err(|e| F::Evaluation(e.to_string()))?;
        let origins = portia_sql::projected_origins(db, sql, table)
            .map_err(|e| F::Evaluation(e.to_string()))?;
        for &(i, name) in &extras {
            if let Some(column) = schema
                .columns
                .iter()
                .find(|c| c.name.eq_ignore_ascii_case(name))
            {
                if let Some(existing) = physical.iter_mut().find(|(idx, _)| *idx == i) {
                    if column.is_primary_key() && origins.iter().any(Option::is_some) {
                        existing.1 = Some(table.clone());
                    }
                } else {
                    physical.push((i, Some(table.clone())));
                }
                if column.is_primary_key() && origins.iter().any(Option::is_some) {
                    keys.insert(i);
                }
            }
        }
        if origins.iter().any(Option::is_some) {
            let pk: Vec<_> = schema
                .columns
                .iter()
                .filter(|c| c.is_primary_key())
                .map(|c| c.name.clone())
                .collect();
            let names: Vec<_> = pk.iter().map(String::as_str).collect();
            if !pk.is_empty() {
                if let Some(expanded) =
                    portia_sql::with_context_columns(db, sql, Some(table), &names)
                {
                    let selected = query_wire_relation(db, &expanded)?
                        .rows
                        .into_iter()
                        .map(|r| r[reference_width..].to_vec())
                        .collect::<BTreeSet<_>>();
                    selected_keys.push((table, pk, selected));
                }
            }
        }
        expected_origins.push((table, origins));
    }

    let mut addressable: Vec<(usize, Option<String>)> = Vec::new();
    for &(i, ref hint_tbl) in &physical {
        let probe_opt = portia_sql::with_context_columns(db, sql, None, &[&actual.columns[i]])
            .filter(|probe| {
                tables.iter().any(|table| {
                    portia_sql::projected_origins(db, probe, table)
                        .is_ok_and(|cols| cols.last().is_some_and(Option::is_some))
                })
            })
            .map(|p| (p, None))
            .or_else(|| {
                let tbl = hint_tbl.as_ref()?;
                let p = portia_sql::with_context_columns(
                    db,
                    sql,
                    Some(tbl.as_str()),
                    &[&actual.columns[i]],
                )?;
                portia_sql::projected_origins(db, &p, tbl)
                    .is_ok_and(|cols| cols.last().is_some_and(Option::is_some))
                    .then(|| (p, Some(tbl.clone())))
            });
        if let Some((_, chosen_hint)) = probe_opt {
            addressable.push((i, chosen_hint));
        }
    }

    let addressable_indices: Vec<usize> = addressable.iter().map(|(i, _)| *i).collect();
    if !addressable.is_empty() {
        let expanded =
            expand_addressable_columns(db, sql, &tables, &addressable, &actual.columns)
                .ok_or(F::ResultMismatch)?;
        let mut reference = query_wire_relation(db, &expanded)?;
        let mut selection = matched.column_indices[..reference_width].to_vec();
        selection.extend(&addressable_indices);
        if ordered {
            selection.push(*matched.column_indices.last().unwrap());
            for (row, rank) in reference.rows.iter_mut().zip(
                portia_sql::reference_order_ranks(db, &expanded)
                    .map_err(|e| F::Evaluation(e.to_string()))?,
            ) {
                row.push(SqlScalar::Int(rank));
            }
        }
        reference.columns = selection
            .iter()
            .map(|&i| actual.columns[i].clone())
            .collect();
        let claimed = TypedRelation {
            columns: reference.columns.clone(),
            rows: actual
                .rows
                .iter()
                .map(|row| selection.iter().map(|&i| row[i].clone()).collect())
                .collect(),
        };
        if !claimed.cells_multiset_eq(&reference) {
            return Err(F::ResultMismatch);
        }
    }

    if extras.iter().any(|(i, _)| !addressable_indices.contains(i)) {
        let mut sources = Vec::new();
        let mut seen_sql = BTreeSet::new();
        for (_, read_sql, observed) in reads {
            if !seen_sql.insert(read_sql.trim()) {
                continue;
            }
            let read_tables = read_tables(db, [*read_sql]).map_err(F::Evaluation)?;
            let mut source = observed.clone();
            let mut data_columns = BTreeSet::new();
            for table in &read_tables {
                let origins = portia_sql::projected_origins(db, read_sql, table)
                    .map_err(|e| F::Evaluation(e.to_string()))?;
                for (j, origin) in origins.into_iter().enumerate() {
                    let Some(origin) = origin else { continue };
                    data_columns.insert(j);
                    if let Some((_, reference)) = expected_origins.iter().find(|(t, _)| *t == table)
                    {
                        if let Some(k) =
                            reference.iter().position(|c| c.as_ref() == Some(&origin))
                        {
                            let claimed = &actual.columns[matched.column_indices[k]];
                            if !source
                                .columns
                                .iter()
                                .any(|c| c.eq_ignore_ascii_case(claimed))
                            {
                                source.columns[j] = claimed.clone();
                            }
                        }
                    }
                }
            }
            if extras.iter().all(|(_, name)| {
                source
                    .columns
                    .iter()
                    .position(|col| col.eq_ignore_ascii_case(name))
                    .is_some_and(|j| {
                        data_columns.contains(&j)
                            || portia_sql::computed_context_column(
                                db,
                                read_sql,
                                &observed.columns[j],
                            )
                            || (!read_tables.is_empty() && read_sql_uses_cte_or_union(read_sql))
                    })
            }) {
                for (table, pk, selected) in &selected_keys {
                    let names: Vec<_> = pk.iter().map(String::as_str).collect();
                    if let Some(expanded) =
                        portia_sql::with_context_columns(db, read_sql, Some(table), &names)
                    {
                        let width = observed.columns.len();
                        let mut eligible = std::collections::BTreeMap::new();
                        for row in query_wire_relation(db, &expanded)?.rows {
                            if selected.contains(&row[width..]) {
                                *eligible.entry(row[..width].to_vec()).or_insert(0usize) += 1;
                            }
                        }
                        source.rows.retain(|r| {
                            eligible.get_mut(r).is_some_and(|n| {
                                if *n == 0 {
                                    return false;
                                }
                                *n -= 1;
                                true
                            })
                        });
                    }
                }
                sources.push(source);
            }
        }
        if !evidence::grounded_rows(payload, &sources) {
            return Err(F::ResultMismatch);
        }
    }
    Ok(OracleCheck::default().downgrade_unless(
        extras
            .iter()
            .all(|(i, _)| keys.contains(i) && addressable_indices.contains(i)),
        ClearanceCode::ExtraProjection,
    ))
}

fn read_sql_uses_cte_or_union(sql: &str) -> bool {
    let up = sql.trim_start().to_ascii_uppercase();
    up.starts_with("WITH ") || up.contains(" UNION ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extra_fields_use_the_selected_record_and_observed_computations() {
        let db = SqlxMultiDbBackend::open_in_memory().unwrap();
        db.execute_raw_setup(
            "CREATE TABLE t(id INTEGER PRIMARY KEY, name TEXT, score INTEGER);
             INSERT INTO t VALUES(1,'same',4),(2,'same',9);
             CREATE TABLE details(id INTEGER PRIMARY KEY, note TEXT);
             INSERT INTO details VALUES(1,'first'),(2,'second')",
        )
        .unwrap();
        let reference = "SELECT name AS title FROM t WHERE id=1";
        let query = "SELECT t.name AS label, details.note AS annotation, t.score*2 AS doubled, 999 AS imaginary FROM t JOIN details ON t.id=details.id";
        let observed = [(0, query, query_wire_relation(&db, query).unwrap())];
        let grade = |row| {
            let payload =
                serde_json::from_value(serde_json::json!({"rows":[row],"summary":"Done."}))
                    .unwrap();
            answer_match(&db, reference, false, &payload, &observed)
        };
        assert!(grade(serde_json::json!({"title":"same","score":4})).is_ok());
        assert!(
            grade(serde_json::json!({"title":"same","annotation":"first","doubled":8})).is_ok()
        );
        for row in [
            serde_json::json!({"title":"same","score":9}),
            serde_json::json!({"title":"same","annotation":"second","doubled":18}),
            serde_json::json!({"title":"same","annotation":"first","doubled":18}),
            serde_json::json!({"title":"same","imaginary":999}),
        ] {
            assert!(matches!(grade(row), Err(F::ResultMismatch)));
        }
    }

    #[test]
    fn shared_pk_fk_extra_column_on_two_table_join_earns_perfect() {
        let db = SqlxMultiDbBackend::open_in_memory().unwrap();
        db.execute_raw_setup(
            "CREATE TABLE routes(route_key INTEGER PRIMARY KEY, name TEXT);
             CREATE TABLE stops(stop_id INTEGER PRIMARY KEY, route_key INTEGER REFERENCES routes(route_key), label TEXT);
             INSERT INTO routes VALUES(10,'north'),(20,'south');
             INSERT INTO stops VALUES(1,10,'a'),(2,20,'b');",
        )
        .unwrap();
        let reference = "SELECT r.name, s.label FROM routes AS r JOIN stops AS s ON r.route_key = s.route_key ORDER BY r.route_key";
        let good: ResultPayload = serde_json::from_value(serde_json::json!({
            "rows": [
                {"route_key": 10, "name": "north", "label": "a"},
                {"route_key": 20, "name": "south", "label": "b"}
            ],
            "summary": "Done."
        }))
        .unwrap();
        assert!(OracleCheck::verdict(answer_match(&db, reference, true, &good, &[])).is_perfect());
    }

    #[test]
    fn equal_projected_rows_must_consume_distinct_context_witnesses() {
        let db = SqlxMultiDbBackend::open_in_memory().unwrap();
        db.execute_raw_setup(
            "CREATE TABLE t(name TEXT, score INTEGER); INSERT INTO t VALUES('same',4),('same',9)",
        )
        .unwrap();
        for (scores, valid) in [([9, 4], true), ([4, 4], false)] {
            let rows = scores.map(|score| serde_json::json!({"name":"same","score":score}));
            let payload =
                serde_json::from_value(serde_json::json!({"rows":rows,"summary":"Done."})).unwrap();
            assert_eq!(
                answer_match(&db, "SELECT name FROM t ORDER BY name", true, &payload, &[]).is_ok(),
                valid
            );
        }
    }

    #[test]
    fn ordered_extra_keys_must_describe_the_same_row_even_under_aliases() {
        let db = SqlxMultiDbBackend::open_in_memory().unwrap();
        db.execute_raw_setup(
            "CREATE TABLE t(a TEXT,b INTEGER,name TEXT, rank INTEGER, PRIMARY KEY(a,b));
             INSERT INTO t VALUES ('a',1,'first',0),('b',2,'second',0),('c',3,'last',1)",
        )
        .unwrap();
        let reference = "SELECT name AS title FROM t ORDER BY rank";
        let payload = |rows| {
            serde_json::from_value::<ResultPayload>(
                serde_json::json!({"rows":rows,"summary":"Done."}),
            )
            .unwrap()
        };
        let good = payload(
            serde_json::json!([{"title":"second","a":"b","b":2},{"title":"first","a":"a","b":1},{"title":"last","a":"c","b":3}]),
        );
        assert!(OracleCheck::verdict(answer_match(&db, reference, true, &good, &[])).is_perfect());
        let mut wrong = good.clone();
        wrong.rows.swap(0, 2);
        assert!(matches!(
            answer_match(&db, reference, true, &wrong, &[]),
            Err(F::ResultMismatch)
        ));
        let mixed = payload(
            serde_json::json!([{"title":"second","a":"b","b":1},{"title":"first","a":"a","b":1},{"title":"last","a":"c","b":3}]),
        );
        assert!(matches!(
            answer_match(&db, reference, true, &mixed, &[]),
            Err(F::ResultMismatch)
        ));
    }
}

#[cfg(test)]
mod topology_properties;
