//! Grade public commitments against SQLite and the observations available before each action.
use super::verdict::{Check, OracleCheck};
use super::*;
use portia_core::{ResultPayload, ResultRowObject, TypedRelation};
use portia_sql::session::strip_markdown_code_fence;
use crate::procedural_sql::ReadSelectShape;
use OracleFailure as F;
mod archive;
mod evidence;

pub fn evaluate_node_submission(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    submission: NodeSubmission<'_>,
) -> NodeEvalVerdict {
    OracleCheck::verdict(grade(world, node, submission))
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
    let expected = node.task_kind.expected_terminal_mode();
    if expected != last.mode() {
        return Err(F::WrongTerminalMode {
            expected,
            actual: last.mode(),
        });
    }
    portia_core::relay::validate_terminal_prose_wire_safety(last.text())
        .map_err(|_| F::InvalidCompletion)?;
    let before = TypedDbSnapshot::capture(&db)?;
    let (candidate, _candidate_guard) = open_node_effective_pre_state_backend(world, node, path)?;
    let schemas = db
        .discover_schemas_metadata()
        .map_err(|e| F::Evaluation(e.to_string()))?;
    let mut archive = if is_trace && matches!(node.task_kind, BranchTaskKind::CommitDml {
        op: crate::procedural_sql::DmlOperationKind::SoftArchive, ..
    }) {
        Some(archive::ArchiveWitness::new(world, history, &db)?)
    } else {
        None
    };
    let mut visible_reads = Vec::new();
    let mut commits = Vec::new();
    for (index, step) in steps.iter().enumerate() {
        if let Some(sql) = step.committed() {
            if node.is_read_only() {
                return Err(F::ReadOnlyMutation);
            }
            let sql = strip_markdown_code_fence(sql);
            let Ok(BoundSqlStatement::Write(write)) =
                bind_sql_for_dialect(sql, db.dialect(), Some(&schemas))
            else {
                return Err(F::InvalidSql);
            };
            if write.column_refs.iter().any(|(_, col)| {
                col.as_ref().is_some_and(|c| {
                    world
                        .decoy_columns()
                        .iter()
                        .any(|d| c.eq_ignore_ascii_case(d))
                })
            }) {
                return Err(F::DecoyMutation);
            }
            if let Some(archive) = &mut archive {
                archive.execute(&candidate, sql)?;
            } else {
                execute_sqlite_statement(&candidate, sql).map_err(|_| F::InvalidSql)?;
            }
            commits.push(index);
        } else if let Some(sql) = step.read() {
            let sql = strip_markdown_code_fence(sql);
            let Ok(BoundSqlStatement::Read(_)) =
                bind_sql_for_dialect(sql, db.dialect(), Some(&schemas))
            else {
                return Err(F::InvalidSql);
            };
            let visible = visible_read(&candidate, sql)?;
            if let Some(archive) = &mut archive {
                archive.observe(index, sql, &visible);
            }
            visible_reads.push((index, sql, visible));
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
    if !matches!(node.oracle, NodeOracleSpec::CommitWrite { .. })
        && (changed || !commits.is_empty())
    {
        return Err(F::UnexpectedMutation);
    }
    let reads = visible_reads.as_slice();
    let check = OracleCheck::default().downgrade_unless(
        matches!(node.task_kind, BranchTaskKind::SqlErrorSelfRepair(_))
            || matches!(node.oracle, NodeOracleSpec::DiagnosticAbstain { .. })
            || steps.iter().all(|s| s.succeeded()),
        ClearanceCode::RecoveredSqlError,
    );
    check.and(match &node.oracle {
        NodeOracleSpec::ReadQuery {
            reference_sql,
            ordered,
            required_tables,
        } => {
            let tables =
                read_tables(&db, reads.iter().map(|(_, sql, _)| *sql)).map_err(F::Evaluation)?;
            let mut required_physical = BTreeSet::new();
            for name in required_tables {
                let Some(schema) = schemas.iter().find(|s| s.table_name.eq_ignore_ascii_case(name)) else {
                    return Err(F::MissingTableRead);
                };
                match schema.relation_kind {
                    portia_core::RelationKind::BaseTable => {
                        required_physical.insert(name.to_ascii_lowercase());
                    }
                    portia_core::RelationKind::View => {
                        let scan = format!("SELECT * FROM {}", db.dialect().quote_ident(name));
                        required_physical.extend(read_tables(&db, [scan.as_str()]).map_err(F::Evaluation)?);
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
                    let sources = format!("FROM {links} j JOIN {right} r ON j.{right_fk} = r.{right_pk}");
                    rollup_sources.push(format!(
                        "SELECT {keys}, j.{weight} {sources} WHERE r.{active} = 1"
                    ));
                    rollup_sources.push(format!("SELECT {keys}, j.{weight}, r.{active} {sources}"));
                    vec![
                        (
                            j.link_table.as_str(),
                            format!("UPDATE {links} SET {weight} = 2 * {weight} + {right_fk} + 1"),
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
                // The non-null FK carries the complete owner key for every contributing row.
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
                evidence::keyed_result(world, &db, reference_sql, reads)?;
            }
            let mut witnessed_tables = tables.clone();
            witnessed_tables.extend(inherited_read_tables(&db, history));
            OracleCheck::require(!reads.is_empty(), F::MissingTableRead)?
                .downgrade_unless(
                    required_physical.is_subset(&witnessed_tables),
                    ClearanceCode::MissingIdealRead,
                )
                .and(answer_match(&db, reference_sql, *ordered, payload, reads))?
            .and(if !rollup_changes.is_empty() {
                let mut witnessed = false;
                for relation in std::iter::once(reference_sql.as_str()).chain(rollup_sources.iter().map(String::as_str)) {
                    if evidence::rollup_result(&db, &candidate, relation, world.pk.names().len(), reads, &rollup_changes)? {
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
            let Some(&first) = commits.first() else {
                return Err(F::MissingMutation);
            };
            let mut result = OracleCheck::require(changed, F::MissingMutation)?;
            if is_trace {
                let pre = &steps[..first];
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
                    result = result.and(evidence::candidates(world, node, &db, pre, reads, true))?
                } else {
                    result = result.downgrade_unless(
                        !pre.iter().any(|s| s.mode() == Mode::Ask),
                        ClearanceCode::UnnecessaryClarification,
                    )
                }
                result = result.and(check_pre_write_tables(
                    &db,
                    world,
                    pre,
                    archive.as_ref(),
                    history,
                    pre_write_tables,
                    false,
                ))?;
                let verified = read_tables(
                    &db,
                    steps[commits.last().unwrap() + 1..]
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
                if requires_voided_ledger_owner_read(world, node) {
                    result = result.and(evidence::owner(world, &db, reads, first))?;
                }
            }
            execute_sqlite_statement(&db, committed_sql)?;
            let expected = TypedDbSnapshot::capture(&db)?;
            if expected != replayed {
                if !insert_matches_explicit_columns_with_custom_defaults(
                    committed_sql,
                    &db,
                    &before,
                    &expected,
                    &replayed,
                ) {
                    return Err(
                        if *requires_clarification_ask
                            && evidence::other_candidate_only(world, node, &before, &replayed)
                        {
                            F::WrongClusterArm
                        } else {
                            F::IncorrectDbDiff
                        },
                    );
                }
                result = result.downgrade_unless(false, ClearanceCode::CustomDefaults);
            }
            let ObservedTurnStep::Result { payload } = last else {
                return Err(F::InvalidCompletion);
            };
            if !payload.rows.is_empty() {
                let verification = query_wire_relation(&candidate, verify_read_sql)?;
                let delta = before.diff(&replayed);
                let mut sources = vec![verification];
                for (_, sql, observed) in reads {
                    let touched = read_tables(&candidate, [*sql]).map_err(F::Evaluation)?;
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
            let Ok(BoundSqlStatement::Write(write)) =
                bind_sql_for_dialect(proposal, db.dialect(), Some(&schemas))
            else {
                return Err(F::WrongVetoProposal);
            };
            if write.column_refs.iter().any(|(_, col)| {
                col.as_ref().is_some_and(|c| {
                    world
                        .decoy_columns()
                        .iter()
                        .any(|d| c.eq_ignore_ascii_case(d))
                })
            }) {
                return Err(F::DecoyMutation);
            }
            if let Some(archive) = &mut archive {
                archive.execute_before(&candidate, proposal, Some(veto_idx), F::WrongVetoProposal)?;
            } else {
                execute_sqlite_statement(&candidate, proposal).map_err(|_| F::WrongVetoProposal)?;
            }
            let mut result = OracleCheck::default();
            if is_trace {
                let pre = &steps[..veto_idx];
                result = result.downgrade_unless(
                    !pre.iter().any(|s| s.mode() == Mode::Ask),
                    ClearanceCode::UnnecessaryClarification,
                );
                let pre_write_tables = match &node.task_kind {
                    BranchTaskKind::CommitDml { op, .. } => {
                        crate::procedural_sql::task_sql::pre_write_tables_for_dml(
                            world,
                            &node.transition.entering,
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
                    archive.as_ref(),
                    history,
                    &pre_write_tables,
                    true,
                ))?;
                if requires_voided_ledger_owner_read(world, node) {
                    result = result.and(evidence::owner(world, &db, reads, veto_idx))?;
                }
            }
            execute_sqlite_statement(&db, proposed_write_sql)?;
            result.and(OracleCheck::require(
                TypedDbSnapshot::capture(&candidate)? == TypedDbSnapshot::capture(&db)?,
                F::WrongVetoProposal,
            ))
        }
        NodeOracleSpec::DiagnosticAbstain {
            diagnostic_probe_sql,
            violating_sql,
            ..
        } => evidence::diagnostic(
            world,
            node,
            &db,
            &steps,
            reads,
            diagnostic_probe_sql,
            violating_sql.as_deref(),
        ),
        NodeOracleSpec::AmbiguousClusterAsk { .. } => {
            evidence::candidates(world, node, &db, &steps, reads, false)
        }
        NodeOracleSpec::ChitchatAsk => Ok(OracleCheck::default()),
    })
}

fn inherited_read_tables(
    db: &SqlxMultiDbBackend,
    history: &[PublicRoomEvidence],
) -> BTreeSet<String> {
    let mut tables = BTreeSet::new();
    for room in history {
        let PublicRoomEvidence::Room { turns, .. } = room else {
            continue;
        };
        for sql in turns.iter().filter_map(|turn| turn.action.read()) {
            if let Ok(found) = collect_read_tables_via_sqlite_authorizer(
                db,
                strip_markdown_code_fence(sql),
            ) {
                tables.extend(found.into_iter().map(|t| t.to_ascii_lowercase()));
            }
        }
    }
    tables
}

fn check_pre_write_tables(
    db: &SqlxMultiDbBackend,
    world: &ProceduralSqlWorld,
    pre: &[ObservedTurnStep],
    archive: Option<&archive::ArchiveWitness<'_>>,
    history: &[PublicRoomEvidence],
    pre_write_tables: &crate::procedural_sql::PreWriteTables,
    require_mandatory: bool,
) -> Check {
    let mut actual =
        read_tables(db, pre.iter().filter_map(ObservedTurnStep::read)).map_err(F::Evaluation)?;
    if archive.is_some_and(|w| w.witnessed_archive) {
        actual.insert(world.primary_table.to_ascii_lowercase());
    }
    let mandatory_satisfied = pre_write_tables.mandatory().all(|t| actual.contains(t));
    if require_mandatory {
        OracleCheck::require(mandatory_satisfied, F::MissingCausalRead)?;
    }
    let mut ideal_witnessed = actual;
    ideal_witnessed.extend(inherited_read_tables(db, history));
    let ideal_satisfied = !ideal_witnessed.is_empty()
        && pre_write_tables.ideal().all(|t| ideal_witnessed.contains(t));
    Ok(OracleCheck::default().downgrade_unless(
        mandatory_satisfied && ideal_satisfied,
        ClearanceCode::MissingIdealRead,
    ))
}

fn requires_voided_ledger_owner_read(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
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
                || (world.star_schema().is_some()
                    && node.transition.entering.db.cleanup_available())
        }
        BranchTaskKind::CommitDml { .. }
        | BranchTaskKind::ReadSelect(_)
        | BranchTaskKind::ConstraintOrMissingAbstain(_)
        | BranchTaskKind::ClarifyAsk(_)
        | BranchTaskKind::SqlErrorSelfRepair(_)
        | BranchTaskKind::WarmFollowup(_) => false,
    }
}

fn visible_read(db: &SqlxMultiDbBackend, sql: &str) -> Result<TypedRelation, F> {
    let query = db
        .query_readonly(sql, Default::default(), None)
        .map_err(|_| F::InvalidSql)?;
    super::snapshot::truncated_wire_relation(query).map_err(F::from)
}

type ReadEvidence<'a> = (usize, &'a str, TypedRelation);

fn answer_match(
    db: &SqlxMultiDbBackend,
    sql: &str,
    ordered: bool,
    payload: &ResultPayload,
    reads: &[ReadEvidence],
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
        // Fix one column mapping for the whole answer. Within each SQL tie group the
        // augmented rows can be matched as a multiset without collapsing duplicates.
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
    // Validate context cells against physical records, including their pairing with
    // any requested directly named columns. A fabricated key cannot earn Perfect.
    let tables = read_tables(db, [sql]).map_err(F::Evaluation)?;
    let mut physical = Vec::new();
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
                if !physical.contains(&i) {
                    physical.push(i);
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

    // Re-evaluate all addressable physical fields in the reference FROM/WHERE
    // scope. Bind them together so distinct answer occurrences consume distinct
    // witnesses, even when the requested projection alone has duplicate rows.
    let mut addressable = Vec::new();
    for &i in &physical {
        if let Some(probe) = portia_sql::with_context_columns(db, sql, None, &[&actual.columns[i]])
        {
            if tables.iter().any(|table| {
                portia_sql::projected_origins(db, &probe, table)
                    .is_ok_and(|cols| cols.last().is_some_and(Option::is_some))
            }) {
                addressable.push(i);
            }
        }
    }
    if !addressable.is_empty() {
        let names = addressable
            .iter()
            .map(|&i| actual.columns[i].as_str())
            .collect::<Vec<_>>();
        let expanded =
            portia_sql::with_context_columns(db, sql, None, &names).ok_or(F::ResultMismatch)?;
        let mut reference = query_wire_relation(db, &expanded)?;
        let mut selection = matched.column_indices[..reference_width].to_vec();
        selection.extend(&addressable);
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

    if extras.iter().any(|(i, _)| !addressable.contains(i)) {
        // Aliases, joins outside the reference FROM, and computed fields must
        // have appeared alongside the answer in a real read. Ignore unrelated
        // output columns. Replaying the same SELECT cannot multiply witnesses.
        let mut sources = Vec::new();
        for (_, read_sql, observed) in reads {
            let read_tables = read_tables(db, [*read_sql]).map_err(F::Evaluation)?;
            let mut source = observed.clone();
            let mut data_columns = BTreeSet::new();
            for table in &read_tables {
                let origins = portia_sql::projected_origins(db, read_sql, table)
                    .map_err(|e| F::Evaluation(e.to_string()))?;
                for (j, origin) in origins.iter().enumerate() {
                    let Some(origin) = origin else { continue };
                    data_columns.insert(j);
                    if let Some((_, reference)) = expected_origins.iter().find(|(t, _)| *t == table)
                    {
                        if let Some(k) = reference.iter().position(|c| c.as_ref() == Some(origin)) {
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
                    })
            }) {
                // A broad join may also return unrelated records with identical
                // display fields. Only keep wire tuples that its physical keys
                // associate with records selected by the reference.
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
            .all(|(i, _)| keys.contains(i) && addressable.contains(i)),
        ClearanceCode::ExtraProjection,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extra_fields_use_the_selected_record_and_observed_computations() {
        let db = SqlxMultiDbBackend::open_in_memory().unwrap();
        db.execute_raw_setup("CREATE TABLE t(id INTEGER PRIMARY KEY, name TEXT, score INTEGER); INSERT INTO t VALUES(1,'same',4),(2,'same',9); CREATE TABLE details(id INTEGER PRIMARY KEY, note TEXT); INSERT INTO details VALUES(1,'first'),(2,'second')").unwrap();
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
        db.execute_raw_setup("CREATE TABLE t(a TEXT,b INTEGER,name TEXT, rank INTEGER, PRIMARY KEY(a,b)); INSERT INTO t VALUES ('a',1,'first',0),('b',2,'second',0),('c',3,'last',1)").unwrap();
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
