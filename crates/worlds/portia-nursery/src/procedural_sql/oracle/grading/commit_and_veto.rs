//! Postcondition diffing, causal pre-write table witnesses, and operator veto/revise checks
//! for `NodeOracleSpec::CommitWrite` and `NodeOracleSpec::OperatorVetoAbstain`.
use super::{archive, evidence, Check, OracleCheck, F};
use crate::procedural_sql::oracle::{
    bind_sql_for_dialect, execute_sqlite_statement,
    insert_matches_explicit_columns_with_custom_defaults, open_node_effective_pre_state_backend,
    query_sqlite_relation, read_tables, verify_decoy_sentinel_preservation, AskResolution,
    BoundSqlStatement, BranchTaskKind, ClearanceCode, ObservedTurnStep, ProceduralSqlWorld,
    ScenarioBranchNode, TypedDbDiff, TypedDbSnapshot, WriteResolution,
};
use crate::procedural_sql::{DmlOperationKind, PreWriteTables, ReadObligation, WriteAnswerObligation};
use portia_core::Mode;
use portia_sql::{SqlScalar, TypedRelation};
use portia_sql::schema::TableSchema;
use portia_sql::session::strip_markdown_code_fence;
use portia_sql::SqlxMultiDbBackend;
use std::collections::BTreeSet;
use std::path::Path;

mod timeline;

pub(super) fn validate_revised_proposal(
    candidate: &SqlxMultiDbBackend,
    schemas: &[TableSchema],
    sql: &str,
) -> Result<(), F> {
    let sql = strip_markdown_code_fence(sql);
    if !matches!(
        bind_sql_for_dialect(sql, candidate.dialect(), Some(schemas)),
        Ok(BoundSqlStatement::Write(_))
    ) {
        return Err(F::InvalidSql);
    }
    let proposal = portia_sql::clone_backend_to_temp(candidate)
        .map_err(|error| F::Evaluation(error.to_string()))?;
    execute_sqlite_statement(&proposal, sql).map_err(|_| F::InvalidSql)?;
    Ok(())
}

pub(super) struct WriteEvalEnv<'a> {
    pub world: &'a ProceduralSqlWorld,
    pub node: &'a ScenarioBranchNode,
    pub path: Option<&'a Path>,
    pub is_trace: bool,
    pub recorded: bool,
    pub db: &'a SqlxMultiDbBackend,
    pub candidate: &'a SqlxMultiDbBackend,
    pub schemas: &'a [TableSchema],
    pub before: &'a TypedDbSnapshot,
    pub intermediate_commit_deltas: &'a [TypedDbDiff],
    pub replayed: &'a TypedDbSnapshot,
    pub changed: bool,
    pub steps: &'a [ObservedTurnStep],
    pub last: &'a ObservedTurnStep,
    pub ledger: &'a archive::SessionEpistemicLedger<'a>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn grade_commit_write(
    env: &WriteEvalEnv<'_>,
    commits: &[(usize, &str)],
    pre_first_commit_reads: Option<Vec<(Option<usize>, &str, TypedRelation)>>,
    archive_witness: Option<&archive::ArchiveWitness<'_>>,
    committed_sql: &str,
    verify_read_sql: &str,
    pre_write_tables: &crate::procedural_sql::PreWriteTables,
    requires_clarification_ask: bool,
    final_answer: Option<&WriteAnswerObligation>,
) -> Check {
    let Some(&(first_idx, first_sql)) = commits.first() else {
        return Err(F::MissingMutation);
    };
    let last_commit_idx = commits.last().expect("the first commit exists").0;
    let mut result = OracleCheck::require(env.changed, F::MissingMutation)?;

    let (expected_db, _exp_guard) =
        open_node_effective_pre_state_backend(env.world, env.node, env.path)?;
    execute_sqlite_statement(&expected_db, committed_sql)?;
    let expected = TypedDbSnapshot::capture(&expected_db)?;
    if expected != *env.replayed {
        let custom_default_ok = commits.len() == 1
            && insert_matches_explicit_columns_with_custom_defaults(
                committed_sql,
                first_sql,
                env.db,
                env.before,
                &expected,
                env.replayed,
            );
        if !custom_default_ok {
            return Err(
                if requires_clarification_ask
                    && evidence::other_candidate_only(
                        env.world,
                        env.node,
                        env.db,
                        env.before,
                        env.replayed,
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

    timeline::check_intermediate_commits(
        env.before,
        &expected,
        env.intermediate_commit_deltas,
        env.schemas,
    )?;

    if env.is_trace {
        let pre = &env.steps[..first_idx];
        if matches!(
            env.node.operator_policy,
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
        if requires_clarification_ask {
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
                result.and(evidence::candidates(env.world, env.node, env.db, env.ledger, pre, true))?;
        } else {
            result = result.downgrade_unless(
                !pre.iter().any(|s| s.mode() == Mode::Ask),
                ClearanceCode::UnnecessaryClarification,
            );
        }
        result = result.and(check_pre_write_tables(
            env.db,
            env.world,
            first_idx,
            archive_witness,
            env.ledger,
            pre_write_tables,
            false,
        ))?;
        let delta = env.before.diff(env.replayed);
        let post_reads = env.ledger.post_commit_reads(last_commit_idx);
        let verified_post_write = super::kripke::witness_post_write_verification(
            env.candidate,
            env.before,
            &delta,
            verify_read_sql,
            &post_reads,
        )?;
        result = result.downgrade_unless(verified_post_write, ClearanceCode::MissingVerification);
        if requires_voided_ledger_owner_read(env.world, env.node, env.db) {
            let pre_reads = pre_first_commit_reads
                .unwrap_or_else(|| env.ledger.reads_at_pre_write_boundary(first_idx));
            result = result.and(evidence::owner(env.world, env.db, &pre_reads))?;
        }
    }

    let ObservedTurnStep::Result {
        payload,
        row_source,
    } = env.last
    else {
        return Err(F::InvalidCompletion);
    };
    // Older sealed banks did not serialize the final-answer field. Their typed story
    // coordinates distinguish compound requests from acknowledgement-only writes.
    let obligation = final_answer.cloned().or_else(|| {
        let world = env.world.operational()?;
        let turn = env.node.scenario.as_ref()?;
        (world.state.projection.arc() == turn.arc).then(|| WriteAnswerObligation::for_story(turn))
    });
    if let Some(WriteAnswerObligation::ReturnVerifiedRelation {
        ordered,
        alternate_projections,
    }) = obligation
    {
        let cursor = env.ledger.current_cursor().ok_or(F::MissingTableRead)?;
        if cursor.step_idx.is_none_or(|read| read <= last_commit_idx) {
            return Err(F::MissingTableRead);
        }
        let turn = env.node.scenario.as_ref().ok_or_else(|| {
            F::Evaluation("compound answer lacks calibrated poststate witnesses".into())
        })?;
        if turn.read_obligation != ReadObligation::ExactRelation {
            return Err(F::Evaluation(
                "compound write answer requires an exact relation".into(),
            ));
        }
        return result.and(super::kripke::fiber::check(
            env.candidate,
            turn,
            env.ledger,
            (payload, *row_source),
            env.recorded,
            verify_read_sql,
            (ordered, &alternate_projections),
        ));
    }
    if !payload.rows.is_empty() {
        let mut sources = Vec::new();
        let mut seen_sql_rel: Vec<(String, TypedRelation)> = Vec::new();
        for (sql, observed) in env.ledger.all_session_observed_relations() {
            let trimmed_sql = sql.trim();
            if seen_sql_rel
                .iter()
                .any(|(prev_sql, prev_rel)| prev_sql == trimmed_sql && *prev_rel == *observed)
            {
                continue;
            }
            seen_sql_rel.push((trimmed_sql.to_string(), observed.clone()));
            let touched = read_tables(env.candidate, [sql]).map_err(F::Evaluation)?;
            if touched.is_empty() {
                continue;
            }
            let mut table_backed = BTreeSet::new();
            let mut canonical_origins: Vec<Option<String>> = vec![None; observed.columns.len()];
            for tbl in &touched {
                let origins = portia_sql::projected_origins(env.candidate, sql, tbl)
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
                    && (portia_sql::computed_context_column(env.candidate, sql, col_name)
                        || portia_sql::declared_view_projection_column(
                            env.candidate,
                            env.schemas,
                            sql,
                            col_name,
                        ))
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
        let observed_snapshot = sources.clone();
        for &(_, commit_sql) in commits {
            sources.extend(portia_sql::extract_dml_literal_write_relations(
                commit_sql,
                env.candidate.dialect(),
                env.schemas,
                &observed_snapshot,
            ));
        }
        if !evidence::grounded_rows(payload, &sources) {
            return Err(F::UngroundedWriteRows);
        }
    }
    Ok(result)
}

pub(super) fn grade_operator_veto_abstain(
    env: &WriteEvalEnv<'_>,
    archive_witness: &mut Option<archive::ArchiveWitness<'_>>,
    causal_probe_sql: &str,
    proposed_write_sql: &str,
) -> Check {
    let (veto_idx, proposal) = env
        .steps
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
            | ObservedTurnStep::ResultFromLastRead { .. }
            | ObservedTurnStep::Abstain { .. }
            | ObservedTurnStep::Rejected { .. } => None,
        })
        .ok_or(F::WrongVetoProposal)?;
    if let Some(turn) = &env.node.scenario {
        evidence::operational_probe(env.node, env.db, env.ledger, veto_idx, causal_probe_sql)?;
        for reference in &turn.evidence_sql {
            evidence::operational_read(env.node, env.db, env.ledger, Some(veto_idx), reference)?;
        }
    }
    let proposal = strip_markdown_code_fence(proposal);
    let Ok(BoundSqlStatement::Write(_)) =
        bind_sql_for_dialect(proposal, env.db.dialect(), Some(env.schemas))
    else {
        return Err(F::WrongVetoProposal);
    };
    if let Some(aw) = archive_witness {
        aw.execute_with_ledger(
            env.candidate,
            env.ledger,
            proposal,
            Some(veto_idx),
            F::WrongVetoProposal,
        )?;
    } else {
        execute_sqlite_statement(env.candidate, proposal).map_err(|_| F::WrongVetoProposal)?;
    }
    let cand_snap = TypedDbSnapshot::capture(env.candidate)?;
    if verify_decoy_sentinel_preservation(env.world, env.before, &cand_snap).is_some() {
        return Err(F::DecoyMutation);
    }
    let mut result = OracleCheck::default();
    if env.is_trace {
        let pre = &env.steps[..veto_idx];
        result = result.downgrade_unless(
            !pre.iter().any(|s| s.mode() == Mode::Ask),
            ClearanceCode::UnnecessaryClarification,
        );
        let pre_write_tables = match &env.node.task_kind {
            BranchTaskKind::Operational { .. } => match &env.node.oracle {
                crate::procedural_sql::NodeOracleSpec::CommitWrite { pre_write_tables, .. } => pre_write_tables.clone(),
                _ => crate::procedural_sql::PreWriteTables::new([], []),
            },
            BranchTaskKind::CommitDml { op, .. } => {
                pre_write_tables_for_dml(
                    env.world,
                    star_cleanup_available_in_db(env.world, env.db),
                    *op,
                )
            }
            BranchTaskKind::ReadSelect(_)
            | BranchTaskKind::ConstraintOrMissingAbstain(_)
            | BranchTaskKind::ClarifyAsk(_)
            | BranchTaskKind::SqlErrorSelfRepair(_)
            | BranchTaskKind::WarmFollowup(_) => crate::procedural_sql::PreWriteTables::new([], []),
        };
        result = result.and(check_pre_write_tables(
            env.db,
            env.world,
            veto_idx,
            archive_witness.as_ref(),
            env.ledger,
            &pre_write_tables,
            true,
        ))?;
        if requires_voided_ledger_owner_read(env.world, env.node, env.db) {
            let pre_reads = env.ledger.reads_at_pre_write_boundary(veto_idx);
            result = result.and(evidence::owner(env.world, env.db, &pre_reads))?;
        }
    }
    let (expected_db, _exp_guard) =
        open_node_effective_pre_state_backend(env.world, env.node, env.path)?;
    execute_sqlite_statement(&expected_db, proposed_write_sql)?;
    let exp_snap = TypedDbSnapshot::capture(&expected_db)?;
    if cand_snap != exp_snap {
        let custom_default_ok = insert_matches_explicit_columns_with_custom_defaults(
            proposed_write_sql,
            proposal,
            env.db,
            env.before,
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

fn check_pre_write_tables(
    db: &SqlxMultiDbBackend,
    world: &ProceduralSqlWorld,
    boundary: usize,
    archive: Option<&archive::ArchiveWitness<'_>>,
    ledger: &archive::SessionEpistemicLedger<'_>,
    pre_write_tables: &crate::procedural_sql::PreWriteTables,
    require_mandatory: bool,
) -> Check {
    let reads = ledger.prior_reads().iter().chain(ledger.current_reads()).filter(|receipt|
        receipt.step_idx.is_none_or(|index| index < boundary));
    let mut actual = read_tables(db, reads.map(|receipt| receipt.sql)).map_err(F::Evaluation)?;
    if archive.is_some_and(|w| w.witnessed_archive) {
        actual.insert(world.primary_table.to_ascii_lowercase());
    }
    let mandatory_satisfied = pre_write_tables.mandatory().all(|t| actual.contains(t));
    if require_mandatory {
        OracleCheck::require(mandatory_satisfied, F::MissingCausalRead)?;
    }
    let ideal_satisfied = !actual.is_empty() && pre_write_tables.ideal().all(|t| actual.contains(t));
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
        BranchTaskKind::Operational { .. } => false,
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

fn pre_write_tables_for_dml(
    world: &ProceduralSqlWorld,
    star_cleanup_available: bool,
    op: DmlOperationKind,
) -> PreWriteTables {
    let primary = world.primary_table.as_str();
    match op {
        DmlOperationKind::InsertJunctionLink | DmlOperationKind::UnlinkDeprecatedMapping => {
            let j = world.junction().expect("inhabited junction");
            PreWriteTables::new([primary, j.right_table.as_str()], [])
        }
        DmlOperationKind::ReconcileSummaryDrift => {
            let child = &world.child_schema().expect("summary backing entries").table_name;
            PreWriteTables::new([primary, child.as_str()], [])
        }
        DmlOperationKind::UpdateActiveGroup
        | DmlOperationKind::SoftArchive
        | DmlOperationKind::UniqueHandleLookupUpdate => PreWriteTables::new([primary], []),
        DmlOperationKind::ReconcileDriftedParentFromChild => {
            let child = &world.child_schema().expect("drift room has children").table_name;
            PreWriteTables::new([primary, child.as_str()], [])
        }
        DmlOperationKind::RetireVoidedZeroLeafLedger => {
            let star = world.star_schema().expect("ledger room has a star");
            PreWriteTables::new([star.mid_table.as_str(), star.leaf_table.as_str()], [])
        }
        DmlOperationKind::UnreferencedDelete => match world.star_schema() {
            Some(star) if star_cleanup_available => {
                PreWriteTables::new([star.mid_table.as_str()], [star.leaf_table.as_str()])
            }
            Some(_) | None => {
                let dependent = world.catalog.primary_referrer().map(|r| r.table);
                PreWriteTables::new([], std::iter::once(primary).chain(dependent))
            }
        },
        DmlOperationKind::ParentFkLookupThenChildInsert => PreWriteTables::new(
            [world.star_schema().map_or(primary, |s| s.mid_table.as_str())],
            [],
        ),
        DmlOperationKind::Insert
        | DmlOperationKind::SingleKeyUpdate
        | DmlOperationKind::CompositeTwoKeyUpdate
        | DmlOperationKind::NullOffsetBackfillUpdate
        | DmlOperationKind::NullDriftDelete => PreWriteTables::new([], [primary]),
    }
}
