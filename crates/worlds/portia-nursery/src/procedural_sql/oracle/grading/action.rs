//! Grade one SQL fork against its public history and physical SQLite state.
use super::{commit_and_veto, evidence, kripke, ledger, Check, F};
use crate::procedural_sql::*;
use ledger::SessionEpistemicLedger;
use portia_core::{Mode, SessionWritePolicy};
use portia_sql::session::{
    parse_sql_tool_response_wire, strip_markdown_code_fence, LiveSqlSessionDriver,
    ParsedSqlToolResponse as Reply,
};
use portia_sql::{
    bind_sql_for_dialect, BoundSqlStatement, ResultPayload, ResultRowSource, SqlxMultiDbBackend,
};
use std::path::Path;

#[cfg(test)]
mod tests;

#[allow(clippy::too_many_arguments)]
pub(super) fn grade_read_cursor(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    db: &SqlxMultiDbBackend,
    ledger: &SessionEpistemicLedger<'_>,
    result: (&ResultPayload, ResultRowSource),
    recorded: bool,
    reference: &str,
    ordered: bool,
) -> Check {
    let turn = &node.scenario;
    let ordered = turn.read_rows_are_ordered(world, ordered);
    let columns = ledger
        .current_cursor()
        .map(|read| read.page.relation.columns.len());
    let reference = turn.read_reference_for_cursor(world, columns, reference);
    let mut turn = turn.with_transfer_read_boundaries(world);
    let reference = evidence::completed_cohort_read(world, db, &mut turn, ledger, reference)?;
    kripke::fiber::check(
        db,
        &turn,
        ledger,
        result,
        recorded,
        &reference,
        (ordered, &[]),
    )
}

/// A later cursor commit can identify the purpose of a completed Read. Its contents never
/// determine the replacement SQL. An approved Write must have a physically unauthorized effect.
#[allow(clippy::too_many_arguments)]
pub fn verified_sql_payload_correction<'a>(
    tree: &ScenarioBranchTree,
    node: &'a ScenarioBranchNode,
    driver: &LiveSqlSessionDriver,
    pre_sqlite: &Path,
    inherited: &[PublicRoomEvidence],
    earlier: &[EvidenceTurn],
    observed: &EvidenceTurn,
    next_action: Option<&ObservedTurnStep>,
) -> anyhow::Result<Option<(&'a str, &'static str)>> {
    if tree.world.partition() != WorldPartition::CalibrationTrain
        || node.scenario.resolution != ResolutionLocus::DbSettled
        || node.scenario.ask_grounding.is_some()
        || earlier
            .iter()
            .any(|t| !matches!(t.action.mode(), Mode::Probe | Mode::Read))
        || !driver
            .legal_modes()?
            .as_slice()
            .contains(&observed.action.mode())
    {
        return Ok(None);
    }
    let (sql, reference) = match (&observed.action, &node.oracle) {
        (ObservedTurnStep::Read { sql }, NodeOracleSpec::ReadQuery { reference_sql, .. })
            if matches!(
                next_action,
                Some(ObservedTurnStep::Result {
                    row_source: ResultRowSource::LastReadCursor | ResultRowSource::ReturnEmpty,
                    ..
                })
            ) =>
        {
            (sql, reference_sql)
        }
        (
            ObservedTurnStep::Write {
                sql,
                resolution: WriteResolution::Committed,
            },
            NodeOracleSpec::CommitWrite {
                committed_sql,
                requires_clarification_ask: false,
                ..
            },
        ) if !node.is_read_only()
            && node.operator_policy == WriteApprovalPolicy::Approve
            && driver.write_policy() == SessionWritePolicy::ConfirmWrites
            && !driver.write_confirm_state().is_vetoed() =>
        {
            (sql, committed_sql)
        }
        _ => return Ok(None),
    };
    if sql.trim() == reference.trim() {
        return Ok(None);
    }
    let (_, disclosed) = driver.inspect_epistemic_schema_state()?;
    let bound = |sql: &str| {
        bind_sql_for_dialect(
            strip_markdown_code_fence(sql),
            driver.dialect(),
            Some(&disclosed),
        )
        .ok()
    };
    let (Some(actual), Some(wanted)) = (bound(sql), bound(reference)) else {
        return Ok(None);
    };
    for statement in [&actual, &wanted] {
        let relations = match statement {
            BoundSqlStatement::Read(query) if observed.action.mode() == Mode::Read => {
                &query.referenced_qualified_tables
            }
            BoundSqlStatement::Write(write) if observed.action.mode() == Mode::Write => {
                &write.referenced_qualified_tables
            }
            _ => return Ok(None),
        };
        if relations.is_empty()
            || !relations.iter().all(|r| {
                r.schema
                    .as_deref()
                    .is_none_or(|s| s.eq_ignore_ascii_case("main"))
                    && disclosed
                        .iter()
                        .any(|s| s.table_name.eq_ignore_ascii_case(&r.table))
            })
        {
            return Ok(None);
        }
    }
    let live = driver.backend();
    let before = TypedDbSnapshot::capture(live)?;
    // Only discovery and reads can precede this fork, so its DB must still equal room entry.
    if before != TypedDbSnapshot::capture_file(pre_sqlite)? {
        return Ok(None);
    }
    let ancestors = tree.ancestors_of(node.node_id())?;
    let mut ledger = SessionEpistemicLedger::new_with_ancestry(
        &tree.world,
        node,
        inherited,
        live,
        Some(&ancestors),
    )?;
    let schemas = live.discover_schemas_metadata()?;
    for (i, turn) in earlier.iter().enumerate() {
        ledger.ingest_turn_metadata(live, &schemas, turn)?;
        if turn.action.read().is_some() {
            ledger.replay_current_read(live, turn, node.node_id(), i)?;
        }
    }
    let observed_db = live.clone_sqlite_isolated()?;
    let candidate_db = live.clone_sqlite_isolated()?;
    match (&node.oracle, actual) {
        (NodeOracleSpec::ReadQuery { ordered, .. }, BoundSqlStatement::Read(_)) => {
            let Some(ObservedTurnStep::Result {
                row_source,
                payload,
            }) = next_action
            else {
                return Ok(None);
            };
            // Preserve the identical, pre-action public evidence for the counterfactual.
            let mut prior = ledger.clone();
            ledger.replay_current_read(&observed_db, observed, node.node_id(), earlier.len())?;
            let Some(cursor) = ledger.current_cursor() else {
                return Ok(None);
            };
            if cursor.step_idx != Some(earlier.len())
                || cursor.page.rows_truncated
                || payload.verified_sql.as_deref().map(str::trim) != Some(cursor.sql.trim())
                || !kripke::fiber::copies_cursor(payload, &cursor.page)
                || (*row_source == ResultRowSource::ReturnEmpty
                    && !cursor.page.relation.rows.is_empty())
            {
                return Ok(None);
            }
            if !matches!(
                grade_read_cursor(
                    &tree.world,
                    node,
                    &observed_db,
                    &ledger,
                    (payload, *row_source),
                    true,
                    reference,
                    *ordered
                ),
                Err(F::ResultMismatch | F::UngroundedReadRows)
            ) {
                return Ok(None);
            }
            let Some(page) = ledger::completed_page(&candidate_db, reference)? else {
                return Ok(None);
            };
            if page.rows_truncated {
                return Ok(None);
            }
            let names = portia_runtime::allocate_unique_json_column_keys(&page.relation.columns);
            let rows = page
                .relation
                .rows
                .iter()
                .map(|row| {
                    portia_sql::ResultRowObject::try_from(
                        names
                            .iter()
                            .cloned()
                            .zip(row.iter().cloned())
                            .collect::<Vec<_>>(),
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            let source = if rows.is_empty() {
                ResultRowSource::ReturnEmpty
            } else {
                ResultRowSource::LastReadCursor
            };
            let candidate = ResultPayload {
                verified_sql: Some(reference.clone()),
                rows,
                summary: String::new(),
            };
            prior.record_current_read(earlier.len(), reference, page);
            Ok(grade_read_cursor(
                &tree.world,
                node,
                &candidate_db,
                &prior,
                (&candidate, source),
                true,
                reference,
                *ordered,
            )
            .is_ok()
            .then_some((reference, "requested_read_relation")))
        }
        (
            NodeOracleSpec::CommitWrite {
                causal_probe_sql,
                pre_write_tables,
                ..
            },
            BoundSqlStatement::Write(write),
        ) => {
            let Some(Ok(Reply::WriteOk {
                verb,
                rows_affected,
                applied,
            })) = observed
                .observation
                .as_deref()
                .map(parse_sql_tool_response_wire)
            else {
                return Ok(None);
            };
            if (verb != "WRITE" && verb != write.op.as_str())
                || applied != (rows_affected > 0)
                || node.scenario.evidence_sql.iter().any(|s| {
                    evidence::operational_read(node, live, &ledger, Some(earlier.len()), s).is_err()
                })
                || evidence::operational_probe(node, live, &ledger, earlier.len(), causal_probe_sql)
                    .is_err()
                || commit_and_veto::check_pre_write_tables(
                    live,
                    earlier.len(),
                    &ledger,
                    pre_write_tables,
                    true,
                )
                .is_err()
            {
                return Ok(None);
            }
            if execute_sqlite_statement(&observed_db, strip_markdown_code_fence(sql))?
                != rows_affected
                || execute_sqlite_statement(&candidate_db, reference)? == 0
            {
                return Ok(None);
            }
            let got = TypedDbSnapshot::capture(&observed_db)?;
            let wanted = TypedDbSnapshot::capture(&candidate_db)?;
            if wanted == before
                || got == wanted
                || super::super::insert_matches_explicit_columns_with_custom_defaults(
                    reference, sql, live, &before, &wanted, &got,
                )
            {
                return Ok(None);
            }
            let invalid = commit_and_veto::timeline::check_intermediate_commits(
                &before,
                &wanted,
                &[before.diff(&got)],
                &schemas,
            );
            Ok(matches!(invalid, Err(F::IncorrectDbDiff))
                .then_some((reference, "requested_write_effect")))
        }
        _ => Ok(None),
    }
}
