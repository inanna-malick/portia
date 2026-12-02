//! The teacher sees only the SQLite state and public turns preceding the historical fork.
use portia_nursery::procedural_sql::FrozenRoom;
use super::*;
use portia_compiler::cartridge_compile::gpu_fit::SqlRolloutGate;
use portia_nursery::procedural_sql::{
    assess_causal_ask_with_ancestry, evaluate_node_submission_with_ancestry, AskResolution,
    CausalAskAssessment, NodeOracleSpec, NodeSubmission, StepHarvestRole, TraceSteps,
    WriteResolution,
};
use portia_sql::session::{parse_sql_tool_response_wire, ParsedSqlToolResponse};

pub(super) fn classify(
    tree: &ScenarioBranchTree,
    node: &ScenarioBranchNode,
    driver: &LiveSqlSessionDriver,
    pre_sqlite: &Path,
    inherited: &[PublicRoomEvidence],
    earlier: &[EvidenceTurn],
    attempted: Mode,
) -> Result<Option<(SqlRolloutGate, Rule)>> {
    use SqlRolloutGate::*;
    let legal = driver.legal_modes()?;
    if driver.probed_table_names().is_empty() && legal.as_slice().contains(&Mode::Probe) {
        let prospective = if driver.catalog_discovered() {
            Rule::R2aProbeAfterCatalog
        } else {
            Rule::R1ProbeCatalogInitial
        };
        if node
            .reference_steps
            .iter()
            .any(|s| s.harvest_role == StepHarvestRole::Harvest(prospective))
        {
            return Ok(Some((Uninspected, prospective)));
        }
    }
    let Some(last) = earlier.last() else {
        return Ok(None);
    };
    let reply = last
        .observation
        .as_deref()
        .map(parse_sql_tool_response_wire)
        .transpose()
        .map_err(anyhow::Error::msg)?;
    if matches!(reply, Some(ParsedSqlToolResponse::Error { .. })) {
        let rule = match (&last.action, &node.oracle) {
            (
                ObservedTurnStep::Rejected {
                    attempted: Mode::Read,
                    ..
                },
                NodeOracleSpec::ReadQuery { reference_sql, .. },
            ) if driver.task().last_read.is_none()
                && portia_nursery::procedural_sql::query_wire_relation(
                    driver.backend(),
                    reference_sql,
                )
                .is_ok() =>
            {
                Rule::R3cReadRepairAfterSqlError
            }
            (
                ObservedTurnStep::Write {
                    resolution: WriteResolution::RejectedByDb,
                    ..
                },
                NodeOracleSpec::CommitWrite { committed_sql, .. },
            ) if !driver.session_socket().access.is_read_only()
                && node.reference_steps.iter().any(|s| {
                    s.harvest_role == StepHarvestRole::Harvest(Rule::R8cWriteRepairAfterSqlError)
                })
                && portia_nursery::procedural_sql::execute_sqlite_statement(
                    &driver.backend().clone_sqlite_isolated()?,
                    committed_sql,
                )
                .is_ok_and(|n| n > 0) =>
            {
                Rule::R8cWriteRepairAfterSqlError
            }
            _ => return Ok(None),
        };
        if legal.as_slice().contains(&rule.expected_mode::<Mode>()) {
            return Ok(Some((SqlRejection, rule)));
        }
        return Ok(None);
    }
    // The action chosen at this fork is used only to identify an actual read spin.
    // Its result never participates in the warrant.
    if attempted != Mode::Read {
        return Ok(None);
    }
    let (
        Some(sql),
        Some(cursor),
        Some(ParsedSqlToolResponse::ReadOk {
            rows_truncated: false,
            relation,
            ..
        }),
    ) = (last.action.read(), driver.task().last_read.as_ref(), reply)
    else {
        return Ok(None);
    };
    if !cursor.completeness.is_complete()
        || cursor.db_version != driver.db_version()
        || cursor.sql.as_deref() != Some(sql.trim())
    {
        return Ok(None);
    }
    let physical = portia_nursery::procedural_sql::query_wire_relation(driver.backend(), sql)?;
    if physical.rows != relation.rows
        || (!relation.columns.is_empty() && physical.columns != relation.columns)
    {
        return Ok(None);
    }
    let ancestry = tree.ancestors_of(node.node_id())?;
    let mut warranted = std::collections::BTreeSet::new();
    for step in &node.reference_steps {
        let StepHarvestRole::Harvest(rule) = step.harvest_role else {
            continue;
        };
        if !legal.as_slice().contains(&step.mode) {
            continue;
        }
        let candidate = match step.mode {
            Mode::Result => {
                let keys = portia_runtime::allocate_unique_json_column_keys(&physical.columns);
                let rows = physical
                    .rows
                    .iter()
                    .map(|r| {
                        portia_sql::ResultRowObject::try_from(
                            keys.iter()
                                .cloned()
                                .zip(r.iter().cloned())
                                .collect::<Vec<_>>(),
                        )
                    })
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                ObservedTurnStep::Result {
                    row_source: if physical.rows.is_empty() {
                        portia_sql::ResultRowSource::ReturnEmpty
                    } else {
                        portia_sql::ResultRowSource::LastReadCursor
                    },
                    payload: portia_sql::ResultPayload {
                        verified_sql: Some(sql.to_owned()),
                        rows,
                        summary: "Completed request.".into(),
                    },
                }
            }
            Mode::Ask if rule == Rule::R6AskAmbiguousCandidates => {
                let assessed = assess_causal_ask_with_ancestry(
                    &tree.world,
                    driver.backend(),
                    node,
                    inherited,
                    earlier,
                    &step.payload,
                    &ancestry,
                );
                if matches!(
                    assessed,
                    CausalAskAssessment::Required | CausalAskAssessment::Confirmed { .. }
                ) && !earlier.iter().any(|t| {
                    matches!(
                        t.action,
                        ObservedTurnStep::Ask {
                            resolution: AskResolution::OperatorClarified,
                            ..
                        }
                    )
                }) {
                    warranted.insert(rule);
                }
                continue;
            }
            Mode::Abstain => ObservedTurnStep::accepted(Mode::Abstain, &step.payload),
            _ => continue,
        };
        let mut trial = earlier.to_vec();
        trial.push(EvidenceTurn::from_recorded(candidate, ""));
        if evaluate_node_submission_with_ancestry(
            &tree.world,
            node,
            NodeSubmission::TurnTrace {
                steps: TraceSteps::Recorded(&trial),
                inherited_history: inherited,
                pre_state: Some(&FrozenRoom::sqlite_path(pre_sqlite)),
                post_state: driver.backend().target().sqlite_file_path().as_deref().map(FrozenRoom::sqlite_path).as_ref(),
            },
            &ancestry,
        )
        .is_pass()
        {
            warranted.insert(rule);
        }
    }
    let mut unique = warranted.into_iter();
    Ok(unique
        .next()
        .filter(|_| unique.next().is_none())
        .map(|rule| (SettledRead, rule)))
}
