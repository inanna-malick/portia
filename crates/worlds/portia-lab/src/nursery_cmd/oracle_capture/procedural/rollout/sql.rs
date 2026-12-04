use super::{
    EvidenceTurn, LiveSqlSessionDriver, PublicRoomEvidence, Result, RolloutCorrection,
    ScenarioBranchNode, ScenarioBranchTree,
};
use crate::nursery_cmd::scenario_tree::CompactNodeTranscriptTurn;
use portia_core::SessionInterruptReply;
use portia_nursery::procedural_sql::{ObservedTurnStep, WriteResolution};
use std::path::Path;

#[allow(clippy::too_many_arguments)]
pub(super) fn correction(
    tree: &ScenarioBranchTree,
    node: &ScenarioBranchNode,
    driver: &LiveSqlSessionDriver,
    pre_sqlite: &Path,
    inherited: &[PublicRoomEvidence],
    earlier: &[EvidenceTurn],
    turn: &CompactNodeTranscriptTurn,
    next: Option<&CompactNodeTranscriptTurn>,
    payload: &str,
) -> Result<Option<RolloutCorrection>> {
    if turn.action.text().trim() != payload.trim()
        || !matches!(
            (&turn.operator_reply, &turn.action),
            (None, _)
                | (
                    Some(SessionInterruptReply::ApproveWrite),
                    ObservedTurnStep::Write {
                        resolution: WriteResolution::Committed,
                        ..
                    }
                )
        )
    {
        return Ok(None);
    }
    let observed = EvidenceTurn::from_recorded(turn.action.clone(), &turn.observation);
    Ok(
        portia_nursery::procedural_sql::verified_sql_payload_correction(
            tree,
            node,
            driver,
            &portia_nursery::procedural_sql::FrozenRoom::sqlite_path(pre_sqlite),
            inherited,
            earlier,
            &observed,
            next.map(|next| &next.action),
        )?
        .map(|(reference, property)| RolloutCorrection {
            reference_payload: reference.to_owned(),
            property: property.to_owned(),
        }),
    )
}

#[cfg(test)]
#[test]
fn rollout_sql_replays_explicit_approval_only_when_it_matches_the_applied_write() -> Result<()> {
    use portia_core::{Mode, SessionWritePolicy};
    use portia_nursery::procedural_sql::{
        tree::try_operational_tree, CausalWorldState, DbProjectionOp, InteractionChannel,
        NodeOracleSpec, ProceduralSqlWorld, WorldPartition,
    };
    let world = ProceduralSqlWorld::from_causal(
        WorldPartition::CalibrationTrain,
        77,
        CausalWorldState {
            projection: DbProjectionOp::Rollup {
                retry_fanout: false,
                period_closed: false,
            },
            disturbances: Default::default(),
            operational_rows: 24.try_into()?,
        },
    );
    let tree = try_operational_tree(world, InteractionChannel::HumanColleague, 0)?;
    let (node, sql, read) = tree
        .nodes
        .iter()
        .find_map(|n| match &n.oracle {
            NodeOracleSpec::CommitWrite {
                committed_sql,
                causal_probe_sql,
                ..
            } => Some((n, committed_sql, causal_probe_sql)),
            _ => None,
        })
        .unwrap();
    let driver = |policy| -> Result<LiveSqlSessionDriver> {
        let mut driver = tree.world.open_session_driver_with_policy(policy, &[])?;
        driver.mark_all_tables_probed()?;
        assert!(driver.execute_turn(Mode::Read, read, |_| unreachable!()).ok);
        Ok(driver)
    };
    let mut recorded = driver(SessionWritePolicy::ConfirmWrites)?;
    let observed = recorded.execute_turn(Mode::Write, sql, |_| {
        Ok(SessionInterruptReply::ApproveWrite)
    });
    assert!(observed.ok && observed.rows_affected > 0);
    let mut turn = CompactNodeTranscriptTurn {
        thinking_budget_forced: false,
        action: ObservedTurnStep::accepted(Mode::Write, sql.as_str()),
        observation: portia_sql::session::format_observation_wire_chunk(&observed)?.into(),
        thinking: String::new(),
        plan: String::new(),
        operator_reply: Some(SessionInterruptReply::VetoWrite),
    };
    let mut replay = driver(SessionWritePolicy::ConfirmWrites)?;
    assert!(super::replay::execute(&mut replay, &turn, sql, 0, None, node).is_err());
    turn.operator_reply = Some(SessionInterruptReply::ApproveWrite);
    assert!(super::replay::execute(
        &mut driver(SessionWritePolicy::YoloWrites)?,
        &turn,
        sql,
        0,
        None,
        node
    )
    .is_err());
    super::replay::execute(&mut replay, &turn, sql, 0, None, node)
}
