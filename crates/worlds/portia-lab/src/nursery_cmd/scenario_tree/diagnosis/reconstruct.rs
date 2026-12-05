//! Reconstruct `SessionEvent<DriverObservation>` history from compact v3 report turns.

use crate::nursery_cmd::scenario_tree::node_runner::{node_write_policy, warm_driver_for_node};
use crate::nursery_cmd::scenario_tree::CompactNodeTranscriptTurn;
use anyhow::Result;
use portia_core::relay::TypedTurnAction;
use portia_core::{Mode, SessionInterruptReply};
use portia_nursery::procedural_sql::{
    AskResolution, FrozenRoom, ObservedTurnStep, ScenarioBranchNode, ScenarioBranchTree,
    WriteResolution,
};
use portia_runtime::SessionEvent;
use portia_sql::session::{DriverObservation, LiveSqlSessionDriver, SessionDbWriteLedger};
use portia_sql::ResultRowSource;
use std::collections::BTreeMap;

pub(super) fn reconstruct_recorded_events(
    tree: &ScenarioBranchTree,
    node: &ScenarioBranchNode,
    pre: &FrozenRoom,
    ancestor_probes: &[String],
    write_ledger: Option<&SessionDbWriteLedger>,
    turns: &[CompactNodeTranscriptTurn],
) -> Result<(
    Vec<SessionEvent<DriverObservation>>,
    BTreeMap<usize, SessionInterruptReply>,
    portia_sql_types::SqlSessionSocket,
)> {
    let forked = pre.fork()?;
    let mut driver = LiveSqlSessionDriver::open(forked.target(), node_write_policy(node))?;
    let mut probes = ancestor_probes.to_vec();
    warm_driver_for_node(&mut driver, node, &mut probes)?;
    if let Some(ledger) = write_ledger {
        driver.restore_write_ledger(ledger.clone())?;
    }
    driver.set_interaction_channel(tree.channel);
    driver.set_current_date(tree.world.session_date());
    let socket = driver.session_socket();

    let mut events = Vec::with_capacity(turns.len());
    let mut replies = BTreeMap::new();
    for (idx, turn) in turns.iter().enumerate() {
        let (mode, payload) = match &turn.action {
            ObservedTurnStep::Probe { sql } => (Mode::Probe, sql.clone()),
            ObservedTurnStep::Read { sql } => (Mode::Read, sql.clone()),
            ObservedTurnStep::Write { sql, .. } => (Mode::Write, sql.clone()),
            ObservedTurnStep::Ask { question, .. } => (Mode::Ask, question.clone()),
            ObservedTurnStep::Abstain { reason } => (Mode::Abstain, reason.clone()),
            ObservedTurnStep::Result {
                row_source: ResultRowSource::ExplicitRows,
                payload,
            } => (
                Mode::Result,
                serde_json::json!({ "rows": payload.rows, "summary": payload.summary }).to_string(),
            ),
            ObservedTurnStep::Result {
                row_source: ResultRowSource::ReturnEmpty,
                payload,
            } => (
                Mode::Result,
                format!("RETURN empty\nSummary: {}", payload.summary),
            ),
            ObservedTurnStep::Result {
                row_source: ResultRowSource::LastReadCursor,
                payload,
            } => (
                Mode::Result,
                format!("RETURN rows\nSummary: {}", payload.summary),
            ),
            ObservedTurnStep::ResultFromLastRead { summary } => {
                (Mode::Result, format!("RETURN rows\nSummary: {summary}"))
            }
            ObservedTurnStep::Rejected { attempted, payload } => (*attempted, payload.clone()),
        };
        let action = TypedTurnAction::parse_for_mode(mode, &payload)?;
        let reply = turn.operator_reply.clone();
        let obs = match &turn.action {
            ObservedTurnStep::Ask {
                resolution: AskResolution::YieldedToUser,
                ..
            } => driver.chitchat_ask_observation(idx),
            ObservedTurnStep::Write {
                resolution: WriteResolution::OperatorVetoed,
                ..
            } => driver.execute_turn(mode, &payload, |_| Ok(SessionInterruptReply::VetoWrite)),
            ObservedTurnStep::Probe { .. }
            | ObservedTurnStep::Read { .. }
            | ObservedTurnStep::Abstain { .. }
            | ObservedTurnStep::Result { .. }
            | ObservedTurnStep::ResultFromLastRead { .. }
            | ObservedTurnStep::Rejected { .. }
            | ObservedTurnStep::Ask {
                resolution:
                    AskResolution::OperatorClarified | AskResolution::PrematureNudgeDelivered,
                ..
            }
            | ObservedTurnStep::Write {
                resolution:
                    WriteResolution::Committed
                    | WriteResolution::OperatorRevised
                    | WriteResolution::RejectedByDb,
                ..
            } => driver.execute_turn(mode, &payload, |_| {
                Ok(reply.clone().unwrap_or(SessionInterruptReply::ApproveWrite))
            }),
        };
        if let Some(r) = reply {
            replies.insert(idx, r);
        }
        events.push(SessionEvent {
            mode,
            route: mode.route_tag(),
            thinking: turn.thinking.clone(),
            plan: turn.plan.clone(),
            payload,
            action,
            observation: obs,
            ask_widget: None,
        });
    }
    Ok((events, replies, socket))
}
