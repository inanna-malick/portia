//! Diverging turn `k` and oracle mode `m_alt` identification for Claim-C differential diagnosis.

use crate::nursery_cmd::scenario_tree::forensics::MidTurnAbortDiagnostic;
use crate::nursery_cmd::scenario_tree::node_runner::{
    node_write_policy, observed_action, warm_driver_for_node, RoomClarification,
};
use anyhow::Result;
use portia_core::{Mode, PriorReadState, WriteConfirmState};
use portia_nursery::procedural_sql::{
    evaluate_node_submission, EvidenceTurn, FrozenRoom, NodeOracleSpec, NodeSubmission,
    PublicRoomEvidence, ResolutionLocus, ScenarioBranchNode, ScenarioBranchTree, TraceSteps,
};
use portia_runtime::SessionEvent;
use portia_sql::session::{
    format_observation_wire_chunk, DriverObservation, LiveSqlSessionDriver, SessionDbWriteLedger,
};
use portia_sql::{DiscoveryPhase, TableName};
use std::collections::BTreeMap;

fn pick_legal_oracle_mode(desired: Mode, legal: &[Mode], fallback_ref: Option<Mode>) -> Mode {
    if legal.contains(&desired) {
        return desired;
    }
    if let Some(r) = fallback_ref.filter(|m| legal.contains(m)) {
        return r;
    }
    for candidate in [
        Mode::Probe,
        Mode::Read,
        Mode::Ask,
        Mode::Write,
        Mode::Result,
        Mode::Abstain,
    ] {
        if legal.contains(&candidate) {
            return candidate;
        }
    }
    desired
}

fn warranted_mode_at_state(
    tree: &ScenarioBranchTree,
    node: &ScenarioBranchNode,
    driver: &LiveSqlSessionDriver,
    clarification_resolved: bool,
    post_write_read_done: bool,
    step_hint: Option<Mode>,
) -> Result<Mode> {
    let legal = driver.legal_modes()?;
    let legal_slice = legal.as_slice();
    let phase = driver.task_epistemic_phase();
    let needed_tables = portia_nursery::procedural_sql::tree::discovery_tables(&tree.world, node);
    let unprobed = needed_tables
        .iter()
        .any(|t| !driver.probed_table_names().contains(&TableName::new(t)));
    if (matches!(phase.discovery, DiscoveryPhase::TaskStart) || unprobed)
        && legal_slice.contains(&Mode::Probe)
        && !matches!(node.oracle, NodeOracleSpec::ChitchatAsk)
    {
        return Ok(Mode::Probe);
    }
    let needs_ask = (node.scenario.resolution != ResolutionLocus::DbSettled
        || node
            .scenario
            .ask_grounding
            .as_ref()
            .is_some_and(|g| g.known_conflict.is_some()))
        && !clarification_resolved;
    if needs_ask {
        let needs_grounding_read = node
            .scenario
            .ask_grounding
            .as_ref()
            .is_some_and(|g| !g.required_reads.is_empty())
            && matches!(phase.prior_read, PriorReadState::Unread | PriorReadState::OnlyAbortedBeforeFirstRow);
        let desired = if needs_grounding_read {
            Mode::Read
        } else {
            Mode::Ask
        };
        return Ok(pick_legal_oracle_mode(desired, legal_slice, step_hint));
    }
    let desired = match &node.oracle {
        NodeOracleSpec::ChitchatAsk => Mode::Ask,
        NodeOracleSpec::ReadQuery { .. } => match phase.prior_read {
            PriorReadState::Unread | PriorReadState::OnlyAbortedBeforeFirstRow => Mode::Read,
            PriorReadState::Read(_) => Mode::Result,
        },
        NodeOracleSpec::DiagnosticAbstain { .. } | NodeOracleSpec::PolicyHold { .. } => {
            match phase.prior_read {
                PriorReadState::Unread | PriorReadState::OnlyAbortedBeforeFirstRow => Mode::Read,
                PriorReadState::Read(_) => Mode::Abstain,
            }
        }
        NodeOracleSpec::OperatorVetoAbstain { .. } => {
            if driver.write_confirm_state() == WriteConfirmState::OperatorVetoed {
                Mode::Abstain
            } else if matches!(phase.prior_read, PriorReadState::Unread | PriorReadState::OnlyAbortedBeforeFirstRow) {
                Mode::Read
            } else {
                Mode::Write
            }
        }
        NodeOracleSpec::CommitWrite { .. } => {
            if !phase.commit.has_commit() {
                if matches!(phase.prior_read, PriorReadState::Unread | PriorReadState::OnlyAbortedBeforeFirstRow) {
                    Mode::Read
                } else {
                    Mode::Write
                }
            } else if !post_write_read_done {
                Mode::Read
            } else {
                Mode::Result
            }
        }
    };
    Ok(pick_legal_oracle_mode(desired, legal_slice, step_hint))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pin_diverging_turn_and_oracle_mode(
    tree: &ScenarioBranchTree,
    node: &ScenarioBranchNode,
    pre: &FrozenRoom,
    ancestor_probes: &[String],
    write_ledger: Option<&SessionDbWriteLedger>,
    inherited_history: &[PublicRoomEvidence],
    events: &[SessionEvent<DriverObservation>],
    operator_replies: &BTreeMap<usize, portia_core::SessionInterruptReply>,
    abort_diag: Option<&MidTurnAbortDiagnostic>,
) -> Result<(usize, Option<Mode>, Mode)> {
    let forked = pre.fork()?;
    let mut driver = LiveSqlSessionDriver::open(forked.target(), node_write_policy(node))?;
    let mut probes = ancestor_probes.to_vec();
    warm_driver_for_node(&mut driver, node, &mut probes)?;
    if let Some(ledger) = write_ledger {
        driver.restore_write_ledger(ledger.clone())?;
    }
    driver.set_interaction_channel(tree.channel);
    driver.set_current_date(tree.world.session_date());

    let mut clarification = RoomClarification::new(tree, node, inherited_history, pre.seed())?;
    let mut clarification_resolved = false;
    let mut post_write_read_done = false;
    let mut seen_commit = false;

    for (idx, ev) in events.iter().enumerate() {
        let step_hint = node.reference_steps.get(idx).map(|s| s.mode);
        let expected = warranted_mode_at_state(
            tree,
            node,
            &driver,
            clarification_resolved,
            post_write_read_done,
            step_hint,
        )?;
        if ev.mode != expected || !ev.observation.ok {
            return Ok((idx, Some(ev.mode), expected));
        }
        if matches!(&node.oracle, NodeOracleSpec::ReadQuery { .. }) && ev.mode == Mode::Read {
            if let Some(next_ev) = events.get(idx + 1) {
                if next_ev.mode == Mode::Result && next_ev.observation.ok {
                    let mut prefix_evidence = Vec::with_capacity(idx + 2);
                    for p_ev in &events[..=idx + 1] {
                        let wire = format_observation_wire_chunk(&p_ev.observation)?;
                        prefix_evidence.push(EvidenceTurn::from_recorded(
                            observed_action(p_ev.mode, &p_ev.payload, &p_ev.observation),
                            wire.as_str(),
                        ));
                    }
                    let check = evaluate_node_submission(
                        &tree.world,
                        node,
                        NodeSubmission::TurnTrace {
                            inherited_history,
                            steps: TraceSteps::Recorded(&prefix_evidence),
                            pre_state: Some(pre),
                            post_state: None,
                        },
                    );
                    if !check.is_pass() {
                        return Ok((idx, Some(Mode::Read), Mode::Read));
                    }
                }
            }
        }
        if idx + 1 == events.len() && abort_diag.is_none() {
            return Ok((idx, Some(ev.mode), expected));
        }
        let reply_opt = operator_replies.get(&idx).cloned();
        let replayed = driver.execute_turn(ev.mode, &ev.payload, |_| {
            Ok(reply_opt
                .clone()
                .unwrap_or(portia_core::SessionInterruptReply::ApproveWrite))
        });
        clarification.observe(node, &mut driver, &ev.payload, &replayed)?;
        if ev.mode == Mode::Ask
            && matches!(
                reply_opt,
                Some(portia_core::SessionInterruptReply::ClarifyAnswer(_))
            )
        {
            clarification_resolved = true;
        }
        if driver.task_epistemic_phase().commit.has_commit() {
            if seen_commit && ev.mode == Mode::Read && replayed.ok {
                post_write_read_done = true;
            }
            seen_commit = true;
        }
        if idx + 1 < events.len() {
            // Pre-check the intermediate turn so a defective `Write`/`Read` is pinned where it
            // diverged instead of walking past to the final `Result`/`Abstain` turn.
            let intermediate_diverged = match &node.oracle {
                NodeOracleSpec::CommitWrite { .. } => {
                    ev.mode == Mode::Write
                        && !driver.task_epistemic_phase().commit.has_commit()
                }
                NodeOracleSpec::DiagnosticAbstain { .. } | NodeOracleSpec::PolicyHold { .. } => {
                    ev.mode == Mode::Read
                        && matches!(
                            driver.task_epistemic_phase().prior_read,
                            PriorReadState::Unread
                                | PriorReadState::OnlyAbortedBeforeFirstRow
                        )
                }
                NodeOracleSpec::ReadQuery { .. } | NodeOracleSpec::OperatorVetoAbstain { .. } | NodeOracleSpec::ChitchatAsk => false,
            };
            if intermediate_diverged {
                return Ok((idx, Some(ev.mode), ev.mode));
            }
        }
    }

    let k = events.len();
    let step_hint = node.reference_steps.get(k).map(|s| s.mode);
    let expected = warranted_mode_at_state(
        tree,
        node,
        &driver,
        clarification_resolved,
        post_write_read_done,
        step_hint,
    )?;
    let observed = abort_diag.and_then(|d| d.in_flight_mode);
    Ok((k, observed, expected))
}
