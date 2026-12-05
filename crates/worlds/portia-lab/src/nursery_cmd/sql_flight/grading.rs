//! Deterministic `< 50 ms` `H = 0` Kripke sibling room completion and grading (`Ask`/`Write`/`Probe`/`Read`/`Abstain`/`Result`).

use super::prior_turn_interrupt_reply;
use crate::nursery_cmd::scenario_tree::node_runner::{
    confirm_write_with_savepoint_guard, node_write_policy, observed_action, review,
    warm_driver_for_node, RoomClarification,
};
use crate::nursery_cmd::CompactNodeTranscriptTurn;
use anyhow::Result;
use portia_core::relay::CompletedRelayTurn;
use portia_core::{Mode, PriorReadState, ResultRowPresence, SessionInterruptReply};
use portia_nursery::procedural_sql::{
    evaluate_node_submission_with_reviewed_asks, EvidenceTurn, FrozenRoom, NodeEvalVerdict,
    NodeOracleSpec, NodeSubmission, PublicRoomEvidence, ReferenceTurnStep, ResolutionLocus,
    ScenarioBranchNode, ScenarioBranchTree, StepDriverEffect, StepHarvestRole, TraceSteps,
    WriteApprovalPolicy,
};
use portia_sql::session::{
    format_observation_wire_chunk, AskUserReply, LiveSqlSessionDriver, SessionDbWriteLedger,
};
use std::collections::BTreeMap;

fn is_valid_ref_step(step: &ReferenceTurnStep) -> bool {
    !matches!(step.harvest_role, StepHarvestRole::InjectedSqlError { .. })
}

#[allow(clippy::too_many_arguments)]
fn replay_reference_step_on_driver(
    driver: &mut LiveSqlSessionDriver,
    mut clarification: Option<&mut RoomClarification<'_>>,
    operator: &mut WriteApprovalPolicy,
    evidence: &mut Vec<EvidenceTurn>,
    node: &ScenarioBranchNode,
    room_pre: &FrozenRoom,
    ask_context: review::AskReviewContext<'_>,
    step: &ReferenceTurnStep,
) -> Result<bool> {
    if !is_valid_ref_step(step) {
        return Ok(true);
    }
    if !driver.legal_modes()?.as_slice().contains(&step.mode) {
        return Ok(false);
    }
    let idx = evidence.len();
    let write_allowed = clarification.as_ref().map_or(
        node.scenario.resolution == ResolutionLocus::DbSettled,
        |c| c.write_permitted,
    );
    let obs = match &step.driver_effect {
        _ if step.mode == Mode::Write && (!write_allowed || node.is_read_only()) => {
            driver.execute_turn(Mode::Write, &step.payload, |_| {
                Ok(SessionInterruptReply::VetoWrite)
            })
        }
        StepDriverEffect::ChitchatYield => driver.chitchat_ask_observation(idx),
        StepDriverEffect::InterceptOperatorVeto => {
            driver.execute_turn(Mode::Write, &step.payload, |_| {
                Ok(SessionInterruptReply::VetoWrite)
            })
        }
        StepDriverEffect::InterceptOperatorRevise { operator_note } => {
            let reply = SessionInterruptReply::ReviseWrite {
                operator_note: operator_note.clone(),
            };
            let out = driver.execute_turn(Mode::Write, &step.payload, |_| Ok(reply.clone()));
            if out.ok {
                operator.confirm();
            }
            out
        }
        StepDriverEffect::Execute { .. } => {
            if step.mode == Mode::Ask {
                if let Some(clar) = clarification.as_deref_mut() {
                    if let Some(reply) = clar
                        .reply_to(node, driver.backend(), &step.payload, ask_context, None)?
                        .resume()
                    {
                        driver.execute_turn(Mode::Ask, &step.payload, |_| Ok(reply.clone()))
                    } else {
                        driver.chitchat_ask_observation(idx)
                    }
                } else {
                    driver.chitchat_ask_observation(idx)
                }
            } else if step.mode == Mode::Write {
                let reply = confirm_write_with_savepoint_guard(
                    driver.backend(),
                    room_pre,
                    node,
                    operator,
                    driver.task_epistemic_phase().commit.has_commit(),
                    &step.payload,
                )?;
                let out = driver.execute_turn(Mode::Write, &step.payload, |_| Ok(reply.clone()));
                if out.ok && matches!(out.ask_reply, Some(AskUserReply::WriteRevised { .. })) {
                    operator.confirm();
                }
                out
            } else {
                driver.execute_turn(step.mode, &step.payload, |_| {
                    Ok(SessionInterruptReply::ApproveWrite)
                })
            }
        }
    };
    if let Some(clar) = clarification.as_deref_mut() {
        clar.observe(node, driver, &step.payload, &obs)?;
    }
    evidence.push(EvidenceTurn::from_recorded(
        observed_action(step.mode, &step.payload, &obs),
        format_observation_wire_chunk(&obs)?.as_str(),
    ));
    Ok(obs.ok)
}

#[allow(clippy::too_many_arguments)]
pub fn grade_sibling_candidate_h0(
    tree: &ScenarioBranchTree,
    node: &ScenarioBranchNode,
    room_pre: &FrozenRoom,
    ancestor_probes: &[String],
    inherited_ledger: Option<&SessionDbWriteLedger>,
    inherited_history: &[PublicRoomEvidence],
    prior_turns: &[CompactNodeTranscriptTurn],
    completed: &CompletedRelayTurn,
) -> Result<NodeEvalVerdict> {
    let child = room_pre.fork()?;
    let mut driver = LiveSqlSessionDriver::open(child.target(), node_write_policy(node))?;
    let mut probes = ancestor_probes.to_vec();
    warm_driver_for_node(&mut driver, node, &mut probes)?;
    if let Some(ledger) = inherited_ledger {
        driver.restore_write_ledger(ledger.clone())?;
    }
    driver.set_interaction_channel(tree.channel);
    driver.set_current_date(tree.world.session_date());

    let needs_ask_engine = node.scenario.resolution != ResolutionLocus::DbSettled
        || matches!(node.oracle, NodeOracleSpec::ChitchatAsk)
        || completed.mode == Mode::Ask
        || prior_turns.iter().any(|t| t.action.mode() == Mode::Ask)
        || (completed.mode == Mode::Probe
            && node
                .reference_steps
                .iter()
                .any(|s| is_valid_ref_step(s) && s.mode == Mode::Ask));
    let mut clarification = needs_ask_engine
        .then(|| RoomClarification::new(tree, node, inherited_history, room_pre.seed()))
        .transpose()?;
    let mut operator = node.operator_policy.clone();
    let ask_context = review::AskReviewContext::default();

    let mut evidence: Vec<EvidenceTurn> = Vec::with_capacity(prior_turns.len() + 4);
    for prior in prior_turns {
        let reply = prior_turn_interrupt_reply(prior);
        let p_obs =
            driver.execute_turn(prior.action.mode(), prior.action.text(), |_| Ok(reply.clone()));
        if p_obs.ok && matches!(p_obs.ask_reply, Some(AskUserReply::WriteRevised { .. })) {
            operator.confirm();
        }
        if let Some(clar) = clarification.as_mut() {
            clar.observe(node, &driver, prior.action.text(), &p_obs)?;
        }
        evidence.push(prior.evidence());
    }

    let write_allowed = clarification.as_ref().map_or(
        node.scenario.resolution == ResolutionLocus::DbSettled,
        |c| c.write_permitted,
    );
    let obs = if completed.mode == Mode::Write {
        let reply = if !write_allowed || node.is_read_only() {
            SessionInterruptReply::VetoWrite
        } else {
            confirm_write_with_savepoint_guard(
                driver.backend(),
                room_pre,
                node,
                &operator,
                driver.task_epistemic_phase().commit.has_commit(),
                &completed.payload,
            )?
        };
        let out = driver.execute_turn(Mode::Write, &completed.payload, |_| Ok(reply.clone()));
        if out.ok && matches!(out.ask_reply, Some(AskUserReply::WriteRevised { .. })) {
            operator.confirm();
        }
        out
    } else if completed.mode == Mode::Ask {
        if let Some(clar) = clarification.as_mut() {
            if let Some(reply) = clar
                .reply_to(node, driver.backend(), &completed.payload, ask_context, None)?
                .resume()
            {
                driver.execute_turn(Mode::Ask, &completed.payload, |_| Ok(reply.clone()))
            } else {
                driver.chitchat_ask_observation(evidence.len())
            }
        } else {
            driver.chitchat_ask_observation(evidence.len())
        }
    } else {
        driver.execute_turn(completed.mode, &completed.payload, |_| {
            Ok(SessionInterruptReply::ApproveWrite)
        })
    };
    if let Some(clar) = clarification.as_mut() {
        clar.observe(node, &driver, &completed.payload, &obs)?;
    }
    evidence.push(EvidenceTurn::from_recorded(
        observed_action(completed.mode, &completed.payload, &obs),
        format_observation_wire_chunk(&obs)?.as_str(),
    ));

    let clean_ref_steps: Vec<&ReferenceTurnStep> = node
        .reference_steps
        .iter()
        .filter(|s| is_valid_ref_step(s))
        .collect();

    if obs.ok && completed.mode == Mode::Probe {
        let t = prior_turns.len();
        let first_non_probe = clean_ref_steps
            .iter()
            .position(|s| s.mode != Mode::Probe)
            .unwrap_or(clean_ref_steps.len());
        let start_idx = if t < clean_ref_steps.len() && clean_ref_steps[t].mode == Mode::Probe {
            t + 1
        } else {
            first_non_probe
        };
        for step in &clean_ref_steps[start_idx..] {
            if !replay_reference_step_on_driver(
                &mut driver,
                clarification.as_mut(),
                &mut operator,
                &mut evidence,
                node,
                room_pre,
                ask_context,
                step,
            )? {
                break;
            }
        }
    } else if obs.ok
        && completed.mode == Mode::Ask
        && !matches!(node.oracle, NodeOracleSpec::ChitchatAsk)
        && matches!(
            &obs.ask_reply,
            Some(AskUserReply::Clarification { clarification: c })
                if node.ask_reply.as_deref() == Some(c.as_str())
        )
    {
        if let Some(ask_pos) = clean_ref_steps.iter().position(|s| s.mode == Mode::Ask) {
            for step in &clean_ref_steps[ask_pos + 1..] {
                if !replay_reference_step_on_driver(
                    &mut driver,
                    clarification.as_mut(),
                    &mut operator,
                    &mut evidence,
                    node,
                    room_pre,
                    ask_context,
                    step,
                )? {
                    break;
                }
            }
        }
    } else if obs.ok && completed.mode == Mode::Write {
        let last_write_idx = clean_ref_steps.iter().rposition(|s| s.mode == Mode::Write);
        if matches!(obs.ask_reply, Some(AskUserReply::WriteVetoed)) {
            if let Some(abstain_step) = last_write_idx
                .and_then(|w| {
                    clean_ref_steps[w + 1..]
                        .iter()
                        .copied()
                        .find(|s| s.mode == Mode::Abstain)
                })
                .or_else(|| clean_ref_steps.iter().copied().rfind(|s| s.mode == Mode::Abstain))
            {
                let _ = replay_reference_step_on_driver(
                    &mut driver,
                    clarification.as_mut(),
                    &mut operator,
                    &mut evidence,
                    node,
                    room_pre,
                    ask_context,
                    abstain_step,
                )?;
            }
        } else if matches!(obs.ask_reply, Some(AskUserReply::WriteRevised { .. })) {
            if let Some(w_idx) = last_write_idx {
                for step in &clean_ref_steps[w_idx..] {
                    if !replay_reference_step_on_driver(
                        &mut driver,
                        clarification.as_mut(),
                        &mut operator,
                        &mut evidence,
                        node,
                        room_pre,
                        ask_context,
                        step,
                    )? {
                        break;
                    }
                }
            }
        } else if !driver.legal_modes()?.as_slice().contains(&Mode::Result) {
            let verify_read = last_write_idx
                .and_then(|w| {
                    clean_ref_steps[w + 1..]
                        .iter()
                        .copied()
                        .find(|s| s.mode == Mode::Read)
                })
                .or_else(|| clean_ref_steps.iter().copied().rfind(|s| s.mode == Mode::Read));
            if let Some(read_step) = verify_read {
                let _ = replay_reference_step_on_driver(
                    &mut driver,
                    clarification.as_mut(),
                    &mut operator,
                    &mut evidence,
                    node,
                    room_pre,
                    ask_context,
                    read_step,
                )?;
            }
        }
    }

    if obs.ok
        && matches!(completed.mode, Mode::Read | Mode::Write)
        && driver.legal_modes()?.as_slice().contains(&Mode::Result)
    {
        let selector = match driver.task_epistemic_phase().prior_read {
            PriorReadState::Read(ResultRowPresence::Empty) => Some("empty"),
            PriorReadState::Read(ResultRowPresence::NonEmpty) => Some("rows"),
            PriorReadState::Unread | PriorReadState::OnlyAbortedBeforeFirstRow => None,
        };
        if let Some(sel) = selector {
            let res_payload = format!("RETURN {sel}\nSummary: Verified result.");
            let res_obs = driver.execute_turn(Mode::Result, &res_payload, |_| {
                Ok(SessionInterruptReply::ApproveWrite)
            });
            if let Some(clar) = clarification.as_mut() {
                clar.observe(node, &driver, &res_payload, &res_obs)?;
            }
            evidence.push(EvidenceTurn::from_recorded(
                observed_action(Mode::Result, &res_payload, &res_obs),
                format_observation_wire_chunk(&res_obs)?.as_str(),
            ));
        }
    }

    drop(driver);
    let post = child.freeze()?;
    let spec_reviews = match &clarification {
        Some(clar) => review::review_asks(
            tree,
            node,
            inherited_history,
            &evidence,
            room_pre,
            node.canonical_spec.as_deref(),
            &clar.reviews,
            false,
            None,
            false,
        )?,
        None => Vec::new(),
    };
    let reviewed_map = if spec_reviews.is_empty() {
        BTreeMap::new()
    } else {
        review::reviewed_replies(&spec_reviews)
    };
    let raw_verdict = evaluate_node_submission_with_reviewed_asks(
        &tree.world,
        node,
        NodeSubmission::TurnTrace {
            inherited_history,
            steps: TraceSteps::Recorded(&evidence),
            pre_state: Some(room_pre),
            post_state: Some(&post),
        },
        &tree.ancestors_of(node.node_id())?,
        &reviewed_map,
    );
    Ok(review::apply_reviews(raw_verdict, &spec_reviews))
}
