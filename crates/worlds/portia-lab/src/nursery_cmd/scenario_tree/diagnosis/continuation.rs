//! Trial continuation rollouts and `H = 0` grading for Claim-C interventions.

use crate::nursery_cmd::scenario_tree::node_runner::{
    confirm_write_with_savepoint_guard, node_write_policy, observed_action, review,
    warm_driver_for_node, RoomClarification,
};
use anyhow::Result;
use portia_core::relay::RelayPhase;
use portia_nursery::procedural_sql::{
    evaluate_node_submission_with_reviewed_asks, EvidenceTurn, FrozenRoom, NodeSubmission,
    PublicRoomEvidence, ScenarioBranchNode, ScenarioBranchTree, TraceSteps,
};
use portia_runtime::{
    AskChitchatPolicy, AskWidgetKind, CaptureRequest, EpisodeConfig, EpisodeMachine,
    EpisodeSpanKind, EpisodeStreamEvent, EpisodeWireSpan, EpisodeYield, ForcedModeAtTurn,
    RecordedThinkingPrefix, SessionEvent, SessionResetPolicy, TurnDecodePolicy, WorkerTransport,
};
use portia_sql::session::{
    format_observation_wire_chunk, AskUserReply, DriverObservation, LiveSqlSessionDriver,
    SessionDbWriteLedger,
};
use std::collections::BTreeMap;

pub(super) fn extract_recorded_thinking_for_turn(
    live_spans: &[EpisodeWireSpan],
    ui_turn_index: usize,
    think_close_tid: u32,
) -> Option<RecordedThinkingPrefix> {
    let mut body_ids = Vec::new();
    let mut body_text = String::new();
    let mut saw_thinking = false;
    let mut forced = false;
    for span in live_spans {
        let EpisodeSpanKind::AssistantRelaySpan {
            turn_index, phase, ..
        } = span.kind
        else {
            continue;
        };
        if turn_index != ui_turn_index || phase != RelayPhase::ThinkingBody {
            continue;
        }
        saw_thinking = true;
        if span.thinking_budget_forced {
            forced = true;
        } else if let Some(stripped) = span.text.strip_suffix("</think>") {
            if span.token_ids.last() == Some(&think_close_tid) {
                body_ids.extend_from_slice(&span.token_ids[..span.token_ids.len() - 1]);
                body_text.push_str(stripped);
            } else {
                return None;
            }
        } else {
            body_ids.extend_from_slice(&span.token_ids);
            body_text.push_str(&span.text);
        }
    }
    saw_thinking.then_some(RecordedThinkingPrefix {
        body_token_ids: body_ids,
        body_text,
        close_token_id: think_close_tid,
        thinking_budget_forced: forced,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_trial_continuation<W: WorkerTransport + ?Sized>(
    tree: &ScenarioBranchTree,
    node: &ScenarioBranchNode,
    pre: &FrozenRoom,
    ancestor_probes: &[String],
    write_ledger: Option<&SessionDbWriteLedger>,
    inherited_history: &[PublicRoomEvidence],
    prior_events: &[SessionEvent<DriverObservation>],
    prior_replies: &BTreeMap<usize, portia_core::SessionInterruptReply>,
    room_prefix_spans: &[EpisodeWireSpan],
    has_ancestor_tool_obs: bool,
    turn_budget: usize,
    decode_policy: TurnDecodePolicy,
    grading_mode: crate::nursery_cmd::scenario_tree::rubric::GradingMode,
    ask_context: review::AskReviewContext<'_>,
    forced_mode: Option<ForcedModeAtTurn>,
    worker: &mut W,
) -> Result<bool> {
    let child = pre.fork()?;
    let mut driver = LiveSqlSessionDriver::open(child.target(), node_write_policy(node))?;
    let mut probes = ancestor_probes.to_vec();
    warm_driver_for_node(&mut driver, node, &mut probes)?;
    if let Some(ledger) = write_ledger {
        driver.restore_write_ledger(ledger.clone())?;
    }
    driver.set_interaction_channel(tree.channel);
    driver.set_current_date(tree.world.session_date());
    let state_version_before = driver.state_version();

    let mut clarification = RoomClarification::new(tree, node, inherited_history, pre.seed())?;
    let mut operator = node.operator_policy.clone();
    let mut operator_replies = BTreeMap::new();
    for (idx, ev) in prior_events.iter().enumerate() {
        let reply_opt = prior_replies.get(&idx).cloned();
        let obs = driver.execute_turn(ev.mode, &ev.payload, |_| {
            Ok(reply_opt
                .clone()
                .unwrap_or(portia_core::SessionInterruptReply::ApproveWrite))
        });
        if let Some(reply) = reply_opt {
            if matches!(obs.ask_reply, Some(AskUserReply::WriteRevised { .. })) {
                operator.confirm();
            }
            operator_replies.insert(idx, reply);
        }
        clarification.observe(node, &mut driver, &ev.payload, &obs)?;
    }

    let ep_cfg = EpisodeConfig {
        model_family: worker.provenance().protocol_family(),
        prior_kv_has_tool_obs: has_ancestor_tool_obs,
        max_turns: turn_budget,
        decode_policy,
        base_ui_turn_index: node.depth(),
        reset_policy: SessionResetPolicy::PreserveWarmSessionKv,
        ask_chitchat_policy: AskChitchatPolicy::AlwaysSuspendAsk,
        capture: CaptureRequest::none(),
    };
    let mut machine = EpisodeMachine::resume_at_turn(
        &driver,
        state_version_before,
        ep_cfg,
        prior_events.to_vec(),
        room_prefix_spans.to_vec(),
        forced_mode,
    );
    let mut events_observed = machine.events().len();
    let mut pending_suspended_ask = None;
    let mut aborted = false;

    loop {
        let yielded = match machine.poll_step_with(&mut driver, worker, None, |_| {}) {
            Ok(y) => y,
            Err(_) => {
                aborted = true;
                break;
            }
        };
        for event in &machine.events()[events_observed..] {
            clarification.observe(node, &mut driver, &event.payload, &event.observation)?;
        }
        events_observed = machine.events().len();
        match yielded {
            EpisodeYield::AwaitingAsk {
                widget,
                completed_turn,
                ..
            } => match widget {
                AskWidgetKind::WriteSqlConfirm { sql } => {
                    let reply = if clarification.write_permitted {
                        confirm_write_with_savepoint_guard(
                            driver.backend(),
                            pre,
                            node,
                            &operator,
                            driver.task_epistemic_phase().commit.has_commit(),
                            &sql,
                        )?
                    } else {
                        portia_core::SessionInterruptReply::VetoWrite
                    };
                    match machine.resume_ask_reply(&mut driver, worker, &reply) {
                        Ok(obs)
                            if obs.ok
                                && matches!(obs.ask_reply, Some(AskUserReply::WriteRevised { .. })) =>
                        {
                            operator.confirm();
                        }
                        Ok(_) => {}
                        Err(_) => {
                            aborted = true;
                            break;
                        }
                    }
                }
                AskWidgetKind::ConversationalClarify => {
                    if let Some(reply) = clarification
                        .reply_to(
                            node,
                            driver.backend(),
                            &completed_turn.payload,
                            ask_context,
                            None,
                        )?
                        .resume()
                    {
                        let turn_index = machine.events().len();
                        let resumed =
                            machine.resume_ask_reply_with(&mut driver, worker, &reply, |ev| {
                                if let EpisodeStreamEvent::TurnExecuted { event, .. } = ev {
                                    if event.observation.ok {
                                        operator_replies.insert(turn_index, reply.clone());
                                    }
                                }
                            });
                        if resumed.is_err() {
                            aborted = true;
                            break;
                        }
                    } else {
                        let obs = driver.chitchat_ask_observation(machine.events().len());
                        pending_suspended_ask = Some(SessionEvent {
                            mode: completed_turn.mode,
                            route: completed_turn.route,
                            thinking: completed_turn.thinking,
                            plan: completed_turn.plan,
                            payload: completed_turn.payload,
                            action: completed_turn.action,
                            observation: obs,
                            ask_widget: Some(AskWidgetKind::ConversationalClarify),
                        });
                        break;
                    }
                }
            },
            EpisodeYield::Finished { receipt } => {
                if receipt.termination_reason.is_some() {
                    aborted = true;
                }
                break;
            }
        }
    }
    if aborted {
        return Ok(false);
    }
    let mut all_events = machine.events().to_vec();
    if let Some(ev) = pending_suspended_ask {
        all_events.push(ev);
    }
    drop(driver);
    let post = child.freeze()?;
    let evidence: Vec<EvidenceTurn> = all_events
        .iter()
        .map(|ev| {
            let wire = format_observation_wire_chunk(&ev.observation)?;
            Ok(EvidenceTurn::from_recorded(
                observed_action(ev.mode, &ev.payload, &ev.observation),
                wire.as_str(),
            ))
        })
        .collect::<Result<_>>()?;
    let spec_reviews = review::review_asks(
        tree, node, inherited_history, &evidence, pre, ask_context.canonical_intent,
        &clarification.reviews, ask_context.official, ask_context.bank_sha256, false,
    )?;
    let raw_verdict = evaluate_node_submission_with_reviewed_asks(
        &tree.world,
        node,
        NodeSubmission::TurnTrace {
            inherited_history,
            steps: TraceSteps::Recorded(&evidence),
            pre_state: Some(pre),
            post_state: Some(&post),
        },
        &tree.ancestors_of(node.node_id())?,
        &review::reviewed_replies(&spec_reviews),
    );
    if !raw_verdict.is_pass() {
        return Ok(false);
    }
    let (verdict, _) = crate::nursery_cmd::scenario_tree::rubric::grade(
        raw_verdict, grading_mode, &tree.world, node, evidence, (pre, &post), inherited_history,
    )?.into_verdict_and_record();
    Ok(review::apply_reviews(verdict, &spec_reviews).is_pass())
}
