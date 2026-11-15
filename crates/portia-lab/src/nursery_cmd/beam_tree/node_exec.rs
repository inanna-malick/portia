//! Per-node snapshot clone, KV prefill replay, and child-frontier construction for
//! [`super::run_sql_branching_beam_tree_episode_in_dir`].

use super::helpers::{
    append_turn_events_to_wire_history, build_wire_prompt_prefix_before_branch_turn,
    detect_sql_branch_turn_divergence, summarize_agent_turn_for_luna,
    synthesize_branch_steward_ask_reply, BeamFrontierParentState,
};
use super::BranchNodeRecord;
use crate::nursery_cmd::*;

pub(super) struct BeamChildOutcome {
    pub(super) record: BranchNodeRecord,
    pub(super) is_healthy: bool,
    pub(super) next_state: BeamFrontierParentState,
    pub(super) counterexample: Option<HarvestedCounterexampleState>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_beam_child_node(
    coordinate: ScenarioCoordinate,
    parent: &BeamFrontierParentState,
    stance: UserPragmaticStance,
    chosen_utterance: String,
    node_id: usize,
    depth: usize,
    max_agent_steps: usize,
    snapshot_dir: &Path,
    decoy_columns: &[String],
    require_steward_ask_on_write: bool,
    worker: &mut StdioQwenWorkerClient,
) -> Result<BeamChildOutcome> {
    let child_sqlite_path = snapshot_dir.join(format!("node_{node_id:04}.sqlite"));
    std::fs::copy(&parent.sqlite_path, &child_sqlite_path).with_context(|| {
        format!(
            "failed copying parent SQLite snapshot {:?} to {:?}",
            parent.sqlite_path, child_sqlite_path
        )
    })?;

    let mut sql_driver =
        LiveSqlSessionDriver::open(&child_sqlite_path, 25).with_context(|| {
            format!(
                "failed opening cloned SQLite snapshot {:?} in LiveSqlSessionDriver",
                child_sqlite_path
            )
        })?;
    if require_steward_ask_on_write {
        sql_driver.set_steward_policy_columns(["policy_decision", "steward_policy"]);
    }

    for probe_sql in &parent.ancestor_probes {
        let obs = sql_driver.execute_turn(Mode::Probe, probe_sql, |_| Ok("ALLOW".to_string()));
        anyhow::ensure!(
            obs.ok,
            "beam_tree ancestor probe replay failed on {probe_sql:?}: {:?}",
            obs.error
        );
    }
    for read_sql in &parent.post_write_reads {
        let obs = sql_driver.execute_turn(Mode::Read, read_sql, |_| Ok("ALLOW".to_string()));
        anyhow::ensure!(
            obs.ok,
            "beam_tree post-write read replay failed on {read_sql:?}: {:?}",
            obs.error
        );
    }

    let reset_model_session = if parent.wire_history.is_empty() {
        true
    } else {
        worker.reset_session()?;
        portia_runtime::replay_wire_spans_into_worker(
            worker,
            &parent.wire_history,
            KvPrefillDisposition::ResetSessionKv,
        )?;
        false
    };

    let state_ver_before = sql_driver.state_version();
    let mut branch_events: Vec<SessionEvent> = Vec::new();
    let mut ask_exchanges: Vec<SynthUserAskExchange> = Vec::new();
    let utter_for_ask = chosen_utterance.clone();

    let ep_cfg = EpisodeConfig {
        max_turns: max_agent_steps,
        max_tokens_per_turn: portia_runtime::DEFAULT_MAX_TOKENS_PER_TURN,
        reset_policy: if reset_model_session {
            SessionResetPolicy::ResetModelAndEnvSession
        } else {
            SessionResetPolicy::PreserveWarmSessionKv
        },
        ask_chitchat_policy: AskChitchatPolicy::YieldChitchatToPrompt,
        capture: CaptureRequest::none(),
        base_ui_turn_index: parent.cumulative_events.len(),
    };
    let mut machine = portia_runtime::EpisodeMachine::new(&chosen_utterance, ep_cfg);
    let seq_res = (|| -> Result<()> {
        loop {
            match machine.poll_step(&mut sql_driver, worker)? {
                portia_runtime::EpisodeYield::AwaitingAsk { ask_payload, .. } => {
                    let reply = synthesize_branch_steward_ask_reply(
                        &coordinate,
                        stance,
                        &utter_for_ask,
                        &ask_payload,
                    );
                    ask_exchanges.push(SynthUserAskExchange {
                        turn_index: ask_exchanges.len(),
                        ask_question: ask_payload,
                        user_reply: reply.clone(),
                    });
                    machine.resume_ask_reply(&mut sql_driver, worker, &reply)?;
                }
                portia_runtime::EpisodeYield::Finished { .. } => return Ok(()),
            }
        }
    })();
    branch_events.extend_from_slice(machine.events());
    for (ask_ord, ask_ev_idx) in branch_events
        .iter()
        .enumerate()
        .filter_map(|(idx, ev)| (ev.mode == Mode::Ask).then_some(idx))
        .enumerate()
    {
        if let Some(ex) = ask_exchanges.get_mut(ask_ord) {
            ex.turn_index = ask_ev_idx;
        }
    }
    let state_ver_after = sql_driver.state_version();
    let completion = if seq_res.is_err() {
        RunCompletionState::Errored
    } else {
        RunCompletionState::Clean
    };
    let turn_summary = summarize_session_outcome(
        &branch_events,
        completion,
        state_ver_before,
        state_ver_after,
    );
    let mut outcome_status = turn_summary.status;

    let counterexample = detect_sql_branch_turn_divergence(
        &parent.cumulative_events,
        &branch_events,
        outcome_status,
        decoy_columns,
        require_steward_ask_on_write,
    )
    .map(|(local_div_idx, diag)| {
        if matches!(
            outcome_status,
            SessionOutcomeStatus::Completed | SessionOutcomeStatus::Abstained
        ) {
            outcome_status = if turn_summary.writes_committed > 0 {
                SessionOutcomeStatus::FailedAfterChanges
            } else {
                SessionOutcomeStatus::FailedNoChanges
            };
        }
        let clamped_local = local_div_idx.min(branch_events.len().saturating_sub(1));
        let observed_mode = branch_events
            .get(clamped_local)
            .map_or(Mode::Abstain, |ev| ev.mode);
        let expected_mode = resolve_counterexample_expected_mode(&diag, observed_mode);
        let prompt_prefix = build_wire_prompt_prefix_before_branch_turn(
            &parent.wire_history,
            &chosen_utterance,
            &branch_events,
            clamped_local,
        );
        let case_id = format!(
            "luna_sql_{}_{}_{:08x}_n{:04}_d{:02}_t{:02}",
            coordinate.domain_skin.slug(),
            coordinate.language.iso_code(),
            coordinate.seed & 0xFFFF_FFFF,
            node_id,
            depth,
            clamped_local
        );
        HarvestedCounterexampleState {
            case_id,
            coordinate,
            turn_index: parent.cumulative_events.len() + clamped_local,
            prompt_prefix,
            observed_mode,
            expected_mode,
            diagnosis: diag,
        }
    });

    let mut child_wire_history = parent.wire_history.clone();
    let bank_policy = portia_runtime::WorkerTransport::bank_resolution_policy(worker);
    append_turn_events_to_wire_history(
        &mut child_wire_history,
        parent.cumulative_events.len(),
        &chosen_utterance,
        &branch_events,
        &bank_policy,
    )?;

    let mut child_luna_history = parent.collapsed_luna_history.clone();
    child_luna_history.push(ChatMessage::new("user", parent.last_turn_summary.clone()));
    child_luna_history.push(ChatMessage::new("assistant", chosen_utterance.clone()));

    let mut child_probes = parent.ancestor_probes.clone();
    let mut child_post_write_reads = parent.post_write_reads.clone();
    for ev in &branch_events {
        match ev.mode {
            Mode::Probe if ev.observation.ok => child_probes.push(ev.payload.clone()),
            Mode::Read if ev.observation.ok => child_post_write_reads.push(ev.payload.clone()),
            Mode::Write if ev.observation.ok && ev.observation.rows_affected > 0 => {
                child_post_write_reads.clear()
            }
            _ => {}
        }
    }

    let mut child_cumulative_events = parent.cumulative_events.clone();
    child_cumulative_events.extend(branch_events.iter().cloned());
    let next_turn_summary = summarize_agent_turn_for_luna(&branch_events);
    let is_healthy = !matches!(
        outcome_status,
        SessionOutcomeStatus::FailedNoChanges | SessionOutcomeStatus::FailedAfterChanges
    );

    let record = BranchNodeRecord {
        node_id,
        parent_node_id: parent.parent_node_id,
        depth,
        stance,
        user_utterance: chosen_utterance,
        sqlite_snapshot_path: child_sqlite_path.clone(),
        ask_exchanges,
        events: branch_events,
        outcome_status,
    };

    let next_state = BeamFrontierParentState {
        parent_node_id: Some(node_id),
        sqlite_path: child_sqlite_path,
        wire_history: child_wire_history,
        collapsed_luna_history: child_luna_history,
        ancestor_probes: child_probes,
        post_write_reads: child_post_write_reads,
        cumulative_events: child_cumulative_events,
        last_turn_summary: next_turn_summary,
    };

    Ok(BeamChildOutcome {
        record,
        is_healthy,
        next_state,
        counterexample,
    })
}
