//! Per-node `.sqlite` snapshot isolation, warm `EpisodeWireSpan` KV replay, live `EpisodeMachine`
//! vs. `--self-check` CPU reference execution, and shadow-SQLite grading.

use super::forensics::{
    build_abort_diagnostic, compute_expected_vs_actual_diff, extract_reference_sql,
    format_replay_command, AncestorWaveSummary, ForensicFailurePacket, ForensicTurnRecord,
    InFlightTurnTracker, MidTurnAbortDiagnostic,
};
use super::{CompactNodeTranscriptTurn, ProceduralTreeRunConfig, ScenarioNodeReceipt};
use anyhow::{bail, Context, Result};
use portia_core::relay::{BankResolutionPolicy, RelayStreamEvent, TypedTurnAction};
use portia_core::{KvPrefillDisposition, Mode};
use portia_nursery::procedural_sql::{
    evaluate_node_submission, write_node_pre_state_sqlite_file, NodeSubmission, ObservedTurnStep,
    ScenarioBranchNode, ScenarioBranchTree, ScenarioOutcomeStatus, StepDriverEffect,
    StepHarvestRole, WriteApprovalPolicy, DEFAULT_DRIVER_MAX_WRITE_ROWS,
};
use portia_runtime::{
    emit_replay_spans_for_episode, replay_wire_spans_into_worker, AskChitchatPolicy, AskWidgetKind,
    CaptureRequest, EpisodeConfig, EpisodeMachine, EpisodeStreamEvent, EpisodeWireSpan,
    EpisodeYield, SessionEvent, SessionResetPolicy, StdioQwenWorkerClient, WorkerTransport,
};
use portia_sql::session::{AskUserReply, DriverObservation, LiveSqlSessionDriver};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Inherited state passed from a parent node to each of its child branch nodes.
#[derive(Debug, Clone)]
pub(super) struct NodeParentFrontier {
    pub(super) sqlite_path: Option<PathBuf>,
    pub(super) parent_passed: bool,
    pub(super) wire_history: Vec<EpisodeWireSpan>,
    pub(super) ancestor_probes: Vec<String>,
    pub(super) ancestor_waves: Vec<AncestorWaveSummary>,
}

impl NodeParentFrontier {
    pub(super) fn root() -> Self {
        Self {
            sqlite_path: None,
            parent_passed: true,
            wire_history: Vec::new(),
            ancestor_probes: Vec::new(),
            ancestor_waves: Vec::new(),
        }
    }
}

pub(super) struct ExecutedNodeOutcome {
    pub(super) receipt: ScenarioNodeReceipt,
    pub(super) failure_packet: Option<ForensicFailurePacket>,
    pub(super) next_frontier: NodeParentFrontier,
}

fn effective_node_turn_budget(configured_max_turns: usize, table_count: usize) -> usize {
    configured_max_turns.max(1).max(table_count + 8)
}

fn observation_flags(obs: &DriverObservation) -> (bool, bool) {
    let vetoed = matches!(obs.ask_reply, Some(AskUserReply::WriteVetoed));
    let revised = matches!(obs.ask_reply, Some(AskUserReply::WriteRevised { .. }));
    (vetoed, revised)
}

fn derive_observed_status(
    steps: &[ObservedTurnStep],
    aborted: bool,
    awaiting_clarification: bool,
) -> ScenarioOutcomeStatus {
    if aborted {
        return ScenarioOutcomeStatus::Failed;
    }
    if awaiting_clarification {
        return ScenarioOutcomeStatus::AwaitingClarification;
    }
    let Some(last) = steps.last() else {
        return ScenarioOutcomeStatus::Failed;
    };
    if !last.ok {
        return ScenarioOutcomeStatus::Failed;
    }
    match last.mode {
        Mode::Result => ScenarioOutcomeStatus::Completed,
        Mode::Abstain => ScenarioOutcomeStatus::Abstained,
        Mode::Ask => ScenarioOutcomeStatus::AwaitingClarification,
        Mode::Probe | Mode::Read | Mode::Write => ScenarioOutcomeStatus::Failed,
    }
}

fn run_self_check_reference_steps(
    driver: &mut LiveSqlSessionDriver,
    node: &ScenarioBranchNode,
) -> Result<(Vec<SessionEvent<DriverObservation>>, bool)> {
    let mut events = Vec::with_capacity(node.reference_steps.len());
    let mut awaiting_clarification = false;

    for (idx, step) in node.reference_steps.iter().enumerate() {
        let legal = driver.legal_modes()?;
        if !legal.as_slice().contains(&step.mode) {
            bail!(
                "self-check node {} ({}) step {:?} illegal (legal={legal:?}) on {:?}",
                node.node_id,
                node.task_kind.slug(),
                step.mode,
                step.payload
            );
        }
        let action = TypedTurnAction::parse_for_mode(step.mode, &step.payload)
            .with_context(|| format!("self-check relay parse failed on {:?}", step.payload))?;
        let plan = match &step.harvest_role {
            StepHarvestRole::Harvest(rule) => rule.natural_plan_line().to_string(),
            StepHarvestRole::FastForward { plan_line, .. }
            | StepHarvestRole::InjectedSqlError { plan_line, .. } => plan_line.clone(),
        };

        let obs = match (&step.harvest_role, &step.driver_effect) {
            (_, StepDriverEffect::ChitchatYield) => {
                awaiting_clarification = true;
                driver.chitchat_ask_observation(idx)
            }
            (StepHarvestRole::InjectedSqlError { .. }, _) => {
                let err_obs =
                    driver.execute_turn(step.mode, &step.payload, |_| Ok("ALLOW".to_string()));
                if err_obs.ok {
                    bail!("self-check InjectedSqlError unexpectedly succeeded: {err_obs:?}");
                }
                err_obs
            }
            (_, StepDriverEffect::InterceptOperatorVeto) => {
                driver.execute_turn(Mode::Write, &step.payload, |_| Ok("VETO".to_string()))
            }
            (_, StepDriverEffect::InterceptOperatorRevise { operator_note }) => {
                let reply = format!("REVISE: {operator_note}");
                driver.execute_turn(Mode::Write, &step.payload, |_| Ok(reply.clone()))
            }
            (_, StepDriverEffect::Execute { ask_reply }) => {
                if step.mode == Mode::Ask
                    && node.task_kind.expected_final_status()
                        == ScenarioOutcomeStatus::AwaitingClarification
                {
                    awaiting_clarification = true;
                    driver.chitchat_ask_observation(idx)
                } else {
                    let default_reply = if step.mode == Mode::Write {
                        "ALLOW"
                    } else {
                        "CLARIFY"
                    };
                    let reply = ask_reply.as_deref().unwrap_or(default_reply).to_string();
                    driver.execute_turn(step.mode, &step.payload, |_| Ok(reply.clone()))
                }
            }
        };

        events.push(SessionEvent {
            mode: step.mode,
            route: step.mode.route_tag(),
            plan,
            payload: step.payload.clone(),
            action,
            observation: obs,
            ask_widget: None,
        });
    }

    Ok((events, awaiting_clarification))
}

fn run_live_worker_node(
    driver: &mut LiveSqlSessionDriver,
    worker: &mut StdioQwenWorkerClient,
    node: &ScenarioBranchNode,
    parent: &NodeParentFrontier,
    turn_budget: usize,
) -> (
    Vec<SessionEvent<DriverObservation>>,
    bool,
    Option<MidTurnAbortDiagnostic>,
) {
    let reset_model_session = if parent.wire_history.is_empty() || !parent.parent_passed {
        true
    } else {
        if let Err(err) = worker.reset_session().and_then(|_| {
            replay_wire_spans_into_worker(
                worker,
                &parent.wire_history,
                KvPrefillDisposition::ResetSessionKv,
            )
        }) {
            return (
                Vec::new(),
                false,
                Some(build_abort_diagnostic(&err, &InFlightTurnTracker::default())),
            );
        }
        false
    };

    let ep_cfg = EpisodeConfig {
        max_turns: turn_budget,
        max_tokens_per_turn: portia_runtime::DEFAULT_MAX_TOKENS_PER_TURN,
        base_ui_turn_index: parent.ancestor_waves.len(),
        reset_policy: if reset_model_session {
            SessionResetPolicy::ResetModelAndEnvSession
        } else {
            SessionResetPolicy::PreserveWarmSessionKv
        },
        ask_chitchat_policy: AskChitchatPolicy::YieldChitchatToPrompt,
        capture: CaptureRequest::none(),
    };

    let mut machine = EpisodeMachine::new(&node.user_prompt, ep_cfg);
    let mut tracker = InFlightTurnTracker::default();
    let mut revise_sent = false;
    let mut awaiting_clarification = false;
    let mut pending_suspended_ask: Option<SessionEvent<DriverObservation>> = None;

    let run_res: Result<()> = (|| {
        loop {
            let yielded = machine.poll_step_with(driver, worker, None, |ev| match ev {
                EpisodeStreamEvent::TurnStarted { .. } => tracker.clear_for_new_turn(),
                EpisodeStreamEvent::RelayEvent {
                    event:
                        RelayStreamEvent::TrunkTokenStepped {
                            selected_mode,
                            plan_so_far,
                            payload_so_far,
                            ..
                        },
                    ..
                } => {
                    if selected_mode.is_some() {
                        tracker.mode = *selected_mode;
                    }
                    tracker.plan = plan_so_far.clone();
                    tracker.payload = payload_so_far.clone();
                }
                _ => {}
            })?;

            match yielded {
                EpisodeYield::AwaitingAsk {
                    widget,
                    completed_turn,
                    ..
                } => match widget {
                    AskWidgetKind::WriteSqlConfirm { .. } => {
                        let reply = match &node.operator_policy {
                            WriteApprovalPolicy::Approve => "ALLOW".to_string(),
                            WriteApprovalPolicy::Veto => "VETO".to_string(),
                            WriteApprovalPolicy::Revise { operator_note, .. } if !revise_sent => {
                                revise_sent = true;
                                format!("REVISE: {operator_note}")
                            }
                            WriteApprovalPolicy::Revise { .. } => "ALLOW".to_string(),
                        };
                        machine.resume_ask_reply(driver, worker, &reply)?;
                    }
                    AskWidgetKind::ConversationalClarify => {
                        if node.task_kind.expected_final_status()
                            == ScenarioOutcomeStatus::AwaitingClarification
                        {
                            awaiting_clarification = true;
                            let obs = driver.chitchat_ask_observation(machine.events().len());
                            pending_suspended_ask = Some(SessionEvent {
                                mode: completed_turn.mode,
                                route: completed_turn.route,
                                plan: completed_turn.plan,
                                payload: completed_turn.payload,
                                action: completed_turn.action,
                                observation: obs,
                                ask_widget: Some(AskWidgetKind::ConversationalClarify),
                            });
                            return Ok(());
                        }
                        let reply = node
                            .ask_reply
                            .as_deref()
                            .unwrap_or("Proceed with the primary requested record.");
                        machine.resume_ask_reply(driver, worker, reply)?;
                    }
                },
                EpisodeYield::Finished { receipt } => {
                    if let Some(ref term_err) = receipt.termination_reason {
                        let as_anyhow = anyhow::Error::new(term_err.clone());
                        bail!(as_anyhow);
                    }
                    return Ok(());
                }
            }
        }
    })();

    let mut events = machine.events().to_vec();
    if let Some(suspended_ev) = pending_suspended_ask {
        events.push(suspended_ev);
    }
    let abort_diag = run_res.err().map(|e| build_abort_diagnostic(&e, &tracker));
    (events, awaiting_clarification, abort_diag)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_single_scenario_node(
    tree: &ScenarioBranchTree,
    node: &ScenarioBranchNode,
    canonical_intent: Option<String>,
    parent: &NodeParentFrontier,
    snapshot_dir: &Path,
    cfg: &ProceduralTreeRunConfig,
    worker: Option<&mut StdioQwenWorkerClient>,
    worker_slot: usize,
) -> Result<ExecutedNodeOutcome> {
    let started = Instant::now();
    let child_sqlite_path = snapshot_dir.join(format!(
        "ep{:03}_node_{:04}.sqlite",
        tree.episode_index, node.node_id
    ));

    if let Some(ref p_path) = parent.sqlite_path.as_ref().filter(|_| parent.parent_passed) {
        std::fs::copy(p_path, &child_sqlite_path).with_context(|| {
            format!(
                "failed copying parent SQLite snapshot {:?} to {:?}",
                p_path, child_sqlite_path
            )
        })?;
    } else {
        write_node_pre_state_sqlite_file(&tree.world, node, &child_sqlite_path)?;
    }

    let mut driver =
        LiveSqlSessionDriver::open(&child_sqlite_path, DEFAULT_DRIVER_MAX_WRITE_ROWS)?;

    if parent.parent_passed && !parent.ancestor_probes.is_empty() {
        for probe_sql in &parent.ancestor_probes {
            let obs = driver.execute_turn(Mode::Probe, probe_sql, |_| Ok("ALLOW".to_string()));
            if !obs.ok {
                bail!(
                    "ancestor probe replay failed on {probe_sql:?}: {:?}",
                    obs.error
                );
            }
        }
        driver.begin_new_task();
    } else if node.depth > 0 {
        if node.catalog_discovered_entering {
            let _ = driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| Ok("ALLOW".to_string()));
        }
        for tbl in &node.probed_tables_entering {
            let desc = format!("DESCRIBE \"{}\";", tbl.replace('"', "\"\""));
            let _ = driver.execute_turn(Mode::Probe, &desc, |_| Ok("ALLOW".to_string()));
        }
        driver.begin_new_task();
    }
    driver.set_read_only(node.read_only)?;

    let turn_budget = effective_node_turn_budget(cfg.max_turns, tree.world.spec.table_count);
    let bank_policy = worker
        .as_deref()
        .map(WorkerTransport::bank_resolution_policy)
        .unwrap_or(BankResolutionPolicy::UnpatchedBaseTrunk);

    let (events, awaiting_clarification, abort_diag) = match worker {
        Some(live_worker) => {
            run_live_worker_node(&mut driver, live_worker, node, parent, turn_budget)
        }
        None => match run_self_check_reference_steps(&mut driver, node) {
            Ok((evs, await_ask)) => (evs, await_ask, None),
            Err(err) => (
                Vec::new(),
                false,
                Some(build_abort_diagnostic(&err, &InFlightTurnTracker::default())),
            ),
        },
    };
    drop(driver);

    let observed_steps: Vec<ObservedTurnStep> = events
        .iter()
        .map(|ev| {
            let (vetoed, revised) = observation_flags(&ev.observation);
            ObservedTurnStep {
                mode: ev.mode,
                payload: ev.payload.clone(),
                ok: ev.observation.ok,
                operator_vetoed: vetoed,
                operator_revised: revised,
            }
        })
        .collect();

    let expected_status = node.task_kind.expected_final_status();
    let observed_status = derive_observed_status(
        &observed_steps,
        abort_diag.is_some(),
        awaiting_clarification,
    );

    let verdict = evaluate_node_submission(
        &tree.world,
        node,
        NodeSubmission::TurnTrace {
            steps: observed_steps,
            post_sqlite_path: Some(&child_sqlite_path),
        },
    );

    let mut failure_reasons = Vec::new();
    if let Some(ref ab) = abort_diag {
        failure_reasons.push(format!("{}: {}", ab.abort_kind, ab.message));
    }
    if let Some(reason) = verdict.failure_reason() {
        failure_reasons.push(reason.to_string());
    }
    let passed = abort_diag.is_none() && verdict.is_pass();
    let elapsed_ms = started.elapsed().as_millis() as u64;

    let compact_turns: Vec<CompactNodeTranscriptTurn> = events
        .iter()
        .map(|ev| CompactNodeTranscriptTurn {
            mode: ev.mode,
            plan: ev.plan.clone(),
            payload: ev.payload.clone(),
            ok: ev.observation.ok,
        })
        .collect();

    let schema_trait = tree.world.spec.schema_trait_slug();
    let task_kind_slug = node.task_kind.slug();
    let lang_str = node.language.iso_code().to_string();

    let failure_packet = if !passed {
        let forensic_turns: Vec<ForensicTurnRecord> = events
            .iter()
            .enumerate()
            .map(|(idx, ev)| {
                let (vetoed, revised) = observation_flags(&ev.observation);
                ForensicTurnRecord {
                    turn_index: idx,
                    mode: ev.mode,
                    plan: ev.plan.clone(),
                    payload: ev.payload.clone(),
                    observation_ok: ev.observation.ok,
                    observation_error: ev.observation.error.clone(),
                    operator_vetoed: vetoed,
                    operator_revised: revised,
                }
            })
            .collect();

        Some(ForensicFailurePacket {
            episode_index: tree.episode_index,
            tree_id: tree.tree_id.clone(),
            node_id: node.node_id,
            parent_node_id: node.parent_node_id,
            depth: node.depth,
            seed: cfg.seed,
            schema_traits: schema_trait.clone(),
            table_count: tree.world.spec.table_count,
            columns_per_table: tree.world.spec.columns_per_table,
            language: lang_str.clone(),
            task_kind: task_kind_slug.clone(),
            read_only: node.read_only,
            operator_policy: node.operator_policy.clone(),
            replay_command: format_replay_command(cfg, tree.episode_index, node.node_id),
            canonical_intent: canonical_intent.clone(),
            user_prompt: node.user_prompt.clone(),
            ancestor_waves: parent.ancestor_waves.clone(),
            ddl_sql: tree.world.setup_sql(),
            turns: forensic_turns,
            abort_diagnostic: abort_diag,
            coroner_diagnosis: None,
            reference_sql: extract_reference_sql(node),
            expected_status,
            observed_status,
            table_diff: compute_expected_vs_actual_diff(&tree.world, node, &child_sqlite_path),
            failure_reasons: failure_reasons.clone(),
        })
    } else {
        None
    };

    let mut next_wire = if parent.parent_passed {
        parent.wire_history.clone()
    } else {
        Vec::new()
    };
    if passed && !awaiting_clarification {
        let disp = if next_wire.is_empty() {
            KvPrefillDisposition::ResetSessionKv
        } else {
            KvPrefillDisposition::PreserveStatefulSessionKv
        };
        if let Ok(spans) = emit_replay_spans_for_episode(
            parent.ancestor_waves.len(),
            &node.user_prompt,
            disp,
            &events,
            &bank_policy,
        ) {
            next_wire.extend(spans);
        }
    }

    let mut next_probes = parent.ancestor_probes.clone();
    let mut committed_sql = Vec::new();
    for ev in &events {
        if ev.mode == Mode::Probe && ev.observation.ok {
            next_probes.push(ev.payload.clone());
        } else if ev.mode == Mode::Write && ev.observation.ok {
            let (vetoed, revised) = observation_flags(&ev.observation);
            if !vetoed && !revised {
                committed_sql.push(ev.payload.clone());
            }
        }
    }

    let mut next_ancestors = parent.ancestor_waves.clone();
    next_ancestors.push(AncestorWaveSummary {
        node_id: node.node_id,
        depth: node.depth,
        user_prompt: node.user_prompt.clone(),
        committed_sql,
        terminal_mode: events.last().map(|e| e.mode),
        terminal_payload: events.last().map(|e| e.payload.clone()).unwrap_or_default(),
    });

    let receipt = ScenarioNodeReceipt {
        episode_index: tree.episode_index,
        tree_id: tree.tree_id.clone(),
        node_id: node.node_id,
        parent_node_id: node.parent_node_id,
        depth: node.depth,
        stance: node.stance.as_str().to_string(),
        schema_trait,
        table_count: tree.world.spec.table_count,
        language: lang_str,
        task_kind: task_kind_slug,
        user_prompt: node.user_prompt.clone(),
        canonical_intent,
        expected_status,
        observed_status,
        passed,
        turns_executed: events.len(),
        worker_slot,
        elapsed_ms,
        turns: compact_turns,
        failure_reason: (!failure_reasons.is_empty()).then(|| failure_reasons.join(" | ")),
    };

    Ok(ExecutedNodeOutcome {
        receipt,
        failure_packet,
        next_frontier: NodeParentFrontier {
            sqlite_path: Some(child_sqlite_path),
            parent_passed: passed,
            wire_history: next_wire,
            ancestor_probes: next_probes,
            ancestor_waves: next_ancestors,
        },
    })
}
