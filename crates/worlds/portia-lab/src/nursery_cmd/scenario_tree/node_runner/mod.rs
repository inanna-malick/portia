//! Per-node snapshot isolation, parent KV replay, live and reference execution, and grading.

pub(crate) mod interrupts;
pub(crate) mod lineage;
pub(crate) mod rollout;
#[cfg(any(test, feature = "test-support"))]
pub(crate) mod phase_observer;
pub(in crate::nursery_cmd) mod review;
pub(super) use self::lineage::effective_node_turn_budget;

pub(in crate::nursery_cmd) use self::interrupts::{
    confirm_write_with_savepoint_guard, partial_causal_reply, RoomClarification,
};
#[cfg(test)]
pub(in crate::nursery_cmd) use self::lineage::synthesize_checkpoint_lineage;
pub(in crate::nursery_cmd) use self::lineage::{
    synthesize_checkpoint_lineage_on, apply_node_events, prepare_node_prestate, ExecutedNodeOutcome, LiveRoomRunOutcome,
    NodeParentFrontier, ResidentSnapshot,
};
pub(in crate::nursery_cmd) use self::lineage::observed_action;
pub(in crate::nursery_cmd) use self::lineage::{changes_session_access, node_write_policy, warm_driver_for_node};

use self::lineage::{
    BranchWireHistory, derive_observed_status, emit_completed_room_replay_spans,
    is_unavoidable_worker_fatal_error, run_self_check_reference_steps,
};
use super::forensics::{
    build_abort_diagnostic, compute_expected_vs_actual_diff, extract_reference_sql,
    format_replay_command, AncestorWaveSummary, ForensicFailurePacket, ForensicTurnRecord,
    InFlightTurnTracker,
};
use super::{
    CompactNodeTranscriptTurn, LineageContinuity, ProceduralTreeRunConfig, ScenarioNodeReceipt,
};
use anyhow::{Context, Result};
use portia_core::relay::{BankResolutionPolicy, RelayStreamEvent};
use portia_core::KvPrefillDisposition;
use portia_nursery::procedural_sql::{
    evaluate_node_submission_with_reviewed_asks, FrozenRoom, NurseryDatabaseSweep, NurseryDialect, RoomClock, NodeEvalVerdict, NodeSubmission, TraceSteps,
    ObservedTurnStep, OracleFailure, PublicRoomEvidence, ScenarioBranchNode,
    ScenarioBranchTree,
};
use portia_runtime::{
    AskChitchatPolicy, AskWidgetKind, CaptureRequest, EpisodeConfig,
    EpisodeMachine, EpisodeStreamEvent, EpisodeYield, SessionEvent,
    SessionResetPolicy, WorkerTransport,
};
use portia_sql::session::{AskUserReply, DriverObservation, LiveSqlSessionDriver};
use std::time::Instant;

#[allow(clippy::too_many_arguments)]
pub(in crate::nursery_cmd) fn run_live_worker_node(
    tree: &ScenarioBranchTree,
    driver: &mut LiveSqlSessionDriver,
    pre: &FrozenRoom,
    worker: &mut (impl WorkerTransport + ?Sized),
    node: &ScenarioBranchNode,
    effective_wire_history: &BranchWireHistory,
    inherited_history: &[PublicRoomEvidence],
    turn_budget: usize, decode_policy: portia_runtime::TurnDecodePolicy, ask_context: review::AskReviewContext<'_>,
) -> Result<LiveRoomRunOutcome> {
    let reset_model_session = effective_wire_history.is_empty();
    let ep_cfg = EpisodeConfig {
        model_family: worker.provenance().protocol_family(),
        prior_kv_has_tool_obs: effective_wire_history.has_tool_obs,
        max_turns: turn_budget,
        decode_policy,
        base_ui_turn_index: node.depth(),
        reset_policy: if reset_model_session {
            SessionResetPolicy::ResetKvPreserveDbSession
        } else {
            SessionResetPolicy::PreserveWarmSessionKv
        },
        ask_chitchat_policy: AskChitchatPolicy::AlwaysSuspendAsk,
        capture: CaptureRequest::none(),
    };

    let mut machine = EpisodeMachine::new(&node.user_prompt, ep_cfg);
    let mut tracker = InFlightTurnTracker::default();
    let mut operator = node.operator_policy.clone();
    let mut awaiting_clarification = false;
    let mut pending_suspended_ask: Option<SessionEvent<DriverObservation>> = None;
    let mut clarification =
        RoomClarification::new(tree, node, inherited_history, pre.seed())?;
    let mut events_observed = 0;
    let mut operator_replies = std::collections::BTreeMap::new();
    let mut model_abort_err: Option<anyhow::Error> = None;

    loop {
        #[cfg(any(test, feature = "test-support"))]
        let poll_driver = &mut phase_observer::ObservedDriver(&mut *driver);
        #[cfg(not(any(test, feature = "test-support")))]
        let poll_driver = &mut *driver;
        let yielded = match machine.poll_step_with(poll_driver, worker, None, |ev| match ev {
            EpisodeStreamEvent::TurnStarted { turn_index: _turn, ui_turn_index: _ui_turn } => {
                #[cfg(any(test, feature = "test-support"))]
                phase_observer::turn_started(node.coord.node_id, _turn, _ui_turn);
                tracker.clear_for_new_turn();
            }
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
            EpisodeStreamEvent::UserPromptPrefilled { .. }
            | EpisodeStreamEvent::TurnSettled { .. }
            | EpisodeStreamEvent::TurnGenerated { .. }
            | EpisodeStreamEvent::TurnExecuted { .. }
            | EpisodeStreamEvent::RelayEvent {
                event: RelayStreamEvent::HarnessPrefillSpan { .. },
                ..
            } => {}
        }) {
            Ok(y) => y,
            Err(err) => {
                let err = anyhow::Error::from(err);
                if is_unavoidable_worker_fatal_error(&err) {
                    return Err(err);
                }
                model_abort_err = Some(err);
                break;
            }
        };

        for event in &machine.events()[events_observed..] {
            clarification.observe(node, driver, &event.payload, &event.observation)?;
        }
        events_observed = machine.events().len();
        match yielded {
            EpisodeYield::AwaitingAsk {
                widget,
                completed_turn,
                ..
            } => match widget {
                AskWidgetKind::WriteSqlConfirm { sql } => {
                    let reply = if clarification.write_permitted { confirm_write_with_savepoint_guard(
                        driver.backend(), pre,
                        node,
                        &operator,
                        driver.task_epistemic_phase().commit.has_commit(),
                        &sql,
                    )? } else { portia_core::SessionInterruptReply::VetoWrite };
                    match machine.resume_ask_reply(driver, worker, &reply) {
                        Ok(obs) if obs.ok && matches!(obs.ask_reply, Some(AskUserReply::WriteRevised { .. })) => {
                            operator.confirm();
                        }
                        Ok(_) => {}
                        Err(err) => {
                            let err = anyhow::Error::from(err);
                            if is_unavoidable_worker_fatal_error(&err) {
                                return Err(err);
                            }
                            model_abort_err = Some(err);
                            break;
                        }
                    }
                }
                AskWidgetKind::ConversationalClarify => {
                    if let Some(reply) = clarification.reply_to(node, driver.backend(), &completed_turn.payload, ask_context, None)?.resume() {
                        let turn_index = machine.events().len();
                        let resumed = machine.resume_ask_reply_with(driver, worker, &reply, |event| {
                            if let EpisodeStreamEvent::TurnExecuted { event, .. } = event {
                                if event.observation.ok {
                                    operator_replies.insert(turn_index, reply.clone());
                                }
                            }
                        });
                        if let Err(err) = resumed {
                            let err = anyhow::Error::from(err);
                            if is_unavoidable_worker_fatal_error(&err) { return Err(err); }
                            model_abort_err = Some(err);
                            break;
                        }
                    } else {
                        awaiting_clarification = true;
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
                if let Some(ref term_err) = receipt.termination_reason {
                    model_abort_err = Some(anyhow::Error::new(term_err.clone()));
                }
                break;
            }
        }
    }

    let mut events = machine.events().to_vec();
    if let Some(suspended_ev) = pending_suspended_ask {
        events.push(suspended_ev);
    }
    let abort_diag = model_abort_err
        .as_ref()
        .map(|err| build_abort_diagnostic(err, &tracker));
    Ok(LiveRoomRunOutcome {
        events,
        operator_replies,
        awaiting_clarification,
        abort_diag,
        settled_live_spans: machine.settled_spans().to_vec(),
        live_spans: machine.spans().to_vec(), ask_reviews: clarification.reviews,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn execute_single_scenario_node(
    tree: &ScenarioBranchTree,
    node: &ScenarioBranchNode,
    canonical_intent: Option<String>,
    parent: &NodeParentFrontier,
    sweep: &NurseryDatabaseSweep,
    cfg: &ProceduralTreeRunConfig,
    mut worker: Option<&mut dyn WorkerTransport>,
    worker_slot: usize,
    rollout_source: Option<&super::RecordedSqlSource>,
) -> Result<ExecutedNodeOutcome> {
    anyhow::ensure!(cfg.record_calibration_rollout == rollout_source.is_some()
        && (rollout_source.is_none() || (worker.is_some()
            && tree.world.partition() == portia_nursery::procedural_sql::WorldPartition::CalibrationTrain)),
        "live calibration recording requires its measured worker slot and training world");
    let started = Instant::now();
    let nid = node.node_id();
    let ep = tree.episode_index;

    let cold_access_entry = changes_session_access(tree, node);
    let parent_failed = parent.lineage == LineageContinuity::BrokenAncestor;
    let needs_checkpoint_rescue =
        node.depth() > 0 && (parent_failed || if cold_access_entry {
            parent.physical.is_none()
        } else {
            parent.wire_history.is_empty()
        });
    let unbroken_lineage = parent.lineage.unbroken() && !needs_checkpoint_rescue;

    let turn_budget = effective_node_turn_budget(cfg.max_turns, tree.world.table_count());
    let bank_policy = worker
        .as_deref()
        .map(WorkerTransport::bank_resolution_policy)
        .unwrap_or(BankResolutionPolicy::UnpatchedBaseTrunk);
    let provenance = worker.as_deref().map(WorkerTransport::provenance);
    let live_wire_style = provenance.as_ref().map(|p| p.qwen_turn_wire_style());
    let inherited = if needs_checkpoint_rescue {
        synthesize_checkpoint_lineage_on(tree, nid, &bank_policy, sweep)?
    } else {
        parent.clone()
    };
    let pre = if cold_access_entry {
        prepare_node_prestate(sweep, &tree.world, node)?
    } else {
        match (&inherited.physical, needs_checkpoint_rescue) {
            (Some(physical), true) => physical.clone(),
            (Some(physical), false) => apply_node_events(physical, node, RoomClock::for_turn(nid)?)?,
            (None, false) => prepare_node_prestate(sweep, &tree.world, node)?,
            (None, true) => anyhow::bail!("rescue checkpoint for node {nid} lacks a physical database"),
        }
    };
    let child = pre.fork()?;

    let (effective_parent_wire, mut next_probes, write_ledger) = if cold_access_entry {
        (BranchWireHistory::default(), Vec::new(), None)
    } else {
        (inherited.wire_history, inherited.ancestor_probes, inherited.write_ledger)
    };
    let entering_probes = next_probes.clone();
    let entering_write_ledger = write_ledger.clone();
    let inherited_history = inherited.inherited_history;
    let mut driver = LiveSqlSessionDriver::open(
        child.target(),
        node_write_policy(node),
    )?;
    warm_driver_for_node(&mut driver, node, &mut next_probes)?;
    if let Some(ledger) = write_ledger {
        driver.restore_write_ledger((*ledger).clone())?;
    }
    driver.set_interaction_channel(tree.channel);
    driver.set_current_date(tree.world.session_date());

    let grading_mode = super::rubric::GradingMode::sweep(cfg.self_check, cfg.structural_only);
    let ask_context = review::AskReviewContext { official: matches!(grading_mode, super::rubric::GradingMode::Official),
        bank_sha256: cfg.review_bank_sha256.as_deref(), canonical_intent: canonical_intent.as_deref() };
    let is_live = worker.is_some();
    let resident_worker = worker.as_deref().and_then(|w| {
        let hello = provenance.as_ref()?.measured_hello.as_ref()?;
        if !hello.capabilities.contains("resident_prefix_sha256") {
            return None;
        }
        Some(lineage::ResidentWorker {
            pool_slot: worker_slot,
            process: w.worker_pid()?,
            mount_sha256: hello.mounted_banks_sha256.clone(),
        })
    });
    let mut kv_entry = None;
    let LiveRoomRunOutcome {
        events,
        mut operator_replies,
        awaiting_clarification,
        abort_diag,
        live_spans, settled_live_spans, ask_reviews,
    } = match worker.as_deref_mut() {
        Some(live_worker) => {
            let candidate = !cold_access_entry && unbroken_lineage && resident_worker.is_some()
                && resident_worker == inherited.resident_prefix;
            let slot = candidate.then(|| live_worker.active_kv_slot_id().to_owned());
            match effective_parent_wire.restore(live_worker, slot.as_deref()) {
                Ok(entry) => {
                    kv_entry = Some(entry);
                    run_live_worker_node(tree, &mut driver, &pre, live_worker, node,
                        &effective_parent_wire, &inherited_history, turn_budget, cfg.decode_policy(), ask_context)?
                }
                Err(err) => {
                    let err = anyhow::Error::from(err);
                    if is_unavoidable_worker_fatal_error(&err) { return Err(err); }
                    let mut outcome = LiveRoomRunOutcome::aborted(&err);
                    if let Some(diagnostic) = &mut outcome.abort_diag {
                        diagnostic.abort_kind = super::AbortKind::SessionAbort;
                    }
                    outcome
                }
            }
        }
        None => match run_self_check_reference_steps(
            tree,
            &mut driver,
            node,
            &inherited_history, pre.seed(), ask_context,
        ) {
            Ok(outcome) => outcome,
            Err(err) => LiveRoomRunOutcome::aborted(&err),
        },
    };
    let write_ledger = std::sync::Arc::new(driver.write_ledger().clone());
    let session_socket = driver.session_socket();
    drop(driver);
    let post = child.freeze()?;

    let observed_steps: Vec<ObservedTurnStep> = events
        .iter()
        .map(|ev| observed_action(ev.mode, &ev.payload, &ev.observation))
        .collect();
    let expected_status = node.task_kind.expected_final_status();
    let observed_status =
        derive_observed_status(&observed_steps, abort_diag.is_some(), awaiting_clarification);

    let recorded_operator_replies = operator_replies.clone();
    let forced_turns = rollout::forced_turn_offsets(&live_spans, node.depth(), events.len())?;
    let compact_turns: Vec<_> = events
        .iter()
        .zip(&observed_steps)
        .enumerate()
        .map(|(index, (ev, action))| {
            Ok(CompactNodeTranscriptTurn {
                thinking_budget_forced: forced_turns.contains(&index),
                thinking: ev.thinking.clone(),
                plan: ev.plan.clone(),
                action: action.clone(),
                operator_reply: operator_replies.remove(&index),
                observation: portia_sql::session::format_observation_wire_chunk(&ev.observation)?
                    .into_string(),
            })
        })
        .collect::<Result<_>>()?;
    let evidence: Vec<_> = compact_turns.iter().map(CompactNodeTranscriptTurn::evidence).collect();
    let spec_reviews = review::review_asks(tree, node, &inherited_history, &evidence, &pre,
        ask_context.canonical_intent, &ask_reviews, ask_context.official, ask_context.bank_sha256, false)?;
    let raw_verdict = evaluate_node_submission_with_reviewed_asks(
        &tree.world,
        node,
        NodeSubmission::TurnTrace {
            inherited_history: &inherited_history,
            steps: TraceSteps::Recorded(&evidence),
            pre_state: Some(&pre),
            post_state: Some(&post),
        },
        &tree.ancestors_of(node.node_id())?, &review::reviewed_replies(&spec_reviews),
    );
    let data_verdict = if let Some(abort) = &abort_diag {
        NodeEvalVerdict::Failed {
            failure: OracleFailure::Aborted(abort.message.clone()),
        }
    } else {
        raw_verdict
    };

    let data_passed = data_verdict.is_pass();
    let (verdict, prose_rubric) = super::rubric::grade(
        data_verdict,
        grading_mode,
        &tree.world,
        node,
        evidence,
        (&pre, &post),
        &inherited_history,
    )?
    .into_verdict_and_record();
    let completed_with_usable_poststate = data_passed && abort_diag.is_none()
        && (verdict.is_pass() || matches!(verdict, NodeEvalVerdict::NeedsReview));
    let verdict = review::apply_reviews(verdict, &spec_reviews);
    let elapsed_ms = started.elapsed().as_millis() as u64;
    let schema_trait = tree.world.schema_trait_slug();

    let claim_c_diagnosis = if matches!(verdict, NodeEvalVerdict::Failed { .. }) && cfg.diagnose_failures {
        if let Some(live_worker) = worker.as_deref_mut() {
            Some(super::diagnosis::diagnose_failed_room_on_worker(
                tree,
                node,
                &pre,
                &effective_parent_wire,
                &entering_probes,
                entering_write_ledger.as_deref(),
                &inherited_history,
                session_socket,
                &events,
                &recorded_operator_replies,
                abort_diag.as_ref(),
                &live_spans,
                &settled_live_spans,
                kv_entry,
                turn_budget,
                cfg.decode_policy(),
                grading_mode,
                ask_context,
                live_worker,
            )?)
        } else {
            None
        }
    } else {
        None
    };

    let failure_packet = if let NodeEvalVerdict::Failed { failure } = &verdict {
        let forensic_turns: Vec<ForensicTurnRecord> = events
            .iter()
            .enumerate()
            .map(|(idx, ev)| ForensicTurnRecord {
                turn_index: idx,
                plan: ev.plan.clone(),
                action: observed_steps[idx].clone(),
                observation_error: ev.observation.error.clone(),
            })
            .collect();
        Some(ForensicFailurePacket {
            episode_index: ep,
            tree_id: tree.tree_id.clone(),
            node_id: nid,
            parent_node_id: node.parent_node_id(),
            depth: node.depth(),
            seed: cfg.seed,
            schema_traits: schema_trait.clone(),
            table_count: tree.world.table_count(),
            columns_per_table: tree.world.columns_per_table(),
            language: node.language(),
            task_kind: node.task_kind.clone(),
            read_only: node.is_read_only(),
            operator_policy: node.operator_policy.clone(),
            replay_command: format_replay_command(cfg, ep, nid),
            canonical_intent: canonical_intent.clone(),
            user_prompt: node.user_prompt.clone(),
            ancestor_waves: parent.ancestor_waves.clone(),
            ddl_sql: match pre.dialect() {
                NurseryDialect::Sqlite => tree.world.setup_sql(),
                NurseryDialect::Postgres => format!("BEGIN;\n{}\nCOMMIT;", tree.world.postgres_materialization_sql()?.join("\n")),
            },
            turns: forensic_turns,
            abort_diagnostic: abort_diag,
            coroner_diagnosis: None,
            claim_c_diagnosis: claim_c_diagnosis.clone(),
            reference_sql: extract_reference_sql(node),
            expected_status,
            observed_status,
            table_diff: compute_expected_vs_actual_diff(node, &pre, &post),
            failure: failure.clone(),
        })
    } else {
        None
    };

    let sql_socket_span = if rollout_source.is_none()
        && kv_entry == Some(super::ParentKvEntry::Cold) {
        live_spans.first().filter(|span| matches!(span.kind, portia_runtime::EpisodeSpanKind::EnvironmentSocket { .. })).cloned()
    } else { None };
    let recording = rollout_source.map(|source| (source, live_spans, settled_live_spans.clone()));
    let mut next_wire = if completed_with_usable_poststate { effective_parent_wire } else { BranchWireHistory::default() };
    if completed_with_usable_poststate && is_live {
        next_wire.extend(settled_live_spans);
    } else if completed_with_usable_poststate {
        let disp = if next_wire.is_empty() {
            KvPrefillDisposition::ResetSessionKv
        } else {
            KvPrefillDisposition::PreserveStatefulSessionKv
        };
        next_wire.extend(emit_completed_room_replay_spans(
            node.depth(),
            &node.user_prompt,
            session_socket,
            disp,
            &events,
            &bank_policy,
        )?);
    }

    let mut committed_sql = Vec::new();
    for action in &observed_steps {
        if let ObservedTurnStep::Probe { sql } = action {
            next_probes.push(sql.clone());
        } else if let Some(sql) = action.committed() {
            committed_sql.push(sql.to_owned());
        }
    }

    let mut next_ancestors = parent.ancestor_waves.clone();
    next_ancestors.push(AncestorWaveSummary {
        node_id: nid,
        depth: node.depth(),
        user_prompt: node.user_prompt.clone(),
        committed_sql,
        terminal_mode: events.last().map(|e| e.mode),
        terminal_payload: events.last().map(|e| e.payload.clone()).unwrap_or_default(),
    });

    let mut next_history = inherited_history.clone();
    if completed_with_usable_poststate {
        next_history.push(PublicRoomEvidence {
            request: node.user_prompt.clone(),
            turns: compact_turns
                .iter()
                .map(CompactNodeTranscriptTurn::evidence)
                .collect(),
        });
    }
    let receipt_lineage =
        super::LineageContinuity::from_entry(needs_checkpoint_rescue, unbroken_lineage);
    let mut receipt = ScenarioNodeReceipt {
        trigger_clock: (pre.dialect() == NurseryDialect::Postgres).then(|| pre.clock()),
        rollout: None,
        sql_socket_span,
        episode_index: ep,
        tree_id: tree.tree_id.clone(),
        node_id: nid,
        parent_node_id: node.parent_node_id(),
        depth: node.depth(),
        act: tree.act,
        difficulty_tier: node.difficulty_tier(&tree.world),
        schema_archetype: None,
        persona: node.persona(),
        modifiers: node.active_modifiers(),
        stance: node.stance,
        schema_trait,
        table_count: tree.world.table_count(),
        language: node.language(),
        subagent_brief_style: node.subagent_brief_style,
        task_kind: node.task_kind.clone(),
        user_prompt: node.user_prompt.clone(),
        canonical_intent,
        expected_status,
        observed_status,
        verdict,
        prose_rubric,
        spec_reviews,
        completed_with_usable_poststate: Some(completed_with_usable_poststate),
        inherited_history,
        lineage: receipt_lineage,
        turns_executed: events.len(),
        unfinished_thinking_budget_forced: forced_turns.contains(&events.len()),
        worker_slot,
        wire_style: live_wire_style,
        kv_entry,
        elapsed_ms,
        claim_c_diagnosis,
        turns: compact_turns,
    };

    if let Some((source, spans, settled_spans)) = recording {
        let bank = cfg.review_bank_sha256.as_deref().context("rollout room lacks its loaded CalibrationTrain bank")?;
        receipt.rollout = Some(super::RecordedSqlRoom::seal(&receipt, source, spans, settled_spans, bank)?);
    }

    Ok(ExecutedNodeOutcome {
        receipt,
        failure_packet,
        next_frontier: NodeParentFrontier {
            physical: Some(post),
            write_ledger: completed_with_usable_poststate.then_some(write_ledger),
            lineage: if !completed_with_usable_poststate {
                LineageContinuity::BrokenAncestor
            } else {
                receipt_lineage
            },
            resident_prefix: if completed_with_usable_poststate && unbroken_lineage { resident_worker } else { None },
            resident_snapshot: None,
            wire_history: next_wire,
            ancestor_probes: next_probes,
            ancestor_waves: next_ancestors,
            inherited_history: next_history,
        },
    })
}
