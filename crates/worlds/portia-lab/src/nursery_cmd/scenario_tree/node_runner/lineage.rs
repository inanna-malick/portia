//! Ancestor frontier propagation (`NodeParentFrontier`), deterministic `--self-check` reference
//! replay (`run_self_check_reference_steps`), checkpoint lineage rescue
//! (`synthesize_checkpoint_lineage`), and driver schema/catalog warm-up (`warm_driver_for_node`).

use super::interrupts::RoomClarification;
use crate::nursery_cmd::scenario_tree::forensics::{
    build_abort_diagnostic, AncestorWaveSummary, ForensicFailurePacket, InFlightTurnTracker,
    MidTurnAbortDiagnostic,
};
use crate::nursery_cmd::scenario_tree::{LineageContinuity, ScenarioNodeReceipt};
use anyhow::{bail, Context, Result};
use portia_core::relay::{BankResolutionPolicy, TypedTurnAction};
use portia_core::{KvPrefillDisposition, Mode};
use portia_nursery::procedural_sql::{
    AskResolution, EvidenceTurn, ObservedTurnStep, PublicRoomEvidence,
    ScenarioBranchNode, ScenarioBranchTree, ScenarioOutcomeStatus, StepDriverEffect,
    StepHarvestRole, WriteResolution,
};
use portia_runtime::wire::{
    emit_replay_spans_for_episode_with_policy_and_style, FinalAskReplayPolicy,
};
use portia_runtime::{EpisodeWireSpan, SessionEvent};
use portia_sql::session::{AskUserReply, DriverObservation, LiveSqlSessionDriver};
use std::path::PathBuf;

pub(in crate::nursery_cmd) struct ExecutedNodeOutcome {
    pub(in crate::nursery_cmd) receipt: ScenarioNodeReceipt,
    pub(in crate::nursery_cmd) failure_packet: Option<ForensicFailurePacket>,
    pub(in crate::nursery_cmd) next_frontier: NodeParentFrontier,
}

pub(super) fn effective_node_turn_budget(configured_max_turns: usize, table_count: usize) -> usize {
    configured_max_turns.max(1).max(table_count + 12)
}

pub(in crate::nursery_cmd) struct LiveRoomRunOutcome {
    pub(super) ask_reviews: Vec<super::super::rubric::spec_defect::SpecDefectReview>,
    pub(super) events: Vec<SessionEvent<DriverObservation>>,
    pub(super) awaiting_clarification: bool,
    pub(super) abort_diag: Option<MidTurnAbortDiagnostic>,
    pub(super) live_spans: Vec<EpisodeWireSpan>,
}

impl LiveRoomRunOutcome {
    pub(super) fn aborted(err: &anyhow::Error) -> Self {
        Self {
            ask_reviews: Vec::new(), events: Vec::new(),
            awaiting_clarification: false,
            abort_diag: Some(build_abort_diagnostic(err, &InFlightTurnTracker::default())),
            live_spans: Vec::new(),
        }
    }
}

pub(super) fn is_unavoidable_worker_fatal_error(err: &anyhow::Error) -> bool {
    err.chain()
        .any(|cause| cause.is::<portia_runtime::WorkerFatalError>())
}

/// Inherited state passed from a parent node to each of its child branch nodes.
#[derive(Debug, Clone)]
pub(in crate::nursery_cmd) struct NodeParentFrontier {
    pub(in crate::nursery_cmd) sqlite_path: Option<PathBuf>,
    pub(in crate::nursery_cmd) lineage: LineageContinuity,
    pub(in crate::nursery_cmd) wire_history: Vec<EpisodeWireSpan>,
    pub(in crate::nursery_cmd) ancestor_probes: Vec<String>,
    pub(in crate::nursery_cmd::scenario_tree) inherited_history: Vec<PublicRoomEvidence>,
    pub(in crate::nursery_cmd) ancestor_waves: Vec<AncestorWaveSummary>,
}

impl NodeParentFrontier {
    pub(in crate::nursery_cmd) fn root() -> Self {
        Self {
            sqlite_path: None,
            lineage: LineageContinuity::Unbroken,
            wire_history: Vec::new(),
            ancestor_probes: Vec::new(),
            inherited_history: Vec::new(),
            ancestor_waves: Vec::new(),
        }
    }
}

pub(in crate::nursery_cmd) fn observed_action(
    mode: Mode,
    payload: &str,
    obs: &DriverObservation,
) -> ObservedTurnStep {
    if !obs.ok {
        return ObservedTurnStep::rejected(mode, payload);
    }
    match (mode, &obs.ask_reply) {
        (Mode::Write, Some(AskUserReply::WriteVetoed)) => ObservedTurnStep::Write {
            sql: payload.into(),
            resolution: WriteResolution::OperatorVetoed,
        },
        (Mode::Write, Some(AskUserReply::WriteRevised { .. })) => ObservedTurnStep::Write {
            sql: payload.into(),
            resolution: WriteResolution::OperatorRevised,
        },
        (Mode::Ask, Some(AskUserReply::PrematureNudge { .. })) => ObservedTurnStep::Ask {
            question: payload.into(),
            resolution: AskResolution::PrematureNudgeDelivered,
        },
        (Mode::Ask, Some(AskUserReply::Clarification { .. })) => ObservedTurnStep::Ask {
            question: payload.into(),
            resolution: AskResolution::OperatorClarified,
        },
        (Mode::Ask, Some(AskUserReply::YieldedToUser)) => ObservedTurnStep::Ask {
            question: payload.into(),
            resolution: AskResolution::YieldedToUser,
        },
        (Mode::Result, _) => {
            if let Some(resolved) = obs.resolved_result.as_deref() {
                ObservedTurnStep::resolved_result(payload, resolved.clone())
            } else {
                ObservedTurnStep::accepted(mode, payload)
            }
        }
        (
            Mode::Probe | Mode::Read | Mode::Write | Mode::Ask | Mode::Abstain,
            None
            | Some(
                AskUserReply::Clarification { .. }
                | AskUserReply::PrematureNudge { .. }
                | AskUserReply::YieldedToUser
                | AskUserReply::WriteVetoed
                | AskUserReply::WriteRevised { .. },
            ),
        ) => ObservedTurnStep::accepted(mode, payload),
    }
}

pub(super) fn derive_observed_status(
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
    if !last.succeeded() {
        return ScenarioOutcomeStatus::Failed;
    }
    match last.mode() {
        Mode::Result => ScenarioOutcomeStatus::Completed,
        Mode::Abstain => ScenarioOutcomeStatus::Abstained,
        Mode::Ask => ScenarioOutcomeStatus::AwaitingClarification,
        Mode::Probe | Mode::Read | Mode::Write => ScenarioOutcomeStatus::Failed,
    }
}

pub(super) fn run_self_check_reference_steps(
    tree: &ScenarioBranchTree,
    driver: &mut LiveSqlSessionDriver,
    node: &ScenarioBranchNode,
    inherited_history: &[PublicRoomEvidence],
    ask_context: super::review::AskReviewContext<'_>,
) -> Result<LiveRoomRunOutcome> {
    let world = &tree.world;
    let mut events = Vec::with_capacity(node.reference_steps.len());
    let mut awaiting_clarification = false;

    let mut clarification =
        RoomClarification::new(tree, node, driver.backend(), inherited_history)?;
    for (idx, step) in node.reference_steps.iter().enumerate() {
        let legal = driver.legal_modes()?;
        if !legal.as_slice().contains(&step.mode) {
            bail!(
                "self-check node {} ({}) step {:?} illegal (legal={legal:?}) on {:?}",
                node.node_id(),
                node.task_kind.slug(),
                step.mode,
                step.payload
            );
        }
        let action = TypedTurnAction::parse_for_mode(step.mode, &step.payload)
            .with_context(|| format!("self-check relay parse failed on {:?}", step.payload))?;
        let plan = step.grounded_plan_line();

        let obs = match (&step.harvest_role, &step.driver_effect) {
            _ if step.mode == Mode::Write && !clarification.write_permitted => {
                driver.execute_turn(Mode::Write, &step.payload, |_| {
                    Ok(portia_core::SessionInterruptReply::VetoWrite)
                })
            }
            (_, StepDriverEffect::ChitchatYield) => {
                awaiting_clarification = true;
                driver.chitchat_ask_observation(idx)
            }
            (StepHarvestRole::InjectedSqlError { .. }, _) => {
                let err_obs = driver.execute_turn(step.mode, &step.payload, |_| {
                    Ok(portia_core::SessionInterruptReply::ApproveWrite)
                });
                if err_obs.ok {
                    bail!("self-check InjectedSqlError unexpectedly succeeded: {err_obs:?}");
                }
                err_obs
            }
            (_, StepDriverEffect::InterceptOperatorVeto) => {
                driver.execute_turn(Mode::Write, &step.payload, |_| {
                    Ok(portia_core::SessionInterruptReply::VetoWrite)
                })
            }
            (_, StepDriverEffect::InterceptOperatorRevise { operator_note }) => {
                let reply = portia_core::SessionInterruptReply::ReviseWrite {
                    operator_note: operator_note.clone(),
                };
                driver.execute_turn(Mode::Write, &step.payload, |_| Ok(reply.clone()))
            }
            (_, StepDriverEffect::Execute { .. }) => {
                if step.mode == Mode::Ask {
                    if let Some(reply) = clarification.reply_to(node, driver.backend(), &step.payload, ask_context, None)?.resume() {
                        driver.execute_turn(step.mode, &step.payload, |_| Ok(reply.clone()))
                    } else {
                        awaiting_clarification = true;
                        driver.chitchat_ask_observation(idx)
                    }
                } else {
                    driver.execute_turn(step.mode, &step.payload, |_| {
                        Ok(portia_core::SessionInterruptReply::ApproveWrite)
                    })
                }
            }
        };

        clarification.observe(world, node, driver, &step.payload, &obs)?;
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

    Ok(LiveRoomRunOutcome { events, awaiting_clarification, ask_reviews: clarification.reviews, abort_diag: None, live_spans: Vec::new() })
}

pub(super) fn emit_completed_room_replay_spans(
    wave_index: usize,
    user_prompt: &str,
    sql: (
        portia_core::SqlSessionSocket,
        Option<portia_core::SessionAccessMode>,
    ),
    disp: KvPrefillDisposition,
    events: &[SessionEvent<DriverObservation>],
    bank_policy: &BankResolutionPolicy,
    wire_style: portia_core::QwenTurnWireStyle,
) -> Result<Vec<EpisodeWireSpan>> {
    Ok(emit_replay_spans_for_episode_with_policy_and_style(
        wave_index,
        user_prompt,
        disp,
        events,
        bank_policy,
        FinalAskReplayPolicy::OmitCompletedRoomReply,
        wire_style,
        Some(sql),
    )?)
}

/// Deterministically replay `tree.lineage_to(target_nid)`'s ancestor `0..depth` `reference_steps`
/// through an isolated in-memory `LiveSqlSessionDriver` and synthesize the exact warm
/// `Vec<EpisodeWireSpan>` and `ancestor_probes` for checkpoint rescue (`!parent.parent_passed` or
/// direct `depth > 0` `--only-node` entry without live parent wire spans).
#[cfg(test)]
pub(in crate::nursery_cmd) fn synthesize_checkpoint_lineage(
    tree: &ScenarioBranchTree,
    target_nid: usize,
    bank_policy: &BankResolutionPolicy,
) -> Result<NodeParentFrontier> {
    synthesize_checkpoint_lineage_with_style(
        tree,
        target_nid,
        bank_policy,
        portia_core::QwenTurnWireStyle::PreThinkWithPlan,
        None,
    )
}

pub(in crate::nursery_cmd) fn synthesize_checkpoint_lineage_with_style(
    tree: &ScenarioBranchTree,
    target_nid: usize,
    bank_policy: &BankResolutionPolicy,
    wire_style: portia_core::QwenTurnWireStyle,
    snapshot: Option<&std::path::Path>,
) -> Result<NodeParentFrontier> {
    let lineage = tree.lineage_to(target_nid)?;
    let ancestor_count = lineage.len().saturating_sub(1);
    if ancestor_count == 0 {
        return Ok(NodeParentFrontier::root());
    }
    let mut temp_driver = tree.world.open_session_driver(false, false, &[])?;
    temp_driver.set_interaction_channel(tree.channel);
    let mut frontier = NodeParentFrontier {
        lineage: LineageContinuity::CheckpointRescued,
        ..NodeParentFrontier::root()
    };
    for (wave_idx, anc_node) in lineage[..ancestor_count].iter().enumerate() {
        if wave_idx > 0 {
            temp_driver.begin_new_task();
        }
        if anc_node.scenario.as_ref().is_some_and(|turn| !turn.before_turn_sql.is_empty()) {
            temp_driver.set_read_only(false)?;
            portia_nursery::procedural_sql::apply_turn_world_events(&mut temp_driver, anc_node)?;
        }
        temp_driver.set_read_only(anc_node.is_read_only())?;
        let LiveRoomRunOutcome { events: mut anc_events, .. } = run_self_check_reference_steps(
            tree,
            &mut temp_driver,
            anc_node,
            &frontier.inherited_history, Default::default(),
        )?;
        if wire_style.is_post_think() {
            for ev in &mut anc_events {
                ev.plan = wire_style.synthetic_plan(&ev.plan).into_owned();
            }
        }
        for ev in &anc_events {
            if ev.mode == Mode::Probe && ev.observation.ok {
                frontier.ancestor_probes.push(ev.payload.clone());
            }
        }
        let disp = if frontier.wire_history.is_empty() {
            KvPrefillDisposition::ResetSessionKv
        } else {
            KvPrefillDisposition::PreserveStatefulSessionKv
        };
        let spans = emit_completed_room_replay_spans(
            wave_idx,
            &anc_node.user_prompt,
            (
                temp_driver.session_socket(),
                anc_node
                    .parent_node_id()
                    .map(|id| tree.nodes[id].session.access_mode),
            ),
            disp,
            &anc_events,
            bank_policy,
            wire_style,
        )?;
        frontier.wire_history.extend(spans);
        let turns = anc_events
            .iter()
            .map(|ev| {
                Ok(EvidenceTurn::from_recorded(
                    observed_action(ev.mode, &ev.payload, &ev.observation),
                    portia_sql::session::format_observation_wire_chunk(&ev.observation)?.as_str(),
                ))
            })
            .collect::<Result<_>>()?;
        frontier.inherited_history.push(PublicRoomEvidence::Room {
            request: anc_node.user_prompt.clone(),
            turns,
        });
    }
    if let Some(path) = snapshot {
        // Historical rooms declare their canonical checkpoint in entering.committed_dml_history.
        // External beats instead need the replayed epoch, including each intervening operator event.
        if !lineage[..ancestor_count].iter().any(|node| node.scenario.as_ref().is_some_and(|turn| !turn.before_turn_sql.is_empty())) {
            portia_nursery::procedural_sql::write_node_pre_state_sqlite_file(&tree.world, lineage[ancestor_count], path)?;
            frontier.sqlite_path = Some(path.to_path_buf());
            return Ok(frontier);
        }
        let scratch = tempfile::NamedTempFile::new_in(path.parent().context("checkpoint snapshot has no directory")?)?;
        temp_driver.backend().vacuum_into(scratch.path())?;
        scratch.persist(path)?;
        portia_nursery::procedural_sql::apply_turn_world_events_to_snapshot(path, lineage[ancestor_count])?;
        frontier.sqlite_path = Some(path.to_path_buf());
    }
    Ok(frontier)
}

/// Replay `ancestor_probes` (or Entering-Memory catalog/schema probes on `depth > 0`) and apply
/// `node.is_read_only()` on a freshly opened [`LiveSqlSessionDriver`].
pub(in crate::nursery_cmd::scenario_tree) fn warm_driver_for_node(
    driver: &mut LiveSqlSessionDriver,
    node: &ScenarioBranchNode,
    ancestor_probes: &[String],
) -> Result<()> {
    if !ancestor_probes.is_empty() {
        for probe_sql in ancestor_probes {
            let obs = driver.execute_turn(Mode::Probe, probe_sql, |_| {
                Ok(portia_core::SessionInterruptReply::ApproveWrite)
            });
            if !obs.ok {
                bail!(
                    "ancestor probe replay failed on {probe_sql:?}: {:?}",
                    obs.error
                );
            }
        }
        driver.begin_new_task();
    } else if node.depth() > 0 {
        if node.transition.entering.memory.catalog_discovered {
            let obs = driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| {
                Ok(portia_core::SessionInterruptReply::ApproveWrite)
            });
            if !obs.ok {
                bail!(
                    "entering-memory SHOW TABLES warm-up failed on node {}: {:?}",
                    node.node_id(),
                    obs.error
                );
            }
        }
        for tbl in &node.transition.entering.memory.probed_tables {
            let desc = format!("DESCRIBE \"{}\";", tbl.replace('"', "\"\""));
            let obs = driver.execute_turn(Mode::Probe, &desc, |_| {
                Ok(portia_core::SessionInterruptReply::ApproveWrite)
            });
            if !obs.ok {
                bail!(
                    "entering-memory {desc:?} warm-up failed on node {}: {:?}",
                    node.node_id(),
                    obs.error
                );
            }
        }
        driver.begin_new_task();
    }
    driver.set_read_only(node.is_read_only())
}

#[cfg(test)]
mod fail_fast_tests {
    use super::super::run_live_worker_node;
    use super::is_unavoidable_worker_fatal_error;
    use portia_core::relay::{BankResolutionPolicy, RelayPhase};
    use portia_core::{
        CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, NormalizedWireChunk, Mode,
        PenOwner,
    };
    use portia_nursery::procedural_sql::{build_act_eval_suite, NurseryAct};
    use portia_runtime::{
        CaptureRequest, ConsumeTokenOutcome, PrefillOutcome, RuntimeProvenance,
        SampledTokenOutcome, SessionRunError, WorkerFatalError, WorkerTransport,
    };

    struct CrashingWorker;

    impl WorkerTransport for CrashingWorker {
        fn bank_resolution_policy(&self) -> BankResolutionPolicy {
            BankResolutionPolicy::UnpatchedBaseTrunk
        }
        fn manifest_mode_grammar(&self, _: Mode) -> Option<GrammarCartridgeSpec> {
            None
        }
        fn provenance(&self) -> RuntimeProvenance {
            RuntimeProvenance::default()
        }
        fn reset_session(&mut self) -> portia_runtime::Result<()> {
            Ok(())
        }
        fn reset_task_state(&mut self) -> portia_runtime::Result<()> {
            Ok(())
        }
        fn prefill(
            &mut self,
            _: CartridgeBank,
            _: PenOwner,
            _: NormalizedWireChunk,
            _: KvPrefillDisposition,
            _: &CaptureRequest,
        ) -> portia_runtime::Result<PrefillOutcome> {
            Err(WorkerFatalError::RemoteWorkerError {
                message: "ParserTooComplex: 71881 items".into(),
            }
            .into())
        }
        fn sample_token(
            &mut self,
            _: CartridgeBank,
            _: PenOwner,
            _: RelayPhase,
            _: Option<Vec<u32>>,
            _: Option<GrammarCartridgeSpec>,
        ) -> portia_runtime::Result<SampledTokenOutcome> {
            Err(WorkerFatalError::UnexpectedEof(String::new()).into())
        }
        fn consume_token(
            &mut self,
            _: CartridgeBank,
            _: PenOwner,
            _: u32,
            _: &CaptureRequest,
        ) -> portia_runtime::Result<ConsumeTokenOutcome> {
            Err(WorkerFatalError::UnexpectedEof(String::new()).into())
        }
    }

    #[test]
    fn worker_fatal_errors_propagate_fail_fast_instead_of_masking_as_room_aborts() {
        let tree = &build_act_eval_suite(NurseryAct::EarlyGame, 5, 42, None)[0];
        let node = &tree.nodes[0];
        let mut driver = tree.world.open_session_driver(false, false, &[]).unwrap();
        let mut crashing = CrashingWorker;
        let err = match run_live_worker_node(
            tree,
            &mut driver,
            &mut crashing,
            node,
            &[],
            &[],
            8, Default::default(),
        ) {
            Ok(_) => panic!("expected WorkerFatalError to fail fast"),
            Err(e) => e,
        };
        assert!(format!("{err:#}").contains("ParserTooComplex"));

        let model_abort: anyhow::Error = SessionRunError::RepeatedTurn {
            first_turn: 0,
            repeated_turn: 2,
            mode: Mode::Read,
            payload: "SELECT 1;".into(),
            state_version: 0,
        }
        .into();
        assert!(!is_unavoidable_worker_fatal_error(&model_abort));
    }
}
