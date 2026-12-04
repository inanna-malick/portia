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
    apply_turn_world_events_to_backend, execute_statement, AskResolution, EvidenceTurn, FrozenRoom,
    NurseryDatabaseSweep, NurseryDialect, ObservedTurnStep, ProceduralSqlWorld, PublicRoomEvidence, RoomClock,
    ScenarioBranchNode, ScenarioBranchTree, ScenarioOutcomeStatus, StepDriverEffect,
    StepHarvestRole, WriteResolution,
};
use portia_runtime::wire::{
    emit_replay_spans_for_episode_with_policy_and_style, FinalAskReplayPolicy,
};
use portia_runtime::{EpisodeWireSpan, SessionEvent};
use portia_sql::session::{AskUserReply, DriverObservation, LiveSqlSessionDriver};
use sha2::{Digest, Sha256};
use std::sync::Arc;

pub(in crate::nursery_cmd) struct ExecutedNodeOutcome {
    pub(in crate::nursery_cmd) receipt: ScenarioNodeReceipt,
    pub(in crate::nursery_cmd) failure_packet: Option<ForensicFailurePacket>,
    pub(in crate::nursery_cmd) next_frontier: NodeParentFrontier,
}

pub(super) fn effective_node_turn_budget(configured_max_turns: usize, table_count: usize) -> usize {
    configured_max_turns.max(1).max(table_count + 12)
}

pub(in crate::nursery_cmd) struct LiveRoomRunOutcome {
    pub(super) operator_replies: std::collections::BTreeMap<usize, portia_core::SessionInterruptReply>,
    pub(super) ask_reviews: Vec<super::super::rubric::spec_defect::SpecDefectReview>,
    pub(super) events: Vec<SessionEvent<DriverObservation>>,
    pub(super) awaiting_clarification: bool,
    pub(super) abort_diag: Option<MidTurnAbortDiagnostic>,
    pub(super) live_spans: Vec<EpisodeWireSpan>,
}

impl LiveRoomRunOutcome {
    pub(super) fn aborted(err: &anyhow::Error) -> Self {
        Self {
            operator_replies: Default::default(),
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

/// Immutable per-room wire segments. A branch only hashes and stores the newly emitted room.
#[derive(Clone, Debug)]
pub(in crate::nursery_cmd) struct BranchWireHistory {
    latest: Option<Arc<RoomWire>>,
    digest: Option<Sha256>,
    token_count: usize,
    pub(super) has_tool_obs: bool,
}

#[derive(Debug)]
struct RoomWire {
    parent: Option<Arc<RoomWire>>,
    spans: Vec<EpisodeWireSpan>,
}

impl Default for BranchWireHistory {
    fn default() -> Self {
        Self {
            latest: None,
            digest: Some(Sha256::new()),
            token_count: 0,
            has_tool_obs: false,
        }
    }
}

impl BranchWireHistory {
    pub(in crate::nursery_cmd) fn is_empty(&self) -> bool {
        self.latest.is_none()
    }

    pub(super) fn extend(&mut self, spans: Vec<EpisodeWireSpan>) {
        if spans.is_empty() {
            return;
        }
        for span in &spans {
            self.has_tool_obs |= matches!(
                span.kind,
                portia_runtime::EpisodeSpanKind::ToolObservation { .. }
            );
            if let Some(digest) = self.digest.as_mut() {
                match span.hash_consumed_tokens(digest) {
                    Some(count) => self.token_count += count,
                    None => self.digest = None,
                }
            }
        }
        self.latest = Some(Arc::new(RoomWire {
            parent: self.latest.take(),
            spans,
        }));
    }

    pub(super) fn segments(&self) -> impl Iterator<Item = &[EpisodeWireSpan]> {
        let mut rooms = Vec::new();
        let mut current = self.latest.as_deref();
        while let Some(room) = current {
            rooms.push(room.spans.as_slice());
            current = room.parent.as_deref();
        }
        rooms.into_iter().rev()
    }

    #[cfg(test)]
    pub(in crate::nursery_cmd) fn iter(&self) -> impl Iterator<Item = &EpisodeWireSpan> {
        self.segments().flatten()
    }

    pub(super) fn restore(
        &self,
        worker: &mut (impl portia_runtime::WorkerTransport + ?Sized),
        candidate_slot: Option<&str>,
    ) -> portia_runtime::Result<super::super::ParentKvEntry> {
        use super::super::ParentKvEntry;
        if self.is_empty() {
            return Ok(ParentKvEntry::Cold);
        }
        if let Some(slot) = candidate_slot {
            let checked = worker.clone_kv_slot_with_role(slot, slot, None, Vec::new())?;
            if self.matches(&checked, &worker.bank_resolution_policy()) {
                return Ok(ParentKvEntry::Resident);
            }
        }

        worker.reset_session()?;
        let mut disposition = KvPrefillDisposition::ResetSessionKv;
        for room in self.segments() {
            portia_runtime::replay_wire_spans_into_worker(worker, room, disposition)?;
            disposition = KvPrefillDisposition::AppendIntraTurnKv;
        }
        Ok(ParentKvEntry::Replayed)
    }

    pub(super) fn matches(&self, receipt: &portia_runtime::ClonedKvSlotOutcome, policy: &portia_core::relay::BankResolutionPolicy) -> bool {
        receipt.existed
            && !receipt.reprefilled
            && self.token_count > 0
            && receipt.seq_len == self.token_count
            && self.digest.as_ref().is_some_and(|hash| {
                receipt
                    .prefix_sha256
                    .as_ref()
                    .is_some_and(|actual| actual == &policy.bind_prefix_digest(format!("{:x}", hash.clone().finalize())))
            })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::nursery_cmd) struct ResidentWorker {
    pub(in crate::nursery_cmd) pool_slot: usize,
    pub(super) process: u32,
    pub(super) mount_sha256: Option<String>,
}

/// A finished whole-room prefix is immutable until its last scheduled child forks it.
#[derive(Debug)]
pub(in crate::nursery_cmd) struct ResidentSnapshot {
    owner: std::sync::Weak<std::sync::Mutex<portia_runtime::StdioQwenWorkerClient>>,
    name: String,
}

impl ResidentSnapshot {
    pub(in crate::nursery_cmd) fn save(
        worker: &portia_runtime::SharedStdioWorkerHandle,
        tree_index: usize,
        node_id: usize,
    ) -> portia_runtime::Result<Option<Self>> {
        let name = format!("nursery_parent.{tree_index}.{node_id}");
        let existed = Self::clone_for_residency(worker, worker.kv_slot(), &name)?;
        Ok(existed.then(|| Self { owner: worker.downgrade_worker(), name }))
    }

    pub(in crate::nursery_cmd) fn fork(
        &self,
        worker: &portia_runtime::SharedStdioWorkerHandle,
    ) -> portia_runtime::Result<bool> {
        if !self.owner.ptr_eq(&worker.downgrade_worker()) {
            return Ok(false);
        }
        Self::clone_for_residency(worker, &self.name, worker.kv_slot())
    }

    fn clone_for_residency(
        worker: &portia_runtime::SharedStdioWorkerHandle,
        from: &str,
        to: &str,
    ) -> portia_runtime::Result<bool> {
        match worker.with_physical(|physical| physical.clone_kv_slot(from, to)) {
            // A missing or unusable prefix falls back to the recorded span replay.
            // A poisoned process is different: acknowledgement and commitment are unknown.
            Err(portia_runtime::RuntimeError::SlotPoisoned { .. }) => Ok(false),
            result => result,
        }
    }
}

impl Drop for ResidentSnapshot {
    fn drop(&mut self) {
        if let Some(owner) = self.owner.upgrade() {
            let _ = owner.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
                .drop_kv_slot(&self.name);
        }
    }
}

/// Inherited state passed from a parent node to each of its child branch nodes.
#[derive(Debug, Clone)]
pub(in crate::nursery_cmd) struct NodeParentFrontier {
    pub(in crate::nursery_cmd) physical: Option<FrozenRoom>,
    pub(in crate::nursery_cmd) write_ledger: Option<Arc<portia_sql::session::SessionDbWriteLedger>>,
    pub(in crate::nursery_cmd) lineage: LineageContinuity,
    pub(in crate::nursery_cmd) wire_history: BranchWireHistory,
    /// Exclusive physical worker process and pool slot that produced this room.
    pub(in crate::nursery_cmd) resident_prefix: Option<ResidentWorker>,
    pub(in crate::nursery_cmd) resident_snapshot: Option<Arc<ResidentSnapshot>>,
    pub(in crate::nursery_cmd) ancestor_probes: Vec<String>,
    pub(in crate::nursery_cmd::scenario_tree) inherited_history: Vec<PublicRoomEvidence>,
    pub(in crate::nursery_cmd) ancestor_waves: Vec<AncestorWaveSummary>,
}

impl NodeParentFrontier {
    pub(in crate::nursery_cmd) fn root() -> Self {
        Self {
            physical: None,
            write_ledger: None,
            lineage: LineageContinuity::Unbroken,
            wire_history: BranchWireHistory::default(),
            resident_prefix: None,
            resident_snapshot: None,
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
    seed: &FrozenRoom,
    ask_context: super::review::AskReviewContext<'_>,
) -> Result<LiveRoomRunOutcome> {
    let mut events = Vec::with_capacity(node.reference_steps.len());
    let mut operator_replies = std::collections::BTreeMap::new();
    let mut awaiting_clarification = false;

    let mut clarification =
        RoomClarification::new(tree, node, inherited_history, seed)?;
    let mut grammar = (seed.dialect() == NurseryDialect::Postgres)
        .then(super::super::bank_io::ReferenceSqlGrammar::new).transpose()?;
    for (idx, step) in node.reference_steps.iter().enumerate() {
        if let Some(grammar) = &mut grammar {
            grammar.check(driver, step).with_context(|| format!("room {} reference step {idx}", node.node_id()))?;
        }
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
                let image = driver.database_snapshot()?;
                let writes = driver.task_writes_committed();
                let err_obs = driver.execute_turn(step.mode, &step.payload, |_| {
                    Ok(portia_core::SessionInterruptReply::ApproveWrite)
                });
                if err_obs.ok || err_obs.rows_affected != 0 || driver.task_writes_committed() != writes
                    || driver.database_snapshot()? != image {
                    bail!("injected reference SQL error succeeded or changed the room: {err_obs:?}");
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
                        let observation = driver.execute_turn(step.mode, &step.payload, |_| Ok(reply.clone()));
                        if observation.ok {
                            operator_replies.insert(idx, reply);
                        }
                        observation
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

        if grammar.is_some() && !matches!(step.harvest_role, StepHarvestRole::InjectedSqlError { .. }) {
            anyhow::ensure!(obs.ok, "room {} reference step {idx} failed: {:?}", node.node_id(), obs.error);
        }
        clarification.observe(node, driver, &step.payload, &obs)?;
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

    Ok(LiveRoomRunOutcome { events, operator_replies, awaiting_clarification, ask_reviews: clarification.reviews, abort_diag: None, live_spans: Vec::new() })
}

pub(super) fn emit_completed_room_replay_spans(
    wave_index: usize,
    user_prompt: &str,
    sql: portia_sql_types::SqlSessionSocket,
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
    synthesize_checkpoint_lineage_with_style_on(
        tree,
        target_nid,
        bank_policy,
        portia_core::QwenTurnWireStyle::PreThinkWithPlan,
        &NurseryDatabaseSweep::start(Default::default())?,
    )
}

/// Fork the issued parent epoch once before applying any new external events.
pub(in crate::nursery_cmd) fn apply_node_events(
    parent: &FrozenRoom, node: &ScenarioBranchNode, clock: RoomClock,
) -> Result<FrozenRoom> {
    let entering = parent.at_clock(clock);
    if node.scenario.before_turn_sql.is_empty() {
        return Ok(entering);
    }
    let room = entering.fork()?;
    let db = room.open()?;
    apply_turn_world_events_to_backend(&db, node)?;
    drop(db);
    room.freeze()
}

/// Reconstruct a canonical checkpoint from its seed, earlier committed DML, and entering events.
pub(in crate::nursery_cmd) fn prepare_node_prestate(
    sweep: &NurseryDatabaseSweep, world: &ProceduralSqlWorld, node: &ScenarioBranchNode,
) -> Result<FrozenRoom> {
    let seed = sweep.world(world)?;
    let history = node.transition.entering.committed_dml_history();
    if history.is_empty() {
        return apply_node_events(&seed, node, RoomClock::for_turn(node.node_id())?);
    }
    let room = seed.at_turn(node.node_id())?.fork()?;
    let db = room.open()?;
    for sql in history {
        execute_statement(&db, sql)?;
    }
    apply_turn_world_events_to_backend(&db, node)?;
    drop(db);
    room.freeze()
}

pub(in crate::nursery_cmd) fn synthesize_checkpoint_lineage_with_style_on(
    tree: &ScenarioBranchTree,
    target_nid: usize,
    bank_policy: &BankResolutionPolicy,
    wire_style: portia_core::QwenTurnWireStyle,
    sweep: &NurseryDatabaseSweep,
) -> Result<NodeParentFrontier> {
    let lineage = tree.lineage_to(target_nid)?;
    let ancestor_count = lineage.len().saturating_sub(1);
    if ancestor_count == 0 {
        return Ok(NodeParentFrontier::root());
    }
    let seed = sweep.world(&tree.world)?;
    let mut previous_post = None;
    let mut frontier = NodeParentFrontier {
        lineage: LineageContinuity::CheckpointRescued,
        ..NodeParentFrontier::root()
    };
    for (wave_idx, anc_node) in lineage[..ancestor_count].iter().enumerate() {
        let cold = changes_session_access(tree, anc_node);
        let pre = if let Some(parent) = previous_post.as_ref().filter(|_| !cold) {
            apply_node_events(parent, anc_node, RoomClock::for_turn(anc_node.node_id())?)?
        } else {
            prepare_node_prestate(sweep, &tree.world, anc_node)?
        };
        let replay = pre.fork()?;
        let mut temp_driver = LiveSqlSessionDriver::open(replay.target(), node_write_policy(anc_node))?;
        temp_driver.set_interaction_channel(tree.channel);
        if cold {
            frontier.wire_history = BranchWireHistory::default();
            frontier.ancestor_probes.clear();
            frontier.write_ledger = None;
        }
        warm_driver_for_node(&mut temp_driver, anc_node, &mut frontier.ancestor_probes)?;
        if let Some(ledger) = frontier.write_ledger.as_deref() {
            temp_driver.restore_write_ledger(ledger.clone())?;
        }
        let LiveRoomRunOutcome { events: mut anc_events, .. } = run_self_check_reference_steps(
            tree,
            &mut temp_driver,
            anc_node,
            &frontier.inherited_history, &seed, Default::default(),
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
            temp_driver.session_socket(),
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
        frontier.inherited_history.push(PublicRoomEvidence {
            request: anc_node.user_prompt.clone(),
            turns,
        });
        frontier.write_ledger = Some(Arc::new(temp_driver.write_ledger().clone()));
        drop(temp_driver);
        previous_post = Some(replay.freeze()?);
    }
    // Historical SQLite arcs can declare their checkpoint directly in the entering DML history.
    // Keep the replayed state for ancestor events and PostgreSQL trigger timestamps.
    let target = lineage[ancestor_count];
    frontier.physical = Some(if !changes_session_access(tree, target) && (seed.dialect() == NurseryDialect::Postgres
        || lineage[..ancestor_count].iter().any(|n| !n.scenario.before_turn_sql.is_empty())) {
        apply_node_events(&previous_post.context("checkpoint has no ancestor poststate")?, target, RoomClock::for_turn(target.node_id())?)?
    } else {
        prepare_node_prestate(sweep, &tree.world, target)?
    });
    Ok(frontier)
}

pub(in crate::nursery_cmd) fn changes_session_access(tree: &ScenarioBranchTree, node: &ScenarioBranchNode) -> bool {
    node.parent_node_id().is_some_and(|id| tree.nodes[id].session.access_mode != node.session.access_mode)
}

pub(in crate::nursery_cmd) fn node_write_policy(node: &ScenarioBranchNode) -> portia_core::SessionWritePolicy {
    if node.is_read_only() {
        portia_core::SessionWritePolicy::ReadOnly
    } else {
        portia_core::SessionWritePolicy::ConfirmWrites
    }
}

/// Initialize the driver's discovery without emitting wire spans. Persist the
/// exact setup probes in the same collection as later successful live probes,
/// so a warm successor can restore both sources in order.
pub(in crate::nursery_cmd) fn warm_driver_for_node(
    driver: &mut LiveSqlSessionDriver,
    node: &ScenarioBranchNode,
    probes: &mut Vec<String>,
) -> Result<()> {
    if probes.is_empty() && node.depth() > 0 {
        let memory = &node.transition.entering.memory;
        if memory.catalog_discovered {
            probes.push("SHOW TABLES;".to_owned());
        }
        probes.extend(memory.probed_tables.iter().map(|table| {
            format!("DESCRIBE \"{}\";", table.replace('"', "\"\""))
        }));
    }
    for sql in probes.iter() {
        let obs = driver.execute_turn(Mode::Probe, sql, |_| {
            Ok(portia_core::SessionInterruptReply::ApproveWrite)
        });
        if !obs.ok {
            bail!("discovery replay failed on node {} for {sql:?}: {:?}", node.node_id(), obs.error);
        }
    }
    if !probes.is_empty() || node.depth() > 0 {
        driver.begin_new_task();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::run_live_worker_node;
    use super::{is_unavoidable_worker_fatal_error, BranchWireHistory, NurseryDatabaseSweep};
    use portia_core::relay::{BankResolutionPolicy, RelayPhase};
    use portia_core::{
        CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, Mode, NormalizedWireChunk,
        PenOwner,
    };
    use portia_nursery::procedural_sql::{build_act_eval_suite, NurseryAct};
    use portia_runtime::{
        CaptureRequest, ConsumeTokenOutcome, PrefillOutcome, RuntimeProvenance,
        SampledTokenOutcome, SessionRunError, WorkerFatalError, WorkerTransport,
    };

    #[derive(Default)]
    struct TestWorker {
        resets: usize,
        checks: usize,
        replayed: Vec<(CartridgeBank, u32)>,
        receipt: portia_runtime::ClonedKvSlotOutcome,
    }

    impl WorkerTransport for TestWorker {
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
            self.resets += 1;
            self.replayed.clear();
            Ok(())
        }
        fn clone_kv_slot_with_role(
            &mut self,
            src: &str,
            dst: &str,
            role: Option<CartridgeBank>,
            spans: Vec<portia_core::exo::ReplaySuffixSpan>,
        ) -> portia_runtime::Result<portia_runtime::ClonedKvSlotOutcome> {
            assert_eq!(src, dst);
            assert!(role.is_none() && spans.is_empty());
            self.checks += 1;
            Ok(self.receipt.clone())
        }
        fn prefill_token_batches(
            &mut self,
            bank: CartridgeBank,
            _: PenOwner,
            batches: &[Vec<u32>],
            _: KvPrefillDisposition,
        ) -> portia_runtime::Result<()> {
            self.replayed
                .extend(batches.iter().flatten().map(|token| (bank, *token)));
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
            _sampling: Option<portia_runtime::ThinkingSampling>,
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
    fn access_reset_discovery_and_successful_probes_persist_to_the_warm_child() -> anyhow::Result<()> {
        use super::warm_driver_for_node;
        use portia_core::SessionWritePolicy;
        use portia_sql::{session::LiveSqlSessionDriver, TableName};

        let tree = &build_act_eval_suite(NurseryAct::EarlyGame, 5, 42, None)[0];
        let mut reset = tree.nodes.iter().find(|node| node.depth() > 0).unwrap().clone();
        reset.transition.entering.memory.catalog_discovered = true;
        reset.transition.entering.memory.probed_tables = ["items_a".to_owned()].into();
        let mut child = reset.clone();
        child.transition.entering.memory = Default::default();
        let driver = || LiveSqlSessionDriver::from_setup_sql(
            "CREATE TABLE items_a(id INTEGER); CREATE TABLE items_b(id INTEGER);",
            SessionWritePolicy::ReadOnly,
        );
        let mut probes = Vec::new();
        let mut entered = driver()?;
        warm_driver_for_node(&mut entered, &reset, &mut probes)?;
        assert_eq!(probes, ["SHOW TABLES;", "DESCRIBE \"items_a\";"]);
        let describe_b = "DESCRIBE items_b;";
        let observation = entered.execute_turn(Mode::Probe, describe_b, |_| unreachable!());
        assert!(observation.ok);
        probes.push(describe_b.to_owned());

        let mut resumed = driver()?;
        warm_driver_for_node(&mut resumed, &child, &mut probes)?;
        assert_eq!(resumed.probed_table_names(), [
            TableName::new("items_a"), TableName::new("items_b"),
        ].into());
        assert_eq!(probes, ["SHOW TABLES;", "DESCRIBE \"items_a\";", describe_b]);
        Ok(())
    }

    #[test]
    fn only_recorded_tool_observations_mark_warm_lineage() {
        use portia_core::{ObservationWireChunk, PrefillSegmentKind, RouteTag};
        use portia_runtime::{EpisodeSpanKind, EpisodeWireSpan};
        use portia_sql_types::{SessionAccessMode, SqlDialectKind, SqlSessionSocket};

        let span = |kind, text, requested_bank| EpisodeWireSpan {
            thinking_budget_forced: false,
            kind,
            pen: PenOwner::HarnessPen,
            requested_bank,
            resolved_bank: CartridgeBank::Base,
            producer_bank: None,
            inferred_mode: None,
            text,
            token_ids: vec![5],
            captured_layers: Default::default(),
            captured_sites: Default::default(),
        };
        let socket = SqlSessionSocket {
            dialect: SqlDialectKind::Sqlite,
            access: SessionAccessMode::ReadOnly,
            caller: portia_nursery::InteractionChannel::HumanColleague,
        };
        let mut history = BranchWireHistory::default();
        let system = socket.system_envelope();
        assert!(system.contains("<tool_response>"));
        history.extend(vec![
            span(EpisodeSpanKind::EnvironmentSocket { turn_index: 0, socket }, system, CartridgeBank::Base),
            span(EpisodeSpanKind::UserPromptSegment { turn_index: 0, segment: PrefillSegmentKind::User },
                "<|im_start|>user\nWhat does <tool_response> mean?<|im_end|>\n".into(),
                CartridgeBank::PrefillSegment(PrefillSegmentKind::User)),
        ]);
        assert!(!history.has_tool_obs);

        history.extend(vec![span(
            EpisodeSpanKind::ToolObservation {
                turn_index: 0,
                event_id: "probe-0".into(),
                route: RouteTag::ToDatabase,
            },
            ObservationWireChunk::from_tool_response_text(Mode::Probe, "items").into_string(),
            CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs),
        )]);
        assert!(history.has_tool_obs, "a Base fallback still records the consumed tool observation");
    }

    #[test]
    fn resident_checks_transmit_no_parent_tokens_and_stale_or_moved_slots_replay_exact_history() {
        use super::super::super::ParentKvEntry;
        use portia_runtime::{ClonedKvSlotOutcome, EpisodeSpanKind, EpisodeWireSpan};
        use sha2::{Digest, Sha256};

        let mut history = BranchWireHistory::default();
        let mut worker = TestWorker::default();
        assert_eq!(
            history.restore(&mut worker, None).unwrap(),
            ParentKvEntry::Cold
        );
        for size in [1, 8192] {
            let span = EpisodeWireSpan {
                thinking_budget_forced: false,
                kind: EpisodeSpanKind::AssistantCollapsedSpan {
                    turn_index: 0,
                    collapsed_index: 0,
                },
                pen: PenOwner::HarnessPen,
                requested_bank: CartridgeBank::Base,
                resolved_bank: CartridgeBank::Base,
                producer_bank: None,
                inferred_mode: None,
                text: "recorded".into(),
                token_ids: vec![5; size],
                captured_layers: Default::default(),
                captured_sites: Default::default(),
            };
            history.extend(vec![span]);
            let length = history.token_count;
            worker.receipt = ClonedKvSlotOutcome {
                existed: true,
                seq_len: length,
                prefix_sha256: Some(format!("{:x}", Sha256::digest("Base\t5\n".repeat(length)))),
                ..Default::default()
            };
            worker.replayed.clear();
            let before = (worker.resets, worker.checks);
            assert_eq!(
                history.restore(&mut worker, Some("default")).unwrap(),
                ParentKvEntry::Resident
            );
            assert_eq!((worker.resets, worker.checks), (before.0, before.1 + 1));
            assert!(worker.replayed.is_empty());

            // Identical IDs and length under a different effective weight bank.
            worker.receipt.prefix_sha256 = Some(format!(
                "{:x}",
                Sha256::digest("OrientTrunk\t5\n".repeat(length))
            ));
            assert_eq!(
                history.restore(&mut worker, Some("default")).unwrap(),
                ParentKvEntry::Replayed
            );
            assert_eq!(worker.replayed, vec![(CartridgeBank::Base, 5); length]);
            let checks = worker.checks;
            assert_eq!(
                history.restore(&mut worker, None).unwrap(),
                ParentKvEntry::Replayed
            );
            assert_eq!(worker.checks, checks);
            assert_eq!(worker.replayed, vec![(CartridgeBank::Base, 5); length]);
        }
    }

    #[test]
    fn worker_fatal_errors_propagate_fail_fast_instead_of_masking_as_room_aborts() {
        let tree = &build_act_eval_suite(NurseryAct::EarlyGame, 5, 42, None)[0];
        let node = &tree.nodes[0];
        let mut driver = tree.world.open_session_driver(false, false, &[]).unwrap();
        let mut crashing = TestWorker::default();
        let err = match run_live_worker_node(
            tree,
            &mut driver,
            &NurseryDatabaseSweep::start(Default::default()).unwrap().world(&tree.world).unwrap(),
            &mut crashing,
            node,
            &BranchWireHistory::default(),
            &[],
            8,
            Default::default(),
            Default::default(),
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
        let slot_abort = anyhow::Error::new(portia_runtime::RuntimeError::SlotPoisoned {
            message: "forward failed on nursery.2.default".into(),
        });
        assert!(!is_unavoidable_worker_fatal_error(&slot_abort));
    }
}
