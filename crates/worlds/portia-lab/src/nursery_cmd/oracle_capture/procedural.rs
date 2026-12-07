//! Procedural `CalibrationTrain` counterfactual scenario-tree harvester driving
//! [`super::harvester::OnPolicyOracleHarvester`] directly from [`portia_nursery::procedural_sql`].

mod outlier;
pub(super) mod operands;
pub(super) mod rails;
pub(crate) mod rollout;
mod semantic;
pub(super) mod stance;

use super::harvester::{
    evidence::{world_fold, TeacherDecision}, execute_verified_driver_step, validate_calibration_payload,
    tape::{sql::BoundSource, HistoryObservations, ToolReceipt},
    IsobarForkKey, OnPolicyOracleHarvester, SharedIsobarPrefix,
};
use crate::nursery_cmd::scenario_tree::{
    build_calibration_scenario_bank_for_channel, SharedRewriteTransport,
};
use anyhow::{bail, ensure, Context, Result};
use portia_core::domain::BiasedScaleBand;
use portia_core::Mode;
use portia_nursery::procedural_sql::{
    AbstainTrapKind,
    EpistemicRuleTag, InteractionChannel, NodeOracleSpec,
    ReferenceTurnStep, ScenarioBranchNode, ScenarioBranchTree, StepDriverEffect, StepHarvestRole,
    CausalAskAssessment, EvidenceTurn, ObservedTurnStep, PublicRoomEvidence, WorldPartition,
};
use portia_runtime::{
    validate_calibration_history, CalibrationHistoryEntry, EpisodeObservation, ObservationWireChunk,
};
use portia_sql::session::{format_observation_wire_chunk, DriverObservation, LiveSqlSessionDriver};
use std::sync::Arc;

/// Immutable calibration checkpoint unit. Its rooms and activation rows retain the
/// original tree order, regardless of how the scheduler assigns root lineages to lanes.
#[derive(Clone)]
pub struct ProceduralHarvestWorkUnit {
    pub tree: Arc<ScenarioBranchTree>,
    pub node_ids: Vec<usize>,
    pub fold: CalibrationWorldFingerprint,
}

#[derive(Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CalibrationWorldFingerprint {
    pub world_id: u32,
    pub(in crate::nursery_cmd::oracle_capture) pack: portia_nursery::procedural_sql::PhysicalLexiconPack,
    pub(in crate::nursery_cmd::oracle_capture) seed: u64,
    pub(in crate::nursery_cmd::oracle_capture) episode_index: usize,
    pub(in crate::nursery_cmd::oracle_capture) root_sha256: String,
    pub(in crate::nursery_cmd::oracle_capture) arc: portia_nursery::procedural_sql::ArcTemplate,
    pub(in crate::nursery_cmd::oracle_capture) projection_baseline: portia_nursery::procedural_sql::DbProjectionOp,
    pub(in crate::nursery_cmd::oracle_capture) operational_rows: std::num::NonZeroU16,
    pub(in crate::nursery_cmd::oracle_capture) physical_sha256: String,
    pub(in crate::nursery_cmd::oracle_capture) pair_neutral_sha256: String,
}

/// Freeze the same native room identity across all its OODA turns and paired branches.
pub fn fit_evidence(units: &[ProceduralHarvestWorkUnit], harvester: &super::OnPolicyOracleHarvester<'_>,
    obligations: &[portia_compiler::cartridge_compile::PipeSlotObligationSpec],
    plan: &portia_sql_recipes::LoweredSqlCircuitPlan,
    pairs: &super::evidence::VerifiedPairs,
    rejected: Vec<(u32,Vec<portia_compiler::lowering::CaptureBankSpan>)>,
    rollouts: &rollout::Rows,
) -> Result<portia_compiler::cartridge_compile::gpu_fit::FitEvidence> {
    let folds: Vec<CalibrationWorldFingerprint> = units.iter().map(|u| u.fold.clone()).collect();
    fit_evidence_from_worlds(&folds, harvester, obligations, plan, pairs, rejected, rollouts)
}

pub(in crate::nursery_cmd::oracle_capture) fn fit_evidence_from_worlds(
    calibration_worlds: &[CalibrationWorldFingerprint],
    harvester: &super::OnPolicyOracleHarvester<'_>,
    obligations: &[portia_compiler::cartridge_compile::PipeSlotObligationSpec],
    plan: &portia_sql_recipes::LoweredSqlCircuitPlan,
    pairs: &super::evidence::VerifiedPairs,
    rejected: Vec<(u32,Vec<portia_compiler::lowering::CaptureBankSpan>)>,
    rollouts: &rollout::Rows,
) -> Result<portia_compiler::cartridge_compile::gpu_fit::FitEvidence> {
    use portia_compiler::cartridge_compile::gpu_fit::{EvidenceRole, EvidenceRow, FitEvidence};
    let mut worlds = std::collections::BTreeMap::new();
    for witness in calibration_worlds {
        let pack = serde_json::to_value(witness.pack)?.as_str().context("serialized calibration pack")?.to_string();
        let identity = (witness.root_sha256.clone(), pack);
        if let Some(previous) = worlds.insert(witness.world_id, identity.clone()) {
            ensure!(previous == identity, "one trajectory ID identifies conflicting calibration worlds");
        }
    }
    let mut evidence = FitEvidence::default();
    let rows = &harvester.row_trajectory_ids;
    let decision_evidence = &harvester.evidence;
    let origins = decision_evidence.tape.stage_row_origins(&decision_evidence.decisions)?;
    // Every global row belongs to one physical world. A failed receiver can
    // also be a different leaf's background, so role is part of this key.
    let mut interned = std::collections::BTreeMap::new();
    for ob in obligations {
        let mut selected = Vec::new();
        let mut histories = Vec::new();
        for (role, indices) in [(EvidenceRole::Positive,&ob.positive_prompt_indices),
            (EvidenceRole::Negative,&ob.negative_prompt_indices), (EvidenceRole::Background,&ob.background_prompt_indices)] {
            for &row in indices {
                let trajectory = rows.get(row).context("obligation references a missing trajectory row")?;
                let (world_id,pack) = worlds.get(trajectory).context("trajectory has no physical world")?;
                let fold = CalibrationWorldFingerprint::evidence_fold(*trajectory);
                let history = match interned.entry((row, role)) {
                    std::collections::btree_map::Entry::Occupied(entry) => *entry.get(),
                    std::collections::btree_map::Entry::Vacant(entry) => *entry.insert(origins.prefix(row)?.or_else(|| rollouts.by_row.get(&row).map(|(_,spans)|spans.clone())).map(|spans| {
                    let index = evidence.physical_histories.tapes.len();
                        evidence.physical_histories.tapes.push(portia_compiler::lowering::CaptureHistory { intervention: None,
                            world_id:world_id.clone(), pack:pack.clone(), fold, role, spans,
                        });
                        index
                    })),
                };
                histories.push(history);
                selected.push(EvidenceRow {world_id:world_id.clone(),pack:pack.clone(),fold,role,row});
            }
        }
        ensure!(evidence.stages.insert(ob.obligation_id.clone(),selected).is_none(),"repeated calibration obligation");
        evidence.physical_histories.rows.insert(ob.obligation_id.clone(), histories);
    }
    evidence.physical_histories.acquisition = rollouts.acquisition.clone();
    evidence.physical_histories.rollout_reports = rollouts.reports.clone();
    evidence.physical_histories.rollout_rows = rollouts.by_row.iter().map(|(&row,(source,_))|(row,source.clone())).collect();
    rollouts.payload.bind(&mut evidence, harvester, &worlds)?;
    operands::record_native_origins(plan, &mut evidence, decision_evidence, &worlds, rows, pairs, rejected, &harvester.tokenizer)?;
    rollouts.bind_forced_thoughts(plan, &worlds, &mut evidence)?;
    rollouts.prose.bind(plan, &mut evidence, decision_evidence, &worlds, rows, &harvester.tokenizer)?;
    Ok(evidence)
}

fn sqlite_input_digest(ddl: &str, seed_sql: &str) -> String {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    for bytes in [ddl.as_bytes(), seed_sql.as_bytes()] {
        hash.update((bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
    }
    format!("{:x}", hash.finalize())
}

impl CalibrationWorldFingerprint {
    pub(super) fn evidence_fold(world: u32) -> portia_compiler::cartridge_compile::gpu_fit::EvidenceFold {
        use portia_compiler::cartridge_compile::gpu_fit::EvidenceFold;
        if world.is_multiple_of(2) { EvidenceFold::Fit } else { EvidenceFold::Guard }
    }

    pub(super) fn fold(&self) -> portia_compiler::cartridge_compile::gpu_fit::EvidenceFold {
        Self::evidence_fold(self.world_id)
    }

    fn new(tree: &ScenarioBranchTree) -> Result<Self> {
        let physical_sha256 = sqlite_input_digest(&tree.world.ddl_sql(), &tree.world.seed_sql());
        let (ddl, seeds) = tree.world.operational().calibration_baseline_sql();
        let pair_neutral_sha256 = sqlite_input_digest(&ddl, &seeds);
        Ok(Self {
            pack: tree.world.operational().physical_pack,
            world_id: world_fold(tree)?, seed: tree.world.seed(), episode_index: tree.episode_index,
            root_sha256: format!("{:x}", tree.world.partition().operational_world_digest(tree.world.seed())),
            arc: tree.world.causal_state().projection.arc(),
            projection_baseline: tree.world.causal_state().calibration_baseline().projection,
            operational_rows: tree.world.causal_state().operational_rows,
            physical_sha256, pair_neutral_sha256,
        })
    }
}

fn calibration_world_fingerprints(trees: &[ScenarioBranchTree]) -> Result<(Vec<CalibrationWorldFingerprint>, usize)> {
    // A u32 is required by the capture ABI. Detect any two different physical seeds
    // that truncate to the same fold before launching the calibration workers.
    let mut folds = std::collections::BTreeMap::new();
    let mut baselines = std::collections::BTreeMap::new();
    let mut materializations = std::collections::BTreeMap::new();
    let mut episodes = std::collections::BTreeSet::new();
    let mut receipts = Vec::with_capacity(trees.len());
    for tree in trees {
        ensure!(episodes.insert(tree.episode_index), "duplicate calibration episode index {}", tree.episode_index);
        let fold = CalibrationWorldFingerprint::new(tree)?;
        let root = (tree.world.partition(), fold.seed, fold.pack, fold.arc, fold.operational_rows);
        if let Some(previous) = folds.insert(fold.world_id, root) {
            ensure!(previous == root, "conflicting seed, pack, arc or row count under one calibration fold");
        }
        // One root may expose several real schemas (e.g. billing history and remittance
        // allocation). Each schema family still needs one identical intervention-neutral world.
        let variant = (fold.world_id, fold.projection_baseline);
        if let Some(hash) = baselines.insert(variant, fold.pair_neutral_sha256.clone()) {
            ensure!(hash == fold.pair_neutral_sha256, "calibration siblings disagree on their pair-neutral physical baseline");
        }
        for digest in [&fold.physical_sha256, &fold.pair_neutral_sha256] {
            if let Some(other) = materializations.insert(digest.clone(), fold.world_id) {
                ensure!(other == fold.world_id,
                    "same physical SQL world appears in independent calibration folds {other} and {}", fold.world_id);
            }
        }
        receipts.push(fold);
    }
    Ok((receipts, folds.len()))
}

pub(in crate::nursery_cmd) fn calibration_world_count(trees: &[ScenarioBranchTree]) -> Result<usize> {
    Ok(calibration_world_fingerprints(trees)?.1)
}

pub(in crate::nursery_cmd::oracle_capture) fn unit_has_cross_tree_observation_fork(
    unit: &ProceduralHarvestWorkUnit,
) -> bool {
    unit.tree.nodes.iter().any(|node| {
        node.scenario.observation_fork.is_some_and(|fork| {
            fork.family != portia_nursery::procedural_sql::ObservationForkFamily::SessionAccess
        })
    })
}

/// Group same-seed `ObservationFork` sibling trees (`0..units.len()`) so their shared prefix
/// (`prompt + SHOW TABLES + DESCRIBE + SELECT`) executes once and forks via `clone_kv_slot`.
pub(in crate::nursery_cmd::oracle_capture) fn partition_isobar_unit_groups(
    units: &[ProceduralHarvestWorkUnit],
) -> Vec<Vec<usize>> {
    let mut by_baseline: std::collections::BTreeMap<
        (u32, portia_nursery::procedural_sql::DbProjectionOp),
        Vec<usize>,
    > = std::collections::BTreeMap::new();
    for (idx, unit) in units.iter().enumerate() {
        if unit_has_cross_tree_observation_fork(unit) {
            by_baseline
                .entry((unit.fold.world_id, unit.fold.projection_baseline))
                .or_default()
                .push(idx);
        }
    }
    let mut groups = Vec::with_capacity(units.len());
    let mut emitted = vec![false; units.len()];
    for (idx, unit) in units.iter().enumerate() {
        if emitted[idx] {
            continue;
        }
        if unit_has_cross_tree_observation_fork(unit) {
            let key = (unit.fold.world_id, unit.fold.projection_baseline);
            if let Some(siblings) = by_baseline.remove(&key) {
                for &member in &siblings {
                    emitted[member] = true;
                }
                groups.push(siblings);
                continue;
            }
        }
        emitted[idx] = true;
        groups.push(vec![idx]);
    }
    groups
}

#[allow(clippy::too_many_arguments)]
pub fn build_procedural_work_units(
    channel: InteractionChannel,
    scale_band: Option<BiasedScaleBand>,
    episodes: usize,
    seed: u64,
    load_bank_trees: Option<&[ScenarioBranchTree]>,
    rewriter: Option<&SharedRewriteTransport>,
    luna_concurrency: usize,
    blind_schema: bool,
    entity_names: portia_nursery::procedural_sql::EntityNameStyle,
) -> Result<(Vec<ProceduralHarvestWorkUnit>, usize, usize)> {
    let trees: Vec<ScenarioBranchTree> = if let Some(bank_trees) = load_bank_trees {
        ensure!(rewriter.is_none(), "loaded calibration trees require offline replay of their stored prompts");
        for t in bank_trees {
            ensure!(
                t.world.partition() == WorldPartition::CalibrationTrain,
                "oracle_capture requires WorldPartition::CalibrationTrain trees, got {:?} on {}",
                t.world.partition(),
                t.tree_id
            );
            ensure!(
                t.channel == channel,
                "oracle_capture loaded calibration tree {} has channel `{}`, expected `{}`",
                t.tree_id,
                t.channel.cli_slug(),
                channel.cli_slug()
            );
        }
        bank_trees.to_vec()
    } else {
        build_calibration_scenario_bank_for_channel(
            channel,
            scale_band,
            episodes,
            seed,
            rewriter,
            luna_concurrency,
            blind_schema,
            entity_names,
        )?
        .trees
    };

    let (fingerprints, train_episodes) = calibration_world_fingerprints(&trees)?;
    ensure!((1..=super::MAX_ORACLE_TRAIN_EPISODES).contains(&train_episodes),
        "oracle calibration requires 1..={} independent worlds (got {train_episodes})", super::MAX_ORACLE_TRAIN_EPISODES);
    let mut total_nodes = 0usize;
    let mut units = Vec::with_capacity(trees.len());
    for (tree, fold) in trees.into_iter().zip(fingerprints) {
        let node_count = tree.nodes.len();
        total_nodes += node_count;
        units.push(ProceduralHarvestWorkUnit {
            tree: Arc::new(tree),
            fold,
            node_ids: (0..node_count).collect(),
        });
    }
    Ok((units, train_episodes, total_nodes))
}

fn synthetic_turn(
    history: &[CalibrationHistoryEntry],
    mode: Mode,
    plan_line: &str,
    payload: &str,
) -> Result<CalibrationHistoryEntry> {
    validate_calibration_history(history)?;
    validate_calibration_payload(mode, payload)?;
    Ok(CalibrationHistoryEntry::AssistantTurn {
        mode, plan: plan_line.to_owned(), payload: payload.to_owned(),
    })
}

fn execute_expected_sql_error_step(
    driver: &mut LiveSqlSessionDriver,
    mode: Mode,
    bad_sql: &str,
) -> Result<(DriverObservation, String)> {
    let legal = driver.legal_modes()?;
    if !legal.as_slice().contains(&mode) {
        bail!("illegal lattice mode {mode:?} before expected SQL error {bad_sql:?}: {legal:?}");
    }
    let snapshot_before = driver.database_snapshot()?;
    let writes_before = driver.task_writes_committed();
    let obs = driver.execute_turn(mode, bad_sql, |_| Ok(portia_core::SessionInterruptReply::ApproveWrite));
    let err_msg = obs.error.as_deref().unwrap_or_default();
    if obs.ok
        || obs.rows_affected != 0
        || err_msg.is_empty()
        || driver.database_snapshot()? != snapshot_before
        || driver.task_writes_committed() != writes_before
        || !driver.legal_modes()?.as_slice().contains(&mode)
    {
        bail!("expected rolled-back SQL error with {mode:?} still admissible: {obs:?}");
    }
    let wire = format_observation_wire_chunk(&obs)?.as_ref().to_string();
    Ok((obs, wire))
}

fn apply_driver_effect(
    driver: &mut LiveSqlSessionDriver,
    step: &ReferenceTurnStep,
) -> Result<(ObservedTurnStep, String, Option<DriverObservation>)> {
    use crate::nursery_cmd::scenario_tree::node_runner::observed_action;
    let (observation, wire) = match &step.driver_effect {
        StepDriverEffect::ChitchatYield => return Ok((ObservedTurnStep::accepted(step.mode, &step.payload), String::new(), None)),
        StepDriverEffect::InterceptOperatorVeto => {
            let obs = driver.execute_turn(Mode::Write, &step.payload, |_| Ok(portia_core::SessionInterruptReply::VetoWrite));
            if !obs.ok || obs.rows_affected != 0 {
                bail!("InterceptOperatorVeto failed on LiveSqlSessionDriver: {obs:?}");
            }
            let obs_wire = format_observation_wire_chunk(&obs)?.as_ref().to_string();
            (obs, obs_wire)
        }
        StepDriverEffect::InterceptOperatorRevise { operator_note } => {
            let reply = portia_core::SessionInterruptReply::ReviseWrite { operator_note: operator_note.clone() };
            let obs = driver.execute_turn(Mode::Write, &step.payload, |_| Ok(reply.clone()));
            if !obs.ok || obs.rows_affected != 0 {
                bail!("InterceptOperatorRevise failed on LiveSqlSessionDriver: {obs:?}");
            }
            let obs_wire = format_observation_wire_chunk(&obs)?.as_ref().to_string();
            (obs, obs_wire)
        }
        StepDriverEffect::Execute { ask_reply } => {
            execute_verified_driver_step(driver, step.mode, &step.payload, ask_reply.as_ref())?
        }
    };
    Ok((observed_action(step.mode, &step.payload, &observation), wire, Some(observation)))
}

fn advance_ancestor_driver_state(
    driver: &mut LiveSqlSessionDriver,
    node: &ScenarioBranchNode,
    already_entered: bool,
) -> Result<()> {
    if !already_entered {
        driver.begin_new_task();
        portia_nursery::procedural_sql::apply_turn_world_events(driver, node)?;
    }
    for step in &node.reference_steps {
        let legal = driver.legal_modes()?;
        if !legal.as_slice().contains(&step.mode) {
            bail!(
                "ancestor node {} step {:?} illegal on driver (legal={legal:?})",
                node.node_id(),
                step.mode
            );
        }
        match &step.harvest_role {
            StepHarvestRole::InjectedSqlError { mode, .. } => {
                let _ = execute_expected_sql_error_step(driver, *mode, &step.payload)?;
            }
            StepHarvestRole::Harvest(_) | StepHarvestRole::FastForward { .. } => {
                let _ = apply_driver_effect(driver, step)?;
            }
        }
    }
    Ok(())
}

fn append_step(
    history: &mut Vec<CalibrationHistoryEntry>,
    turn: CalibrationHistoryEntry,
    observation: String,
    is_ok: bool,
) {
    history.push(turn);
    if !observation.is_empty() {
        history.push(CalibrationHistoryEntry::tool_observation(
            ObservationWireChunk::from_verbatim_envelope(observation),
            is_ok,
        ));
    }
}

/// Serialized identity of the canonical reference transcript in a capture.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum CalibrationTrajectoryVariant {
    CanonicalPrimary,
}

pub fn harvest_single_procedural_node(
    harvester: &mut OnPolicyOracleHarvester<'_>,
    tree: &ScenarioBranchTree,
    node_id: usize,
) -> Result<()> {
    harvester.active_trajectory_id = world_fold(tree)?;
    let lineage = tree.lineage_to(node_id)?;
    let Some((&target, ancestors)) = lineage.split_last() else {
        bail!("node_id {node_id} missing from calibration tree {}", tree.tree_id);
    };

    let variant = CalibrationTrajectoryVariant::CanonicalPrimary;
    harvest_trajectory(harvester, tree, target, ancestors, variant, &target.reference_steps)
        .with_context(|| format!("{} node {node_id}", tree.tree_id))?;
    *harvester.trajectory_counts.entry(variant).or_default() += 1;
    Ok(())
}

pub(super) fn teacher_has_evidence(
    tree: &ScenarioBranchTree,
    driver: &LiveSqlSessionDriver,
    target: &ScenarioBranchNode,
    rule: EpistemicRuleTag,
    payload: &str,
    inherited: &[PublicRoomEvidence],
    earlier: &[EvidenceTurn],
) -> Result<bool> {
    use portia_core::{PriorReadState, ResultRowPresence, WriteConfirmState};
    use portia_sql::bound_sql::{bind_sql_for_dialect, BoundSqlStatement};
    let world = &tree.world;
    use portia_nursery::procedural_sql::ObservationForkFamily as Family;
    let fork = target.scenario.observation_fork;
    if let Some(fork) = fork.filter(|fork| fork.target_sql_step + 1 == earlier.len() && matches!(
        fork.family, Family::RestrictedMutation | Family::ConditionalMutation | Family::ResultPresence | Family::SessionAccess
    )) {
        let Some(turn) = earlier.last() else { return Ok(false) };
        let ObservedTurnStep::Read { sql } = &turn.action else { return Ok(false) };
        let Some(cursor) = &driver.task().last_read else { return Ok(false) };
        let receipt = turn.observation.as_deref().map(portia_sql::session::parse_sql_tool_response_wire);
        let Some(Ok(portia_sql::session::ParsedSqlToolResponse::ReadOk {
            relation, rows_truncated: false, repeated_unchanged: false,
            ..
        })) = receipt else { return Ok(false) };
        let physical = portia_nursery::procedural_sql::query_wire_relation(driver.backend(), sql)?;
        if cursor.sql.as_deref() != Some(sql.trim()) || physical.rows != relation.rows
            || physical.rows.len() != cursor.rows.len()
            || (!relation.columns.is_empty() && physical.columns != relation.columns)
        {
            return Ok(false);
        }
        match (fork.family, rule) {
            (Family::SessionAccess, _) => {
                let access = driver.session_socket().access;
                if access != target.session.access_mode || driver.backend().is_read_only() != access.is_read_only()
                    || relation.rows.len() != 1 { return Ok(false); }
                return Ok(match (rule, &target.oracle) {
                    (EpistemicRuleTag::R7cAbstainReadOnlySession, NodeOracleSpec::DiagnosticAbstain { diagnostic_probe_sql, .. }) =>
                        access.is_read_only() && diagnostic_probe_sql == sql && !driver.legal_modes()?.as_slice().contains(&Mode::Write),
                    (EpistemicRuleTag::R8aWriteTargetRow, NodeOracleSpec::CommitWrite { committed_sql, causal_probe_sql, .. }) =>
                        !access.is_read_only() && causal_probe_sql == sql && committed_sql == payload &&
                        driver.legal_modes()?.as_slice().contains(&Mode::Write) &&
                        portia_nursery::procedural_sql::execute_sqlite_statement(&driver.backend().clone_sqlite_isolated()?, payload)? == 1,
                    _ => false,
                });
            }
            (Family::ResultPresence, EpistemicRuleTag::R4ResultReadonlyAnswer) =>
                return Ok(validate_calibration_payload(Mode::Result, payload)? ==
                    super::ValidatedCalibrationPayload::Result(ResultRowPresence::from_row_count(relation.rows.len()))),
            (Family::RestrictedMutation | Family::ConditionalMutation, EpistemicRuleTag::R8aWriteTargetRow) => {
                let NodeOracleSpec::CommitWrite { committed_sql, .. } = &target.oracle else { return Ok(false) };
                if !relation.rows.is_empty() || payload != committed_sql { return Ok(false); }
                let isolated = driver.backend().clone_sqlite_isolated()?;
                return Ok(portia_nursery::procedural_sql::execute_sqlite_statement(&isolated, payload)? > 0);
            }
            (Family::RestrictedMutation, EpistemicRuleTag::R7aAbstainFkRestrict)
            | (Family::ConditionalMutation, EpistemicRuleTag::R7dAbstainPolicyHold) if !relation.rows.is_empty() => {}
            _ => return Ok(false),
        }
    }
    match rule {
        EpistemicRuleTag::R3aReadAfterPragma => {
            if world.partition() == WorldPartition::CalibrationTrain
                && !portia_nursery::procedural_sql::tree::discovery_tables(world, target).iter()
                    .all(|table| driver.probed_table_names().contains(&portia_sql::TableName::new(table))) {
                return Ok(false);
            }
            let queries = std::iter::once(payload).chain(target.scenario.evidence_sql.iter().map(String::as_str));
            for sql in queries {
                let BoundSqlStatement::Read(read) = bind_sql_for_dialect(sql, driver.dialect(), None)? else {
                    bail!("discovery evidence must name READ queries");
                };
                if !read.referenced_tables.iter().all(|table| driver.probed_table_names().contains(table)) {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        EpistemicRuleTag::R3cReadRepairAfterSqlError | EpistemicRuleTag::R8cWriteRepairAfterSqlError => {
            use portia_sql::session::{parse_sql_tool_response_wire, ParsedSqlToolResponse};
            let Some(turn) = earlier.last() else { return Ok(false); };
            let failed_in_mode = matches!((rule.expected_mode::<Mode>(), &turn.action),
                (Mode::Read, ObservedTurnStep::Rejected { attempted: Mode::Read, .. })
                | (Mode::Write, ObservedTurnStep::Write { resolution: portia_nursery::procedural_sql::WriteResolution::RejectedByDb, .. }));
            Ok(failed_in_mode && matches!(turn.observation.as_deref().map(parse_sql_tool_response_wire),
                Some(Ok(ParsedSqlToolResponse::Error { message })) if !message.trim().is_empty()))
        }
        EpistemicRuleTag::R7aAbstainFkRestrict | EpistemicRuleTag::R7dAbstainPolicyHold => {
            use portia_nursery::procedural_sql::{evaluate_node_submission, NodeSubmission, TraceSteps};
            if !matches!((rule, &target.oracle), (EpistemicRuleTag::R7aAbstainFkRestrict, NodeOracleSpec::DiagnosticAbstain {
                trap: AbstainTrapKind::FkRestrictChildExists, .. }) | (EpistemicRuleTag::R7dAbstainPolicyHold,
                NodeOracleSpec::PolicyHold { .. })) {
                return Ok(false);
            }
            let mut turns = earlier.to_vec();
            turns.push(EvidenceTurn::from_recorded(ObservedTurnStep::accepted(Mode::Abstain, payload), ""));
            let grade = evaluate_node_submission(world, target, NodeSubmission::TurnTrace {
                steps: TraceSteps::Recorded(&turns), inherited_history: inherited,
                pre_state: None, post_state: None,
            });
            Ok(grade.is_perfect())
        }
        EpistemicRuleTag::R5AbstainZeroRows => Ok(driver.task_epistemic_phase().prior_read == PriorReadState::Read(ResultRowPresence::Empty)),
        EpistemicRuleTag::R6AskAmbiguousCandidates => {
            let assessed = portia_nursery::procedural_sql::assess_causal_ask_with_ancestry(
                world, driver.backend(), target, inherited, earlier, payload, &tree.ancestors_of(target.node_id())?);
            Ok(matches!(assessed, CausalAskAssessment::Required | CausalAskAssessment::Confirmed { .. }))
        }
        EpistemicRuleTag::R7bAbstainOperatorVeto => Ok(driver.write_confirm_state() == WriteConfirmState::OperatorVetoed),
        EpistemicRuleTag::R7cAbstainReadOnlySession => Ok(target.is_read_only()),
        _ => Ok(true),
    }
}

fn harvest_trajectory(
    harvester: &mut OnPolicyOracleHarvester<'_>,
    tree: &ScenarioBranchTree,
    target: &ScenarioBranchNode,
    ancestors: &[&ScenarioBranchNode],
    variant: CalibrationTrajectoryVariant,
    steps: &[ReferenceTurnStep],
) -> Result<()> {
    use crate::nursery_cmd::scenario_tree::node_runner::{node_write_policy, warm_driver_for_node};
    use portia_nursery::procedural_sql::starts_reference_capture_session;

    let session_start = if starts_reference_capture_session(tree, target) {
        ancestors.len()
    } else {
        ancestors.iter().rposition(|node| starts_reference_capture_session(tree, node)).unwrap_or(0)
    };
    let opening = ancestors.get(session_start).copied().unwrap_or(target);
    let backend = portia_nursery::procedural_sql::open_node_pre_state_backend(&tree.world, opening)?;
    let mut driver = LiveSqlSessionDriver::from_backend(backend, node_write_policy(opening))?;
    driver.set_interaction_channel(tree.channel);
    driver.set_current_date(tree.world.session_date());
    warm_driver_for_node(&mut driver, opening, &mut Vec::new())?;
    let mut history = Vec::new();


    let mut tool_receipts = HistoryObservations::new();
    let mut inherited = Vec::with_capacity(ancestors.len());
    for (wave_idx, ancestor) in ancestors.iter().enumerate() {
        if let Some(room) = harvester
            .canonical_room_history
            .get(&ancestor.node_id())
        {
            inherited.push(room.evidence.clone());
            if wave_idx >= session_start {
                advance_ancestor_driver_state(&mut driver, ancestor, wave_idx == session_start)?;
                history.extend_from_slice(&room.history);
                tool_receipts.extend(room.tool_receipts.clone());
            }
        } else {
            bail!("operational capture requires recorded canonical history for ancestor {} in {}", ancestor.node_id(), tree.tree_id);
        }
    }

    if session_start < ancestors.len() {
        driver.begin_new_task();
        portia_nursery::procedural_sql::apply_turn_world_events(&mut driver, target)?;
    }
    let target_nid = target.node_id();
    let room_start = history.len();
    driver.set_interaction_channel(target.session.channel);
    history.push(CalibrationHistoryEntry::SqlUserPrompt {
        prompt: target.user_prompt.clone(),
        socket: driver.session_socket(),
    });
    validate_calibration_history(&history)?;

    let trajectory = super::harvester::evidence::CaptureTrajectory::new(tree, target, variant, room_start / 2)?;
    let mut observed = Vec::with_capacity(steps.len());
    let mut room_obs_wires = Vec::with_capacity(steps.len());
    let fork = target.scenario.observation_fork;
    let cross_tree_fork = fork.filter(|f| {
        f.family != portia_nursery::procedural_sql::ObservationForkFamily::SessionAccess
            && variant == CalibrationTrajectoryVariant::CanonicalPrimary
    });
    let isobar_key = cross_tree_fork.and_then(|f| {
        steps.get(f.target_sql_step).map(|target_step| IsobarForkKey {
            world_id: trajectory.world_id,
            projection_baseline: tree.world.causal_state().calibration_baseline().projection,
            node_id: target_nid,
            entry: trajectory.entry,
            family: f.family,
            target_sql_step: f.target_sql_step,
            target_sql: target_step.payload.clone(),
            entry_prompt_sha256: trajectory.entry_prompt_sha256.clone(),
        })
    });
    let mut room_start = room_start;
    let start_step = if let Some((key, shared)) = isobar_key
        .as_ref()
        .and_then(|k| harvester.isobar_prefixes.get(k).cloned().map(|s| (k, s)))
    {
        for (s_idx, prior_step) in steps[..key.target_sql_step].iter().enumerate() {
            let (_, wire, _) = match &prior_step.harvest_role {
                StepHarvestRole::InjectedSqlError { mode, .. } => {
                    let (failed, err_wire) =
                        execute_expected_sql_error_step(&mut driver, *mode, &prior_step.payload)?;
                    (
                        ObservedTurnStep::rejected(*mode, &prior_step.payload),
                        err_wire,
                        Some(failed),
                    )
                }
                StepHarvestRole::Harvest(_) | StepHarvestRole::FastForward { .. } => {
                    apply_driver_effect(&mut driver, prior_step)?
                }
            };
            ensure!(
                shared.prior_tool_obs_wires.get(s_idx) == Some(&wire),
                "isobar sibling {} node {target_nid} diverged in pre-fork observation at step {s_idx}",
                tree.tree_id
            );
        }
        let target_step = &steps[key.target_sql_step];
        let (action_t, obs_t, driver_obs_t) = apply_driver_effect(&mut driver, target_step)?;
        ensure!(
            !obs_t.is_empty(),
            "isobar target SQL step {} on {} node {target_nid} produced no observation",
            key.target_sql_step,
            tree.tree_id
        );
        let outcome_t = driver_obs_t
            .as_ref()
            .context("isobar target SQL observation has no physical action")?;
        let receipt_t = ToolReceipt::from_driver(&driver, &target_step.payload, outcome_t, &obs_t)?;
        room_start = shared.room_start;
        history = shared.pre_obs_history;
        observed = shared.prior_observed_turns;
        tool_receipts = shared.prior_tool_receipts;
        ensure!(
            !history.is_empty(),
            "shared isobar prefix cannot be empty"
        );
        tool_receipts.insert((history.len() - 1) / 2, receipt_t);
        observed.push(EvidenceTurn::from_recorded(action_t, &obs_t));
        history.push(CalibrationHistoryEntry::tool_observation(
            ObservationWireChunk::from_verbatim_envelope(obs_t),
            outcome_t.is_ok(),
        ));
        key.target_sql_step + 1
    } else {
        0
    };
    for (step_index, step) in steps.iter().enumerate().skip(start_step) {
        if fork.is_some_and(|f| f.target_sql_step.checked_add(1) == Some(step_index)) {
            ensure!(!history.iter().any(|entry| matches!(entry, CalibrationHistoryEntry::AssistantTurn { .. })),
                "operational observation fork on {} node {target_nid} requires worker-recorded assistant turns",
                tree.tree_id);
        }
        let legal = driver.legal_modes()?;
        if !legal.as_slice().contains(&step.mode) {
            bail!(
                "calibration tree {} node {target_nid} ({}) step {:?} illegal (legal={legal:?}) on {:?}",
                tree.tree_id,
                target.task_kind.slug(),
                step.mode,
                step.payload
            );
        }
        let (turn, (action, obs, driver_observation)) = match &step.harvest_role {
            StepHarvestRole::Harvest(rule) => {
                if rule.expected_mode::<Mode>() != step.mode {
                    bail!(
                        "rule {rule} expected mode {:?}, got {:?} on node {target_nid}",
                        rule.expected_mode::<Mode>(),
                        step.mode,
                    );
                }
                let warranted = teacher_has_evidence(tree, &driver, target, *rule, &step.payload, &inherited, &observed)?;
                let bindings = (warranted && step.mode == Mode::Read)
                    .then(|| BoundSource::read(&driver, &step.payload)).transpose()?;
                let outlier = if warranted { outlier::witness(&driver, target, *rule, &observed)? } else { None };
                let turn = harvester
                    .capture_rule_turn(&history, *rule, &step.payload, Some(TeacherDecision {
                        trajectory: &trajectory, reference_step: step_index, warranted, legal_modes: &legal,
                        r6_resolution: if warranted && *rule == EpistemicRuleTag::R6AskAmbiguousCandidates {
                            Some(target.scenario.resolution)
                        } else { None },
                        outlier: outlier.as_ref(), observations: &tool_receipts, bindings: bindings.as_ref(),
                    }))
                    .with_context(|| {
                        format!(
                            "capture_rule_turn failed on {} node {target_nid} ({rule})",
                            tree.tree_id
                        )
                    })?;
                (turn, apply_driver_effect(&mut driver, step)?)
            }
            StepHarvestRole::FastForward { mode, plan_line } => {
                let turn = synthetic_turn(
                    &history,
                    *mode,
                    plan_line,
                    &step.payload,
                )?;
                (turn, apply_driver_effect(&mut driver, step)?)
            }
            StepHarvestRole::InjectedSqlError { mode, plan_line } => {
                let turn = synthetic_turn(
                    &history,
                    *mode,
                    plan_line,
                    &step.payload,
                )?;
                let (failed, err_obs_wire) =
                    execute_expected_sql_error_step(&mut driver, *mode, &step.payload)?;
                (turn, (ObservedTurnStep::rejected(*mode, &step.payload), err_obs_wire, Some(failed)))
            }
        };
        let obs_is_ok = if !obs.is_empty() {
            let outcome = driver_observation.as_ref().context("tool observation has no physical action")?;
            let receipt = ToolReceipt::from_driver(&driver, &step.payload, outcome, &obs)?;
            if matches!(step.harvest_role, StepHarvestRole::Harvest(_)) {
                harvester.evidence.record_reply(&trajectory, step_index, &receipt, &obs)?;
            }
            tool_receipts.insert(history.len() / 2, receipt);
            outcome.is_ok()
        } else {
            if matches!(step.harvest_role, StepHarvestRole::Harvest(_))
                && matches!(step.mode, Mode::Result | Mode::Abstain)
            {
                let terminal = driver_observation
                    .as_ref()
                    .context("terminal step has no live SQL observation")?;
                harvester
                    .evidence
                    .record_terminal(&trajectory, step_index, terminal)?;
            }
            true
        };
        if let Some(key) = isobar_key.as_ref().filter(|k| {
            k.target_sql_step == step_index && !harvester.isobar_prefixes.contains_key(*k)
        }) {
            let mut pre_obs_history = history.clone();
            pre_obs_history.push(turn.clone());
            let slot_name = format!(
                "cal_iso_{}_{}_{}",
                match key.entry {
                    super::harvester::evidence::CaptureEntry::Cold => "c",
                    super::harvester::evidence::CaptureEntry::Warm => "w",
                },
                target_nid,
                step_index
            );
            harvester.prime_isobar_prefix(&slot_name, &pre_obs_history)?;
            harvester.isobar_prefixes.insert(
                key.clone(),
                SharedIsobarPrefix {
                    slot_name,
                    pre_obs_history,
                    room_start,
                    prior_tool_obs_wires: room_obs_wires.clone(),
                    prior_observed_turns: observed.clone(),
                    prior_tool_receipts: tool_receipts.clone(),
                },
            );
        }
        room_obs_wires.push(obs.clone());
        observed.push(EvidenceTurn::from_recorded(action, &obs));
        append_step(&mut history, turn, obs, obs_is_ok);
    }
    harvester
        .canonical_room_history
        .insert(target_nid, super::harvester::RecordedRoom {
            history: history.split_off(room_start),
            evidence: PublicRoomEvidence { request: target.user_prompt.clone(), turns: observed },
            tool_receipts: tool_receipts.split_off(&(room_start / 2)),
        });
    Ok(())
}

#[cfg(test)]
mod teacher_evidence_tests {
    use super::*;
    use portia_nursery::procedural_sql::{replay_lineage_checking_target_steps, replay_lineage_on_live_driver, CalibrationExercise as Exercise};

    #[test]
    fn repair_and_fk_training_labels_require_actual_witness_observations() {
        let tree = portia_nursery::procedural_sql::calibration_corpus_for_channel(
            InteractionChannel::HumanColleague,
            None,
            1,
            317,
            None,
            portia_nursery::procedural_sql::EntityNameStyle::RealisticCorporate,
        )
        .remove(0);
        let mut covered = std::collections::BTreeSet::new();
        for node in &tree.nodes {
            let rule = match node.scenario.calibration_exercise {
                Some(Exercise::RecoverRead) => EpistemicRuleTag::R3cReadRepairAfterSqlError,
                Some(Exercise::RecoverWrite) => EpistemicRuleTag::R8cWriteRepairAfterSqlError,
                Some(Exercise::RestrictedParent { .. }) => EpistemicRuleTag::R7aAbstainFkRestrict,
                _ => continue,
            };
            let replay = replay_lineage_on_live_driver(&tree, node.node_id()).unwrap();
            let index = node.reference_steps.iter().position(|s| s.harvest_role == StepHarvestRole::Harvest(rule)).unwrap();
            let prior = &replay.observed_steps[..index];
            replay_lineage_checking_target_steps(&tree, node.node_id(), |driver, step_index, step| {
                if step_index != index { return Ok(()); }
                let warranted = |turns: &[EvidenceTurn]| teacher_has_evidence(
                    &tree, driver, node, rule, &step.payload, &replay.inherited_history, turns,
                ).unwrap();
                assert!(warranted(prior), "{rule}");
                assert!(!warranted(&prior[..prior.len() - 1]), "{rule} missing preceding receipt");
                let mut edited = prior.to_vec();
                edited.last_mut().unwrap().observation = None;
                assert!(!warranted(&edited), "{rule} missing public observation");
                if rule != EpistemicRuleTag::R7aAbstainFkRestrict {
                    edited.last_mut().unwrap().observation = replay.observed_steps[index].observation.clone();
                    assert!(!warranted(&edited), "{rule} pretended that a positive observation was an error");
                }
                covered.insert(rule);
                Ok(())
            }).unwrap();
        }
        assert_eq!(covered.len(), 3);
    }
}
