//! Procedural `CalibrationTrain` counterfactual scenario-tree harvester driving
//! [`super::harvester::OnPolicyOracleHarvester`] directly from [`portia_nursery::procedural_sql`].

pub(super) mod stance;

use super::harvester::{
    evidence::{world_fold, TeacherDecision}, execute_verified_driver_step, validate_calibration_payload,
    tape::{sql::BoundSource, HistoryObservations, ToolReceipt}, OnPolicyOracleHarvester,
};
use crate::nursery_cmd::scenario_tree::{rewrite_scenario_branch_tree, SharedRewriteTransport};
use anyhow::{bail, ensure, Context, Result};
use portia_core::domain::BiasedScaleBand;
use portia_core::{Mode, QwenTurnWireStyle};
use portia_nursery::procedural_sql::{
    calibration_corpus_for_channel, qi, AbstainTrapKind, BranchTaskKind, DmlOperationKind,
    EpistemicRuleTag, InteractionChannel, NodeOracleSpec, ProceduralSqlWorld, ReadSelectShape,
    ReferenceTurnStep, ScenarioBranchNode, ScenarioBranchTree, StepDriverEffect, StepHarvestRole,
    CausalAskAssessment, EvidenceTurn, ObservedTurnStep, PublicRoomEvidence, WarmFollowupKind, WorldPartition,
};
use portia_runtime::{validate_calibration_history, CalibrationHistoryEntry, ObservationWireChunk};
use portia_sql::session::{format_observation_wire_chunk, DriverObservation, LiveSqlSessionDriver};
use std::{borrow::Cow, sync::Arc};

/// Canonical procedural calibration shard (`1` entire `ScenarioBranchTree` in exact `0..node_count`
/// order so sibling `SHOW TABLES -> DESCRIBE` prefixes share KV cache slots on the same worker
/// with zero `--jobs 1` vs `--jobs N` `bf16` chunk drift).
#[derive(Clone)]
pub(in crate::nursery_cmd) struct ProceduralHarvestWorkUnit {
    pub(in crate::nursery_cmd) tree: Arc<ScenarioBranchTree>,
    pub(in crate::nursery_cmd) node_ids: Vec<usize>,
    pub(super) fold: CalibrationWorldFingerprint,
}

#[derive(Clone, serde::Serialize)]
pub(super) struct CalibrationWorldFingerprint {
    world_id: u32,
    seed: u64,
    episode_index: usize,
    physical_sha256: String,
    pair_neutral_sha256: String,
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
    fn new(tree: &ScenarioBranchTree) -> Result<Self> {
        let physical_sha256 = sqlite_input_digest(&tree.world.ddl_sql(), &tree.world.seed_sql());
        let pair_neutral_sha256 = if let Some(world) = tree.world.operational() {
            let (ddl, seeds) = world.calibration_baseline_sql();
            sqlite_input_digest(&ddl, &seeds)
        } else {
            physical_sha256.clone()
        };
        Ok(Self {
            world_id: world_fold(tree)?, seed: tree.world.seed(), episode_index: tree.episode_index,
            physical_sha256, pair_neutral_sha256,
        })
    }
}

fn calibration_world_fingerprints(trees: &[ScenarioBranchTree]) -> Result<(Vec<CalibrationWorldFingerprint>, usize)> {
    // A u32 is required by the capture ABI. Detect any two different physical seeds
    // that truncate to the same fold before launching the calibration workers.
    let mut folds = std::collections::BTreeMap::new();
    let mut materializations = std::collections::BTreeMap::new();
    let mut episodes = std::collections::BTreeSet::new();
    let mut receipts = Vec::with_capacity(trees.len());
    for tree in trees {
        ensure!(episodes.insert(tree.episode_index), "duplicate calibration episode index {}", tree.episode_index);
        let fold = CalibrationWorldFingerprint::new(tree)?;
        let key = (tree.world.partition(), tree.world.seed(), tree.world.causal_state().is_some());
        if let Some(previous) = folds.insert(fold.world_id, key) {
            ensure!(previous == key, "independent calibration worlds collide on a u32 fold");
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

#[allow(clippy::too_many_arguments)]
pub(in crate::nursery_cmd) fn build_procedural_work_units(
    channel: InteractionChannel,
    scale_band: Option<BiasedScaleBand>,
    episodes: usize,
    seed: u64,
    load_bank_trees: Option<&[ScenarioBranchTree]>,
    rewriter: Option<&SharedRewriteTransport>,
    luna_concurrency: usize,
    blind_schema: bool,
) -> Result<(Vec<ProceduralHarvestWorkUnit>, usize, usize)> {
    let trees: Vec<ScenarioBranchTree> = if let Some(bank_trees) = load_bank_trees {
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
        ensure!((1..=super::MAX_ORACLE_TRAIN_EPISODES).contains(&episodes),
            "--oracle-capture-out requires --episodes in 1..={} (got {episodes})", super::MAX_ORACLE_TRAIN_EPISODES);
        let visibility = blind_schema
            .then_some(portia_nursery::procedural_sql::SchemaVisibility::BlindDomainConcepts);
        let base_trees =
            calibration_corpus_for_channel(channel, scale_band, episodes, seed, visibility);
        let mut out = Vec::with_capacity(base_trees.len());
        for base_tree in base_trees {
            let tree = if let Some(rw) = rewriter {
                rewrite_scenario_branch_tree(&base_tree, None, rw, luna_concurrency)?.0
            } else {
                base_tree
            };
            out.push(tree);
        }
        out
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
    wire_style: QwenTurnWireStyle,
) -> Result<CalibrationHistoryEntry> {
    validate_calibration_history(history)?;
    validate_calibration_payload(mode, payload)?;
    Ok(CalibrationHistoryEntry::AssistantTurn {
        mode, plan: wire_style.synthetic_plan(plan_line).into_owned(), payload: payload.to_owned(),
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
    wave_idx: usize,
) -> Result<()> {
    if wave_idx > 0 {
        driver.begin_new_task();
    }
    portia_nursery::procedural_sql::apply_turn_world_events(driver, node)?;
    driver.set_read_only(node.is_read_only())?;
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

pub(super) fn fast_forward_node_on_driver(
    driver: &mut LiveSqlSessionDriver,
    history: &mut Vec<CalibrationHistoryEntry>,
    node: &ScenarioBranchNode,
    wave_idx: usize,
    wire_style: QwenTurnWireStyle,
) -> Result<()> {
    if wave_idx > 0 {
        driver.begin_new_task();
    }
    portia_nursery::procedural_sql::apply_turn_world_events(driver, node)?;
    driver.set_read_only(node.is_read_only())?;
    driver.set_interaction_channel(node.session.channel);
    history.push(CalibrationHistoryEntry::SqlUserPrompt {
        prompt: node.user_prompt.clone(),
        socket: driver.session_socket(),
    });

    for step in &node.reference_steps {
        let legal = driver.legal_modes()?;
        if !legal.as_slice().contains(&step.mode) {
            bail!(
                "ancestor node {} step {:?} illegal on driver (legal={legal:?})",
                node.node_id(),
                step.mode
            );
        }
        let (turn, obs) = match &step.harvest_role {
            StepHarvestRole::InjectedSqlError { mode, plan_line } => {
                let turn = synthetic_turn(
                    history,
                    *mode,
                    plan_line,
                    &step.payload,
                    wire_style,
                )?;
                let (_, err_obs_wire) =
                    execute_expected_sql_error_step(driver, *mode, &step.payload)?;
                (turn, err_obs_wire)
            }
            StepHarvestRole::Harvest(_) | StepHarvestRole::FastForward { .. } => {
                let plan_line = step.grounded_plan_line();
                let turn = synthetic_turn(
                    history,
                    step.mode,
                    &plan_line,
                    &step.payload,
                    wire_style,
                )?;
                (turn, apply_driver_effect(driver, step)?.1)
            }
        };
        append_step(history, turn, obs);
    }
    Ok(())
}

fn append_step(history: &mut Vec<CalibrationHistoryEntry>, turn: CalibrationHistoryEntry, observation: String) {
    history.push(turn);
    if !observation.is_empty() {
        history.push(CalibrationHistoryEntry::ToolObs(ObservationWireChunk::from_verbatim_envelope(observation)));
    }
}

/// Alternative transcripts share the world ID used for Fisher fit/guard partitioning.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum CalibrationTrajectoryVariant {
    CanonicalPrimary,
    TwoHopScratchpadRead,
    WarmMemoryDirectCommit,
    TruncatedBroadReadThenFilteredRead,
}

pub(in crate::nursery_cmd) fn calibration_trajectories<'a>(
    world: &ProceduralSqlWorld,
    node: &'a ScenarioBranchNode,
) -> Vec<(CalibrationTrajectoryVariant, Cow<'a, [ReferenceTurnStep]>)> {
    use CalibrationTrajectoryVariant::*;
    let canonical = node.reference_steps.as_slice();
    let mut variants = vec![(CanonicalPrimary, Cow::Borrowed(canonical))];
    let Some(classic) = world.classic() else { return variants; };
    if world.partition() != WorldPartition::CalibrationTrain {
        return variants;
    }

    // The original keyed query supplies either the requested answer, a write witness, or
    // evidence of absence. A truncated first page cannot settle any of these obligations.
    let keyed = matches!(
        node.task_kind,
        BranchTaskKind::ReadSelect(ReadSelectShape::Point)
            | BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::MissingKeyZeroRows)
            | BranchTaskKind::CommitDml { op: DmlOperationKind::SingleKeyUpdate, .. }
    );
    if keyed && (65..=140).contains(&classic.spec.haystack_row_count) {
        if let Some(index) = canonical.iter().position(|s| s.mode == Mode::Read) {
            let mut steps = canonical.to_vec();
            let mut broad = steps[index].clone();
            broad.payload = format!("SELECT * FROM {};", qi(&classic.primary_table));
            steps[index].harvest_role = StepHarvestRole::Harvest(EpistemicRuleTag::R3dReadSecondHop);
            steps.insert(index, broad);
            variants.push((TruncatedBroadReadThenFilteredRead, Cow::Owned(steps)));
        }
    }

    // Direct commit is only valid for inherited evidence and optional safety reads.
    if let (
        BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate),
        NodeOracleSpec::CommitWrite {
            pre_write_tables,
            requires_clarification_ask: false,
            ..
        },
    ) = (&node.task_kind, &node.oracle)
    {
        if node.parent_node_id().is_some() && pre_write_tables.mandatory().next().is_none() {
            if let Some(read) = canonical
                .windows(2)
                .position(|s| s[0].mode == Mode::Read && s[1].mode == Mode::Write)
            {
                let mut steps = canonical.to_vec();
                steps.remove(read);
                variants.push((WarmMemoryDirectCommit, Cow::Owned(steps)));
            }
        }
    }

    // The two observations must contain all rows needed to reconstruct the join. These
    // calibration rooms have at most one inserted parent inherited from their lineage.
    let split_join = matches!(
        node.task_kind,
        BranchTaskKind::ReadSelect(
            ReadSelectShape::CompositeJoinMismatch | ReadSelectShape::LeftJoinZeroCount
        ) | BranchTaskKind::WarmFollowup(WarmFollowupKind::WarmJoinSecondTable)
            | BranchTaskKind::CommitDml {
                op: DmlOperationKind::ReconcileDriftedParentFromChild,
                ..
            }
    );
    if !split_join || classic.spec.haystack_row_count + 1 > portia_runtime::MAX_WIRE_OBSERVATION_ROWS
    {
        return variants;
    }
    let Some(read) = canonical.iter().position(|s| s.mode == Mode::Read) else {
        return variants;
    };
    let (child, keys, pk, value) = if let Some(c) = world.child_schema() {
        (&c.table_name, &c.fk_cols, &c.pk_col, &c.counted_col)
    } else if let Some(m) = world.star_schema() {
        (
            &m.mid_table,
            &m.mid_fk_cols,
            &m.mid_pk_col,
            &m.mid_status_col,
        )
    } else {
        return variants;
    };
    let key_list = |keys: &portia_nursery::procedural_sql::PrimaryKeyColumns| {
        keys.names()
            .into_iter()
            .map(qi)
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mut steps = canonical.to_vec();
    let mut second = steps[read].clone();
    steps[read].payload = format!(
        "SELECT {}, {}, {} FROM {} ORDER BY {};",
        key_list(&classic.pk),
        qi(&classic.handle_col),
        qi(&classic.metric_col),
        qi(&classic.primary_table),
        key_list(&classic.pk)
    );
    second.payload = format!(
        "SELECT {}, {}, {} FROM {} ORDER BY {};",
        key_list(keys),
        qi(pk),
        qi(value),
        qi(child),
        qi(pk)
    );
    second.harvest_role = StepHarvestRole::Harvest(EpistemicRuleTag::R3dReadSecondHop);
    steps.insert(read + 1, second);
    variants.push((TwoHopScratchpadRead, Cow::Owned(steps)));
    variants
}

pub(super) fn harvest_single_procedural_node(
    harvester: &mut OnPolicyOracleHarvester<'_>,
    tree: &ScenarioBranchTree,
    node_id: usize,
) -> Result<()> {
    harvester.active_trajectory_id = world_fold(tree)?;
    let lineage = tree.lineage_to(node_id)?;
    let Some((&target, ancestors)) = lineage.split_last() else {
        bail!("node_id {node_id} missing from calibration tree {}", tree.tree_id);
    };

    for (variant, steps) in calibration_trajectories(&tree.world, target) {
        harvester.active_trajectory_variant = variant;
        harvest_trajectory(harvester, tree, target, ancestors, variant, &steps)
            .with_context(|| format!("{} node {node_id} {variant:?}", tree.tree_id))?;
        *harvester.trajectory_counts.entry(variant).or_default() += 1;
    }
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
    let fork = target.scenario.as_ref().and_then(|turn| turn.observation_fork);
    if let Some(fork) = fork.filter(|fork| fork.target_sql_step + 1 == earlier.len() && matches!(
        fork.family, Family::RestrictedMutation | Family::ConditionalMutation | Family::ResultPresence
    )) {
        let Some(turn) = earlier.last() else { return Ok(false) };
        let ObservedTurnStep::Read { sql } = &turn.action else { return Ok(false) };
        let Some(cursor) = &driver.task().last_read else { return Ok(false) };
        let receipt = turn.observation.as_deref().map(portia_sql::session::parse_sql_tool_response_wire);
        let Some(Ok(portia_sql::session::ParsedSqlToolResponse::ReadOk {
            relation, rows_truncated: false, repeated_unchanged: false,
        })) = receipt else { return Ok(false) };
        let physical = portia_nursery::procedural_sql::query_wire_relation(driver.backend(), sql)?;
        if cursor.sql.as_deref() != Some(sql.trim()) || physical.rows != relation.rows
            || physical.rows.len() != cursor.rows.len()
            || (!relation.columns.is_empty() && physical.columns != relation.columns)
        {
            return Ok(false);
        }
        match (fork.family, rule) {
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
            if world.operational().is_some() && world.partition() == WorldPartition::CalibrationTrain
                && !portia_nursery::procedural_sql::tree::discovery_tables(world, target).iter()
                    .all(|table| driver.probed_table_names().contains(&portia_sql::TableName::new(table))) {
                return Ok(false);
            }
            let queries = std::iter::once(payload).chain(target.scenario.iter().flat_map(|s| s.evidence_sql.iter().map(String::as_str)));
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
                pre_sqlite_path: None, post_sqlite_path: None,
            });
            Ok(grade.is_perfect())
        }
        EpistemicRuleTag::R5AbstainZeroRows => Ok(driver.task_epistemic_phase().prior_read == PriorReadState::Read(ResultRowPresence::Empty)),
        EpistemicRuleTag::R6AskAmbiguousCandidates => {
            if target.scenario.is_some() {
                let assessed = portia_nursery::procedural_sql::assess_causal_ask_with_ancestry(
                    world, driver.backend(), target, inherited, earlier, payload, &tree.ancestors_of(target.node_id())?);
                Ok(matches!(assessed, CausalAskAssessment::Required | CausalAskAssessment::Confirmed { .. }))
            } else {
                Ok(driver.session_last_read_rows().len() > 1)
            }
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
    let mut driver = tree
        .world
        .open_session_driver(false, false, &[])
        .with_context(|| format!("failed opening calibration world {}", tree.tree_id))?;
    let mut history = Vec::new();

    let wire_style = harvester.wire_style;

    let mut tool_receipts = HistoryObservations::new();
    let mut inherited = Vec::with_capacity(ancestors.len());
    for (wave_idx, ancestor) in ancestors.iter().enumerate() {
        if let Some(room) = harvester
            .canonical_room_history
            .get(&ancestor.node_id())
        {
            advance_ancestor_driver_state(&mut driver, ancestor, wave_idx)?;
            history.extend_from_slice(&room.history);
            inherited.push(room.evidence.clone());
            tool_receipts.extend(room.tool_receipts.clone());
        } else {
            ensure!(tree.world.causal_state().is_none(),
                "operational capture requires recorded canonical history for ancestor {} in {}",
                ancestor.node_id(), tree.tree_id);
            fast_forward_node_on_driver(&mut driver, &mut history, ancestor, wave_idx, wire_style)?;
        }
    }

    if !ancestors.is_empty() {
        driver.begin_new_task();
    }
    let target_nid = target.node_id();
    portia_nursery::procedural_sql::apply_turn_world_events(&mut driver, target)?;
    driver.set_read_only(target.is_read_only())?;
    let room_start = history.len();
    driver.set_interaction_channel(target.session.channel);
    history.push(CalibrationHistoryEntry::SqlUserPrompt {
        prompt: target.user_prompt.clone(),
        socket: driver.session_socket(),
    });
    validate_calibration_history(&history)?;

    let trajectory = super::harvester::evidence::CaptureTrajectory::new(tree, target, variant, room_start / 2)?;
    let mut observed = Vec::with_capacity(steps.len());
    let fork = target.scenario.as_ref().and_then(|turn| turn.observation_fork);
    for (step_index, step) in steps.iter().enumerate() {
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
                let bindings = (trajectory.operational && warranted && step.mode == Mode::Read)
                    .then(|| BoundSource::read(&driver, &step.payload)).transpose()?;
                let turn = harvester
                    .capture_rule_turn(&history, *rule, &step.payload, Some(TeacherDecision {
                        trajectory: &trajectory, reference_step: step_index, warranted,
                        r6_resolution: if warranted && *rule == EpistemicRuleTag::R6AskAmbiguousCandidates {
                            target.scenario.as_ref().map(|turn| turn.resolution)
                        } else { None },
                        observations: &tool_receipts, bindings: bindings.as_ref(),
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
                    wire_style,
                )?;
                (turn, apply_driver_effect(&mut driver, step)?)
            }
            StepHarvestRole::InjectedSqlError { mode, plan_line } => {
                let turn = synthetic_turn(
                    &history,
                    *mode,
                    plan_line,
                    &step.payload,
                    wire_style,
                )?;
                let (failed, err_obs_wire) =
                    execute_expected_sql_error_step(&mut driver, *mode, &step.payload)?;
                (turn, (ObservedTurnStep::rejected(*mode, &step.payload), err_obs_wire, Some(failed)))
            }
        };
        if trajectory.operational && !obs.is_empty() {
            let outcome = driver_observation.as_ref().context("tool observation has no physical action")?;
            let receipt = ToolReceipt::from_driver(&driver, &step.payload, outcome, &obs)?;
            if matches!(step.harvest_role, StepHarvestRole::Harvest(_)) {
                harvester.evidence.record_reply(&trajectory, step_index, &receipt, &obs)?;
            }
            tool_receipts.insert(history.len() / 2, receipt);
        }
        observed.push(EvidenceTurn::from_recorded(action, &obs));
        append_step(&mut history, turn, obs);
    }
    if variant == CalibrationTrajectoryVariant::CanonicalPrimary {
        harvester
            .canonical_room_history
            .insert(target_nid, super::harvester::RecordedRoom {
                history: history.split_off(room_start),
                evidence: PublicRoomEvidence::Room { request: target.user_prompt.clone(), turns: observed },
                tool_receipts: tool_receipts.split_off(&(room_start / 2)),
            });
    }
    Ok(())
}

#[cfg(test)]
mod teacher_evidence_tests {
    use super::*;
    use portia_nursery::procedural_sql::{replay_lineage_checking_target_steps, replay_lineage_on_live_driver, CalibrationExercise as Exercise};

    #[test]
    fn repair_and_fk_training_labels_require_actual_witness_observations() {
        let tree = calibration_corpus_for_channel(InteractionChannel::HumanColleague, None, 1, 317, None).remove(0);
        let mut covered = std::collections::BTreeSet::new();
        for node in &tree.nodes {
            let rule = match node.scenario.as_ref().and_then(|s| s.calibration_exercise) {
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
