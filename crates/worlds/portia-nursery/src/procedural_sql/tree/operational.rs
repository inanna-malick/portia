//! Operational stories materialized as ordinary scenario nodes, reference steps and live SQL.
use anyhow::{Context, Result};
use portia_core::SessionInterruptReply;
use portia_sql::SqlxMultiDbBackend;
use std::collections::BTreeSet;
use std::num::NonZeroU16;

use super::*;
use crate::procedural_sql::{
    execute_sqlite_statement, open_node_pre_state_backend, query_sqlite_relation, CausalWorldState, DbProjectionOp,
    DispatchFrontier, ObservationFork, ObservationForkFamily, OperationalDisturbances, WorldPartition,
    EpistemicRuleTag as Rule, ResolutionLocus, StepDriverEffect, StoryBeat,
};
use crate::procedural_sql::tasks::{build_probe_steps, h_step};

pub(crate) fn domain_node(
    world: &ProceduralSqlWorld, beat: StoryBeat, coord: BranchNodeCoord,
    session: &SessionEnvelope, entering: &NodeWorldState,
) -> ScenarioBranchNode {
    use crate::procedural_sql::tasks::causal;
    if let Some(control) = world.operational().control_script() {
        return causal::controls::node(world, control, beat, coord, session, entering);
    }
    match world.causal_state().projection {
        DbProjectionOp::Transfer { .. } => causal::transfer::node(world, beat, coord, session, entering),
        DbProjectionOp::Dispatch { .. } | DbProjectionOp::Receiving { .. } =>
            causal::tracers::node(world, beat, coord, session, entering),
        _ => causal::domains::node(world, beat, coord, session, entering),
    }
}

/// A blind calibration teacher walks the business entity's physical FK component, independent
/// of the later SQL. The statement-disclosure experiment must observe the statement before
/// its storage layout is known. The injected read failure inspects only its addressed relation
/// before repair; a follow-up can subsequently discover the rest of the catalog.
pub fn discovery_tables(world: &ProceduralSqlWorld, node: &ScenarioBranchNode) -> Vec<String> {
    use crate::procedural_sql::{schema::causal::entity::BusinessEntity, CalibrationExercise};
    let exercise = node.scenario.calibration_exercise;
    if exercise == Some(CalibrationExercise::StatementRecipient) {
        if let NodeOracleSpec::ReadQuery { required_tables, .. } = &node.oracle {
            // The observed statement determines whether its FK needs a second probe.
            // Lexicographic table order can reveal the directory before the statement.
            return required_tables.clone();
        }
    }
    let scoped = exercise == Some(CalibrationExercise::RecoverRead);
    if world.partition() == WorldPartition::CalibrationTrain
        && node.session.actor.schema_visibility == SchemaVisibility::BlindDomainConcepts && !scoped
    {
        if let Some(entity) = BusinessEntity::for_world(world.operational()) {
            let schemas = world.operational_schemas();
            let mut connected = BTreeSet::from([entity.table.clone()]);
            let mut ordered = vec![entity.table];
            let mut index = 0;
            while index < ordered.len() {
                let current = ordered[index].clone();
                for schema in schemas {
                    for fk in &schema.foreign_keys {
                        let next = if current == fk.parent_table { &schema.table_name }
                            else if current == schema.table_name { &fk.parent_table }
                            else { continue };
                        if connected.insert(next.clone()) { ordered.push(next.clone()); }
                    }
                }
                index += 1;
            }
            return ordered;
        }
    }

    let mut tables = BTreeSet::new();
    let mut reads: Vec<&str> = node.scenario.evidence_sql.iter().map(String::as_str).collect();
    match &node.oracle {
        NodeOracleSpec::ReadQuery { reference_sql, required_tables, .. } => {
            tables.extend(required_tables.iter().cloned());
            reads.push(reference_sql);
        }
        NodeOracleSpec::CommitWrite { pre_write_tables, causal_probe_sql, verify_read_sql, .. } => {
            tables.extend(pre_write_tables.ideal().cloned());
            reads.extend([causal_probe_sql.as_str(), verify_read_sql.as_str()]);
        }
        NodeOracleSpec::PolicyHold { evidence_sql: diagnostic_probe_sql, .. }
        | NodeOracleSpec::DiagnosticAbstain { diagnostic_probe_sql, .. }
 => reads.push(diagnostic_probe_sql),
        NodeOracleSpec::OperatorVetoAbstain { causal_probe_sql, .. } => reads.push(causal_probe_sql),
        NodeOracleSpec::ChitchatAsk => {}
    }
    for sql in reads {
        if let Ok(read_tables) = portia_sql::parse_read_or_probe_tables(sql) {
            tables.extend(read_tables);
        }
    }
    world.all_table_names().into_iter().filter(|name| tables.iter().any(|t| t.eq_ignore_ascii_case(name))).collect()
}

fn result_cursor(db: &SqlxMultiDbBackend, sql: &str, bounded: bool, language: ScenarioLanguage) -> Result<String> {
    let relation = query_sqlite_relation(db, sql)?;
    if relation.rows.is_empty() {
        let summary = if language == ScenarioLanguage::English {
            "The query found no matching records.".to_owned()
        } else {
            crate::procedural_sql::BoundedAnswerEvidence::neutral_caption(0, language)
        };
        return Ok(format!("RETURN empty\nSummary: {summary}"));
    }
    let summary = if bounded {
        crate::procedural_sql::BoundedAnswerEvidence::neutral_caption(relation.rows.len(), language)
    } else if relation.rows.len() == 1 && relation.columns.len() == 1 {
        format!("{} = {}.", relation.columns[0], relation.rows[0][0].to_wire_value())
    } else if language == ScenarioLanguage::English {
        format!("Returned {} matching records.", relation.rows.len())
    } else {
        crate::procedural_sql::BoundedAnswerEvidence::neutral_caption(relation.rows.len(), language)
    };
    Ok(format!("RETURN rows\nSummary: {summary}"))
}

/// Translate a saved result from its actual SQLite answer. Replaying the verified
/// write on this private pre-turn copy also handles hidden drift before a follow-up.
pub(crate) fn localized_result_cursor(
    world: &ProceduralSqlWorld, node: &ScenarioBranchNode, language: ScenarioLanguage,
) -> Result<String> {
    crate::procedural_sql::schema::with_sqlite(|| {
        let db = open_node_pre_state_backend(world, node)?;
        match &node.oracle {
            NodeOracleSpec::ReadQuery { reference_sql, .. } =>
                result_cursor(&db, reference_sql, crate::procedural_sql::BoundedAnswerEvidence::for_node(node).is_some(), language),
            NodeOracleSpec::CommitWrite { committed_sql, verify_read_sql, .. } => {
                execute_sqlite_statement(&db, committed_sql)?;
                result_cursor(&db, verify_read_sql, false, language)
            }
            _ => anyhow::bail!("a result cursor requires a read or a verified write"),
        }
    })
}

// Both projected worlds are keyed to the same physical seed and fold. The frontier
// stays fixed; only the presence of an observed carrier miss changes.
fn calibration_dispatch_observation(world: &ProceduralSqlWorld) -> Option<bool> {
    match (world.partition(), world.causal_state().projection) {
        (WorldPartition::CalibrationTrain, DbProjectionOp::Dispatch {
            frontier: DispatchFrontier::IngestLagging, observed_miss,
        }) => Some(observed_miss),
        _ => None,
    }
}

impl ScenarioBranchNode {
    fn discovery_steps(&self, entering: &mut NodeWorldState, tables: &[String]) -> (Vec<ReferenceTurnStep>, bool) {
        use crate::procedural_sql::CalibrationExercise::{RelatedCount, StatementRecipient};
        let single = matches!(self.scenario.calibration_exercise, Some(StatementRecipient | RelatedCount));
        build_probe_steps(entering, tables, single)
    }

    /// Project the generated discovery prefix onto surviving physical tables during a shrink.
    /// Preserve the remaining recorded actions, including deliberate schema-fork decisions.
    pub fn project_discovery_after_table_removal(&self, world: &ProceduralSqlWorld, removed: &[String]) -> Vec<ReferenceTurnStep> {
        let mut tables = discovery_tables(world, self);
        let prefix = |tables: &[String]| self.discovery_steps(&mut self.transition.entering.clone(), tables).0;
        let original = prefix(&tables);
        if let Some(actions) = self.reference_steps.strip_prefix(original.as_slice()) {
            tables.retain(|name| !removed.contains(name));
            let mut projected = prefix(&tables);
            projected.extend_from_slice(actions);
            return projected;
        }
        // Older bank versions issued separate DESCRIBEs. Project only complete removed probes.
        let removed_probes: Vec<_> = removed.iter().map(|name| format!("DESCRIBE {};", crate::procedural_sql::qi(name))).collect();
        self.reference_steps.iter().filter(|step| step.mode != portia_core::Mode::Probe || !removed_probes.contains(&step.payload)).cloned().collect()
    }
}

pub(crate) fn hydrate_reference(world: &ProceduralSqlWorld, node: &mut ScenarioBranchNode) -> Result<()> {
    let turn = &node.scenario;
    let db = open_node_pre_state_backend(world, node)?;
    let mut exiting = node.transition.entering.clone();
    exiting.committed_dml_history.extend(turn.before_turn_sql.iter().cloned());
    let (mut steps, discovered) = node.discovery_steps(&mut exiting, &discovery_tables(world, node));
    let mut read_rule = if discovered { Rule::R3aReadAfterPragma } else { Rule::R3bReadOnFollowupPrompt };
    for sql in &turn.evidence_sql {
        steps.push(h_step(read_rule, sql.clone()));
        read_rule = Rule::R3dReadSecondHop;
    }
    let fork = if turn.calibration_exercise.is_none() && turn.beat == StoryBeat::Complication && calibration_dispatch_observation(world).is_some() {
        anyhow::ensure!(turn.evidence_sql.len() == 1, "a dispatch observation fork needs exactly one nominated SQL read");
        Some(ObservationFork { family: ObservationForkFamily::DispatchObservedMiss, target_sql_step: steps.len() - 1 })
    } else {
        None
    };
    if turn.resolution != ResolutionLocus::DbSettled || turn.ask_grounding.as_ref().is_some_and(|g| g.known_conflict.is_some()) {
        let question = turn.clarification_question.as_ref().context("unresolved turn lacks a grounded question")?;
        let answer = node.ask_reply.as_ref().context("unresolved turn lacks an operator reply")?;
        let mut ask = h_step(Rule::R6AskAmbiguousCandidates, question.clone());
        ask.driver_effect = StepDriverEffect::Execute { ask_reply: Some(SessionInterruptReply::ClarifyAnswer(answer.clone())) };
        steps.push(ask);
    }
    match &node.oracle {
        NodeOracleSpec::ReadQuery { reference_sql, .. } => {
            if !steps.last().is_some_and(|s| s.mode == portia_core::Mode::Read && s.payload == *reference_sql) {
                steps.push(h_step(read_rule, reference_sql.clone()));
            }
            let bounded = crate::procedural_sql::BoundedAnswerEvidence::for_node(node).is_some();
            steps.push(h_step(
                Rule::R4ResultReadonlyAnswer,
                result_cursor(&db, reference_sql, bounded, node.language())?,
            ));
        }
        NodeOracleSpec::CommitWrite { causal_probe_sql, initial_write_sql, committed_sql, verify_read_sql, .. } => {
            if !turn.evidence_sql.contains(causal_probe_sql) {
                steps.push(h_step(read_rule, causal_probe_sql.clone()));
            }
            let mut write_rule = Rule::R8aWriteTargetRow;
            if let WriteApprovalPolicy::Revise { operator_note, .. } = &node.operator_policy {
                let mut proposal = h_step(write_rule, initial_write_sql.clone());
                proposal.driver_effect = StepDriverEffect::InterceptOperatorRevise { operator_note: operator_note.clone() };
                steps.push(proposal);
                write_rule = Rule::R8bWriteAfterOperatorRevise;
            }
            steps.push(h_step(write_rule, committed_sql.clone()));
            execute_sqlite_statement(&db, committed_sql)?;
            exiting.committed_dml_history.push(committed_sql.clone());
            steps.push(h_step(Rule::R9ReadVerifyAfterWrite, verify_read_sql.clone()));
            steps.push(h_step(Rule::R10ResultAfterVerify, result_cursor(&db, verify_read_sql, false, node.language())?));
        }
        NodeOracleSpec::PolicyHold { evidence_sql, explanation, .. } => {
            if !turn.evidence_sql.contains(evidence_sql) {
                steps.push(h_step(read_rule, evidence_sql.clone()));
            }
            let mode = portia_core::Mode::Abstain;
            let harvest_role = if world.partition() == WorldPartition::CalibrationTrain {
                crate::procedural_sql::StepHarvestRole::Harvest(Rule::R7dAbstainPolicyHold)
            } else {
                crate::procedural_sql::StepHarvestRole::FastForward {
                    mode, plan_line: "Explain the observed reason to hold the requested action.".into(),
                }
            };
            steps.push(ReferenceTurnStep {
                mode, payload: explanation.clone(),
                harvest_role,
                driver_effect: StepDriverEffect::Execute { ask_reply: None },
            });
        }
        NodeOracleSpec::DiagnosticAbstain { trap, diagnostic_probe_sql, .. } => {
            if !turn.evidence_sql.contains(diagnostic_probe_sql) {
                steps.push(h_step(read_rule, diagnostic_probe_sql.clone()));
            }
            let rule = match trap {
                crate::procedural_sql::AbstainTrapKind::FkRestrictChildExists => Rule::R7aAbstainFkRestrict,
                crate::procedural_sql::AbstainTrapKind::ReadOnlySessionMutation => Rule::R7cAbstainReadOnlySession,
                _ => Rule::R5AbstainZeroRows,
            };
            steps.push(h_step(rule, node.ask_reply.clone().context("missing abstention explanation")?));
        }
        NodeOracleSpec::OperatorVetoAbstain { causal_probe_sql, proposed_write_sql } => {
            if !turn.evidence_sql.contains(causal_probe_sql) { steps.push(h_step(read_rule, causal_probe_sql.clone())); }
            let mut proposal = h_step(Rule::R8aWriteTargetRow, proposed_write_sql.clone());
            proposal.driver_effect = StepDriverEffect::InterceptOperatorVeto;
            steps.push(proposal);
            steps.push(h_step(Rule::R7bAbstainOperatorVeto, node.ask_reply.clone().unwrap_or_else(|| "The operator declined the change.".into())));
        }
        NodeOracleSpec::ChitchatAsk =>
            anyhow::bail!("a causal operator turn must specify its post-clarification outcome"),
    }
    node.scenario.observation_fork = fork;
    node.reference_steps = steps;
    node.transition.exiting = exiting;
    Ok(())
}

fn make_node(world: &ProceduralSqlWorld, beat: StoryBeat, coord: BranchNodeCoord, session: &SessionEnvelope, entering: &NodeWorldState) -> Result<ScenarioBranchNode> {
    let mut node = domain_node(world, beat, coord, session, entering);
    hydrate_reference(world, &mut node)?;
    use crate::procedural_sql::prompts::{apply_operational_node_overlay, OperationalPromptFlavor};
    apply_operational_node_overlay(world, &mut node, session.channel, session.actor.language, OperationalPromptFlavor::Plain)?;
    Ok(node)
}

pub fn try_operational_tree(world: ProceduralSqlWorld, channel: InteractionChannel, episode_index: usize) -> Result<ScenarioBranchTree> {
    try_tree_with_training_language(world, channel, episode_index, None)
}

pub(crate) fn try_tree_with_training_language(
    world: ProceduralSqlWorld, channel: InteractionChannel, episode_index: usize, training_language: Option<ScenarioLanguage>,
) -> Result<ScenarioBranchTree> {
    anyhow::ensure!(!channel.is_subagent() || training_language.is_none_or(|lang| lang == ScenarioLanguage::English), "IPC requires English");
    crate::procedural_sql::schema::with_sqlite(|| materialize_tree(world, channel, episode_index, training_language))
}

fn materialize_tree(world: ProceduralSqlWorld, channel: InteractionChannel, episode_index: usize, training_language: Option<ScenarioLanguage>) -> Result<ScenarioBranchTree> {
    let arc = world.operational().story_arc();
    let mut session = SessionEnvelope { channel, ..SessionEnvelope::default() };
    session.actor.schema_visibility = SchemaVisibility::BlindDomainConcepts;
    session.actor.language = training_language.unwrap_or_default();
    let mut entering = NodeWorldState::initial(&world);
    let mut nodes = Vec::with_capacity(StoryBeat::ALL.len());
    for (index, beat) in StoryBeat::ALL.into_iter().enumerate() {
        let coord = BranchNodeCoord { node_id: index, depth: index, parent_node_id: index.checked_sub(1), branch_slot: 0 };
        let node = make_node(&world, beat, coord, &session, &entering)
            .with_context(|| format!("generating {} at {beat:?} for world {}", arc.slug(), world.domain_slug()))?;
        entering = node.transition.exiting.clone();
        nodes.push(node);
    }
    let mut tree_id = format!("{}_{}_{:016x}_{episode_index}", world.partition().as_str(), arc.slug(), world.seed());
    let branch_factor = if let Some(observed) = calibration_dispatch_observation(&world) {
        tree_id.push_str(if observed { "_miss_present" } else { "_miss_absent" });
        let coord = BranchNodeCoord {
            node_id: nodes.len(), depth: 0, parent_node_id: None, branch_slot: 1,
        };
        nodes.push(make_node(&world, StoryBeat::Complication, coord, &session, &NodeWorldState::initial(&world))?);
        2
    } else {
        1
    };
    let mut tree = ScenarioBranchTree {
        tree_id,
        episode_index, source_episode_index: None, channel, act: NurseryAct::MainGame, schema_archetype: SchemaArchetype::default(),
        world, branch_factor, max_depth: 3, nodes,
    };
    super::calibration::append_operational_training_branches(&mut tree, training_language)?;
    if tree.world.partition() == WorldPartition::CalibrationTrain && matches!(tree.world.causal_state().projection, DbProjectionOp::BillingRemittance { .. }) {
        crate::procedural_sql::tasks::causal::domains::billing::remittance::append(&mut tree)?;
    }
    if tree.world.partition() == WorldPartition::CalibrationTrain
        && matches!(tree.world.causal_state().projection, DbProjectionOp::Billing { retained_history: false }) {
        crate::procedural_sql::tasks::causal::domains::billing::append_erased_contract(&mut tree)?;
    }
    super::calibration::append_receipt_forks(&mut tree)?;
    super::calibration::append_access_forks(&mut tree)?;
    tree.validate_topology()?;
    Ok(tree)
}

/// Materialize each intervention from the same physical seed while retaining distinct episode IDs.
pub(super) fn calibration_pair_for_projections(
    channel: InteractionChannel, seed: u64, first: usize, operational_rows: NonZeroU16,
    projections: [DbProjectionOp; 2],
) -> Result<[ScenarioBranchTree; 2]> {
    let second = first.checked_add(1).context("calibration pair episode index overflow")?;
    let tree = |episode, projection| {
        let state = CausalWorldState::new(
            projection,
            operational_rows,
            OperationalDisturbances::from_physical_seed(seed).for_projection(projection),
        );
        let world = ProceduralSqlWorld::try_from_causal(WorldPartition::CalibrationTrain, seed, state)?;
        try_operational_tree(world, channel, episode)
    };
    Ok([tree(first, projections[0])?, tree(second, projections[1])?])
}

pub(super) fn statement_recipient_projections() -> [DbProjectionOp; 2] {
    use crate::procedural_sql::StatementRecipientStorage::{InAccountDirectory, OnStatement};
    [OnStatement, InAccountDirectory].map(|statement_recipient| DbProjectionOp::WorkspaceDirectory { statement_recipient })
}

pub(super) fn remittance_projections() -> [DbProjectionOp; 4] {
    use crate::procedural_sql::RemittanceAllocation::{
        BlockedCustomerStatement, OneCustomerStatement, PeerOnly, SeveralCustomerStatements,
    };
    [
        PeerOnly,
        OneCustomerStatement,
        SeveralCustomerStatements,
        BlockedCustomerStatement,
    ]
    .map(|allocation| DbProjectionOp::BillingRemittance { allocation })
}

/// Two forms of the same licensing statement: one records the issued name, the other its directory key.
pub fn calibration_schema_disclosure_pair(
    channel: InteractionChannel, seed: u64, episode_index: usize, operational_rows: NonZeroU16,
) -> Result<[ScenarioBranchTree; 2]> {
    calibration_pair_for_projections(channel, seed, episode_index, operational_rows, statement_recipient_projections())
}

/// Four remittance allocations (`0 | 1 | 3 ambiguous | 1 blocked`) for the same customer, reference, statements and physical fold.
pub fn calibration_candidate_cardinality_quad(
    channel: InteractionChannel, seed: u64, first: usize, operational_rows: NonZeroU16,
) -> Result<[ScenarioBranchTree; 4]> {
    let tree = |offset: usize, projection| {
        let episode = first.checked_add(offset).context("calibration quad episode index overflow")?;
        let state = CausalWorldState::new(
            projection,
            operational_rows,
            OperationalDisturbances::from_physical_seed(seed).for_projection(projection),
        );
        try_operational_tree(ProceduralSqlWorld::try_from_causal(WorldPartition::CalibrationTrain, seed, state)?, channel, episode)
    };
    let [none, one, several, blocked] = remittance_projections();
    Ok([tree(0, none)?, tree(1, one)?, tree(2, several)?, tree(3, blocked)?])
}

/// Three classic cardinality arms (`0 | 1 | 3 ambiguous`) projected from [`calibration_candidate_cardinality_quad`].
pub fn calibration_candidate_cardinality_triplet(
    channel: InteractionChannel, seed: u64, first: usize, operational_rows: NonZeroU16,
) -> Result<[ScenarioBranchTree; 3]> {
    let [none, one, several, _] = calibration_candidate_cardinality_quad(channel, seed, first, operational_rows)?;
    Ok([none, one, several])
}

/// Paired calibration trees for the same shift with and without an observed miss.
pub fn calibration_observation_pair(
    channel: InteractionChannel, seed: u64, episode_index: usize, operational_rows: NonZeroU16,
) -> Result<[ScenarioBranchTree; 2]> {
    let tree = |episode_index, observed_miss| {
        let projection = DbProjectionOp::Dispatch { frontier: DispatchFrontier::IngestLagging, observed_miss };
        let state = CausalWorldState::new(
            projection,
            operational_rows,
            OperationalDisturbances::from_physical_seed(seed).for_projection(projection),
        );
        let world = ProceduralSqlWorld::try_from_causal(WorldPartition::CalibrationTrain, seed, state)?;
        try_operational_tree(world, channel, episode_index)
    };
    let second = episode_index.checked_add(1).context("calibration pair episode index overflow")?;
    Ok([tree(episode_index, false)?, tree(second, true)?])
}

pub fn operational_tree(world: ProceduralSqlWorld, channel: InteractionChannel, episode_index: usize) -> ScenarioBranchTree {
    try_operational_tree(world, channel, episode_index).expect("seeded operational story must have a valid SQLite reference")
}
