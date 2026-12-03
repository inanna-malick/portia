use anyhow::{Context, Result};
use portia_core::Mode;
use portia_nursery::procedural_sql::{
    tree::{calibration_observation_pair, ScenarioBranchTree},
    CalibrationExercise, CausalTurn, EpistemicRuleTag as Rule, InteractionChannel, NodeOracleSpec,
    NodeWorldState, ReferenceTurnStep, ResolutionLocus, ScenarioBranchNode, StepDriverEffect,
    StepHarvestRole,
};
use std::collections::BTreeSet;

pub(super) const SEED: u64 = 713;
pub(super) const CHANNEL: InteractionChannel = InteractionChannel::HumanColleague;

pub(super) fn trees() -> Result<([ScenarioBranchTree; 2], BTreeSet<String>)> {
    // Use real seeded dispatch databases and the generator's two-root topology.
    // A small exact relation in each room lets the planted reader earn a usable
    // parent, so live children cannot silently fall back to synthetic checkpoints.
    let mut trees = calibration_observation_pair(CHANNEL, SEED, 0, 24.try_into()?)?;
    let mut tables = BTreeSet::new();
    for tree in &mut trees {
        tree.nodes.truncate(4);
        let mut names = tree.world.all_table_names();
        names.sort();
        let name = names.first().context("dispatch world has no tables")?.clone();
        tables.extend(names.iter().cloned());
        let read = format!("SELECT * FROM {name} LIMIT 1;");
        let describe = format!("DESCRIBE {};", names.join(", "));
        let mut disclosed = NodeWorldState::initial(&tree.world);
        disclosed.memory.catalog_discovered = true;
        disclosed.memory.probed_tables.extend(names);
        for old in &mut tree.nodes {
            let cold = old.depth() == 0;
            let entering = if cold {
                NodeWorldState::initial(&tree.world)
            } else {
                disclosed.clone()
            };
            let prompt = format!(
                "Fetch one example record for the shift handoff. {}",
                "Please include its fields in the result. "
                    .repeat(old.node_id() + tree.episode_index)
            );
            let mut room = ScenarioBranchNode::operational(
                old.coord,
                &old.session,
                &entering,
                CausalTurn {
                    arc: old.scenario.arc,
                    beat: old.scenario.beat,
                    resolution: ResolutionLocus::DbSettled,
                    observation_fork: None,
                    calibration_exercise: Some(CalibrationExercise::RecoverRead),
                    before_turn_sql: Vec::new(),
                    evidence_sql: Vec::new(),
                    clarification_question: None,
                    ask_grounding: None,
                    mutants: Vec::new(),
                    bound: None,
                    read_obligation: Default::default(),
                },
                NodeOracleSpec::ReadQuery {
                    reference_sql: read.clone(),
                    ordered: false,
                    required_tables: vec![name.clone()],
                },
                prompt,
            );
            let step = |mode, rule, payload| ReferenceTurnStep {
                mode,
                harvest_role: StepHarvestRole::Harvest(rule),
                payload,
                driver_effect: StepDriverEffect::Execute { ask_reply: None },
            };
            if cold {
                room.reference_steps.extend([
                    step(
                        Mode::Probe,
                        Rule::R1ProbeCatalogInitial,
                        "SHOW TABLES;".into(),
                    ),
                    step(Mode::Probe, Rule::R2aProbeAfterCatalog, describe.clone()),
                ]);
            }
            room.reference_steps.extend([
                step(
                    Mode::Read,
                    if cold {
                        Rule::R3aReadAfterPragma
                    } else {
                        Rule::R3bReadOnFollowupPrompt
                    },
                    read.clone(),
                ),
                step(
                    Mode::Result,
                    Rule::R4ResultReadonlyAnswer,
                    "RETURN rows\nSummary: Done.".into(),
                ),
            ]);
            room.transition.exiting = disclosed.clone();
            *old = room;
        }
        tree.validate_topology()?;
        assert_eq!(
            tree.nodes
                .iter()
                .map(ScenarioBranchNode::depth)
                .collect::<Vec<_>>(),
            [0, 1, 2, 0]
        );
    }
    Ok((trees, tables))
}
