use anyhow::{Context, Result};
use portia_core::Mode;
use portia_nursery::procedural_sql::{
    tree::{calibration_observation_pair, ScenarioBranchTree},
    CalibrationExercise, CausalTurn, EpistemicRuleTag as Rule, InteractionChannel, NodeOracleSpec,
    NodeWorldState, PredicateBoundary, PredicateMutant, ReferenceTurnStep, ResolutionLocus,
    ScenarioBranchNode, StepDriverEffect, StepHarvestRole,
};
use std::collections::BTreeSet;

pub(super) const SEED: u64 = 713;
pub(super) const CHANNEL: InteractionChannel = InteractionChannel::HumanColleague;

pub(super) fn trees(resident_parity: bool) -> Result<([ScenarioBranchTree; 2], BTreeSet<String>, String)> {
    // The physical worlds are generated dispatch twins. In each one, two children
    // start from the same completed root; one of the children has a descendant.
    let mut trees = calibration_observation_pair(CHANNEL, SEED, 0, 24.try_into()?)?;
    let mut tables = BTreeSet::new();
    let mut order_key = None;
    for tree in &mut trees {
        tree.nodes.truncate(4);
        tree.nodes[3].coord.parent_node_id = Some(0);
        tree.nodes[3].coord.depth = 1;
        // Four independent SQL roots per world can enter the same physical batch.
        if !resident_parity {
            for branch_slot in 1..4 {
                let mut root = tree.nodes[0].clone();
                root.coord.node_id = tree.nodes.len();
                root.coord.branch_slot = branch_slot;
                tree.nodes.push(root);
            }
        }
        let mut names = tree.world.all_table_names();
        names.sort();
        let name = names
            .first()
            .context("dispatch world has no tables")?
            .clone();
        let key = tree
            .world
            .operational_schemas()
            .iter()
            .find(|schema| schema.table_name == name)
            .and_then(portia_sql::TableSchema::primary_key_column)
            .context("fixture event table needs a primary key")?
            .to_owned();
        if let Some(previous) = order_key.replace(key.clone()) {
            assert_eq!(
                previous, key,
                "dispatch twins must keep one public sort key"
            );
        }
        tables.extend(names.iter().cloned());
        let read = format!("SELECT * FROM {name} ORDER BY {key} LIMIT 1;");
        // The minimum key differs in this disposable world. A remembered row,
        // key-1 predicate, or unbounded read cannot meet the exact relation.
        let mutant = PredicateMutant {
            kind: PredicateBoundary::OmittedLimit,
            sql: format!("DELETE FROM {name} WHERE {key} = (SELECT MIN({key}) FROM {name});"),
        };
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
            let mut prompt = format!(
                "Fetch the event with the lowest recorded event ID for the shift handoff. {}",
                "Please include its fields in the result. "
                    .repeat(old.node_id() + tree.episode_index)
            );
            if !resident_parity && (old.node_id() + tree.episode_index) % 2 == 1 {
                prompt.push_str("Thank you.");
            }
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
                    mutants: vec![mutant.clone()],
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
            if resident_parity { &[0, 1, 2, 1][..] } else { &[0, 1, 2, 1, 0, 0, 0][..] }
        );
        assert_eq!(tree.children_of(Some(0)).len(), 2);
    }
    Ok((
        trees,
        tables,
        order_key.context("missing fixture sort key")?,
    ))
}
