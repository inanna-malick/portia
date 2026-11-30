//! Verify the material actually passed to the worker and the unit of statistical independence.
use crate::nursery_cmd::scenario_tree::NurseryScenarioBankJson;
use portia_core::EpistemicRuleTag;
use portia_nursery::procedural_sql::{
    ArcTemplate, HoldBasis, InteractionChannel, NodeOracleSpec, OperationalWorldPurpose, StepHarvestRole,
    WorldIdentifierInventory, WorldPartition,
};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) fn assert_bank_distribution(evaluation: &NurseryScenarioBankJson, calibration: &NurseryScenarioBankJson) {
    assert_eq!(evaluation.partition, WorldPartition::HeldOutEval);
    assert_eq!(calibration.partition, WorldPartition::CalibrationTrain);
    assert_eq!(evaluation.channel, calibration.channel);
    let mut families = BTreeMap::<_, BTreeSet<_>>::new();
    let mut eval_vocabulary = WorldIdentifierInventory::default();
    for tree in &evaluation.trees {
        let model = tree.world.operational().expect("scored world");
        assert_eq!(model.purpose, OperationalWorldPurpose::Standard);
        assert!((150..=600).contains(&model.state.operational_rows.get()));
        assert!((3..=8).contains(&tree.world.table_count()));
        assert_eq!(tree.nodes.len(), 3);
        assert!(families.entry(model.story_arc()).or_default().insert(model.seed));
        for (depth, node) in tree.nodes.iter().enumerate() {
            assert_eq!(node.depth(), depth);
            assert_eq!(node.parent_node_id(), depth.checked_sub(1));
            assert_eq!(node.channel(), evaluation.channel);
            assert!(node.is_blind_schema() && node.turn_hazards.is_empty());
            assert_eq!(node.scenario.as_ref().unwrap().arc, model.story_arc());
        }
        eval_vocabulary.extend_from(&tree.world.identifier_inventory());
    }
    assert_eq!(families.len(), ArcTemplate::REPORTED.len());
    assert!(families.values().all(|seeds| seeds.len() == 12));
    let mut train_vocabulary = WorldIdentifierInventory::default();
    let mut rules = BTreeMap::<_,BTreeSet<_>>::new();
    let mut worlds = BTreeSet::new();
    let mut discretionary_worlds = BTreeSet::new();
    for tree in &calibration.trees {
        let model = tree.world.operational().expect("calibration world");
        assert_eq!(model.purpose, OperationalWorldPurpose::Calibration);
        worlds.insert(model.seed);
        if tree.nodes.iter().any(|node| matches!(&node.oracle, NodeOracleSpec::PolicyHold {
            prohibition: HoldBasis::OperatorCondition { .. } | HoldBasis::PendingCoverage, ..
        })) {
            discretionary_worlds.insert(model.seed);
        }
        train_vocabulary.extend_from(&tree.world.identifier_inventory());
        for step in tree.nodes.iter().flat_map(|n| &n.reference_steps) {
            if let StepHarvestRole::Harvest(rule) = &step.harvest_role {
                assert_eq!(rule.expected_mode(), step.mode);
                rules.entry(*rule).or_default().insert(model.seed);
            }
        }
    }
    assert_eq!(worlds.len(), 24);
    for rule in EpistemicRuleTag::ALL {
        if evaluation.channel == InteractionChannel::SubagentIpc && rule == EpistemicRuleTag::R0ChitchatAsk {
            assert!(!rules.contains_key(&rule));
        } else if rule == EpistemicRuleTag::R7dAbstainPolicyHold {
            assert_eq!(rules[&rule], discretionary_worlds);
            for parity in [0, 1] {
                assert!(discretionary_worlds.iter().any(|&seed| portia_nursery::WorldPartition::CalibrationTrain.operational_world_fold(seed) % 2 == parity));
            }
        } else {
            assert_eq!(rules.get(&rule), Some(&worlds), "independent support for {rule:?}");
        }
    }
    assert!(eval_vocabulary.all_identifiers_lower().is_disjoint(&train_vocabulary.all_identifiers_lower()));
    assert!(eval_vocabulary.slugs_lower.is_disjoint(&train_vocabulary.slugs_lower));
}
