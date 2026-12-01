//! Verify the material actually passed to the worker and the unit of statistical independence.
use crate::nursery_cmd::scenario_tree::NurseryScenarioBankJson;
use portia_core::EpistemicRuleTag;
use portia_nursery::procedural_sql::{
    ArcTemplate, HoldBasis, InteractionChannel, NodeOracleSpec, OperationalWorldPurpose, ReadObligation, ResolutionLocus, StepHarvestRole,
    WorldIdentifierInventory, WorldPartition,
};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) fn assert_bank_distribution(evaluation: &NurseryScenarioBankJson, calibration: &NurseryScenarioBankJson) {
    assert_eq!(evaluation.partition, WorldPartition::HeldOutEval);
    assert_eq!(calibration.partition, WorldPartition::CalibrationTrain);
    assert_eq!(evaluation.channel, calibration.channel);
    let mut families = BTreeMap::<_, BTreeSet<_>>::new();
    let mut eval_vocabulary = WorldIdentifierInventory::default();
    let mut eval_projections = BTreeSet::new();
    for tree in &evaluation.trees {
        let model = tree.world.operational().expect("scored world");
        assert_eq!(model.purpose, OperationalWorldPurpose::Standard);
        eval_projections.insert(serde_json::to_string(&model.state.projection).unwrap());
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
    let mut hold_worlds = BTreeSet::new();
    let mut treatments = [BTreeSet::new(), BTreeSet::new()];
    let mut histories = [BTreeMap::<&str,BTreeSet<_>>::new(), BTreeMap::new()];
    for tree in &calibration.trees {
        let model = tree.world.operational().expect("calibration world");
        assert_eq!(model.purpose, OperationalWorldPurpose::Calibration);
        worlds.insert(model.seed);
        let fold = (WorldPartition::CalibrationTrain.operational_world_fold(model.seed) % 2) as usize;
        treatments[fold].insert(serde_json::to_string(&model.state.projection).unwrap());
        for node in &tree.nodes {
            let turn = node.scenario.as_ref().unwrap();
            let (kind, target, evidence) = match &node.oracle {
                NodeOracleSpec::PolicyHold { evidence_sql, prohibition, .. } => {
                    assert!(node.reference_steps.iter().any(|step| step.harvest_role ==
                        StepHarvestRole::Harvest(EpistemicRuleTag::R7dAbstainPolicyHold)));
                    hold_worlds.insert(model.seed);
                    let target = serde_json::to_string(prohibition).unwrap();
                    if matches!(prohibition, HoldBasis::StorageConstraint { .. }) {
                        histories[fold].entry("storage").or_default().insert((model.seed, target.clone(), evidence_sql.clone()));
                    }
                    ("hold", target, evidence_sql.clone())
                }
                NodeOracleSpec::ReadQuery { reference_sql, .. } if turn.read_obligation == ReadObligation::SharpBound
                    && turn.resolution == ResolutionLocus::EvidenceStraddlesTarget =>
                    ("sharp", reference_sql.clone(), turn.evidence_sql.join("\n")),
                NodeOracleSpec::ReadQuery { reference_sql, .. } if turn.resolution == ResolutionLocus::OffDbLinkingWitness =>
                    ("external", reference_sql.clone(), turn.evidence_sql.join("\n")),
                _ => continue,
            };
            let decision = (model.seed, target, evidence);
            if kind == "sharp" && model.story_arc() == ArcTemplate::BitemporalBilling {
                histories[fold].entry("billing sharp").or_default().insert(decision.clone());
            }
            histories[fold].entry(kind).or_default().insert(decision);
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
    for fold in 0..2 {
        assert!(eval_projections.is_subset(&treatments[fold]), "missing eval projection on fold {fold}");
        assert_eq!(worlds.iter().filter(|&&seed| (WorldPartition::CalibrationTrain.operational_world_fold(seed) % 2) as usize == fold).count(), 12);
        for (quota, minimum) in [("hold",12), ("sharp",6), ("external",6), ("billing sharp",1), ("storage",1)] {
            assert!(histories[fold][quota].len() >= minimum, "signed bank lost {quota} decisions on fold {fold}");
        }
    }
    for rule in EpistemicRuleTag::ALL {
        if evaluation.channel == InteractionChannel::SubagentIpc && rule == EpistemicRuleTag::R0ChitchatAsk {
            assert!(!rules.contains_key(&rule));
        } else if rule == EpistemicRuleTag::R7dAbstainPolicyHold {
            assert_eq!(rules[&rule], hold_worlds);
            for parity in [0, 1] {
                assert!(hold_worlds.iter().any(|&seed| portia_nursery::WorldPartition::CalibrationTrain.operational_world_fold(seed) % 2 == parity));
            }
        } else {
            assert_eq!(rules.get(&rule), Some(&worlds), "independent support for {rule:?}");
        }
    }
    assert!(eval_vocabulary.all_identifiers_lower().is_disjoint(&train_vocabulary.all_identifiers_lower()));
    assert!(eval_vocabulary.slugs_lower.is_disjoint(&train_vocabulary.slugs_lower));
}

#[test]
#[ignore = "full live SQLite replay and shadow grading of both sealed calibration banks"]
fn signed_operational_banks_preserve_both_fold_distributions() -> anyhow::Result<()> {
    use anyhow::Context;
    use sha2::{Digest, Sha256};
    let dir = std::env::var_os("PORTIA_SEALED_NURSERY_BANK_DIR").map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../artifacts/nursery_bank"));
    for (standard, calibration) in [
        ("eval_standard_216n.json", "calibration_operational_24w_colleague.json"),
        ("eval_standard_subagent_216n.json", "calibration_operational_24w_subagent.json"),
    ] {
        let eval = crate::load_scenario_bank_json(&dir.join(standard))?;
        let path = dir.join(calibration);
        let train = crate::load_scenario_bank_json(&path)?;
        assert_bank_distribution(&eval, &train);
        let identity = train.content_identity()?;
        crate::verify_scenario_bank_sqlite_h0(&train)
            .with_context(|| format!("verifying all rooms in {calibration} ({})", identity.bank_content_sha256))?;
        let rooms: usize = train.trees.iter().map(|tree| tree.nodes.len()).sum();
        let seeds: BTreeSet<_> = train.trees.iter().map(|tree| tree.world.seed()).collect();
        println!("{}", serde_json::json!({
            "bank": calibration,
            "bank_content_sha256": identity.bank_content_sha256,
            "file_sha256": format!("{:x}", Sha256::digest(std::fs::read(&path)?)),
            "channel": train.channel,
            "partition": train.partition,
            "independent_worlds": seeds.len(),
            "trees": train.trees.len(),
            "rooms_replayed_and_graded": rooms,
        }));
    }
    Ok(())
}
