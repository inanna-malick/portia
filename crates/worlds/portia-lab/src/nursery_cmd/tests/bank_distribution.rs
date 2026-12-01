//! Verify the material actually passed to the worker and the unit of statistical independence.
use crate::nursery_cmd::scenario_tree::{NurseryScenarioBankJson, StoredPromptSurface};
use portia_sql_types::EpistemicRuleTag;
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
    let (train_vocabulary, treatments) = assert_calibration_distribution(calibration);
    for (fold, observed) in treatments.iter().enumerate() {
        assert!(eval_projections.is_subset(observed), "missing eval projection on fold {fold}");
    }
    assert!(eval_vocabulary.all_identifiers_lower().is_disjoint(&train_vocabulary.all_identifiers_lower()));
    assert!(eval_vocabulary.slugs_lower.is_disjoint(&train_vocabulary.slugs_lower));
}

fn assert_calibration_distribution(calibration: &NurseryScenarioBankJson) -> (WorldIdentifierInventory, [BTreeSet<String>; 2]) {
    assert_eq!(calibration.partition, WorldPartition::CalibrationTrain);
    let mut train_vocabulary = WorldIdentifierInventory::default();
    let mut rules = BTreeMap::<_,BTreeSet<_>>::new();
    let mut worlds = BTreeSet::new();
    let mut hold_worlds = BTreeSet::new();
    let mut treatments = [BTreeSet::new(), BTreeSet::new()];
    let mut r6 = [BTreeMap::<String, BTreeSet<(u64, String)>>::new(), BTreeMap::new()];
    let mut supervised = [0usize; 2];
    let mut inherited = [0usize; 2];
    let mut histories = [BTreeMap::<&str,BTreeSet<_>>::new(), BTreeMap::new()];
    for tree in &calibration.trees {
        let model = tree.world.operational().expect("calibration world");
        assert_eq!(model.purpose, OperationalWorldPurpose::Calibration);
        worlds.insert(model.seed);
        let fold = (WorldPartition::CalibrationTrain.operational_world_fold(model.seed) % 2) as usize;
        treatments[fold].insert(serde_json::to_string(&model.state.projection).unwrap());
        for node in &tree.nodes {
            let steps = node.reference_steps.iter().filter(|s| matches!(s.harvest_role, StepHarvestRole::Harvest(_))).count();
            supervised[fold] += steps;
            if node.parent_node_id().is_some() { inherited[fold] += steps; }
            let turn = node.scenario.as_ref().unwrap();
            use portia_nursery::procedural_sql::{open_node_pre_state_backend, query_sqlite_relation, CalibrationExercise};
            if let Some(index) = node.reference_steps.iter().position(|s| s.harvest_role ==
                StepHarvestRole::Harvest(EpistemicRuleTag::R6AskAmbiguousCandidates)) {
                let (cardinality, public_history) = r6_observations(tree, node, index);
                let key = format!("{:?}/{cardinality}", turn.resolution);
                r6[fold].entry(key).or_default().insert((model.seed, public_history));
            }
            let (kind, target, sql) = match &node.oracle {
                NodeOracleSpec::PolicyHold { evidence_sql, prohibition, .. } => {
                    assert!(node.reference_steps.iter().any(|step| step.harvest_role ==
                        StepHarvestRole::Harvest(EpistemicRuleTag::R7dAbstainPolicyHold)));
                    hold_worlds.insert(model.seed);
                    ("hold", serde_json::to_string(prohibition).unwrap(), evidence_sql)
                }
                NodeOracleSpec::ReadQuery { reference_sql, .. } => {
                    let kind = if turn.read_obligation == ReadObligation::SharpBound && turn.resolution == ResolutionLocus::EvidenceStraddlesTarget {
                        "sharp"
                    } else if turn.resolution == ResolutionLocus::OffDbLinkingWitness {
                        "external"
                    } else if turn.calibration_exercise == Some(CalibrationExercise::ChooseRecord) {
                        "choice"
                    } else {
                        continue
                    };
                    (kind, reference_sql.clone(), reference_sql)
                }
                _ => continue,
            };
            let db = open_node_pre_state_backend(&tree.world, node).unwrap();
            let mut queries = turn.evidence_sql.clone();
            if !queries.contains(sql) { queries.push(sql.clone()); }
            let observations: Vec<_> = queries.iter().map(|q| (q, query_sqlite_relation(&db, q).unwrap().rows)).collect();
            let decision = (model.seed, target, serde_json::to_string(&observations).unwrap());
            if matches!(&node.oracle, NodeOracleSpec::PolicyHold { prohibition: HoldBasis::StorageConstraint { .. }, .. }) {
                histories[fold].entry("storage").or_default().insert(decision.clone());
            }
            if kind == "sharp" && model.story_arc() == ArcTemplate::BitemporalBilling {
                histories[fold].entry("billing sharp").or_default().insert(decision.clone());
            }
            histories[fold].entry(kind).or_default().insert(decision);
        }
        train_vocabulary.extend_from(&tree.world.identifier_inventory());
        for step in tree.nodes.iter().flat_map(|n| &n.reference_steps) {
            if let StepHarvestRole::Harvest(rule) = &step.harvest_role {
                assert_eq!(rule.expected_mode::<portia_core::Mode>(), step.mode);
                rules.entry(*rule).or_default().insert(model.seed);
            }
        }
    }
    assert_eq!(worlds.len(), 24);
    for fold in 0..2 {
        assert_eq!(treatments[fold], treatments[1-fold], "treatment missing from one calibration fold");
        assert_eq!(worlds.iter().filter(|&&seed| (WorldPartition::CalibrationTrain.operational_world_fold(seed) % 2) as usize == fold).count(), 12);
        let counts: BTreeMap<_,_> = histories[fold].iter().map(|(kind, decisions)| (*kind, serde_json::json!({
            "warranted_decisions": decisions.len(),
            "independent_seeds": decisions.iter().map(|(seed, _, _)| seed).collect::<BTreeSet<_>>().len(),
        }))).collect();
        let r6_counts: BTreeMap<_,_> = r6[fold].iter().map(|(locus, decisions)| (locus, serde_json::json!({
            "witness_histories": decisions.len(), "independent_seeds": decisions.iter().map(|(seed, _)| seed).collect::<BTreeSet<_>>().len(),
        }))).collect();
        assert!(r6[fold]["OffDbLinkingWitness/0"].iter().map(|(seed, _)| seed).collect::<BTreeSet<_>>().len() >= 2);
        eprintln!("{}", serde_json::json!({
            "channel": calibration.channel,
            "fold": if fold == 0 { "fit" } else { "guard" },
            "warm_steps": inherited[fold],
            "supervised_steps": supervised[fold],
            "physical_coverage": counts,
            "r6_observed_rows": r6_counts,
        }));
        assert_eq!(histories[fold]["choice"].len(), histories[fold]["external"].len());
        assert!((supervised[fold]*50..=supervised[fold]*67).contains(&(inherited[fold]*100)));
        for (quota, minimum) in [("hold",12), ("sharp",6), ("external",6), ("billing sharp",1), ("storage",1)] {
            assert!(histories[fold][quota].len() >= minimum, "signed bank lost {quota} decisions on fold {fold}");
        }
    }
    for rule in EpistemicRuleTag::ALL {
        if calibration.channel == InteractionChannel::SubagentIpc && rule == EpistemicRuleTag::R0ChitchatAsk {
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
    (train_vocabulary, treatments)
}

/// Count the driver's serialized public cursor at the actual R6 fork. The evidence
/// history excludes ancestry, translation and thermal copies of the same physical decision.
fn r6_observations(
    tree: &portia_nursery::ScenarioBranchTree, node: &portia_nursery::procedural_sql::ScenarioBranchNode, ask: usize,
) -> (&'static str, String) {
    use portia_nursery::procedural_sql::{replay_lineage_on_live_driver, DbProjectionOp, ObservedTurnStep, ReceiptEvidence};
    use portia_sql::session::{parse_sql_tool_response_wire, ParsedSqlToolResponse};
    use portia_sql::SqlScalar;
    let replay = replay_lineage_on_live_driver(tree, node.node_id()).unwrap();
    let prior = &replay.observed_steps[..ask];
    assert!(matches!(prior.last().map(|s| &s.action), Some(ObservedTurnStep::Read { .. })));
    let reads: Vec<_> = prior.iter().filter_map(|s| {
        let ObservedTurnStep::Read { sql } = &s.action else { return None };
        let Ok(ParsedSqlToolResponse::ReadOk { relation, rows_truncated, repeated_unchanged }) =
            parse_sql_tool_response_wire(s.observation.as_deref().unwrap()) else { panic!("missing physical R6 read receipt") };
        Some((sql, relation.rows, rows_truncated, repeated_unchanged))
    }).collect();
    let (_, last, truncated, repeated) = reads.last().unwrap();
    let turn = node.scenario.as_ref().unwrap();
    if turn.resolution == ResolutionLocus::OffDbLinkingWitness && matches!(tree.world.causal_state().unwrap().projection,
        DbProjectionOp::Receiving { evidence: ReceiptEvidence::OffDatabase }) {
        let known = |i| reads.iter().find(|(sql, ..)| **sql == turn.evidence_sql[i]).unwrap().1.as_slice();
        assert!(matches!(known(0), [a,b] if matches!((a.as_slice(),b.as_slice()),
            ([SqlScalar::Int(id_a),SqlScalar::Int(qa)], [SqlScalar::Int(id_b),SqlScalar::Int(qb)]) if id_a != id_b && qa == qb && *qa > 0)));
        assert!(matches!(known(1), [row] if matches!(row.as_slice(),
            [SqlScalar::Int(_), SqlScalar::Null, SqlScalar::Int(q)] if *q > 0)));
        assert!(!truncated && !repeated && last.is_empty(), "receipt map was not observed empty before R6");
    }
    let count = if *repeated { "repeated" } else if *truncated || last.len() > 1 { "many" } else if last.is_empty() { "0" } else { "1" };
    (count, serde_json::to_string(&reads).unwrap())
}

#[test]
#[ignore = "full live SQLite replay and shadow grading of the sealed colleague bank"]
fn signed_operational_banks_preserve_both_fold_distributions_colleague_luna() -> anyhow::Result<()> {
    verify_signed_calibration(InteractionChannel::HumanColleague, "calibration_operational_24w_colleague.json", StoredPromptSurface::Luna)
}

#[test]
#[ignore = "full live SQLite replay and shadow grading of the sealed canonical colleague surface"]
fn signed_operational_banks_preserve_both_fold_distributions_colleague_canonical() -> anyhow::Result<()> {
    verify_signed_calibration(InteractionChannel::HumanColleague, "calibration_operational_24w_colleague.json", StoredPromptSurface::Canonical)
}

#[test]
#[ignore = "full live SQLite replay and shadow grading of the sealed IPC bank"]
fn signed_operational_banks_preserve_both_fold_distributions_subagent() -> anyhow::Result<()> {
    verify_signed_calibration(InteractionChannel::SubagentIpc, "calibration_operational_24w_subagent.json", StoredPromptSurface::Canonical)
}

fn verify_signed_calibration(expected_channel: InteractionChannel, calibration: &str, surface: StoredPromptSurface) -> anyhow::Result<()> {
    use anyhow::Context;
    use sha2::{Digest, Sha256};
    let dir = std::env::var_os("PORTIA_SEALED_NURSERY_BANK_DIR").map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../artifacts/nursery_bank"));
    let path = dir.join(calibration);
    let mut train = crate::load_scenario_bank_json(&path)?;
    train.select_prompt_surface(Some(surface))?;
    assert_eq!(train.channel, expected_channel);
    assert_calibration_distribution(&train);
    let identity = train.content_identity()?;
    crate::verify_scenario_bank_sqlite_h0(&train)
        .with_context(|| format!("verifying all rooms in {calibration} ({})", identity.bank_content_sha256))?;
    let rooms: usize = train.trees.iter().map(|tree| tree.nodes.len()).sum();
    let seeds: BTreeSet<_> = train.trees.iter().map(|tree| tree.world.seed()).collect();
    println!("{}", serde_json::json!({
        "bank": calibration,
        "prompt_surface": surface,
        "bank_content_sha256": identity.bank_content_sha256,
        "file_sha256": format!("{:x}", Sha256::digest(std::fs::read(&path)?)),
        "channel": train.channel,
        "partition": train.partition,
        "independent_worlds": seeds.len(),
        "trees": train.trees.len(),
        "rooms_replayed_and_graded": rooms,
    }));
    Ok(())
}
