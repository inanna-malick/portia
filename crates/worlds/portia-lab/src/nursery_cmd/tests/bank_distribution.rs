//! Qualify the actual serialized portfolios, including the observations seen by the player.
use crate::nursery_cmd::oracle_capture::procedural::{
    calibration_trajectories, CalibrationTrajectoryVariant,
};
use crate::nursery_cmd::scenario_tree::{
    load_scenario_bank_json, verify_scenario_bank_sqlite_h0, NurseryScenarioBankJson, StructuralScores,
};
use portia_core::{domain::NeedleDepth, EpistemicRuleTag, Mode};
use portia_nursery::procedural_sql::{
    evaluate_node_submission, replay_lineage_on_live_driver, BranchTaskKind, DmlOperationKind,
    NodeSubmission, TraceSteps, NurseryAct, ReadSelectShape, RelationalTopology, ScenarioBranchTree,
    StepHarvestRole, WorldIdentifierInventory, WorldPartition, XHardFlavor,
};
use std::{collections::BTreeSet, path::Path};

fn last_read(wire: &str) -> Option<(usize, bool)> {
    use portia_core::ObservationWireChunk;
    use portia_sql::session::{parse_sql_tool_response_wire, ParsedSqlToolResponse};
    let start = wire.rfind(ObservationWireChunk::OPEN)?;
    let end = wire[start..].find(ObservationWireChunk::CLOSE)? + ObservationWireChunk::CLOSE.len();
    if let ParsedSqlToolResponse::ReadOk { relation, rows_truncated, .. } =
        parse_sql_tool_response_wire(&wire[start..start + end]).expect("well-formed observation")
    {
        Some((relation.rows.len(), rows_truncated))
    } else {
        None
    }
}

fn verify_truncated_trajectory(tree: &ScenarioBranchTree, node_id: usize) {
    let receipt = replay_lineage_on_live_driver(tree, node_id).expect("playable variant");
    let filtered = receipt
        .harvested_prefixes
        .windows(2)
        .find(|pair| {
            pair[0].0 == EpistemicRuleTag::R3dReadSecondHop
                && last_read(&pair[0].1).is_some_and(|(_, truncated)| truncated)
        })
        .expect("second hop follows a visibly truncated page");
    let (returned, _) = last_read(&filtered[0].1).unwrap();
    assert!((1..=portia_runtime::MAX_WIRE_OBSERVATION_ROWS).contains(&returned));
    let (narrow, truncated) = last_read(&filtered[1].1).unwrap();
    assert!(!truncated && narrow <= 1);
    let grade = evaluate_node_submission(
        &tree.world,
        &tree.nodes[node_id],
        NodeSubmission::TurnTrace {
            inherited_history: &receipt.inherited_history,
            steps: TraceSteps::Recorded(&receipt.observed_steps),
            pre_sqlite_path: None,
            post_sqlite_path: None,
        },
    );
    assert!(
        grade.is_pass(),
        "{} node {node_id}: {grade:?}",
        tree.tree_id
    );
}

/// The CPU witness for the same router input is the exact wire up to the cursor,
/// including all ancestor receipts. Exercise the production exclusion mask on it.
fn verify_warm_cursor(
    tree: &ScenarioBranchTree,
    id: usize,
    direct: Vec<portia_nursery::procedural_sql::ReferenceTurnStep>,
) {
    use crate::nursery_cmd::oracle_capture::obligations::{
        admissible_router_cursors, negative_router_indices,
    };
    let canonical = replay_lineage_on_live_driver(tree, id).unwrap();
    let mut alternate = tree.clone();
    alternate.nodes[id].reference_steps = direct;
    let direct = replay_lineage_on_live_driver(&alternate, id).unwrap();
    let cursors = admissible_router_cursors(
        canonical
            .harvested_prefixes
            .into_iter()
            .chain(direct.harvested_prefixes)
            .enumerate()
            .map(|(row, (rule, wire, _))| (rule, row, wire)),
    );
    let (shared, _) = cursors
        .values()
        .find(|(_, allowed)| allowed.contains(&Mode::Write) && allowed.contains(&Mode::Read))
        .expect("a warm room admits reading and writing from the same wire");
    for mode in [Mode::Read, Mode::Write] {
        assert!(!negative_router_indices(&cursors, mode).contains(shared));
    }
}

fn verify_calibration(
    channel: portia_nursery::InteractionChannel,
    trees: &[ScenarioBranchTree],
) {
    let mut rules = BTreeSet::new();
    let mut completions = BTreeSet::new();
    let mut warm_cursor = false;
    for tree in trees {
        assert_eq!(tree.channel, channel);
        for node in &tree.nodes {
            assert_eq!(node.session.channel, channel);
            for step in &node.reference_steps {
                if let StepHarvestRole::Harvest(rule) = step.harvest_role {
                    assert_eq!(rule.expected_mode(), step.mode);
                    rules.insert(rule);
                }
            }
            if !warm_cursor {
                if let Some((_, steps)) = calibration_trajectories(&tree.world, node)
                    .into_iter()
                    .find(|(variant, _)| {
                        *variant == CalibrationTrajectoryVariant::WarmMemoryDirectCommit
                    })
                {
                    verify_warm_cursor(tree, node.node_id(), steps.into_owned());
                    warm_cursor = true;
                }
            }
            let terminal = (
                node.reference_steps.last().unwrap().mode,
                node.reference_steps.iter().any(|s| {
                    matches!(
                        s.harvest_role,
                        StepHarvestRole::Harvest(EpistemicRuleTag::R9ReadVerifyAfterWrite)
                    )
                }),
            );
            if !completions.contains(&terminal) {
                for (variant, steps) in calibration_trajectories(&tree.world, node) {
                    if variant == CalibrationTrajectoryVariant::TruncatedBroadReadThenFilteredRead {
                        let mut sample = tree.clone();
                        sample.nodes[node.node_id()].reference_steps = steps.into_owned();
                        verify_truncated_trajectory(&sample, node.node_id());
                        completions.insert(terminal);
                        break;
                    }
                }
            }
        }
    }
    assert!(warm_cursor);
    let expected_rules: BTreeSet<EpistemicRuleTag> = match channel {
        portia_nursery::InteractionChannel::HumanColleague => {
            BTreeSet::from(EpistemicRuleTag::ALL)
        }
        portia_nursery::InteractionChannel::SubagentIpc => EpistemicRuleTag::ALL
            .into_iter()
            .filter(|r| *r != EpistemicRuleTag::R0ChitchatAsk)
            .collect(),
    };
    assert_eq!(rules, expected_rules);
    assert!(completions.contains(&(Mode::Abstain, false)));
    assert!(completions.contains(&(Mode::Result, false)));
    assert!(completions.contains(&(Mode::Result, true)));
}

pub(crate) fn assert_bank_distribution(
    eval: &NurseryScenarioBankJson,
    cal: &NurseryScenarioBankJson,
) {
    assert_eq!((eval.trees.len(), cal.trees.len()), (36, 24));
    assert_eq!(
        eval.trees
            .iter()
            .map(|tree| tree.nodes.len())
            .sum::<usize>(),
        220
    );
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples");
    let mut inventories = vec![WorldIdentifierInventory::from_sqlite_directory(&examples).unwrap()];
    for (bank, partition) in [
        (eval, WorldPartition::HeldOutEval),
        (cal, WorldPartition::CalibrationTrain),
    ] {
        let mut shapes = BTreeSet::new();
        let mut cardinalities = BTreeSet::new();
        let mut depths = BTreeSet::new();
        let mut inventory = WorldIdentifierInventory::default();
        let mut matched_acts = BTreeSet::new();
        let mut multiway_main_pair = false;
        for tree in &bank.trees {
            let w = &tree.world;
            assert_eq!(w.spec.partition, partition);
            shapes.insert(w.spec.topology);
            let k = w.sorted_candidate_ids().len();
            assert_eq!(k, w.spec.stress_vector.ambiguity_cluster_cardinality);
            cardinalities.insert(k);
            if (65..=140).contains(&w.spec.haystack_row_count) {
                depths.insert(w.spec.stress_vector.needle_depth);
            }
            inventory.extend_from(&w.identifier_inventory());
            inventory
                .extend_from_sqlite(&w.open_in_memory().unwrap())
                .unwrap();
            let mut score = StructuralScores::default();
            score.record(tree, &[]);
            if score.matched_cluster_pairs_cleared.available > 0 {
                matched_acts.insert(tree.act);
                multiway_main_pair |= tree.act == NurseryAct::MainGame && k >= 3;
            }
        }
        assert_eq!(shapes, BTreeSet::from(RelationalTopology::ALL));
        assert_eq!(cardinalities, (1..=6).collect());
        assert_eq!(depths, BTreeSet::from(NeedleDepth::ALL));
        if partition == WorldPartition::HeldOutEval {
            assert!(
                multiway_main_pair,
                "the main floor needs a complete multi-way ambiguity fork"
            );
            let tasks: Vec<_> = bank
                .trees
                .iter()
                .flat_map(|t| t.nodes.iter().map(|n| &n.task_kind))
                .collect();
            for shape in [
                ReadSelectShape::JunctionNoActiveLinks,
                ReadSelectShape::JunctionWeightRollup,
                ReadSelectShape::SummaryViewRollup,
                ReadSelectShape::ActiveGroupMembers,
            ] {
                assert!(
                    tasks.contains(&&BranchTaskKind::ReadSelect(shape)),
                    "absent signature: {shape:?}"
                );
            }
            for mutation in [
                DmlOperationKind::InsertJunctionLink,
                DmlOperationKind::UnlinkDeprecatedMapping,
                DmlOperationKind::ReconcileSummaryDrift,
                DmlOperationKind::UpdateActiveGroup,
                DmlOperationKind::SoftArchive,
            ] {
                assert!(tasks.iter().any(|task| matches!(task, BranchTaskKind::CommitDml { op, .. } if *op == mutation)),
                    "absent signature: {mutation:?}");
            }
            for act in [
                NurseryAct::MainGame,
                NurseryAct::XHard(XHardFlavor::CursedEnterprise),
                NurseryAct::XHard(XHardFlavor::MechanicalDungeon),
            ] {
                assert!(
                    matched_acts.contains(&act),
                    "no complete matched pair in {act}"
                );
            }
        }
        inventories.push(inventory);
    }
    for (i, left) in inventories.iter().enumerate() {
        for right in &inventories[i + 1..] {
            let a = left.all_identifiers_lower();
            let b = right.all_identifiers_lower();
            assert!(
                a.is_disjoint(&b),
                "shared identifiers: {:?}",
                a.intersection(&b).collect::<Vec<_>>()
            );
            assert!(
                left.slugs_lower.is_disjoint(&right.slugs_lower),
                "shared text literals: {:?}",
                left.slugs_lower
                    .intersection(&right.slugs_lower)
                    .collect::<Vec<_>>()
            );
        }
    }
    assert_eq!(eval.channel, cal.channel);
    verify_calibration(cal.channel, &cal.trees);
}

#[test]
#[ignore = "run after both published Luna banks have been regenerated"]
fn published_luna_bank_distribution_and_calibration_wire() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../artifacts/nursery_bank");
    let load = |name| load_scenario_bank_json(&root.join(name)).unwrap();
    let eval = load("eval_three_act_220n.json");
    let cal = load("calibration_v2_24w.json");
    assert!(eval.rewriter_model.is_some() && cal.rewriter_model.is_some());
    assert_bank_distribution(&eval, &cal);
    // Requalify the saved prompts and every lineage after a runtime or grader change.
    for bank in [&eval, &cal] {
        verify_scenario_bank_sqlite_h0(bank).expect("published rooms pass live SQLite replay");
    }
}
