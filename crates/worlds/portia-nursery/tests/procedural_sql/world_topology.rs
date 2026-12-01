use super::*;

#[test]
fn calibration_width_limit_preserves_reachable_ancestors_and_reports_actual_width() {
    use portia_nursery::BranchTreeConfig;
    let full = BranchTreeConfig {
        partition: WorldPartition::CalibrationTrain,
        branch_factor: usize::MAX,
        ..Default::default()
    };
    let all = full.materialize();
    assert!(all.branch_factor > 2);
    for cap in [1, 2] {
        let tree = BranchTreeConfig { branch_factor: cap, ..full }.materialize();
        tree.validate_topology().unwrap();
        assert_eq!(tree.branch_factor, cap);
        let expected: Vec<_> = all.nodes.iter().filter(|node|
            all.lineage_to(node.node_id()).unwrap().iter().all(|ancestor| ancestor.branch_slot() < cap)
        ).map(|node| &node.user_prompt).collect();
        assert_eq!(tree.nodes.iter().map(|node| &node.user_prompt).collect::<Vec<_>>(), expected);
    }
}

#[test]
fn forest_topology_is_checked_on_load_and_on_lineage_traversal() {
    let mut forest = shared_eval_portfolio()[0].clone();
    forest.nodes.truncate(3);
    for (index, node) in forest.nodes.iter_mut().enumerate() {
        node.coord.node_id = index;
        node.coord.depth = usize::from(index == 2);
        node.coord.parent_node_id = (index == 2).then_some(1);
    }
    let load = |tree: &ScenarioBranchTree| serde_json::from_value::<ScenarioBranchTree>(serde_json::to_value(tree).unwrap());
    assert!(load(&forest).unwrap().validate_topology().is_ok());
    assert_eq!(forest.lineage_to(2).unwrap(), vec![&forest.nodes[1], &forest.nodes[2]]);
    assert!(forest.lineage_to(forest.nodes.len()).is_err());
    let mut shallow = forest.clone();
    shallow.max_depth = 1;
    assert!(load(&shallow).unwrap_err().to_string().contains("exclusive max_depth"));
    assert!(shallow.lineage_to(2).is_err());
    for (id, parent, depth) in [
        (0, None, 0), (1, Some(1), 1), (1, Some(2), 1), (1, Some(99), 1),
        (1, None, 1), (1, Some(0), 0), (1, Some(0), 2),
    ] {
        let mut broken = forest.clone();
        broken.nodes[1].coord = BranchNodeCoord {
            node_id: id, parent_node_id: parent, depth, ..broken.nodes[1].coord
        };
        assert!(broken.validate_topology().is_err());
        assert!(load(&broken).is_err());
        assert!(broken.lineage_to(2).is_err());
    }
}
