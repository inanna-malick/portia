//! Unified `RogueliteStressVector` + `ScenarioBranchTree` property tests and `hylo_shrinker`
//! irreducible cliff shrinking over `ProceduralSqlWorld` (`0` parallel SQL runners).

use portia_nursery::procedural_sql::{
    build_eval_tree_from_stress_vector, evaluate_node_submission, reference_submission_from_node,
    replay_lineage_on_live_driver, WorldPartition,
};
use portia_nursery::roguelite_lattice::{
    roguelite_stress_vector_strategy, shrink_stress_vector_to_irreducible_cliff,
    RogueliteDimension, RogueliteStressVector,
};
use proptest::prelude::*;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    #[test]
    fn prop_stress_vector_procedural_sql_branching_tree_replays_and_grades_cleanly(
        stress_vec in roguelite_stress_vector_strategy(),
        domain_idx in 0usize..12usize,
        seed in 1u64..100_000u64,
    ) {
        let mut bounded_vec = stress_vec;
        bounded_vec.row_haystack_size = bounded_vec.row_haystack_size.clamp(4, 80);
        bounded_vec.identifier_swarm_collision = bounded_vec
            .identifier_swarm_collision
            .clamp(1, bounded_vec.row_haystack_size.min(24));
        bounded_vec.column_width_arity = bounded_vec.column_width_arity.clamp(5, 24);
        bounded_vec.schema_graph_topology = bounded_vec.schema_graph_topology.clamp(1, 8);
        bounded_vec.fk_chain_depth = bounded_vec
            .fk_chain_depth
            .clamp(0, bounded_vec.schema_graph_topology);

        let tree = build_eval_tree_from_stress_vector(
            WorldPartition::HeldOutEval,
            domain_idx,
            bounded_vec,
            seed,
            2,
            2,
            8,
            false,
        );
        prop_assert!(!tree.nodes.is_empty());

        for node in &tree.nodes {
            let ref_sub = reference_submission_from_node(node);
            let verdict = evaluate_node_submission(&tree.world, node, ref_sub);
            prop_assert!(
                verdict.is_pass(),
                "reference submission failed on node {} ({:?}): {:?}",
                node.node_id(),
                node.task_kind,
                verdict.failure_reason()
            );
        }

        let leaf_id = tree.nodes.last().unwrap().node_id();
        let receipt = replay_lineage_on_live_driver(&tree, leaf_id)
            .expect("multi-wave live driver replay across stress-vector world");
        prop_assert!(!receipt.observed_steps.is_empty());
    }
}

#[test]
fn hylo_shrinker_isolates_irreducible_multi_axis_cliff_over_procedural_sql_worlds() {
    let mut initial = RogueliteStressVector::sweet_spot_baseline();
    initial.schema_graph_topology = 10;
    initial.column_width_arity = 18;
    initial.row_haystack_size = 90;

    // Simulate a model scaling cliff triggered jointly when `table_count >= 5` AND `columns_per_table >= 12`:
    let receipt = shrink_stress_vector_to_irreducible_cliff(initial, |vec| {
        let tree = build_eval_tree_from_stress_vector(
            WorldPartition::HeldOutEval,
            0,
            *vec,
            0x5A17_C11F,
            1,
            1,
            2,
            false,
        );
        tree.world.spec.table_count >= 5 && tree.world.spec.columns_per_table >= 12
    });

    assert!(receipt
        .implicated_dimensions
        .contains(&RogueliteDimension::SchemaGraphTopology));
    assert!(receipt
        .implicated_dimensions
        .contains(&RogueliteDimension::ColumnWidthArity));
    assert!(
        receipt.contrastive_lower_covers.len() >= 2,
        "expected Hamming-1 passing lower covers on both implicated dimensions: {receipt:?}"
    );
}
