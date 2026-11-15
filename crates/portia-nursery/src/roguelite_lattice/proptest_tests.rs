use super::proptest_support::*;
use super::*;
use proptest::prelude::*;
use proptest::strategy::ValueTree;

#[test]
fn shrinker_isolates_non_rectangular_interaction_frontier() {
    let start = RogueliteStressVector::boss_floor_apex();
    let receipt = shrink_stress_vector_to_irreducible_cliff(start, |v| {
        v.row_haystack_size >= 142 && v.column_width_arity >= 33 && v.episode_turn_horizon >= 19
    });
    assert_eq!(receipt.irreducible_failing.row_haystack_size, 142);
    assert_eq!(receipt.irreducible_failing.column_width_arity, 33);
    assert_eq!(receipt.irreducible_failing.episode_turn_horizon, 19);
    assert_eq!(
        receipt.implicated_dimensions,
        vec![
            RogueliteDimension::RowHaystackSize,
            RogueliteDimension::ColumnWidthArity,
            RogueliteDimension::EpisodeTurnHorizon,
        ]
    );
    assert_eq!(receipt.contrastive_lower_covers.len(), 3);
    for cover in &receipt.contrastive_lower_covers {
        assert_eq!(cover.passing_value + 1, cover.failing_value);
        assert_eq!(cover.failing_upper_cover, receipt.irreducible_failing);
    }

    let mut non_rect_start = RogueliteStressVector::sweet_spot_baseline();
    non_rect_start.row_haystack_size = 20;
    non_rect_start.column_width_arity = 20;
    non_rect_start.schema_graph_topology = 10;
    let non_rect_receipt = shrink_stress_vector_to_irreducible_cliff(non_rect_start, |v| {
        v.row_haystack_size >= 7
            && v.column_width_arity >= 8
            && if v.schema_graph_topology >= 5 {
                v.row_haystack_size + v.column_width_arity >= 32
            } else {
                v.row_haystack_size + v.column_width_arity >= 15
            }
    });
    assert_eq!(non_rect_receipt.irreducible_failing.row_haystack_size, 7);
    assert_eq!(non_rect_receipt.irreducible_failing.column_width_arity, 8);
    assert_eq!(
        non_rect_receipt.irreducible_failing.schema_graph_topology,
        2
    );
    assert_eq!(non_rect_receipt.contrastive_lower_covers.len(), 2);
    for dim in RogueliteDimension::ALL {
        let val = non_rect_receipt.irreducible_failing.get_dimension(dim);
        let floor_val = RogueliteStressVector::sweet_spot_baseline().get_dimension(dim);
        if val > floor_val {
            assert!(non_rect_receipt
                .contrastive_lower_covers
                .iter()
                .any(|c| c.dimension == dim && c.passing_value == val - 1));
        }
    }
}

proptest! {
    #[test]
    fn prop_shrink_stress_vector_to_irreducible_cliff_isolates_exact_planted_3way_interaction(
        raw_vec in roguelite_stress_vector_strategy(),
        t_rows in 12usize..=500,
        t_cols in 10usize..=70,
        t_clauses in 4usize..=14,
    ) {
        let mut planted = RogueliteStressVector::sweet_spot_baseline();
        planted.row_haystack_size = t_rows;
        planted.column_width_arity = t_cols;
        planted.policy_predicate_arity = t_clauses;

        let start = raw_vec.join(&planted);
        let is_failing = |v: &RogueliteStressVector| -> bool {
            v.row_haystack_size >= t_rows
                && v.column_width_arity >= t_cols
                && v.policy_predicate_arity >= t_clauses
        };
        prop_assert!(is_failing(&start));

        let receipt = shrink_stress_vector_to_irreducible_cliff(start, is_failing);
        prop_assert!(is_failing(&receipt.irreducible_failing));
        prop_assert_eq!(receipt.irreducible_failing.row_haystack_size, t_rows);
        prop_assert_eq!(receipt.irreducible_failing.column_width_arity, t_cols);
        prop_assert_eq!(receipt.irreducible_failing.policy_predicate_arity, t_clauses);
        prop_assert_eq!(receipt.contrastive_lower_covers.len(), 3);
        for cover in &receipt.contrastive_lower_covers {
            prop_assert!(!is_failing(&cover.passing_lower_cover));
            prop_assert!(is_failing(&cover.failing_upper_cover));
            prop_assert_eq!(cover.passing_value + 1, cover.failing_value);
        }
    }

    #[test]
    fn prop_find_exact_wipeout_cliff_pinpoints_any_planted_threshold(
        dim_idx in 0usize..NUM_ROGUELITE_DIMENSIONS,
        planted_frac in 0u64..1000,
    ) {
        let dim = RogueliteDimension::ALL[dim_idx];
        let spec = dim.band_spec();
        let span = (spec.boss_floor.1 - spec.sweet_spot.0) as u64;
        let threshold = spec.sweet_spot.0 + ((planted_frac * span) / 1000) as usize;
        let threshold = threshold.clamp(spec.sweet_spot.0 + 1, spec.boss_floor.1);

        let base = RogueliteStressVector::sweet_spot_baseline();
        let receipt = find_exact_wipeout_cliff(
            &base,
            dim,
            CombatStrategyClass::RawTanking,
            |v| v.get_dimension(dim) < threshold,
        );

        prop_assert!(receipt.is_exact_unit_cliff());
        prop_assert_eq!(receipt.max_passing_value, Some(threshold - 1));
        prop_assert_eq!(receipt.min_failing_value, Some(threshold));
    }

    #[test]
    fn prop_roguelite_value_tree_shrinks_arbitrary_planted_pair_to_exact_coordinate(
        raw_vec in roguelite_stress_vector_strategy(),
        t_rows in 10usize..=600,
        t_swarm in 8usize..=180,
    ) {
        let mut planted = RogueliteStressVector::sweet_spot_baseline();
        planted.row_haystack_size = t_rows;
        planted.identifier_swarm_collision = t_swarm;

        let start = raw_vec.join(&planted);
        let mut tree = RogueliteValueTree::new(start);
        let fails = |v: RogueliteStressVector| -> bool {
            v.row_haystack_size >= t_rows && v.identifier_swarm_collision >= t_swarm
        };
        prop_assert!(fails(tree.current()));

        while tree.simplify() {
            if !fails(tree.current()) {
                prop_assert!(tree.complicate());
            }
        }

        let minimal = tree.current();
        prop_assert!(fails(minimal));
        prop_assert_eq!(minimal.row_haystack_size, t_rows);
        prop_assert_eq!(minimal.identifier_swarm_collision, t_swarm);
    }

    #[test]
    fn prop_multi_axis_ray_wipeout_cliff_isolates_exact_permille_boundary(
        threshold_permille in 1usize..=999,
    ) {
        let start = RogueliteStressVector::sweet_spot_baseline();
        let target = RogueliteStressVector::boss_floor_apex();
        let threshold_rows = interpolate_stress_ray(&start, &target, threshold_permille).row_haystack_size;
        prop_assume!(threshold_rows > start.row_haystack_size);

        let receipt = find_multi_axis_ray_wipeout_cliff(
            &start,
            &target,
            |v| v.row_haystack_size < threshold_rows,
        );
        let p_pass = receipt.max_passing_permille.unwrap();
        let p_fail = receipt.min_failing_permille.unwrap();
        prop_assert_eq!(p_pass + 1, p_fail);
        prop_assert!(receipt.max_passing_vector.unwrap().row_haystack_size < threshold_rows);
        prop_assert!(receipt.min_failing_vector.unwrap().row_haystack_size >= threshold_rows);
    }

    #[test]
    fn prop_dimension_biased_strategy_respects_bounds_and_combat_strategy_compresses_boss_floors(
        rows in dimension_biased_strategy(RogueliteDimension::RowHaystackSize),
        swarm in dimension_biased_strategy(RogueliteDimension::IdentifierSwarmCollision),
        cols in dimension_biased_strategy(RogueliteDimension::ColumnWidthArity),
        tables in dimension_biased_strategy(RogueliteDimension::SchemaGraphTopology),
        clauses in dimension_biased_strategy(RogueliteDimension::PolicyPredicateArity),
        turns in dimension_biased_strategy(RogueliteDimension::EpisodeTurnHorizon),
        ast_syms in dimension_biased_strategy(RogueliteDimension::AstSymbolHaystack),
    ) {
        let vec = RogueliteStressVector::sweet_spot_baseline()
            .with_dimension(RogueliteDimension::RowHaystackSize, rows)
            .with_dimension(RogueliteDimension::IdentifierSwarmCollision, swarm)
            .with_dimension(RogueliteDimension::ColumnWidthArity, cols)
            .with_dimension(RogueliteDimension::SchemaGraphTopology, tables)
            .with_dimension(RogueliteDimension::PolicyPredicateArity, clauses)
            .with_dimension(RogueliteDimension::EpisodeTurnHorizon, turns)
            .with_dimension(RogueliteDimension::AstSymbolHaystack, ast_syms);

        prop_assert!((5..=1000).contains(&vec.row_haystack_size));
        prop_assert!((3..=250).contains(&vec.identifier_swarm_collision));
        prop_assert!((6..=100).contains(&vec.column_width_arity));
        prop_assert!((2..=30).contains(&vec.schema_graph_topology));
        prop_assert!((2..=16).contains(&vec.policy_predicate_arity));
        prop_assert!((3..=50).contains(&vec.episode_turn_horizon));
        prop_assert!((8..=300).contains(&vec.ast_symbol_haystack));

        let boss = RogueliteStressVector::boss_floor_apex();
        let assessment = boss.assess_combat_strategy(4_096);
        prop_assert_eq!(assessment.recommended_strategy, CombatStrategyClass::FinesseSurgical);
        prop_assert_eq!(
            assessment.deltanet_washout_risk,
            DeltaNetWashoutRisk::WashoutUnderTanking
        );
        prop_assert_eq!(
            assessment.gqa_collision_risk,
            GqaCollisionRisk::FinalCharSwarmCollision
        );
        prop_assert!(assessment.raw_tanking_bpe_tokens > assessment.finesse_surgical_bpe_tokens * 10);
    }
}
