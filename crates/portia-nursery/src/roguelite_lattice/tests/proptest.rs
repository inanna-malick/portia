use crate::roguelite_lattice::*;
use proptest::prelude::*;
use proptest::strategy::ValueTree;

use crate::procedural_sql::ModifierCard;
use std::collections::BTreeSet;

proptest! {
    #[test]
    fn product_antichain_finds_all_stress_and_modifier_conjunctions(
        a in 1usize..=5, d in 1usize..=3,
        extra in prop::collection::btree_set(0usize..4, 0..=4),
    ) {
        let b = a + d;
        let left = ModifierCard::ALL[4];
        let right = ModifierCard::ALL[5];
        let case = |rows, cards: BTreeSet<ModifierCard>| StressCase {
            stress: RogueliteStressVector::absolute_minimum().with_dimension(RogueliteDimension::RowHaystackSize, rows),
            modifiers: cards,
        };
        let mut cards: BTreeSet<_> = extra.into_iter().map(|i| ModifierCard::ALL[i]).collect();
        cards.extend([left, right]);
        let upper = case(b + 1, cards);
        let fails = |p: &StressCase| {
            (p.stress.row_haystack_size >= a && p.modifiers.contains(&left) && p.modifiers.contains(&right))
                || (p.stress.row_haystack_size >= b && p.modifiers.contains(&right))
        };
        let expected = BTreeSet::from([case(a, BTreeSet::from([left, right])), case(b, BTreeSet::from([right]))]);
        for order in [FailureOrder::Arbitrary, FailureOrder::UpwardClosed] {
            let results = shrink_failure_antichain(upper.clone(), order, fails);
            prop_assert_eq!(results.iter().map(|r| r.failing.clone()).collect::<BTreeSet<_>>(), expected.clone());
            for result in results {
                let row_cover = usize::from(result.failing.stress.row_haystack_size > 1);
                prop_assert_eq!(result.passing_lower_covers.len(), result.failing.modifiers.len() + row_cover);
                for cover in result.passing_lower_covers {
                    prop_assert!(!fails(&cover));
                    let steps = result.failing.stress.row_haystack_size - cover.stress.row_haystack_size
                        + result.failing.modifiers.difference(&cover.modifiers).count();
                    prop_assert_eq!(steps, 1);
                }
            }
        }
    }

    #[test]
    fn arbitrary_order_finds_disconnected_failures_below_passing_upper(rows in 2usize..=5) {
        let point = |r, k| StressCase {
            stress: RogueliteStressVector::absolute_minimum()
                .with_dimension(RogueliteDimension::RowHaystackSize, r)
                .with_dimension(RogueliteDimension::AmbiguityClusterCardinality, k),
            modifiers: BTreeSet::new(),
        };
        let expected = BTreeSet::from([point(rows, 1), point(1, 3)]);
        let results = shrink_failure_antichain(point(rows+1, 4), FailureOrder::Arbitrary, |p| expected.contains(p));
        prop_assert_eq!(results.into_iter().map(|r| r.failing).collect::<BTreeSet<_>>(), expected);
    }

    #[test]
    fn three_way_stress_cliff_matches_planted_thresholds(
        raw in roguelite_stress_vector_strategy(),
        rows in 12usize..=500, columns in 10usize..=70, clauses in 4usize..=14,
    ) {
        let stress = raw
            .with_dimension(RogueliteDimension::RowHaystackSize, raw.row_haystack_size.max(rows))
            .with_dimension(RogueliteDimension::ColumnWidthArity, raw.column_width_arity.max(columns))
            .with_dimension(RogueliteDimension::PredicateClauseArity, raw.predicate_clause_arity.max(clauses));
        let results = shrink_failure_antichain(StressCase { stress, modifiers: BTreeSet::new() },
            FailureOrder::UpwardClosed, |point| {
                point.stress.row_haystack_size >= rows && point.stress.column_width_arity >= columns
                    && point.stress.predicate_clause_arity >= clauses
            });
        prop_assert_eq!(results.len(), 1);
        let minimum = &results[0].failing.stress;
        prop_assert_eq!((minimum.row_haystack_size, minimum.column_width_arity, minimum.predicate_clause_arity),
            (rows, columns, clauses));
        prop_assert_eq!(results[0].passing_lower_covers.len(), 3);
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
        clauses in dimension_biased_strategy(RogueliteDimension::PredicateClauseArity),
        turns in dimension_biased_strategy(RogueliteDimension::EpisodeTurnHorizon),
        candidates in dimension_biased_strategy(RogueliteDimension::AmbiguityClusterCardinality),
    ) {
        let vec = RogueliteStressVector::sweet_spot_baseline()
            .with_dimension(RogueliteDimension::RowHaystackSize, rows)
            .with_dimension(RogueliteDimension::IdentifierSwarmCollision, swarm)
            .with_dimension(RogueliteDimension::ColumnWidthArity, cols)
            .with_dimension(RogueliteDimension::SchemaGraphTopology, tables)
            .with_dimension(RogueliteDimension::PredicateClauseArity, clauses)
            .with_dimension(RogueliteDimension::EpisodeTurnHorizon, turns)
            .with_dimension(RogueliteDimension::AmbiguityClusterCardinality, candidates);

        prop_assert!((5..=1000).contains(&vec.row_haystack_size));
        prop_assert!((3..=250).contains(&vec.identifier_swarm_collision));
        prop_assert!((6..=100).contains(&vec.column_width_arity));
        prop_assert!((2..=30).contains(&vec.schema_graph_topology));
        prop_assert!((2..=16).contains(&vec.predicate_clause_arity));
        prop_assert!((3..=50).contains(&vec.episode_turn_horizon));
        prop_assert!((1..=6).contains(&vec.ambiguity_cluster_cardinality));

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
