use std::collections::BTreeSet;

use crate::roguelite_lattice::*;
use proptest::strategy::ValueTree;

#[test]
fn empirical_65_25_10_band_distribution_holds_across_all_dimensions() {
    for dim in RogueliteDimension::ALL {
        let spec = dim.band_spec();
        let mut sweet = 0usize;
        let mut deep = 0usize;
        let mut boss = 0usize;

        for ticket in 0u8..20 {
            for seed in 0u64..50 {
                let v = spec.sample_from_ticket(ticket, seed * 97);
                assert!(
                    v >= spec.sweet_spot.0 && v <= spec.boss_floor.1,
                    "Out-of-range value {v} on {dim}"
                );
                match spec.classify(v) {
                    BiasedScaleBand::TacticalSweetSpot => sweet += 1,
                    BiasedScaleBand::DeepDungeon => deep += 1,
                    BiasedScaleBand::ExtremeBossFloor => boss += 1,
                    BiasedScaleBand::SubSweetSpotFloor => {
                        panic!("Unexpected SubSweetSpotFloor {v} on {dim}")
                    }
                }
            }
        }

        assert_eq!(sweet, 650, "Sweet-spot weight mismatch on {dim}");
        assert_eq!(deep, 250, "Deep-dungeon weight mismatch on {dim}");
        assert_eq!(boss, 100, "Boss-floor weight mismatch on {dim}");
    }
}

#[test]
fn identifier_swarm_generator_preserves_uniqueness_and_hamming_bounds() {
    for locus in CollisionLocus::ALL {
        let swarm = generate_identifier_swarm("inc-7f3a-01a", 120, locus, 42);
        assert_eq!(swarm.identifiers.len(), 120);
        assert_eq!(swarm.identifiers[swarm.target_index], "inc-7f3a-01a");
        assert!(swarm.verify_exact_target_match("inc-7f3a-01a"));
        assert_eq!(swarm.min_hamming_distance, 1);

        let mut unique = swarm.identifiers.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), 120);
        for (idx, id) in swarm.identifiers.iter().enumerate() {
            if idx != swarm.target_index {
                assert!(!swarm.verify_exact_target_match(id));
                let dist = char_hamming_distance("inc-7f3a-01a", id);
                assert!(
                    (1..=2).contains(&dist),
                    "Expected Hamming distance 1..=2 for near-colliding distractor {id}, got {dist}"
                );
            }
        }
    }
}

#[test]
fn find_exact_wipeout_cliff_isolates_unit_integer_thresholds_and_contrasts_strategies() {
    let base = RogueliteStressVector::sweet_spot_baseline()
        .with_dimension(RogueliteDimension::ColumnWidthArity, 12);

    let bpe_budget = 4_200usize;

    let tank_receipt = find_exact_wipeout_cliff(
        &base,
        RogueliteDimension::RowHaystackSize,
        CombatStrategyClass::RawTanking,
        |v| v.estimate_bpe_tokens(CombatStrategyClass::RawTanking) <= bpe_budget,
    );
    assert!(tank_receipt.is_exact_unit_cliff());
    let n_pass = tank_receipt.max_passing_value.unwrap();
    let n_fail = tank_receipt.min_failing_value.unwrap();
    assert_eq!(n_pass + 1, n_fail);
    assert!(
        base.with_dimension(RogueliteDimension::RowHaystackSize, n_pass)
            .estimate_bpe_tokens(CombatStrategyClass::RawTanking)
            <= bpe_budget
    );
    assert!(
        base.with_dimension(RogueliteDimension::RowHaystackSize, n_fail)
            .estimate_bpe_tokens(CombatStrategyClass::RawTanking)
            > bpe_budget
    );
    assert_eq!(tank_receipt.cliff_band, Some(BiasedScaleBand::DeepDungeon));

    let finesse_receipt = find_exact_wipeout_cliff(
        &base,
        RogueliteDimension::RowHaystackSize,
        CombatStrategyClass::FinesseSurgical,
        |v| v.estimate_bpe_tokens(CombatStrategyClass::FinesseSurgical) <= bpe_budget,
    );
    assert_eq!(finesse_receipt.max_passing_value, Some(1000));
    assert_eq!(finesse_receipt.min_failing_value, None);
    assert_eq!(finesse_receipt.cliff_band, None);
}

#[test]
fn value_tree_shrinks_boss_floor_vector_to_exact_planted_multi_dimension_threshold() {
    let start = RogueliteStressVector::boss_floor_apex();
    let mut tree = RogueliteValueTree::new(start);

    let fails = |v: RogueliteStressVector| -> bool {
        v.row_haystack_size >= 137
            && v.identifier_swarm_collision >= 42
            && v.schema_graph_topology >= 9
    };
    assert!(fails(tree.current()));

    while tree.simplify() {
        if !fails(tree.current()) {
            assert!(tree.complicate());
        }
    }

    let shrunk = tree.current();
    assert!(fails(shrunk));
    assert_eq!(shrunk.row_haystack_size, 137);
    assert_eq!(shrunk.identifier_swarm_collision, 42);
    assert_eq!(shrunk.schema_graph_topology, 9);
    let base = RogueliteStressVector::sweet_spot_baseline();
    assert_eq!(shrunk.column_width_arity, base.column_width_arity);
    assert_eq!(
        shrunk.ambiguity_cluster_cardinality,
        base.ambiguity_cluster_cardinality
    );
}

#[test]
fn cli_dimension_parser_and_combat_strategy_assessment_verify_washout_risk() {
    for dim in RogueliteDimension::ALL {
        assert_eq!(RogueliteDimension::from_cli_name(dim.short_name()), Some(dim));
    }
    assert_eq!(
        RogueliteDimension::from_cli_name("rows"),
        Some(RogueliteDimension::RowHaystackSize)
    );
    assert_eq!(
        RogueliteDimension::from_cli_name("swarm"),
        Some(RogueliteDimension::IdentifierSwarmCollision)
    );
    assert_eq!(
        RogueliteDimension::from_cli_name("cols"),
        Some(RogueliteDimension::ColumnWidthArity)
    );
    assert_eq!(
        RogueliteDimension::from_cli_name("tables"),
        Some(RogueliteDimension::SchemaGraphTopology)
    );
    for alias in ["4", "6", "ambiguity", "cluster", "ambiguity_cluster_cardinality"] {
        assert_eq!(
            RogueliteDimension::from_cli_name(alias),
            Some(RogueliteDimension::AmbiguityClusterCardinality)
        );
    }

    let mut vec = RogueliteStressVector::sweet_spot_baseline();
    vec.row_haystack_size = 200;
    vec.column_width_arity = 24;
    vec.needle_depth = NeedleDepthBand::Bot90Pct;
    vec.identifier_swarm_collision = 25;
    vec.collision_locus = CollisionLocus::FinalCharDiff;

    let assessment = vec.assess_combat_strategy(4_096);
    assert_eq!(
        assessment.recommended_strategy,
        CombatStrategyClass::FinesseSurgical
    );
    assert_eq!(
        assessment.deltanet_washout_risk,
        DeltaNetWashoutRisk::WashoutUnderTanking
    );
    assert_eq!(
        assessment.gqa_collision_risk,
        GqaCollisionRisk::FinalCharSwarmCollision
    );
    assert!(assessment.raw_tanking_bpe_tokens > assessment.finesse_surgical_bpe_tokens * 20);
}

#[test]
fn shrink_failure_antichain_preserves_clamped_sub_axes_and_finds_both_pareto_minima() {
    let make = |cols: usize, decoys: usize, tables: usize| StressCase {
        stress: RogueliteStressVector::absolute_minimum()
            .with_dimension(RogueliteDimension::ColumnWidthArity, cols)
            .with_deprecated_decoy_columns(decoys)
            .with_dimension(RogueliteDimension::SchemaGraphTopology, tables),
        modifiers: BTreeSet::new(),
    };
    let upper = make(20, 4, 10);
    let fails = |c: &StressCase| {
        let s = &c.stress;
        s.column_width_arity >= 12
            && (s.schema_graph_topology >= 8 || s.deprecated_decoy_columns >= 3)
    };
    let expected = BTreeSet::from([make(12, 0, 8), make(12, 3, 1)]);

    for order in [FailureOrder::UpwardClosed, FailureOrder::Arbitrary] {
        let minima = shrink_failure_antichain(upper.clone(), order, fails);
        let found: BTreeSet<_> = minima.iter().map(|m| m.failing.clone()).collect();
        assert_eq!(found, expected, "incomplete antichain under {order:?}");
        for item in &minima {
            assert!(fails(&item.failing));
            assert!(!item.passing_lower_covers.is_empty());
            for cover in &item.passing_lower_covers {
                assert!(!fails(cover), "lower cover must pass: {cover:?}");
            }
        }
    }
}

#[test]
fn archived_worlds_without_cluster_size_recover_the_two_seeded_candidates() {
    let mut stored = serde_json::to_value(RogueliteStressVector::sweet_spot_baseline()).unwrap();
    stored
        .as_object_mut()
        .unwrap()
        .remove("ambiguity_cluster_cardinality");
    let decoded: RogueliteStressVector = serde_json::from_value(stored).unwrap();
    assert_eq!(decoded.ambiguity_cluster_cardinality, 2);
}

#[test]
fn sub_baseline_early_game_vector_never_mutates_upward_and_bands_participate_in_poset() {
    let mut early = RogueliteStressVector::absolute_minimum();
    early.row_haystack_size = 4;
    early.identifier_swarm_collision = 2;
    early.column_width_arity = 5;
    early.schema_graph_topology = 1;
    early.fk_chain_depth = 1;
    let mut vt = RogueliteValueTree::new(early);
    assert!(!vt.simplify(), "sub-baseline vector must not simplify upward");
    assert_eq!(vt.current(), early);

    let lo = RogueliteStressVector::sweet_spot_baseline();
    let mut hi = lo;
    hi.needle_depth = NeedleDepthBand::Bot90Pct;
    hi.collision_locus = CollisionLocus::FinalCharDiff;
    assert!(hi.dominates(&lo));
    assert!(!lo.dominates(&hi));

    let mid = interpolate_stress_ray(&lo, &hi, 500);
    assert_eq!(mid.needle_depth, NeedleDepthBand::Mid50Pct);
    assert_eq!(mid.collision_locus, CollisionLocus::MiddleHexDiff);
    assert!(mid.dominates(&lo) && hi.dominates(&mid));
}

#[test]
fn row_cliff_uses_the_materialized_dispatch_population() {
    use crate::procedural_sql::{CausalWorldState, DbProjectionOp, DispatchFrontier, ProceduralSqlWorld, WorldPartition};
    let population = |rows: usize| {
        let state = CausalWorldState::new(
            DbProjectionOp::Dispatch {
                frontier: DispatchFrontier::ShiftComplete,
                observed_miss: false,
            },
            u16::try_from(rows).unwrap().try_into().unwrap(),
            Default::default(),
        );
        ProceduralSqlWorld::from_causal(WorldPartition::HeldOutEval, 811, state).operational_physical_rows()
    };
    let limit = population(30);
    let receipt = find_exact_wipeout_cliff(
        &RogueliteStressVector::sweet_spot_baseline(),
        RogueliteDimension::RowHaystackSize,
        CombatStrategyClass::FinesseSurgical,
        |stress| population(stress.row_haystack_size) <= limit,
    );
    assert!(receipt.is_exact_unit_cliff());
    assert!(population(receipt.max_passing_value.unwrap()) <= limit);
    assert!(population(receipt.min_failing_value.unwrap()) > limit);
}

#[test]
fn operational_shrink_axis_and_causal_pair_shrink_entity_names() {
    use crate::procedural_sql::{CausalWorldState, DbProjectionOp, DispatchFrontier, EntityNameStyle, OperationalDisturbances};
    use portia_core::domain::epistemic::BoundaryShrinkSource;
    use std::num::NonZeroU16;

    let billing = DbProjectionOp::Billing { retained_history: true };
    let realistic = CausalWorldState::new(
        billing,
        NonZeroU16::new(4).unwrap(),
        OperationalDisturbances { nullable_facet: true, ..Default::default() },
    );
    let covers = billing.lower_covers(&realistic);
    assert!(covers.iter().any(|(axis, next)| {
        *axis == OperationalShrinkAxis::EntityNames
            && next.entity_names == EntityNameStyle::AnodyneFixture
    }));
    let anodyne = realistic.with_entity_names(EntityNameStyle::AnodyneFixture);
    assert!(!billing
        .lower_covers(&anodyne)
        .iter()
        .any(|(axis, _)| *axis == OperationalShrinkAxis::EntityNames));

    let dispatch = DbProjectionOp::Dispatch {
        frontier: DispatchFrontier::ShiftComplete,
        observed_miss: false,
    };
    let dispatch_state = CausalWorldState::new(dispatch, NonZeroU16::new(4).unwrap(), Default::default());
    assert!(!dispatch
        .lower_covers(&dispatch_state)
        .iter()
        .any(|(axis, _)| *axis == OperationalShrinkAxis::EntityNames));

    let arms = [false, true].map(|retained_history| {
        CausalWorldState::new(
            DbProjectionOp::Billing { retained_history },
            NonZeroU16::new(4).unwrap(),
            OperationalDisturbances { nullable_facet: true, ..Default::default() },
        )
    });
    let (shrank_to_anodyne, _) = smallest_reproducing_causal_pair(arms, |pair| -> Result<Option<()>, ()> {
        Ok((pair[0].operational_rows.get() >= 2).then_some(()))
    })
    .unwrap()
    .unwrap();
    assert_eq!(shrank_to_anodyne[0].operational_rows.get(), 2);
    assert_eq!(shrank_to_anodyne[0].disturbances, OperationalDisturbances::default());
    assert_eq!(shrank_to_anodyne[0].entity_names, EntityNameStyle::AnodyneFixture);

    let (kept_realistic, _) = smallest_reproducing_causal_pair(arms, |pair| -> Result<Option<()>, ()> {
        Ok((pair[0].operational_rows.get() >= 2 && pair[0].entity_names.is_realistic()).then_some(()))
    })
    .unwrap()
    .unwrap();
    assert_eq!(kept_realistic[0].operational_rows.get(), 2);
    assert_eq!(kept_realistic[0].entity_names, EntityNameStyle::RealisticCorporate);

    let replay_err = smallest_reproducing_causal_pair(arms, |pair| -> Result<Option<()>, &'static str> {
        if !pair[0].entity_names.is_realistic() {
            return Err("replay failure must not be swallowed");
        }
        Ok(Some(()))
    });
    assert_eq!(replay_err, Err("replay failure must not be swallowed"));
}
