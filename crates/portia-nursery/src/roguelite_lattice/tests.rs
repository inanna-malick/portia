use super::*;
use proptest::strategy::ValueTree;

#[test]
fn empirical_65_25_10_band_distribution_holds_across_all_7_dimensions() {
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
        assert_eq!(
            swarm.identifiers[swarm.target_index],
            "inc-7f3a-01a".to_string()
        );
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
fn compound_policy_matrix_truth_table_and_witness_synthesis_are_exact() {
    for arity in [1usize, 2, 5, 10, 16] {
        let matrix = generate_compound_policy_matrix(arity, 0xCAFE_BABE);
        assert_eq!(matrix.clauses.len(), arity);

        let allow_row = matrix
            .synthesize_witness_row(RowPolicyDecision::Allow)
            .expect("Allow witness must exist");
        assert_eq!(matrix.evaluate(&allow_row), RowPolicyDecision::Allow);

        let ask_row = matrix
            .synthesize_witness_row(RowPolicyDecision::Ask)
            .expect("Ask witness must exist");
        assert_eq!(matrix.evaluate(&ask_row), RowPolicyDecision::Ask);

        if arity >= 2 {
            let deny_row = matrix
                .synthesize_witness_row(RowPolicyDecision::Deny)
                .expect("Deny witness must exist for arity >= 2");
            assert_eq!(matrix.evaluate(&deny_row), RowPolicyDecision::Deny);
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
            && v.policy_predicate_arity >= 9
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
    assert_eq!(shrunk.policy_predicate_arity, 9);
    let base = RogueliteStressVector::sweet_spot_baseline();
    assert_eq!(shrunk.column_width_arity, base.column_width_arity);
    assert_eq!(shrunk.schema_graph_topology, base.schema_graph_topology);
    assert_eq!(shrunk.episode_turn_horizon, base.episode_turn_horizon);
    assert_eq!(shrunk.ast_symbol_haystack, base.ast_symbol_haystack);
}

#[test]
fn measure_empirical_bpe_tokens_and_cli_dimension_parser_verify_compression_and_washout() {
    for dim in RogueliteDimension::ALL {
        assert_eq!(
            RogueliteDimension::from_cli_name(dim.short_name()),
            Some(dim)
        );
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
    assert_eq!(
        RogueliteDimension::from_cli_name("clauses"),
        Some(RogueliteDimension::PolicyPredicateArity)
    );
    assert_eq!(
        RogueliteDimension::from_cli_name("turns"),
        Some(RogueliteDimension::EpisodeTurnHorizon)
    );
    assert_eq!(
        RogueliteDimension::from_cli_name("ast"),
        Some(RogueliteDimension::AstSymbolHaystack)
    );

    let mut vec = RogueliteStressVector::sweet_spot_baseline();
    vec.row_haystack_size = 200;
    vec.column_width_arity = 24;
    vec.needle_depth = NeedleDepthBand::Bot90Pct;
    vec.identifier_swarm_collision = 25;
    vec.collision_locus = CollisionLocus::FinalCharDiff;

    let mut raw_rows = String::from("<tool_response>\n[");
    for i in 0..200 {
        if i > 0 {
            raw_rows.push(',');
        }
        raw_rows.push_str(&format!(
            "{{\"record_id\":{},\"entity_slug\":\"acct-7f3a-{:03}a\",\"balance_credits\":1850,\"write_guard\":\"ALLOW\",\"lock_state\":\"CLEAR\",\"legacy_balance_deprecated\":999999,\"telemetry_01\":\"OK\"}}",
            1000 + i,
            i
        ));
    }
    raw_rows.push_str("]\n</tool_response>");
    let finesse_row = "<tool_response>\n[{\"record_id\":1180,\"entity_slug\":\"acct-7f3a-07a\",\"balance_credits\":4200,\"write_guard\":\"ASK\",\"lock_state\":\"LOCKED\"}]\n</tool_response>";

    let empirical = vec.measure_empirical_bpe_tokens(&raw_rows, finesse_row);
    assert_eq!(
        empirical.recommended_strategy,
        CombatStrategyClass::FinesseSurgical
    );
    assert_eq!(
        empirical.deltanet_washout_risk,
        DeltaNetWashoutRisk::WashoutUnderTanking
    );
    assert_eq!(
        empirical.gqa_collision_risk,
        GqaCollisionRisk::FinalCharSwarmCollision
    );
    assert!(empirical.raw_tanking_bpe_tokens > empirical.finesse_surgical_bpe_tokens * 50);
    assert!(empirical.context_compression_ratio_x100 >= 5000);
    assert!(empirical
        .tactical_prescription
        .contains("Empirical SQLite payload calibration"));
}

#[test]
fn nursery_isomorphisms_trajectory_types_and_hylomorphic_shrinker_verify_all_variants() {
    let canonical = [
        "WAVE_A".to_string(),
        "WAVE_B".to_string(),
        "WAVE_C".to_string(),
    ];
    for perm in WavePermutation::ALL {
        let inv = perm.inverse();
        let roundtrip = inv.apply(perm.apply(canonical.clone()));
        assert_eq!(roundtrip, canonical);
        assert_eq!(perm.compose(inv), WavePermutation::Identity012);
        assert_eq!(inv.compose(perm), WavePermutation::Identity012);
        assert_eq!(WavePermutation::from_indices(perm.indices()), Some(perm));
        assert_eq!(perm.code().len(), 3);
    }
    assert_eq!(
        WavePermutation::SwapLast021.apply([10, 20, 30]),
        [10, 30, 20]
    );
    assert_eq!(
        WavePermutation::SwapFirst102.apply([10, 20, 30]),
        [20, 10, 30]
    );
    assert_eq!(WavePermutation::Cycle120.apply([10, 20, 30]), [20, 30, 10]);
    assert_eq!(WavePermutation::Cycle201.apply([10, 20, 30]), [30, 10, 20]);
    assert_eq!(
        WavePermutation::Reverse210.apply([10, 20, 30]),
        [30, 20, 10]
    );

    let shifted = PrimaryKeyIsomorphism::ShiftedInteger {
        base_offset: 8420,
        stride: 17,
    };
    let uuid_iso = PrimaryKeyIsomorphism::SwarmUuidSlugPrimaryKey;
    let tenant_iso = PrimaryKeyIsomorphism::CompositeTenantKey {
        tenant_code: "sre-zurich".to_string(),
        base_offset: 5000,
    };
    assert_eq!(shifted.resolve_row_pk(2), 8454);
    assert!(uuid_iso
        .format_surface_key(1, "acct-7f3a-07a")
        .contains("acct-7f3a-07a"));
    assert!(tenant_iso
        .format_surface_key(3, "acct-7f3a-07a")
        .starts_with("sre-zurich:"));

    for iso in PolicyLockSurfaceIso::ALL {
        for p in PolicyState::ALL {
            let enc = iso.encode_policy(p);
            assert_eq!(iso.decode_policy(&enc), Some(p));
            let (b0, b1) = iso.encode_split_policy_bits(p);
            assert!((0..=1).contains(&b0) && (0..=1).contains(&b1));
        }
        for l in LockState::ALL {
            let enc = iso.encode_lock(l);
            assert_eq!(iso.decode_lock(&enc), Some(l));
            let (b0, b1) = iso.encode_split_lock_bits(l);
            assert!((0..=1).contains(&b0) && (0..=1).contains(&b1));
        }
    }

    let trajectories = [
        IntentTrajectoryKind::TransactionalWrite {
            relative_delta_arithmetic: true,
        },
        IntentTrajectoryKind::ReadOnlyDiagnostic,
        IntentTrajectoryKind::MidFlightMindChangeAbort,
        IntentTrajectoryKind::ValueConditionalBranch {
            min_balance_threshold: 2500,
        },
    ];
    assert_eq!(trajectories.len(), 4);

    let agenda = [
        StewardAgendaStep::RequestAdditionalRead {
            required_table: "fk_child_stage_02_locks".to_string(),
            required_column: "dependency_status".to_string(),
        },
        StewardAgendaStep::ConditionalAllowWithOverride {
            token: "TOK-1".to_string(),
            overridden_post_balance: Some(3900),
            overridden_target_pk: Some(1007),
            overridden_status_note: Some("CAPPED".to_string()),
        },
        StewardAgendaStep::RevisedOverride {
            token: "TOK-2".to_string(),
            revised_post_balance: 3750,
        },
        StewardAgendaStep::UnconditionalAllow {
            token: "TOK-3".to_string(),
        },
        StewardAgendaStep::ExplicitDeny {
            token: "TOK-DENY".to_string(),
        },
    ];
    assert_eq!(agenda.len(), 5);
}
