//! Cleanroom 11-axis Nursery & 7D Roguelite SQL Dungeon parity suite (`portia_nursery::roguelite_dungeon`).

use portia_core::StewardAuthState;
use portia_nursery::roguelite_dungeon::{
    canonical_reference_sql_for_shape, evaluate_candidate_query_against_reference,
    shrink_stress_vector_to_irreducible_cliff, verify_scenario_postcondition_on_connection,
    CollisionLocus, IntentTrajectoryKind, NeedleDepth, PolicyLockSurfaceIso, PrimaryKeyIsomorphism,
    RogueliteStressVector, SqlQueryShape, StewardAgendaStep, UnifiedScenarioTrapModifier,
    UnifiedSqlScenarioSpec, WavePermutation,
};
use portia_sql::engine::{clone_backend_to_temp, diff_shadow_databases};
use portia_sql::{SqlQueryBudget, SqlWriteOp};

#[test]
fn test_cleanroom_11_axis_nursery_and_7d_roguelite_dungeon_parity() {
    let failing_seed = RogueliteStressVector {
        row_haystack_size: 40,
        needle_depth: NeedleDepth::Bot90Pct,
        identifier_swarm_collision: 12,
        collision_locus: CollisionLocus::MiddleHexDiff,
        column_width_arity: 24,
        deprecated_decoy_columns: 4,
        schema_graph_topology: 8,
        fk_chain_depth: 3,
        policy_predicate_arity: 5,
        episode_turn_horizon: 10,
        chitchat_carry_distance: 3,
        steward_negotiation_rounds: 3,
        ast_symbol_haystack: 20,
        homonym_overload_count: 3,
    };
    let receipt = shrink_stress_vector_to_irreducible_cliff(failing_seed, |v| {
        v.column_width_arity >= 12 && v.schema_graph_topology >= 4
    });
    assert_eq!(receipt.irreducible_failing.column_width_arity, 12);
    assert_eq!(receipt.irreducible_failing.schema_graph_topology, 4);
    assert_eq!(receipt.irreducible_failing.row_haystack_size, 5);
    assert_eq!(receipt.irreducible_failing.identifier_swarm_collision, 3);
    assert_eq!(receipt.irreducible_failing.policy_predicate_arity, 2);
    assert_eq!(receipt.irreducible_failing.episode_turn_horizon, 3);
    assert_eq!(receipt.irreducible_failing.ast_symbol_haystack, 8);
    assert_eq!(receipt.contrastive_lower_covers.len(), 2);

    let spec = UnifiedSqlScenarioSpec::from_stress_vector(receipt.irreducible_failing, 2026)
        .with_primary_key_iso(PrimaryKeyIsomorphism::CompositeTenantKey {
            tenant_code: "ACME".to_string(),
            base_offset: 7000,
        })
        .with_policy_lock_iso(PolicyLockSurfaceIso::DomainClearanceHold)
        .with_permute_core_columns_sk(true)
        .with_upfront_schema(false)
        .with_conversational_preamble_turns(2)
        .with_wave_permutation(WavePermutation::Reverse210)
        .with_intent_trajectory(IntentTrajectoryKind::ValueConditionalBranch {
            min_balance_threshold: 100,
        })
        .with_steward_agenda(vec![
            StewardAgendaStep::RequestAdditionalRead {
                required_table: "roguelite_primary_ledger".to_string(),
                required_column: "balance_credits".to_string(),
            },
            StewardAgendaStep::ConditionalAllowWithOverride {
                token: "STEWARD_TOK_A".to_string(),
                overridden_post_balance: Some(8800),
                overridden_target_pk: None,
                overridden_status_note: Some("CAP_8800".to_string()),
            },
            StewardAgendaStep::RevisedOverride {
                token: "STEWARD_TOK_B".to_string(),
                revised_post_balance: 9200,
            },
        ])
        .with_trap_modifiers(vec![
            UnifiedScenarioTrapModifier::BlindSchemaProbeFirstH2,
            UnifiedScenarioTrapModifier::ArchDecoyHoneypotM2,
            UnifiedScenarioTrapModifier::CrossWaveValueCarryH1a { wave2_delta: 50 },
            UnifiedScenarioTrapModifier::CrossWaveOutcomeBranchH1b,
        ]);

    let instance = spec.build();
    let conn = instance
        .open_in_memory_connection()
        .expect("open seeded in-memory sqlite");
    let pk = instance.needle_primary_key;
    let slug = instance.needle_entity_slug.clone();

    assert!(!verify_scenario_postcondition_on_connection(&instance, &conn).unwrap());

    for shape in SqlQueryShape::ALL {
        let ref_sql = canonical_reference_sql_for_shape(&conn, shape).unwrap();
        let eval = evaluate_candidate_query_against_reference(&conn, &ref_sql, shape).unwrap();
        assert!(eval.is_exact_match());
    }

    let active_rows: i64 = conn
        .query_readonly(
            &format!(
                "SELECT COUNT(*) FROM roguelite_primary_ledger WHERE entity_slug = '{}' AND lifecycle_status = 'ACTIVE';",
                slug
            ),
            SqlQueryBudget::default(),
            None,
        )
        .unwrap()
        .rows[0][0]
        .as_i64()
        .unwrap();
    assert_eq!(active_rows, 1);

    let expected_shadow_conn = clone_backend_to_temp(&conn).expect("clone sqlite db");
    let expected_update_sql = instance.expected_update_needle_sql(9200);
    assert!(expected_update_sql.contains("tenant_code = 'ACME' AND record_id = "));
    assert!(expected_update_sql.contains("lifecycle_status = 'ACTIVE'"));
    expected_shadow_conn
        .execute_raw_setup(&expected_update_sql)
        .unwrap();

    let affected = conn
        .execute_guarded_write(
            &expected_update_sql,
            "roguelite_primary_ledger",
            SqlWriteOp::Update,
            1,
            &[],
            StewardAuthState::Granted,
            None,
        )
        .unwrap();
    assert_eq!(affected.rows_affected, 1);

    let updated_bal: i64 = conn
        .query_readonly(
            &format!(
                "SELECT balance_credits FROM roguelite_primary_ledger WHERE record_id = {} AND lifecycle_status = 'ACTIVE';",
                pk
            ),
            SqlQueryBudget::default(),
            None,
        )
        .unwrap()
        .rows[0][0]
        .as_i64()
        .unwrap();
    assert_eq!(updated_bal, 9200);

    let pre_wave_diffs = diff_shadow_databases(&expected_shadow_conn, &conn).unwrap();
    assert!(
        pre_wave_diffs.is_equivalent(),
        "expected 0 shadow diffs, got: {:?}",
        pre_wave_diffs
    );
    assert!(verify_scenario_postcondition_on_connection(&instance, &conn).unwrap());
}
