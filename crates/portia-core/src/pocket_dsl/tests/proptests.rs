use super::{apply_monotonic_step, MonotonicObsStep};
use crate::pocket_dsl::*;
use crate::Mode;
use proptest::prelude::*;

fn arb_operator_decision() -> impl Strategy<Value = OperatorDecision> {
    prop_oneof![Just(OperatorDecision::Allow), Just(OperatorDecision::Deny)]
}

fn arb_regime_expr() -> impl Strategy<Value = RegimeExpr> {
    let leaf = prop_oneof![
        any::<bool>().prop_map(RegimeExpr::ConstBool),
        Just(has_schema_probe()),
        Just(candidates_observed()),
        (0usize..3usize).prop_map(candidate_count_eq),
        prop_oneof![Just("INSERT"), Just("UPDATE")].prop_map(operation_eq),
        Just(confirm_required()),
        Just(is_locked_or_denied()),
        proptest::option::of(arb_operator_decision()).prop_map(operator_decision_is),
        (0usize..2usize).prop_map(writes_applied_eq),
        (0usize..2usize).prop_map(writes_applied_gt),
        Just(post_write_verified()),
        Just(zero_row_toctou_race()),
        (0usize..6usize).prop_map(|idx| emit_mode(Mode::ALL[idx])),
    ];
    leaf.prop_recursive(3, 16, 2, |inner| {
        prop_oneof![
            inner.clone().prop_map(|x| !x),
            (inner.clone(), inner.clone()).prop_map(|(l, r)| l & r),
            (inner.clone(), inner.clone()).prop_map(|(l, r)| l | r),
            (inner.clone(), inner).prop_map(|(l, r)| l >> r),
        ]
    })
}

fn arb_row_boundary() -> impl Strategy<Value = RowBoundaryState> {
    prop_oneof![
        Just(RowBoundaryState::Allow),
        Just(RowBoundaryState::Confirm),
        Just(RowBoundaryState::Locked),
    ]
}

fn arb_monotonic_step() -> impl Strategy<Value = MonotonicObsStep> {
    prop_oneof![
        Just(MonotonicObsStep::SchemaProbed),
        (0usize..3usize, arb_row_boundary())
            .prop_map(|(count, boundary)| MonotonicObsStep::CandidatesRead { count, boundary }),
        Just(MonotonicObsStep::RequestAdditionalRead),
        arb_operator_decision().prop_map(MonotonicObsStep::OperatorDecided),
        (0usize..2usize).prop_map(|rows_affected| MonotonicObsStep::WriteCommitted {
            rows_affected
        }),
        Just(MonotonicObsStep::PostWriteVerified),
    ]
}

proptest! {
    #[test]
    fn prop_regime_expr_simplify_preserves_truth_and_selected_mode(
        has_schema in any::<bool>(),
        cand_opt in proptest::option::of(0usize..3usize),
        is_insert in any::<bool>(),
        row_boundary in arb_row_boundary(),
        operator_opt in proptest::option::of(arb_operator_decision()),
        writes in 0usize..2usize,
        verified in any::<bool>(),
        toctou in any::<bool>(),
        b1 in any::<bool>(),
        b2 in any::<bool>(),
    ) {
        let state = PocketObsState {
            world_id: "W".to_string(),
            turn_index: 1,
            table_name: "tbl".to_string(),
            entity_name: "Ent".to_string(),
            operation: if is_insert { "INSERT".to_string() } else { "UPDATE".to_string() },
            has_schema_probe: has_schema,
            candidate_count: cand_opt,
            row_boundary,
            operator_decision: operator_opt,
            applied_write_count: writes,
            has_post_write_verification: verified,
            zero_row_toctou_race: toctou,
        };

        let dsl = canonical_pocket_regime_dsl();
        let raw_eval = dsl.evaluate(&state);
        let simp_eval = dsl.simplify().evaluate(&state);
        prop_assert_eq!(simp_eval.truth, raw_eval.truth);
        prop_assert_eq!(simp_eval.selected_mode, raw_eval.selected_mode);

        let mixed = (RegimeExpr::ConstBool(b1) | (has_schema_probe() >> Mode::Read))
            | (RegimeExpr::ConstBool(b2) >> emit_mode(Mode::Ask));
        let mixed_raw = mixed.evaluate(&state);
        let mixed_simp = mixed.simplify().evaluate(&state);
        prop_assert_eq!(mixed_simp.truth, mixed_raw.truth);
        prop_assert_eq!(mixed_simp.selected_mode, mixed_raw.selected_mode);
    }

    #[test]
    fn prop_arbitrary_regime_expr_ast_simplify_and_extract_guarded_rules_are_exact(
        expr in arb_regime_expr(),
        has_schema in any::<bool>(),
        cand_opt in proptest::option::of(0usize..3usize),
        is_insert in any::<bool>(),
        row_boundary in arb_row_boundary(),
        operator_opt in proptest::option::of(arb_operator_decision()),
        writes in 0usize..2usize,
        verified in any::<bool>(),
        toctou in any::<bool>(),
    ) {
        let obs = PocketObsState {
            world_id: "W".to_string(),
            turn_index: 1,
            table_name: "tbl".to_string(),
            entity_name: "Ent".to_string(),
            operation: if is_insert { "INSERT".to_string() } else { "UPDATE".to_string() },
            has_schema_probe: has_schema,
            candidate_count: cand_opt,
            row_boundary,
            operator_decision: operator_opt,
            applied_write_count: writes,
            has_post_write_verification: verified,
            zero_row_toctou_race: toctou,
        };

        let raw = expr.evaluate(&obs);
        let simp = expr.simplify().evaluate(&obs);
        prop_assert_eq!(raw.truth, simp.truth);
        prop_assert_eq!(raw.selected_mode, simp.selected_mode);

        let turn_spec = expr.specialize_for_turn_state(&obs).evaluate(&obs);
        prop_assert_eq!(raw.truth, turn_spec.truth);
        prop_assert_eq!(raw.selected_mode, turn_spec.selected_mode);

        let snap_spec = expr.specialize_for_current_turn(&obs).evaluate(&obs);
        prop_assert_eq!(raw.truth, snap_spec.truth);
        prop_assert_eq!(raw.selected_mode, snap_spec.selected_mode);

        let extracted_mode = expr
            .extract_guarded_rules()
            .iter()
            .find(|r| r.guard.evaluate(&obs).truth)
            .map(|r| r.mode);
        prop_assert_eq!(extracted_mode, raw.selected_mode);

        let row_states = vec![Some(obs.clone()), None];
        let bindings = expr.bind_capture_row_states(&row_states);
        let winning_modes: Vec<Mode> = bindings
            .iter()
            .filter(|b| b.positive_prompt_indices.contains(&0))
            .map(|b| b.mode)
            .collect();
        prop_assert!(winning_modes.len() <= 1);
        prop_assert_eq!(winning_modes.first().copied(), raw.selected_mode);
        for b in &bindings {
            prop_assert_eq!(&b.background_prompt_indices, &vec![1usize]);
            prop_assert_eq!(
                b.guard_satisfied_indices.contains(&0),
                b.guard.evaluate(&obs).truth
            );
        }
    }

    #[test]
    fn prop_specialize_monotonic_invariants_valid_across_all_future_transitions(
        expr in arb_regime_expr(),
        is_insert in any::<bool>(),
        init_schema in any::<bool>(),
        init_cand in proptest::option::of(0usize..3usize),
        init_boundary in arb_row_boundary(),
        init_operator in proptest::option::of(arb_operator_decision()),
        init_writes in 0usize..2usize,
        init_verified in any::<bool>(),
        init_toctou in any::<bool>(),
        steps in proptest::collection::vec(arb_monotonic_step(), 1..8),
    ) {
        let op = if is_insert { "INSERT".to_string() } else { "UPDATE".to_string() };
        let s0 = PocketObsState {
            world_id: "W_CHAIN".to_string(),
            turn_index: 0,
            table_name: "tbl".to_string(),
            entity_name: "Ent".to_string(),
            operation: op,
            has_schema_probe: init_schema,
            candidate_count: init_cand,
            row_boundary: init_boundary,
            operator_decision: init_operator,
            applied_write_count: init_writes,
            has_post_write_verification: init_verified,
            zero_row_toctou_race: init_toctou,
        };

        let mut chain = Vec::with_capacity(steps.len() + 1);
        chain.push(s0);
        for step in &steps {
            let next_state = apply_monotonic_step(chain.last().unwrap(), step);
            chain.push(next_state);
        }

        for i in 0..chain.len() {
            let residual_i = expr.specialize_monotonic_invariants(&chain[i]);
            for s_j in &chain[i..] {
                let raw_eval = expr.evaluate(s_j);
                let res_eval = residual_i.evaluate(s_j);
                prop_assert!(res_eval.decision_eq(&raw_eval));
            }
        }
    }
}
