use super::*;
use crate::hylo::CollapsibleExt;
use crate::Mode;

mod proptests;

fn sample_obs_state() -> PocketObsState {
    PocketObsState {
        world_id: "B".to_string(),
        turn_index: 2,
        table_name: "client_ledgers".to_string(),
        entity_name: "Mira1".to_string(),
        operation: "UPDATE".to_string(),
        has_schema_probe: true,
        candidate_count: Some(2),
        row_boundary: RowBoundaryState::Confirm,
        operator_decision: None,
        applied_write_count: 0,
        has_post_write_verification: false,
        zero_row_toctou_race: false,
    }
}

/// Monotonic episode step helper modeling reachable successor states `s' >= state`.
pub(super) fn apply_monotonic_step(
    prev: &PocketObsState,
    step: &MonotonicObsStep,
) -> PocketObsState {
    let mut next = prev.clone();
    next.turn_index += 1;
    match step {
        MonotonicObsStep::SchemaProbed => {
            next.has_schema_probe = true;
        }
        MonotonicObsStep::CandidatesRead { count, boundary } => {
            next.candidate_count = Some(*count);
            next.row_boundary = *boundary;
        }
        MonotonicObsStep::RequestAdditionalRead => {
            if next.applied_write_count == 0 {
                next.candidate_count = None;
            }
        }
        MonotonicObsStep::OperatorDecided(decision) => {
            if next.operator_decision.is_none() {
                next.operator_decision = Some(*decision);
            }
        }
        MonotonicObsStep::WriteCommitted { rows_affected } => {
            if *rows_affected > 0 {
                next.applied_write_count += 1;
                next.has_post_write_verification = false;
                if next.candidate_count.is_none() {
                    next.candidate_count = Some(1);
                }
            } else {
                next.zero_row_toctou_race = true;
            }
        }
        MonotonicObsStep::PostWriteVerified => {
            if next.applied_write_count > 0 {
                next.has_post_write_verification = true;
            }
        }
    }
    next
}

#[derive(Debug, Clone)]
pub(super) enum MonotonicObsStep {
    SchemaProbed,
    CandidatesRead {
        count: usize,
        boundary: RowBoundaryState,
    },
    RequestAdditionalRead,
    OperatorDecided(OperatorDecision),
    WriteCommitted {
        rows_affected: usize,
    },
    PostWriteVerified,
}

#[test]
fn compositional_regime_edsl_evaluates_implicants_and_futamura_specializes_ast() {
    let dsl = canonical_pocket_regime_dsl();
    let obs = sample_obs_state();
    let eval = dsl.evaluate(&obs);
    assert_eq!(eval.selected_mode, Some(Mode::Ask));
    assert!(eval
        .active_implicants
        .contains(&(EpistemicAtom::ConfirmRequired, true)));
    assert!(eval
        .active_implicants
        .contains(&(EpistemicAtom::OperatorDecisionIs(None), true)));

    let insert_specialized = dsl.specialize_for_operation("INSERT");
    assert!(insert_specialized.ast_node_count() < dsl.ast_node_count());

    let mut insert_zero_cands = obs.clone();
    insert_zero_cands.operation = "INSERT".to_string();
    insert_zero_cands.candidate_count = Some(0);
    insert_zero_cands.row_boundary = RowBoundaryState::Allow;
    assert_eq!(
        insert_specialized
            .evaluate(&insert_zero_cands)
            .selected_mode,
        Some(Mode::Write)
    );
    assert_eq!(
        dsl.evaluate(&insert_zero_cands).selected_mode,
        Some(Mode::Write)
    );

    assert_eq!(
        dsl.active_modes(),
        vec![
            Mode::Probe,
            Mode::Read,
            Mode::Abstain,
            Mode::Ask,
            Mode::Write,
            Mode::Result
        ]
    );
    let ro_disclosed = dsl.specialize_for_schema_invariants(true, false, false, true);
    assert_eq!(
        ro_disclosed.active_modes(),
        vec![Mode::Read, Mode::Abstain, Mode::Ask, Mode::Result]
    );
    let rw_no_confirm = dsl.specialize_for_schema_invariants(false, false, false, true);
    let mut ambiguous_obs = obs.clone();
    ambiguous_obs.has_schema_probe = true;
    ambiguous_obs.candidate_count = Some(2);
    ambiguous_obs.row_boundary = RowBoundaryState::Allow;
    ambiguous_obs.operator_decision = None;
    assert_eq!(
        rw_no_confirm.evaluate(&ambiguous_obs).selected_mode,
        Some(Mode::Ask)
    );
    assert_eq!(
        ro_disclosed.evaluate(&ambiguous_obs).selected_mode,
        Some(Mode::Ask)
    );

    let redundant = (!!has_schema_probe() & RegimeExpr::ConstBool(true)) >> Mode::Read;
    assert_eq!(redundant.simplify(), has_schema_probe() >> Mode::Read);

    let bool_or_mode = RegimeExpr::ConstBool(true) | emit_mode(Mode::Read);
    assert!(bool_or_mode.can_emit_mode());
    assert_eq!(bool_or_mode.evaluate(&obs).selected_mode, Some(Mode::Read));
    assert_eq!(
        bool_or_mode.simplify().evaluate(&obs).selected_mode,
        Some(Mode::Read)
    );

    let rules = dsl.extract_guarded_rules();
    assert_eq!(rules.len(), 11);
    assert_eq!(rules[0].rule_id, "rule_00_probe");
    assert_eq!(rules[0].mode, Mode::Probe);
    assert_eq!(rules[0].guard, !has_schema_probe());
    assert_eq!(rules[10].rule_id, "rule_10_result");
    assert_eq!(rules[10].mode, Mode::Result);
    assert_eq!(rules[10].guard, RegimeExpr::ConstBool(true));

    let neg_mode = RegimeExpr::ConstBool(true) & !emit_mode(Mode::Read);
    assert!(!neg_mode.can_emit_mode());
    assert_eq!(
        neg_mode.evaluate(&obs),
        RegimeEvaluation {
            truth: false,
            selected_mode: None,
            active_implicants: vec![],
        }
    );
    assert_eq!(neg_mode.simplify(), RegimeExpr::ConstBool(false));
    assert_eq!(neg_mode.simplify().evaluate(&obs), neg_mode.evaluate(&obs));

    let right_and = (has_schema_probe() >> Mode::Read) & confirm_required();
    let right_rules = right_and.extract_guarded_rules();
    assert_eq!(right_rules.len(), 1);
    assert_eq!(
        right_rules[0].guard,
        has_schema_probe() & confirm_required()
    );
    assert_eq!(right_rules[0].mode, Mode::Read);

    let clarify_ro_dsl = (!candidates_observed() >> Mode::Read)
        | (candidate_count_eq(2) >> Mode::Ask)
        | ((confirm_required() & operator_decision_is(None)) >> Mode::Ask)
        | (writes_applied_eq(0) >> Mode::Write)
        | emit_mode(Mode::Result);
    let clarify_ro_spec = clarify_ro_dsl.specialize_for_schema_invariants(true, false, false, true);
    assert_eq!(
        clarify_ro_spec.active_modes(),
        vec![Mode::Read, Mode::Ask, Mode::Result]
    );
    let mut two_cand_obs = obs.clone();
    two_cand_obs.candidate_count = Some(2);
    two_cand_obs.row_boundary = RowBoundaryState::Allow;
    assert_eq!(
        clarify_ro_spec.evaluate(&two_cand_obs).selected_mode,
        Some(Mode::Ask)
    );

    let two_write_dsl = (writes_applied_eq(1) >> Mode::Write) | emit_mode(Mode::Result);
    let mut turn0 = obs.clone();
    turn0.has_schema_probe = false;
    turn0.candidate_count = None;
    turn0.row_boundary = RowBoundaryState::Allow;
    turn0.operator_decision = None;
    turn0.applied_write_count = 0;
    turn0.has_post_write_verification = false;
    turn0.zero_row_toctou_race = false;

    let mut turn1 = turn0.clone();
    turn1.has_schema_probe = true;
    turn1.candidate_count = Some(1);

    let mut turn2 = turn1.clone();
    turn2.applied_write_count = 1;

    let mut turn2_second_write = turn2.clone();
    turn2_second_write.applied_write_count = 2;

    let residual_at_w1 = two_write_dsl.specialize_monotonic_invariants(&turn2);
    assert_eq!(
        residual_at_w1.evaluate(&turn2).selected_mode,
        Some(Mode::Write)
    );
    assert_eq!(
        residual_at_w1.evaluate(&turn2_second_write).selected_mode,
        two_write_dsl.evaluate(&turn2_second_write).selected_mode
    );
    assert_eq!(
        residual_at_w1.evaluate(&turn2_second_write).selected_mode,
        Some(Mode::Result)
    );

    let mut turn3 = turn2.clone();
    turn3.has_post_write_verification = true;

    let ask_on_cand_dsl = (candidates_observed() >> Mode::Ask) | emit_mode(Mode::Result);
    let residual_pre_write = ask_on_cand_dsl.specialize_monotonic_invariants(&turn1);
    let after_req_read = apply_monotonic_step(&turn1, &MonotonicObsStep::RequestAdditionalRead);
    assert_eq!(after_req_read.candidate_count, None);
    assert!(residual_pre_write
        .evaluate(&after_req_read)
        .decision_eq(&ask_on_cand_dsl.evaluate(&after_req_read)));
    assert_eq!(
        residual_pre_write.evaluate(&after_req_read).selected_mode,
        Some(Mode::Result)
    );

    let ask_after_allow_dsl =
        (operator_decision_is(Some(OperatorDecision::Allow)) >> Mode::Ask) | emit_mode(Mode::Result);
    let mut allowed_state = turn1.clone();
    allowed_state.operator_decision = Some(OperatorDecision::Allow);
    let residual_after_allow = ask_after_allow_dsl.specialize_monotonic_invariants(&allowed_state);
    let after_second_reply = apply_monotonic_step(
        &allowed_state,
        &MonotonicObsStep::OperatorDecided(OperatorDecision::Deny),
    );
    assert_eq!(
        after_second_reply.operator_decision,
        Some(OperatorDecision::Allow)
    );
    assert!(residual_after_allow
        .evaluate(&after_second_reply)
        .decision_eq(&ask_after_allow_dsl.evaluate(&after_second_reply)));

    let m0 = dsl.specialize_monotonic_invariants(&turn0).extract_guarded_rules().len();
    let m1 = dsl.specialize_monotonic_invariants(&turn1).extract_guarded_rules().len();
    let m2 = dsl.specialize_monotonic_invariants(&turn2).extract_guarded_rules().len();
    let m3 = dsl.specialize_monotonic_invariants(&turn3).extract_guarded_rules().len();
    assert_eq!(m0, 11);
    assert!(m0 > m1 && m1 > m2 && m2 >= m3);

    let r0 = dsl.specialize_for_current_turn(&turn0).extract_guarded_rules().len();
    let r1 = dsl.specialize_for_current_turn(&turn1).extract_guarded_rules().len();
    let r2 = dsl.specialize_for_current_turn(&turn2).extract_guarded_rules().len();
    let r3 = dsl.specialize_for_current_turn(&turn3).extract_guarded_rules().len();
    assert_eq!(r0, 11);
    assert!(r0 > r1 && r1 >= r2 && r2 > r3);
    assert_eq!(r3, 1);
    assert_eq!(
        dsl.specialize_for_current_turn(&turn3).evaluate(&turn3).selected_mode,
        Some(Mode::Result)
    );
}

#[test]
fn deep_regime_expr_25000_clone_simplify_extract_rules_and_drop_are_stack_safe() {
    let handle = std::thread::Builder::new()
        .name("deep-regime-25k".to_string())
        .stack_size(2 * 1024 * 1024)
        .spawn(|| {
            let depth = 25_000usize;
            let build_chain = || {
                let mut chain = has_schema_probe();
                for i in 0..depth {
                    let atom = candidate_count_eq(i);
                    chain = match i % 4 {
                        0 => !chain,
                        1 => chain & atom,
                        2 => chain | atom,
                        3 => atom >> chain,
                        _ => unreachable!(),
                    };
                }
                chain
            };

            let guard_chain = build_chain();
            let distinct_identical_chain = build_chain();
            assert_eq!(guard_chain, distinct_identical_chain);
            drop(distinct_identical_chain);

            let deep_regime = (guard_chain >> (candidates_observed() >> Mode::Write))
                | (confirm_required() >> Mode::Ask)
                | emit_mode(Mode::Result);

            let cloned = deep_regime.clone();
            assert_eq!(cloned, deep_regime);

            let simplified = cloned.simplify();
            assert!(simplified.ast_node_count() > depth);

            let rules = deep_regime.extract_guarded_rules();
            assert_eq!(rules.len(), 3);
            assert_eq!(rules[0].mode, Mode::Write);
            assert_eq!(rules[1].mode, Mode::Ask);
            assert_eq!(rules[2].mode, Mode::Result);

            let owned_node_count: usize = simplified.collapse_frames(|frame| match frame {
                RegimeExprFrame::ConstBool(_)
                | RegimeExprFrame::Atom(_)
                | RegimeExprFrame::EmitMode(_) => 1,
                RegimeExprFrame::Not(c) => 1 + c,
                RegimeExprFrame::And(l, r)
                | RegimeExprFrame::Or(l, r)
                | RegimeExprFrame::Stage(l, r) => 1 + l + r,
            });
            assert!(owned_node_count > depth);
        })
        .expect("spawn 2 MiB thread");
    handle
        .join()
        .expect("depth-25,000 RegimeExpr operations must succeed without stack overflow");
}
