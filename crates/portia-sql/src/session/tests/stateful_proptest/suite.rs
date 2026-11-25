#![allow(unused_imports)]
use super::shadow_model::{arb_driver_test_op, DriverTestOp, WriteDecisionSpec};
use super::step_exec::execute_and_verify_op_sequence;
use proptest::prelude::*;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn prop_stateful_sqlite_daily_driver_and_shadow_epistemic_model_commute(
        ops in proptest::collection::vec(arb_driver_test_op(), 1..=32),
    ) {
        execute_and_verify_op_sequence(&ops)?;
    }

    #[test]
    fn prop_revise_keeps_write_open_while_veto_seals_write_ask_result_until_new_task(
        prefix in proptest::collection::vec(arb_driver_test_op(), 0..=8),
        middle in proptest::collection::vec(arb_driver_test_op(), 0..=6),
        suffix in proptest::collection::vec(arb_driver_test_op(), 0..=8),
    ) {
        let confirm_2 = portia_core::SessionWritePolicy::ConfirmWrites {
            max_write_rows: std::num::NonZeroUsize::new(2).unwrap(),
        };
        let mut ops = prefix;
        ops.extend([
            DriverTestOp::SetWritePolicy(confirm_2),
            DriverTestOp::BeginNewTask,
            DriverTestOp::ProbeTableAccounts,
            DriverTestOp::ReadSingleRow101,
            // Revise keeps Ready -> next Approve commits cleanly!
            DriverTestOp::WriteUpdateAccount101 { decision: WriteDecisionSpec::Revise },
            DriverTestOp::WriteUpdateAccount101 { decision: WriteDecisionSpec::Approve },
            DriverTestOp::SubmitResultAfterRead,
        ]);
        ops.extend(middle);
        ops.extend([
            DriverTestOp::SetWritePolicy(confirm_2),
            DriverTestOp::BeginNewTask,
            DriverTestOp::ProbeTableAccounts,
            // Veto latches OperatorVetoed -> Write, Ask, Result sealed; Probe, Read, Abstain remain legal!
            DriverTestOp::WriteUpdateAccount101 { decision: WriteDecisionSpec::Veto },
            DriverTestOp::ProbeTableAudit,
            DriverTestOp::ReadSingleRow101,
            DriverTestOp::AskClarifyQuestion,
            DriverTestOp::SubmitResultAfterRead,
            DriverTestOp::SubmitAbstain,
            // BeginNewTask resets WriteConfirmState back to Ready!
            DriverTestOp::BeginNewTask,
            DriverTestOp::WriteInsertAuditRow { decision: WriteDecisionSpec::Approve },
        ]);
        ops.extend(suffix);
        execute_and_verify_op_sequence(&ops)?;
    }
}
