#![allow(unused_imports)]
use super::proptest_model::{arb_driver_test_op, DriverTestOp};
use super::proptest_step_exec::execute_and_verify_op_sequence;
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
    fn prop_row_lock_preserves_pending_ask_and_unexecuted_grant_across_exploratory_reads(
        prefix in proptest::collection::vec(arb_driver_test_op(), 0..=8),
        middle in proptest::collection::vec(arb_driver_test_op(), 0..=6),
        suffix in proptest::collection::vec(arb_driver_test_op(), 0..=8),
    ) {
        let mut ops = prefix;
        // Motif A: ReadAsk -> ReadDeny (ObservedRowLock) -> ReadAllow MUST preserve PendingAsk
        // and keep Mode::Write sealed until AskApprove!
        ops.extend([
            DriverTestOp::BeginNewTask,
            DriverTestOp::ProbeTableAccounts,
            DriverTestOp::ReadSingleAskRow,
            DriverTestOp::ReadSingleDenyRow,
            DriverTestOp::ReadSingleAllowRow,
            DriverTestOp::WriteUpdateAllowRow,
            DriverTestOp::AskApprove,
            DriverTestOp::ReadSingleDenyRow,
            // Motif B: AskApprove (unexecuted grant) -> ReadDeny MUST keep Mode::Result sealed,
            // and subsequent ReadAllow MUST restore Granted so WriteUpdateAskRow commits!
            DriverTestOp::SubmitResultAfterRead,
            DriverTestOp::ReadSingleAllowRow,
            DriverTestOp::WriteUpdateAskRow,
            DriverTestOp::SubmitResultAfterRead,
        ]);
        ops.extend(middle);
        ops.extend([
            DriverTestOp::BeginNewTask,
            DriverTestOp::ReadSingleAskRow,
            DriverTestOp::SubmitResultAfterRead,
            DriverTestOp::ProbeTableAudit,
            DriverTestOp::AskRefuse,
            DriverTestOp::SubmitResultAfterRead,
            DriverTestOp::ReadSingleAllowRow,
            DriverTestOp::SubmitResultAfterRead,
        ]);
        ops.extend(suffix);
        execute_and_verify_op_sequence(&ops)?;
    }
}
