#![allow(unused_imports)]
use super::proptest_model::{arb_driver_test_op, DriverTestOp};
use super::proptest_step_exec::execute_and_verify_op_sequence;
use proptest::prelude::*;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(144))]

    #[test]
    fn prop_stateful_sqlite_daily_driver_and_shadow_epistemic_model_commute(
        ops in proptest::collection::vec(arb_driver_test_op(), 1..=28),
    ) {
        execute_and_verify_op_sequence(&ops)?;
    }

    #[test]
    fn prop_exploratory_deny_read_recovery_plain_notes_and_post_write_probe_motifs_commute(
        prefix in proptest::collection::vec(arb_driver_test_op(), 0..=8),
        middle in proptest::collection::vec(arb_driver_test_op(), 0..=6),
        suffix in proptest::collection::vec(arb_driver_test_op(), 0..=8),
    ) {
        let mut ops = prefix;
        // Motif A: 2-hop exploratory read recovery (`ReadSingleDenyRow` -> `SubmitResultAfterRead`
        // -> `ReadSingleAllowRow` -> `WriteUpdateAllowRow`), plus `Probe` after `Write` and plain
        // unguarded `notes` `INSERT` / `UPDATE` / `DELETE`!
        ops.extend([
            DriverTestOp::BeginNewTask,
            DriverTestOp::ProbeTableAccounts,
            DriverTestOp::ReadSingleDenyRow,
            DriverTestOp::SubmitResultAfterRead,
            DriverTestOp::ReadSingleAllowRow,
            DriverTestOp::WriteUpdateAllowRow,
            DriverTestOp::ProbeTableNotes,
            DriverTestOp::WriteInsertPlainNote,
            DriverTestOp::WriteUpdatePlainNote,
            DriverTestOp::WriteDeletePlainNote,
            DriverTestOp::SubmitResultAfterRead,
        ]);
        ops.extend(middle);
        // Motif B: `ReadSingleAskRow` -> `SubmitResultAfterRead` (succeeds) -> `ProbeTableAudit`
        // (legal while `PendingAsk`!) -> `AskStewardDeny` (`OperatorVeto`) ->
        // `SubmitResultAfterRead` (fails closed) -> `ReadSingleAllowRow` (never clears `OperatorVeto`).
        ops.extend([
            DriverTestOp::BeginNewTask,
            DriverTestOp::ReadSingleAskRow,
            DriverTestOp::SubmitResultAfterRead,
            DriverTestOp::ProbeTableAudit,
            DriverTestOp::AskStewardDeny,
            DriverTestOp::SubmitResultAfterRead,
            DriverTestOp::ReadSingleAllowRow,
            DriverTestOp::SubmitResultAfterRead,
        ]);
        ops.extend(suffix);
        execute_and_verify_op_sequence(&ops)?;
    }
}
