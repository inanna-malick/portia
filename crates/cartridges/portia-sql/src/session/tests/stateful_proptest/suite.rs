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
        let confirm = portia_core::SessionWritePolicy::ConfirmWrites;
        let mut ops = prefix;
        ops.extend([
            DriverTestOp::SetWritePolicy(confirm),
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
            DriverTestOp::SetWritePolicy(confirm),
            DriverTestOp::BeginNewTask,
            DriverTestOp::ProbeTableAccounts,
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

    #[test]
    fn prop_begin_new_task_and_clear_candidate_rows_preserve_unverified_write_until_discharged(
        prefix in proptest::collection::vec(arb_driver_test_op(), 0..=8),
        suffix in proptest::collection::vec(arb_driver_test_op(), 0..=8),
    ) {
        let yolo = portia_core::SessionWritePolicy::YoloWrites;
        let mut ops = prefix;
        ops.extend([
            DriverTestOp::SetWritePolicy(yolo),
            DriverTestOp::BeginNewTask,
            DriverTestOp::ProbeTableAccounts,
            DriverTestOp::ProbeTableAudit,
            DriverTestOp::WriteUpdateAccount101 { decision: WriteDecisionSpec::Approve },
            // A fresh prompt can report unrelated data while the earlier target stays fenced.
            DriverTestOp::BeginNewTask,
            DriverTestOp::ReadAuditLogRows,
            DriverTestOp::SubmitResultAfterRead,
            DriverTestOp::WriteUpdateAccount101 { decision: WriteDecisionSpec::Approve },
            // Clearing candidate rows removes probe evidence but preserves the outstanding target.
            DriverTestOp::ClearSessionCandidateRows,
            DriverTestOp::ProbeTableAccounts,
            // A completed read of the direct target discharges this write.
            DriverTestOp::ReadSingleRow101,
            DriverTestOp::SubmitResultAfterRead,
        ]);
        ops.extend(suffix);
        execute_and_verify_op_sequence(&ops)?;
    }
}
