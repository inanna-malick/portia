#![allow(unused_imports)]
use super::shadow_model::{arb_driver_test_op, DriverTestOp, WriteDecisionSpec};
use super::step_exec::execute_and_verify_op_sequence;
use proptest::prelude::*;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn prop_stateful_sqlite_daily_driver_and_shadow_epistemic_model_commute(
        ops in proptest::collection::vec(arb_driver_test_op(), 1..=32),
        policy in prop_oneof![
            Just(portia_core::SessionWritePolicy::ReadOnly),
            Just(portia_core::SessionWritePolicy::ConfirmWrites),
            Just(portia_core::SessionWritePolicy::YoloWrites),
        ],
    ) {
        execute_and_verify_op_sequence(&ops, policy)?;
    }

    #[test]
    fn prop_revise_keeps_write_open_while_veto_seals_write_ask_result_until_new_task(
        prefix in proptest::collection::vec(arb_driver_test_op(), 0..=8),
        middle in proptest::collection::vec(arb_driver_test_op(), 0..=6),
        suffix in proptest::collection::vec(arb_driver_test_op(), 0..=8),
    ) {
        let mut ops = prefix;
        ops.extend([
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
        execute_and_verify_op_sequence(&ops, portia_core::SessionWritePolicy::ConfirmWrites)?;
    }

    #[test]
    fn prop_begin_new_task_and_clear_candidate_rows_preserve_unverified_write_until_discharged(
        prefix in proptest::collection::vec(arb_driver_test_op(), 0..=8),
        suffix in proptest::collection::vec(arb_driver_test_op(), 0..=8),
    ) {
        let yolo = portia_core::SessionWritePolicy::YoloWrites;
        let mut ops = prefix;
        ops.extend([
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
            // A completed read of the direct target discharges this write even without DESCRIBE.
            DriverTestOp::ReadSingleRow101,
            DriverTestOp::SubmitCursorResult,
        ]);
        ops.extend(suffix);
        execute_and_verify_op_sequence(&ops, yolo)?;
    }

    #[test]
    fn prop_turn_zero_unprobed_reads_writes_cursor_results_and_missing_relations_commute(
        middle in proptest::collection::vec(arb_driver_test_op(), 0..=10),
        suffix in proptest::collection::vec(arb_driver_test_op(), 0..=10),
    ) {
        let mut ops = vec![
            DriverTestOp::ReadMissingTable,
            DriverTestOp::ReadMissingColumn,
            DriverTestOp::ReadSingleRow101,
            DriverTestOp::SubmitCursorResult,
            DriverTestOp::BeginNewTask,
            DriverTestOp::WriteInsertPlainNote { decision: WriteDecisionSpec::Approve },
            DriverTestOp::SubmitCursorResult,
            DriverTestOp::ReadNotesRows,
            DriverTestOp::WriteInsertMissingTable { decision: WriteDecisionSpec::Veto },
            DriverTestOp::SubmitCursorResult,
        ];
        ops.extend(middle);
        ops.extend([
            DriverTestOp::ResetEpistemicSession,
            DriverTestOp::WriteInsertPlainNote { decision: WriteDecisionSpec::Veto },
            DriverTestOp::SubmitAbstain,
        ]);
        ops.extend(suffix);
        execute_and_verify_op_sequence(&ops, portia_core::SessionWritePolicy::ConfirmWrites)?;
    }
}
