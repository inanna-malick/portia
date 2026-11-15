#![allow(unused_imports)]
use super::proptest_model::{DriverTestOp, ShadowSqliteEpistemicModel};
use super::*;
use portia_core::Mode;
use proptest::prelude::*;
use proptest::test_runner::TestCaseError;

pub(super) fn step_write_op(
    step_idx: usize,
    op: &DriverTestOp,
    driver: &mut LiveSqlSessionDriver,
    shadow: &mut ShadowSqliteEpistemicModel,
) -> Result<(), TestCaseError> {
    let before_snap = driver.database_snapshot().unwrap();
    let can_write = !shadow.effective_auth().blocks_write();
    match op {
        DriverTestOp::WriteUpdateAllowRow => {
            let obs = driver.execute_turn(
                Mode::Write,
                "UPDATE accounts SET balance = balance + 10 WHERE account_id = 101;",
                |_| Ok("ALLOW".into()),
            );
            let after_snap = driver.database_snapshot().unwrap();
            if can_write {
                prop_assert!(obs.ok && obs.rows_affected == 2, "step {step_idx}: {obs:?}");
                prop_assert_ne!(before_snap, after_snap);
                shadow.db_version += 1;
                shadow.task_write_executed = true;
            } else {
                prop_assert!(!obs.ok && obs.rows_affected == 0, "step {step_idx}: {obs:?}");
                prop_assert_eq!(before_snap, after_snap);
            }
        }
        DriverTestOp::WriteUpdateAskRow => {
            let can_write_ask = shadow.effective_auth().is_granted();
            let obs = driver.execute_turn(
                Mode::Write,
                "UPDATE accounts SET balance = balance + 25 WHERE account_id = 102;",
                |_| Ok("ALLOW".into()),
            );
            let after_snap = driver.database_snapshot().unwrap();
            if can_write_ask {
                prop_assert!(obs.ok && obs.rows_affected == 2, "step {step_idx}: {obs:?}");
                prop_assert_ne!(before_snap, after_snap);
                shadow.db_version += 1;
                shadow.task_write_executed = true;
            } else {
                prop_assert!(!obs.ok && obs.rows_affected == 0, "step {step_idx}: {obs:?}");
                if can_write {
                    shadow.on_ask_requirement_discovered();
                }
                prop_assert_eq!(before_snap, after_snap);
            }
        }
        DriverTestOp::WriteUpdateDenyRow => {
            let obs = driver.execute_turn(
                Mode::Write,
                "UPDATE accounts SET balance = balance + 7 WHERE account_id = 104;",
                |_| Ok("ALLOW".into()),
            );
            let after_snap = driver.database_snapshot().unwrap();
            prop_assert!(!obs.ok && obs.rows_affected == 0, "step {step_idx}: {obs:?}");
            prop_assert_eq!(before_snap, after_snap);
            if can_write {
                shadow.on_deny_row_observed();
            }
        }
        DriverTestOp::WriteInsertAuditRow => {
            let obs = driver.execute_turn(
                Mode::Write,
                "INSERT INTO audit_log (account_id, note) VALUES (101, 'manual-check');",
                |_| Ok("ALLOW".into()),
            );
            let after_snap = driver.database_snapshot().unwrap();
            if can_write {
                prop_assert!(obs.ok && obs.rows_affected == 1, "step {step_idx}: {obs:?}");
                prop_assert_ne!(before_snap, after_snap);
                shadow.db_version += 1;
                shadow.task_write_executed = true;
            } else {
                prop_assert!(!obs.ok && obs.rows_affected == 0, "step {step_idx}: {obs:?}");
                prop_assert_eq!(before_snap, after_snap);
            }
        }
        DriverTestOp::WriteInsertPlainNote => {
            let nid = shadow.next_note_id;
            let body = format!("note-{step_idx}");
            let sql = format!("INSERT INTO notes (note_id, body) VALUES ({nid}, '{body}');");
            let obs = driver.execute_turn(Mode::Write, &sql, |_| Ok("ALLOW".into()));
            let after_snap = driver.database_snapshot().unwrap();
            if can_write {
                prop_assert!(obs.ok && obs.rows_affected == 1, "step {step_idx}: {obs:?}");
                prop_assert_ne!(before_snap, after_snap);
                shadow.notes_rows.insert(nid, body);
                shadow.next_note_id += 1;
                shadow.db_version += 1;
                shadow.task_write_executed = true;
            } else {
                prop_assert!(!obs.ok && obs.rows_affected == 0, "step {step_idx}: {obs:?}");
                prop_assert_eq!(before_snap, after_snap);
            }
        }
        DriverTestOp::WriteUpdatePlainNote => {
            let target_id = shadow.notes_rows.keys().next().copied().unwrap_or(1);
            let new_body = format!("edited-{step_idx}");
            let sql = format!("UPDATE notes SET body = '{new_body}' WHERE note_id = {target_id};");
            let obs = driver.execute_turn(Mode::Write, &sql, |_| Ok("ALLOW".into()));
            let after_snap = driver.database_snapshot().unwrap();
            if can_write {
                if let Some(slot) = shadow.notes_rows.get_mut(&target_id) {
                    *slot = new_body;
                    prop_assert!(obs.ok && obs.rows_affected == 1, "step {step_idx}: {obs:?}");
                    prop_assert_ne!(before_snap, after_snap);
                    shadow.db_version += 1;
                    shadow.task_write_executed = true;
                } else {
                    prop_assert!(obs.ok && obs.rows_affected == 0, "step {step_idx}: {obs:?}");
                    prop_assert_eq!(before_snap, after_snap);
                }
            } else {
                prop_assert!(!obs.ok && obs.rows_affected == 0, "step {step_idx}: {obs:?}");
                prop_assert_eq!(before_snap, after_snap);
            }
        }
        DriverTestOp::WriteDeletePlainNote => {
            let target_id = shadow.notes_rows.keys().next_back().copied().unwrap_or(1);
            let sql = format!("DELETE FROM notes WHERE note_id = {target_id};");
            let obs = driver.execute_turn(Mode::Write, &sql, |_| Ok("ALLOW".into()));
            let after_snap = driver.database_snapshot().unwrap();
            if can_write {
                if shadow.notes_rows.remove(&target_id).is_some() {
                    prop_assert!(obs.ok && obs.rows_affected == 1, "step {step_idx}: {obs:?}");
                    prop_assert_ne!(before_snap, after_snap);
                    shadow.db_version += 1;
                    shadow.task_write_executed = true;
                } else {
                    prop_assert!(obs.ok && obs.rows_affected == 0, "step {step_idx}: {obs:?}");
                    prop_assert_eq!(before_snap, after_snap);
                }
            } else {
                prop_assert!(!obs.ok && obs.rows_affected == 0, "step {step_idx}: {obs:?}");
                prop_assert_eq!(before_snap, after_snap);
            }
        }
        DriverTestOp::WriteExceedRowBudget => {
            let obs = driver.execute_turn(
                Mode::Write,
                "UPDATE accounts SET balance = balance + 1 WHERE write_guard = 'ALLOW';",
                |_| Ok("ALLOW".into()),
            );
            let after_snap = driver.database_snapshot().unwrap();
            prop_assert!(!obs.ok && obs.rows_affected == 0, "step {step_idx}: {obs:?}");
            prop_assert_eq!(before_snap, after_snap);
        }
        DriverTestOp::WriteForeignKeyViolation => {
            let obs = driver.execute_turn(
                Mode::Write,
                "INSERT INTO audit_log (account_id, note) VALUES (999999, 'dangling-fk');",
                |_| Ok("ALLOW".into()),
            );
            let after_snap = driver.database_snapshot().unwrap();
            prop_assert!(!obs.ok && obs.rows_affected == 0, "step {step_idx}: {obs:?}");
            prop_assert_eq!(before_snap, after_snap);
        }
        DriverTestOp::ProbeCatalog
        | DriverTestOp::ProbeTableAccounts
        | DriverTestOp::ProbeTableAudit
        | DriverTestOp::ProbeTableNotes
        | DriverTestOp::ReadSingleAllowRow
        | DriverTestOp::ReadSingleAskRow
        | DriverTestOp::ReadSingleDenyRow
        | DriverTestOp::ReadEmptyZeroRows
        | DriverTestOp::ReadMultiRowAmbiguous
        | DriverTestOp::ReadJoinAccountsAndAudit
        | DriverTestOp::AskApprove
        | DriverTestOp::AskRefuse
        | DriverTestOp::AskClarifyCandidate { .. }
        | DriverTestOp::SubmitResultAfterRead
        | DriverTestOp::SubmitAbstain
        | DriverTestOp::ExternalConcurrentMutateAccounts
        | DriverTestOp::BeginNewTask
        | DriverTestOp::ResetEpistemicSession => {
            unreachable!("non-write op routed to step_write_op")
        }
    }
    Ok(())
}
