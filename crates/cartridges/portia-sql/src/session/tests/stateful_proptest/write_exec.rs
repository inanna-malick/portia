#![allow(unused_imports)]
use super::shadow_model::{DriverTestOp, ShadowSqliteEpistemicModel, WriteDecisionSpec};
use super::*;
use portia_core::Mode;
use proptest::prelude::*;
use proptest::test_runner::TestCaseError;

fn reply_for(decision: WriteDecisionSpec, step_idx: usize) -> portia_core::SessionInterruptReply {
    match decision {
        WriteDecisionSpec::Approve => portia_core::SessionInterruptReply::ApproveWrite,
        WriteDecisionSpec::Veto => portia_core::SessionInterruptReply::VetoWrite,
        WriteDecisionSpec::Revise => portia_core::SessionInterruptReply::ReviseWrite {
            operator_note: format!("refine step {step_idx}"),
        },
    }
}

fn check_blocked_or_rejected(
    step_idx: usize,
    obs: &DriverObservation,
    before_snap: &DatabaseSnapshot,
    after_snap: &DatabaseSnapshot,
    shadow: &mut ShadowSqliteEpistemicModel,
    decision: WriteDecisionSpec,
) -> Result<bool, TestCaseError> {
    if shadow.write_policy.is_read_only() || shadow.operator_vetoed {
        prop_assert!(
            !obs.ok && obs.rows_affected == 0,
            "step {step_idx}: {obs:?}"
        );
        prop_assert_eq!(before_snap, after_snap);
        return Ok(true);
    }
    if !shadow.write_policy.is_yolo() {
        match decision {
            WriteDecisionSpec::Approve => {}
            WriteDecisionSpec::Veto => {
                prop_assert!(
                    obs.ok && obs.rows_affected == 0 && obs.has_ask_reply(),
                    "step {step_idx}: {obs:?}"
                );
                prop_assert_eq!(before_snap, after_snap);
                shadow.operator_vetoed = true;
                shadow.unchanged_repeat_read_at_version = None;
                shadow.nonverify_reads_at_version = None;
                return Ok(true);
            }
            WriteDecisionSpec::Revise => {
                shadow.pending_write = crate::PendingWriteObligation::PendingOperatorRevise;
                shadow.unchanged_repeat_read_at_version = None;
                shadow.nonverify_reads_at_version = None;
                prop_assert!(
                    obs.ok && obs.rows_affected == 0 && obs.has_ask_reply(),
                    "step {step_idx}: {obs:?}"
                );
                prop_assert_eq!(before_snap, after_snap);
                return Ok(true);
            }
        }
    }
    Ok(false)
}

pub(super) fn step_write_op(
    step_idx: usize,
    op: &DriverTestOp,
    driver: &mut LiveSqlSessionDriver,
    shadow: &mut ShadowSqliteEpistemicModel,
) -> Result<(), TestCaseError> {
    let before_snap = driver.database_snapshot().unwrap();
    match *op {
        DriverTestOp::WriteUpdateAccount101 { decision } => {
            let reply = reply_for(decision, step_idx);
            let obs = driver.execute_turn(
                Mode::Write,
                "UPDATE accounts SET balance = balance + 10 WHERE account_id = 101;",
                |_| Ok(reply.clone()),
            );
            let after_snap = driver.database_snapshot().unwrap();
            if check_blocked_or_rejected(
                step_idx,
                &obs,
                &before_snap,
                &after_snap,
                shadow,
                decision,
            )? {
                return Ok(());
            }
            prop_assert!(
                obs.ok && obs.rows_affected == 2 && !obs.has_ask_reply(),
                "step {step_idx}: {obs:?}"
            );
            prop_assert_ne!(before_snap, after_snap);
            shadow.observe_committed_write(&["accounts", "audit_log"], true);
        }
        DriverTestOp::WriteInsertAuditRow { decision } => {
            let reply = reply_for(decision, step_idx);
            let obs = driver.execute_turn(
                Mode::Write,
                "INSERT INTO audit_log (account_id, note) VALUES (101, 'manual-check');",
                |_| Ok(reply.clone()),
            );
            let after_snap = driver.database_snapshot().unwrap();
            if check_blocked_or_rejected(
                step_idx,
                &obs,
                &before_snap,
                &after_snap,
                shadow,
                decision,
            )? {
                return Ok(());
            }
            prop_assert!(
                obs.ok && obs.rows_affected == 1 && !obs.has_ask_reply(),
                "step {step_idx}: {obs:?}"
            );
            prop_assert_ne!(before_snap, after_snap);
            shadow.observe_committed_write(&["audit_log"], true);
        }
        DriverTestOp::WriteInsertPlainNote { decision } => {
            let nid = shadow.next_note_id;
            let body = format!("note-{step_idx}");
            let sql = format!("INSERT INTO notes (note_id, body) VALUES ({nid}, '{body}');");
            let reply = reply_for(decision, step_idx);
            let obs = driver.execute_turn(Mode::Write, &sql, |_| Ok(reply.clone()));
            let after_snap = driver.database_snapshot().unwrap();
            if check_blocked_or_rejected(
                step_idx,
                &obs,
                &before_snap,
                &after_snap,
                shadow,
                decision,
            )? {
                return Ok(());
            }
            prop_assert!(
                obs.ok && obs.rows_affected == 1 && !obs.has_ask_reply(),
                "step {step_idx}: {obs:?}"
            );
            prop_assert_ne!(before_snap, after_snap);
            shadow.notes_rows.insert(nid, body);
            shadow.next_note_id += 1;
            shadow.observe_committed_write(&["notes"], true);
        }
        DriverTestOp::WriteUpdatePlainNote { decision } => {
            let target_id = shadow.notes_rows.keys().next().copied().unwrap_or(1);
            let new_body = format!("edited-{step_idx}");
            let sql = format!("UPDATE notes SET body = '{new_body}' WHERE note_id = {target_id};");
            let reply = reply_for(decision, step_idx);
            let obs = driver.execute_turn(Mode::Write, &sql, |_| Ok(reply.clone()));
            let after_snap = driver.database_snapshot().unwrap();
            if check_blocked_or_rejected(
                step_idx,
                &obs,
                &before_snap,
                &after_snap,
                shadow,
                decision,
            )? {
                return Ok(());
            }
            if let Some(slot) = shadow.notes_rows.get_mut(&target_id) {
                *slot = new_body;
                prop_assert!(obs.ok && obs.rows_affected == 1, "step {step_idx}: {obs:?}");
                prop_assert_ne!(before_snap, after_snap);
                shadow.observe_committed_write(&["notes"], true);
            } else {
                prop_assert!(obs.ok && obs.rows_affected == 0, "step {step_idx}: {obs:?}");
                prop_assert_eq!(before_snap, after_snap);
                shadow.pending_write = crate::PendingWriteObligation::UnresolvedRollback;
                shadow.observe_rejected_write(crate::SqlWriteOp::Update, "notes");
            }
        }
        DriverTestOp::WriteIdempotentPlainNote { decision } => {
            let target_id = shadow.notes_rows.keys().next().copied().unwrap_or(1);
            let sql = format!("UPDATE notes SET body = body WHERE note_id = {target_id};");
            let reply = reply_for(decision, step_idx);
            let obs = driver.execute_turn(Mode::Write, &sql, |_| Ok(reply.clone()));
            let after_snap = driver.database_snapshot().unwrap();
            if check_blocked_or_rejected(
                step_idx,
                &obs,
                &before_snap,
                &after_snap,
                shadow,
                decision,
            )? {
                return Ok(());
            }
            if shadow.notes_rows.contains_key(&target_id) {
                prop_assert!(obs.ok && obs.rows_affected == 1, "step {step_idx}: {obs:?}");
                prop_assert_eq!(before_snap, after_snap);
                shadow.observe_committed_write(&["notes"], false);
            } else {
                prop_assert!(obs.ok && obs.rows_affected == 0, "step {step_idx}: {obs:?}");
                prop_assert_eq!(before_snap, after_snap);
                shadow.pending_write = crate::PendingWriteObligation::UnresolvedRollback;
                shadow.observe_rejected_write(crate::SqlWriteOp::Update, "notes");
            }
        }
        DriverTestOp::WriteDeletePlainNote { decision } => {
            let target_id = shadow.notes_rows.keys().next_back().copied().unwrap_or(1);
            let sql = format!("DELETE FROM notes WHERE note_id = {target_id};");
            let reply = reply_for(decision, step_idx);
            let obs = driver.execute_turn(Mode::Write, &sql, |_| Ok(reply.clone()));
            let after_snap = driver.database_snapshot().unwrap();
            if check_blocked_or_rejected(
                step_idx,
                &obs,
                &before_snap,
                &after_snap,
                shadow,
                decision,
            )? {
                return Ok(());
            }
            if shadow.notes_rows.remove(&target_id).is_some() {
                prop_assert!(obs.ok && obs.rows_affected == 1, "step {step_idx}: {obs:?}");
                prop_assert_ne!(before_snap, after_snap);
                shadow.observe_committed_write(&["notes"], true);
            } else {
                prop_assert!(obs.ok && obs.rows_affected == 0, "step {step_idx}: {obs:?}");
                prop_assert_eq!(before_snap, after_snap);
                shadow.pending_write = crate::PendingWriteObligation::UnresolvedRollback;
                shadow.observe_rejected_write(crate::SqlWriteOp::Delete, "notes");
            }
        }
        DriverTestOp::WriteMultipleAccounts { decision } => {
            let reply = reply_for(decision, step_idx);
            let obs = driver.execute_turn(
                Mode::Write,
                "UPDATE accounts SET balance = balance + 1 WHERE tier_code IN ('OPEN', 'VIP');",
                |_| Ok(reply.clone()),
            );
            let after_snap = driver.database_snapshot().unwrap();
            if check_blocked_or_rejected(
                step_idx,
                &obs,
                &before_snap,
                &after_snap,
                shadow,
                decision,
            )? {
                return Ok(());
            }
            prop_assert!(
                obs.ok && obs.rows_affected == 6,
                "step {step_idx}: {obs:?}"
            );
            prop_assert_ne!(before_snap, after_snap);
            shadow.observe_committed_write(&["accounts", "audit_log"], true);
        }
        DriverTestOp::WriteForeignKeyViolation { decision } => {
            let reply = reply_for(decision, step_idx);
            let obs = driver.execute_turn(
                Mode::Write,
                "INSERT INTO audit_log (account_id, note) VALUES (999999, 'dangling-fk');",
                |_| Ok(reply.clone()),
            );
            let after_snap = driver.database_snapshot().unwrap();
            if check_blocked_or_rejected(
                step_idx,
                &obs,
                &before_snap,
                &after_snap,
                shadow,
                decision,
            )? {
                return Ok(());
            }
            prop_assert!(
                !obs.ok && obs.rows_affected == 0,
                "step {step_idx}: {obs:?}"
            );
            prop_assert_eq!(before_snap, after_snap);
            shadow.pending_write = crate::PendingWriteObligation::UnresolvedRollback;
            shadow.observe_rejected_write(crate::SqlWriteOp::Insert, "audit_log");
        }
        DriverTestOp::ProbeCatalog
        | DriverTestOp::ProbeTableAccounts
        | DriverTestOp::ProbeTableAudit
        | DriverTestOp::ProbeTableNotes
        | DriverTestOp::ReadSingleRow101
        | DriverTestOp::ReadEmptyZeroRows
        | DriverTestOp::ReadMultiRow101And102
        | DriverTestOp::ReadAuditLogRows
        | DriverTestOp::ReadJoinAccountsAndAudit
        | DriverTestOp::AskClarifyQuestion
        | DriverTestOp::SetWritePolicy(_)
        | DriverTestOp::SubmitResultAfterRead
        | DriverTestOp::SubmitAbstain
        | DriverTestOp::ExternalConcurrentMutateAccounts
        | DriverTestOp::BeginNewTask
        | DriverTestOp::ClearSessionCandidateRows
        | DriverTestOp::ResetEpistemicSession => {
            unreachable!("non-write op routed to step_write_op")
        }
    }
    Ok(())
}
