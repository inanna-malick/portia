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

pub(super) fn step_write_op(
    step_idx: usize,
    action: &DriverTestOp,
    driver: &mut LiveSqlSessionDriver,
    shadow: &mut ShadowSqliteEpistemicModel,
) -> Result<(), TestCaseError> {
    use crate::SqlWriteOp::{Delete, Insert, Update};
    use DriverTestOp::{
        WriteDeletePlainNote, WriteForeignKeyViolation, WriteIdempotentPlainNote, WriteInsertAuditRow,
        WriteInsertPlainNote, WriteMultipleAccounts, WriteUpdateAccount101, WriteUpdatePlainNote,
    };
    let first_note = shadow.notes_rows.keys().next().copied().unwrap_or(1);
    let last_note = shadow.notes_rows.keys().next_back().copied().unwrap_or(1);
    let next_note = shadow.next_note_id;
    let (target, op, decision, sql) = match *action {
        WriteUpdateAccount101 { decision } => ("accounts", Update, decision,
            "UPDATE accounts SET balance = balance + 10 WHERE account_id = 101;".into()),
        WriteMultipleAccounts { decision } => ("accounts", Update, decision,
            "UPDATE accounts SET balance = balance + 1 WHERE tier_code IN ('OPEN', 'VIP');".into()),
        WriteInsertAuditRow { decision } => ("audit_log", Insert, decision,
            "INSERT INTO audit_log (account_id, note) VALUES (101, 'manual-check');".into()),
        WriteForeignKeyViolation { decision } => ("audit_log", Insert, decision,
            "INSERT INTO audit_log (account_id, note) VALUES (999999, 'dangling-fk');".into()),
        WriteInsertPlainNote { decision } => ("notes", Insert, decision,
            format!("INSERT INTO notes (note_id, body) VALUES ({next_note}, 'note-{step_idx}');")),
        WriteUpdatePlainNote { decision } => ("notes", Update, decision,
            format!("UPDATE notes SET body = 'edited-{step_idx}' WHERE note_id = {first_note};")),
        WriteIdempotentPlainNote { decision } => ("notes", Update, decision,
            format!("UPDATE notes SET body = body WHERE note_id = {first_note};")),
        WriteDeletePlainNote { decision } => ("notes", Delete, decision,
            format!("DELETE FROM notes WHERE note_id = {last_note};")),
        _ => unreachable!("non-write action"),
    };
    let before_snap = driver.database_snapshot().unwrap();
    let reply = reply_for(decision, step_idx);
    let mut asked = false;
    let obs = driver.execute_turn(Mode::Write, &sql, |_| {
        asked = true;
        Ok(reply.clone())
    });
    let after_snap = driver.database_snapshot().unwrap();
    let table = TableName::from(target);
    let unprobed = !shadow.probed_tables.contains(&table);
    if shadow.write_policy.is_read_only() || shadow.operator_vetoed || unprobed
        || !shadow.pending_task_targets.is_empty() || shadow.pending_write_verifications.contains(&table)
    {
        prop_assert!(!obs.ok && obs.rows_affected == 0 && !asked, "step {step_idx}: {obs:?}");
        prop_assert_eq!(before_snap, after_snap);
        if unprobed && !shadow.probed_tables.is_empty() && !shadow.write_policy.is_read_only()
            && !shadow.operator_vetoed && shadow.pending_task_targets.is_empty()
        {
            shadow.pending_write = crate::PendingWriteObligation::UnresolvedRollback;
            shadow.observe_rejected_write(&sql, None);
        }
        return Ok(());
    }
    prop_assert_eq!(asked, !shadow.write_policy.is_yolo());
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
                return Ok(());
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
                return Ok(());
            }
        }
    }
    let (rows, changed) = match action {
        WriteUpdateAccount101 { .. } => (2, true),
        WriteMultipleAccounts { .. } => (6, true),
        WriteInsertAuditRow { .. } => (1, true),
        WriteInsertPlainNote { .. } => {
            shadow.notes_rows.insert(next_note, format!("note-{step_idx}"));
            shadow.next_note_id += 1;
            (1, true)
        }
        WriteUpdatePlainNote { .. } => {
            if let Some(body) = shadow.notes_rows.get_mut(&first_note) {
                *body = format!("edited-{step_idx}");
                (1, true)
            } else {
                (0, false)
            }
        }
        WriteIdempotentPlainNote { .. } => (usize::from(shadow.notes_rows.contains_key(&first_note)), false),
        WriteDeletePlainNote { .. } => {
            let existed = shadow.notes_rows.remove(&last_note).is_some();
            (usize::from(existed), existed)
        }
        WriteForeignKeyViolation { .. } => (0, false),
        _ => unreachable!("non-write action"),
    };
    prop_assert_eq!(obs.ok, !matches!(action, WriteForeignKeyViolation { .. }));
    prop_assert!(!obs.has_ask_reply());
    prop_assert_eq!(obs.rows_affected, rows);
    prop_assert_eq!(before_snap != after_snap, changed);
    if rows > 0 {
        shadow.observe_committed_write(target, changed);
    } else {
        shadow.pending_write = crate::PendingWriteObligation::UnresolvedRollback;
        shadow.observe_rejected_write(&sql, matches!(action, WriteForeignKeyViolation { .. }).then_some((op, target)));
    }
    Ok(())
}
