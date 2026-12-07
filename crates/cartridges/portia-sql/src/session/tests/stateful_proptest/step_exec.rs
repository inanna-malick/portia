#![allow(unused_imports)]
use super::shadow_model::{DriverTestOp, ShadowSqliteEpistemicModel};
use super::write_exec::step_write_op;
use super::*;
use crate::{DbTarget, SqlxMultiDbBackend};
use portia_core::Mode;
use portia_runtime::{AskWidgetKind, TurnStepDisposition};
use proptest::prelude::*;
use proptest::test_runner::TestCaseError;

pub(super) fn execute_and_verify_op_sequence(ops: &[DriverTestOp], policy: portia_core::SessionWritePolicy) -> Result<(), TestCaseError> {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    let ext_db = SqlxMultiDbBackend::open_with_mode(
        DbTarget::SqliteFile(tmp.path().to_path_buf()),
        false,
    )
    .unwrap();
    ext_db
        .execute_raw_setup(
            "CREATE TABLE accounts (
                account_id INTEGER PRIMARY KEY,
                slug TEXT NOT NULL,
                balance INTEGER NOT NULL,
                tier_code TEXT NOT NULL
            );
            CREATE TABLE audit_log (
                log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                account_id INTEGER NOT NULL REFERENCES accounts(account_id),
                note TEXT NOT NULL
            );
            CREATE TABLE notes (
                note_id INTEGER PRIMARY KEY,
                body TEXT NOT NULL
            );
            CREATE TRIGGER trg_accounts_audit
            AFTER UPDATE ON accounts
            BEGIN
                INSERT INTO audit_log (account_id, note)
                VALUES (NEW.account_id, 'audit:' || NEW.balance);
            END;
            INSERT INTO accounts VALUES
                (101, 'MATTERHORN-7', 500, 'OPEN'),
                (102, 'CHAMONIX-3',   900, 'VIP'),
                (103, 'ZERMATT-9',    300, 'OPEN'),
                (104, 'EIGER-4',      700, 'HOLD');
            INSERT INTO notes VALUES (1, 'seed-0');",
        )
        .unwrap();

    let mut driver = LiveSqlSessionDriver::open(
        crate::DbTarget::SqliteFile(tmp.path().into()),
        policy,
    ).unwrap();
    let mut shadow = ShadowSqliteEpistemicModel::new(policy);

    for (step_idx, op) in ops.iter().enumerate() {
        step_single_op(step_idx, op, &mut driver, &ext_db, &mut shadow)?;

        let actual_modes = EpistemicDomainEnv::legal_modes(&driver).unwrap();
        let expected_modes = shadow.expected_legal_modes();
        prop_assert_eq!(
            actual_modes.as_slice(),
            expected_modes.as_slice(),
            "step {} after {:?}: legal_modes mismatch (shadow={:?})",
            step_idx,
            op,
            shadow
        );

        for mode in Mode::ALL {
            let grammar_res = EpistemicDomainEnv::payload_grammar_spec(&driver, mode);
            let is_legal = expected_modes.contains(&mode);
            prop_assert_eq!(
                grammar_res.is_ok(),
                is_legal,
                "step {} mode {:?}: payload_grammar_spec.is_ok()={} != is_legal={}",
                step_idx,
                mode,
                grammar_res.is_ok(),
                is_legal
            );
        }

        let write_disp = driver.classify_step_disposition(
            Mode::Write,
            "UPDATE notes SET body = 'chk' WHERE note_id = 1;",
        );
        if matches!(shadow.write_policy, portia_core::SessionWritePolicy::ConfirmWrites) {
            prop_assert_eq!(
                write_disp,
                TurnStepDisposition::SuspendForAsk {
                    lead_in_prose: String::new(),
                    widget: AskWidgetKind::WriteSqlConfirm {
                        sql: "UPDATE notes SET body = 'chk' WHERE note_id = 1;".to_string(),
                    },
                }
            );
        } else {
            prop_assert_eq!(write_disp, TurnStepDisposition::AutoContinueDb);
        }
        prop_assert_eq!(
            driver.classify_step_disposition(Mode::Ask, "Which account?"),
            TurnStepDisposition::YieldToPrompt
        );

        prop_assert_eq!(
            EpistemicDomainEnv::state_version(&driver),
            shadow.db_version,
            "step {} after {:?}: state_version mismatch",
            step_idx,
            op
        );
        prop_assert_eq!(driver.write_confirm_state(), shadow.expected_write_confirm());
        prop_assert_eq!(driver.write_policy(), shadow.write_policy);
        prop_assert_eq!(driver.is_yolo(), shadow.write_policy.is_yolo());
        prop_assert_eq!(driver.is_read_only(), shadow.write_policy.is_read_only());
        prop_assert_eq!(driver.task_probes_executed(), shadow.task_probes_executed);
        prop_assert_eq!(driver.task_db_reads_executed(), shadow.task_reads_executed);
        prop_assert_eq!(driver.task_write_executed(), shadow.task_write_executed);
        prop_assert_eq!(
            driver.session_writes_committed(),
            shadow.session_writes_committed
        );
        prop_assert_eq!(
            &driver.write_ledger().pending_write_verifications,
            &shadow.pending_write_verifications
        );
        prop_assert_eq!(
            driver.has_unverified_writes(),
            !shadow.pending_write_verifications.is_empty()
        );
        prop_assert_eq!(
            driver.task_data_observed(),
            shadow.task_reads_executed > 0 || shadow.task_write_executed
        );
        prop_assert_eq!(driver.task_epistemic_phase().commit.awaiting_verification(), !shadow.pending_task_targets.is_empty());
        prop_assert_eq!(driver.catalog_discovered(), shadow.catalog_discovered);
        prop_assert_eq!(&driver.probed_table_names(), &shadow.probed_tables);
    }
    Ok(())
}

fn step_single_op(
    step_idx: usize,
    op: &DriverTestOp,
    driver: &mut LiveSqlSessionDriver,
    ext_db: &SqlxMultiDbBackend,
    shadow: &mut ShadowSqliteEpistemicModel,
) -> Result<(), TestCaseError> {
    let mut probe_or_read = |mode: Mode, sql: &str| -> Result<Option<DriverObservation>, TestCaseError> {
        let observation = driver.execute_turn(mode, sql, |_| unreachable!());
        if shadow.operator_vetoed && !shadow.expected_legal_modes().contains(&mode) {
            prop_assert!(!observation.ok, "step {step_idx}: {mode:?} must reject after veto");
            return Ok(None);
        }
        Ok(Some(observation))
    };
    match op {
        DriverTestOp::ProbeCatalog => {
            let Some(obs) = probe_or_read(Mode::Probe, "SHOW TABLES;")? else { return Ok(()); };
            prop_assert!(obs.ok, "step {step_idx} ProbeCatalog failed: {:?}", obs.error);
            shadow.catalog_discovered = true;
            for tbl in ShadowSqliteEpistemicModel::ALL_TABLES {
                shadow.surfaced_tables.insert(TableName::from(tbl));
            }
            shadow.task_probes_executed += 1;
        }
        DriverTestOp::ProbeTableAccounts => {
            let Some(obs) = probe_or_read(Mode::Probe, "DESCRIBE accounts;")? else { return Ok(()); };
            prop_assert!(obs.ok, "step {step_idx} ProbeTableAccounts failed: {:?}", obs.error);
            shadow.observe_probed_table("accounts");
        }
        DriverTestOp::ProbeTableAudit => {
            let Some(obs) = probe_or_read(Mode::Probe, "DESCRIBE audit_log;")? else { return Ok(()); };
            prop_assert!(obs.ok, "step {step_idx} ProbeTableAudit failed: {:?}", obs.error);
            shadow.observe_probed_table("audit_log");
        }
        DriverTestOp::ProbeTableNotes => {
            let Some(obs) = probe_or_read(Mode::Probe, "DESCRIBE notes;")? else { return Ok(()); };
            prop_assert!(obs.ok, "step {step_idx} ProbeTableNotes failed: {:?}", obs.error);
            shadow.observe_probed_table("notes");
        }
        DriverTestOp::ProbeMissingTable => {
            let obs = driver.execute_turn(Mode::Probe, "DESCRIBE ghost_ledger;", |_| unreachable!());
            prop_assert!(!obs.ok && obs.error.is_some(), "step {step_idx} ProbeMissingTable must fail cleanly: {obs:?}");
        }
        DriverTestOp::ReadSingleRow101 => {
            let Some(obs) = probe_or_read(Mode::Read, "SELECT account_id, slug, balance, tier_code FROM accounts WHERE account_id = 101;")? else { return Ok(()); };
            prop_assert!(obs.ok, "step {step_idx} ReadSingleRow101 failed: {:?}", obs.error);
            let purpose = shadow.observe_read("q_101", &["accounts"], !obs.rows.is_empty());
            prop_assert_eq!(obs.operation, Some(ObservationOperation::SqlRead(purpose)));
        }
        DriverTestOp::ReadEmptyZeroRows => {
            let Some(obs) = probe_or_read(Mode::Read, "SELECT account_id, slug, balance FROM accounts WHERE account_id = 999;")? else { return Ok(()); };
            prop_assert!(obs.ok && obs.rows.is_empty(), "step {step_idx}: {obs:?}");
            let purpose = shadow.observe_read("q_999", &["accounts"], false);
            prop_assert_eq!(obs.operation, Some(ObservationOperation::SqlRead(purpose)));
        }
        DriverTestOp::ReadMultiRow101And102 => {
            let Some(obs) = probe_or_read(Mode::Read, "SELECT account_id, slug, balance FROM accounts WHERE account_id IN (101, 102) ORDER BY account_id;")? else { return Ok(()); };
            prop_assert!(
                obs.ok && obs.rows_affected == 2 && obs.rows.len() == 2,
                "step {step_idx}: {obs:?}"
            );
            let purpose = shadow.observe_read("q_101_102", &["accounts"], true);
            prop_assert_eq!(obs.operation, Some(ObservationOperation::SqlRead(purpose)));
        }
        DriverTestOp::ReadAuditLogRows => {
            let Some(obs) = probe_or_read(Mode::Read, "SELECT log_id, account_id, note FROM audit_log ORDER BY log_id;")? else { return Ok(()); };
            prop_assert!(obs.ok, "step {step_idx} ReadAuditLogRows failed: {:?}", obs.error);
            let purpose = shadow.observe_read("q_audit", &["audit_log"], !obs.rows.is_empty());
            prop_assert_eq!(obs.operation, Some(ObservationOperation::SqlRead(purpose)));
        }
        DriverTestOp::ReadNotesRows => {
            let Some(obs) = probe_or_read(Mode::Read, "SELECT note_id, body FROM notes ORDER BY note_id;")? else { return Ok(()); };
            prop_assert!(obs.ok, "step {step_idx} ReadNotesRows failed: {:?}", obs.error);
            prop_assert_eq!(obs.rows.len(), shadow.notes_rows.len(), "step {}: {:?}", step_idx, obs);
            let purpose = shadow.observe_read("q_notes", &["notes"], !obs.rows.is_empty());
            prop_assert_eq!(obs.operation, Some(ObservationOperation::SqlRead(purpose)));
        }
        DriverTestOp::ReadJoinAccountsAndAudit => {
            let Some(obs) = probe_or_read(Mode::Read, "SELECT a.account_id, COUNT(l.log_id) AS audit_cnt FROM accounts a LEFT JOIN audit_log l ON a.account_id = l.account_id GROUP BY a.account_id ORDER BY a.account_id;")? else { return Ok(()); };
            prop_assert!(obs.ok, "step {step_idx} ReadJoinAccountsAndAudit failed: {:?}", obs.error);
            let purpose = shadow.observe_read("q_join", &["accounts", "audit_log"], !obs.rows.is_empty());
            prop_assert_eq!(obs.operation, Some(ObservationOperation::SqlRead(purpose)));
        }
        DriverTestOp::ReadMissingTable => {
            let obs = driver.execute_turn(Mode::Read, "SELECT ghost_id FROM ghost_ledger;", |_| unreachable!());
            prop_assert!(!obs.ok && obs.error.is_some(), "step {step_idx} ReadMissingTable must fail cleanly: {obs:?}");
        }
        DriverTestOp::ReadMissingColumn => {
            let obs = driver.execute_turn(Mode::Read, "SELECT missing_col FROM notes;", |_| unreachable!());
            prop_assert!(!obs.ok && obs.error.is_some(), "step {step_idx} ReadMissingColumn must fail cleanly: {obs:?}");
        }
        DriverTestOp::AskClarifyQuestion => {
            let obs = driver.execute_turn(
                Mode::Ask,
                "Which account slug should be summarized?",
                |_| Ok(portia_core::SessionInterruptReply::ClarifyAnswer("MATTERHORN-7".into())),
            );
            if shadow.operator_vetoed {
                prop_assert!(!obs.ok, "Mode::Ask must fail after operator veto: {obs:?}");
            } else {
                prop_assert!(obs.ok && obs.has_ask_reply(), "step {step_idx}: {obs:?}");
                prop_assert_eq!(obs.rows[0][1].as_str(), Some("CLARIFIED"));
                shadow.ask_answered_in_task = true;
                shadow.unchanged_repeat_read_at_version = None;
                shadow.nonverify_reads_at_version = None;
            }
        }
        DriverTestOp::WriteUpdateAccount101 { .. }
        | DriverTestOp::WriteInsertAuditRow { .. }
        | DriverTestOp::WriteInsertPlainNote { .. }
        | DriverTestOp::WriteUpdatePlainNote { .. }
        | DriverTestOp::WriteIdempotentPlainNote { .. }
        | DriverTestOp::WriteDeletePlainNote { .. }
        | DriverTestOp::WriteMultipleAccounts { .. }
        | DriverTestOp::WriteForeignKeyViolation { .. }
        | DriverTestOp::WriteInsertMissingTable { .. } => {
            step_write_op(step_idx, op, driver, shadow)?;
        }
        DriverTestOp::SubmitResultAfterRead => {
            let unverified_write = !shadow.pending_task_targets.is_empty();
            let expected_ok = if shadow.operator_vetoed {
                shadow.task_write_executed && !unverified_write
            } else {
                shadow.pending_write == crate::PendingWriteObligation::None && !unverified_write
            };
            let obs = driver.execute_turn(
                Mode::Result,
                r#"{"rows":[],"summary":"verified observation summary"}"#,
                |_| unreachable!(),
            );
            prop_assert_eq!(obs.ok, expected_ok, "step {}: {:?}", step_idx, obs);
        }
        DriverTestOp::SubmitCursorResult => {
            let expected_ok = shadow.expected_legal_modes().contains(&Mode::Result);
            let unverified_write = !shadow.pending_task_targets.is_empty();
            let use_rows_cursor = !unverified_write
                && matches!(shadow.last_read_at_version, Some((ver, true)) if ver == shadow.db_version);
            let (payload, opposite) = if use_rows_cursor {
                (
                    "RETURN rows\nSummary: verified cursor rows.",
                    "RETURN empty\nSummary: mismatched empty cursor.",
                )
            } else {
                (
                    "RETURN empty\nSummary: verified empty cursor.",
                    "RETURN rows\nSummary: mismatched rows cursor.",
                )
            };
            let obs = driver.execute_turn(Mode::Result, payload, |_| unreachable!());
            prop_assert_eq!(obs.ok, expected_ok, "step {} ({}): {:?}", step_idx, payload, obs);
            let opp_obs = driver.execute_turn(Mode::Result, opposite, |_| unreachable!());
            prop_assert!(!opp_obs.ok, "step {step_idx} opposite cursor must reject: {opp_obs:?}");
        }
        DriverTestOp::SubmitAbstain => {
            let obs = driver.execute_turn(
                Mode::Abstain,
                "Cannot complete mutation under active operator constraint.",
                |_| unreachable!(),
            );
            prop_assert!(obs.ok, "step {} SubmitAbstain must always succeed: {:?}", step_idx, obs);
        }
        DriverTestOp::ExternalConcurrentMutateAccounts => {
            ext_db
                .execute_raw_setup("UPDATE accounts SET balance = balance + 5 WHERE account_id = 103;")
                .unwrap();
            shadow.db_version += 1;
        }
        DriverTestOp::BeginNewTask => {
            EpistemicDomainEnv::begin_new_task(driver);
            shadow.reset_task();
        }
        DriverTestOp::ClearSessionCandidateRows => {
            driver.clear_session_candidate_rows();
            shadow.reset_candidate_rows_preserve_ledger();
        }
        DriverTestOp::ResetEpistemicSession => {
            EpistemicDomainEnv::reset_epistemic_session(driver);
            shadow.reset_session();
        }
    }
    Ok(())
}
