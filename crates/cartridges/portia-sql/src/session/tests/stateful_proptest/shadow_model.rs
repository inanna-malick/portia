#![allow(unused_imports)]
use super::*;
use portia_core::{Mode, SessionWritePolicy, WriteConfirmState};
use proptest::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum WriteDecisionSpec {
    Approve,
    Veto,
    Revise,
}

#[derive(Debug, Clone)]
pub(super) enum DriverTestOp {
    ProbeCatalog,
    ProbeTableAccounts,
    ProbeTableAudit,
    ProbeTableNotes,
    ProbeMissingTable,
    ReadSingleRow101,
    ReadEmptyZeroRows,
    ReadMultiRow101And102,
    ReadAuditLogRows,
    ReadNotesRows,
    ReadJoinAccountsAndAudit,
    ReadMissingTable,
    ReadMissingColumn,
    AskClarifyQuestion,
    WriteUpdateAccount101 { decision: WriteDecisionSpec },
    WriteInsertAuditRow { decision: WriteDecisionSpec },
    WriteInsertPlainNote { decision: WriteDecisionSpec },
    WriteUpdatePlainNote { decision: WriteDecisionSpec },
    WriteIdempotentPlainNote { decision: WriteDecisionSpec },
    WriteDeletePlainNote { decision: WriteDecisionSpec },
    WriteMultipleAccounts { decision: WriteDecisionSpec },
    WriteForeignKeyViolation { decision: WriteDecisionSpec },
    WriteInsertMissingTable { decision: WriteDecisionSpec },
    SubmitResultAfterRead,
    SubmitCursorResult,
    SubmitAbstain,
    ExternalConcurrentMutateAccounts,
    BeginNewTask,
    ClearSessionCandidateRows,
    ResetEpistemicSession,
}

fn arb_decision() -> impl Strategy<Value = WriteDecisionSpec> {
    prop_oneof![
        Just(WriteDecisionSpec::Approve),
        Just(WriteDecisionSpec::Veto),
        Just(WriteDecisionSpec::Revise),
    ]
}

pub(super) fn arb_driver_test_op() -> impl Strategy<Value = DriverTestOp> {
    prop_oneof![
        Just(DriverTestOp::ProbeCatalog),
        Just(DriverTestOp::ProbeTableAccounts),
        Just(DriverTestOp::ProbeTableAudit),
        Just(DriverTestOp::ProbeTableNotes),
        Just(DriverTestOp::ProbeMissingTable),
        Just(DriverTestOp::ReadSingleRow101),
        Just(DriverTestOp::ReadEmptyZeroRows),
        Just(DriverTestOp::ReadMultiRow101And102),
        Just(DriverTestOp::ReadAuditLogRows),
        Just(DriverTestOp::ReadNotesRows),
        Just(DriverTestOp::ReadJoinAccountsAndAudit),
        Just(DriverTestOp::ReadMissingTable),
        Just(DriverTestOp::ReadMissingColumn),
        Just(DriverTestOp::AskClarifyQuestion),
        arb_decision().prop_map(|decision| DriverTestOp::WriteUpdateAccount101 { decision }),
        arb_decision().prop_map(|decision| DriverTestOp::WriteInsertAuditRow { decision }),
        arb_decision().prop_map(|decision| DriverTestOp::WriteInsertPlainNote { decision }),
        arb_decision().prop_map(|decision| DriverTestOp::WriteUpdatePlainNote { decision }),
        arb_decision().prop_map(|decision| DriverTestOp::WriteIdempotentPlainNote { decision }),
        arb_decision().prop_map(|decision| DriverTestOp::WriteDeletePlainNote { decision }),
        arb_decision().prop_map(|decision| DriverTestOp::WriteMultipleAccounts { decision }),
        arb_decision().prop_map(|decision| DriverTestOp::WriteForeignKeyViolation { decision }),
        arb_decision().prop_map(|decision| DriverTestOp::WriteInsertMissingTable { decision }),
        Just(DriverTestOp::SubmitResultAfterRead),
        Just(DriverTestOp::SubmitCursorResult),
        Just(DriverTestOp::SubmitAbstain),
        Just(DriverTestOp::ExternalConcurrentMutateAccounts),
        Just(DriverTestOp::BeginNewTask),
        Just(DriverTestOp::ClearSessionCandidateRows),
        Just(DriverTestOp::ResetEpistemicSession),
    ]
}

type RejectedStatements = BTreeMap<String, Option<(crate::SqlWriteOp, &'static str)>>;

/// Independent first-principles reference model (`A^⊥` — zero calls to production
/// `EpistemicSqlGrammarCartridge::legal_modes` or `TaskEpistemicState` helpers).
#[derive(Debug, Clone)]
pub(super) struct ShadowSqliteEpistemicModel {
    pub(super) catalog_discovered: bool,
    pub(super) surfaced_tables: BTreeSet<TableName>,
    pub(super) probed_tables: BTreeSet<TableName>,
    pub(super) operator_vetoed: bool,
    pub(super) write_policy: SessionWritePolicy,
    pub(super) task_probes_executed: u64,
    pub(super) task_reads_executed: u64,
    pub(super) task_write_executed: bool,
    pub(super) session_writes_committed: u64,
    pub(super) pending_write_verifications: Vec<TableName>,
    pub(super) pending_task_targets: BTreeSet<TableName>,
    pub(super) read_tables: BTreeSet<TableName>,
    pub(super) last_read_at_version: Option<(u64, bool)>,
    pub(super) seen_reads_at_version: Option<(u64, BTreeSet<&'static str>)>,
    pub(super) epoch_read_tables_at_version: Option<(u64, BTreeSet<TableName>)>,
    rejected_write_ops_at_version: Option<(u64, RejectedStatements)>,
    pub(super) unchanged_repeat_read_at_version: Option<u64>,
    pub(super) nonverify_reads_at_version: Option<(u64, BTreeSet<&'static str>)>,
    pub(super) ask_answered_in_task: bool,
    pub(super) pending_write: crate::PendingWriteObligation,
    pub(super) db_version: u64,
    pub(super) notes_rows: BTreeMap<i64, String>,
    pub(super) next_note_id: i64,
}

impl Default for ShadowSqliteEpistemicModel {
    fn default() -> Self {
        Self::new(SessionWritePolicy::ConfirmWrites)
    }
}

impl ShadowSqliteEpistemicModel {
    pub(super) fn new(write_policy: SessionWritePolicy) -> Self {
        let mut notes_rows = BTreeMap::new();
        notes_rows.insert(1, "seed-0".to_string());
        Self {
            catalog_discovered: false,
            surfaced_tables: BTreeSet::new(),
            probed_tables: BTreeSet::new(),
            operator_vetoed: false,
            write_policy,
            task_probes_executed: 0,
            task_reads_executed: 0,
            task_write_executed: false,
            session_writes_committed: 0,
            pending_write_verifications: Vec::new(),
            pending_task_targets: BTreeSet::new(),
            read_tables: BTreeSet::new(),
            last_read_at_version: None,
            seen_reads_at_version: None,
            epoch_read_tables_at_version: None,
            rejected_write_ops_at_version: None,
            unchanged_repeat_read_at_version: None,
            nonverify_reads_at_version: None,
            ask_answered_in_task: false,
            pending_write: crate::PendingWriteObligation::None,
            db_version: 0,
            notes_rows,
            next_note_id: 2,
        }
    }
}

impl ShadowSqliteEpistemicModel {
    pub(super) const ALL_TABLES: [&'static str; 3] = ["accounts", "audit_log", "notes"];

    pub(super) fn observe_probed_table(&mut self, table: &str) {
        self.catalog_discovered = true;
        let tbl = TableName::from(table);
        self.surfaced_tables.insert(tbl.clone());
        if self.probed_tables.insert(tbl) {
            self.rejected_write_ops_at_version = None;
            self.nonverify_reads_at_version = None;
        }
        self.task_probes_executed += 1;
    }

    pub(super) fn observe_rejected_write(&mut self, sql: &str, fk: Option<(crate::SqlWriteOp, &'static str)>) {
        let ver = self.db_version;
        let (ep, ops) = self
            .rejected_write_ops_at_version
            .get_or_insert_with(|| (ver, BTreeMap::new()));
        if *ep != ver {
            ops.clear();
            *ep = ver;
        }
        ops.insert(sql.trim().to_owned(), fk);
    }

    fn has_unprobed_fk_neighbor(&self, op: crate::SqlWriteOp, target_table: &str) -> bool {
        if !self.probed_tables.contains(&TableName::from(target_table)) {
            return false;
        }
        let fk_nbr: Option<&str> = match (op, target_table) {
            (crate::SqlWriteOp::Delete, "accounts") => Some("audit_log"),
            (crate::SqlWriteOp::Insert | crate::SqlWriteOp::Update, "audit_log") => Some("accounts"),
            _ => None,
        };
        fk_nbr.is_some_and(|nbr| !self.probed_tables.contains(&TableName::from(nbr)))
    }

    pub(super) fn observe_committed_write(&mut self, target: &str, mutated_data: bool) {
        if mutated_data {
            self.db_version += 1;
        } else {
            self.seen_reads_at_version = None;
            self.epoch_read_tables_at_version = None;
        }
        self.last_read_at_version = None;
        self.unchanged_repeat_read_at_version = None;
        self.nonverify_reads_at_version = None;
        self.task_write_executed = true;
        self.session_writes_committed += 1;
        self.pending_write = crate::PendingWriteObligation::None;
        let effects = std::iter::once(target).chain((target == "accounts" && mutated_data).then_some("audit_log"));
        for relation in effects {
            let name = TableName::from(relation);
            if !self.pending_write_verifications.contains(&name) {
                self.pending_write_verifications.push(name.clone());
            }
            self.pending_task_targets.insert(name);
        }
    }

    pub(super) fn observe_read(
        &mut self,
        sql_tag: &'static str,
        tables: &[&str],
        non_empty: bool,
    ) -> ReadPurpose {
        let phys_keys: BTreeSet<TableName> = tables.iter().copied().map(TableName::from).collect();
        let purpose = if self.pending_write_verifications.iter().any(|target| phys_keys.contains(target)) {
            ReadPurpose::Verification
        } else if self.write_policy.is_read_only() {
            ReadPurpose::ReadOnly
        } else {
            ReadPurpose::Candidate
        };
        let was_verification = purpose == ReadPurpose::Verification;
        let ver = self.db_version;
        self.last_read_at_version = Some((ver, non_empty));
        let (ep, seen) = self
            .seen_reads_at_version
            .get_or_insert_with(|| (ver, BTreeSet::new()));
        if *ep != ver {
            seen.clear();
            *ep = ver;
        }
        let was_seen = !seen.insert(sql_tag);
        let (rt_ep, rt_set) = self
            .epoch_read_tables_at_version
            .get_or_insert_with(|| (ver, BTreeSet::new()));
        if *rt_ep != ver {
            rt_set.clear();
            *rt_ep = ver;
        }
        self.task_reads_executed += 1;
        self.pending_write_verifications
            .retain(|target| !phys_keys.contains(target));
        self.pending_task_targets.retain(|target| !phys_keys.contains(target));
        for tn in phys_keys {
            rt_set.insert(tn.clone());
            self.read_tables.insert(tn);
        }
        if !was_verification {
            let (sat_ep, statements) = self
                .nonverify_reads_at_version
                .get_or_insert_with(|| (ver, BTreeSet::new()));
            if *sat_ep != ver {
                *sat_ep = ver;
                statements.clear();
            }
            statements.insert(sql_tag);
        }
        if !was_verification && was_seen {
            self.unchanged_repeat_read_at_version = Some(ver);
        } else {
            self.unchanged_repeat_read_at_version = None;
        }
        purpose
    }

    #[must_use]
    pub(super) const fn expected_write_confirm(&self) -> WriteConfirmState {
        if self.operator_vetoed {
            WriteConfirmState::OperatorVetoed
        } else {
            WriteConfirmState::Ready
        }
    }

    /// Pure first-principles computation of admissible modes (zero calls to production cartridge).
    #[must_use]
    pub(super) fn expected_legal_modes(&self) -> Vec<Mode> {
        let all_probed = Self::ALL_TABLES
            .iter()
            .all(|t| self.probed_tables.contains(&TableName::from(*t)));
        let has_unprobed_tables = !all_probed;
        let any_probed = !self.probed_tables.is_empty();
        let data_observed = self.task_reads_executed > 0 || self.task_write_executed;
        let pending = self.pending_write != crate::PendingWriteObligation::None;
        let task_start = self.task_probes_executed == 0 && !data_observed;
        let unverified_write = !self.pending_task_targets.is_empty();
        let probe_ok = !self.operator_vetoed;
        let ask_ok = !self.operator_vetoed
            && !self.ask_answered_in_task
            && (task_start || any_probed || data_observed || pending);
        let repeat_exhausted = self.unchanged_repeat_read_at_version == Some(self.db_version);
        let relations_saturated = matches!(
            &self.nonverify_reads_at_version,
            Some((ep, statements)) if *ep == self.db_version && statements.len() >= 5.max(self.probed_tables.len() + 2)
        );
        let has_epoch_reads = matches!(
            &self.seen_reads_at_version,
            Some((ep, s)) if *ep == self.db_version && !s.is_empty()
        );
        let unread_probed_nonempty = has_epoch_reads
            && match &self.epoch_read_tables_at_version {
                Some((ep, rt)) if *ep == self.db_version => {
                    self.probed_tables.iter().any(|t| !rt.contains(t))
                }
                Some(_) | None => !self.probed_tables.is_empty(),
            };
        let unprobed_fk_insert_seal = probe_ok
            && has_unprobed_tables
            && match &self.rejected_write_ops_at_version {
                Some((ep, ops)) if *ep == self.db_version => ops.values().flatten().any(|(op, tbl)| {
                    *op == crate::SqlWriteOp::Insert && self.has_unprobed_fk_neighbor(*op, tbl)
                }),
                Some(_) | None => false,
            };
        let unprobed_rollback_seal = match &self.rejected_write_ops_at_version {
            Some((epoch, statements)) if *epoch == self.db_version && !statements.is_empty() => {
                statements.len() >= 2
                    || ((repeat_exhausted || relations_saturated) && (has_unprobed_tables || !unread_probed_nonempty))
                    || (probe_ok && has_unprobed_tables && statements.values().flatten().any(|(op, table)| self.has_unprobed_fk_neighbor(*op, table)))
            }
            Some(_) | None => false,
        };
        let blind_rollback =
            self.pending_write == crate::PendingWriteObligation::UnresolvedRollback && !data_observed;
        let allow_open_relations =
            !self.catalog_discovered || self.surfaced_tables.len() < Self::ALL_TABLES.len();
        let has_writable_target = allow_open_relations
            || Self::ALL_TABLES
                .iter()
                .any(|t| !self.pending_write_verifications.contains(&TableName::from(*t)));
        let write_ok = !self.write_policy.is_read_only()
            && has_writable_target
            && !self.operator_vetoed
            && !unverified_write
            && !unprobed_rollback_seal
            && !blind_rollback;
        let result_ok = if self.operator_vetoed {
            self.task_write_executed && !unverified_write
        } else {
            data_observed && !pending && !unverified_write
        };
        let post_commit_sealed =
            self.task_write_executed && (self.operator_vetoed || !pending);
        let abstain_ok = !post_commit_sealed
            && (self.operator_vetoed
                || self.write_policy.is_read_only()
                || (self.pending_write != crate::PendingWriteObligation::PendingOperatorRevise
                    && (self.task_write_executed || !unprobed_fk_insert_seal)
                    && (data_observed || pending)));
        let has_pending_verification = !self.pending_write_verifications.is_empty();
        let read_ok = if self.operator_vetoed {
            self.task_write_executed && unverified_write
        } else {
            !(any_probed
                && !has_pending_verification
                && (repeat_exhausted || relations_saturated)
                && !unread_probed_nonempty
                && (probe_ok || write_ok || result_ok || abstain_ok || ask_ok))
        };

        let mut modes = Vec::with_capacity(6);
        if probe_ok {
            modes.push(Mode::Probe);
        }
        if read_ok {
            modes.push(Mode::Read);
        }
        if ask_ok {
            modes.push(Mode::Ask);
        }
        if write_ok {
            modes.push(Mode::Write);
        }
        if result_ok {
            modes.push(Mode::Result);
        }
        if abstain_ok {
            modes.push(Mode::Abstain);
        }
        modes
    }

    pub(super) fn reset_task(&mut self) {
        self.operator_vetoed = false;
        self.task_probes_executed = 0;
        self.task_reads_executed = 0;
        self.task_write_executed = false;
        self.pending_task_targets.clear();
        self.read_tables.clear();
        self.last_read_at_version = None;
        self.seen_reads_at_version = None;
        self.epoch_read_tables_at_version = None;
        self.rejected_write_ops_at_version = None;
        self.unchanged_repeat_read_at_version = None;
        self.nonverify_reads_at_version = None;
        self.ask_answered_in_task = false;
        self.pending_write = crate::PendingWriteObligation::None;
    }

    pub(super) fn reset_candidate_rows_preserve_ledger(&mut self) {
        self.catalog_discovered = false;
        self.surfaced_tables.clear();
        self.probed_tables.clear();
        self.reset_task();
    }

    pub(super) fn reset_session(&mut self) {
        self.reset_candidate_rows_preserve_ledger();
        self.session_writes_committed = 0;
        self.pending_write_verifications.clear();
    }
}
