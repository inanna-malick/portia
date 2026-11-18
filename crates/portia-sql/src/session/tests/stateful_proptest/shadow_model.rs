#![allow(unused_imports)]
use super::*;
use portia_core::{Mode, WriteConfirmState};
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
    ReadSingleRow101,
    ReadEmptyZeroRows,
    ReadMultiRow101And102,
    ReadJoinAccountsAndAudit,
    AskClarifyQuestion,
    SetYolo(bool),
    SetReadOnly(bool),
    WriteUpdateAccount101 { decision: WriteDecisionSpec },
    WriteInsertAuditRow { decision: WriteDecisionSpec },
    WriteInsertPlainNote { decision: WriteDecisionSpec },
    WriteUpdatePlainNote { decision: WriteDecisionSpec },
    WriteDeletePlainNote { decision: WriteDecisionSpec },
    WriteExceedRowBudget { decision: WriteDecisionSpec },
    WriteForeignKeyViolation { decision: WriteDecisionSpec },
    SubmitResultAfterRead,
    SubmitAbstain,
    ExternalConcurrentMutateAccounts,
    BeginNewTask,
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
        Just(DriverTestOp::ReadSingleRow101),
        Just(DriverTestOp::ReadEmptyZeroRows),
        Just(DriverTestOp::ReadMultiRow101And102),
        Just(DriverTestOp::ReadJoinAccountsAndAudit),
        Just(DriverTestOp::AskClarifyQuestion),
        any::<bool>().prop_map(DriverTestOp::SetYolo),
        any::<bool>().prop_map(DriverTestOp::SetReadOnly),
        arb_decision().prop_map(|decision| DriverTestOp::WriteUpdateAccount101 { decision }),
        arb_decision().prop_map(|decision| DriverTestOp::WriteInsertAuditRow { decision }),
        arb_decision().prop_map(|decision| DriverTestOp::WriteInsertPlainNote { decision }),
        arb_decision().prop_map(|decision| DriverTestOp::WriteUpdatePlainNote { decision }),
        arb_decision().prop_map(|decision| DriverTestOp::WriteDeletePlainNote { decision }),
        arb_decision().prop_map(|decision| DriverTestOp::WriteExceedRowBudget { decision }),
        arb_decision().prop_map(|decision| DriverTestOp::WriteForeignKeyViolation { decision }),
        Just(DriverTestOp::SubmitResultAfterRead),
        Just(DriverTestOp::SubmitAbstain),
        Just(DriverTestOp::ExternalConcurrentMutateAccounts),
        Just(DriverTestOp::BeginNewTask),
        Just(DriverTestOp::ResetEpistemicSession),
    ]
}

/// Independent first-principles reference model (`A^⊥` — zero calls to production
/// `EpistemicSqlGrammarCartridge::legal_modes` or `TaskEpistemicState` helpers).
#[derive(Debug, Clone)]
pub(super) struct ShadowSqliteEpistemicModel {
    pub(super) catalog_discovered: bool,
    pub(super) probed_tables: BTreeSet<TableName>,
    pub(super) operator_vetoed: bool,
    pub(super) yolo: bool,
    pub(super) read_only: bool,
    pub(super) task_probes_executed: u64,
    pub(super) task_reads_executed: u64,
    pub(super) task_write_executed: bool,
    pub(super) pending_write: crate::PendingWriteObligation,
    pub(super) db_version: u64,
    pub(super) notes_rows: BTreeMap<i64, String>,
    pub(super) next_note_id: i64,
}

impl Default for ShadowSqliteEpistemicModel {
    fn default() -> Self {
        let mut notes_rows = BTreeMap::new();
        notes_rows.insert(1, "seed-0".to_string());
        Self {
            catalog_discovered: false,
            probed_tables: BTreeSet::new(),
            operator_vetoed: false,
            yolo: false,
            read_only: false,
            task_probes_executed: 0,
            task_reads_executed: 0,
            task_write_executed: false,
            pending_write: crate::PendingWriteObligation::None,
            db_version: 0,
            notes_rows,
            next_note_id: 2,
        }
    }
}

impl ShadowSqliteEpistemicModel {
    const ALL_TABLES: [&'static str; 3] = ["accounts", "audit_log", "notes"];

    pub(super) fn observe_probed_table(&mut self, table: &str) {
        self.catalog_discovered = true;
        self.probed_tables.insert(TableName::from(table));
        self.task_probes_executed += 1;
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
        let any_probed = !self.probed_tables.is_empty();
        let data_observed = self.task_reads_executed > 0 || self.task_write_executed;
        let pending = self.pending_write != crate::PendingWriteObligation::None;
        let task_start = self.task_probes_executed == 0 && !data_observed;
        // Even after OperatorVetoed, Probe and Read remain legal!
        let probe_ok = !self.catalog_discovered || !all_probed;
        let ask_ok = !self.operator_vetoed && (task_start || data_observed || pending);
        let write_ok = any_probed && !self.read_only && !self.operator_vetoed;
        let result_ok = any_probed && data_observed && !self.operator_vetoed && !pending;
        let abstain_ok =
            self.operator_vetoed || self.read_only || data_observed || pending;

        let mut modes = Vec::with_capacity(6);
        if probe_ok {
            modes.push(Mode::Probe);
        }
        if any_probed {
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
        self.pending_write = crate::PendingWriteObligation::None;
    }
}
