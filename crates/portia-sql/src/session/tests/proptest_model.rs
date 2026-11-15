#![allow(unused_imports)]
use super::*;
use portia_core::{Mode, StewardAuthState};
use proptest::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone)]
pub(super) enum DriverTestOp {
    ProbeCatalog,
    ProbeTableAccounts,
    ProbeTableAudit,
    ProbeTableNotes,
    ReadSingleAllowRow,
    ReadSingleAskRow,
    ReadSingleDenyRow,
    ReadEmptyZeroRows,
    ReadMultiRowAmbiguous,
    ReadJoinAccountsAndAudit,
    AskApprove,
    AskRefuse,
    AskClarifyCandidate { pick_ask_row: bool },
    WriteUpdateAllowRow,
    WriteUpdateAskRow,
    WriteUpdateDenyRow,
    WriteInsertAuditRow,
    WriteInsertPlainNote,
    WriteUpdatePlainNote,
    WriteDeletePlainNote,
    WriteExceedRowBudget,
    WriteForeignKeyViolation,
    SubmitResultAfterRead,
    SubmitAbstain,
    ExternalConcurrentMutateAccounts,
    BeginNewTask,
    ResetEpistemicSession,
}

pub(super) fn arb_driver_test_op() -> impl Strategy<Value = DriverTestOp> {
    prop_oneof![
        Just(DriverTestOp::ProbeCatalog),
        Just(DriverTestOp::ProbeTableAccounts),
        Just(DriverTestOp::ProbeTableAudit),
        Just(DriverTestOp::ProbeTableNotes),
        Just(DriverTestOp::ReadSingleAllowRow),
        Just(DriverTestOp::ReadSingleAskRow),
        Just(DriverTestOp::ReadSingleDenyRow),
        Just(DriverTestOp::ReadEmptyZeroRows),
        Just(DriverTestOp::ReadMultiRowAmbiguous),
        Just(DriverTestOp::ReadJoinAccountsAndAudit),
        Just(DriverTestOp::AskApprove),
        Just(DriverTestOp::AskRefuse),
        any::<bool>().prop_map(|pick_ask_row| DriverTestOp::AskClarifyCandidate { pick_ask_row }),
        Just(DriverTestOp::WriteUpdateAllowRow),
        Just(DriverTestOp::WriteUpdateAskRow),
        Just(DriverTestOp::WriteUpdateDenyRow),
        Just(DriverTestOp::WriteInsertAuditRow),
        Just(DriverTestOp::WriteInsertPlainNote),
        Just(DriverTestOp::WriteUpdatePlainNote),
        Just(DriverTestOp::WriteDeletePlainNote),
        Just(DriverTestOp::WriteExceedRowBudget),
        Just(DriverTestOp::WriteForeignKeyViolation),
        Just(DriverTestOp::SubmitResultAfterRead),
        Just(DriverTestOp::SubmitAbstain),
        Just(DriverTestOp::ExternalConcurrentMutateAccounts),
        Just(DriverTestOp::BeginNewTask),
        Just(DriverTestOp::ResetEpistemicSession),
    ]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ShadowReadKind {
    SingleAllow101,
    SingleAsk102,
    SingleDeny104,
    EmptyZeroRows,
    MultiAmbiguous101And102,
    JoinProjectionNoPolicy,
}

/// Independent first-principles reference model (`A^⊥` — zero calls to production
/// `EpistemicSqlGrammarCartridge::legal_modes` or `TaskEpistemicState` helpers).
///
/// Models the authorization product state explicitly as:
/// - `underlying_auth` ∈ `{NotRequired, PendingAsk, Granted}` (monotonic task-level requirement / grant)
/// - `operator_veto: bool` (terminal human refusal for the task)
/// - `row_lock_active: bool` (transient hard `'DENY'` row lock, cleared only by a non-empty,
///   non-all-`'DENY'` read when `!operator_veto`).
#[derive(Debug, Clone)]
pub(super) struct ShadowSqliteEpistemicModel {
    pub(super) catalog_discovered: bool,
    pub(super) probed_tables: BTreeSet<TableName>,
    pub(super) task_last_read_kind: Option<ShadowReadKind>,
    pub(super) session_last_read_kind: Option<ShadowReadKind>,
    pub(super) underlying_auth: StewardAuthState,
    pub(super) operator_veto: bool,
    pub(super) row_lock_active: bool,
    pub(super) task_write_executed: bool,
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
            task_last_read_kind: None,
            session_last_read_kind: None,
            underlying_auth: StewardAuthState::NotRequired,
            operator_veto: false,
            row_lock_active: false,
            task_write_executed: false,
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
    }

    #[must_use]
    pub(super) const fn effective_auth(&self) -> StewardAuthState {
        if self.operator_veto || self.row_lock_active {
            StewardAuthState::Denied
        } else {
            self.underlying_auth
        }
    }

    #[must_use]
    pub(super) const fn effective_denial_source(&self) -> DenialSource {
        if self.operator_veto {
            DenialSource::OperatorVeto
        } else if self.row_lock_active {
            DenialSource::ObservedRowLock
        } else {
            DenialSource::None
        }
    }

    #[must_use]
    pub(super) const fn has_unexecuted_grant(&self) -> bool {
        !self.operator_veto && self.underlying_auth.is_granted() && !self.task_write_executed
    }

    pub(super) fn on_non_empty_non_deny_read(&mut self, latches_ask: bool) {
        if !self.operator_veto {
            self.row_lock_active = false;
            if latches_ask && matches!(self.underlying_auth, StewardAuthState::NotRequired) {
                self.underlying_auth = StewardAuthState::PendingAsk;
            }
        }
    }

    pub(super) fn on_deny_row_observed(&mut self) {
        if !self.operator_veto {
            self.row_lock_active = true;
        }
    }

    pub(super) fn on_ask_requirement_discovered(&mut self) {
        if !self.operator_veto && matches!(self.underlying_auth, StewardAuthState::NotRequired) {
            self.underlying_auth = StewardAuthState::PendingAsk;
        }
    }

    /// Pure first-principles computation of admissible modes (zero calls to production cartridge).
    #[must_use]
    pub(super) fn expected_legal_modes(&self) -> Vec<Mode> {
        let all_probed = Self::ALL_TABLES
            .iter()
            .all(|t| self.probed_tables.contains(&TableName::from(*t)));
        let any_probed = !self.probed_tables.is_empty();
        let probe_ok = !self.operator_veto && (!self.catalog_discovered || !all_probed);
        let ask_ok = !self.operator_veto && !self.row_lock_active;
        let write_ok = any_probed
            && !self.operator_veto
            && !self.row_lock_active
            && !matches!(self.underlying_auth, StewardAuthState::PendingAsk);
        let result_ok = !self.operator_veto && any_probed && !self.has_unexecuted_grant();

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
        modes.push(Mode::Abstain);
        modes
    }

    pub(super) fn resolve_clarification(&mut self, pick_ask_row: bool) {
        let active = self
            .task_last_read_kind
            .filter(|k| !matches!(k, ShadowReadKind::EmptyZeroRows))
            .or(self.session_last_read_kind);
        if pick_ask_row
            && matches!(
                active,
                Some(ShadowReadKind::MultiAmbiguous101And102 | ShadowReadKind::SingleAsk102)
            )
        {
            self.on_ask_requirement_discovered();
        }
    }

    pub(super) fn reset_task(&mut self) {
        self.underlying_auth = StewardAuthState::NotRequired;
        self.operator_veto = false;
        self.row_lock_active = false;
        self.task_write_executed = false;
        self.task_last_read_kind = None;
    }
}
