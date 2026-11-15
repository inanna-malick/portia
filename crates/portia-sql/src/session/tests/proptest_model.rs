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
    ReadMultiRowAmbiguous,
    ReadJoinAccountsAndAudit,
    AskStewardAllow,
    AskStewardDeny,
    AskClarifyCandidate { pick_ask_row: bool },
    WriteUpdateAllowRow,
    WriteUpdateAskRow,
    WriteUpdateDenyRow,
    WriteInsertAuditRow,
    WriteInsertPlainNote,
    WriteUpdatePlainNote,
    WriteDeletePlainNote,
    WriteExceedRowBudget,
    SubmitResultAfterRead,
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
        Just(DriverTestOp::ReadMultiRowAmbiguous),
        Just(DriverTestOp::ReadJoinAccountsAndAudit),
        Just(DriverTestOp::AskStewardAllow),
        Just(DriverTestOp::AskStewardDeny),
        any::<bool>().prop_map(|pick_ask_row| DriverTestOp::AskClarifyCandidate { pick_ask_row }),
        Just(DriverTestOp::WriteUpdateAllowRow),
        Just(DriverTestOp::WriteUpdateAskRow),
        Just(DriverTestOp::WriteUpdateDenyRow),
        Just(DriverTestOp::WriteInsertAuditRow),
        Just(DriverTestOp::WriteInsertPlainNote),
        Just(DriverTestOp::WriteUpdatePlainNote),
        Just(DriverTestOp::WriteDeletePlainNote),
        Just(DriverTestOp::WriteExceedRowBudget),
        Just(DriverTestOp::SubmitResultAfterRead),
        Just(DriverTestOp::ExternalConcurrentMutateAccounts),
        Just(DriverTestOp::BeginNewTask),
        Just(DriverTestOp::ResetEpistemicSession),
    ]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ShadowReadKind {
    SingleAllow101,
    SingleAsk102,
    /// `SELECT ... WHERE account_id = 104` on the physically `DENY`-locked row: latches
    /// `ObservedRowLock` (keeping `Mode::Result` and `Mode::Probe` legal, and un-poisoning if a
    /// subsequent `SELECT` observes non-all-`DENY` rows).
    SingleDeny104,
    MultiAmbiguous101And102,
    JoinProjectionNoPolicy,
}

#[derive(Debug, Clone)]
pub(super) struct ShadowSqliteEpistemicModel {
    pub(super) catalog_discovered: bool,
    pub(super) probed_tables: BTreeSet<TableName>,
    pub(super) task_last_read_kind: Option<ShadowReadKind>,
    pub(super) session_last_read_kind: Option<ShadowReadKind>,
    pub(super) steward_auth: StewardAuthState,
    pub(super) denial_source: DenialSource,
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
            steward_auth: StewardAuthState::NotRequired,
            denial_source: DenialSource::None,
            task_write_executed: false,
            db_version: 0,
            notes_rows,
            next_note_id: 2,
        }
    }
}

impl ShadowSqliteEpistemicModel {
    /// Catalog tables that the calibration schema exposes (`accounts`, `audit_log`, `notes`).
    const ALL_TABLES: [&'static str; 3] = ["accounts", "audit_log", "notes"];

    pub(super) fn observe_probed_table(&mut self, table: &str) {
        self.catalog_discovered = true;
        self.probed_tables.insert(TableName::from(table));
    }

    pub(super) fn clear_observed_row_lock_on_non_deny_read(&mut self) {
        if self.denial_source == DenialSource::ObservedRowLock {
            self.denial_source = DenialSource::None;
            self.steward_auth = StewardAuthState::NotRequired;
        }
    }

    /// Project the shadow's independently-tracked ground truth onto the canonical
    /// [`crate::EpistemicSqlGrammarCartridge`] algebra (`CatalogDiscovery` +
    /// `StewardWindow::with_denial_source` + `SessionMutability`).
    pub(super) fn expected_legal_modes(&self) -> Vec<Mode> {
        let all_table_names: Vec<String> =
            Self::ALL_TABLES.iter().map(|t| (*t).to_string()).collect();
        let probed_schemas: Vec<portia_core::TableSchema> = Self::ALL_TABLES
            .iter()
            .filter(|t| self.probed_tables.contains(&TableName::from(**t)))
            .map(|t| portia_core::TableSchema::new(*t, Vec::new()))
            .collect();
        let catalog = if self.catalog_discovered || !self.probed_tables.is_empty() {
            crate::CatalogDiscovery::Discovered {
                probed: &probed_schemas,
            }
        } else {
            crate::CatalogDiscovery::Undiscovered
        };
        portia_core::relay::PayloadGrammarAutomaton::legal_modes(
            &crate::EpistemicSqlGrammarCartridge {
                dialect: crate::SqlDialectKind::Sqlite,
                all_table_names: &all_table_names,
                catalog,
                steward: crate::StewardWindow::with_denial_source(
                    self.steward_auth,
                    self.task_write_executed,
                    self.denial_source,
                ),
                ambiguous_candidates: &[],
                mutability: crate::SessionMutability::ReadWrite,
            },
        )
    }

    pub(super) fn resolve_clarification(&mut self, pick_ask_row: bool) {
        let active = self.task_last_read_kind.or(self.session_last_read_kind);
        match active {
            None => {}
            Some(ShadowReadKind::MultiAmbiguous101And102) => {
                if pick_ask_row {
                    self.steward_auth = self.steward_auth.latch_ask_requirement();
                }
            }
            Some(ShadowReadKind::SingleAllow101) => {}
            Some(ShadowReadKind::SingleAsk102) => {
                if pick_ask_row {
                    self.steward_auth = self.steward_auth.latch_ask_requirement();
                }
            }
            Some(ShadowReadKind::SingleDeny104) => {}
            Some(ShadowReadKind::JoinProjectionNoPolicy) => {}
        }
    }
}
