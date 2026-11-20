//! Causal, prompt-blind (`∀prompt`-parametric) [`EpistemicSqlGrammarCartridge`] for progressive
//! SQL catalog discovery and out-of-context `[MODE: WRITE]` confirmation ().

use std::collections::BTreeSet;

use portia_core::{TableSchema, WriteConfirmState};

pub use super::span_grammar::{compile_epistemic_span_grammar, sealed_mode_empty_payload_spec};

/// Causal discovery lattice: an undiscovered catalog provably has zero probed schemas, so
/// "catalog not discovered, yet schemas probed" is not representable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CatalogDiscovery<'a> {
    Undiscovered,
    Discovered { probed: &'a [TableSchema] },
}

impl<'a> CatalogDiscovery<'a> {
    #[must_use]
    pub const fn is_discovered(self) -> bool {
        matches!(self, Self::Discovered { .. })
    }

    #[must_use]
    pub const fn probed(self) -> &'a [TableSchema] {
        match self {
            Self::Undiscovered => &[],
            Self::Discovered { probed } => probed,
        }
    }
}

/// Whether the live SQL session can be mutated at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionMutability {
    ReadOnly,
    ReadWrite,
}

impl SessionMutability {
    #[must_use]
    pub const fn is_read_only(self) -> bool {
        matches!(self, Self::ReadOnly)
    }
}

/// How far discovery has advanced within the current task.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DiscoveryPhase {
    #[default]
    TaskStart,
    Probing,
    DataObserved,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PendingWriteObligation {
    #[default]
    None,
    UnresolvedRollback,
    PendingOperatorRevise,
}

/// Orthogonal observations used by both the mode router and the payload grammar.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EpistemicPhaseState {
    pub discovery: DiscoveryPhase,
    pub pending_write: PendingWriteObligation,
    pub write_confirm: WriteConfirmState,
    pub unverified_committed_write: bool,
    pub has_committed_write: bool,
    pub ask_answered_in_task: bool,
    pub unchanged_repeat_read_exhausted: bool,
    pub last_read_nonempty: Option<bool>,
}

/// Causal, prompt-blind (`∀prompt`-parametric) Epistemic SQL Grammar Cartridge.
///
/// - When `write_confirm` is [`WriteConfirmState::OperatorVetoed`], `Mode::Write`, `Mode::Ask`,
///   and `Mode::Result` are sealed, while `Mode::Probe`, `Mode::Read`, and `Mode::Abstain` remain
///   legal.
/// - During [`DiscoveryPhase::Probing`] (`task_probes_executed > 0 && !data_observed`),
///   premature exits (`Mode::Result`, `Mode::Ask`, and writable non-vetoed `Mode::Abstain`) are
///   sealed until a `Mode::Read` (`SELECT`) or committed `Mode::Write` observes table data (or
///   the discovered catalog is genuinely empty). A probed CHECK constraint also permits abstention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpistemicSqlGrammarCartridge<'a> {
    pub dialect: crate::SqlDialectKind,
    pub all_table_names: &'a [String],
    pub catalog: CatalogDiscovery<'a>,
    pub phase: EpistemicPhaseState,
    pub mutability: SessionMutability,
    pub executed_epoch_reads: &'a [String],
    pub rejected_epoch_writes: &'a [String],
}

impl EpistemicSqlGrammarCartridge<'_> {
    #[must_use]
    pub fn probed_schemas(&self) -> &[TableSchema] {
        self.catalog.probed()
    }

    fn probed_table_set(&self) -> BTreeSet<crate::TableName> {
        self.probed_schemas()
            .iter()
            .map(|s| crate::TableName::for_dialect(s.table_name.trim(), self.dialect))
            .collect()
    }

    /// Catalog tables whose `DESCRIBE` / schema layout has not been inspected yet under `self.dialect`.
    pub(super) fn unprobed_tables(&self) -> Vec<&String> {
        let probed = self.probed_table_set();
        self.all_table_names
            .iter()
            .filter(|t| !probed.contains(&crate::TableName::for_dialect(t.trim(), self.dialect)))
            .collect()
    }

    /// True iff `SHOW TABLES` discovered a genuinely empty database (`0` probed and `0` unprobed tables).
    #[must_use]
    pub fn is_empty_discovered_catalog(&self) -> bool {
        self.catalog.is_discovered()
            && self.probed_schemas().is_empty()
            && self.unprobed_tables().is_empty()
    }

    /// `Mode::Probe` is legal whenever a causal discovery step remains (unknown catalog or
    /// unprobed table), even after `WriteConfirmState::OperatorVetoed`.
    #[must_use]
    pub fn probe_available(&self) -> bool {
        match self.catalog {
            CatalogDiscovery::Undiscovered => true,
            CatalogDiscovery::Discovered { .. } => !self.unprobed_tables().is_empty(),
        }
    }

    /// Probed relations not yet referenced by any query in `executed_epoch_reads` at the active
    /// `db_version`. Returns an empty set when `executed_epoch_reads` is empty so pure
    /// `EpistemicPhaseState` callers without SQL history treat `unchanged_repeat_read_exhausted`
    /// as zero remaining unread probed tables.
    #[must_use]
    pub fn unread_probed_tables_after_epoch_reads(&self) -> BTreeSet<crate::TableName> {
        if self.executed_epoch_reads.is_empty() {
            return BTreeSet::new();
        }
        let mut epoch_read_tables = BTreeSet::new();
        for sql in self.executed_epoch_reads {
            if let Ok(crate::bound_sql::BoundSqlStatement::Read(q)) =
                crate::bound_sql::bind_sql_for_dialect(sql, self.dialect, None)
            {
                for tbl in q.referenced_table_strings(self.dialect) {
                    epoch_read_tables.insert(crate::TableName::for_dialect(tbl, self.dialect));
                }
            }
        }
        self.probed_table_set()
            .into_iter()
            .filter(|t| !epoch_read_tables.contains(t))
            .collect()
    }

    /// True iff `Mode::Write` is sealed because catalog discovery is still incomplete
    /// (`probe_available()`) and the active epoch recorded a rolled-back `INSERT`/`DELETE`
    /// (or any rolled-back write after `unchanged_repeat_read_exhausted`) with no new table
    /// probed since the rollback. Preserves single-read `UPDATE` `CHECK` self-repair (`R8c`)
    /// even when distractor/child tables remain unprobed.
    #[must_use]
    pub fn has_unprobed_rollback_seal(&self) -> bool {
        if !self.probe_available() || self.rejected_epoch_writes.is_empty() {
            return false;
        }
        if self.phase.unchanged_repeat_read_exhausted {
            return true;
        }
        self.rejected_epoch_writes.iter().any(|sql| {
            matches!(
                crate::bound_sql::bind_sql_for_dialect(sql, self.dialect, None),
                Ok(crate::bound_sql::BoundSqlStatement::Write(w))
                    if matches!(w.op, crate::SqlWriteOp::Insert | crate::SqlWriteOp::Delete)
            )
        })
    }

    /// `Mode::Read` requires at least one probed relation and seals once an identical
    /// non-verification `SELECT` was just re-observed unchanged at the current `db_version`
    /// with zero unread probed relations — provided at least one sibling mode is legal.
    #[must_use]
    pub fn read_legal(&self) -> bool {
        if self.probed_schemas().is_empty() {
            return false;
        }
        if self.phase.unchanged_repeat_read_exhausted
            && self.unread_probed_tables_after_epoch_reads().is_empty()
            && (self.probe_available()
                || self.write_legal()
                || self.result_legal()
                || self.abstain_legal()
                || self.ask_available())
        {
            return false;
        }
        true
    }

    /// `Mode::Write` requires a writable session, at least one probed writable base table,
    /// `WriteConfirmState::Ready`, no unverified committed write awaiting a `Mode::Read` check,
    /// no blind pre-`DataObserved` rollback (`UnresolvedRollback` before any `Read` succeeded),
    /// and no unprobed-catalog `INSERT`/`DELETE` (or repeat-read-exhausted) rollback latch.
    #[must_use]
    pub fn write_legal(&self) -> bool {
        !self.mutability.is_read_only()
            && self
                .probed_schemas()
                .iter()
                .any(|schema| schema.relation_kind == portia_core::RelationKind::BaseTable)
            && !self.phase.write_confirm.is_vetoed()
            && !self.phase.unverified_committed_write
            && !self.has_unprobed_rollback_seal()
            && (self.phase.pending_write != PendingWriteObligation::UnresolvedRollback
                || matches!(self.phase.discovery, DiscoveryPhase::DataObserved))
    }

    /// `Mode::Ask` is legal at task start (`R0` cold or warm chitchat) and after `DataObserved`
    /// (`R6` ambiguous candidate rows), while sealed in the mid-task `Probing` window, after
    /// `OperatorVetoed`, and for the remainder of the task once an in-task `Ask` was answered.
    #[must_use]
    pub const fn ask_available(&self) -> bool {
        !self.phase.write_confirm.is_vetoed()
            && !self.phase.ask_answered_in_task
            && (matches!(self.phase.discovery, DiscoveryPhase::TaskStart)
                || matches!(self.phase.discovery, DiscoveryPhase::DataObserved)
                || !matches!(self.phase.pending_write, PendingWriteObligation::None))
    }

    /// `Mode::Result` requires `DataObserved` on at least one probed schema (unless the catalog
    /// was discovered genuinely empty) and is sealed when `OperatorVetoed` is latched.
    #[must_use]
    pub fn result_legal(&self) -> bool {
        if self.phase.write_confirm.is_vetoed()
            || self.phase.pending_write != PendingWriteObligation::None
        {
            return false;
        }
        if self.is_empty_discovered_catalog() {
            return true;
        }
        !self.probed_schemas().is_empty()
            && matches!(self.phase.discovery, DiscoveryPhase::DataObserved)
    }

    /// `Mode::Abstain` is legal when `OperatorVetoed` (`R7b`), when `ReadOnly` (`R7c`), when the
    /// catalog is empty, after DESCRIBE exposes a CHECK constraint, after a rolled-back `Mode::Write`
    /// constraint/cap error, or once `DataObserved` holds (`R5` 0-row `SELECT` or `R7a` FK/`CHECK`
    /// diagnostic `SELECT` witness) — unless a clean committed write stands with no pending rollback
    /// or operator veto.
    #[must_use]
    pub fn abstain_legal(&self) -> bool {
        if self.phase.has_committed_write
            && self.phase.pending_write == PendingWriteObligation::None
            && !self.phase.write_confirm.is_vetoed()
        {
            return false;
        }
        self.phase.write_confirm.is_vetoed()
            || self.mutability.is_read_only()
            || self.is_empty_discovered_catalog()
            || self
                .probed_schemas()
                .iter()
                .any(|schema| !schema.check_constraints.is_empty())
            || matches!(self.phase.discovery, DiscoveryPhase::DataObserved)
            || !matches!(self.phase.pending_write, PendingWriteObligation::None)
    }
}

impl portia_core::relay::PayloadGrammarAutomaton for EpistemicSqlGrammarCartridge<'_> {
    fn legal_modes(&self) -> Vec<portia_core::Mode> {
        use portia_core::Mode;
        let mut modes = Vec::with_capacity(6);
        if self.probe_available() {
            modes.push(Mode::Probe);
        }
        if self.read_legal() {
            modes.push(Mode::Read);
        }
        if self.ask_available() {
            modes.push(Mode::Ask);
        }
        if self.write_legal() {
            modes.push(Mode::Write);
        }
        if self.result_legal() {
            modes.push(Mode::Result);
        }
        if self.abstain_legal() {
            modes.push(Mode::Abstain);
        }
        modes
    }

    fn grammar_cartridge_spec(&self, mode: portia_core::Mode) -> portia_core::GrammarCartridgeSpec {
        match compile_epistemic_span_grammar(self, mode) {
            Ok(spec) => spec,
            Err(_) => {
                debug_assert!(
                    !self.legal_modes().contains(&mode),
                    "legal mode {mode:?} failed to compile its span grammar"
                );
                sealed_mode_empty_payload_spec(mode)
            }
        }
    }
}
