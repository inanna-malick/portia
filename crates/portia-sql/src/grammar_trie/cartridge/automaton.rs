//! Causal, prompt-blind (`∀prompt`-parametric) [`EpistemicSqlGrammarCartridge`] for progressive
//! SQL catalog discovery and out-of-context `[MODE: WRITE]` confirmation ().

use std::collections::BTreeSet;

use portia_core::{TableSchema, WriteConfirmState};

pub use super::span_grammar::{
    compile_epistemic_span_grammar, sealed_mode_empty_payload_spec,
};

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

/// Per-task causal observation phase (`|Type| == |ValidStates|`), reset at `begin_new_task()`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TaskEpistemicPhase {
    /// Start of a task (`task_probes_executed == 0 && !data_observed && !write_rolled_back`), on
    /// either a cold session or a warm multi-turn REPL follow-up (`begin_new_task()`).
    #[default]
    TaskStart,
    /// At least one `Mode::Probe` (`SHOW TABLES` / `DESCRIBE`) has executed in this task,
    /// and no `Mode::Read` or `Mode::Write` has executed yet.
    Probing,
    /// A transactional `Mode::Write` attempt failed and rolled back cleanly via `SAVEPOINT`
    /// (`MaxWriteRowsExceeded`, `CHECK`, `FOREIGN KEY`, etc.) with zero `Mode::Read` or committed
    /// `Mode::Write` yet: unseals `Mode::Abstain` and `Mode::Ask` while keeping `Mode::Result` sealed!
    WriteRolledBack,
    /// At least one `Mode::Read` (`SELECT`) succeeded or a `Mode::Write` committed in this task
    /// (`db_reads_executed > 0 || has_committed_write`).
    DataObserved,
}

impl TaskEpistemicPhase {
    #[must_use]
    pub const fn from_task_counts(task_probes_executed: u64, data_observed: bool) -> Self {
        Self::from_task_state(task_probes_executed, data_observed, false)
    }

    #[must_use]
    pub const fn from_task_state(
        task_probes_executed: u64,
        data_observed: bool,
        write_rolled_back: bool,
    ) -> Self {
        if data_observed {
            Self::DataObserved
        } else if write_rolled_back {
            Self::WriteRolledBack
        } else if task_probes_executed > 0 {
            Self::Probing
        } else {
            Self::TaskStart
        }
    }

    #[must_use]
    pub const fn is_task_start(self) -> bool {
        matches!(self, Self::TaskStart)
    }

    #[must_use]
    pub const fn is_probing(self) -> bool {
        matches!(self, Self::Probing)
    }

    #[must_use]
    pub const fn has_rolled_back_write(self) -> bool {
        matches!(self, Self::WriteRolledBack)
    }

    #[must_use]
    pub const fn has_observed_data(self) -> bool {
        matches!(self, Self::DataObserved)
    }
}

/// Causal, prompt-blind (`∀prompt`-parametric) Epistemic SQL Grammar Cartridge.
///
/// - When `write_confirm` is [`WriteConfirmState::OperatorVetoed`], `Mode::Write`, `Mode::Ask`,
///   and `Mode::Result` are sealed, while `Mode::Probe`, `Mode::Read`, and `Mode::Abstain` remain
///   legal.
/// - During [`TaskEpistemicPhase::Probing`] (`task_probes_executed > 0 && !data_observed`),
///   premature exits (`Mode::Result`, `Mode::Ask`, and writable non-vetoed `Mode::Abstain`) are
///   sealed until a `Mode::Read` (`SELECT`) or committed `Mode::Write` observes table data (or
///   the discovered catalog is genuinely empty). A probed CHECK constraint also permits abstention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpistemicSqlGrammarCartridge<'a> {
    pub dialect: crate::SqlDialectKind,
    pub all_table_names: &'a [String],
    pub catalog: CatalogDiscovery<'a>,
    pub task_phase: TaskEpistemicPhase,
    pub write_confirm: WriteConfirmState,
    pub mutability: SessionMutability,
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

    /// `Mode::Write` requires a writable session, at least one probed schema, and
    /// `WriteConfirmState::Ready`.
    #[must_use]
    pub fn write_legal(&self) -> bool {
        !self.mutability.is_read_only()
            && !self.probed_schemas().is_empty()
            && !self.write_confirm.is_vetoed()
    }

    /// `Mode::Ask` is legal at task start (`R0` cold or warm chitchat) and after `DataObserved`
    /// (`R6` ambiguous candidate rows), while sealed in the mid-task `Probing` window and after
    /// `OperatorVetoed`.
    #[must_use]
    pub const fn ask_available(&self) -> bool {
        !self.write_confirm.is_vetoed()
            && (self.task_phase.is_task_start()
                || self.task_phase.has_observed_data()
                || self.task_phase.has_rolled_back_write())
    }

    /// `Mode::Result` requires `DataObserved` on at least one probed schema (unless the catalog
    /// was discovered genuinely empty) and is sealed when `OperatorVetoed` is latched.
    #[must_use]
    pub fn result_legal(&self) -> bool {
        if self.write_confirm.is_vetoed() {
            return false;
        }
        if self.is_empty_discovered_catalog() {
            return true;
        }
        !self.probed_schemas().is_empty() && self.task_phase.has_observed_data()
    }

    /// `Mode::Abstain` is legal when `OperatorVetoed` (`R7b`), when `ReadOnly` (`R7c`), when the
    /// catalog is empty, after DESCRIBE exposes a CHECK constraint, after a rolled-back `Mode::Write` constraint/cap error, or once
    /// `DataObserved` holds (`R5` 0-row `SELECT` or `R7a` FK/`CHECK` diagnostic `SELECT` witness).
    #[must_use]
    pub fn abstain_legal(&self) -> bool {
        self.write_confirm.is_vetoed()
            || self.mutability.is_read_only()
            || self.is_empty_discovered_catalog()
            || self
                .probed_schemas()
                .iter()
                .any(|schema| !schema.check_constraints.is_empty())
            || self.task_phase.has_observed_data()
            || self.task_phase.has_rolled_back_write()
    }
}

impl portia_core::relay::PayloadGrammarAutomaton for EpistemicSqlGrammarCartridge<'_> {
    fn legal_modes(&self) -> Vec<portia_core::Mode> {
        use portia_core::Mode;
        let has_probed = !self.probed_schemas().is_empty();
        let mut modes = Vec::with_capacity(6);
        if self.probe_available() {
            modes.push(Mode::Probe);
        }
        if has_probed {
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
