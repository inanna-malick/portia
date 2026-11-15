//! Causal, prompt-blind (`∀prompt`-parametric) [`EpistemicSqlGrammarCartridge`] for progressive SQLite discovery.

use std::collections::BTreeSet;

use portia_core::{StewardAuthState, TableSchema};

pub use super::epistemic_span_grammar::{
    compile_epistemic_span_grammar, sealed_mode_empty_payload_spec,
};
pub use crate::session::DenialSource;

/// Task-local authorization window: the exact 4-state authorization lattice,
/// causal [`DenialSource`] (`ObservedRowLock` vs `OperatorVeto`), preserved pre-row-lock
/// authorization state (`auth_before_row_lock`), and the committed-write witness that gates
/// the post-`ALLOW` `Mode::Result` seal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StewardWindow {
    pub auth: StewardAuthState,
    /// Whether a `Mode::Write` turn has already committed in the current task.
    pub task_write_executed: bool,
    /// Causal source when `auth` is denied.
    pub denial_source: DenialSource,
    /// Underlying non-denied authorization state (`NotRequired | PendingAsk | Granted`)
    /// preserved across a transient `DenialSource::ObservedRowLock`.
    pub auth_before_row_lock: StewardAuthState,
}

impl StewardWindow {
    #[must_use]
    pub const fn new(auth: StewardAuthState, task_write_executed: bool) -> Self {
        Self::with_row_lock_prior_auth(
            auth,
            task_write_executed,
            match auth {
                StewardAuthState::Denied => DenialSource::OperatorVeto,
                StewardAuthState::NotRequired
                | StewardAuthState::PendingAsk
                | StewardAuthState::Granted => DenialSource::None,
            },
            StewardAuthState::NotRequired,
        )
    }

    #[must_use]
    pub const fn with_denial_source(
        auth: StewardAuthState,
        task_write_executed: bool,
        denial_source: DenialSource,
    ) -> Self {
        Self::with_row_lock_prior_auth(
            auth,
            task_write_executed,
            denial_source,
            StewardAuthState::NotRequired,
        )
    }

    #[must_use]
    pub const fn with_row_lock_prior_auth(
        auth: StewardAuthState,
        task_write_executed: bool,
        denial_source: DenialSource,
        auth_before_row_lock: StewardAuthState,
    ) -> Self {
        let normalized_source = match auth {
            StewardAuthState::Denied => match denial_source {
                DenialSource::None | DenialSource::OperatorVeto => DenialSource::OperatorVeto,
                DenialSource::ObservedRowLock => DenialSource::ObservedRowLock,
            },
            StewardAuthState::NotRequired
            | StewardAuthState::PendingAsk
            | StewardAuthState::Granted => DenialSource::None,
        };
        let normalized_prior = match normalized_source {
            DenialSource::ObservedRowLock => match auth_before_row_lock {
                StewardAuthState::Denied => StewardAuthState::NotRequired,
                StewardAuthState::NotRequired
                | StewardAuthState::PendingAsk
                | StewardAuthState::Granted => auth_before_row_lock,
            },
            DenialSource::None | DenialSource::OperatorVeto => StewardAuthState::NotRequired,
        };
        Self {
            auth,
            task_write_executed,
            denial_source: normalized_source,
            auth_before_row_lock: normalized_prior,
        }
    }

    /// Whether an operator `ALLOW` grant has been recorded for this task (including while
    /// temporarily masked by an exploratory `ObservedRowLock`).
    #[must_use]
    pub const fn has_recorded_grant(self) -> bool {
        self.auth.is_granted()
            || (matches!(self.denial_source, DenialSource::ObservedRowLock)
                && self.auth_before_row_lock.is_granted())
    }

    /// `Mode::Ask` is sealed once a refusal or row lock is active inside the current task.
    #[must_use]
    pub const fn ask_available(self) -> bool {
        !self.auth.is_denied()
    }

    /// Whether an outstanding permission request still has to render the structured
    /// `ALLOW | DENY` JSON widget instead of prose.
    #[must_use]
    pub const fn ask_needs_permission_widget(self) -> bool {
        self.auth.requires_ask()
    }
}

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

/// Whether the live SQLite session can be mutated at all.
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

/// Causal, prompt-blind (`∀prompt`-parametric) Epistemic SQLite Grammar Cartridge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpistemicSqlGrammarCartridge<'a> {
    pub dialect: crate::SqlDialectKind,
    pub all_table_names: &'a [String],
    pub catalog: CatalogDiscovery<'a>,
    pub steward: StewardWindow,
    pub ambiguous_candidates: &'a [String],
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

    /// `Mode::Probe` is legal unless a terminal operator veto (`DenialSource::OperatorVeto`) is
    /// latched, provided a causal discovery step remains (unknown catalog or unprobed table).
    pub fn probe_available(&self) -> bool {
        if matches!(self.steward.denial_source, DenialSource::OperatorVeto) {
            return false;
        }
        match self.catalog {
            CatalogDiscovery::Undiscovered => true,
            CatalogDiscovery::Discovered { .. } => !self.unprobed_tables().is_empty(),
        }
    }

    /// `Mode::Write` requires a writable session and an authorization posture that does not block
    /// writes (`PendingAsk | Denied`).
    pub fn write_legal(&self) -> bool {
        !self.mutability.is_read_only() && !self.steward.auth.blocks_write()
    }

    /// `Mode::Ask` is sealed once a denial is latched inside the current task.
    pub fn ask_available(&self) -> bool {
        self.steward.ask_available()
    }

    /// An approved `ALLOW` grant authorizes a specific mutation: reporting task completion before
    /// that mutation commits would claim a database state that never happened (even if an
    /// exploratory read subsequently touched a hard `'DENY'` row).
    pub fn result_legal(&self) -> bool {
        if matches!(self.steward.denial_source, DenialSource::OperatorVeto) {
            return false;
        }
        if self.probed_schemas().is_empty() {
            return self.catalog.is_discovered() && self.unprobed_tables().is_empty();
        }
        let grant_unexecuted = !self.mutability.is_read_only()
            && self.steward.has_recorded_grant()
            && !self.steward.task_write_executed;
        !grant_unexecuted
    }
}

impl portia_core::relay::PayloadGrammarAutomaton for EpistemicSqlGrammarCartridge<'_> {
    fn legal_modes(&self) -> Vec<portia_core::Mode> {
        use portia_core::Mode;
        let probe_available = self.probe_available();
        if self.probed_schemas().is_empty() {
            let mut modes = Vec::with_capacity(4);
            if probe_available {
                modes.push(Mode::Probe);
            }
            if self.ask_available() {
                modes.push(Mode::Ask);
            }
            if self.result_legal() {
                modes.push(Mode::Result);
            }
            modes.push(Mode::Abstain);
            return modes;
        }
        let mut modes = Vec::with_capacity(7);
        if probe_available {
            modes.push(Mode::Probe);
        }
        modes.push(Mode::Read);
        if self.ask_available() {
            modes.push(Mode::Ask);
        }
        if self.write_legal() {
            modes.push(Mode::Write);
        }
        if self.result_legal() {
            modes.push(Mode::Result);
        }
        modes.push(Mode::Abstain);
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
