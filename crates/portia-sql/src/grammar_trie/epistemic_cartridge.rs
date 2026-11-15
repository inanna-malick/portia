//! Causal, prompt-blind (`∀prompt`-parametric) [`EpistemicSqlGrammarCartridge`] for progressive
//! SQL catalog discovery and out-of-context `[MODE: WRITE]` confirmation (`<= 350` LOC).

use std::collections::BTreeSet;

use portia_core::{TableSchema, WriteConfirmState};

pub use super::epistemic_span_grammar::{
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

/// Causal, prompt-blind (`∀prompt`-parametric) Epistemic SQL Grammar Cartridge.
///
/// When `write_confirm` is [`WriteConfirmState::OperatorVetoed`], `Mode::Write`, `Mode::Ask`,
/// and `Mode::Result` are sealed, while `Mode::Probe`, `Mode::Read`, and `Mode::Abstain` remain
/// legal!
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpistemicSqlGrammarCartridge<'a> {
    pub dialect: crate::SqlDialectKind,
    pub all_table_names: &'a [String],
    pub catalog: CatalogDiscovery<'a>,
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

    /// `Mode::Ask` conversational clarification is legal until `OperatorVetoed` is latched.
    #[must_use]
    pub const fn ask_available(&self) -> bool {
        !self.write_confirm.is_vetoed()
    }

    /// `Mode::Result` is sealed when `OperatorVetoed` is latched or before any schema is probed
    /// (unless the catalog is empty and has already been discovered).
    #[must_use]
    pub fn result_legal(&self) -> bool {
        if self.write_confirm.is_vetoed() {
            return false;
        }
        if self.probed_schemas().is_empty() {
            return self.catalog.is_discovered() && self.unprobed_tables().is_empty();
        }
        true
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
        let mut modes = Vec::with_capacity(6);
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
