//! Causal, prompt-blind (`∀prompt`-parametric) [`EpistemicSqlGrammarCartridge`] for progressive
//! SQL catalog discovery and out-of-context `[MODE: Write]` confirmation ().

use std::collections::BTreeSet;

use anyhow::{bail, Result};
use portia_core::{PriorReadState, ResultPayload, ResultWireCommit, WriteConfirmState};

use crate::schema::TableSchema;

pub use super::span_grammar::{
    compile_epistemic_span_grammar,
    sealed_mode_empty_payload_spec,
};

/// Identifier visibility policy for SQL `.lark` masks and AST binding.
///
/// `OpenDialectValid` removes progressive-discovery training wheels so any syntactically valid,
/// non-reserved SQL table or column identifier is admissible in `DESCRIBE`, `SELECT`, `INSERT`,
/// `UPDATE`, and `DELETE` from Turn 0 while preserving hard `ReadOnly` and `WriteConfirm` gates.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SqlIdentifierScopePolicy {
    /// Legacy training-wheels gate restricting queries/mutations to previously `DESCRIBE`d tables.
    DisclosedOnly,
    /// Training-wheels-off policy admitting all dialect-valid SQL table and column identifiers.
    #[default]
    OpenDialectValid,
}

impl SqlIdentifierScopePolicy {
    #[must_use]
    pub const fn allows_unprobed_identifiers(self) -> bool {
        matches!(self, Self::OpenDialectValid)
    }
}

/// Causal discovery lattice: an undiscovered catalog provably has zero probed schemas, so
/// "catalog not discovered, yet schemas probed" is not representable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CatalogDiscovery<'a> {
    Undiscovered,
    PaginationEligible,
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
            Self::Undiscovered | Self::PaginationEligible => &[],
            Self::Discovered { probed } => probed,
        }
    }
}

pub use portia_sql_types::SessionAccessMode as SessionMutability;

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

/// Backend evidence for a rolled-back statement. SQLite uses a shared extended
/// code for ON DELETE RESTRICT and RAISE in a trigger.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WriteRejection {
    ForeignKey { op: crate::SqlWriteOp, target: crate::TableName },
    SqliteTriggerOrDeleteRestrict { target: crate::TableName },
    Statement,
}

/// Commit and verification evidence within the current task epoch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskCommitState {
    #[default]
    None,
    AwaitingVerification,
    Verified,
}

impl TaskCommitState {
    #[must_use]
    pub const fn has_commit(self) -> bool {
        !matches!(self, Self::None)
    }

    #[must_use]
    pub const fn awaiting_verification(self) -> bool {
        matches!(self, Self::AwaitingVerification)
    }
}

/// Orthogonal observations used by both the mode router and the payload grammar.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EpistemicPhaseState {
    pub discovery: DiscoveryPhase,
    pub pending_write: PendingWriteObligation,
    pub write_confirm: WriteConfirmState,
    pub commit: TaskCommitState,
    pub ask_answered_in_task: bool,
    pub unchanged_repeat_read_exhausted: bool,
    pub epoch_relations_saturated: bool,
    pub prior_read: PriorReadState,
}

impl EpistemicPhaseState {
    fn result_row_bounds(&self) -> (usize, Option<usize>) {
        if self.commit.awaiting_verification() || !self.prior_read.is_last_read_non_empty() {
            (0, Some(0))
        } else {
            (1, None)
        }
    }
}

/// Causal, prompt-blind (`∀prompt`-parametric) Epistemic SQL Grammar Cartridge.
///
/// - An operator veto leaves exactly one mode: `Abstain` without both a task commit and a probed
///   schema, `Read` while that commit awaits verification, or `Result` once it is verified.
/// - During [`DiscoveryPhase::Probing`] (`task_probes_executed > 0 && !data_observed`),
///   premature exits (`Mode::Result` and writable non-vetoed `Mode::Abstain`) are
///   sealed until a `Mode::Read` (`SELECT`), committed `Mode::Write`, or rolled-back `Mode::Write`
///   observes table state (or the discovered catalog is genuinely empty).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpistemicSqlGrammarCartridge<'a> {
    pub dialect: crate::SqlDialectKind,
    pub surfaced_table_names: &'a [String],
    pub has_unsurfaced_tables: bool,
    pub catalog: CatalogDiscovery<'a>,
    pub phase: EpistemicPhaseState,
    pub mutability: SessionMutability,
    pub executed_epoch_reads: &'a [String],
    /// Durable direct targets that must be verified before a repeated mutation.
    pub pending_write_targets: &'a [crate::TableName],
    pub rejected_epoch_writes: &'a [WriteRejection],
}

#[derive(Clone, Copy)]
enum ResultForm<'a> {
    Explicit(&'a EpistemicPhaseState),
    Cursor(&'a EpistemicSqlGrammarCartridge<'a>),
}

impl ResultForm<'_> {
    fn check(self) -> Result<(), &'static str> {
        let phase = match self {
            Self::Explicit(phase) => phase,
            Self::Cursor(cart) => &cart.phase,
        };
        let reason = |explicit, cursor| match self {
            Self::Explicit(_) => explicit,
            Self::Cursor(_) => cursor,
        };
        const CURSOR_VETO: &str = "operator Veto is latched with zero committed writes";
        let vetoed = phase.write_confirm.is_vetoed();
        if phase.commit.awaiting_verification() {
            return Err("Unverified committed write requires verification via Mode::Read before Result");
        }
        if vetoed {
            if !phase.commit.has_commit() {
                return Err(reason(
                    "WriteConfirmationVetoed: operator vetoed [MODE: Write]; Mode::Result is sealed",
                    CURSOR_VETO,
                ));
            }
        } else if phase.pending_write != PendingWriteObligation::None {
            return Err(reason(
                "Pending write must be resolved before Result",
                "a rolled-back or revised write remains unresolved",
            ));
        }

        let observed = phase.discovery == DiscoveryPhase::DataObserved;
        match self {
            Self::Explicit(_) if phase.commit.has_commit() => return Ok(()),
            Self::Cursor(cart) if vetoed => {
                return if cart.probed_schemas().is_empty() {
                    Err("no table schema is currently probed")
                } else {
                    Ok(())
                };
            }
            Self::Cursor(cart) if cart.is_empty_discovered_catalog() => return Ok(()),
            Self::Cursor(cart) if cart.probed_schemas().is_empty() => {
                return Err("no table schema has been probed in this session yet");
            }
            Self::Explicit(_) | Self::Cursor(_) => {}
        }
        if phase.prior_read.is_only_aborted_before_first_row() {
            return Err(reason(
                "IncompleteReadBeforeFirstRow: prior Mode::Read aborted before returning row 0; Mode::Result is sealed",
                "prior SELECT read aborted before materializing row 0",
            ));
        }
        if matches!(self, Self::Cursor(_)) && !observed {
            return Err("no SELECT read or committed write has observed data in the current task");
        }
        Ok(())
    }
}

impl EpistemicSqlGrammarCartridge<'_> {
    #[must_use]
    pub fn probed_schemas(&self) -> &[TableSchema] {
        self.catalog.probed()
    }

    fn probed_table_set(&self) -> BTreeSet<crate::TableName> {
        self.probed_schemas()
            .iter()
            .map(|s| crate::TableName::for_dialect(&s.table_name, self.dialect))
            .collect()
    }

    /// Catalog tables whose `DESCRIBE` / schema layout has not been inspected yet under `self.dialect`.
    pub(super) fn unprobed_tables(&self) -> Vec<&String> {
        let probed = self.probed_table_set();
        self.surfaced_table_names
            .iter()
            .filter(|t| !probed.contains(&crate::TableName::for_dialect(t.as_str(), self.dialect)))
            .collect()
    }

    /// True iff `SHOW TABLES` discovered a genuinely empty database (`0` probed and `0` unprobed tables).
    #[must_use]
    pub fn is_empty_discovered_catalog(&self) -> bool {
        self.catalog.is_discovered()
            && !self.has_unsurfaced_tables
            && self.probed_schemas().is_empty()
            && self.unprobed_tables().is_empty()
    }

    /// `Mode::Probe` is legal whenever a causal discovery step remains (unknown catalog or
    /// unprobed table), unless the operator vetoed the task.
    #[must_use]
    pub fn probe_available(&self) -> bool {
        if self.phase.write_confirm.is_vetoed() { return false; }
        match self.catalog {
            CatalogDiscovery::Undiscovered | CatalogDiscovery::PaginationEligible => true,
            CatalogDiscovery::Discovered { .. } => self.has_unsurfaced_tables || !self.unprobed_tables().is_empty(),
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

    fn target_has_unprobed_fk_neighbor(&self, op: crate::SqlWriteOp, target: &crate::TableName) -> bool {
        if !self.probe_available() {
            return false;
        }
        let Some(schema) = self.probed_schemas().iter().find(|s| {
            &crate::TableName::for_dialect(&s.table_name, self.dialect) == target
        }) else {
            return false;
        };
        let probed = self.probed_table_set();
        let is_unprobed = |raw: &str| {
            let neighbor = crate::TableName::for_dialect(raw, self.dialect);
            !probed.contains(&neighbor) && (self.has_unsurfaced_tables ||
                self.surfaced_table_names.iter().any(|n| crate::TableName::for_dialect(n, self.dialect) == neighbor))
        };
        match op {
            crate::SqlWriteOp::Insert | crate::SqlWriteOp::Update => schema.foreign_keys.iter()
                .any(|fk| is_unprobed(&fk.parent_table)),
            crate::SqlWriteOp::Delete => schema.referenced_by.iter()
                .any(|fk| is_unprobed(&fk.child_table)),
        }
    }

    fn has_unprobed_fk_rollback(&self, op_filter: Option<crate::SqlWriteOp>) -> bool {
        self.rejected_epoch_writes.iter().any(|reason| match reason {
            WriteRejection::ForeignKey { op, target } => op_filter.is_none_or(|wanted| wanted == *op)
                && self.target_has_unprobed_fk_neighbor(*op, target),
            WriteRejection::SqliteTriggerOrDeleteRestrict { target } =>
                op_filter.is_none_or(|wanted| wanted == crate::SqlWriteOp::Delete)
                    && self.target_has_unprobed_fk_neighbor(crate::SqlWriteOp::Delete, target),
            WriteRejection::Statement => false,
        })
    }

    #[must_use]
    pub fn has_unprobed_fk_insert_rollback_seal(&self) -> bool {
        self.has_unprobed_fk_rollback(Some(crate::SqlWriteOp::Insert))
    }

    /// True iff `Mode::Write` is sealed in the active epoch because either:
    /// 1. Probed relations are already read-saturated (`unchanged_repeat_read_exhausted` or
    ///    `epoch_relations_saturated` with zero unread probed tables) and at least one `Mode::Write`
    ///    already failed or affected zero rows at the current `db_version`,
    /// 2. Two or more distinct `Mode::Write` attempts have already failed or affected zero rows in
    ///    the current `(db_version, probed_tables)` epoch (preserving single-retry `R8c` `UPDATE`
    ///    `CHECK` self-repair when reads are not saturated), or
    /// 3. Catalog discovery is still incomplete (`probe_available()`) and a rolled-back
    ///    `INSERT`/`DELETE` targeted a table with an unprobed outgoing/incoming FK neighbor.
    #[must_use]
    pub fn has_unprobed_rollback_seal(&self) -> bool {
        if self.rejected_epoch_writes.is_empty() {
            return false;
        }
        if self.rejected_epoch_writes.len() >= 2 {
            return true;
        }
        if (self.phase.unchanged_repeat_read_exhausted || self.phase.epoch_relations_saturated)
            && (self.probe_available() || self.unread_probed_tables_after_epoch_reads().is_empty())
        {
            return true;
        }
        self.has_unprobed_fk_rollback(None)
    }

    pub(super) fn has_probed_pending_write_target(&self) -> bool {
        self.probed_schemas().iter().any(|schema| self.pending_write_targets.contains(
            &crate::TableName::for_dialect(&schema.table_name, self.dialect)))
    }

    /// `Mode::Read` requires at least one probed relation and seals once either an identical
    /// non-verification `SELECT` was re-observed unchanged or `max(5, probed_table_count + 2)` distinct complete non-verification
    /// reads have saturated the probed relations (`epoch_relations_saturated`) at the current
    /// `db_version` with zero unread probed relations — provided at least one sibling mode is legal.
    #[must_use]
    pub fn read_legal(&self) -> bool {
        if self.phase.write_confirm.is_vetoed() {
            return self.phase.commit.awaiting_verification()
                && !self.probed_schemas().is_empty();
        }
        if self.probed_schemas().is_empty() {
            return false;
        }
        if !self.has_probed_pending_write_target()
            && (self.phase.unchanged_repeat_read_exhausted || self.phase.epoch_relations_saturated)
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
                .any(|schema| schema.relation_kind == crate::schema::RelationKind::BaseTable
                    && !self.pending_write_targets.contains(&crate::TableName::for_dialect(&schema.table_name, self.dialect)))
            && !self.phase.write_confirm.is_vetoed()
            && !self.phase.commit.awaiting_verification()
            && !self.has_unprobed_rollback_seal()
            && (self.phase.pending_write != PendingWriteObligation::UnresolvedRollback
                || matches!(self.phase.discovery, DiscoveryPhase::DataObserved))
    }

    /// Clarification is available at task start, once DESCRIBE discloses a relation, after
    /// observed data, or on a pending write. Veto and an answered question seal it.
    #[must_use]
    pub const fn ask_available(&self) -> bool {
        !self.phase.write_confirm.is_vetoed()
            && !self.phase.ask_answered_in_task
            && (matches!(self.phase.discovery, DiscoveryPhase::TaskStart)
                || matches!(self.phase.discovery, DiscoveryPhase::DataObserved)
                || !self.catalog.probed().is_empty()
                || !matches!(self.phase.pending_write, PendingWriteObligation::None))
    }

    /// `Mode::Result` requires `DataObserved` on at least one probed schema (unless the catalog
    /// was discovered genuinely empty). When `OperatorVetoed` is latched, `Mode::Result` is sealed
    /// unless a prior write already committed (`has_committed_write`) and has been verified
    /// (`!unverified_committed_write`).
    #[must_use]
    pub fn result_legal(&self) -> bool {
        ResultForm::Cursor(self).check().is_ok()
    }

    pub(crate) fn cursor_result_bounds(&self) -> Result<(usize, Option<usize>)> {
        ResultForm::Cursor(self).check()
            .map_err(|reason| anyhow::anyhow!("Mode::Result is sealed: {reason}"))?;
        Ok(self.phase.result_row_bounds())
    }

    /// Cursor forms follow the generated grammar. Explicit JSON may report before discovery,
    /// but cannot bypass a write obligation. These guards precede malformed-payload errors too.
    pub(crate) fn validate_result_commit(
        phase: EpistemicPhaseState,
        payload: &str,
        cursor_bounds: impl FnOnce() -> Result<(usize, Option<usize>)>,
    ) -> Result<ResultWireCommit> {
        let commit = ResultPayload::parse_wire_commit(payload);
        match &commit {
            Ok(ResultWireCommit::ReturnEmpty { .. }) => {
                let (min_rows, _) = cursor_bounds()?;
                if min_rows > 0 {
                    bail!("Non-empty read requires RETURN rows");
                }
            }
            Ok(ResultWireCommit::ReturnRows { .. }) => {
                let (_, max_rows) = cursor_bounds()?;
                if max_rows == Some(0) {
                    bail!("RETURN rows requires a prior completed non-empty Mode::Read and no unverified write");
                }
            }
            Ok(ResultWireCommit::Explicit(_)) | Err(_) => {
                ResultForm::Explicit(&phase).check().map_err(anyhow::Error::msg)?;
            }
        }
        commit.map_err(Into::into)
    }

    /// `Mode::Abstain` is legal when `OperatorVetoed` with zero prior committed writes (`R7b`),
    /// when `ReadOnly` (`R7c`), when the catalog is empty, after a rolled-back `Mode::Write`
    /// constraint/cap error, or once `DataObserved` holds (`R5` 0-row `SELECT` or `R7a` FK/`CHECK`
    /// diagnostic `SELECT` witness) — unless a committed write stands (either clean or followed by
    /// an operator veto on a subsequent step), or an unprobed FK-neighbor `INSERT` rollback seal
    /// requires probing the related table first.
    /// A pending operator revision seals abstention on a writable, nonempty catalog. A genuine
    /// SQLite constraint rollback replaces that obligation with `UnresolvedRollback`, reopening
    /// R7a subject to the same FK-neighbor seal.
    #[must_use]
    pub fn abstain_legal(&self) -> bool {
        let committed_on_probed =
            self.phase.commit.has_commit() && !self.probed_schemas().is_empty();
        if committed_on_probed
            && (self.phase.write_confirm.is_vetoed()
                || self.phase.pending_write == PendingWriteObligation::None)
        {
            return false;
        }
        if self.phase.write_confirm.is_vetoed()
            || self.mutability.is_read_only()
            || self.is_empty_discovered_catalog()
        {
            return true;
        }
        if self.phase.pending_write == PendingWriteObligation::PendingOperatorRevise {
            return false;
        }
        if !self.phase.commit.has_commit() && self.has_unprobed_fk_insert_rollback_seal() {
            return false;
        }
        matches!(self.phase.discovery, DiscoveryPhase::DataObserved)
            || !matches!(self.phase.pending_write, PendingWriteObligation::None)
    }
}

impl portia_core::relay::PayloadGrammarAutomaton for EpistemicSqlGrammarCartridge<'_> {
    fn legal_modes(&self) -> Vec<portia_core::Mode> {
        use portia_core::Mode;
        let mut modes: Vec<_> = self.mutability.loaded_modes().filter(|mode| match mode {
            Mode::Probe => self.probe_available(),
            Mode::Read => self.read_legal(),
            Mode::Ask => self.ask_available(),
            Mode::Write => self.write_legal(),
            Mode::Result => self.result_legal(),
            Mode::Abstain => self.abstain_legal(),
        }).collect();
        // The router's slot order is independent of the order of the socket bullets.
        modes.sort_unstable();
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
