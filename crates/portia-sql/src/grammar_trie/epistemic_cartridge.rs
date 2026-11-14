//! Causal, prompt-blind (`∀prompt`-parametric) [`EpistemicSqlGrammarCartridge`] for progressive SQLite discovery.

use std::collections::BTreeSet;

use anyhow::{bail, Result};
use portia_core::{StewardAuthState, TableSchema};

use super::lark_specialize::{
    compile_schema_ident_lark_rule_and_terminal, specialize_sqlite_lark_for_schemas,
};

/// Task-local Steward authorization window: the *exact* 4-state
/// [`StewardAuthState`] lattice plus the one orthogonal fact that gates the post-`ALLOW`
/// `Mode::Result` seal.
///
/// The former three booleans (`pending_steward_ask`, `steward_grant_approved`, `steward_denied`)
/// were a lossy projection of this lattice — "the Steward said yes" *and* "the Steward said no"
/// was representable. It no longer is: `Granted && Denied` has no encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StewardWindow {
    pub auth: StewardAuthState,
    /// Whether a `Mode::Write` turn has already executed in the current task.
    pub task_write_executed: bool,
}

impl StewardWindow {
    #[must_use]
    pub const fn new(auth: StewardAuthState, task_write_executed: bool) -> Self {
        Self {
            auth,
            task_write_executed,
        }
    }

    /// `Mode::Ask` is sealed once the Steward refused a mutation inside the current task: asking
    /// again could only convert a refusal into an authorization.
    #[must_use]
    pub const fn ask_available(self) -> bool {
        !matches!(self.auth, StewardAuthState::Denied)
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

/// Causal, prompt-blind (`∀prompt`-parametric) Epistemic SQLite Grammar Cartridge governing
/// 10–100 table SQLite databases without upfront schema dumps or `_decoy` column filters:
/// - `Mode::Probe` is legal only while the catalog is still undiscovered or at least one table in
///   `all_table_names` is still unprobed, so the discovery lattice is strictly decreasing and
///   terminates within `1 + |all_table_names|` probe turns.
/// - `Mode::Probe` emits `SELECT name FROM sqlite_master WHERE type = 'table';\n</sql>` (catalog
///   discovery) and `PRAGMA table_info(<table>);\n</sql>` restricted to the unprobed tables.
/// - `Mode::Read` and `Mode::Write` bind stratified `sqlite.lark` (`";\n</sql>"`) strictly to the
///   discovered `probed` schemas.
/// - `Mode::Write` is gated on a writable [`SessionMutability`] **and** a [`StewardWindow`] whose
///   auth does not block writes (`PendingAsk | Denied`), so a refusal can never license a mutation.
/// - `Mode::Ask` is **sealed** once the Steward refused a mutation inside the current task, so a
///   refusal can never be re-asked into an authorization.
/// - `Mode::Result` is sealed after a Steward `DENY`, and after a granted `ALLOW` that has not yet
///   been followed by `Mode::Write` inside the same task (`grant_unexecuted`).
/// - `legal_modes()` is never empty (`Mode::Abstain` is always admissible), so
///   `relay/machine.rs` can never degrade the mode label into the unconstrained fallback.
/// - [`compile_epistemic_span_grammar`] fails closed for **every** sealed mode, so
///   `legal_modes().contains(&mode)` and `compile_epistemic_span_grammar(cart, mode).is_ok()` are
///   the same predicate: a mode that is not admissible never lowers to unconstrained generation.
/// - `Mode::Ask` mounts structured `%json` GUI schemas when a permission request is outstanding or
///   `ambiguous_candidates.len() >= 2`, and bounded stop-tag prose (`"\n</to_user>"`) on Chitchat.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpistemicSqlGrammarCartridge<'a> {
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

    fn probed_lower(&self) -> BTreeSet<String> {
        self.probed_schemas()
            .iter()
            .map(|s| s.table_name.trim().to_ascii_lowercase())
            .collect()
    }

    /// Catalog tables whose `PRAGMA table_info(...)` layout has not been inspected yet.
    fn unprobed_tables(&self) -> Vec<&String> {
        let probed = self.probed_lower();
        self.all_table_names
            .iter()
            .filter(|t| !probed.contains(&t.trim().to_ascii_lowercase()))
            .collect()
    }

    /// `Mode::Probe` is legal exactly while a causal discovery step remains: either the catalog
    /// itself is still unknown, or at least one catalog table is still unprobed. Both conditions
    /// are finite and strictly decreasing, so probing can never become legal again once sealed.
    pub fn probe_available(&self) -> bool {
        match self.catalog {
            CatalogDiscovery::Undiscovered => true,
            CatalogDiscovery::Discovered { .. } => !self.unprobed_tables().is_empty(),
        }
    }

    /// `Mode::Write` requires a writable session and a Steward posture that does not block writes
    /// (`PendingAsk | Denied`).
    pub fn write_legal(&self) -> bool {
        !self.mutability.is_read_only() && !self.steward.auth.blocks_write()
    }

    /// `Mode::Ask` is sealed once the Steward refused a mutation inside the current task.
    pub fn ask_available(&self) -> bool {
        self.steward.ask_available()
    }

    /// A granted Steward `ALLOW` authorizes a *specific* mutation: reporting a completed task
    /// before that mutation has been executed would claim a state the database does not have. A
    /// refusal seals the report for the rest of the task.
    pub fn result_legal(&self) -> bool {
        if matches!(self.steward.auth, StewardAuthState::Denied) {
            return false;
        }
        if self.probed_schemas().is_empty() {
            // Nothing is reportable before the first schema probe: a still-undiscovered catalog
            // leaves discovery (or conversation) as the only admissible progress.
            return !self.probe_available();
        }
        // NB: `write_legal()` (not `is_granted()` alone) is load-bearing — it carries the writable
        // session conjunct. Dropping it would flip `(Granted, ReadOnly, !task_write_executed)`
        // from `result_legal == true` to `false`.
        let grant_unexecuted = self.write_legal()
            && self.steward.auth.is_granted()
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
                // A discovered catalog with zero tables leaves nothing to read, write, or probe.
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

    /// Fail-closed payload grammar for `mode`.
    ///
    /// The relay rejects illegal modes at the `[MODE:` boundary
    /// (`portia_core::relay::RelayMachine::bind_legal_modes` ⇒
    /// `CoreProtocolError::IllegalModeForState`), so a **sealed** mode can only arrive here if a
    /// caller bypasses `RelayMachine`. That path must not panic (a library trait impl may not abort
    /// the process on model-chosen input) and must not fall open: the returned spec admits exactly
    /// one span, the immediately-closed empty payload (`"\n</sql>"` / `"\n</to_user>"` on the
    /// route tag `mode` itself routes to), which
    /// [`portia_core::relay::RelayMachine`] rejects as
    /// `CoreProtocolError::BoundaryViolation("empty payload body before closing route tag")`.
    ///
    /// Deliberately **not** an empty `LiteralSet`: [`GrammarCartridgeSpec::LiteralSet`] now wraps a
    /// [`portia_core::NonEmptyLiterals`], so a spec that claims `is_constrained()` can never lower
    /// to *no grammar at all* (see `crates/portia-core/src/relay/tests.rs`). Environment paths that
    /// can report a refusal (`EpistemicDomainEnv::payload_grammar_spec`) keep using
    /// [`compile_epistemic_span_grammar`] and its typed `Err`.
    fn grammar_cartridge_spec(&self, mode: portia_core::Mode) -> portia_core::GrammarCartridgeSpec {
        match compile_epistemic_span_grammar(self, mode) {
            Ok(spec) => spec,
            Err(_) => {
                // `legal_modes() ⟺ compile ok` is pinned by Law 10 of
                // `grammar_trie::tests::prop_epistemic_sql_grammar_cartridge_monotonic_and_provenance_invariants`,
                // so a mode the cartridge itself declares legal must never land here; if it does the
                // defect is internal (not model-chosen) and must be caught in test builds.
                debug_assert!(
                    !self.legal_modes().contains(&mode),
                    "legal mode {mode:?} failed to compile its span grammar"
                );
                sealed_mode_empty_payload_spec(mode)
            }
        }
    }
}

/// The only span a **sealed** mode may produce when its grammar is queried directly (i.e. with no
/// `RelayMachine` in front): an empty payload body, which the relay rejects as a typed
/// `BoundaryViolation`. Never unconstrained, never a payload the model could actually fill.
#[must_use]
pub fn sealed_mode_empty_payload_spec(mode: portia_core::Mode) -> portia_core::GrammarCartridgeSpec {
    portia_core::GrammarCartridgeSpec::LiteralSet(portia_core::NonEmptyLiterals::from_nonempty(
        format!("\n{}", mode.route_tag().close_tag()),
        std::iter::empty(),
    ))
}

/// Compile the `llguidance` [`portia_core::GrammarCartridgeSpec`] (including terminal `\n</sql>`
/// or `\n</to_user>` span closure) for `cart` under `mode`.
///
/// Fails closed (`Err`) whenever `mode` is **sealed** — i.e. absent from
/// [`portia_core::relay::PayloadGrammarAutomaton::legal_modes`] — rather than returning an empty
/// `LiteralSet` (which `is_constrained()` would report as constrained while
/// `to_llguidance_lark()` silently lowered it to *no grammar at all*).
pub fn compile_epistemic_span_grammar(
    cart: &EpistemicSqlGrammarCartridge<'_>,
    mode: portia_core::Mode,
) -> Result<portia_core::GrammarCartridgeSpec> {
    use portia_core::{GrammarCartridgeSpec, Mode, StewardAuthState};
    match mode {
        Mode::Probe => {
            if !cart.probe_available() {
                bail!(
                    "Mode::Probe is sealed: catalog discovered and every catalog table already probed"
                );
            }
            let unprobed = cart.unprobed_tables();
            let compiled_probe_tables = compile_schema_ident_lark_rule_and_terminal(
                unprobed.iter().map(|s| s.as_str()),
                "PROBE_TABLE_IDENT",
            );
            // SQL keywords/identifiers are case-insensitive; SQLite string values are not.
            let catalog_rule = "\"SELECT name FROM sqlite_master WHERE type = \"i \"'table'\"";
            let (start_rhs, term_suffix) = match (cart.catalog.is_discovered(), compiled_probe_tables)
            {
                (_, None) => (catalog_rule.to_string(), String::new()),
                (false, Some((table_rhs, term_def))) => (
                    format!("({catalog_rule} | \"PRAGMA table_info(\"i ({table_rhs}) \")\")"),
                    term_def.map(|d| format!("\n{d}")).unwrap_or_default(),
                ),
                (true, Some((table_rhs, term_def))) => (
                    format!("\"PRAGMA table_info(\"i ({table_rhs}) \")\""),
                    term_def.map(|d| format!("\n{d}")).unwrap_or_default(),
                ),
            };
            Ok(GrammarCartridgeSpec::LarkGrammar(format!(
                "start: {start_rhs} \";\\n</sql>\"{term_suffix}"
            )))
        }
        Mode::Read | Mode::Write => {
            if cart.probed_schemas().is_empty() {
                bail!("{mode:?} is sealed: no table schema has been probed in this session yet");
            }
            if mode == Mode::Write && !cart.write_legal() {
                bail!(
                    "Mode::Write is sealed: {}",
                    if matches!(cart.steward.auth, StewardAuthState::Denied) {
                        "a Steward DENY is latched for the current task"
                    } else if cart.mutability.is_read_only() {
                        "the session is read-only"
                    } else {
                        "a pending Steward ASK has not been approved"
                    }
                );
            }
            let start_rule = match mode {
                Mode::Read => {
                    "start: (select_stmt | compound_select_stmt | simple_select_stmt) \";\\n</sql>\""
                }
                Mode::Write => {
                    "start: (update_stmt | insert_stmt | delete_stmt) \";\\n</sql>\""
                }
                Mode::Probe | Mode::Ask | Mode::Result | Mode::Abstain => {
                    unreachable!("outer arm binds {mode:?} to Read | Write")
                }
            };
            Ok(specialize_sqlite_lark_for_schemas(
                cart.probed_schemas(),
                start_rule,
            ))
        }
        Mode::Ask => {
            if !cart.ask_available() {
                bail!("Mode::Ask is sealed: a Steward DENY is latched for the current task");
            }
            if cart.steward.ask_needs_permission_widget() {
                let schema = r#"{"type":"object","properties":{"select":{"type":"string","minLength":4,"maxLength":160},"options":{"type":"array","items":{"type":"string","enum":["ALLOW","DENY"]},"minItems":2,"maxItems":2}},"required":["select","options"],"additionalProperties":false}"#;
                Ok(GrammarCartridgeSpec::LarkGrammar(format!(
                    "start: ask_obj \"\\n</to_user>\"\nask_obj: %json {schema}\n"
                )))
            } else if cart.ambiguous_candidates.len() >= 2 {
                let enum_json = serde_json::to_string(cart.ambiguous_candidates)
                    .unwrap_or_else(|_| "[]".into());
                let schema = format!(
                    r#"{{"type":"object","properties":{{"multi":{{"type":"string","minLength":4,"maxLength":160}},"options":{{"type":"array","items":{{"type":"string","enum":{enum_json}}},"minItems":2}}}},"required":["multi","options"],"additionalProperties":false}}"#
                );
                Ok(GrammarCartridgeSpec::LarkGrammar(format!(
                    "start: multi_obj \"\\n</to_user>\"\nmulti_obj: %json {schema}\n"
                )))
            } else {
                Ok(GrammarCartridgeSpec::LarkGrammar(
                    "start: /[^\\r\\n<>]+/ (\"\\n\" /[^\\r\\n<>]+/)* \"\\n</to_user>\"".to_string(),
                ))
            }
        }
        Mode::Result | Mode::Abstain => {
            if mode == Mode::Result && !cart.result_legal() {
                bail!(
                    "Mode::Result is sealed: {}",
                    if matches!(cart.steward.auth, StewardAuthState::Denied) {
                        "a Steward DENY is latched for the current task"
                    } else {
                        "a granted Steward ALLOW has not been followed by its Mode::Write yet"
                    }
                );
            }
            // Terminal wire bodies end naturally on `\n</to_user>` without artificial line-count
            // or 320-byte training wheels; the outer 512-token turn loop bounds runaway failures.
            Ok(GrammarCartridgeSpec::LarkGrammar(
                concat!(
                    "start: FIRST (\"\\n\" LINE)* \"\\n</to_user>\"\n",
                    "FIRST: /[^\\r\\n<>]+/ & /[^\\S\\r\\n]*[^\\s{<>][^\\r\\n<>]*/\n",
                    "LINE: /[^\\r\\n<>]+/ & /[^\\S\\r\\n]*[^\\s<>][^\\r\\n<>]*/\n",
                )
                .to_string(),
            ))
        }
    }
}
