//! `llguidance` [`portia_core::GrammarCartridgeSpec`] compilation for [`EpistemicSqlGrammarCartridge`].

use anyhow::{bail, Result};
use portia_core::{GrammarCartridgeSpec, Mode};

use super::automaton::{CatalogDiscovery, DiscoveryPhase, EpistemicSqlGrammarCartridge};
use crate::grammar_trie::lark::{
    assemble_specialized_portable_lark, compile_describe_batch, compile_open_describe_batch,
    ReadGrammarTier,
};

const TERMINAL_TO_USER_PROSE_LARK: &str = concat!(
    "start: FIRST prose_t1 \"\\n</to_user>\"\n",
    "prose_t1: (NL_LINE prose_t2)?\n",
    "prose_t2: (NL_LINE prose_t3)?\n",
    "prose_t3: (NL_LINE prose_t4)?\n",
    "prose_t4: (NL_LINE prose_t5)?\n",
    "prose_t5: (NL_LINE prose_t6)?\n",
    "prose_t6: (NL_LINE prose_t7)?\n",
    "prose_t7: NL_LINE?\n",
    "FIRST: /[^\\x00\\r\\n]+/ & /[^\\S\\r\\n]*[^\\s\\x00{<][^\\x00\\r\\n]*/ & ~/(?:[^\\x00\\r\\n]*(?:<[a-zA-Z\\/|]|\\|>)[^\\x00\\r\\n]*)/ & ~/(?:[^\\S\\r\\n]*\\[(?:MODE:[^\\x00\\r\\n]*|[ \\t{\\[][^\\x00\\r\\n]*)?)/ & ~/(?i:[ \\t]*(?:SELECT|INSERT|UPDATE|DELETE|SHOW|DESCRIBE|WITH)[ \\t]+[^\\x00\\r\\n]*;[ \\t]*)/\n",
    "NL_LINE: /\\n[^\\x00\\r\\n]+/ & /\\n[^\\S\\r\\n]*[^\\s\\x00{<][^\\x00\\r\\n]*/ & ~/(?:\\n[^\\x00\\r\\n]*(?:<[a-zA-Z\\/|]|\\|>)[^\\x00\\r\\n]*)/\n",
);

/// The only span a **sealed** mode may produce when its grammar is queried directly (i.e. with no
/// `RelayMachine` in front): an empty payload body, which the relay rejects as a typed
/// `BoundaryViolation`. Never unconstrained, never a payload the model could actually fill.
#[must_use]
pub fn sealed_mode_empty_payload_spec(mode: Mode) -> GrammarCartridgeSpec {
    GrammarCartridgeSpec::LiteralSet(portia_core::NonEmptyLiterals::from_nonempty(
        format!("\n{}", mode.route_tag().close_tag()),
        std::iter::empty(),
    ))
}

impl EpistemicSqlGrammarCartridge<'_> {
    pub(crate) fn read_grammar_scope(&self) -> Result<crate::grammar_trie::EpochReadScope> {
        if self.phase.write_confirm.is_vetoed() && !self.read_legal() {
            bail!("Mode::Read is sealed: operator Veto is latched without an outstanding committed write to verify");
        }
        if !self.read_legal() {
            bail!("Mode::Read is sealed: probed relations are already saturated with zero unread probed tables at the current db_version");
        }
        let required_unread = if !self.probed_schemas().is_empty()
            && !self.has_pending_write_verification()
            && !self.phase.write_confirm.is_vetoed()
            && (self.phase.unchanged_repeat_read_exhausted || self.phase.epoch_relations_saturated)
        {
            let unread = self.unread_probed_tables_after_epoch_reads();
            (!unread.is_empty()).then_some(unread)
        } else {
            None
        };
        Ok(crate::grammar_trie::EpochReadScope::new(
            self.executed_epoch_reads,
            self.dialect,
            required_unread,
        ))
    }

    pub(crate) fn compile_scoped_read(
        &self,
        scope: &crate::grammar_trie::EpochReadScope,
    ) -> GrammarCartridgeSpec {
        let schemas = self.effective_schemas();
        assemble_specialized_portable_lark(
            &schemas,
            "start: select_stmt \";\\n</sql>\"",
            Mode::Read,
            self.dialect,
            scope,
            &[],
            ReadGrammarTier::AnalyticalWithCteAndAliases,
            self.allow_open_relations(),
        )
    }
}

/// Compile the `llguidance` [`GrammarCartridgeSpec`] (including terminal `\n</sql>`
/// or `\n</to_user>` span closure) for `cart` under `mode`.
///
/// Fails closed (`Err`) whenever `mode` is **sealed** — i.e. absent from
/// [`portia_core::relay::PayloadGrammarAutomaton::legal_modes`] — rather than returning an empty
/// `LiteralSet`.
pub fn compile_epistemic_span_grammar(
    cart: &EpistemicSqlGrammarCartridge<'_>,
    mode: Mode,
) -> Result<GrammarCartridgeSpec> {
    match mode {
        Mode::Probe => {
            if !cart.probe_available() {
                bail!("Mode::Probe is sealed: operator Veto is latched for the current task");
            }
            let paged = match cart.catalog {
                CatalogDiscovery::Undiscovered => false,
                CatalogDiscovery::PaginationEligible => true,
                CatalogDiscovery::Discovered { .. } => {
                    cart.has_unsurfaced_tables
                        || cart.surfaced_table_names.len() > crate::session::MAX_SHOW_TABLES_PAGE_ROWS
                }
            };
            let allow_open = cart.allow_open_relations();
            let omit_show_tables = cart.catalog.is_discovered()
                && !paged
                && cart.has_unprobed_catalog_tables()
                && cart.phase.discovery != DiscoveryPhase::TaskStart;
            let catalog_rule = (!omit_show_tables).then_some(if paged {
                "catalog_page"
            } else {
                "(\"SHOW TABLES\" | \"show tables\")"
            });
            let describe = "(\"DESCRIBE\" | \"describe\") /[ \\t\\r\\n]{1,4}/ probe_at_0";
            let term_suffix = if allow_open {
                Some(compile_open_describe_batch(cart.dialect))
            } else {
                let unprobed = cart.unprobed_tables();
                if !unprobed.is_empty() {
                    compile_describe_batch(unprobed.into_iter().map(String::as_str), cart.dialect)?
                } else {
                    compile_describe_batch(
                        cart.surfaced_table_names
                            .iter()
                            .map(String::as_str)
                            .chain(cart.probed_schemas().iter().map(|s| s.table_name.as_str())),
                        cart.dialect,
                    )?
                }
            };
            let start_rhs = match (catalog_rule, &term_suffix) {
                (Some(cat), Some(_)) => format!("({cat} | ({describe}))"),
                (Some(cat), None) => cat.to_string(),
                (None, Some(_)) => format!("({describe})"),
                (None, None) => "(\"SHOW TABLES\" | \"show tables\")".to_string(),
            };
            let term_suffix = term_suffix.unwrap_or_default();
            let page_rules = if catalog_rule == Some("catalog_page") { concat!(
                "\ncatalog_page: (\"SHOW TABLES\" | \"show tables\") ((\" LIKE \" | \" like \") LIKE_PATTERN)? ((\" LIMIT \" | \" limit \") PAGE_LIMIT)? ((\" OFFSET \" | \" offset \") PAGE_OFFSET)?",
                "\nLIKE_PATTERN: /'(?:[^'\\p{Cc}]|''){1,64}'/",
                "\nPAGE_LIMIT: /[1-9]|[1-3][0-9]|40/",
                "\nPAGE_OFFSET: /0|[1-9][0-9]{0,4}|100000/"
            ) } else { "" };
            Ok(GrammarCartridgeSpec::lark(format!(
                "start: {start_rhs} \";\\n</sql>\"{term_suffix}{page_rules}"
            )))
        }
        Mode::Read => Ok(cart.compile_scoped_read(&cart.read_grammar_scope()?)),
        Mode::Write => {
            if !cart.write_legal() {
                bail!(
                    "Mode::Write is sealed: {}",
                    if cart.phase.write_confirm.is_vetoed() {
                        "operator Veto is latched for the current task"
                    } else if cart.mutability.is_read_only() {
                        "the session is read-only"
                    } else if cart.phase.commit.awaiting_verification() {
                        "a committed write is awaiting verification via Mode::Read"
                    } else if cart.has_unprobed_rollback_seal() {
                        if cart.has_unprobed_catalog_tables() {
                            "a write rolled back while unprobed tables remain; probe remaining schema before retrying Mode::Write"
                        } else {
                            "write attempts in the current saturated epoch were rejected or affected zero rows; abstain or ask instead of repeating Mode::Write"
                        }
                    } else if cart.phase.pending_write
                        == super::automaton::PendingWriteObligation::UnresolvedRollback
                    {
                        "a blind pre-read write rolled back; inspect schema or read rows before retrying Mode::Write"
                    } else if !cart.has_writable_target() {
                        "all discovered writable base tables have unverified writes or are read-only views"
                    } else {
                        "the discovered catalog contains zero tables"
                    }
                );
            }
            let schemas = cart.effective_schemas();
            Ok(assemble_specialized_portable_lark(
                &schemas,
                "start: (update_stmt | insert_stmt | delete_stmt) \";\\n</sql>\"",
                mode,
                cart.dialect,
                &crate::grammar_trie::EpochReadScope::default(),
                cart.pending_write_targets,
                ReadGrammarTier::AnalyticalWithCteAndAliases,
                cart.allow_open_relations(),
            ))
        }
        Mode::Ask => {
            if !cart.ask_available() {
                bail!(
                    "Mode::Ask is sealed: {}",
                    if cart.phase.write_confirm.is_vetoed() {
                        "operator Veto is latched for the current task"
                    } else if cart.phase.ask_answered_in_task {
                        "an Ask clarification was already answered in the current task"
                    } else {
                        "the catalog has no described relation yet"
                    }
                );
            }
            Ok(GrammarCartridgeSpec::lark(
                TERMINAL_TO_USER_PROSE_LARK,
            ))
        }
        Mode::Result => {
            let (min_rows, max_rows) = cart.cursor_result_bounds()?;
            Ok(GrammarCartridgeSpec::sql_result_commit_with_row_bounds(
                min_rows, max_rows,
            ))
        }
        Mode::Abstain => {
            if !cart.abstain_legal() {
                bail!(
                    "Mode::Abstain is sealed: {}",
                    if cart.phase.commit.has_commit() {
                        "a write has already committed in the current task (report outcome via Mode::Result)"
                    } else if cart.has_unprobed_fk_insert_rollback_seal() {
                        "an INSERT rolled back while an outgoing FK references an unprobed table; DESCRIBE the related table first"
                    } else {
                        "no data or rolled-back write has been observed on this writable session"
                    }
                );
            }
            Ok(GrammarCartridgeSpec::lark(
                TERMINAL_TO_USER_PROSE_LARK,
            ))
        }
    }
}
