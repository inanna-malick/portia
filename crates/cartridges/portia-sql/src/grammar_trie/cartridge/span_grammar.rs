//! `llguidance` [`portia_core::GrammarCartridgeSpec`] compilation for [`EpistemicSqlGrammarCartridge`].

use anyhow::{bail, Result};
use portia_core::{GrammarCartridgeSpec, Mode, PriorReadState, ResultRowPresence};

use super::automaton::EpistemicSqlGrammarCartridge;
use crate::grammar_trie::lark::{
    compile_schema_ident_lark_rule_and_terminal, specialize_portable_lark_for_schemas,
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
    "FIRST: /[^\\x00\\r\\n<>]+/ & /[^\\S\\r\\n]*[^\\s\\x00{<>][^\\x00\\r\\n<>]*/\n",
    "NL_LINE: /\\n[^\\x00\\r\\n<>]+/ & /\\n[^\\S\\r\\n]*[^\\s\\x00<>][^\\x00\\r\\n<>]*/\n",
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
                bail!("Mode::Probe is sealed: catalog is already fully probed");
            }
            let unprobed = cart.unprobed_tables();
            let compiled_probe_tables = compile_schema_ident_lark_rule_and_terminal(
                unprobed.iter().map(|s| s.as_str()),
                "PROBE_TABLE_IDENT",
                cart.dialect,
            );
            let catalog_rule = "(\"SHOW TABLES\" | \"show tables\")";
            let (start_rhs, term_suffix) =
                match (cart.catalog.is_discovered(), compiled_probe_tables) {
                    (false, _) | (true, None) => (catalog_rule.to_string(), String::new()),
                    (true, Some((table_rhs, term_def))) => (
                        format!("(\"DESCRIBE \" | \"describe \") ({table_rhs})"),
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
            if mode == Mode::Read && !cart.read_legal() {
                bail!(
                    "Mode::Read is sealed: probed relations are already saturated with zero unread probed tables at the current db_version"
                );
            }
            if mode == Mode::Write && !cart.write_legal() {
                bail!(
                    "Mode::Write is sealed: {}",
                    if cart.phase.write_confirm.is_vetoed() {
                        "operator Veto is latched for the current task"
                    } else if cart.mutability.is_read_only() {
                        "the session is read-only"
                    } else if cart.phase.unverified_committed_write {
                        "a committed write is awaiting verification via Mode::Read"
                    } else if cart.has_unprobed_rollback_seal() {
                        if cart.probe_available() {
                            "a write rolled back while unprobed tables remain; probe remaining schema before retrying Mode::Write"
                        } else {
                            "write attempts in the current saturated epoch were rejected or affected zero rows; abstain or ask instead of repeating Mode::Write"
                        }
                    } else if cart.phase.pending_write
                        == super::automaton::PendingWriteObligation::UnresolvedRollback
                    {
                        "a blind pre-read write rolled back; inspect schema or read rows before retrying Mode::Write"
                    } else {
                        "no writable base table has been probed"
                    }
                );
            }
            let start_rule = match mode {
                Mode::Read => "start: select_stmt \";\\n</sql>\"",
                Mode::Write => "start: (update_stmt | insert_stmt | delete_stmt) \";\\n</sql>\"",
                Mode::Probe | Mode::Ask | Mode::Result | Mode::Abstain => {
                    unreachable!("outer arm binds {mode:?} to Read | Write")
                }
            };
            let (epoch_reads, required_unread) = if mode == Mode::Read {
                let has_scoped_epoch_read = cart.executed_epoch_reads.iter().any(|sql| {
                    !crate::grammar_trie::lark::is_unscoped_wildcard_read(sql, cart.dialect)
                });
                let unread = if cart.phase.unchanged_repeat_read_exhausted
                    || cart.phase.epoch_relations_saturated
                    || has_scoped_epoch_read
                {
                    let set = cart.unread_probed_tables_after_epoch_reads();
                    (!set.is_empty()).then_some(set)
                } else {
                    None
                };
                (cart.executed_epoch_reads, unread)
            } else {
                (&[][..], None)
            };
            Ok(specialize_portable_lark_for_schemas(
                cart.probed_schemas(),
                start_rule,
                mode,
                cart.dialect,
                epoch_reads,
                required_unread.as_ref(),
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
                        "schema probing is in progress without observed row data"
                    }
                );
            }
            Ok(GrammarCartridgeSpec::LarkGrammar(
                TERMINAL_TO_USER_PROSE_LARK.to_string(),
            ))
        }
        Mode::Result | Mode::Abstain => {
            if mode == Mode::Result && !cart.result_legal() {
                bail!(
                    "Mode::Result is sealed: {}",
                    if cart.phase.write_confirm.is_vetoed() {
                        if cart.phase.has_committed_write && cart.phase.unverified_committed_write {
                            "a committed write must be verified via Mode::Read before submitting partial-commit Result"
                        } else {
                            "operator Veto is latched with zero committed writes"
                        }
                    } else if cart.phase.pending_write
                        != super::automaton::PendingWriteObligation::None
                    {
                        "a rolled-back or revised write remains unresolved"
                    } else if cart.probed_schemas().is_empty() {
                        "no table schema has been probed in this session yet"
                    } else if cart.phase.prior_read.is_only_aborted_before_first_row() {
                        "prior SELECT read aborted before materializing row 0"
                    } else {
                        "no SELECT read or committed write has observed data in the current task"
                    }
                );
            }
            if mode == Mode::Result {
                let (min_rows, max_rows) = if cart.phase.unverified_committed_write {
                    (0, Some(0))
                } else if !cart.phase.has_committed_write {
                    match cart.phase.prior_read {
                        PriorReadState::Read(ResultRowPresence::NonEmpty) => (1, None),
                        PriorReadState::Read(ResultRowPresence::Empty) => (0, Some(0)),
                        PriorReadState::Unread | PriorReadState::OnlyAbortedBeforeFirstRow => {
                            (0, None)
                        }
                    }
                } else {
                    (0, None)
                };
                return Ok(portia_core::GrammarCartridgeSpec::result_payload_with_row_bounds(
                    min_rows, max_rows,
                ));
            }
            if !cart.abstain_legal() {
                bail!(
                    "Mode::Abstain is sealed: {}",
                    if cart.phase.has_committed_write && !cart.probed_schemas().is_empty() {
                        "a write has already committed in the current task (report outcome via Mode::Result)"
                    } else if cart.has_unprobed_fk_insert_rollback_seal() {
                        "an INSERT rolled back while an outgoing or incoming FK neighbor table remains unprobed; DESCRIBE the related table first"
                    } else {
                        "no data or rolled-back write has been observed on this writable session"
                    }
                );
            }
            Ok(GrammarCartridgeSpec::LarkGrammar(
                TERMINAL_TO_USER_PROSE_LARK.to_string(),
            ))
        }
    }
}
