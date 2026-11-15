//! `llguidance` [`portia_core::GrammarCartridgeSpec`] compilation for [`EpistemicSqlGrammarCartridge`].

use anyhow::{bail, Result};
use portia_core::{GrammarCartridgeSpec, Mode};

use super::epistemic_cartridge::{DenialSource, EpistemicSqlGrammarCartridge};
use super::lark_specialize::{
    compile_schema_ident_lark_rule_and_terminal, specialize_portable_lark_for_schemas,
};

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
                bail!(
                    "Mode::Probe is sealed: {}",
                    if matches!(cart.steward.denial_source, DenialSource::OperatorVeto) {
                        "an operator DENY is latched for the current task"
                    } else {
                        "catalog is already fully probed"
                    }
                );
            }
            let unprobed = cart.unprobed_tables();
            let compiled_probe_tables = compile_schema_ident_lark_rule_and_terminal(
                unprobed.iter().map(|s| s.as_str()),
                "PROBE_TABLE_IDENT",
                cart.dialect,
            );
            let catalog_rule = "\"SHOW TABLES\"i";
            let (start_rhs, term_suffix) = match (cart.catalog.is_discovered(), compiled_probe_tables)
            {
                (_, None) => (catalog_rule.to_string(), String::new()),
                (false, Some((table_rhs, term_def))) => (
                    format!("({catalog_rule} | \"DESCRIBE \"i ({table_rhs}))"),
                    term_def.map(|d| format!("\n{d}")).unwrap_or_default(),
                ),
                (true, Some((table_rhs, term_def))) => (
                    format!("\"DESCRIBE \"i ({table_rhs})"),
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
                    if cart.steward.auth.is_denied() {
                        "a DENY lock is latched for the current task"
                    } else if cart.mutability.is_read_only() {
                        "the session is read-only"
                    } else {
                        "a pending ASK requirement has not been approved"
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
            Ok(specialize_portable_lark_for_schemas(
                cart.probed_schemas(),
                start_rule,
                mode,
                cart.dialect,
            ))
        }
        Mode::Ask => {
            if !cart.ask_available() {
                bail!("Mode::Ask is sealed: a DENY lock is latched for the current task");
            }
            if cart.steward.ask_needs_permission_widget() {
                let schema = serde_json::json!({
                    "type": "object",
                    "properties": {
                        "select": { "type": "string", "minLength": 4, "maxLength": 160 },
                        "options": {
                            "type": "array",
                            "items": { "type": "string", "enum": ["ALLOW", "DENY"] },
                            "minItems": 2,
                            "maxItems": 2,
                        },
                    },
                    "required": ["select", "options"],
                    "additionalProperties": false,
                })
                .to_string();
                Ok(GrammarCartridgeSpec::LarkGrammar(format!(
                    "start: ask_obj \"\\n</to_user>\"\nask_obj: %json {schema}\n"
                )))
            } else if cart.ambiguous_candidates.len() >= 2 {
                let schema = serde_json::json!({
                    "type": "object",
                    "properties": {
                        "multi": { "type": "string", "minLength": 4, "maxLength": 160 },
                        "options": {
                            "type": "array",
                            "items": { "type": "string", "enum": cart.ambiguous_candidates },
                            "minItems": 2,
                        },
                    },
                    "required": ["multi", "options"],
                    "additionalProperties": false,
                })
                .to_string();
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
                    if matches!(cart.steward.denial_source, DenialSource::OperatorVeto) {
                        "an operator DENY is latched for the current task"
                    } else if cart.probed_schemas().is_empty() {
                        "no table schema has been probed in this session yet"
                    } else {
                        "an approved ALLOW has not been followed by its Mode::Write yet"
                    }
                );
            }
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
