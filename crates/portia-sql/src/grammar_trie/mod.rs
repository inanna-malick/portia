//! SQLite `PRAGMA table_info` schema introspection, top-level clause scanning,
//! `llguidance` Lark grammar cartridges, and `sqlparser` AST validation.

mod epistemic_cartridge;
mod epistemic_span_grammar;
mod introspect;
mod lark_dml_builder;
mod lark_numeric;
mod lark_specialize;
mod tokenizer_scan;
mod validate;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod typed_numeric_tests;

pub use portia_core::{ColumnSchema, TableSchema};

pub use epistemic_cartridge::{
    compile_epistemic_span_grammar, sealed_mode_empty_payload_spec, CatalogDiscovery,
    EpistemicSqlGrammarCartridge, SessionMutability,
};
pub use introspect::{
    inspect_all_table_schemas, inspect_table_schema, is_quarantined_grammar_trie_decoy_column,
};
pub(crate) use lark_specialize::quote_sqlite_ident_if_needed;
pub use lark_specialize::{
    compile_portable_lark_grammar_for_schemas,
    compile_portable_lark_grammar_for_schemas_for_dialect, compile_sqlite_lark_grammar_for_schemas,
    is_portable_sql_reserved_keyword, is_sqlite_reserved_keyword, PORTABLE_ANSI_FUNC_RULE,
    PORTABLE_SQL_DML_LARK_GRAMMAR, PORTABLE_SQL_RESERVED_KEYWORDS, SQLITE_RESERVED_KEYWORDS,
    UPSTREAM_SQLITE_LARK_GRAMMAR,
};
pub use tokenizer_scan::{
    inspect_top_level_sql_clauses, SqlJoinClauseShape, SqlQuoteBalance, SqlSelectProjectionShape,
    SqlStatementVerb, SqlWhereClauseShape, TopLevelSqlClauseSummary,
};
pub use validate::{
    validate_completed_sql_against_schemas, validate_completed_sql_against_schemas_for_dialect,
};
