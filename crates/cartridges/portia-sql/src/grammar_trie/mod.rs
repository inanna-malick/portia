//! Prompt-blind `llguidance` Lark SQL grammar cartridges
//! and canonical multi-DB catalog discovery / `bound_sql` validation doorways.
//!
//! Organized into:
//! - [`cartridge`]: `EpistemicSqlGrammarCartridge`, `CatalogDiscovery`, & causal `Mode` gating
//! - [`lark`]: Portable ANSI SQL Lark specialization, 3-dialect reserved keywords, & per-table DML rules
//! - `catalog_bridge`: Thin doorways onto `SqlxMultiDbBackend` discovery & `bind_sql_for_dialect`

mod cartridge;
mod catalog_bridge;
mod lark;

#[cfg(test)]
mod tests;

pub use crate::schema::{ColumnSchema, TableSchema};

pub use cartridge::{
    compile_epistemic_span_grammar,
    sealed_mode_empty_payload_spec, CatalogDiscovery, DiscoveryPhase, EpistemicPhaseState,
    EpistemicSqlGrammarCartridge, PendingWriteObligation, SessionMutability, TaskCommitState, SqlDecisionEvidence, WriteRejection,
};
pub use catalog_bridge::{
    inspect_all_table_schemas, inspect_table_schema,
    validate_completed_sql_against_schemas, validate_completed_sql_against_schemas_for_dialect,
};
pub(crate) use lark::quote_sqlite_ident_if_needed;
pub use lark::{
    compile_portable_lark_grammar_for_schemas,
    compile_portable_lark_grammar_for_schemas_for_dialect, compile_sqlite_lark_grammar_for_schemas,
    is_portable_sql_reserved_keyword, is_sqlite_reserved_keyword,
    specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier,
    PORTABLE_SQL_EXPR_CORE_LARK_GRAMMAR, PORTABLE_SQL_RESERVED_KEYWORDS, SQLITE_RESERVED_KEYWORDS,
};
