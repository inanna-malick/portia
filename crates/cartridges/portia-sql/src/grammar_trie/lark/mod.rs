//! Portable ANSI SQL Lark specialization, 3-dialect reserved keywords, and programmatic schema-parameterized DML lowering.

#[cfg(test)]
#[path = "../../../build.rs"]
mod build_verification;

mod dml_builder;
pub(in crate::grammar_trie) use dml_builder::assemble_specialized_portable_lark;
mod keywords_and_idents;
mod numeric_exprs;
mod scalar_args;
mod scoped_rules;
mod select_scoping;

/// Read syntax accepted before schema binding. Session selection is explicit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReadGrammarTier {
    #[default]
    StrictContextFree,
    AnalyticalWithCteAndAliases,
}

impl ReadGrammarTier {
    /// Enable `AnalyticalWithCteAndAliases` (`WITH` CTEs + table aliases) on `4B`+ model trunks
    /// (`Mid4B | Large9BPlus`) while keeping `0.6B–2B` trunks on `StrictContextFree` (`OVER (...)`
    /// windows, `CASE WHEN`, and temporal/JSON scalar functions remain active in both tiers).
    #[must_use]
    pub fn for_model_label(model_id: &str) -> Self {
        let low = model_id.trim().to_ascii_lowercase();
        let is_small = ["0.5b", "0.6b", "0.8b", "08b", "1.5b", "1.7b", "1.9b", "-2b", "_2b", "/2b"]
            .iter()
            .any(|tag| low.contains(tag))
            || low == "2b"
            || low.starts_with("2b-");
        let is_4b_plus = [
            "3b", "4b", "7b", "8b", "9b", "14b", "27b", "32b", "70b", "72b", "inkling",
        ]
        .iter()
        .any(|tag| low.contains(tag));
        if !is_small && is_4b_plus {
            Self::AnalyticalWithCteAndAliases
        } else {
            Self::StrictContextFree
        }
    }
}

pub(crate) use keywords_and_idents::quote_sqlite_ident_if_needed;
pub use keywords_and_idents::{
    compile_portable_lark_grammar_for_schemas,
    compile_portable_lark_grammar_for_schemas_for_dialect, compile_sqlite_lark_grammar_for_schemas,
    is_portable_sql_reserved_keyword, is_sqlite_reserved_keyword,
    specialize_portable_lark_for_schemas_with_tier,
    PORTABLE_SQL_EXPR_CORE_LARK_GRAMMAR, PORTABLE_SQL_RESERVED_KEYWORDS, SQLITE_RESERVED_KEYWORDS,
};
pub(in crate::grammar_trie) use keywords_and_idents::compile_schema_ident_lark_rule_and_terminal;
