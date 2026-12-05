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
pub(crate) use select_scoping::EpochReadScope;

/// Branches of the SQL grammar. The catalog-only subset is audited in isolation; live SQL
/// uses the complete grammar, including CTEs and table aliases.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReadGrammarTier {
    StrictContextFree,
    #[default]
    AnalyticalWithCteAndAliases,
}

pub(crate) use keywords_and_idents::quote_sqlite_ident_if_needed;
pub use keywords_and_idents::{
    compile_portable_lark_grammar_for_schemas_for_dialect,
    is_portable_sql_reserved_keyword, is_sqlite_reserved_keyword,
    specialize_portable_lark_for_schemas_with_tier,
    PORTABLE_SQL_EXPR_CORE_LARK_GRAMMAR, PORTABLE_SQL_RESERVED_KEYWORDS, SQLITE_RESERVED_KEYWORDS,
};
#[allow(unused_imports)]
pub(in crate::grammar_trie) use keywords_and_idents::compile_describe_batch;
pub(in crate::grammar_trie) use keywords_and_idents::compile_open_describe_batch;
