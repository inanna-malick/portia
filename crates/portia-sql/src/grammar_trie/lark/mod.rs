//! Portable ANSI SQL Lark specialization, 3-dialect reserved keywords, and programmatic schema-parameterized DML lowering.

mod dml_builder;
mod keywords_and_idents;
mod numeric_exprs;

pub(in crate::grammar_trie) use keywords_and_idents::{
    compile_schema_ident_lark_rule_and_terminal, specialize_portable_lark_for_schemas,
};
pub(crate) use keywords_and_idents::quote_sqlite_ident_if_needed;
pub use keywords_and_idents::{
    compile_portable_lark_grammar_for_schemas,
    compile_portable_lark_grammar_for_schemas_for_dialect, compile_sqlite_lark_grammar_for_schemas,
    is_portable_sql_reserved_keyword, is_sqlite_reserved_keyword, PORTABLE_ANSI_FUNC_RULE,
    PORTABLE_SQL_DML_LARK_GRAMMAR, PORTABLE_SQL_RESERVED_KEYWORDS, SQLITE_RESERVED_KEYWORDS,
    UPSTREAM_SQLITE_LARK_GRAMMAR,
};
