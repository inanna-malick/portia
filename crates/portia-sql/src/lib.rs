//! `portia-sql` — Cleanroom Relational Lens (`rusqlite::Connection` ⊥ `EpistemicOracle`),
//! C-Level SQLite `authorizer` & `preupdate_hook` Provenance, Shadow Relational Diffing,
//! `sqlparser::ast` Validation, & `proptest` Roguelite World Synthesis.

pub mod backend;
pub mod engine;
pub mod grammar_trie;
pub mod relational_ast;
pub mod roguelite_dungeon;
pub mod schema_normalizer;
pub mod v2_pointer_bridge;

pub use grammar_trie::{
    compile_epistemic_span_grammar, compile_sqlite_lark_grammar_for_schemas,
    inspect_all_table_schemas, inspect_table_schema, inspect_top_level_sql_clauses,
    is_quarantined_grammar_trie_decoy_column, sealed_mode_empty_payload_spec,
    validate_completed_sql_against_schemas, CatalogDiscovery, EpistemicSqlGrammarCartridge,
    SessionMutability, StewardWindow, TopLevelSqlClauseSummary, UPSTREAM_SQLITE_LARK_GRAMMAR,
};
pub use portia_core::{ColumnSchema, TableSchema};

pub use backend::{
    clone_sqlite_via_sqlx_or_backup, format_describe_table_rows, format_show_tables_rows,
    format_sql_blob_cell, normalize_sql_type_name, CanonicalSqlType, DbTarget, GuardedWriteOutcome,
    LiveSqlxPool, ReadonlyQueryOutcome, SqlDialectKind, SqlQueryBudget, SqlStreamLimitHit,
    SqlxMultiDbBackend,
};
pub use engine::{
    collect_read_tables_via_sqlite_authorizer, collect_tables_from_sql_query_ast,
    configure_hardened_sqlite, list_sqlite_user_tables, parse_normalized_probe_command,
    parse_read_or_probe_tables, parse_single_write_qualified_target_and_op,
    parse_single_write_statement_target_and_op, parse_single_write_target_table,
    rollback_and_release_savepoint, BytecodeAuthorizerTrace, ColumnRef, EngineError,
    NormalizedProbeCommand, QualifiedTableRef, SqlRow, SqlValue, SqlWriteOp,
};
pub use relational_ast::{
    col, qualified_col, ForeignKeyEdge, MutantMatchBasis, MutantMatchDiagnosis,
    RelationalSchemaGraph, SkippedCheckConstraintDiagnostic, SqlColumnExpr, SqlColumnRef,
    SqlComparisonOp, SqlIdent, SqlPredicateAst, SqlPredicateFrame, SqlRowDomainError,
    SqlScalarValue, SqlTruthValue, SqlTypeError,
};
