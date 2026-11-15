//! `portia-sql` — Unified Multi-Database Relational Lens (`SqlxMultiDbBackend` ⊥ `EpistemicOracle`),
//! VDBE `EXPLAIN` & Steward Multiset Provenance, Shadow Relational Diffing,
//! & `sqlparser::ast` Validation.

pub mod backend;
pub mod bound_sql;
pub mod engine;
pub mod grammar_trie;
pub mod relational_ast;
pub mod schema_normalizer;
pub mod session;
pub mod table_name;
pub mod v2_pointer_bridge;

pub use bound_sql::{
    bind_query_ast, bind_sql_for_dialect, BoundReadQuery, BoundSqlStatement, BoundWriteStatement,
    SqlBindError, WriteScopeProbe,
};

pub use grammar_trie::{
    compile_epistemic_span_grammar, compile_portable_lark_grammar_for_schemas,
    compile_portable_lark_grammar_for_schemas_for_dialect, compile_sqlite_lark_grammar_for_schemas,
    inspect_all_table_schemas, inspect_table_schema, inspect_top_level_sql_clauses,
    is_portable_sql_reserved_keyword, is_quarantined_grammar_trie_decoy_column,
    sealed_mode_empty_payload_spec, validate_completed_sql_against_schemas,
    validate_completed_sql_against_schemas_for_dialect, CatalogDiscovery,
    EpistemicSqlGrammarCartridge, SessionMutability, SqlJoinClauseShape, SqlQuoteBalance,
    SqlSelectProjectionShape, SqlStatementVerb, SqlWhereClauseShape, StewardWindow,
    TopLevelSqlClauseSummary, PORTABLE_SQL_DML_LARK_GRAMMAR, PORTABLE_SQL_RESERVED_KEYWORDS,
    UPSTREAM_SQLITE_LARK_GRAMMAR,
};
pub use portia_core::{ColumnConstraint, ColumnSchema, TableSchema};
pub use table_name::{IdentifierCaseSemantics, TableName};

pub use backend::{
    clone_sqlite_via_sqlx_or_backup, format_describe_table_rows, format_show_tables_rows,
    format_sql_blob_cell, normalize_sql_type_name, redact_db_url_credentials, scrub_db_url_error,
    CanonicalSqlType, DbAccessMode, DbTarget, GuardedWriteError, GuardedWriteOutcome,
    LiveSqlxPool, ReadonlyQueryError, ReadonlyQueryOutcome, RedactedDbDisplay, SqlDialectKind,
    SqlQueryBudget, SqlStreamLimitHit, SqlxMultiDbBackend,
};
pub use engine::{
    clone_backend_to_temp, collect_read_tables_via_sqlite_authorizer,
    collect_tables_from_sql_query_ast, collect_tables_from_sql_query_ast_for_dialect,
    diff_shadow_databases, dump_all_tables, list_sqlite_user_tables,
    parse_normalized_probe_command, parse_normalized_probe_command_for_dialect,
    parse_normalized_probe_command_typed, parse_normalized_probe_command_typed_for_dialect,
    parse_read_or_probe_tables, parse_read_or_probe_tables_for_dialect,
    parse_read_or_probe_tables_typed, parse_read_or_probe_tables_typed_for_dialect,
    parse_single_write_qualified_target_and_op,
    parse_single_write_qualified_target_and_op_for_dialect,
    parse_single_write_statement_target_and_op,
    parse_single_write_statement_target_and_op_for_dialect, parse_single_write_target_table,
    verify_shadow_equivalence, ColumnRef, EngineError, NormalizedProbeCommand, QualifiedTableRef,
    SqlAstError, SqlObjectNameError, SqlRow, SqlValue, SqlWriteOp,
};
pub use relational_ast::{
    col, qualified_col, ForeignKeyEdge, MutantMatchBasis, MutantMatchDiagnosis,
    RelationalSchemaGraph, SkippedCheckConstraintDiagnostic, SqlColumnExpr, SqlColumnRef,
    SqlComparisonOp, SqlIdent, SqlPredicateAst, SqlPredicateFrame, SqlRowDomainError,
    SqlScalarValue, SqlTruthValue, SqlTypeError,
};
pub use session::{
    classify_ask_prompt_kind, ensure_none_of_above_escape_choice, extract_ask_interaction_mode,
    extract_ask_select_choices, extract_clarification_from_ask_observation,
    format_ask_context_hint, format_ask_payload_for_display, format_driver_observation_for_worker,
    format_live_schema_summary, format_observation_wire_chunk, parse_ask_user_reply,
    parse_ask_user_reply_for_kind, parse_steward_policy_cell, resolve_ask_interaction_mode,
    resolve_clarification_steward_ask_from_rows,
    resolve_clarification_steward_ask_from_rows_with_columns,
    resolve_clarification_steward_ask_from_rows_with_scoped_columns, row_has_steward_ask_policy,
    row_has_steward_ask_policy_in_columns, row_has_steward_ask_policy_in_scoped_columns,
    row_has_steward_deny_policy_in_columns, row_has_steward_deny_policy_in_scoped_columns,
    steward_column_matches, steward_column_matches_in_tables, strip_markdown_code_fence,
    summarize_candidate_row_choice, AskChitchatPolicy, AskDecision, AskInteractionMode,
    AskObservationState, AskPromptKind, AskUserReply, AskWidgetKind, AstOperation,
    CachedTurnGrammar, ColumnSchemaInfo, CoroutineStepEffect, DatabaseSnapshot,
    DriverInterruptHandle, DriverObservation, EpistemicDomainEnv, EpisodeObservation,
    LiveSqlSessionDriver, ObservationOperation, ObservationWireChunk, ReadObservation,
    ReadPreviewSnapshot, ReadPurpose, SqlExecutionBudget, SqlExecutionLimitHit, TableSchemaInfo,
    TaskEpistemicState, TaskWriteHistory, TurnStepDisposition, ASK_PERMISSION_HEADER_TAG,
    DEFAULT_MAX_MATERIALIZED_BYTES, DEFAULT_MAX_MATERIALIZED_ROWS, DEFAULT_MAX_QUERY_ELAPSED,
    NONE_OF_ABOVE_ENTER_TEXT_CHOICE,
};
