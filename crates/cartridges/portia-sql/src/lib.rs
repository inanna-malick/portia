//! `portia-sql` — Unified Multi-Database Relational Lens (`SqlxMultiDbBackend` ⊥ `EpistemicOracle`),
//! VDBE `EXPLAIN` Read-Table Provenance, Shadow Relational Diffing, & Single-Pass `BoundSqlStatement` Validation.

pub mod backend;
pub mod bound_sql;
pub mod engine;
pub mod grammar_trie;
pub mod relational_ast;
pub use portia_sql_types::{
    CanonicalF64, ProjectionMatch, ResultPayload, ResultPayloadError, ResultRowObject,
    ResultRowSource, ResultWireCommit, TypedRelation,
};
#[cfg(feature = "compiler-bridge")]
pub mod recipes;
pub mod schema;
pub mod schema_normalizer;
pub mod session;
pub mod table_name;
#[cfg(feature = "compiler-bridge")]
pub mod v2_pointer_bridge;

pub use bound_sql::{
    bind_query_ast, bind_sql_for_dialect, extract_dml_literal_write_relations, inspect_sql_for_dialect, is_sql_utterance,
    BoundReadQuery, BoundSqlStatement, BoundWriteStatement, InsertColumnCheck, SqlBindError,
    WriteScopeProbe,
};

pub use grammar_trie::{
    compile_epistemic_span_grammar,
    compile_portable_lark_grammar_for_schemas,
    compile_portable_lark_grammar_for_schemas_for_dialect, compile_sqlite_lark_grammar_for_schemas,
    inspect_all_table_schemas, inspect_table_schema, is_portable_sql_reserved_keyword,
    specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier,
    sealed_mode_empty_payload_spec, validate_completed_sql_against_schemas,
    validate_completed_sql_against_schemas_for_dialect, CatalogDiscovery, DiscoveryPhase,
    EpistemicPhaseState, EpistemicSqlGrammarCartridge, PendingWriteObligation, SessionMutability, TaskCommitState, SqlDecisionEvidence, WriteRejection,
    PORTABLE_SQL_EXPR_CORE_LARK_GRAMMAR, PORTABLE_SQL_RESERVED_KEYWORDS,
};
pub use portia_core::{FirstRowAbortReason, PriorReadState, ReadCompleteness, ReadTruncationReason, ResultRowPresence, SessionPolicyError, SessionWritePolicy, WriteConfirmReply, WriteConfirmState};
pub use crate::schema::{ColumnConstraint, ColumnGenerationPolicy, ColumnSchema, TableRowCount, TableSchema};
pub use table_name::{IdentifierCaseSemantics, TableName};

pub use backend::{
    clone_sqlite_via_sqlx_or_backup, format_describe_table_rows, format_show_tables_rows,
    format_sql_blob_cell, normalize_sql_type_name, redact_db_url_credentials, scrub_db_url_error,
    CanonicalSqlType, DbAccessMode, DbTarget, GuardedWriteError, GuardedWriteOutcome, LiveSqlxPool,
    ReadonlyQueryError, ReadonlyQueryOutcome, RedactedDbDisplay, SqlDialectKind, SqlQueryBudget,
    SqlStreamLimitHit, SqlxMultiDbBackend,
};
pub use engine::{
    candidate_removal_matches, clone_backend_to_temp, collect_read_tables_via_sqlite_authorizer,
    computed_context_column, declared_view_projection_column, diff_shadow_databases,
    dump_all_tables, inspect_row_provenance,
    inspect_row_provenance_with_handles, list_sqlite_user_tables,
    parse_normalized_probe_command_typed_for_dialect, parse_read_or_probe_tables,
    parse_single_write_target_table, probe_mutation, projected_origins, reference_order_rank_sql, reference_order_ranks,
    verify_shadow_equivalence, with_context_columns, CandidateObservation, CandidateRemovalEffect,
    ColumnRef, EngineError, NormalizedProbeCommand, QualifiedTableRef, RowProvenanceReport,
    SqlAstError, SqlObjectNameError, SqlRow, SqlScalar, SqlWriteOp,
};
pub use relational_ast::{
    col, qualified_col, ForeignKeyEdge, RelationalSchemaGraph, SkippedCheckConstraintDiagnostic,
    SqlColumnExpr, SqlColumnRef, SqlComparisonOp, SqlIdent, SqlPredicateAst, SqlPredicateFrame,
    SqlScalarValue,
};
pub use session::{
    extract_ask_interaction_mode, extract_clarification_from_ask_observation,
    format_abstain_payload_for_display, format_ask_payload_for_display, format_live_schema_summary,
    format_observation_wire_chunk, parse_ask_user_reply, parse_clarification_reply,
    strip_markdown_code_fence, synthesize_step_grounded_plan_line, AskChitchatPolicy,
    AskInteractionMode, AskUserReply, AskWidgetKind, CachedTurnGrammar, ColumnSchemaInfo,
    CoroutineStepEffect, DatabaseSnapshot, DriverInterruptHandle, DriverObservation,
    EpisodeObservation, EpistemicDomainEnv, EpochObservationWindow, LiveSqlSessionDriver, ObservationOperation,
    ObservationWireChunk, ReadPreviewSnapshot, ReadPurpose, SessionDbWriteLedger,
    SqlExecutionBudget, SqlExecutionLimitHit, TableSchemaInfo, TaskAskLatch, TaskEpistemicState,
    TurnStepDisposition, WriteCommitReceipt, DEFAULT_MAX_MATERIALIZED_BYTES,
    DEFAULT_MAX_MATERIALIZED_ROWS, DEFAULT_MAX_QUERY_ELAPSED, MAX_REPEATED_READ_INLINE_ROWS,
    MAX_SYNTHESIZED_PLAN_CHARS,
};
