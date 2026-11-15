//! Schema-agnostic multi-database session environment (`LiveSqlSessionDriver`),
//! sealed `DriverObservation` & `<tool_response>` wire envelopes, Steward `[MODE: ASK]`
//! protocol classification, and `portia_runtime::EpistemicDomainEnv` integration.

pub mod ask_protocol;
pub mod observation;
pub mod observation_ops;
pub mod sql_session;
pub mod table_name;
pub mod wire_obs;
#[cfg(test)]
mod tests;

pub use crate::engine::{
    collect_read_tables_via_sqlite_authorizer, collect_tables_from_sql_query_ast,
    list_sqlite_user_tables, parse_read_or_probe_tables,
    parse_single_write_statement_target_and_op, parse_single_write_target_table, EngineError,
    SqlWriteOp,
};

pub use ask_protocol::{
    classify_ask_prompt_kind, ensure_none_of_above_escape_choice, extract_ask_interaction_mode,
    extract_ask_select_choices, extract_clarification_from_ask_observation,
    format_ask_context_hint, format_ask_payload_for_display, parse_ask_user_reply,
    parse_ask_user_reply_for_kind, parse_steward_policy_cell, resolve_ask_interaction_mode,
    resolve_clarification_steward_ask_from_rows,
    resolve_clarification_steward_ask_from_rows_with_columns,
    resolve_clarification_steward_ask_from_rows_with_scoped_columns, row_has_steward_ask_policy,
    row_has_steward_ask_policy_in_columns, row_has_steward_ask_policy_in_scoped_columns,
    row_has_steward_deny_policy_in_columns, row_has_steward_deny_policy_in_scoped_columns,
    steward_column_matches, steward_column_matches_in_tables, summarize_candidate_row_choice,
    AskDecision, AskInteractionMode, AskObservationState, AskPromptKind, AskUserReply,
    CoroutineStepEffect, ReadObservation, ASK_PERMISSION_HEADER_TAG,
    NONE_OF_ABOVE_ENTER_TEXT_CHOICE,
};
pub use observation::{
    strip_markdown_code_fence, AstOperation, ColumnSchemaInfo, DriverObservation,
    EpistemicDomainEnv, EpisodeObservation, ObservationOperation, ReadPurpose, TableName,
    TableSchemaInfo,
};
pub use portia_runtime::{
    allocate_unique_json_column_keys, truncate_wire_cell_value, AskChitchatPolicy, AskWidgetKind,
    CachedTurnGrammar, ObservationWireChunk, TurnStepDisposition, MAX_WIRE_CELL_CHARS,
    MAX_WIRE_OBSERVATION_ROWS, MAX_WIRE_PROBE_ROWS,
};
pub use sql_session::{
    DatabaseSnapshot, DenialSource, DriverInterruptHandle, LiveSqlSessionDriver,
    ReadPreviewSnapshot, SqlExecutionBudget, SqlExecutionLimitHit, TaskEpistemicState,
    TaskWriteHistory, DEFAULT_MAX_MATERIALIZED_BYTES, DEFAULT_MAX_MATERIALIZED_ROWS,
    DEFAULT_MAX_QUERY_ELAPSED,
};
pub use table_name::IdentifierCaseSemantics;
pub use wire_obs::{
    format_driver_observation_for_worker, format_live_schema_summary,
    format_observation_wire_chunk, MAX_WIRE_OBSERVATION_BYTES, MAX_WIRE_PROBE_BYTES,
};
