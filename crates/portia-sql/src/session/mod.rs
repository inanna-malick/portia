//! Schema-agnostic multi-database session environment (`LiveSqlSessionDriver`),
//! sealed `DriverObservation` & `<tool_response>` wire envelopes, conversational `[MODE: ASK]`
//! clarification, out-of-context `[MODE: WRITE]` confirmation, and `portia_runtime::EpistemicDomainEnv` integration.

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
    extract_ask_interaction_mode, extract_clarification_from_ask_observation,
    format_ask_payload_for_display, parse_ask_user_reply, parse_clarification_reply,
    AskInteractionMode, AskUserReply, CoroutineStepEffect, WriteConfirmReply, WriteConfirmState,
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
    DatabaseSnapshot, DriverInterruptHandle, LiveSqlSessionDriver, ReadPreviewSnapshot,
    SqlExecutionBudget, SqlExecutionLimitHit, TaskEpistemicState, TaskWriteHistory,
    DEFAULT_MAX_MATERIALIZED_BYTES, DEFAULT_MAX_MATERIALIZED_ROWS, DEFAULT_MAX_QUERY_ELAPSED,
};
pub use table_name::IdentifierCaseSemantics;
pub use wire_obs::{
    format_driver_observation_for_worker, format_live_schema_summary,
    format_observation_wire_chunk, MAX_WIRE_OBSERVATION_BYTES, MAX_WIRE_PROBE_BYTES,
};
