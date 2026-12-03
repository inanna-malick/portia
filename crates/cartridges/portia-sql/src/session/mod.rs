//! Schema-agnostic multi-database session environment (`LiveSqlSessionDriver`),
//! sealed `DriverObservation` & `<tool_response>` wire envelopes, conversational `[MODE: Ask]`
//! clarification, out-of-context `[MODE: Write]` confirmation, and `portia_runtime::EpistemicDomainEnv` integration.

pub mod ask_protocol;
pub mod observation;
pub mod plan_synth;
pub mod sql_session;

#[cfg(test)]
mod tests;

pub use crate::engine::{
    collect_read_tables_via_sqlite_authorizer, list_sqlite_user_tables,
    parse_read_or_probe_tables, parse_single_write_target_table, EngineError, SqlWriteOp,
};
pub use crate::table_name::{IdentifierCaseSemantics, TableName};

pub use ask_protocol::{
    extract_ask_interaction_mode, extract_clarification_from_ask_observation,
    format_abstain_payload_for_display, format_ask_payload_for_display, parse_ask_user_reply,
    parse_clarification_reply, AskInteractionMode, AskUserReply, CoroutineStepEffect,
    WriteConfirmReply, WriteConfirmState,
};
pub use observation::{
    format_ddl_ident, format_fk_violation_hint, format_live_schema_summary,
    format_observation_wire_chunk, format_psql_cell, format_psql_read_body, format_psql_row_line,
    parse_sql_tool_response_wire, strip_read_only_trailer, project_wire_read_cells, render_describe_table_ddl_sketch,
    render_describe_tables_ddl_sketch, render_show_tables_catalog_sql, strip_markdown_code_fence,
    render_show_tables_catalog_sql_paged, witnessed_catalog_entries, witnessed_catalog_page, WitnessedCatalogEntry, MAX_SHOW_TABLES_OFFSET, MAX_SHOW_TABLES_PAGE_ROWS,
    wire_visible_read_rows, ColumnSchemaInfo, DriverObservation, EpistemicDomainEnv,
    EpisodeObservation, ObservationOperation, ParsedSqlToolResponse, ReadPurpose, TableSchemaInfo,
    WriteCommitReceipt, MAX_REPEATED_READ_INLINE_ROWS,
    witnessed_describe_prefix, DESCRIBE_BODY_BYTES, MAX_WIRE_OBSERVATION_BYTES, MAX_WIRE_PROBE_BYTES,
};
pub use plan_synth::{synthesize_step_grounded_plan_line, MAX_SYNTHESIZED_PLAN_CHARS};
pub use portia_core::{PriorReadState, ResultRowPresence, SessionPolicyError, SessionWritePolicy};
pub use portia_runtime::{
    allocate_unique_json_column_keys, truncate_wire_cell_value, AskChitchatPolicy, AskWidgetKind,
    CachedTurnGrammar, ObservationWireChunk, TurnStepDisposition, MAX_WIRE_CELL_CHARS,
    MAX_WIRE_OBSERVATION_ROWS, MAX_WIRE_PROBE_ROWS,
};
pub use sql_session::{
    DatabaseSnapshot, DriverInterruptHandle, EpochObservationWindow, LiveSqlSessionDriver, ReadPreviewSnapshot,
    SessionDbWriteLedger, SqlExecutionBudget, SqlExecutionLimitHit, TaskAskLatch, TaskEpistemicState,
    DEFAULT_MAX_MATERIALIZED_BYTES, DEFAULT_MAX_MATERIALIZED_ROWS, DEFAULT_MAX_QUERY_ELAPSED,
};
