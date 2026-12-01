//! Sealed `DriverObservation` envelope, typed operation tags (`ObservationOperation`),
//! and plain-text `<tool_response>` wire serialization (`format_observation_wire_chunk`).

mod column_sketch;
mod envelope;
mod ops;
mod psql_wire;
mod sketch_ddl;
mod wire;

pub use envelope::{
    strip_markdown_code_fence, ColumnSchemaInfo, DriverObservation, EpistemicDomainEnv,
    EpisodeObservation, ObservationOperation, ObservationWireChunk, ReadPurpose, RepeatedRead,
    CommittedWriteSummary, SqlExecutionLimitHit, TableName, TableSchemaInfo, WriteCommitReceipt,
};
pub use psql_wire::{
    format_psql_cell, format_psql_read_body, format_psql_row_line, parse_sql_tool_response_wire, strip_read_only_trailer,
    ParsedSqlToolResponse,
};
pub(crate) use sketch_ddl::format_constraint_rollback;
pub use sketch_ddl::{
    render_show_tables_catalog_sql_paged, witnessed_catalog_entries, witnessed_catalog_page, WitnessedCatalogEntry, MAX_SHOW_TABLES_OFFSET, MAX_SHOW_TABLES_PAGE_ROWS,
    format_ddl_ident, format_fk_violation_hint, render_describe_table_ddl_sketch,
    render_describe_tables_ddl_sketch, render_show_tables_catalog_sql, witnessed_describe_prefix, DESCRIBE_BODY_BYTES,
};
pub use wire::{
    allocate_unique_json_column_keys, format_live_schema_summary,
    format_observation_wire_chunk, project_wire_read_cells, truncate_wire_cell_value,
    wire_visible_read_rows, MAX_REPEATED_READ_INLINE_ROWS,
    MAX_WIRE_CELL_CHARS, MAX_WIRE_OBSERVATION_BYTES, MAX_WIRE_OBSERVATION_ROWS,
    MAX_WIRE_PROBE_BYTES, MAX_WIRE_PROBE_ROWS,
};
