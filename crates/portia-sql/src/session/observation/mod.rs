//! Sealed `DriverObservation` envelope, typed operation tags (`ObservationOperation`),
//! and `<tool_response>` wire serialization (`format_observation_wire_chunk`).

mod envelope;
mod ops;
mod wire;

pub use envelope::{
    strip_markdown_code_fence, ColumnSchemaInfo, DriverObservation, EpistemicDomainEnv,
    EpisodeObservation, ObservationOperation, ObservationWireChunk, ReadPurpose, RepeatedRead,
    SqlExecutionLimitHit, TableName, TableSchemaInfo, WriteCommitReceipt,
};
pub use wire::{
    allocate_unique_json_column_keys, format_live_schema_summary, format_observation_wire_chunk,
    truncate_wire_cell_value, wire_visible_read_rows, MAX_REPEATED_READ_INLINE_ROWS,
    MAX_WIRE_CELL_CHARS, MAX_WIRE_OBSERVATION_BYTES, MAX_WIRE_OBSERVATION_ROWS,
    MAX_WIRE_PROBE_BYTES, MAX_WIRE_PROBE_ROWS,
};
