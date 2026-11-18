//! Sealed `DriverObservation` envelope, typed operation tags (`ObservationOperation`),
//! and `<tool_response>` wire serialization (`format_observation_wire_chunk`).

mod envelope;
mod ops;
mod wire;

pub use envelope::{
    strip_markdown_code_fence, AstOperation, ColumnSchemaInfo, DriverObservation,
    EpistemicDomainEnv, EpisodeObservation, ObservationOperation, ObservationWireChunk,
    ReadPurpose, RepeatedRead, SqlExecutionLimitHit, TableName, TableSchemaInfo,
};
pub use wire::{
    allocate_unique_json_column_keys, format_driver_observation_for_worker,
    format_live_schema_summary, format_observation_wire_chunk, wire_visible_read_rows, truncate_wire_cell_value,
    MAX_WIRE_CELL_CHARS, MAX_WIRE_OBSERVATION_BYTES, MAX_WIRE_OBSERVATION_ROWS,
    MAX_WIRE_PROBE_BYTES, MAX_WIRE_PROBE_ROWS,
};
