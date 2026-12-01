//! SQL relational provenance (`sqlparser::ast` + VDBE `EXPLAIN`), normalized probe parsing,
//! schema-qualified DML target verification, and `SqlxMultiDbBackend` shadow diffing.

mod authorizer;
mod order;
mod query_ast;
mod row_provenance;
mod shadow_diff;
mod types;

#[cfg(test)]
mod tests;

pub(crate) use row_provenance::server_read_base_tables;
pub use authorizer::{
    collect_read_tables_via_sqlite_authorizer, list_sqlite_user_tables,
    DEFAULT_SQLITE_BUSY_TIMEOUT_MS,
};
pub use order::{reference_order_rank_sql, reference_order_ranks};
pub use portia_sql_types::SqlScalar;
pub use query_ast::{
    insert_has_destructive_conflict_clause, parse_normalized_probe_command_typed_for_dialect,
    parse_read_or_probe_tables, parse_single_write_target_table, NormalizedProbeCommand,
    QualifiedTableRef, SqlAstError, SqlObjectNameError, SqlWriteOp,
};
pub use row_provenance::{
    candidate_removal_matches, computed_context_column, declared_view_projection_column,
    inspect_row_provenance,
    inspect_row_provenance_with_handles, probe_mutation, projected_origins, with_context_columns,
    CandidateObservation, CandidateRemovalEffect, RowProvenanceReport,
};
pub use shadow_diff::{
    clone_backend_to_temp, diff_shadow_databases, dump_all_tables, verify_shadow_equivalence,
};
pub(crate) use types::scalar_from_wire_json;
pub use types::{
    ColumnRef, DatabaseSnapshot, EngineError, FogOfWarPageMetadata, KeyedRow, PageContinuation,
    RelationalDiff, RowModification, SqlRow, TableDiff,
};
