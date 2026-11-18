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

pub use authorizer::{
    collect_read_tables_via_sqlite_authorizer, list_sqlite_user_tables,
    DEFAULT_SQLITE_BUSY_TIMEOUT_MS,
};
pub use order::reference_order_ranks;
pub use query_ast::{
    collect_tables_from_sql_query_ast, collect_tables_from_sql_query_ast_for_dialect,
    insert_has_destructive_conflict_clause, parse_normalized_probe_command,
    parse_normalized_probe_command_for_dialect,
    parse_normalized_probe_command_typed, parse_normalized_probe_command_typed_for_dialect,
    parse_read_or_probe_tables, parse_read_or_probe_tables_for_dialect,
    parse_read_or_probe_tables_typed, parse_read_or_probe_tables_typed_for_dialect,
    parse_single_write_qualified_target_and_op,
    parse_single_write_qualified_target_and_op_for_dialect,
    parse_single_write_statement_target_and_op,
    parse_single_write_statement_target_and_op_for_dialect, parse_single_write_target_table,
    NormalizedProbeCommand, QualifiedTableRef, SqlAstError, SqlObjectNameError, SqlWriteOp,
};
pub use row_provenance::{probe_mutation, candidate_removal_matches, CandidateRemovalEffect, inspect_row_provenance, inspect_row_provenance_with_handles, computed_context_column, projected_origins, with_context_columns, CandidateObservation, RowProvenanceReport};
pub use shadow_diff::{
    clone_backend_to_temp, diff_shadow_databases, dump_all_tables, verify_shadow_equivalence,
};
pub use types::{
    ColumnRef, DatabaseSnapshot, EngineError, FogOfWarPageMetadata, KeyedRow, PageContinuation,
    RelationalDiff, RowModification, SqlRow, SqlValue, TableDiff,
};
