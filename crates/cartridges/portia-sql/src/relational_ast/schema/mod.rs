//! Multi-table `RelationalSchemaGraph`, foreign-key reachability coalgebras, and `CHECK` constraint AST import.

mod check_import;
mod graph;
mod introspect;

pub use check_import::validate_check_predicate_against_table_schema;
pub use graph::{ForeignKeyEdge, RelationalSchemaGraph, SkippedCheckConstraintDiagnostic};
