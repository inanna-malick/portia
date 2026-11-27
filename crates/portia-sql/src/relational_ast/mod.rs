//! Relational predicate ASTs, structured SQL identifiers, and multi-database schema graphs.

mod predicate;
mod schema;

#[cfg(test)]
mod tests;

pub use crate::schema::{ColumnSchema, TableSchema};

pub use predicate::{
    col, qualified_col, SqlColumnExpr, SqlColumnRef, SqlComparisonOp, SqlIdent, SqlPredicateAst,
    SqlPredicateFrame, SqlScalarValue,
};
pub use schema::{
    validate_check_predicate_against_table_schema, ForeignKeyEdge, RelationalSchemaGraph,
    SkippedCheckConstraintDiagnostic,
};
