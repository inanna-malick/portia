//! Relational predicate ASTs, structured SQL identifiers, Kleene three-valued row evaluation,
//! single-bug AST mutant diagnostics, and multi-DB [`RelationalSchemaGraph`]s.
//!
//! Organized into three conceptual rooms:
//! - [`predicate`]: Structured identifiers, scalar literals/ops, `SqlPredicateAst`, EDSL, & `sqlparser` lowering
//! - [`eval`]: Kleene 3-valued row evaluation, SQLite affinity coercion, schema type-checking, & AST mutant diagnosis
//! - [`schema`]: `RelationalSchemaGraph`, FK reachability coalgebras, & `CHECK` constraint AST import

mod eval;
mod predicate;
mod schema;

#[cfg(test)]
mod tests;

pub use portia_core::{ColumnSchema, TableSchema};

pub use eval::{MutantMatchBasis, MutantMatchDiagnosis, SqlRowDomainError, SqlTypeError};
pub use predicate::{
    col, qualified_col, SqlColumnExpr, SqlColumnRef, SqlComparisonOp, SqlIdent, SqlPredicateAst,
    SqlPredicateFrame, SqlScalarValue, SqlTruthValue,
};
pub use schema::{
    validate_check_predicate_against_table_schema, ForeignKeyEdge, RelationalSchemaGraph,
    SkippedCheckConstraintDiagnostic,
};
