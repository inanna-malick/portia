//! Kleene three-valued row evaluation, SQLite affinity coercion, schema type-checking, and AST mutant diagnosis.

mod coercion;
mod mutant_diag;
mod row_eval;
mod type_check;

pub use coercion::SqlRowDomainError;
pub use mutant_diag::{MutantMatchBasis, MutantMatchDiagnosis};
pub use type_check::SqlTypeError;
