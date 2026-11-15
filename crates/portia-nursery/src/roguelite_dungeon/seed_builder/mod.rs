//! Unified Tensor-Product SQL Scenario Compiler ([`UnifiedSqlScenarioSpec`] & [`UnifiedSqlScenarioInstance`])
//! seeding [`portia_sql::SqlxMultiDbBackend`] in-memory or on-disk SQLite files across all stress dimensions.

mod primary_ddl;
mod row_formatter;
mod secondary_ddl;
mod spec;

#[cfg(test)]
mod tests;

pub use crate::roguelite_lattice::WavePermutation;
pub use spec::{arb_unified_sql_scenario_spec, UnifiedSqlScenarioInstance, UnifiedSqlScenarioSpec};
