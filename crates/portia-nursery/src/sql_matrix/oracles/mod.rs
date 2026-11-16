//! Shadow-SQLite reference oracles for read/join queries, governed DML, and stateful REPL sessions.

pub mod dml;
pub mod dml_flaws;
pub mod dml_trap;
pub mod query;
pub mod repl;
pub mod repl_plan;
