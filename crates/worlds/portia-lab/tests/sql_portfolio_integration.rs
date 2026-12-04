//! Bank publication, native SQL replay and process-backed operator CLI tests.

#[path = "fixtures/bank_distribution.rs"]
mod bank_distribution;
#[path = "sql_portfolio_cases/cli.rs"]
mod cli;
#[path = "sql_portfolio_cases/lineage.rs"]
mod lineage;
#[path = "sql_portfolio_cases/postgres.rs"]
mod postgres;
#[path = "sql_portfolio_cases/trace.rs"]
mod trace;
