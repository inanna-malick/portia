//! Live oracle capture and worker integration tests.
#[path = "fixtures/oracle_capture/mod.rs"]
mod fixture;
#[path = "fixtures/oracle_capture/checkpoint_worker.rs"]
mod checkpoint_worker;
#[path = "fixtures/oracle_capture/tokenized.rs"]
mod tokenized;
#[path = "oracle_capture_cases/bank_writers.rs"]
mod bank_writers;
#[path = "oracle_capture_cases/e2e.rs"]
mod e2e;
#[path = "oracle_capture_cases/operational.rs"]
mod operational;
#[path = "oracle_capture_cases/parallel_jobs.rs"]
mod parallel_jobs;
#[path = "oracle_capture_cases/phase_banks.rs"]
mod phase_banks;
#[path = "oracle_capture_cases/rollout_reports.rs"]
mod rollout_reports;
#[path = "oracle_capture_cases/signed_wire.rs"]
mod signed_wire;
#[path = "worker_contracts/contract_live.rs"]
mod contract_live;
#[path = "worker_contracts/rollout_live.rs"]
mod rollout_live;
#[path = "worker_contracts/worker_and_cli.rs"]
mod worker_and_cli;
#[path = "worker_contracts/node_rollout.rs"]
mod node_rollout;
#[path = "worker_contracts/live_clarification/mod.rs"]
mod live_clarification;
#[path = "worker_contracts/playtest_live.rs"]
mod playtest_live;
#[path = "worker_contracts/router_ranking.rs"]
mod router_ranking;
