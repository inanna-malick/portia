//! Procedural `oracle_capture` end-to-end, 20-rule `OrientTrunk` (`40` slots), and `--jobs 3`
//! deterministic parity test submodule.

mod e2e;
pub(super) mod fixture;
mod operational;
mod parallel_jobs;
mod signed_wire;
