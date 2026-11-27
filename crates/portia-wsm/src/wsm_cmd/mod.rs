//! Weight-Space Micromachines (`WSM`) falsifiers (`cue_falsifier`, `bf16_gate`), WSM-compliant
//! branchless register-gated multi-bank runtime multiplexer (`register_mux`), and sealed untouched
//! external WSM scorer custody (`custody_preflight`, `custody_runner`).

pub mod bf16_gate;
pub mod cue_falsifier;
pub mod custody_preflight;
pub mod custody_runner;
pub mod register_mux;

pub use bf16_gate::{run_bf16_physical_gate, Bf16PhysicalGateArmReceipt, Bf16PhysicalGateReport};
pub use cue_falsifier::{
    aggregate_cue_falsifier_tables, CueFalsifierObservation, CueFalsifierReport, PairedTwoByTwoTable,
};
pub use custody_preflight::{
    preflight_untouched_wsm_runner, CustodyPreflightReceipt, WsmEvalRowKind, WsmSuiteKind,
};
pub use custody_runner::{
    reduce_paired_custody_aggregates, run_sealed_wsm_custody_arm, CustodyAggregateReport,
    PairedArmComparison,
};
pub use register_mux::{BranchlessBankMuxSpec, BranchlessBankMuxState, step_branchless_bank_mux};
