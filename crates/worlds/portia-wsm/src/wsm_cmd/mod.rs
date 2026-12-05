//! Branchless register-gated multi-bank runtime multiplexer (`register_mux`).

pub mod register_mux;

pub use register_mux::{BranchlessBankMuxSpec, BranchlessBankMuxState, step_branchless_bank_mux};
