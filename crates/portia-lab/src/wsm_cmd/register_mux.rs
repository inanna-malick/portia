//! WSM-compliant branchless register-gated runtime weight-bank multiplexer (`wsm_cmd::register_mux`, `Brick 2B5`).
//!
//! Mirrors `weight-space-micromachines` (`COMPLIANCE.md` / `purist.py`): zero Python/Rust string `if/else`
//! branching—token-indexed `0/1` flag tables and linear threshold clamps advance fixed integer/one-hot
//! state registers via matrix multiply and gate per-bank deltas via `gate(c, v) = relu(v + BIG*(c-1)) - relu(-v + BIG*(c-1))`.

use serde::{Deserialize, Serialize};

/// Pure arithmetic ReLU multiplexer constant (`2^40`, exact over `f32`/`bf16` activation magnitudes in `f64`).
pub const BRANCHLESS_MUX_BIG_F64: f64 = 1_099_511_627_776.0;

/// Declarative specification of a fixed-table, branchless state-register weight-bank multiplexer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BranchlessBankMuxSpec {
    pub num_states: usize,
    pub num_banks: usize,
    pub vocab_size: usize,
    /// Fixed transition table `[num_states * num_token_classes -> next_state]` (`0..num_states`).
    pub token_class_of_vocab: Vec<u16>,
    pub num_token_classes: usize,
    /// Flattened `[num_states, num_token_classes]` next-state index table.
    pub transition_table: Vec<usize>,
    /// Flattened `[num_states, num_banks]` `0/1` bank-enable matrix (`1` = bank active in state `s`, `0` = exact zero).
    pub state_bank_enable: Vec<u8>,
}

/// Per-lane runtime state register (`0..num_states`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BranchlessBankMuxState {
    pub current_state: usize,
    pub steps_elapsed: usize,
}

/// Branchless arithmetic gate `gate(c, v) = relu(v + BIG*(c - 1)) - relu(-v + BIG*(c - 1))`
/// returning exact `0.0` when `c == 0.0` and exact `v` when `c == 1.0` for `|v| < BIG`.
#[inline]
#[must_use]
pub fn branchless_relu_gate(flag_01: f64, value: f64) -> f64 {
    let shift = BRANCHLESS_MUX_BIG_F64 * (flag_01 - 1.0);
    (value + shift).max(0.0) - (-value + shift).max(0.0)
}

/// Advance `state` on `emitted_token_id` via one-hot table contraction (`0` data-dependent branches)
/// and combine candidate `bank_deltas` (`[num_banks][hidden_dim]`) through [`branchless_relu_gate`].
pub fn step_branchless_bank_mux(
    _spec: &BranchlessBankMuxSpec,
    _state: &mut BranchlessBankMuxState,
    _emitted_token_id: u32,
    _bank_deltas: &[Vec<f64>],
    _hidden_dim: usize,
) -> Result<Vec<f64>, String> {
    todo!("Brick 2B5: branchless one-hot register transition & ReLU-muxed multi-bank sum")
}
