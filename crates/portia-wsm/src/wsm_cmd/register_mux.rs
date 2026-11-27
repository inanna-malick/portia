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

fn validate_mux_spec(
    spec: &BranchlessBankMuxSpec,
    state: &BranchlessBankMuxState,
    emitted_token_id: u32,
    bank_deltas: &[Vec<f64>],
    hidden_dim: usize,
) -> Result<(usize, usize), String> {
    if spec.num_states == 0 {
        return Err("num_states must be >= 1".to_owned());
    }
    if spec.num_token_classes == 0 {
        return Err("num_token_classes must be >= 1".to_owned());
    }
    if spec.vocab_size == 0 {
        return Err("vocab_size must be >= 1".to_owned());
    }
    if spec.token_class_of_vocab.len() != spec.vocab_size {
        return Err(format!(
            "token_class_of_vocab length ({}) != vocab_size ({})",
            spec.token_class_of_vocab.len(),
            spec.vocab_size
        ));
    }
    let expected_transitions = spec
        .num_states
        .checked_mul(spec.num_token_classes)
        .ok_or_else(|| "num_states * num_token_classes overflowed usize".to_owned())?;
    if spec.transition_table.len() != expected_transitions {
        return Err(format!(
            "transition_table length ({}) != num_states * num_token_classes ({expected_transitions})",
            spec.transition_table.len()
        ));
    }
    if let Some((idx, &ns)) = spec
        .transition_table
        .iter()
        .enumerate()
        .find(|(_, &ns)| ns >= spec.num_states)
    {
        return Err(format!(
            "transition_table[{idx}] = {ns} out of bounds for num_states = {}",
            spec.num_states
        ));
    }
    let expected_enables = spec
        .num_states
        .checked_mul(spec.num_banks)
        .ok_or_else(|| "num_states * num_banks overflowed usize".to_owned())?;
    if spec.state_bank_enable.len() != expected_enables {
        return Err(format!(
            "state_bank_enable length ({}) != num_states * num_banks ({expected_enables})",
            spec.state_bank_enable.len()
        ));
    }
    if let Some((idx, &en)) = spec
        .state_bank_enable
        .iter()
        .enumerate()
        .find(|(_, &en)| en > 1)
    {
        return Err(format!(
            "state_bank_enable[{idx}] = {en} must be binary 0 or 1"
        ));
    }
    if state.current_state >= spec.num_states {
        return Err(format!(
            "current_state ({}) >= num_states ({})",
            state.current_state, spec.num_states
        ));
    }
    let tok_idx = usize::try_from(emitted_token_id)
        .map_err(|_| format!("emitted_token_id ({emitted_token_id}) overflows usize"))?;
    if tok_idx >= spec.vocab_size {
        return Err(format!(
            "emitted_token_id ({tok_idx}) >= vocab_size ({})",
            spec.vocab_size
        ));
    }
    let token_class = usize::from(spec.token_class_of_vocab[tok_idx]);
    if token_class >= spec.num_token_classes {
        return Err(format!(
            "token_class ({token_class}) for token {tok_idx} >= num_token_classes ({})",
            spec.num_token_classes
        ));
    }
    if bank_deltas.len() != spec.num_banks {
        return Err(format!(
            "bank_deltas length ({}) != num_banks ({})",
            bank_deltas.len(),
            spec.num_banks
        ));
    }
    for (k, row) in bank_deltas.iter().enumerate() {
        if row.len() != hidden_dim {
            return Err(format!(
                "bank_deltas[{k}] length ({}) != hidden_dim ({hidden_dim})",
                row.len()
            ));
        }
        if let Some((d, &v)) = row
            .iter()
            .enumerate()
            .find(|(_, &v)| !v.is_finite() || v.abs() >= BRANCHLESS_MUX_BIG_F64)
        {
            return Err(format!(
                "bank_deltas[{k}][{d}] = {v} must be finite with |v| < {BRANCHLESS_MUX_BIG_F64}"
            ));
        }
    }
    Ok((tok_idx, token_class))
}

#[inline]
fn one_hot_f64(len: usize, active_idx: usize) -> Vec<f64> {
    (0..len)
        .map(|i| f64::from(u8::from(i == active_idx)))
        .collect()
}

fn contract_next_state(
    spec: &BranchlessBankMuxSpec,
    state_oh: &[f64],
    class_oh: &[f64],
) -> (usize, Vec<f64>) {
    let mut next_state_oh = vec![0.0_f64; spec.num_states];
    for (s, &s_val) in state_oh.iter().enumerate() {
        let row_base = s * spec.num_token_classes;
        for (c, &c_val) in class_oh.iter().enumerate() {
            let joint = s_val * c_val;
            let target_s = spec.transition_table[row_base + c];
            for (ns, slot) in next_state_oh.iter_mut().enumerate() {
                let indicator = f64::from(u8::from(ns == target_s));
                *slot += joint * indicator;
            }
        }
    }
    let next_state_scalar: f64 = next_state_oh
        .iter()
        .enumerate()
        .map(|(ns, &w)| (ns as f64) * w)
        .sum();
    (next_state_scalar.round() as usize, next_state_oh)
}

fn mux_sum(
    spec: &BranchlessBankMuxSpec,
    next_state_oh: &[f64],
    bank_deltas: &[Vec<f64>],
    hidden_dim: usize,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; hidden_dim];
    for (k, bank_vec) in bank_deltas.iter().enumerate() {
        let enable_k: f64 = (0..spec.num_states)
            .map(|s| next_state_oh[s] * f64::from(spec.state_bank_enable[s * spec.num_banks + k]))
            .sum();
        for (d, acc) in out.iter_mut().enumerate() {
            *acc += branchless_relu_gate(enable_k, bank_vec[d]);
        }
    }
    out
}

/// Advance `state` on `emitted_token_id` via one-hot table contraction (`0` data-dependent branches)
/// and combine candidate `bank_deltas` (`[num_banks][hidden_dim]`) through [`branchless_relu_gate`].
pub fn step_branchless_bank_mux(
    spec: &BranchlessBankMuxSpec,
    state: &mut BranchlessBankMuxState,
    emitted_token_id: u32,
    bank_deltas: &[Vec<f64>],
    hidden_dim: usize,
) -> Result<Vec<f64>, String> {
    let (_tok_idx, token_class) =
        validate_mux_spec(spec, state, emitted_token_id, bank_deltas, hidden_dim)?;
    let state_oh = one_hot_f64(spec.num_states, state.current_state);
    let class_oh = one_hot_f64(spec.num_token_classes, token_class);
    let (next_state, next_state_oh) = contract_next_state(spec, &state_oh, &class_oh);
    state.current_state = next_state;
    state.steps_elapsed = state
        .steps_elapsed
        .checked_add(1)
        .ok_or_else(|| "steps_elapsed overflowed usize".to_owned())?;
    Ok(mux_sum(spec, &next_state_oh, bank_deltas, hidden_dim))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_spec() -> BranchlessBankMuxSpec {
        BranchlessBankMuxSpec {
            num_states: 3,
            num_banks: 2,
            vocab_size: 4,
            token_class_of_vocab: vec![0, 1, 1, 0],
            num_token_classes: 2,
            // state 0: class 0 -> 0, class 1 -> 1
            // state 1: class 0 -> 1, class 1 -> 2
            // state 2: class 0 -> 0, class 1 -> 2
            transition_table: vec![0, 1, 1, 2, 0, 2],
            // state 0: [0, 0] (all off)
            // state 1: [1, 0] (bank 0 on)
            // state 2: [1, 1] (both on)
            state_bank_enable: vec![0, 0, 1, 0, 1, 1],
        }
    }

    #[test]
    fn branchless_mux_transitions_first_and_emits_exact_zero_on_disabled_banks() {
        let spec = sample_spec();
        let mut st = BranchlessBankMuxState {
            current_state: 0,
            steps_elapsed: 0,
        };
        let banks = vec![vec![1.25, -3.5, 0.0], vec![-4.0, 2.0, 7.75]];

        // Token 0 -> class 0 -> stays in state 0 (both banks disabled -> exact +0.0)
        let out0 = step_branchless_bank_mux(&spec, &mut st, 0, &banks, 3).unwrap();
        assert_eq!(st.current_state, 0);
        assert_eq!(st.steps_elapsed, 1);
        for &v in &out0 {
            assert_eq!(v.to_bits(), 0.0_f64.to_bits());
        }

        // Token 1 -> class 1 -> transitions 0 -> 1, then gates bank 0 ON and bank 1 OFF
        let out1 = step_branchless_bank_mux(&spec, &mut st, 1, &banks, 3).unwrap();
        assert_eq!(st.current_state, 1);
        assert_eq!(st.steps_elapsed, 2);
        assert_eq!(out1, vec![1.25, -3.5, 0.0]);

        // Token 2 -> class 1 -> transitions 1 -> 2, then gates both banks ON
        let out2 = step_branchless_bank_mux(&spec, &mut st, 2, &banks, 3).unwrap();
        assert_eq!(st.current_state, 2);
        assert_eq!(st.steps_elapsed, 3);
        assert_eq!(out2, vec![-2.75, -1.5, 7.75]);
    }

    #[test]
    fn branchless_mux_rejects_out_of_bounds_inputs_without_mutating_state() {
        let spec = sample_spec();
        let mut st = BranchlessBankMuxState {
            current_state: 1,
            steps_elapsed: 5,
        };
        let banks = vec![vec![1.0, 2.0], vec![3.0, 4.0]];

        assert!(step_branchless_bank_mux(&spec, &mut st, 99, &banks, 2).is_err());
        assert_eq!(st.current_state, 1);
        assert_eq!(st.steps_elapsed, 5);

        assert!(step_branchless_bank_mux(&spec, &mut st, 0, &banks, 3).is_err());
        let mut bad_spec = spec.clone();
        bad_spec.state_bank_enable[0] = 2;
        assert!(step_branchless_bank_mux(&bad_spec, &mut st, 0, &banks, 2).is_err());
    }
}
