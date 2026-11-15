//! Downstream (`L_total - 1`) MLP anti-echo slice (`compile::input_specs`).

use serde::{Deserialize, Serialize};

fn default_top_k_anti_echo() -> usize {
    16
}

/// Compact downstream (`L_total - 1`) MLP anti-echo slice extracted from the loaded checkpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DownstreamMlpAntiEchoSpec {
    pub w_gate: Vec<Vec<f64>>,
    pub w_up: Vec<Vec<f64>>,
    pub w_down: Vec<Vec<f64>>,
    pub post_attn_norm_weight: Vec<f64>,
    #[serde(default = "default_top_k_anti_echo")]
    pub top_k_anti_echo_neurons: usize,
}
