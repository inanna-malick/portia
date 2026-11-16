//! Downstream (`L_total - 1`) MLP anti-echo slice (`cartridge_compile::input_specs`).

use crate::numerics::checkpoint::qwen_geometry::ExtractedAntiEchoSlice;
use serde::{Deserialize, Serialize};

fn default_top_k_anti_echo() -> usize {
    16
}

/// Compact downstream (`L_total - 1`) MLP anti-echo slice extracted from the loaded checkpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DownstreamMlpAntiEchoSpec {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub w_gate: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub w_up: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub w_down: Vec<Vec<f64>>,
    pub post_attn_norm_weight: Vec<f64>,
    #[serde(default = "default_top_k_anti_echo")]
    pub top_k_anti_echo_neurons: usize,
}

impl From<&ExtractedAntiEchoSlice> for DownstreamMlpAntiEchoSpec {
    fn from(slice: &ExtractedAntiEchoSlice) -> Self {
        Self {
            w_gate: slice.w_gate.clone(),
            w_up: slice.w_up.clone(),
            w_down: slice.w_down.clone(),
            post_attn_norm_weight: slice.post_attn_norm_weight.clone(),
            top_k_anti_echo_neurons: slice.top_k_anti_echo_neurons,
        }
    }
}
