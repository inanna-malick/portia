//! `DeltaNet` decay-gate weights and background activation batches (`cartridge_compile::input_specs`).

use crate::wire::layer::LayerMap;
use portia_core::LayerIndex;
use serde::{Deserialize, Serialize};

/// Raw DeltaNet decay/update gate projection weights (`in_proj_a`, `in_proj_b`, `input_layernorm`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct DeltaNetLayerWeightSpec {
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        alias = "w_a",
        alias = "in_proj_a_weight"
    )]
    pub in_proj_a: Vec<Vec<f64>>,
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        alias = "w_b",
        alias = "in_proj_b_weight"
    )]
    pub in_proj_b: Vec<Vec<f64>>,
    #[serde(
        default,
        alias = "ln_gamma",
        alias = "norm_weight",
        alias = "input_layernorm"
    )]
    pub input_layernorm_weight: Vec<f64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "joint_flush_and_latch_vector"
    )]
    pub v_mmu: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none", alias = "A_log")]
    pub a_log: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dt_bias: Option<Vec<f64>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "in_proj_z_head_means"
    )]
    pub w_z_head_means: Option<Vec<Vec<f64>>>,
}

/// Optional background activation states (`ByLayer` map or `Flat` batch).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum BackgroundActivationsSpec {
    ByLayer(#[serde(with = "crate::wire::layer::keyed_by_layer")] LayerMap<Vec<Vec<f64>>>),
    Flat(Vec<Vec<f64>>),
}

impl BackgroundActivationsSpec {
    #[must_use]
    pub fn rows_for_layer(&self, layer: LayerIndex) -> Option<&[Vec<f64>]> {
        match self {
            Self::ByLayer(map) => map.get(&layer).map(Vec::as_slice),
            Self::Flat(rows) => Some(rows.as_slice()),
        }
    }
}
