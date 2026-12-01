//! Pure-`f64` JSON capture, obligation, and trunk weight-geometry input DTOs shared across
//! `compile`, `worker`, and `nursery_cmd::oracle_capture` (`cartridge_compile::input_specs`).

mod anti_echo;
mod geometry;
mod matched_lanes;
pub mod margin_assist;
mod qk_vectors;
mod weights;
pub mod wire_maps;

pub use anti_echo::DownstreamMlpAntiEchoSpec;
pub use matched_lanes::{CaptureSiblingPairs, CapturedRouterDecision};
pub use geometry::{
    default_mean_natural_token_norm, CompilerWeightGeometrySpec, DEFAULT_MEAN_NATURAL_TOKEN_NORM,
};
pub use qk_vectors::QkLayerVectorsSpec;
pub use weights::{BackgroundActivationsSpec, DeltaNetLayerWeightSpec};

use super::prepare::slot_mount::{MountTarget, SlotRange};
use crate::wire::layer::LayerMap;
use anyhow::{bail, Result};
use portia_core::{BaseIntermediateSize, LayerIndex, Mode, PhysicalSlotIndex, TokenId};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Default base intermediate MLP width $M$ for `Qwen/Qwen3.5-0.8B-Base` (`3584`).
pub const DEFAULT_QWEN35_08B_BASE_INTERMEDIATE_SIZE: usize = 3584;

/// Capture provenance carried by the stdio worker (`"activations"` / `"payload_activations"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaptureStatus {
    #[default]
    Activations,
    PayloadActivations,
    /// A targeted calibration receipt without the complete set of operational rules.
    DiagnosticActivations,
}

/// JSON-RPC capture response mapping [`LayerIndex`] keys (`"22"` on the wire) to `d`-dimensional
/// pre-MLP activation rows and optional pre-RMSNorm residual rows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorPipeCaptureResponse {
    #[serde(default)]
    pub status: CaptureStatus,
    #[serde(with = "crate::wire::layer::keyed_by_layer")]
    pub activations: LayerMap<Vec<Vec<f64>>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "wire_maps::opt_keyed_by_layer"
    )]
    pub residuals: Option<LayerMap<Vec<Vec<f64>>>>,
}

impl TensorPipeCaptureResponse {
    #[must_use]
    pub fn new(activations: LayerMap<Vec<Vec<f64>>>) -> Self {
        Self {
            status: CaptureStatus::Activations,
            activations,
            residuals: None,
        }
    }

    #[must_use]
    pub fn with_residuals(mut self, residuals: LayerMap<Vec<Vec<f64>>>) -> Self {
        self.residuals = Some(residuals);
        self
    }

    /// Infer hidden dimension $d$ from the first non-empty layer activation table.
    pub fn infer_hidden_dim(&self) -> Result<usize> {
        Self::infer_layer_width(&self.activations)
    }

    pub(super) fn infer_layer_width(activations: &LayerMap<Vec<Vec<f64>>>) -> Result<usize> {
        for rows in activations.values() {
            if let Some(first_row) = rows.first() {
                if first_row.is_empty() {
                    bail!("empty activation row (ncols = 0) in TensorPipeCaptureResponse");
                }
                let d = first_row.len();
                for r in rows {
                    if r.len() != d {
                        bail!(
                            "activation row hidden_dim mismatch: expected {d}, got {}",
                            r.len()
                        );
                    }
                }
                return Ok(d);
            }
        }
        bail!("TensorPipeCaptureResponse contains no non-empty activation rows")
    }

    #[must_use]
    pub fn has_observed_residuals(&self, layer: LayerIndex) -> bool {
        self.residuals
            .as_ref()
            .and_then(|m| m.get(&layer))
            .is_some_and(|rows| !rows.is_empty())
    }

    pub fn extract_pre_mlp_rows(
        &self,
        layer: LayerIndex,
        indices: &[usize],
    ) -> Result<Vec<Vec<f64>>> {
        let rows = self
            .activations
            .get(&layer)
            .ok_or_else(|| anyhow::anyhow!("layer {layer} not found in activations"))?;
        if indices.is_empty() {
            bail!("cannot extract empty prompt_indices slice on layer {layer}");
        }
        indices
            .iter()
            .map(|&idx| {
                rows.get(idx).cloned().ok_or_else(|| {
                    anyhow::anyhow!(
                        "row index {idx} out of bounds (len={}) on layer {layer}",
                        rows.len()
                    )
                })
            })
            .collect()
    }

    pub fn extract_residual_rows(
        &self,
        layer: LayerIndex,
        indices: &[usize],
    ) -> Result<Vec<Vec<f64>>> {
        let res_rows = self
            .residuals
            .as_ref()
            .and_then(|m| m.get(&layer))
            .filter(|rows| !rows.is_empty())
            .ok_or_else(|| {
                anyhow::anyhow!("missing observed pre-RMSNorm `residuals` on layer {layer}")
            })?;
        if indices.is_empty() {
            bail!("cannot extract empty residual prompt_indices slice on layer {layer}");
        }
        indices
            .iter()
            .map(|&idx| {
                res_rows.get(idx).cloned().ok_or_else(|| {
                    anyhow::anyhow!(
                        "residual row index {idx} out of bounds (len={}) on layer {layer}",
                        res_rows.len()
                    )
                })
            })
            .collect()
    }
}

/// Natural vocabulary BPE token contrast specification (strongly-typed [`TokenId`]s).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenReadoutContrastSpec {
    pub promote_token_ids: Vec<TokenId>,
    pub suppress_token_ids: Vec<TokenId>,
    /// Top observed competing token at each calibration row (fit-world filtering in Fisher).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub competitor_by_row: BTreeMap<usize, TokenId>,
    pub suppress_weight: f64,
}

/// Explicit actuation organ targeted by a [`PipeSlotObligationSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExplicitObligationOrgan {
    ProfiledMarginAssist { profile: Box<margin_assist::MarginAssistProfile> },
    #[serde(skip_deserializing)]
    MarginAssist { envelope: Box<crate::solvers::mlp::margin::MarginAssistCapture>, captured_after_layers: std::collections::BTreeSet<LayerIndex> },
    ResidualRotation,
    DeltaNetControl {
        target_deltanet_layer: usize,
        flush_heads: Vec<usize>,
        lock_heads: Vec<usize>,
    },
    SubmergedPointer {
        target_gqa_layer: usize,
        pointer_heads: Vec<usize>,
        preserved_heads: Vec<usize>,
        passthrough_start: usize,
        passthrough_end: usize,
    },
}

/// Slot-range compilation & verification obligation over captured activations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PipeSlotObligationSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub organ: Option<ExplicitObligationOrgan>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub readout_contrast: Option<TokenReadoutContrastSpec>,
    pub obligation_id: String,
    #[serde(rename = "bank_name")]
    pub mount: MountTarget,
    pub layer: LayerIndex,
    #[serde(flatten)]
    pub slots: SlotRange,
    pub positive_prompt_indices: Vec<usize>,
    pub negative_prompt_indices: Vec<usize>,
    #[serde(default)]
    pub background_prompt_indices: Vec<usize>,
    pub v_target: Vec<f64>,
    pub theta_rad: f64,
    pub gate_target: f64,
    pub gate_neg_target: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_mode: Option<Mode>,
}

impl PipeSlotObligationSpec {
    #[inline]
    #[must_use]
    pub const fn slot_span(&self) -> usize {
        self.slots.width()
    }

    /// Resolve physical `[abs_lo .. abs_hi)` slot indices within `[base .. base + widened_slots)`.
    pub fn resolve_physical_slot_bounds(
        &self,
        base_intermediate_size: usize,
        widened_slots: usize,
    ) -> Result<(usize, usize)> {
        let span = self.slots.width();
        let base = BaseIntermediateSize::new(base_intermediate_size);
        let (rel_lo, abs_lo) = PhysicalSlotIndex::resolve_flexible_boundary(self.slots.lo(), base);
        let rel_hi = rel_lo.get() + span;
        if rel_hi > widened_slots {
            bail!(
                "obligation {}: relative slots [{}..{rel_hi}) exceed widened capacity {widened_slots}",
                self.obligation_id,
                rel_lo.get()
            );
        }
        Ok((abs_lo.get(), abs_lo.get() + span))
    }
}
