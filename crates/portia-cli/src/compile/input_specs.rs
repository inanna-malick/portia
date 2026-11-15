//! Pure-`f64` JSON capture, obligation, and trunk weight-geometry input DTOs shared across
//! `compile`, `compile_v2`, `worker`, and `nursery_cmd::oracle_capture` (`compile::input_specs`).
//!
//! The tree is split so no file breaks the project LOC cap: `qk_vectors` (QK routing directions),
//! `weights` (`DeltaNet` gates + background batches), `anti_echo` (downstream MLP slice), and
//! `geometry` (checkpoint weight geometry + readout-target derivation).

mod anti_echo;
mod geometry;
mod qk_vectors;
mod weights;
pub mod wire_maps;

pub use anti_echo::DownstreamMlpAntiEchoSpec;
pub use geometry::CompilerWeightGeometrySpec;
pub use qk_vectors::QkLayerVectorsSpec;
pub use weights::{BackgroundActivationsSpec, DeltaNetLayerWeightSpec};

use crate::compile::slot_mount::{MountTarget, SlotRange};
use anyhow::{bail, Result};
use portia_compiler::wire_layer::LayerMap;
use portia_core::{BaseIntermediateSize, LayerIndex, Mode, PhysicalSlotIndex};
use serde::{Deserialize, Serialize};

/// Default base intermediate MLP width $M$ for `Qwen/Qwen3.5-0.8B-Base` (`3584`).
pub const DEFAULT_QWEN35_08B_BASE_INTERMEDIATE_SIZE: usize = 3584;

/// Default residual-to-post-RMSNorm radius scale when raw pre-norm residuals are omitted (`7.25`).
pub const DEFAULT_RESIDUAL_RADIUS_SCALE: f64 = 7.25;

/// Capture provenance carried by the stdio worker (`"activations"` / `"payload_activations"`).
///
/// Previously a free-form `String` threaded through three layers and read by nothing; the two
/// states the producer can emit are now the only two states that exist.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaptureStatus {
    #[default]
    Activations,
    PayloadActivations,
}

/// JSON-RPC capture response mapping [`LayerIndex`] keys (`"22"` on the wire) to `d`-dimensional
/// pre-MLP activation rows and optional pre-RMSNorm residual rows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorPipeCaptureResponse {
    #[serde(default)]
    pub status: CaptureStatus,
    #[serde(with = "portia_compiler::wire_layer::keyed_by_layer")]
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
        for rows in self.activations.values() {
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
        if let Some(res_rows) = self.residuals.as_ref().and_then(|m| m.get(&layer)) {
            if indices.is_empty() {
                bail!("cannot extract empty residual prompt_indices slice on layer {layer}");
            }
            return indices
                .iter()
                .map(|&idx| {
                    res_rows.get(idx).cloned().ok_or_else(|| {
                        anyhow::anyhow!(
                            "residual row index {idx} out of bounds (len={}) on layer {layer}",
                            res_rows.len()
                        )
                    })
                })
                .collect();
        }
        let pre = self.extract_pre_mlp_rows(layer, indices)?;
        Ok(pre
            .into_iter()
            .map(|r| {
                r.into_iter()
                    .map(|v| v * DEFAULT_RESIDUAL_RADIUS_SCALE)
                    .collect()
            })
            .collect())
    }
}

/// Natural vocabulary BPE token contrast specification (model vocabulary IDs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenReadoutContrastSpec {
    pub promote_token_ids: Vec<u32>,
    pub suppress_token_ids: Vec<u32>,
    pub suppress_weight: f64,
}

/// Explicit actuation organ targeted by a [`PipeSlotObligationSpec`].
///
/// Defaults (`None`) to [`Self::ResidualRotation`]; non-rotation organs (`DeltaNetControl`,
/// `SubmergedPointer`) must declare their downstream layer, head partition, and passthrough slice
/// explicitly instead of relying on missing-field heuristics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExplicitObligationOrgan {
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
///
/// `bank_name` is parsed **once** into a [`MountTarget`] and `slot_lo`/`slot_hi` into a
/// [`SlotRange`] (width [`SlotSpan::Single`] or [`SlotSpan::Pair`]) at the JSON boundary, so no
/// reader re-parses a bank key or re-checks a span width.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PipeSlotObligationSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub organ: Option<ExplicitObligationOrgan>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub readout_contrast: Option<TokenReadoutContrastSpec>,
    pub obligation_id: String,
    #[serde(rename = "bank_name")]
    pub mount: MountTarget,
    pub layer: usize,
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
