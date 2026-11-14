//! Self-located activation capture slices (`LocusCapture`, `AxisCapture`, `KeySpanCapture`,
//! `RuleCaptureData`) & `CaptureStageProvenance` (`lowering::captures`).

use crate::error::V2CompilerError;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::StateMatrix;
use crate::solvers::clarabel_ternary::CursorPolarity;
use crate::solvers::V2SolverConfig;
use portia_core::LayerIndex;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Causal stage provenance of an activation capture (`LocusCapture` / `AxisCapture`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CaptureStageProvenance {
    #[default]
    #[serde(alias = "trunk_on_arrival")]
    TrunkOnArrival,
    #[serde(alias = "after_upstream_stages")]
    AfterUpstreamStages {
        mounted_layers: BTreeSet<LayerIndex>,
    },
}

impl CaptureStageProvenance {
    #[must_use]
    pub fn after_layers(layers: impl IntoIterator<Item = LayerIndex>) -> Self {
        Self::AfterUpstreamStages {
            mounted_layers: layers.into_iter().collect(),
        }
    }
}

/// Self-located unipolar (`0` vs `+θ`) capture slice bound to a [`crate::ir::Locus`] at `layer`.
#[derive(Debug, Clone)]
pub struct LocusCapture {
    pub layer: LayerIndex,
    pub on_cursor_pre_mlp: StateMatrix,
    pub pos_residuals: StateMatrix,
    pub off_cursor_pre_mlp: StateMatrix,
    pub q_preserve_gate: Option<OrthonormalSubspace>,
    pub solver_config: V2SolverConfig,
    pub stage_provenance: CaptureStageProvenance,
}

impl LocusCapture {
    #[must_use]
    pub fn new(
        layer: LayerIndex,
        on_cursor_pre_mlp: StateMatrix,
        pos_residuals: StateMatrix,
        off_cursor_pre_mlp: StateMatrix,
        solver_config: V2SolverConfig,
    ) -> Self {
        Self {
            layer,
            on_cursor_pre_mlp,
            pos_residuals,
            off_cursor_pre_mlp,
            q_preserve_gate: None,
            solver_config,
            stage_provenance: CaptureStageProvenance::TrunkOnArrival,
        }
    }

    #[must_use]
    pub fn with_preserve_gate(mut self, q: OrthonormalSubspace) -> Self {
        self.q_preserve_gate = Some(q);
        self
    }

    #[must_use]
    pub fn after_upstream_layers(
        mut self,
        layers: impl IntoIterator<Item = LayerIndex>,
    ) -> Self {
        self.stage_provenance = CaptureStageProvenance::after_layers(layers);
        self
    }
}

/// Self-located ternary (`-θ / 0 / +θ`) capture slice bound to an [`crate::ir::Axis`] at `layer`.
#[derive(Debug, Clone)]
pub struct AxisCapture {
    pub layer: LayerIndex,
    pub on_cursor_pre_mlp: StateMatrix,
    pub polarities: Vec<CursorPolarity>,
    pub pos_residuals: StateMatrix,
    pub off_cursor_pre_mlp: StateMatrix,
    pub q_preserve_gate: Option<OrthonormalSubspace>,
    pub solver_config: V2SolverConfig,
    pub stage_provenance: CaptureStageProvenance,
}

impl AxisCapture {
    pub fn try_new(
        layer: LayerIndex,
        on_cursor_pre_mlp: StateMatrix,
        polarities: Vec<CursorPolarity>,
        pos_residuals: StateMatrix,
        off_cursor_pre_mlp: StateMatrix,
        solver_config: V2SolverConfig,
    ) -> Result<Self, V2CompilerError> {
        if polarities.len() != on_cursor_pre_mlp.nrows() {
            return Err(V2CompilerError::DimensionMismatch {
                context: "AxisCapture::polarities",
                expected: on_cursor_pre_mlp.nrows(),
                actual: polarities.len(),
            });
        }
        Ok(Self {
            layer,
            on_cursor_pre_mlp,
            polarities,
            pos_residuals,
            off_cursor_pre_mlp,
            q_preserve_gate: None,
            solver_config,
            stage_provenance: CaptureStageProvenance::TrunkOnArrival,
        })
    }

    #[must_use]
    pub fn after_upstream_layers(
        mut self,
        layers: impl IntoIterator<Item = LayerIndex>,
    ) -> Self {
        self.stage_provenance = CaptureStageProvenance::after_layers(layers);
        self
    }
}

/// Distinct natural-key residual capture (`t_key < t_cursor`) bound to a [`crate::ir::KeySpanLocus`].
#[derive(Debug, Clone)]
pub struct KeySpanCapture {
    pub gqa_layer: LayerIndex,
    pub target_key_residuals: StateMatrix,
    pub background_key_residuals: StateMatrix,
}

impl KeySpanCapture {
    pub fn try_new(
        gqa_layer: LayerIndex,
        target_key_residuals: StateMatrix,
        background_key_residuals: StateMatrix,
    ) -> Result<Self, V2CompilerError> {
        if target_key_residuals.hidden_dim() != background_key_residuals.hidden_dim() {
            return Err(V2CompilerError::DimensionMismatch {
                context: "KeySpanCapture::try_new",
                expected: target_key_residuals.hidden_dim(),
                actual: background_key_residuals.hidden_dim(),
            });
        }
        Ok(Self {
            gqa_layer,
            target_key_residuals,
            background_key_residuals,
        })
    }
}

/// Layer-agnostic capture slice (`RuleCaptureData`) stamped with a `LayerIndex` when registered.
#[derive(Debug, Clone)]
pub struct RuleCaptureData {
    pub on_cursor_pre_mlp: StateMatrix,
    pub polarities: Vec<CursorPolarity>,
    pub pos_residuals: StateMatrix,
    pub off_cursor_pre_mlp: StateMatrix,
    pub q_preserve_gate: Option<OrthonormalSubspace>,
    pub solver_config: V2SolverConfig,
    pub stage_provenance: CaptureStageProvenance,
}

impl RuleCaptureData {
    #[must_use]
    pub fn standard_positive(
        on_cursor_pre_mlp: StateMatrix,
        pos_residuals: StateMatrix,
        off_cursor_pre_mlp: StateMatrix,
        solver_config: V2SolverConfig,
    ) -> Self {
        let n = on_cursor_pre_mlp.nrows();
        Self {
            on_cursor_pre_mlp,
            polarities: vec![CursorPolarity::PlusOne; n],
            pos_residuals,
            off_cursor_pre_mlp,
            q_preserve_gate: None,
            solver_config,
            stage_provenance: CaptureStageProvenance::TrunkOnArrival,
        }
    }

    #[must_use]
    pub fn with_staged_provenance(mut self, provenance: CaptureStageProvenance) -> Self {
        self.stage_provenance = provenance;
        self
    }

    #[must_use]
    pub fn after_upstream_layers(
        mut self,
        layers: impl IntoIterator<Item = LayerIndex>) -> Self {
        self.stage_provenance = CaptureStageProvenance::after_layers(layers);
        self
    }

    #[must_use]
    pub fn at_layer_locus(self, layer: LayerIndex) -> LocusCapture {
        LocusCapture {
            layer,
            on_cursor_pre_mlp: self.on_cursor_pre_mlp,
            pos_residuals: self.pos_residuals,
            off_cursor_pre_mlp: self.off_cursor_pre_mlp,
            q_preserve_gate: self.q_preserve_gate,
            solver_config: self.solver_config,
            stage_provenance: self.stage_provenance,
        }
    }

    pub fn at_layer_axis(self, layer: LayerIndex) -> Result<AxisCapture, V2CompilerError> {
        let mut out = AxisCapture::try_new(
            layer,
            self.on_cursor_pre_mlp,
            self.polarities,
            self.pos_residuals,
            self.off_cursor_pre_mlp,
            self.solver_config,
        )?;
        out.q_preserve_gate = self.q_preserve_gate;
        out.stage_provenance = self.stage_provenance;
        Ok(out)
    }
}
