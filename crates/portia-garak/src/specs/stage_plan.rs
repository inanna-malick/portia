//! Typed one-/two-stage Garak circuit plan (`P1-A3`, `P2-A6`).
//!
//! `upstream_splits`, `upstream_x_lang_nuisance`, and `gqa_layer` used to be top-level `Option`
//! fields on [`crate::GarakCompileInputSpec`], so the "single-layer run carrying upstream pointer
//! splits" state was representable — and its splits were built, validated, and silently discarded.
//! They now live only inside [`GarakStagePlan::TwoStage`], and the JSON boundary adapter below
//! classifies the flat wire keys exactly once.

use crate::wire::sidecar::{canonicalize_garak_matrices, hydrate_garak_sidecar};
use crate::specs::{GarakCircuitTopology, GarakGqaLayerSpec, GarakRoleSplit, GarakSolverError};
use serde::de::{self, MapAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::path::PathBuf;

/// Calibration inputs of one stance stage.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct StageInput {
    pub splits: Vec<GarakRoleSplit>,
    pub x_lang_nuisance: Option<Vec<Vec<f64>>>,
}

/// Pointer (`L-4 MLP -> L-3 GQA`) stage inputs; unreachable on the single-layer topology.
#[derive(Debug, Clone, PartialEq)]
pub struct PointerStageInput {
    pub upstream_mlp_layer: usize,
    pub target_gqa_layer: usize,
    pub copy_heads: Vec<usize>,
    pub distractor_heads: Vec<usize>,
    pub theta_pointer: f64,
    /// GQA weight geometry supplied inline; `None` means the caller supplies it via
    /// `GarakV2GeometryExtras` (loaded from `.safetensors`).
    pub gqa_layer: Option<GarakGqaLayerSpec>,
    pub splits: Vec<GarakRoleSplit>,
    pub x_lang_nuisance: Option<Vec<Vec<f64>>>,
}

/// A one- or two-stage Garak circuit: the sum type is the whole point — the pointer stage's inputs
/// exist only in the variant that can execute them.
#[derive(Debug, Clone, PartialEq)]
pub enum GarakStagePlan {
    Single { stance: StageInput },
    TwoStage {
        pointer: Box<PointerStageInput>,
        stance: StageInput,
    },
}

impl GarakStagePlan {
    #[must_use]
    pub fn stance(&self) -> &StageInput {
        match self {
            Self::Single { stance } | Self::TwoStage { stance, .. } => stance,
        }
    }

    #[must_use]
    pub fn pointer(&self) -> Option<&PointerStageInput> {
        match self {
            Self::Single { .. } => None,
            Self::TwoStage { pointer, .. } => Some(pointer.as_ref()),
        }
    }

    /// Wire-level topology tag (kept for the JSON `circuit_topology` object).
    #[must_use]
    pub fn topology(&self) -> GarakCircuitTopology {
        match self {
            Self::Single { .. } => GarakCircuitTopology::SingleLayerStance,
            Self::TwoStage { pointer, .. } => GarakCircuitTopology::TwoStagePointerThenStance {
                upstream_mlp_layer: pointer.upstream_mlp_layer,
                target_gqa_layer: pointer.target_gqa_layer,
                copy_heads: pointer.copy_heads.clone(),
                distractor_heads: pointer.distractor_heads.clone(),
                theta_pointer: pointer.theta_pointer,
            },
        }
    }
}

/// Flat wire keys the adapter reads (`circuit_topology` carries the pointer scalars).
#[derive(Deserialize)]
struct StagePlanWire {
    #[serde(default)]
    circuit_topology: GarakCircuitTopology,
    #[serde(default)]
    activations_safetensors: Option<PathBuf>,
    splits: Vec<GarakRoleSplit>,
    #[serde(default)]
    x_lang_nuisance: Option<Vec<Vec<f64>>>,
    #[serde(default)]
    upstream_splits: Vec<GarakRoleSplit>,
    #[serde(default)]
    upstream_x_lang_nuisance: Option<Vec<Vec<f64>>>,
    #[serde(default)]
    gqa_layer: Option<GarakGqaLayerSpec>,
}

fn invalid(name: &str, reason: String) -> GarakSolverError {
    GarakSolverError::InvalidSplit {
        name: name.to_string(),
        reason,
    }
}

impl TryFrom<StagePlanWire> for GarakStagePlan {
    type Error = GarakSolverError;

    fn try_from(mut wire: StagePlanWire) -> Result<Self, Self::Error> {
        if let Some(ref sidecar_path) = wire.activations_safetensors {
            hydrate_garak_sidecar(
                sidecar_path,
                &mut wire.splits,
                &mut wire.x_lang_nuisance,
                &mut wire.upstream_splits,
                &mut wire.upstream_x_lang_nuisance,
            )?;
        } else {
            canonicalize_garak_matrices(
                &mut wire.splits,
                &mut wire.x_lang_nuisance,
                &mut wire.upstream_splits,
                &mut wire.upstream_x_lang_nuisance,
            )?;
        }
        for (i, sp) in wire.splits.iter().enumerate() {
            if sp.x.is_empty() {
                return Err(invalid(
                    &format!("splits[{i}].x"),
                    format!("split `{}` has empty `x` activation rows", sp.name),
                ));
            }
        }
        for (i, sp) in wire.upstream_splits.iter().enumerate() {
            if sp.x.is_empty() {
                return Err(invalid(
                    &format!("upstream_splits[{i}].x"),
                    format!("upstream split `{}` has empty `x` activation rows", sp.name),
                ));
            }
        }
        if wire.x_lang_nuisance.as_ref().is_some_and(Vec::is_empty) {
            return Err(invalid(
                "x_lang_nuisance",
                "supplied x_lang_nuisance must be non-empty".to_string(),
            ));
        }
        if wire
            .upstream_x_lang_nuisance
            .as_ref()
            .is_some_and(Vec::is_empty)
        {
            return Err(invalid(
                "upstream_x_lang_nuisance",
                "supplied upstream_x_lang_nuisance must be non-empty".to_string(),
            ));
        }
        let stance = StageInput {
            splits: wire.splits,
            x_lang_nuisance: wire.x_lang_nuisance,
        };
        match wire.circuit_topology {
            GarakCircuitTopology::SingleLayerStance => {
                // `P2-A6`: upstream pointer splits on a single-layer run used to be built,
                // validated, and thrown away. They are now unrepresentable.
                if !wire.upstream_splits.is_empty()
                    || wire.upstream_x_lang_nuisance.is_some()
                    || wire.gqa_layer.is_some()
                {
                    return Err(invalid(
                        "upstream_splits",
                        "upstream pointer inputs require `circuit_topology.kind = \
                         two_stage_pointer_then_stance`"
                            .to_string(),
                    ));
                }
                Ok(Self::Single { stance })
            }
            GarakCircuitTopology::TwoStagePointerThenStance {
                upstream_mlp_layer,
                target_gqa_layer,
                copy_heads,
                distractor_heads,
                theta_pointer,
            } => {
                if wire.upstream_splits.is_empty() {
                    return Err(invalid(
                        "upstream_splits",
                        "TwoStagePointerThenStance requires upstream_splits at L_1".to_string(),
                    ));
                }
                if stance.x_lang_nuisance.is_some() != wire.upstream_x_lang_nuisance.is_some() {
                    return Err(invalid(
                        "upstream_x_lang_nuisance",
                        "TwoStagePointerThenStance requires stage-coherent cross-lingual nuisance \
                         auditing (supply both `x_lang_nuisance` and `upstream_x_lang_nuisance`, \
                         or omit both)"
                            .to_string(),
                    ));
                }
                Ok(Self::TwoStage {
                    pointer: Box::new(PointerStageInput {
                        upstream_mlp_layer,
                        target_gqa_layer,
                        copy_heads,
                        distractor_heads,
                        theta_pointer,
                        gqa_layer: wire.gqa_layer,
                        splits: wire.upstream_splits,
                        x_lang_nuisance: wire.upstream_x_lang_nuisance,
                    }),
                    stance,
                })
            }
        }
    }
}

impl Serialize for GarakStagePlan {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        let stance = self.stance();
        map.serialize_entry("circuit_topology", &self.topology())?;
        map.serialize_entry("splits", &stance.splits)?;
        if stance.x_lang_nuisance.is_some() {
            map.serialize_entry("x_lang_nuisance", &stance.x_lang_nuisance)?;
        }
        if let Some(pointer) = self.pointer() {
            map.serialize_entry("upstream_splits", &pointer.splits)?;
            if pointer.x_lang_nuisance.is_some() {
                map.serialize_entry("upstream_x_lang_nuisance", &pointer.x_lang_nuisance)?;
            }
            if pointer.gqa_layer.is_some() {
                map.serialize_entry("gqa_layer", &pointer.gqa_layer)?;
            }
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for GarakStagePlan {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct PlanVisitor;

        impl<'de> Visitor<'de> for PlanVisitor {
            type Value = GarakStagePlan;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("the flat {circuit_topology, splits, upstream_splits, …} plan keys")
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<GarakStagePlan, A::Error> {
                let wire = StagePlanWire::deserialize(de::value::MapAccessDeserializer::new(map))?;
                GarakStagePlan::try_from(wire).map_err(serde::de::Error::custom)
            }
        }

        deserializer.deserialize_map(PlanVisitor)
    }
}

