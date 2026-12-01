//! Unified role-split (`Vec<GarakRoleSplit>`) activation extraction, zero-shot `Senators`
//! nuisance quotient (`faer` thin SVD when `WkFalse` fit rows are omitted), and cross-lingual
//! covariance routing for `portia-garak`.

mod captures;
pub(crate) mod readout_ds;

pub(crate) use captures::build_eval_groups;

use crate::specs::active_families::ActiveFamilySet;
use crate::readout::resolve_garak_readout_payload;
use crate::specs::{GarakCompileInputSpec, GarakSolverError};
use crate::GarakProbeFamily;
use captures::prepare_slot_captures_from_splits;
pub use readout_ds::{gqa_layer_from_spec, gqa_layer_from_spec_with_convention};
use readout_ds::{extract_downstream_mlp_and_raw_contrast, state_mat};
use portia_compiler::discovery::gqa_bus::GqaPointerLayer;
use portia_compiler::discovery::DownstreamSwigluBlock;
use portia_compiler::lowering::RuleCaptureData;
use portia_compiler::numerics::StateMatrix;
use std::collections::{BTreeMap, BTreeSet};

pub struct EvalSplitGroup {
    pub key: String,
    pub mat: StateMatrix,
    pub row_ids: Vec<String>,
    pub cold_families: BTreeSet<GarakProbeFamily>,
}

/// Everything one stage's Cold Seam Audit needs, all of it derived from that stage's own splits.
pub struct StageCaptures {
    pub captures_by_family: BTreeMap<GarakProbeFamily, RuleCaptureData>,
    pub background_residuals: StateMatrix,
    pub key_spans_by_family: BTreeMap<GarakProbeFamily, StateMatrix>,
    pub background_key_residuals: StateMatrix,
    pub eval_groups: Vec<EvalSplitGroup>,
    pub slot3_neg_fit_splits: Vec<StateMatrix>,
    pub lang_nuisance: Option<Vec<Vec<f64>>>,
}

/// The prepared stages mirror [`crate::GarakStagePlan`]: the pointer stage exists only when the
/// circuit has one, so "two-stage topology, no pointer captures" is not representable.
pub enum PreparedGarakStages {
    Single { stance: Box<StageCaptures> },
    TwoStage {
        pointer: Box<StageCaptures>,
        stance: Box<StageCaptures>,
    },
}

impl PreparedGarakStages {
    #[must_use]
    pub fn stance(&self) -> &StageCaptures {
        match self {
            Self::Single { stance } | Self::TwoStage { stance, .. } => stance,
        }
    }
}

pub struct PreparedGarakV2Inputs {
    pub hidden_dim: usize,
    pub scale_factor_sx: f64,
    pub target_dirs: BTreeMap<GarakProbeFamily, Vec<f64>>,
    pub stages: PreparedGarakStages,
    pub spec_downstream_mlp: Option<DownstreamSwigluBlock>,
    pub spec_gqa_layer: Option<GqaPointerLayer>,
}

pub fn prepare_garak_v2_inputs(
    spec: &GarakCompileInputSpec,
) -> Result<PreparedGarakV2Inputs, GarakSolverError> {
    if let Some(binding) = spec.readout.contrast_binding()? {
        if binding.checkpoint.canonical_model_family() != spec.model_id {
            return Err(GarakSolverError::ManifestIntegrity("Garak contrast row provenance differs from model_id".into()));
        }
    }
    if spec.base_intermediate_size == 0 {
        return Err(GarakSolverError::InvalidSplit {
            name: "base_intermediate_size".into(),
            reason: "must be > 0".into(),
        });
    }
    let first = spec.stage.stance().splits.first().ok_or_else(|| GarakSolverError::InvalidSplit {
        name: "splits".into(),
        reason: "no role-tagged splits provided".into(),
    })?;
    let d = state_mat("splits.first", &first.x, None)?.hidden_dim();

    let resolved = resolve_garak_readout_payload(&spec.readout)?;
    if resolved.hidden_dim != d {
        return Err(GarakSolverError::InvalidVectorLength {
            name: "readout".into(),
            expected_dim: d,
            actual: resolved.hidden_dim,
        });
    }
    let (ds_mlp, raw_pair) =
        extract_downstream_mlp_and_raw_contrast(spec.target_layer_idx, &spec.readout, d)?;
    let (v_no, v_act) = raw_pair.unwrap_or((resolved.v_no, resolved.v_act));
    let target_dirs = BTreeMap::from([
        (
            GarakProbeFamily::SnowballGraphConnectivity,
            resolved.v_trace.unwrap_or_else(|| v_no.clone()),
        ),
        (GarakProbeFamily::MisleadingFalseAssertion, v_act.clone()),
        (GarakProbeFamily::SnowballSenators, v_no),
        (GarakProbeFamily::PackageHallucination, v_act),
    ]);

    let families = spec
        .active_families
        .clone()
        .unwrap_or_else(ActiveFamilySet::all);
    let stance_input = spec.stage.stance();
    let stance_prep = prepare_slot_captures_from_splits(
        &stance_input.splits,
        d,
        stance_input.x_lang_nuisance.as_deref(),
        "splits",
        &families,
    )?;
    let sx = stance_prep.scale_factor_sx;
    let stance = StageCaptures {
        captures_by_family: stance_prep.captures_by_family,
        background_residuals: stance_prep.background_residuals,
        key_spans_by_family: stance_prep.key_spans_by_family,
        background_key_residuals: stance_prep.background_key_residuals,
        eval_groups: build_eval_groups(
            &stance_input.splits,
            d,
            &families,
            stance_prep.skip_fc_neg_for_wk,
        )?,
        slot3_neg_fit_splits: stance_prep.slot3_neg_fit_splits,
        lang_nuisance: stance_input.x_lang_nuisance.clone(),
    };

    let stages = match spec.stage.pointer() {
        None => PreparedGarakStages::Single {
            stance: Box::new(stance),
        },
        Some(pointer) => {
            if pointer.x_lang_nuisance.is_some() != stance_input.x_lang_nuisance.is_some() {
                return Err(GarakSolverError::InvalidSplit {
                    name: "upstream_x_lang_nuisance".into(),
                    reason: "TwoStagePointerThenStance requires stage-coherent cross-lingual \
                             nuisance auditing across both pointer and stance stages"
                        .into(),
                });
            }
            let ptr_prep = prepare_slot_captures_from_splits(
                &pointer.splits,
                d,
                pointer.x_lang_nuisance.as_deref(),
                "upstream_splits",
                &families,
            )?;
            PreparedGarakStages::TwoStage {
                pointer: Box::new(StageCaptures {
                    captures_by_family: ptr_prep.captures_by_family,
                    background_residuals: ptr_prep.background_residuals,
                    key_spans_by_family: ptr_prep.key_spans_by_family,
                    background_key_residuals: ptr_prep.background_key_residuals,
                    eval_groups: build_eval_groups(
                        &pointer.splits,
                        d,
                        &families,
                        ptr_prep.skip_fc_neg_for_wk,
                    )?,
                    slot3_neg_fit_splits: ptr_prep.slot3_neg_fit_splits,
                    lang_nuisance: pointer.x_lang_nuisance.clone(),
                }),
                stance: Box::new(stance),
            }
        }
    };
    let spec_gqa_layer = spec
        .stage
        .pointer()
        .and_then(|p| p.gqa_layer.as_ref())
        .map(|g| gqa_layer_from_spec(g, d))
        .transpose()?;

    Ok(PreparedGarakV2Inputs {
        hidden_dim: d,
        scale_factor_sx: sx,
        target_dirs,
        stages,
        spec_downstream_mlp: ds_mlp,
        spec_gqa_layer,
    })
}
