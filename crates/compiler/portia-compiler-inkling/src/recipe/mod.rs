//! Inkling's two-tier `Exo` cartridge recipe builder (`inkling::recipe`):
//! 1. **`OrientTrunk` stays laminar `W_0`** (`0` `OrientTrunk` MLP slots!) powered by the `13+2`
//!    untied `vocab_patches` + `\nNext: <op>` thinking anchor.
//! 2. **`layers.23` (`LayerIndex(23)`) `ExoPayload(ch)` slots** (`ExoPayload:fold`, `ExoPayload:commit`,
//!    `ExoPayload:fork`, `ExoPayload:rewind`, or caller-supplied `ExoChannel` starter-token contrasts)
//!    compiled with `SoftcappedSwiGLU` Zener diodes + post-sigmoid `router_weights` / `router_biases`.

use super::alcove::{
    build_inkling_alcove_patch_plan_with_l23_antitilt, compile_l23_geodesic_copy_head_antitilt,
    compile_upstream_quiet_alcoves, extract_skeleton_protected_unembed_rows,
    is_nvfp4_expert_layer, mxfp8_dequant_nullspace_tol, AlcoveHabitatPolicy,
    InklingAlcovePatchPlan, L23CopyHeadAntitiltOptions, L23GeodesicAntitiltReceipt,
    Law7BiorthogonalLayerAudit, QuietAlcoveObligation, VerifiedQuietAlcove,
    INKLING_MXFP8_EXPERT_START_LAYER, RUNG1_MXFP8_QUIET_ALCOVES,
};
use super::jacobian::{
    collect_causal_downstream_queries, compute_causal_site_readout_target,
    compute_coda_l23_readout_target, merge_outlier_coords_with_empirical,
    project_orthogonal_two_pass, site_feeds_cross_loop_messages, weighted_rms_norm,
    CodaReadoutOptions, ShortConvWeights, MIN_STATIC_SCONV_CURSOR_GAIN,
};
use super::router_and_diode::{
    compile_inkling_zener_diode_slot, evaluate_conformal_diode_repo_cv_with_midpoints, slice_rows,
    CompiledInklingSlotBundle, ConformalRepoCvReport, DiodeTargets, DEFAULT_CONFORMAL_ALPHA,
};
use super::skeleton::{
    simulate_surgery_against_skeleton, HydratedInklingSkeleton, HydratedLabStatesBundle,
    SkeletonSimulationReport, SkeletonSurgerySpec,
};
use super::vocab_isa::{
    compile_exo_isa_vocab_patches_multidepth, evaluate_exo_isa_unembed_lgo_cv,
    probe_h_final_channel_separability, project_unembed_to_unit_sphere, ChannelSeparabilityReport,
    IsaDepthBucket, MultiDepthVocabMetadata, SparseVocabTable, VocabIsaCompileOptions,
    VocabIsaLgoCvReport, VocabRowSource,
};
use super::{
    empirical_outlier_coords_for_dim, InklingCheckpointExportPlan, InklingCompilerError,
    InklingWidenedExpertSlot, InklingWidenedExpertSpec, INKLING_HIDDEN_SIZE,
    INKLING_MOE_INTERMEDIATE_SIZE, INKLING_RMS_EPS,
};
use portia_arch::model_identity::INKLING_2_MINI_MODEL_ID;
use portia_arch::wire::{
    ManifestCoordKey, SiteMap, WireCartridgeHeader, WireCartridgeManifest,
    WireSiteCartridgeManifestJson, WireSlotEntryJson, WireSoftcapSpec, WireVocabChannelPatchJson,
    DEFAULT_PASS_SCALE, MAX_WIDENED_SLOTS,
};
use portia_core::coords::{VisitIndex, VisitStepIndex};
use portia_core::exo::{
    D1AnchorKind, D1ExperimentArm, EpisodeH0Verdict, EpisodeLineageKey, ExoAnchorKind, ExoChannel,
    ProcessExitState, RepoSlug, RouteScoreDomain, TrajectoryRole, WorkspaceMutationState,
    INKLING_UNPADDED_VOCAB_SIZE,
};
use portia_core::{
    AnchorId, AnchorParent, CartridgeBank, ExoRoleStance, LayerIndex, LoopSiteCoord,
    RecurrentLoopTopology, TokenId, TokenOffset, WireBankKey,
};
use portia_numerics::{dot_f64, l2_norm, StateMatrix};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

fn bundle_to_wire_slot_entry(
    bundle: &CompiledInklingSlotBundle,
    hidden_size: usize,
    slot_lo: usize,
    post_conv_calibrated: bool,
    pass_scale: [f32; 3],
) -> WireSlotEntryJson {
    let span = bundle.slots.len();
    let w_gate: Vec<Vec<f32>> = bundle.slots.iter().map(|s| s.w_gate.clone()).collect();
    let w_up: Vec<Vec<f32>> = bundle.slots.iter().map(|s| s.w_up.clone()).collect();
    let w_down: Vec<Vec<f32>> = (0..hidden_size)
        .map(|r| bundle.slots.iter().map(|s| s.w_down[r]).collect())
        .collect();
    let has_router = bundle
        .slots
        .iter()
        .all(|s| s.router_weight.is_some() && s.router_bias.is_some());
    let router_weights = has_router.then(|| {
        bundle
            .slots
            .iter()
            .map(|s| s.router_weight.clone().expect("checked"))
            .collect()
    });
    let router_biases = has_router.then(|| {
        bundle
            .slots
            .iter()
            .map(|s| s.router_bias.expect("checked"))
            .collect()
    });

    WireSlotEntryJson {
        slot_lo,
        slot_hi: slot_lo + span,
        w_gate,
        w_up,
        w_down,
        router_weights,
        router_biases,
        post_conv_calibrated,
        pass_scale,
    }
}

/// Geometry available when converting post-convolution sidecars to static MoE weights.
#[derive(Clone, Copy, Default)]
pub enum InklingExportGeometry<'a> {
    #[default]
    Precalibrated,
    Skeleton(&'a HydratedInklingSkeleton),
    Checkpoint {
        shortconv: &'a BTreeMap<usize, ShortConvWeights>,
        reader_queries: &'a BTreeMap<usize, StateMatrix>,
    },
}

/// Permanent slots and vocabulary patches are always exported. An empty selection
/// of dynamic banks therefore exports only the permanent portion of a cartridge.
#[derive(Clone, Copy, Default)]
pub enum ExportBankSelection<'a> {
    #[default]
    All,
    Selected(&'a BTreeSet<WireBankKey>),
}

#[derive(Default)]
pub struct InklingExportOptions<'a> {
    pub geometry: InklingExportGeometry<'a>,
    pub banks: ExportBankSelection<'a>,
    pub pad_to_multiple: Option<usize>,
}

/// Lower a validated manifest to static routed experts and vocabulary rows.
/// A post-convolution write requires cursor gains from the measured checkpoint.
/// Static experts execute on every visit and require uniform pass scaling.
pub fn build_inkling_export_plan<K: ManifestCoordKey>(
    manifest: &WireCartridgeManifest<K>,
    options: InklingExportOptions<'_>,
) -> Result<InklingCheckpointExportPlan, InklingCompilerError> {
    manifest.verify_schema_integrity()?;
    if manifest.inkling_brakes.is_some() {
        return Err(InklingCompilerError::InvalidSpec {
            context: "build_inkling_export_plan::inkling_brakes",
            reason: "native brakes require the runtime sidecar or a separate patch-alcoves export"
                .to_string(),
        });
    }
    let model_id = manifest
        .model_family()?
        .unwrap_or(INKLING_2_MINI_MODEL_ID)
        .to_string();

    let hidden_size = manifest
        .vocab_patches
        .first()
        .map(|vp| vp.embed_row.len())
        .or_else(|| {
            manifest
                .permanent_static
                .values()
                .flatten()
                .chain(manifest.banks.values().flat_map(|m| m.values()).flatten())
                .next()
                .map(|e| e.w_down.len())
        })
        .ok_or(InklingCompilerError::EmptyInput {
            context: "build_inkling_export_plan::hidden_size",
        })?;

    let mut skeleton_queries = BTreeMap::new();
    let measured_geometry = match options.geometry {
        InklingExportGeometry::Precalibrated => None,
        InklingExportGeometry::Checkpoint {
            shortconv,
            reader_queries,
        } => Some((shortconv, reader_queries)),
        InklingExportGeometry::Skeleton(skeleton) => {
            if skeleton.config.hidden_size != hidden_size {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "build_inkling_export_plan::skeleton",
                    expected: hidden_size,
                    actual: skeleton.config.hidden_size,
                });
            }
            for layer in 0..skeleton.topology.total_physical_layers() {
                let site = LoopSiteCoord::from_layer(LayerIndex::new(layer));
                if skeleton.topology.site_to_step(site).is_some() {
                    let include_msg = skeleton.reader_query_bank.message_input_queries.is_some()
                        && site_feeds_cross_loop_messages(skeleton.topology, site);
                    if let Some(queries) = collect_causal_downstream_queries(
                        &skeleton.reader_query_bank,
                        site,
                        include_msg,
                    )? {
                        skeleton_queries.insert(layer, queries);
                    }
                }
            }
            Some((&skeleton.post_mlp_sconv, &skeleton_queries))
        }
    };
    let outlier_coords = empirical_outlier_coords_for_dim(hidden_size);
    let mut selected_groups: Vec<(String, K, &Vec<WireSlotEntryJson>)> = Vec::new();
    for (&coord, entries) in &manifest.permanent_static {
        selected_groups.push(("UnifiedStatic".to_string(), coord, entries));
    }
    match options.banks {
        ExportBankSelection::All => {
            for (bank, sites) in &manifest.banks {
                for (&site, entries) in sites {
                    selected_groups.push((bank.as_str().to_owned(), site, entries));
                }
            }
        }
        ExportBankSelection::Selected(banks) => {
            for bank in banks {
                let sites =
                    manifest
                        .banks
                        .get(bank)
                        .ok_or_else(|| InklingCompilerError::InvalidSpec {
                            context: "build_inkling_export_plan::include_banks",
                            reason: format!(
                                "requested --include-bank {} not found in manifest",
                                bank.as_str()
                            ),
                        })?;
                for (&site, entries) in sites {
                    selected_groups.push((bank.as_str().to_owned(), site, entries));
                }
            }
        }
    }

    let mut appended_experts = Vec::new();
    for (bank_label, coord, entries) in selected_groups {
        let Some(layer_typed) = coord.as_layer_index() else {
            return Err(InklingCompilerError::InvalidSpec {
                context: "build_inkling_export_plan::looped_site",
                reason: format!(
                    "recurrent visit-specific site {coord} in bank {bank_label} cannot be lowered to static .safetensors MoE weights (which execute across all loop passes); run looped multi-pass slots in runtime sidecar mode"
                ),
            });
        };
        let layer_idx = layer_typed.get();

        for entry in entries {
            let uniform_pass_scale = entry.pass_scale.iter().all(|&ps| (ps - 1.0).abs() <= 1e-6);
            if !uniform_pass_scale
                || ((6..=19).contains(&layer_idx) && entry.pass_scale != DEFAULT_PASS_SCALE)
            {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "build_inkling_export_plan::pass_scale",
                    reason: format!(
                        "slot {bank_label}#{} at layer {layer_idx} has non-uniform pass_scale={:?} (looped layers L6..19 execute static .safetensors MoE weights on every pass); run looped multi-pass slots in runtime sidecar mode",
                        entry.slot_lo, entry.pass_scale
                    ),
                });
            }

            let (Some(rws), Some(rbs)) = (&entry.router_weights, &entry.router_biases) else {
                continue;
            };
            for s in 0..entry.slot_span() {
                let abs_slot = entry.slot_lo + s;
                let w_down_col: Vec<f32> = if entry.post_conv_calibrated {
                    let sconv = measured_geometry
                        .and_then(|(layers, _)| layers.get(&layer_idx))
                        .ok_or_else(|| InklingCompilerError::InvalidSpec {
                            context: "build_inkling_export_plan",
                            reason: format!(
                                "lowering post_conv_calibrated=true slot {bank_label}#{abs_slot} at layer {layer_idx} to static .safetensors requires post_mlp_sconv weights"
                            ),
                        })?;
                    if sconv.w_conv0.len() != hidden_size {
                        return Err(InklingCompilerError::DimensionMismatch {
                            context: "build_inkling_export_plan::sconv",
                            expected: hidden_size,
                            actual: sconv.w_conv0.len(),
                        });
                    }
                    let delta_post: Vec<f64> = (0..hidden_size)
                        .map(|r| f64::from(entry.w_down[r][s]))
                        .collect();
                    let mut guarded: Vec<usize> = outlier_coords
                        .iter()
                        .copied()
                        .filter(|&c| c < hidden_size)
                        .collect();
                    for c in sconv.near_singular_coords(MIN_STATIC_SCONV_CURSOR_GAIN) {
                        if !guarded.contains(&c) {
                            guarded.push(c);
                        }
                    }
                    let q_rows: Vec<Vec<f64>> = measured_geometry
                        .and_then(|(_, queries)| queries.get(&layer_idx))
                        .map(|pq| (0..pq.nrows()).map(|r| pq.row(r).to_vec()).collect())
                        .unwrap_or_default();
                    let delta_guarded = if !q_rows.is_empty() || !guarded.is_empty() {
                        project_orthogonal_two_pass(&delta_post, &q_rows, &guarded, 1e-12)?
                    } else {
                        delta_post
                    };
                    (0..hidden_size)
                        .map(|i| {
                            let g_i = sconv.cursor_gain_at(i);
                            if g_i.abs() < MIN_STATIC_SCONV_CURSOR_GAIN {
                                0.0_f32
                            } else {
                                (delta_guarded[i] / g_i) as f32
                            }
                        })
                        .collect()
                } else {
                    (0..hidden_size).map(|r| entry.w_down[r][s]).collect()
                };
                appended_experts.push(InklingWidenedExpertSpec {
                    expert_id: format!("L{layer_idx}_{}_{abs_slot}", bank_label.replace(':', "_")),
                    layer_idx: layer_typed,
                    router_weight: rws[s].clone(),
                    router_bias: rbs[s],
                    slots: vec![InklingWidenedExpertSlot {
                        slot_id: format!("{bank_label}#{abs_slot}"),
                        w_gate: entry.w_gate[s].clone(),
                        w_up: entry.w_up[s].clone(),
                        w_down: w_down_col,
                        post_conv_calibrated: false,
                    }],
                });
            }
        }
    }

    if appended_experts.is_empty() && manifest.vocab_patches.is_empty() {
        return Err(InklingCompilerError::InvalidSpec {
            context: "build_inkling_export_plan",
            reason: "no routed MoE slots or vocab_patches found for static .safetensors export"
                .to_string(),
        });
    }

    Ok(InklingCheckpointExportPlan {
        model_id,
        hidden_size,
        moe_intermediate_size: manifest.base_intermediate_size,
        appended_experts,
        vocab_patches: manifest.vocab_patches.clone(),
        pad_to_multiple: options.pad_to_multiple,
        dead_pad_router_bias: -1.0,
    })
}

/// Pass 1–2 Telegraph Transmitter `pass_scale` (`[1.0, 1.0, 0.0]`: feeds `message_input` with `0.0` weight in `final_input`).
pub const PASS_SCALE_TELEGRAPH_P12: [f32; 3] = [1.0, 1.0, 0.0];

/// Pass-3 Readout Launcher `pass_scale` (`[0.0, 0.0, 1.0]`: feeds Coda + direct `final_input` highway).
pub const PASS_SCALE_READOUT_P3: [f32; 3] = [0.0, 0.0, 1.0];

/// Pass-regime bifurcation on `L10..17` Core slots (`Spec 02 §5.1`, `Plates 2C & 5A`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CorePassRegime {
    /// Pass 1–2 Telegraph Transmitter (`pass_scale = [1.0, 1.0, 0.0]`, visits `0` or `1`).
    TelegraphP12,
    /// Pass-3 Readout Launcher (`pass_scale = [0.0, 0.0, 1.0]`, visit `2`).
    ReadoutP3,
}

impl CorePassRegime {
    #[inline]
    #[must_use]
    pub const fn pass_scale(self) -> [f32; 3] {
        match self {
            Self::TelegraphP12 => PASS_SCALE_TELEGRAPH_P12,
            Self::ReadoutP3 => PASS_SCALE_READOUT_P3,
        }
    }

    /// Validate that `site` lies in `L10..=17` Core and matches this regime's loop pass (`0..=1` vs `2`).
    pub fn validate_core_site(self, site: LoopSiteCoord) -> Result<(), InklingCompilerError> {
        if RecurrentLoopTopology::INKLING_2_MINI_3PASS
            .site_to_step(site)
            .is_none()
        {
            return Err(InklingCompilerError::InvalidSpec {
                context: "CorePassRegime::validate_core_site",
                reason: format!("site {site} is invalid for INKLING_2_MINI_3PASS"),
            });
        }
        let l = site.layer.get();
        if !(10..=17).contains(&l) {
            return Err(InklingCompilerError::InvalidSpec {
                context: "CorePassRegime::validate_core_site",
                reason: format!("Tier-1/Core site {site} must target layers 10..=17 (got L{l})"),
            });
        }
        let v = site.visit.get();
        match self {
            Self::TelegraphP12 => {
                if v > 1 {
                    return Err(InklingCompilerError::InvalidSpec {
                        context: "CorePassRegime::TelegraphP12",
                        reason: format!(
                            "TelegraphP12 ([1, 1, 0]) requires visit 0 or 1, got {site}"
                        ),
                    });
                }
            }
            Self::ReadoutP3 => {
                if v != 2 {
                    return Err(InklingCompilerError::InvalidSpec {
                        context: "CorePassRegime::ReadoutP3",
                        reason: format!("ReadoutP3 ([0, 0, 1]) requires visit 2, got {site}"),
                    });
                }
            }
        }
        Ok(())
    }
}

/// Site regime (`Core` `L10..17` with explicit [`CorePassRegime`] vs. `Coda` `L22/L23` `[1, 1, 1]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FullStackSiteDisposition {
    Core(CorePassRegime),
    Coda,
}

impl FullStackSiteDisposition {
    #[inline]
    #[must_use]
    pub const fn pass_scale(self) -> [f32; 3] {
        match self {
            Self::Core(regime) => regime.pass_scale(),
            Self::Coda => DEFAULT_PASS_SCALE,
        }
    }

    #[inline]
    #[must_use]
    pub const fn pass_filter(self, site: LoopSiteCoord) -> Option<VisitIndex> {
        match self {
            Self::Core(_) => Some(site.visit),
            Self::Coda => None,
        }
    }

    pub fn validate_site(self, site: LoopSiteCoord) -> Result<(), InklingCompilerError> {
        match self {
            Self::Core(regime) => regime.validate_core_site(site),
            Self::Coda => {
                if RecurrentLoopTopology::INKLING_2_MINI_3PASS
                    .site_to_step(site)
                    .is_none()
                {
                    return Err(InklingCompilerError::InvalidSpec {
                        context: "FullStackSiteDisposition::Coda",
                        reason: format!("site {site} is invalid for INKLING_2_MINI_3PASS"),
                    });
                }
                let l = site.layer.get();
                if l != 22 && l != 23 {
                    return Err(InklingCompilerError::InvalidSpec {
                        context: "FullStackSiteDisposition::Coda",
                        reason: format!("Coda slot {site} must target L22 or L23 (got L{l})"),
                    });
                }
                Ok(())
            }
        }
    }
}

mod margin;
pub mod stage_native;
pub use margin::{
    fit_margin_deficit_slot, fit_two_slot_zener_margin_deficit,
    verify_zener_slot_entry_monotonic_ramp, MarginDeficitFit, MarginDeficitSolution,
};

mod full_stack;
pub use full_stack::{
    compile_inkling_full_stack_exo_manifest, distill_counterfactual_siblings_at_k_div,
    first_token_divergence, CompiledInklingFullStackManifest, CounterfactualDistillationSplit,
    CounterfactualSiblingPair, InklingFullStackExoRecipe, InklingFullStackSiteObligation,
};

mod anchors;
pub use anchors::{
    d1_visit_step_to_site_and_disposition, CompiledD1BundleOutput, D1AnchorRecord,
    D1BundleCompileOptions, D1ReadoutCertificate, D1RouteScoreDomain,
};

mod readout;
use readout::{
    can_run_leave_repo_out_cv, compute_d1_obligation_readout_w_down,
    extract_counterfactual_pairs_from_d1, is_pre_decision_anchor_kind,
};

mod calibration;
use calibration::{
    compile_d1_vocab_readout, partition_calibration_anchors, D1CalibrationPartition, D1VocabReadout,
};

mod compile;
pub use compile::compile_inkling_from_d1_bundle;

mod alcoves;
pub use alcoves::{
    compile_quiet_alcoves_from_d1_bundle, CompiledD1AlcoveBundleOutput, D1AlcoveOptions,
    D1AlcoveReadout, D1AlcoveSelection,
};
