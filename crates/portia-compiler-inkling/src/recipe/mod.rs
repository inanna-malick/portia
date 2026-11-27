//! Inkling's two-tier `Exo` cartridge recipe builder (`inkling::recipe`):
//! 1. **`OrientTrunk` stays laminar `W_0`** (`0` `OrientTrunk` MLP slots!) powered by the `16+1`
//!    untied `vocab_patches` + `\nNext: <op>` thinking anchor.
//! 2. **`layers.23` (`LayerIndex(23)`) `ExoPayload(ch)` slots** (`ExoPayload:fold`, `ExoPayload:commit`,
//!    `ExoPayload:fork`, `ExoPayload:rewind`, or caller-supplied `ExoChannel` starter-token contrasts)
//!    compiled with `SoftcappedSwiGLU` Zener diodes + post-sigmoid `router_weights` / `router_biases`.

use super::alcove::{
    build_inkling_alcove_patch_plan_with_l23_antitilt, compile_l23_geodesic_copy_head_antitilt,
    compile_upstream_quiet_alcoves, AlcoveHabitatPolicy, InklingAlcovePatchPlan,
    L23CopyHeadAntitiltOptions, L23GeodesicAntitiltReceipt, Law7BiorthogonalLayerAudit,
    QuietAlcoveObligation, VerifiedQuietAlcove, UPSTREAM_QUIET_ALCOVES,
};
use super::jacobian::{
    collect_causal_downstream_queries, compute_causal_site_readout_target,
    compute_coda_l23_readout_target, merge_outlier_coords_with_empirical,
    project_orthogonal_two_pass, weighted_rms_norm, CodaReadoutOptions, ShortConvWeights,
    MIN_STATIC_SCONV_CURSOR_GAIN,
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
    InklingWidenedExpertSlot, InklingWidenedExpertSpec, EMPIRICAL_OUTLIER_COORDS,
    INKLING_HIDDEN_SIZE, INKLING_MOE_INTERMEDIATE_SIZE, INKLING_RMS_EPS,
};
use portia_arch::model_identity::INKLING_2_MINI_MODEL_ID;
use portia_numerics::{dot_f64, l2_norm, StateMatrix};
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

/// Lower a validated `Inkling-2-Mini` [`WireCartridgeManifest<K>`] (`WireCartridgeManifestJson` or
/// `WireSiteCartridgeManifestJson`) into an [`InklingCheckpointExportPlan`] (`128 -> 128 + K` routed experts
/// + untied `vocab_patches`) when all routed entries are already pre-conv calibrated (`post_conv_calibrated == false`).
pub fn build_inkling_export_plan<K: ManifestCoordKey>(
    manifest: &WireCartridgeManifest<K>,
    pad_to_multiple: Option<usize>,
) -> Result<InklingCheckpointExportPlan, InklingCompilerError> {
    build_inkling_export_plan_with_shortconv(
        manifest,
        None,
        None,
        &EMPIRICAL_OUTLIER_COORDS,
        pad_to_multiple,
    )
}

/// Lower a validated `Inkling-2-Mini` [`WireCartridgeManifest<K>`] (`WireCartridgeManifestJson` or
/// `WireSiteCartridgeManifestJson`) into an [`InklingCheckpointExportPlan`] using a [`HydratedInklingSkeleton`]
/// for `ShortConv` cursor precompensation and causal `BlockAttnRes` reader nullspace protection.
pub fn build_inkling_export_plan_from_skeleton<K: ManifestCoordKey>(
    manifest: &WireCartridgeManifest<K>,
    skeleton: &HydratedInklingSkeleton,
    include_banks: Option<&[String]>,
    static_only: bool,
    pad_to_multiple: Option<usize>,
) -> Result<InklingCheckpointExportPlan, InklingCompilerError> {
    let mut protected_by_layer = BTreeMap::new();
    let total_layers = skeleton.topology.total_physical_layers();
    for l in 0..total_layers {
        let site = LoopSiteCoord::from_layer(LayerIndex::new(l));
        if skeleton.topology.site_to_step(site).is_some() {
            if let Some(pq) =
                collect_causal_downstream_queries(&skeleton.reader_query_bank, site, false)?
            {
                protected_by_layer.insert(l, pq);
            }
        }
    }
    let outliers = empirical_outlier_coords_for_dim(skeleton.config.hidden_size);
    build_inkling_export_plan_filtered_internal(
        manifest,
        Some(&skeleton.post_mlp_sconv),
        (!protected_by_layer.is_empty()).then_some(&protected_by_layer),
        outliers,
        pad_to_multiple,
        include_banks,
        static_only,
        Some(skeleton.config.hidden_size),
    )
}

/// Lower a validated `Inkling-2-Mini` [`WireCartridgeManifest<K>`] (`WireCartridgeManifestJson` or
/// `WireSiteCartridgeManifestJson`) into an [`InklingCheckpointExportPlan`]:
/// - Pre-conv entries (`post_conv_calibrated == false`) already carry `/ g_i`-precompensated `w_down`.
/// - Post-conv entries (`post_conv_calibrated == true`, storing $\Delta h \in \ker(Q_{\text{causal}})$ directly)
///   guard/zero coordinates with `|g_i| < 1e-3` **before** nullspace projection against `protected_queries_by_layer`
///   and divide remaining coordinates by `g_i = (1 + w_conv[:, 3]) / sqrt(5)`, emitting `post_conv_calibrated: false`
///   static `.safetensors` MoE slots with `0` singular-tap blowup.
/// - Supports vocab-only (`widened_slots == 0`) manifests when `vocab_patches` is non-empty.
/// - Rejects recurrent visit-specific sites (`"17@2"`) and non-uniform `pass_scale != [1, 1, 1]`
///   (including looped layers `L6..19`), directing multi-pass slots to runtime sidecar mode.
pub fn build_inkling_export_plan_with_shortconv<K: ManifestCoordKey>(
    manifest: &WireCartridgeManifest<K>,
    sconv_by_layer: Option<&BTreeMap<usize, ShortConvWeights>>,
    protected_queries_by_layer: Option<&BTreeMap<usize, StateMatrix>>,
    outlier_coords: &[usize],
    pad_to_multiple: Option<usize>,
) -> Result<InklingCheckpointExportPlan, InklingCompilerError> {
    build_inkling_export_plan_filtered_internal(
        manifest,
        sconv_by_layer,
        protected_queries_by_layer,
        outlier_coords,
        pad_to_multiple,
        None,
        false,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn build_inkling_export_plan_filtered_internal<K: ManifestCoordKey>(
    manifest: &WireCartridgeManifest<K>,
    sconv_by_layer: Option<&BTreeMap<usize, ShortConvWeights>>,
    protected_queries_by_layer: Option<&BTreeMap<usize, StateMatrix>>,
    outlier_coords: &[usize],
    pad_to_multiple: Option<usize>,
    include_banks: Option<&[String]>,
    static_only: bool,
    fallback_hidden_size: Option<usize>,
) -> Result<InklingCheckpointExportPlan, InklingCompilerError> {
    manifest.verify_schema_integrity()?;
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
        .or(fallback_hidden_size)
        .ok_or(InklingCompilerError::EmptyInput {
            context: "build_inkling_export_plan::hidden_size",
        })?;

    let mut selected_bank_keys: Option<BTreeSet<WireBankKey>> = None;
    if let Some(raw_banks) = include_banks {
        let mut set = BTreeSet::new();
        for raw_b in raw_banks {
            let parsed = CartridgeBank::from_wire_key(raw_b)
                .map(WireBankKey)
                .ok_or_else(|| InklingCompilerError::InvalidSpec {
                    context: "build_inkling_export_plan::include_banks",
                    reason: format!("invalid --include-bank wire key {raw_b:?}"),
                })?;
            if !manifest.banks.contains_key(&parsed) {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "build_inkling_export_plan::include_banks",
                    reason: format!("requested --include-bank {raw_b:?} not found in manifest"),
                });
            }
            set.insert(parsed);
        }
        selected_bank_keys = Some(set);
    }

    let mut selected_groups: Vec<(String, K, &Vec<WireSlotEntryJson>)> = Vec::new();
    for (&coord, entries) in &manifest.permanent_static {
        selected_groups.push(("UnifiedStatic".to_string(), coord, entries));
    }
    if !static_only {
        for (bk, cmap) in &manifest.banks {
            if let Some(ref allow) = selected_bank_keys {
                if !allow.contains(bk) {
                    continue;
                }
            }
            for (&coord, entries) in cmap {
                selected_groups.push((bk.as_str().to_string(), coord, entries));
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
            let uniform_pass_scale = entry
                .pass_scale
                .iter()
                .all(|&ps| (ps - 1.0).abs() <= 1e-6);
            if !uniform_pass_scale || ((6..=19).contains(&layer_idx) && entry.pass_scale != DEFAULT_PASS_SCALE) {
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
                    let sconv = sconv_by_layer
                        .and_then(|m| m.get(&layer_idx))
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
                    let delta_post: Vec<f64> =
                        (0..hidden_size).map(|r| f64::from(entry.w_down[r][s])).collect();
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
                    let q_rows: Vec<Vec<f64>> = protected_queries_by_layer
                        .and_then(|pm| pm.get(&layer_idx))
                        .map(|pq| (0..pq.nrows()).map(|r| pq.row(r).to_vec()).collect())
                        .unwrap_or_default();
                    let needs_reproj = guarded.iter().any(|&c| delta_post[c].abs() > 0.0);
                    let delta_guarded = if needs_reproj && (!q_rows.is_empty() || !guarded.is_empty())
                    {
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
        pad_to_multiple,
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

/// Locate the first diverging token index `k_div = first_diff(tokens_pass, tokens_fail)` (`Spec 02 §5.1`).
///
/// Returns `None` if and only if `tokens_pass == tokens_fail`.
#[must_use]
pub fn first_token_divergence(tokens_pass: &[u32], tokens_fail: &[u32]) -> Option<usize> {
    tokens_pass
        .iter()
        .zip(tokens_fail.iter())
        .position(|(a, b)| a != b)
        .or_else(|| {
            (tokens_pass.len() != tokens_fail.len()).then_some(tokens_pass.len().min(tokens_fail.len()))
        })
}

/// One `ΔPrefix == 0` counterfactual `(Pass, Fail)` sibling rollout pair for `k_div` distillation.
#[derive(Debug, Clone, PartialEq)]
pub struct CounterfactualSiblingPair {
    pub tokens_pass: Vec<u32>,
    pub tokens_fail: Vec<u32>,
    pub states_pass: StateMatrix,
    pub states_fail: StateMatrix,
    pub repo_group_id: usize,
}

/// Counterfactual distillation tensors partitioned cleanly at `k_div = first_token_divergence`:
/// - `pre_divergence_cursors`: commitment cursor states `k = k_div - 1` (`k <= k_div - 1` readiness).
/// - `pre_divergence_prefix`: all pre-divergence prefix states `0..k_div` (`None` when all `k_div == 0`).
/// - `post_divergence_pass`: `k >= k_div` passing states (`0` shared `Δh == 0` opener tokens!).
/// - `post_divergence_fail`: `k >= k_div` failing sibling states.
/// - `pair_midpoints`: per-pair `0.5 * (mean(pass[k_div..]) + mean(fail[k_div..]))` Fisher midpoints.
#[derive(Debug, Clone, PartialEq)]
pub struct CounterfactualDistillationSplit {
    pub k_divs: Vec<usize>,
    pub pre_divergence_cursors: Option<StateMatrix>,
    pub pre_divergence_cursor_repo_ids: Vec<usize>,
    pub pre_divergence_prefix: Option<StateMatrix>,
    pub post_divergence_pass: StateMatrix,
    pub post_divergence_fail: StateMatrix,
    pub post_pass_repo_ids: Vec<usize>,
    pub post_fail_repo_ids: Vec<usize>,
    pub pair_midpoints: StateMatrix,
}

/// Partition `ΔPrefix == 0` counterfactual `(Pass, Fail)` sibling rollouts at `k_div = first_diff(tokens_pass, tokens_fail)`,
/// strictly excluding shared `k < k_div` (`Δh == 0`) opener tokens from `post_divergence_{pass,fail}` (`Spec 02 §5.1`).
pub fn distill_counterfactual_siblings_at_k_div(
    pairs: &[CounterfactualSiblingPair],
) -> Result<CounterfactualDistillationSplit, InklingCompilerError> {
    let Some(first) = pairs.first() else {
        return Err(InklingCompilerError::EmptyInput {
            context: "distill_counterfactual_siblings_at_k_div",
        });
    };
    let d = first.states_pass.hidden_dim();
    let mut k_divs = Vec::with_capacity(pairs.len());
    let mut cursor_rows = Vec::new();
    let mut cursor_repos = Vec::new();
    let mut prefix_blocks = Vec::new();
    let mut pass_post_blocks = Vec::with_capacity(pairs.len());
    let mut fail_post_blocks = Vec::with_capacity(pairs.len());
    let mut post_pass_repo_ids = Vec::new();
    let mut post_fail_repo_ids = Vec::new();
    let mut midpoint_data = Vec::with_capacity(pairs.len() * d);

    for (idx, p) in pairs.iter().enumerate() {
        if p.states_pass.hidden_dim() != d || p.states_fail.hidden_dim() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "distill_counterfactual_siblings_at_k_div::hidden_dim",
                expected: d,
                actual: p.states_pass.hidden_dim().min(p.states_fail.hidden_dim()),
            });
        }
        if p.tokens_pass.len() != p.states_pass.nrows()
            || p.tokens_fail.len() != p.states_fail.nrows()
        {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "distill_counterfactual_siblings_at_k_div::token_len",
                expected: p.tokens_pass.len() + p.tokens_fail.len(),
                actual: p.states_pass.nrows() + p.states_fail.nrows(),
            });
        }
        let Some(k_div) = first_token_divergence(&p.tokens_pass, &p.tokens_fail) else {
            return Err(InklingCompilerError::InvalidSpec {
                context: "distill_counterfactual_siblings_at_k_div",
                reason: format!("pair {idx} has identical tokens_pass and tokens_fail (no divergence)"),
            });
        };
        if k_div >= p.states_pass.nrows() || k_div >= p.states_fail.nrows() {
            return Err(InklingCompilerError::InvalidSpec {
                context: "distill_counterfactual_siblings_at_k_div",
                reason: format!(
                    "pair {idx} k_div={k_div} leaves an empty post-divergence suffix (pass={}, fail={})",
                    p.states_pass.nrows(),
                    p.states_fail.nrows()
                ),
            });
        }
        k_divs.push(k_div);

        if let Some(cursor_k) = k_div.checked_sub(1) {
            cursor_rows.extend_from_slice(p.states_pass.row(cursor_k));
            cursor_repos.push(p.repo_group_id);
            let pre_idx: Vec<usize> = (0..k_div).collect();
            prefix_blocks.push(slice_rows(
                &p.states_pass,
                &pre_idx,
                "k_div_pre_prefix",
            )?);
        }

        let pass_idx: Vec<usize> = (k_div..p.states_pass.nrows()).collect();
        let fail_idx: Vec<usize> = (k_div..p.states_fail.nrows()).collect();
        let pass_post = slice_rows(&p.states_pass, &pass_idx, "k_div_post_pass")?;
        let fail_post = slice_rows(&p.states_fail, &fail_idx, "k_div_post_fail")?;
        let mu_p = pass_post.mean_row();
        let mu_f = fail_post.mean_row();
        for (&mp, &mf) in mu_p.iter().zip(&mu_f) {
            midpoint_data.push(0.5 * (mp + mf));
        }
        post_pass_repo_ids.extend(std::iter::repeat_n(p.repo_group_id, pass_post.nrows()));
        post_fail_repo_ids.extend(std::iter::repeat_n(p.repo_group_id, fail_post.nrows()));
        pass_post_blocks.push(pass_post);
        fail_post_blocks.push(fail_post);
    }

    let pre_divergence_cursors = if cursor_repos.is_empty() {
        None
    } else {
        Some(StateMatrix::try_new(
            "k_div_pre_cursors",
            cursor_repos.len(),
            d,
            cursor_rows,
        )?)
    };
    let pre_divergence_prefix = if prefix_blocks.is_empty() {
        None
    } else {
        let refs: Vec<&StateMatrix> = prefix_blocks.iter().collect();
        Some(StateMatrix::vstack("k_div_pre_all", &refs)?)
    };
    let pass_refs: Vec<&StateMatrix> = pass_post_blocks.iter().collect();
    let fail_refs: Vec<&StateMatrix> = fail_post_blocks.iter().collect();
    let post_divergence_pass = StateMatrix::vstack("k_div_post_pass_all", &pass_refs)?;
    let post_divergence_fail = StateMatrix::vstack("k_div_post_fail_all", &fail_refs)?;
    let pair_midpoints =
        StateMatrix::try_new("k_div_pair_midpoints", pairs.len(), d, midpoint_data)?;

    Ok(CounterfactualDistillationSplit {
        k_divs,
        pre_divergence_cursors,
        pre_divergence_cursor_repo_ids: cursor_repos,
        pre_divergence_prefix,
        post_divergence_pass,
        post_divergence_fail,
        post_pass_repo_ids,
        post_fail_repo_ids,
        pair_midpoints,
    })
}

/// One site-scoped (`LoopSiteCoord`) slot obligation for [`compile_inkling_full_stack_exo_manifest`].
#[derive(Debug, Clone, PartialEq)]
pub struct InklingFullStackSiteObligation {
    pub obligation_id: String,
    pub bank: CartridgeBank,
    pub site: LoopSiteCoord,
    pub disposition: FullStackSiteDisposition,
    pub diode: DiodeTargets,
    pub x_pos: StateMatrix,
    pub x_neg: StateMatrix,
    pub x_bg: StateMatrix,
    pub x_pos_other_passes: Option<StateMatrix>,
    pub pos_group_ids: Option<Vec<usize>>,
    pub neg_group_ids: Option<Vec<usize>>,
    pub bg_group_ids: Option<Vec<usize>>,
    pub pair_midpoints: Option<StateMatrix>,
    pub readout_w_down: Vec<f64>,
    pub dynamic_outlier_k: Option<usize>,
    pub post_conv_calibrated: bool,
}

impl InklingFullStackSiteObligation {
    /// Build a Tier-1 `ExoRole:<stance>` Core (`L10..17` `[1,1,0]` or `[0,0,1]`) or Coda (`L22/L23`) obligation.
    #[allow(clippy::too_many_arguments)]
    pub fn role_slot(
        stance: ExoRoleStance,
        site: LoopSiteCoord,
        disposition: FullStackSiteDisposition,
        x_pos: StateMatrix,
        x_neg: StateMatrix,
        x_bg: StateMatrix,
        x_pos_other_passes: Option<StateMatrix>,
        pos_group_ids: Option<Vec<usize>>,
        readout_w_down: Vec<f64>,
        dynamic_outlier_k: Option<usize>,
        post_conv_calibrated: bool,
    ) -> Self {
        Self {
            obligation_id: format!("role_{}_{}", stance.as_str(), site.to_wire_key().replace('@', "_p")),
            bank: CartridgeBank::ExoRole(stance),
            site,
            disposition,
            diode: DiodeTargets::default(),
            x_pos,
            x_neg,
            x_bg,
            x_pos_other_passes,
            pos_group_ids,
            neg_group_ids: None,
            bg_group_ids: None,
            pair_midpoints: None,
            readout_w_down,
            dynamic_outlier_k,
            post_conv_calibrated,
        }
    }

    /// Build Tier-2 (`OrientTrunk` `cot_end_handoff` readiness `k <= k_div - 1` + `ExoPayload:<op>`
    /// post-divergence `k >= k_div` unimodal spherical sub-cone `min_internal_cos >= 0.92`) obligations
    /// directly from `ΔPrefix == 0` counterfactual sibling pairs!
    #[allow(clippy::too_many_arguments)]
    pub fn tier2_from_counterfactual_pairs(
        channel: ExoChannel,
        pairs: &[CounterfactualSiblingPair],
        payload_site: LoopSiteCoord,
        payload_disposition: FullStackSiteDisposition,
        payload_w_down: Vec<f64>,
        x_bg_payload: StateMatrix,
        cot_end_handoff_spec: Option<(
            LoopSiteCoord,
            FullStackSiteDisposition,
            StateMatrix,
            StateMatrix,
            Vec<f64>,
        )>,
        exo_plan_spec: Option<(
            LoopSiteCoord,
            FullStackSiteDisposition,
            StateMatrix,
            StateMatrix,
            Vec<f64>,
        )>,
        dynamic_outlier_k: Option<usize>,
        post_conv_calibrated: bool,
    ) -> Result<Vec<Self>, InklingCompilerError> {
        let split = distill_counterfactual_siblings_at_k_div(pairs)?;
        let mut diode_payload = DiodeTargets::default();
        if diode_payload.min_internal_cos < 0.92 {
            diode_payload.min_internal_cos = 0.92;
        }
        let mut out = Vec::new();

        if let Some((orient_site, orient_disp, x_neg_orient, x_bg_orient, w_down_orient)) =
            cot_end_handoff_spec
        {
            let Some(pre_cursors) = split.pre_divergence_cursors.clone() else {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "tier2_from_counterfactual_pairs::cot_end_handoff",
                    reason: "cot_end_handoff requires k_div >= 1 pre-divergence cursors".to_string(),
                });
            };
            out.push(Self {
                obligation_id: format!("orient_cot_end_handoff_{}", channel.as_str()),
                bank: CartridgeBank::OrientTrunk,
                site: orient_site,
                disposition: orient_disp,
                diode: diode_payload.clone(),
                x_pos: pre_cursors,
                x_neg: x_neg_orient,
                x_bg: x_bg_orient,
                x_pos_other_passes: None,
                pos_group_ids: Some(split.pre_divergence_cursor_repo_ids.clone()),
                neg_group_ids: None,
                bg_group_ids: None,
                pair_midpoints: None,
                readout_w_down: w_down_orient,
                dynamic_outlier_k,
                post_conv_calibrated,
            });
        }

        if let Some((plan_site, plan_disp, x_neg_plan, x_bg_plan, w_down_plan)) = exo_plan_spec {
            let Some(plan_pos) = split.pre_divergence_cursors.clone() else {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "tier2_from_counterfactual_pairs::exo_plan",
                    reason: "exo_plan requires k_div >= 1 pre-divergence cursors (refusing post_divergence_pass leakage)".to_string(),
                });
            };
            let plan_groups = split.pre_divergence_cursor_repo_ids.clone();
            out.push(Self {
                obligation_id: format!("exo_plan_{}", channel.as_str()),
                bank: CartridgeBank::ExoPlan(channel),
                site: plan_site,
                disposition: plan_disp,
                diode: diode_payload.clone(),
                x_pos: plan_pos,
                x_neg: x_neg_plan,
                x_bg: x_bg_plan,
                x_pos_other_passes: None,
                pos_group_ids: Some(plan_groups),
                neg_group_ids: None,
                bg_group_ids: None,
                pair_midpoints: None,
                readout_w_down: w_down_plan,
                dynamic_outlier_k,
                post_conv_calibrated,
            });
        }

        out.push(Self {
            obligation_id: format!("exo_payload_{}", channel.as_str()),
            bank: CartridgeBank::ExoPayload(channel),
            site: payload_site,
            disposition: payload_disposition,
            diode: diode_payload,
            x_pos: split.post_divergence_pass,
            x_neg: split.post_divergence_fail,
            x_bg: x_bg_payload,
            x_pos_other_passes: None,
            pos_group_ids: Some(split.post_pass_repo_ids),
            neg_group_ids: Some(split.post_fail_repo_ids),
            bg_group_ids: None,
            pair_midpoints: Some(split.pair_midpoints),
            readout_w_down: payload_w_down,
            dynamic_outlier_k,
            post_conv_calibrated,
        });

        Ok(out)
    }

    pub fn validate(&self, hidden_size: usize) -> Result<(), InklingCompilerError> {
        if matches!(self.bank, CartridgeBank::Base) {
            return Err(InklingCompilerError::InvalidSpec {
                context: "InklingFullStackSiteObligation::validate",
                reason: "CartridgeBank::Base cannot mount dynamic sidecar obligations".to_string(),
            });
        }
        self.disposition.validate_site(self.site)?;
        self.diode.verify()?;
        if self.x_pos.hidden_dim() != hidden_size
            || self.x_neg.hidden_dim() != hidden_size
            || self.x_bg.hidden_dim() != hidden_size
            || self.readout_w_down.len() != hidden_size
        {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "InklingFullStackSiteObligation::validate",
                expected: hidden_size,
                actual: self
                    .x_pos
                    .hidden_dim()
                    .min(self.x_neg.hidden_dim())
                    .min(self.x_bg.hidden_dim())
                    .min(self.readout_w_down.len()),
            });
        }
        if let Some(ref pg) = self.pos_group_ids {
            if pg.len() != self.x_pos.nrows() {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "InklingFullStackSiteObligation::pos_group_ids",
                    expected: self.x_pos.nrows(),
                    actual: pg.len(),
                });
            }
        }
        if let Some(ref ng) = self.neg_group_ids {
            if ng.len() != self.x_neg.nrows() {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "InklingFullStackSiteObligation::neg_group_ids",
                    expected: self.x_neg.nrows(),
                    actual: ng.len(),
                });
            }
        }
        if let Some(ref bg_g) = self.bg_group_ids {
            if bg_g.len() != self.x_bg.nrows() {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "InklingFullStackSiteObligation::bg_group_ids",
                    expected: self.x_bg.nrows(),
                    actual: bg_g.len(),
                });
            }
        }
        if let Some(k) = self.dynamic_outlier_k {
            if !(8..=16).contains(&k) && k > hidden_size {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "InklingFullStackSiteObligation::dynamic_outlier_k",
                    reason: format!("dynamic_outlier_k ({k}) must be in 1..={hidden_size}"),
                });
            }
        }
        Ok(())
    }
}

/// Full-stack Two-Tier (`ExoRole:<stance>` `L10..17` `[1,1,0]/[0,0,1]` Core + `L22/L23` Coda +
/// `OrientTrunk` `cot_end_handoff` + `ExoPlan:<op>` + `ExoPayload:<op>`) recipe.
#[derive(Debug, Clone, PartialEq)]
pub struct InklingFullStackExoRecipe {
    pub model_id: String,
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub obligations: Vec<InklingFullStackSiteObligation>,
    pub capture_sha256: Option<String>,
    pub allow_unverified_gate1: bool,
}

impl InklingFullStackExoRecipe {
    #[must_use]
    pub fn new(
        hidden_size: usize,
        moe_intermediate_size: usize,
        obligations: Vec<InklingFullStackSiteObligation>,
    ) -> Self {
        Self {
            model_id: INKLING_2_MINI_MODEL_ID.to_string(),
            hidden_size,
            moe_intermediate_size,
            obligations,
            capture_sha256: None,
            allow_unverified_gate1: false,
        }
    }
}

/// Compiled site-aware full-stack `Exo` cartridge (`WireSiteCartridgeManifestJson`) and per-obligation diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledInklingFullStackManifest {
    pub manifest: WireSiteCartridgeManifestJson,
    pub slot_bundles: BTreeMap<String, CompiledInklingSlotBundle>,
}

/// Compile `InklingFullStackExoRecipe` into a validated `WireSiteCartridgeManifestJson` (`Spec 02 §5`):
/// - **Tier 1 (`ExoRole:{coordinator, spec_tester, implementer, reviewer}`):** `L10..17` Core slots
///   bifurcated into Pass 1–2 Telegraph (`[1.0, 1.0, 0.0]`) and Pass-3 Readout (`[0.0, 0.0, 1.0]`) + `L22/L23` Coda slots.
/// - **Tier 2 (`OrientTrunk` `cot_end_handoff` + `ExoPlan:<op>` + `ExoPayload:<op>`):** `k_div`-split
///   pre-divergence readiness (`k <= k_div - 1`) and post-divergence unimodal spherical sub-cone (`min_internal_cos >= 0.92`)
///   `SoftcappedSwiGLU` Zener diodes (`[-0.270, +4.0]`).
pub fn compile_inkling_full_stack_exo_manifest(
    recipe: &InklingFullStackExoRecipe,
    vocab_patches: Vec<WireVocabChannelPatchJson>,
    routers_by_layer: Option<&BTreeMap<usize, (StateMatrix, Vec<f64>)>>,
) -> Result<CompiledInklingFullStackManifest, InklingCompilerError> {
    if recipe.hidden_size == 0 || recipe.moe_intermediate_size == 0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_inkling_full_stack_exo_manifest",
            reason: "hidden_size and moe_intermediate_size must be > 0".to_string(),
        });
    }
    if vocab_patches.is_empty() && recipe.obligations.is_empty() {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_inkling_full_stack_exo_manifest",
            reason: "recipe must carry non-empty vocab_patches or obligations".to_string(),
        });
    }

    let d = recipe.hidden_size;
    let mut banks: BTreeMap<WireBankKey, SiteMap<Vec<WireSlotEntryJson>>> = BTreeMap::new();
    let mut next_rel_slot_by_bank_site: BTreeMap<(WireBankKey, LoopSiteCoord), usize> =
        BTreeMap::new();
    let mut max_widened_slots = 0usize;
    let mut slot_bundles = BTreeMap::new();

    for ob in &recipe.obligations {
        ob.validate(d)?;
        if slot_bundles.contains_key(&ob.obligation_id) {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_inkling_full_stack_exo_manifest",
                reason: format!("duplicate obligation_id {:?}", ob.obligation_id),
            });
        }

        let mut guarded_w_down = ob.readout_w_down.clone();
        let outlier_coords = match ob.dynamic_outlier_k {
            Some(k) => merge_outlier_coords_with_empirical(&ob.x_pos, k.clamp(1, d))?,
            None => EMPIRICAL_OUTLIER_COORDS
                .into_iter()
                .filter(|&c| c < d)
                .collect(),
        };
        for c in outlier_coords {
            guarded_w_down[c] = 0.0;
        }
        let wd_norm_sq: f64 = guarded_w_down.iter().map(|v| v * v).sum();
        if wd_norm_sq <= 1e-24 {
            return Err(InklingCompilerError::DegenerateReadout {
                context: "compile_inkling_full_stack_exo_manifest::guarded_w_down",
                reason: format!(
                    "obligation {:?} readout_w_down vanished after dynamic outlier guard",
                    ob.obligation_id
                ),
            });
        }

        let layer_router = routers_by_layer.and_then(|rm| rm.get(&ob.site.layer.get()));
        let (brw, brb) = match layer_router {
            Some((rw, rb)) => (Some(rw), Some(rb.as_slice())),
            None => (None, None),
        };

        let bundle = compile_inkling_zener_diode_slot(
            &ob.obligation_id,
            ob.site.layer,
            ob.bank,
            ob.disposition.pass_filter(ob.site),
            &ob.diode,
            &ob.x_pos,
            &ob.x_neg,
            &ob.x_bg,
            &guarded_w_down,
            ob.x_pos_other_passes.as_ref(),
            ob.pos_group_ids.as_deref(),
            ob.neg_group_ids.as_deref(),
            ob.bg_group_ids.as_deref(),
            ob.pair_midpoints.as_ref(),
            brw,
            brb,
            ob.post_conv_calibrated,
        )?;

        if !recipe.allow_unverified_gate1
            && (!bundle.diagnostics.deployed_slot_passed || !bundle.diagnostics.gate1_passed)
        {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_inkling_full_stack_exo_manifest::deployed_slot_gate",
                reason: format!(
                    "obligation {:?} failed deployed-slot / Gate-1 certification (deployed_slot_passed={}, gate1_passed={}, min_pos_gate={:.4}, cv_min_pos_gate={:.4}, max_neg_gate={:.4}, max_bg_abs_act={:.4e}, cv_max_bg_abs_act={:.4e}); refusing to insert uncertified slot entry",
                    ob.obligation_id,
                    bundle.diagnostics.deployed_slot_passed,
                    bundle.diagnostics.gate1_passed,
                    bundle.diagnostics.min_pos_gate,
                    bundle.diagnostics.cv_min_pos_gate,
                    bundle.diagnostics.max_neg_gate,
                    bundle.diagnostics.max_bg_abs_act,
                    bundle.diagnostics.cv_max_bg_abs_act,
                ),
            });
        }

        let bank_key = WireBankKey(ob.bank);
        let rel_lo = *next_rel_slot_by_bank_site
            .get(&(bank_key, ob.site))
            .unwrap_or(&0);
        let span = bundle.slots.len();
        let rel_hi = rel_lo + span;
        if rel_hi > MAX_WIDENED_SLOTS {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_inkling_full_stack_exo_manifest",
                reason: format!(
                    "site {} in bank {} exceeded MAX_WIDENED_SLOTS ({MAX_WIDENED_SLOTS})",
                    ob.site, ob.bank
                ),
            });
        }
        next_rel_slot_by_bank_site.insert((bank_key, ob.site), rel_hi);
        max_widened_slots = max_widened_slots.max(rel_hi);

        let entry = bundle_to_wire_slot_entry(
            &bundle,
            d,
            recipe.moe_intermediate_size + rel_lo,
            ob.post_conv_calibrated,
            ob.disposition.pass_scale(),
        );

        banks
            .entry(bank_key)
            .or_default()
            .entry(ob.site)
            .or_default()
            .push(entry);
        slot_bundles.insert(ob.obligation_id.clone(), bundle);
    }

    let softcapped_swiglu = (!banks.is_empty()).then(WireSoftcapSpec::default);
    let manifest = WireSiteCartridgeManifestJson {
        header: Some(WireCartridgeHeader {
            model_family: recipe.model_id.clone(),
            checkpoint_revision: None,
            capture_sha256: recipe.capture_sha256.clone(),
        }),
        model_id: Some(recipe.model_id.clone()),
        checkpoint_compatibility: None,
        provenance_record: None,
        base_intermediate_size: recipe.moe_intermediate_size,
        widened_slots: max_widened_slots,
        banks,
        permanent_static: BTreeMap::new(),
        vocab_patches,
        softcapped_swiglu,
        mode_grammars: BTreeMap::new(),
        bisimulation_receipt: None,
    };
    manifest.verify_schema_integrity()?;

    Ok(CompiledInklingFullStackManifest {
        manifest,
        slot_bundles,
    })
}

/// Canonical logit-margin evaluation domain recorded in `anchors.parquet` (`route_score_domain`),
/// re-exported directly from [`portia_core::RouteScoreDomain`].
pub use portia_core::RouteScoreDomain as D1RouteScoreDomain;

#[derive(Serialize, Deserialize)]
struct RawD1AnchorRecordWire {
    anchor_id: i64,
    #[serde(default)]
    parent_anchor_id: Option<i64>,
    #[serde(default)]
    run_id: String,
    #[serde(default)]
    task_id: String,
    arm: String,
    #[serde(default)]
    habitat: String,
    #[serde(default)]
    actor_id: String,
    #[serde(default)]
    role_stance: String,
    #[serde(default)]
    turn_seq: i64,
    #[serde(default)]
    anchor_kind: String,
    #[serde(default)]
    tok_idx: i64,
    #[serde(default)]
    channel: String,
    #[serde(default)]
    exit_code: Option<i32>,
    #[serde(default)]
    mutated: Option<bool>,
    #[serde(default)]
    bounced: bool,
    #[serde(default)]
    kv_tokens: i64,
    #[serde(default)]
    orient_entropy_nats: Option<f32>,
    #[serde(default)]
    opcode_margin_logits: Option<f32>,
    #[serde(default)]
    v41_whitened_max_lag4_cos: Option<f32>,
    #[serde(default)]
    h0_pass: Option<bool>,
    #[serde(default)]
    payload_preview: String,
    #[serde(default)]
    obs_preview: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    actor_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    route_score_domain: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    emitted_token_id: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    phenomenon_tag: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    repo_slug: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    trajectory_role: Option<String>,
}

/// Scalar `D1` (`anchors.parquet`) metadata row matching `ANCHORS_ARROW_SCHEMA` (`scripts/inkling_lab/bundle_io.py`),
/// carrying positive domain types (`AnchorId`, `AnchorParent`, `D1ExperimentArm`, `D1AnchorKind`,
/// `ExoRoleStance`, `TokenOffset`, `ProcessExitState`, `WorkspaceMutationState`, `EpisodeH0Verdict`,
/// `RouteScoreDomain`, `TokenId`, `RepoSlug`, `TrajectoryRole`) in exact `1:1` bijection with Parquet columns.
#[derive(Debug, Clone, PartialEq)]
pub struct D1AnchorRecord {
    pub anchor_id: AnchorId,
    pub parent_anchor_id: AnchorParent,
    pub run_id: String,
    pub task_id: String,
    pub arm: D1ExperimentArm,
    pub habitat: String,
    pub actor_id: String,
    pub role_stance: ExoRoleStance,
    pub turn_seq: u32,
    pub anchor_kind: D1AnchorKind,
    pub tok_idx: TokenOffset,
    pub channel: String,
    pub process_exit: ProcessExitState,
    pub tree_mutation: WorkspaceMutationState,
    pub episode_verdict: EpisodeH0Verdict,
    pub bounced: bool,
    pub kv_tokens: u32,
    pub orient_entropy_nats: Option<f32>,
    pub opcode_margin_logits: Option<f32>,
    pub v41_whitened_max_lag4_cos: Option<f32>,
    pub payload_preview: String,
    pub obs_preview: String,
    pub actor_path: Option<String>,
    pub route_score_domain: Option<RouteScoreDomain>,
    pub emitted_token_id: Option<TokenId>,
    pub phenomenon_tag: Option<String>,
    pub repo_slug: Option<RepoSlug>,
    pub trajectory_role: TrajectoryRole,
}

impl Default for D1AnchorRecord {
    fn default() -> Self {
        Self {
            anchor_id: AnchorId::new(0),
            parent_anchor_id: AnchorParent::Root,
            run_id: String::new(),
            task_id: String::new(),
            arm: D1ExperimentArm::Stock,
            habitat: String::new(),
            actor_id: String::new(),
            role_stance: ExoRoleStance::Implementer,
            turn_seq: 0,
            anchor_kind: D1AnchorKind::Hinge(ExoAnchorKind::TurnOpenThink),
            tok_idx: TokenOffset::new(0),
            channel: "content_text".to_string(),
            process_exit: ProcessExitState::NotSubprocess,
            tree_mutation: WorkspaceMutationState::Unknown,
            episode_verdict: EpisodeH0Verdict::Pending,
            bounced: false,
            kv_tokens: 0,
            orient_entropy_nats: None,
            opcode_margin_logits: None,
            v41_whitened_max_lag4_cos: None,
            payload_preview: String::new(),
            obs_preview: String::new(),
            actor_path: None,
            route_score_domain: None,
            emitted_token_id: None,
            phenomenon_tag: None,
            repo_slug: None,
            trajectory_role: TrajectoryRole::PrimaryEpisode,
        }
    }
}

impl Serialize for D1AnchorRecord {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let wire = RawD1AnchorRecordWire {
            anchor_id: self.anchor_id.as_i64(),
            parent_anchor_id: self.parent_anchor_id.to_optional_i64(),
            run_id: self.run_id.clone(),
            task_id: self.task_id.clone(),
            arm: self.arm.as_str().to_string(),
            habitat: self.habitat.clone(),
            actor_id: self.actor_id.clone(),
            role_stance: self.role_stance.as_str().to_string(),
            turn_seq: i64::from(self.turn_seq),
            anchor_kind: self.anchor_kind.as_str().to_string(),
            tok_idx: i64::from(self.tok_idx.get()),
            channel: self.channel.clone(),
            exit_code: self.exit_code(),
            mutated: self.mutated(),
            bounced: self.bounced,
            kv_tokens: i64::from(self.kv_tokens),
            orient_entropy_nats: self.orient_entropy_nats,
            opcode_margin_logits: self.opcode_margin_logits,
            v41_whitened_max_lag4_cos: self.v41_whitened_max_lag4_cos,
            h0_pass: self.effective_h0_pass(),
            payload_preview: self.payload_preview.clone(),
            obs_preview: self.obs_preview.clone(),
            actor_path: self.actor_path.clone(),
            route_score_domain: self
                .route_score_domain
                .as_ref()
                .map(|d| serde_json::Value::String(d.to_wire_string())),
            emitted_token_id: self.emitted_token_id.map(|t| i64::from(t.get())),
            phenomenon_tag: self.phenomenon_tag.clone(),
            repo_slug: self.repo_slug.as_ref().map(|r| r.as_str().to_string()),
            trajectory_role: Some(self.trajectory_role.to_wire_string()),
        };
        wire.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for D1AnchorRecord {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = RawD1AnchorRecordWire::deserialize(deserializer)?;
        let anchor_id = AnchorId::try_from(raw.anchor_id).map_err(serde::de::Error::custom)?;
        let parent_anchor_id =
            AnchorParent::from_optional_i64(raw.parent_anchor_id).map_err(serde::de::Error::custom)?;
        let arm = raw
            .arm
            .parse::<D1ExperimentArm>()
            .map_err(serde::de::Error::custom)?;
        let role_stance = if raw.role_stance.trim().is_empty() {
            ExoRoleStance::Implementer
        } else {
            ExoRoleStance::parse_flexible(&raw.role_stance).ok_or_else(|| {
                serde::de::Error::custom(format!("invalid role_stance {:?}", raw.role_stance))
            })?
        };
        let turn_seq = u32::try_from(raw.turn_seq).map_err(|_| {
            serde::de::Error::custom(format!("turn_seq must be >= 0, got {}", raw.turn_seq))
        })?;
        let anchor_kind = if raw.anchor_kind.trim().is_empty() {
            D1AnchorKind::Hinge(ExoAnchorKind::TurnOpenThink)
        } else {
            raw.anchor_kind
                .parse::<D1AnchorKind>()
                .map_err(serde::de::Error::custom)?
        };
        let tok_idx = TokenOffset::try_from(raw.tok_idx).map_err(serde::de::Error::custom)?;
        let kv_tokens = u32::try_from(raw.kv_tokens).map_err(|_| {
            serde::de::Error::custom(format!("kv_tokens must be >= 0, got {}", raw.kv_tokens))
        })?;
        for (fname, val) in [
            ("orient_entropy_nats", raw.orient_entropy_nats),
            ("opcode_margin_logits", raw.opcode_margin_logits),
            ("v41_whitened_max_lag4_cos", raw.v41_whitened_max_lag4_cos),
        ] {
            if let Some(v) = val {
                if !v.is_finite() {
                    return Err(serde::de::Error::custom(format!(
                        "non-finite {fname}={v} in D1AnchorRecord"
                    )));
                }
            }
        }
        let route_score_domain = match raw.route_score_domain {
            None | Some(serde_json::Value::Null) => None,
            Some(serde_json::Value::String(s)) if s.trim().is_empty() => None,
            Some(val) => Some(
                serde_json::from_value::<RouteScoreDomain>(val)
                    .map_err(serde::de::Error::custom)?,
            ),
        };
        let emitted_token_id = match raw.emitted_token_id {
            Some(tid) => {
                let u = u32::try_from(tid).map_err(|_| {
                    serde::de::Error::custom(format!("invalid emitted_token_id {tid}"))
                })?;
                Some(TokenId::new(u))
            }
            None => None,
        };
        let repo_slug = match raw.repo_slug.filter(|s| !s.trim().is_empty()) {
            Some(rs) => Some(RepoSlug::try_new(rs).map_err(serde::de::Error::custom)?),
            None => None,
        };
        let trajectory_role = match raw.trajectory_role.filter(|s| !s.trim().is_empty()) {
            Some(tr) => tr
                .parse::<TrajectoryRole>()
                .map_err(serde::de::Error::custom)?,
            None => TrajectoryRole::PrimaryEpisode,
        };
        Ok(Self {
            anchor_id,
            parent_anchor_id,
            run_id: raw.run_id,
            task_id: raw.task_id,
            arm,
            habitat: raw.habitat,
            actor_id: raw.actor_id,
            role_stance,
            turn_seq,
            anchor_kind,
            tok_idx,
            channel: if raw.channel.is_empty() {
                "content_text".to_string()
            } else {
                raw.channel
            },
            process_exit: ProcessExitState::from_optional_i32(raw.exit_code),
            tree_mutation: WorkspaceMutationState::from_optional_bool(raw.mutated),
            episode_verdict: EpisodeH0Verdict::from_optional_bool(raw.h0_pass),
            bounced: raw.bounced,
            kv_tokens,
            orient_entropy_nats: raw.orient_entropy_nats,
            opcode_margin_logits: raw.opcode_margin_logits,
            v41_whitened_max_lag4_cos: raw.v41_whitened_max_lag4_cos,
            payload_preview: raw.payload_preview,
            obs_preview: raw.obs_preview,
            actor_path: raw.actor_path.filter(|s| !s.is_empty()),
            route_score_domain,
            emitted_token_id,
            phenomenon_tag: raw.phenomenon_tag.filter(|s| !s.is_empty()),
            repo_slug,
            trajectory_role,
        })
    }
}

impl D1AnchorRecord {
    /// Subprocess exit code (`None` when [`ProcessExitState::NotSubprocess`], such as `Edit`/`Read`).
    #[inline]
    #[must_use]
    pub const fn exit_code(&self) -> Option<i32> {
        self.process_exit.to_optional_i32()
    }

    /// Tracked workspace mutation flag (`None` when [`WorkspaceMutationState::Unknown`]).
    #[inline]
    #[must_use]
    pub const fn mutated(&self) -> Option<bool> {
        self.tree_mutation.to_optional_bool()
    }

    /// Episode-level `H = 0` pass/fail verdict (`None` when [`EpisodeH0Verdict::Pending`]).
    #[inline]
    #[must_use]
    pub const fn effective_h0_pass(&self) -> Option<bool> {
        self.episode_verdict.to_optional_bool()
    }

    /// Update [`Self::episode_verdict`] from an optional boolean (`None` -> `Pending`).
    #[inline]
    pub fn set_h0_pass(&mut self, verdict: Option<bool>) {
        self.episode_verdict = EpisodeH0Verdict::from_optional_bool(verdict);
    }

    /// Map `(turn_seq, kv_tokens)` into the 4-bucket [`IsaDepthBucket`] (`>= 8,192` -> `BeyondLogScaleFloor`).
    #[must_use]
    pub fn depth_bucket(&self) -> IsaDepthBucket {
        let turn_1based = (self.turn_seq as usize) + 1;
        let kv = self.kv_tokens as usize;
        IsaDepthBucket::from_turn_and_kv_tokens(turn_1based, kv)
    }

    #[must_use]
    pub fn parsed_channel(&self) -> Option<ExoChannel> {
        let trimmed = self.channel.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case("content_text")
            || trimmed.eq_ignore_ascii_case("invoke_tool_json")
        {
            return None;
        }
        ExoChannel::parse_flexible(trimmed)
    }

    #[must_use]
    pub const fn parsed_role_stance(&self) -> Option<ExoRoleStance> {
        Some(self.role_stance)
    }

    /// Canonical upstream [`RepoSlug`] for Leave-Repo-Out cross-validation (`M-2`), preferring
    /// explicit manifest `repo_slug` and falling back to [`RepoSlug::infer_from_task_id`] so
    /// hyphenated `DeepSWE` task IDs (`bandit-*`, `happy-dom-*`, `obsidian-linter-*`) group by repository.
    #[must_use]
    pub fn resolved_repo_slug(&self) -> RepoSlug {
        self.repo_slug
            .clone()
            .unwrap_or_else(|| RepoSlug::infer_from_task_id(&self.task_id))
    }
}

/// Map a `0..48` `Inkling-2-Mini` [`VisitStepIndex`] into a compilable `(LoopSiteCoord, FullStackSiteDisposition)`,
/// delegating loop unrolling strictly to [`RecurrentLoopTopology::INKLING_2_MINI_3PASS`] so physical
/// `LayerIndex` values (`0..24`) can never silently alias as `VisitStepIndex`.
pub fn d1_visit_step_to_site_and_disposition(
    visit_step: VisitStepIndex,
) -> Result<(LoopSiteCoord, FullStackSiteDisposition), InklingCompilerError> {
    let site = RecurrentLoopTopology::INKLING_2_MINI_3PASS
        .step_to_site(visit_step)
        .ok_or_else(|| InklingCompilerError::InvalidSpec {
            context: "d1_visit_step_to_site_and_disposition",
            reason: format!(
                "visit_step={} is outside 0..48 INKLING_2_MINI_3PASS bounds",
                visit_step.get()
            ),
        })?;
    let layer = site.layer.get();
    if layer == 22 || layer == 23 {
        return Ok((site, FullStackSiteDisposition::Coda));
    }
    if (10..=17).contains(&layer) {
        let regime = if site.visit.get() == 2 {
            CorePassRegime::ReadoutP3
        } else {
            CorePassRegime::TelegraphP12
        };
        return Ok((site, FullStackSiteDisposition::Core(regime)));
    }
    Err(InklingCompilerError::InvalidSpec {
        context: "d1_visit_step_to_site_and_disposition",
        reason: format!(
            "visit_step={} maps to site {site}; full-stack obligations require Core L10..=17 or Coda L22..=23 (steps 46..=47)",
            visit_step.get()
        ),
    })
}

/// Options controlling [`compile_inkling_from_d1_bundle`].
#[derive(Debug, Clone, PartialEq)]
pub struct D1BundleCompileOptions {
    pub target_bank: CartridgeBank,
    pub target_visit_step: Option<usize>,
    pub dynamic_outlier_k: usize,
    pub target_logit_delta: f64,
    pub conformal_alpha: f64,
    pub compile_vocab_isa: bool,
    pub compile_role_obligations: bool,
    pub post_conv_calibrated: bool,
    pub allow_unverified_gate1: bool,
    pub capture_sha256: Option<String>,
}

impl Default for D1BundleCompileOptions {
    fn default() -> Self {
        Self {
            target_bank: CartridgeBank::OrientTrunk,
            target_visit_step: None,
            dynamic_outlier_k: 12,
            target_logit_delta: 0.5,
            conformal_alpha: DEFAULT_CONFORMAL_ALPHA,
            compile_vocab_isa: true,
            compile_role_obligations: false,
            post_conv_calibrated: true,
            allow_unverified_gate1: false,
            capture_sha256: None,
        }
    }
}

/// Provenance certificate distinguishing measured per-anchor `h_final` + `final_input` Coda
/// readouts from uncertified site-local analytical estimates (`B10`, `B13.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum D1ReadoutCertificate {
    MeasuredFinalReader {
        pos_h_final_count: usize,
        neg_h_final_count: usize,
        mean_final_input_alpha: f64,
        min_final_input_alpha: f64,
    },
    AnalyticalSiteEstimate {
        reason: String,
    },
    SiteResidualNoSkeleton,
}

impl D1ReadoutCertificate {
    #[must_use]
    pub const fn is_measured_final_reader(&self) -> bool {
        matches!(self, Self::MeasuredFinalReader { .. })
    }
}

/// Output of [`compile_inkling_from_d1_bundle`], carrying the compiled `WireSiteCartridgeManifestJson`
/// and all verification receipts (`ChannelSeparabilityReport`, `VocabIsaLgoCvReport`, Leave-Repo-Out
/// conformal CV with `conformal_passed_count` / `conformal_failed_count`, emitted-slot checks,
/// `D1ReadoutCertificate`, and `< 0.2s` CPU skeleton simulation).
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledD1BundleOutput {
    pub manifest: WireSiteCartridgeManifestJson,
    pub slot_bundles: BTreeMap<String, CompiledInklingSlotBundle>,
    pub channel_separability: Option<ChannelSeparabilityReport>,
    pub vocab_isa_lgo_cv: Option<VocabIsaLgoCvReport>,
    pub conformal_reports: BTreeMap<String, ConformalRepoCvReport>,
    pub conformal_passed_count: usize,
    pub conformal_failed_count: usize,
    pub deployed_slots_passed_count: usize,
    pub deployed_slots_failed_count: usize,
    pub readout_certificate: D1ReadoutCertificate,
    pub gate1_certified: bool,
    pub skeleton_simulation: Option<SkeletonSimulationReport>,
    pub k_div_pairs_distilled: usize,
}

fn resolve_anchor_h_final_row(
    states: &HydratedLabStatesBundle,
    anchor_id: usize,
) -> Result<&[f64], InklingCompilerError> {
    states
        .h_final_row(anchor_id)?
        .ok_or_else(|| InklingCompilerError::InvalidSpec {
            context: "resolve_anchor_h_final_row",
            reason: format!(
                "Gate-1 certified compile requires measured h_final, but anchor_id={anchor_id} lacks measured h_final (h_final_present=false); refusing to substitute Visit-47 or site-local residual (pass --allow-unverified-gate1 only for uncertified smoke exploration)"
            ),
        })
}

fn resolve_anchor_final_input_alpha47(
    states: &HydratedLabStatesBundle,
    anchor_id: usize,
) -> Result<f64, InklingCompilerError> {
    let row = states
        .final_input_alpha_row(anchor_id)?
        .ok_or_else(|| InklingCompilerError::InvalidSpec {
            context: "resolve_anchor_final_input_alpha47",
            reason: format!(
                "Gate-1 certified compile requires measured per-anchor final_input_alpha, but anchor_id={anchor_id} lacks measured final_input_alpha (final_input_alpha_present=false; pass --allow-unverified-gate1 only for uncertified smoke exploration)"
            ),
        })?;
    let alpha_fin = row.last().copied().unwrap_or(0.0);
    if !alpha_fin.is_finite() || alpha_fin <= 0.0 || alpha_fin > 1.0 + 1e-4 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "resolve_anchor_final_input_alpha47",
            reason: format!(
                "anchor_id={anchor_id} has invalid measured final_input_alpha={alpha_fin} (expected finite in (0, 1])"
            ),
        });
    }
    Ok(alpha_fin.min(1.0))
}

#[allow(clippy::too_many_arguments)]
fn compute_d1_obligation_readout_w_down(
    site: LoopSiteCoord,
    pos_ids: &[usize],
    neg_ids: &[usize],
    states: &HydratedLabStatesBundle,
    site_slot: usize,
    skeleton: Option<&HydratedInklingSkeleton>,
    x_pos_for_outliers: Option<&StateMatrix>,
    dynamic_outlier_k: usize,
    target_logit_delta: f64,
    post_conv_calibrated: bool,
    allow_analytical_estimate: bool,
) -> Result<(Vec<f64>, D1ReadoutCertificate), InklingCompilerError> {
    let d = states.hidden_size;
    let owned_cal_mat = if x_pos_for_outliers.is_none() {
        let mut cal_rows = Vec::with_capacity((pos_ids.len() + neg_ids.len()) * d);
        for &aid in pos_ids.iter().chain(neg_ids.iter()) {
            cal_rows.extend_from_slice(states.mlp_in_row(aid, site_slot)?);
        }
        Some(StateMatrix::try_new(
            "d1_cal_states",
            pos_ids.len() + neg_ids.len(),
            d,
            cal_rows,
        )?)
    } else {
        None
    };
    let cal_mat = x_pos_for_outliers.unwrap_or_else(|| owned_cal_mat.as_ref().expect("built"));
    let k_eff = dynamic_outlier_k.clamp(1, d);
    let mut outlier_coords = merge_outlier_coords_with_empirical(cal_mat, k_eff)?;

    let mut v_pos_mean = vec![0.0_f64; d];
    let mut v_neg_mean = vec![0.0_f64; d];
    for &aid in pos_ids {
        let rp = states.resid_post_row(aid, site_slot)?;
        for j in 0..d {
            v_pos_mean[j] += rp[j] / (pos_ids.len() as f64);
        }
    }
    for &aid in neg_ids {
        let rn = states.resid_post_row(aid, site_slot)?;
        for j in 0..d {
            v_neg_mean[j] += rn[j] / (neg_ids.len() as f64);
        }
    }

    if let Some(skel) = skeleton {
        let layer_idx = site.layer.get();
        let sconv = skel.post_mlp_sconv.get(&layer_idx).ok_or_else(|| {
            InklingCompilerError::InvalidSpec {
                context: "compile_inkling_from_d1_bundle::post_mlp_sconv",
                reason: format!("skeleton missing post_mlp_sconv for layer {layer_idx}"),
            }
        })?;

        let mut measured_err: Option<InklingCompilerError> = None;
        let mut h_fin_pos = vec![0.0_f64; d];
        let mut h_fin_neg = vec![0.0_f64; d];
        let mut alpha_sum = 0.0_f64;
        let mut alpha_min = f64::INFINITY;

        for &aid in pos_ids {
            match (
                resolve_anchor_h_final_row(states, aid),
                resolve_anchor_final_input_alpha47(states, aid),
            ) {
                (Ok(hf), Ok(a_fin)) => {
                    for j in 0..d {
                        h_fin_pos[j] += hf[j] / (pos_ids.len() as f64);
                    }
                    alpha_sum += a_fin;
                    alpha_min = alpha_min.min(a_fin);
                }
                (Err(e), _) | (_, Err(e)) => {
                    measured_err = Some(e);
                    break;
                }
            }
        }
        if measured_err.is_none() {
            for &aid in neg_ids {
                match (
                    resolve_anchor_h_final_row(states, aid),
                    resolve_anchor_final_input_alpha47(states, aid),
                ) {
                    (Ok(hf), Ok(a_fin)) => {
                        for j in 0..d {
                            h_fin_neg[j] += hf[j] / (neg_ids.len() as f64);
                        }
                        alpha_min = alpha_min.min(a_fin);
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        measured_err = Some(e);
                        break;
                    }
                }
            }
        }

        if let Some(err) = measured_err {
            if !allow_analytical_estimate {
                return Err(err);
            }
            // Explicit uncertified analytical site-local contrast projected into `ker(Q_causal) ∩ ker(outliers)`
            // (never flooring 0.10 / 0.5 as a measured Coda readout!).
            let causal_q =
                collect_causal_downstream_queries(&skel.reader_query_bank, site, false)?;
            if !post_conv_calibrated {
                for c in sconv.near_singular_coords(MIN_STATIC_SCONV_CURSOR_GAIN) {
                    if !outlier_coords.contains(&c) {
                        outlier_coords.push(c);
                    }
                }
            }
            let prot_rows: Vec<Vec<f64>> = causal_q.map_or_else(Vec::new, |qm| {
                (0..qm.nrows()).map(|r| qm.row(r).to_vec()).collect()
            });
            let raw_diff: Vec<f64> = v_pos_mean
                .iter()
                .zip(&v_neg_mean)
                .map(|(a, b)| a - b)
                .collect();
            let mut proj =
                project_orthogonal_two_pass(&raw_diff, &prot_rows, &outlier_coords, 1e-12)?;
            let nrm = l2_norm(&proj);
            if nrm <= 1e-12 {
                return Err(InklingCompilerError::DegenerateReadout {
                    context: "compile_inkling_from_d1_bundle::analytical_site_estimate",
                    reason: format!(
                        "zero site-local residual contrast after causal-query and outlier projection at site {site}"
                    ),
                });
            }
            let scale = target_logit_delta / (nrm * (d as f64).sqrt().max(1.0));
            for x in &mut proj {
                *x *= scale;
            }
            if !post_conv_calibrated {
                for (i, val) in proj.iter_mut().enumerate() {
                    let g = sconv.cursor_gain_at(i);
                    if g.abs() < MIN_STATIC_SCONV_CURSOR_GAIN {
                        *val = 0.0;
                    } else {
                        *val /= g;
                    }
                }
            }
            for &c in &outlier_coords {
                if c < d {
                    proj[c] = 0.0;
                }
            }
            return Ok((
                proj,
                D1ReadoutCertificate::AnalyticalSiteEstimate {
                    reason: err.to_string(),
                },
            ));
        }

        let alpha_fin = alpha_sum / (pos_ids.len() as f64);
        let cert = D1ReadoutCertificate::MeasuredFinalReader {
            pos_h_final_count: pos_ids.len(),
            neg_h_final_count: neg_ids.len(),
            mean_final_input_alpha: alpha_fin,
            min_final_input_alpha: alpha_min,
        };

        let norm_w = &skel.final_norm_weight;
        let y_pos = weighted_rms_norm(&h_fin_pos, norm_w, INKLING_RMS_EPS)?;
        let y_neg = weighted_rms_norm(&h_fin_neg, norm_w, INKLING_RMS_EPS)?;
        let diff: Vec<f64> = y_pos
            .iter()
            .zip(&y_neg)
            .map(|(&yp, &yn)| yp - yn)
            .collect();
        if l2_norm(&diff) <= 1e-12 {
            return Err(InklingCompilerError::DegenerateReadout {
                context: "compile_inkling_from_d1_bundle::readout",
                reason: format!("zero positive/negative h_final contrast at site {site}"),
            });
        }
        let u_pos = project_unembed_to_unit_sphere(&diff)?;
        let u_neg_vec: Vec<f64> = u_pos.iter().map(|&v| -v).collect();
        let u_negs = StateMatrix::try_new("d1_u_negs", 1, d, u_neg_vec)?;
        let raw_pos = dot_f64(&y_pos, &u_pos);
        let raw_neg = -raw_pos;

        if !post_conv_calibrated {
            let target = compute_causal_site_readout_target(
                site,
                &skel.reader_query_bank,
                cal_mat,
                k_eff,
                &v_pos_mean,
                &h_fin_pos,
                alpha_fin,
                norm_w,
                &u_pos,
                &u_negs,
                raw_pos,
                &[raw_neg],
                sconv,
                target_logit_delta,
            )?;
            return Ok((target.w_down, cert));
        }

        let causal_q = collect_causal_downstream_queries(&skel.reader_query_bank, site, false)?;
        for c in sconv.near_singular_coords(MIN_STATIC_SCONV_CURSOR_GAIN) {
            if !outlier_coords.contains(&c) {
                outlier_coords.push(c);
            }
        }
        let coda_opts = CodaReadoutOptions {
            target_logit_delta,
            outlier_coords,
            precompensate_sconv: false,
            ..CodaReadoutOptions::default()
        };
        let target = compute_coda_l23_readout_target(
            &v_pos_mean,
            &h_fin_pos,
            alpha_fin,
            norm_w,
            &u_pos,
            &u_negs,
            raw_pos,
            &[raw_neg],
            sconv,
            causal_q.as_ref(),
            &coda_opts,
        )?;
        Ok((target.w_down, cert))
    } else {
        if !allow_analytical_estimate {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_inkling_from_d1_bundle::missing_skeleton",
                reason: "certified Gate-1 D1 compilation requires HydratedInklingSkeleton and measured h_final + final_input_alpha; pass --allow-unverified-gate1 only for smoke tests".to_string(),
            });
        }
        let mut raw_diff: Vec<f64> = v_pos_mean
            .iter()
            .zip(&v_neg_mean)
            .map(|(a, b)| a - b)
            .collect();
        for &c in &outlier_coords {
            if c < d {
                raw_diff[c] = 0.0;
            }
        }
        let nrm = l2_norm(&raw_diff);
        if nrm <= 1e-12 {
            return Err(InklingCompilerError::DegenerateReadout {
                context: "compile_inkling_from_d1_bundle::fallback_readout",
                reason: format!("zero residual contrast after outlier guard at site {site}"),
            });
        }
        let scale = target_logit_delta / (nrm * (d as f64).sqrt().max(1.0));
        Ok((
            raw_diff.into_iter().map(|v| v * scale).collect(),
            D1ReadoutCertificate::SiteResidualNoSkeleton,
        ))
    }
}

const fn is_pre_decision_anchor_kind(kind: D1AnchorKind) -> bool {
    matches!(
        kind,
        D1AnchorKind::KDivPreCursor
            | D1AnchorKind::OpcodeCursor
            | D1AnchorKind::Hinge(
                ExoAnchorKind::TurnOpenThink
                    | ExoAnchorKind::CotMidRealization
                    | ExoAnchorKind::CotEndHandoff
            )
    )
}

fn resolve_measured_anchor_token_id(a: &D1AnchorRecord) -> Option<u32> {
    a.emitted_token_id
        .map(TokenId::get)
        .or_else(|| a.parsed_channel().map(ExoChannel::token_id))
}

const fn k_div_kind_sort_rank(kind: D1AnchorKind) -> u8 {
    match kind {
        D1AnchorKind::KDivPreCursor => 0,
        D1AnchorKind::Hinge(_) | D1AnchorKind::OpcodeCursor => 1,
        D1AnchorKind::KDiv => 2,
    }
}

fn extract_counterfactual_pairs_from_d1(
    anchors: &[D1AnchorRecord],
    repo_ids_by_anchor: &[usize],
    states: &HydratedLabStatesBundle,
    site_slot: usize,
) -> Result<Vec<CounterfactualSiblingPair>, InklingCompilerError> {
    let d = states.hidden_size;
    let mut anchor_idx_by_id: BTreeMap<AnchorId, usize> = BTreeMap::new();
    for (idx, a) in anchors.iter().enumerate() {
        anchor_idx_by_id.insert(a.anchor_id, idx);
    }

    let mut chains_by_key: BTreeMap<EpisodeLineageKey, Vec<usize>> = BTreeMap::new();
    for (idx, a) in anchors.iter().enumerate() {
        if matches!(a.anchor_kind, D1AnchorKind::KDiv | D1AnchorKind::KDivPreCursor)
            && resolve_measured_anchor_token_id(a).is_none()
        {
            return Err(InklingCompilerError::InvalidSpec {
                context: "extract_counterfactual_pairs_from_d1::missing_emitted_token_id",
                reason: format!(
                    "{} anchor {} lacks measured emitted_token_id (synthetic token fabrication is forbidden)",
                    a.anchor_kind, a.anchor_id
                ),
            });
        }
        let mut root_idx = idx;
        for _ in 0..anchors.len() {
            let Some(par_id) = anchors[root_idx].parent_anchor_id.as_anchor_id() else {
                break;
            };
            let Some(&par_idx) = anchor_idx_by_id.get(&par_id) else {
                break;
            };
            if par_idx == root_idx
                || anchors[par_idx].run_id != a.run_id
                || anchors[par_idx].arm != a.arm
                || anchors[par_idx].task_id != a.task_id
                || anchors[par_idx].trajectory_role != a.trajectory_role
            {
                break;
            }
            root_idx = par_idx;
        }
        let key = EpisodeLineageKey {
            run_id: a.run_id.clone(),
            arm: a.arm,
            task_id: a.task_id.clone(),
            parent_anchor: anchors[root_idx].parent_anchor_id,
            role: a.trajectory_role,
        };
        chains_by_key.entry(key).or_default().push(idx);
    }
    for idxs in chains_by_key.values_mut() {
        idxs.sort_by_key(|&i| {
            (
                anchors[i].turn_seq,
                anchors[i].tok_idx,
                k_div_kind_sort_rank(anchors[i].anchor_kind),
                anchors[i].anchor_id,
            )
        });
    }

    let mut owner_chain_by_anchor_id: BTreeMap<AnchorId, EpisodeLineageKey> = BTreeMap::new();
    for (k, idxs) in &chains_by_key {
        for &i in idxs {
            owner_chain_by_anchor_id.insert(anchors[i].anchor_id, k.clone());
        }
    }

    let mut pass_chains = BTreeMap::new();
    let mut fail_chains = BTreeMap::new();
    for (k, idxs) in &chains_by_key {
        let any_true = idxs
            .iter()
            .any(|&i| anchors[i].effective_h0_pass() == Some(true));
        let any_false = idxs
            .iter()
            .any(|&i| anchors[i].effective_h0_pass() == Some(false));
        let chain_h0 = if any_true && !any_false {
            Some(true)
        } else if any_false && !any_true {
            Some(false)
        } else {
            anchors[idxs[0]].effective_h0_pass()
        };
        if chain_h0 == Some(true) {
            pass_chains.insert(k.clone(), idxs.clone());
        } else if chain_h0 == Some(false) {
            fail_chains.insert(k.clone(), idxs.clone());
        }
    }

    let mut linked_pairs: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
    let mut seen_pair_keys = BTreeSet::new();

    for (f_key, f_idxs) in &fail_chains {
        if let Some(par_aid) = f_key.parent_anchor.as_anchor_id() {
            let mut matched_co_siblings = false;
            for (p_key, p_idxs) in &pass_chains {
                if p_key.run_id == f_key.run_id
                    && p_key.arm == f_key.arm
                    && p_key.task_id == f_key.task_id
                    && p_key.parent_anchor == AnchorParent::ChildOf(par_aid)
                {
                    matched_co_siblings = true;
                    if seen_pair_keys.insert((p_key.clone(), f_key.clone())) {
                        linked_pairs.push((p_idxs.clone(), f_idxs.clone()));
                    }
                }
            }
            if !matched_co_siblings {
                if let Some(p_key) = owner_chain_by_anchor_id.get(&par_aid) {
                    if let Some(p_idxs) = pass_chains.get(p_key) {
                        if seen_pair_keys.insert((p_key.clone(), f_key.clone())) {
                            linked_pairs.push((p_idxs.clone(), f_idxs.clone()));
                        }
                    }
                }
            }
        } else if !f_key.role.is_primary_episode() && !f_idxs.is_empty() {
            let f_turn = anchors[f_idxs[0]].turn_seq;
            for (p_key, p_idxs) in &pass_chains {
                if !p_idxs.is_empty()
                    && p_key.run_id == f_key.run_id
                    && p_key.arm == f_key.arm
                    && p_key.task_id == f_key.task_id
                    && p_key.parent_anchor == AnchorParent::Root
                    && !p_key.role.is_primary_episode()
                    && anchors[p_idxs[0]].turn_seq == f_turn
                    && seen_pair_keys.insert((p_key.clone(), f_key.clone()))
                {
                    linked_pairs.push((p_idxs.clone(), f_idxs.clone()));
                }
            }
        }
    }
    for (p_key, p_idxs) in &pass_chains {
        if let Some(par_aid) = p_key.parent_anchor.as_anchor_id() {
            let has_co_sibling_fail = fail_chains.keys().any(|f_key| {
                f_key.run_id == p_key.run_id
                    && f_key.arm == p_key.arm
                    && f_key.task_id == p_key.task_id
                    && f_key.parent_anchor == AnchorParent::ChildOf(par_aid)
            });
            if !has_co_sibling_fail {
                if let Some(f_key) = owner_chain_by_anchor_id.get(&par_aid) {
                    if let Some(f_idxs) = fail_chains.get(f_key) {
                        if seen_pair_keys.insert((p_key.clone(), f_key.clone())) {
                            linked_pairs.push((p_idxs.clone(), f_idxs.clone()));
                        }
                    }
                }
            }
        }
    }

    let mut pairs = Vec::with_capacity(linked_pairs.len());
    for (raw_p_idxs, raw_f_idxs) in linked_pairs {
        if raw_p_idxs.is_empty() || raw_f_idxs.is_empty() {
            continue;
        }
        // Strip any cloned `KDivPreCursor` row whose hidden vector equals a `KDiv` row in the same chain:
        let dedup_pre_cursor = |chain: &[usize]| -> Result<Vec<usize>, InklingCompilerError> {
            let kdiv_rows: Vec<&[f64]> = chain
                .iter()
                .filter(|&&idx| anchors[idx].anchor_kind == D1AnchorKind::KDiv)
                .map(|&idx| states.mlp_in_row(anchors[idx].anchor_id.get() as usize, site_slot))
                .collect::<Result<_, _>>()?;
            let mut filtered = Vec::with_capacity(chain.len());
            for &idx in chain {
                if anchors[idx].anchor_kind == D1AnchorKind::KDivPreCursor && !kdiv_rows.is_empty()
                {
                    let v = states.mlp_in_row(anchors[idx].anchor_id.get() as usize, site_slot)?;
                    let is_dup = kdiv_rows.iter().any(|kv| {
                        kv.len() == v.len()
                            && kv.iter().zip(v).all(|(a, b)| (a - b).abs() <= 1e-6)
                    });
                    if is_dup {
                        continue;
                    }
                }
                filtered.push(idx);
            }
            Ok(filtered)
        };
        let mut p_idxs = dedup_pre_cursor(&raw_p_idxs)?;
        let mut f_idxs = dedup_pre_cursor(&raw_f_idxs)?;
        let p_has_pre = p_idxs
            .iter()
            .any(|&i| anchors[i].anchor_kind == D1AnchorKind::KDivPreCursor);
        let f_has_pre = f_idxs
            .iter()
            .any(|&i| anchors[i].anchor_kind == D1AnchorKind::KDivPreCursor);
        if p_has_pre != f_has_pre {
            p_idxs.retain(|&i| anchors[i].anchor_kind != D1AnchorKind::KDivPreCursor);
            f_idxs.retain(|&i| anchors[i].anchor_kind != D1AnchorKind::KDivPreCursor);
        }
        // If pairing a single-row `KDiv` sibling against a multi-anchor parent chain (e.g. `[TurnOpenThink, KDiv]`),
        // align single-row chains on their terminal `KDiv` / decision hinge when lengths differ at 1:
        if p_idxs.len() == 1 && f_idxs.len() > 1 && !f_has_pre {
            if let Some(&last_f) = f_idxs
                .iter()
                .rfind(|&&i| anchors[i].anchor_kind == D1AnchorKind::KDiv)
                .or_else(|| f_idxs.last())
            {
                f_idxs = vec![last_f];
            }
        } else if f_idxs.len() == 1 && p_idxs.len() > 1 && !p_has_pre {
            if let Some(&last_p) = p_idxs
                .iter()
                .rfind(|&&i| anchors[i].anchor_kind == D1AnchorKind::KDiv)
                .or_else(|| p_idxs.last())
            {
                p_idxs = vec![last_p];
            }
        }
        if p_idxs.is_empty() || f_idxs.is_empty() {
            continue;
        }
        let Some(tokens_pass): Option<Vec<u32>> = p_idxs
            .iter()
            .map(|&pi| resolve_measured_anchor_token_id(&anchors[pi]))
            .collect()
        else {
            continue;
        };
        let Some(tokens_fail): Option<Vec<u32>> = f_idxs
            .iter()
            .map(|&fi| resolve_measured_anchor_token_id(&anchors[fi]))
            .collect()
        else {
            continue;
        };

        let Some(k_div) = first_token_divergence(&tokens_pass, &tokens_fail) else {
            continue;
        };
        if k_div >= tokens_pass.len() || k_div >= tokens_fail.len() {
            continue;
        }

        let mut sp_data = Vec::with_capacity(p_idxs.len() * d);
        for &pi in &p_idxs {
            sp_data.extend_from_slice(
                states.mlp_in_row(anchors[pi].anchor_id.get() as usize, site_slot)?,
            );
        }
        let mut sf_data = Vec::with_capacity(f_idxs.len() * d);
        for &fi in &f_idxs {
            sf_data.extend_from_slice(
                states.mlp_in_row(anchors[fi].anchor_id.get() as usize, site_slot)?,
            );
        }
        let states_pass = StateMatrix::try_new("d1_pair_pass", p_idxs.len(), d, sp_data)?;
        let states_fail = StateMatrix::try_new("d1_pair_fail", f_idxs.len(), d, sf_data)?;
        let repo_group_id = repo_ids_by_anchor[p_idxs[0]];
        pairs.push(CounterfactualSiblingPair {
            tokens_pass,
            tokens_fail,
            states_pass,
            states_fail,
            repo_group_id,
        });
    }
    Ok(pairs)
}

fn can_run_leave_repo_out_cv(
    pos_repos: &[usize],
    neg_repos: &[usize],
    bg_repos: &[usize],
) -> bool {
    let mut all: Vec<usize> = pos_repos
        .iter()
        .chain(neg_repos.iter())
        .chain(bg_repos.iter())
        .copied()
        .collect();
    all.sort_unstable();
    all.dedup();
    if all.len() < 2 {
        return false;
    }
    all.iter().all(|&r| {
        pos_repos.iter().any(|&p| p != r)
            && neg_repos.iter().any(|&n| n != r)
            && bg_repos.iter().any(|&b| b != r)
    })
}

/// Compile a full-stack `Inkling-2-Mini` `WireSiteCartridgeManifestJson` directly from a `D1`
/// capture bundle (`anchors.parquet` metadata + mmap `HydratedLabStatesBundle` + optional `HydratedInklingSkeleton`):
/// - Wires `probe_h_final_channel_separability` + `compile_exo_isa_vocab_patches_multidepth` + `evaluate_exo_isa_unembed_lgo_cv` over sparse `VocabRowSource`.
/// - Wires `compute_causal_site_readout_target` / `compute_coda_l23_readout_target` (`dynamic_outlier_k = 12`).
/// - Wires `distill_counterfactual_siblings_at_k_div` + `tier2_from_counterfactual_pairs` over `EpisodeLineageKey` chains with real `emitted_token_id`s.
/// - Wires `compile_static_moe_router_row` (`&skeleton.routers`), fail-closed `evaluate_conformal_diode_repo_cv` (`pos ⊥ neg ⊥ bg`), and `simulate_surgery_against_skeleton`.
pub fn compile_inkling_from_d1_bundle(
    anchors: &[D1AnchorRecord],
    states: &HydratedLabStatesBundle,
    skeleton: Option<&HydratedInklingSkeleton>,
    options: &D1BundleCompileOptions,
) -> Result<CompiledD1BundleOutput, InklingCompilerError> {
    if anchors.len() < 2 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_inkling_from_d1_bundle",
            reason: format!(
                "D1 bundle requires at least 2 anchor rows for contrast calibration (found {})",
                anchors.len()
            ),
        });
    }
    if states.n_anchors != anchors.len() {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "compile_inkling_from_d1_bundle::anchor_count",
            expected: anchors.len(),
            actual: states.n_anchors,
        });
    }
    if matches!(options.target_bank, CartridgeBank::Base) {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_inkling_from_d1_bundle::target_bank",
            reason: "target_bank cannot be CartridgeBank::Base".to_string(),
        });
    }
    let d = states.hidden_size;
    if let Some(skel) = skeleton {
        if skel.config.hidden_size != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "compile_inkling_from_d1_bundle::skeleton_hidden_size",
                expected: d,
                actual: skel.config.hidden_size,
            });
        }
    }

    // Verify anchor_ids align 0..n_anchors or lookup by anchor_id cleanly:
    for a in anchors {
        if (a.anchor_id.get() as usize) >= states.n_anchors {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_inkling_from_d1_bundle::anchor_id",
                reason: format!("anchor_id={} >= n_anchors={}", a.anchor_id, states.n_anchors),
            });
        }
    }

    // 1. Deterministic Leave-Repo-Out group ID assignment from `RepoSlug`:
    let mut repo_key_to_id: BTreeMap<RepoSlug, usize> = BTreeMap::new();
    let mut repo_ids_by_idx = Vec::with_capacity(anchors.len());
    for a in anchors {
        let key = a.resolved_repo_slug();
        let next_id = repo_key_to_id.len();
        let gid = *repo_key_to_id.entry(key).or_insert(next_id);
        repo_ids_by_idx.push(gid);
    }

    // 2. Resolve target `visit_step` and `(site, disposition)`:
    let chosen_visit = match options.target_visit_step {
        Some(vs) => {
            if states.visit_slot(vs).is_none() {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "compile_inkling_from_d1_bundle::target_visit_step",
                    reason: format!(
                        "requested target_visit_step={vs} not present in bundle site_visits {:?}",
                        states.site_visits
                    ),
                });
            }
            VisitStepIndex::new(vs)
        }
        None => [47usize, 46, 41]
            .into_iter()
            .find(|&cand| states.visit_slot(cand).is_some())
            .map(VisitStepIndex::new)
            .or_else(|| {
                states
                    .site_visits
                    .iter()
                    .rev()
                    .copied()
                    .map(VisitStepIndex::new)
                    .find(|&vs| d1_visit_step_to_site_and_disposition(vs).is_ok())
            })
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "compile_inkling_from_d1_bundle::site_visits",
                reason: format!(
                    "bundle site_visits {:?} contains no compilable Core (L10..=17) or Coda (L22..=23) steps",
                    states.site_visits
                ),
            })?,
    };
    let site_slot = states
        .visit_slot(chosen_visit.get())
        .expect("chosen_visit verified present");
    let (site, disposition) = d1_visit_step_to_site_and_disposition(chosen_visit)?;

    // 3. Partition positive / negative / disjoint background anchors (`0` silent `bg = neg` in-fold aliasing!):
    let mut pos_idxs: Vec<usize> = (0..anchors.len())
        .filter(|&i| anchors[i].effective_h0_pass() == Some(true))
        .collect();
    let mut neg_idxs: Vec<usize> = (0..anchors.len())
        .filter(|&i| anchors[i].effective_h0_pass() == Some(false))
        .collect();
    let mut bg_idxs: Vec<usize> = (0..anchors.len())
        .filter(|&i| anchors[i].effective_h0_pass().is_none())
        .collect();

    if pos_idxs.is_empty() || neg_idxs.is_empty() {
        let all_unlabeled = anchors.iter().all(|a| a.effective_h0_pass().is_none());
        if all_unlabeled && matches!(options.target_bank, CartridgeBank::OrientTrunk) {
            pos_idxs.clear();
            neg_idxs.clear();
            bg_idxs.clear();
            for (i, a) in anchors.iter().enumerate() {
                if a.anchor_kind == D1AnchorKind::Hinge(ExoAnchorKind::CotEndHandoff) {
                    pos_idxs.push(i);
                } else {
                    neg_idxs.push(i);
                }
            }
        }
        if pos_idxs.is_empty() || neg_idxs.is_empty() {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_inkling_from_d1_bundle::contrast",
                reason: format!(
                    "lab-capture D1 bundle lacks positive/negative contrast (pos_anchors={}, neg_anchors={}); provide both h0_pass=true and h0_pass=false anchors",
                    pos_idxs.len(),
                    neg_idxs.len()
                ),
            });
        }
    }

    // When all rows carry `h0_pass` labels (`Pending` is empty), partition opener/pre-cursor anchors
    // (`TurnOpenThink` / `KDivPreCursor`) into disjoint `bg_idxs` whenever decision/divergence hinges
    // remain in both `pos_idxs` and `neg_idxs`, keeping `pos_idxs ∩ neg_idxs ∩ bg_idxs` strictly disjoint
    // and never admitting a `KDivPreCursor` row whose hidden vector equals any `pos_idxs` (or `neg_idxs`) vector.
    let vec_matches_any = |cand_idx: usize, ref_idxs: &[usize]| -> Result<bool, InklingCompilerError> {
        let cand_v = states.mlp_in_row(anchors[cand_idx].anchor_id.get() as usize, site_slot)?;
        for &ri in ref_idxs {
            let rv = states.mlp_in_row(anchors[ri].anchor_id.get() as usize, site_slot)?;
            if rv.len() == cand_v.len()
                && rv.iter().zip(cand_v).all(|(a, b)| (a - b).abs() <= 1e-6)
            {
                return Ok(true);
            }
        }
        Ok(false)
    };

    if bg_idxs.is_empty()
        && !matches!(
            options.target_bank,
            CartridgeBank::OrientTrunk | CartridgeBank::ExoPlan(_)
        )
    {
        let is_opener = |i: usize| {
            matches!(
                anchors[i].anchor_kind,
                D1AnchorKind::Hinge(ExoAnchorKind::TurnOpenThink) | D1AnchorKind::KDivPreCursor
            )
        };
        let pos_dec: Vec<usize> = pos_idxs.iter().copied().filter(|&i| !is_opener(i)).collect();
        let neg_dec: Vec<usize> = neg_idxs.iter().copied().filter(|&i| !is_opener(i)).collect();
        if !pos_dec.is_empty() && !neg_dec.is_empty() {
            let mut opener_bg = Vec::new();
            for (i, anchor) in anchors.iter().enumerate() {
                if !is_opener(i) {
                    continue;
                }
                if anchor.anchor_kind == D1AnchorKind::KDivPreCursor
                    && (vec_matches_any(i, &pos_dec)? || vec_matches_any(i, &neg_dec)?)
                {
                    continue;
                }
                opener_bg.push(i);
            }
            opener_bg.sort_unstable();
            pos_idxs = pos_dec;
            neg_idxs = neg_dec;
            if !opener_bg.is_empty() {
                bg_idxs = opener_bg;
            }
        }
    } else if !bg_idxs.is_empty() {
        let mut clean_bg = Vec::with_capacity(bg_idxs.len());
        for &bi in &bg_idxs {
            if anchors[bi].anchor_kind == D1AnchorKind::KDivPreCursor
                && (vec_matches_any(bi, &pos_idxs)? || vec_matches_any(bi, &neg_idxs)?)
            {
                continue;
            }
            clean_bg.push(bi);
        }
        bg_idxs = clean_bg;
    }

    let has_disjoint_bg = !bg_idxs.is_empty();
    if !has_disjoint_bg && !options.allow_unverified_gate1 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_inkling_from_d1_bundle::missing_disjoint_background",
            reason: "D1 bundle has 0 disjoint background anchors (aliasing x_bg = x_neg is forbidden for Gate-1 conformal calibration); include Pending/opener background rows or pass --allow-unverified-gate1 for smoke tests"
                .to_string(),
        });
    }
    let solver_bg_idxs: Vec<usize> = if has_disjoint_bg {
        bg_idxs.clone()
    } else {
        neg_idxs.clone()
    };

    let pos_aids: Vec<usize> = pos_idxs
        .iter()
        .map(|&i| anchors[i].anchor_id.get() as usize)
        .collect();
    let neg_aids: Vec<usize> = neg_idxs
        .iter()
        .map(|&i| anchors[i].anchor_id.get() as usize)
        .collect();
    let bg_aids: Vec<usize> = solver_bg_idxs
        .iter()
        .map(|&i| anchors[i].anchor_id.get() as usize)
        .collect();

    // 4. `h_final` channel separability probe + sparse multi-depth 15-token `vocab_patches`
    //    (consuming strictly measured `h_final` rows where `h_final_present == true`, `B10`):
    let mut h_pos_by_ch_rows: BTreeMap<ExoChannel, Vec<f64>> = BTreeMap::new();
    let mut h_pos_by_ch_cnt: BTreeMap<ExoChannel, usize> = BTreeMap::new();
    let mut depth_by_ch: BTreeMap<ExoChannel, Vec<IsaDepthBucket>> = BTreeMap::new();
    let mut groups_by_ch: BTreeMap<ExoChannel, Vec<usize>> = BTreeMap::new();
    let mut h_bg_final_rows: Vec<f64> = Vec::new();
    let mut h_bg_group_ids: Vec<usize> = Vec::new();
    let mut h_bg_final_cnt = 0usize;

    for &i in &pos_idxs {
        let aid = anchors[i].anchor_id.get() as usize;
        let Some(hf) = states.h_final_row(aid)? else {
            continue;
        };
        if let Some(ch) = anchors[i].parsed_channel() {
            h_pos_by_ch_rows.entry(ch).or_default().extend_from_slice(hf);
            *h_pos_by_ch_cnt.entry(ch).or_insert(0) += 1;
            depth_by_ch
                .entry(ch)
                .or_default()
                .push(anchors[i].depth_bucket());
            groups_by_ch.entry(ch).or_default().push(repo_ids_by_idx[i]);
        } else {
            h_bg_final_rows.extend_from_slice(hf);
            h_bg_group_ids.push(repo_ids_by_idx[i]);
            h_bg_final_cnt += 1;
        }
    }
    for &i in &solver_bg_idxs {
        let aid = anchors[i].anchor_id.get() as usize;
        let Some(hf) = states.h_final_row(aid)? else {
            continue;
        };
        h_bg_final_rows.extend_from_slice(hf);
        h_bg_group_ids.push(repo_ids_by_idx[i]);
        h_bg_final_cnt += 1;
    }

    let mut h_pos_by_channel = BTreeMap::new();
    for (ch, rows) in h_pos_by_ch_rows {
        let cnt = h_pos_by_ch_cnt[&ch];
        if cnt > 0 {
            h_pos_by_channel.insert(ch, StateMatrix::try_new("d1_h_pos_ch", cnt, d, rows)?);
        }
    }

    let channel_separability = if h_pos_by_channel.len() >= 2 {
        let all_g: BTreeSet<usize> = groups_by_ch.values().flatten().copied().collect();
        let lgo_ok = all_g.len() >= 2
            && all_g.iter().all(|&gid| {
                groups_by_ch
                    .values()
                    .flat_map(|v| v.iter())
                    .any(|&g| g != gid)
            });
        Some(probe_h_final_channel_separability(
            &h_pos_by_channel,
            skeleton.map(|s| s.final_norm_weight.as_slice()),
            lgo_ok.then_some(&groups_by_ch),
            1e-2,
            INKLING_RMS_EPS,
        )?)
    } else {
        None
    };

    let mut vocab_patches = Vec::new();
    let mut vocab_isa_lgo_cv = None;
    if options.compile_vocab_isa {
        if let Some(skel) = skeleton {
            let v_lim = skel
                .vocab_metadata
                .unpadded_vocab_size
                .max(skel.config.unpadded_vocab_size);
            if v_lim >= INKLING_UNPADDED_VOCAB_SIZE {
                if let (Ok(sparse_e), Ok(sparse_u)) = (
                    SparseVocabTable::from_skeleton_embed(skel),
                    SparseVocabTable::from_skeleton_unembed(skel),
                ) {
                    let tint_ch = skel.default_tint_ids_by_channel();
                    let tint_ro = skel.default_tint_ids_by_role();
                    let has_all_donors = ExoChannel::ALL.iter().all(|c| {
                        sparse_e.get_row(c.embed_donor_token_id()).is_some()
                            && sparse_u.get_row(c.unembed_donor_token_id()).is_some()
                            && sparse_e.get_row(c.token_id()).is_some()
                    });
                    if has_all_donors && !tint_ch.is_empty() && !tint_ro.is_empty() {
                        let bg_mat_opt = if h_bg_final_cnt > 0 {
                            Some(StateMatrix::try_new(
                                "d1_vocab_bg",
                                h_bg_final_cnt,
                                d,
                                h_bg_final_rows,
                            )?)
                        } else {
                            None
                        };
                        let full_13 = ExoChannel::ALL
                            .iter()
                            .all(|c| h_pos_by_channel.contains_key(c))
                            && bg_mat_opt.is_some();
                        let md_meta = MultiDepthVocabMetadata {
                            depth_buckets_by_channel: depth_by_ch,
                            group_ids_by_channel: (repo_key_to_id.len() >= 2)
                                .then_some(groups_by_ch),
                            bg_group_ids: (repo_key_to_id.len() >= 2 && h_bg_final_cnt > 0)
                                .then_some(h_bg_group_ids),
                            carrier_group_ids: None,
                            depth_drift_weight: 8.0,
                        };
                        let vocab_opts = VocabIsaCompileOptions::default();
                        vocab_patches = compile_exo_isa_vocab_patches_multidepth(
                            &sparse_e,
                            &sparse_u,
                            &tint_ch,
                            &tint_ro,
                            full_13.then_some(&h_pos_by_channel),
                            bg_mat_opt.as_ref(),
                            Some(&skel.final_norm_weight),
                            Some(&skel.embed_norm_weight),
                            None,
                            full_13.then_some(&md_meta),
                            &vocab_opts,
                        )?;
                        if full_13 {
                            if let (Some(ref bg_mat), Some(ref gmap), Some(ref bg_g)) = (
                                &bg_mat_opt,
                                &md_meta.group_ids_by_channel,
                                &md_meta.bg_group_ids,
                            ) {
                                let all_vg: BTreeSet<usize> =
                                    gmap.values().flatten().copied().collect();
                                let can_vocab_lgo = all_vg.len() >= 2
                                    && all_vg.iter().all(|&gid| {
                                        gmap.values().all(|v| v.iter().any(|&g| g != gid))
                                            && bg_g.iter().any(|&g| g != gid)
                                    });
                                if can_vocab_lgo {
                                    vocab_isa_lgo_cv = Some(evaluate_exo_isa_unembed_lgo_cv(
                                        &sparse_e,
                                        &sparse_u,
                                        &tint_ch,
                                        &tint_ro,
                                        &h_pos_by_channel,
                                        bg_mat,
                                        Some(&skel.final_norm_weight),
                                        Some(&skel.embed_norm_weight),
                                        None,
                                        &md_meta,
                                        &vocab_opts,
                                    )?);
                                }
                            }
                        } else {
                            for vp in &mut vocab_patches {
                                vp.unembed_row = None;
                            }
                        }
                    }
                }
            }
        }
    }

    // 5. Seed placeholder readout vector; per-obligation `readout_w_down` is solved jointly over
    //    `ker(Q_causal) ∩ ker(outlier_coords(&ob.x_pos))` once each obligation's exact `x_pos` is built:
    let readout_w_down = vec![1.0_f64; d];

    let mut x_bg_data = Vec::with_capacity(bg_aids.len() * d);
    let mut bg_repo_ids = Vec::with_capacity(solver_bg_idxs.len());
    for &bi in &solver_bg_idxs {
        x_bg_data.extend_from_slice(
            states.mlp_in_row(anchors[bi].anchor_id.get() as usize, site_slot)?,
        );
        bg_repo_ids.push(repo_ids_by_idx[bi]);
    }
    let x_bg = StateMatrix::try_new("d1_x_bg", bg_aids.len(), d, x_bg_data)?;

    let build_other_passes_for =
        |target_pos_aids: &[usize]| -> Result<Option<StateMatrix>, InklingCompilerError> {
            if !matches!(disposition, FullStackSiteDisposition::Core(_)) {
                return Ok(None);
            }
            let l_idx = site.layer.get();
            let cur_p = site.visit.get();
            let mut other_data = Vec::new();
            let mut other_cnt = 0usize;
            for p_idx in 0..3 {
                if p_idx == cur_p {
                    continue;
                }
                let other_vs = 6 + (l_idx - 6) + 12 * p_idx;
                if let Some(oslot) = states.visit_slot(other_vs) {
                    for &aid in target_pos_aids {
                        other_data.extend_from_slice(states.mlp_in_row(aid, oslot)?);
                        other_cnt += 1;
                    }
                }
            }
            if other_cnt > 0 {
                Ok(Some(StateMatrix::try_new(
                    "d1_x_pos_other_passes",
                    other_cnt,
                    d,
                    other_data,
                )?))
            } else {
                Ok(None)
            }
        };

    // 6. Counterfactual `k_div` sibling distillation & strict pre-decision guard on `OrientTrunk`/`ExoPlan` (`B13.1`):
    let cf_pairs =
        extract_counterfactual_pairs_from_d1(anchors, &repo_ids_by_idx, states, site_slot)?;
    let k_div_pairs_distilled = cf_pairs.len();
    let requires_pre_decision_only = matches!(
        options.target_bank,
        CartridgeBank::OrientTrunk | CartridgeBank::ExoPlan(_)
    );

    let mut obligations: Vec<InklingFullStackSiteObligation> = Vec::new();
    let mut readout_aids_by_ob: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();

    if requires_pre_decision_only {
        let pre_pos_idxs: Vec<usize> = pos_idxs
            .iter()
            .copied()
            .filter(|&i| is_pre_decision_anchor_kind(anchors[i].anchor_kind))
            .collect();
        let pre_neg_idxs_all: Vec<usize> = neg_idxs
            .iter()
            .copied()
            .filter(|&i| is_pre_decision_anchor_kind(anchors[i].anchor_kind))
            .collect();

        let (x_pos, pos_repo_ids, ob_pos_aids) = if !cf_pairs.is_empty() {
            let split = distill_counterfactual_siblings_at_k_div(&cf_pairs)?;
            let Some(pre_cursors) = split.pre_divergence_cursors else {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "compile_inkling_from_d1_bundle::orient_pre_divergence",
                    reason: format!(
                        "{} requires measured pre-divergence cursor states (k <= k_div - 1); post-divergence k_div states are forbidden",
                        options.target_bank.wire_key()
                    ),
                });
            };
            if pre_pos_idxs.is_empty() {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "compile_inkling_from_d1_bundle::orient_pre_decision_pos",
                    reason: format!(
                        "{} requires pre-decision positive anchors (found 0; post-decision KDiv/CodeFenceHinge/PostProbeDigest rows are forbidden)",
                        options.target_bank.wire_key()
                    ),
                });
            }
            let p_aids: Vec<usize> = pre_pos_idxs
                .iter()
                .map(|&i| anchors[i].anchor_id.get() as usize)
                .collect();
            (pre_cursors, split.pre_divergence_cursor_repo_ids, p_aids)
        } else {
            if pre_pos_idxs.is_empty() {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "compile_inkling_from_d1_bundle::orient_pre_decision_pos",
                    reason: format!(
                        "{} requires pre-decision positive anchors (found 0; post-decision KDiv/CodeFenceHinge/PostProbeDigest rows are forbidden)",
                        options.target_bank.wire_key()
                    ),
                });
            }
            let mut xp_data = Vec::with_capacity(pre_pos_idxs.len() * d);
            let mut p_repos = Vec::with_capacity(pre_pos_idxs.len());
            let mut p_aids = Vec::with_capacity(pre_pos_idxs.len());
            for &pi in &pre_pos_idxs {
                let aid = anchors[pi].anchor_id.get() as usize;
                xp_data.extend_from_slice(states.mlp_in_row(aid, site_slot)?);
                p_repos.push(repo_ids_by_idx[pi]);
                p_aids.push(aid);
            }
            (
                StateMatrix::try_new("d1_orient_pre_pos", p_aids.len(), d, xp_data)?,
                p_repos,
                p_aids,
            )
        };

        // Exclude any negative pre-cursor vector that duplicates a shared-prefix `x_pos` row:
        let mut xn_data = Vec::new();
        let mut neg_repo_ids = Vec::new();
        let mut ob_neg_aids = Vec::new();
        for &ni in &pre_neg_idxs_all {
            let aid = anchors[ni].anchor_id.get() as usize;
            let cand = states.mlp_in_row(aid, site_slot)?;
            let dup_of_pos = (0..x_pos.nrows()).any(|pr| {
                x_pos
                    .row(pr)
                    .iter()
                    .zip(cand)
                    .all(|(a, b)| (a - b).abs() <= 1e-6)
            });
            if dup_of_pos {
                continue;
            }
            xn_data.extend_from_slice(cand);
            neg_repo_ids.push(repo_ids_by_idx[ni]);
            ob_neg_aids.push(aid);
        }
        if ob_neg_aids.is_empty() {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_inkling_from_d1_bundle::orient_pre_decision_neg",
                reason: format!(
                    "{} requires pre-decision negative anchors distinct from x_pos (found 0; post-divergence k_div states are forbidden)",
                    options.target_bank.wire_key()
                ),
            });
        }
        let x_neg = StateMatrix::try_new("d1_orient_pre_neg", ob_neg_aids.len(), d, xn_data)?;
        let x_pos_other_passes = build_other_passes_for(&ob_pos_aids)?;

        obligations.push(InklingFullStackSiteObligation {
            obligation_id: format!(
                "d1_{}_v{}",
                options.target_bank.wire_key().replace(':', "_"),
                chosen_visit.get()
            ),
            bank: options.target_bank,
            site,
            disposition,
            diode: DiodeTargets::default(),
            x_pos,
            x_neg,
            x_bg: x_bg.clone(),
            x_pos_other_passes,
            pos_group_ids: Some(pos_repo_ids),
            neg_group_ids: Some(neg_repo_ids),
            bg_group_ids: has_disjoint_bg.then(|| bg_repo_ids.clone()),
            pair_midpoints: None,
            readout_w_down: readout_w_down.clone(),
            dynamic_outlier_k: Some(options.dynamic_outlier_k),
            post_conv_calibrated: options.post_conv_calibrated,
        });
        readout_aids_by_ob.push((ob_pos_aids, ob_neg_aids));
    } else if !cf_pairs.is_empty() {
        let x_pos_other_passes = build_other_passes_for(&pos_aids)?;
        if let CartridgeBank::ExoPayload(ch) = options.target_bank {
            let mut built = InklingFullStackSiteObligation::tier2_from_counterfactual_pairs(
                ch,
                &cf_pairs,
                site,
                disposition,
                readout_w_down.clone(),
                x_bg.clone(),
                None,
                None,
                Some(options.dynamic_outlier_k),
                options.post_conv_calibrated,
            )?;
            for ob in &mut built {
                if let Some(ref x_other) = x_pos_other_passes {
                    ob.x_pos_other_passes = Some(x_other.clone());
                }
                if has_disjoint_bg {
                    ob.bg_group_ids = Some(bg_repo_ids.clone());
                }
                readout_aids_by_ob.push((pos_aids.clone(), neg_aids.clone()));
            }
            obligations.extend(built);
        } else {
            let split = distill_counterfactual_siblings_at_k_div(&cf_pairs)?;
            obligations.push(InklingFullStackSiteObligation {
                obligation_id: format!(
                    "d1_{}_v{}",
                    options.target_bank.wire_key().replace(':', "_"),
                    chosen_visit.get()
                ),
                bank: options.target_bank,
                site,
                disposition,
                diode: DiodeTargets::default(),
                x_pos: split.post_divergence_pass,
                x_neg: split.post_divergence_fail,
                x_bg: x_bg.clone(),
                x_pos_other_passes,
                pos_group_ids: Some(split.post_pass_repo_ids),
                neg_group_ids: Some(split.post_fail_repo_ids),
                bg_group_ids: has_disjoint_bg.then(|| bg_repo_ids.clone()),
                pair_midpoints: Some(split.pair_midpoints),
                readout_w_down: readout_w_down.clone(),
                dynamic_outlier_k: Some(options.dynamic_outlier_k),
                post_conv_calibrated: options.post_conv_calibrated,
            });
            readout_aids_by_ob.push((pos_aids.clone(), neg_aids.clone()));
        }
    } else {
        let x_pos_other_passes = build_other_passes_for(&pos_aids)?;
        let mut xp_data = Vec::with_capacity(pos_aids.len() * d);
        let mut pos_repo_ids = Vec::with_capacity(pos_idxs.len());
        for &pi in &pos_idxs {
            xp_data.extend_from_slice(
                states.mlp_in_row(anchors[pi].anchor_id.get() as usize, site_slot)?,
            );
            pos_repo_ids.push(repo_ids_by_idx[pi]);
        }
        let mut xn_data = Vec::with_capacity(neg_aids.len() * d);
        let mut neg_repo_ids = Vec::with_capacity(neg_idxs.len());
        for &ni in &neg_idxs {
            xn_data.extend_from_slice(
                states.mlp_in_row(anchors[ni].anchor_id.get() as usize, site_slot)?,
            );
            neg_repo_ids.push(repo_ids_by_idx[ni]);
        }
        let x_pos = StateMatrix::try_new("d1_x_pos", pos_aids.len(), d, xp_data)?;
        let x_neg = StateMatrix::try_new("d1_x_neg", neg_aids.len(), d, xn_data)?;
        obligations.push(InklingFullStackSiteObligation {
            obligation_id: format!(
                "d1_{}_v{}",
                options.target_bank.wire_key().replace(':', "_"),
                chosen_visit.get()
            ),
            bank: options.target_bank,
            site,
            disposition,
            diode: DiodeTargets::default(),
            x_pos,
            x_neg,
            x_bg: x_bg.clone(),
            x_pos_other_passes,
            pos_group_ids: Some(pos_repo_ids),
            neg_group_ids: Some(neg_repo_ids),
            bg_group_ids: has_disjoint_bg.then(|| bg_repo_ids.clone()),
            pair_midpoints: None,
            readout_w_down: readout_w_down.clone(),
            dynamic_outlier_k: Some(options.dynamic_outlier_k),
            post_conv_calibrated: options.post_conv_calibrated,
        });
        readout_aids_by_ob.push((pos_aids.clone(), neg_aids.clone()));
    }

    let mut readout_certificate: Option<D1ReadoutCertificate> = None;
    for (ob, (ob_p_aids, ob_n_aids)) in obligations.iter_mut().zip(readout_aids_by_ob.iter()) {
        let (wd, cert) = compute_d1_obligation_readout_w_down(
            ob.site,
            ob_p_aids,
            ob_n_aids,
            states,
            site_slot,
            skeleton,
            Some(&ob.x_pos),
            options.dynamic_outlier_k,
            options.target_logit_delta,
            ob.post_conv_calibrated,
            options.allow_unverified_gate1,
        )?;
        ob.readout_w_down = wd;
        if readout_certificate.is_none() || !cert.is_measured_final_reader() {
            readout_certificate = Some(cert);
        }
    }

    if options.compile_role_obligations {
        for stance in [
            ExoRoleStance::Coordinator,
            ExoRoleStance::SpecTester,
            ExoRoleStance::Implementer,
            ExoRoleStance::Reviewer,
        ] {
            if options.target_bank == CartridgeBank::ExoRole(stance) {
                continue;
            }
            let st_pos: Vec<usize> = pos_idxs
                .iter()
                .copied()
                .filter(|&i| anchors[i].parsed_role_stance() == Some(stance))
                .collect();
            let st_neg: Vec<usize> = neg_idxs
                .iter()
                .copied()
                .filter(|&i| anchors[i].parsed_role_stance() == Some(stance))
                .collect();
            if st_pos.is_empty() || st_neg.is_empty() {
                continue;
            }
            let st_pos_aids: Vec<usize> = st_pos
                .iter()
                .map(|&i| anchors[i].anchor_id.get() as usize)
                .collect();
            let st_neg_aids: Vec<usize> = st_neg
                .iter()
                .map(|&i| anchors[i].anchor_id.get() as usize)
                .collect();
            let mut sp_d = Vec::with_capacity(st_pos.len() * d);
            let mut sp_g = Vec::with_capacity(st_pos.len());
            for &pi in &st_pos {
                sp_d.extend_from_slice(
                    states.mlp_in_row(anchors[pi].anchor_id.get() as usize, site_slot)?,
                );
                sp_g.push(repo_ids_by_idx[pi]);
            }
            let mut sn_d = Vec::with_capacity(st_neg.len() * d);
            let mut sn_g = Vec::with_capacity(st_neg.len());
            for &ni in &st_neg {
                sn_d.extend_from_slice(
                    states.mlp_in_row(anchors[ni].anchor_id.get() as usize, site_slot)?,
                );
                sn_g.push(repo_ids_by_idx[ni]);
            }
            let role_xp = StateMatrix::try_new("d1_role_pos", st_pos.len(), d, sp_d)?;
            let (st_w_down, st_cert) = compute_d1_obligation_readout_w_down(
                site,
                &st_pos_aids,
                &st_neg_aids,
                states,
                site_slot,
                skeleton,
                Some(&role_xp),
                options.dynamic_outlier_k,
                options.target_logit_delta,
                options.post_conv_calibrated,
                options.allow_unverified_gate1,
            )?;
            if readout_certificate.is_none() || !st_cert.is_measured_final_reader() {
                readout_certificate = Some(st_cert);
            }
            let mut role_ob = InklingFullStackSiteObligation::role_slot(
                stance,
                site,
                disposition,
                role_xp,
                StateMatrix::try_new("d1_role_neg", st_neg.len(), d, sn_d)?,
                x_bg.clone(),
                None,
                Some(sp_g),
                st_w_down,
                Some(options.dynamic_outlier_k),
                options.post_conv_calibrated,
            );
            role_ob.neg_group_ids = Some(sn_g);
            role_ob.bg_group_ids = has_disjoint_bg.then(|| bg_repo_ids.clone());
            obligations.push(role_ob);
        }
    }

    let final_readout_certificate =
        readout_certificate.unwrap_or(D1ReadoutCertificate::SiteResidualNoSkeleton);

    // 7. Leave-Repo-Out Vovk `(n + 1)` conformal CV across obligations with >= 2 disjoint repos (`pos ⊥ neg ⊥ bg`),
    //    evaluating the exact effective negative bank (`xn_eff` including `x_pos_other_passes`) and in-fold `pair_midpoints`:
    let mut conformal_reports = BTreeMap::new();
    if has_disjoint_bg {
        for ob in &obligations {
            if let (Some(ref p_repos), Some(ref n_repos), Some(ref b_repos)) =
                (&ob.pos_group_ids, &ob.neg_group_ids, &ob.bg_group_ids)
            {
                if p_repos.len() == ob.x_pos.nrows()
                    && n_repos.len() == ob.x_neg.nrows()
                    && b_repos.len() == ob.x_bg.nrows()
                {
                    let (xn_cv, n_repos_cv) = if let (Some(_), Some(ref x_other)) = (
                        ob.disposition.pass_filter(ob.site),
                        &ob.x_pos_other_passes,
                    ) {
                        if !p_repos.is_empty() && x_other.nrows().is_multiple_of(p_repos.len()) {
                            let merged_xn = StateMatrix::vstack(
                                "conformal_cv_xn_with_other_passes",
                                &[&ob.x_neg, x_other],
                            )?;
                            let mut merged_nr = n_repos.clone();
                            for _ in 0..(x_other.nrows() / p_repos.len()) {
                                merged_nr.extend_from_slice(p_repos);
                            }
                            (merged_xn, merged_nr)
                        } else {
                            (ob.x_neg.clone(), n_repos.clone())
                        }
                    } else {
                        (ob.x_neg.clone(), n_repos.clone())
                    };
                    if can_run_leave_repo_out_cv(p_repos, &n_repos_cv, b_repos) {
                        let pm_opt = ob
                            .pair_midpoints
                            .as_ref()
                            .filter(|pm| pm.nrows() == p_repos.len() && p_repos == n_repos);
                        let pm_repos_opt = pm_opt.map(|_| p_repos.as_slice());
                        let rep = evaluate_conformal_diode_repo_cv_with_midpoints(
                            &ob.x_pos,
                            p_repos,
                            &xn_cv,
                            &n_repos_cv,
                            &ob.x_bg,
                            b_repos,
                            pm_opt,
                            pm_repos_opt,
                            &ob.diode,
                            options.conformal_alpha,
                        )?;
                        conformal_reports.insert(ob.obligation_id.clone(), rep);
                    }
                }
            }
        }
    }

    let conformal_passed_count = conformal_reports
        .values()
        .filter(|r| r.gate1_conformal_passed)
        .count();
    let conformal_failed_count = obligations.len().saturating_sub(conformal_passed_count);

    if !options.allow_unverified_gate1 {
        if repo_key_to_id.len() < 2 || conformal_reports.len() < obligations.len() {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_inkling_from_d1_bundle::conformal_gate1",
                reason: format!(
                    "Gate-1 Leave-Repo-Out conformal verification requires >= 2 disjoint repositories across pos/neg/bg for all {} obligations (evaluated {}, distinct_repos={}); pass --allow-unverified-gate1 only for smoke tests",
                    obligations.len(),
                    conformal_reports.len(),
                    repo_key_to_id.len()
                ),
            });
        }
        for (ob_id, rep) in &conformal_reports {
            if !rep.gate1_conformal_passed {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "compile_inkling_from_d1_bundle::conformal_gate1",
                    reason: format!(
                        "obligation {ob_id:?} failed Gate-1 Leave-Repo-Out conformal calibration (certified_fpr_bound={:.4}, alpha={:.4}, oof_pos_tpr={:.4}, min_margin={:.4}, n_bg={}); pass --allow-unverified-gate1 only for smoke tests",
                        rep.pooled_conformal.certified_fpr_bound,
                        rep.alpha,
                        rep.out_of_fold_pos_tpr,
                        rep.min_out_of_fold_pos_margin,
                        rep.pooled_conformal.n_bg
                    ),
                });
            }
        }
    }

    // 8. Compile full-stack manifest with `&skeleton.routers` (`compile_static_moe_router_row`):
    let (moe_inter, model_id) = match skeleton {
        Some(skel) => (skel.config.moe_intermediate_size, skel.config.model_id.clone()),
        None => (
            if d == INKLING_HIDDEN_SIZE {
                INKLING_MOE_INTERMEDIATE_SIZE
            } else {
                (d / 2).max(1)
            },
            INKLING_2_MINI_MODEL_ID.to_string(),
        ),
    };
    let mut recipe = InklingFullStackExoRecipe::new(d, moe_inter, obligations.clone());
    recipe.model_id = model_id;
    recipe.capture_sha256 = options.capture_sha256.clone();
    recipe.allow_unverified_gate1 = options.allow_unverified_gate1;
    let compiled = compile_inkling_full_stack_exo_manifest(
        &recipe,
        vocab_patches,
        skeleton.map(|s| &s.routers),
    )?;

    let deployed_slots_passed_count = compiled
        .slot_bundles
        .values()
        .filter(|b| b.diagnostics.deployed_slot_passed && b.diagnostics.gate1_passed)
        .count();
    let deployed_slots_failed_count = compiled
        .slot_bundles
        .len()
        .saturating_sub(deployed_slots_passed_count);

    if !options.allow_unverified_gate1 && deployed_slots_failed_count > 0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_inkling_from_d1_bundle::deployed_slot_gate",
            reason: format!(
                "{deployed_slots_failed_count} of {} compiled slot bundles failed deployed-slot / Gate-1 checks",
                compiled.slot_bundles.len()
            ),
        });
    }

    // 9. Verify causal reader nullspace, ShortConv precomp, and Top-8 router margins against skeleton:
    let skeleton_simulation = if let Some(skel) = skeleton {
        if !compiled.manifest.banks.is_empty() {
            let mut sim_spec = SkeletonSurgerySpec::from_wire_site_manifest(&compiled.manifest, 1e-5)?;
            for item in &mut sim_spec.sites {
                if let Some(ob) = obligations
                    .iter()
                    .find(|o| o.site == item.site && item.label.starts_with(o.bank.wire_key()))
                {
                    item.x_pos_rows = Some(
                        (0..ob.x_pos.nrows())
                            .map(|r| ob.x_pos.row(r).to_vec())
                            .collect(),
                    );
                    item.x_bg_rows = Some(
                        (0..ob.x_bg.nrows())
                            .map(|r| ob.x_bg.row(r).to_vec())
                            .collect(),
                    );
                }
            }
            let sim_report = simulate_surgery_against_skeleton(skel, &sim_spec)?;
            if !sim_report.passed {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "compile_inkling_from_d1_bundle::simulate_surgery_against_skeleton",
                    reason: format!(
                        "compiled D1 manifest failed skeleton surgery audit (max_causal_reader_abs_cos={:.3e}, max_outlier={:.3e})",
                        sim_report.max_causal_reader_abs_cos, sim_report.max_outlier_coord_abs
                    ),
                });
            }
            Some(sim_report)
        } else {
            None
        }
    } else {
        None
    };

    let gate1_certified = !options.allow_unverified_gate1
        && final_readout_certificate.is_measured_final_reader()
        && conformal_failed_count == 0
        && conformal_passed_count == compiled.slot_bundles.len()
        && deployed_slots_failed_count == 0
        && skeleton_simulation.as_ref().is_none_or(|s| s.passed);

    Ok(CompiledD1BundleOutput {
        manifest: compiled.manifest,
        slot_bundles: compiled.slot_bundles,
        channel_separability,
        vocab_isa_lgo_cv,
        conformal_reports,
        conformal_passed_count,
        conformal_failed_count,
        deployed_slots_passed_count,
        deployed_slots_failed_count,
        readout_certificate: final_readout_certificate,
        gate1_certified,
        skeleton_simulation,
        k_div_pairs_distilled,
    })
}

/// Output of [`compile_quiet_alcoves_from_d1_bundle`] (`portia-cli inkling patch-alcoves --bundle-dir`).
#[derive(Debug, Clone)]
pub struct CompiledD1AlcoveBundleOutput {
    pub plan: InklingAlcovePatchPlan,
    pub layer_audits: Vec<Law7BiorthogonalLayerAudit>,
    pub l23_antitilt_receipt: Option<L23GeodesicAntitiltReceipt>,
    pub readout_certificate: D1ReadoutCertificate,
    pub skeleton_simulation: SkeletonSimulationReport,
}

/// Like [`compile_quiet_alcoves_from_d1_bundle`], additionally requiring measured per-anchor
/// `h_final` (`h_final_present`) and `final_input_alpha` reader weights (`B13.2`, `B13.4`).
pub fn compile_certified_quiet_alcoves_from_d1_bundle(
    anchors: &[D1AnchorRecord],
    states: &HydratedLabStatesBundle,
    skeleton: &HydratedInklingSkeleton,
    requested_alcoves: Option<&[VerifiedQuietAlcove]>,
    enable_l23_geodesic_antitilt: bool,
    habitat_policy: AlcoveHabitatPolicy,
) -> Result<CompiledD1AlcoveBundleOutput, InklingCompilerError> {
    compile_quiet_alcoves_from_d1_bundle_inner(
        anchors,
        states,
        skeleton,
        requested_alcoves,
        enable_l23_geodesic_antitilt,
        habitat_policy,
        false,
    )
}

/// Compile zero-widening `UPSTREAM_QUIET_ALCOVES` (`L20.e33`, `L21.e8`, `L18.{e4, e78}`, `L22.e113`)
/// gated at post-CoT `cot_end_handoff` (+ optional `CW-2` `L23` geodesic copy-head anti-tilt) directly
/// from a `D1` capture bundle and [`HydratedInklingSkeleton`] (`0` hand-solved float arrays!).
pub fn compile_quiet_alcoves_from_d1_bundle(
    anchors: &[D1AnchorRecord],
    states: &HydratedLabStatesBundle,
    skeleton: &HydratedInklingSkeleton,
    requested_alcoves: Option<&[VerifiedQuietAlcove]>,
    enable_l23_geodesic_antitilt: bool,
    habitat_policy: AlcoveHabitatPolicy,
) -> Result<CompiledD1AlcoveBundleOutput, InklingCompilerError> {
    compile_quiet_alcoves_from_d1_bundle_inner(
        anchors,
        states,
        skeleton,
        requested_alcoves,
        enable_l23_geodesic_antitilt,
        habitat_policy,
        true,
    )
}

fn compile_quiet_alcoves_from_d1_bundle_inner(
    anchors: &[D1AnchorRecord],
    states: &HydratedLabStatesBundle,
    skeleton: &HydratedInklingSkeleton,
    requested_alcoves: Option<&[VerifiedQuietAlcove]>,
    enable_l23_geodesic_antitilt: bool,
    habitat_policy: AlcoveHabitatPolicy,
    allow_analytical_readout: bool,
) -> Result<CompiledD1AlcoveBundleOutput, InklingCompilerError> {
    if anchors.len() < 2 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_quiet_alcoves_from_d1_bundle",
            reason: "D1 bundle requires at least 2 anchors for alcove compilation".to_string(),
        });
    }
    if states.n_anchors != anchors.len() || skeleton.config.hidden_size != states.hidden_size {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "compile_quiet_alcoves_from_d1_bundle",
            expected: states.hidden_size,
            actual: skeleton.config.hidden_size,
        });
    }
    let d = states.hidden_size;

    // Prefer post-CoT `cot_end_handoff` passing anchors per Plate 38A; fall back to all `h0_pass == Some(true)`:
    let mut pos_cot_ids: Vec<usize> = anchors
        .iter()
        .filter(|a| {
            a.effective_h0_pass() == Some(true)
                && a.anchor_kind == D1AnchorKind::Hinge(ExoAnchorKind::CotEndHandoff)
        })
        .map(|a| a.anchor_id.get() as usize)
        .collect();
    if pos_cot_ids.is_empty() {
        pos_cot_ids = anchors
            .iter()
            .filter(|a| a.effective_h0_pass() == Some(true))
            .map(|a| a.anchor_id.get() as usize)
            .collect();
    }
    let neg_ids: Vec<usize> = anchors
        .iter()
        .filter(|a| a.effective_h0_pass() == Some(false))
        .map(|a| a.anchor_id.get() as usize)
        .collect();
    if pos_cot_ids.is_empty() || neg_ids.is_empty() {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_quiet_alcoves_from_d1_bundle::contrast",
            reason: format!(
                "D1 bundle lacks positive/negative contrast for alcove surgery (pos={}, neg={})",
                pos_cot_ids.len(),
                neg_ids.len()
            ),
        });
    }
    let mut bg_ids: Vec<usize> = anchors
        .iter()
        .filter(|a| {
            a.effective_h0_pass().is_none()
                || a.anchor_kind == D1AnchorKind::Hinge(ExoAnchorKind::TurnOpenThink)
        })
        .map(|a| a.anchor_id.get() as usize)
        .collect();
    if bg_ids.is_empty() {
        bg_ids = neg_ids.clone();
    }

    let candidate_alcoves: &[VerifiedQuietAlcove] =
        requested_alcoves.unwrap_or(&UPSTREAM_QUIET_ALCOVES);
    let mut obligations = Vec::new();
    let mut x_green_by_layer = BTreeMap::new();
    let mut x_bg_by_layer = BTreeMap::new();
    let mut alcove_readout_cert: Option<D1ReadoutCertificate> = None;

    for &alcove in candidate_alcoves {
        let layer_idx = alcove.layer_index().get();
        if !(18..=23).contains(&layer_idx) {
            continue;
        }
        let visit_step = 42 + (layer_idx - 18);
        let Some(site_slot) = states.visit_slot(visit_step) else {
            continue;
        };
        let Some((base_rw, _)) = skeleton.routers.get(&layer_idx) else {
            continue;
        };
        if alcove.expert_index().as_usize() >= base_rw.nrows() {
            continue;
        }

        let mut xp_d = Vec::with_capacity(pos_cot_ids.len() * d);
        for &aid in &pos_cot_ids {
            xp_d.extend_from_slice(states.mlp_in_row(aid, site_slot)?);
        }
        let mut xg_d = Vec::with_capacity(neg_ids.len() * d);
        for &aid in &neg_ids {
            xg_d.extend_from_slice(states.mlp_in_row(aid, site_slot)?);
        }
        let mut xb_d = Vec::with_capacity(bg_ids.len() * d);
        for &aid in &bg_ids {
            xb_d.extend_from_slice(states.mlp_in_row(aid, site_slot)?);
        }

        let xp = StateMatrix::try_new("d1_alcove_pos", pos_cot_ids.len(), d, xp_d)?;
        let site = LoopSiteCoord::from_layer(LayerIndex::new(layer_idx));
        let (w_down_preconv, cert) = compute_d1_obligation_readout_w_down(
            site,
            &pos_cot_ids,
            &neg_ids,
            states,
            site_slot,
            Some(skeleton),
            Some(&xp),
            12,
            0.5,
            false,
            allow_analytical_readout,
        )?;
        if alcove_readout_cert.is_none() || !cert.is_measured_final_reader() {
            alcove_readout_cert = Some(cert);
        }
        x_green_by_layer
            .entry(layer_idx)
            .or_insert(StateMatrix::try_new("d1_alcove_green", neg_ids.len(), d, xg_d)?);
        x_bg_by_layer
            .entry(layer_idx)
            .or_insert(StateMatrix::try_new("d1_alcove_bg", bg_ids.len(), d, xb_d)?);

        let mut qob = QuietAlcoveObligation::new(alcove, xp, w_down_preconv);
        qob.room.post_conv_calibrated = false;
        obligations.push(qob);

        // Default single-contrast bundle furnishes the primary quiet alcove cleanly unless multiple rooms requested:
        if requested_alcoves.is_none() {
            break;
        }
    }

    if obligations.is_empty() {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_quiet_alcoves_from_d1_bundle",
            reason: format!(
                "none of candidate alcoves {candidate_alcoves:?} matched captured Coda site_visits {:?} and router bounds",
                states.site_visits
            ),
        });
    }

    let compiled_layers = compile_upstream_quiet_alcoves(
        skeleton.config.moe_intermediate_size,
        &obligations,
        &x_green_by_layer,
        &x_bg_by_layer,
        &skeleton.routers,
        Some(&skeleton.post_mlp_sconv),
        Some(&skeleton.reader_query_bank),
        habitat_policy,
    )?;

    let mut all_alcoves = Vec::new();
    let mut layer_audits = Vec::new();
    for cl in compiled_layers {
        if !cl.audit.law7_passed {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_quiet_alcoves_from_d1_bundle::law7_failed",
                reason: format!(
                    "layer {} failed Law-7 biorthogonal alcove audit",
                    cl.layer_index.get()
                ),
            });
        }
        all_alcoves.extend(cl.alcoves);
        layer_audits.push(cl.audit);
    }

    let (l23_attn_patch, l23_antitilt_receipt) = if enable_l23_geodesic_antitilt {
        if let (Some(ref sink_p), Some(ref gate_p), Some(slot47)) = (
            &skeleton.l23_sink_proj,
            &skeleton.l23_o_gate_proj,
            states.visit_slot(47),
        ) {
            let mut xt_d = Vec::with_capacity(neg_ids.len() * d);
            for &aid in &neg_ids {
                xt_d.extend_from_slice(states.mlp_in_row(aid, slot47)?);
            }
            let mut xb_d = Vec::with_capacity(bg_ids.len() * d);
            for &aid in &bg_ids {
                xb_d.extend_from_slice(states.mlp_in_row(aid, slot47)?);
            }
            let x_tilt = StateMatrix::try_new("d1_l23_tilt", neg_ids.len(), d, xt_d)?;
            let x_bg23 = StateMatrix::try_new("d1_l23_bg", bg_ids.len(), d, xb_d)?;
            let mut opts = L23CopyHeadAntitiltOptions::default();
            opts.copy_heads.retain(|&h| h < sink_p.nrows());
            if opts.copy_heads.is_empty() {
                opts.copy_heads.push(0);
            }
            let (patch, rec) =
                compile_l23_geodesic_copy_head_antitilt(sink_p, gate_p, &x_tilt, &x_bg23, &opts)?;
            (Some(patch), Some(rec))
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    let mut plan = build_inkling_alcove_patch_plan_with_l23_antitilt(
        d,
        all_alcoves.clone(),
        &[],
        l23_attn_patch,
    )?;
    plan.expected_moe_intermediate_size = Some(skeleton.config.moe_intermediate_size);

    let mut sim_spec = SkeletonSurgerySpec::from_dormant_alcoves(&all_alcoves, 1e-5)?;
    for item in &mut sim_spec.sites {
        let l = item.site.layer.get();
        if let Some(qob) = obligations.iter().find(|o| {
            o.alcove.layer_index().get() == l
                && Some(o.alcove.expert_index().as_usize()) == item.replaced_expert_index
        }) {
            item.x_pos_rows = Some(
                (0..qob.room.x_pos.nrows())
                    .map(|r| qob.room.x_pos.row(r).to_vec())
                    .collect(),
            );
        }
        if let Some(xb) = x_bg_by_layer.get(&l) {
            item.x_bg_rows = Some((0..xb.nrows()).map(|r| xb.row(r).to_vec()).collect());
        }
    }
    let skeleton_simulation = simulate_surgery_against_skeleton(skeleton, &sim_spec)?;
    if !skeleton_simulation.passed {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_quiet_alcoves_from_d1_bundle::simulate_surgery",
            reason: format!(
                "compiled alcoves failed skeleton surgery audit (max_causal_reader_abs_cos={:.3e})",
                skeleton_simulation.max_causal_reader_abs_cos
            ),
        });
    }

    Ok(CompiledD1AlcoveBundleOutput {
        plan,
        layer_audits,
        l23_antitilt_receipt,
        readout_certificate: alcove_readout_cert
            .unwrap_or(D1ReadoutCertificate::SiteResidualNoSkeleton),
        skeleton_simulation,
    })
}
