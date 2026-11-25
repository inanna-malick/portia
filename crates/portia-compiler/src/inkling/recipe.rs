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
    block_attn_res_forward, collect_causal_downstream_queries, compute_causal_site_readout_target,
    compute_coda_l23_readout_target, merge_outlier_coords_with_empirical,
    project_orthogonal_two_pass, unweighted_rms_norm, weighted_rms_norm, CodaReadoutOptions,
    ShortConvWeights, MIN_STATIC_SCONV_CURSOR_GAIN,
};
use super::router_and_diode::{
    compile_inkling_zener_diode_slot, evaluate_conformal_diode_repo_cv, slice_rows,
    CompiledInklingSlotBundle, ConformalRepoCvReport, DiodeTargets, DEFAULT_CONFORMAL_ALPHA,
};
use super::skeleton::{
    simulate_surgery_against_skeleton, HydratedInklingSkeleton, HydratedLabStatesBundle,
    SkeletonSimulationReport, SkeletonSurgerySpec,
};
use super::vocab_isa::{
    compile_exo_isa_vocab_patches_multidepth, probe_h_final_channel_separability,
    project_unembed_to_unit_sphere, ChannelSeparabilityReport, IsaDepthBucket,
    MultiDepthVocabMetadata, SparseVocabTable, VocabIsaCompileOptions, VocabRowSource,
};
use super::{
    empirical_outlier_coords_for_dim, InklingCheckpointExportPlan, InklingCompilerError,
    InklingWidenedExpertSlot, InklingWidenedExpertSpec, EMPIRICAL_OUTLIER_COORDS,
    INKLING_CODA_FINAL_LAYER, INKLING_HIDDEN_SIZE, INKLING_MOE_INTERMEDIATE_SIZE, INKLING_RMS_EPS,
};
use crate::model_identity::INKLING_2_MINI_MODEL_ID;
use crate::numerics::{dot_f64, l2_norm, StateMatrix};
use crate::wire::{
    ManifestCoordKey, SiteMap, WireCartridgeHeader, WireCartridgeManifest,
    WireCartridgeManifestJson, WireSiteCartridgeManifestJson, WireSlotEntryJson, WireSoftcapSpec,
    WireVocabChannelPatchJson, DEFAULT_PASS_SCALE, MAX_WIDENED_SLOTS,
};
use portia_core::coords::VisitIndex;
use portia_core::exo::{
    ExoChannel, TOK_IMAGE_PLACEHOLDER, TOK_INVOKE_TOOL_JSON, TOK_INVOKE_TOOL_TEXT,
    INKLING_UNPADDED_VOCAB_SIZE,
};
use portia_core::{
    CartridgeBank, ExoRoleStance, LayerIndex, LoopSiteCoord, RecurrentLoopTopology, WireBankKey,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Canonical 4 structural `ExoPayload:<op>` channels compiled at `layers.23`.
pub const DEFAULT_EXO_PAYLOAD_CHANNELS: [ExoChannel; 4] = [
    ExoChannel::Fold,
    ExoChannel::Commit,
    ExoChannel::Fork,
    ExoChannel::Rewind,
];

/// Starter-token readout contrast for a single `CartridgeBank::ExoPayload(channel)` bank at `layers.23`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExoPayloadStarterContrast {
    pub channel: ExoChannel,
    pub pos_token_id: u32,
    pub neg_token_ids: Vec<u32>,
    pub target_logit_delta: f64,
    pub diode: DiodeTargets,
}

impl ExoPayloadStarterContrast {
    #[must_use]
    pub fn new(channel: ExoChannel, pos_token_id: u32, neg_token_ids: Vec<u32>) -> Self {
        Self {
            channel,
            pos_token_id,
            neg_token_ids,
            target_logit_delta: 4.5,
            diode: DiodeTargets::default(),
        }
    }

    pub fn verify(&self) -> Result<(), InklingCompilerError> {
        let limit = INKLING_UNPADDED_VOCAB_SIZE as u32;
        if self.pos_token_id >= limit || self.pos_token_id == TOK_IMAGE_PLACEHOLDER {
            return Err(InklingCompilerError::InvalidSpec {
                context: "ExoPayloadStarterContrast",
                reason: format!("invalid pos_token_id={}", self.pos_token_id),
            });
        }
        if self.neg_token_ids.is_empty()
            || self.neg_token_ids.contains(&self.pos_token_id)
            || self
                .neg_token_ids
                .iter()
                .any(|&t| t >= limit || t == TOK_IMAGE_PLACEHOLDER)
        {
            return Err(InklingCompilerError::InvalidSpec {
                context: "ExoPayloadStarterContrast",
                reason: "neg_token_ids must be non-empty, in-bounds, and exclude pos_token_id"
                    .to_string(),
            });
        }
        if !self.target_logit_delta.is_finite() || self.target_logit_delta <= 0.0 {
            return Err(InklingCompilerError::InvalidSpec {
                context: "ExoPayloadStarterContrast",
                reason: format!("target_logit_delta={} must be > 0", self.target_logit_delta),
            });
        }
        self.diode.verify()
    }
}

/// Captured `layers.23` MLP activations and post-conv `w_down` target ($\Delta h \in \ker(Q_{\text{causal}})$)
/// for an `ExoPayload(ch)` slot, plus optional `ShortConv` & reader-nullspace witnesses for static `.safetensors` lowering.
#[derive(Debug, Clone, PartialEq)]
pub struct ExoPayloadLayer23Capture {
    pub x23_pos: StateMatrix,
    pub x23_neg: StateMatrix,
    pub x23_bg: StateMatrix,
    pub pos_group_ids: Option<Vec<usize>>,
    pub readout_w_down: Vec<f64>,
    pub post_conv_calibrated: bool,
    pub sconv: Option<ShortConvWeights>,
    pub protected_queries: Option<StateMatrix>,
}

impl ExoPayloadLayer23Capture {
    /// Compute post-conv `readout_w_down` ($\Delta h \in \ker(Q_{\text{causal}})$, `post_conv_calibrated = true`,
    /// `0` `/ g_i` division) via [`compute_coda_l23_readout_target`], guarding `|g_i| < 1e-3` coordinates
    /// before nullspace projection so downstream static `.safetensors` lowering matches post-conv sidecars `1:1`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_coda_l23_states(
        x23_pos: StateMatrix,
        x23_neg: StateMatrix,
        x23_bg: StateMatrix,
        pos_group_ids: Option<Vec<usize>>,
        v4: &[f64],
        h_final: &[f64],
        alpha4_fin: f64,
        norm_weight: &[f64],
        unembed_weight: &StateMatrix,
        contrast: &ExoPayloadStarterContrast,
        sconv: &ShortConvWeights,
        protected_queries: Option<&StateMatrix>,
        outlier_coords: &[usize],
    ) -> Result<Self, InklingCompilerError> {
        contrast.verify()?;
        let d = unembed_weight.hidden_dim();
        let u_pos = unembed_weight.row(contrast.pos_token_id as usize);
        let mut neg_data = Vec::with_capacity(contrast.neg_token_ids.len() * d);
        for &nt in &contrast.neg_token_ids {
            neg_data.extend_from_slice(unembed_weight.row(nt as usize));
        }
        let u_negs =
            StateMatrix::try_new("payload_u_negs", contrast.neg_token_ids.len(), d, neg_data)?;
        let mut guarded_outliers: Vec<usize> = outlier_coords.to_vec();
        for c in sconv.near_singular_coords(MIN_STATIC_SCONV_CURSOR_GAIN) {
            if !guarded_outliers.contains(&c) {
                guarded_outliers.push(c);
            }
        }
        let opts = CodaReadoutOptions {
            target_logit_delta: contrast.target_logit_delta,
            outlier_coords: guarded_outliers,
            precompensate_sconv: false,
            ..CodaReadoutOptions::default()
        };
        let y_norm = weighted_rms_norm(h_final, norm_weight, opts.eps)?;
        let raw_pos = dot_f64(&y_norm, u_pos);
        let raw_negs: Vec<f64> = (0..u_negs.nrows())
            .map(|k| dot_f64(&y_norm, u_negs.row(k)))
            .collect();
        let target = compute_coda_l23_readout_target(
            v4,
            h_final,
            alpha4_fin,
            norm_weight,
            u_pos,
            &u_negs,
            raw_pos,
            &raw_negs,
            sconv,
            protected_queries,
            &opts,
        )?;
        let mut full_prot_data = unweighted_rms_norm(v4, opts.eps);
        let mut full_prot_rows = 1usize;
        if let Some(pq) = protected_queries {
            full_prot_data.extend_from_slice(pq.as_slice());
            full_prot_rows += pq.nrows();
        }
        let full_prot =
            StateMatrix::try_new("payload_l23_protected", full_prot_rows, d, full_prot_data)?;
        Ok(Self {
            x23_pos,
            x23_neg,
            x23_bg,
            pos_group_ids,
            readout_w_down: target.w_down,
            post_conv_calibrated: target.post_conv_calibrated,
            sconv: Some(sconv.clone()),
            protected_queries: Some(full_prot),
        })
    }
}

/// Declarative two-tier `Inkling-2-Mini` `Exo` cartridge recipe (`0` `OrientTrunk` MLP slots;
/// `16+1` untied `vocab_patches` + optional `layers.23` `ExoPayload:<op>` Zener diodes).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InklingTwoTierExoRecipe {
    pub model_id: String,
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub payload_layer: LayerIndex,
    pub payload_starters: BTreeMap<ExoChannel, ExoPayloadStarterContrast>,
    pub outlier_coords: Vec<usize>,
}

impl Default for InklingTwoTierExoRecipe {
    fn default() -> Self {
        Self {
            model_id: INKLING_2_MINI_MODEL_ID.to_string(),
            hidden_size: INKLING_HIDDEN_SIZE,
            moe_intermediate_size: INKLING_MOE_INTERMEDIATE_SIZE,
            payload_layer: LayerIndex::new(INKLING_CODA_FINAL_LAYER),
            payload_starters: BTreeMap::new(),
            outlier_coords: EMPIRICAL_OUTLIER_COORDS.to_vec(),
        }
    }
}

impl InklingTwoTierExoRecipe {
    #[must_use]
    pub fn vocab_only(hidden_size: usize, moe_intermediate_size: usize) -> Self {
        Self {
            hidden_size,
            moe_intermediate_size,
            ..Self::default()
        }
    }

    pub fn with_payload_contrasts(
        hidden_size: usize,
        moe_intermediate_size: usize,
        contrasts: impl IntoIterator<Item = ExoPayloadStarterContrast>,
    ) -> Result<Self, InklingCompilerError> {
        let mut payload_starters = BTreeMap::new();
        for c in contrasts {
            c.verify()?;
            if payload_starters.insert(c.channel, c).is_some() {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "InklingTwoTierExoRecipe::with_payload_contrasts",
                    reason: "duplicate ExoChannel starter contrast".to_string(),
                });
            }
        }
        Ok(Self {
            hidden_size,
            moe_intermediate_size,
            payload_starters,
            ..Self::default()
        })
    }
}

/// Compiled two-tier `Inkling-2-Mini` `WireCartridgeManifestJson`, per-channel Gate-1 slot bundles,
/// and `.safetensors` widening export plan.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledInklingExoManifest {
    pub manifest: WireCartridgeManifestJson,
    pub payload_bundles: BTreeMap<ExoChannel, CompiledInklingSlotBundle>,
    pub export_plan: InklingCheckpointExportPlan,
}

/// Compile `InklingTwoTierExoRecipe` into a validated `WireCartridgeManifestJson`:
/// - `OrientTrunk` has `0` MLP slots (laminar `W_0` + `vocab_patches`).
/// - Each `payload_starters` channel compiles into `banks[ExoPayload:<op>][layers.23]` with
///   `SoftcappedSwiGLU` Zener diodes and optional post-sigmoid `router_weights` / `router_biases`.
pub fn compile_inkling_two_tier_exo_manifest(
    recipe: &InklingTwoTierExoRecipe,
    vocab_patches: Vec<WireVocabChannelPatchJson>,
    payload_captures: &BTreeMap<ExoChannel, ExoPayloadLayer23Capture>,
    base_router: Option<(&StateMatrix, &[f64])>,
    pad_experts_to_multiple: Option<usize>,
) -> Result<CompiledInklingExoManifest, InklingCompilerError> {
    if recipe.hidden_size == 0 || recipe.moe_intermediate_size == 0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_inkling_two_tier_exo_manifest",
            reason: "hidden_size and moe_intermediate_size must be > 0".to_string(),
        });
    }
    if vocab_patches.is_empty() && recipe.payload_starters.is_empty() {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_inkling_two_tier_exo_manifest",
            reason: "recipe must carry non-empty vocab_patches or payload_starters".to_string(),
        });
    }

    let (brw, brb) = match base_router {
        Some((w, b)) => (Some(w), Some(b)),
        None => (None, None),
    };
    let mut banks: BTreeMap<WireBankKey, BTreeMap<LayerIndex, Vec<WireSlotEntryJson>>> =
        BTreeMap::new();
    let mut payload_bundles = BTreeMap::new();
    let mut next_rel_slot = 0usize;

    for (&ch, contrast) in &recipe.payload_starters {
        contrast.verify()?;
        let Some(cap) = payload_captures.get(&ch) else {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_inkling_two_tier_exo_manifest",
                reason: format!("missing ExoPayloadLayer23Capture for channel {ch}"),
            });
        };
        if cap.x23_pos.hidden_dim() != recipe.hidden_size {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "compile_inkling_two_tier_exo_manifest::x23_pos",
                expected: recipe.hidden_size,
                actual: cap.x23_pos.hidden_dim(),
            });
        }
        let bank = CartridgeBank::ExoPayload(ch);
        let bundle = compile_inkling_zener_diode_slot(
            &format!("exo_payload_{}", ch.as_str()),
            recipe.payload_layer.get(),
            bank.wire_key(),
            None,
            &contrast.diode,
            &cap.x23_pos,
            &cap.x23_neg,
            &cap.x23_bg,
            &cap.readout_w_down,
            None,
            cap.pos_group_ids.as_deref(),
            None,
            brw,
            brb,
            cap.post_conv_calibrated,
        )?;

        let span = bundle.slots.len();
        if next_rel_slot + span > MAX_WIDENED_SLOTS {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_inkling_two_tier_exo_manifest",
                reason: format!(
                    "widened slot count {} exceeds MAX_WIDENED_SLOTS ({MAX_WIDENED_SLOTS})",
                    next_rel_slot + span
                ),
            });
        }
        let d = recipe.hidden_size;
        let w_gate: Vec<Vec<f32>> = bundle.slots.iter().map(|s| s.w_gate.clone()).collect();
        let w_up: Vec<Vec<f32>> = bundle.slots.iter().map(|s| s.w_up.clone()).collect();
        let w_down: Vec<Vec<f32>> = (0..d)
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

        let entry = WireSlotEntryJson {
            slot_lo: recipe.moe_intermediate_size + next_rel_slot,
            slot_hi: recipe.moe_intermediate_size + next_rel_slot + span,
            w_gate,
            w_up,
            w_down,
            router_weights,
            router_biases,
            post_conv_calibrated: cap.post_conv_calibrated,
            pass_scale: crate::wire::DEFAULT_PASS_SCALE,
        };
        next_rel_slot += span;
        banks
            .entry(WireBankKey(bank))
            .or_default()
            .entry(recipe.payload_layer)
            .or_default()
            .push(entry);
        payload_bundles.insert(ch, bundle);
    }

    let softcapped_swiglu = (!banks.is_empty()).then(WireSoftcapSpec::default);
    let manifest = WireCartridgeManifestJson {
        header: Some(WireCartridgeHeader {
            model_family: recipe.model_id.clone(),
            checkpoint_revision: None,
            capture_sha256: None,
        }),
        model_id: Some(recipe.model_id.clone()),
        checkpoint_compatibility: None,
        base_intermediate_size: recipe.moe_intermediate_size,
        widened_slots: next_rel_slot,
        banks,
        permanent_static: BTreeMap::new(),
        vocab_patches,
        softcapped_swiglu,
        mode_grammars: BTreeMap::new(),
        bisimulation_receipt: None,
    };
    debug_assert!(!manifest
        .banks
        .contains_key(&WireBankKey(CartridgeBank::OrientTrunk)));
    manifest.verify_schema_integrity()?;

    let mut sconv_by_layer: BTreeMap<usize, ShortConvWeights> = BTreeMap::new();
    let mut prot_blocks_by_layer: BTreeMap<usize, Vec<StateMatrix>> = BTreeMap::new();
    for ch in recipe.payload_starters.keys() {
        if let Some(cap) = payload_captures.get(ch) {
            if let Some(sc) = &cap.sconv {
                sconv_by_layer
                    .entry(recipe.payload_layer.get())
                    .or_insert_with(|| sc.clone());
            }
            if let Some(pq) = &cap.protected_queries {
                prot_blocks_by_layer
                    .entry(recipe.payload_layer.get())
                    .or_default()
                    .push(pq.clone());
            }
        }
    }
    let mut prot_by_layer: BTreeMap<usize, StateMatrix> = BTreeMap::new();
    for (l_idx, mats) in &prot_blocks_by_layer {
        let refs: Vec<&StateMatrix> = mats.iter().collect();
        prot_by_layer.insert(*l_idx, StateMatrix::vstack("export_prot_queries", &refs)?);
    }

    let export_plan = build_inkling_export_plan_with_shortconv(
        &manifest,
        (!sconv_by_layer.is_empty()).then_some(&sconv_by_layer),
        (!prot_by_layer.is_empty()).then_some(&prot_by_layer),
        &recipe.outlier_coords,
        pad_experts_to_multiple,
    )?;
    Ok(CompiledInklingExoManifest {
        manifest,
        payload_bundles,
        export_plan,
    })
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
pub(crate) fn build_inkling_export_plan_filtered_internal<K: ManifestCoordKey>(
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
                    layer_idx,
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
    pub const fn pass_filter(self, site: LoopSiteCoord) -> Option<usize> {
        match self {
            Self::Core(_) => Some(site.visit.get()),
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
                pair_midpoints: None,
                readout_w_down: w_down_orient,
                dynamic_outlier_k,
                post_conv_calibrated,
            });
        }

        if let Some((plan_site, plan_disp, x_neg_plan, x_bg_plan, w_down_plan)) = exo_plan_spec {
            let plan_pos = split
                .pre_divergence_cursors
                .clone()
                .unwrap_or_else(|| split.post_divergence_pass.clone());
            let plan_groups = if split.pre_divergence_cursors.is_some() {
                split.pre_divergence_cursor_repo_ids.clone()
            } else {
                split.post_pass_repo_ids.clone()
            };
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
            ob.site.layer.get(),
            ob.bank.wire_key(),
            ob.disposition.pass_filter(ob.site),
            &ob.diode,
            &ob.x_pos,
            &ob.x_neg,
            &ob.x_bg,
            &guarded_w_down,
            ob.x_pos_other_passes.as_ref(),
            ob.pos_group_ids.as_deref(),
            ob.pair_midpoints.as_ref(),
            brw,
            brb,
            ob.post_conv_calibrated,
        )?;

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

        let w_gate: Vec<Vec<f32>> = bundle.slots.iter().map(|s| s.w_gate.clone()).collect();
        let w_up: Vec<Vec<f32>> = bundle.slots.iter().map(|s| s.w_up.clone()).collect();
        let w_down: Vec<Vec<f32>> = (0..d)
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

        let entry = WireSlotEntryJson {
            slot_lo: recipe.moe_intermediate_size + rel_lo,
            slot_hi: recipe.moe_intermediate_size + rel_hi,
            w_gate,
            w_up,
            w_down,
            router_weights,
            router_biases,
            post_conv_calibrated: ob.post_conv_calibrated,
            pass_scale: ob.disposition.pass_scale(),
        };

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
            capture_sha256: None,
        }),
        model_id: Some(recipe.model_id.clone()),
        checkpoint_compatibility: None,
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

/// Scalar `D1` (`anchors.parquet`) metadata row matching `ANCHORS_ARROW_SCHEMA` (`scripts/inkling_lab/bundle_io.py`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct D1AnchorRecord {
    pub anchor_id: usize,
    #[serde(default)]
    pub parent_anchor_id: Option<usize>,
    #[serde(default)]
    pub run_id: String,
    #[serde(default)]
    pub task_id: String,
    #[serde(default)]
    pub arm: String,
    #[serde(default)]
    pub habitat: String,
    #[serde(default)]
    pub actor_id: String,
    #[serde(default)]
    pub role_stance: String,
    #[serde(default)]
    pub turn_seq: i32,
    #[serde(default)]
    pub anchor_kind: String,
    #[serde(default)]
    pub tok_idx: i32,
    #[serde(default)]
    pub channel: String,
    #[serde(default)]
    pub exit_code: Option<i32>,
    #[serde(default)]
    pub mutated: Option<bool>,
    #[serde(default)]
    pub bounced: bool,
    #[serde(default)]
    pub kv_tokens: i32,
    #[serde(default)]
    pub orient_entropy_nats: Option<f32>,
    #[serde(default)]
    pub opcode_margin_logits: Option<f32>,
    #[serde(default)]
    pub v41_whitened_max_lag4_cos: Option<f32>,
    #[serde(default)]
    pub h0_pass: Option<bool>,
    #[serde(default)]
    pub payload_preview: String,
    #[serde(default)]
    pub obs_preview: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actor_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route_score_domain: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emitted_token_id: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phenomenon_tag: Option<String>,
}

impl D1AnchorRecord {
    /// Map `(turn_seq, kv_tokens)` into the 4-bucket [`IsaDepthBucket`] (`>= 8,192` -> `BeyondLogScaleFloor`).
    #[must_use]
    pub fn depth_bucket(&self) -> IsaDepthBucket {
        let turn_1based = (self.turn_seq.max(0) as usize) + 1;
        let kv = self.kv_tokens.max(0) as usize;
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
    pub fn parsed_role_stance(&self) -> Option<ExoRoleStance> {
        match self.role_stance.trim().to_ascii_lowercase().as_str() {
            "coordinator" => Some(ExoRoleStance::Coordinator),
            "spec_tester" => Some(ExoRoleStance::SpecTester),
            "implementer" => Some(ExoRoleStance::Implementer),
            "reviewer" => Some(ExoRoleStance::Reviewer),
            _ => None,
        }
    }

    /// Canonical repository group key derived from `task_id` for Leave-Repo-Out conformal splits:
    /// groups SWE-bench/DeepSWE `owner__repo-1234` and deflated sibling suffixes (`_pass`/`_fail`)
    /// into a single repository identifier so train and calibration folds share `0` repos.
    #[must_use]
    pub fn canonical_repo_key(&self) -> String {
        let raw = self.task_id.trim();
        if raw.is_empty() {
            return "default_repo".to_string();
        }
        let mut base = raw;
        for suffix in [
            "_pass", "_fail", "_pos", "_neg", "_stock", "_patch", "_sham", "-pass", "-fail",
        ] {
            if let Some(stripped) = base.strip_suffix(suffix) {
                if !stripped.is_empty() {
                    base = stripped;
                    break;
                }
            }
        }
        if let Some((owner, rest)) = base.split_once("__") {
            let repo_part = rest
                .split_once("__")
                .map_or(rest, |(r, _)| r)
                .rsplit_once('-')
                .and_then(|(r, tail)| {
                    (!r.is_empty() && tail.chars().all(|c| c.is_ascii_digit())).then_some(r)
                })
                .unwrap_or(rest);
            return format!("{owner}__{repo_part}");
        }
        base.to_string()
    }
}

/// Map a `0..48` `Inkling-2-Mini` `visit_step` into a compilable `(LoopSiteCoord, FullStackSiteDisposition)`.
pub fn d1_visit_step_to_site_and_disposition(
    visit_step: usize,
) -> Result<(LoopSiteCoord, FullStackSiteDisposition), InklingCompilerError> {
    if visit_step == 46 || visit_step == 47 {
        let layer = 18 + (visit_step - 42);
        return Ok((
            LoopSiteCoord::new(LayerIndex::new(layer), VisitIndex::new(0)),
            FullStackSiteDisposition::Coda,
        ));
    }
    if (6..42).contains(&visit_step) {
        let rel = visit_step - 6;
        let pass = rel / 12;
        let layer = 6 + (rel % 12);
        if !(10..=17).contains(&layer) {
            return Err(InklingCompilerError::InvalidSpec {
                context: "d1_visit_step_to_site_and_disposition",
                reason: format!(
                    "Core loop visit_step={visit_step} maps to layer {layer}; full-stack obligations require Core L10..=17 or Coda L22..=23 (steps 46..=47)"
                ),
            });
        }
        let regime = if pass == 2 {
            CorePassRegime::ReadoutP3
        } else {
            CorePassRegime::TelegraphP12
        };
        return Ok((
            LoopSiteCoord::new(LayerIndex::new(layer), VisitIndex::new(pass)),
            FullStackSiteDisposition::Core(regime),
        ));
    }
    Err(InklingCompilerError::InvalidSpec {
        context: "d1_visit_step_to_site_and_disposition",
        reason: format!(
            "visit_step={visit_step} is outside compilable Tier-1/Tier-2 sites (Core L10..=17 or Coda L22..=23 steps 46..=47)"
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
        }
    }
}

/// Output of [`compile_inkling_from_d1_bundle`], carrying the compiled `WireSiteCartridgeManifestJson`
/// and all verification receipts (`ChannelSeparabilityReport`, Leave-Repo-Out conformal CV, and `< 0.2s`
/// CPU skeleton surgery simulation).
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledD1BundleOutput {
    pub manifest: WireSiteCartridgeManifestJson,
    pub slot_bundles: BTreeMap<String, CompiledInklingSlotBundle>,
    pub channel_separability: Option<ChannelSeparabilityReport>,
    pub conformal_reports: BTreeMap<String, ConformalRepoCvReport>,
    pub skeleton_simulation: Option<SkeletonSimulationReport>,
    pub k_div_pairs_distilled: usize,
}

fn resolve_anchor_h_final_row(
    states: &HydratedLabStatesBundle,
    anchor_id: usize,
    fallback_site_slot: usize,
) -> Result<&[f64], InklingCompilerError> {
    if let Some(hf) = states.h_final_row(anchor_id)? {
        return Ok(hf);
    }
    if let Some(slot47) = states.visit_slot(47) {
        return states.resid_post_row(anchor_id, slot47);
    }
    states.resid_post_row(anchor_id, fallback_site_slot)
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
) -> Result<Vec<f64>, InklingCompilerError> {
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
    let mut h_fin_pos = vec![0.0_f64; d];
    let mut h_fin_neg = vec![0.0_f64; d];
    for &aid in pos_ids {
        let rp = states.resid_post_row(aid, site_slot)?;
        let hf = resolve_anchor_h_final_row(states, aid, site_slot)?;
        for j in 0..d {
            v_pos_mean[j] += rp[j] / (pos_ids.len() as f64);
            h_fin_pos[j] += hf[j] / (pos_ids.len() as f64);
        }
    }
    for &aid in neg_ids {
        let rn = states.resid_post_row(aid, site_slot)?;
        let hf = resolve_anchor_h_final_row(states, aid, site_slot)?;
        for j in 0..d {
            v_neg_mean[j] += rn[j] / (neg_ids.len() as f64);
            h_fin_neg[j] += hf[j] / (neg_ids.len() as f64);
        }
    }

    if let Some(skel) = skeleton {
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

        let mut two_blocks = Vec::with_capacity(2 * d);
        two_blocks.extend_from_slice(&v_neg_mean);
        two_blocks.extend_from_slice(&v_pos_mean);
        let blk_mat = StateMatrix::try_new("d1_two_blocks", 2, d, two_blocks)?;
        let alpha_fin = block_attn_res_forward(
            &blk_mat,
            skel.reader_query_bank.final_input_query.row(0),
            INKLING_RMS_EPS,
        )
        .map(|fwd| fwd.alpha.last().copied().unwrap_or(0.5))
        .unwrap_or(0.5)
        .clamp(0.10, 1.0);

        let layer_idx = site.layer.get();
        let sconv = skel.post_mlp_sconv.get(&layer_idx).ok_or_else(|| {
            InklingCompilerError::InvalidSpec {
                context: "compile_inkling_from_d1_bundle::post_mlp_sconv",
                reason: format!("skeleton missing post_mlp_sconv for layer {layer_idx}"),
            }
        })?;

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
            return Ok(target.w_down);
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
        Ok(target.w_down)
    } else {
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
        Ok(raw_diff.into_iter().map(|v| v * scale).collect())
    }
}

fn extract_counterfactual_pairs_from_d1(
    anchors: &[D1AnchorRecord],
    repo_ids_by_anchor: &[usize],
    states: &HydratedLabStatesBundle,
    site_slot: usize,
) -> Result<Vec<CounterfactualSiblingPair>, InklingCompilerError> {
    let d = states.hidden_size;
    let mut chains_by_key: BTreeMap<(String, String, String), Vec<usize>> = BTreeMap::new();
    for (idx, a) in anchors.iter().enumerate() {
        chains_by_key
            .entry((a.run_id.clone(), a.arm.clone(), a.task_id.clone()))
            .or_default()
            .push(idx);
    }
    for idxs in chains_by_key.values_mut() {
        idxs.sort_by_key(|&i| (anchors[i].turn_seq, anchors[i].tok_idx, anchors[i].anchor_id));
    }

    let mut owner_chain_by_anchor_id: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
    for (k, idxs) in &chains_by_key {
        for &i in idxs {
            owner_chain_by_anchor_id.insert(anchors[i].anchor_id, k.clone());
        }
    }

    let mut pass_chains = BTreeMap::new();
    let mut fail_chains = BTreeMap::new();
    for (k, idxs) in &chains_by_key {
        let any_true = idxs.iter().any(|&i| anchors[i].h0_pass == Some(true));
        let any_false = idxs.iter().any(|&i| anchors[i].h0_pass == Some(false));
        let chain_h0 = if any_true && !any_false {
            Some(true)
        } else if any_false && !any_true {
            Some(false)
        } else {
            anchors[idxs[0]].h0_pass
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
        let f_root = &anchors[f_idxs[0]];
        if let Some(par_aid) = f_root.parent_anchor_id {
            if let Some(p_key) = owner_chain_by_anchor_id.get(&par_aid) {
                if let Some(p_idxs) = pass_chains.get(p_key) {
                    if seen_pair_keys.insert((p_key.clone(), f_key.clone())) {
                        linked_pairs.push((p_idxs.clone(), f_idxs.clone()));
                        continue;
                    }
                }
            }
            for (p_key, p_idxs) in &pass_chains {
                if anchors[p_idxs[0]].parent_anchor_id == Some(par_aid)
                    && seen_pair_keys.insert((p_key.clone(), f_key.clone()))
                {
                    linked_pairs.push((p_idxs.clone(), f_idxs.clone()));
                    break;
                }
            }
        }
    }
    for (p_key, p_idxs) in &pass_chains {
        let p_root = &anchors[p_idxs[0]];
        if let Some(par_aid) = p_root.parent_anchor_id {
            if let Some(f_key) = owner_chain_by_anchor_id.get(&par_aid) {
                if let Some(f_idxs) = fail_chains.get(f_key) {
                    if seen_pair_keys.insert((p_key.clone(), f_key.clone())) {
                        linked_pairs.push((p_idxs.clone(), f_idxs.clone()));
                    }
                }
            }
        }
    }

    let mut pairs = Vec::with_capacity(linked_pairs.len());
    for (p_idxs, f_idxs) in linked_pairs {
        let min_len = p_idxs.len().min(f_idxs.len());
        if min_len == 0 {
            continue;
        }
        let mut tokens_pass = Vec::with_capacity(p_idxs.len());
        let mut tokens_fail = Vec::with_capacity(f_idxs.len());
        let mut diverged = false;

        for step in 0..p_idxs.len().max(f_idxs.len()) {
            let is_shared_stem = !diverged
                && step + 1 < min_len
                && anchors[p_idxs[step]].anchor_kind == anchors[f_idxs[step]].anchor_kind
                && anchors[p_idxs[step]].channel == anchors[f_idxs[step]].channel
                && anchors[p_idxs[step]].anchor_kind != "cot_end_handoff"
                && anchors[p_idxs[step]].anchor_kind != "code_fence_hinge";

            if is_shared_stem {
                let tok = 100 + (step as u32);
                tokens_pass.push(tok);
                tokens_fail.push(tok);
            } else {
                diverged = true;
                if step < p_idxs.len() {
                    let p_tok = anchors[p_idxs[step]]
                        .parsed_channel()
                        .map_or(TOK_INVOKE_TOOL_JSON + (step as u32), ExoChannel::token_id);
                    tokens_pass.push(p_tok);
                }
                if step < f_idxs.len() {
                    let mut f_tok = anchors[f_idxs[step]]
                        .parsed_channel()
                        .map_or(TOK_INVOKE_TOOL_TEXT + (step as u32), ExoChannel::token_id);
                    if step < tokens_pass.len() && f_tok == tokens_pass[step] {
                        f_tok ^= 1;
                    }
                    tokens_fail.push(f_tok);
                }
            }
        }

        let mut sp_data = Vec::with_capacity(p_idxs.len() * d);
        for &pi in &p_idxs {
            sp_data.extend_from_slice(states.mlp_in_row(anchors[pi].anchor_id, site_slot)?);
        }
        let mut sf_data = Vec::with_capacity(f_idxs.len() * d);
        for &fi in &f_idxs {
            sf_data.extend_from_slice(states.mlp_in_row(anchors[fi].anchor_id, site_slot)?);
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

fn can_run_leave_repo_out_cv(pos_repos: &[usize], bg_repos: &[usize]) -> bool {
    let mut all: Vec<usize> = pos_repos.iter().chain(bg_repos.iter()).copied().collect();
    all.sort_unstable();
    all.dedup();
    if all.len() < 2 {
        return false;
    }
    all.iter().all(|&r| {
        pos_repos.iter().any(|&p| p != r) && bg_repos.iter().any(|&b| b != r)
    })
}

/// Compile a full-stack `Inkling-2-Mini` `WireSiteCartridgeManifestJson` directly from a `D1`
/// capture bundle (`anchors.parquet` metadata + mmap `HydratedLabStatesBundle` + optional `HydratedInklingSkeleton`):
/// - Wires `probe_h_final_channel_separability` + `compile_exo_isa_vocab_patches_multidepth` over sparse `VocabRowSource`.
/// - Wires `compute_causal_site_readout_target` / `compute_coda_l23_readout_target` (`dynamic_outlier_k = 12`).
/// - Wires `distill_counterfactual_siblings_at_k_div` + `tier2_from_counterfactual_pairs` when `parent_anchor_id` links `Pass ⊥ Fail` siblings.
/// - Wires `compile_static_moe_router_row` (`&skeleton.routers`), `evaluate_conformal_diode_repo_cv`, and `simulate_surgery_against_skeleton`.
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
        if a.anchor_id >= states.n_anchors {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_inkling_from_d1_bundle::anchor_id",
                reason: format!("anchor_id={} >= n_anchors={}", a.anchor_id, states.n_anchors),
            });
        }
    }

    // 1. Deterministic Leave-Repo-Out group ID assignment from `task_id`:
    let mut repo_key_to_id: BTreeMap<String, usize> = BTreeMap::new();
    let mut repo_ids_by_idx = Vec::with_capacity(anchors.len());
    for a in anchors {
        let key = a.canonical_repo_key();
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
            vs
        }
        None => [47usize, 46, 41]
            .into_iter()
            .find(|&cand| states.visit_slot(cand).is_some())
            .or_else(|| {
                states
                    .site_visits
                    .iter()
                    .rev()
                    .copied()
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
        .visit_slot(chosen_visit)
        .expect("chosen_visit verified present");
    let (site, disposition) = d1_visit_step_to_site_and_disposition(chosen_visit)?;

    // 3. Partition positive / negative / background anchors (fail closed on empty contrast!):
    let mut pos_idxs: Vec<usize> = (0..anchors.len())
        .filter(|&i| anchors[i].h0_pass == Some(true))
        .collect();
    let mut neg_idxs: Vec<usize> = (0..anchors.len())
        .filter(|&i| anchors[i].h0_pass == Some(false))
        .collect();
    let mut bg_idxs: Vec<usize> = (0..anchors.len())
        .filter(|&i| anchors[i].h0_pass.is_none())
        .collect();

    if pos_idxs.is_empty() || neg_idxs.is_empty() {
        let all_unlabeled = anchors.iter().all(|a| a.h0_pass.is_none());
        if all_unlabeled && matches!(options.target_bank, CartridgeBank::OrientTrunk) {
            pos_idxs.clear();
            neg_idxs.clear();
            for (i, a) in anchors.iter().enumerate() {
                if a.anchor_kind == "cot_end_handoff" {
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
    if bg_idxs.is_empty() {
        bg_idxs = neg_idxs.clone();
    }

    let pos_aids: Vec<usize> = pos_idxs.iter().map(|&i| anchors[i].anchor_id).collect();
    let neg_aids: Vec<usize> = neg_idxs.iter().map(|&i| anchors[i].anchor_id).collect();
    let bg_aids: Vec<usize> = bg_idxs.iter().map(|&i| anchors[i].anchor_id).collect();

    // 4. `h_final` channel separability probe + sparse multi-depth 15-token `vocab_patches`:
    let mut h_pos_by_ch_rows: BTreeMap<ExoChannel, Vec<f64>> = BTreeMap::new();
    let mut h_pos_by_ch_cnt: BTreeMap<ExoChannel, usize> = BTreeMap::new();
    let mut depth_by_ch: BTreeMap<ExoChannel, Vec<IsaDepthBucket>> = BTreeMap::new();
    let mut groups_by_ch: BTreeMap<ExoChannel, Vec<usize>> = BTreeMap::new();
    let mut h_bg_final_rows: Vec<f64> = Vec::new();
    let mut h_bg_final_cnt = 0usize;

    for &i in &pos_idxs {
        if let Some(ch) = anchors[i].parsed_channel() {
            let hf = resolve_anchor_h_final_row(states, anchors[i].anchor_id, site_slot)?;
            h_pos_by_ch_rows.entry(ch).or_default().extend_from_slice(hf);
            *h_pos_by_ch_cnt.entry(ch).or_insert(0) += 1;
            depth_by_ch
                .entry(ch)
                .or_default()
                .push(anchors[i].depth_bucket());
            groups_by_ch.entry(ch).or_default().push(repo_ids_by_idx[i]);
        } else {
            let hf = resolve_anchor_h_final_row(states, anchors[i].anchor_id, site_slot)?;
            h_bg_final_rows.extend_from_slice(hf);
            h_bg_final_cnt += 1;
        }
    }
    for &i in &bg_idxs {
        let hf = resolve_anchor_h_final_row(states, anchors[i].anchor_id, site_slot)?;
        h_bg_final_rows.extend_from_slice(hf);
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
                            depth_drift_weight: 8.0,
                        };
                        vocab_patches = compile_exo_isa_vocab_patches_multidepth(
                            &sparse_e,
                            &sparse_u,
                            &tint_ch,
                            &tint_ro,
                            full_13.then_some(&h_pos_by_channel),
                            bg_mat_opt.as_ref(),
                            Some(&skel.final_norm_weight),
                            Some(&skel.embed_norm_weight),
                            bg_mat_opt.as_ref(),
                            full_13.then_some(&md_meta),
                            &VocabIsaCompileOptions::default(),
                        )?;
                        if !full_13 {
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
    let mut bg_repo_ids = Vec::with_capacity(bg_idxs.len());
    for &bi in &bg_idxs {
        x_bg_data.extend_from_slice(states.mlp_in_row(anchors[bi].anchor_id, site_slot)?);
        bg_repo_ids.push(repo_ids_by_idx[bi]);
    }
    let x_bg = StateMatrix::try_new("d1_x_bg", bg_aids.len(), d, x_bg_data)?;

    let x_pos_other_passes = if matches!(disposition, FullStackSiteDisposition::Core(_)) {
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
                for &aid in &pos_aids {
                    other_data.extend_from_slice(states.mlp_in_row(aid, oslot)?);
                    other_cnt += 1;
                }
            }
        }
        if other_cnt > 0 {
            Some(StateMatrix::try_new(
                "d1_x_pos_other_passes",
                other_cnt,
                d,
                other_data,
            )?)
        } else {
            None
        }
    } else {
        None
    };

    // 6. Counterfactual `k_div` sibling distillation (`distill_counterfactual_siblings_at_k_div` / `tier2_from_counterfactual_pairs`):
    let cf_pairs = extract_counterfactual_pairs_from_d1(anchors, &repo_ids_by_idx, states, site_slot)?;
    let k_div_pairs_distilled = cf_pairs.len();

    let mut obligations: Vec<InklingFullStackSiteObligation> = Vec::new();
    if !cf_pairs.is_empty() {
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
            if let Some(ref x_other) = x_pos_other_passes {
                for ob in &mut built {
                    ob.x_pos_other_passes = Some(x_other.clone());
                }
            }
            obligations.extend(built);
        } else {
            let split = distill_counterfactual_siblings_at_k_div(&cf_pairs)?;
            obligations.push(InklingFullStackSiteObligation {
                obligation_id: format!("d1_{}_v{chosen_visit}", options.target_bank.wire_key().replace(':', "_")),
                bank: options.target_bank,
                site,
                disposition,
                diode: DiodeTargets::default(),
                x_pos: split.post_divergence_pass,
                x_neg: split.post_divergence_fail,
                x_bg: x_bg.clone(),
                x_pos_other_passes,
                pos_group_ids: Some(split.post_pass_repo_ids),
                pair_midpoints: Some(split.pair_midpoints),
                readout_w_down: readout_w_down.clone(),
                dynamic_outlier_k: Some(options.dynamic_outlier_k),
                post_conv_calibrated: options.post_conv_calibrated,
            });
        }
    } else {
        let mut xp_data = Vec::with_capacity(pos_aids.len() * d);
        let mut pos_repo_ids = Vec::with_capacity(pos_idxs.len());
        for &pi in &pos_idxs {
            xp_data.extend_from_slice(states.mlp_in_row(anchors[pi].anchor_id, site_slot)?);
            pos_repo_ids.push(repo_ids_by_idx[pi]);
        }
        let mut xn_data = Vec::with_capacity(neg_aids.len() * d);
        for &ni in &neg_idxs {
            xn_data.extend_from_slice(states.mlp_in_row(anchors[ni].anchor_id, site_slot)?);
        }
        let x_pos = StateMatrix::try_new("d1_x_pos", pos_aids.len(), d, xp_data)?;
        let x_neg = StateMatrix::try_new("d1_x_neg", neg_aids.len(), d, xn_data)?;
        obligations.push(InklingFullStackSiteObligation {
            obligation_id: format!("d1_{}_v{chosen_visit}", options.target_bank.wire_key().replace(':', "_")),
            bank: options.target_bank,
            site,
            disposition,
            diode: DiodeTargets::default(),
            x_pos,
            x_neg,
            x_bg: x_bg.clone(),
            x_pos_other_passes,
            pos_group_ids: Some(pos_repo_ids),
            pair_midpoints: None,
            readout_w_down: readout_w_down.clone(),
            dynamic_outlier_k: Some(options.dynamic_outlier_k),
            post_conv_calibrated: options.post_conv_calibrated,
        });
    }

    for ob in &mut obligations {
        ob.readout_w_down = compute_d1_obligation_readout_w_down(
            ob.site,
            &pos_aids,
            &neg_aids,
            states,
            site_slot,
            skeleton,
            Some(&ob.x_pos),
            options.dynamic_outlier_k,
            options.target_logit_delta,
            ob.post_conv_calibrated,
        )?;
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
            let st_pos_aids: Vec<usize> = st_pos.iter().map(|&i| anchors[i].anchor_id).collect();
            let st_neg_aids: Vec<usize> = st_neg.iter().map(|&i| anchors[i].anchor_id).collect();
            let mut sp_d = Vec::with_capacity(st_pos.len() * d);
            let mut sp_g = Vec::with_capacity(st_pos.len());
            for &pi in &st_pos {
                sp_d.extend_from_slice(states.mlp_in_row(anchors[pi].anchor_id, site_slot)?);
                sp_g.push(repo_ids_by_idx[pi]);
            }
            let mut sn_d = Vec::with_capacity(st_neg.len() * d);
            for &ni in &st_neg {
                sn_d.extend_from_slice(states.mlp_in_row(anchors[ni].anchor_id, site_slot)?);
            }
            let role_xp = StateMatrix::try_new("d1_role_pos", st_pos.len(), d, sp_d)?;
            let st_w_down = compute_d1_obligation_readout_w_down(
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
            )?;
            obligations.push(InklingFullStackSiteObligation::role_slot(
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
            ));
        }
    }

    // 7. Leave-Repo-Out Vovk `(n + 1)` conformal CV across obligations with >= 2 disjoint repos:
    let mut conformal_reports = BTreeMap::new();
    for ob in &obligations {
        if let Some(ref p_repos) = ob.pos_group_ids {
            if p_repos.len() == ob.x_pos.nrows()
                && bg_repo_ids.len() == ob.x_bg.nrows()
                && can_run_leave_repo_out_cv(p_repos, &bg_repo_ids)
            {
                let rep = evaluate_conformal_diode_repo_cv(
                    &ob.x_pos,
                    p_repos,
                    &ob.x_neg,
                    &ob.x_bg,
                    &bg_repo_ids,
                    &ob.diode,
                    options.conformal_alpha,
                )?;
                conformal_reports.insert(ob.obligation_id.clone(), rep);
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
    let compiled = compile_inkling_full_stack_exo_manifest(
        &recipe,
        vocab_patches,
        skeleton.map(|s| &s.routers),
    )?;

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

    Ok(CompiledD1BundleOutput {
        manifest: compiled.manifest,
        slot_bundles: compiled.slot_bundles,
        channel_separability,
        conformal_reports,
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
    pub skeleton_simulation: SkeletonSimulationReport,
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
        .filter(|a| a.h0_pass == Some(true) && a.anchor_kind == "cot_end_handoff")
        .map(|a| a.anchor_id)
        .collect();
    if pos_cot_ids.is_empty() {
        pos_cot_ids = anchors
            .iter()
            .filter(|a| a.h0_pass == Some(true))
            .map(|a| a.anchor_id)
            .collect();
    }
    let neg_ids: Vec<usize> = anchors
        .iter()
        .filter(|a| a.h0_pass == Some(false))
        .map(|a| a.anchor_id)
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
        .filter(|a| a.h0_pass.is_none() || a.anchor_kind == "turn_open_think")
        .map(|a| a.anchor_id)
        .collect();
    if bg_ids.is_empty() {
        bg_ids = neg_ids.clone();
    }

    let candidate_alcoves: &[VerifiedQuietAlcove] =
        requested_alcoves.unwrap_or(&UPSTREAM_QUIET_ALCOVES);
    let mut obligations = Vec::new();
    let mut x_green_by_layer = BTreeMap::new();
    let mut x_bg_by_layer = BTreeMap::new();

    for &alcove in candidate_alcoves {
        let layer_idx = alcove.layer_index();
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
        if alcove.expert_index() >= base_rw.nrows() {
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
        let w_down_preconv = compute_d1_obligation_readout_w_down(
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
        )?;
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
        if let Some(qob) = obligations
            .iter()
            .find(|o| o.alcove.layer_index() == l && Some(o.alcove.expert_index()) == item.replaced_expert_index)
        {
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
        skeleton_simulation,
    })
}
