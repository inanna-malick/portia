//! Inkling's two-tier `Exo` cartridge recipe builder (`inkling::recipe`):
//! 1. **`OrientTrunk` stays laminar `W_0`** (`0` `OrientTrunk` MLP slots!) powered by the `16+1`
//!    untied `vocab_patches` + `\nNext: <op>` thinking anchor.
//! 2. **`layers.23` (`LayerIndex(23)`) `ExoPayload(ch)` slots** (`ExoPayload:fold`, `ExoPayload:commit`,
//!    `ExoPayload:fork`, `ExoPayload:rewind`, or caller-supplied `ExoChannel` starter-token contrasts)
//!    compiled with `SoftcappedSwiGLU` Zener diodes + post-sigmoid `router_weights` / `router_biases`.

use super::jacobian::{
    compute_coda_l23_readout_target, merge_outlier_coords_with_empirical,
    project_orthogonal_two_pass, unweighted_rms_norm, weighted_rms_norm, CodaReadoutOptions,
    ShortConvWeights, MIN_STATIC_SCONV_CURSOR_GAIN,
};
use super::router_and_diode::{
    compile_inkling_zener_diode_slot, slice_rows, CompiledInklingSlotBundle, DiodeTargets,
};
use super::{
    InklingCheckpointExportPlan, InklingCompilerError, InklingWidenedExpertSlot,
    InklingWidenedExpertSpec, EMPIRICAL_OUTLIER_COORDS, INKLING_CODA_FINAL_LAYER,
    INKLING_HIDDEN_SIZE, INKLING_MOE_INTERMEDIATE_SIZE,
};
use crate::model_identity::INKLING_2_MINI_MODEL_ID;
use crate::numerics::{dot_f64, StateMatrix};
use crate::wire::{
    SiteMap, WireCartridgeHeader, WireCartridgeManifestJson, WireSiteCartridgeManifestJson,
    WireSlotEntryJson, WireSoftcapSpec, WireVocabChannelPatchJson, DEFAULT_PASS_SCALE,
    MAX_WIDENED_SLOTS,
};
use portia_core::exo::{ExoChannel, INKLING_UNPADDED_VOCAB_SIZE, TOK_IMAGE_PLACEHOLDER};
use portia_core::{
    CartridgeBank, ExoRoleStance, LayerIndex, LoopSiteCoord, RecurrentLoopTopology, WireBankKey,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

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

/// Lower a validated `Inkling-2-Mini` [`WireCartridgeManifestJson`] into an [`InklingCheckpointExportPlan`]
/// (`128 -> 128 + K` routed experts + untied `vocab_patches`) when all routed entries are already pre-conv
/// calibrated (`post_conv_calibrated == false`). Fails closed if any routed entry has `post_conv_calibrated == true`
/// without `ShortConv` weights; use [`build_inkling_export_plan_with_shortconv`] to lower post-conv sidecars.
pub fn build_inkling_export_plan(
    manifest: &WireCartridgeManifestJson,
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

/// Lower a validated `Inkling-2-Mini` [`WireCartridgeManifestJson`] into an [`InklingCheckpointExportPlan`]:
/// - Pre-conv entries (`post_conv_calibrated == false`) already carry `/ g_i`-precompensated `w_down`.
/// - Post-conv entries (`post_conv_calibrated == true`, storing $\Delta h \in \ker(Q_{\text{causal}})$ directly)
///   guard/zero coordinates with `|g_i| < 1e-3` **before** nullspace projection against `protected_queries_by_layer`
///   and divide remaining coordinates by `g_i = (1 + w_conv[:, 3]) / sqrt(5)`, emitting `post_conv_calibrated: false`
///   static `.safetensors` MoE slots with `0` singular-tap blowup.
pub fn build_inkling_export_plan_with_shortconv(
    manifest: &WireCartridgeManifestJson,
    sconv_by_layer: Option<&BTreeMap<usize, ShortConvWeights>>,
    protected_queries_by_layer: Option<&BTreeMap<usize, StateMatrix>>,
    outlier_coords: &[usize],
    pad_to_multiple: Option<usize>,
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
        .ok_or(InklingCompilerError::EmptyInput {
            context: "build_inkling_export_plan::hidden_size",
        })?;

    let mut appended_experts = Vec::new();
    let iter_entries =
        manifest
            .permanent_static
            .iter()
            .map(|(lk, es)| ("UnifiedStatic", lk.get(), es))
            .chain(manifest.banks.iter().flat_map(|(bk, lmap)| {
                lmap.iter().map(move |(lk, es)| (bk.as_str(), lk.get(), es))
            }));

    for (bank_label, layer_idx, entries) in iter_entries {
        for entry in entries {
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

    Ok(InklingCheckpointExportPlan {
        model_id,
        hidden_size,
        moe_intermediate_size: manifest.base_intermediate_size,
        appended_experts,
        vocab_patches: manifest.vocab_patches.clone(),
        pad_to_multiple,
        dead_pad_router_bias: -10.0,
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
