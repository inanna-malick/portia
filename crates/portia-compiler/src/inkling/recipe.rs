//! Inkling's two-tier `Exo` cartridge recipe builder (`inkling::recipe`):
//! 1. **`OrientTrunk` stays laminar `W_0`** (`0` `OrientTrunk` MLP slots!) powered by the `16+1`
//!    untied `vocab_patches` + `\nNext: <op>` thinking anchor.
//! 2. **`layers.23` (`LayerIndex(23)`) `ExoPayload(ch)` slots** (`ExoPayload:fold`, `ExoPayload:commit`,
//!    `ExoPayload:fork`, `ExoPayload:rewind`, or caller-supplied `ExoChannel` starter-token contrasts)
//!    compiled with `SoftcappedSwiGLU` Zener diodes + post-sigmoid `router_weights` / `router_biases`.

use super::jacobian::{
    compute_coda_l23_readout_target, weighted_rms_norm, CodaReadoutOptions, ShortConvWeights,
};
use super::router_and_diode::{
    compile_inkling_zener_diode_slot, CompiledInklingSlotBundle, DiodeTargets,
};
use super::{
    InklingCheckpointExportPlan, InklingCompilerError, InklingWidenedExpertSlot,
    InklingWidenedExpertSpec, EMPIRICAL_OUTLIER_COORDS, INKLING_CODA_FINAL_LAYER,
    INKLING_HIDDEN_SIZE, INKLING_MOE_INTERMEDIATE_SIZE,
};
use crate::model_identity::INKLING_2_MINI_MODEL_ID;
use crate::numerics::{dot_f64, StateMatrix};
use crate::wire::{
    WireCartridgeHeader, WireCartridgeManifestJson, WireSlotEntryJson, WireSoftcapSpec,
    WireVocabChannelPatchJson, MAX_WIDENED_SLOTS,
};
use portia_core::exo::{ExoChannel, INKLING_UNPADDED_VOCAB_SIZE, TOK_IMAGE_PLACEHOLDER};
use portia_core::{CartridgeBank, LayerIndex, WireBankKey};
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

/// Captured `layers.23` MLP activations and precompensated `w_down` target for an `ExoPayload(ch)` slot.
#[derive(Debug, Clone, PartialEq)]
pub struct ExoPayloadLayer23Capture {
    pub x23_pos: StateMatrix,
    pub x23_neg: StateMatrix,
    pub x23_bg: StateMatrix,
    pub pos_group_ids: Option<Vec<usize>>,
    pub readout_w_down: Vec<f64>,
    pub post_conv_calibrated: bool,
}

impl ExoPayloadLayer23Capture {
    /// Compute `readout_w_down` directly via [`compute_coda_l23_readout_target`] (nullspace of
    /// `protected_queries` + `outlier_coords`, `ShortConv` `(1 + w_conv[:, 3]) / sqrt(5)` cursor gain).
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
        let opts = CodaReadoutOptions {
            target_logit_delta: contrast.target_logit_delta,
            outlier_coords: outlier_coords.to_vec(),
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
        Ok(Self {
            x23_pos,
            x23_neg,
            x23_bg,
            pos_group_ids,
            readout_w_down: target.w_down,
            post_conv_calibrated: opts.precompensate_sconv,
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

    let export_plan = build_inkling_export_plan(&manifest, pad_experts_to_multiple)?;
    Ok(CompiledInklingExoManifest {
        manifest,
        payload_bundles,
        export_plan,
    })
}

/// Lower a validated `Inkling-2-Mini` [`WireCartridgeManifestJson`] into an [`InklingCheckpointExportPlan`]
/// (`128 -> 128 + K` routed experts + untied `vocab_patches`) ready for `safetensors-surgeon`.
pub fn build_inkling_export_plan(
    manifest: &WireCartridgeManifestJson,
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
                let w_down_col: Vec<f32> = (0..hidden_size).map(|r| entry.w_down[r][s]).collect();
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
                        post_conv_calibrated: entry.post_conv_calibrated,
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
