//! Runtime JSON wire format (`wire`) consumed by `scripts/portia_qwen_stdio_worker.py` and `portia-cli`.

use crate::error::V2CompilerError;
use crate::wire::audit::bridge::EpistemicBridgeAudit;
use crate::wire::audit::deltanet::DeltaNetControlAudit;
use crate::wire::audit::reflex::ReflexClampAudit;
pub mod audit;
pub mod deployment;
pub mod placement;
pub mod stage_replay;
pub mod fitting;
pub use portia_core::wire_layer as layer;
mod dark_frame;
pub mod manifest;
pub use dark_frame::{CoactiveFrameOperand,RailFramePlan,RailFrameRequest,DarkReadoutClaim, DarkWireId, OmegaDarkFrame, RailGuard, RailCapturePlan, RailCaptureRequest, RailConsumerWitness};
mod pin_intent;
pub use pin_intent::{FittedPinReceiver, FittedPinSlot, PinIntentSlot, PinIntentSpec, PinReadout, PulseDriver, RailInitPolicy};
pub mod receipt;

pub use self::layer::{
    banks_keyed_by_coord, banks_keyed_by_layer, banks_keyed_by_site, keyed_by_coord,
    keyed_by_layer, keyed_by_site, LayerMap, ManifestCoordKey, SiteMap, MAX_WIRE_LAYER_INDEX,
};
pub use self::manifest::{
    InklingBrakes, WireCartridgeManifest, WireCartridgeManifestJson, WireDeltaNetHeadGateBiasJson,
    WireRecurrentSpanGateJson, WireRecurrentSpanGatesJson, WireSiteCartridgeManifestJson,
};
pub use self::receipt::{
    ModeDecodeAudit, ReceiptAcceptanceSummary, ResidualSource, VerifiedModeDecodes,
};
use half::bf16;
use portia_core::exo::{INKLING_UNPADDED_VOCAB_SIZE, TOK_IMAGE_PLACEHOLDER};
use portia_core::PhysicalSlotSpan;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub use portia_core::{WireCartridgeHeader, TOTAL_RESERVED_SLOTS};

use safetensors_surgeon::LayerNativeMlpReplaceSpec;

/// Serde wire representation of [`LayerNativeMlpReplaceSpec`] serialized under
/// `"native_slot_replacements"` in native-width category v2 cartridge manifests.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireNativeMlpReplaceSpecJson {
    #[serde(alias = "layer_idx")]
    pub layer_index: usize,
    pub slot_indices: Vec<usize>,
    /// Shape `[slot_indices.len(), hidden_size]` row-major.
    pub gate_rows: Vec<f32>,
    /// Shape `[slot_indices.len(), hidden_size]` row-major.
    pub up_rows: Vec<f32>,
    /// Shape `[hidden_size, slot_indices.len()]` row-major.
    pub down_cols: Vec<f32>,
    /// SHA-256 witness over the pre-edit `(gate_row, up_row, down_col)` triplets on the host checkpoint (`Astra B11`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub expected_base_triplet_sha256: String,
}

impl From<WireNativeMlpReplaceSpecJson> for LayerNativeMlpReplaceSpec {
    fn from(wire: WireNativeMlpReplaceSpecJson) -> Self {
        Self {
            layer_index: wire.layer_index,
            slot_indices: wire.slot_indices,
            gate_rows: wire.gate_rows,
            up_rows: wire.up_rows,
            down_cols: wire.down_cols,
        }
    }
}

impl From<&LayerNativeMlpReplaceSpec> for WireNativeMlpReplaceSpecJson {
    fn from(spec: &LayerNativeMlpReplaceSpec) -> Self {
        Self {
            layer_index: spec.layer_index,
            slot_indices: spec.slot_indices.clone(),
            gate_rows: spec.gate_rows.clone(),
            up_rows: spec.up_rows.clone(),
            down_cols: spec.down_cols.clone(),
            expected_base_triplet_sha256: String::new(),
        }
    }
}

/// Physical writer whose signed effect was measured. A conditional brake owns
/// exactly two consecutive widened rows, beginning at its absolute slot index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum HeadwindTarget {
    NativeProjection,
    Conditional { mount: portia_core::MountPolicy, slot_lo: portia_core::PhysicalSlotIndex },
}

fn read_headwind_target<'de, D: serde::Deserializer<'de>>(d: D) -> Result<HeadwindTarget, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Wire { Target(HeadwindTarget), Legacy(bool) }
    match Wire::deserialize(d)? {
        Wire::Target(target) => Ok(target),
        Wire::Legacy(true) => Ok(HeadwindTarget::NativeProjection),
        Wire::Legacy(false) => Err(serde::de::Error::custom(
            "legacy conditional headwind lacks its measured mount and slot interval; recapture the brake",
        )),
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeadwindReplay {
    pub group_id: usize,
    pub native_executable_sha256: String,
    pub native_evidence_sha256: String,
    pub deployed_inputs_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeadwindAudit {
    #[serde(default)]
    pub executable_sha256: String,
    #[serde(default)]
    pub evidence_sha256: String,
    #[serde(default)]
    pub guard_twin_count: usize,
    #[serde(default)]
    pub guard_background_count: usize,
    #[serde(default)]
    pub min_guard_differential_push: f64,
    #[serde(alias = "native_projection", deserialize_with = "read_headwind_target")]
    pub target: HeadwindTarget,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replay: Option<HeadwindReplay>,
    pub layer: usize,
    pub channels: Vec<usize>,
    pub twin_count: usize,
    pub background_count: usize,
    pub differential_push: f64,
    pub max_background_l2: f64,
    pub epsilon_bg: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SaturatedMarginTurns {
    pub pivots: std::num::NonZeroUsize,
    pub min_degrees: f64,
    pub max_degrees: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MarginAssistAudit {
    #[serde(default)]
    pub executable_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bank: Option<portia_core::WireBankKey>,
    pub layer: usize,
    pub slot_lo: usize,
    pub requested_microturn_degrees: f64,
    pub saturated_turns: Option<SaturatedMarginTurns>,
    pub max_unsaturated_turn_degrees: f64,
    pub max_unsaturated_overshoot_degrees: f64,
    pub clear_pivots: usize,
    pub deficient_pivots: usize,
    pub released_rows: usize,
    pub max_relative_pivot_error: f64,
    pub max_relative_release: f64,
}

/// Hard runtime ceiling on widened MLP slots per layer (`128`).
pub const MAX_WIDENED_SLOTS: usize = TOTAL_RESERVED_SLOTS;

/// Default maximum background off-cursor SwiGLU leakage (`0.25` L2).
pub const DEFAULT_SWIGLU_LEAK_CEILING: f64 = 0.25;

/// Default post-`bf16` forbidden-subspace (`ker(Q_forb^T)`) `w_down` L2 leakage ceiling (`0.05` at `d <= 1024`).
pub const DEFAULT_POST_BF16_FORBIDDEN_LEAK_CEILING: f64 = 0.05;

/// Quantized `bf16` weights for a single SwiGLU neuron slot (`gate`, `up`, `down` $\in \mathbb{R}^d$).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompiledSlotBf16 {
    pub slot_offset: usize,
    pub w_gate: Vec<bf16>,
    pub w_up: Vec<bf16>,
    pub w_down: Vec<bf16>,
}

impl CompiledSlotBf16 {
    #[inline]
    #[must_use]
    pub fn hidden_dim(&self) -> usize {
        self.w_gate.len()
    }

    /// Evaluate exact `bf16` pre-SiLU gate and post-SwiGLU scalar activation on `x` (`&[f64]`).
    #[must_use]
    pub fn eval_gate_and_act(&self, x: &[f64]) -> (f64, f64) {
        let wg: Vec<f64> = self.w_gate.iter().map(|v| v.to_f64()).collect();
        let wu: Vec<f64> = self.w_up.iter().map(|v| v.to_f64()).collect();
        let dot = |weights: &[f64]| {
            debug_assert_eq!(weights.len(), x.len());
            weights.iter().zip(x).map(|(a, b)| a * b).sum::<f64>()
        };
        let g = dot(&wg);
        let u = dot(&wu);
        (g, silu_f64(g) * u)
    }
}

fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn is_false(v: &bool) -> bool {
    !*v
}

const fn default_gate_softcap() -> f32 {
    4.0
}

const fn default_up_softcap() -> f32 {
    25.0
}

/// Softcap parameters for `Inkling2LoopSoftcappedSwiGLU` (`(gate_cap * tanh(g / gate_cap)) * sigmoid(g) * (up_cap * tanh(u / up_cap))`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WireSoftcapSpec {
    #[serde(default = "default_gate_softcap")]
    pub gate_softcap: f32,
    #[serde(default = "default_up_softcap")]
    pub up_softcap: f32,
}

impl Default for WireSoftcapSpec {
    fn default() -> Self {
        Self {
            gate_softcap: default_gate_softcap(),
            up_softcap: default_up_softcap(),
        }
    }
}

impl WireSoftcapSpec {
    pub fn verify(&self) -> Result<(), V2CompilerError> {
        if !self.gate_softcap.is_finite()
            || !self.up_softcap.is_finite()
            || self.gate_softcap <= 0.0
            || self.up_softcap <= 0.0
        {
            return Err(V2CompilerError::WireIntegrity(format!(
                "invalid WireSoftcapSpec: gate_softcap={} up_softcap={} (both must be finite and > 0)",
                self.gate_softcap, self.up_softcap
            )));
        }
        Ok(())
    }
}

/// Untied zero-resize vocabulary row patch (`embed.weight[token_id]` and optional `unembed.weight[token_id]`)
/// for `Inkling-2-Mini` `< 200_058` ISA opcodes and inbound supervision role envelopes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireVocabChannelPatchJson {
    pub label: String,
    pub token_id: u32,
    pub token_str: String,
    pub donor_token_id: u32,
    pub embed_row: Vec<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unembed_row: Option<Vec<f32>>,
}

impl WireVocabChannelPatchJson {
    /// Validate bounds (`< 200_058`, rejecting `200_054` `TOK_IMAGE_PLACEHOLDER`), uniqueness,
    /// vector dimensionality against `inferred_d`, and IEEE-754 finiteness.
    pub fn verify_integrity(
        &self,
        inferred_d: &mut Option<usize>,
        seen_token_ids: &mut BTreeSet<u32>,
    ) -> Result<(), V2CompilerError> {
        let limit = INKLING_UNPADDED_VOCAB_SIZE as u32;
        if self.label.trim().is_empty() || self.token_str.trim().is_empty() {
            return Err(V2CompilerError::WireIntegrity(
                "WireVocabChannelPatchJson label and token_str must be non-empty".to_string(),
            ));
        }
        if self.token_id == TOK_IMAGE_PLACEHOLDER {
            return Err(V2CompilerError::WireIntegrity(format!(
                "vocab_patches entry {:?} targets reserved TOK_IMAGE_PLACEHOLDER ({TOK_IMAGE_PLACEHOLDER})",
                self.label
            )));
        }
        if self.token_id >= limit {
            return Err(V2CompilerError::WireIntegrity(format!(
                "vocab_patches entry {:?} token_id={} out of [0, {limit})",
                self.label, self.token_id
            )));
        }
        if self.donor_token_id == TOK_IMAGE_PLACEHOLDER || self.donor_token_id >= limit {
            return Err(V2CompilerError::WireIntegrity(format!(
                "vocab_patches entry {:?} invalid donor_token_id={} (must be < {limit} and != {TOK_IMAGE_PLACEHOLDER})",
                self.label, self.donor_token_id
            )));
        }
        if !seen_token_ids.insert(self.token_id) {
            return Err(V2CompilerError::WireIntegrity(format!(
                "duplicate vocab_patches token_id={}",
                self.token_id
            )));
        }
        if self.embed_row.is_empty() {
            return Err(V2CompilerError::WireIntegrity(format!(
                "vocab_patches entry {:?} carries an empty embed_row",
                self.label
            )));
        }
        let d = *inferred_d.get_or_insert(self.embed_row.len());
        if self.embed_row.len() != d {
            return Err(V2CompilerError::DimensionMismatch {
                context: "WireVocabChannelPatchJson::embed_row",
                expected: d,
                actual: self.embed_row.len(),
            });
        }
        if self.embed_row.iter().any(|v| !v.is_finite()) {
            return Err(V2CompilerError::NonFiniteValue {
                context: "WireVocabChannelPatchJson::embed_row",
            });
        }
        if let Some(u_row) = &self.unembed_row {
            if u_row.len() != d {
                return Err(V2CompilerError::DimensionMismatch {
                    context: "WireVocabChannelPatchJson::unembed_row",
                    expected: d,
                    actual: u_row.len(),
                });
            }
            if u_row.iter().any(|v| !v.is_finite()) {
                return Err(V2CompilerError::NonFiniteValue {
                    context: "WireVocabChannelPatchJson::unembed_row",
                });
            }
        }
        Ok(())
    }
}

/// Default per-pass loop multiplier `[1.0, 1.0, 1.0]` across recurrent passes `0..3`.
pub const DEFAULT_PASS_SCALE: [f32; 3] = [1.0, 1.0, 1.0];

const fn default_pass_scale() -> [f32; 3] {
    DEFAULT_PASS_SCALE
}

fn is_default_pass_scale(v: &[f32; 3]) -> bool {
    *v == DEFAULT_PASS_SCALE
}

/// Wire entry for physical widened MLP range `[slot_lo .. slot_hi)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "SlotEntryFields")]
pub struct WireSlotEntryJson {
    pub slot_lo: usize,
    pub slot_hi: usize,
    pub w_gate: Vec<Vec<f32>>,
    pub w_up: Vec<Vec<f32>>,
    pub w_down: Vec<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub router_weights: Option<Vec<Vec<f32>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub router_biases: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub post_conv_calibrated: bool,
    #[serde(
        default = "default_pass_scale",
        skip_serializing_if = "is_default_pass_scale"
    )]
    pub pass_scale: [f32; 3],
}

#[derive(Deserialize)]
struct SlotEntryFields {
    slot_lo: usize,
    slot_hi: usize,
    w_gate: Vec<Vec<f32>>,
    w_up: Vec<Vec<f32>>,
    w_down: Vec<Vec<f32>>,
    router_weights: Option<Vec<Vec<f32>>>,
    router_biases: Option<Vec<f32>>,
    #[serde(default)]
    post_conv_calibrated: bool,
    #[serde(default = "default_pass_scale")]
    pass_scale: [f32; 3],
}

impl TryFrom<SlotEntryFields> for WireSlotEntryJson {
    type Error = V2CompilerError;

    fn try_from(fields: SlotEntryFields) -> Result<Self, Self::Error> {
        let entry = Self {
            slot_lo: fields.slot_lo,
            slot_hi: fields.slot_hi,
            w_gate: fields.w_gate,
            w_up: fields.w_up,
            w_down: fields.w_down,
            router_weights: fields.router_weights,
            router_biases: fields.router_biases,
            post_conv_calibrated: fields.post_conv_calibrated,
            pass_scale: fields.pass_scale,
        };
        entry.routed_slot_gate()?;
        Ok(entry)
    }
}

impl Default for WireSlotEntryJson {
    fn default() -> Self {
        Self {
            slot_lo: 0,
            slot_hi: 0,
            w_gate: Vec::new(),
            w_up: Vec::new(),
            w_down: Vec::new(),
            router_weights: None,
            router_biases: None,
            post_conv_calibrated: false,
            pass_scale: DEFAULT_PASS_SCALE,
        }
    }
}

/// Coupled post-sigmoid MoE router gate `(weights, biases)` for a [`WireSlotEntryJson`] span,
/// pairing `router_weights` (`[span, d]`) with `router_biases` (`[span]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutedSlotGate<'a> {
    pub weights: &'a [Vec<f32>],
    pub biases: &'a [f32],
}

/// Exact `bf16`-quantized forward evaluation of a [`WireSlotEntryJson`] block on $\mathbf{x} \in \mathbb{R}^d$.
#[derive(Debug, Clone, PartialEq)]
pub struct SlotEvalBf16 {
    pub pre_silu_gates: Vec<f64>,
    pub post_swiglu_acts: Vec<f64>,
    pub delta_h: Vec<f64>,
}

impl WireSlotEntryJson {
    /// Width of the physical MLP slot range `[slot_lo .. slot_hi)`.
    #[inline]
    #[must_use]
    pub const fn slot_span(&self) -> usize {
        self.slot_hi.saturating_sub(self.slot_lo)
    }

    /// Validated non-empty [`PhysicalSlotSpan`] `[slot_lo .. slot_hi)` (`slot_lo < slot_hi`).
    pub fn physical_slot_span(&self) -> Result<PhysicalSlotSpan, V2CompilerError> {
        PhysicalSlotSpan::try_from_lo_hi(self.slot_lo, self.slot_hi)
            .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))
    }

    /// Coupled post-sigmoid MoE router gate view when present, rejecting half-populated
    /// `(Some, None)` / `(None, Some)` states fail-closed.
    pub fn routed_slot_gate(&self) -> Result<Option<RoutedSlotGate<'_>>, V2CompilerError> {
        match (&self.router_weights, &self.router_biases) {
            (Some(weights), Some(biases)) => Ok(Some(RoutedSlotGate { weights, biases })),
            (None, None) => Ok(None),
            (Some(_), None) | (None, Some(_)) => Err(V2CompilerError::WireIntegrity(
                "WireSlotEntryJson must specify both router_weights and router_biases or neither"
                    .to_string(),
            )),
        }
    }

    /// Evaluate exact `bf16`-quantized `(pre_silu_gates, post_swiglu_acts, delta_h)` on `x` (`&[f64]`).
    ///
    /// Fails closed if `self` carries MoE router gate weights/biases (`routed_slot_gate()?.is_some()`),
    /// preventing routed expert slots from being silently evaluated as dense un-routed `SwiGLU` slots.
    pub fn eval_gates_acts_and_delta_h(&self, x: &[f64]) -> Result<SlotEvalBf16, V2CompilerError> {
        let d = x.len();
        self.verify_dimensions(d)?;
        if self.routed_slot_gate()?.is_some() {
            return Err(V2CompilerError::WireIntegrity(format!(
                "eval_gates_acts_and_delta_h cannot evaluate routed MoE slot [{}, {}) as a dense SwiGLU slot",
                self.slot_lo, self.slot_hi
            )));
        }
        let span = self.slot_span();
        let x_bf16 = x
            .iter()
            .map(|&v| bf16::from_f64(v).to_f64())
            .collect::<Vec<_>>();
        let mut pre_silu_gates = Vec::with_capacity(span);
        let mut post_swiglu_acts = Vec::with_capacity(span);
        for (wg_row, wu_row) in self.w_gate.iter().zip(&self.w_up).take(span) {
            let gk: f64 = wg_row
                .iter()
                .zip(&x_bf16)
                .map(|(&w, &xv)| bf16::from_f32(w).to_f64() * xv)
                .sum();
            let uk: f64 = wu_row
                .iter()
                .zip(&x_bf16)
                .map(|(&w, &xv)| bf16::from_f32(w).to_f64() * xv)
                .sum();
            pre_silu_gates.push(gk);
            post_swiglu_acts.push(silu_f64(gk) * uk);
        }
        let mut delta_h = vec![0.0_f64; d];
        for (r, wd_row) in self.w_down.iter().enumerate().take(d) {
            let mut acc = 0.0_f64;
            for (&act_k, &wd_rk) in post_swiglu_acts.iter().zip(wd_row.iter()).take(span) {
                acc += act_k * bf16::from_f32(wd_rk).to_f64();
            }
            delta_h[r] = acc;
        }
        Ok(SlotEvalBf16 {
            pre_silu_gates,
            post_swiglu_acts,
            delta_h,
        })
    }

    /// Evaluate exact `bf16`-quantized SwiGLU residual output delta $\Delta\mathbf{h} \in \mathbb{R}^d$ on `x`.
    pub fn eval_delta_h(&self, x: &[f64]) -> Result<Vec<f64>, V2CompilerError> {
        self.eval_gates_acts_and_delta_h(x).map(|ev| ev.delta_h)
    }

    /// Verify `(span, d)` dimensions on `w_gate`, `w_up`, `(d, span)` on `w_down`,
    /// and optional Inkling post-sigmoid `router_weights` / `router_biases`.
    pub fn verify_dimensions(&self, expected_dim: usize) -> Result<(), V2CompilerError> {
        let span = self
            .physical_slot_span()
            .map(|s| s.count().get())
            .unwrap_or(0);
        if span == 0 || self.w_gate.len() != span || self.w_up.len() != span {
            return Err(V2CompilerError::WireIntegrity(format!(
                "invalid slot span [{}, {}): gate_rows={}, up_rows={}",
                self.slot_lo,
                self.slot_hi,
                self.w_gate.len(),
                self.w_up.len()
            )));
        }
        if self.w_down.len() != expected_dim {
            return Err(V2CompilerError::DimensionMismatch {
                context: "WireSlotEntryJson::w_down",
                expected: expected_dim,
                actual: self.w_down.len(),
            });
        }
        for r in self.w_gate.iter().chain(self.w_up.iter()) {
            if r.len() != expected_dim {
                return Err(V2CompilerError::DimensionMismatch {
                    context: "WireSlotEntryJson::w_gate/w_up",
                    expected: expected_dim,
                    actual: r.len(),
                });
            }
            if r.iter().any(|v| !v.is_finite()) {
                return Err(V2CompilerError::NonFiniteValue {
                    context: "WireSlotEntryJson::w_gate/w_up",
                });
            }
        }
        for r in &self.w_down {
            if r.len() != span {
                return Err(V2CompilerError::DimensionMismatch {
                    context: "WireSlotEntryJson::w_down_cols",
                    expected: span,
                    actual: r.len(),
                });
            }
            if r.iter().any(|v| !v.is_finite()) {
                return Err(V2CompilerError::NonFiniteValue {
                    context: "WireSlotEntryJson::w_down",
                });
            }
        }
        if let Some(gate) = self.routed_slot_gate()? {
            if gate.weights.len() != span {
                return Err(V2CompilerError::DimensionMismatch {
                    context: "WireSlotEntryJson::router_weights_rows",
                    expected: span,
                    actual: gate.weights.len(),
                });
            }
            for r in gate.weights {
                if r.len() != expected_dim {
                    return Err(V2CompilerError::DimensionMismatch {
                        context: "WireSlotEntryJson::router_weights",
                        expected: expected_dim,
                        actual: r.len(),
                    });
                }
                if r.iter().any(|v| !v.is_finite()) {
                    return Err(V2CompilerError::NonFiniteValue {
                        context: "WireSlotEntryJson::router_weights",
                    });
                }
            }
            if gate.biases.len() != span {
                return Err(V2CompilerError::DimensionMismatch {
                    context: "WireSlotEntryJson::router_biases",
                    expected: span,
                    actual: gate.biases.len(),
                });
            }
            if gate.biases.iter().any(|v| !v.is_finite()) {
                return Err(V2CompilerError::NonFiniteValue {
                    context: "WireSlotEntryJson::router_biases",
                });
            }
        }
        if self.pass_scale.iter().any(|v| !v.is_finite()) {
            return Err(V2CompilerError::NonFiniteValue {
                context: "WireSlotEntryJson::pass_scale",
            });
        }
        if self.pass_scale.iter().any(|&v| v < 0.0) {
            return Err(V2CompilerError::WireIntegrity(format!(
                "WireSlotEntryJson::pass_scale {:?} must have non-negative multipliers",
                self.pass_scale
            )));
        }
        Ok(())
    }

    /// Pack a contiguous slice of `CompiledSlotBf16` into a single `WireSlotEntryJson` block.
    pub fn from_contiguous_slots(
        slots: &[CompiledSlotBf16],
        base_intermediate_size: usize,
    ) -> Result<Self, V2CompilerError> {
        let Some(first) = slots.first() else {
            return Err(V2CompilerError::WireIntegrity(
                "cannot pack empty CompiledSlotBf16 slice".to_string(),
            ));
        };
        let (d, span) = (first.hidden_dim(), slots.len());
        for (i, s) in slots.iter().enumerate() {
            if s.slot_offset != first.slot_offset + i {
                return Err(V2CompilerError::WireIntegrity(format!(
                    "non-contiguous slot offsets: expected {}, got {}",
                    first.slot_offset + i,
                    s.slot_offset
                )));
            }
            if s.hidden_dim() != d || s.w_up.len() != d || s.w_down.len() != d {
                return Err(V2CompilerError::DimensionMismatch {
                    context: "WireSlotEntryJson::from_contiguous_slots",
                    expected: d,
                    actual: s.hidden_dim(),
                });
            }
        }
        let w_gate = slots
            .iter()
            .map(|s| s.w_gate.iter().map(|v| v.to_f32()).collect())
            .collect();
        let w_up = slots
            .iter()
            .map(|s| s.w_up.iter().map(|v| v.to_f32()).collect())
            .collect();
        let w_down = (0..d)
            .map(|r| slots.iter().map(|s| s.w_down[r].to_f32()).collect())
            .collect();
        Ok(Self {
            slot_lo: base_intermediate_size + first.slot_offset,
            slot_hi: base_intermediate_size + first.slot_offset + span,
            w_gate,
            w_up,
            w_down,
            router_weights: None,
            router_biases: None,
            post_conv_calibrated: false,
            pass_scale: DEFAULT_PASS_SCALE,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct WireBisimulationReceipt {
    pub headwind_audits: Vec<HeadwindAudit>,
    pub margin_assists: Vec<MarginAssistAudit>,
    pub total_leaves_verified: usize,
    pub positive_rows_checked: usize,
    pub negative_rows_checked: usize,
    pub min_positive_gate_pre_silu: f64,
    pub max_negative_gate_pre_silu: f64,
    pub max_negative_swiglu_leak_l2: f64,
    pub leak_ceiling: f64,
    pub min_positive_chordal_cosine: f64,
    pub mode_decode: ModeDecodeAudit,
    pub residual_source: ResidualSource,
    pub post_bf16_forbidden_leak_rad: Option<f64>,
    pub post_bf16_forbidden_leak_tan: Option<f64>,
    pub epistemic_bridges: Vec<EpistemicBridgeAudit>,
    pub deltanet_controls: Vec<DeltaNetControlAudit>,
    pub reflex_clamps: Vec<ReflexClampAudit>,
}

impl WireBisimulationReceipt {
    /// Compute the authoritative acceptance summary across gate, leakage, mode-decode, and all organ sub-audits.
    #[must_use]
    pub fn compute_acceptance(&self) -> ReceiptAcceptanceSummary {
        self::receipt::compute_receipt_acceptance(self)
    }

    /// Authoritative pass verdict derived directly from `self.compute_acceptance().all_passed()`.
    #[inline]
    #[must_use]
    pub fn bisimulation_holds(&self) -> bool {
        self.compute_acceptance().all_passed()
    }
}
