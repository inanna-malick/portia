//! High-level `Inkling-2-Mini` (`Inkling2Loop`) 3D MoE widening and untied vocabulary
//! patch planner lowering into a streaming [`CheckpointPatchPlan`].

use crate::inkling::alcove::{
    lower_l23_attention_geodesic_patch, verify_modula_vocab_patch_norms, L23AttentionGeodesicPatchSpec,
};
use crate::inkling::mxfp8::{quantize_mxfp8_1x32_into, MXFP8_BLOCK_SIZE, MXFP8_NEUTRAL_SCALE_E8M0};
use crate::read::load_checkpoint_headers;
use crate::{
    CheckpointPatchPlan, ConfigNumExpertsUpdate, OutputStrategy, RawSliceFill, RowFill, SurgeonError,
    TensorEdit,
};
use half::{bf16, f16};
use safetensors::{tensor::TensorInfo, Dtype};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;
use std::path::Path;

/// Tensor-key naming convention across raw Thinking Machines and HuggingFace checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InklingKeyLayout {
    /// Raw Thinking Machines checkpoint (`model.llm.layers.{i}.mlp.*`, `model.llm.{embed,unembed}.weight`).
    TmlRaw,
    /// HuggingFace multimodal VLM (`model.language_model.layers.{i}.mlp.*`,
    /// `model.language_model.embed_tokens.weight`, `lm_head.weight`).
    HfConditionalGen,
    /// HuggingFace text-only CausalLM (`model.layers.{i}.mlp.*`, `model.embed_tokens.weight`, `lm_head.weight`).
    HfCausalLm,
}

impl InklingKeyLayout {
    #[inline]
    #[must_use]
    pub const fn layer_prefix(self) -> &'static str {
        match self {
            Self::TmlRaw => "model.llm.layers",
            Self::HfConditionalGen => "model.language_model.layers",
            Self::HfCausalLm => "model.layers",
        }
    }

    #[inline]
    #[must_use]
    pub const fn vocab_keys(self) -> (&'static str, &'static str) {
        match self {
            Self::TmlRaw => ("model.llm.embed.weight", "model.llm.unembed.weight"),
            Self::HfConditionalGen => ("model.language_model.embed_tokens.weight", "lm_head.weight"),
            Self::HfCausalLm => ("model.embed_tokens.weight", "lm_head.weight"),
        }
    }
}

/// Detect the [`InklingKeyLayout`] from checkpoint tensor names (`model.safetensors.index.json` or shard headers).
pub fn detect_inkling_key_layout<'a>(
    tensor_names: impl IntoIterator<Item = &'a str>,
) -> Result<InklingKeyLayout, SurgeonError> {
    for key in tensor_names {
        if key.starts_with("model.language_model.layers.")
            || key == "model.language_model.embed_tokens.weight"
        {
            return Ok(InklingKeyLayout::HfConditionalGen);
        }
        if key.starts_with("model.llm.layers.")
            || key == "model.llm.embed.weight"
            || key == "model.llm.unembed.weight"
        {
            return Ok(InklingKeyLayout::TmlRaw);
        }
        if key.starts_with("model.layers.") || key == "model.embed_tokens.weight" {
            return Ok(InklingKeyLayout::HfCausalLm);
        }
    }
    Err(SurgeonError::ConfigMismatch(
        "could not detect Inkling2Loop tensor key layout from checkpoint".into(),
    ))
}

/// Row packing along axis 1 (`2 * moe_inter`) of `gate_up_proj` / `w13_weight`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GateUpPacking {
    /// Automatically choose `InterleavedPairs` for raw `w13_weight` tensors (which `transformers`
    /// de-interleaves via `Interleave(dim=1)` on load) and `ConcatenatedHalves` for `gate_up_proj*`.
    #[default]
    AutoFromCheckpoint,
    /// `[gate_0..gate_{I-1}, up_0..up_{I-1}]`: slice `s` writes `gate` at row `s` and `up` at row `I + s`.
    ConcatenatedHalves,
    /// `[gate_0, up_0, gate_1, up_1, ...]`: slice `s` writes `gate` at row `2 * s` and `up` at row `2 * s + 1`.
    InterleavedPairs,
}

impl GateUpPacking {
    #[inline]
    #[must_use]
    pub(super) fn resolve(self, gu_data_key: &str) -> ResolvedGateUpPacking {
        match self {
            Self::ConcatenatedHalves => ResolvedGateUpPacking::ConcatenatedHalves,
            Self::InterleavedPairs => ResolvedGateUpPacking::InterleavedPairs,
            Self::AutoFromCheckpoint => {
                if gu_data_key.contains(".w13_weight") {
                    ResolvedGateUpPacking::InterleavedPairs
                } else {
                    ResolvedGateUpPacking::ConcatenatedHalves
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ResolvedGateUpPacking {
    ConcatenatedHalves,
    InterleavedPairs,
}

/// Untied zero-resize vocabulary row replacement (`token_id < 200_058`, `token_id != 200_054` enforced by [`crate::inkling::ExoPatchableTokenId`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VocabRowPatchSpec {
    pub token_id: crate::inkling::ExoPatchableTokenId,
    /// Replacement row in `embed.weight` / `embed_tokens.weight` (`len == hidden_size`).
    pub embed_row: Vec<f32>,
    /// Optional replacement row in `unembed.weight` / `lm_head.weight` (`len == hidden_size`).
    pub unembed_row: Option<Vec<f32>>,
}

/// Expert weight slices for [`InklingLayerExpertSpec`].
#[derive(Debug, Clone, PartialEq)]
pub enum InklingExpertPayload {
    /// Packs one compiled Zener-diode slot into slice `0` of each appended expert (`1..moe_inter` zeroed).
    SingleSlotPerExpert {
        /// Shape `[num_layer_experts, hidden_size]` row-major.
        w_gate: Vec<f32>,
        /// Shape `[num_layer_experts, hidden_size]` row-major.
        w_up: Vec<f32>,
        /// Shape `[hidden_size, num_layer_experts]` row-major (matching `LayerMlpAppendSpec::down_cols`).
        w_down_cols: Vec<f32>,
    },
    /// Packs `active_slices` (`1 <= active_slices <= moe_inter`) into slices `0..active_slices` of each expert.
    MultiSlicePerExpert {
        active_slices: NonZeroUsize,
        /// Shape `[num_layer_experts, active_slices, hidden_size]` row-major.
        w_gate: Vec<f32>,
        /// Shape `[num_layer_experts, active_slices, hidden_size]` row-major.
        w_up: Vec<f32>,
        /// Shape `[num_layer_experts, hidden_size, active_slices]` row-major (`down_proj[e, r, s]`).
        w_down: Vec<f32>,
    },
}

/// Compiled MoE experts and post-sigmoid router rows to append onto one target layer (`20..23`).
#[derive(Debug, Clone, PartialEq)]
pub struct InklingLayerExpertSpec {
    pub layer_index: usize,
    /// Shape `[num_layer_experts, hidden_size]` row-major.
    pub router_rows: Vec<f32>,
    /// Shape `[num_layer_experts]` post-sigmoid `e_score_correction_bias` values.
    pub router_biases: Vec<f32>,
    pub payload: InklingExpertPayload,
}

impl InklingLayerExpertSpec {
    /// Construct a single-slot-per-expert specification (`w_gate: [K, d]`, `w_up: [K, d]`, `w_down_cols: [d, K]`).
    #[must_use]
    pub fn single_slot(
        layer_index: usize,
        router_rows: Vec<f32>,
        router_biases: Vec<f32>,
        w_gate: Vec<f32>,
        w_up: Vec<f32>,
        w_down_cols: Vec<f32>,
    ) -> Self {
        Self {
            layer_index,
            router_rows,
            router_biases,
            payload: InklingExpertPayload::SingleSlotPerExpert {
                w_gate,
                w_up,
                w_down_cols,
            },
        }
    }

    /// Construct a multi-slice-per-expert specification (`active_slices <= moe_inter`).
    #[must_use]
    pub fn multi_slice(
        layer_index: usize,
        active_slices: NonZeroUsize,
        router_rows: Vec<f32>,
        router_biases: Vec<f32>,
        w_gate: Vec<f32>,
        w_up: Vec<f32>,
        w_down: Vec<f32>,
    ) -> Self {
        Self {
            layer_index,
            router_rows,
            router_biases,
            payload: InklingExpertPayload::MultiSlicePerExpert {
                active_slices,
                w_gate,
                w_up,
                w_down,
            },
        }
    }
}

/// High-level builder for `Inkling-2-Mini` `128 -> 128 + K` uniform MoE widening (`NVFP4` + `MXFP8` / `BF16`)
/// and untied vocabulary row replacements.
#[derive(Debug, Clone)]
pub struct InklingMoEWidenPlan {
    /// Optional explicit key layout; when `None`, auto-detected from checkpoint headers.
    pub layout: Option<InklingKeyLayout>,
    /// Row-packing convention along axis 1 of `gate_up_proj` / `w13_weight`.
    pub gate_up_packing: GateUpPacking,
    /// Model hidden dimension `d` (`2304` on `Inkling-2-Mini`).
    pub hidden_size: usize,
    /// Optional expected `moe_intermediate_size`; verified against 3D expert shapes when `Some`.
    pub expected_moe_intermediate_size: Option<usize>,
    /// Number of routed experts `K` appended uniformly across all MoE layers (`0` for vocab-only plans).
    pub added_experts: usize,
    /// Post-sigmoid `e_score_correction_bias` assigned to dead-padded experts (defaults to `-1.0`).
    pub dead_router_bias: f32,
    /// Target MoE layers receiving compiled experts (typically Coda layers `20..23`).
    pub target_layers: Vec<InklingLayerExpertSpec>,
    /// Untied `embed` / optional `unembed` row replacements (`token_id < 200_058`, `token_id != 200_054`).
    pub vocab_patches: Vec<VocabRowPatchSpec>,
    /// Verify Modula hypersphere norms ($\|\mathbf{w}_E\|_2 = \sqrt{d}$, $\|\mathbf{w}_U\|_2 = 1.0$) on `vocab_patches`.
    pub enforce_modula_vocab_norms: bool,
    /// Optional zero-widening `L23` geodesic attention (`sink_proj` + `o_proj.gate_proj`) row patches.
    pub l23_attention_patch: Option<L23AttentionGeodesicPatchSpec>,
    /// Update `config.json` `num_local_experts` / `n_routed_experts` when `added_experts > 0`.
    pub update_config_num_experts: bool,
    pub output_strategy: OutputStrategy,
}

impl InklingMoEWidenPlan {
    /// Create a plan for `hidden_size` with `dead_router_bias = -1.0` and auto-detected key layout.
    #[must_use]
    pub fn new(hidden_size: usize) -> Self {
        Self {
            layout: None,
            gate_up_packing: GateUpPacking::AutoFromCheckpoint,
            hidden_size,
            expected_moe_intermediate_size: None,
            added_experts: 0,
            dead_router_bias: -1.0,
            target_layers: Vec::new(),
            vocab_patches: Vec::new(),
            enforce_modula_vocab_norms: false,
            l23_attention_patch: None,
            update_config_num_experts: true,
            output_strategy: OutputStrategy::default(),
        }
    }

    /// Enable or disable exact Modula hypersphere norm verification on `vocab_patches`.
    #[must_use]
    pub const fn with_modula_vocab_norms(mut self, enforce: bool) -> Self {
        self.enforce_modula_vocab_norms = enforce;
        self
    }

    /// Inspect `checkpoint_dir` shard headers (without loading tensor payloads) and lower into a
    /// validated [`CheckpointPatchPlan`].
    pub fn into_patch_plan(self, checkpoint_dir: &Path) -> Result<CheckpointPatchPlan, SurgeonError> {
        lower_inkling_plan(self, checkpoint_dir)
    }
}

mod layout;
pub(super) use layout::{check_finite_slice, encode_dense_row_into, lower_vocab_patches};
use layout::{discover_present_moe_layers, resolve_layer_keys, ResolvedLayerKeys};
mod lower;
use lower::lower_inkling_plan;
mod active;
pub(super) use active::validate_mxfp8_scale_header;
use active::{lower_active_layer, widen_aux_zero};
