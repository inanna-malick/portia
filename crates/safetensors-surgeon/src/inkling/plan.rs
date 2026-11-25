//! High-level `Inkling-2-Mini` (`Inkling2Loop`) 3D MoE widening and untied vocabulary
//! patch planner lowering into a streaming [`CheckpointPatchPlan`].

use crate::inkling::alcove::{
    lower_l23_attention_geodesic_patch, verify_modula_vocab_patch_norms,
    L23AttentionGeodesicPatchSpec,
};
use crate::inkling::mxfp8::{quantize_mxfp8_1x32_into, MXFP8_BLOCK_SIZE, MXFP8_NEUTRAL_SCALE_E8M0};
use crate::inkling::tokenizer::{INKLING_IMAGE_TOKEN_ID, INKLING_UNPADDED_VOCAB_SIZE};
use crate::read::load_checkpoint_headers;
use crate::{
    CheckpointPatchPlan, ConfigNumExpertsUpdate, OutputStrategy, RawSliceFill, RowFill,
    SurgeonError, TensorEdit,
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
            Self::HfConditionalGen => {
                ("model.language_model.embed_tokens.weight", "lm_head.weight")
            }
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

/// Untied zero-resize vocabulary row replacement (`token_id < 200_058`, `token_id != 200_054`).
#[derive(Debug, Clone, PartialEq)]
pub struct VocabRowPatchSpec {
    pub token_id: usize,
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
    pub fn into_patch_plan(
        self,
        checkpoint_dir: &Path,
    ) -> Result<CheckpointPatchPlan, SurgeonError> {
        lower_inkling_plan(self, checkpoint_dir)
    }
}

struct ResolvedLayerKeys {
    router_weight: String,
    router_bias: String,
    gu_data: String,
    gu_scale: Option<String>,
    dn_data: String,
    dn_scale: Option<String>,
    per_expert_aux: Vec<String>,
}

fn discover_present_moe_layers(
    headers: &BTreeMap<String, TensorInfo>,
    layer_prefix: &str,
) -> Vec<usize> {
    let prefix = format!("{layer_prefix}.");
    let suffix = ".mlp.gate.weight";
    let mut layers = BTreeSet::new();
    for key in headers.keys() {
        if let Some(mid) = key
            .strip_prefix(&prefix)
            .and_then(|rest| rest.strip_suffix(suffix))
        {
            if !mid.is_empty() && mid.bytes().all(|b| b.is_ascii_digit()) {
                if let Ok(idx) = mid.parse::<usize>() {
                    layers.insert(idx);
                }
            }
        }
    }
    layers.into_iter().collect()
}

fn resolve_layer_keys(
    headers: &BTreeMap<String, TensorInfo>,
    layer_prefix: &str,
    layer_idx: usize,
    base_experts: usize,
) -> Result<ResolvedLayerKeys, SurgeonError> {
    let p = format!("{layer_prefix}.{layer_idx}.mlp");
    let router_weight = format!("{p}.gate.weight");
    if !headers.contains_key(&router_weight) {
        return Err(SurgeonError::MissingTensor {
            name: router_weight,
        });
    }

    let bias_e = format!("{p}.gate.e_score_correction_bias");
    let bias_raw = format!("{p}.gate.bias");
    let router_bias = if headers.contains_key(&bias_e) {
        bias_e
    } else if headers.contains_key(&bias_raw) {
        bias_raw
    } else {
        return Err(SurgeonError::MissingTensor { name: bias_e });
    };

    let families: [(String, Vec<String>, String, Vec<String>); 4] = [
        (
            format!("{p}.experts.gate_up_proj.blocks"),
            vec![format!("{p}.experts.gate_up_proj.scales")],
            format!("{p}.experts.down_proj.blocks"),
            vec![format!("{p}.experts.down_proj.scales")],
        ),
        (
            format!("{p}.experts.w13_weight.blocks"),
            vec![format!("{p}.experts.w13_weight.scales")],
            format!("{p}.experts.w2_weight.blocks"),
            vec![format!("{p}.experts.w2_weight.scales")],
        ),
        (
            format!("{p}.experts.gate_up_proj"),
            vec![
                format!("{p}.experts.gate_up_proj_scale"),
                format!("{p}.experts.gate_up_proj_scale_inv"),
            ],
            format!("{p}.experts.down_proj"),
            vec![
                format!("{p}.experts.down_proj_scale"),
                format!("{p}.experts.down_proj_scale_inv"),
            ],
        ),
        (
            format!("{p}.experts.w13_weight"),
            vec![format!("{p}.experts.w13_weight_scale")],
            format!("{p}.experts.w2_weight"),
            vec![format!("{p}.experts.w2_weight_scale")],
        ),
    ];

    let Some((gu_data, gu_sc_cands, dn_data, dn_sc_cands)) = families
        .into_iter()
        .find(|(gu, _, dn, _)| headers.contains_key(gu) && headers.contains_key(dn))
    else {
        return Err(SurgeonError::MissingTensor {
            name: format!("{p}.experts.gate_up_proj.blocks"),
        });
    };

    let gu_scale = gu_sc_cands.into_iter().find(|k| headers.contains_key(k));
    let dn_scale = dn_sc_cands.into_iter().find(|k| headers.contains_key(k));

    // Discover per-expert auxiliary scales (`global_scale` / `amax`), skipping layer-global `[1]` scalars.
    let aux_candidates = [
        format!("{p}.experts.gate_up_proj.global_scale"),
        format!("{p}.experts.down_proj.global_scale"),
        format!("{p}.experts.w13_weight.global_scale"),
        format!("{p}.experts.w2_weight.global_scale"),
        format!("{p}.experts.gate_up_proj_amax"),
        format!("{p}.experts.down_proj_amax"),
        format!("{p}.experts.w13_weight_amax"),
        format!("{p}.experts.w2_weight_amax"),
    ];
    let mut per_expert_aux = Vec::new();
    for aux in aux_candidates {
        if let Some(info) = headers.get(&aux) {
            if info.shape.is_empty() || (info.shape.as_slice() == [1] && base_experts > 1) {
                continue;
            }
            per_expert_aux.push(aux);
        }
    }

    Ok(ResolvedLayerKeys {
        router_weight,
        router_bias,
        gu_data,
        gu_scale,
        dn_data,
        dn_scale,
        per_expert_aux,
    })
}

pub(super) fn check_finite_slice(
    name: &str,
    values: &[f32],
    cols: usize,
    row_offset: usize,
) -> Result<(), SurgeonError> {
    let stride = cols.max(1);
    if let Some(idx) = values.iter().position(|v| !v.is_finite()) {
        return Err(SurgeonError::NonFiniteResult {
            name: name.to_owned(),
            row: row_offset + idx / stride,
            col: if cols > 0 { idx % stride } else { 0 },
        });
    }
    Ok(())
}

pub(super) fn encode_dense_row_into(
    name: &str,
    dtype: Dtype,
    row_values: &[f32],
    row_coord: usize,
    out: &mut Vec<u8>,
) -> Result<(), SurgeonError> {
    for (col, &val) in row_values.iter().enumerate() {
        if !val.is_finite() {
            return Err(SurgeonError::NonFiniteResult {
                name: name.to_owned(),
                row: row_coord,
                col,
            });
        }
        match dtype {
            Dtype::BF16 => {
                let encoded = bf16::from_f32(val);
                if !encoded.to_f32().is_finite() {
                    return Err(SurgeonError::NonFiniteResult {
                        name: name.to_owned(),
                        row: row_coord,
                        col,
                    });
                }
                out.extend_from_slice(&encoded.to_le_bytes());
            }
            Dtype::F16 => {
                let encoded = f16::from_f32(val);
                if !encoded.to_f32().is_finite() {
                    return Err(SurgeonError::NonFiniteResult {
                        name: name.to_owned(),
                        row: row_coord,
                        col,
                    });
                }
                out.extend_from_slice(&encoded.to_le_bytes());
            }
            Dtype::F32 => {
                out.extend_from_slice(&val.to_le_bytes());
            }
            other => {
                return Err(SurgeonError::UnsupportedDtype {
                    name: name.to_owned(),
                    dtype: other,
                });
            }
        }
    }
    Ok(())
}

pub(super) fn lower_vocab_patches(
    patch_plan: &mut CheckpointPatchPlan,
    headers: &BTreeMap<String, TensorInfo>,
    embed_key: &str,
    unembed_key: &str,
    hidden_size: usize,
    enforce_modula_vocab_norms: bool,
    vocab_patches: Vec<VocabRowPatchSpec>,
) -> Result<(), SurgeonError> {
    if vocab_patches.is_empty() {
        return Ok(());
    }
    let embed_info = headers
        .get(embed_key)
        .ok_or_else(|| SurgeonError::MissingTensor {
            name: embed_key.to_owned(),
        })?;
    let [embed_rows, embed_cols] = embed_info.shape.as_slice() else {
        return Err(SurgeonError::NotMatrix2D {
            name: embed_key.to_owned(),
            actual: embed_info.shape.clone(),
        });
    };
    if *embed_cols != hidden_size {
        return Err(SurgeonError::DimensionMismatch {
            name: embed_key.to_owned(),
            expected: (*embed_rows, hidden_size),
            actual: (*embed_rows, *embed_cols),
        });
    }

    let needs_unembed = vocab_patches.iter().any(|vp| vp.unembed_row.is_some());
    let unembed_rows_opt = if needs_unembed {
        let unembed_info =
            headers
                .get(unembed_key)
                .ok_or_else(|| SurgeonError::MissingTensor {
                    name: unembed_key.to_owned(),
                })?;
        let [u_rows, u_cols] = unembed_info.shape.as_slice() else {
            return Err(SurgeonError::NotMatrix2D {
                name: unembed_key.to_owned(),
                actual: unembed_info.shape.clone(),
            });
        };
        if *u_cols != hidden_size {
            return Err(SurgeonError::DimensionMismatch {
                name: unembed_key.to_owned(),
                expected: (*u_rows, hidden_size),
                actual: (*u_rows, *u_cols),
            });
        }
        Some(*u_rows)
    } else {
        None
    };

    let mut seen_tokens = BTreeSet::new();
    let mut embed_rows_by_idx = BTreeMap::new();
    let mut unembed_rows_by_idx = BTreeMap::new();

    for vp in vocab_patches {
        if vp.token_id == INKLING_IMAGE_TOKEN_ID {
            return Err(SurgeonError::ConfigMismatch(format!(
                "VocabRowPatchSpec token_id {} is reserved for Inkling2Processor image_token",
                INKLING_IMAGE_TOKEN_ID
            )));
        }
        if vp.token_id >= INKLING_UNPADDED_VOCAB_SIZE {
            return Err(SurgeonError::RowIndexOutOfBounds {
                name: embed_key.to_owned(),
                row_index: vp.token_id,
                num_rows: INKLING_UNPADDED_VOCAB_SIZE,
            });
        }
        if !seen_tokens.insert(vp.token_id) {
            return Err(SurgeonError::ConfigMismatch(format!(
                "duplicate VocabRowPatchSpec for token_id={}",
                vp.token_id
            )));
        }
        if vp.token_id >= *embed_rows {
            return Err(SurgeonError::RowIndexOutOfBounds {
                name: embed_key.to_owned(),
                row_index: vp.token_id,
                num_rows: *embed_rows,
            });
        }
        if enforce_modula_vocab_norms {
            verify_modula_vocab_patch_norms(&vp, hidden_size, 1e-4)?;
        } else {
            if vp.embed_row.len() != hidden_size {
                return Err(SurgeonError::BufferLengthMismatch {
                    name: embed_key.to_owned(),
                    expected: hidden_size,
                    actual: vp.embed_row.len(),
                });
            }
            check_finite_slice(embed_key, &vp.embed_row, hidden_size, vp.token_id)?;
        }
        embed_rows_by_idx.insert(vp.token_id, vp.embed_row);

        if let Some(u_row) = vp.unembed_row {
            let u_rows = unembed_rows_opt.expect("checked needs_unembed");
            if vp.token_id >= u_rows {
                return Err(SurgeonError::RowIndexOutOfBounds {
                    name: unembed_key.to_owned(),
                    row_index: vp.token_id,
                    num_rows: u_rows,
                });
            }
            if !enforce_modula_vocab_norms {
                if u_row.len() != hidden_size {
                    return Err(SurgeonError::BufferLengthMismatch {
                        name: unembed_key.to_owned(),
                        expected: hidden_size,
                        actual: u_row.len(),
                    });
                }
                check_finite_slice(unembed_key, &u_row, hidden_size, vp.token_id)?;
            }
            unembed_rows_by_idx.insert(vp.token_id, u_row);
        }
    }

    patch_plan
        .expected_shapes
        .insert(embed_key.to_owned(), (*embed_rows, hidden_size));
    patch_plan.insert_edit(
        embed_key,
        TensorEdit::ReplaceRows2D {
            rows_by_index: embed_rows_by_idx,
        },
    )?;
    if let Some(u_rows) = unembed_rows_opt {
        patch_plan
            .expected_shapes
            .insert(unembed_key.to_owned(), (u_rows, hidden_size));
        patch_plan.insert_edit(
            unembed_key,
            TensorEdit::ReplaceRows2D {
                rows_by_index: unembed_rows_by_idx,
            },
        )?;
    }
    Ok(())
}

fn lower_inkling_plan(
    spec: InklingMoEWidenPlan,
    checkpoint_dir: &Path,
) -> Result<CheckpointPatchPlan, SurgeonError> {
    if spec.hidden_size == 0 {
        return Err(SurgeonError::ConfigMismatch(
            "InklingMoEWidenPlan hidden_size must be positive".into(),
        ));
    }
    let has_l23_attn = spec
        .l23_attention_patch
        .as_ref()
        .is_some_and(|p| !p.is_empty());
    if spec.added_experts == 0 && spec.vocab_patches.is_empty() && !has_l23_attn {
        return Err(SurgeonError::ConfigMismatch(
            "InklingMoEWidenPlan must specify added_experts > 0, non-empty vocab_patches, or l23_attention_patch".into(),
        ));
    }
    if spec.added_experts == 0 && !spec.target_layers.is_empty() {
        return Err(SurgeonError::ConfigMismatch(
            "target_layers provided while added_experts == 0".into(),
        ));
    }
    if spec.added_experts > 0 && !spec.dead_router_bias.is_finite() {
        return Err(SurgeonError::ConfigMismatch(
            "dead_router_bias must be finite".into(),
        ));
    }

    let headers = load_checkpoint_headers(checkpoint_dir)?;
    let layout = match spec.layout {
        Some(explicit) => explicit,
        None => detect_inkling_key_layout(headers.keys().map(String::as_str))?,
    };

    let mut patch_plan = CheckpointPatchPlan {
        output_strategy: spec.output_strategy,
        ..CheckpointPatchPlan::default()
    };

    // 1. Lower untied vocabulary row replacements (`embed` and optional `unembed` / `lm_head`).
    if !spec.vocab_patches.is_empty() {
        let (embed_key, unembed_key) = layout.vocab_keys();
        lower_vocab_patches(
            &mut patch_plan,
            &headers,
            embed_key,
            unembed_key,
            spec.hidden_size,
            spec.enforce_modula_vocab_norms,
            spec.vocab_patches,
        )?;
    }

    // 1b. Lower optional zero-widening L23 geodesic attention (`sink_proj` + `o_proj.gate_proj`) patch.
    if let Some(attn_patch) = spec.l23_attention_patch {
        if !attn_patch.is_empty() {
            lower_l23_attention_geodesic_patch(
                &mut patch_plan,
                &headers,
                layout.layer_prefix(),
                spec.hidden_size,
                attn_patch,
            )?;
        }
    }

    // 2. Lower uniform 3D MoE widening (`E -> E + K`) across all discovered MoE layers.
    let Some(k_nz) = NonZeroUsize::new(spec.added_experts) else {
        return Ok(patch_plan);
    };
    let k_append = k_nz.get();
    if spec.target_layers.is_empty() {
        return Err(SurgeonError::ConfigMismatch(
            "InklingMoEWidenPlan with added_experts > 0 requires at least one target layer".into(),
        ));
    }

    let layer_prefix = layout.layer_prefix();
    let present_layers = discover_present_moe_layers(&headers, layer_prefix);
    if present_layers.is_empty() {
        return Err(SurgeonError::ConfigMismatch(format!(
            "no MoE layers discovered under prefix {layer_prefix:?}"
        )));
    }

    let first_rw_key = format!("{layer_prefix}.{}.mlp.gate.weight", present_layers[0]);
    let first_rw_info = &headers[&first_rw_key];
    let [base_experts, rw_cols] = first_rw_info.shape.as_slice() else {
        return Err(SurgeonError::NotMatrix2D {
            name: first_rw_key,
            actual: first_rw_info.shape.clone(),
        });
    };
    let base_experts = *base_experts;
    if base_experts == 0 {
        return Err(SurgeonError::ConfigMismatch(
            "checkpoint base num_local_experts must be positive".into(),
        ));
    }
    if *rw_cols != spec.hidden_size {
        return Err(SurgeonError::DimensionMismatch {
            name: first_rw_key,
            expected: (base_experts, spec.hidden_size),
            actual: (base_experts, *rw_cols),
        });
    }
    let new_experts =
        base_experts
            .checked_add(k_append)
            .ok_or_else(|| SurgeonError::SafetensorsFormat {
                path: checkpoint_dir.to_owned(),
                message: "num_local_experts overflow".into(),
            })?;

    let present_set: BTreeSet<usize> = present_layers.iter().copied().collect();
    let mut specs_by_layer = BTreeMap::new();
    for layer_spec in spec.target_layers {
        if !present_set.contains(&layer_spec.layer_index) {
            return Err(SurgeonError::ConfigMismatch(format!(
                "target MoE layer {} missing from checkpoint layers {:?}",
                layer_spec.layer_index, present_layers
            )));
        }
        let dup_key = format!("{layer_prefix}.{}.mlp.gate.weight", layer_spec.layer_index);
        if specs_by_layer
            .insert(layer_spec.layer_index, layer_spec)
            .is_some()
        {
            return Err(SurgeonError::DuplicateTensorTarget { name: dup_key });
        }
    }

    if spec.update_config_num_experts {
        patch_plan.config_num_experts = Some(ConfigNumExpertsUpdate {
            expected_old_experts: base_experts,
            new_experts,
        });
    }

    for layer_idx in present_layers {
        let lkeys = resolve_layer_keys(&headers, layer_prefix, layer_idx, base_experts)?;
        let rw_info = &headers[&lkeys.router_weight];
        if rw_info.shape.as_slice() != [base_experts, spec.hidden_size] {
            let [r, c] = rw_info.shape.as_slice() else {
                return Err(SurgeonError::NotMatrix2D {
                    name: lkeys.router_weight,
                    actual: rw_info.shape.clone(),
                });
            };
            return Err(SurgeonError::DimensionMismatch {
                name: lkeys.router_weight,
                expected: (base_experts, spec.hidden_size),
                actual: (*r, *c),
            });
        }
        let rb_info = &headers[&lkeys.router_bias];
        if rb_info.shape.as_slice() != [base_experts] {
            return Err(SurgeonError::UnexpectedRank {
                name: lkeys.router_bias,
                expected_rank: 1,
                actual: rb_info.shape.clone(),
            });
        }

        let gu_info = &headers[&lkeys.gu_data];
        let dn_info = &headers[&lkeys.dn_data];
        let [gu_e, gu_d1, gu_d2] = gu_info.shape.as_slice() else {
            return Err(SurgeonError::UnexpectedRank {
                name: lkeys.gu_data,
                expected_rank: 3,
                actual: gu_info.shape.clone(),
            });
        };
        let [dn_e, dn_d1, dn_d2] = dn_info.shape.as_slice() else {
            return Err(SurgeonError::UnexpectedRank {
                name: lkeys.dn_data,
                expected_rank: 3,
                actual: dn_info.shape.clone(),
            });
        };
        if *gu_e != base_experts || *dn_e != base_experts {
            return Err(SurgeonError::ConfigMismatch(format!(
                "layer {layer_idx} expert axis mismatch: expected {base_experts}, got ({gu_e}, {dn_e})"
            )));
        }

        match gu_info.dtype {
            Dtype::U8 => {
                // Packed NVFP4 layer (e.g. layers.0..19): only dead-expert zero padding is valid.
                if dn_info.dtype != Dtype::U8 {
                    return Err(SurgeonError::UnsupportedDtype {
                        name: lkeys.dn_data,
                        dtype: dn_info.dtype,
                    });
                }
                if specs_by_layer.contains_key(&layer_idx) {
                    return Err(SurgeonError::ConfigMismatch(format!(
                        "layer {layer_idx} stores packed U8 NVFP4 weights; target MXFP8 or BF16/F16/F32 layers instead"
                    )));
                }
                patch_plan.expected_shapes.insert(
                    lkeys.router_weight.clone(),
                    (base_experts, spec.hidden_size),
                );
                patch_plan.insert_edit(
                    lkeys.router_weight,
                    TensorEdit::AppendRows2D {
                        fill: RowFill::Zeros { added_rows: k_nz },
                    },
                )?;
                patch_plan.insert_edit(
                    lkeys.router_bias,
                    TensorEdit::AppendVec1D {
                        fill: RowFill::Values {
                            added_rows: k_nz,
                            data: vec![spec.dead_router_bias; k_append],
                        },
                    },
                )?;
                patch_plan.insert_edit(lkeys.gu_data, TensorEdit::append_experts_zeros(k_nz))?;
                patch_plan.insert_edit(lkeys.dn_data, TensorEdit::append_experts_zeros(k_nz))?;
                if let Some(gu_sc) = lkeys.gu_scale {
                    widen_aux_zero(&mut patch_plan, &headers, &gu_sc, base_experts, k_nz)?;
                }
                if let Some(dn_sc) = lkeys.dn_scale {
                    widen_aux_zero(&mut patch_plan, &headers, &dn_sc, base_experts, k_nz)?;
                }
                for aux in lkeys.per_expert_aux {
                    widen_aux_zero(&mut patch_plan, &headers, &aux, base_experts, k_nz)?;
                }
            }
            Dtype::F8_E4M3 | Dtype::BF16 | Dtype::F16 | Dtype::F32 => {
                if dn_info.dtype != gu_info.dtype {
                    return Err(SurgeonError::UnsupportedDtype {
                        name: lkeys.dn_data,
                        dtype: dn_info.dtype,
                    });
                }
                let moe_inter = *dn_d2;
                if moe_inter == 0 {
                    return Err(SurgeonError::ConfigMismatch(format!(
                        "layer {layer_idx} moe_intermediate_size must be positive"
                    )));
                }
                if let Some(expected_inter) = spec.expected_moe_intermediate_size {
                    if moe_inter != expected_inter {
                        return Err(SurgeonError::DimensionMismatch {
                            name: lkeys.dn_data,
                            expected: (spec.hidden_size, expected_inter),
                            actual: (*dn_d1, moe_inter),
                        });
                    }
                }
                if *dn_d1 != spec.hidden_size {
                    return Err(SurgeonError::DimensionMismatch {
                        name: lkeys.dn_data,
                        expected: (spec.hidden_size, moe_inter),
                        actual: (*dn_d1, moe_inter),
                    });
                }
                if (*gu_d1, *gu_d2) != (2 * moe_inter, spec.hidden_size) {
                    return Err(SurgeonError::DimensionMismatch {
                        name: lkeys.gu_data,
                        expected: (2 * moe_inter, spec.hidden_size),
                        actual: (*gu_d1, *gu_d2),
                    });
                }

                let is_mxfp8 = gu_info.dtype == Dtype::F8_E4M3;
                if is_mxfp8 {
                    if !spec.hidden_size.is_multiple_of(MXFP8_BLOCK_SIZE)
                        || !moe_inter.is_multiple_of(MXFP8_BLOCK_SIZE)
                    {
                        return Err(SurgeonError::ConfigMismatch(format!(
                            "MXFP8 layer {layer_idx} requires hidden_size ({}) and moe_inter ({moe_inter}) divisible by {MXFP8_BLOCK_SIZE}",
                            spec.hidden_size
                        )));
                    }
                    let Some(gu_sc_key) = &lkeys.gu_scale else {
                        return Err(SurgeonError::MissingTensor {
                            name: format!("{}_scale", lkeys.gu_data),
                        });
                    };
                    let Some(dn_sc_key) = &lkeys.dn_scale else {
                        return Err(SurgeonError::MissingTensor {
                            name: format!("{}_scale", lkeys.dn_data),
                        });
                    };
                    validate_mxfp8_scale_header(
                        gu_sc_key,
                        &headers[gu_sc_key],
                        base_experts,
                        2 * moe_inter,
                        spec.hidden_size / MXFP8_BLOCK_SIZE,
                    )?;
                    validate_mxfp8_scale_header(
                        dn_sc_key,
                        &headers[dn_sc_key],
                        base_experts,
                        spec.hidden_size,
                        moe_inter / MXFP8_BLOCK_SIZE,
                    )?;
                }

                patch_plan.expected_shapes.insert(
                    lkeys.router_weight.clone(),
                    (base_experts, spec.hidden_size),
                );

                if let Some(layer_spec) = specs_by_layer.remove(&layer_idx) {
                    lower_active_layer(
                        &mut patch_plan,
                        &headers,
                        lkeys,
                        gu_info.dtype,
                        spec.gate_up_packing,
                        base_experts,
                        spec.hidden_size,
                        moe_inter,
                        k_nz,
                        spec.dead_router_bias,
                        layer_spec,
                    )?;
                } else {
                    patch_plan.insert_edit(
                        lkeys.router_weight,
                        TensorEdit::AppendRows2D {
                            fill: RowFill::Zeros { added_rows: k_nz },
                        },
                    )?;
                    patch_plan.insert_edit(
                        lkeys.router_bias,
                        TensorEdit::AppendVec1D {
                            fill: RowFill::Values {
                                added_rows: k_nz,
                                data: vec![spec.dead_router_bias; k_append],
                            },
                        },
                    )?;
                    patch_plan
                        .insert_edit(lkeys.gu_data, TensorEdit::append_experts_zeros(k_nz))?;
                    patch_plan
                        .insert_edit(lkeys.dn_data, TensorEdit::append_experts_zeros(k_nz))?;
                    if is_mxfp8 {
                        patch_plan.insert_edit(
                            lkeys.gu_scale.expect("validated MXFP8 gu_scale"),
                            TensorEdit::append_experts_repeated_byte(
                                k_nz,
                                MXFP8_NEUTRAL_SCALE_E8M0,
                            ),
                        )?;
                        patch_plan.insert_edit(
                            lkeys.dn_scale.expect("validated MXFP8 dn_scale"),
                            TensorEdit::append_experts_repeated_byte(
                                k_nz,
                                MXFP8_NEUTRAL_SCALE_E8M0,
                            ),
                        )?;
                    }
                    for aux in lkeys.per_expert_aux {
                        widen_aux_zero(&mut patch_plan, &headers, &aux, base_experts, k_nz)?;
                    }
                }
            }
            other => {
                return Err(SurgeonError::UnsupportedDtype {
                    name: lkeys.gu_data,
                    dtype: other,
                });
            }
        }
    }

    Ok(patch_plan)
}

pub(super) fn validate_mxfp8_scale_header(
    name: &str,
    info: &TensorInfo,
    expected_e: usize,
    expected_d1: usize,
    expected_d2: usize,
) -> Result<(), SurgeonError> {
    if info.dtype != Dtype::U8 {
        return Err(SurgeonError::UnsupportedDtype {
            name: name.to_owned(),
            dtype: info.dtype,
        });
    }
    let [e, d1, d2] = info.shape.as_slice() else {
        return Err(SurgeonError::UnexpectedRank {
            name: name.to_owned(),
            expected_rank: 3,
            actual: info.shape.clone(),
        });
    };
    if (*e, *d1, *d2) != (expected_e, expected_d1, expected_d2) {
        return Err(SurgeonError::DimensionMismatch {
            name: name.to_owned(),
            expected: (expected_d1, expected_d2),
            actual: (*d1, *d2),
        });
    }
    Ok(())
}

fn widen_aux_zero(
    patch_plan: &mut CheckpointPatchPlan,
    headers: &BTreeMap<String, TensorInfo>,
    key: &str,
    base_experts: usize,
    k_nz: NonZeroUsize,
) -> Result<(), SurgeonError> {
    let info = &headers[key];
    if info.shape.first().copied() != Some(base_experts) {
        return Err(SurgeonError::ConfigMismatch(format!(
            "auxiliary tensor {key:?} leading axis {:?} does not match base_experts={base_experts}",
            info.shape
        )));
    }
    let edit = match info.shape.len() {
        1 => TensorEdit::AppendVec1D {
            fill: RowFill::Zeros { added_rows: k_nz },
        },
        2 => TensorEdit::AppendRows2D {
            fill: RowFill::Zeros { added_rows: k_nz },
        },
        3 => TensorEdit::append_experts_zeros(k_nz),
        _ => {
            return Err(SurgeonError::UnexpectedRank {
                name: key.to_owned(),
                expected_rank: 3,
                actual: info.shape.clone(),
            });
        }
    };
    patch_plan.insert_edit(key.to_owned(), edit)
}

#[allow(clippy::too_many_arguments)]
fn lower_active_layer(
    patch_plan: &mut CheckpointPatchPlan,
    headers: &BTreeMap<String, TensorInfo>,
    lkeys: ResolvedLayerKeys,
    expert_dtype: Dtype,
    packing: GateUpPacking,
    base_experts: usize,
    hidden_size: usize,
    moe_inter: usize,
    k_nz: NonZeroUsize,
    dead_router_bias: f32,
    layer_spec: InklingLayerExpertSpec,
) -> Result<(), SurgeonError> {
    let k_append = k_nz.get();
    let k_active = layer_spec.router_biases.len();
    if k_active == 0 || k_active > k_append {
        return Err(SurgeonError::ConfigMismatch(format!(
            "layer {} router_biases length ({k_active}) must lie in 1..={k_append}",
            layer_spec.layer_index
        )));
    }
    if layer_spec.router_rows.len() != k_active * hidden_size {
        return Err(SurgeonError::BufferLengthMismatch {
            name: lkeys.router_weight,
            expected: k_active * hidden_size,
            actual: layer_spec.router_rows.len(),
        });
    }
    check_finite_slice(
        &lkeys.router_weight,
        &layer_spec.router_rows,
        hidden_size,
        base_experts,
    )?;
    check_finite_slice(
        &lkeys.router_bias,
        &layer_spec.router_biases,
        1,
        base_experts,
    )?;

    let active_slices = match &layer_spec.payload {
        InklingExpertPayload::SingleSlotPerExpert {
            w_gate,
            w_up,
            w_down_cols,
        } => {
            let expected_len = k_active * hidden_size;
            for (label, buf) in [
                (&lkeys.gu_data, w_gate),
                (&lkeys.gu_data, w_up),
                (&lkeys.dn_data, w_down_cols),
            ] {
                if buf.len() != expected_len {
                    return Err(SurgeonError::BufferLengthMismatch {
                        name: label.clone(),
                        expected: expected_len,
                        actual: buf.len(),
                    });
                }
            }
            check_finite_slice(
                &lkeys.gu_data,
                w_gate,
                hidden_size,
                base_experts * 2 * moe_inter,
            )?;
            check_finite_slice(
                &lkeys.gu_data,
                w_up,
                hidden_size,
                base_experts * 2 * moe_inter,
            )?;
            check_finite_slice(
                &lkeys.dn_data,
                w_down_cols,
                k_active,
                base_experts * hidden_size,
            )?;
            1usize
        }
        InklingExpertPayload::MultiSlicePerExpert {
            active_slices,
            w_gate,
            w_up,
            w_down,
        } => {
            let s = active_slices.get();
            if s > moe_inter {
                return Err(SurgeonError::ConfigMismatch(format!(
                    "layer {} active_slices ({s}) exceeds moe_intermediate_size ({moe_inter})",
                    layer_spec.layer_index
                )));
            }
            let expected_len = k_active * s * hidden_size;
            for (label, buf) in [
                (&lkeys.gu_data, w_gate),
                (&lkeys.gu_data, w_up),
                (&lkeys.dn_data, w_down),
            ] {
                if buf.len() != expected_len {
                    return Err(SurgeonError::BufferLengthMismatch {
                        name: label.clone(),
                        expected: expected_len,
                        actual: buf.len(),
                    });
                }
            }
            check_finite_slice(
                &lkeys.gu_data,
                w_gate,
                hidden_size,
                base_experts * 2 * moe_inter,
            )?;
            check_finite_slice(
                &lkeys.gu_data,
                w_up,
                hidden_size,
                base_experts * 2 * moe_inter,
            )?;
            check_finite_slice(&lkeys.dn_data, w_down, s, base_experts * hidden_size)?;
            s
        }
    };

    // Pad router rows and biases up to `k_append` when `k_active < k_append`.
    let mut router_rows = layer_spec.router_rows;
    if k_active < k_append {
        router_rows.resize(k_append * hidden_size, 0.0);
    }
    let mut router_biases = layer_spec.router_biases;
    if k_active < k_append {
        router_biases.resize(k_append, dead_router_bias);
    }

    patch_plan.insert_edit(
        lkeys.router_weight,
        TensorEdit::AppendRows2D {
            fill: RowFill::Values {
                added_rows: k_nz,
                data: router_rows,
            },
        },
    )?;
    patch_plan.insert_edit(
        lkeys.router_bias,
        TensorEdit::AppendVec1D {
            fill: RowFill::Values {
                added_rows: k_nz,
                data: router_biases,
            },
        },
    )?;

    let resolved_packing = packing.resolve(&lkeys.gu_data);
    let elem_bytes = expert_dtype.bitsize() / 8;
    let is_mxfp8 = expert_dtype == Dtype::F8_E4M3;

    let gu_total_elems = k_append * (2 * moe_inter) * hidden_size;
    let dn_total_elems = k_append * hidden_size * moe_inter;
    let mut gu_bytes = Vec::with_capacity(gu_total_elems * elem_bytes);
    let mut dn_bytes = Vec::with_capacity(dn_total_elems * elem_bytes);
    let mut gu_scales = if is_mxfp8 {
        Vec::with_capacity(gu_total_elems / MXFP8_BLOCK_SIZE)
    } else {
        Vec::new()
    };
    let mut dn_scales = if is_mxfp8 {
        Vec::with_capacity(dn_total_elems / MXFP8_BLOCK_SIZE)
    } else {
        Vec::new()
    };

    // Single reusable row scratch buffer (`<= max(hidden_size, moe_inter)` floats, ~9 KiB).
    let mut dn_row_scratch = vec![0.0_f32; moe_inter];
    let zero_gu_row_bytes = hidden_size * elem_bytes;
    let zero_gu_row_scales = hidden_size / MXFP8_BLOCK_SIZE;

    for e_idx in 0..k_append {
        if e_idx >= k_active {
            // Dead-padded trailing expert on target layer.
            gu_bytes.resize(gu_bytes.len() + (2 * moe_inter) * zero_gu_row_bytes, 0u8);
            dn_bytes.resize(dn_bytes.len() + hidden_size * moe_inter * elem_bytes, 0u8);
            if is_mxfp8 {
                gu_scales.resize(
                    gu_scales.len() + (2 * moe_inter) * zero_gu_row_scales,
                    MXFP8_NEUTRAL_SCALE_E8M0,
                );
                dn_scales.resize(
                    dn_scales.len() + hidden_size * (moe_inter / MXFP8_BLOCK_SIZE),
                    MXFP8_NEUTRAL_SCALE_E8M0,
                );
            }
            continue;
        }

        // Encode `gate_up_proj[e_idx]` (`[2 * moe_inter, hidden_size]`) row-by-row.
        for row_in_gu in 0..(2 * moe_inter) {
            let (is_up, slice_idx) = match resolved_packing {
                ResolvedGateUpPacking::ConcatenatedHalves => {
                    if row_in_gu < moe_inter {
                        (false, row_in_gu)
                    } else {
                        (true, row_in_gu - moe_inter)
                    }
                }
                ResolvedGateUpPacking::InterleavedPairs => (row_in_gu % 2 == 1, row_in_gu / 2),
            };

            if slice_idx >= active_slices {
                gu_bytes.resize(gu_bytes.len() + zero_gu_row_bytes, 0u8);
                if is_mxfp8 {
                    gu_scales.resize(
                        gu_scales.len() + zero_gu_row_scales,
                        MXFP8_NEUTRAL_SCALE_E8M0,
                    );
                }
                continue;
            }

            let src_row = match &layer_spec.payload {
                InklingExpertPayload::SingleSlotPerExpert { w_gate, w_up, .. } => {
                    let src = if is_up { w_up } else { w_gate };
                    &src[e_idx * hidden_size..(e_idx + 1) * hidden_size]
                }
                InklingExpertPayload::MultiSlicePerExpert { w_gate, w_up, .. } => {
                    let src = if is_up { w_up } else { w_gate };
                    let start = (e_idx * active_slices + slice_idx) * hidden_size;
                    &src[start..start + hidden_size]
                }
            };

            if is_mxfp8 {
                quantize_mxfp8_1x32_into(src_row, &lkeys.gu_data, &mut gu_bytes, &mut gu_scales)?;
            } else {
                encode_dense_row_into(
                    &lkeys.gu_data,
                    expert_dtype,
                    src_row,
                    (base_experts + e_idx) * (2 * moe_inter) + row_in_gu,
                    &mut gu_bytes,
                )?;
            }
        }

        // Encode `down_proj[e_idx]` (`[hidden_size, moe_inter]`) row-by-row.
        dn_row_scratch.fill(0.0);
        for r in 0..hidden_size {
            match &layer_spec.payload {
                InklingExpertPayload::SingleSlotPerExpert { w_down_cols, .. } => {
                    dn_row_scratch[0] = w_down_cols[r * k_active + e_idx];
                }
                InklingExpertPayload::MultiSlicePerExpert { w_down, .. } => {
                    let start = (e_idx * hidden_size + r) * active_slices;
                    dn_row_scratch[..active_slices]
                        .copy_from_slice(&w_down[start..start + active_slices]);
                }
            }
            if is_mxfp8 {
                quantize_mxfp8_1x32_into(
                    &dn_row_scratch,
                    &lkeys.dn_data,
                    &mut dn_bytes,
                    &mut dn_scales,
                )?;
            } else {
                encode_dense_row_into(
                    &lkeys.dn_data,
                    expert_dtype,
                    &dn_row_scratch,
                    (base_experts + e_idx) * hidden_size + r,
                    &mut dn_bytes,
                )?;
            }
        }
    }

    patch_plan.insert_edit(
        lkeys.gu_data,
        TensorEdit::AppendExperts3D {
            fill: RawSliceFill::Bytes {
                added_experts: k_nz,
                data_bytes: gu_bytes,
            },
        },
    )?;
    patch_plan.insert_edit(
        lkeys.dn_data,
        TensorEdit::AppendExperts3D {
            fill: RawSliceFill::Bytes {
                added_experts: k_nz,
                data_bytes: dn_bytes,
            },
        },
    )?;

    if is_mxfp8 {
        patch_plan.insert_edit(
            lkeys.gu_scale.expect("validated MXFP8 gu_scale"),
            TensorEdit::AppendExperts3D {
                fill: RawSliceFill::Bytes {
                    added_experts: k_nz,
                    data_bytes: gu_scales,
                },
            },
        )?;
        patch_plan.insert_edit(
            lkeys.dn_scale.expect("validated MXFP8 dn_scale"),
            TensorEdit::AppendExperts3D {
                fill: RawSliceFill::Bytes {
                    added_experts: k_nz,
                    data_bytes: dn_scales,
                },
            },
        )?;
    }

    for aux in lkeys.per_expert_aux {
        widen_aux_zero(patch_plan, headers, &aux, base_experts, k_nz)?;
    }

    Ok(())
}
