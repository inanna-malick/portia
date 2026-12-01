//! Header-driven Qwen3.5 dense hybrid widening, including text-only and VLM layouts.
mod layout;

pub(crate) use layout::SourceLayout;
use layout::PREFIXES;
pub use layout::{GroupedQueryHeadError, GroupedQueryHeads, Qwen35GeometryWitness, Qwen35LayerType};

use crate::{
    load_checkpoint_headers, Axis0SpliceBand, CheckpointPatchPlan, ColFill, LayerMlpAppendSpec,
    MlpWidenPlan, MlpWideningScope, OutputStrategy, RowFill, SurgeonError, TensorEdit,
};
use safetensors::tensor::TensorInfo;
use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::path::Path;

type Result<T> = std::result::Result<T, SurgeonError>;

fn invalid(message: impl Into<String>) -> SurgeonError {
    SurgeonError::ConfigMismatch(message.into())
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| invalid("Qwen3.5 dimension overflow"))
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| invalid("Qwen3.5 dimension overflow"))
}

/// Each optional payload is row-major in the new channels only. Absent entries stream zeros.
#[derive(Debug, Default, Clone)]
pub struct Qwen35DeltaPayload {
    /// Added Q, K, and V rows, respectively, with hidden_size entries per row.
    pub qkv: [Option<Vec<f32>>; 3],
    /// Added Q, K, and V depthwise kernels with linear_conv_kernel_dim entries per row.
    pub conv1d: [Option<Vec<f32>>; 3],
    pub a_log: Option<Vec<f32>>,
    pub dt_bias: Option<Vec<f32>>,
    pub in_proj_a: Option<Vec<f32>>,
    pub in_proj_b: Option<Vec<f32>>,
    pub in_proj_z: Option<Vec<f32>>,
    /// [hidden_size, added_value_channels].
    pub out_cols: Option<Vec<f32>>,
}

/// Query and gate rows are already paired per new query head, as in stock Qwen3.5.
#[derive(Debug, Default, Clone)]
pub struct Qwen35GqaPayload {
    /// [added_query_heads, 2, head_dim, hidden_size], in [query, gate] order.
    pub query_gate_rows: Option<Vec<f32>>,
    pub key_rows: Option<Vec<f32>>,
    pub value_rows: Option<Vec<f32>>,
    /// [hidden_size, added_query_heads * head_dim].
    pub out_cols: Option<Vec<f32>>,
    /// Optional [added_query_heads, 2, head_dim] on checkpoints with attention_bias.
    pub query_gate_bias: Option<Vec<f32>>,
    pub key_bias: Option<Vec<f32>>,
    pub value_bias: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub enum Qwen35AttentionPayload {
    Delta(Qwen35DeltaPayload),
    Gqa(Qwen35GqaPayload),
}

/// Global head counts are derived from the source config. Adding a key head adds its
/// entire original group of value heads (DeltaNet) or query heads (GQA).
#[derive(Debug, Clone)]
pub struct Qwen35HybridWidenPlan {
    pub added_linear_key_heads: usize,
    pub added_kv_heads: usize,
    pub added_mlp_slots: usize,
    pub attention_payloads: BTreeMap<usize, Qwen35AttentionPayload>,
    /// Per-layer SwiGLU payloads. All other layers receive zero slots of the same width.
    pub mlp_payloads: Vec<LayerMlpAppendSpec>,
    pub output_strategy: OutputStrategy,
}

impl Qwen35HybridWidenPlan {
    /// Append zeros to all three widths without allocating dense zero buffers.
    /// A zero count leaves that axis at its original width.
    pub fn zero_widen_identity(
        added_linear_key_heads: usize,
        added_kv_heads: usize,
        added_mlp_slots: usize,
        output_strategy: OutputStrategy,
    ) -> Self {
        Self {
            added_linear_key_heads,
            added_kv_heads,
            added_mlp_slots,
            output_strategy,
            attention_payloads: BTreeMap::new(),
            mlp_payloads: Vec::new(),
        }
    }

    /// Append attention-only head additions to an existing dense MLP/vocabulary plan.
    /// Retain its original shape requirements and reject competing edits before publication.
    pub fn append_attention_to(self, checkpoint_dir: &Path, mut plan: CheckpointPatchPlan) -> Result<CheckpointPatchPlan> {
        if self.added_mlp_slots != 0 || !self.mlp_payloads.is_empty() || plan.qwen35.is_some()
            || plan.config_num_experts.is_some() || self.output_strategy != plan.output_strategy {
            return Err(invalid("incompatible existing plan for Qwen3.5 attention widening"));
        }
        let attention = self.into_patch_plan(checkpoint_dir)?;
        for (name, edit) in attention.edits {
            plan.insert_edit(name, edit)?;
        }
        for (name, shape) in attention.expected_shapes {
            if plan.expected_shapes.insert(name, shape).is_some_and(|old| old != shape) {
                return Err(invalid("incompatible input geometry while composing Qwen3.5 widening"));
            }
        }
        plan.qwen35 = attention.qwen35;
        Ok(plan)
    }

    /// Load only the config and shard headers. Check payloads and bind the lowered edits
    /// to the observed layer schedule, tensor shapes, dtypes and optional projections.
    pub fn into_patch_plan(mut self, checkpoint_dir: &Path) -> Result<CheckpointPatchPlan> {
        let headers = load_checkpoint_headers(checkpoint_dir)?;
        let g = Qwen35GeometryWitness::read(checkpoint_dir)?;
        let mut prefixes = PREFIXES
            .into_iter()
            .filter(|p| headers.keys().any(|n| n.starts_with(p)));
        let prefix = prefixes
            .next()
            .ok_or_else(|| invalid("missing Qwen3.5 language-model layers"))?;
        if prefixes.next().is_some() {
            return Err(invalid("ambiguous Qwen3.5 layer prefixes"));
        }

        let dk = self.added_linear_key_heads;
        let dkv = self.added_kv_heads;
        let dv = mul(dk, g.linear_num_value_heads() / g.linear_num_key_heads())?;
        let dq = mul(dkv, g.grouped_query_heads().queries_per_kv())?;
        let n = g.num_hidden_layers();
        let h = g.hidden_size();
        let m = g.intermediate_size();
        // Every supported layer has more than one stored weight. Bound traversal by the
        // real header inventory before asking the MLP lowerer to enumerate any layers.
        if n > headers.len() {
            return Err(invalid("num_hidden_layers exceeds checkpoint tensor count"));
        }
        let plan = if self.added_mlp_slots > 0 {
            MlpWidenPlan {
                layer_prefix: prefix.trim_end_matches('.').into(),
                num_layers: n,
                hidden_size: h,
                base_intermediate_size: m,
                added_slots: self.added_mlp_slots,
                target_layers: self.mlp_payloads,
                layer_scope: MlpWideningScope::UniformAllLayers,
                output_strategy: self.output_strategy,
            }
            .into_patch_plan()?
        } else {
            if !self.mlp_payloads.is_empty() {
                return Err(invalid("MLP payloads require added slots"));
            }
            CheckpointPatchPlan {
                output_strategy: self.output_strategy,
                ..Default::default()
            }
        };
        let mut builder = Builder {
            headers: &headers,
            layout: SourceLayout::new(g.clone(), prefix, dk, dv, dkv, dq)?,
            plan,
        };
        let mut linear_layers = 0;
        for (i, layer_type) in g.layer_types().enumerate() {
            let layer = format!("{prefix}{i}");
            for (name, shape) in [
                ("gate_proj", [m, h]),
                ("up_proj", [m, h]),
                ("down_proj", [h, m]),
            ] {
                builder
                    .layout
                    .require(&headers, &format!("{layer}.mlp.{name}.weight"), &shape)?;
            }
            let payload = self.attention_payloads.remove(&i);
            match (layer_type, payload) {
                (Qwen35LayerType::LinearAttention, Some(Qwen35AttentionPayload::Delta(p))) => {
                    linear_layers += 1;
                    builder.delta(&layer, &g, dk, dv, p)?;
                }
                (Qwen35LayerType::LinearAttention, None) => {
                    linear_layers += 1;
                    builder.delta(&layer, &g, dk, dv, Default::default())?;
                }
                (Qwen35LayerType::FullAttention, Some(Qwen35AttentionPayload::Gqa(p))) => {
                    builder.gqa(&layer, &g, dkv, dq, p)?
                }
                (Qwen35LayerType::FullAttention, None) => {
                    builder.gqa(&layer, &g, dkv, dq, Default::default())?
                }
                _ => {
                    return Err(invalid(format!(
                        "wrong attention payload type for layer {i}"
                    )));
                }
            }
        }
        if !self.attention_payloads.is_empty()
            || (linear_layers == 0 && dk > 0)
            || (linear_layers == n && dkv > 0)
        {
            return Err(invalid(
                "requested attention layer is absent from checkpoint",
            ));
        }
        builder.layout.validate_headers(headers.iter())?;
        for (name, edit) in builder.plan.edits() {
            crate::tensor::validate(name, &headers[name], edit, checkpoint_dir)?;
        }
        builder.plan.qwen35 = Some(builder.layout);
        Ok(builder.plan)
    }
}

struct Builder<'a> {
    headers: &'a BTreeMap<String, TensorInfo>,
    layout: SourceLayout,
    plan: CheckpointPatchPlan,
}

fn row_fill(rows: NonZeroUsize, data: Option<Vec<f32>>) -> RowFill {
    match data {
        Some(data) => RowFill::Values {
            added_rows: rows,
            data,
        },
        None => RowFill::Zeros { added_rows: rows },
    }
}
fn unused(name: &str, data: Option<Vec<f32>>) -> Result<()> {
    if data.is_some() {
        return Err(invalid(format!("no destination for payload {name}")));
    }
    Ok(())
}
impl Builder<'_> {
    fn rows(
        &mut self,
        name: String,
        shape: &[usize],
        added: usize,
        data: Option<Vec<f32>>,
    ) -> Result<()> {
        self.layout.require(self.headers, &name, shape)?;
        let Some(added) = NonZeroUsize::new(added) else {
            return unused(&name, data);
        };
        let fill = row_fill(added, data);
        let edit = if shape.len() == 1 {
            TensorEdit::AppendVec1D { fill }
        } else {
            TensorEdit::AppendRows2D { fill }
        };
        self.plan.insert_edit(name, edit)
    }

    fn cols(
        &mut self,
        name: String,
        shape: [usize; 2],
        added: usize,
        data: Option<Vec<f32>>,
    ) -> Result<()> {
        self.layout.require(self.headers, &name, &shape)?;
        let Some(added_cols) = NonZeroUsize::new(added) else {
            return unused(&name, data);
        };
        let fill = match data {
            Some(data) => ColFill::Values { added_cols, data },
            None => ColFill::Zeros { added_cols },
        };
        self.plan
            .insert_edit(name, TensorEdit::AppendCols2D { fill })
    }

    fn bands(
        &mut self,
        name: String,
        trailing: &[usize],
        base: [usize; 3],
        added: [usize; 3],
        data: [Option<Vec<f32>>; 3],
    ) -> Result<()> {
        let mut shape = vec![add(add(base[0], base[1])?, base[2])?];
        shape.extend_from_slice(trailing);
        self.layout.require(self.headers, &name, &shape)?;
        let mut bands = Vec::with_capacity(3);
        let mut copied = 0;
        for ((rows, growth), payload) in base.into_iter().zip(added).zip(data) {
            copied = add(copied, rows)?;
            if let Some(count) = NonZeroUsize::new(growth) {
                bands.push(Axis0SpliceBand {
                    copy_rows_before: copied,
                    insert: row_fill(count, payload),
                });
                copied = 0;
            } else {
                unused(&name, payload)?;
            }
        }
        if !bands.is_empty() {
            self.plan.insert_edit(
                name,
                TensorEdit::SpliceAxis0Bands {
                    bands,
                    trailing_copy_rows: copied,
                },
            )?;
        }
        Ok(())
    }

    fn delta(
        &mut self,
        layer: &str,
        g: &Qwen35GeometryWitness,
        dk: usize,
        dv: usize,
        p: Qwen35DeltaPayload,
    ) -> Result<()> {
        let name = |s| format!("{layer}.linear_attn.{s}");
        let h = g.hidden_size();
        let v_heads = g.linear_num_value_heads();
        let k = mul(g.linear_num_key_heads(), g.linear_key_head_dim())?;
        let v = mul(v_heads, g.linear_value_head_dim())?;
        let k_add = mul(dk, g.linear_key_head_dim())?;
        let v_add = mul(dv, g.linear_value_head_dim())?;
        let base = [k, k, v];
        let added = [k_add, k_add, v_add];
        self.bands(name("in_proj_qkv.weight"), &[h], base, added, p.qkv)?;
        self.bands(
            name("conv1d.weight"),
            &[1, g.linear_conv_kernel_dim()],
            base,
            added,
            p.conv1d,
        )?;
        self.rows(name("A_log"), &[v_heads], dv, p.a_log)?;
        let bias = name("dt_bias");
        if self.headers.contains_key(&bias) {
            self.rows(bias, &[v_heads], dv, p.dt_bias)?;
        } else {
            unused(&bias, p.dt_bias)?;
        }
        self.rows(name("in_proj_a.weight"), &[v_heads, h], dv, p.in_proj_a)?;
        self.rows(name("in_proj_b.weight"), &[v_heads, h], dv, p.in_proj_b)?;
        self.rows(name("in_proj_z.weight"), &[v, h], v_add, p.in_proj_z)?;
        self.cols(name("out_proj.weight"), [h, v], v_add, p.out_cols)?;
        self.layout.require(
            self.headers,
            &name("norm.weight"),
            &[g.linear_value_head_dim()],
        )
    }

    fn gqa(
        &mut self,
        layer: &str,
        g: &Qwen35GeometryWitness,
        dkv: usize,
        dq: usize,
        p: Qwen35GqaPayload,
    ) -> Result<()> {
        let name = |s| format!("{layer}.self_attn.{s}");
        let h = g.hidden_size();
        let dim = g.head_dim();
        let q = mul(g.num_attention_heads(), dim)?;
        let kv = mul(g.num_key_value_heads(), dim)?;
        let q_add = mul(dq, dim)?;
        let kv_add = mul(dkv, dim)?;
        for (proj, count, added, weights, bias) in [
            (
                "q_proj",
                mul(q, 2)?,
                mul(q_add, 2)?,
                p.query_gate_rows,
                p.query_gate_bias,
            ),
            ("k_proj", kv, kv_add, p.key_rows, p.key_bias),
            ("v_proj", kv, kv_add, p.value_rows, p.value_bias),
        ] {
            self.rows(
                format!("{layer}.self_attn.{proj}.weight"),
                &[count, h],
                added,
                weights,
            )?;
            let key = format!("{layer}.self_attn.{proj}.bias");
            if g.attention_bias() {
                self.rows(key, &[count], added, bias)?;
            } else {
                unused(&key, bias)?;
            }
        }
        self.cols(name("o_proj.weight"), [h, q], q_add, p.out_cols)?;
        if g.attention_bias() {
            self.layout
                .require(self.headers, &name("o_proj.bias"), &[h])?;
        }
        let norms = ["q_norm.weight", "k_norm.weight"].map(name);
        if norms.iter().any(|key| self.headers.contains_key(key)) {
            for key in norms {
                self.layout.require(self.headers, &key, &[dim])?;
            }
        }
        Ok(())
    }
}
