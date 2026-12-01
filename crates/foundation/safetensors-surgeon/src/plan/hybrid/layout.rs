use super::{add, invalid, Result};
use crate::SurgeonError;
use safetensors::{tensor::TensorInfo, Dtype};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::path::Path;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Qwen35LayerType {
    LinearAttention,
    FullAttention,
}

fn four() -> NonZeroUsize {
    NonZeroUsize::new(4).unwrap()
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(try_from = "f32")]
struct RmsNormEpsilon(f32);

// The only constructors enforce a positive finite value, so equality is total.
impl Eq for RmsNormEpsilon {}

impl TryFrom<f32> for RmsNormEpsilon {
    type Error = &'static str;
    fn try_from(value: f32) -> std::result::Result<Self, Self::Error> {
        if value.is_finite() && value > 0.0 {
            Ok(Self(value))
        } else {
            Err("rms_norm_eps must be finite and positive")
        }
    }
}

impl Default for RmsNormEpsilon {
    fn default() -> Self {
        Self(1e-6)
    } // Qwen3_5TextConfig default
}

/// Physical grouped-query attention has one integral, nonempty group per KV head.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(try_from = "HeadCounts")]
pub struct GroupedQueryHeads {
    query: NonZeroUsize,
    key_value: NonZeroUsize,
}

#[derive(Deserialize)]
struct HeadCounts {
    num_attention_heads: usize,
    num_key_value_heads: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum GroupedQueryHeadError {
    #[error("GQA routing needs measured query and KV head counts")]
    Missing,
    #[error("query and KV head counts must both be nonzero")]
    ZeroCount,
    #[error("query heads must form integer groups over the KV heads")]
    NonIntegral,
}

impl GroupedQueryHeads {
    pub fn try_new(query: usize, key_value: usize) -> std::result::Result<Self, GroupedQueryHeadError> {
        let query = NonZeroUsize::new(query).ok_or(GroupedQueryHeadError::ZeroCount)?;
        let key_value = NonZeroUsize::new(key_value).ok_or(GroupedQueryHeadError::ZeroCount)?;
        if !query.get().is_multiple_of(key_value.get()) {
            return Err(GroupedQueryHeadError::NonIntegral);
        }
        Ok(Self { query, key_value })
    }

    pub fn query_count(self) -> usize {
        self.query.get()
    }

    pub fn queries_per_kv(self) -> usize {
        self.query.get() / self.key_value.get()
    }
}

impl TryFrom<HeadCounts> for GroupedQueryHeads {
    type Error = GroupedQueryHeadError;

    fn try_from(counts: HeadCounts) -> std::result::Result<Self, Self::Error> {
        Self::try_new(counts.num_attention_heads, counts.num_key_value_heads)
    }
}
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
struct Geometry {
    #[serde(default)]
    rms_norm_eps: RmsNormEpsilon,
    pub hidden_size: NonZeroUsize,
    pub intermediate_size: NonZeroUsize,
    pub num_hidden_layers: NonZeroUsize,
    pub linear_num_key_heads: NonZeroUsize,
    pub linear_num_value_heads: NonZeroUsize,
    pub linear_key_head_dim: NonZeroUsize,
    pub linear_value_head_dim: NonZeroUsize,
    #[serde(default = "four")]
    pub linear_conv_kernel_dim: NonZeroUsize,
    #[serde(flatten)]
    heads: GroupedQueryHeads,
    pub head_dim: NonZeroUsize,
    #[serde(default)]
    pub attention_bias: bool,
    layer_types: Option<Vec<Qwen35LayerType>>,
    #[serde(default = "four")]
    full_attention_interval: NonZeroUsize,
}

/// Validated dense text geometry, shared by payload compilers and the checkpoint widener.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen35GeometryWitness(Geometry);

impl Qwen35GeometryWitness {
    /// Read the checkpoint's text geometry and verify any mirrored width or head counts.
    pub fn read(checkpoint_dir: &Path) -> Result<Self> {
        Self::from_config(&crate::read::json(&checkpoint_dir.join("config.json"))?)
    }

    pub(crate) fn from_config(config: &Value) -> Result<Self> {
        let text = config.get("text_config").unwrap_or(config);
        let root_kind = config.get("model_type");
        let text_kind = config
            .get("text_config")
            .and_then(|nested| nested.get("model_type"));
        if root_kind.is_none() && text_kind.is_none() {
            return Err(invalid("missing Qwen3.5 model_type"));
        }
        for kind in root_kind.into_iter().chain(text_kind) {
            if !matches!(kind.as_str(), Some("qwen3_5_text" | "qwen3_5")) {
                return Err(invalid(format!("unsupported Qwen3.5 model_type {kind}")));
            }
        }
        let g = Geometry::deserialize(text)
            .map_err(|e| invalid(format!("invalid Qwen3.5 text geometry: {e}")))?;
        if g.layer_types
            .as_ref()
            .is_some_and(|v| v.len() != g.num_hidden_layers.get())
        {
            return Err(invalid("layer_types length must match num_hidden_layers"));
        }
        if !g
                .linear_num_value_heads
                .get()
                .is_multiple_of(g.linear_num_key_heads.get())
        {
            return Err(invalid(
                "Qwen3.5 attention head counts must form integer groups",
            ));
        }
        for (key, value) in [
            ("hidden_size", g.hidden_size),
            ("num_hidden_layers", g.num_hidden_layers),
            ("head_dim", g.head_dim),
            ("linear_key_head_dim", g.linear_key_head_dim),
            ("linear_value_head_dim", g.linear_value_head_dim),
            ("linear_conv_kernel_dim", g.linear_conv_kernel_dim),
            ("intermediate_size", g.intermediate_size),
            ("linear_num_key_heads", g.linear_num_key_heads),
            ("linear_num_value_heads", g.linear_num_value_heads),
            ("num_key_value_heads", g.heads.key_value),
            ("num_attention_heads", g.heads.query),
        ] {
            if config
                .get(key)
                .is_some_and(|v| v.as_u64() != Some(value.get() as u64))
            {
                return Err(invalid(format!("Qwen3.5 {key} mirrors disagree")));
            }
        }
        if let Some(eps) = config.get("rms_norm_eps") {
            if eps.as_f64().map(|v| v as f32) != Some(g.rms_norm_eps.0) {
                return Err(invalid("Qwen3.5 rms_norm_eps mirrors disagree"));
            }
        }
        Ok(Self(g))
    }

    pub fn layer_types(&self) -> impl ExactSizeIterator<Item = Qwen35LayerType> + '_ {
        (0..self.num_hidden_layers()).map(|i| match &self.0.layer_types {
            Some(schedule) => schedule[i],
            None if (i + 1).is_multiple_of(self.0.full_attention_interval.get()) => {
                Qwen35LayerType::FullAttention
            }
            None => Qwen35LayerType::LinearAttention,
        })
    }

    pub fn layer_type(&self, index: usize) -> Option<Qwen35LayerType> {
        self.layer_types().nth(index)
    }

    pub(super) fn attention_bias(&self) -> bool {
        self.0.attention_bias
    }

    /// Effective text epsilon shared by the host residual norms and DeltaNet RMSNormGated.
    pub fn rms_norm_eps(&self) -> f32 {
        self.0.rms_norm_eps.0
    }

    pub fn hidden_size(&self) -> usize {
        self.0.hidden_size.get()
    }

    pub fn num_hidden_layers(&self) -> usize {
        self.0.num_hidden_layers.get()
    }

    pub fn intermediate_size(&self) -> usize {
        self.0.intermediate_size.get()
    }

    pub fn linear_num_key_heads(&self) -> usize {
        self.0.linear_num_key_heads.get()
    }

    pub fn linear_num_value_heads(&self) -> usize {
        self.0.linear_num_value_heads.get()
    }

    pub fn linear_key_head_dim(&self) -> usize {
        self.0.linear_key_head_dim.get()
    }

    pub fn linear_value_head_dim(&self) -> usize {
        self.0.linear_value_head_dim.get()
    }

    pub fn linear_conv_kernel_dim(&self) -> usize {
        self.0.linear_conv_kernel_dim.get()
    }

    pub fn grouped_query_heads(&self) -> GroupedQueryHeads {
        self.0.heads
    }

    pub fn num_attention_heads(&self) -> usize {
        self.0.heads.query_count()
    }

    pub fn num_key_value_heads(&self) -> usize {
        self.0.heads.key_value.get()
    }

    pub fn head_dim(&self) -> usize {
        self.0.head_dim.get()
    }
}

pub(super) const PREFIXES: [&str; 2] = ["model.layers.", "model.language_model.layers."];

/// Bind header-derived lowering to its source geometry, including optional biases.
#[derive(Clone, Debug)]
pub(crate) struct SourceLayout {
    geometry: Qwen35GeometryWitness,
    prefix: &'static str,
    shapes: BTreeMap<String, (Vec<usize>, Dtype)>,
    head_counts: [(&'static str, usize, usize); 4],
}

impl SourceLayout {
    pub(super) fn new(
        geometry: Qwen35GeometryWitness,
        prefix: &'static str,
        dk: usize,
        dv: usize,
        dkv: usize,
        dq: usize,
    ) -> Result<Self> {
        let g = &geometry;
        let mut head_counts = [
            ("linear_num_key_heads", g.linear_num_key_heads(), dk),
            ("linear_num_value_heads", g.linear_num_value_heads(), dv),
            ("num_key_value_heads", g.num_key_value_heads(), dkv),
            ("num_attention_heads", g.num_attention_heads(), dq),
        ];
        for (_, base, value) in &mut head_counts {
            *value = add(*base, *value)?;
        }
        Ok(Self {
            geometry,
            prefix,
            shapes: BTreeMap::new(),
            head_counts,
        })
    }

    /// Compare every present mirror before publishing. Nested VLM configs retain their nesting.
    pub(crate) fn update_config(
        &self,
        source: Qwen35GeometryWitness,
        config: &mut Value,
    ) -> Result<()> {
        if source != self.geometry {
            return Err(invalid("Qwen3.5 text geometry changed since lowering"));
        }
        let root = config
            .as_object_mut()
            .ok_or_else(|| invalid("expected config object"))?;
        for (key, old, new) in self.head_counts {
            crate::checkpoint::update_u64_keys(
                root,
                &[key],
                old,
                new,
                "Qwen3.5 head-count mirrors disagree",
                "missing Qwen3.5 head count",
            )?;
        }
        Ok(())
    }

    pub(super) fn require(
        &mut self,
        headers: &BTreeMap<String, TensorInfo>,
        name: &str,
        shape: &[usize],
    ) -> Result<()> {
        let t = headers
            .get(name)
            .ok_or_else(|| SurgeonError::MissingTensor { name: name.into() })?;
        if !matches!(t.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32) {
            return Err(SurgeonError::UnsupportedDtype {
                name: name.into(),
                dtype: t.dtype,
            });
        }
        if t.shape != shape {
            return Err(invalid(format!(
                "{name}: expected shape {shape:?}, found {:?}",
                t.shape
            )));
        }
        self.shapes.insert(name.into(), (t.shape.clone(), t.dtype));
        Ok(())
    }

    pub(crate) fn validate_headers<'a>(
        &self,
        entries: impl Iterator<Item = (&'a String, &'a TensorInfo)>,
    ) -> Result<()> {
        let mut matched = 0;
        for (name, t) in entries {
            let Some(suffix) = name.strip_prefix(self.prefix) else {
                if PREFIXES.iter().any(|p| name.starts_with(p)) {
                    return Err(invalid("ambiguous Qwen3.5 layer prefixes"));
                }
                continue;
            };
            let (layer, field) = suffix
                .split_once('.')
                .ok_or_else(|| invalid(format!("malformed layer key {name}")))?;
            if layer
                .parse::<usize>()
                .ok()
                .is_none_or(|i| i >= self.geometry.num_hidden_layers() || layer != i.to_string())
            {
                return Err(invalid(format!("invalid Qwen3.5 layer index in {name}")));
            }
            if !field.starts_with("linear_attn.")
                && !field.starts_with("self_attn.")
                && !field.starts_with("mlp.")
            {
                continue;
            }
            match self.shapes.get(name) {
                Some((shape, dtype)) if *shape == t.shape && *dtype == t.dtype => matched += 1,
                _ => {
                    return Err(invalid(format!(
                        "unexpected tensor or changed geometry at {name}"
                    )));
                }
            }
        }
        if matched != self.shapes.len() {
            return Err(invalid(
                "Qwen3.5 projection inventory changed since lowering",
            ));
        }
        Ok(())
    }
}
