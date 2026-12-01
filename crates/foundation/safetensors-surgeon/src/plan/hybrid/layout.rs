use super::{add, invalid, Result};
use crate::SurgeonError;
use safetensors::{tensor::TensorInfo, Dtype};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::num::NonZeroUsize;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(super) enum LayerType {
    LinearAttention,
    FullAttention,
}

fn four() -> NonZeroUsize {
    NonZeroUsize::new(4).unwrap()
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub(super) struct Geometry {
    pub hidden_size: NonZeroUsize,
    pub intermediate_size: NonZeroUsize,
    pub num_hidden_layers: NonZeroUsize,
    pub linear_num_key_heads: NonZeroUsize,
    pub linear_num_value_heads: NonZeroUsize,
    pub linear_key_head_dim: NonZeroUsize,
    pub linear_value_head_dim: NonZeroUsize,
    #[serde(default = "four")]
    pub linear_conv_kernel_dim: NonZeroUsize,
    pub num_attention_heads: NonZeroUsize,
    pub num_key_value_heads: NonZeroUsize,
    pub head_dim: NonZeroUsize,
    #[serde(default)]
    pub attention_bias: bool,
    layer_types: Option<Vec<LayerType>>,
    #[serde(default = "four")]
    full_attention_interval: NonZeroUsize,
}

impl Geometry {
    pub fn parse(config: &Value) -> Result<Self> {
        let text = config.get("text_config").unwrap_or(config);
        if let Some(kind) = text.get("model_type") {
            if !matches!(kind.as_str(), Some("qwen3_5_text" | "qwen3_5")) {
                return Err(invalid(format!("unsupported Qwen3.5 model_type {kind}")));
            }
        }
        let g: Self = serde_json::from_value(text.clone())
            .map_err(|e| invalid(format!("invalid Qwen3.5 text geometry: {e}")))?;
        if g.layer_types
            .as_ref()
            .is_some_and(|v| v.len() != g.num_hidden_layers.get())
        {
            return Err(invalid("layer_types length must match num_hidden_layers"));
        }
        if !g
            .num_attention_heads
            .get()
            .is_multiple_of(g.num_key_value_heads.get())
            || !g
                .linear_num_value_heads
                .get()
                .is_multiple_of(g.linear_num_key_heads.get())
        {
            return Err(invalid(
                "Qwen3.5 attention head counts must form integer groups",
            ));
        }
        Ok(g)
    }

    pub fn layer_type(&self, i: usize) -> LayerType {
        if let Some(schedule) = &self.layer_types {
            schedule[i]
        } else if (i + 1).is_multiple_of(self.full_attention_interval.get()) {
            LayerType::FullAttention
        } else {
            LayerType::LinearAttention
        }
    }
}

pub(super) const PREFIXES: [&str; 2] = ["model.layers.", "model.language_model.layers."];

/// Bind header-derived lowering to its source geometry, including optional biases.
#[derive(Clone, Debug)]
pub(crate) struct SourceLayout {
    geometry: Geometry,
    prefix: &'static str,
    shapes: BTreeMap<String, (Vec<usize>, Dtype)>,
    head_counts: [(&'static str, usize, usize); 4],
}

impl SourceLayout {
    pub(super) fn new(
        geometry: Geometry,
        prefix: &'static str,
        dk: usize,
        dv: usize,
        dkv: usize,
        dq: usize,
    ) -> Result<Self> {
        let g = &geometry;
        let mut head_counts = [
            ("linear_num_key_heads", g.linear_num_key_heads.get(), dk),
            ("linear_num_value_heads", g.linear_num_value_heads.get(), dv),
            ("num_key_value_heads", g.num_key_value_heads.get(), dkv),
            ("num_attention_heads", g.num_attention_heads.get(), dq),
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
    pub(crate) fn update_config(&self, config: &mut Value) -> Result<()> {
        if Geometry::parse(config)? != self.geometry {
            return Err(invalid("Qwen3.5 text geometry changed since lowering"));
        }
        let root = config
            .as_object_mut()
            .ok_or_else(|| invalid("expected config object"))?;
        // The existing MLP lowerer applies the new intermediate_size separately.
        if root
            .get("intermediate_size")
            .is_some_and(|v| v.as_u64() != Some(self.geometry.intermediate_size.get() as u64))
        {
            return Err(invalid("Qwen3.5 intermediate_size mirrors disagree"));
        }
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
            if layer.parse::<usize>().ok().is_none_or(|i| {
                i >= self.geometry.num_hidden_layers.get() || layer != i.to_string()
            }) {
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
                    )))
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
