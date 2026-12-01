use anyhow::{ensure, Context, Result};
use portia_arch::wire::PinIntentSpec;
use portia_tensor_vm::in_weight::RamHeadWeights;
use safetensors_surgeon::{
    read_checkpoint_tensor_f64, CheckpointPatchPlan, Qwen35AttentionPayload, Qwen35GeometryWitness,
    Qwen35HybridWidenPlan, Qwen35LayerType,
};
use std::{collections::BTreeMap, path::Path};

pub(super) fn lower(
    checkpoint: &Path,
    specs: &[PinIntentSpec],
    plan: CheckpointPatchPlan,
) -> Result<CheckpointPatchPlan> {
    let g = Qwen35GeometryWitness::read(checkpoint)?;
    let cfg: serde_json::Value =
        serde_json::from_slice(&std::fs::read(checkpoint.join("config.json"))?)?;
    let text = cfg.get("text_config").unwrap_or(&cfg);
    let eps = match text.get("rms_norm_eps") {
        Some(e) => e.as_f64().context("invalid rms_norm_eps")?,
        None => 1e-6,
    } as f32;
    let mut layers = BTreeMap::<usize, Vec<_>>::new();
    for spec in specs {
        spec.validate(g.hidden_size())?;
        let layer = spec.layer.get();
        ensure!(
            g.layer_type(layer) == Some(Qwen35LayerType::LinearAttention),
            "PinIntent requires a DeltaNet layer, got {layer}"
        );
        layers
            .entry(layer)
            .or_default()
            .extend(spec.slots.iter().map(|s| (spec.span_close_wire, s)));
    }
    let heads = layers
        .values()
        .map(Vec::len)
        .max()
        .context("no PinIntent slots")?;
    let mut hybrid = Qwen35HybridWidenPlan::zero_widen_identity(heads, 0, 0, plan.output_strategy);
    for (layer, slots) in layers {
        let names = [
            "model.layers",
            "model.language_model.layers",
            "model.llm.layers",
        ]
        .map(|p| format!("{p}.{layer}.linear_attn.norm.weight"));
        let (shape, norm) = read_checkpoint_tensor_f64(checkpoint, &names)?;
        ensure!(
            shape == [g.linear_value_head_dim()],
            "invalid shared DeltaNet RMSNorm on layer {layer}"
        );
        let mut weights = RamHeadWeights::new(&g, heads)?;
        for (head, (close, slot)) in slots.into_iter().enumerate() {
            weights.pin_intent(
                head,
                slot.latch_wire,
                slot.discharge_wire,
                close,
                slot.read_wire,
                &slot.readout,
                norm[0] as f32,
                eps,
            )?;
        }
        hybrid.attention_payloads.insert(
            layer,
            Qwen35AttentionPayload::Delta(weights.into_payload()?),
        );
    }
    Ok(hybrid.append_attention_to(checkpoint, plan)?)
}
