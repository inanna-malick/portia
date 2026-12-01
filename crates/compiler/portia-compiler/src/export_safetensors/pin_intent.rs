use super::receipt::ClipboardSlotPlacement;
use anyhow::{ensure, Context, Result};
use portia_arch::{model_identity::EffectiveTokenizer, wire::PinIntentSpec};
use portia_tensor_vm::in_weight::RamHeadWeights;
use safetensors_surgeon::{
    read_checkpoint_tensor_f64, CheckpointPatchPlan, Qwen35AttentionPayload, Qwen35GeometryWitness,
    Qwen35HybridWidenPlan, Qwen35LayerType,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

/// Verify both the source and the fully composed checkpoint: vocabulary patches and
/// upstream native/dense edits can change a command even when its layout remains valid.
pub(super) fn verify_signals(checkpoint: &Path, specs: &[PinIntentSpec]) -> Result<()> {
    if specs.is_empty() {
        return Ok(());
    }
    let g = Qwen35GeometryWitness::read(checkpoint)?;
    let tokenizer = EffectiveTokenizer::read(checkpoint)?;
    let mut layers = BTreeMap::<usize, BTreeMap<usize, BTreeSet<u32>>>::new();
    for s in specs {
        s.validate(g.hidden_size())?;
        let controls = layers.entry(s.layer.get()).or_default();
        for p in s.ports() {
            for (piece, &id) in &p.tokens {
                ensure!(
                    tokenizer.token_id(piece) == Some(id),
                    "PinIntent requires checkpoint tokenizer row {id} for {piece:?}"
                );
            }
            let triggers = p.tokens.values().copied().collect::<BTreeSet<_>>();
            ensure!(
                controls.get(&p.wire).is_none_or(|old| old == &triggers),
                "PinIntent residual {} has inconsistent signals across clipboards",
                p.wire
            );
            controls.insert(p.wire, triggers);
        }
    }
    for (layer, controls) in layers {
        portia_tensor_vm::in_weight::ports::verify_token_pulse_ports(
            checkpoint,
            &g,
            layer,
            tokenizer.effective_vocab_size(),
            &controls,
        )?;
    }
    Ok(())
}

pub(super) fn lower(
    checkpoint: &Path,
    specs: &[PinIntentSpec],
    plan: CheckpointPatchPlan,
) -> Result<(CheckpointPatchPlan, Vec<ClipboardSlotPlacement>)> {
    verify_signals(checkpoint, specs).context("verifying source PinIntent control signals")?;
    let g = Qwen35GeometryWitness::read(checkpoint)?;
    let eps = g.rms_norm_eps();
    let mut layers = BTreeMap::<usize, Vec<_>>::new();
    for (_, (spec, slot)) in PinIntentSpec::slots_by_id(specs)? {
        let layer = spec.layer.get();
        ensure!(
            g.layer_type(layer) == Some(Qwen35LayerType::LinearAttention),
            "PinIntent requires a DeltaNet layer, got {layer}"
        );
        layers
            .entry(layer)
            .or_default()
            .push((spec.span_close.wire, slot));
    }
    let heads = layers
        .values()
        .map(Vec::len)
        .max()
        .context("no PinIntent slots")?;
    let mut hybrid = Qwen35HybridWidenPlan::zero_widen_identity(heads, 0, 0, plan.output_strategy);
    let mut placements = Vec::new();
    let values_per_key = g.linear_num_value_heads() / g.linear_num_key_heads();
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
                slot.latch.wire,
                slot.discharge.wire,
                close,
                slot.read.wire,
                &slot.readout,
                norm[0] as f32,
                eps,
            )?;
            let key_head = g
                .linear_num_key_heads()
                .checked_add(head)
                .context("clipboard key head overflow")?;
            let value_head = key_head
                .checked_mul(values_per_key)
                .context("clipboard value head overflow")?;
            placements.push(ClipboardSlotPlacement {
                id: slot.id,
                layer: portia_core::LayerIndex::new(layer),
                key_head,
                value_head,
                address: 0,
            });
        }
        hybrid.attention_payloads.insert(
            layer,
            Qwen35AttentionPayload::Delta(weights.into_payload()?),
        );
    }
    Ok((hybrid.append_attention_to(checkpoint, plan)?, placements))
}
