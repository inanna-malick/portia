use super::receipt::ClipboardSlotPlacement;
use anyhow::{ensure, Context, Result};
use portia_arch::{
    model_identity::EffectiveTokenizer,
    wire::{PinIntentSpec, PinReadout, PulseDriver, RailInitPolicy},
};
use portia_tensor_vm::in_weight::{
    ports::{LexicalCommands, LexicalReceiver},
    RamHeadWeights,
};
use safetensors_surgeon::{
    read_checkpoint_tensor_f64, resolve_checkpoint_tensor_shard, CheckpointPatchPlan,
    Qwen35AttentionPayload, Qwen35GeometryWitness, Qwen35HybridWidenPlan, Qwen35LayerType,
};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

fn digest_tensor(checkpoint: &Path, suffix: &str) -> Result<[u8; 32]> {
    let names = ["model.", "model.language_model.", "model.llm."].map(|p| format!("{p}{suffix}"));
    let (path, _, base, info) = resolve_checkpoint_tensor_shard(checkpoint, &names)?;
    let mut stream = File::open(path)?;
    stream.seek(SeekFrom::Start(
        base.checked_add(info.data_offsets.0 as u64)
            .context("tensor offset overflow")?,
    ))?;
    let mut sha = Sha256::new();
    sha.update(format!("{:?}{:?}", info.dtype, info.shape));
    let bytes = info.data_offsets.1 - info.data_offsets.0;
    ensure!(
        std::io::copy(&mut stream.take(bytes as u64), &mut sha)? == bytes as u64,
        "truncated source for native clipboard"
    );
    Ok(sha.finalize().into())
}

pub(super) fn verify_signals(source: &Path, staged: &Path, specs: &[PinIntentSpec]) -> Result<()> {
    if specs.is_empty() {
        return Ok(());
    }
    // A lexical first-layer reader is completely determined by these source
    // tensors and the effective token table. Never re-fit to a changed stage.
    for name in [
        "embed_tokens.weight",
        "layers.0.input_layernorm.weight",
        "layers.0.linear_attn.norm.weight",
    ] {
        ensure!(
            digest_tensor(source, name)? == digest_tensor(staged, name)?,
            "staging changed the certified physical operand {name}"
        );
    }
    let expected = EffectiveTokenizer::read(source)?;
    let actual = EffectiveTokenizer::read(staged)?;
    ensure!(
        expected == actual,
        "staging changed native clipboard tokenizer"
    );
    Ok(())
}

fn lexical(driver: &PulseDriver) -> Result<&std::collections::BTreeMap<String, u32>> {
    driver
        .token_rows()
        .context("semantic pulse requires a fitted physical receiver")
}

pub(super) fn lower(
    checkpoint: &Path,
    specs: &[PinIntentSpec],
    plan: CheckpointPatchPlan,
) -> Result<(CheckpointPatchPlan, Vec<ClipboardSlotPlacement>)> {
    let g = Qwen35GeometryWitness::read(checkpoint)?;
    let tokenizer = EffectiveTokenizer::read(checkpoint)?;
    let mut commands = Vec::new();
    let mut slots = Vec::new();
    for spec in specs {
        spec.validate(g.hidden_size())?;
        ensure!(
            spec.layer.get() == 0 && spec.rail_init == RailInitPolicy::DirectNative,
            "a downstream register requires consumer evidence after the bootstrapped rail"
        );
        ensure!(
            g.layer_type(0) == Some(Qwen35LayerType::LinearAttention),
            "native lexical register requires input-layer DeltaNet"
        );
        for p in spec.ports() {
            for (piece, &id) in lexical(p)? {
                ensure!(
                    tokenizer.token_id(piece) == Some(id),
                    "PinIntent requires checkpoint tokenizer row {id} for {piece:?}"
                );
            }
        }
    }
    for (_, (spec, slot)) in PinIntentSpec::slots_by_id(specs)? {
        commands.push(LexicalCommands {
            latch: lexical(&slot.latch)?.values().copied().collect(),
            clear: lexical(&spec.span_close)?
                .values()
                .chain(lexical(&slot.discharge)?.values())
                .copied()
                .collect(),
            read: lexical(&slot.read)?.values().copied().collect(),
        });
        slots.push(slot);
    }
    let receiver = LexicalReceiver::open(checkpoint, &g, tokenizer.effective_vocab_size())?;
    let controls = receiver.cards(&commands)?;
    let (shape, gains) = read_checkpoint_tensor_f64(
        checkpoint,
        &[
            "model.layers.0.linear_attn.norm.weight",
            "model.language_model.layers.0.linear_attn.norm.weight",
            "model.llm.layers.0.linear_attn.norm.weight",
        ],
    )?;
    ensure!(
        shape == [g.linear_value_head_dim()],
        "invalid shared DeltaNet RMSNorm gain"
    );
    let gains: Vec<_> = gains.into_iter().map(|v| v as f32).collect();
    let mut weights = RamHeadWeights::new(&g, slots.len())?;
    let mut placements = Vec::new();
    let values_per_key = g.linear_num_value_heads() / g.linear_num_key_heads();
    for (head, (slot, card)) in slots.iter().zip(&controls).enumerate() {
        let PinReadout::PhysicalVector { direction } = &slot.readout else {
            anyhow::bail!("captured readout locus has no fitted physical direction");
        };
        weights.pin_intent(head, card, direction, &gains)?;
        let key_head = g
            .linear_num_key_heads()
            .checked_add(head)
            .context("clipboard key head overflow")?;
        placements.push(ClipboardSlotPlacement {
            id: slot.id,
            layer: portia_core::LayerIndex::new(0),
            key_head,
            value_head: key_head
                .checked_mul(values_per_key)
                .context("clipboard value head overflow")?,
            address: 0,
        });
    }
    let mut hybrid =
        Qwen35HybridWidenPlan::zero_widen_identity(slots.len(), 0, 0, plan.output_strategy);
    hybrid
        .attention_payloads
        .insert(0, Qwen35AttentionPayload::Delta(weights.into_payload()?));
    Ok((hybrid.append_attention_to(checkpoint, plan)?, placements))
}
