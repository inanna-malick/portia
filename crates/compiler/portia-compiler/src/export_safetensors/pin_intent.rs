#[cfg(test)]
pub(super) mod shutter_test;
#[cfg(test)]
pub(super) mod tests;
mod transport;
mod phase;
pub use phase::{check_consumer_window, materialize_reference_rail_teardown, materialize_phase_carrier_preview, phase_carrier_entry,verify_phase_carrier};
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
pub use transport::{prepare_rail_capture, prepare_rail_frame, verify_installed_rail_producer, receiver_rail_capture_layer};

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
    let mut operands = std::collections::BTreeSet::from(["embed_tokens.weight".to_string()]);
    for spec in specs {
        for suffix in ["input_layernorm.weight", "linear_attn.norm.weight"] {
            operands.insert(format!("layers.{}.{suffix}", spec.layer.get()));
        }
        let witness = match &spec.rail_init {
            RailInitPolicy::CapturedToken0SwiGlu(w) => Some(w.as_ref()),
            RailInitPolicy::FittedSemantic(f) => f.rail.as_ref(),
            RailInitPolicy::DirectNative | RailInitPolicy::Token0SwiGlu => None,
        };
        if let Some(w) = witness {
            // The permitted zero tail in an upstream MLP changes tensor shape.
            // Verify the installed producer rows in their actual positions.
            transport::check_producer_rows(
                staged,
                &w.frame,
                w.producer_slot_lo,
                w.probe_count,
                w.amplitude,
                &Qwen35GeometryWitness::read(staged)?,
            )?;
        }
    }
    for name in operands {
        ensure!(
            digest_tensor(source, &name)? == digest_tensor(staged, &name)?,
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

/// Record phase-restricted native heads in the actual checkpoint config before
/// the staged substrate hash is taken. Regular bank overlays never own these
/// Q/K/V or output weights.
pub(super) fn install_recurrent_marker(
    staged: &Path,
    specs: &[PinIntentSpec],
    placements: &[ClipboardSlotPlacement],
    executable: &str,
    native_source: Option<portia_arch::wire::deployment::recurrent::NativeSourceCommitment>,
) -> Result<()> {
    use portia_arch::wire::deployment::recurrent::{RecurrentHost, RecurrentHostSlot};
    if placements.is_empty() {
        return Ok(());
    }
    let mut slots = Vec::new();
    for spec in specs {
        let RailInitPolicy::FittedSemantic(fit) = &spec.rail_init else {
            continue;
        };
        for (&id, slot) in &fit.slots {
            if slot.phase_roles.is_empty() {
                continue;
            }
            let pos = placements
                .iter()
                .find(|p| p.id == id)
                .context("switched slot lacks a physical location")?;
            slots.push(RecurrentHostSlot {
                slot: id,
                layer: pos.layer,
                key_head: pos.key_head,
                value_head: pos.value_head,
                address: pos.address,
                phase_roles: slot.phase_roles.clone(),
            });
        }
    }
    let mut protected_siblings: Vec<_> = placements
        .iter()
        .filter(|p| !slots.iter().any(|s| s.slot == p.id))
        .cloned()
        .collect();
    let file = staged.join("config.json");
    let mut config: serde_json::Value = serde_json::from_reader(File::open(&file)?)?;
    let parent = config
        .as_object_mut()
        .context("invalid native checkpoint config")?;
    ensure!(!parent.contains_key("portia_recurrent_host"),
        "additional native registers on a marked checkpoint require one original compilation covering the complete installation");
    if slots.is_empty() {
        return Ok(());
    }
    slots.sort_by_key(|s| s.slot);
    protected_siblings.sort_by_key(|p| p.id);
    let marker = RecurrentHost {
        native_source: native_source.context("missing original input for the switched native register")?,
        pin_executable_sha256: executable.into(),
        slots,
        protected_siblings,
    };
    marker.validate()?;
    parent.insert(
        "portia_recurrent_host".into(),
        serde_json::to_value(marker)?,
    );
    let bytes = serde_json::to_vec_pretty(&config)?;
    // Private staging may share unmodified files. Replace the inode, never
    // truncate a hardlink to the input checkpoint.
    use std::io::Write;
    let mut tmp = tempfile::NamedTempFile::new_in(staged)?;
    tmp.write_all(&bytes)?;
    tmp.as_file().sync_all()?;
    tmp.persist(file)?;
    Ok(())
}

/// A same-layer MLP executes after the register reads its input. Widening
/// earlier MLPs with zero tails preserves the incoming mathematical map;
/// numerical transport still passes the stock BF16 guard.
fn compatible_edits(plan: &CheckpointPatchPlan, receiver: usize) -> bool {
    use safetensors_surgeon::{ColFill, RowFill, TensorEdit};
    plan.edits().iter().all(|(name, edit)| {
        let Some((_, suffix)) = name.split_once("layers.") else {
            return false;
        };
        let Some((index, op)) = suffix.split_once('.') else {
            return false;
        };
        let Ok(layer) = index.parse::<usize>() else {
            return false;
        };
        if layer > receiver || (layer == receiver && op.starts_with("mlp.")) {
            return true;
        }
        if !op.starts_with("mlp.") {
            return false;
        }
        match edit {
            TensorEdit::AppendRows2D {
                fill: RowFill::Zeros { .. },
            }
            | TensorEdit::AppendCols2D {
                fill: ColFill::Zeros { .. },
            } => true,
            TensorEdit::AppendRows2D {
                fill: RowFill::Values { data, .. },
            }
            | TensorEdit::AppendCols2D {
                fill: ColFill::Values { data, .. },
            } => data.iter().all(|v| *v == 0.),
            _ => false,
        }
    })
}

fn lexical(driver: &PulseDriver) -> Result<&std::collections::BTreeMap<String, u32>> {
    driver
        .token_rows()
        .context("semantic pulse requires a fitted physical receiver")
}

pub(super) fn lower(
    checkpoint: &Path,
    evidence_dir: &Path,
    specs: &[PinIntentSpec],
    plan: CheckpointPatchPlan,
) -> Result<(CheckpointPatchPlan, Vec<ClipboardSlotPlacement>)> {
    use std::collections::BTreeMap;
    let g = Qwen35GeometryWitness::read(checkpoint)?;
    let tokenizer = EffectiveTokenizer::read(checkpoint)?;
    let mut grouped = BTreeMap::<usize, Vec<_>>::new();
    for spec in specs {
        spec.validate(g.hidden_size())?;
    }
    for (_, (spec, slot)) in PinIntentSpec::slots_by_id(specs)? {
        grouped
            .entry(spec.layer.get())
            .or_default()
            .push((spec, slot));
    }
    let mut placements = Vec::new();
    let heads = grouped
        .values()
        .map(Vec::len)
        .max()
        .context("no native checkpoint cards")?;
    let mut hybrid = Qwen35HybridWidenPlan::zero_widen_identity(heads, 0, 0, plan.output_strategy);
    for (layer, slots) in grouped {
        let policy = &slots[0].0.rail_init;
        ensure!(
            slots.iter().all(|(s, _)| match (policy,&s.rail_init) {
                (RailInitPolicy::FittedSemantic(a),RailInitPolicy::FittedSemantic(b)) =>
                    a.installed_substrate_sha256==b.installed_substrate_sha256 && a.rail==b.rail,
                _=>&s.rail_init == policy,
            }),
            "inconsistent rail custody on shared receiver"
        );
        let receiver = match policy {
            RailInitPolicy::DirectNative if layer == 0 => {
                LexicalReceiver::open(checkpoint, &g, tokenizer.effective_vocab_size())?
            }
            RailInitPolicy::DirectNative | RailInitPolicy::Token0SwiGlu => anyhow::bail!(
                "a downstream register requires consumer evidence after the bootstrapped rail"
            ),
            RailInitPolicy::FittedSemantic(f) => {
                let installed =
                    portia_arch::wire::deployment::InstalledSubstrate::read(checkpoint)?;
                ensure!(
                    installed.sha256 == f.installed_substrate_sha256,
                    "semantic native source differs from fitted checkpoint"
                );
                ensure!(
                    compatible_edits(&plan, layer) && specs.iter().all(|s| s.layer.get() >= layer),
                    "semantic receiver predates a concurrent upstream edit"
                );
                if let Some(w) = &f.rail {
                    transport::receiver(
                        checkpoint,
                        evidence_dir,
                        w,
                        layer,
                        &g,
                        tokenizer.effective_vocab_size(),
                    )?
                } else {
                    ensure!(layer == 0, "missing semantic rail producer");
                    LexicalReceiver::open(checkpoint, &g, tokenizer.effective_vocab_size())?
                }
            }
            RailInitPolicy::CapturedToken0SwiGlu(w) => {
                // The archive must reflect every upstream edit, including other cards
                // that write back to the residual. Mount/compose those first and
                // collect this receiver against that actual precursor.
                ensure!(
                    compatible_edits(&plan, layer) && specs.iter().all(|s| s.layer.get() >= layer),
                    "physical consumer capture predates a concurrent upstream edit"
                );
                transport::receiver(
                    checkpoint,
                    evidence_dir,
                    w,
                    layer,
                    &g,
                    tokenizer.effective_vocab_size(),
                )?
            }
        };
        ensure!(
            g.layer_type(layer) == Some(Qwen35LayerType::LinearAttention),
            "native register requires a DeltaNet consumer at layer {layer}"
        );
        let controls = if matches!(policy, RailInitPolicy::FittedSemantic(_)) {
            let mut cards = Vec::with_capacity(slots.len());
            for (spec, slot) in &slots {
                let RailInitPolicy::FittedSemantic(f) = &spec.rail_init else {
                    anyhow::bail!("mixed register source on native receiver")
                };
                let fit = &f.slots[&slot.id];
                let [write, latch, read, rail] = &fit.controls;
                receiver.verify_positive_rail(rail)?;
                cards.push(portia_tensor_vm::in_weight::RegisterControls {
                    write: write.clone(),
                    latch: latch.clone(),
                    read: read.clone(),
                    rail: rail.clone(),
                });
            }
            cards
        } else {
            let mut commands = Vec::new();
            for (spec, slot) in &slots {
                for driver in [&spec.span_close, &slot.latch, &slot.discharge, &slot.read] {
                    for (piece, &id) in lexical(driver)? {
                        ensure!(
                            tokenizer.token_id(piece) == Some(id),
                            "PinIntent requires checkpoint tokenizer row {id} for {piece:?}"
                        );
                    }
                }
                commands.push(LexicalCommands {
                    latch: lexical(&slot.latch)?.values().copied().collect(),
                    clear: lexical(&spec.span_close)?
                        .values()
                        .chain(lexical(&slot.discharge)?.values())
                        .copied()
                        .collect(),
                    read: lexical(&slot.read)?.values().copied().collect(),
                });
            }
            receiver.cards(&commands)?
        };
        let gain_names = ["model.", "model.language_model.", "model.llm."]
            .map(|p| format!("{p}layers.{layer}.linear_attn.norm.weight"));
        let (shape, gains) = read_checkpoint_tensor_f64(checkpoint, &gain_names)?;
        ensure!(
            shape == [g.linear_value_head_dim()],
            "invalid shared DeltaNet RMSNorm gain"
        );
        let gains: Vec<_> = gains.into_iter().map(|x| x as f32).collect();
        let mut weights = RamHeadWeights::new(&g, heads)?;
        for (head, ((spec, slot), card)) in slots.iter().zip(&controls).enumerate() {
            let direction = match (&slot.readout, &spec.rail_init) {
                (PinReadout::PhysicalVector { direction }, _) => direction,
                (PinReadout::CapturedLocus { .. }, RailInitPolicy::FittedSemantic(f)) => {
                    &f.slots[&slot.id].readout
                }
                (PinReadout::CapturedLocus { .. }, _) => {
                    anyhow::bail!("captured readout locus has no fitted physical direction")
                }
            };
            weights.pin_intent(head, card, direction, &gains)?;
            let key_head = g
                .linear_num_key_heads()
                .checked_add(head)
                .context("native key head overflow")?;
            let group = g.linear_num_value_heads() / g.linear_num_key_heads();
            placements.push(ClipboardSlotPlacement {
                id: slot.id,
                layer: portia_core::LayerIndex::new(layer),
                key_head,
                value_head: key_head
                    .checked_mul(group)
                    .context("native value head overflow")?,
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

#[cfg(test)]
pub(super) use transport::receiver as verify_measured_consumer;
