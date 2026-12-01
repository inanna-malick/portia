//! Check the selected static executable and independently read its deployed BF16 triplets.
use super::*;
use crate::numerics::checkpoint::rows::load_exact_selective_raw_rows;
use half::bf16;
use portia_core::LayerIndex;

pub(super) fn check_selection(
    cart: &WireCartridgeManifestJson,
    banks: &[String],
    placement: &QwenExportPlacement,
    options: &ExportSafetensorsOptions,
    has_dense: bool,
) -> Result<()> {
    if !cart.has_physical_audit() {
        return Ok(());
    }
    cart.verify_physical_executable()?;
    ensure!(
        !has_dense && options.projected_dense_edits.is_empty(),
        "certified physical export forbids additional projected tensor edits"
    );
    ensure!(
        options.native_slot_edits.is_empty() || !cart.native_slot_replacements.is_empty(),
        "certified physical export forbids additional native slot edits"
    );
    let expected: std::collections::BTreeSet<_> = cart
        .banks
        .iter()
        .filter(|(_, m)| m.values().any(|v| !v.is_empty()))
        .map(|(b, _)| b.0.wire_key())
        .collect();
    let selected: std::collections::BTreeSet<_> = banks.iter().map(String::as_str).collect();
    ensure!(
        expected == selected && selected.len() == banks.len(),
        "certified export must select exactly its measured named banks"
    );
    let widened = !expected.is_empty() || cart.permanent_static.values().any(|l| !l.is_empty());
    ensure!(
        match placement {
            QwenExportPlacement::ActiveWiden { widened_slots } =>
                if widened {
                    *widened_slots == cart.widened_slots
                } else {
                    *widened_slots == 0
                },
            QwenExportPlacement::NativeSlotReplace => !widened,
            QwenExportPlacement::ZeroWidenIdentity { .. } => false,
        },
        "certified physical export placement differs from the measured executable"
    );
    Ok(())
}

enum Source<'a> {
    Widened(&'a WireSlotEntryJson, usize),
    Native(&'a WireNativeMlpReplaceSpecJson, usize),
}
impl Source<'_> {
    fn input(&self, up: bool, d: usize) -> &[f32] {
        match self {
            Self::Widened(entry, i) => {
                if up {
                    &entry.w_up[*i]
                } else {
                    &entry.w_gate[*i]
                }
            }
            Self::Native(edit, i) => {
                let rows = if up { &edit.up_rows } else { &edit.gate_rows };
                &rows[*i * d..(*i + 1) * d]
            }
        }
    }
    fn output(&self, r: usize) -> f32 {
        match self {
            Self::Widened(entry, i) => entry.w_down[r][*i],
            Self::Native(edit, i) => edit.down_cols[r * edit.slot_indices.len() + i],
        }
    }
}

pub(super) fn read_back(
    stage: &Path,
    hf: &HfMlpConfigSummary,
    cart: &WireCartridgeManifestJson,
    added: usize,
) -> Result<()> {
    if !cart.has_physical_audit() {
        return Ok(());
    }
    let headers = load_checkpoint_headers(stage)?;
    let d = hf.hidden_size;
    let width = hf.intermediate_size + added;
    for layer in 0..hf.num_layers {
        let mut slots = BTreeMap::new();
        let key = LayerIndex::new(layer);
        for entry in cart.permanent_static.get(&key).into_iter().flatten().chain(
            cart.banks
                .values()
                .filter_map(|bank| bank.get(&key))
                .flatten(),
        ) {
            for (i, slot) in (entry.slot_lo..entry.slot_hi).enumerate() {
                ensure!(
                    slots.insert(slot, Source::Widened(entry, i)).is_none(),
                    "overlapping certified widened slot"
                );
            }
        }
        for native in cart
            .native_slot_replacements
            .iter()
            .filter(|n| n.layer_index == layer)
        {
            for (i, slot) in native.slot_indices.iter().enumerate() {
                ensure!(
                    slots.insert(*slot, Source::Native(native, i)).is_none(),
                    "overlapping certified native slot"
                );
            }
        }
        let mut ids: Vec<_> = slots
            .keys()
            .copied()
            .filter(|id| *id < hf.intermediate_size)
            .collect();
        ids.extend(hf.intermediate_size..width);
        if ids.is_empty() {
            continue;
        }
        let name = |projection| format!("{}.{layer}.mlp.{projection}_proj.weight", hf.layer_prefix);
        for (projection, up) in [("gate", false), ("up", true)] {
            let tensor = name(projection);
            let info = headers
                .get(&tensor)
                .with_context(|| format!("missing staged tensor {tensor}"))?;
            ensure!(
                info.dtype == safetensors::Dtype::BF16 && info.shape == [width, d],
                "invalid staged BF16 tensor {tensor}"
            );
            for part in ids.chunks(32) {
                let rows = load_exact_selective_raw_rows(stage, &tensor, part)?;
                for slot in part {
                    let expected = slots.get(slot).map(|s| s.input(up, d));
                    let row = rows.get(slot).context("missing certified staged row")?;
                    ensure!(
                        row.len() == 2 * d
                            && row.chunks_exact(2).enumerate().all(|(c, bytes)| bytes
                                == bf16::from_f32(expected.map_or(0., |v| v[c])).to_le_bytes()),
                        "staged certified {tensor} row {slot} differs from audited weights"
                    );
                }
            }
        }
        let down = name("down");
        let info = headers
            .get(&down)
            .with_context(|| format!("missing staged tensor {down}"))?;
        ensure!(
            info.dtype == safetensors::Dtype::BF16 && info.shape == [d, width],
            "invalid staged BF16 tensor {down}"
        );
        stream_exact_safetensor_2d_chunks_f64(
            stage,
            &down,
            None,
            32,
            |start, count, cols, data| {
                for r in 0..count {
                    for &slot in &ids {
                        let expected =
                            bf16::from_f32(slots.get(&slot).map_or(0., |s| s.output(start + r)))
                                .to_f64();
                        if data[r * cols + slot].to_bits() != expected.to_bits() {
                            return Err(crate::error::V2CompilerError::WireIntegrity(format!(
                                "staged certified {down} column {slot} differs at row {}",
                                start + r
                            )));
                        }
                    }
                }
                Ok(())
            },
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
