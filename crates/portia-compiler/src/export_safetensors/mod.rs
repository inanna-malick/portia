//! Bounded-memory (`< 12 MiB` RSS, zero Python/PyTorch) streaming `.safetensors` checkpoint
//! exporter powered by [`safetensors_surgeon`].
//!
//! Materializes a compiled [`WireCartridgeManifestJson`]'s `permanent_static` (and any opted-in
//! `--include-bank`) SwiGLU slots directly into a single-file or multi-shard HuggingFace
//! checkpoint directory, widening `intermediate_size: M -> M + K` uniformly across all layers.

mod hf_config;

use crate::model_identity::{inspect_runtime_provenance, WorkerLaunchOptions};
use crate::wire::{WireCartridgeManifestJson, WireSlotEntryJson};
use anyhow::{bail, Context, Result};
use hf_config::{
    inspect_hf_config, stamp_entry_into_layer_buffers, validate_checkpoint_identity,
    write_exported_model_provenance, LayerAppendBuffers,
};
use safetensors_surgeon::{
    apply_checkpoint_patch, LayerMlpAppendSpec, MlpWidenPlan, OutputStrategy, PatchReceipt,
};
use std::collections::BTreeMap;
use std::path::Path;

/// Options controlling `export-safetensors` provenance and dynamic-bank export gates.
#[derive(Debug, Clone, Default)]
pub struct ExportSafetensorsOptions {
    /// Allow exporting only `permanent_static` even when the cartridge also declares dynamic `banks`.
    pub static_only: bool,
    /// Worker/model provenance override options (`allow_cartridge_model_mismatch` or `model_family`).
    pub launch_options: WorkerLaunchOptions,
}

/// Stream-patch `checkpoint_dir` into `out_dir` with `< 12 MiB` bounded working memory, widening
/// all layers `M -> M + added_slots` and stamping `cartridge`'s `permanent_static` (+ `include_banks`).
pub fn export_cartridge_to_safetensors_dir(
    checkpoint_dir: &Path,
    cartridge_json: &Path,
    out_dir: &Path,
    include_banks: &[String],
    copy_unmodified_shards: bool,
) -> Result<PatchReceipt> {
    export_cartridge_to_safetensors_dir_with_options(
        checkpoint_dir,
        cartridge_json,
        out_dir,
        include_banks,
        copy_unmodified_shards,
        &ExportSafetensorsOptions::default(),
    )
}

/// Stream-patch `checkpoint_dir` into `out_dir` with explicit [`ExportSafetensorsOptions`].
pub fn export_cartridge_to_safetensors_dir_with_options(
    checkpoint_dir: &Path,
    cartridge_json: &Path,
    out_dir: &Path,
    include_banks: &[String],
    copy_unmodified_shards: bool,
    options: &ExportSafetensorsOptions,
) -> Result<PatchReceipt> {
    let prov = inspect_runtime_provenance(
        &checkpoint_dir.to_string_lossy(),
        cartridge_json,
        &options.launch_options,
    )
    .context("checkpoint <-> cartridge provenance verification failed before safetensors export")?;
    let hf = inspect_hf_config(checkpoint_dir)?;
    let raw_cart = std::fs::read_to_string(cartridge_json)
        .with_context(|| format!("failed to read {}", cartridge_json.display()))?;
    let cart = WireCartridgeManifestJson::from_json_str(&raw_cart).with_context(|| {
        format!(
            "invalid WireCartridgeManifestJson in {}",
            cartridge_json.display()
        )
    })?;
    cart.verify_schema_integrity()
        .context("cartridge failed verify_schema_integrity() before safetensors export")?;

    if cart.base_intermediate_size != hf.intermediate_size {
        bail!(
            "cartridge base_intermediate_size ({}) != checkpoint intermediate_size ({})",
            cart.base_intermediate_size,
            hf.intermediate_size
        );
    }
    validate_checkpoint_identity(&cart, &hf)?;
    if !cart.banks.is_empty() && include_banks.is_empty() && !options.static_only {
        let available: Vec<String> = cart
            .banks
            .keys()
            .map(|k| k.0.wire_key().to_string())
            .collect();
        bail!(
            "cartridge declares dynamic banks {available:?}; pass explicit --include-bank or set static_only=true"
        );
    }
    let added_slots = cart.widened_slots;
    if added_slots == 0 {
        bail!("cartridge widened_slots must be > 0 for safetensors export");
    }

    let mut by_layer: BTreeMap<usize, Vec<&WireSlotEntryJson>> = BTreeMap::new();
    for (lk, entries) in &cart.permanent_static {
        by_layer.entry(lk.get()).or_default().extend(entries.iter());
    }
    if !options.static_only {
        for raw_bank in include_banks {
            let bank = portia_core::CartridgeBank::from_wire_key(raw_bank)
                .map(portia_core::WireBankKey)
                .ok_or_else(|| anyhow::anyhow!("invalid --include-bank wire key {raw_bank:?}"))?;
            let bank_map = cart.banks.get(&bank).ok_or_else(|| {
                anyhow::anyhow!("requested --include-bank {bank:?} not found in cartridge")
            })?;
            for (lk, entries) in bank_map {
                by_layer.entry(lk.get()).or_default().extend(entries.iter());
            }
        }
    }
    if by_layer.is_empty() {
        bail!("no slot entries found in permanent_static or requested --include-bank set");
    }

    let mut target_layers = Vec::with_capacity(by_layer.len());
    for (layer_index, entries) in by_layer {
        let len = added_slots * hf.hidden_size;
        let mut bufs = LayerAppendBuffers {
            occupied: vec![false; added_slots],
            gate_rows: vec![0.0_f32; len],
            up_rows: vec![0.0_f32; len],
            down_cols: vec![0.0_f32; len],
        };
        for e in entries {
            stamp_entry_into_layer_buffers(e, &hf, added_slots, &mut bufs)?;
        }
        target_layers.push(LayerMlpAppendSpec {
            layer_index,
            gate_rows: bufs.gate_rows,
            up_rows: bufs.up_rows,
            down_cols: bufs.down_cols,
        });
    }

    let plan = MlpWidenPlan {
        layer_prefix: hf.layer_prefix,
        num_layers: hf.num_layers,
        hidden_size: hf.hidden_size,
        base_intermediate_size: hf.intermediate_size,
        added_slots,
        target_layers,
        layer_scope: safetensors_surgeon::MlpWideningScope::UniformAllLayers,
        output_strategy: if copy_unmodified_shards {
            OutputStrategy::CopyUnmodifiedShards
        } else {
            OutputStrategy::HardlinkUnmodifiedShards
        },
    }
    .into_patch_plan()
    .context("safetensors-surgeon MlpWidenPlan validation failed")?;

    let receipt = apply_checkpoint_patch(checkpoint_dir, out_dir, &plan)
        .context("safetensors-surgeon apply_checkpoint_patch failed")?;

    write_exported_model_provenance(out_dir, &prov, added_slots, include_banks)?;
    Ok(receipt)
}
