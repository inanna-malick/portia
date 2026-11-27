//! HuggingFace checkpoint `config.json` inspection, width/family guardrails, and
//! slot-buffer stamping for `export_safetensors` (`export_safetensors::hf_config`).

use crate::model_identity::RuntimeProvenance;
use crate::numerics::checkpoint::qwen_config::{
    is_qwen35_hybrid_model_type, is_qwen3_dense_model_type,
};
use crate::wire::{ManifestCoordKey, WireCartridgeManifest, WireSlotEntryJson};
use anyhow::{bail, Context, Result};
use portia_core::{BaseIntermediateSize, ModelFamily, PhysicalSlotIndex};
use serde_json::Value;
use std::path::Path;

#[derive(Debug, Clone)]
pub(super) struct HfMlpConfigSummary {
    pub layer_prefix: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    /// Top-level or `text_config` `model_type` from `config.json` (absent on some checkpoints).
    pub model_type: Option<String>,
}

pub(super) fn inspect_hf_config(checkpoint_dir: &Path) -> Result<HfMlpConfigSummary> {
    let cfg_path = checkpoint_dir.join("config.json");
    let raw = std::fs::read_to_string(&cfg_path)
        .with_context(|| format!("failed to read {}", cfg_path.display()))?;
    let val: Value = serde_json::from_str(&raw)
        .with_context(|| format!("invalid JSON in {}", cfg_path.display()))?;

    let (section, has_text_cfg) = match val.get("text_config") {
        Some(tc) if tc.is_object() => (tc, true),
        _ => (&val, false),
    };
    let num_layers = section
        .get("num_hidden_layers")
        .and_then(Value::as_u64)
        .ok_or_else(|| anyhow::anyhow!("missing num_hidden_layers in {}", cfg_path.display()))?
        as usize;
    let hidden_size = section
        .get("hidden_size")
        .and_then(Value::as_u64)
        .ok_or_else(|| anyhow::anyhow!("missing hidden_size in {}", cfg_path.display()))?
        as usize;
    let intermediate_size = section
        .get("moe_intermediate_size")
        .or_else(|| val.get("moe_intermediate_size"))
        .or_else(|| section.get("intermediate_size"))
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "missing intermediate_size or moe_intermediate_size in {}",
                cfg_path.display()
            )
        })? as usize;

    let idx_path = checkpoint_dir.join("model.safetensors.index.json");
    let layer_prefix = if idx_path.exists() {
        let idx_raw = std::fs::read_to_string(&idx_path)?;
        if idx_raw.contains("\"model.language_model.layers.") {
            "model.language_model.layers".to_string()
        } else if idx_raw.contains("\"model.llm.layers.") {
            "model.llm.layers".to_string()
        } else {
            "model.layers".to_string()
        }
    } else if has_text_cfg {
        "model.language_model.layers".to_string()
    } else {
        "model.layers".to_string()
    };

    let model_type = val
        .get("model_type")
        .or_else(|| section.get("model_type"))
        .and_then(Value::as_str)
        .map(str::to_string);

    Ok(HfMlpConfigSummary {
        layer_prefix,
        num_layers,
        hidden_size,
        intermediate_size,
        model_type,
    })
}

fn normalize_identity(raw: &str) -> String {
    raw.chars()
        .filter(char::is_ascii_alphanumeric)
        .flat_map(char::to_lowercase)
        .collect()
}

fn model_type_matches_family(model_type: &str, family: &str) -> bool {
    if crate::model_identity::is_inkling2_model_type(model_type) {
        return crate::model_identity::normalize_model_identifier(family)
            == crate::model_identity::INKLING_2_MINI_MODEL_ID;
    }
    if is_qwen3_dense_model_type(model_type) {
        return ModelFamily::parse_flexible(family).is_ok_and(|f| f.is_qwen3())
            || matches!(
                family.trim().to_ascii_lowercase().as_str(),
                "custom/qwen3" | "custom/qwen3-base"
            );
    }
    if is_qwen35_hybrid_model_type(model_type) {
        return ModelFamily::parse_flexible(family).is_ok_and(|f| f.is_qwen3_5())
            || matches!(
                family.trim().to_ascii_lowercase().as_str(),
                "custom/qwen3.5" | "custom/qwen3.5-base"
            );
    }
    let (nt, nf) = (normalize_identity(model_type), normalize_identity(family));
    nt.is_empty() || nf.is_empty() || nf.contains(&nt) || nt.contains(&nf)
}

/// Reject a checkpoint whose declared architecture/width does not match the cartridge.
pub(super) fn validate_checkpoint_identity<K: ManifestCoordKey>(
    cart: &WireCartridgeManifest<K>,
    hf: &HfMlpConfigSummary,
) -> Result<()> {
    let mut cart_dim: Option<usize> = None;
    for d in cart
        .permanent_static
        .values()
        .flatten()
        .chain(cart.banks.values().flat_map(|m| m.values()).flatten())
        .map(|entry| entry.w_down.len())
        .chain(cart.vocab_patches.iter().map(|vp| vp.embed_row.len()))
    {
        if let Some(prev) = cart_dim {
            if prev != d {
                bail!("cartridge entries disagree on hidden_dim ({prev} vs {d})");
            }
        }
        cart_dim = Some(d);
    }
    if let Some(d) = cart_dim {
        if d != hf.hidden_size {
            bail!(
                "cartridge hidden_dim ({d}) != checkpoint hidden_size ({})",
                hf.hidden_size
            );
        }
    }
    if let (Some(model_type), Some(family)) = (hf.model_type.as_deref(), cart.model_family()?) {
        if !model_type_matches_family(model_type, family) {
            bail!(
                "cartridge model family ({family}) does not match checkpoint model_type ({model_type})"
            );
        }
    }
    Ok(())
}

pub(super) struct LayerAppendBuffers {
    pub occupied: Vec<bool>,
    pub gate_rows: Vec<f32>,
    pub up_rows: Vec<f32>,
    pub down_cols: Vec<f32>,
}

pub(super) fn stamp_entry_into_layer_buffers(
    entry: &WireSlotEntryJson,
    hf: &HfMlpConfigSummary,
    added_slots: usize,
    bufs: &mut LayerAppendBuffers,
) -> Result<()> {
    let base_m = hf.intermediate_size;
    let d = hf.hidden_size;
    let k = entry.slot_hi.saturating_sub(entry.slot_lo);
    let (rel_lo_typed, _) =
        PhysicalSlotIndex::resolve_flexible_boundary(entry.slot_lo, BaseIntermediateSize(base_m));
    let rel_lo = rel_lo_typed.get();
    let rel_hi = rel_lo + k;
    if rel_hi > added_slots {
        bail!(
            "slot entry [{}..{}) exceeds widened capacity {}",
            rel_lo,
            rel_hi,
            added_slots
        );
    }
    entry
        .verify_dimensions(d)
        .map_err(|e| anyhow::anyhow!("invalid WireSlotEntryJson dimensions: {e}"))?;

    for s in 0..k {
        let rel_s = rel_lo + s;
        if bufs.occupied[rel_s] {
            bail!("overlapping static slot export at relative slot {rel_s}");
        }
        bufs.occupied[rel_s] = true;
        bufs.gate_rows[rel_s * d..(rel_s + 1) * d].copy_from_slice(&entry.w_gate[s]);
        bufs.up_rows[rel_s * d..(rel_s + 1) * d].copy_from_slice(&entry.w_up[s]);
        for r in 0..d {
            bufs.down_cols[r * added_slots + rel_s] = entry.w_down[r][s];
        }
    }
    Ok(())
}

pub(super) fn write_exported_model_provenance(
    out_dir: &Path,
    prov: &RuntimeProvenance,
    added_slots: usize,
    include_banks: &[String],
) -> Result<()> {
    let prov_path = out_dir.join("portia_model_provenance.json");
    let mut doc = if prov_path.is_file() {
        let raw = std::fs::read_to_string(&prov_path)
            .with_context(|| format!("failed to read {}", prov_path.display()))?;
        serde_json::from_str::<Value>(&raw).unwrap_or_else(|_| serde_json::json!({}))
    } else {
        serde_json::json!({})
    };
    let Some(obj) = doc.as_object_mut() else {
        bail!("existing {} is not a JSON object", prov_path.display());
    };
    if let Some(fam) = prov
        .resolved_model_family
        .as_deref()
        .or(prov.cartridge_model_family.as_deref())
    {
        obj.insert("model_family".into(), Value::String(fam.to_string()));
    }
    if let Some(ref sha) = prov.cartridge_sha256 {
        obj.insert("cartridge_sha256".into(), Value::String(sha.clone()));
    }
    if let Some(ref rev) = prov.checkpoint_revision {
        obj.insert("checkpoint_revision".into(), Value::String(rev.clone()));
    }
    obj.insert("exported_widened_slots".into(), serde_json::json!(added_slots));
    obj.insert("included_banks".into(), serde_json::json!(include_banks));
    std::fs::write(&prov_path, serde_json::to_string_pretty(&doc)?)
        .with_context(|| format!("failed to write {}", prov_path.display()))?;
    Ok(())
}
