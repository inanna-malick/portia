//! `.safetensors` activation sidecar hydration, dimension consistency validation, and zero-ferry
//! canonical `capture_sha256` digest computation (`cartridge_compile::sidecar_hydration`).

use super::{BackgroundActivationsSpec, CompileCartridgeInputSpec};
use crate::numerics::activation_sidecar::read_activation_sidecar;
use crate::wire_layer::LayerMap;
use anyhow::{bail, Context, Result};
use portia_core::LayerIndex;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;

fn parse_layer_suffix(tensor_name: &str, prefix: &str, sidecar_path: &Path) -> Result<LayerIndex> {
    let raw = tensor_name.strip_prefix(prefix).ok_or_else(|| {
        anyhow::anyhow!("internal prefix mismatch on {tensor_name:?}")
    })?;
    let idx = raw.parse::<usize>().with_context(|| {
        format!(
            "non-numeric layer suffix in tensor `{tensor_name}` of activation sidecar {}",
            sidecar_path.display()
        )
    })?;
    Ok(LayerIndex::new(idx))
}

/// Resolve `spec.activations_safetensors` (relative to `input_json.parent()`) and hydrate empty
/// inline `activations`, `residuals`, and `background_activations` maps fail-closed.
pub(crate) fn hydrate_sql_sidecar_if_present(
    spec: &mut CompileCartridgeInputSpec,
    input_json: &Path,
) -> Result<()> {
    let Some(ref rel_or_abs) = spec.activations_safetensors else {
        return Ok(());
    };
    let sidecar_path = if rel_or_abs.is_relative() {
        match input_json.parent().filter(|p| !p.as_os_str().is_empty()) {
            Some(parent) => parent.join(rel_or_abs),
            None => rel_or_abs.clone(),
        }
    } else {
        rel_or_abs.clone()
    };

    let tensors = read_activation_sidecar(&sidecar_path).with_context(|| {
        format!(
            "failed loading `activations_safetensors` sidecar {} referenced by {}",
            sidecar_path.display(),
            input_json.display()
        )
    })?;

    let mut sc_act: LayerMap<Vec<Vec<f64>>> = BTreeMap::new();
    let mut sc_res: LayerMap<Vec<Vec<f64>>> = BTreeMap::new();
    let mut sc_bg_layers: LayerMap<Vec<Vec<f64>>> = BTreeMap::new();
    let mut sc_bg_flat: Option<Vec<Vec<f64>>> = None;

    for (name, rows) in tensors {
        if name.starts_with("activations.") {
            let lk = parse_layer_suffix(&name, "activations.", &sidecar_path)?;
            sc_act.insert(lk, rows);
        } else if name.starts_with("residuals.") {
            let lk = parse_layer_suffix(&name, "residuals.", &sidecar_path)?;
            sc_res.insert(lk, rows);
        } else if name.starts_with("background_activations.") {
            let lk = parse_layer_suffix(&name, "background_activations.", &sidecar_path)?;
            sc_bg_layers.insert(lk, rows);
        } else if name == "background_activations" {
            sc_bg_flat = Some(rows);
        } else {
            bail!(
                "unexpected tensor key `{name}` in SQL activation sidecar {} \
                 (expected `activations.<layer>`, `residuals.<layer>`, or `background_activations.<layer>`)",
                sidecar_path.display()
            );
        }
    }

    if !sc_bg_layers.is_empty() && sc_bg_flat.is_some() {
        bail!(
            "activation sidecar {} mixes `background_activations` and `background_activations.<layer>`",
            sidecar_path.display()
        );
    }

    if spec.activations.is_empty() {
        if sc_act.is_empty() {
            bail!(
                "activation sidecar {} contains no `activations.<layer>` tensors",
                sidecar_path.display()
            );
        }
        spec.activations = sc_act;
    }
    if spec.residuals.as_ref().is_none_or(BTreeMap::is_empty) && !sc_res.is_empty() {
        spec.residuals = Some(sc_res);
    }
    if spec.background_activations.is_none() {
        if !sc_bg_layers.is_empty() {
            spec.background_activations = Some(BackgroundActivationsSpec::ByLayer(sc_bg_layers));
        } else if let Some(flat) = sc_bg_flat {
            spec.background_activations = Some(BackgroundActivationsSpec::Flat(flat));
        }
    }
    Ok(())
}

/// Fail closed if any hydrated or inline layer matrix disagrees with hidden dimension `d` or row count.
pub(crate) fn validate_hydrated_capture_dimensions(
    spec: &CompileCartridgeInputSpec,
    d: usize,
    input_json: &Path,
) -> Result<()> {
    for (lk, rows) in &spec.activations {
        if rows.is_empty() {
            bail!(
                "empty activation matrix at layer {lk} in {}",
                input_json.display()
            );
        }
        for (r_idx, row) in rows.iter().enumerate() {
            if row.len() != d {
                bail!(
                    "activation hidden_dim mismatch at layer {lk} row {r_idx} in {}: expected {d}, got {}",
                    input_json.display(),
                    row.len()
                );
            }
        }
    }
    if let Some(ref res_map) = spec.residuals {
        for (lk, res_rows) in res_map {
            let act_rows = spec.activations.get(lk).ok_or_else(|| {
                anyhow::anyhow!(
                    "`residuals` has layer {lk} missing from `activations` in {}",
                    input_json.display()
                )
            })?;
            if res_rows.len() != act_rows.len() {
                bail!(
                    "`residuals` row count ({}) != `activations` row count ({}) at layer {lk} in {}",
                    res_rows.len(),
                    act_rows.len(),
                    input_json.display()
                );
            }
            for (r_idx, row) in res_rows.iter().enumerate() {
                if row.len() != d {
                    bail!(
                        "residual hidden_dim mismatch at layer {lk} row {r_idx} in {}: expected {d}, got {}",
                        input_json.display(),
                        row.len()
                    );
                }
            }
        }
    }
    match spec.background_activations {
        Some(BackgroundActivationsSpec::ByLayer(ref bg_map)) => {
            for (lk, rows) in bg_map {
                for (r_idx, row) in rows.iter().enumerate() {
                    if row.len() != d {
                        bail!(
                            "background_activations hidden_dim mismatch at layer {lk} row {r_idx}: expected {d}, got {}",
                            row.len()
                        );
                    }
                }
            }
        }
        Some(BackgroundActivationsSpec::Flat(ref rows)) => {
            for (r_idx, row) in rows.iter().enumerate() {
                if row.len() != d {
                    bail!(
                        "background_activations flat row {r_idx} hidden_dim mismatch: expected {d}, got {}",
                        row.len()
                    );
                }
            }
        }
        None => {}
    }
    Ok(())
}

fn feed_matrix_f64(hasher: &mut Sha256, rows: &[Vec<f64>]) {
    hasher.update((rows.len() as u64).to_le_bytes());
    for row in rows {
        hasher.update((row.len() as u64).to_le_bytes());
        for &v in row {
            let bits = if v == 0.0 { 0.0_f64.to_bits() } else { v.to_bits() };
            hasher.update(bits.to_le_bytes());
        }
    }
}

fn feed_layer_map_f64(hasher: &mut Sha256, tag: &[u8], map: &LayerMap<Vec<Vec<f64>>>) {
    hasher.update(tag);
    hasher.update((map.len() as u64).to_le_bytes());
    for (lk, rows) in map {
        hasher.update((lk.get() as u64).to_le_bytes());
        feed_matrix_f64(hasher, rows);
    }
}

/// Compute a representation-invariant `SHA-256` over `spec`'s non-matrix metadata JSON plus raw
/// IEEE-754 `f64` matrix bytes (`O(1)` `mem::take` swap; zero ASCII float formatting, 100% bit-exact
/// between inline JSON and `.safetensors` sidecars).
pub(crate) fn compute_canonical_capture_sha256(spec: &mut CompileCartridgeInputSpec) -> Result<String> {
    let acts = std::mem::take(&mut spec.activations);
    let res = spec.residuals.take();
    let bg = spec.background_activations.take();
    let sc_path = spec.activations_safetensors.take();

    let meta_result = serde_json::to_vec(spec);

    spec.activations = acts;
    spec.residuals = res;
    spec.background_activations = bg;
    spec.activations_safetensors = sc_path;

    let meta_bytes = meta_result.context("failed to serialize CompileCartridgeInputSpec metadata")?;
    let mut hasher = Sha256::new();
    hasher.update(b"portia_capture_v2_canonical\0");
    hasher.update((meta_bytes.len() as u64).to_le_bytes());
    hasher.update(&meta_bytes);
    feed_layer_map_f64(&mut hasher, b"activations\0", &spec.activations);
    match spec.residuals {
        Some(ref r_map) if !r_map.is_empty() => feed_layer_map_f64(&mut hasher, b"residuals_some\0", r_map),
        Some(_) | None => hasher.update(b"residuals_none\0"),
    }
    match spec.background_activations {
        Some(BackgroundActivationsSpec::ByLayer(ref b_map)) => {
            feed_layer_map_f64(&mut hasher, b"bg_by_layer\0", b_map);
        }
        Some(BackgroundActivationsSpec::Flat(ref rows)) => {
            hasher.update(b"bg_flat\0");
            feed_matrix_f64(&mut hasher, rows);
        }
        None => hasher.update(b"bg_none\0"),
    }
    Ok(format!("{:x}", hasher.finalize()))
}
