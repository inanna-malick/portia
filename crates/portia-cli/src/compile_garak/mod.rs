//! Pure-Rust CLI handler for `portia-cli compile-garak` (`crates/portia-cli/src/compile_garak/mod.rs`).
//!
//! Dispatches three authoritative `portia-garak` JSON envelopes through unified [`portia_compiler`]:
//! 1. [`GarakShamC1Request`] (`"reference_manifest"` + `"replay_slots"`) $\to$ [`build_matched_sham_c1_manifest`],
//! 2. [`GarakRecipeCompileSpec`] (`"recipe"` $\in$ `a..g`, `f>>c`, `g>>f`, `g>>f>>c`, `b>>f>>c` + optional `emit_sham_c1_json`)
//!    $\to$ [`compile_garak_organ_recipe`],
//! 3. [`GarakCompileInputSpec`] $\to$ [`compile_garak_v2_cartridge`].

#[cfg(test)]
mod tests;

use anyhow::{bail, Context, Result};
use portia_compiler::concolic::ConcolicDiodeLens;
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_garak::concolic::{compile_garak_organ_recipe, compile_garak_v2_cartridge};
use portia_garak::{
    compile_and_audit_sham_c1_request, resolve_garak_readout_payload, CompiledGarakRecipeOutput,
    GarakCompileInputSpec, GarakCompileReceipt, GarakReadoutSpec, GarakRecipeCompileReceipt,
    GarakRecipeCompileSpec, GarakResolvedReadouts, GarakShamC1Audit, GarakShamC1Request,
    GarakSolverError,
};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

/// Options for [`compile_garak_command`], [`compile_garak_v2_command`], and [`compile_garak_recipe_command`].
#[derive(Debug, Clone, Default)]
pub struct CompileGarakCliOverrides {
    pub slot_offset: Option<usize>,
    pub widened_slots: Option<usize>,
    pub max_bg_leakage: Option<f64>,
}

/// Resolve only `v_no` and `v_act` readout vectors from an input JSON containing either a direct
/// [`GarakReadoutSpec`], [`GarakRecipeCompileSpec`], or [`GarakCompileInputSpec`] (`--readout-only`).
pub fn resolve_garak_readout_command(input_json: &Path) -> Result<GarakResolvedReadouts> {
    let raw = std::fs::read_to_string(input_json).with_context(|| {
        format!("failed to read Garak readout input JSON at {}", input_json.display())
    })?;
    let spec: GarakReadoutSpec = if let Ok(direct) = serde_json::from_str::<GarakReadoutSpec>(&raw) {
        direct
    } else if let Ok(rec) = serde_json::from_str::<GarakRecipeCompileSpec>(&raw) {
        rec.input.readout
    } else {
        let full: GarakCompileInputSpec = serde_json::from_str(&raw).with_context(|| {
            format!(
                "failed to parse {} as GarakReadoutSpec or GarakCompileInputSpec",
                input_json.display()
            )
        })?;
        full.readout
    };
    resolve_garak_readout_payload(&spec)
        .map_err(|e| anyhow::anyhow!("Garak readout projection failed: {e}"))
}

fn apply_overrides_to_input(
    spec: &mut GarakCompileInputSpec,
    overrides: &CompileGarakCliOverrides,
) -> Result<()> {
    if let Some(slot_off) = overrides.slot_offset {
        spec.slot_offset = Some(slot_off);
    }
    if let Some(widened) = overrides.widened_slots {
        if widened == 0 {
            bail!("--widened-slots must be > 0");
        }
        spec.widened_slots = Some(widened);
    }
    if let Some(leak_ceil) = overrides.max_bg_leakage {
        if !leak_ceil.is_finite() || leak_ceil < 0.0 {
            bail!("--max-bg-leakage must be finite and >= 0.0, got {leak_ceil}");
        }
        spec.max_bg_rss_leakage = leak_ceil;
    }
    Ok(())
}

fn load_and_apply_overrides(
    input_json: &Path,
    overrides: &CompileGarakCliOverrides,
) -> Result<GarakCompileInputSpec> {
    let raw = std::fs::read_to_string(input_json).with_context(|| {
        format!("failed to read Garak compile input JSON at {}", input_json.display())
    })?;
    let mut spec: GarakCompileInputSpec = serde_json::from_str(&raw).with_context(|| {
        format!("failed to deserialize GarakCompileInputSpec from {}", input_json.display())
    })?;
    apply_overrides_to_input(&mut spec, overrides)?;
    Ok(spec)
}

fn write_manifest_to_disk(manifest: &WireCartridgeManifestJson, out_json: &Path) -> Result<()> {
    if let Some(parent) = out_json.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).with_context(|| {
            format!(
                "failed to create parent directory {} for Garak cartridge output",
                parent.display()
            )
        })?;
    }
    let manifest_json = manifest
        .to_json_pretty()
        .context("failed to serialize compiled Garak WireCartridgeManifestJson")?;
    std::fs::write(out_json, manifest_json).with_context(|| {
        format!(
            "failed to write compiled Garak WireCartridgeManifestJson to {}",
            out_json.display()
        )
    })
}

fn unreachable_rejection<T>(
    out_json: &Path,
    model_id: &str,
    candidate_index: Option<usize>,
    recipe: Option<&str>,
    error: GarakSolverError,
) -> Result<T> {
    let rejection_path = out_json.with_extension("rejection.json");
    if let Some(parent) = rejection_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let rej_doc = serde_json::json!({
        "audit_status": "scalar_audit_rejected",
        "accepted": false,
        "compiler_engine": "v2",
        "recipe": recipe,
        "model_id": model_id,
        "candidate_index": candidate_index,
        "error": error,
    });
    std::fs::write(&rejection_path, serde_json::to_string_pretty(&rej_doc)?)?;
    bail!(
        "Garak compilation rejected: {error}; full diagnostics: {}",
        rejection_path.display()
    )
}

/// Compile [`GarakCompileInputSpec`] via unified `portia-compiler`, returning `(manifest, receipt)`.
pub fn compile_garak_command(
    input_json: &Path,
    out_json: &Path,
    overrides: &CompileGarakCliOverrides,
) -> Result<(WireCartridgeManifestJson, GarakCompileReceipt)> {
    let (manifest, receipt, _lenses) = compile_garak_v2_command(input_json, out_json, overrides)?;
    Ok((manifest, receipt))
}

/// Compile [`GarakCompileInputSpec`] via unified `portia-compiler`, returning `(manifest, receipt, concolic_lenses)`.
pub fn compile_garak_v2_command(
    input_json: &Path,
    out_json: &Path,
    overrides: &CompileGarakCliOverrides,
) -> Result<(
    WireCartridgeManifestJson,
    GarakCompileReceipt,
    BTreeMap<String, ConcolicDiodeLens>,
)> {
    let t0 = Instant::now();
    let spec = load_and_apply_overrides(input_json, overrides)?;
    let (manifest, mut receipt, lenses) = match compile_garak_v2_cartridge(&spec) {
        Ok(triple) => triple,
        Err(error) => {
            return unreachable_rejection(
                out_json,
                &spec.model_id,
                spec.candidate_index,
                None,
                error,
            );
        }
    };
    write_manifest_to_disk(&manifest, out_json)?;
    receipt.out_json = Some(out_json.display().to_string());
    receipt.elapsed_ms = Some((t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0);
    Ok((manifest, receipt, lenses))
}

/// Compile any 6-organ [`GarakRecipeCompileSpec`] (`a..g`, `f>>c`, `g>>f`, `g>>f>>c`, `b>>f>>c`)
/// and optional `sham_c1` manifest in pure Rust.
pub fn compile_garak_recipe_command(
    input_json: &Path,
    out_json: &Path,
    overrides: &CompileGarakCliOverrides,
) -> Result<CompiledGarakRecipeOutput> {
    let t0 = Instant::now();
    let raw = std::fs::read_to_string(input_json).with_context(|| {
        format!("failed to read Garak recipe input JSON at {}", input_json.display())
    })?;
    let mut spec: GarakRecipeCompileSpec = serde_json::from_str(&raw).with_context(|| {
        format!("failed to deserialize GarakRecipeCompileSpec from {}", input_json.display())
    })?;
    apply_overrides_to_input(&mut spec.input, overrides)?;
    let mut out = match compile_garak_organ_recipe(&spec) {
        Ok(compiled) => compiled,
        Err(error) => {
            return unreachable_rejection(
                out_json,
                &spec.input.model_id,
                spec.input.candidate_index,
                Some(spec.recipe.as_str()),
                error,
            );
        }
    };
    write_manifest_to_disk(&out.manifest, out_json)?;
    if let (Some(ref sham_path_str), Some(ref sham_man)) =
        (&spec.emit_sham_c1_json, &out.sham_manifest)
    {
        write_manifest_to_disk(sham_man, Path::new(sham_path_str))?;
    }
    out.receipt.out_json = Some(out_json.display().to_string());
    out.receipt.elapsed_ms = Some((t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0);
    Ok(out)
}

/// Synthesize and Cold-Seam-Audit a matched-column-norm `sham_c1` manifest from [`GarakShamC1Request`].
pub fn compile_garak_sham_c1_command(
    input_json: &Path,
    out_json: &Path,
    overrides: &CompileGarakCliOverrides,
) -> Result<(WireCartridgeManifestJson, GarakShamC1Audit)> {
    let raw = std::fs::read_to_string(input_json).with_context(|| {
        format!("failed to read Garak sham_c1 request JSON at {}", input_json.display())
    })?;
    let mut req: GarakShamC1Request = serde_json::from_str(&raw).with_context(|| {
        format!("failed to deserialize GarakShamC1Request from {}", input_json.display())
    })?;
    if let Some(leak_ceil) = overrides.max_bg_leakage {
        if !leak_ceil.is_finite() || leak_ceil < 0.0 {
            bail!("--max-bg-leakage must be finite and >= 0.0, got {leak_ceil}");
        }
        req.max_bg_rss_leakage = leak_ceil;
    }
    let model_id = req
        .reference_manifest
        .model_id
        .clone()
        .unwrap_or_else(|| "sham_c1".into());
    let (sham_manifest, audit) = match compile_and_audit_sham_c1_request(&req) {
        Ok(pair) => pair,
        Err(error) => {
            return unreachable_rejection(out_json, &model_id, None, Some("sham_c1"), error);
        }
    };
    write_manifest_to_disk(&sham_manifest, out_json)?;
    Ok((sham_manifest, audit))
}

/// Validate `--compiler-engine` CLI flag (only unified `"v2"` / `"pointer-isa"` is supported).
pub fn ensure_v2_compiler_engine_flag(raw: &str) -> Result<()> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "v2" | "pointer-isa" | "pointer_isa" | "faer" => Ok(()),
        other => bail!(
            "Unsupported --compiler-engine {other:?}; legacy v1 was removed—use unified v2 (`faer` + Clarabel Pointer-ISA)"
        ),
    }
}

/// Top-level `Commands::CompileGarak` handler dispatching `GarakShamC1Request`,
/// `GarakRecipeCompileSpec`, and `GarakCompileInputSpec`.
pub fn run_compile_garak_subcommand<W: std::io::Write>(
    input_json: &Path,
    out_json: Option<&Path>,
    overrides: &CompileGarakCliOverrides,
    readout_only: bool,
    mut writer: W,
) -> Result<()> {
    if readout_only {
        let readouts = resolve_garak_readout_command(input_json)?;
        writeln!(writer, "{}", serde_json::to_string_pretty(&readouts)?)?;
        return Ok(());
    }
    let out_path = out_json
        .ok_or_else(|| anyhow::anyhow!("--out-json is required unless --readout-only is passed"))?;
    let raw = std::fs::read_to_string(input_json).with_context(|| {
        format!("failed to read Garak compile input JSON at {}", input_json.display())
    })?;
    let probe: Value = serde_json::from_str(&raw).with_context(|| {
        format!("invalid JSON in {}", input_json.display())
    })?;
    if probe.get("reference_manifest").is_some() {
        let (_sham_man, audit) = compile_garak_sham_c1_command(input_json, out_path, overrides)?;
        writeln!(writer, "{}", serde_json::to_string_pretty(&audit)?)?;
    } else if probe.get("recipe").is_some() {
        let out = compile_garak_recipe_command(input_json, out_path, overrides)?;
        let receipt: &GarakRecipeCompileReceipt = &out.receipt;
        writeln!(writer, "{}", serde_json::to_string_pretty(receipt)?)?;
    } else {
        let (_manifest, receipt, _lenses) =
            compile_garak_v2_command(input_json, out_path, overrides)?;
        writeln!(writer, "{}", serde_json::to_string_pretty(&receipt)?)?;
    }
    Ok(())
}
