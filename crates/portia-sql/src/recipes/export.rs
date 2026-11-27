use anyhow::{Context, Result};
use portia_compiler::cartridge_compile::CompileCartridgeInputSpec;
use std::path::Path;

/// Read and validate optional embedded recipe metadata before hashing or compiling a capture.
pub fn read_sql_capture(path: &Path) -> Result<CompileCartridgeInputSpec> {
    let mut spec = CompileCartridgeInputSpec::read(path)?;
    if let Some(raw) = &spec.lowered_circuit_plan {
        let plan: super::LoweredSqlCircuitPlan = serde_json::from_str(raw.get())
            .with_context(|| format!("invalid lowered SQL circuit plan in {}", path.display()))?;
        spec.lowered_circuit_plan = Some(serde_json::value::to_raw_value(&plan)?);
    }
    Ok(spec)
}

/// Elaborate and serialize the `SharedEpistemicCore + ModelScaleTier` [`super::LoweredSqlCircuitPlan`]
/// directly from `input_json`'s header/geometry metadata without loading `.safetensors` matrices.
pub fn emit_sql_circuit_plan_from_capture_json(
    input_json: &Path,
    out_json: &Path,
) -> Result<super::LoweredSqlCircuitPlan> {
    let spec = read_sql_capture(input_json)?;
    let d_model = spec
        .compiler_weight_geometry
        .as_ref()
        .map(|g| g.norm_weight.len())
        .filter(|&d| d > 0)
        .or_else(|| {
            spec.activations
                .values()
                .find_map(|rows| rows.first().map(Vec::len))
        })
        .ok_or_else(|| {
            anyhow::anyhow!(
                "capture JSON {} lacks `compiler_weight_geometry.norm_weight` and inline `activations` to resolve `d_model`",
                input_json.display()
            )
        })?;
    let target_layer = spec
        .obligations
        .as_ref()
        .and_then(|obs| obs.first().map(|o| o.layer.get()))
        .or_else(|| spec.activations.keys().next_back().map(|l| l.get()))
        .unwrap_or(22);
    let plan = super::elaborate_sql_scale_circuit_plan(
        spec.model_family.as_deref(),
        d_model,
        None,
        target_layer,
        None,
    )?;
    if let Some(parent) = out_json.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed creating parent dir {}", parent.display()))?;
    }
    let json = serde_json::to_string_pretty(&plan)?;
    std::fs::write(out_json, json)
        .with_context(|| format!("failed writing circuit plan JSON {}", out_json.display()))?;
    Ok(plan)
}
