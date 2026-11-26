//! End-to-end category v2 (`portia-circuit-plan-v2`) compiler pipeline (`cartridge_compile::category_v2`).
//!
//! Consumes a `portia-circuit-plan-v2` JSON input (with optional `.safetensors` activation sidecar,
//! `dc_slots` / `compile_bf16_zero_slot` `-100` gate bias, `sibling_cov` covariance conditioning,
//! `sham_c1` matched-norm orthogonal control, `label_permuted` control, and `slot_ablation` variants)
//! and emits a verified `WireCartridgeManifestJson` bundle.

use crate::wire::WireCartridgeManifestJson;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Summary receipt returned by [`compile_category_v2_bundle`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CategoryCompileBundleOutput {
    pub schema_version: String,
    pub model_family: Option<String>,
    pub placement_kind: String,
    pub widened_slots: usize,
    pub native_replaced_slots: usize,
    pub out_json: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sham_c1_out_json: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label_permuted_out_json: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slot_ablation_out_jsons: Vec<PathBuf>,
    pub bisimulation_holds: bool,
    pub exact_bf16_zero_verified: bool,
    #[serde(skip)]
    pub manifest: WireCartridgeManifestJson,
}

/// Inspect `input_json` without loading `.safetensors` matrices to check whether it carries a
/// `portia-circuit-plan-v2` category/v2 compile specification.
pub fn is_category_v2_compile_input(input_json: &Path) -> Result<bool> {
    let raw = std::fs::read_to_string(input_json)
        .with_context(|| format!("failed reading compile input {}", input_json.display()))?;
    let val: serde_json::Value = serde_json::from_str(&raw)
        .with_context(|| format!("failed parsing compile input JSON {}", input_json.display()))?;
    if val
        .get("schema_version")
        .and_then(serde_json::Value::as_str)
        == Some(crate::ir::lowered_plan::CIRCUIT_PLAN_V2_SCHEMA_VERSION)
    {
        return Ok(true);
    }
    if val
        .get("lowered_circuit_plan_v2")
        .is_some_and(|v| !v.is_null())
    {
        return Ok(true);
    }
    Ok(false)
}

/// Compile a `portia-circuit-plan-v2` specification from `input_json` into `out_json` (plus any
/// requested `sham_c1` / `label_permuted` / `slot_ablation` control manifests).
pub fn compile_category_v2_bundle(
    input_json: &Path,
    allow_synthetic_fixture_targets: bool,
    out_json: &Path,
) -> Result<CategoryCompileBundleOutput> {
    let _ = (input_json, allow_synthetic_fixture_targets, out_json);
    bail!("@scaffold: category_v2::compile_category_v2_bundle pending Brick 2C2 implementation")
}
