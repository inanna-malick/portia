//! End-to-end category v2 (`portia-circuit-plan-v2`) compiler pipeline (`cartridge_compile::category_v2`).
//!
//! Composes [`crate::phase_mmu::dc_slots`] (`compile_bf16_zero_slot` / `compile_strict_dc_slot`),
//! [`crate::discovery::sibling_cov`] (`condition_readout_with_sibling_cov`),
//! [`crate::concolic::sham_c1`] (`compile_placement_matched_sham_c1` / `compile_native_slot_sham_replace_spec`),
//! [`crate::concolic::label_permuted`], and [`crate::solvers::swiglu::slot_ablation`] into a
//! verified `WireCartridgeManifestJson` bundle (including `"native_slot_replacements"`).

use crate::cartridge_compile::MountTarget;
use crate::concolic::label_permuted::{
    build_stratified_label_permuted_fit_split, certify_label_permuted_control_receipt,
    LabelPermutedControlReceipt, TwinFamilyFitGroup,
};
use crate::concolic::sham_c1::{
    compile_native_slot_sham_replace_spec, compile_placement_matched_sham_c1, ShamC1PlacementSpec,
};
use crate::discovery::sibling_cov::{
    extract_strict_pre_divergence_cursors, fit_weighted_sibling_midpoint_covariance,
    SiblingMidpointCovarianceReceipt, SiblingObservationSplit, SiblingPairObservation,
};
use crate::discovery::DownstreamSwigluBlock;
use crate::error::V2CompilerError;
use crate::export_safetensors::WireNativeMlpReplaceSpecJson;
use crate::ir::lowered_plan::{
    bind_and_verify_activation_sidecar, CircuitDomainSpec, CircuitPlacementKind,
    LoweredCircuitPlan, PlanTopologyWitness, SidecarBindingReceipt, SidecarRowMatrices,
    StaticPlacementMode, CIRCUIT_PLAN_V2_SCHEMA_VERSION,
};
use crate::ir::{CaptureStageSpec, Circuit, HostSpan, Organ};
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{dot_f64, effective_rmsnorm_scale, l2_norm, normalize_unit_vec, StateMatrix};
pub use crate::phase_mmu::dc_slots::{compile_bf16_zero_slot, compile_strict_dc_slot};
use crate::solvers::conic::carrier::{eval_deployed_bf16_swiglu_column, ExactBf16ZeroConfig};
use crate::solvers::swiglu::slot_ablation::certify_native_slot_ablation;
use crate::solvers::V2SolverConfig;
use crate::wire::receipt::{ModeDecodeAudit, ResidualSource};
use crate::wire::{
    CompiledSlotBf16, WireBisimulationReceipt, WireCartridgeHeader, WireCartridgeManifestJson,
    WireSlotEntryJson, WireVocabChannelPatchJson, DEFAULT_SWIGLU_LEAK_CEILING,
};
use anyhow::{bail, Context, Result};
use portia_core::{LayerIndex, MountPolicy, RmsNormWeightConvention, WireBankKey};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const fn default_write_scale() -> f64 {
    0.25
}
const fn default_sibling_gamma() -> f64 {
    1.0
}
const fn default_sibling_max_rank() -> usize {
    16
}
const fn default_ablation_max_delta_l2() -> f64 {
    0.50
}
const fn default_control_seed() -> u64 {
    0x5A17_2C20_2026_0001
}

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

/// Base native MLP weights supplied for `StaticPlacementMode::NativeSlotReplace`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CategoryNativeMlpBlockSpec {
    pub layer_idx: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub post_attn_norm_weight: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub w_gate: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub w_up: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub w_down_cols: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub w_down_raw: Vec<Vec<f64>>,
    #[serde(default = "default_ablation_max_delta_l2")]
    pub max_allowed_ablation_delta_l2: f64,
}

/// Per-slot compilation obligation inside [`CategoryV2CompileInputSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CategorySlotObligationSpec {
    pub obligation_id: String,
    pub layer_idx: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mount: Option<MountTarget>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stratum: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pos0_activations: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub positive_activations: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub negative_activations: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub background_activations: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub target_readout_vector: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub promote_unembed: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suppress_unembed: Option<Vec<f64>>,
    #[serde(default = "default_write_scale")]
    pub write_scale: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub require_exact_bf16_zero: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub explicit_native_slot_index: Option<usize>,
}

/// Typed `portia-circuit-plan-v2` compilation specification consumed by [`compile_category_v2_bundle`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CategoryV2CompileInputSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lowered_circuit_plan_v2: Option<LoweredCircuitPlan>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placement: Option<CircuitPlacementKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topology: Option<PlanTopologyWitness>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domain_spec: Option<CircuitDomainSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub circuit: Option<Circuit>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capture_stages: Vec<CaptureStageSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sidecar_bindings: Vec<SidecarBindingReceipt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_family: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_revision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_intermediate_size: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub widened_slots: Option<usize>,
    #[serde(default)]
    pub allow_synthetic_fixture_targets: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activations_safetensors: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activations_safetensors_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activations_logical_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pos0_activations: Vec<Vec<f64>>,
    #[serde(default)]
    pub pos0_is_off_state: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub positive_activations: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub negative_activations: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub background_activations: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub guard_activations: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sibling_pairs: Vec<SiblingPairObservation>,
    #[serde(default = "default_sibling_gamma")]
    pub sibling_cov_gamma: f64,
    #[serde(default = "default_sibling_max_rank")]
    pub sibling_max_nuisance_rank: usize,
    #[serde(default)]
    pub use_strict_pre_divergence_cursors: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub twin_family_groups: Vec<TwinFamilyFitGroup>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_layer: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub target_readout_vector: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub promote_unembed: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suppress_unembed: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub norm_weight: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rmsnorm_convention: Option<RmsNormWeightConvention>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub protected_subspace_rows: Vec<Vec<f64>>,
    #[serde(default = "default_write_scale")]
    pub write_scale: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slot_obligations: Vec<CategorySlotObligationSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub native_mlp_blocks: Vec<CategoryNativeMlpBlockSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vocab_patches: Vec<WireVocabChannelPatchJson>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emit_sham_c1_out: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emit_label_permuted_out: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emit_slot_ablations_dir: Option<PathBuf>,
    #[serde(default = "default_control_seed")]
    pub control_seed: u64,
}

impl CategoryV2CompileInputSpec {
    pub fn resolve_lowered_plan(&self) -> Result<LoweredCircuitPlan, V2CompilerError> {
        const CTX: &str = "CategoryV2CompileInputSpec::resolve_lowered_plan";
        if let Some(ref nested) = self.lowered_circuit_plan_v2 {
            if self.placement.is_some() || self.domain_spec.is_some() {
                return Err(V2CompilerError::InvalidConfig {
                    context: CTX,
                    reason: "cannot set both `lowered_circuit_plan_v2` and top-level `placement`/`domain_spec`".into(),
                });
            }
            return Ok(nested.clone());
        }
        Ok(LoweredCircuitPlan {
            schema_version: self.schema_version.clone().ok_or_else(|| V2CompilerError::InvalidConfig {
                context: CTX,
                reason: "missing `schema_version` or `lowered_circuit_plan_v2`".into(),
            })?,
            placement: self.placement.clone().ok_or_else(|| V2CompilerError::InvalidConfig {
                context: CTX,
                reason: "missing `placement`".into(),
            })?,
            topology: self.topology.clone(),
            domain_spec: self.domain_spec.clone().ok_or_else(|| V2CompilerError::InvalidConfig {
                context: CTX,
                reason: "missing `domain_spec`".into(),
            })?,
            circuit: self.circuit.clone(),
            capture_stages: self.capture_stages.clone(),
            sidecar_bindings: self.sidecar_bindings.clone(),
        })
    }
}

/// Inspect `input_json` without loading `.safetensors` matrices to check whether it carries a
/// `portia-circuit-plan-v2` category/v2 compile specification.
pub fn is_category_v2_compile_input(input_json: &Path) -> Result<bool> {
    let raw = std::fs::read_to_string(input_json)
        .with_context(|| format!("failed reading compile input {}", input_json.display()))?;
    let val: serde_json::Value = serde_json::from_str(&raw)
        .with_context(|| format!("failed parsing compile input JSON {}", input_json.display()))?;
    Ok(val.get("schema_version").and_then(serde_json::Value::as_str)
        == Some(CIRCUIT_PLAN_V2_SCHEMA_VERSION)
        || val.get("lowered_circuit_plan_v2").is_some_and(|v| !v.is_null()))
}

/// Condition `raw_readout` against weighted `CalibrationFit` sibling midpoint covariance `G_pair`
/// (`(I + gamma * G_pair)^{-1} P_{Q^\perp} r`) in $O(r \cdot d)$ while preserving `ker(q_protected)`.
pub fn condition_readout_with_sibling_cov(
    raw_readout: &[f64],
    fit_pairs: &[SiblingPairObservation],
    q_protected: Option<&OrthonormalSubspace>,
    gamma: f64,
    max_nuisance_rank: usize,
) -> Result<(Vec<f64>, SiblingMidpointCovarianceReceipt), V2CompilerError> {
    const CTX: &str = "condition_readout_with_sibling_cov";
    let d = raw_readout.len();
    if d == 0 {
        return Err(V2CompilerError::EmptyMatrix { context: CTX, nrows: 1, ncols: 0 });
    }
    if raw_readout.iter().any(|v| !v.is_finite()) || !gamma.is_finite() {
        return Err(V2CompilerError::NonFiniteValue { context: CTX });
    }
    if gamma < 0.0 {
        return Err(V2CompilerError::InvalidConfig { context: CTX, reason: "gamma < 0".into() });
    }
    let (_g_pair, receipt) =
        fit_weighted_sibling_midpoint_covariance(fit_pairs, d, None, max_nuisance_rank)?;
    let mut r_vec = match q_protected {
        Some(qp) if qp.rank() > 0 => qp.project_out(raw_readout),
        _ => raw_readout.to_vec(),
    };
    if gamma > 0.0 && receipt.nuisance_basis.rank() > 0 {
        let base_r = r_vec.clone();
        for c in 0..receipt.nuisance_basis.rank() {
            let eig = receipt.nuisance_basis.singular_values()[c].powi(2);
            let shrink = (gamma * eig) / (1.0 + gamma * eig);
            let col = receipt.nuisance_basis.basis_col(c);
            let proj = dot_f64(col, &base_r);
            for (dst, &vc) in r_vec.iter_mut().zip(col.iter()) {
                *dst -= shrink * proj * vc;
            }
        }
    }
    if let Some(qp) = q_protected.filter(|q| q.rank() > 0) {
        r_vec = qp.project_out(&qp.project_out(&r_vec));
    }
    let unit = normalize_unit_vec(&r_vec).ok_or_else(|| V2CompilerError::DegenerateProjectedTarget {
        rule: CTX.to_string(),
        norm: l2_norm(&r_vec),
    })?;
    Ok((unit, receipt))
}

/// Zero out the `slot_ordinal`-th slot entry inside a widened [`WireCartridgeManifestJson`].
pub fn ablate_manifest_slot(
    manifest: &WireCartridgeManifestJson,
    slot_ordinal: usize,
) -> Result<WireCartridgeManifestJson, V2CompilerError> {
    let mut out = manifest.clone();
    out.bisimulation_receipt = None;
    let mut cur = 0usize;
    for entries in out
        .permanent_static
        .values_mut()
        .chain(out.banks.values_mut().flat_map(|m| m.values_mut()))
    {
        for e in entries.iter_mut() {
            let span = e.slot_span();
            if slot_ordinal < cur + span {
                let s = slot_ordinal - cur;
                e.w_gate[s].fill(0.0);
                e.w_up[s].fill(0.0);
                for wd_row in &mut e.w_down {
                    wd_row[s] = 0.0;
                }
                out.verify_schema_integrity()?;
                return Ok(out);
            }
            cur += span;
        }
    }
    Err(V2CompilerError::InvalidConfig {
        context: "ablate_manifest_slot",
        reason: format!("slot_ordinal {slot_ordinal} out of range 0..{cur}"),
    })
}

fn slot_frob(s: &CompiledSlotBf16) -> f64 {
    s.w_gate
        .iter()
        .chain(&s.w_up)
        .chain(&s.w_down)
        .map(|v| v.to_f64().powi(2))
        .sum::<f64>()
        .sqrt()
}

fn mean_firing_l2(states: &StateMatrix, slot: &CompiledSlotBf16) -> f64 {
    let down_l2: f64 = slot.w_down.iter().map(|v| v.to_f64().powi(2)).sum::<f64>().sqrt();
    let sum: f64 = (0..states.nrows())
        .map(|r| slot.eval_gate_and_act(states.row(r)).1.abs() * down_l2)
        .sum();
    sum / (states.nrows().max(1) as f64)
}

#[allow(clippy::too_many_arguments)]
fn compile_one_category_slot(
    rule_id: &str,
    slot_offset: usize,
    pos0_mat: &StateMatrix,
    fit_mat: &StateMatrix,
    off_mat: Option<&StateMatrix>,
    guard_mat: Option<&StateMatrix>,
    unit_dir: &[f64],
    write_scale: f64,
    req_exact_zero: bool,
    q_protected: Option<&OrthonormalSubspace>,
) -> Result<(CompiledSlotBf16, f64, Option<f64>, f64, bool), V2CompilerError> {
    let d = fit_mat.hidden_dim();
    let mut dir_proj = unit_dir.to_vec();
    if let Some(qp) = q_protected.filter(|q| q.rank() > 0) {
        dir_proj = qp.project_out(&qp.project_out(&dir_proj));
    }
    let clean_dir = normalize_unit_vec(&dir_proj).ok_or_else(|| {
        V2CompilerError::DegenerateProjectedTarget {
            rule: rule_id.to_string(),
            norm: l2_norm(&dir_proj),
        }
    })?;
    let mean_res_norm = (0..fit_mat.nrows())
        .map(|r| l2_norm(fit_mat.row(r)))
        .sum::<f64>()
        / (fit_mat.nrows().max(1) as f64);

    let slot = if let Some(off) = off_mat {
        let mut solver_cfg = V2SolverConfig::for_hidden_dim(d, fit_mat.nrows(), off.nrows());
        solver_cfg.g_pos_band = solver_cfg.g_pos_band.max(1.25);
        let z_cfg = if req_exact_zero {
            ExactBf16ZeroConfig::default()
        } else {
            ExactBf16ZeroConfig { z_neg_max: -8.0, require_exact_bf16_zero: false }
        };
        compile_bf16_zero_slot(
            rule_id,
            slot_offset,
            fit_mat,
            off,
            mean_res_norm.max(1.0),
            &clean_dir,
            write_scale,
            q_protected,
            &solver_cfg,
            z_cfg,
        )?
    } else {
        if req_exact_zero {
            return Err(V2CompilerError::InvalidConfig {
                context: "compile_category_v2_bundle",
                reason: format!("`{rule_id}` sets require_exact_bf16_zero=true without off-states"),
            });
        }
        compile_strict_dc_slot(
            rule_id,
            slot_offset,
            pos0_mat,
            fit_mat,
            guard_mat,
            q_protected,
            mean_res_norm.max(1.0),
            &clean_dir,
            4.0,
            write_scale,
        )?
        .0
    };

    let min_pos_g = (0..fit_mat.nrows())
        .map(|r| slot.eval_gate_and_act(fit_mat.row(r)).0)
        .fold(f64::INFINITY, f64::min);
    let (max_off_l2, exact_zero_ok, max_off_g) = if let Some(off) = off_mat {
        let (l2, zf, mg) =
            eval_deployed_bf16_swiglu_column(off, &slot.w_gate, &slot.w_up, &slot.w_down)?;
        (l2, req_exact_zero && l2 == 0.0 && (zf - 1.0).abs() <= 1e-12, Some(mg))
    } else {
        (0.0, false, None)
    };
    Ok((slot, min_pos_g, max_off_g, max_off_l2, exact_zero_ok))
}

/// Compile a stratified label-permuted control slot and receipt (`concolic::label_permuted`).
#[allow(clippy::too_many_arguments)]
pub fn compile_label_permuted_control(
    groups: &[TwinFamilyFitGroup],
    d: usize,
    seed: u64,
    guard_mat: Option<&StateMatrix>,
    unit_dir: &[f64],
    write_scale: f64,
    req_exact_zero: bool,
    q_protected: Option<&OrthonormalSubspace>,
    real_edit_frob: f64,
    real_pos_firing_mean: f64,
) -> Result<(Option<CompiledSlotBf16>, LabelPermutedControlReceipt), V2CompilerError> {
    let (perm_pos, perm_neg, reversed_ids) =
        build_stratified_label_permuted_fit_split(groups, d, seed)?;
    let attempt = compile_one_category_slot(
        "label_permuted_control",
        0,
        &perm_pos,
        &perm_pos,
        Some(&perm_neg),
        guard_mat,
        unit_dir,
        write_scale,
        req_exact_zero,
        q_protected,
    );
    match attempt {
        Ok((slot, ..)) => {
            let p_norm = slot_frob(&slot);
            let p_fire = mean_firing_l2(&perm_pos, &slot);
            let rcpt = certify_label_permuted_control_receipt(
                seed,
                groups.len(),
                reversed_ids,
                real_edit_frob,
                Some(p_norm),
                real_pos_firing_mean,
                p_fire,
            );
            Ok((Some(slot), rcpt))
        }
        Err(_) => {
            let rcpt = certify_label_permuted_control_receipt(
                seed,
                groups.len(),
                reversed_ids,
                real_edit_frob,
                None,
                real_pos_firing_mean,
                0.0,
            );
            Ok((None, rcpt))
        }
    }
}

fn lookup_rows(sc: &Option<SidecarRowMatrices>, inl: &[Vec<f64>], keys: &[String]) -> Vec<Vec<f64>> {
    if !inl.is_empty() {
        return inl.to_vec();
    }
    sc.as_ref()
        .and_then(|m| keys.iter().find_map(|k| m.get(k).cloned()))
        .unwrap_or_default()
}

fn collect_rot_obs(c: &Circuit, span: &HostSpan, out: &mut Vec<CategorySlotObligationSpec>) {
    match c {
        Circuit::Wire(leaf) => {
            if let Organ::ResidualRotation { layer, target_dir, angle } = leaf.organ() {
                out.push(CategorySlotObligationSpec {
                    obligation_id: format!("circuit_rot_l{}_{}", layer.get(), out.len()),
                    layer_idx: layer.get(),
                    mount: Some(MountTarget::resolved(span.mount)),
                    stratum: None,
                    pos0_activations: Vec::new(),
                    positive_activations: Vec::new(),
                    negative_activations: Vec::new(),
                    background_activations: Vec::new(),
                    target_readout_vector: target_dir.clone(),
                    promote_unembed: None,
                    suppress_unembed: None,
                    write_scale: angle.radians().abs().max(0.05),
                    require_exact_bf16_zero: None,
                    explicit_native_slot_index: None,
                });
            }
        }
        Circuit::Parallel(a, b) | Circuit::Seq(a, b) => {
            collect_rot_obs(a, span, out);
            collect_rot_obs(b, span, out);
        }
        Circuit::Inhibit { high, low } => {
            collect_rot_obs(high, span, out);
            collect_rot_obs(low, span, out);
        }
        Circuit::Mounted { span: s, inner } => collect_rot_obs(inner, s, out),
        Circuit::Scoped { inner, .. } => collect_rot_obs(inner, span, out),
    }
}

fn write_json_parent(path: &Path, val: &serde_json::Value) -> Result<()> {
    if let Some(p) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(path, serde_json::to_vec_pretty(val)?)?;
    Ok(())
}

/// Compile a `portia-circuit-plan-v2` specification from `input_json` into `out_json` (plus any
/// requested `sham_c1` / `label_permuted` / `slot_ablation` control manifests).
pub fn compile_category_v2_bundle(
    input_json: &Path,
    allow_synthetic_fixture_targets: bool,
    out_json: &Path,
) -> Result<CategoryCompileBundleOutput> {
    let raw = std::fs::read_to_string(input_json)
        .with_context(|| format!("failed reading {}", input_json.display()))?;
    let spec: CategoryV2CompileInputSpec = serde_json::from_str(&raw)
        .with_context(|| format!("failed parsing {}", input_json.display()))?;
    let allow_synthetic = allow_synthetic_fixture_targets || spec.allow_synthetic_fixture_targets;
    let plan = spec.resolve_lowered_plan()?;
    let has_obs = !spec.slot_obligations.is_empty()
        || !spec.positive_activations.is_empty()
        || !spec.sibling_pairs.is_empty()
        || spec.activations_safetensors.is_some();
    plan.validate_v2_for_compile(allow_synthetic, has_obs)?;

    let model_family = spec.model_family.clone().or_else(|| {
        plan.topology.as_ref().map(|t| t.compatibility.canonical_model_family().to_string())
    });

    let (sc_rcpt, sc_mats) = if let Some(ref sc_rel) = spec.activations_safetensors {
        if !spec.pos0_activations.is_empty()
            || !spec.positive_activations.is_empty()
            || !spec.negative_activations.is_empty()
            || !spec.background_activations.is_empty()
            || !spec.guard_activations.is_empty()
        {
            bail!("mixed inline activations and `activations_safetensors` sidecar are forbidden (R2-23)");
        }
        let sc_path = if sc_rel.is_relative() {
            input_json.parent().filter(|p| !p.as_os_str().is_empty()).map_or_else(|| sc_rel.clone(), |d| d.join(sc_rel))
        } else {
            sc_rel.clone()
        };
        let pb = plan.sidecar_bindings.first();
        let (r, m) = bind_and_verify_activation_sidecar(
            &sc_path,
            spec.activations_safetensors_sha256.as_deref().or_else(|| pb.map(|b| b.raw_safetensors_sha256.as_str())),
            spec.activations_logical_sha256.as_deref().or_else(|| pb.map(|b| b.logical_capture_sha256.as_str())),
        )?;
        (Some(r), Some(m))
    } else {
        (None, None)
    };

    if let CircuitPlacementKind::StaticHfSafetensors {
        static_mode: StaticPlacementMode::ZeroWidenIdentity { widened_slots },
    } = &plan.placement
    {
        if !spec.vocab_patches.is_empty() || !spec.slot_obligations.is_empty() {
            bail!("ZeroWidenIdentity forbids vocab_patches and active slot_obligations");
        }
        let base_inter = spec.base_intermediate_size.unwrap_or(3072);
        let manifest = WireCartridgeManifestJson {
            header: model_family.as_ref().map(|fam| WireCartridgeHeader {
                model_family: fam.clone(),
                checkpoint_revision: spec.checkpoint_revision.clone(),
                capture_sha256: sc_rcpt.as_ref().map(|r| r.logical_capture_sha256.clone()),
            }),
            model_id: model_family.clone(),
            checkpoint_compatibility: plan.topology.as_ref().map(|t| t.compatibility.clone()),
            base_intermediate_size: base_inter,
            widened_slots: *widened_slots,
            ..Default::default()
        };
        manifest.verify_schema_integrity()?;
        write_json_parent(out_json, &serde_json::to_value(&manifest)?)?;
        return Ok(CategoryCompileBundleOutput {
            schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.into(),
            model_family,
            placement_kind: "zero_widen_identity".into(),
            widened_slots: *widened_slots,
            native_replaced_slots: 0,
            out_json: out_json.to_path_buf(),
            sham_c1_out_json: None,
            label_permuted_out_json: None,
            slot_ablation_out_jsons: Vec::new(),
            bisimulation_holds: true,
            exact_bf16_zero_verified: true,
            manifest,
        });
    }

    let (stratum_filter, dom_exact_zero) = match &plan.domain_spec {
        CircuitDomainSpec::CategoryDiscourse { stratum_filter, require_exact_bf16_zero }
        | CircuitDomainSpec::CategoryReduction { stratum_filter, require_exact_bf16_zero } => {
            (stratum_filter.as_deref(), *require_exact_bf16_zero)
        }
        _ => (None, false),
    };

    let mut obligations = if !spec.slot_obligations.is_empty() {
        spec.slot_obligations.clone()
    } else if let Some(ref c) = plan.circuit {
        let mut ex = Vec::new();
        collect_rot_obs(c, &HostSpan::permanent_static(), &mut ex);
        if ex.is_empty() {
            bail!("plan.circuit contains no ResidualRotation organs and `slot_obligations` is empty");
        }
        ex
    } else {
        vec![CategorySlotObligationSpec {
            obligation_id: "category_v2_slot_0".into(),
            layer_idx: spec.target_layer.or_else(|| spec.native_mlp_blocks.first().map(|b| b.layer_idx)).unwrap_or(0),
            mount: Some(MountTarget::resolved(MountPolicy::PermanentStatic)),
            stratum: None,
            pos0_activations: Vec::new(),
            positive_activations: Vec::new(),
            negative_activations: Vec::new(),
            background_activations: Vec::new(),
            target_readout_vector: spec.target_readout_vector.clone(),
            promote_unembed: spec.promote_unembed.clone(),
            suppress_unembed: spec.suppress_unembed.clone(),
            write_scale: spec.write_scale,
            require_exact_bf16_zero: None,
            explicit_native_slot_index: None,
        }]
    };
    if let Some(sf) = stratum_filter {
        obligations.retain(|o| o.stratum.as_deref().is_none_or(|s| s == sf));
        if obligations.is_empty() {
            bail!("stratum_filter {sf:?} pruned all slot_obligations");
        }
    }

    let top_pos = lookup_rows(&sc_mats, &spec.positive_activations, &["positive_activations".into(), "activations".into()]);
    let top_neg = lookup_rows(&sc_mats, &spec.negative_activations, &["negative_activations".into()]);
    let top_bg = lookup_rows(&sc_mats, &spec.background_activations, &["background_activations".into()]);
    let top_pos0 = lookup_rows(&sc_mats, &spec.pos0_activations, &["pos0_activations".into()]);
    let mut guard_rows = lookup_rows(&sc_mats, &spec.guard_activations, &["guard_activations".into()]);
    let prot_rows = lookup_rows(&sc_mats, &spec.protected_subspace_rows, &["protected_subspace_rows".into(), "geometry.vocab_top_k_eigvecs".into()]);
    let raw_norm: Vec<f64> = if !spec.norm_weight.is_empty() {
        spec.norm_weight.clone()
    } else {
        sc_mats.as_ref().and_then(|m| m.get("geometry.norm_weight")).and_then(|r| r.first().cloned()).unwrap_or_default()
    };

    let d = raw_norm
        .len()
        .max(top_pos.first().map_or(0, Vec::len))
        .max(obligations.iter().find_map(|o| o.positive_activations.first().map(Vec::len)).unwrap_or(0))
        .max(spec.target_readout_vector.len());
    if d == 0 {
        bail!("cannot infer `hidden_dim` from category_v2 compile input");
    }

    if let (Some(exp_c), Some(topo)) = (spec.rmsnorm_convention, plan.topology.as_ref()) {
        if exp_c != topo.rmsnorm_convention {
            bail!("rmsnorm_convention ({exp_c:?}) contradicts topology ({:?})", topo.rmsnorm_convention);
        }
    }
    let convention = spec
        .rmsnorm_convention
        .or_else(|| plan.topology.as_ref().map(|t| t.rmsnorm_convention))
        .unwrap_or_else(|| {
            model_family
                .as_deref()
                .and_then(|f| portia_core::ModelFamily::parse_flexible(f).ok())
                .map_or(RmsNormWeightConvention::OnePlusOffset, |mf| {
                    if mf.is_qwen3() { RmsNormWeightConvention::DirectWeight } else { RmsNormWeightConvention::OnePlusOffset }
                })
        });
    if raw_norm.is_empty() && !allow_synthetic {
        bail!("production category_v2 compile requires `norm_weight` unless allow_synthetic_fixture_targets=true");
    }
    let norm_scale = (!raw_norm.is_empty()).then(|| effective_rmsnorm_scale(convention, &raw_norm));
    let q_prot = if prot_rows.is_empty() {
        None
    } else {
        let pm = StateMatrix::from_rows("q_prot", &prot_rows)?;
        Some(OrthonormalSubspace::from_row_space_svd("q_prot", &pm, 1e-7, prot_rows.len().min(d.saturating_sub(2).max(1)))?)
    };

    let fit_pairs: Vec<SiblingPairObservation> = spec
        .sibling_pairs
        .iter()
        .filter(|p| p.split == SiblingObservationSplit::CalibrationFit)
        .cloned()
        .collect();
    if !spec.sibling_pairs.is_empty() && fit_pairs.is_empty() {
        let _ = fit_weighted_sibling_midpoint_covariance(&spec.sibling_pairs, d, None, 1)?;
    }
    for sp in spec.sibling_pairs.iter().filter(|p| p.split == SiblingObservationSplit::DevGuard) {
        if let Some(ref r) = sp.pre_divergence_pos_row {
            guard_rows.push(r.clone());
        }
    }
    let guard_mat = (!guard_rows.is_empty()).then(|| StateMatrix::from_rows("guard", &guard_rows)).transpose()?;
    let pre_div = (spec.use_strict_pre_divergence_cursors && !fit_pairs.is_empty())
        .then(|| extract_strict_pre_divergence_cursors(&fit_pairs, d))
        .transpose()?;

    let mut compiled = Vec::with_capacity(obligations.len());
    let mut exact_zero_all = true;
    for (ord, ob) in obligations.iter().enumerate() {
        let l = ob.layer_idx;
        let pos_r = if !ob.positive_activations.is_empty() {
            ob.positive_activations.clone()
        } else if !top_pos.is_empty() {
            top_pos.clone()
        } else if let Some(r) = sc_mats.as_ref().and_then(|m| m.get(&format!("activations.{l}"))) {
            r.clone()
        } else if let Some((ref pc, _)) = pre_div {
            (0..pc.nrows()).map(|i| pc.row(i).to_vec()).collect()
        } else {
            bail!("obligation `{}` lacks positive activations", ob.obligation_id);
        };
        let fit_mat = StateMatrix::from_rows("fit", &pos_r)?;
        let p0_r = if !ob.pos0_activations.is_empty() { ob.pos0_activations.clone() } else { top_pos0.clone() };
        let mut off_r = Vec::new();
        if spec.pos0_is_off_state {
            off_r.extend(p0_r.iter().cloned());
        }
        if !ob.negative_activations.is_empty() {
            off_r.extend(ob.negative_activations.iter().cloned());
        } else if !top_neg.is_empty() {
            off_r.extend(top_neg.iter().cloned());
        } else if let Some((_, ref nc)) = pre_div {
            off_r.extend((0..nc.nrows()).map(|i| nc.row(i).to_vec()));
        }
        off_r.extend(if !ob.background_activations.is_empty() { ob.background_activations.clone() } else { top_bg.clone() });
        let pos0_mat = if spec.pos0_is_off_state || p0_r.is_empty() { fit_mat.clone() } else { StateMatrix::from_rows("pos0", &p0_r)? };
        let off_mat = (!off_r.is_empty()).then(|| StateMatrix::from_rows("off", &off_r)).transpose()?;

        let unscaled: Vec<f64> = if let Some(p) = ob.promote_unembed.as_ref().or(spec.promote_unembed.as_ref()) {
            match ob.suppress_unembed.as_ref().or(spec.suppress_unembed.as_ref()) {
                Some(s) => p.iter().zip(s).map(|(a, b)| a - b).collect(),
                None => p.clone(),
            }
        } else if !ob.target_readout_vector.is_empty() {
            ob.target_readout_vector.clone()
        } else {
            spec.target_readout_vector.clone()
        };
        if unscaled.len() != d {
            bail!("readout vector length ({}) != hidden_dim ({d})", unscaled.len());
        }
        let scaled: Vec<f64> = match norm_scale.as_ref() {
            Some(sc) => unscaled.iter().zip(sc).map(|(u, s)| u * s).collect(),
            None => unscaled,
        };
        let raw_dir = normalize_unit_vec(&scaled).ok_or_else(|| V2CompilerError::DegenerateProjectedTarget {
            rule: ob.obligation_id.clone(),
            norm: 0.0,
        })?;
        let cond_dir = if !fit_pairs.is_empty() {
            condition_readout_with_sibling_cov(&raw_dir, &fit_pairs, q_prot.as_ref(), spec.sibling_cov_gamma, spec.sibling_max_nuisance_rank)?.0
        } else {
            raw_dir
        };
        let req_zero = ob.require_exact_bf16_zero.unwrap_or(dom_exact_zero);
        let (slot, min_pg, max_og, max_l2, ez_ok) = compile_one_category_slot(
            &ob.obligation_id,
            ord,
            &pos0_mat,
            &fit_mat,
            off_mat.as_ref(),
            guard_mat.as_ref(),
            &cond_dir,
            ob.write_scale,
            req_zero,
            q_prot.as_ref(),
        )?;
        if !req_zero || !ez_ok {
            exact_zero_all = false;
        }
        let fire = mean_firing_l2(&fit_mat, &slot);
        compiled.push((ob.clone(), slot, cond_dir, pos0_mat, off_mat, fit_mat.nrows(), min_pg, max_og, max_l2, req_zero, fire));
    }

    let is_native = matches!(
        plan.placement,
        CircuitPlacementKind::StaticHfSafetensors { static_mode: StaticPlacementMode::NativeSlotReplace }
    );
    let mut blocks = BTreeMap::new();
    for b in &spec.native_mlp_blocks {
        let l = b.layer_idx;
        let wg = StateMatrix::from_rows("wg", &lookup_rows(&sc_mats, &b.w_gate, &[format!("native_mlp.{l}.w_gate")]))?;
        let wu = StateMatrix::from_rows("wu", &lookup_rows(&sc_mats, &b.w_up, &[format!("native_mlp.{l}.w_up")]))?;
        let ps = if b.post_attn_norm_weight.is_empty() { vec![1.0; d] } else { effective_rmsnorm_scale(convention, &b.post_attn_norm_weight) };
        let wdc_r = lookup_rows(&sc_mats, &b.w_down_cols, &[format!("native_mlp.{l}.w_down_cols")]);
        let blk = if !wdc_r.is_empty() {
            DownstreamSwigluBlock::try_new(l, ps, wg, wu, StateMatrix::from_rows("wdc", &wdc_r)?)?
        } else {
            let wdr = StateMatrix::from_rows("wdr", &lookup_rows(&sc_mats, &b.w_down_raw, &[format!("native_mlp.{l}.w_down")]))?;
            DownstreamSwigluBlock::from_raw_weights(l, ps, wg, wu, &wdr)?
        };
        blocks.insert(l, (blk, b.max_allowed_ablation_delta_l2));
    }
    let base_inter = spec.base_intermediate_size.or_else(|| blocks.values().next().map(|(b, _)| b.intermediate_size)).unwrap_or(3072);
    let real_fire = compiled.iter().map(|c| c.10).sum::<f64>() / (compiled.len().max(1) as f64);
    let (mut sham_out_opt, mut lp_out_opt, mut ab_outs) = (None, None, Vec::new());

    let (manifest, widened_emitted, native_emitted, bisim_ok, real_frob) = if is_native {
        let mut by_l: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, c) in compiled.iter().enumerate() {
            by_l.entry(c.0.layer_idx).or_default().push(i);
        }
        let (mut wire_reps, mut sham_reps, mut sham_rcpts, mut certs) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut total_rep, mut d_sq) = (0usize, 0.0_f64);
        for (l, idxs) in &by_l {
            let (blk, max_dl2) = blocks.get(l).ok_or_else(|| anyhow::anyhow!("missing native_mlp_blocks for layer {l}"))?;
            let mut cal_r = Vec::new();
            for &i in idxs {
                cal_r.extend((0..compiled[i].3.nrows()).map(|r| compiled[i].3.row(r).to_vec()));
                if let Some(ref o) = compiled[i].4 {
                    cal_r.extend((0..o.nrows()).map(|r| o.row(r).to_vec()));
                }
            }
            let k = idxs.len();
            let cert = certify_native_slot_ablation(blk, &StateMatrix::from_rows("cal", &cal_r)?, k, *max_dl2)?;
            if !cert.feasible_for_native_replace {
                bail!("native slot ablation infeasible at layer {l}");
            }
            let s_idxs: Vec<usize> = idxs.iter().enumerate().map(|(p, &i)| compiled[i].0.explicit_native_slot_index.unwrap_or(cert.candidate_slot_indices[p])).collect();
            certs.push(cert);
            let (mut bg, mut bu, mut bd, mut dg, mut du, mut dd) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let (mut g_f, mut u_f, mut d_f) = (vec![0.0_f32; k * d], vec![0.0_f32; k * d], vec![0.0_f32; d * k]);
            for (sp, (&sj, &ci)) in s_idxs.iter().zip(idxs).enumerate() {
                let s = &compiled[ci].1;
                let (b_g, b_u, b_d) = (blk.w_gate.row(sj).to_vec(), blk.w_up.row(sj).to_vec(), blk.w_down_cols.row(sj).to_vec());
                let d_g: Vec<f64> = s.w_gate.iter().zip(&b_g).map(|(w, w0)| w.to_f64() - w0).collect();
                let d_u: Vec<f64> = s.w_up.iter().zip(&b_u).map(|(w, w0)| w.to_f64() - w0).collect();
                let d_d: Vec<f64> = s.w_down.iter().zip(&b_d).map(|(w, w0)| w.to_f64() - w0).collect();
                d_sq += l2_norm(&d_g).powi(2) + l2_norm(&d_u).powi(2) + l2_norm(&d_d).powi(2);
                for c in 0..d {
                    g_f[sp * d + c] = s.w_gate[c].to_f32();
                    u_f[sp * d + c] = s.w_up[c].to_f32();
                    d_f[c * k + sp] = s.w_down[c].to_f32();
                }
                bg.push(b_g); bu.push(b_u); bd.push(b_d); dg.push(d_g); du.push(d_u); dd.push(d_d);
            }
            if spec.emit_sham_c1_out.is_some() {
                let (ss, sr) = compile_native_slot_sham_replace_spec(*l, &s_idxs, &bg, &bu, &bd, &dg, &du, &dd, d, q_prot.as_ref(), spec.control_seed)?;
                sham_reps.push(WireNativeMlpReplaceSpecJson::from(&ss));
                sham_rcpts.push(sr);
            }
            wire_reps.push(WireNativeMlpReplaceSpecJson { layer_index: *l, slot_indices: s_idxs, gate_rows: g_f, up_rows: u_f, down_cols: d_f });
            total_rep += k;
        }
        let m = WireCartridgeManifestJson {
            header: model_family.as_ref().map(|fam| WireCartridgeHeader { model_family: fam.clone(), checkpoint_revision: spec.checkpoint_revision.clone(), capture_sha256: sc_rcpt.as_ref().map(|r| r.logical_capture_sha256.clone()) }),
            model_id: model_family.clone(),
            checkpoint_compatibility: plan.topology.as_ref().map(|t| t.compatibility.clone()),
            base_intermediate_size: base_inter,
            widened_slots: 0,
            vocab_patches: spec.vocab_patches.clone(),
            ..Default::default()
        };
        let mut doc = serde_json::to_value(&m)?;
        doc["native_slot_replacements"] = serde_json::to_value(&wire_reps)?;
        doc["native_slot_ablation_certificates"] = serde_json::to_value(&certs)?;
        write_json_parent(out_json, &doc)?;
        if let Some(ref so) = spec.emit_sham_c1_out {
            let mut sd = serde_json::to_value(&m)?;
            sd["native_slot_replacements"] = serde_json::to_value(&sham_reps)?;
            sd["sham_c1_receipts"] = serde_json::to_value(&sham_rcpts)?;
            write_json_parent(so, &sd)?;
            sham_out_opt = Some(so.clone());
        }
        if let Some(ref abd) = spec.emit_slot_ablations_dir {
            for (ord, rep) in wire_reps.iter().enumerate() {
                let (blk, _) = &blocks[&rep.layer_index];
                let k = rep.slot_indices.len();
                let mut ab_rep = rep.clone();
                let sj = rep.slot_indices[0];
                for c in 0..d {
                    ab_rep.gate_rows[c] = blk.w_gate.row(sj)[c] as f32;
                    ab_rep.up_rows[c] = blk.w_up.row(sj)[c] as f32;
                    ab_rep.down_cols[c * k] = blk.w_down_cols.row(sj)[c] as f32;
                }
                let p = abd.join(format!("slot_ablation_{ord}.json"));
                let mut ad = serde_json::to_value(&m)?;
                ad["native_slot_replacements"] = serde_json::to_value(vec![ab_rep])?;
                write_json_parent(&p, &ad)?;
                ab_outs.push(p);
            }
        }
        (m, 0, total_rep, compiled.iter().all(|c| c.6 >= 0.5), d_sq.sqrt())
    } else {
        let ws = match &plan.placement {
            CircuitPlacementKind::StaticHfSafetensors { static_mode: StaticPlacementMode::WidenedMlp { widened_slots } } => *widened_slots,
            _ => spec.widened_slots.unwrap_or_else(|| compiled.len().max(1)),
        };
        let (mut perm_st, mut banks, mut next_by_l, mut f_sq) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new(), 0.0_f64);
        for c in &compiled {
            let rel = { let e = next_by_l.entry(c.0.layer_idx).or_insert(0usize); let v = *e; *e += 1; v };
            if rel >= ws {
                bail!("widened slot capacity {ws} exhausted at layer {}", c.0.layer_idx);
            }
            let mut sb = c.1.clone();
            sb.slot_offset = rel;
            f_sq += slot_frob(&sb).powi(2);
            let entry = WireSlotEntryJson::from_contiguous_slots(&[sb], base_inter)?;
            let lk = LayerIndex::new(c.0.layer_idx);
            match c.0.mount.as_ref().map_or(MountPolicy::PermanentStatic, MountTarget::policy) {
                MountPolicy::PermanentStatic => perm_st.entry(lk).or_insert_with(Vec::new).push(entry),
                MountPolicy::DynamicBank(b) => {
                    if matches!(plan.placement, CircuitPlacementKind::StaticHfSafetensors { .. }) {
                        bail!(
                            "{}",
                            V2CompilerError::UnsupportedTopologyOrgan {
                                organ: c.0.obligation_id.clone(),
                                model_family: model_family.clone().unwrap_or_else(|| "static_hf_safetensors".into()),
                                reason: "StaticHfSafetensors forbids dynamic bank mounts".into(),
                            }
                        );
                    }
                    banks.entry(WireBankKey(b)).or_insert_with(BTreeMap::new).entry(lk).or_insert_with(Vec::new).push(entry);
                }
            }
        }
        let bisim = compiled.iter().all(|c| c.4.is_some()).then(|| WireBisimulationReceipt {
            total_leaves_verified: compiled.len(),
            positive_rows_checked: compiled.iter().map(|c| c.5).sum(),
            negative_rows_checked: compiled.iter().map(|c| c.4.as_ref().map_or(0, StateMatrix::nrows)).sum(),
            min_positive_gate_pre_silu: compiled.iter().map(|c| c.6).fold(f64::INFINITY, f64::min),
            max_negative_gate_pre_silu: compiled.iter().filter_map(|c| c.7).fold(f64::NEG_INFINITY, f64::max),
            max_negative_swiglu_leak_l2: compiled.iter().map(|c| c.8).fold(0.0, f64::max),
            leak_ceiling: (DEFAULT_SWIGLU_LEAK_CEILING * ((d as f64) / 1024.0).sqrt().min(2.0)).max(0.05),
            min_positive_chordal_cosine: 1.0,
            mode_decode: ModeDecodeAudit::Unchecked,
            residual_source: ResidualSource::SolverPostFitGateAndPushAudit,
            post_bf16_forbidden_leak_rad: Some(0.0),
            post_bf16_forbidden_leak_tan: Some(0.0),
            epistemic_bridges: Vec::new(),
            deltanet_controls: Vec::new(),
            reflex_clamps: Vec::new(),
        });
        let b_ok = bisim.as_ref().map_or_else(|| compiled.iter().all(|c| c.6 >= 0.5), WireBisimulationReceipt::bisimulation_holds);
        let m = WireCartridgeManifestJson {
            header: model_family.as_ref().map(|fam| WireCartridgeHeader { model_family: fam.clone(), checkpoint_revision: spec.checkpoint_revision.clone(), capture_sha256: sc_rcpt.as_ref().map(|r| r.logical_capture_sha256.clone()) }),
            model_id: model_family.clone(),
            checkpoint_compatibility: plan.topology.as_ref().map(|t| t.compatibility.clone()),
            base_intermediate_size: base_inter,
            widened_slots: ws,
            banks,
            permanent_static: perm_st,
            vocab_patches: spec.vocab_patches.clone(),
            bisimulation_receipt: bisim,
            ..Default::default()
        };
        m.verify_compiled_circuit_integrity()?;
        write_json_parent(out_json, &serde_json::to_value(&m)?)?;
        if let Some(ref so) = spec.emit_sham_c1_out {
            let (sm, _, sr) = compile_placement_matched_sham_c1(&ShamC1PlacementSpec::WidenedSwiglu { active_manifest: Box::new(m.clone()) }, q_prot.as_ref(), spec.control_seed)?;
            let mut sd = serde_json::to_value(sm.context("missing sham manifest")?)?;
            sd["sham_c1_receipt"] = serde_json::to_value(&sr)?;
            write_json_parent(so, &sd)?;
            sham_out_opt = Some(so.clone());
        }
        if let Some(ref abd) = spec.emit_slot_ablations_dir {
            for ord in 0..compiled.len() {
                let ab_m = ablate_manifest_slot(&m, ord)?;
                let p = abd.join(format!("slot_ablation_{ord}.json"));
                write_json_parent(&p, &serde_json::to_value(&ab_m)?)?;
                ab_outs.push(p);
            }
        }
        (m, ws, 0, b_ok, f_sq.sqrt())
    };

    if let Some(ref lpo) = spec.emit_label_permuted_out {
        let groups: Vec<TwinFamilyFitGroup> = spec
            .twin_family_groups
            .iter()
            .filter(|g| stratum_filter.is_none_or(|sf| g.stratum_key == sf))
            .cloned()
            .collect();
        let c0 = &compiled[0];
        let (perm_slot, lp_rcpt) = compile_label_permuted_control(
            &groups, d, spec.control_seed, guard_mat.as_ref(), &c0.2, c0.0.write_scale, c0.9, q_prot.as_ref(), real_frob, real_fire,
        )?;
        let mut pm = manifest.clone();
        pm.bisimulation_receipt = None;
        let mut lpd = serde_json::to_value(&pm)?;
        if let Some(mut ps) = perm_slot {
            if is_native {
                lpd["native_slot_replacements"] = serde_json::to_value(vec![WireNativeMlpReplaceSpecJson {
                    layer_index: c0.0.layer_idx,
                    slot_indices: vec![c0.0.explicit_native_slot_index.unwrap_or(0)],
                    gate_rows: ps.w_gate.iter().map(|v| v.to_f32()).collect(),
                    up_rows: ps.w_up.iter().map(|v| v.to_f32()).collect(),
                    down_cols: ps.w_down.iter().map(|v| v.to_f32()).collect(),
                }])?;
            } else {
                ps.slot_offset = 0;
                pm.permanent_static.clear();
                pm.banks.clear();
                pm.permanent_static.insert(LayerIndex::new(c0.0.layer_idx), vec![WireSlotEntryJson::from_contiguous_slots(&[ps], base_inter)?]);
                lpd = serde_json::to_value(&pm)?;
            }
        }
        lpd["label_permuted_receipt"] = serde_json::to_value(&lp_rcpt)?;
        write_json_parent(lpo, &lpd)?;
        lp_out_opt = Some(lpo.clone());
    }

    let placement_kind = match &plan.placement {
        CircuitPlacementKind::StaticHfSafetensors { static_mode } => match static_mode {
            StaticPlacementMode::WidenedMlp { .. } => "widened_mlp",
            StaticPlacementMode::ZeroWidenIdentity { .. } => "zero_widen_identity",
            StaticPlacementMode::NativeSlotReplace => "native_slot_replace",
            StaticPlacementMode::ProjectedDenseAndVocab => "projected_dense_and_vocab",
        },
        CircuitPlacementKind::FixedTensorExecutor { .. } => "fixed_tensor_executor",
        CircuitPlacementKind::DynamicRuntimeSpan => "dynamic_runtime_span",
    };

    Ok(CategoryCompileBundleOutput {
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.into(),
        model_family,
        placement_kind: placement_kind.into(),
        widened_slots: widened_emitted,
        native_replaced_slots: native_emitted,
        out_json: out_json.to_path_buf(),
        sham_c1_out_json: sham_out_opt,
        label_permuted_out_json: lp_out_opt,
        slot_ablation_out_jsons: ab_outs,
        bisimulation_holds: bisim_ok,
        exact_bf16_zero_verified: exact_zero_all,
        manifest,
    })
}
