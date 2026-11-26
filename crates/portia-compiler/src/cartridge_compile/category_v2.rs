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
    LabelPermutedControlReceipt, LabelPermutedValidity, TwinFamilyFitGroup,
};
use crate::concolic::sham_c1::{
    compile_native_slot_sham_replace_spec, compile_placement_matched_sham_c1,
    compile_vocab_patches_sham_c1, ShamC1ControlReceipt, ShamC1PlacementSpec,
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
use crate::numerics::{
    dot_f64, effective_rmsnorm_scale, l2_norm, normalize_unit_vec, silu_f64, StateMatrix,
};
pub use crate::phase_mmu::dc_slots::{compile_bf16_zero_slot, compile_strict_dc_slot};
use crate::solvers::conic::carrier::{
    eval_bf16_silu, eval_deployed_bf16_swiglu_column, ExactBf16ZeroConfig,
};
use crate::solvers::swiglu::slot_ablation::{
    certify_native_slot_ablation, NativeSlotAblationCertificate,
};
use crate::solvers::V2SolverConfig;
use crate::wire::receipt::{ModeDecodeAudit, ResidualSource};
use crate::wire::{
    CompiledSlotBf16, WireBisimulationReceipt, WireCartridgeHeader, WireCartridgeManifestJson,
    WireSlotEntryJson, WireVocabChannelPatchJson, DEFAULT_SWIGLU_LEAK_CEILING,
};
use anyhow::{bail, Context, Result};
use half::bf16;
use portia_core::{LayerIndex, MountPolicy, RmsNormWeightConvention, WireBankKey};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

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
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub base_vocab_rows: BTreeMap<u32, Vec<f64>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub base_unembed_rows: BTreeMap<u32, Vec<f64>>,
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

fn slot_delta_frob(s: &CompiledSlotBf16, native_base: Option<(&[f64], &[f64], &[f64])>) -> f64 {
    match native_base {
        Some((b_g, b_u, b_d)) => s
            .w_gate
            .iter()
            .zip(b_g)
            .chain(s.w_up.iter().zip(b_u))
            .chain(s.w_down.iter().zip(b_d))
            .map(|(w, &w0)| (w.to_f64() - w0).powi(2))
            .sum::<f64>()
            .sqrt(),
        None => slot_frob(s),
    }
}

fn mean_firing_l2(states: &StateMatrix, slot: &CompiledSlotBf16) -> f64 {
    let down_l2: f64 = slot.w_down.iter().map(|v| v.to_f64().powi(2)).sum::<f64>().sqrt();
    let sum: f64 = (0..states.nrows())
        .map(|r| slot.eval_gate_and_act(states.row(r)).1.abs() * down_l2)
        .sum();
    sum / (states.nrows().max(1) as f64)
}

#[derive(Debug, Clone)]
struct SlotPostBf16Audit {
    pos_rows_checked: usize,
    min_pos_gate_bf16: f64,
    min_pos_chordal_cos_bf16: f64,
    max_off_gate_bf16: Option<f64>,
    max_off_leak_l2_bf16: f64,
    post_bf16_forbidden_leak: Option<f64>,
    exact_zero_ok: bool,
}

struct CompiledObligationSlot {
    ob: CategorySlotObligationSpec,
    slot: CompiledSlotBf16,
    cond_dir: Vec<f64>,
    on_cal: StateMatrix,
    pos0_opt_mat: Option<StateMatrix>,
    off_mat: Option<StateMatrix>,
    extra_off_mat: Option<StateMatrix>,
    guard_mat: Option<StateMatrix>,
    audit: SlotPostBf16Audit,
    req_zero: bool,
    write_scale: f64,
    fire: f64,
}

fn eval_deployed_bf16_positive_audit(
    states: &StateMatrix,
    slot: &CompiledSlotBf16,
    target_unit_dir: &[f64],
) -> Result<(f64, f64), V2CompilerError> {
    let d = states.hidden_dim();
    if slot.w_gate.len() != d || slot.w_up.len() != d || slot.w_down.len() != d || target_unit_dir.len() != d {
        return Err(V2CompilerError::DimensionMismatch {
            context: "eval_deployed_bf16_positive_audit",
            expected: d,
            actual: slot.w_gate.len().min(target_unit_dir.len()),
        });
    }
    let mut x_bf16 = vec![bf16::ZERO; d];
    let mut y_f64 = vec![0.0_f64; d];
    let mut min_gate = f64::INFINITY;
    let mut min_cos = f64::INFINITY;

    for r in 0..states.nrows() {
        for (j, &xj) in states.row(r).iter().enumerate() {
            x_bf16[j] = bf16::from_f64(xj);
        }
        let g_sum: f32 = x_bf16
            .iter()
            .zip(slot.w_gate.iter())
            .map(|(&x, &w)| x.to_f32() * w.to_f32())
            .sum();
        let u_sum: f32 = x_bf16
            .iter()
            .zip(slot.w_up.iter())
            .map(|(&x, &w)| x.to_f32() * w.to_f32())
            .sum();
        let g = bf16::from_f32(g_sum);
        let u = bf16::from_f32(u_sum);
        let act = bf16::from_f32(eval_bf16_silu(g).to_f32() * u.to_f32());
        let act_f32 = act.to_f32();
        for (j, &wd) in slot.w_down.iter().enumerate() {
            y_f64[j] = f64::from(bf16::from_f32(act_f32 * wd.to_f32()).to_f32());
        }
        let yn = l2_norm(&y_f64);
        let cos_r = if yn > 1e-30 {
            (dot_f64(&y_f64, target_unit_dir) / yn).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        min_gate = min_gate.min(g.to_f64());
        min_cos = min_cos.min(cos_r);
    }
    Ok((min_gate, min_cos))
}

fn stack_state_matrices(context: &'static str, a: &StateMatrix, b: &StateMatrix) -> Result<StateMatrix, V2CompilerError> {
    let d = a.hidden_dim();
    if b.hidden_dim() != d {
        return Err(V2CompilerError::DimensionMismatch {
            context,
            expected: d,
            actual: b.hidden_dim(),
        });
    }
    let mut rows = Vec::with_capacity(a.nrows() + b.nrows());
    for r in 0..a.nrows() {
        rows.push(a.row(r).to_vec());
    }
    for r in 0..b.nrows() {
        rows.push(b.row(r).to_vec());
    }
    StateMatrix::from_rows(context, &rows)
}

#[allow(clippy::too_many_arguments)]
fn compile_one_category_slot(
    rule_id: &str,
    slot_offset: usize,
    pos0_mat: Option<&StateMatrix>,
    fit_mat: &StateMatrix,
    off_mat: Option<&StateMatrix>,
    guard_mat: Option<&StateMatrix>,
    unit_dir: &[f64],
    write_scale: f64,
    req_exact_zero: bool,
    q_protected: Option<&OrthonormalSubspace>,
) -> Result<(CompiledSlotBf16, SlotPostBf16Audit), V2CompilerError> {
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

    let on_mat = match pos0_mat {
        Some(p0) => stack_state_matrices("compile_one_category_slot(pos0_union_fit)", p0, fit_mat)?,
        None => fit_mat.clone(),
    };
    let mean_res_norm = (0..on_mat.nrows())
        .map(|r| l2_norm(on_mat.row(r)))
        .sum::<f64>()
        / (on_mat.nrows().max(1) as f64);

    let solve_bf16_diode =
        |on_states: &StateMatrix, off_states: &StateMatrix, z_cfg: ExactBf16ZeroConfig| {
            let mut base_cfg =
                V2SolverConfig::for_hidden_dim(d, on_states.nrows(), off_states.nrows());
            base_cfg.g_pos_band = base_cfg.g_pos_band.max(1.25);
            match compile_bf16_zero_slot(
                rule_id,
                slot_offset,
                on_states,
                off_states,
                mean_res_norm.max(1.0),
                &clean_dir,
                write_scale,
                q_protected,
                &base_cfg,
                z_cfg,
            ) {
                Ok(s) => Ok(s),
                Err(_) => {
                    let mut wide_cone_cfg = base_cfg;
                    wide_cone_cfg.g_pos_target = 12.0;
                    wide_cone_cfg.g_pos_band = 10.5;
                    wide_cone_cfg.trust_radius = wide_cone_cfg.trust_radius.max(128.0);
                    compile_bf16_zero_slot(
                        rule_id,
                        slot_offset,
                        on_states,
                        off_states,
                        mean_res_norm.max(1.0),
                        &clean_dir,
                        write_scale,
                        q_protected,
                        &wide_cone_cfg,
                        z_cfg,
                    )
                }
            }
        };

    let slot = if let Some(off) = off_mat {
        let z_cfg = if req_exact_zero {
            ExactBf16ZeroConfig::default()
        } else {
            ExactBf16ZeroConfig { z_neg_max: -8.5, require_exact_bf16_zero: false }
        };
        solve_bf16_diode(&on_mat, off, z_cfg)?
    } else {
        if req_exact_zero {
            return Err(V2CompilerError::InvalidConfig {
                context: "compile_category_v2_bundle",
                reason: format!("`{rule_id}` sets require_exact_bf16_zero=true without off-states"),
            });
        }
        let (dc_slot, dc_cert) = compile_strict_dc_slot(
            rule_id,
            slot_offset,
            pos0_mat.unwrap_or(fit_mat),
            fit_mat,
            guard_mat,
            q_protected,
            mean_res_norm.max(1.0),
            &clean_dir,
            4.0,
            write_scale,
        )?;
        if let Some(gm_margin) = dc_cert.min_guard_margin_bf16 {
            if !gm_margin.is_finite() || gm_margin <= 0.0 {
                return Err(V2CompilerError::CarrierInfeasible {
                    context: format!("{rule_id}(guard_states)"),
                    hull_residual_l2: 0.0,
                    min_margin: gm_margin,
                });
            }
        }
        dc_slot
    };

    let (mut min_pos_g, mut min_pos_cos) =
        eval_deployed_bf16_positive_audit(&on_mat, &slot, &clean_dir)?;
    let mut pos_rows_checked = on_mat.nrows();
    let (max_off_l2, exact_zero_ok, max_off_g) = if let Some(off) = off_mat {
        let (l2, zf, mg) =
            eval_deployed_bf16_swiglu_column(off, &slot.w_gate, &slot.w_up, &slot.w_down)?;
        (l2, req_exact_zero && l2 == 0.0 && (zf - 1.0).abs() <= 1e-12, Some(mg))
    } else {
        (0.0, false, None)
    };
    if let Some(gm) = guard_mat {
        let (g_min_g, g_min_cos) = eval_deployed_bf16_positive_audit(gm, &slot, &clean_dir)?;
        if !g_min_g.is_finite() || g_min_g < 0.5 {
            return Err(V2CompilerError::InfeasibleDiode {
                rule: rule_id.to_string(),
                status: format!("held-out positive guard_mat gate {g_min_g:.4} < 0.5"),
                min_pos_gate_bf16: g_min_g,
                req_min_pos: 0.5,
                max_neg_gate_bf16: max_off_g.unwrap_or(0.0),
                req_max_neg: if req_exact_zero {
                    ExactBf16ZeroConfig::default().z_neg_max
                } else {
                    -8.5
                },
            });
        }
        min_pos_g = min_pos_g.min(g_min_g);
        min_pos_cos = min_pos_cos.min(g_min_cos);
        pos_rows_checked += gm.nrows();
    }

    let post_bf16_forbidden_leak = q_protected.filter(|q| q.rank() > 0).map(|qp| {
        let wd_f64: Vec<f64> = slot.w_down.iter().map(|v| v.to_f64()).collect();
        let wn = l2_norm(&wd_f64).max(1e-12);
        qp.leakage_norm(&wd_f64) / wn
    });

    Ok((
        slot,
        SlotPostBf16Audit {
            pos_rows_checked,
            min_pos_gate_bf16: min_pos_g,
            min_pos_chordal_cos_bf16: min_pos_cos,
            max_off_gate_bf16: max_off_g,
            max_off_leak_l2_bf16: max_off_l2,
            post_bf16_forbidden_leak,
            exact_zero_ok,
        },
    ))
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
    compile_label_permuted_control_with_context(
        groups,
        d,
        seed,
        None,
        None,
        guard_mat,
        unit_dir,
        write_scale,
        req_exact_zero,
        q_protected,
        None,
        real_edit_frob,
        real_pos_firing_mean,
    )
}

#[allow(clippy::too_many_arguments)]
fn compile_label_permuted_control_with_context(
    groups: &[TwinFamilyFitGroup],
    d: usize,
    seed: u64,
    pos0_mat: Option<&StateMatrix>,
    extra_off_mat: Option<&StateMatrix>,
    guard_mat: Option<&StateMatrix>,
    unit_dir: &[f64],
    write_scale: f64,
    req_exact_zero: bool,
    q_protected: Option<&OrthonormalSubspace>,
    native_slot_base: Option<(&[f64], &[f64], &[f64])>,
    real_edit_frob: f64,
    real_pos_firing_mean: f64,
) -> Result<(Option<CompiledSlotBf16>, LabelPermutedControlReceipt), V2CompilerError> {
    if unit_dir.len() != d {
        return Err(V2CompilerError::DimensionMismatch {
            context: "compile_label_permuted_control(unit_dir)",
            expected: d,
            actual: unit_dir.len(),
        });
    }
    if let Some((b_g, b_u, b_d)) = native_slot_base {
        if b_g.len() != d || b_u.len() != d || b_d.len() != d {
            return Err(V2CompilerError::DimensionMismatch {
                context: "compile_label_permuted_control(native_slot_base)",
                expected: d,
                actual: b_g.len().min(b_u.len()).min(b_d.len()),
            });
        }
    }
    if let Some(p0) = pos0_mat {
        if p0.hidden_dim() != d {
            return Err(V2CompilerError::DimensionMismatch {
                context: "compile_label_permuted_control(pos0_mat)",
                expected: d,
                actual: p0.hidden_dim(),
            });
        }
    }
    if let Some(eo) = extra_off_mat {
        if eo.hidden_dim() != d {
            return Err(V2CompilerError::DimensionMismatch {
                context: "compile_label_permuted_control(extra_off_mat)",
                expected: d,
                actual: eo.hidden_dim(),
            });
        }
    }
    if let Some(gm) = guard_mat {
        if gm.hidden_dim() != d {
            return Err(V2CompilerError::DimensionMismatch {
                context: "compile_label_permuted_control(guard_mat)",
                expected: d,
                actual: gm.hidden_dim(),
            });
        }
    }
    if let Some(qp) = q_protected {
        if qp.hidden_dim() != d {
            return Err(V2CompilerError::DimensionMismatch {
                context: "compile_label_permuted_control(q_protected)",
                expected: d,
                actual: qp.hidden_dim(),
            });
        }
    }

    let (perm_pos, perm_neg, reversed_ids) =
        build_stratified_label_permuted_fit_split(groups, d, seed)?;
    let perm_off = match extra_off_mat {
        Some(eo) => stack_state_matrices(
            "compile_label_permuted_control(perm_neg_union_extra_off)",
            &perm_neg,
            eo,
        )?,
        None => perm_neg,
    };
    let perm_on_cal = match pos0_mat {
        Some(p0) => stack_state_matrices(
            "compile_label_permuted_control(pos0_union_perm_pos)",
            p0,
            &perm_pos,
        )?,
        None => perm_pos.clone(),
    };
    let attempt = compile_one_category_slot(
        "label_permuted_control",
        0,
        pos0_mat,
        &perm_pos,
        Some(&perm_off),
        guard_mat,
        unit_dir,
        write_scale,
        req_exact_zero,
        q_protected,
    );
    match attempt {
        Ok((slot, ..)) => {
            let p_norm = slot_delta_frob(&slot, native_slot_base);
            let p_fire = mean_firing_l2(&perm_on_cal, &slot);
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
        Err(
            V2CompilerError::InfeasibleDiode { .. }
            | V2CompilerError::CarrierInfeasible { .. }
            | V2CompilerError::InfeasibleTernaryUp { .. }
            | V2CompilerError::SvdConvergence { .. }
            | V2CompilerError::InsufficientFreeFiberRadius { .. }
            | V2CompilerError::MandatoryForbiddenRankExceeded { .. },
        ) => {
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
        Err(e) => Err(e),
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

fn write_json_atomic(path: &Path, val: &serde_json::Value) -> Result<()> {
    use std::io::Write;
    static NEXT_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)
        .with_context(|| format!("failed creating parent directory {}", parent.display()))?;

    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact.json");
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(
        ".tmp.{file_name}.{}.{nanos}.{seq}",
        std::process::id()
    ));

    let payload = serde_json::to_vec_pretty(val)?;
    let write_res = (|| -> Result<()> {
        let mut f = std::fs::File::create(&tmp_path)
            .with_context(|| format!("failed creating temp file {}", tmp_path.display()))?;
        f.write_all(&payload)
            .with_context(|| format!("failed writing temp file {}", tmp_path.display()))?;
        f.sync_all()
            .with_context(|| format!("failed fsyncing temp file {}", tmp_path.display()))?;
        drop(f);
        std::fs::rename(&tmp_path, path).with_context(|| {
            format!(
                "failed atomically renaming {} -> {}",
                tmp_path.display(),
                path.display()
            )
        })?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    write_res
}

fn resolve_exact_native_slot_ablation(
    blk: &DownstreamSwigluBlock,
    cal_mat: &StateMatrix,
    explicit_slots: &[Option<usize>],
    max_allowed_delta_l2: f64,
) -> Result<(Vec<usize>, NativeSlotAblationCertificate), V2CompilerError> {
    const CTX: &str = "resolve_exact_native_slot_ablation";
    let k = explicit_slots.len();
    let m = blk.intermediate_size;
    let d = blk.hidden_dim;
    if k == 0 || k > m {
        return Err(V2CompilerError::InvalidConfig {
            context: CTX,
            reason: format!("num_slots ({k}) must be in 1..={m}"),
        });
    }

    let mut reserved = BTreeSet::new();
    for &exp_opt in explicit_slots {
        if let Some(sj) = exp_opt {
            if sj >= m {
                return Err(V2CompilerError::InvalidConfig {
                    context: CTX,
                    reason: format!(
                        "explicit_native_slot_index {sj} out of bounds for layer {} intermediate_size {m}",
                        blk.layer_idx
                    ),
                });
            }
            if !reserved.insert(sj) {
                return Err(V2CompilerError::InvalidConfig {
                    context: CTX,
                    reason: format!(
                        "duplicate explicit_native_slot_index {sj} at layer {}",
                        blk.layer_idx
                    ),
                });
            }
        }
    }

    let all_ranked = if explicit_slots.iter().any(Option::is_none) {
        Some(certify_native_slot_ablation(
            blk,
            cal_mat,
            m,
            max_allowed_delta_l2,
        )?)
    } else {
        None
    };

    let mut s_idxs = Vec::with_capacity(k);
    let mut auto_cursor = 0usize;
    for &exp_opt in explicit_slots {
        if let Some(sj) = exp_opt {
            s_idxs.push(sj);
        } else {
            let ranked = all_ranked.as_ref().expect("ranked present when None exists");
            let mut chosen = None;
            while auto_cursor < ranked.candidate_slot_indices.len() {
                let cand = ranked.candidate_slot_indices[auto_cursor];
                auto_cursor += 1;
                if reserved.insert(cand) {
                    chosen = Some(cand);
                    break;
                }
            }
            let sj = chosen.ok_or_else(|| V2CompilerError::InvalidConfig {
                context: CTX,
                reason: format!("exhausted native MLP slots at layer {}", blk.layer_idx),
            })?;
            s_idxs.push(sj);
        }
    }

    let n_rows = cal_mat.nrows();
    let col_norms: Vec<f64> = (0..m).map(|j| l2_norm(blk.w_down_cols.row(j))).collect();
    let mut acts = vec![0.0_f64; n_rows * m];
    let mut slot_worst_write = vec![0.0_f64; m];
    for r in 0..n_rows {
        let xr = cal_mat.row(r);
        let row_acts = &mut acts[r * m..(r + 1) * m];
        for j in 0..m {
            let act_rj = silu_f64(dot_f64(blk.w_gate.row(j), xr)) * dot_f64(blk.w_up.row(j), xr);
            row_acts[j] = act_rj;
            let write_l2 = act_rj.abs() * col_norms[j];
            if write_l2 > slot_worst_write[j] {
                slot_worst_write[j] = write_l2;
            }
        }
    }

    let per_slot_max_write_l2: Vec<f64> = s_idxs.iter().map(|&sj| slot_worst_write[sj]).collect();
    let mut joint_ablation_max_delta_l2 = 0.0_f64;
    let mut sum_delta_sq = 0.0_f64;
    let mut sum_full_sq = 0.0_f64;
    let mut sum_state_sq = 0.0_f64;
    let mut delta_vec = vec![0.0_f64; d];
    let mut full_vec = vec![0.0_f64; d];

    for r in 0..n_rows {
        let row_acts = &acts[r * m..(r + 1) * m];
        delta_vec.fill(0.0);
        for &j in &s_idxs {
            let a = row_acts[j];
            if a != 0.0 {
                for (dst, &cv) in delta_vec.iter_mut().zip(blk.w_down_cols.row(j).iter()) {
                    *dst += a * cv;
                }
            }
        }
        full_vec.fill(0.0);
        for (j, &a) in row_acts.iter().enumerate() {
            if a != 0.0 {
                for (dst, &cv) in full_vec.iter_mut().zip(blk.w_down_cols.row(j).iter()) {
                    *dst += a * cv;
                }
            }
        }
        let delta_l2 = l2_norm(&delta_vec);
        let full_l2 = l2_norm(&full_vec);
        let state_l2 = l2_norm(cal_mat.row(r));
        joint_ablation_max_delta_l2 = joint_ablation_max_delta_l2.max(delta_l2);
        sum_delta_sq += delta_l2 * delta_l2;
        sum_full_sq += full_l2 * full_l2;
        sum_state_sq += state_l2 * state_l2;
    }

    let inv_n = 1.0 / (n_rows.max(1) as f64);
    let rms_delta = (sum_delta_sq * inv_n).sqrt();
    let rms_full = (sum_full_sq * inv_n).sqrt();
    let rms_state = (sum_state_sq * inv_n).sqrt();
    let joint_ablation_rms_ratio = if rms_delta <= 1e-15 {
        0.0
    } else if rms_full > 1e-15 {
        rms_delta / rms_full
    } else {
        rms_delta / rms_state.max(1e-15)
    };
    let feasible_for_native_replace = joint_ablation_max_delta_l2 <= max_allowed_delta_l2;

    Ok((
        s_idxs.clone(),
        NativeSlotAblationCertificate {
            layer_idx: blk.layer_idx,
            candidate_slot_indices: s_idxs,
            per_slot_max_write_l2,
            joint_ablation_max_delta_l2,
            joint_ablation_rms_ratio,
            max_allowed_delta_l2,
            feasible_for_native_replace,
        },
    ))
}

fn build_bisimulation_receipt(
    d: usize,
    audits: &[SlotPostBf16Audit],
    neg_rows_checked: usize,
) -> WireBisimulationReceipt {
    let post_forb = audits
        .iter()
        .filter_map(|a| a.post_bf16_forbidden_leak)
        .reduce(f64::max);
    WireBisimulationReceipt {
        total_leaves_verified: audits.len(),
        positive_rows_checked: audits.iter().map(|a| a.pos_rows_checked).sum(),
        negative_rows_checked: neg_rows_checked,
        min_positive_gate_pre_silu: audits
            .iter()
            .map(|a| a.min_pos_gate_bf16)
            .fold(f64::INFINITY, f64::min),
        max_negative_gate_pre_silu: audits
            .iter()
            .filter_map(|a| a.max_off_gate_bf16)
            .fold(f64::NEG_INFINITY, f64::max),
        max_negative_swiglu_leak_l2: audits
            .iter()
            .map(|a| a.max_off_leak_l2_bf16)
            .fold(0.0, f64::max),
        leak_ceiling: (DEFAULT_SWIGLU_LEAK_CEILING * ((d as f64) / 1024.0).sqrt().min(2.0))
            .max(0.05),
        min_positive_chordal_cosine: audits
            .iter()
            .map(|a| a.min_pos_chordal_cos_bf16)
            .fold(f64::INFINITY, f64::min),
        mode_decode: ModeDecodeAudit::Unchecked,
        residual_source: ResidualSource::SolverPostFitGateAndPushAudit,
        post_bf16_forbidden_leak_rad: post_forb,
        post_bf16_forbidden_leak_tan: None,
        epistemic_bridges: Vec::new(),
        deltanet_controls: Vec::new(),
        reflex_clamps: Vec::new(),
    }
}

fn infeasible_control_receipt_path(lpo: &Path) -> PathBuf {
    let stem = lpo
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("label_permuted");
    lpo.with_file_name(format!("{stem}.infeasible_receipt.json"))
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
        let base_inter = spec
            .base_intermediate_size
            .filter(|&m| m > 0)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "ZeroWidenIdentity requires explicit non-zero `base_intermediate_size` (0 silent fallback)"
                )
            })?;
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
        let mut out_val = serde_json::to_value(&manifest)?;
        out_val["placement_kind"] = serde_json::Value::String("zero_widen_identity".into());
        write_json_atomic(out_json, &out_val)?;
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
    let base_guard_rows = lookup_rows(&sc_mats, &spec.guard_activations, &["guard_activations".into()]);
    let prot_rows = lookup_rows(&sc_mats, &spec.protected_subspace_rows, &["protected_subspace_rows".into(), "geometry.vocab_top_k_eigvecs".into()]);
    let raw_norm: Vec<f64> = if !spec.norm_weight.is_empty() {
        spec.norm_weight.clone()
    } else {
        sc_mats.as_ref().and_then(|m| m.get("geometry.norm_weight")).and_then(|r| r.first().cloned()).unwrap_or_default()
    };

    let d = {
        let primary = raw_norm
            .len()
            .max(top_pos.first().map_or(0, Vec::len))
            .max(
                obligations
                    .iter()
                    .find_map(|o| o.positive_activations.first().map(Vec::len))
                    .unwrap_or(0),
            )
            .max(spec.target_readout_vector.len())
            .max(spec.vocab_patches.first().map_or(0, |vp| vp.embed_row.len()));
        if primary > 0 {
            primary
        } else {
            spec.promote_unembed
                .as_ref()
                .map_or(0, Vec::len)
                .max(
                    obligations
                        .iter()
                        .find_map(|o| {
                            if !o.target_readout_vector.is_empty() {
                                Some(o.target_readout_vector.len())
                            } else {
                                o.promote_unembed.as_ref().map(Vec::len)
                            }
                        })
                        .unwrap_or(0),
                )
                .max(
                    spec.sibling_pairs
                        .iter()
                        .find_map(|p| p.pre_divergence_pos_row.as_ref().map(Vec::len))
                        .unwrap_or(0),
                )
        }
    };
    if d == 0 {
        bail!("cannot infer `hidden_dim` from category_v2 compile input");
    }
    if !spec.sibling_cov_gamma.is_finite() {
        return Err(V2CompilerError::NonFiniteValue {
            context: "compile_category_v2_bundle(sibling_cov_gamma)",
        }
        .into());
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

    let mut compiled = Vec::with_capacity(obligations.len());
    let mut exact_zero_all = true;
    for (ord, ob) in obligations.iter().enumerate() {
        let l = ob.layer_idx;
        let ob_pairs: Vec<SiblingPairObservation> = spec
            .sibling_pairs
            .iter()
            .filter(|p| p.layer_idx.is_none_or(|pl| pl == l))
            .cloned()
            .collect();
        if !spec.sibling_pairs.is_empty() && ob_pairs.is_empty() {
            bail!(
                "sibling_pairs supplied ({} total), but 0 match obligation `{}` at layer_idx={l}",
                spec.sibling_pairs.len(),
                ob.obligation_id
            );
        }
        let mut seen_hp = None;
        for sp in &ob_pairs {
            if let Some(hp) = sp.hook_point {
                if let Some(prev) = seen_hp {
                    if prev != hp {
                        bail!(
                            "mixed sibling_pairs hook_point ({prev:?} vs {hp:?}) for obligation `{}` at layer_idx={l}",
                            ob.obligation_id
                        );
                    }
                } else {
                    seen_hp = Some(hp);
                }
            }
        }
        let ob_fit_pairs: Vec<SiblingPairObservation> = ob_pairs
            .iter()
            .filter(|p| p.split == SiblingObservationSplit::CalibrationFit)
            .cloned()
            .collect();
        if spec.sibling_cov_gamma > 0.0 && !ob_pairs.is_empty() && ob_fit_pairs.is_empty() {
            let _ = fit_weighted_sibling_midpoint_covariance(&ob_pairs, d, None, 1)?;
        }
        let mut ob_guard_rows = base_guard_rows.clone();
        for sp in ob_pairs
            .iter()
            .filter(|p| p.split == SiblingObservationSplit::DevGuard)
        {
            if let Some(ref r) = sp.pre_divergence_pos_row {
                ob_guard_rows.push(r.clone());
            }
        }
        let ob_guard_mat = (!ob_guard_rows.is_empty())
            .then(|| StateMatrix::from_rows("guard", &ob_guard_rows))
            .transpose()?;
        let pre_div = if spec.use_strict_pre_divergence_cursors {
            if !ob_pairs.is_empty() && ob_fit_pairs.is_empty() {
                return Err(V2CompilerError::InvalidConfig {
                    context: "compile_category_v2_bundle",
                    reason: format!(
                        "obligation `{}` received only DevGuard sibling_pairs (0 CalibrationFit pairs) under use_strict_pre_divergence_cursors",
                        ob.obligation_id
                    ),
                }
                .into());
            }
            if !ob_fit_pairs.is_empty() || ob.positive_activations.is_empty() {
                Some(extract_strict_pre_divergence_cursors(&ob_fit_pairs, d)?)
            } else {
                None
            }
        } else {
            None
        };

        let pos_r = if !ob.positive_activations.is_empty() {
            ob.positive_activations.clone()
        } else if let Some((ref pc, _)) = pre_div {
            (0..pc.nrows()).map(|i| pc.row(i).to_vec()).collect()
        } else if !top_pos.is_empty() {
            top_pos.clone()
        } else if let Some(r) = sc_mats.as_ref().and_then(|m| m.get(&format!("activations.{l}"))) {
            r.clone()
        } else {
            bail!("obligation `{}` lacks positive activations", ob.obligation_id);
        };
        let fit_mat = StateMatrix::from_rows("fit", &pos_r)?;
        let p0_r = if !ob.pos0_activations.is_empty() { ob.pos0_activations.clone() } else { top_pos0.clone() };
        let bg_r = if !ob.background_activations.is_empty() {
            ob.background_activations.clone()
        } else {
            top_bg.clone()
        };
        let mut off_r = Vec::new();
        let mut extra_off_r = Vec::new();
        if spec.pos0_is_off_state {
            off_r.extend(p0_r.iter().cloned());
        }
        if !ob.negative_activations.is_empty() {
            off_r.extend(ob.negative_activations.iter().cloned());
        } else if let Some((_, ref nc)) = pre_div {
            off_r.extend((0..nc.nrows()).map(|i| nc.row(i).to_vec()));
        } else if !top_neg.is_empty() {
            off_r.extend(top_neg.iter().cloned());
        }
        off_r.extend(bg_r.iter().cloned());
        extra_off_r.extend(bg_r);
        if spec.pos0_is_off_state {
            extra_off_r.extend(p0_r.iter().cloned());
        }
        let pos0_opt_mat = (!spec.pos0_is_off_state && !p0_r.is_empty())
            .then(|| StateMatrix::from_rows("pos0", &p0_r))
            .transpose()?;
        let off_mat = (!off_r.is_empty()).then(|| StateMatrix::from_rows("off", &off_r)).transpose()?;
        let extra_off_mat = (!extra_off_r.is_empty())
            .then(|| StateMatrix::from_rows("extra_off", &extra_off_r))
            .transpose()?;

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
        let cond_dir = if spec.sibling_cov_gamma > 0.0 && !ob_fit_pairs.is_empty() {
            condition_readout_with_sibling_cov(&raw_dir, &ob_fit_pairs, q_prot.as_ref(), spec.sibling_cov_gamma, spec.sibling_max_nuisance_rank)?.0
        } else {
            raw_dir
        };
        let req_zero = ob.require_exact_bf16_zero.unwrap_or(dom_exact_zero);
        let ob_write_scale = if ob.write_scale > 0.0 {
            ob.write_scale
        } else {
            default_write_scale()
        };
        let (slot, audit) = compile_one_category_slot(
            &ob.obligation_id,
            ord,
            pos0_opt_mat.as_ref(),
            &fit_mat,
            off_mat.as_ref(),
            ob_guard_mat.as_ref(),
            &cond_dir,
            ob_write_scale,
            req_zero,
            q_prot.as_ref(),
        )?;
        if !req_zero || !audit.exact_zero_ok {
            exact_zero_all = false;
        }
        let on_cal = match pos0_opt_mat.as_ref() {
            Some(p0) => stack_state_matrices("cal_pos0_fit", p0, &fit_mat)?,
            None => fit_mat.clone(),
        };
        let fire = mean_firing_l2(&on_cal, &slot);
        compiled.push(CompiledObligationSlot {
            ob: ob.clone(),
            slot,
            cond_dir,
            on_cal,
            pos0_opt_mat,
            off_mat,
            extra_off_mat,
            guard_mat: ob_guard_mat,
            audit,
            req_zero,
            write_scale: ob_write_scale,
            fire,
        });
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
    let block_inter = if let Some((first_blk, _)) = blocks.values().next() {
        let m0 = first_blk.intermediate_size;
        for (blk, _) in blocks.values() {
            if blk.intermediate_size != m0 {
                bail!(
                    "inconsistent native_mlp_blocks intermediate_size ({} vs {m0})",
                    blk.intermediate_size
                );
            }
        }
        Some(m0)
    } else {
        None
    };
    if let (Some(exp_m), Some(blk_m)) = (spec.base_intermediate_size, block_inter) {
        if exp_m != blk_m {
            bail!("spec base_intermediate_size ({exp_m}) != native_mlp_blocks intermediate_size ({blk_m})");
        }
    }
    let base_inter = spec
        .base_intermediate_size
        .filter(|&m| m > 0)
        .or(block_inter.filter(|&m| m > 0))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "category_v2 compile requires explicit non-zero `base_intermediate_size` (or `native_mlp_blocks` witness)"
            )
        })?;
    let is_qwen3_vocab = model_family
        .as_deref()
        .and_then(|f| portia_core::ModelFamily::parse_flexible(f).ok())
        .is_some_and(|mf| mf.is_qwen3());

    let real_fire = compiled.iter().map(|c| c.fire).sum::<f64>() / (compiled.len().max(1) as f64);
    let audits: Vec<SlotPostBf16Audit> = compiled.iter().map(|c| c.audit.clone()).collect();
    let neg_rows_checked: usize = compiled
        .iter()
        .map(|c| c.off_mat.as_ref().map_or(0, StateMatrix::nrows))
        .sum();
    let bisim_opt = (!compiled.is_empty() && compiled.iter().all(|c| c.off_mat.is_some()))
        .then(|| build_bisimulation_receipt(d, &audits, neg_rows_checked));
    let bisim_ok = bisim_opt.as_ref().map_or_else(
        || {
            compiled
                .iter()
                .all(|c| c.audit.min_pos_gate_bf16 >= 0.5 && c.audit.min_pos_chordal_cos_bf16 >= 0.5)
        },
        WireBisimulationReceipt::bisimulation_holds,
    );

    let (mut sham_out_opt, mut lp_out_opt, mut ab_outs) = (None, None, Vec::new());
    let mut native_layer_slots: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut ob_native_slot_idx: Vec<Option<usize>> = vec![None; compiled.len()];

    let (manifest, widened_emitted, native_emitted) = if is_native {
        let mut by_l: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, c) in compiled.iter().enumerate() {
            by_l.entry(c.ob.layer_idx).or_default().push(i);
        }
        let (mut wire_reps, mut sham_reps, mut sham_rcpts, mut certs) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut total_rep = 0usize;
        for (l, idxs) in &by_l {
            let (blk, max_dl2) = blocks
                .get(l)
                .ok_or_else(|| anyhow::anyhow!("missing native_mlp_blocks for layer {l}"))?;
            let mut cal_r = Vec::new();
            let mut guard_r = Vec::new();
            for &i in idxs {
                cal_r.extend(
                    (0..compiled[i].on_cal.nrows()).map(|r| compiled[i].on_cal.row(r).to_vec()),
                );
                if let Some(ref o) = compiled[i].off_mat {
                    cal_r.extend((0..o.nrows()).map(|r| o.row(r).to_vec()));
                }
                if let Some(ref gm) = compiled[i].guard_mat {
                    guard_r.extend((0..gm.nrows()).map(|r| gm.row(r).to_vec()));
                }
            }
            let k = idxs.len();
            let explicit_slots: Vec<Option<usize>> = idxs
                .iter()
                .map(|&i| compiled[i].ob.explicit_native_slot_index)
                .collect();
            let cal_mat = StateMatrix::from_rows("cal", &cal_r)?;
            let (s_idxs, mut cert) =
                resolve_exact_native_slot_ablation(blk, &cal_mat, &explicit_slots, *max_dl2)?;
            if !cert.feasible_for_native_replace {
                bail!(
                    "native slot ablation infeasible at layer {l} on slots {s_idxs:?} (joint_delta_l2={:.4} > max_allowed={max_dl2:.4})",
                    cert.joint_ablation_max_delta_l2
                );
            }
            if !guard_r.is_empty() {
                let guard_mat = StateMatrix::from_rows("native_guard", &guard_r)?;
                let locked_slots: Vec<Option<usize>> =
                    s_idxs.iter().copied().map(Some).collect();
                let (_, guard_cert) =
                    resolve_exact_native_slot_ablation(blk, &guard_mat, &locked_slots, *max_dl2)?;
                if !guard_cert.feasible_for_native_replace
                    || !guard_cert.joint_ablation_max_delta_l2.is_finite()
                    || guard_cert
                        .per_slot_max_write_l2
                        .iter()
                        .any(|&w| !w.is_finite() || w > *max_dl2)
                {
                    bail!(
                        "held-out guard native slot ablation infeasible at layer {l} on slots {s_idxs:?} (guard_joint_delta_l2={:.4} > max_allowed={max_dl2:.4})",
                        guard_cert.joint_ablation_max_delta_l2
                    );
                }
                cert.joint_ablation_max_delta_l2 = cert
                    .joint_ablation_max_delta_l2
                    .max(guard_cert.joint_ablation_max_delta_l2);
                for (dst, &gw) in cert
                    .per_slot_max_write_l2
                    .iter_mut()
                    .zip(&guard_cert.per_slot_max_write_l2)
                {
                    *dst = dst.max(gw);
                }
            }
            native_layer_slots.insert(*l, s_idxs.clone());
            certs.push(cert);
            let (mut bg, mut bu, mut bd, mut dg, mut du, mut dd) = (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            );
            let (mut g_f, mut u_f, mut d_f) =
                (vec![0.0_f32; k * d], vec![0.0_f32; k * d], vec![0.0_f32; d * k]);
            for (sp, (&sj, &ci)) in s_idxs.iter().zip(idxs).enumerate() {
                ob_native_slot_idx[ci] = Some(sj);
                let s = &compiled[ci].slot;
                let (b_g, b_u, b_d) = (
                    blk.w_gate.row(sj).to_vec(),
                    blk.w_up.row(sj).to_vec(),
                    blk.w_down_cols.row(sj).to_vec(),
                );
                let d_g: Vec<f64> = s.w_gate.iter().zip(&b_g).map(|(w, w0)| w.to_f64() - w0).collect();
                let d_u: Vec<f64> = s.w_up.iter().zip(&b_u).map(|(w, w0)| w.to_f64() - w0).collect();
                let d_d: Vec<f64> = s.w_down.iter().zip(&b_d).map(|(w, w0)| w.to_f64() - w0).collect();
                for c in 0..d {
                    g_f[sp * d + c] = s.w_gate[c].to_f32();
                    u_f[sp * d + c] = s.w_up[c].to_f32();
                    d_f[c * k + sp] = s.w_down[c].to_f32();
                }
                bg.push(b_g);
                bu.push(b_u);
                bd.push(b_d);
                dg.push(d_g);
                du.push(d_u);
                dd.push(d_d);
            }
            if spec.emit_sham_c1_out.is_some() {
                let (ss, sr) = compile_native_slot_sham_replace_spec(
                    *l,
                    &s_idxs,
                    &bg,
                    &bu,
                    &bd,
                    &dg,
                    &du,
                    &dd,
                    d,
                    q_prot.as_ref(),
                    spec.control_seed,
                )?;
                sham_reps.push(WireNativeMlpReplaceSpecJson::from(&ss));
                sham_rcpts.push(sr);
            }
            wire_reps.push(WireNativeMlpReplaceSpecJson {
                layer_index: *l,
                slot_indices: s_idxs,
                gate_rows: g_f,
                up_rows: u_f,
                down_cols: d_f,
            });
            total_rep += k;
        }
        let m = WireCartridgeManifestJson {
            header: model_family.as_ref().map(|fam| WireCartridgeHeader {
                model_family: fam.clone(),
                checkpoint_revision: spec.checkpoint_revision.clone(),
                capture_sha256: sc_rcpt.as_ref().map(|r| r.logical_capture_sha256.clone()),
            }),
            model_id: model_family.clone(),
            checkpoint_compatibility: plan.topology.as_ref().map(|t| t.compatibility.clone()),
            base_intermediate_size: base_inter,
            widened_slots: 0,
            vocab_patches: spec.vocab_patches.clone(),
            bisimulation_receipt: bisim_opt.clone(),
            ..Default::default()
        };
        let mut doc = serde_json::to_value(&m)?;
        doc["native_slot_replacements"] = serde_json::to_value(&wire_reps)?;
        doc["native_slot_ablation_certificates"] = serde_json::to_value(&certs)?;
        write_json_atomic(out_json, &doc)?;
        if let Some(ref so) = spec.emit_sham_c1_out {
            let mut sham_m = m.clone();
            sham_m.bisimulation_receipt = None;
            if !spec.vocab_patches.is_empty() {
                let (sham_vp, vp_rcpt) = compile_vocab_patches_sham_c1(
                    &spec.vocab_patches,
                    &spec.base_vocab_rows,
                    &spec.base_unembed_rows,
                    is_qwen3_vocab,
                    q_prot.as_ref(),
                    spec.control_seed,
                )?;
                sham_m.vocab_patches = sham_vp;
                sham_rcpts.push(vp_rcpt);
            }
            let mut sd = serde_json::to_value(&sham_m)?;
            sd["native_slot_replacements"] = serde_json::to_value(&sham_reps)?;
            sd["sham_c1_receipts"] = serde_json::to_value(&sham_rcpts)?;
            write_json_atomic(so, &sd)?;
            sham_out_opt = Some(so.clone());
        }
        if let Some(ref abd) = spec.emit_slot_ablations_dir {
            let mut ord = 0usize;
            for (rep_idx, rep) in wire_reps.iter().enumerate() {
                let (blk, _) = &blocks[&rep.layer_index];
                let k = rep.slot_indices.len();
                for (k_idx, &sj) in rep.slot_indices.iter().enumerate() {
                    let mut ab_reps = wire_reps.clone();
                    let target_rep = &mut ab_reps[rep_idx];
                    for c in 0..d {
                        target_rep.gate_rows[k_idx * d + c] = blk.w_gate.row(sj)[c] as f32;
                        target_rep.up_rows[k_idx * d + c] = blk.w_up.row(sj)[c] as f32;
                        target_rep.down_cols[c * k + k_idx] = blk.w_down_cols.row(sj)[c] as f32;
                    }
                    let p = abd.join(format!("slot_ablation_{ord}.json"));
                    let mut ab_m = m.clone();
                    ab_m.bisimulation_receipt = None;
                    let mut ad = serde_json::to_value(&ab_m)?;
                    ad["native_slot_replacements"] = serde_json::to_value(&ab_reps)?;
                    write_json_atomic(&p, &ad)?;
                    ab_outs.push(p);
                    ord += 1;
                }
            }
        }
        (m, 0, total_rep)
    } else {
        let ws = match &plan.placement {
            CircuitPlacementKind::StaticHfSafetensors {
                static_mode: StaticPlacementMode::WidenedMlp { widened_slots },
            } => *widened_slots,
            _ => spec.widened_slots.unwrap_or_else(|| compiled.len().max(1)),
        };
        let (mut perm_st, mut banks, mut next_by_l) =
            (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
        for c in &compiled {
            let rel = {
                let e = next_by_l.entry(c.ob.layer_idx).or_insert(0usize);
                let v = *e;
                *e += 1;
                v
            };
            if rel >= ws {
                bail!(
                    "widened slot capacity {ws} exhausted at layer {}",
                    c.ob.layer_idx
                );
            }
            let mut sb = c.slot.clone();
            sb.slot_offset = rel;
            let entry = WireSlotEntryJson::from_contiguous_slots(&[sb], base_inter)?;
            let lk = LayerIndex::new(c.ob.layer_idx);
            match c
                .ob
                .mount
                .as_ref()
                .map_or(MountPolicy::PermanentStatic, MountTarget::policy)
            {
                MountPolicy::PermanentStatic => {
                    perm_st.entry(lk).or_insert_with(Vec::new).push(entry)
                }
                MountPolicy::DynamicBank(b) => {
                    if matches!(plan.placement, CircuitPlacementKind::StaticHfSafetensors { .. }) {
                        bail!(
                            "{}",
                            V2CompilerError::UnsupportedTopologyOrgan {
                                organ: c.ob.obligation_id.clone(),
                                model_family: model_family
                                    .clone()
                                    .unwrap_or_else(|| "static_hf_safetensors".into()),
                                reason: "StaticHfSafetensors forbids dynamic bank mounts".into(),
                            }
                        );
                    }
                    banks
                        .entry(WireBankKey(b))
                        .or_insert_with(BTreeMap::new)
                        .entry(lk)
                        .or_insert_with(Vec::new)
                        .push(entry);
                }
            }
        }
        let m = WireCartridgeManifestJson {
            header: model_family.as_ref().map(|fam| WireCartridgeHeader {
                model_family: fam.clone(),
                checkpoint_revision: spec.checkpoint_revision.clone(),
                capture_sha256: sc_rcpt.as_ref().map(|r| r.logical_capture_sha256.clone()),
            }),
            model_id: model_family.clone(),
            checkpoint_compatibility: plan.topology.as_ref().map(|t| t.compatibility.clone()),
            base_intermediate_size: base_inter,
            widened_slots: ws,
            banks,
            permanent_static: perm_st,
            vocab_patches: spec.vocab_patches.clone(),
            bisimulation_receipt: bisim_opt,
            ..Default::default()
        };
        m.verify_compiled_circuit_integrity()?;
        write_json_atomic(out_json, &serde_json::to_value(&m)?)?;
        if let Some(ref so) = spec.emit_sham_c1_out {
            let mut slot_only_m = m.clone();
            slot_only_m.vocab_patches.clear();
            slot_only_m.bisimulation_receipt = None;
            let mut sham_rcpts = Vec::new();
            let mut sham_m = if ws > 0 && (!slot_only_m.permanent_static.is_empty() || !slot_only_m.banks.is_empty()) {
                let (sm, _, sr) = compile_placement_matched_sham_c1(
                    &ShamC1PlacementSpec::WidenedSwiglu {
                        active_manifest: Box::new(slot_only_m),
                    },
                    q_prot.as_ref(),
                    spec.control_seed,
                )?;
                sham_rcpts.push(sr);
                sm.context("missing sham manifest")?
            } else {
                slot_only_m
            };
            if !spec.vocab_patches.is_empty() {
                let (sham_vp, vp_rcpt) = compile_vocab_patches_sham_c1(
                    &spec.vocab_patches,
                    &spec.base_vocab_rows,
                    &spec.base_unembed_rows,
                    is_qwen3_vocab,
                    q_prot.as_ref(),
                    spec.control_seed,
                )?;
                sham_m.vocab_patches = sham_vp;
                sham_rcpts.push(vp_rcpt);
            }
            sham_m.verify_compiled_circuit_integrity()?;
            let combined_rcpt = ShamC1ControlReceipt {
                seed: spec.control_seed,
                placement_kind: if sham_rcpts.len() == 1 {
                    sham_rcpts[0].placement_kind.clone()
                } else {
                    "widened_swiglu_and_vocab".to_string()
                },
                target_frobenius_norm: sham_rcpts
                    .iter()
                    .map(|r| r.target_frobenius_norm.powi(2))
                    .sum::<f64>()
                    .sqrt(),
                emitted_frobenius_norm: sham_rcpts
                    .iter()
                    .map(|r| r.emitted_frobenius_norm.powi(2))
                    .sum::<f64>()
                    .sqrt(),
                max_cosine_with_active: sham_rcpts
                    .iter()
                    .map(|r| r.max_cosine_with_active)
                    .fold(0.0, f64::max),
                protected_subspace_leak_l2: sham_rcpts
                    .iter()
                    .map(|r| r.protected_subspace_leak_l2.powi(2))
                    .sum::<f64>()
                    .sqrt(),
            };
            let mut sd = serde_json::to_value(&sham_m)?;
            sd["sham_c1_receipt"] = serde_json::to_value(&combined_rcpt)?;
            sd["sham_c1_receipts"] = serde_json::to_value(&sham_rcpts)?;
            write_json_atomic(so, &sd)?;
            sham_out_opt = Some(so.clone());
        }
        if let Some(ref abd) = spec.emit_slot_ablations_dir {
            for ord in 0..compiled.len() {
                let ab_m = ablate_manifest_slot(&m, ord)?;
                let p = abd.join(format!("slot_ablation_{ord}.json"));
                write_json_atomic(&p, &serde_json::to_value(&ab_m)?)?;
                ab_outs.push(p);
            }
        }
        (m, ws, 0)
    };

    if let Some(ref lpo) = spec.emit_label_permuted_out {
        match std::fs::remove_file(lpo) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(e).with_context(|| {
                    format!(
                        "failed clearing prior label_permuted output {}",
                        lpo.display()
                    )
                });
            }
        }
        let base_groups: Vec<TwinFamilyFitGroup> = spec
            .twin_family_groups
            .iter()
            .filter(|g| stratum_filter.is_none_or(|sf| g.stratum_key == sf))
            .cloned()
            .collect();
        let mut perm_slots: Vec<Option<CompiledSlotBf16>> = Vec::with_capacity(compiled.len());
        let mut lp_rcpts: Vec<LabelPermutedControlReceipt> = Vec::with_capacity(compiled.len());
        for (ord, c) in compiled.iter().enumerate() {
            let ob_groups: Vec<TwinFamilyFitGroup> = if let Some(ref ob_s) = c.ob.stratum {
                let scoped: Vec<TwinFamilyFitGroup> = base_groups
                    .iter()
                    .filter(|g| &g.stratum_key == ob_s)
                    .cloned()
                    .collect();
                if scoped.len() >= 2 {
                    scoped
                } else {
                    base_groups.clone()
                }
            } else {
                base_groups.clone()
            };
            let ob_seed = if ord == 0 {
                spec.control_seed
            } else {
                spec.control_seed ^ (ord as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            };
            let native_slot_base = if is_native {
                let sj = ob_native_slot_idx[ord].ok_or_else(|| {
                    anyhow::anyhow!("missing selected native slot index for obligation {ord}")
                })?;
                let (blk, _) = blocks.get(&c.ob.layer_idx).ok_or_else(|| {
                    anyhow::anyhow!("missing native_mlp_blocks for layer {}", c.ob.layer_idx)
                })?;
                Some((
                    blk.w_gate.row(sj),
                    blk.w_up.row(sj),
                    blk.w_down_cols.row(sj),
                ))
            } else {
                None
            };
            let ob_real_frob = slot_delta_frob(&c.slot, native_slot_base);
            let (ps_opt, rcpt) = compile_label_permuted_control_with_context(
                &ob_groups,
                d,
                ob_seed,
                c.pos0_opt_mat.as_ref(),
                c.extra_off_mat.as_ref(),
                c.guard_mat.as_ref(),
                &c.cond_dir,
                c.write_scale,
                c.req_zero,
                q_prot.as_ref(),
                native_slot_base,
                ob_real_frob,
                c.fire.max(real_fire * 1e-6),
            )?;
            perm_slots.push(ps_opt);
            lp_rcpts.push(rcpt);
        }

        let non_deployable_count = perm_slots
            .iter()
            .zip(&lp_rcpts)
            .filter(|(ps_opt, rcpt)| {
                ps_opt.is_none() || rcpt.validity != LabelPermutedValidity::ActiveValidControl
            })
            .count();

        if perm_slots.is_empty() || non_deployable_count > 0 {
            let rcpt_path = infeasible_control_receipt_path(lpo);
            let infeasible_count = perm_slots.iter().filter(|s| s.is_none()).count();
            let infeasible_doc = serde_json::json!({
                "schema_version": CIRCUIT_PLAN_V2_SCHEMA_VERSION,
                "status": "infeasible_label_permuted_control",
                "deployable_manifest": false,
                "requested_out_json": lpo,
                "obligations_total": compiled.len(),
                "obligations_infeasible": infeasible_count,
                "obligations_non_deployable": non_deployable_count,
                "label_permuted_receipt": lp_rcpts.first(),
                "label_permuted_receipts": lp_rcpts,
            });
            write_json_atomic(&rcpt_path, &infeasible_doc)?;
            lp_out_opt = None;
        } else {
            let stale_rcpt = infeasible_control_receipt_path(lpo);
            let _ = std::fs::remove_file(&stale_rcpt);
            let resolved_perm: Vec<CompiledSlotBf16> = perm_slots
                .into_iter()
                .map(|s| s.expect("verified Some"))
                .collect();
            let sham_or_empty_vp = if !spec.vocab_patches.is_empty() && !spec.base_vocab_rows.is_empty() {
                compile_vocab_patches_sham_c1(
                    &spec.vocab_patches,
                    &spec.base_vocab_rows,
                    &spec.base_unembed_rows,
                    is_qwen3_vocab,
                    q_prot.as_ref(),
                    spec.control_seed ^ 0x4C50_564F_4341_4201,
                )?
                .0
            } else {
                Vec::new()
            };
            let mut pm = WireCartridgeManifestJson {
                header: manifest.header.clone(),
                model_id: manifest.model_id.clone(),
                checkpoint_compatibility: manifest.checkpoint_compatibility.clone(),
                base_intermediate_size: manifest.base_intermediate_size,
                widened_slots: manifest.widened_slots,
                vocab_patches: sham_or_empty_vp,
                ..Default::default()
            };
            let mut lpd = if is_native {
                let mut by_l: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
                for (i, c) in compiled.iter().enumerate() {
                    by_l.entry(c.ob.layer_idx).or_default().push(i);
                }
                let mut lp_reps = Vec::with_capacity(by_l.len());
                for (l, idxs) in &by_l {
                    let s_idxs = native_layer_slots
                        .get(l)
                        .cloned()
                        .unwrap_or_else(|| (0..idxs.len()).collect());
                    let k = idxs.len();
                    let (mut g_f, mut u_f, mut d_f) =
                        (vec![0.0_f32; k * d], vec![0.0_f32; k * d], vec![0.0_f32; d * k]);
                    for (sp, &ci) in idxs.iter().enumerate() {
                        let ps = &resolved_perm[ci];
                        for c_idx in 0..d {
                            g_f[sp * d + c_idx] = ps.w_gate[c_idx].to_f32();
                            u_f[sp * d + c_idx] = ps.w_up[c_idx].to_f32();
                            d_f[c_idx * k + sp] = ps.w_down[c_idx].to_f32();
                        }
                    }
                    lp_reps.push(WireNativeMlpReplaceSpecJson {
                        layer_index: *l,
                        slot_indices: s_idxs,
                        gate_rows: g_f,
                        up_rows: u_f,
                        down_cols: d_f,
                    });
                }
                let mut doc = serde_json::to_value(&pm)?;
                doc["native_slot_replacements"] = serde_json::to_value(&lp_reps)?;
                doc
            } else {
                let mut next_by_l = BTreeMap::new();
                for (ci, c) in compiled.iter().enumerate() {
                    let rel = {
                        let e = next_by_l.entry(c.ob.layer_idx).or_insert(0usize);
                        let v = *e;
                        *e += 1;
                        v
                    };
                    let mut ps = resolved_perm[ci].clone();
                    ps.slot_offset = rel;
                    let entry = WireSlotEntryJson::from_contiguous_slots(&[ps], base_inter)?;
                    let lk = LayerIndex::new(c.ob.layer_idx);
                    match c
                        .ob
                        .mount
                        .as_ref()
                        .map_or(MountPolicy::PermanentStatic, MountTarget::policy)
                    {
                        MountPolicy::PermanentStatic => {
                            pm.permanent_static.entry(lk).or_default().push(entry)
                        }
                        MountPolicy::DynamicBank(b) => pm
                            .banks
                            .entry(WireBankKey(b))
                            .or_default()
                            .entry(lk)
                            .or_default()
                            .push(entry),
                    }
                }
                pm.verify_schema_integrity()?;
                serde_json::to_value(&pm)?
            };
            lpd["label_permuted_receipt"] = serde_json::to_value(&lp_rcpts[0])?;
            lpd["label_permuted_receipts"] = serde_json::to_value(&lp_rcpts)?;
            write_json_atomic(lpo, &lpd)?;
            lp_out_opt = Some(lpo.clone());
        }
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
