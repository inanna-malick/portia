//! Input/output specifications, sidecar binding, and top-level geometry hydration for
//! `portia-circuit-plan-v2` (`cartridge_compile::category_v2::spec`).

use crate::cartridge_compile::MountTarget;
use crate::concolic::label_permuted::TwinFamilyFitGroup;
use crate::discovery::sibling_cov::SiblingPairObservation;
use crate::error::V2CompilerError;
use crate::ir::lowered_plan::{
    bind_and_verify_activation_sidecar, CircuitDomainSpec, CircuitPlacementKind,
    LoweredCircuitPlan, PlanTopologyWitness, SidecarBindingReceipt, SidecarRowMatrices,
    CIRCUIT_PLAN_V2_SCHEMA_VERSION,
};
use crate::ir::{CaptureStageSpec, Circuit, HostSpan, Organ};
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{effective_rmsnorm_scale, StateMatrix};
use crate::wire::{WireCartridgeManifestJson, WireVocabChannelPatchJson};
use anyhow::{bail, Context, Result};
use portia_core::{MountPolicy, RmsNormWeightConvention};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

pub(super) const fn default_write_scale() -> f64 {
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

/// Summary receipt returned by [`super::compile_category_v2_bundle`].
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
    pub paired_lookalike_activations: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub target_readout_vector: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub promote_unembed: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suppress_unembed: Option<Vec<f64>>,
    #[serde(default = "default_write_scale")]
    pub write_scale: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unnormalized_residual_norm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_positive_gate_margin: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pair_midpoint_gate_deflation: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pair_midpoint_nullspace_rank: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub require_exact_bf16_zero: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub explicit_native_slot_index: Option<usize>,
}

impl Default for CategorySlotObligationSpec {
    fn default() -> Self {
        Self {
            obligation_id: String::new(),
            layer_idx: 0,
            mount: None,
            stratum: None,
            pos0_activations: Vec::new(),
            positive_activations: Vec::new(),
            negative_activations: Vec::new(),
            background_activations: Vec::new(),
            paired_lookalike_activations: Vec::new(),
            target_readout_vector: Vec::new(),
            promote_unembed: None,
            suppress_unembed: None,
            write_scale: default_write_scale(),
            unnormalized_residual_norm: None,
            min_positive_gate_margin: None,
            pair_midpoint_gate_deflation: None,
            pair_midpoint_nullspace_rank: None,
            require_exact_bf16_zero: None,
            explicit_native_slot_index: None,
        }
    }
}

/// Typed `portia-circuit-plan-v2` compilation specification consumed by [`super::compile_category_v2_bundle`].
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unnormalized_residual_norm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_positive_gate_margin: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pair_midpoint_gate_deflation: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pair_midpoint_nullspace_rank: Option<usize>,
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
            schema_version: self.schema_version.clone().ok_or_else(|| {
                V2CompilerError::InvalidConfig {
                    context: CTX,
                    reason: "missing `schema_version` or `lowered_circuit_plan_v2`".into(),
                }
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

pub(super) fn lookup_rows(
    sc: &Option<SidecarRowMatrices>,
    inl: &[Vec<f64>],
    keys: &[String],
) -> Vec<Vec<f64>> {
    if !inl.is_empty() {
        return inl.to_vec();
    }
    sc.as_ref()
        .and_then(|m| keys.iter().find_map(|k| m.get(k).cloned()))
        .unwrap_or_default()
}

pub(super) fn collect_rot_obs(
    c: &Circuit,
    span: &HostSpan,
    out: &mut Vec<CategorySlotObligationSpec>,
) {
    match c {
        Circuit::Wire(leaf) => {
            if let Organ::ResidualRotation {
                layer,
                target_dir,
                angle,
            } = leaf.organ()
            {
                out.push(CategorySlotObligationSpec {
                    obligation_id: format!("circuit_rot_l{}_{}", layer.get(), out.len()),
                    layer_idx: layer.get(),
                    mount: Some(MountTarget::resolved(span.mount)),
                    target_readout_vector: target_dir.clone(),
                    write_scale: angle.radians().abs().max(0.05),
                    ..Default::default()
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

pub(super) fn write_json_atomic(path: &Path, val: &serde_json::Value) -> Result<()> {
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

pub(super) fn bind_sidecar_if_present(
    input_json: &Path,
    spec: &CategoryV2CompileInputSpec,
    plan: &LoweredCircuitPlan,
) -> Result<(Option<SidecarBindingReceipt>, Option<SidecarRowMatrices>)> {
    let Some(ref sc_rel) = spec.activations_safetensors else {
        return Ok((None, None));
    };
    if !spec.pos0_activations.is_empty()
        || !spec.positive_activations.is_empty()
        || !spec.negative_activations.is_empty()
        || !spec.background_activations.is_empty()
        || !spec.guard_activations.is_empty()
    {
        bail!("mixed inline activations and `activations_safetensors` sidecar are forbidden (R2-23)");
    }
    let sc_path = if sc_rel.is_relative() {
        input_json
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map_or_else(|| sc_rel.clone(), |d| d.join(sc_rel))
    } else {
        sc_rel.clone()
    };
    let pb = plan.sidecar_bindings.first();
    let (r, m) = bind_and_verify_activation_sidecar(
        &sc_path,
        spec.activations_safetensors_sha256
            .as_deref()
            .or_else(|| pb.map(|b| b.raw_safetensors_sha256.as_str())),
        spec.activations_logical_sha256
            .as_deref()
            .or_else(|| pb.map(|b| b.logical_capture_sha256.as_str())),
    )?;
    Ok((Some(r), Some(m)))
}

pub(super) fn resolve_filtered_obligations(
    spec: &CategoryV2CompileInputSpec,
    plan: &LoweredCircuitPlan,
    stratum_filter: Option<&str>,
) -> Result<Vec<CategorySlotObligationSpec>> {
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
            layer_idx: spec
                .target_layer
                .or_else(|| spec.native_mlp_blocks.first().map(|b| b.layer_idx))
                .unwrap_or(0),
            mount: Some(MountTarget::resolved(MountPolicy::PermanentStatic)),
            target_readout_vector: spec.target_readout_vector.clone(),
            promote_unembed: spec.promote_unembed.clone(),
            suppress_unembed: spec.suppress_unembed.clone(),
            write_scale: spec.write_scale,
            unnormalized_residual_norm: spec.unnormalized_residual_norm,
            min_positive_gate_margin: spec.min_positive_gate_margin,
            pair_midpoint_gate_deflation: spec.pair_midpoint_gate_deflation,
            pair_midpoint_nullspace_rank: spec.pair_midpoint_nullspace_rank,
            ..Default::default()
        }]
    };
    if let Some(sf) = stratum_filter {
        obligations.retain(|o| o.stratum.as_deref().is_none_or(|s| s == sf));
        if obligations.is_empty() {
            bail!("stratum_filter {sf:?} pruned all slot_obligations");
        }
    }
    Ok(obligations)
}

pub(super) struct HydratedTopLevelGeometry {
    pub hidden_dim: usize,
    pub convention: RmsNormWeightConvention,
    pub norm_scale: Option<Vec<f64>>,
    pub q_protected: Option<OrthonormalSubspace>,
    pub top_pos: Vec<Vec<f64>>,
    pub top_neg: Vec<Vec<f64>>,
    pub top_bg: Vec<Vec<f64>>,
    pub top_pos0: Vec<Vec<f64>>,
    pub base_guard_rows: Vec<Vec<f64>>,
}

pub(super) fn hydrate_top_level_geometry(
    spec: &CategoryV2CompileInputSpec,
    plan: &LoweredCircuitPlan,
    model_family: Option<&str>,
    allow_synthetic: bool,
    obligations: &[CategorySlotObligationSpec],
    sc_mats: &Option<SidecarRowMatrices>,
) -> Result<HydratedTopLevelGeometry> {
    let top_pos = lookup_rows(
        sc_mats,
        &spec.positive_activations,
        &["positive_activations".into(), "activations".into()],
    );
    let top_neg = lookup_rows(
        sc_mats,
        &spec.negative_activations,
        &["negative_activations".into()],
    );
    let top_bg = lookup_rows(
        sc_mats,
        &spec.background_activations,
        &["background_activations".into()],
    );
    let top_pos0 = lookup_rows(
        sc_mats,
        &spec.pos0_activations,
        &["pos0_activations".into()],
    );
    let base_guard_rows = lookup_rows(
        sc_mats,
        &spec.guard_activations,
        &["guard_activations".into()],
    );
    let prot_rows = lookup_rows(
        sc_mats,
        &spec.protected_subspace_rows,
        &[
            "protected_subspace_rows".into(),
            "geometry.vocab_top_k_eigvecs".into(),
        ],
    );
    let raw_norm: Vec<f64> = if !spec.norm_weight.is_empty() {
        spec.norm_weight.clone()
    } else {
        sc_mats
            .as_ref()
            .and_then(|m| m.get("geometry.norm_weight"))
            .and_then(|r| r.first().cloned())
            .unwrap_or_default()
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
            bail!(
                "rmsnorm_convention ({exp_c:?}) contradicts topology ({:?})",
                topo.rmsnorm_convention
            );
        }
    }
    let convention = spec
        .rmsnorm_convention
        .or_else(|| plan.topology.as_ref().map(|t| t.rmsnorm_convention))
        .unwrap_or_else(|| {
            model_family
                .and_then(|f| portia_core::ModelFamily::parse_flexible(f).ok())
                .map_or(RmsNormWeightConvention::OnePlusOffset, |mf| {
                    if mf.is_qwen3() {
                        RmsNormWeightConvention::DirectWeight
                    } else {
                        RmsNormWeightConvention::OnePlusOffset
                    }
                })
        });
    if raw_norm.is_empty() && !allow_synthetic {
        bail!("production category_v2 compile requires `norm_weight` unless allow_synthetic_fixture_targets=true");
    }
    let norm_scale =
        (!raw_norm.is_empty()).then(|| effective_rmsnorm_scale(convention, &raw_norm));
    let q_protected = if prot_rows.is_empty() {
        None
    } else {
        let pm = StateMatrix::from_rows("q_prot", &prot_rows)?;
        Some(OrthonormalSubspace::from_row_space_svd(
            "q_prot",
            &pm,
            1e-7,
            prot_rows.len().min(d.saturating_sub(2).max(1)),
        )?)
    };

    Ok(HydratedTopLevelGeometry {
        hidden_dim: d,
        convention,
        norm_scale,
        q_protected,
        top_pos,
        top_neg,
        top_bg,
        top_pos0,
        base_guard_rows,
    })
}
