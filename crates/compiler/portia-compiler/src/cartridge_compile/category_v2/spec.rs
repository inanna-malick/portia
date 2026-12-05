//! Input/output specifications, sidecar binding, and top-level geometry hydration for
//! `portia-circuit-plan-v2` (`cartridge_compile::category_v2::spec`).

use crate::cartridge_compile::MountTarget;
use crate::concolic::label_permuted::TwinFamilyFitGroup;
use crate::discovery::sibling_cov::{SiblingObservationSplit, SiblingPairObservation};
use crate::error::V2CompilerError;
use crate::ir::lowered_plan::{
    bind_and_verify_activation_sidecar, LoweredCircuitPlan, SidecarBindingReceipt,
    SidecarRowMatrices, CIRCUIT_PLAN_V2_SCHEMA_VERSION,
};
use crate::ir::{Circuit, HostSpan, Organ};
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{effective_rmsnorm_scale, StateMatrix};
use crate::wire::{HeadwindAudit, WireCartridgeManifestJson, WireVocabChannelPatchJson};
use anyhow::{bail, Context, Result};
use portia_core::{MountPolicy, RmsNormWeightConvention};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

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

/// Authored destination and diagnostic document. Only the common publisher performs file I/O.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct NativeControlArtifact {
    pub path: PathBuf,
    pub document: serde_json::Value,
    /// Mutually exclusive deployable label control or infeasibility receipt.
    pub superseded_path: Option<PathBuf>,
}

impl NativeControlArtifact {
    pub(super) fn new(path: impl Into<PathBuf>, document: serde_json::Value) -> Self {
        Self { path: path.into(), document, superseded_path: None }
    }
}

/// In-memory native coefficients, held-out measurements and requested control artifacts.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct NativeRealization {
    /// Outcomes under raw and scaffolded calibration prompts, grouped by obligation and domain.
    pub scaffold_guard_outcomes: super::StanceGuardSummary,
    pub schema_version: String,
    pub model_family: Option<String>,
    pub placement_kind: String,
    pub widened_slots: usize,
    pub native_replaced_slots: usize,
    /// Additional positive measurements. These keys never contain executable fields.
    pub annotations: serde_json::Map<String, serde_json::Value>,
    pub controls: Vec<NativeControlArtifact>,
    pub bisimulation_holds: bool,
    pub exact_bf16_zero_verified: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dev_neg_max_gate_bf16: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dev_neg_exact_zero_fraction: Option<f64>,
    pub manifest: WireCartridgeManifestJson,
    #[serde(skip)]
    pub(super) installed_sha256: Option<[u8; 32]>,
    pub(super) pending_headwinds: Vec<HeadwindAudit>,
    pub(crate) source_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) fit_knobs_sha256: Option<String>,
    pub realized_groups: std::collections::BTreeSet<usize>,
}

impl NativeRealization {
    /// Conditional headwinds carried into a staged join retain their original executable binding.
    pub fn headwind_sources(&self) -> impl Iterator<Item = &HeadwindAudit> {
        self.manifest.bisimulation_receipt.iter()
            .flat_map(|receipt| &receipt.headwind_audits)
            .chain(&self.pending_headwinds)
    }

    fn content_sha256(&self) -> Result<[u8; 32]> {
        let mut hash = Sha256::new();
        hash.update(b"portia.installed.native-realization.v1\0");
        serde_json::to_writer(&mut hash, self)?;
        Ok(hash.finalize().into())
    }

    /// Called only after the native producer has measured the installed source.
    pub(super) fn seal_installed(&mut self) -> Result<()> {
        self.installed_sha256 = Some(self.content_sha256()?);
        Ok(())
    }

    pub fn verify_installed(&self) -> Result<()> {
        let expected = self.installed_sha256.context("a native fixture cannot be published as a verified fit")?;
        anyhow::ensure!(expected == self.content_sha256()?, "native realization changed after installed measurement");
        Ok(())
    }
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

/// Physical statement being made by the measured steering axis. The gate and its
/// corrective writer may read different sites in the same token's forward pass.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidualContrastSite {
    PreMlpResidual,
    PostMlpResidual,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CorrectionTarget {
    GateOn,
    GateOff,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ScopedReadout {
    pub site: ResidualContrastSite,
    pub towards: CorrectionTarget,
}

/// Where this obligation obtains its paired gate observations. Explicit selection
/// prevents a multi-subcone fit from silently using unrelated global examples.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "snake_case")]
pub enum GateRowSource {
    #[default]
    Inherited,
    ScopedSidecar {
        sibling_rows: BTreeMap<String, usize>,
        readout: ScopedReadout,
    },
}

/// Per-slot compilation obligation inside [`CategoryV2CompileInputSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CategorySlotObligationSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contrastive_stance: Option<super::stance_capture::StanceCaptureInput>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub physical_capture: Option<super::physical::CategoryCircuitEvidence>,
    #[serde(skip)]
    pub protected_stance_rows: Vec<Vec<f64>>,
    #[serde(skip)]
    pub stance_raw_residuals: Vec<Vec<f64>>,
    #[serde(skip)]
    pub declared_target_dir: Vec<f64>,
    pub obligation_id: String,
    #[serde(default)]
    pub gate_rows: GateRowSource,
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
    #[serde(
        default,
        alias = "dev_guard_negative_activations",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub guard_negative_activations: Vec<Vec<f64>>,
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stock_pass_off_activations: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub universal_positive_w_up_carrier: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protect_stock_pass_stems: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub norm_gram_whiten_lambda: Option<f64>,
}

impl Default for CategorySlotObligationSpec {
    fn default() -> Self {
        Self {
            contrastive_stance: None,
            physical_capture: None,
            protected_stance_rows: Vec::new(),
            stance_raw_residuals: Vec::new(),
            declared_target_dir: Vec::new(),
            obligation_id: String::new(),
            gate_rows: GateRowSource::Inherited,
            layer_idx: 0,
            mount: None,
            stratum: None,
            pos0_activations: Vec::new(),
            positive_activations: Vec::new(),
            negative_activations: Vec::new(),
            background_activations: Vec::new(),
            guard_negative_activations: Vec::new(),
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
            stock_pass_off_activations: Vec::new(),
            universal_positive_w_up_carrier: None,
            protect_stock_pass_stems: None,
            norm_gram_whiten_lambda: None,
        }
    }
}

/// Category-v2 wire input. Compiler options have the same keys for both plan encodings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CategoryV2CompileInputSpec {
    #[serde(flatten)]
    pub options: CategoryCompileOptions,
    #[serde(flatten)]
    pub plan: PlanInput,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum PlanInput {
    Nested {
        lowered_circuit_plan_v2: LoweredCircuitPlan,
    },
    Inline(LoweredCircuitPlan),
}

impl PlanInput {
    pub fn lowered(&self) -> &LoweredCircuitPlan {
        match self {
            Self::Nested {
                lowered_circuit_plan_v2: plan,
            }
            | Self::Inline(plan) => plan,
        }
    }
}

impl<'de> Deserialize<'de> for PlanInput {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use crate::ir::{CaptureStageSpec, CircuitDomainSpec, CircuitPlacementKind, PlanTopologyWitness};
        use serde::de::Error;

        fn present<'de, T: Deserialize<'de>, D: serde::Deserializer<'de>>(input: D) -> Result<Option<T>, D::Error> {
            T::deserialize(input).map(Some)
        }

        #[derive(Deserialize, Default)]
        #[serde(default)]
        struct Fields {
            #[serde(deserialize_with = "present")]
            lowered_circuit_plan_v2: Option<LoweredCircuitPlan>,
            #[serde(deserialize_with = "present")]
            fitting: Option<Option<crate::cartridge_compile::gpu_fit::FitProgram>>,
            #[serde(deserialize_with = "present")]
            bank_routing: Option<Option<portia_arch::wire::deployment::BankRoutingPlan>>,
            #[serde(deserialize_with = "present")]
            schema_version: Option<String>,
            #[serde(deserialize_with = "present")]
            placement: Option<CircuitPlacementKind>,
            #[serde(deserialize_with = "present")]
            topology: Option<Option<PlanTopologyWitness>>,
            #[serde(deserialize_with = "present")]
            domain_spec: Option<CircuitDomainSpec>,
            #[serde(deserialize_with = "present")]
            circuit: Option<Option<crate::ir::handles::circuit_serde::RawCircuit<crate::ir::StagePlacement>>>,
            #[serde(deserialize_with = "present")]
            capture_stages: Option<Vec<CaptureStageSpec>>,
            #[serde(deserialize_with = "present")]
            sidecar_bindings: Option<Vec<SidecarBindingReceipt>>,
        }

        // A circuit and its capture-stage references share the same wire symbols.
        let fields = Fields::deserialize(deserializer)?;
        if let Some(lowered_circuit_plan_v2) = fields.lowered_circuit_plan_v2 {
            for (key, present) in [
                ("schema_version", fields.schema_version.is_some()),
                ("placement", fields.placement.is_some()),
                ("topology", fields.topology.is_some()),
                ("domain_spec", fields.domain_spec.is_some()),
                ("circuit", fields.circuit.is_some()),
                ("fitting", fields.fitting.is_some()),
                ("bank_routing", fields.bank_routing.is_some()),
                ("capture_stages", fields.capture_stages.is_some()),
                ("sidecar_bindings", fields.sidecar_bindings.is_some()),
            ] {
                if present {
                    return Err(D::Error::custom(format!("cannot set both `lowered_circuit_plan_v2` and top-level `{key}`")));
                }
            }
            Ok(Self::Nested { lowered_circuit_plan_v2 })
        } else {
            let mut circuit = fields.circuit.flatten().map(Into::into);
            let mut capture_stages = fields.capture_stages.unwrap_or_default();
            crate::ir::IrDocument::new().decode_parts(circuit.as_mut(), &mut capture_stages).map_err(D::Error::custom)?;
            Ok(Self::Inline(LoweredCircuitPlan {
                fitting: fields.fitting.flatten(),
                bank_routing: fields.bank_routing.flatten(),
                schema_version: fields.schema_version.ok_or_else(|| D::Error::missing_field("schema_version"))?,
                placement: fields.placement.ok_or_else(|| D::Error::missing_field("placement"))?,
                topology: fields.topology.flatten(),
                domain_spec: fields.domain_spec.ok_or_else(|| D::Error::missing_field("domain_spec"))?,
                circuit,
                capture_stages,
                sidecar_bindings: fields.sidecar_bindings.unwrap_or_default(),
            }))
        }
    }
}

fn deserialize_token_rows<'de, D: serde::Deserializer<'de>>(
    input: D,
) -> Result<BTreeMap<u32, Vec<f64>>, D::Error> {
    BTreeMap::<String, Vec<f64>>::deserialize(input)?
        .into_iter()
        .map(|(key, row)| {
            if key.trim() != key {
                return Err(serde::de::Error::custom(format!(
                    "invalid token ID: {key:?}"
                )));
            }
            let token = serde_json::from_str::<u32>(&key).map_err(serde::de::Error::custom)?;
            Ok((token, row))
        })
        .collect()
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CategoryCompileOptions {
    #[serde(default, skip_serializing_if = "crate::cartridge_compile::gpu_fit::FitEvidence::is_empty")]
    pub fit_evidence: crate::cartridge_compile::gpu_fit::FitEvidence,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placement_study: Option<crate::wire::placement::PlacementIntervention>,
    #[serde(default)]
    pub placement_measurements: Option<crate::wire::placement::PlacementMeasurements>,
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
    #[serde(
        default,
        alias = "dev_guard_negative_activations",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub guard_negative_activations: Vec<Vec<f64>>,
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
    #[serde(default, with = "crate::wire::layer::keyed_by_layer", skip_serializing_if = "BTreeMap::is_empty")]
    pub twin_family_groups_by_layer: portia_core::LayerMap<Vec<TwinFamilyFitGroup>>,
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
    /// Raw post-attention RMSNorm weights at measured host layers.
    #[serde(default, with = "crate::wire::layer::keyed_by_layer", skip_serializing_if = "BTreeMap::is_empty")]
    pub norm_weight_by_layer: portia_core::LayerMap<Vec<f64>>,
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
    pub stock_pass_off_activations: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub universal_positive_w_up_carrier: Option<bool>,
    #[serde(default)]
    pub protect_stock_pass_stems: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub norm_gram_whiten_lambda: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slot_obligations: Vec<CategorySlotObligationSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub native_mlp_blocks: Vec<CategoryNativeMlpBlockSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vocab_patches: Vec<WireVocabChannelPatchJson>,
    #[serde(
        default,
        deserialize_with = "deserialize_token_rows",
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    pub base_vocab_rows: BTreeMap<u32, Vec<f64>>,
    #[serde(
        default,
        deserialize_with = "deserialize_token_rows",
        skip_serializing_if = "BTreeMap::is_empty"
    )]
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

impl CategoryCompileOptions {
    /// Physical register budget used by both the probe scheduler and category compiler.
    pub fn placement_capacity(&self, placement:&crate::ir::CircuitPlacementKind)->anyhow::Result<usize>{
        use crate::ir::{CircuitPlacementKind,StaticPlacementMode};
        match placement {
            CircuitPlacementKind::StaticHfSafetensors { static_mode: StaticPlacementMode::WidenedMlp { widened_slots } | StaticPlacementMode::ZeroWidenIdentity { widened_slots } } => Ok(*widened_slots),
            CircuitPlacementKind::StaticHfSafetensors { static_mode: StaticPlacementMode::NativeSlotReplace | StaticPlacementMode::ProjectedDenseAndVocab } => Ok(0),
            CircuitPlacementKind::FixedTensorExecutor{..}|CircuitPlacementKind::DynamicRuntimeSpan => self.widened_slots.ok_or_else(||anyhow::anyhow!("a measured placement needs the declared physical slot capacity")),
        }
    }
    pub(super) fn twin_groups_at(&self, layer: usize) -> &[TwinFamilyFitGroup] {
        self.twin_family_groups_by_layer.get(&portia_core::LayerIndex::new(layer)).unwrap_or(&self.twin_family_groups)
    }
}

pub(super) fn lookup_rows(
    sc: Option<&SidecarRowMatrices>,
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
) -> Result<()> {
    match c {
        Circuit::Wire(leaf) => {
            if let Organ::ResidualRotation {
                layer: _,
                target_dir,
                angle,
            } = leaf.organ()
            {
                let layer = leaf.host_mlp_layer()?;
                out.push(CategorySlotObligationSpec {
                    obligation_id: leaf.leaf_name().unwrap_or_default().to_owned(),
                    layer_idx: layer.get(),
                    mount: Some(MountTarget::resolved(span.mount)),
                    target_readout_vector: target_dir.clone(),
                    declared_target_dir: target_dir.clone(),
                    write_scale: angle.radians(),
                    ..Default::default()
                });
            } else {
                bail!(
                    "category diode lowering requires physical capture for {}",
                    crate::ir::lowered_plan::organ_tag(leaf.organ())
                );
            }
        }
        Circuit::Seq(_, _) | Circuit::Inhibit { .. } => {
            bail!("causal and inhibited circuits require physical circuit captures")
        }
        Circuit::Parallel(a, b) => {
            collect_rot_obs(a, span, out)?;
            collect_rot_obs(b, span, out)?;
        }
        Circuit::Mounted { span: s, inner } => collect_rot_obs(inner, s, out)?,
        Circuit::Scoped { inner, .. } => collect_rot_obs(inner, span, out)?,
    }
    Ok(())
}

pub(super) struct BoundCapture<'a> {
    pub receipt: SidecarBindingReceipt,
    pub matrices: std::borrow::Cow<'a, SidecarRowMatrices>,
}

pub(super) fn bind_sidecar_if_present<D>(
    input_json: &Path,
    spec: &CategoryCompileOptions,
    plan: &LoweredCircuitPlan<D>,
) -> Result<Option<BoundCapture<'static>>> {
    bind_capture_bindings(input_json,spec,&plan.sidecar_bindings)
}

pub(super) fn bind_capture_bindings(input_json:&Path,spec:&CategoryCompileOptions,bindings:&[SidecarBindingReceipt])->Result<Option<BoundCapture<'static>>> {
    let Some(ref sc_rel) = spec.activations_safetensors else {
        anyhow::ensure!(
            bindings.is_empty()
                && spec.activations_safetensors_sha256.is_none()
                && spec.activations_logical_sha256.is_none(),
            "orphaned sidecar binding or digest without `activations_safetensors`"
        );
        return Ok(None);
    };
    if !spec.pos0_activations.is_empty()
        || !spec.positive_activations.is_empty()
        || !spec.negative_activations.is_empty()
        || !spec.background_activations.is_empty()
        || !spec.guard_activations.is_empty()
        || !spec.guard_negative_activations.is_empty()
    {
        bail!("mixed inline activations and `activations_safetensors` sidecar are forbidden (R2-23)");
    }
    let base = input_json.parent().unwrap_or_else(|| Path::new("."));
    let sc_path = base.join(sc_rel);
    let binding = match bindings {
        [] => None,
        [binding] => {
            let path = base.join(&binding.sidecar_rel_path);
            anyhow::ensure!(
                path.canonicalize()
                    .with_context(|| format!("orphaned sidecar binding: {}", path.display()))?
                    == sc_path.canonicalize()?,
                "orphaned sidecar binding: {} does not target {}",
                path.display(),
                sc_path.display()
            );
            Some(binding)
        }
        [_, _, ..] => bail!(
            "orphaned sidecar binding: expected at most one binding for {}",
            sc_rel.display()
        ),
    };
    let (receipt, matrices) = bind_and_verify_activation_sidecar(
        &sc_path,
        spec.activations_safetensors_sha256.as_deref(),
        spec.activations_logical_sha256.as_deref(),
    )?;
    if let Some(binding) = binding {
        for (expected, actual) in [
            (
                &binding.raw_safetensors_sha256,
                &receipt.raw_safetensors_sha256,
            ),
            (
                &binding.logical_capture_sha256,
                &receipt.logical_capture_sha256,
            ),
        ] {
            if !expected.trim().eq_ignore_ascii_case(actual) {
                return Err(V2CompilerError::SidecarBindingMismatch {
                    path: sc_path.display().to_string(),
                    expected: expected.clone(),
                    actual: actual.clone(),
                }
                .into());
            }
        }
    }
    Ok(Some(BoundCapture { receipt, matrices: std::borrow::Cow::Owned(matrices) }))
}

#[inline]
fn canonical_zero_f64(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

fn hash_inline_matrix_canonical(
    hasher: &mut Sha256,
    context: &'static str,
    label: &str,
    rows: &[Vec<f64>],
) -> Result<(), V2CompilerError> {
    hasher.update((label.len() as u64).to_le_bytes());
    hasher.update(label.as_bytes());
    hasher.update((rows.len() as u64).to_le_bytes());
    let expected_cols = rows.first().map_or(0, Vec::len);
    for row in rows {
        if row.len() != expected_cols {
            return Err(V2CompilerError::DimensionMismatch {
                context,
                expected: expected_cols,
                actual: row.len(),
            });
        }
        hasher.update((row.len() as u64).to_le_bytes());
        for &v in row {
            if !v.is_finite() {
                return Err(V2CompilerError::NonFiniteValue { context });
            }
            hasher.update(canonical_zero_f64(v).to_le_bytes());
        }
    }
    Ok(())
}

/// Fold any inline obligation-level activation overrides (or `use_strict_pre_divergence_cursors`
/// fit rows overriding a bound `.safetensors` sidecar) into `sc_rcpt.logical_capture_sha256` so
/// changing any actual fit state vector deterministically changes `manifest.header.capture_sha256`.
pub(super) fn fold_obligation_inline_fit_vectors_into_sidecar_receipt(
    sc_rcpt: Option<&mut SidecarBindingReceipt>,
    obligations: &[CategorySlotObligationSpec],
    use_strict_pre_divergence_cursors: bool,
    sibling_pairs: &[SiblingPairObservation],
) -> Result<()> {
    const CTX: &str = "fold_obligation_inline_fit_vectors_into_sidecar_receipt";
    let Some(rcpt) = sc_rcpt else {
        return Ok(());
    };
    let has_inline_ob = obligations.iter().any(|o| {
        !o.pos0_activations.is_empty()
            || !o.positive_activations.is_empty()
            || !o.negative_activations.is_empty()
            || !o.background_activations.is_empty()
            || !o.guard_negative_activations.is_empty()
            || !o.paired_lookalike_activations.is_empty()
    });
    let has_strict_pre_div = use_strict_pre_divergence_cursors
        && sibling_pairs
            .iter()
            .any(|p| p.split() == SiblingObservationSplit::CalibrationFit);
    if !has_inline_ob && !has_strict_pre_div {
        return Ok(());
    }

    let mut hasher = Sha256::new();
    hasher.update(b"portia_sidecar_plus_inline_fit_v1\0");
    hasher.update((rcpt.logical_capture_sha256.len() as u64).to_le_bytes());
    hasher.update(rcpt.logical_capture_sha256.as_bytes());
    hasher.update((obligations.len() as u64).to_le_bytes());
    for ob in obligations {
        hasher.update((ob.obligation_id.len() as u64).to_le_bytes());
        hasher.update(ob.obligation_id.as_bytes());
        hasher.update((ob.layer_idx as u64).to_le_bytes());
        if let Some(stance) = &ob.contrastive_stance {
            let bound = serde_json::to_vec(stance)?;
            hasher.update(b"contrastive_stance_v1");
            hasher.update((bound.len() as u64).to_le_bytes());
            hasher.update(bound);
        }
        for (label, rows) in [
            ("pos0_activations", &ob.pos0_activations),
            ("positive_activations", &ob.positive_activations),
            ("negative_activations", &ob.negative_activations),
            ("background_activations", &ob.background_activations),
            ("guard_negative_activations", &ob.guard_negative_activations),
            (
                "paired_lookalike_activations",
                &ob.paired_lookalike_activations,
            ),
        ] {
            hash_inline_matrix_canonical(&mut hasher, CTX, label, rows)?;
        }
    }
    hasher.update([u8::from(has_strict_pre_div)]);
    if has_strict_pre_div {
        let fit_pairs: Vec<&SiblingPairObservation> = sibling_pairs
            .iter()
            .filter(|p| p.split() == SiblingObservationSplit::CalibrationFit)
            .collect();
        hasher.update((fit_pairs.len() as u64).to_le_bytes());
        for sp in fit_pairs {
            hasher.update((sp.pair_id.len() as u64).to_le_bytes());
            hasher.update(sp.pair_id.as_bytes());
            hasher.update((sp.layer_idx.map_or(u64::MAX, |l| l as u64)).to_le_bytes());
            let (pos, neg) = sp.pre_rows();
            for (tag, row) in [("pre_div_pos", pos), ("pre_div_neg", neg)] {
                let rows = row.map_or(&[][..], std::slice::from_ref);
                hash_inline_matrix_canonical(&mut hasher, CTX, tag, rows)?;
            }
        }
    }
    rcpt.logical_capture_sha256 = format!("{:x}", hasher.finalize());
    Ok(())
}

pub(super) fn resolve_filtered_obligations(
    spec: &CategoryCompileOptions,
    plan: &LoweredCircuitPlan,
    stratum_filter: Option<&str>,
) -> Result<Vec<CategorySlotObligationSpec>> {
    let mut obligations = if let Some(circuit) = &plan.circuit {
        let mut declared = Vec::new();
        collect_rot_obs(circuit, &HostSpan::permanent_static(), &mut declared)?;
        let candidates = circuit.capture_plan()?.candidates;
        let mut unnamed = std::collections::BTreeSet::new();
        for (idx, (ob, leaf)) in declared.iter_mut().zip(&candidates).enumerate() {
            if ob.obligation_id.is_empty() {
                unnamed.insert(idx);
            }
            ob.obligation_id.clone_from(&leaf.rule);
        }
        if spec.slot_obligations.is_empty() {
            declared
        } else {
            let mut explicit = spec.slot_obligations.clone();
            anyhow::ensure!(
                explicit.len() == declared.len(),
                "explicit obligations must cover all {} declared circuit leaves, got {}",
                declared.len(),
                explicit.len()
            );
            let mut seen = std::collections::BTreeSet::new();
            for ob in &mut explicit {
                let mount = ob
                    .mount
                    .as_ref()
                    .map_or(MountPolicy::PermanentStatic, MountTarget::policy);
                let named = declared
                    .iter()
                    .position(|leaf| leaf.obligation_id == ob.obligation_id);
                let idx = named
                    .or_else(|| {
                        declared.iter().enumerate().position(|(i, leaf)| {
                            !seen.contains(&i)
                                && unnamed.contains(&i)
                                && leaf.layer_idx == ob.layer_idx
                                && leaf.mount.as_ref().is_some_and(|m| m.policy() == mount)
                        })
                    })
                    .with_context(|| {
                        format!(
                            "obligation {} has no matching declared circuit leaf",
                            ob.obligation_id
                        )
                    })?;
                let leaf = &declared[idx];
                anyhow::ensure!(
                    seen.insert(idx)
                        && ob.layer_idx == leaf.layer_idx
                        && leaf.mount.as_ref().is_some_and(|m| m.policy() == mount),
                    "duplicate or physically mismatched declared circuit obligation {}",
                    ob.obligation_id
                );
                ob.write_scale = leaf.write_scale;
                ob.declared_target_dir.clone_from(&leaf.declared_target_dir);
                if ob.contrastive_stance.is_none()
                    && ob.target_readout_vector.is_empty()
                    && ob.promote_unembed.is_none()
                    && spec.promote_unembed.is_none()
                {
                    ob.target_readout_vector
                        .clone_from(&leaf.target_readout_vector);
                }
            }
            explicit
        }
    } else if !spec.slot_obligations.is_empty() {
        spec.slot_obligations.clone()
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
            universal_positive_w_up_carrier: spec.universal_positive_w_up_carrier,
            protect_stock_pass_stems: Some(spec.protect_stock_pass_stems),
            norm_gram_whiten_lambda: spec.norm_gram_whiten_lambda,
            ..Default::default()
        }]
    };
    if let Some(sf) = stratum_filter {
        if plan.circuit.is_some() && obligations.iter().any(|o| o.stratum.as_deref().is_some_and(|s| s != sf)) {
            bail!("stratum filter {sf:?} would remove a declared circuit leaf");
        }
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
    pub norm_scale_by_layer: BTreeMap<usize, Vec<f64>>,
    pub q_protected: Option<OrthonormalSubspace>,
    pub w_u_top_basis: Option<OrthonormalSubspace>,
    pub top_pos: Vec<Vec<f64>>,
    pub top_neg: Vec<Vec<f64>>,
    pub top_bg: Vec<Vec<f64>>,
    pub top_pos0: Vec<Vec<f64>>,
    pub top_stock_pass_off: Vec<Vec<f64>>,
    pub base_guard_rows: Vec<Vec<f64>>,
    pub base_guard_neg_rows: Vec<Vec<f64>>,
}

fn is_canonical_dense_qwen3_family(raw: &str) -> bool {
    if let Ok(fam) = portia_core::ModelFamily::parse_flexible(raw) {
        if fam.is_qwen3() {
            return true;
        }
        if fam.is_qwen3_5() || fam.is_inkling() {
            return false;
        }
    }
    let lower = raw.trim().to_ascii_lowercase();
    lower == "qwen3"
        || lower.starts_with("qwen/qwen3-")
        || lower.starts_with("qwen3-")
        || lower.contains("models--qwen--qwen3-")
}

fn is_canonical_qwen3_5_family(raw: &str) -> bool {
    if let Ok(fam) = portia_core::ModelFamily::parse_flexible(raw) {
        if fam.is_qwen3_5() {
            return true;
        }
        if fam.is_qwen3() || fam.is_inkling() {
            return false;
        }
    }
    let lower = raw.trim().to_ascii_lowercase();
    lower == "qwen3.5"
        || lower.starts_with("qwen/qwen3.5-")
        || lower.starts_with("qwen3.5-")
        || lower.contains("models--qwen--qwen3.5-")
}

pub(super) fn resolve_rmsnorm_convention<D>(
    spec: &CategoryCompileOptions,
    plan: &LoweredCircuitPlan<D>,
    model_family: Option<&str>,
) -> Result<RmsNormWeightConvention> {
    if let (Some(exp_c), Some(topo)) = (spec.rmsnorm_convention, plan.topology.as_ref()) {
        if exp_c != topo.rmsnorm_convention {
            bail!(
                "rmsnorm_convention ({exp_c:?}) contradicts topology ({:?})",
                topo.rmsnorm_convention
            );
        }
    }
    if let Some(fam) = model_family {
        if is_canonical_dense_qwen3_family(fam) {
            if spec.rmsnorm_convention == Some(RmsNormWeightConvention::OnePlusOffset) {
                bail!(
                    "rmsnorm_convention (OnePlusOffset) contradicts canonical dense Qwen3 model_family {fam:?} (requires DirectWeight)"
                );
            }
            if let Some(topo) = plan.topology.as_ref() {
                if topo.rmsnorm_convention != RmsNormWeightConvention::DirectWeight {
                    bail!(
                        "topology rmsnorm_convention ({:?}) contradicts canonical dense Qwen3 model_family {fam:?}",
                        topo.rmsnorm_convention
                    );
                }
            }
        } else if is_canonical_qwen3_5_family(fam) {
            if spec.rmsnorm_convention == Some(RmsNormWeightConvention::DirectWeight) {
                bail!(
                    "rmsnorm_convention (DirectWeight) contradicts canonical Qwen3.5 model_family {fam:?} (requires OnePlusOffset)"
                );
            }
            if let Some(topo) = plan.topology.as_ref() {
                if topo.rmsnorm_convention != RmsNormWeightConvention::OnePlusOffset {
                    bail!(
                        "topology rmsnorm_convention ({:?}) contradicts canonical Qwen3.5 model_family {fam:?}",
                        topo.rmsnorm_convention
                    );
                }
            }
        }
    }
    Ok(spec
        .rmsnorm_convention
        .or_else(|| plan.topology.as_ref().map(|t| t.rmsnorm_convention))
        .unwrap_or_else(|| {
            if model_family.is_some_and(is_canonical_dense_qwen3_family) {
                RmsNormWeightConvention::DirectWeight
            } else {
                RmsNormWeightConvention::OnePlusOffset
            }
        }))
}

pub(super) fn hydrate_top_level_geometry<D>(
    spec: &CategoryCompileOptions,
    plan: &LoweredCircuitPlan<D>,
    model_family: Option<&str>,
    allow_synthetic: bool,
    obligations: &[CategorySlotObligationSpec],
    sc_mats: Option<&SidecarRowMatrices>,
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
    let top_stock_pass_off = lookup_rows(
        sc_mats,
        &spec.stock_pass_off_activations,
        &["stock_pass_off_activations".into()],
    );
    let base_guard_rows = lookup_rows(
        sc_mats,
        &spec.guard_activations,
        &["guard_activations".into()],
    );
    let base_guard_neg_rows = lookup_rows(
        sc_mats,
        &spec.guard_negative_activations,
        &[
            "guard_negative_activations".into(),
            "dev_guard_negative_activations".into(),
        ],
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
            .max(spec.norm_weight_by_layer.values().next().map_or(0, Vec::len))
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
                        .find_map(|p| p.pre_rows().0.map(Vec::len))
                        .unwrap_or(0),
                )
        }
    };
    if d == 0 {
        bail!("cannot infer `hidden_dim` from category_v2 compile input");
    }
    if !spec.sibling_cov_gamma.is_finite() {
        return Err(V2CompilerError::NonFiniteValue {
            context: "realize_native_category(sibling_cov_gamma)",
        }
        .into());
    }

    let convention = resolve_rmsnorm_convention(spec, plan, model_family)?;
    let hosts: std::collections::BTreeSet<_> = obligations.iter().map(|ob| ob.layer_idx).collect();
    let layer_specific = hosts.len() > 1;
    let mut norm_scale_by_layer = BTreeMap::new();
    for &layer in &hosts {
        let raw = spec.norm_weight_by_layer.get(&portia_core::LayerIndex::new(layer))
            .or_else(|| sc_mats.and_then(|m| m.get(&format!("geometry.norm_weight.{layer}"))).and_then(|rows| rows.first()))
            .or_else(|| spec.native_mlp_blocks.iter().find(|block| layer_specific && block.layer_idx == layer)
                .map(|block| &block.post_attn_norm_weight).filter(|row| !row.is_empty()));
        if let Some(row) = raw {
            anyhow::ensure!(row.len() == d && row.iter().all(|x| x.is_finite()),
                "invalid post-attention norm_weight at measured layer {layer}");
            norm_scale_by_layer.insert(layer, effective_rmsnorm_scale(convention, row));
        } else if layer_specific || (raw_norm.is_empty() && !allow_synthetic) {
            bail!("production category_v2 compile requires norm_weight for selected layer {layer}");
        }
    }
    if layer_specific {
        anyhow::ensure!(
            [&top_pos, &top_neg, &top_pos0, &top_stock_pass_off, &top_bg, &base_guard_rows, &base_guard_neg_rows]
                .into_iter().all(|rows| rows.is_empty()),
            "multi-layer profile fitting requires layer-tagged fit, background and guard captures"
        );
        anyhow::ensure!(spec.twin_family_groups.is_empty() && spec.sibling_pairs.iter().all(|pair| pair.layer_idx.is_some()),
            "multi-layer profile fitting requires layer-tagged twin families and sibling captures");
        if spec.emit_label_permuted_out.is_some() {
            anyhow::ensure!(hosts.iter().all(|&layer| !spec.twin_groups_at(layer).is_empty()),
                "multi-layer label permutation requires calibration twins at every selected layer");
        }
    }
    let norm_scale = (!raw_norm.is_empty()).then(|| effective_rmsnorm_scale(convention, &raw_norm));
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
        norm_scale_by_layer,
        q_protected,
        w_u_top_basis: None,
        top_pos,
        top_neg,
        top_bg,
        top_pos0,
        top_stock_pass_off,
        base_guard_rows,
        base_guard_neg_rows,
    })
}
