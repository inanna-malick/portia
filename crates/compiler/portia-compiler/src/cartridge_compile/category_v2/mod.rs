//! End-to-end category v2 (`portia-circuit-plan-v2`) compiler pipeline (`cartridge_compile::category_v2`).
//!
//! Composes [`crate::phase_mmu::dc_slots`] (`compile_bf16_zero_slot` / `compile_strict_dc_slot`),
//! [`crate::discovery::sibling_cov`] (`condition_readout_with_sibling_cov`),
//! [`crate::concolic::sham_c1`] (`compile_placement_matched_sham_c1` / `compile_native_slot_sham_replace_spec`),
//! [`crate::concolic::label_permuted`], and [`crate::solvers::swiglu::slot_ablation`] into a
//! verified `WireCartridgeManifestJson` bundle (including `"native_slot_replacements"`).

mod controls;
mod native_replace;
pub mod physical;
pub use physical::realize_verified_native_groups;
pub mod stance_capture;
pub mod topic_fence;
pub(crate) use physical::registered_leaf;
pub use physical::{bind_sql_stage_calibration, bind_stage_calibration, realize_bound_native_groups, realize_native_groups, CategoryCircuitEvidence};
mod scoped;
pub use scoped::VerifiedScopedGates;
mod slot_fit;
mod spec;

pub use crate::phase_mmu::dc_slots::{
    compile_bf16_zero_slot, compile_bf16_zero_slot_with_options, compile_strict_dc_slot,
    Bf16ZeroSlotOptions,
};
pub use controls::{ablate_manifest_slot, compile_label_permuted_control};
pub use slot_fit::{condition_readout_with_sibling_cov, whiten_readout_against_norm_weight};
pub use spec::{
    is_category_v2_compile_input, NativeRealization, NativeControlArtifact, CategoryCompileOptions,
    CategoryNativeMlpBlockSpec, GateRowSource, CorrectionTarget, ResidualContrastSite, ScopedReadout, CategorySlotObligationSpec, CategoryV2CompileInputSpec, PlanInput,
};

use crate::cartridge_compile::MountTarget;
use crate::error::V2CompilerError;
use crate::ir::lowered_plan::{
    CircuitPlacementKind, LoweredCircuitPlan, SidecarBindingReceipt,
    StaticPlacementMode, CIRCUIT_PLAN_V2_SCHEMA_VERSION,
};
use crate::numerics::StateMatrix;
use crate::wire::{
    WireBisimulationReceipt, WireCartridgeHeader, WireCartridgeManifestJson, WireSlotEntryJson,
};
use anyhow::{bail, Context, Result};
use controls::{
    emit_label_permuted_control_bundle, emit_widened_sham_c1_manifest,
    emit_widened_slot_ablations, LabelPermutedBundleParams,
};
use native_replace::{
    emit_native_slot_replacement_bundle, hydrate_native_blocks_and_base_inter, NativeEmitParams,
};
use portia_core::{LayerIndex, MountPolicy, WireBankKey};
use slot_fit::{
    build_bisimulation_receipt, compile_obligation_records, realize_and_audit_stance_sod_pair,
    summarize_dev_neg_audits,
    CompiledObligationRecord, SlotPostBf16Audit,
};
use spec::{
    bind_sidecar_if_present, fold_obligation_inline_fit_vectors_into_sidecar_receipt,
    hydrate_top_level_geometry, resolve_filtered_obligations,
    HydratedTopLevelGeometry,
};
use std::collections::BTreeMap;
use std::path::Path;

fn emit_zero_widen_identity_bundle(
    placement_profile: Option<&crate::ir::PlacementProfileReceipt>,
    spec: &CategoryCompileOptions,
    plan: &LoweredCircuitPlan,
    model_family: Option<String>,
    sc_rcpt: Option<&SidecarBindingReceipt>,
    widened_slots: usize,
) -> Result<NativeRealization> {
    if plan.circuit.is_some() {
        bail!("ZeroWidenIdentity cannot discard a declared circuit");
    }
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
        compilation: None,
        placement_study: spec.placement_study,
        placement_profile: placement_profile.cloned(),
        header: model_family.as_ref().map(|fam| WireCartridgeHeader {
            model_family: fam.clone(),
            checkpoint_revision: spec.checkpoint_revision.clone(),
            capture_sha256: sc_rcpt.as_ref().map(|r| r.logical_capture_sha256.clone()),
        }),
        model_id: model_family.clone(),
        checkpoint_compatibility: plan.topology.as_ref().map(|t| t.compatibility.clone()),
        base_intermediate_size: base_inter,
        widened_slots,
        ..Default::default()
    };
    manifest.verify_schema_integrity()?;
    let mut annotations = serde_json::Map::new();
    annotations.insert("placement_kind".into(), serde_json::Value::String("zero_widen_identity".into()));
    Ok(NativeRealization {
        scaffold_guard_outcomes: BTreeMap::new(),
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.into(),
        model_family,
        placement_kind: "zero_widen_identity".into(),
        widened_slots,
        native_replaced_slots: 0,
        annotations,
        source_sha256: String::new(),
        fit_knobs_sha256: None,
        installed_sha256: None,
        pending_headwinds: Vec::new(),
        realized_groups: Default::default(),
        controls: vec![],
        bisimulation_holds: true,
        exact_bf16_zero_verified: true,
        dev_neg_max_gate_bf16: None,
        dev_neg_exact_zero_fraction: None,
        manifest,
    })
}

#[test]
fn wire_plan_requires_exactly_one_plan_form() {
    use serde_json::{json, Value};
    let plan = json!({"schema_version": CIRCUIT_PLAN_V2_SCHEMA_VERSION, "placement": {"placement_kind":"dynamic_runtime_span"}, "domain_spec": {"domain":"domain_independent"}});
    let nested = json!({"lowered_circuit_plan_v2":plan, "harvest_metadata": {"roots": 1}});
    let inline: CategoryV2CompileInputSpec = serde_json::from_value(plan.clone()).unwrap();
    let wrapped: CategoryV2CompileInputSpec = serde_json::from_value(nested.clone()).unwrap();
    assert!(matches!(inline.plan, PlanInput::Inline(_)));
    assert!(matches!(wrapped.plan, PlanInput::Nested { .. }));
    assert_eq!(inline.plan.lowered(), wrapped.plan.lowered());
    for mut spec in [inline, wrapped] {
        spec.options.base_vocab_rows.insert(17, vec![1.5]);
        spec.options.base_unembed_rows.insert(u32::MAX, vec![-2.0]);
        let wire = serde_json::to_string(&spec).unwrap();
        assert_eq!(
            serde_json::from_str::<CategoryV2CompileInputSpec>(&wire).unwrap(),
            spec
        );
    }
    let duplicate =
        format!(r#"{{"lowered_circuit_plan_v2":{plan},"lowered_circuit_plan_v2":{plan}}}"#);
    assert!(serde_json::from_str::<CategoryV2CompileInputSpec>(&duplicate).is_err());
    for (key, value) in [
        ("schema_version", plan["schema_version"].clone()),
        ("placement", plan["placement"].clone()),
        ("domain_spec", plan["domain_spec"].clone()),
        ("circuit", Value::Null),
        ("topology", Value::Null),
        ("capture_stages", json!([])),
        ("sidecar_bindings", json!([])),
    ] {
        let mut mixed = nested.clone();
        mixed[key] = value;
        let err = serde_json::from_value::<CategoryV2CompileInputSpec>(mixed).unwrap_err();
        assert!(err.to_string().contains(key), "{err}");
    }
}

#[test]
fn bindings_require_one_matching_capture_and_agree_with_outer_digests() {
    use crate::ir::lowered_plan::bind_and_verify_activation_sidecar;
    use crate::numerics::activation_sidecar::write_f64_row_matrices_sidecar;
    let temp = tempfile::tempdir().unwrap();
    let input = temp.path().join("plan.json");
    let sidecar = temp.path().join("capture.st");
    let rows = [vec![1.0]];
    write_f64_row_matrices_sidecar(
        &sidecar,
        &BTreeMap::from([("activations".into(), rows.as_slice())]),
    )
    .unwrap();
    let (binding, _) = bind_and_verify_activation_sidecar(&sidecar, None, None).unwrap();
    let mut plan: LoweredCircuitPlan = serde_json::from_value(serde_json::json!({"schema_version": CIRCUIT_PLAN_V2_SCHEMA_VERSION,"placement":{"placement_kind":"dynamic_runtime_span"},"domain_spec":{"domain":"domain_independent"}})).unwrap();
    let mut options = CategoryCompileOptions::default();
    assert!(bind_sidecar_if_present(&input, &options, &plan)
        .unwrap()
        .is_none());
    options.activations_safetensors_sha256 = Some(binding.raw_safetensors_sha256.clone());
    assert!(bind_sidecar_if_present(&input, &options, &plan).is_err());
    plan.sidecar_bindings.push(binding.clone());
    options.activations_safetensors_sha256 = None;
    assert!(bind_sidecar_if_present(&input, &options, &plan).is_err());
    options.activations_safetensors = Some("capture.st".into());
    options.activations_safetensors_sha256 = Some(binding.raw_safetensors_sha256.clone());
    options.activations_logical_sha256 = Some(binding.logical_capture_sha256.clone());
    let bound = bind_sidecar_if_present(&input, &options, &plan)
        .unwrap()
        .unwrap();
    assert_eq!(bound.receipt, binding);
    assert_eq!(bound.matrices["activations"], rows);
    options.activations_safetensors = Some(sidecar.clone());
    assert!(bind_sidecar_if_present(&input, &options, &plan)
        .unwrap()
        .is_some());
    options.activations_safetensors = Some("capture.st".into());
    plan.sidecar_bindings[0].sidecar_rel_path = sidecar.display().to_string();
    assert!(bind_sidecar_if_present(&input, &options, &plan)
        .unwrap()
        .is_some());
    std::fs::copy(&sidecar, temp.path().join("elsewhere.st")).unwrap();
    plan.sidecar_bindings.push(binding.clone());
    assert!(bind_sidecar_if_present(&input, &options, &plan).is_err());
    for bad in [
        SidecarBindingReceipt {
            raw_safetensors_sha256: "0".repeat(64),
            ..binding.clone()
        },
        SidecarBindingReceipt {
            logical_capture_sha256: "0".repeat(64),
            ..binding.clone()
        },
        SidecarBindingReceipt {
            sidecar_rel_path: "elsewhere.st".into(),
            ..binding
        },
    ] {
        plan.sidecar_bindings = vec![bad];
        assert!(bind_sidecar_if_present(&input, &options, &plan).is_err());
    }
}

struct WidenedEmitOutcome {
    manifest: WireCartridgeManifestJson,
    widened_slots: usize,
    annotations: serde_json::Map<String, serde_json::Value>,
    sham_c1: Option<NativeControlArtifact>,
    slot_ablations: Vec<NativeControlArtifact>,
}

#[allow(clippy::too_many_arguments)]
fn emit_widened_or_dynamic_bundle(
    placement_profile: Option<&crate::ir::PlacementProfileReceipt>,
    spec: &CategoryCompileOptions,
    plan: &LoweredCircuitPlan,
    model_family: &Option<String>,
    sc_rcpt: Option<&SidecarBindingReceipt>,
    geom: &HydratedTopLevelGeometry,
    base_inter: usize,
    is_qwen3_vocab: bool,
    bisim_opt: Option<WireBisimulationReceipt>,
    dev_neg_summary: Option<(f64, f64, usize)>,
    compiled: &[CompiledObligationRecord],
) -> Result<WidenedEmitOutcome> {
    let ws = match &plan.placement {
        CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::WidenedMlp { widened_slots },
        } => *widened_slots,
        CircuitPlacementKind::StaticHfSafetensors {
            static_mode:
                StaticPlacementMode::ZeroWidenIdentity { .. }
                | StaticPlacementMode::NativeSlotReplace
                | StaticPlacementMode::ProjectedDenseAndVocab,
        }
        | CircuitPlacementKind::FixedTensorExecutor { .. }
        | CircuitPlacementKind::DynamicRuntimeSpan => {
            spec.widened_slots.unwrap_or_else(|| compiled.len().max(1))
        }
    };
    let mut perm_st: BTreeMap<LayerIndex, Vec<WireSlotEntryJson>> = BTreeMap::new();
    let mut banks: BTreeMap<WireBankKey, BTreeMap<LayerIndex, Vec<WireSlotEntryJson>>> =
        BTreeMap::new();
    let mut next_by_l = BTreeMap::new();
    let mut obligation_physical_slots = Vec::with_capacity(compiled.len());

    for rec in compiled {
        let slot_span = if rec.stance_sod_pair.is_some() { 2usize } else { 1usize };
        let rel = {
            let e = next_by_l.entry(rec.obligation.layer_idx).or_insert(0usize);
            let v = *e;
            *e += slot_span;
            v
        };
        if rel.saturating_add(slot_span) > ws {
            bail!(
                "widened slot capacity {ws} exhausted at layer {}",
                rec.obligation.layer_idx
            );
        }
        obligation_physical_slots.push(base_inter + rel);
        let entry = if let Some((mut rad, mut tan)) = rec.stance_sod_pair.clone() {
            rad.slot_offset = rel;
            tan.slot_offset = rel + 1;
            WireSlotEntryJson::from_contiguous_slots(&[rad, tan], base_inter)?
        } else {
            let mut sb = rec.slot.clone();
            sb.slot_offset = rel;
            WireSlotEntryJson::from_contiguous_slots(&[sb], base_inter)?
        };
        let lk = LayerIndex::new(rec.obligation.layer_idx);
        match rec
            .obligation
            .mount
            .as_ref()
            .map_or(MountPolicy::PermanentStatic, MountTarget::policy)
        {
            MountPolicy::PermanentStatic => perm_st.entry(lk).or_default().push(entry),
            MountPolicy::DynamicBank(b) => {
                if matches!(plan.placement, CircuitPlacementKind::StaticHfSafetensors { .. }) {
                    bail!(
                        "{}",
                        V2CompilerError::UnsupportedTopologyOrgan {
                            organ: rec.obligation.obligation_id.clone(),
                            model_family: model_family
                                .clone()
                                .unwrap_or_else(|| "static_hf_safetensors".into()),
                            reason: "StaticHfSafetensors forbids dynamic bank mounts".into(),
                        }
                    );
                }
                banks
                    .entry(WireBankKey(b))
                    .or_default()
                    .entry(lk)
                    .or_default()
                    .push(entry);
            }
        }
    }

    let manifest = WireCartridgeManifestJson {
        compilation: None,
        placement_study: spec.placement_study,
        placement_profile: placement_profile.cloned(),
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
    manifest.verify_compiled_circuit_integrity()?;
    let mut annotations = serde_json::Map::new();
    if let Some((dn_mg, dn_zf, dn_rows)) = dev_neg_summary {
        annotations.insert("dev_neg_max_gate_bf16".into(), serde_json::json!(dn_mg));
        annotations.insert("dev_neg_exact_zero_fraction".into(), serde_json::json!(dn_zf));
        annotations.insert("dev_neg_rows_checked".into(), serde_json::json!(dn_rows));
    }

    let sham_c1 = if let Some(ref so) = spec.emit_sham_c1_out {
        Some(emit_widened_sham_c1_manifest(
            &manifest,
            ws,
            geom.hidden_dim,
            spec,
            is_qwen3_vocab,
            geom.q_protected.as_ref(),
            geom.w_u_top_basis.as_ref(),
            compiled,
            so,
        )?)
    } else {
        None
    };

    let slot_ablations = if let Some(ref abd) = spec.emit_slot_ablations_dir {
        emit_widened_slot_ablations(&manifest, compiled, &obligation_physical_slots, abd)?
    } else {
        Vec::new()
    };

    Ok(WidenedEmitOutcome {
        manifest,
        widened_slots: ws,
        annotations,
        sham_c1,
        slot_ablations,
    })
}

pub type StanceGuardSummary = BTreeMap<String, BTreeMap<crate::discovery::epistemic::stance::StanceDomain, crate::discovery::epistemic::stance::StanceGuardOutcomes>>;

fn resolve_stance_obligations(input_json: &Path, spec: &CategoryCompileOptions, mut capture: Option<&mut spec::BoundCapture<'_>>, obligations: &mut [CategorySlotObligationSpec]) -> Result<StanceGuardSummary> {
    let mut scaffold_guard_outcomes = BTreeMap::new();
    for ob in obligations {
        if let Some(stance) = &ob.contrastive_stance {
            let entry_habit = match ob.mount.as_ref().map_or(MountPolicy::PermanentStatic, MountTarget::policy) {
                MountPolicy::PermanentStatic => None,
                MountPolicy::DynamicBank(portia_core::CartridgeBank::ThinkingStance) => {
                    Some(stance_capture::precommitment::entry_habit(&ob.obligation_id)?)
                }
                _ => anyhow::bail!("contrastive stance is outside its declared phase"),
            };
            anyhow::ensure!(ob.positive_activations.is_empty() && ob.target_readout_vector.is_empty()
                && spec.target_readout_vector.is_empty() && spec.promote_unembed.is_none() && ob.promote_unembed.is_none()
                && ob.suppress_unembed.is_none() && spec.suppress_unembed.is_none() && spec.sibling_pairs.is_empty(),
                "ambiguous stance fit or readout source");
            let sidecar = capture.as_deref_mut().context("stance requires measured activation sidecar")?;
            let revision = spec.checkpoint_revision.as_deref().context("stance requires a checkpoint revision")?;
            let (fit, stance_digest) = stance.resolve(input_json.parent().unwrap_or(Path::new(".")), &sidecar.matrices, revision, ob.layer_idx, entry_habit)?;
            use sha2::{Digest, Sha256};
            let mut hash = Sha256::new();
            hash.update(b"portia_stance_v1");
            hash.update(sidecar.receipt.logical_capture_sha256.as_bytes());
            hash.update(stance_digest.as_bytes());
            sidecar.receipt.logical_capture_sha256 = format!("{:x}", hash.finalize());
            ob.protected_stance_rows = fit.protected_gate_rows;
            scaffold_guard_outcomes.insert(ob.obligation_id.clone(), fit.guard_outcomes);
            ob.positive_activations = fit.raw_fit_rows;
            ob.stance_raw_residuals = fit.raw_fit_residuals;
            ob.target_readout_vector = fit.direction;
        }
    }
    Ok(scaffold_guard_outcomes)
}

fn verify_installed_category<D>(options: &CategoryCompileOptions, plan: &LoweredCircuitPlan<D>, dir: &Path) -> Result<usize> {
    let installed = portia_arch::wire::deployment::InstalledSubstrate::read(dir)?;
    let topology = plan.topology.as_ref().context("missing native checkpoint topology")?;
    let expected = &topology.compatibility;
    let actual = portia_arch::model_identity::compute_snapshot_compatibility_key(dir, Some(expected.canonical_model_family()), expected.compute_dtype(), expected.git_tree_digest().map(str::to_owned))?;
    anyhow::ensure!(actual == *expected
        && options.base_intermediate_size.is_none_or(|n| n == installed.base_intermediate_size)
        && options.fit_evidence.installed_substrate_sha256.as_ref() == Some(&installed.sha256),
        "native capture does not match the installed checkpoint");
    Ok(installed.base_intermediate_size)
}

/// Realize the native stages and controls without publishing any executable artifact.
/// Production capture identities are verified against the local installed checkpoint.
pub fn realize_native_category(
    input_json: &Path,
    policy: super::TargetReadoutPolicy,
    installed: Option<&Path>,
) -> Result<NativeRealization> {
    let raw = std::fs::read_to_string(input_json)
        .with_context(|| format!("failed reading {}", input_json.display()))?;
    let CategoryV2CompileInputSpec {
        options: spec,
        plan,
    }: CategoryV2CompileInputSpec = serde_json::from_str(&raw)
        .with_context(|| format!("failed parsing {}", input_json.display()))?;
    let allow_synthetic = policy.allows_synthetic();
    anyhow::ensure!(allow_synthetic || !spec.allow_synthetic_fixture_targets,
        "synthetic fixture targets require explicit operator authorization");
    let installed_width = if installed.is_some() || !allow_synthetic {
        Some(verify_installed_category(&spec, plan.lowered(), installed.context("native realization requires an installed checkpoint")?)?)
    } else { None };
    let mut candidate = evaluate(input_json, &raw, spec, plan, allow_synthetic, installed)?;
    anyhow::ensure!(installed_width.is_none_or(|width| width == candidate.manifest.base_intermediate_size), "native output width differs from installed checkpoint");
    use sha2::{Digest, Sha256};
    candidate.source_sha256 = format!("{:x}", Sha256::digest(raw.as_bytes()));
    if installed.is_some() && !allow_synthetic {
        candidate.seal_installed()?;
    }
    Ok(candidate)
}

fn evaluate(input_json: &Path, raw: &str, spec: CategoryCompileOptions, plan: PlanInput, allow_synthetic: bool, installed: Option<&Path>) -> Result<NativeRealization> {
    let mut bound_plan = plan.lowered().clone();
    let placement_profile = if let Some(m) = &spec.placement_measurements {
        anyhow::ensure!(spec.checkpoint_revision.as_ref() == Some(&m.source.checkpoint_revision),
            "placement measurements belong to a different checkpoint revision");
        crate::wire::placement::validate_topology(m.topology).map_err(anyhow::Error::msg)?;
        if bound_plan.topology.as_ref().is_some_and(|t| t.layer_attention_kinds.len() != m.topology.total_physical_layers()) {
            bail!("measurement topology differs from checkpoint layer count");
        }
        let c = bound_plan.circuit.as_ref().context("placement measurements require a circuit")?;
        let capacity=spec.placement_capacity(&bound_plan.placement)?;
        let (bound,receipt) = c.place_with_resources(m, capacity, None)?;
        let physical = bound.into_physical()?;
        let capture = physical.capture_plan()?;
        if !bound_plan.capture_stages.is_empty() && bound_plan.capture_stages != capture.stages {
            bail!("declared capture stages disagree with resolved placement");
        }
        if !spec.slot_obligations.is_empty() {
            let supplied: BTreeMap<_,_> = spec.slot_obligations.iter().map(|o|(o.obligation_id.as_str(), o.layer_idx)).collect();
            if supplied.len()!=spec.slot_obligations.len() || supplied.len()!=receipt.leaves.len() || receipt.leaves.iter().any(|l| supplied.get(l.rule.as_str())!=Some(&l.chosen.layer.get())) {
                bail!("explicit obligations must identify each resolved placement rule and selected layer");
            }
        } else if receipt.leaves.iter().any(|l|l.chosen.layer!=receipt.leaves[0].chosen.layer) && (!spec.use_strict_pre_divergence_cursors || spec.sibling_pairs.is_empty() || spec.sibling_pairs.iter().any(|p| p.layer_idx.is_none())) {
            bail!("multi-layer profile fitting requires explicit per-rule obligations or layer-tagged sibling captures");
        }
        bound_plan.capture_stages = capture.stages;
        bound_plan.circuit = Some(physical);
        Some(receipt)
    } else {
        if let Some(circuit) = &bound_plan.circuit {
            if let std::borrow::Cow::Owned(bound) = circuit.physical_for_compile(None)?.0 {
                bound_plan.circuit = Some(bound);
            }
        }
        None
    };
    let plan = &bound_plan;
    let has_obs = !spec.slot_obligations.is_empty()
        || !spec.positive_activations.is_empty()
        || !spec.sibling_pairs.is_empty()
        || spec.activations_safetensors.is_some();
    plan.validate_v2_for_compile(allow_synthetic, has_obs)?;

    if let (Some(family), Some(witness)) = (&spec.model_family, &plan.topology) {
        let checkpoint_family = witness.compatibility.canonical_model_family();
        anyhow::ensure!(
            portia_arch::model_identity::normalize_model_identifier(family)
                == portia_arch::model_identity::normalize_model_identifier(checkpoint_family),
            "model_family {family:?} disagrees with checkpoint topology family {checkpoint_family:?}");
    }
    let model_family = spec.model_family.clone().or_else(|| {
        plan.topology
            .as_ref()
            .map(|t| t.compatibility.canonical_model_family().to_string())
    });

    let mut capture = bind_sidecar_if_present(input_json, &spec, plan)?;
    spec.validate_scoped_rows(capture.as_ref().map(|c| c.matrices.as_ref()))?;

    let has_stance = spec.slot_obligations.iter().any(|ob| ob.contrastive_stance.is_some());
    if has_stance {
        anyhow::ensure!(
            matches!(
                plan.placement,
                CircuitPlacementKind::StaticHfSafetensors {
                    static_mode: StaticPlacementMode::WidenedMlp { widened_slots }
                } if widened_slots >= 2
            ),
            "stance compilation requires static widened MLP placement with at least 2 widened slots"
        );
    }
    if let CircuitPlacementKind::StaticHfSafetensors {
        static_mode: StaticPlacementMode::ZeroWidenIdentity { widened_slots },
    } = &plan.placement
    {
        anyhow::ensure!(placement_profile.is_none(),"identity output cannot realize a measured placement allocation");
        return emit_zero_widen_identity_bundle(
            placement_profile.as_ref(),
            &spec,
            plan,
            model_family,
            capture.as_ref().map(|capture| &capture.receipt),
            *widened_slots,
        );
    }

    use crate::ir::lowered_plan::PlanDomain;
    let stratum_filter = plan.domain_spec.required_stratum();
    let dom_exact_zero = plan.domain_spec.requires_exact_bf16_zero();

    if let Some(circuit) = &plan.circuit {
        if physical::needs_physical(circuit)
            || spec
                .slot_obligations
                .iter()
                .any(|o| o.physical_capture.is_some())
        {
            anyhow::ensure!(stratum_filter.is_none() && !dom_exact_zero, "physical circuit requires all declared leaves and cannot certify the DC slot exact-zero policy");
            return physical::emit(
                raw,
                plan,
                &spec,
                capture.as_ref(),
                placement_profile,
                model_family,
                None,
                installed,
            );
        }
    } else if spec
        .slot_obligations
        .iter()
        .any(|o| o.physical_capture.is_some())
    {
        bail!("physical captures require a declared circuit");
    }
    anyhow::ensure!(placement_profile.is_none(), "measured circuit placement requires physical slot-group captures; the single-slot category fitter cannot realize that allocation");
    let mut obligations = resolve_filtered_obligations(&spec, plan, stratum_filter)?;
    let scaffold_guard_outcomes = resolve_stance_obligations(input_json, &spec, capture.as_mut(), &mut obligations)?;
    fold_obligation_inline_fit_vectors_into_sidecar_receipt(
        capture.as_mut().map(|capture| &mut capture.receipt),
        &obligations,
        spec.use_strict_pre_divergence_cursors,
        &spec.sibling_pairs,
    )?;
    let sc_mats = capture.as_ref().map(|capture| capture.matrices.as_ref());
    let sc_rcpt = capture.as_ref().map(|capture| &capture.receipt);
    let mut geom = hydrate_top_level_geometry(
        &spec,
        plan,
        model_family.as_deref(),
        allow_synthetic,
        &obligations,
        sc_mats,
    )?;
    if has_stance {
        geom.w_u_top_basis = stance_capture::load_checkpoint_wu_top(
            installed,
            geom.hidden_dim,
            allow_synthetic || spec.allow_synthetic_fixture_targets,
        )?;
    }
    let (mut compiled, mut exact_zero_all) =
        compile_obligation_records(&spec, &geom, sc_mats, &obligations, &BTreeMap::new(), dom_exact_zero)?;
    if has_stance {
        for rec in &mut compiled {
            if rec.obligation.contrastive_stance.is_some() {
                let _ = realize_and_audit_stance_sod_pair(rec, geom.q_protected.as_ref())?;
            }
        }
        exact_zero_all = compiled.iter().all(|c| c.req_exact_zero && c.audit.exact_zero_ok);
    }

    let is_native = matches!(
        plan.placement,
        CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::NativeSlotReplace
        }
    );
    let (blocks, base_inter) =
        hydrate_native_blocks_and_base_inter(&spec, sc_mats, geom.hidden_dim, geom.convention)?;
    let is_qwen3_vocab = model_family
        .as_deref()
        .and_then(|f| portia_core::ModelFamily::parse_flexible(f).ok())
        .is_some_and(|mf| mf.is_qwen3());

    let real_mean_pos_firing = compiled.iter().map(|c| c.mean_pos_firing).sum::<f64>()
        / (compiled.len().max(1) as f64);
    let audits: Vec<SlotPostBf16Audit> = compiled.iter().map(|c| c.audit.clone()).collect();
    let dev_neg_summary = summarize_dev_neg_audits(&audits);
    let neg_rows_checked: usize = compiled
        .iter()
        .map(|c| {
            c.off_mat.as_ref().map_or(0, StateMatrix::nrows)
                + c.dev_neg_mat.as_ref().map_or(0, StateMatrix::nrows)
        })
        .sum();
    let bisim_opt = (!compiled.is_empty()
        && compiled
            .iter()
            .all(|c| c.off_mat.is_some() || c.dev_neg_mat.is_some()))
    .then(|| build_bisimulation_receipt(geom.hidden_dim, &audits, neg_rows_checked));
    let bisim_ok = bisim_opt
        .as_ref()
        .is_some_and(WireBisimulationReceipt::bisimulation_holds);

    let (
        manifest,
        widened_emitted,
        native_emitted,
        annotations,
        sham_control,
        ab_controls,
        native_layer_slots,
        obligation_native_slot_indices,
    ) = if is_native {
        let out = emit_native_slot_replacement_bundle(&NativeEmitParams {
            placement_profile: placement_profile.as_ref(),
            spec: &spec,
            plan,
            model_family: &model_family,
            sc_rcpt,
            hidden_dim: geom.hidden_dim,
            base_inter,
            is_qwen3_vocab,
            q_protected: geom.q_protected.as_ref(),
            bisim_opt: &bisim_opt,
            dev_neg_summary,
            blocks: &blocks,
            compiled: &compiled,
        })?;
        (
            out.manifest,
            0,
            out.native_replaced_slots,
            out.annotations,
            out.sham_c1,
            out.slot_ablations,
            out.layer_selected_slots,
            out.obligation_native_slot_indices,
        )
    } else {
        let out = emit_widened_or_dynamic_bundle(
            placement_profile.as_ref(),
            &spec,
            plan,
            &model_family,
            sc_rcpt,
            &geom,
            base_inter,
            is_qwen3_vocab,
            bisim_opt,
            dev_neg_summary,
            &compiled,
        )?;
        (
            out.manifest,
            out.widened_slots,
            0,
            out.annotations,
            out.sham_c1,
            out.slot_ablations,
            BTreeMap::new(),
            vec![None; compiled.len()],
        )
    };

    let lp_out_opt = if let Some(ref lpo) = spec.emit_label_permuted_out {
        Some(emit_label_permuted_control_bundle(&LabelPermutedBundleParams {
            spec: &spec,
            stratum_filter,
            hidden_dim: geom.hidden_dim,
            base_inter,
            is_native,
            is_qwen3_vocab,
            q_protected: geom.q_protected.as_ref(),
            real_mean_pos_firing,
            compiled: &compiled,
            blocks: &blocks,
            native_layer_slots: &native_layer_slots,
            obligation_native_slot_indices: &obligation_native_slot_indices,
            active_manifest: &manifest,
            lpo,
        })?)
    } else {
        None
    };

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

    Ok(NativeRealization {
        scaffold_guard_outcomes,
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.into(),
        model_family,
        placement_kind: placement_kind.into(),
        widened_slots: widened_emitted,
        native_replaced_slots: native_emitted,
        annotations,
        source_sha256: String::new(),
        fit_knobs_sha256: None,
        installed_sha256: None,
        pending_headwinds: Vec::new(),
        realized_groups: Default::default(),
        controls: sham_control.into_iter().chain(ab_controls).chain(lp_out_opt).collect(),
        bisimulation_holds: bisim_ok,
        exact_bf16_zero_verified: exact_zero_all,
        dev_neg_max_gate_bf16: dev_neg_summary.map(|(mg, _, _)| mg),
        dev_neg_exact_zero_fraction: dev_neg_summary.map(|(_, zf, _)| zf),
        manifest,
    })
}
