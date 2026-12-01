//! Bind named, checksummed activation tensors to the actual circuit before physical lowering.
use super::native_replace::hydrate_native_blocks_and_base_inter;
use super::spec::{
    BoundCapture, NativeRealization, CategoryCompileOptions,
};
use crate::ir::lowered_plan::{
    organ_tag, CircuitPlacementKind, LoweredCircuitPlan, StaticPlacementMode,
    CIRCUIT_PLAN_V2_SCHEMA_VERSION,
};
use crate::ir::{regalloc::RegisterAllocationPlan, Circuit, Organ, TriggerHandle};
use crate::cartridge_compile::gpu_fit::PreparedFit;
use std::path::Path;
use crate::lowering::{
    compile_circuit, AxisCapture, CaptureRegistry, LocusCapture, ModelGeometryTables,
};
use crate::numerics::StateMatrix;
use crate::solvers::{
    mlp::{headwind::HeadwindEvidence, margin::MarginAssistCapture},
    swiglu::ternary::CursorPolarity,
};
use anyhow::{bail, ensure, Context, Result};
use portia_core::{LayerIndex, MountPolicy};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
};

/// Matrix names in the bound activation sidecar, plus the actual precursor layers
/// mounted during capture. Every physical leaf names its own evidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CategoryCircuitEvidence {
    pub on_cursor_pre_mlp: String,
    pub pivot_residuals: String,
    /// Name of a singleton direction matrix in the signed capture archive.
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub target_direction: Option<String>,
    pub off_cursor_pre_mlp: String,
    pub captured_after_layers: BTreeSet<LayerIndex>,
    #[serde(default)]
    pub polarities: Vec<CursorPolarity>,
    #[serde(default)]
    pub passed_twin_pre_mlp: Option<String>,
    #[serde(default)]
    pub passed_twin_residuals: Option<String>,
    #[serde(default)]
    pub headwind: Option<HeadwindEvidence>,
    #[serde(default)]
    pub margin_assist: Option<MarginAssistCapture>,
}

pub(super) fn needs_physical(c: &Circuit) -> bool {
    match c {
        Circuit::Wire(w) => !matches!(
            (w.organ(), w.trigger()),
            (Organ::ResidualRotation { .. }, TriggerHandle::Locus(_))
        ),
        Circuit::Seq(..) | Circuit::Inhibit { .. } => true,
        Circuit::Parallel(l, r) => needs_physical(l) || needs_physical(r),
        Circuit::Scoped { inner, .. } => needs_physical(inner),
        Circuit::Mounted { span, inner } => span.mode_grammar.is_some() || needs_physical(inner),
    }
}

/// Reuse the placement and exact group IDs from the complete mixed-fit program.
pub fn realize_native_groups(input: &Path, prepared: &PreparedFit, group_ids: &BTreeSet<usize>, installed: &Path) -> Result<NativeRealization> {
    let source = std::fs::read_to_string(input)?;
    ensure!(format!("{:x}", Sha256::digest(source.as_bytes())) == prepared.request.source_sha256, "native and numerical inputs differ");
    let spec: super::CategoryV2CompileInputSpec = serde_json::from_str(&source)?;
    realize_bound_native_groups(input,&source,spec.plan.lowered(),Some(&spec.plan.lowered().domain_spec),&spec.options,prepared,group_ids,installed)
}

/// Domain-independent physical realization, using the exact allocation computed
/// by the numerical frontend and the archive bound by the same signed plan.
#[allow(clippy::too_many_arguments)]
pub fn realize_bound_native_groups<D:Clone>(input:&Path,source:&str,plan:&LoweredCircuitPlan<D>,category_domain:Option<&crate::ir::CircuitDomainSpec>,options:&CategoryCompileOptions,prepared:&PreparedFit,group_ids:&BTreeSet<usize>,installed:&Path)->Result<NativeRealization>{
    ensure!(format!("{:x}",Sha256::digest(source.as_bytes()))==prepared.request.source_sha256,"native source differs from the fitting request");
    let mut plan=plan.clone();
    ensure!(super::verify_installed_category(options, &plan, installed)?==prepared.base_intermediate_size,"native checkpoint width differs from allocation");
    let topology = plan.topology.as_ref().context("missing checkpoint topology")?;
    ensure!(topology.compatibility == prepared.request.checkpoint.compatibility
        && options.checkpoint_revision.as_ref() == Some(&prepared.request.checkpoint.revision),
        "mixed numerical and native checkpoint identities differ");
    let model_family = Some(topology.compatibility.canonical_model_family().to_owned());
    let mut capture = super::bind_sidecar_if_present(input, options, &plan)?.context("missing native physical sidecar")?;
    ensure!(capture.receipt.logical_capture_sha256 == prepared.request.capture.logical_sha256
        && capture.receipt.raw_safetensors_sha256 == prepared.request.capture.sha256,
        "native and numerical sidecar bindings differ");
    // The authenticated preparation already resolved and checked this schedule. Reopening its
    // JSON legitimately mints new locus handles; keep both the physical tree and its schedule.
    plan.capture_stages = prepared.circuit.capture_plan()?.stages;
    plan.circuit = Some(prepared.circuit.clone());
    ensure!(!group_ids.is_empty(), "empty native category group selection");
    ensure!(spec.options.emit_sham_c1_out.is_none() && spec.options.emit_slot_ablations_dir.is_none()
        && spec.options.emit_label_permuted_out.is_none() && spec.options.vocab_patches.is_empty(),
        "mixed groups require organ-specific controls and cannot absorb auxiliary vocabulary edits");
    let physical_rules = prepared.circuit.capture_plan()?.candidates;
    let mut stance = BTreeSet::new();
    let mut physical = BTreeSet::new();
    for &id in group_ids {
        let group = prepared.allocation.coalesced_groups.get(id).filter(|g| g.group_id==id).context("unknown allocated native group")?;
        let [index] = group.member_wire_indices.as_slice() else {bail!("native realization requires a single declared leaf per group")};
        let name = &physical_rules.get(*index).context("missing allocated circuit leaf")?.rule;
        let ob = options.slot_obligations.iter().find(|ob| &ob.obligation_id==name).context("missing native stage obligation")?;
        match (&ob.contrastive_stance,&ob.physical_capture) {
            (Some(_), None) => { stance.insert(id); }
            (None, Some(_)) => { physical.insert(id); }
            _ => bail!("native stage {name} requires exactly one physical or stance capture"),
        }
    }
    let mut direct = if physical.is_empty() { None } else {
        Some(emit(&source, &plan, options, Some(&capture), None, model_family, Some((&prepared.allocation, &physical,installed)))?)
    };
    let mut candidate = if stance.is_empty() {
        direct.take().context("missing physical realization")?
    } else {
        let mut projected = super::stance_capture::realize_allocated_stances(input, &plan, category_domain.context("contrastive stance requires a declared category domain")?,options, &mut capture, prepared, &stance)?;
        if let Some(direct) = direct {
            join_physical_stance(&mut projected, direct)?;
        }
        projected
    };
    ensure!(&candidate.realized_groups == group_ids && candidate.manifest.base_intermediate_size == prepared.base_intermediate_size
        && candidate.manifest.widened_slots == prepared.widened_slots, "native realization differs from the global allocation");
    candidate.source_sha256.clone_from(&prepared.request.source_sha256);
    candidate.installed = true;
    Ok(candidate)
}

/// Combine the measured DC gates with the additional native organ audits. The
/// caller still verifies cross-stage interference on the final fitted executable.
fn join_physical_stance(stance: &mut NativeRealization, physical: NativeRealization) -> Result<()> {
    ensure!(stance.realized_groups.is_disjoint(&physical.realized_groups)
        && stance.manifest.base_intermediate_size == physical.manifest.base_intermediate_size
        && stance.manifest.widened_slots == physical.manifest.widened_slots,
        "native stage selections or their checkpoint geometry conflict");
    let joined = &mut stance.manifest;
    let native = physical.manifest;
    ensure!(native.vocab_patches.is_empty() && native.banks.is_empty(), "permanent stance requires static physical siblings");
    for (layer, slots) in native.permanent_static {
        let entries = joined.permanent_static.entry(layer).or_default();
        entries.extend(slots);
        entries.sort_by_key(|entry|entry.slot_lo);
        ensure!(entries.windows(2).all(|w|w[0].slot_hi <= w[1].slot_lo), "overlapping native and stance slot ranges");
    }
    joined.native_slot_replacements.extend(native.native_slot_replacements);
    joined.pin_intents.extend(native.pin_intents);
    for (mode, grammar) in native.mode_grammars {
        ensure!(joined.mode_grammars.get(&mode).is_none_or(|g|g==&grammar), "conflicting native grammars");
        joined.mode_grammars.insert(mode,grammar);
    }
    if let Some(physical_audit)=native.bisimulation_receipt {
        ensure!(!physical_audit.headwind_audits.is_empty() || !physical_audit.margin_assists.is_empty(), "unrecognized physical group evidence");
        let audit = joined.bisimulation_receipt.as_mut().context("missing scoped stance gate audit")?;
        audit.total_leaves_verified += physical_audit.total_leaves_verified;
        audit.positive_rows_checked += physical_audit.positive_rows_checked;
        audit.negative_rows_checked += physical_audit.negative_rows_checked;
        audit.max_negative_swiglu_leak_l2 = audit.max_negative_swiglu_leak_l2.max(physical_audit.max_negative_swiglu_leak_l2);
        audit.leak_ceiling = audit.leak_ceiling.min(physical_audit.leak_ceiling);
        audit.headwind_audits.extend(physical_audit.headwind_audits);
        audit.margin_assists.extend(physical_audit.margin_assists);
    }
    joined.seal_physical_executable()?;
    joined.verify_compiled_circuit_integrity()?;
    stance.realized_groups.extend(physical.realized_groups);
    stance.native_replaced_slots += physical.native_replaced_slots;
    stance.bisimulation_holds = joined.pin_intents.is_empty() && joined.bisimulation_receipt.as_ref().is_some_and(|r|r.bisimulation_holds());
    stance.exact_bf16_zero_verified = false;
    Ok(())
}

pub(super) fn emit<D>(
    source: &str,
    plan: &LoweredCircuitPlan<D>,
    options: &CategoryCompileOptions,
    capture: Option<&BoundCapture>,
    profile: Option<crate::ir::PlacementProfileReceipt>,
    model_family: Option<String>,
    selected: Option<(&RegisterAllocationPlan, &BTreeSet<usize>, &Path)>,
) -> Result<NativeRealization> {
    ensure!(options.emit_sham_c1_out.is_none() && options.emit_label_permuted_out.is_none() && options.emit_slot_ablations_dir.is_none(),
        "physical circuit requires organ-specific controls; category single-slot control generation is unavailable");
    ensure!(
        selected.is_some() || options.write_scale == super::spec::default_write_scale()
            && options.sibling_pairs.is_empty()
            && options.twin_family_groups.is_empty()
            && !options.use_strict_pre_divergence_cursors
            && options.target_layer.is_none()
            && options.target_readout_vector.is_empty()
            && options.promote_unembed.is_none()
            && options.suppress_unembed.is_none()
            && options.protected_subspace_rows.is_empty()
            && options.stock_pass_off_activations.is_empty()
            && !options.pos0_is_off_state
            && options.unnormalized_residual_norm.is_none()
            && options.min_positive_gate_margin.is_none()
            && options.pair_midpoint_gate_deflation.is_none()
            && options.pair_midpoint_nullspace_rank.is_none()
            && !options.protect_stock_pass_stems
            && options.universal_positive_w_up_carrier.is_none()
            && options.norm_gram_whiten_lambda.is_none()
            && options.norm_weight.is_empty(),
        "physical circuit cannot apply single-slot category geometry or controls"
    );
    let circuit = plan.circuit.as_ref().context("missing physical circuit")?;
    let stages = circuit.capture_plan()?;
    ensure!(
        plan.capture_stages.is_empty() || plan.capture_stages == stages.stages,
        "declared capture stages disagree with physical circuit"
    );
    let computed;
    let allocations = if let Some((allocation, _,_)) = selected {
        allocation
    } else {
        computed = crate::ir::regalloc::allocate_neural_registers(circuit, usize::MAX)?;
        &computed
    };
    let selected_leaves = || stages.candidates.iter().zip(&allocations.allocated_wires)
        .filter(|(_, a)| selected.is_none_or(|(_, groups,_)| groups.contains(&a.coalesce_group_id)));
    let supplied: BTreeMap<_, _> = options
        .slot_obligations
        .iter()
        .filter(|ob| ob.physical_capture.is_some())
        .map(|ob| (ob.obligation_id.as_str(), ob))
        .collect();
    ensure!(
        stages.candidates.len() == allocations.allocated_wires.len(),
        "capture and allocation disagree on circuit leaf count"
    );
    // Validate each leaf before reading any tensor or publishing an artifact.
    for (candidate, alloc) in selected_leaves() {
        ensure!(
            candidate.trigger == alloc.wire.trigger()
                && candidate.sites.len() == 1
                && candidate.sites[0].layer.get() == alloc.host_mlp_layer
                && supplied
                    .get(candidate.rule.as_str())
                    .and_then(|ob| ob.physical_capture.as_ref())
                    .is_some(),
            "circuit leaf {} ({}) requires its own physical_capture",
            candidate.rule,
            organ_tag(alloc.wire.organ())
        );
    }
    ensure!(
        supplied.len() == options.slot_obligations.iter().filter(|o|o.physical_capture.is_some()).count()
            && (selected.is_some() || supplied.len() == options.slot_obligations.len())
            && supplied.len() == selected_leaves().count(),
        "every declared circuit leaf must have one uniquely named physical obligation"
    );
    let bound = capture.context("physical circuit requires a checksummed activation sidecar")?;
    ensure!(
        !plan.sidecar_bindings.is_empty() || options.activations_safetensors_sha256.is_some()
            || options.activations_logical_sha256.is_some(),
        "physical circuit requires an expected activation sidecar digest");
    let (capacity, placement_kind) = match &plan.placement {
        CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::WidenedMlp { widened_slots },
        } => (*widened_slots, "widened_mlp"),
        CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::NativeSlotReplace,
        } => (0, "native_slot_replace"),
        CircuitPlacementKind::DynamicRuntimeSpan => (
            options
                .widened_slots
                .context("dynamic physical circuit requires declared widened_slots")?,
            "dynamic_runtime_span",
        ),
        other => bail!("physical circuit cannot be emitted by placement {other:?}"),
    };
    ensure!(options.widened_slots.is_none_or(|n| n == capacity), "widened_slots conflicts with circuit placement");
    let matrix = |name: &str| -> Result<StateMatrix> {
        let rows = bound
            .matrices
            .get(name)
            .with_context(|| format!("missing physical capture tensor {name:?}"))?;
        Ok(StateMatrix::from_rows(
            "category physical circuit capture",
            rows,
        )?)
    };
    let mut registry = CaptureRegistry::new();
    let mut bound_sites = BTreeMap::new();
    let mut margin_by_site = BTreeMap::new();
    let mut width = None;
    for (leaf, alloc) in selected_leaves() {
        let ob = supplied[leaf.rule.as_str()];
        let layer = LayerIndex::new(alloc.host_mlp_layer);
        let mount = ob
            .mount
            .as_ref()
            .map_or(MountPolicy::PermanentStatic, super::MountTarget::policy);
        ensure!(
            mount == alloc.span.mount && ob.layer_idx == layer.get(),
            "physical obligation {} differs from the declared layer or mount",
            leaf.rule
        );
        let physical_only = super::spec::CategorySlotObligationSpec {
            obligation_id: ob.obligation_id.clone(),
            layer_idx: ob.layer_idx,
            mount: ob.mount.clone(),
            physical_capture: ob.physical_capture.clone(),
            ..Default::default()
        };
        ensure!(
            ob == &physical_only,
            "physical obligation {} also specifies single-slot category inputs",
            leaf.rule
        );
        let ev = ob
            .physical_capture
            .as_ref()
            .context("missing physical capture")?;
        ensure!(
            ev.headwind.is_some() == matches!(alloc.wire.organ(), Organ::DampHeadwind { .. })
                && ev.passed_twin_pre_mlp.is_some() == ev.headwind.is_some()
                && ev.passed_twin_residuals.is_some() == ev.headwind.is_some()
                && ev.margin_assist.is_some()
                    == matches!(alloc.wire.organ(), Organ::MarginAssist { .. }),
            "physical evidence differs from declared organ {}",
            leaf.rule
        );
        let on = matrix(&ev.on_cursor_pre_mlp)?;
        let residual = matrix(&ev.pivot_residuals)?;
        let off = matrix(&ev.off_cursor_pre_mlp)?;
        let d = *width.get_or_insert(on.hidden_dim());
        ensure!(
            on.hidden_dim() == d
                && residual.hidden_dim() == d
                && off.hidden_dim() == d
                && on.nrows() == residual.nrows(),
            "physical tensor rows/widths differ for {}",
            leaf.rule
        );
        if let Some(name) = &ev.target_direction {
            ensure!(matches!(alloc.wire.organ(), Organ::ResidualRotation {..} | Organ::MarginAssist {..} | Organ::DampHeadwind {..}),
                "unexpected delegated direction for {}",leaf.rule);
            let target = matrix(name)?;
            ensure!(target.nrows()==1 && target.hidden_dim()==d,"physical direction for {} must be a single checkpoint-width row",leaf.rule);
            registry.bind_target_direction(&alloc.label,layer,target.row(0).to_vec())?;
        }
        let expected_stage = stages.stages.iter()
            .find(|stage| stage.triggers.contains(&(alloc.wire.trigger(), layer)))
            .context("missing physical circuit capture stage")?;
        ensure!(ev.captured_after_layers == expected_stage.upstream_mounted_layers,
            "captured precursor layers disagree with declared circuit leaf {}", leaf.rule);
        let stage = ev.captured_after_layers.iter().copied();
        let identity = (
            &ev.on_cursor_pre_mlp,
            &ev.pivot_residuals,
            &ev.off_cursor_pre_mlp,
            &ev.captured_after_layers,
            &ev.polarities,
        );
        if let Some(previous) = bound_sites.insert((alloc.wire.trigger(), layer), identity) {
            ensure!(
                previous == identity,
                "conflicting measured tensors for one circuit trigger and site"
            );
        }
        match alloc.wire.trigger() {
            TriggerHandle::Locus(l) => {
                ensure!(
                    ev.polarities.is_empty(),
                    "unipolar locus cannot consume axis polarities"
                );
                registry.bind_locus(
                    l,
                    LocusCapture::new(layer, on, residual.clone(), off.clone(), Default::default())
                        .after_upstream_layers(stage),
                );
            }
            TriggerHandle::Axis(a) => {
                registry.bind_axis(
                    a,
                    AxisCapture::try_new(
                        layer,
                        on,
                        ev.polarities.clone(),
                        residual.clone(),
                        off.clone(),
                        Default::default(),
                    )?
                    .after_upstream_layers(stage),
                );
            }
        }
        match alloc.wire.organ() {
            Organ::DampHeadwind { passed_twin, .. } => {
                let passed = matrix(ev.passed_twin_pre_mlp.as_deref().context("missing passing twin capture")?)?;
                let passed_residuals = matrix(ev.passed_twin_residuals.as_deref().context("missing passing twin residuals")?)?;
                ensure!(passed.hidden_dim() == d && passed_residuals.hidden_dim() == d
                    && passed.nrows() == passed_residuals.nrows() && passed.nrows() == residual.nrows(),
                    "passing twin physical capture dimensions disagree with failed worlds");
                ensure!(!stages.all_triggers.contains(&(TriggerHandle::Locus(*passed_twin), layer)),
                    "passing twin cannot override a circuit trigger");
                registry.bind_locus(*passed_twin,
                    LocusCapture::new(layer, passed, passed_residuals, off, Default::default())
                        .after_upstream_layers(ev.captured_after_layers.iter().copied()));
                let headwind = ev.headwind.clone().context("missing paired-world headwind evidence")?;
                registry.bind_headwind(alloc.wire.trigger(), layer, headwind.bind(&bound.matrices, layer)?);
            }
            Organ::MarginAssist { .. } => {
                let envelope = ev.margin_assist.as_ref().context("missing margin readouts")?;
                if let Some(previous) = margin_by_site.insert((alloc.wire.trigger(), layer), envelope) {
                    ensure!(previous == envelope, "conflicting margin readouts at one circuit trigger and site");
                }
                if let Some((_,_,dir))=selected.filter(|_|envelope.homogeneous_rail.is_some()) {
                    registry.bind_installed_margin_assist(alloc.wire.trigger(),layer,envelope.clone(),dir)?;
                } else {registry.bind_model_margin_assist(alloc.wire.trigger(), layer, envelope.clone(),model_family.as_deref())?;}
            }
            Organ::PinIntent { .. } | Organ::ResidualRotation { .. } => {}
            Organ::EpistemicStamp{..}|Organ::EpistemicRead{..}|Organ::SubmergedPointer{actuation:crate::ir::PointerActuation::FocusHeadGates{..},..}|Organ::DeltaNetControl{..} if selected.is_some()=>{}
            other => bail!(
                "physical category leaf {} needs {} checkpoint geometry that is absent from the category capture",
                leaf.rule, organ_tag(other)
            ),
        }
    }
    let convention =
        super::spec::resolve_rmsnorm_convention(options, plan, model_family.as_deref())?;
    let (blocks, base) = hydrate_native_blocks_and_base_inter(
        options,
        Some(&bound.matrices),
        width.context("empty physical circuit")?,
        convention,
    )?;
    let mut geometry = ModelGeometryTables {
        model_id: model_family
            .clone()
            .context("physical circuit requires model family")?,
        base_intermediate_size: base,
        widened_slot_capacity: capacity,
        downstream_mlps: blocks.into_iter().map(|(l, b)| (l, b.block)).collect(),
        ..Default::default()
    };
    if let Some((_,_,dir))=selected {
        use crate::numerics::checkpoint::{io,qwen_config::QwenCheckpointConfig,wu_svd};
        let config=QwenCheckpointConfig::from_checkpoint_dir(dir)?;
        let layout=io::resolve_checkpoint_layout(dir,&config)?;
        let mut mlps=BTreeSet::new();let mut gqas=BTreeSet::new();let mut deltas=BTreeSet::new();
        for (_,alloc) in selected_leaves(){match alloc.wire.organ(){
            Organ::DampHeadwind{layer,..}=>{mlps.insert(layer.get());},
            Organ::SubmergedPointer{window,..}=>{gqas.insert(window.target_gqa().get());},
            Organ::EpistemicStamp{bus,..}|Organ::EpistemicRead{bus,..}=>{gqas.insert(bus.window().target_gqa().get());},
            Organ::DeltaNetControl{window,..}=>{deltas.insert(window.target_deltanet().get());},
            _=>{}
        }}
        if !gqas.is_empty() || !deltas.is_empty(){geometry.w_u_top_basis=Some(wu_svd::load_w_u_top_singular_subspace_with_layout(dir,96,&layout,convention)?);}
        for layer in mlps{
            let native=io::load_downstream_swiglu_block_with_convention(dir,&layout.layer_prefix,layer,convention)?;
            if let Some(raw)=geometry.downstream_mlps.insert(layer,native.clone()){ensure!(raw.w_gate.as_slice()==native.w_gate.as_slice() && raw.w_up.as_slice()==native.w_up.as_slice() && raw.w_down_cols.as_slice()==native.w_down_cols.as_slice() && raw.post_attn_norm_scale==native.post_attn_norm_scale,"native fit source conflicts with installed MLP {layer}");}
        }
        for layer in gqas{geometry.gqa_layers.insert(layer,io::load_qwen35_gqa_pointer_layer(dir,layer,config.partial_rotary_factor)?);}
        for layer in deltas{geometry.deltanet_layers.insert(layer,io::load_qwen35_deltanet_layer(dir,layer)?);}
    }
    registry.selected_placement=profile;
    let mut manifest = match selected {
        Some((plan, groups,_)) => crate::lowering::realize_allocated_native_groups(plan, groups, &registry, &geometry)?,
        None => compile_circuit(circuit, &registry, &geometry)?,
    }.manifest;
    manifest.checkpoint_compatibility = plan.topology.as_ref().map(|t| t.compatibility.clone());
    if let Some(header) = &mut manifest.header {
        let mut digest = Sha256::new();
        digest.update(b"portia_category_physical_capture_v1");
        digest.update(bound.receipt.logical_capture_sha256.as_bytes());
        // The exact authored file preserves named wire aliases across parses.
        digest.update(Sha256::digest(source.as_bytes()));
        header.capture_sha256 = Some(format!("{:x}", digest.finalize()));
        header
            .checkpoint_revision
            .clone_from(&options.checkpoint_revision);
    }
    ensure!(
        options.vocab_patches.is_empty(),
        "physical circuit captures do not certify auxiliary vocabulary edits"
    );
    manifest.verify_schema_integrity_allowing_identity()?;
    let native_replaced_slots = manifest
        .native_slot_replacements
        .iter()
        .map(|n| n.slot_indices.len())
        .sum();
    let bisimulation_holds = manifest.pin_intents.is_empty()
        && manifest
            .bisimulation_receipt
            .as_ref()
            .is_some_and(|r| r.bisimulation_holds());
    let mut annotations = serde_json::Map::new();
    annotations.insert("placement_kind".into(), placement_kind.into());
    Ok(NativeRealization {
        scaffold_guard_outcomes: BTreeMap::new(),
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.into(),
        model_family,
        placement_kind: placement_kind.into(),
        widened_slots: capacity,
        native_replaced_slots,
        source_sha256: String::new(),
        installed: false,
        realized_groups: selected.map_or_else(|| allocations.coalesced_groups.iter().map(|g|g.group_id).collect(), |(_, ids,_)| ids.clone()),
        annotations,
        controls: vec![],
        bisimulation_holds,
        exact_bf16_zero_verified: false,
        dev_neg_max_gate_bf16: None,
        dev_neg_exact_zero_fraction: None,
        manifest,
    })
}

#[cfg(test)]
mod tests;
