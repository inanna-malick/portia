//! Rebuild each native group from its own physically observed predecessor installation.
use super::*;
use crate::cartridge_compile::gpu_fit::FitEvidence;
use crate::ir::regalloc::AllocatedWireLeaf;
use crate::lowering::StageEvidenceArchive;

pub fn registered_leaf(evidence: &FitEvidence, leaf: &AllocatedWireLeaf) -> bool {
    let has_stage = evidence.stages.contains_key(&leaf.label)
        || leaf
            .wire
            .leaf_name()
            .is_some_and(|name| evidence.stages.contains_key(name));
    match leaf.wire.organ() {
        Organ::MarginAssist { .. } => evidence.receiver_rails.contains_key(&leaf.label),
        Organ::DampHeadwind { .. } => {
            evidence.post_think_readouts.contains_key(&leaf.label)
                || evidence
                    .physical_histories
                    .entry_headwinds
                    .contains_key(&leaf.label)
        }
        Organ::DeltaNetControl { .. } => has_stage,
        Organ::SubmergedPointer {
            actuation:
                crate::ir::PointerActuation::FocusHeadGates { .. }
                | crate::ir::PointerActuation::AutoCloakCopyHeads { .. },
            ..
        } => has_stage,
        Organ::SubmergedPointer {
            actuation:
                crate::ir::PointerActuation::GazePull { .. }
                | crate::ir::PointerActuation::CoupledGazeAndGate { .. }
                | crate::ir::PointerActuation::AttendNaturalKeys { .. },
            ..
        }
        | Organ::ResidualRotation { .. }
        | Organ::PhaseCarrier { .. }
        | Organ::ReflexGateClamp { .. }
        | Organ::PinIntent { .. }
        | Organ::EpistemicStamp { .. }
        | Organ::EpistemicRead { .. } => false,
    }
}
pub(super) fn installed_geometry<'a>(
    geometry: &mut ModelGeometryTables,
    dir: &Path,
    convention: portia_core::RmsNormWeightConvention,
    leaves: impl IntoIterator<Item = &'a AllocatedWireLeaf>,
) -> Result<()> {
    use crate::numerics::checkpoint::{io, qwen_config::QwenCheckpointConfig, wu_svd};
    let config = QwenCheckpointConfig::from_checkpoint_dir(dir)?;
    let layout = io::resolve_checkpoint_layout(dir, &config)?;
    let mut mlps = BTreeSet::new();
    let mut gqas = BTreeSet::new();
    let mut deltas = BTreeSet::new();
    for alloc in leaves {
        match alloc.wire.organ() {
            Organ::DampHeadwind { layer, .. } => {
                mlps.insert(layer.get());
            }
            Organ::SubmergedPointer { window, .. } => {
                gqas.insert(window.target_gqa().get());
            }
            Organ::EpistemicStamp { bus, .. } | Organ::EpistemicRead { bus, .. } => {
                gqas.insert(bus.window().target_gqa().get());
            }
            Organ::DeltaNetControl { window, .. } => {
                deltas.insert(window.target_deltanet().get());
            }
            Organ::ReflexGateClamp { target, .. } => {
                mlps.insert(target.target_mlp().get());
            }
            Organ::MarginAssist { .. }
            | Organ::ResidualRotation { .. }
            | Organ::PhaseCarrier { .. }
            | Organ::PinIntent { .. } => {}
        }
    }
    if !gqas.is_empty() || !deltas.is_empty() || config.num_hidden_layers > 1 {
        let wu_rank = 96.min((config.d_model / 8).max(1));
        geometry.w_u_top_basis = Some(
            wu_svd::load_w_u_top_singular_subspace_with_layout(
                dir, wu_rank, &layout, convention,
            )?
            .with_all_priority(),
        );
    }
    for layer in mlps {
        let native = io::load_downstream_swiglu_block_with_convention(
            dir,
            &layout.layer_prefix,
            layer,
            convention,
        )?;
        if let Some(raw) = geometry.downstream_mlps.get(&layer) {
            ensure!(
                raw.w_gate.as_slice() == native.w_gate.as_slice()
                    && raw.w_up.as_slice() == native.w_up.as_slice()
                    && raw.w_down_cols.as_slice() == native.w_down_cols.as_slice()
                    && raw.post_attn_norm_scale == native.post_attn_norm_scale,
                "native fit source conflicts with installed MLP {layer}"
            );
        } else {
            geometry.downstream_mlps.insert(layer, native);
        }
    }
    for layer in gqas {
        geometry.gqa_layers.insert(
            layer,
            io::load_qwen35_gqa_pointer_layer(dir, layer, config.partial_rotary_factor)?,
        );
    }
    for layer in deltas {
        geometry
            .deltanet_layers
            .insert(layer, io::load_qwen35_deltanet_layer(dir, layer)?);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn realize<D>(
    source: &[u8; 32],
    plan: &LoweredCircuitPlan<D>,
    options: &CategoryCompileOptions,
    capture: &BoundCapture<'_>,
    prepared: &PreparedFit,
    groups: &BTreeSet<usize>,
    installed: &Path,
    archive: &StageEvidenceArchive,
) -> Result<NativeRealization> {
    let topology = plan
        .topology
        .as_ref()
        .context("native realization requires its actual checkpoint topology")?;
    let family = topology.compatibility.canonical_model_family();
    let mut geometry = ModelGeometryTables {
        model_id: family.into(),
        base_intermediate_size: prepared.base_intermediate_size,
        widened_slot_capacity: prepared.widened_slots,
        ..Default::default()
    };
    installed_geometry(
        &mut geometry,
        installed,
        topology.rmsnorm_convention,
        prepared
            .allocation
            .allocated_wires
            .iter()
            .filter(|w| groups.contains(&w.coalesce_group_id)),
    )?;
    let mut stages = Vec::new();
    for stage in &archive.stages {
        let selected: BTreeSet<_> = groups
            .intersection(&stage.receiver_groups)
            .copied()
            .collect();
        let Some(first) = selected.first() else {
            continue;
        };
        let (observed, _, _) = archive.stage_observation(
            &prepared.circuit,
            &prepared.allocation,
            *first,
            crate::lowering::StagePass::Predecessors,
            &prepared.stage_directory,
            &prepared.request.plan_sha256,
            topology.compatibility.checkpoint_config_sha256(),
        )?;
        let mut registry = observed.registry;
        for &id in &selected {
            let group = &prepared.allocation.coalesced_groups[id];
            let layer = LayerIndex::new(group.host_mlp_layer);
            if let Some(margin) = registry
                .margin_assists
                .get(&(group.trigger, layer))
                .filter(|m| m.homogeneous_rail.is_some())
                .cloned()
            {
                let w = margin
                    .homogeneous_rail
                    .as_ref()
                    .context("missing rail witness")?;
                ensure!(
                    crate::export_safetensors::receiver_rail_capture_layer(
                        &prepared.source_directory,
                        w
                    )? == layer,
                    "rail observation belongs to another measured layer"
                );
                registry.bind_installed_margin_assist(group.trigger, layer, margin, installed)?;
            }
        }
        stages.push((selected, registry));
    }
    let scopes = stages.iter().map(|(ids, r)| (ids, r)).collect::<Vec<_>>();
    ensure!(
        stages
            .iter()
            .flat_map(|(ids, _)| ids.iter().copied())
            .collect::<BTreeSet<_>>()
            == *groups,
        "stage archive lacks an allocated native group"
    );
    let manifest =
        crate::lowering::realize_native_stage_groups(&prepared.allocation, &scopes, &geometry)?
            .manifest;
    let placement_kind = match &plan.placement {
        CircuitPlacementKind::DynamicRuntimeSpan => "dynamic_runtime_span",
        CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::WidenedMlp { .. },
        } => "widened_mlp",
        CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::NativeSlotReplace,
        } => "native_slot_replace",
        CircuitPlacementKind::StaticHfSafetensors {
            static_mode:
                StaticPlacementMode::ZeroWidenIdentity { .. }
                | StaticPlacementMode::ProjectedDenseAndVocab,
        }
        | CircuitPlacementKind::FixedTensorExecutor { .. } => {
            bail!("unsupported native stage placement")
        }
    };
    finish(
        manifest,
        plan,
        options,
        capture,
        source,
        Some(family.into()),
        placement_kind,
        prepared.widened_slots,
        groups.clone(),
    )
}
