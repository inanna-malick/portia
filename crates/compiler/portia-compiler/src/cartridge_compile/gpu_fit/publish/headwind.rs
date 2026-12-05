//! Re-measure each conditional brake on its archived deployed inputs and final co-mounted columns.
use super::PreparedFit;
use crate::{
    cartridge_compile::{
        category_v2::NativeRealization,
        gpu_fit::{operations::guard, FitKernel},
        PipeSlotObligationSpec,
    },
    discovery::DownstreamSwigluBlock,
    ir::Organ,
    lowering::{project_stage_manifest, StageEvidenceArchive, StageInterferenceReport, StagePass},
    numerics::checkpoint::{io, qwen_config::QwenCheckpointConfig},
    solvers::mlp::headwind::verify_mounted_conditional,
    wire::{HeadwindAudit, HeadwindReplay, HeadwindTarget, WireCartridgeManifestJson},
};
use anyhow::{ensure, Context, Result};
use portia_core::{LayerIndex, MountPolicy, PhysicalSlotIndex, WireBankKey};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

/// Only a nonpublishable traversal candidate may proceed without its future deployed observation.
pub(super) fn certify(
    prepared: &PreparedFit,
    native: Option<&NativeRealization>,
    installed: Option<&Path>,
    manifest: &mut WireCartridgeManifestJson,
    obligations: &BTreeMap<String, PipeSlotObligationSpec>,
    measurements: &mut BTreeMap<String, BTreeMap<String, f64>>,
) -> Result<Option<StageInterferenceReport>> {
    let Some(native) = native else {
        return Ok(None);
    };
    let mut sources = BTreeMap::new();
    for audit in native.headwind_sources() {
        if let HeadwindTarget::Conditional { mount, slot_lo } = audit.target {
            ensure!(
                audit.replay.is_none()
                    && sources
                        .insert((audit.layer, mount, slot_lo), audit)
                        .is_none(),
                "duplicate or already replayed conditional brake source"
            );
        }
    }
    if sources.is_empty() {
        return Ok(None);
    }
    if prepared.partial {
        // A stage candidate is installed only to acquire downstream model observations.
        // No receipt of an isolated native pass certifies this transient executable.
        manifest.bisimulation_receipt = None;
        return Ok(None);
    }

    let final_sha = manifest.physical_executable_sha256()?;
    let Some(archive) = prepared.stage_replay.as_ref() else {
        ensure!(
            prepared.request.compilation_mode
                == crate::wire::fitting::CompilationMode::WindTunnelRapid
                && sources.values().all(|a| a.executable_sha256 == final_sha),
            "conditional brake publication requires the original deployed stage archive"
        );
        return Ok(None);
    };
    let checkpoint = prepared
        .request
        .checkpoint
        .compatibility
        .checkpoint_config_sha256();
    let report = archive.measure(
        &prepared.circuit,
        &prepared.allocation,
        manifest,
        &prepared.stage_directory,
        &prepared.request.plan_sha256,
        checkpoint,
    )?;
    let dir =
        installed.context("headwind replay requires its installed native SwiGLU checkpoint")?;
    let identity = portia_arch::wire::deployment::InstalledSubstrate::read(dir)?;
    ensure!(
        prepared.request.installed_substrate_sha256.as_ref() == Some(&identity.sha256)
            && prepared.installed_substrate_sha256.as_ref() == Some(&identity.sha256)
            && manifest.base_intermediate_size == identity.base_intermediate_size,
        "headwind replay checkpoint differs from the measured installed substrate"
    );
    let config = QwenCheckpointConfig::from_checkpoint_dir(dir)?;
    let layout = io::resolve_checkpoint_layout(dir, &config)?;
    let w_u_top_basis = if config.num_hidden_layers > 1 {
        let wu_rank = 96.min((config.d_model / 8).max(1));
        Some(
            crate::numerics::checkpoint::wu_svd::load_w_u_top_singular_subspace_with_layout(
                dir,
                wu_rank,
                &layout,
                config.rmsnorm_convention,
            )?
            .with_all_priority(),
        )
    } else {
        None
    };
    // Reuse one measured native matrix for all headwinds at that layer.
    let mut layers = BTreeMap::<usize, Vec<(usize, &HeadwindAudit)>>::new();
    for &id in &prepared.native_groups {
        let group = &prepared.allocation.coalesced_groups[id];
        let index = group.member_wire_indices[0];
        if !matches!(
            prepared.allocation.allocated_wires[index].wire.organ(),
            Organ::DampHeadwind { .. }
        ) {
            continue;
        }
        let projected =
            project_stage_manifest(manifest, &prepared.allocation, &BTreeSet::from([id]))?
                .context("missing physical headwind projection")?;
        if !projected.native_slot_replacements.is_empty() {
            continue;
        }
        let layer = LayerIndex::new(group.host_mlp_layer);
        let entries = match group.mount_policy {
            MountPolicy::PermanentStatic => projected.permanent_static.get(&layer),
            MountPolicy::DynamicBank(b) => projected
                .banks
                .get(&WireBankKey(b))
                .and_then(|layers| layers.get(&layer)),
        }
        .context("allocated conditional headwind is absent from its projected mount")?;
        let [entry] = entries.as_slice() else {
            anyhow::bail!("a conditional brake must own one physical interval")
        };
        let key = (
            layer.get(),
            group.mount_policy,
            PhysicalSlotIndex::new(entry.slot_lo),
        );
        let source = sources
            .remove(&key)
            .context("physical headwind interval differs from the native source audit")?;
        layers.entry(layer.get()).or_default().push((id, source));
    }
    ensure!(
        sources.is_empty(),
        "unallocated conditional headwind source audit"
    );
    let mut fresh = Vec::new();
    for (layer, groups) in layers {
        ensure!(
            !manifest
                .native_slot_replacements
                .iter()
                .any(|r| r.layer_index == layer),
            "a conditional brake cannot certify a simultaneous in-place edit of its stock MLP"
        );
        let native_mlp = io::load_downstream_swiglu_block_with_convention(
            dir,
            &layout.layer_prefix,
            layer,
            config.rmsnorm_convention,
        )?;
        // The Fisher receiver shares the actual native projection with these brakes.
        // Use its own deployed rows, including all earlier interventions on its tape.
        for stage in
            prepared.request.stages.iter().filter(|s| {
                s.layer.get() == layer && matches!(s.kernel, FitKernel::FisherDiode { .. })
            })
        {
            if prepared.request.compilation_mode
                == crate::wire::fitting::CompilationMode::WindTunnelRapid
                && stage.selectors.guard_positive.is_empty()
                && stage.selectors.guard_negative.is_empty()
                && stage.selectors.guard_background.is_empty()
            {
                continue;
            }
            let index = prepared
                .wire_stage_keys
                .iter()
                .position(|k| k == &stage.key)
                .context("unallocated Fisher receiver")?;
            let leaf = &prepared.allocation.allocated_wires[index];
            if groups.iter().any(|(brake, _)| {
                let mount = prepared.allocation.coalesced_groups[*brake].mount_policy;
                mount == leaf.span.mount
                    || [mount, leaf.span.mount].contains(&MountPolicy::PermanentStatic)
            }) {
                let obligation = obligations
                    .get(&stage.key)
                    .context("missing fitted Fisher duty")?;
                let signed = guard::fisher_deployed(
                    prepared,
                    stage,
                    obligation,
                    manifest,
                    &report,
                    archive,
                    leaf.coalesce_group_id,
                    &native_mlp,
                )?;
                measurements.insert(stage.key.clone(), signed);
            }
        }
        for (id, source) in groups {
            fresh.push(measure_group(
                prepared,
                manifest,
                archive,
                &report,
                &native_mlp,
                w_u_top_basis.as_ref(),
                id,
                source,
            )?);
        }
    }
    let receipt = manifest
        .bisimulation_receipt
        .as_mut()
        .context("conditional headwind candidate lost its native receipt")?;
    receipt
        .headwind_audits
        .retain(|a| matches!(a.target, HeadwindTarget::NativeProjection));
    receipt.headwind_audits.extend(fresh);
    Ok(Some(report))
}

fn measure_group(
    prepared: &PreparedFit,
    manifest: &WireCartridgeManifestJson,
    archive: &StageEvidenceArchive,
    report: &StageInterferenceReport,
    native: &DownstreamSwigluBlock,
    w_u_top_basis: Option<&crate::numerics::OrthonormalSubspace>,
    group_id: usize,
    source: &HeadwindAudit,
) -> Result<HeadwindAudit> {
    let group = &prepared.allocation.coalesced_groups[group_id];
    let [index] = group.member_wire_indices.as_slice() else {
        anyhow::bail!("a conditional brake requires one allocated leaf")
    };
    let leaf = &prepared.allocation.allocated_wires[*index];
    let Organ::DampHeadwind {
        wrong_minus_right, ..
    } = leaf.wire.organ()
    else {
        anyhow::bail!("receiver differs from headwind source")
    };
    let layer = LayerIndex::new(group.host_mlp_layer);
    let checkpoint = prepared
        .request
        .checkpoint
        .compatibility
        .checkpoint_config_sha256();
    let stage = report
        .stages
        .iter()
        .find(|s| s.receiver_groups.contains(&group_id))
        .context("headwind receiver is absent from the measured physical schedule")?;
    let read = |pass| {
        archive
            .stage_observation(
                &prepared.circuit,
                &prepared.allocation,
                group_id,
                pass,
                &prepared.stage_directory,
                &prepared.request.plan_sha256,
                checkpoint,
            )
            .map(|r| r.0)
    };
    let before = read(StagePass::Predecessors)?;
    let key = (group.trigger, layer);
    let precursor = before
        .registry
        .headwind
        .get(&key)
        .context("missing withheld headwind source")?;
    ensure!(
        precursor.digest()? == source.evidence_sha256,
        "headwind evidence differs from the original native audit"
    );
    let axis = before.registry.target_direction(
        &leaf.label,
        layer,
        wrong_minus_right,
        native.hidden_dim,
    )?;
    let other;
    let observed = if stage.deployed_groups == stage.predecessor_groups {
        &before
    } else {
        other = read(StagePass::Deployed)?;
        &other
    };
    ensure!(
        observed.replay.executable_sha256 == stage.deployed_executable_sha256,
        "headwind observation belongs to another staged executable"
    );
    ensure!(
        axis == observed.registry.target_direction(
            &leaf.label,
            layer,
            wrong_minus_right,
            native.hidden_dim
        )?,
        "the deployed headwind changed the registered fit-only readout"
    );
    let guard = observed
        .registry
        .headwind
        .get(&key)
        .context("missing deployed headwind guards")?;
    ensure!(
        guard.provenance.wrong_minus_right_sha256 == precursor.provenance.wrong_minus_right_sha256,
        "deployed headwind guards use another fit-only target"
    );
    let mut result = source.clone();
    verify_mounted_conditional(guard, native, axis, w_u_top_basis, &mut result, manifest)?;
    ensure!(
        result.guard_twin_count == source.guard_twin_count
            && result.guard_background_count == source.guard_background_count,
        "deployed headwind guard enrollment differs from its source"
    );
    result
        .executable_sha256
        .clone_from(&report.executable_sha256);
    result.replay = Some(HeadwindReplay {
        group_id,
        native_executable_sha256: source.executable_sha256.clone(),
        native_evidence_sha256: source.evidence_sha256.clone(),
        deployed_inputs_sha256: stage.deployed_inputs_sha256.clone(),
    });
    Ok(result)
}
