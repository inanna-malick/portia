//! Fit and verify each physical DeltaNet clipboard slot on its declared recurrent-input hook.
mod cursors;
pub(in crate::cartridge_compile::gpu_fit) mod observed;
pub(in crate::cartridge_compile::gpu_fit) mod sensors;
pub(in crate::cartridge_compile::gpu_fit) mod precursor;
mod rail;
use super::super::{operands::Array, *};
use crate::ir::{
    regalloc::{AllocatedWireLeaf, RegisterAllocationPlan},
    IrDocument, Organ,
};
use anyhow::{ensure, Context, Result};
use portia_arch::wire::{
    fitting::{FitDisposition, FitOmission, NumericalFitTransaction, WorldFolds},
    FittedPinReceiver, FittedPinSlot, RailInitPolicy, WireCartridgeManifestJson,
};
use portia_tensor_vm::in_weight::{certify_semantic_controls, SemanticControlEvidence};
pub(in crate::cartridge_compile::gpu_fit) use rail::publish_sidecars;
use safetensors::SafeTensors;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

pub(in crate::cartridge_compile::gpu_fit) fn clipboard_outcome(
    wire: &AllocatedWireLeaf,
    leaf: &str,
    allocation: &RegisterAllocationPlan,
    kernels: &[PlannedKernel],
    outcomes: &BTreeMap<String, FitDisposition>,
    evidence: &FitEvidence,
    by_native: bool,
) -> Result<Option<FitDisposition>> {
    let Organ::PinIntent { clipboard } = wire.wire.organ() else {
        return Ok(None);
    };
    let claimed: Vec<_> = kernels
        .iter()
        .flat_map(|op| {
            op.receivers.iter().filter_map(move |r| match r {
                FitReceiver::Clipboard { leaf: name, slot } if name == leaf => {
                    Some((&op.key, *slot))
                }
                _ => None,
            })
        })
        .collect();
    if claimed.is_empty() {
        return Ok(None);
    }
    let declared =
        IrDocument::from_allocation(allocation).published_clipboard(clipboard.clone())?;
    let slots: BTreeSet<_> = claimed.iter().map(|(_, slot)| *slot).collect();
    ensure!(
        !by_native
            && slots.len() == claimed.len()
            && slots == declared.slots.iter().map(|s| s.id).collect()
            && !evidence.stages.contains_key(leaf),
        "{leaf}: native clipboard requires exactly one measured control stage per declared slot"
    );
    ensure!(
        matches!(
            (&declared.rail_init, declared.layer.get()),
            (RailInitPolicy::DirectNative, 0) | (RailInitPolicy::Token0SwiGlu, 1..)
        ) && (declared.layer.get() > 0 || !evidence.receiver_rails.contains_key(leaf)),
        "{leaf}: native rail initialization does not match its installed layer or capture"
    );
    let mut joined = WorldFolds::default();
    for (key, _) in claimed {
        match &outcomes[key] {
            FitDisposition::Fitted { worlds } => {
                joined.fit.extend(worlds.fit.iter().cloned());
                joined.guard.extend(worlds.guard.iter().cloned());
            }
            _ => {
                return Ok(Some(FitDisposition::Omitted {
                    reason: FitOmission::UpstreamUnavailable,
                }))
            }
        }
    }
    ensure!(declared.layer.get() == 0 || evidence.receiver_rails.contains_key(leaf),
            "{leaf}: fitted transported clipboard lacks its measured installed rail");
    ensure!(
        evidence.stage_replay.is_some(),
        "semantic clipboard needs physical per-port histories"
    );
    Ok(Some(FitDisposition::Fitted { worlds: joined }))
}

/// A routed stage may privately install a fitted recurrent host before its switched drivers
/// are captured. A standalone runtime overlay must bind the already installed, replayed host.
pub(in crate::cartridge_compile::gpu_fit) fn check_placement(
    wire: &AllocatedWireLeaf,
    placement: &crate::ir::CircuitPlacementKind,
    routing: Option<&portia_arch::wire::deployment::BankRoutingPlan>,
    partial: bool,
) -> Result<()> {
    use crate::ir::CircuitPlacementKind;
    use portia_core::CartridgeBank;
    let Organ::PinIntent { clipboard } = wire.wire.organ() else {
        anyhow::bail!("expected a recurrent receiver")
    };
    for slot in &clipboard.slots {
        let roles = &slot.phase_roles;
        if !roles.is_empty() {
            ensure!(clipboard.layer.get()>0 && !roles.contains_key(&CartridgeBank::Base)
                && roles.values().any(|r|r.write()) && roles.values().any(|r|r.read()),
                "a switchable native slot requires an upstream writer and an active write and read phase");
        }
    }
    match placement {
        CircuitPlacementKind::StaticHfSafetensors{..}=>Ok(()),
        CircuitPlacementKind::DynamicRuntimeSpan if partial=>{
            let routing=routing.context("mixed native PIN precursor requires exhaustive phase routing")?;
            ensure!(clipboard.slots.iter().all(|s|!s.phase_roles.is_empty() && s.phase_roles.keys().all(|b|routing.steered_banks.contains(b))),
                "native PIN requests a phase without its declared switched driver");
            Ok(())
        }
        _=>anyhow::bail!("a final native PIN requires a physical static checkpoint; runtime overlays require separately installed and replayed recurrent registers")
    }
}

pub(in crate::cartridge_compile::gpu_fit) struct Publication<'a> {
    pub prepared: &'a PreparedFit,
    pub response: &'a NumericalFitTransaction,
    pub operands: &'a BTreeMap<String, Array>,
    pub coefficients: &'a SafeTensors<'a>,
    pub installed: &'a Path,
}
impl Publication<'_> {
    pub(in crate::cartridge_compile::gpu_fit) fn install(
        &self,
        manifest: &mut WireCartridgeManifestJson,
        audits: &mut BTreeMap<String, BTreeMap<String, f64>>,
    ) -> Result<()> {
        let prepared = self.prepared;
        let request = &prepared.request;
        let geometry = safetensors_surgeon::Qwen35GeometryWitness::read(self.installed)?;
        let archive = prepared
            .stage_replay
            .as_ref()
            .context("missing semantic port archive")?;
        let symbols = IrDocument::from_allocation(&prepared.allocation);
        for wire in &prepared.allocation.allocated_wires {
            let Organ::PinIntent { clipboard } = wire.wire.organ() else {
                continue;
            };
            let leaf = if prepared.outcomes.contains_key(&wire.label) {
                &wire.label
            } else {
                wire.wire.leaf_name.as_ref().unwrap_or(&wire.label)
            };
            let ops:Vec<_>=prepared.measured_kernels.iter().filter(|k| matches!(k.receivers.as_slice(), [FitReceiver::Clipboard{leaf:name,..}] if name==leaf)).collect();
            if ops.is_empty()
                || !matches!(
                    prepared.outcomes.get(leaf),
                    Some(FitDisposition::Fitted { .. })
                )
            {
                continue;
            }
            ensure!(
                geometry.layer_type(clipboard.layer.get())
                    == Some(safetensors_surgeon::Qwen35LayerType::LinearAttention),
                "semantic control destination is not an installed DeltaNet"
            );
            let staged = archive.predecessor_fit_rows(
                &prepared.circuit,
                &prepared.allocation,
                wire.coalesce_group_id,
                &prepared.stage_directory,
                &request.plan_sha256,
                request.checkpoint.compatibility.checkpoint_config_sha256(),
            )?;
            let mut published = symbols.published_clipboard(clipboard.clone())?;
            let mut slots = BTreeMap::new();
            for op in ops {
                let [FitReceiver::Clipboard { slot, .. }] = op.receivers.as_slice() else {
                    unreachable!()
                };
                let ix = published
                    .slots
                    .iter()
                    .position(|s| s.id == *slot)
                    .context("lost allocated clipboard slot")?;
                let stage = request
                    .stages
                    .iter()
                    .find(|s| s.key == op.key)
                    .context("missing declared native slot stage")?;
                let operand = |n: &str| &self.operands[&op.inputs[n]];
                let x = operand("activations");
                let targets = operand("targets");
                let frame = operand("frame");
                let readout = operand("readout");
                let hidden = geometry.hidden_size();
                let a = x.matrix()?;
                let y = targets.matrix()?;
                frame.matrix()?;
                let twins = operand("twin_ids").integers()?;
                ensure!(x.shape==[twins.len(),hidden] && targets.shape==[twins.len(),4] && frame.shape[1]==hidden &&
                    (readout.shape==[hidden] || readout.shape==[1,hidden]) && matches!(readout.dtype,safetensors::Dtype::F64|safetensors::Dtype::F32|safetensors::Dtype::BF16),
                    "semantic operands do not describe the installed hidden width, loss or residual readout");
                let source = cursors::BoundSlot {
                    slot: clipboard.slots[ix].id,
                    archive,
                    staged: &staged,
                    rows: &prepared.operation_rows[&op.key],
                    history_indices: prepared.semantic_history_indices.get(&op.key).map(Vec::as_slice),
                };
                let (fit, guard) = source.verify(&a, &y, &twins, &readout.values)?;
                let candidate = Array::read(self.coefficients.tensor(&stage.outputs["controls"])?)?;
                candidate.matrix()?;
                ensure!(
                    candidate.shape == [4, hidden],
                    "native control must return four physical rows at the installed width"
                );
                let as_f32 = |arr: &Array| arr.values.iter().map(|&v| v as f32).collect::<Vec<_>>();
                let f = as_f32(frame);
                let check = certify_semantic_controls(
                    &as_f32(&candidate),
                    SemanticControlEvidence {
                        hidden,
                        activations: &as_f32(x),
                        targets: &as_f32(targets),
                        frame: &f,
                        twin_ids: &twins,
                        fit_indices: &fit,
                        guard_indices: &guard,
                    },
                )?;
                let mut metrics = BTreeMap::new();
                for (fold, margins) in [("fit", Some(&check.fit)), ("guard", check.guard.as_ref())]
                {
                    if let Some(m) = margins {
                        for (key, value) in [
                            ("paired_twins", m.pairs as f64),
                            ("write_min", m.write_min.into()),
                            ("read_min", m.read_min.into()),
                            ("rail_min", m.rail_min.into()),
                            ("rail_max", m.rail_max.into()),
                            ("latch_max_error", m.latch_max_error.into()),
                        ] {
                            metrics.insert(format!("{fold}_{key}"), value);
                        }
                    }
                }
                audits.insert(op.key.clone(), metrics);
                let c = check.controls;
                slots.insert(
                    *slot,
                    FittedPinSlot {
                        phase_roles: published.slots[ix].phase_roles.clone(),
                        stage_key: op.key.clone(),
                        controls: [c.write, c.latch, c.read, c.rail],
                        control_sha256: check.control_sha256,
                        frame_sha256: super::super::prepare::digest(
                            &f.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
                        ),
                        readout: as_f32(readout),
                    },
                );
            }
            let rail = prepared.receiver_rails.get(leaf).cloned();
            if let Some(w) = &rail {
                crate::export_safetensors::verify_installed_rail_producer(self.installed, w)?;
                rail::check(&prepared.source_directory, w)?;
            }
            published.rail_init = RailInitPolicy::FittedSemantic(Box::new(FittedPinReceiver {
                installed_substrate_sha256: request
                    .installed_substrate_sha256
                    .clone()
                    .context("semantic control requires exact installed substrate")?,
                plan_sha256: request.plan_sha256.clone(),
                capture_sha256: request.source_sha256.clone(),
                request_sha256: self.response.request_sha256.clone(),
                response_sha256: self.response.response_sha256.clone(),
                coefficients_sha256: self.response.coefficients_sha256.clone(),
                rail,
                slots,
            }));
            published.validate(geometry.hidden_size())?;
            manifest.pin_intents.push(published);
        }
        Ok(())
    }
}
