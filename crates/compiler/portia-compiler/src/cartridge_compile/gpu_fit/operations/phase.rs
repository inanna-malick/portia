//! Bind the phase rail to its recurrent register, measured transport and physical bank replay.
use super::super::{EvidenceRole, PhaseCarrierMeasurement, PreparedFit};
use crate::{
    ir::{
        regalloc::{AllocatedWireLeaf, RegisterAllocationPlan},
        Organ,
    },
    lowering::{CaptureHistory, StagedFitRow},
    wire::{
        deployment::{recurrent::ShutterDriver, shutter_driver_sha256, InstalledSubstrate},
        WireCartridgeManifestJson,
    },
};
use anyhow::{ensure, Context, Result};
use portia_core::{CartridgeBank, LayerIndex, MountPolicy, WireBankKey};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

#[derive(Debug, Clone)]
pub(in crate::cartridge_compile::gpu_fit) struct Carrier {
    pub wire_index: usize,
    pub measurement: PhaseCarrierMeasurement,
}

fn bank(wire: &AllocatedWireLeaf) -> Result<CartridgeBank> {
    match wire.span.mount {
        MountPolicy::DynamicBank(b) if b != CartridgeBank::Base => Ok(b),
        _ => anyhow::bail!("phase carrier requires an explicit non-Base bank"),
    }
}
pub(in crate::cartridge_compile::gpu_fit) fn register(
    wire: &AllocatedWireLeaf,
    name: &str,
    m: &PhaseCarrierMeasurement,
    rows: &[(&StagedFitRow, &CaptureHistory)],
) -> Result<()> {
    let Organ::PhaseCarrier {
        frame,
        probe_count,
        amplitude,
        installed_slot,
        role,
    } = wire.wire.organ()
    else {
        anyhow::bail!("phase measurement attached to another organ")
    };
    let phase = bank(wire)?;
    ensure!(m.rail.guard.admits(Some(*installed_slot)), "{name}: carrier guard excludes a different native register");
    ensure!(
        wire.host_mlp_layer == 0
            && frame == &m.rail.frame
            && *probe_count == m.rail.probe_count
            && *amplitude == m.rail.amplitude
            && wire.inhibited_by.is_empty(),
        "{name}: phase carrier differs from measured dark frame"
    );
    let slot = m
        .rail
        .baseline
        .recurrent_host
        .as_ref()
        .and_then(|host| host.slots.iter().find(|s| s.slot == *installed_slot))
        .context("phase transport baseline lacks its declared recurrent register")?;
    ensure!(
        slot.phase_roles.get(&phase) == Some(role),
        "{name}: recorded phase is unauthorized on this installed register"
    );
    let mut custody = BTreeMap::new();
    let mut signed = BTreeSet::new();
    for (row, h) in rows {
        let positive = row.role == EvidenceRole::Positive;
        let requested = h
            .spans
            .last()
            .context("phase carrier has no receiver cursor")?
            .requested_bank;
        ensure!(
            (positive && requested == phase)
                || (!positive && !slot.phase_roles.contains_key(&requested)),
            "{name}: physical carrier control must come from a disarmed register phase"
        );
        let mut tokens = h
            .spans
            .iter()
            .flat_map(|s| s.token_ids.iter())
            .copied()
            .collect::<Vec<_>>();
        ensure!(
            tokens.pop().is_some() && m.rail.consumer_prefixes.contains(&tokens),
            "{name}: staged receiver cursor is absent from physical rail capture"
        );
        let requested = h
            .spans
            .iter()
            .map(|s| (s.requested_bank, &s.token_ids))
            .collect::<Vec<_>>();
        ensure!(
            custody
                .insert(requested.clone(), row.fold)
                .is_none_or(|old| old == row.fold)
                && signed.insert((&row.pack, &row.world_id, row.fold, requested)),
            "{name}: repeated or relabelled phase carrier history"
        );
    }
    Ok(())
}
pub(in crate::cartridge_compile::gpu_fit) fn install(
    fit: &PreparedFit,
    installed: Option<&Path>,
    manifest: &mut WireCartridgeManifestJson,
) -> Result<()> {
    if fit.phase_carriers.is_empty() {
        return Ok(());
    }
    let dir = installed.context("phase carrier requires an installed checkpoint")?;
    let substrate = InstalledSubstrate::read(dir)?;
    ensure!(
        fit.installed_substrate_sha256.as_ref() == Some(&substrate.sha256),
        "phase carrier names a different installed substrate"
    );
    let host = substrate
        .recurrent_host
        .as_ref()
        .context("phase carrier requires installed native registers")?;
    let mut routes = BTreeSet::new();
    let mut mounted = BTreeMap::new();
    for (key, c) in &fit.phase_carriers {
        let wire = &fit.allocation.allocated_wires[c.wire_index];
        let Organ::PhaseCarrier {
            installed_slot,
            frame,
            probe_count,
            amplitude,
            ..
        } = wire.wire.organ()
        else {
            anyhow::bail!("phase proof assigned to another organ")
        };
        let slot = fit
            .allocation
            .phase_carrier_host_slot(wire.coalesce_group_id, host)?;
        ensure!(
            routes.insert((*installed_slot, bank(wire)?)),
            "{key}: duplicate carrier for the same register and bank"
        );
        let start = fit
            .base_intermediate_size
            .checked_add(wire.rel_slot_lo)
            .context("phase allocation overflow")?;
        let end = fit
            .base_intermediate_size
            .checked_add(wire.rel_slot_hi)
            .context("phase allocation overflow")?;
        let span = start..end;
        let m = &c.measurement;
        ensure!(
            span.start == m.rail.producer_slot_lo
                && span.len()
                    == probe_count
                        .checked_mul(2)
                        .context("phase slot width overflow")?,
            "{key}: physical phase capture uses a different allocated slot range"
        );
        let preview = fit.source_directory.join(&m.preview_checkpoint);
        crate::export_safetensors::verify_phase_carrier(
            dir,
            &preview,
            &fit.source_directory,
            &m.rail,
            slot.layer,
            span.clone(),
            Some(*installed_slot),
        )?;
        let entry = crate::export_safetensors::phase_carrier_entry(
            dir,
            span,
            frame,
            *probe_count,
            *amplitude,
        )?;
        // Each consuming slot has now passed its own physical replay. Their
        // common producer must contribute exactly once to the deployed residual.
        let address = (bank(wire)?, entry.slot_lo, entry.slot_hi);
        if let Some(prior) = mounted.get(&address) {
            ensure!(prior == &entry, "{key}: co-mounted reference coefficients conflict");
        } else {
            mounted.insert(address, entry.clone());
            super::super::publish::mount_entry(manifest, wire.span.mount, LayerIndex::new(0), entry);
        }
    }
    Ok(())
}
pub(in crate::cartridge_compile::gpu_fit) fn check_release(
    allocation: &RegisterAllocationPlan,
    carriers: &BTreeMap<String, Carrier>,
    m: &WireCartridgeManifestJson,
) -> Result<()> {
    if carriers.is_empty() {
        return Ok(());
    }
    let replay = m
        .bank_release
        .as_ref()
        .and_then(|r| r.recurrent_shutters.as_ref())
        .context("phase carriers lack independently measured stock shutter replay")?;
    for (key, c) in carriers {
        let wire = &allocation.allocated_wires[c.wire_index];
        let Organ::PhaseCarrier {
            installed_slot,
            role,
            ..
        } = wire.wire.organ()
        else {
            anyhow::bail!("wrong organ for phase evidence")
        };
        let b = bank(wire)?;
        let layer = LayerIndex::new(0);
        let address = (
            m.base_intermediate_size + wire.rel_slot_lo,
            m.base_intermediate_size + wire.rel_slot_hi,
        );
        let entry = m
            .banks
            .get(&WireBankKey(b))
            .and_then(|by| by.get(&layer))
            .and_then(|entries| entries.iter().find(|e| (e.slot_lo, e.slot_hi) == address))
            .context("checked carrier lost its physical MLP row range")?;
        let observed = ShutterDriver {
            role: *role,
            layer,
            slot_lo: entry.slot_lo,
            slot_hi: entry.slot_hi,
            coefficients_sha256: shutter_driver_sha256(b, layer, entry)?,
        };
        ensure!(
            replay.probes.iter().any(|p| p.slot == *installed_slot
                && p.bank == b
                && p.driver.as_ref() == Some(&observed)),
            "{key}: stock replay did not exercise this register, phase and exact allocated driver"
        );
    }
    Ok(())
}
