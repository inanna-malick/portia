//! Phase carriers bind an externally installed recurrent register to the bank that drives it.
use super::{RegisterAllocationPlan, V2CompilerError};
use crate::ir::{Organ, TriggerHandle, WireLeaf};
use portia_arch::ir_id::ClipboardSlotId;
use portia_arch::wire::deployment::recurrent::{RecurrentHost, RecurrentHostSlot};
use portia_core::{CartridgeBank, MountPolicy};

pub(super) fn declared_driver(
    wire: &WireLeaf,
    mount: MountPolicy,
) -> Result<Option<(ClipboardSlotId, CartridgeBank)>, V2CompilerError> {
    let Organ::PhaseCarrier {
        installed_slot,
        frame,
        probe_count,
        amplitude,
        ..
    } = wire.organ()
    else {
        return Ok(None);
    };
    let MountPolicy::DynamicBank(bank) = mount else {
        return Err(V2CompilerError::WireIntegrity(
            "a phase carrier requires a dynamic bank".into(),
        ));
    };
    if bank == CartridgeBank::Base || !matches!(wire.trigger(), TriggerHandle::Locus(_)) {
        return Err(V2CompilerError::WireIntegrity(
            "a phase carrier requires a named bank and a one-sided capture locus".into(),
        ));
    }
    let hidden = frame.rail.len();
    frame.validate(hidden)?;
    if *probe_count == 0
        || *probe_count > hidden
        || *probe_count > portia_core::TOTAL_RESERVED_SLOTS / 2
        || !amplitude.is_finite()
        || *amplitude <= 0.
    {
        return Err(V2CompilerError::WireIntegrity(
            "invalid phase carrier probe count or amplitude".into(),
        ));
    }
    Ok(Some((*installed_slot, bank)))
}

/// Only these operands affect the layer-zero homogeneous producer. Consumer
/// slot IDs, roles, and measured readout loci remain independently verified.
pub(crate) fn same_reference(a: &Organ, b: &Organ) -> bool {
    match (a, b) {
        (Organ::PhaseCarrier { frame: af, probe_count: ap, amplitude: aa, .. },
         Organ::PhaseCarrier { frame: bf, probe_count: bp, amplitude: ba, .. }) =>
            af.rail.iter().map(|x| x.to_bits()).eq(bf.rail.iter().map(|x| x.to_bits())) && ap == bp && aa == ba,
        _ => false,
    }
}

impl RegisterAllocationPlan {
    /// Check an allocated bank driver against the physical register and declared role of the installed host.
    pub fn phase_carrier_host_slot<'a>(
        &self,
        group_id: usize,
        host: &'a RecurrentHost,
    ) -> Result<&'a RecurrentHostSlot, V2CompilerError> {
        host.validate()?;
        let invalid = || {
            V2CompilerError::WireIntegrity(
                "phase carrier allocation differs from the installed slot or bank role".into(),
            )
        };
        let group = self.coalesced_groups.get(group_id).ok_or_else(invalid)?;
        let [member] = group.member_wire_indices.as_slice() else {
            return Err(invalid());
        };
        let leaf = self.allocated_wires.get(*member).ok_or_else(invalid)?;
        let Organ::PhaseCarrier { role, .. } = leaf.wire.organ() else {
            return Err(invalid());
        };
        let (slot, bank) = declared_driver(&leaf.wire, group.mount_policy)?.ok_or_else(invalid)?;
        if group.group_id != group_id
            || leaf.coalesce_group_id != group_id
            || leaf.span.mount != group.mount_policy
            || group.host_mlp_layer != 0
            || !group.inhibited_by.is_empty()
            || group.rel_slot_hi.checked_sub(group.rel_slot_lo)
                != Some(leaf.wire.required_slot_span())
        {
            return Err(invalid());
        }
        host.slots
            .iter()
            .find(|s| s.slot == slot && s.layer.get() > 0 && s.phase_roles.get(&bank) == Some(role))
            .ok_or_else(invalid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ir::{regalloc::allocate_neural_registers, Axis, Circuit, HostSpan, Locus},
        lowering::project_stage_manifest,
        numerics::sod::ChordalAngleRad,
        wire::{DarkReadoutClaim, OmegaDarkFrame, WireCartridgeManifestJson, WireSlotEntryJson},
    };
    use portia_arch::ir_id::IrScope;
    use portia_arch::wire::deployment::recurrent::ShutterRole;
    use portia_core::{LayerIndex, Mode, WireBankKey};
    use std::{collections::{BTreeMap, BTreeSet}, num::NonZeroU64};

    const READ: CartridgeBank = CartridgeBank::ModePayload(Mode::Read);
    const OTHER: CartridgeBank = CartridgeBank::ModePayload(Mode::Result);

    fn slot() -> ClipboardSlotId {
        ClipboardSlotId::local(IrScope::DOCUMENT, NonZeroU64::MIN)
    }

    fn carrier(probe_count: usize) -> Organ {
        Organ::PhaseCarrier {
            installed_slot: slot(),
            role: ShutterRole::WriteRead,
            frame: OmegaDarkFrame {
                claim: DarkReadoutClaim::CheckedLowLeakage,
                rail: vec![0., 0., 0., 1.],
                wires: vec![],
            },
            probe_count,
            amplitude: 0.5,
        }
    }

    fn phase(bank: CartridgeBank, organ: Organ, locus: Locus) -> Circuit {
        locus.drives(organ).mounted_on(HostSpan::dynamic_bank(bank))
    }

    fn rotation() -> Organ {
        Organ::ResidualRotation {
            layer: LayerIndex::new(0),
            target_dir: vec![1., 0., 0., 0.],
            angle: ChordalAngleRad::try_new(0.1).unwrap(),
        }
    }

    fn host() -> RecurrentHost {
        RecurrentHost {
            native_source: portia_arch::wire::deployment::recurrent::NativeSourceCommitment::StageProjection {
                source_substrate_sha256: "a".repeat(64),
            },
            pin_executable_sha256: "c".repeat(64),
            slots: vec![RecurrentHostSlot {
                slot: slot(),
                layer: 1.into(),
                key_head: 3,
                value_head: 4,
                address: 0,
                phase_roles: BTreeMap::from([(READ, ShutterRole::WriteRead)]),
            }],
            protected_siblings: vec![],
        }
    }

    #[test]
    fn phase_carrier_uses_its_whole_declared_span_and_preserves_the_external_slot() {
        let loc = Locus::new();
        let circuit = Circuit::all([
            phase(OTHER, rotation(), loc),
            phase(READ, carrier(3), loc),
            phase(READ, rotation(), loc),
        ]);
        let json = serde_json::to_vec(&circuit).unwrap();
        let imported: Circuit = serde_json::from_slice(&json).unwrap();
        let alloc = allocate_neural_registers(&imported, 10).unwrap();
        assert_eq!(alloc.coalesced_groups.len(), 3);
        let driver = &alloc.coalesced_groups[1];
        assert_eq!(driver.rel_slot_lo..driver.rel_slot_hi, 2..8);
        assert_eq!(driver.member_wire_indices, [1]);
        assert_eq!(
            alloc.phase_carrier_host_slot(1, &host()).unwrap().slot,
            slot()
        );
        assert!(alloc.phase_carrier_host_slot(0, &host()).is_err());
        let original = allocate_neural_registers(&circuit, 10).unwrap();
        assert_eq!(
            alloc.physical_sha256().unwrap(),
            original.physical_sha256().unwrap()
        );

        let alternate = phase(READ, carrier(3), loc);
        let mut variant = carrier(3);
        let Organ::PhaseCarrier { amplitude, .. } = &mut variant else {
            unreachable!()
        };
        *amplitude = 1.;
        assert_ne!(
            allocate_neural_registers(&alternate, 6)
                .unwrap()
                .physical_sha256()
                .unwrap(),
            allocate_neural_registers(&phase(READ, variant, loc), 6)
                .unwrap()
                .physical_sha256()
                .unwrap()
        );

        let row = WireSlotEntryJson {
            slot_lo: 34,
            slot_hi: 40,
            w_gate: vec![vec![1.; 4]; 6],
            w_up: vec![vec![1.; 4]; 6],
            w_down: vec![vec![1.; 6]; 4],
            router_weights: None,
            router_biases: None,
            post_conv_calibrated: false,
            pass_scale: [1.; 3],
        };
        let mut manifest = WireCartridgeManifestJson {
            base_intermediate_size: 32,
            widened_slots: 10,
            ..Default::default()
        };
        manifest
            .banks
            .entry(WireBankKey(READ))
            .or_default()
            .insert(0.into(), vec![row.clone()]);
        let projected = project_stage_manifest(&manifest, &alloc, &[1].into())
            .unwrap()
            .unwrap();
        assert_eq!(
            projected.banks[&WireBankKey(READ)][&LayerIndex::new(0)],
            [row]
        );
        manifest
            .banks
            .get_mut(&WireBankKey(READ))
            .unwrap()
            .get_mut(&0.into())
            .unwrap()[0]
            .slot_hi -= 1;
        assert!(project_stage_manifest(&manifest, &alloc, &[1].into()).is_err());
    }

    #[test]
    fn shared_reference_is_one_physical_write_with_distinct_receivers() {
        let loc = Locus::new();
        let other = ClipboardSlotId::new_local();
        let mut second = carrier(2);
        let Organ::PhaseCarrier { installed_slot, .. } = &mut second else { unreachable!() };
        *installed_slot = other;
        let circuit = |second| phase(READ, carrier(2), loc).and(phase(READ, second, Locus::new()));
        let alloc = allocate_neural_registers(&circuit(second.clone()), 4).unwrap();
        assert_eq!(alloc.max_widened_slots_used, 4);
        assert_eq!(alloc.coalesced_groups.len(), 2);
        let row = WireSlotEntryJson {
            slot_lo: 32, slot_hi: 36,
            w_gate: vec![vec![1.,0.],vec![-1.,0.],vec![0.,1.],vec![0.,-1.]],
            w_up: vec![vec![1.,0.],vec![-1.,0.],vec![0.,1.],vec![0.,-1.]],
            w_down: vec![vec![0.;4],vec![0.25;4]],
            ..Default::default()
        };
        let mut manifest=WireCartridgeManifestJson { base_intermediate_size:32, widened_slots:4, ..Default::default() };
        manifest.banks.entry(WireBankKey(READ)).or_default().insert(0.into(), vec![row.clone()]);
        for groups in [BTreeSet::from([0]), BTreeSet::from([1]), BTreeSet::from([0,1])] {
            let projected = project_stage_manifest(&manifest, &alloc, &groups).unwrap().unwrap();
            assert_eq!(projected.banks[&WireBankKey(READ)][&0.into()].as_slice(), std::slice::from_ref(&row));
        }
        if let Organ::PhaseCarrier { frame, .. } = &mut second { frame.rail.swap(0,3); }
        let error = allocate_neural_registers(&circuit(second), 8).unwrap_err();
        assert!(error.to_string().contains("incompatible homogeneous references"));
    }

    #[test]
    fn phase_carrier_rejects_wrong_host_role_and_invalid_bank_geometry() {
        let loc = Locus::new();
        let valid = phase(READ, carrier(3), loc);
        let plan = allocate_neural_registers(&valid, 6).unwrap();
        let mut wrong = host();
        wrong.slots[0].phase_roles = BTreeMap::from([
            (OTHER, ShutterRole::WriteRead),
            (READ, ShutterRole::ReadOnly),
        ]);
        assert!(plan.phase_carrier_host_slot(0, &wrong).is_err());
        wrong = host();
        wrong.slots[0].slot = ClipboardSlotId::new_local();
        assert!(plan.phase_carrier_host_slot(0, &wrong).is_err());
        let after = phase(OTHER, rotation(), loc);
        for (bad, cap) in [
            (valid.clone(), 5),
            (valid.clone().and(valid.clone()), 12),
            (valid.clone().and(after), 6),
            (phase(READ, rotation(), loc).inhibits(valid), 8),
            (loc.drives(carrier(3)), 6),
            (phase(CartridgeBank::Base, carrier(3), loc), 6),
            (
                Axis::new()
                    .drives(carrier(3))
                    .mounted_on(HostSpan::dynamic_bank(READ)),
                6,
            ),
            (phase(READ, carrier(0), loc), 6),
            (phase(READ, carrier(usize::MAX), loc), 6),
        ] {
            assert!(allocate_neural_registers(&bad, cap).is_err());
        }
        // Within a register, two real active banks can use the same physical addresses.
        let both = phase(READ, carrier(3), loc).and(phase(OTHER, carrier(3), loc));
        let alloc = allocate_neural_registers(&both, 6).unwrap();
        assert!(alloc
            .coalesced_groups
            .iter()
            .all(|g| (g.rel_slot_lo, g.rel_slot_hi) == (0, 6)));
    }
}
