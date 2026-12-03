//! Physical per-layer SwiGLU slot bookkeeper, `VacuousInhibition` guard, & $\mathfrak{so}(d)$
//! equivalence-class slot allocator for [`super`] (`ir::regalloc_slots`).

use crate::error::V2CompilerError;
use crate::ir::bus::check::validate_buses_and_inject_self_inhibition;
use crate::ir::regalloc::{
    AllocatedCoalescedGroup, AllocatedWireLeaf, ExplicitInhibitEdge, InhibitorRef, PendingWire,
    RegisterAllocationPlan, SubtreeSummary,
};
use crate::ir::TriggerHandle;
use portia_arch::ir_id::ClipboardSlotId;
use portia_core::{CartridgeBank, LayerIndex, MountPolicy};
type DriverBanks = BTreeMap<ClipboardSlotId, BTreeSet<CartridgeBank>>;

use std::collections::{BTreeMap, BTreeSet};

struct Reservation {
    mount: MountPolicy,
    lo: usize,
    hi: usize,
    drivers: BTreeSet<ClipboardSlotId>,
}

impl Reservation {
    fn protects_against(&self, other: MountPolicy, banks: &DriverBanks) -> bool {
        match other {
            MountPolicy::DynamicBank(bank) => self.drivers.iter().any(|slot| !banks[slot].contains(&bank)),
            _ => false,
        }
    }
}

#[derive(Default)]
struct LayerSlotBook {
    static_floor: usize,
    occupied: Vec<Reservation>,
}

impl LayerSlotBook {
    fn reserve_static(
        &mut self,
        layer: usize,
        span: usize,
        cap: usize,
    ) -> Result<(), V2CompilerError> {
        self.static_floor += span;
        if self.static_floor > cap {
            return Err(V2CompilerError::SlotCapacityExhausted {
                bank: "permanent_static".to_string(),
                layer,
                requested: self.static_floor,
                capacity: cap,
            });
        }
        Ok(())
    }

    fn alloc(
        &mut self,
        policy: MountPolicy,
        drivers: &BTreeSet<ClipboardSlotId>,
        banks: &DriverBanks,
        layer: usize,
        span: usize,
        cap: usize,
    ) -> Result<(usize, usize), V2CompilerError> {
        let mut lo = if matches!(policy, MountPolicy::PermanentStatic) {
            0
        } else {
            self.static_floor
        };
        loop {
            let hi = lo + span;
            let reservation = Reservation { mount: policy, lo, hi, drivers: drivers.clone() };
            let conflict = self.occupied.iter().find(|other| {
                let other_pol = other.mount;
                let same_region = matches!(
                    (policy, other_pol),
                    (MountPolicy::PermanentStatic, MountPolicy::PermanentStatic)
                ) || (!matches!(policy, MountPolicy::PermanentStatic)
                    && !matches!(other_pol, MountPolicy::PermanentStatic)
                    && policy.co_mounted_with(other_pol));
                (same_region || reservation.protects_against(other_pol, banks) || other.protects_against(policy, banks))
                    && lo < other.hi && other.lo < hi
            });
            if let Some(other) = conflict {
                lo = other.hi;
            } else {
                if hi > cap {
                    return Err(V2CompilerError::SlotCapacityExhausted {
                        bank: policy.wire_key().to_string(),
                        layer,
                        requested: hi,
                        capacity: cap,
                    });
                }
                self.occupied.push(reservation);
                return Ok((lo, hi));
            }
        }
    }
}

fn scoped_label(w: &PendingWire, leaf_index: usize) -> String {
    let mut prefix = String::new();
    for segment in w.scope_segments_rev.iter().rev() {
        prefix.push_str(segment);
        prefix.push('/');
    }
    match &w.wire.leaf_name {
        Some(name) => format!("{prefix}{name}"),
        None => format!("{prefix}#{leaf_index}"),
    }
}

fn verify_non_vacuous_inhibitions(
    checks: &[ExplicitInhibitEdge],
    uid_meta: &BTreeMap<usize, (String, MountPolicy, TriggerHandle, LayerIndex)>,
) -> Result<(), V2CompilerError> {
    for chk in checks {
        let mut active_pairs = 0usize;
        for (layer, l_uids) in &chk.low_uids_by_layer {
            if let Some(h_uids) = chk.high_uids_by_layer.get(layer) {
                for l_u in l_uids {
                    for h_u in h_uids {
                        if let (Some((_, l_pol, _, _)), Some((_, h_pol, _, _))) =
                            (uid_meta.get(l_u), uid_meta.get(h_u))
                        {
                            if l_pol.co_mounted_with(*h_pol) {
                                active_pairs += 1;
                            }
                        }
                    }
                }
            }
        }
        if active_pairs == 0 {
            return Err(V2CompilerError::VacuousInhibition {
                high_scope: chk.high_desc.clone(),
                low_scope: chk.low_desc.clone(),
            });
        }
    }
    Ok(())
}

type CoalesceKey = (
    Option<usize>,
    Vec<usize>,
    TriggerHandle,
    String,
    usize,
    Vec<(TriggerHandle, LayerIndex)>,
);

pub(super) fn finalize_register_plan(
    mut summary: SubtreeSummary,
    widened_slot_capacity: usize,
    kv_group_sizes_by_gqa: Option<&BTreeMap<usize, usize>>,
    isolated_omissions: &BTreeSet<usize>,
) -> Result<RegisterAllocationPlan, V2CompilerError> {
    let mut global_labels = BTreeSet::new();
    let mut uid_meta: BTreeMap<usize, (String, MountPolicy, TriggerHandle, LayerIndex)> =
        BTreeMap::new();
    let mut driver_banks = DriverBanks::new();
    let mut drivers_by_bank = BTreeMap::<CartridgeBank, BTreeSet<ClipboardSlotId>>::new();
    let mut labels_and_spans = Vec::with_capacity(summary.wires.len());

    for (leaf_index, w) in summary.wires.iter().enumerate() {
        let layer_idx = w.host_layer;
        let span = w.span.clone().unwrap_or_default();
        if let Some((slot, bank)) = super::phase_carrier::declared_driver(&w.wire, span.mount)? {
            drivers_by_bank.entry(bank).or_default().insert(slot);
            if !driver_banks.entry(slot).or_default().insert(bank) {
                return Err(V2CompilerError::WireIntegrity("multiple phase carriers drive the same installed slot in one bank".into()));
            }
        }
        let label = scoped_label(w, leaf_index);
        if !global_labels.insert(label.clone()) {
            return Err(V2CompilerError::DuplicateRuleName { rule: label });
        }
        uid_meta.insert(
            w.uid,
            (label.clone(), span.mount, w.wire.trigger(), layer_idx),
        );
        labels_and_spans.push((label, span));
    }

    verify_non_vacuous_inhibitions(&summary.inhibit_checks, &uid_meta)?;
    validate_buses_and_inject_self_inhibition(
        &mut summary.wires,
        &labels_and_spans,
        kv_group_sizes_by_gqa,
    )?;

    let resolve_inhib = |low_pol: MountPolicy, uids: &[usize]| -> Vec<InhibitorRef> {
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        for u in uids {
            if let Some((lbl, h_pol, trig, ly)) = uid_meta.get(u) {
                if low_pol.co_mounted_with(*h_pol) && seen.insert((*trig, *ly)) {
                    out.push(InhibitorRef {
                        label: lbl.clone(),
                        trigger: *trig,
                        layer: *ly,
                    });
                }
            }
        }
        out.sort_by_key(|r| (r.trigger, r.layer));
        out
    };

    let mut damping_layers = BTreeSet::new();
    let mut group_index_by_key: BTreeMap<CoalesceKey, usize> = BTreeMap::new();
    let mut groups: Vec<AllocatedCoalescedGroup> = Vec::new();
    let mut allocated_wires = Vec::with_capacity(summary.wires.len());

    let mut group_by_uid = BTreeMap::new();
    for (idx, (w, (label, span))) in summary.wires.into_iter().zip(labels_and_spans).enumerate() {
        let predecessor_groups: BTreeSet<_> = w.upstream_uids.iter().map(|u| group_by_uid[u]).collect();
        let host_mlp_layer = w.host_layer.get();
        if matches!(w.wire.organ(), crate::ir::Organ::DampHeadwind { .. })
            && span.mount == MountPolicy::PermanentStatic
            && !damping_layers.insert(host_mlp_layer)
        {
            return Err(V2CompilerError::NativeHeadwindHostOccupied { layer: host_mlp_layer });
        }
        let wire_bank_key = span.mount.wire_key().to_string();
        let inhibited_by = resolve_inhib(span.mount, &w.inhibited_by_uids);
        if matches!(w.wire.organ(), crate::ir::Organ::PhaseCarrier { .. }) && !inhibited_by.is_empty() {
            return Err(V2CompilerError::WireIntegrity("a bank-presence carrier has no conditional inhibitor".into()));
        }
        let inhib_key: Vec<(TriggerHandle, LayerIndex)> =
            inhibited_by.iter().map(|r| (r.trigger, r.layer)).collect();
        let key: CoalesceKey = (
            (isolated_omissions.contains(&idx) || w.wire.required_slot_span() == 0
                || matches!(w.wire.organ(), crate::ir::Organ::MarginAssist { .. } | crate::ir::Organ::PhaseCarrier { .. }))
            .then_some(w.uid),
            predecessor_groups.iter().copied().collect(),
            w.wire.trigger(),
            wire_bank_key.clone(),
            host_mlp_layer,
            inhib_key,
        );

        let group_id = if let Some(&gid) = group_index_by_key.get(&key) {
            groups[gid].member_wire_indices.push(idx);
            gid
        } else {
            let gid = groups.len();
            group_index_by_key.insert(key, gid);
            groups.push(AllocatedCoalescedGroup {
                group_id: gid,
                predecessor_groups,
                conditioning_groups: BTreeSet::new(),
                group_label: label.clone(),
                trigger: w.wire.trigger(),
                mount_policy: span.mount,
                wire_bank_key: wire_bank_key.clone(),
                host_mlp_layer,
                rel_slot_lo: 0,
                rel_slot_hi: 0,
                inhibited_by: inhibited_by.clone(),
                member_wire_indices: vec![idx],
            });
            gid
        };

        group_by_uid.insert(w.uid,group_id);
        allocated_wires.push(AllocatedWireLeaf {
            label,
            wire: w.wire,
            span,
            wire_bank_key,
            host_mlp_layer,
            coalesce_group_id: group_id,
            rel_slot_lo: 0,
            rel_slot_hi: 0,
            inhibited_by,
        });
    }

    let mut books: BTreeMap<usize, LayerSlotBook> = BTreeMap::new();
    for g in &groups {
        if matches!(g.mount_policy, MountPolicy::PermanentStatic) && !isolated_omissions.contains(&g.member_wire_indices[0]) {
            books.entry(g.host_mlp_layer).or_default().reserve_static(
                g.host_mlp_layer,
                allocated_wires[g.member_wire_indices[0]]
                    .wire
                    .required_slot_span(),
                widened_slot_capacity,
            )?;
        }
    }

    // A bank contains one physical homogeneous reference. Separate logical groups
    // keep the native slot, shutter role, signed controls and ordinals of each user.
    let mut bank_references = BTreeMap::<CartridgeBank, (usize, usize, usize)>::new();
    let empty_drivers = BTreeSet::new();
    let mut max_used = 0usize;
    for g in &mut groups {
        let wire = &allocated_wires[g.member_wire_indices[0]].wire;
        let carrier_bank = match (wire.organ(), g.mount_policy) {
            (crate::ir::Organ::PhaseCarrier { .. }, MountPolicy::DynamicBank(bank)) => Some(bank),
            _ => None,
        };
        // Banked native damping must be a switched SwiGLU pair. Reserve it with
        // every other actuator so independent duties can share a measured host.
        let span = match (wire.organ(), g.mount_policy) {
            (crate::ir::Organ::DampHeadwind { .. }, MountPolicy::DynamicBank(_)) => 2,
            _ => wire.required_slot_span(),
        };
        let (rel_lo, rel_hi) = if isolated_omissions.contains(&g.member_wire_indices[0]) {
            (0, 0)
        } else if let Some(&(first, lo, hi)) = carrier_bank.and_then(|b| bank_references.get(&b)) {
            if !super::same_reference(wire.organ(), allocated_wires[first].wire.organ()) {
                return Err(V2CompilerError::WireIntegrity(format!(
                    "incompatible homogeneous references in {}: {} and {}",
                    g.wire_bank_key, allocated_wires[first].label, g.group_label
                )));
            }
            (lo, hi)
        } else {
            let drivers = carrier_bank.map(|bank| &drivers_by_bank[&bank]).unwrap_or(&empty_drivers);
            let range = books.entry(g.host_mlp_layer).or_default().alloc(
                g.mount_policy, drivers, &driver_banks, g.host_mlp_layer, span, widened_slot_capacity,
            )?;
            if let Some(bank) = carrier_bank {
                bank_references.insert(bank, (g.member_wire_indices[0], range.0, range.1));
            }
            range
        };
        g.rel_slot_lo = rel_lo;
        g.rel_slot_hi = rel_hi;
        if g.member_wire_indices.len() > 1 {
            g.group_label = format!("{}[+{}]", g.group_label, g.member_wire_indices.len() - 1);
        }
        max_used = max_used.max(rel_hi);
        for &w_idx in &g.member_wire_indices {
            allocated_wires[w_idx].rel_slot_lo = rel_lo;
            allocated_wires[w_idx].rel_slot_hi = rel_hi;
        }
    }

    // A pre-MLP receiver can depend on lower-layer writes on its own token or on
    // earlier tokens through attention/recurrent state. Equal-layer MLPs share
    // their read input. Bank switching follows the original tape on every token.
    if allocated_wires.iter().any(|w| !w.span.fit_history_banks.is_empty()) {
        let mut ordered: Vec<_> = (0..groups.len()).collect();
        ordered.sort_by_key(|&id| groups[id].host_mlp_layer);
        for (n, &id) in ordered.iter().enumerate() {
            let group = &groups[id];
            let banks: BTreeSet<_> = group.member_wire_indices.iter()
                .flat_map(|&i| &allocated_wires[i].span.fit_history_banks).copied().collect();
            let mut physical = BTreeSet::new();
            for &ancestor in &group.predecessor_groups {
                physical.extend(&groups[ancestor].conditioning_groups);
            }
            for &prior in &ordered[..n] {
                let writer = &groups[prior];
                if writer.host_mlp_layer < group.host_mlp_layer
                    && banks.iter().any(|&bank| writer.mount_policy.co_mounted_with(MountPolicy::DynamicBank(bank))) {
                    physical.insert(prior);
                    physical.extend(writer.fit_predecessors());
                }
            }
            physical.retain(|up| !group.predecessor_groups.contains(up));
            groups[id].conditioning_groups = physical;
        }
    }
    Ok(RegisterAllocationPlan {
        allocated_wires,
        coalesced_groups: groups,
        max_widened_slots_used: max_used,
    })
}
