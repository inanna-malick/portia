//! Physical per-layer SwiGLU slot bookkeeper, `VacuousInhibition` guard, & $\mathfrak{so}(d)$
//! equivalence-class slot allocator for [`super`] (`ir::regalloc_slots`).

use crate::error::V2CompilerError;
use crate::ir::bus::check::validate_buses_and_inject_self_inhibition;
use crate::ir::regalloc::{
    AllocatedCoalescedGroup, AllocatedWireLeaf, ExplicitInhibitEdge, InhibitorRef, PendingWire,
    RegisterAllocationPlan, SubtreeSummary,
};
use crate::ir::TriggerHandle;
use portia_core::{LayerIndex, MountPolicy};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
struct LayerSlotBook {
    static_floor: usize,
    occupied: Vec<(MountPolicy, usize, usize)>,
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
            let conflict = self.occupied.iter().find(|&&(other_pol, o_lo, o_hi)| {
                let same_region = matches!(
                    (policy, other_pol),
                    (MountPolicy::PermanentStatic, MountPolicy::PermanentStatic)
                ) || (!matches!(policy, MountPolicy::PermanentStatic)
                    && !matches!(other_pol, MountPolicy::PermanentStatic)
                    && policy.co_mounted_with(other_pol));
                same_region && lo < o_hi && o_lo < hi
            });
            if let Some(&(_, _, o_hi)) = conflict {
                lo = o_hi;
            } else {
                if hi > cap {
                    return Err(V2CompilerError::SlotCapacityExhausted {
                        bank: policy.wire_key().to_string(),
                        layer,
                        requested: hi,
                        capacity: cap,
                    });
                }
                self.occupied.push((policy, lo, hi));
                return Ok((lo, hi));
            }
        }
    }
}

fn compose_scoped_base(w: &PendingWire) -> (String, bool) {
    let mut prefix = String::new();
    for seg in w.scope_segments_rev.iter().rev() {
        prefix.push_str(seg);
        prefix.push('/');
    }
    match &w.wire.leaf_name {
        Some(name) => (format!("{prefix}{name}"), true),
        None => (
            format!("{prefix}{}@L{}", w.wire.trigger(), w.host_layer),
            false,
        ),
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
) -> Result<RegisterAllocationPlan, V2CompilerError> {
    let mut auto_counts: BTreeMap<String, usize> = BTreeMap::new();
    for w in &summary.wires {
        let (base, is_explicit) = compose_scoped_base(w);
        if !is_explicit {
            *auto_counts.entry(base).or_insert(0) += 1;
        }
    }

    let mut auto_seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut global_labels = BTreeSet::new();
    let mut uid_meta: BTreeMap<usize, (String, MountPolicy, TriggerHandle, LayerIndex)> =
        BTreeMap::new();
    let mut labels_and_spans = Vec::with_capacity(summary.wires.len());

    for w in &summary.wires {
        let layer_idx = w.host_layer;
        let span = w.span.clone().unwrap_or_default();
        let (base, is_explicit) = compose_scoped_base(w);
        let label = if is_explicit {
            base
        } else if auto_counts.get(&base).copied().unwrap_or(0) > 1 {
            let k = auto_seen.entry(base.clone()).or_insert(0);
            let lbl = format!("{base}#{k}");
            *k += 1;
            lbl
        } else {
            base
        };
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
            && !damping_layers.insert(host_mlp_layer)
        {
            return Err(V2CompilerError::NativeHeadwindHostOccupied { layer: host_mlp_layer });
        }
        let wire_bank_key = span.mount.wire_key().to_string();
        let inhibited_by = resolve_inhib(span.mount, &w.inhibited_by_uids);
        let inhib_key: Vec<(TriggerHandle, LayerIndex)> =
            inhibited_by.iter().map(|r| (r.trigger, r.layer)).collect();
        let key: CoalesceKey = (
            (w.wire.required_slot_span() == 0
                || matches!(w.wire.organ(), crate::ir::Organ::MarginAssist { .. }))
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
        if matches!(g.mount_policy, MountPolicy::PermanentStatic) {
            books.entry(g.host_mlp_layer).or_default().reserve_static(
                g.host_mlp_layer,
                allocated_wires[g.member_wire_indices[0]]
                    .wire
                    .required_slot_span(),
                widened_slot_capacity,
            )?;
        }
    }

    let mut max_used = 0usize;
    for g in &mut groups {
        let (rel_lo, rel_hi) = books.entry(g.host_mlp_layer).or_default().alloc(
            g.mount_policy,
            g.host_mlp_layer,
            allocated_wires[g.member_wire_indices[0]]
                .wire
                .required_slot_span(),
            widened_slot_capacity,
        )?;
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

    Ok(RegisterAllocationPlan {
        allocated_wires,
        coalesced_groups: groups,
        max_widened_slots_used: max_used,
    })
}
