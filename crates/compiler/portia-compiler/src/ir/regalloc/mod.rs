//! Automatic Neural Register Allocator, Distributive Scope Resolver, & $\mathfrak{so}(d)$ Coalesce
//! Equivalence Planner (`ir::regalloc`).

mod phase_carrier;
pub(crate) use phase_carrier::same_reference;
mod slots;

use self::slots::finalize_register_plan;
use crate::error::V2CompilerError;
use crate::ir::{Circuit, CircuitFrame, HostSpan, TriggerHandle, WireLeaf};
use portia_core::hylo::CollapsibleExt;
use portia_core::{LayerIndex, MountPolicy};
use serde::{Deserialize, Serialize};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};

/// Priority inhibitor reference resolved to human-readable label and `(TriggerHandle, LayerIndex)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InhibitorRef {
    pub label: String,
    pub trigger: TriggerHandle,
    pub layer: LayerIndex,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AllocatedWireLeaf {
    pub label: String,
    pub wire: WireLeaf,
    pub span: HostSpan,
    pub wire_bank_key: String,
    pub host_mlp_layer: usize,
    pub coalesce_group_id: usize,
    pub rel_slot_lo: usize,
    pub rel_slot_hi: usize,
    pub inhibited_by: Vec<InhibitorRef>,
}

/// Alias keeping `AllocatedIntentRule` consumers aligned cleanly with `AllocatedWireLeaf`.
pub type AllocatedIntentRule = AllocatedWireLeaf;

/// Co-triggered, co-mounted, co-inhibited same-layer equivalence class lowered to **at most 1**
/// 2-slot `SO(d)` rotation via Lie-algebra $\mathfrak{so}(d)$ generator summation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AllocatedCoalescedGroup {
    pub group_id: usize,
    /// Authored sequential predecessors required on the replayed history.
    pub predecessor_groups: BTreeSet<usize>,
    /// Additional lower-layer writers replayed wherever their phase occurs on the tape.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub conditioning_groups: BTreeSet<usize>,
    pub group_label: String,
    pub trigger: TriggerHandle,
    pub mount_policy: MountPolicy,
    pub wire_bank_key: String,
    pub host_mlp_layer: usize,
    pub rel_slot_lo: usize,
    pub rel_slot_hi: usize,
    pub inhibited_by: Vec<InhibitorRef>,
    pub member_wire_indices: Vec<usize>,
}

impl AllocatedCoalescedGroup {
    pub fn fit_predecessors(&self) -> BTreeSet<usize> {
        self.predecessor_groups.union(&self.conditioning_groups).copied().collect()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegisterAllocationPlan {
    pub allocated_wires: Vec<AllocatedWireLeaf>,
    pub coalesced_groups: Vec<AllocatedCoalescedGroup>,
    pub max_widened_slots_used: usize,
}

impl RegisterAllocationPlan {
    /// Canonical physical allocation, including the actual receivers, slots, priorities and head usage.
    pub fn physical_sha256(&self) -> Result<String, V2CompilerError> {
        self.physical_groups_sha256(&(0..self.coalesced_groups.len()).collect())
    }
    pub fn physical_groups_sha256(
        &self,
        group_ids: &BTreeSet<usize>,
    ) -> Result<String, V2CompilerError> {
        portia_arch::wire::deployment::PhysicalGroupRecord::allocation_sha256(&self.physical_records(group_ids)?)
    }
    pub(crate) fn physical_records(
        &self, group_ids: &BTreeSet<usize>,
    ) -> Result<Vec<portia_arch::wire::deployment::PhysicalGroupRecord>, V2CompilerError> {
        let symbols = crate::ir::IrDocument::from_allocation(self);
        let leaf_index: BTreeMap<&str, usize> = self
            .allocated_wires
            .iter()
            .enumerate()
            .map(|(i, w)| (w.label.as_str(), i))
            .collect();
        let mut records = Vec::with_capacity(group_ids.len());
        for &id in group_ids {
            let g = self.coalesced_groups.get(id).ok_or_else(|| {
                V2CompilerError::WireIntegrity(format!("unknown physical group {id}"))
            })?;
            let priorities: Vec<_> = g
                .inhibited_by
                .iter()
                .map(|r| {
                    leaf_index.get(r.label.as_str()).copied().ok_or_else(|| {
                        V2CompilerError::WireIntegrity("unallocated group inhibitor".into())
                    })
                })
                .collect::<Result<_, _>>()?;
            let mut resources = Vec::with_capacity(g.member_wire_indices.len());
            for &i in &g.member_wire_indices {
                let leaf = self.allocated_wires.get(i).ok_or_else(|| {
                    V2CompilerError::WireIntegrity("unallocated member leaf".into())
                })?;
                let resource = match leaf.wire.organ() {
                    crate::ir::Organ::SubmergedPointer {
                        window, actuation, ..
                    } => {
                        let mut actuation = actuation.clone();
                        if let crate::ir::PointerActuation::AttendNaturalKeys { key_span, .. } = &mut actuation {
                            let id = symbols.published_id(key_span.id()).ok_or_else(|| {
                                V2CompilerError::WireIntegrity("undeclared physical key span".into())
                            })?;
                            *key_span = crate::ir::KeySpanLocus::from_id(id);
                        }
                        serde_json::to_value((window, actuation))
                    }
                    crate::ir::Organ::EpistemicStamp { bus, .. }
                    | crate::ir::Organ::EpistemicRead { bus, .. } => {
                        serde_json::to_value((bus.window(), bus.symbolic_copy_heads()))
                    }
                    organ @ crate::ir::Organ::PhaseCarrier { .. } => serde_json::to_value(organ),
                    crate::ir::Organ::PinIntent { clipboard } => serde_json::to_value(symbols.published_clipboard(clipboard.clone())?),
                    crate::ir::Organ::DeltaNetControl {
                        window, actuation, ..
                    } => serde_json::to_value((window, actuation)),
                    _ => Ok(serde_json::Value::Null),
                }
                .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;
                resources.push(serde_json::to_string(&resource).map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?);
            }
            let mut predecessors = g.predecessor_groups.clone();
            predecessors.extend(g.conditioning_groups.intersection(group_ids));
            records.push(portia_arch::wire::deployment::PhysicalGroupRecord {
                id: g.group_id, members: g.member_wire_indices.clone(), predecessors,
                mount: g.mount_policy, layer: g.host_mlp_layer, slots: (g.rel_slot_lo, g.rel_slot_hi),
                inhibitors: priorities, resources,
            });
        }
        Ok(records)
    }
}

#[derive(Clone)]
pub(crate) struct PendingWire {
    pub uid: usize,
    pub host_layer: LayerIndex,
    pub wire: WireLeaf,
    pub span: Option<HostSpan>,
    pub scope_segments_rev: Vec<String>,
    pub inhibited_by_uids: Vec<usize>,
    pub upstream_uids: Vec<usize>,
}

#[derive(Clone)]
pub(crate) struct ExplicitInhibitEdge {
    pub high_desc: String,
    pub low_desc: String,
    pub high_uids_by_layer: BTreeMap<usize, Vec<usize>>,
    pub low_uids_by_layer: BTreeMap<usize, Vec<usize>>,
}

#[derive(Clone, Default)]
pub(crate) struct SubtreeSummary {
    pub wires: Vec<PendingWire>,
    pub uids_by_layer: BTreeMap<usize, Vec<usize>>,
    pub inhibit_checks: Vec<ExplicitInhibitEdge>,
}

fn push_uids(dst: &mut Vec<usize>, src: &[usize]) {
    for &u in src {
        if !dst.contains(&u) {
            dst.push(u);
        }
    }
}

fn join(mut l: SubtreeSummary, r: SubtreeSummary) -> SubtreeSummary {
    l.wires.extend(r.wires);
    l.inhibit_checks.extend(r.inhibit_checks);
    for (ly, us) in r.uids_by_layer {
        l.uids_by_layer.entry(ly).or_default().extend(us);
    }
    l
}

fn summarize_scope_desc(s: &SubtreeSummary) -> String {
    match s.wires.first() {
        Some(w) => {
            if let Some(ref name) = w.wire.leaf_name {
                name.clone()
            } else {
                format!("{}@L{}", w.wire.trigger(), w.host_layer)
            }
        }
        None => "<empty>".to_string(),
    }
}

/// Resolve scopes, check `VacuousInhibition` & `EpistemicBus` laws, coalesce co-triggered
/// $\mathfrak{so}(d)$ equivalence classes, and allocate disjoint 2-slot SwiGLU pairs.
pub fn allocate_neural_registers(
    circuit: &Circuit,
    widened_slot_capacity: usize,
) -> Result<RegisterAllocationPlan, V2CompilerError> {
    allocate_neural_registers_with_kv_groups(circuit, widened_slot_capacity, None)
}

pub(crate) fn allocate_neural_registers_with_kv_groups(
    circuit: &Circuit,
    widened_slot_capacity: usize,
    kv_group_sizes_by_gqa: Option<&BTreeMap<usize, usize>>,
) -> Result<RegisterAllocationPlan, V2CompilerError> {
    let next_uid = Cell::new(0usize);
    let alloc_uid = || {
        let u = next_uid.get();
        next_uid.set(u + 1);
        u
    };

    let summary_res: Result<SubtreeSummary, V2CompilerError> = circuit.collapse_frames(
        |frame: CircuitFrame<Result<SubtreeSummary, V2CompilerError>>| match frame {
            CircuitFrame::Wire(w) => {
                if let Some(ref name) = w.leaf_name {
                    if name.trim().is_empty() {
                        return Err(V2CompilerError::DuplicateRuleName { rule: name.clone() });
                    }
                }
                let uid = alloc_uid();
                let host_layer = w.host_mlp_layer()?;
                let layer = host_layer.get();
                Ok(SubtreeSummary {
                    wires: vec![PendingWire {
                        uid,
                        host_layer,
                        wire: *w,
                        span: None,
                        scope_segments_rev: Vec::new(),
                        inhibited_by_uids: Vec::new(),
                        upstream_uids: Vec::new(),
                    }],
                    uids_by_layer: BTreeMap::from([(layer, vec![uid])]),
                    inhibit_checks: Vec::new(),
                })
            }
            CircuitFrame::Parallel(lhs, rhs) => Ok(join(lhs?, rhs?)),
            CircuitFrame::Seq(lhs, rhs) => {
                let l = lhs?;
                let mut r = rhs?;
                for w in &mut r.wires {
                    w.upstream_uids.extend(l.wires.iter().map(|up| up.uid));
                    w.upstream_uids.sort_unstable();
                }
                Ok(join(l, r))
            }
            CircuitFrame::Inhibit { high, low } => {
                let (mut h, mut lw) = (high?, low?);
                let check = ExplicitInhibitEdge {
                    high_desc: summarize_scope_desc(&h),
                    low_desc: summarize_scope_desc(&lw),
                    high_uids_by_layer: h.uids_by_layer.clone(),
                    low_uids_by_layer: lw.uids_by_layer.clone(),
                };
                for w in &mut lw.wires {
                    if let Some(hu) = h.uids_by_layer.get(&w.host_layer.get()) {
                        push_uids(&mut w.inhibited_by_uids, hu);
                    }
                }
                h.wires.extend(lw.wires);
                h.inhibit_checks.extend(lw.inhibit_checks);
                h.inhibit_checks.push(check);
                for (ly, us) in lw.uids_by_layer {
                    h.uids_by_layer.entry(ly).or_default().extend(us);
                }
                Ok(h)
            }
            CircuitFrame::Mounted { span, inner } => {
                let mut s = inner?;
                for w in &mut s.wires {
                    if w.span.is_none() {
                        w.span = Some(span.clone());
                    }
                }
                Ok(s)
            }
            CircuitFrame::Scoped { segment, inner } => {
                if segment.trim().is_empty() {
                    return Err(V2CompilerError::DuplicateRuleName { rule: segment });
                }
                let mut s = inner?;
                for w in &mut s.wires {
                    w.scope_segments_rev.push(segment.clone());
                }
                Ok(s)
            }
        },
    );
    let summary = summary_res?;
    let none = BTreeSet::new();
    if !summary.wires.iter().any(|w| w.wire.rapid_omitted) {
        return finalize_register_plan(summary, widened_slot_capacity, kv_group_sizes_by_gqa, &none);
    }
    // Only a mixed group changes the allocation. A whole-bank disable or a singleton
    // keeps its historical physical coordinates and group numbering.
    let original = finalize_register_plan(summary.clone(), widened_slot_capacity, kv_group_sizes_by_gqa, &none)?;
    let mut isolated = BTreeSet::new();
    for group in &original.coalesced_groups {
        if group.member_wire_indices.iter().any(|&i| !original.allocated_wires[i].wire.rapid_omitted) {
            isolated.extend(group.member_wire_indices.iter().copied()
                .filter(|&i| original.allocated_wires[i].wire.rapid_omitted));
        }
    }
    if isolated.is_empty() {
        Ok(original)
    } else {
        finalize_register_plan(summary, widened_slot_capacity, kv_group_sizes_by_gqa, &isolated)
    }
}
