//! Automatic Neural Register Allocator, Distributive Scope Resolver, & $\mathfrak{so}(d)$ Coalesce
//! Equivalence Planner (`ir::regalloc`).

mod slots;

use crate::error::V2CompilerError;
use self::slots::finalize_register_plan;
use crate::ir::{Circuit, CircuitFrame, HostSpan, TriggerHandle, WireLeaf};
use portia_core::hylo::CollapsibleExt;
use portia_core::{LayerIndex, MountPolicy};
use serde::{Deserialize, Serialize};
use std::cell::Cell;
use std::collections::BTreeMap;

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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegisterAllocationPlan {
    pub allocated_wires: Vec<AllocatedWireLeaf>,
    pub coalesced_groups: Vec<AllocatedCoalescedGroup>,
    pub max_widened_slots_used: usize,
}

#[derive(Clone)]
pub(crate) struct PendingWire {
    pub uid: usize,
    pub host_layer: LayerIndex,
    pub wire: WireLeaf,
    pub span: Option<HostSpan>,
    pub scope_segments_rev: Vec<String>,
    pub inhibited_by_uids: Vec<usize>,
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
                    }],
                    uids_by_layer: BTreeMap::from([(layer, vec![uid])]),
                    inhibit_checks: Vec::new(),
                })
            }
            CircuitFrame::Parallel(lhs, rhs) | CircuitFrame::Seq(lhs, rhs) => {
                let (mut l, r) = (lhs?, rhs?);
                l.wires.extend(r.wires);
                l.inhibit_checks.extend(r.inhibit_checks);
                for (ly, us) in r.uids_by_layer {
                    l.uids_by_layer.entry(ly).or_default().extend(us);
                }
                Ok(l)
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
    finalize_register_plan(summary_res?, widened_slot_capacity, kv_group_sizes_by_gqa)
}
