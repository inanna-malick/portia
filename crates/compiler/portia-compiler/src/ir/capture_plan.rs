//! Static topological `CapturePlan` introspection (`circuit.capture_plan()`) (`ir::capture_plan`).
//!
//! Computes exact causal capture stages (`Seq` DAG), required `(TriggerHandle, LayerIndex)`
//! cursor captures, `(KeySpanLocus, GqaWindow)` natural-key spans, `(Locus, LayerIndex)` benign
//! contrasts, and `EpistemicBus` summaries—validating structural laws before touching GPU/Clarabel.

pub mod placement;

use crate::discovery::gqa_bus::EpistemicAxis;
use crate::error::V2CompilerError;
use crate::ir::bus::EpistemicBus;
use crate::ir::gqa::pointer_actuation::PointerActuation;
use crate::ir::gqa::GqaWindow;
use crate::ir::handles::{KeySpanLocus, Locus, TriggerHandle};
use crate::ir::organ::Organ;
use crate::ir::regalloc::allocate_neural_registers;
use crate::ir::{Circuit, CircuitFrame};
use portia_core::hylo::CollapsibleExt;
use portia_core::{LayerIndex, MountPolicy};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use portia_arch::ir_id::EpistemicBusId;

/// Single topological forward-pass capture stage in a [`CapturePlan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaptureStageSpec {
    pub stage_index: usize,
    /// IDs in the allocation for this circuit. A merged physical group is indivisible.
    pub receiver_groups: BTreeSet<usize>,
    pub predecessor_groups: BTreeSet<usize>,
    /// Runtime bank at this cursor, or permanently resident on every bank.
    pub mount: MountPolicy,
    /// Upstream host MLP layers that MUST be compiled and mounted before capturing this stage.
    pub upstream_mounted_layers: BTreeSet<LayerIndex>,
    pub triggers: BTreeSet<(TriggerHandle, LayerIndex)>,
    pub key_spans: BTreeSet<(KeySpanLocus, GqaWindow)>,
    pub benign_contrasts: BTreeSet<(Locus, LayerIndex)>,
}

/// Summary of an [`EpistemicBus`] discovered inside a [`Circuit`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpistemicBusPlan {
    pub bus: EpistemicBus,
    pub axes_stamped: BTreeSet<EpistemicAxis>,
    pub reader_count: usize,
}

/// Complete static capture & staging plan extracted from `circuit.capture_plan()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapturePlan {
    /// Full primary capture sweep; concrete register counts become available after binding.
    pub candidates: Vec<placement::CandidateCapture>,
    pub requires_binding: bool,
    /// Longest causal path before binding, or number of concrete capture stages afterwards.
    pub causal_depth: usize,
    pub stages: Vec<CaptureStageSpec>,
    pub all_triggers: BTreeSet<(TriggerHandle, LayerIndex)>,
    pub key_spans: BTreeSet<(KeySpanLocus, GqaWindow)>,
    pub benign_contrasts: BTreeSet<(Locus, LayerIndex)>,
    pub epistemic_buses: Vec<EpistemicBusPlan>,
    pub coalesced_slot_groups: usize,
    pub max_widened_slots_used: usize,
}

#[derive(Clone)]
struct StageLeafReq {
    label: String,
    trigger: TriggerHandle,
    layer: LayerIndex,
    key_span: Option<(KeySpanLocus, GqaWindow)>,
    benign_contrast: Option<(Locus, LayerIndex)>,
}

/// Physical input channels required by a receiver in the original allocation.
/// A plain sequential edge constrains fit order and has no carrier of its own.
pub(crate) fn structural_producers(
    a: &crate::ir::regalloc::RegisterAllocationPlan,
) -> Vec<BTreeMap<usize, BTreeSet<String>>> {
    use portia_arch::wire::PulseDriver;
    let mut producers = vec![BTreeMap::<usize, BTreeSet<String>>::new(); a.coalesced_groups.len()];
    let doc = crate::ir::IrDocument::from_allocation(a);
    for w in &a.allocated_wires {
        let needed = &mut producers[w.coalesce_group_id];
        for upstream in &a.allocated_wires {
            let mut require = |reason| {
                needed
                    .entry(upstream.coalesce_group_id)
                    .or_default()
                    .insert(reason);
            };
            match (w.wire.organ(), upstream.wire.organ()) {
                (
                    Organ::EpistemicRead {
                        bus, projection, ..
                    },
                    Organ::EpistemicStamp {
                        bus: source, axis, ..
                    },
                ) if bus.id() == source.id()
                    && projection.iter().any(|(selected, _)| selected == *axis) =>
                {
                    require(format!(
                        "bus {} axis {axis}",
                        doc.published_id(bus.id()).unwrap_or(bus.id())
                    ));
                }
                (Organ::PinIntent { clipboard }, Organ::ResidualRotation { target_dir, .. })
                    if target_dir.is_empty()
                        && a.coalesced_groups[w.coalesce_group_id]
                            .predecessor_groups
                            .contains(&upstream.coalesce_group_id) =>
                {
                    let wanted = |driver: &PulseDriver| {
                        matches!((driver, upstream.wire.trigger()),
                        (PulseDriver::SemanticTwinDiode { locus }, TriggerHandle::Locus(source)) if *locus == source.id())
                    };
                    for slot in &clipboard.slots {
                        for (port, driver) in [
                            ("latch", &slot.latch),
                            ("discharge", &slot.discharge),
                            ("read", &slot.read),
                        ] {
                            if wanted(driver) {
                                require(format!(
                                    "clipboard slot {} {port} sensor {}",
                                    doc.published_id(slot.id).unwrap_or(slot.id),
                                    upstream.label
                                ));
                            }
                        }
                    }
                    if wanted(&clipboard.span_close) {
                        require(format!("clipboard span-close sensor {}", upstream.label));
                    }
                }
                (
                    Organ::PinIntent { clipboard },
                    Organ::PhaseCarrier {
                        installed_slot,
                        role,
                        ..
                    },
                ) => {
                    if let portia_core::MountPolicy::DynamicBank(bank) = upstream.span.mount {
                        if clipboard.slots.iter().any(|slot| {
                            doc.published_id(slot.id) == Some(*installed_slot)
                                && slot.phase_roles.get(&bank) == Some(role)
                        }) {
                            require(format!("u₀ carrier for clipboard slot {installed_slot} bank {} role {role:?}",bank.wire_key()));
                        }
                    }
                }
                _ => {}
            }
            if w.inhibited_by.iter().any(|i| i.label == upstream.label) {
                require(format!("priority inhibitor {}", upstream.label));
            }
        }
    }
    producers
}

pub(crate) fn build_capture_plan(circuit: &Circuit, retained: Option<&BTreeSet<usize>>) -> Result<CapturePlan, V2CompilerError> {
    let candidates = placement::capture(circuit, None)?;
    let needs_binding = circuit.collapse_frames(|frame: CircuitFrame<bool>| match frame {
        CircuitFrame::Wire(w) => w.host_mlp_layer().is_err(),
        CircuitFrame::Parallel(a, b)
        | CircuitFrame::Seq(a, b)
        | CircuitFrame::Inhibit { high: a, low: b } => a || b,
        CircuitFrame::Mounted { inner, .. } | CircuitFrame::Scoped { inner, .. } => inner,
    });
    if needs_binding {
        let all_triggers = candidates
            .iter()
            .flat_map(|c| {
                c.sites
                    .iter()
                    .filter(|s| s.visit.get() == 0)
                    .map(|s| (c.trigger, s.layer))
            })
            .collect();
        let causal_depth = circuit.collapse_frames(|f: CircuitFrame<usize>| match f {
            CircuitFrame::Wire(_) => 1,
            CircuitFrame::Seq(a, b) => a + b,
            CircuitFrame::Parallel(a, b) | CircuitFrame::Inhibit { high: a, low: b } => a.max(b),
            CircuitFrame::Scoped { inner, .. } | CircuitFrame::Mounted { inner, .. } => inner,
        });
        return Ok(CapturePlan {
            candidates,
            requires_binding: true,
            causal_depth,
            stages: Vec::new(),
            all_triggers,
            key_spans: BTreeSet::new(),
            benign_contrasts: BTreeSet::new(),
            epistemic_buses: Vec::new(),
            coalesced_slot_groups: 0,
            max_widened_slots_used: 0,
        });
    }
    let reg_plan = allocate_neural_registers(circuit, usize::MAX)?;
    if let Some(groups)=retained {
        if groups.iter().any(|&id| id>=reg_plan.coalesced_groups.len()) {
            return Err(V2CompilerError::WireIntegrity("diagnostic subset references an unallocated group".into()));
        }
        for (id, required) in structural_producers(&reg_plan).into_iter().enumerate() {
            if groups.contains(&id) {
                for (producer,requirements) in required {
                    if !groups.contains(&producer) {
                        let carriers = requirements.into_iter().collect::<Vec<_>>().join(", ");
                        return Err(V2CompilerError::WireIntegrity(format!("selected receiver {} requires producer {} for {carriers}",
                            reg_plan.coalesced_groups[id].group_label,reg_plan.coalesced_groups[producer].group_label)));
                    }
                }
            }
        }
    }

    let leaves_res: Result<Vec<StageLeafReq>, V2CompilerError> = circuit.collapse_frames(
        |frame: CircuitFrame<Result<Vec<StageLeafReq>, V2CompilerError>>| match frame {
            CircuitFrame::Wire(w) => {
                let layer = w.host_mlp_layer()?;
                let label = w
                    .leaf_name
                    .clone()
                    .unwrap_or_else(|| format!("{}@L{}", w.trigger(), layer));
                let key_span = match w.organ() {
                    Organ::SubmergedPointer {
                        window,
                        actuation: PointerActuation::AttendNaturalKeys { key_span, .. },
                        ..
                    } => Some((*key_span, *window)),
                    Organ::SubmergedPointer {
                        actuation:
                            PointerActuation::GazePull { .. }
                            | PointerActuation::FocusHeadGates { .. }
                            | PointerActuation::CoupledGazeAndGate { .. }
                            | PointerActuation::AutoCloakCopyHeads { .. },
                        ..
                    }
                    | Organ::ResidualRotation { .. }
                    | Organ::EpistemicStamp { .. }
                    | Organ::EpistemicRead { .. }
                    | Organ::DeltaNetControl { .. }
                    | Organ::DampHeadwind { .. }
                    | Organ::PinIntent { .. }
                    | Organ::PhaseCarrier { .. } | Organ::MarginAssist { .. }
                    | Organ::ReflexGateClamp { .. } => None,
                };
                let benign_contrast = match w.organ() {
                    Organ::DampHeadwind { passed_twin, .. } => Some((*passed_twin, layer)),
                    Organ::PinIntent { .. } | Organ::PhaseCarrier { .. } | Organ::MarginAssist { .. } => None,
                    Organ::ReflexGateClamp {
                        benign_contrast, ..
                    } => benign_contrast.map(|loc| (loc, layer)),
                    Organ::ResidualRotation { .. }
                    | Organ::SubmergedPointer { .. }
                    | Organ::EpistemicStamp { .. }
                    | Organ::EpistemicRead { .. }
                    | Organ::DeltaNetControl { .. } => None,
                };
                Ok(vec![StageLeafReq {
                    label,
                    trigger: w.trigger(),
                    layer,
                    key_span,
                    benign_contrast,
                }])
            }
            CircuitFrame::Mounted { inner, .. } => inner,
            CircuitFrame::Scoped { segment, inner } => {
                let mut items = inner?;
                for item in &mut items {
                    item.label = format!("{segment}/{}", item.label);
                }
                Ok(items)
            }
            CircuitFrame::Parallel(lhs, rhs)
            | CircuitFrame::Inhibit {
                high: lhs,
                low: rhs,
            } => {
                let mut l = lhs?;
                l.extend(rhs?);
                Ok(l)
            }
            CircuitFrame::Seq(upstream_res, downstream_res) => {
                let up = upstream_res?;
                let down = downstream_res?;
                for u in &up {
                    for d in &down {
                        if u.layer >= d.layer {
                            return Err(V2CompilerError::NonCausalSequentialOrder {
                                upstream_rule: u.label.clone(),
                                upstream: u.layer.get(),
                                downstream_rule: d.label.clone(),
                                downstream: d.layer.get(),
                            });
                        }
                    }
                }
                let mut combined = up;
                combined.extend(down);
                Ok(combined)
            }
        },
    );
    let leaves = leaves_res?;
    // Both the allocator and the syntax fold preserve left-to-right occurrence order.
    // Use occurrences here: a trigger and even a host layer can be shared by different banks.
    let mut buckets = BTreeMap::new();
    let mut all_triggers = BTreeSet::new();
    let mut key_spans = BTreeSet::new();
    let mut benign_contrasts = BTreeSet::new();
    let mut depth_by_group = BTreeMap::new();
    let mut ordered_groups: Vec<_> = reg_plan.coalesced_groups.iter().collect();
    ordered_groups.sort_by_key(|g| g.host_mlp_layer);
    for group in ordered_groups {
        let upstream = group.fit_predecessors();
        let depth = 1 + upstream
            .iter()
            .map(|id| depth_by_group[id])
            .max()
            .unwrap_or(0);
        depth_by_group.insert(group.group_id, depth);
        let layer = LayerIndex::new(group.host_mlp_layer);
        let upstream_layers = upstream
            .iter()
            .map(|&id| LayerIndex::new(reg_plan.coalesced_groups[id].host_mlp_layer))
            .collect();
        let bound = group
            .member_wire_indices
            .iter()
            .map(|&i| f64::from(reg_plan.allocated_wires[i].wire.receiver_input_bound))
            .fold(f64::INFINITY, f64::min);
        let stage = buckets
            .entry((depth, upstream.clone(), group.mount_policy, bound.to_bits(), &group.predecessor_groups))
            .or_insert_with(|| CaptureStageSpec {
                stage_index: 0,
                receiver_groups: BTreeSet::new(),
                predecessor_groups: upstream,
                mount: group.mount_policy,
                upstream_mounted_layers: upstream_layers,
                triggers: BTreeSet::new(),
                key_spans: BTreeSet::new(),
                benign_contrasts: BTreeSet::new(),
            });
        if retained.is_some_and(|groups| !groups.contains(&group.group_id)) {
            continue;
        }
        stage.receiver_groups.insert(group.group_id);
        stage.triggers.insert((group.trigger, layer));
        stage.triggers.extend(
            group
                .inhibited_by
                .iter()
                .map(|inh| (inh.trigger, inh.layer)),
        );
        all_triggers.extend(stage.triggers.iter().copied());
        for &i in &group.member_wire_indices {
            debug_assert_eq!(group.trigger, leaves[i].trigger);
            if let Some(ks) = leaves[i].key_span {
                stage.key_spans.insert(ks);
                key_spans.insert(ks);
            }
            if let Some(bc) = leaves[i].benign_contrast {
                stage.benign_contrasts.insert(bc);
                benign_contrasts.insert(bc);
            }
        }
    }
    let stages = buckets
        .into_values()
        .enumerate()
        .map(|(i, mut stage)| {
            stage.stage_index = i;
            // Preserve the stage address in the full schedule. Mount only those
            // physical predecessors that participate in the selected runtime.
            if let Some(groups) = retained {
                stage.predecessor_groups.retain(|id| groups.contains(id));
                stage.upstream_mounted_layers = stage.predecessor_groups.iter()
                    .map(|&id| LayerIndex::new(reg_plan.coalesced_groups[id].host_mlp_layer)).collect();
            }
            stage
        })
        .filter(|stage| !stage.receiver_groups.is_empty())
        .collect();

    let mut bus_map: BTreeMap<EpistemicBusId, EpistemicBusPlan> = BTreeMap::new();
    for alloc in &reg_plan.allocated_wires {
        match alloc.wire.organ() {
            Organ::EpistemicStamp { bus, axis, .. } => {
                let entry = bus_map.entry(bus.id()).or_insert_with(|| EpistemicBusPlan {
                    bus: bus.clone(),
                    axes_stamped: BTreeSet::new(),
                    reader_count: 0,
                });
                entry.axes_stamped.insert(*axis);
            }
            Organ::EpistemicRead { bus, .. } => {
                let entry = bus_map.entry(bus.id()).or_insert_with(|| EpistemicBusPlan {
                    bus: bus.clone(),
                    axes_stamped: BTreeSet::new(),
                    reader_count: 0,
                });
                entry.reader_count += 1;
            }
            Organ::ResidualRotation { .. }
            | Organ::SubmergedPointer { .. }
            | Organ::DeltaNetControl { .. }
            | Organ::DampHeadwind { .. }
            | Organ::PinIntent { .. }
            | Organ::PhaseCarrier { .. } | Organ::MarginAssist { .. }
            | Organ::ReflexGateClamp { .. } => {}
        }
    }

    Ok(CapturePlan {
        candidates,
        requires_binding: false,
        causal_depth: depth_by_group.values().copied().max().unwrap_or(0),
        stages,
        all_triggers,
        key_spans,
        benign_contrasts,
        epistemic_buses: bus_map.into_values().collect(),
        coalesced_slot_groups: reg_plan.coalesced_groups.len(),
        max_widened_slots_used: reg_plan.max_widened_slots_used,
    })
}
