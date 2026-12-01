//! Static topological `CapturePlan` introspection (`circuit.capture_plan()`) (`ir::capture_plan`).
//!
//! Computes exact causal capture stages (`Seq` DAG), required `(TriggerHandle, LayerIndex)`
//! cursor captures, `(KeySpanLocus, GqaWindow)` natural-key spans, `(Locus, LayerIndex)` benign
//! contrasts, and `EpistemicBus` summaries—validating structural laws before touching GPU/Clarabel.

pub mod placement;

use crate::discovery::gqa_bus::EpistemicAxis;
use crate::error::V2CompilerError;
use crate::ir::bus::EpistemicBus;
use crate::ir::gqa::GqaWindow;
use crate::ir::handles::{KeySpanLocus, Locus, TriggerHandle};
use crate::ir::organ::Organ;
use crate::ir::gqa::pointer_actuation::PointerActuation;
use crate::ir::regalloc::allocate_neural_registers;
use crate::ir::{Circuit, CircuitFrame};
use portia_core::hylo::CollapsibleExt;
use portia_core::LayerIndex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use portia_arch::ir_id::EpistemicBusId;

/// Single topological forward-pass capture stage in a [`CapturePlan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaptureStageSpec {
    pub stage_index: usize,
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
    upstream_layers: BTreeSet<LayerIndex>,
}

pub(crate) fn build_capture_plan(circuit: &Circuit) -> Result<CapturePlan, V2CompilerError> {
    let candidates = placement::capture(circuit, None)?;
    let needs_binding = circuit.collapse_frames(|frame: CircuitFrame<bool>| match frame {
        CircuitFrame::Wire(w) => w.host_mlp_layer().is_err(),
        CircuitFrame::Parallel(a,b) | CircuitFrame::Seq(a,b) | CircuitFrame::Inhibit {high:a,low:b} => a || b,
        CircuitFrame::Mounted{inner,..} | CircuitFrame::Scoped{inner,..} => inner,
    });
    if needs_binding {
        let all_triggers = candidates.iter().flat_map(|c|c.sites.iter().filter(|s|s.visit.get()==0).map(|s|(c.trigger,s.layer))).collect();
        let causal_depth=circuit.collapse_frames(|f:CircuitFrame<usize>| match f {
            CircuitFrame::Wire(_)=>1,
            CircuitFrame::Seq(a,b)=>a+b,
            CircuitFrame::Parallel(a,b)|CircuitFrame::Inhibit{high:a,low:b}=>a.max(b),
            CircuitFrame::Scoped{inner,..}|CircuitFrame::Mounted{inner,..}=>inner
        });
        return Ok(CapturePlan { candidates, requires_binding: true, causal_depth, stages: Vec::new(), all_triggers, key_spans: BTreeSet::new(), benign_contrasts: BTreeSet::new(), epistemic_buses: Vec::new(), coalesced_slot_groups: 0, max_widened_slots_used: 0 });
    }
    let reg_plan = allocate_neural_registers(circuit, usize::MAX)?;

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
                            | PointerActuation::CoupledGazeAndGate { .. },
                        ..
                    }
                    | Organ::ResidualRotation { .. }
                    | Organ::EpistemicStamp { .. }
                    | Organ::EpistemicRead { .. }
                    | Organ::DeltaNetControl { .. }
                    | Organ::DampHeadwind { .. }
                    | Organ::PinIntent { .. }
                    | Organ::MarginAssist { .. }
                    | Organ::ReflexGateClamp { .. } => None,
                };
                let benign_contrast = match w.organ() {
                    Organ::DampHeadwind { passed_twin, .. } => Some((*passed_twin, layer)),
                    Organ::PinIntent { .. } | Organ::MarginAssist { .. } => None,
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
                    upstream_layers: BTreeSet::new(),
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
                let mut down = downstream_res?;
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
                let up_layers: BTreeSet<LayerIndex> = up.iter().map(|u| u.layer).collect();
                for d in &mut down {
                    d.upstream_layers.extend(up_layers.iter().copied());
                }
                let mut combined = up;
                combined.extend(down);
                Ok(combined)
            }
        },
    );
    let mut leaves = leaves_res?;

    // Propagate stage requirements across inhibitors so co-mounted inhibitors are captured on time:
    let mut upstream_by_trig_layer: BTreeMap<(TriggerHandle, LayerIndex), BTreeSet<LayerIndex>> =
        BTreeMap::new();
    for lf in &leaves {
        upstream_by_trig_layer
            .entry((lf.trigger, lf.layer))
            .or_default()
            .extend(lf.upstream_layers.iter().copied());
    }
    for alloc in &reg_plan.allocated_wires {
        let low_key = (alloc.wire.trigger(), LayerIndex::new(alloc.host_mlp_layer));
        let low_up = upstream_by_trig_layer
            .get(&low_key)
            .cloned()
            .unwrap_or_default();
        for inh in &alloc.inhibited_by {
            upstream_by_trig_layer
                .entry((inh.trigger, inh.layer))
                .or_default()
                .extend(low_up.iter().copied());
        }
    }
    for lf in &mut leaves {
        if let Some(merged) = upstream_by_trig_layer.get(&(lf.trigger, lf.layer)) {
            lf.upstream_layers = merged.clone();
        }
    }

    type StageSortKey = (usize, usize, BTreeSet<LayerIndex>);
    let mut stage_buckets: BTreeMap<StageSortKey, CaptureStageSpec> = BTreeMap::new();
    let mut all_triggers = BTreeSet::new();
    let mut key_spans = BTreeSet::new();
    let mut benign_contrasts = BTreeSet::new();

    for (key_pair, up_set) in &upstream_by_trig_layer {
        let max_up = up_set.iter().next_back().map_or(0, |l| l.get() + 1);
        let skey = (up_set.len(), max_up, up_set.clone());
        let bucket = stage_buckets.entry(skey).or_insert_with(|| CaptureStageSpec {
            stage_index: 0,
            upstream_mounted_layers: up_set.clone(),
            triggers: BTreeSet::new(),
            key_spans: BTreeSet::new(),
            benign_contrasts: BTreeSet::new(),
        });
        bucket.triggers.insert(*key_pair);
        all_triggers.insert(*key_pair);
    }

    for lf in &leaves {
        let max_up = lf.upstream_layers.iter().next_back().map_or(0, |l| l.get() + 1);
        let skey = (lf.upstream_layers.len(), max_up, lf.upstream_layers.clone());
        let bucket = stage_buckets.get_mut(&skey).expect("trigger stage exists");
        if let Some(ks) = lf.key_span {
            bucket.key_spans.insert(ks);
            key_spans.insert(ks);
        }
        if let Some(bc) = lf.benign_contrast {
            bucket.benign_contrasts.insert(bc);
            benign_contrasts.insert(bc);
        }
    }

    let stages: Vec<CaptureStageSpec> = stage_buckets
        .into_values()
        .enumerate()
        .map(|(idx, mut st)| {
            st.stage_index = idx;
            st
        })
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
            | Organ::MarginAssist { .. }
            | Organ::ReflexGateClamp { .. } => {}
        }
    }

    Ok(CapturePlan {
        candidates,
        requires_binding: false,
        causal_depth: stages.len(),
        stages,
        all_triggers,
        key_spans,
        benign_contrasts,
        epistemic_buses: bus_map.into_values().collect(),
        coalesced_slot_groups: reg_plan.coalesced_groups.len(),
        max_widened_slots_used: reg_plan.max_widened_slots_used,
    })
}
