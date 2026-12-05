//! Physical inputs for one profiled decision-cursor assist.
use crate::error::V2CompilerError;
use crate::ir::{Circuit, Locus, Organ, StagePlacement, WireLeaf};
use crate::numerics::sod::ChordalAngleRad;
use crate::solvers::mlp::margin::MarginAssistCapture;
use crate::wire::placement::{ConsecutiveStep, MarginAssistPlan, OrganRole};
use anyhow::Result;
use portia_core::{LayerIndex, LoopSiteCoord};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use portia_arch::ir_id::ConsecutiveGroupId;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MarginAssistSite {
    /// Layers actually mounted when capturing this checkpoint's pivot and release rows.
    pub captured_after_layers: std::collections::BTreeSet<LayerIndex>,
    pub upstream_executable_sha256: Option<String>,
    pub target_dir: Vec<f64>,
    pub envelope: MarginAssistCapture,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MarginAssistProfile {
    pub plan: MarginAssistPlan,

    pub physical: BTreeMap<LoopSiteCoord, MarginAssistSite>,
}

/// A legacy proportional chain owns its complete measured profile. For staged SQL,
/// each proportional receiver must occupy the layer of its own signed rail trace.
pub enum MicroturnActuation<'a> {
    Proportional,
    Registered(&'a BTreeMap<String, LayerIndex>),
}

pub fn microturn_chain(
    plan: MarginAssistPlan,
    group: ConsecutiveGroupId,
    trigger: Locus,
    name: &str,
    actuation: MicroturnActuation<'_>,
) -> Result<Circuit, V2CompilerError> {
    use crate::ir::placement::error;
    plan.validate().map_err(crate::ir::placement::error)?;
    let mut band = plan.band;
    let mut sequence_start = None;
    if let MicroturnActuation::Registered(receivers) = &actuation {
        for offset in 0..plan.turns {
            let Some(layer) = receivers.get(&format!("{name}/turn_{offset}")) else { continue };
            let first = layer.get().checked_sub(usize::from(offset))
                .ok_or_else(|| error("rail receiver precedes its scheduled turn"))?;
            let last = first.checked_add(usize::from(plan.turns) - 1)
                .ok_or_else(|| error("rail receiver outside the actuator schedule"))?;
            if band.topology.loop_layers != 0 || !plan.band.steps().contains(&first)
                || !plan.band.steps().contains(&last) || sequence_start.replace(first).is_some_and(|old| old != first) {
                return Err(error("registered motor layers do not form a consecutive turn sequence within the authored band"));
            }
            band = crate::ir::StageBand::new(band.topology, portia_core::VisitStepIndex::new(first), portia_core::VisitStepIndex::new(last)).map_err(error)?;
            band.sensor_anchor = plan.band.sensor_anchor;
        }
    }
    let mut stages = Vec::new();
    for offset in 0..plan.turns {
        let constraint = band.in_sequence(ConsecutiveStep {
                group,
                offset,
                length: plan.turns,
            })
            .map_err(crate::ir::placement::error)?;
        let angle = ChordalAngleRad::try_new(plan.angle_rad)?;
        let layer = LayerIndex::new(0);
        let occurrence = format!("{name}/turn_{offset}");
        let placeholder = if matches!(&actuation, MicroturnActuation::Proportional)
            || matches!(&actuation, MicroturnActuation::Registered(receivers) if receivers.contains_key(&occurrence)) {
            Organ::MarginAssist { layer, target_dir: Vec::new(), angle }
        } else {
            Organ::ResidualRotation { layer, target_dir: Vec::new(), angle }
        };
        let w = WireLeaf::new(trigger.into(), placeholder)
            .with_placement(StagePlacement::ProfileGuided {
                role: OrganRole::ActuatorTransmission,
                constraint,
            })
            .with_name(occurrence);
        stages.push(Circuit::wire(w));
    }
    stages
        .into_iter()
        .reduce(Circuit::then)
        .ok_or_else(|| crate::ir::placement::error("empty margin-assist chain"))
}
