//! Measured stage placement and its independently replayable objective.
use portia_core::{LayerIndex, LoopSiteCoord, RecurrentLoopTopology, VisitStepIndex};
use serde::{Deserialize, Serialize};
mod evidence;
pub use evidence::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrganRole {
    Readability,
    ActuatorTransmission,
}

/// Physical intervention whose evidence can be used for deployment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlacementIntervention {
    DonorSwap,
    StaticWriter,
}

/// Position in a group of consecutive execution steps, counted from a common unknown start.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsecutiveStep {
    pub group: crate::ir_id::ConsecutiveGroupId,
    pub offset: u8,
    pub length: u8,
}

/// Inclusive interval in execution order (also on a recurrent checkpoint).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "BandBounds")]
pub struct StageBand {
    pub topology: RecurrentLoopTopology,
    first: VisitStepIndex,
    last: VisitStepIndex,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    consecutive: Option<ConsecutiveStep>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sensor_anchor: Option<crate::ir_id::LocusId>,
}

#[derive(Deserialize)]
struct BandBounds {
    pub topology: RecurrentLoopTopology,
    first: VisitStepIndex,
    last: VisitStepIndex,
    consecutive: Option<ConsecutiveStep>,
    sensor_anchor: Option<crate::ir_id::LocusId>,
}

impl TryFrom<BandBounds> for StageBand {
    type Error = &'static str;
    fn try_from(b: BandBounds) -> Result<Self, Self::Error> {
        let mut band = Self::new(b.topology, b.first, b.last)?;
        band.sensor_anchor = b.sensor_anchor;
        match b.consecutive {
            Some(step) => band.in_sequence(step),
            None => Ok(band),
        }
    }
}

impl StageBand {
    pub fn new(
        topology: RecurrentLoopTopology,
        first: VisitStepIndex,
        last: VisitStepIndex,
    ) -> Result<Self, &'static str> {
        validate_topology(topology)?;
        if first > last || last.get() >= topology.total_visit_steps() {
            return Err("placement band outside checkpoint topology or reversed");
        }
        Ok(Self {
            topology,
            first,
            last,
            consecutive: None,
            sensor_anchor: None,
        })
    }

    pub fn in_sequence(mut self, step: ConsecutiveStep) -> Result<Self, &'static str> {
        if !(2..=4).contains(&step.length)
            || step.offset >= step.length
            || self.steps().count() < usize::from(step.length)
        {
            return Err("consecutive placement requires 2..=4 steps within the measured band");
        }
        self.consecutive = Some(step);
        Ok(self)
    }
    pub fn at_sensor(mut self, anchor: crate::ir_id::LocusId) -> Self {
        self.sensor_anchor = Some(anchor);
        self
    }
    pub fn remap_sequence(&mut self, f: impl FnOnce(crate::ir_id::ConsecutiveGroupId)->crate::ir_id::ConsecutiveGroupId) {
        if let Some(step)=self.consecutive.as_mut(){step.group=f(step.group);}
    }
    pub fn consecutive(self) -> Option<ConsecutiveStep> {
        self.consecutive
    }

    pub fn steps(self) -> std::ops::RangeInclusive<usize> {
        self.first.get()..=self.last.get()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StagePlacement {
    Fixed {
        site: LoopSiteCoord,
    },
    ProfileGuided {
        role: OrganRole,
        constraint: StageBand,
    },
}

impl From<LoopSiteCoord> for StagePlacement {
    fn from(site: LoopSiteCoord) -> Self {
        Self::Fixed { site }
    }
}

impl From<LayerIndex> for StagePlacement {
    fn from(layer: LayerIndex) -> Self {
        Self::Fixed { site: layer.into() }
    }
}

/// Rule order is the authored circuit's depth-first order, the deterministic tie breaker.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlacedLeaf {
    pub rule: String,
    pub requested: StagePlacement,
    pub chosen: LoopSiteCoord,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlacementProfileReceipt {
    pub measurements: PlacementMeasurements,
    pub leaves: Vec<PlacedLeaf>,
    /// Authored leaf ordinals omitted by the Rapid fit. Their sites still constrain allocation.
    #[serde(default, skip_serializing_if = "std::collections::BTreeSet::is_empty")]
    pub omitted_leaves: std::collections::BTreeSet<usize>,
    pub feasible: Vec<PlacementAlternative>,
    pub selected: usize,
    pub total_score: f64,
    pub guard_score: f64,
}

pub fn validate_topology(t: RecurrentLoopTopology) -> Result<(), &'static str> {
    use portia_core::coords::{MAX_WIRE_LAYER_INDEX, MAX_WIRE_VISIT_INDEX};
    let layers = t
        .prelude_layers
        .checked_add(t.loop_layers)
        .and_then(|n| n.checked_add(t.coda_layers));
    if !matches!(layers, Some(n) if n > 0 && n <= MAX_WIRE_LAYER_INDEX)
        || t.loop_passes == 0
        || t.loop_passes > MAX_WIRE_VISIT_INDEX
    {
        return Err("placement topology exceeds supported checkpoint coordinates");
    }
    Ok(())
}

/// One decision-cursor intervention, distributed across a measured contiguous window.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MarginAssistPlan {
    pub band: StageBand,
    pub turns: u8,
    pub angle_rad: f64,
}

impl MarginAssistPlan {
    pub fn validate(self) -> Result<(), &'static str> {
        if !(3.0_f64.to_radians()..=5.0_f64.to_radians()).contains(&self.angle_rad)
            || !(2..=4).contains(&self.turns)
            || self.band.steps().count() < usize::from(self.turns)
            || self.band.consecutive().is_some()
        {
            return Err("margin assist requires 2..=4 consecutive stages of 3..=5 degrees in a common unbound band");
        }
        Ok(())
    }
}
