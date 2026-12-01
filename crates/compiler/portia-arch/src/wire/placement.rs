//! Measured stage placement and its independently replayable objective.
use portia_core::{LayerIndex, LoopSiteCoord, RecurrentLoopTopology, VisitStepIndex};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrganRole {
    Readability,
    CausalLeverage,
}

/// Inclusive interval in execution order (also on a recurrent checkpoint).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "BandBounds")]
pub struct StageBand {
    pub topology: RecurrentLoopTopology,
    first: VisitStepIndex,
    last: VisitStepIndex,
}

#[derive(Deserialize)]
struct BandBounds {
    pub topology: RecurrentLoopTopology,
    first: VisitStepIndex,
    last: VisitStepIndex,
}

impl TryFrom<BandBounds> for StageBand {
    type Error = &'static str;
    fn try_from(b: BandBounds) -> Result<Self, Self::Error> {
        Self::new(b.topology, b.first, b.last)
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
        })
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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StageScore {
    pub site: LoopSiteCoord,
    pub readability: f64,
    pub causal_leverage: f64,
}

impl StageScore {
    pub fn score(&self, role: OrganRole) -> f64 {
        match role {
            OrganRole::Readability => self.readability,
            OrganRole::CausalLeverage => self.causal_leverage,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlacedLeaf {
    pub rule: String,
    pub requested: StagePlacement,
    pub chosen: LoopSiteCoord,
    pub curve: Vec<StageScore>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlacementProfileReceipt {
    pub topology: RecurrentLoopTopology,
    pub leaves: Vec<PlacedLeaf>,
    pub total_score: f64,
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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlacementMeasurements {
    pub topology: RecurrentLoopTopology,
    pub curves: std::collections::BTreeMap<String, Vec<StageScore>>,
}

impl PlacementProfileReceipt {
    pub fn validate(&self) -> Result<(), String> {
        validate_topology(self.topology)?;
        let mut rules = std::collections::BTreeSet::new();
        let mut objective = 0.0;
        let mut magnitude = 0.0;
        if self.leaves.is_empty() {
            return Err("empty placement receipt".into());
        }
        for leaf in &self.leaves {
            if leaf.rule.trim().is_empty()
                || !rules.insert(&leaf.rule)
                || self.topology.site_to_step(leaf.chosen).is_none()
            {
                return Err(format!("invalid placement leaf {}", leaf.rule));
            }
            match leaf.requested {
                StagePlacement::Fixed { site } => {
                    if site != leaf.chosen || !leaf.curve.is_empty() {
                        return Err("fixed placement changed".into());
                    }
                }
                StagePlacement::ProfileGuided { role, constraint } => {
                    let mut prior = None;
                    let mut selected = None;
                    for score in &leaf.curve {
                        let step = self
                            .topology
                            .site_to_step(score.site)
                            .ok_or("curve outside topology")?
                            .get();
                        if constraint.topology != self.topology
                            || !constraint.steps().contains(&step)
                            || prior.is_some_and(|p| p >= step)
                            || !score.readability.is_finite()
                            || !score.causal_leverage.is_finite()
                        {
                            return Err(format!("invalid profile curve for {}", leaf.rule));
                        }
                        prior = Some(step);
                        if score.site == leaf.chosen {
                            selected = Some(score.score(role));
                        }
                    }
                    let value = selected.ok_or("chosen site absent from measured curve")?;
                    objective += value;
                    magnitude += value.abs();
                }
            }
        }
        let tolerance = f64::EPSILON * (self.leaves.len() as f64) * magnitude.max(1.0);
        if !objective.is_finite()
            || !magnitude.is_finite()
            || !self.total_score.is_finite()
            || (objective - self.total_score).abs() > tolerance
        {
            return Err("placement objective disagrees with chosen scores".into());
        }
        Ok(())
    }
}
