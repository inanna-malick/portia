//! Measured stage placement and its independently replayable objective.
use portia_core::{LayerIndex, LoopSiteCoord, RecurrentLoopTopology, VisitStepIndex};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrganRole {
    Readability,
    CausalLeverage,
}

/// Physical intervention whose evidence can be used for deployment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlacementIntervention {
    DonorSwap,
    StaticWriter,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlacementMeasurementSource {
    pub intervention: PlacementIntervention,
    pub checkpoint_revision: String,
    pub hook: portia_core::LayerHookPoint,
    pub closed_target: portia_core::Mode,
    pub open_target: portia_core::Mode,
    pub closed_token: u32,
    pub open_token: u32,
    pub registration_sha256: String,
    pub worlds_sha256: String,
    pub fit_worlds: Vec<String>,
    pub guard_worlds: Vec<String>,
    pub guard_pass: bool,
}

impl PlacementMeasurementSource {
    fn validate(&self) -> Result<(), String> {
        let worlds = self.fit_worlds.iter().chain(&self.guard_worlds);
        if self.checkpoint_revision.trim().is_empty()
            || self.open_target == self.closed_target
            || self.open_token == self.closed_token
            || !portia_core::provenance::is_valid_sha256_hex(&self.registration_sha256)
            || !portia_core::provenance::is_valid_sha256_hex(&self.worlds_sha256)
            || self.fit_worlds.is_empty() || self.guard_worlds.is_empty()
            || worlds.clone().any(|id| id.trim().is_empty())
            || worlds.collect::<std::collections::BTreeSet<_>>().len() != self.fit_worlds.len() + self.guard_worlds.len()
        {
            return Err("unbound, overlapping or incomplete placement measurement provenance".into());
        }
        Ok(())
    }
}

/// Position in a group of consecutive execution steps, counted from a common unknown start.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsecutiveStep {
    pub group: std::num::NonZeroU64,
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
}

#[derive(Deserialize)]
struct BandBounds {
    pub topology: RecurrentLoopTopology,
    first: VisitStepIndex,
    last: VisitStepIndex,
    consecutive: Option<ConsecutiveStep>,
}

impl TryFrom<BandBounds> for StageBand {
    type Error = &'static str;
    fn try_from(b: BandBounds) -> Result<Self, Self::Error> {
        let band = Self::new(b.topology, b.first, b.last)?;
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_of: Option<LayerIndex>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibrated_layer: Option<LayerIndex>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlacementProfileReceipt {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<PlacementMeasurementSource>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<PlacementMeasurementSource>,
    pub topology: RecurrentLoopTopology,
    pub curves: std::collections::BTreeMap<String, Vec<StageScore>>,
}

impl PlacementProfileReceipt {
    pub fn uses_measured_sites(&self) -> bool {
        self.source.is_some() || self.leaves.iter().any(|leaf| matches!(leaf.requested, StagePlacement::ProfileGuided { .. }))
    }

    pub fn validate(&self) -> Result<(), String> {
        validate_topology(self.topology)?;
        if let Some(observation) = &self.source {
            observation.validate()?;
        }
        let mut sequences = std::collections::BTreeMap::new();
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
                || leaf.calibrated_layer.is_some_and(|layer| leaf.chosen.layer != layer)
                || leaf.upstream_of.is_some_and(|limit| {
                    limit.get() >= self.topology.total_physical_layers()
                        || leaf.chosen.layer >= limit
                })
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
                    let sites = constraint
                        .steps()
                        .filter_map(|s| self.topology.step_to_site(VisitStepIndex::new(s)))
                        .filter(|s| leaf.upstream_of.is_none_or(|limit| s.layer < limit))
                        .filter(|s| leaf.calibrated_layer.is_none_or(|layer| s.layer == layer));
                    if constraint.topology != self.topology
                        || !sites.eq(leaf.curve.iter().map(|p| p.site))
                    {
                        return Err(format!("incomplete or reordered profile for {}", leaf.rule));
                    }
                    if let Some(pos) = constraint.consecutive() {
                        let step = self.topology.site_to_step(leaf.chosen).unwrap().get();
                        let start = step
                            .checked_sub(usize::from(pos.offset))
                            .ok_or("invalid consecutive placement start")?;
                        let group = sequences.entry(pos.group).or_insert_with(|| {
                            (start, pos.length, std::collections::BTreeSet::new())
                        });
                        if group.0 != start || group.1 != pos.length || !group.2.insert(pos.offset)
                        {
                            return Err("contradictory consecutive placement".into());
                        }
                    }
                    let mut selected = None;
                    for score in &leaf.curve {
                        if !score.readability.is_finite() || !score.causal_leverage.is_finite() {
                            return Err(format!("nonfinite profile for {}", leaf.rule));
                        }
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
        if sequences
            .values()
            .any(|(_, len, offsets)| offsets.len() != usize::from(*len))
        {
            return Err("incomplete consecutive placement".into());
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
