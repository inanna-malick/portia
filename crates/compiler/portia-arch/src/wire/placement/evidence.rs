//! Physical placement probes and deterministic replay of the feasible-allocation comparison.
use super::{validate_topology, OrganRole, PlacementProfileReceipt, StagePlacement};
use portia_core::provenance::is_valid_sha256_hex;
use portia_core::{LayerHookPoint, LoopSiteCoord, RecurrentLoopTopology};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlacementMeasurementSource {
    pub checkpoint_revision: String,
    pub hook: LayerHookPoint,
    #[serde(flatten)]
    pub cohorts: PlacementCohorts,
}

/// An externally registered study can share a corpus. Live captures register signed tapes per rule.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum PlacementCohorts {
    Shared(PlacementCohort),
    PerRule { rule_cohorts: BTreeMap<String, PlacementCohort> },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlacementCohort {
    pub registration_sha256: String,
    pub worlds_sha256: String,
    pub fit_worlds: Vec<String>,
    pub guard_worlds: Vec<String>,
}

impl PlacementCohort {
    pub fn validate(&self) -> Result<(), String> {
        let worlds = self.fit_worlds.iter().chain(&self.guard_worlds);
        if !is_valid_sha256_hex(&self.registration_sha256)
            || !is_valid_sha256_hex(&self.worlds_sha256)
            || self.fit_worlds.is_empty()
            || self.guard_worlds.is_empty()
            || worlds.clone().any(|id| id.trim().is_empty())
            || worlds.collect::<BTreeSet<_>>().len()
                != self.fit_worlds.len() + self.guard_worlds.len()
        {
            return Err(
                "unbound, overlapping or incomplete placement measurement provenance".into(),
            );
        }
        Ok(())
    }
}

impl PlacementMeasurementSource {
    pub fn cohort(&self, rule: &str) -> Result<&PlacementCohort, String> {
        match &self.cohorts {
            PlacementCohorts::Shared(cohort) => Ok(cohort),
            PlacementCohorts::PerRule { rule_cohorts } => rule_cohorts.get(rule)
                .ok_or_else(|| format!("missing placement registration for {rule}")),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.checkpoint_revision.trim().is_empty() {
            return Err("placement registration lacks its checkpoint revision".into());
        }
        match &self.cohorts {
            PlacementCohorts::Shared(cohort) => cohort.validate(),
            PlacementCohorts::PerRule { rule_cohorts } => {
                if rule_cohorts.is_empty() || rule_cohorts.keys().any(|rule| rule.trim().is_empty()) {
                    return Err("empty per-rule placement registration".into());
                }
                let mut fit = BTreeSet::new();
                let mut guard = BTreeSet::new();
                for cohort in rule_cohorts.values() {
                    cohort.validate()?;
                    fit.extend(&cohort.fit_worlds);
                    guard.extend(&cohort.guard_worlds);
                }
                if !fit.is_disjoint(&guard) {
                    return Err("placement world changes fold across rules".into());
                }
                Ok(())
            }
        }
    }

    pub fn validate_rules<'a>(&self, rules: impl IntoIterator<Item = &'a str>) -> Result<(), String> {
        self.validate()?;
        if let PlacementCohorts::PerRule { rule_cohorts } = &self.cohorts {
            let measured: BTreeSet<_> = rules.into_iter().collect();
            if !measured.into_iter().eq(rule_cohorts.keys().map(String::as_str)) {
                return Err("placement registrations differ from the measured physical rules".into());
            }
        }
        Ok(())
    }

    pub fn restrict(&self, probes: &[PlacementProbe]) -> Result<Self, String> {
        let mut source = self.clone();
        if let PlacementCohorts::PerRule { rule_cohorts } = &mut source.cohorts {
            let retained: BTreeSet<_> = probes.iter().map(|p| &p.rule).collect();
            rule_cohorts.retain(|rule, _| retained.contains(rule));
        }
        source.validate_rules(probes.iter().map(|p| p.rule.as_str()))?;
        Ok(source)
    }
}

/// Identical requests across feasible assignments share one physical experiment.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlacementProbe {
    pub rule: String,
    pub site: LoopSiteCoord,
    pub role: OrganRole,
    /// The actual allocated group and all its mounted predecessor groups.
    pub allocation_sha256: String,
    pub predecessor_groups: BTreeSet<usize>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SensorContrast {
    /// Projection on the same Fit-only signed sensor axis in both arms.
    pub positive_projection: f64,
    pub negative_projection: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MotorContrast {
    /// Each margin is logit(promote_token) - logit(suppress_token) on the same world.
    pub stock_margin: f64,
    pub turn_margin: f64,
    pub sham_margin: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PhysicalPlacementMeasurement {
    Readability {
        readout_sha256: String,
        worlds: BTreeMap<String, SensorContrast>,
    },
    /// The fit direction uses registered semantic pairs at the receiver's own hook.
    /// Each Guard world reports its weakest pair, not a mean that can hide a reversal.
    PairedReadability {
        readout_sha256: String,
        worlds: BTreeMap<String, SensorContrast>,
    },
    /// A valid physical capture with no identifiable Fit direction at this site.
    DegenerateReadability,
    ActuatorTransmission {
        readout_sha256: String,
        motor_executable_sha256: String,
        angle_rad: f64,
        promote_token: u32,
        suppress_token: u32,
        worlds: BTreeMap<String, MotorContrast>,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlacementObservation {
    pub probe: PlacementProbe,
    pub upstream_executable_sha256: Option<String>,
    pub measurement: PhysicalPlacementMeasurement,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlacementMeasurements {
    pub source: PlacementMeasurementSource,
    pub topology: RecurrentLoopTopology,
    pub observations: Vec<PlacementObservation>,
    /// Online placement eliminates alternatives on signed readability guards before
    /// fitting their descendants. Historical complete studies retain their old objective.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub guarded_readability: bool,
}

/// A Rust-allocated assignment. Probe references are in authored DFS order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlacementAlternative {
    pub allocation_sha256: String,
    pub sites: Vec<LoopSiteCoord>,
    pub probes: Vec<Option<usize>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlacementMeasurementPlan {
    pub probes: Vec<PlacementProbe>,
    pub feasible: Vec<PlacementAlternative>,
}

impl PlacementObservation {
    pub fn rejects_readability(&self, source: &PlacementMeasurementSource) -> Result<bool, String> {
        self.scores(source)?;
        match &self.measurement {
            PhysicalPlacementMeasurement::Readability { worlds, .. }
            | PhysicalPlacementMeasurement::PairedReadability { worlds, .. } => {
                let cohort = source.cohort(&self.probe.rule)?;
                Ok(cohort.guard_worlds.iter().any(|world| {
                    let pair = &worlds[world];
                    pair.positive_projection <= pair.negative_projection
                }))
            }
            PhysicalPlacementMeasurement::DegenerateReadability => Ok(true),
            PhysicalPlacementMeasurement::ActuatorTransmission { .. } => Ok(false),
        }
    }

    pub fn scores(&self, source: &PlacementMeasurementSource) -> Result<(f64, f64), String> {
        if !is_valid_sha256_hex(&self.probe.allocation_sha256)
            || self.probe.rule.trim().is_empty()
            || self.upstream_executable_sha256.is_some() == self.probe.predecessor_groups.is_empty()
            || self
                .upstream_executable_sha256
                .as_deref()
                .is_some_and(|s| !is_valid_sha256_hex(s))
        {
            return Err(
                "placement probe lacks its allocated site or signed upstream executable".into(),
            );
        }
        let cohort = source.cohort(&self.probe.rule)?;
        let expected = cohort.fit_worlds.len() + cohort.guard_worlds.len();
        let fold = |ids: &[String]| -> Result<f64, String> {
            let mut sum = 0.;
            for world in ids {
                let value = match &self.measurement {
                    PhysicalPlacementMeasurement::Readability {
                        readout_sha256,
                        worlds,
                    } | PhysicalPlacementMeasurement::PairedReadability {
                        readout_sha256,
                        worlds,
                    } => {
                        if self.probe.role != OrganRole::Readability
                            || worlds.len() != expected
                            || !is_valid_sha256_hex(readout_sha256)
                        {
                            return Err(
                                "sensor needs a signed measured readout on the registered worlds"
                                    .into(),
                            );
                        }
                        let r = worlds.get(world).ok_or("missing sensor world")?;
                        r.positive_projection - r.negative_projection
                    }
                    PhysicalPlacementMeasurement::DegenerateReadability if self.probe.role == OrganRole::Readability => 0.,
                    PhysicalPlacementMeasurement::DegenerateReadability => return Err("an actuator cannot report degenerate readability".into()),
                    PhysicalPlacementMeasurement::ActuatorTransmission {
                        readout_sha256,
                        motor_executable_sha256,
                        angle_rad,
                        promote_token,
                        suppress_token,
                        worlds,
                    } => {
                        if self.probe.role != OrganRole::ActuatorTransmission
                            || worlds.len() != expected
                            || !is_valid_sha256_hex(readout_sha256)
                            || !is_valid_sha256_hex(motor_executable_sha256)
                            || !angle_rad.is_finite()
                            || (angle_rad - 4.0_f64.to_radians()).abs() > 1e-8
                            || promote_token == suppress_token
                        {
                            return Err("actuator needs a physical four-degree motor and signed unembedding contrast".into());
                        }
                        let r = worlds.get(world).ok_or("missing actuator world")?;
                        (r.turn_margin - r.stock_margin) - (r.sham_margin - r.stock_margin).abs()
                    }
                };
                sum += value;
            }
            let score = sum / ids.len() as f64;
            if !score.is_finite() {
                return Err("nonfinite placement response".into());
            }
            Ok(score)
        };
        Ok((fold(&cohort.fit_worlds)?, fold(&cohort.guard_worlds)?))
    }
}

impl PlacementProfileReceipt {
    pub fn uses_measured_sites(&self) -> bool {
        self.leaves.iter().enumerate().any(|(i, leaf)| !self.omitted_leaves.contains(&i)
            && matches!(leaf.requested, StagePlacement::ProfileGuided { .. }))
    }

    pub fn verify_upstream(
        &self,
        rule: &str,
        executable_sha256: Option<&str>,
    ) -> Result<(), String> {
        let index = self
            .leaves
            .iter()
            .position(|l| l.rule == rule)
            .ok_or("unknown placement rule")?;
        let selected = self
            .feasible
            .get(self.selected)
            .ok_or("invalid selected placement")?;
        if let Some(id) = selected.probes.get(index).ok_or("missing selected leaf")? {
            let observation = self
                .measurements
                .observations
                .get(*id)
                .ok_or("missing selected measurement")?;
            if observation.upstream_executable_sha256.as_deref() != executable_sha256 {
                return Err(format!(
                    "mounted predecessor executable differs from the placement evidence for {rule}"
                ));
            }
        }
        Ok(())
    }

    /// Rank eligible sites by Fit. Online profiles require positive independent readability
    /// before a site is eligible. Historical complete profiles keep their original scoring.
    pub fn replay_selection(&self) -> Result<(usize, f64, f64), String> {
        let m = &self.measurements;
        validate_topology(m.topology)?;
        m.source.validate_rules(m.observations.iter().map(|o| o.probe.rule.as_str()))?;
        let mut names = BTreeSet::new();
        if self.leaves.is_empty()
            || self.omitted_leaves.last().is_some_and(|&i| i >= self.leaves.len())
            || self
                .leaves
                .iter()
                .any(|l| l.rule.trim().is_empty() || !names.insert(&l.rule))
        {
            return Err("empty or duplicate placement leaves".into());
        }
        // A change in token polarity changes the physical question, even when two
        // windows happen to have equal scalar margins.
        let mut contrasts = BTreeMap::new();
        for o in &m.observations {
            if !m.guarded_readability && matches!(o.measurement,
                PhysicalPlacementMeasurement::PairedReadability { .. } | PhysicalPlacementMeasurement::DegenerateReadability)
            {
                return Err("online readability disposition requires guarded placement".into());
            }
            if let PhysicalPlacementMeasurement::ActuatorTransmission {
                promote_token,
                suppress_token,
                readout_sha256,
                ..
            } = &o.measurement
            {
                let contrast = (promote_token, suppress_token, readout_sha256);
                if contrasts
                    .insert(&o.probe.rule, contrast)
                    .is_some_and(|previous| previous != contrast)
                {
                    return Err(
                        "placement alternatives use different actuator target contrasts".into(),
                    );
                }
            }
        }
        let scores = m
            .observations
            .iter()
            .map(|o| o.scores(&m.source))
            .collect::<Result<Vec<_>, _>>()?;
        let rejected = if m.guarded_readability {
            m.observations.iter().enumerate().filter_map(|(i, o)| {
                o.rejects_readability(&m.source).map(|rejects| rejects.then_some(i)).transpose()
            }).collect::<Result<BTreeSet<_>, _>>()?
        } else {
            BTreeSet::new()
        };
        let observations: BTreeSet<_> = m.observations.iter().map(|o| &o.probe).collect();
        if observations.len() != scores.len() {
            return Err("duplicate physical placement probe".into());
        }
        let mut referenced = BTreeSet::new();
        let mut seen = BTreeSet::new();
        let mut best: Option<(usize, f64, f64, Vec<_>)> = None;
        for (index, a) in self.feasible.iter().enumerate() {
            if !is_valid_sha256_hex(&a.allocation_sha256)
                || a.sites.len() != self.leaves.len()
                || a.probes.len() != self.leaves.len()
                || !seen.insert(&a.sites)
            {
                return Err("duplicate or malformed feasible placement".into());
            }
            let mut steps = Vec::with_capacity(a.sites.len());
            let (mut fit, mut guard) = (0., 0.);
            let mut seq = BTreeMap::new();
            let mut sensors = BTreeMap::new();
            let mut upstream = BTreeMap::new();
            for (i, ((leaf, &site), &id)) in self.leaves.iter().zip(&a.sites).zip(&a.probes).enumerate() {
                let step = m
                    .topology
                    .site_to_step(site)
                    .ok_or("placement site outside checkpoint")?
                    .get();
                steps.push(step);
                match (leaf.requested, id) {
                    (StagePlacement::Fixed { site: fixed }, None) if fixed == site => (),
                    (StagePlacement::ProfileGuided { role, constraint }, id)
                        if constraint.topology == m.topology
                            && constraint.steps().contains(&step)
                            && id.is_none() == self.omitted_leaves.contains(&i) =>
                    {
                        if let Some(anchor) = constraint.sensor_anchor {
                            if sensors.insert(anchor, site).is_some_and(|old| old != site) {
                                return Err(
                                    "shared physical sensor resolved to different sites".into()
                                );
                            }
                        }
                        if let Some(pos) = constraint.consecutive() {
                            let start = step
                                .checked_sub(usize::from(pos.offset))
                                .ok_or("invalid consecutive placement start")?;
                            let e = seq
                                .entry(pos.group)
                                .or_insert_with(|| (start, pos.length, BTreeSet::new()));
                            if e.0 != start || e.1 != pos.length || !e.2.insert(pos.offset) {
                                return Err("inconsistent consecutive placement".into());
                            }
                        }
                        let Some(id) = id else { continue };
                        let o = m.observations.get(id).ok_or("placement probe index outside measurement table")?;
                        if rejected.contains(&id) {
                            return Err("feasible placement uses a rejected sensor".into());
                        }
                        if o.probe.rule != leaf.rule || o.probe.role != role || o.probe.site != site {
                            return Err("placement observation belongs to a different leaf, site or physical role".into());
                        }
                        if upstream
                            .insert(&o.probe.predecessor_groups, &o.upstream_executable_sha256)
                            .is_some_and(|previous| previous != &o.upstream_executable_sha256)
                        {
                            return Err("receivers in one assignment disagree on the same predecessor executable".into());
                        }
                        referenced.insert(id);
                        fit += scores[id].0;
                        guard += scores[id].1;
                    }
                    _ => return Err("measured assignment disagrees with declared placement".into()),
                }
            }
            if !fit.is_finite()
                || !guard.is_finite()
                || seq
                    .values()
                    .any(|(_, length, offsets)| offsets.len() != usize::from(*length))
            {
                return Err(
                    "invalid joint placement objective or incomplete consecutive window".into(),
                );
            }
            if best
                .as_ref()
                .is_none_or(|(_, v, _, s)| fit > *v || (fit == *v && steps < *s))
            {
                best = Some((index, fit, guard, steps));
            }
        }
        if referenced.len() + rejected.len() != scores.len() {
            return Err("unreferenced placement measurements".into());
        }
        best.map(|(i, f, g, _)| (i, f, g))
            .ok_or_else(|| "no capacity-feasible placement".into())
    }

    pub fn validate(&self) -> Result<(), String> {
        let (index, fit, guard) = self.replay_selection()?;
        if index != self.selected
            || fit != self.total_score
            || guard != self.guard_score
            || !self
                .leaves
                .iter()
                .map(|l| l.chosen)
                .eq(self.feasible[index].sites.iter().copied())
        {
            return Err("placement selection or held-out result disagrees with replay".into());
        }
        Ok(())
    }
}
