//! Exact interval dynamic programming for the series-parallel Circuit algebra.
use super::super::{Circuit, EpistemicBus, Organ, WireLeaf};
use crate::ir::bus::check::verify_same_bus_geometry;
use crate::error::V2CompilerError;
use crate::wire::placement::{
    validate_topology, PlacedLeaf, PlacementMeasurements, PlacementProfileReceipt, StagePlacement,
    StageScore,
};
use portia_core::{LoopSiteCoord, MountPolicy, RecurrentLoopTopology, VisitStepIndex};
use std::collections::{BTreeMap, BTreeSet};
use portia_arch::ir_id::EpistemicBusId;
use std::num::NonZeroU64;

pub(crate) fn error(reason: impl Into<String>) -> V2CompilerError {
    V2CompilerError::InvalidConfig {
        context: "profile-guided placement",
        reason: reason.into(),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateCapture {
    pub rule: String,
    pub requested: StagePlacement,
    pub trigger: crate::ir::TriggerHandle,
    pub sites: Vec<LoopSiteCoord>,
}

pub(crate) fn candidates(
    w: &WireLeaf,
    topology: Option<RecurrentLoopTopology>,
) -> Result<Vec<LoopSiteCoord>, V2CompilerError> {
    match w.requested_placement() {
        StagePlacement::Fixed { site } => {
            if topology.is_some_and(|t| t.site_to_step(site).is_none()) {
                return Err(error(format!("fixed site {site} outside topology")));
            }
            w.organ.at_layer(site.layer)?;
            Ok(vec![site])
        }
        StagePlacement::ProfileGuided { constraint, .. } => {
            let t = constraint.topology;
            if topology.is_some_and(|p| p != t) {
                return Err(error(
                    "candidate band and measurements disagree on topology",
                ));
            }
            let sites: Vec<_> = constraint
                .steps()
                .filter_map(|s| t.step_to_site(VisitStepIndex::new(s)))
                .filter(|s| w.organ.at_layer(s.layer).is_ok())
                .collect();
            if sites.is_empty() {
                return Err(error("no feasible organ host in candidate band"));
            }
            Ok(sites)
        }
    }
}

fn walk<'a>(
    c: &'a Circuit,
    scope: &str,
    out: &mut Vec<CandidateCapture>,
    buses: &mut BTreeMap<EpistemicBusId, &'a EpistemicBus>,
    topology: Option<RecurrentLoopTopology>,
) -> Result<(), V2CompilerError> {
    match c {
        Circuit::Wire(w) => {
            if let Organ::EpistemicStamp { bus, .. } | Organ::EpistemicRead { bus, .. } = w.organ() {
                let definition = buses.entry(bus.id()).or_insert(bus);
                verify_same_bus_geometry(definition, bus)?;
            }
            let local = w
                .leaf_name
                .clone()
                .unwrap_or_else(|| format!("#{}", out.len()));
            if local.trim().is_empty() {
                return Err(error("empty placement rule name"));
            }
            out.push(CandidateCapture {
                rule: format!("{scope}{local}"),
                trigger: w.trigger,
                requested: w.requested_placement(),
                sites: candidates(w, topology)?,
            });
        }
        Circuit::Parallel(a, b) | Circuit::Seq(a, b) | Circuit::Inhibit { high: a, low: b } => {
            walk(a, scope, out, buses, topology)?;
            walk(b, scope, out, buses, topology)?;
        }
        Circuit::Mounted { inner, .. } => walk(inner, scope, out, buses, topology)?,
        Circuit::Scoped { segment, inner } => {
            walk(inner, &format!("{scope}{segment}/"), out, buses, topology)?
        }
    }
    Ok(())
}

pub(crate) fn capture(
    c: &Circuit,
    topology: Option<RecurrentLoopTopology>,
) -> Result<Vec<CandidateCapture>, V2CompilerError> {
    if let Some(t) = topology {
        validate_topology(t).map_err(error)?;
    }
    let mut leaves = Vec::new();
    walk(c, "", &mut leaves, &mut BTreeMap::new(), topology)?;
    let mut checkpoint = topology;
    for leaf in &leaves {
        if let StagePlacement::ProfileGuided { constraint, .. } = leaf.requested {
            if checkpoint
                .replace(constraint.topology)
                .is_some_and(|t| t != constraint.topology)
            {
                return Err(error(
                    "incompatible checkpoint topologies across candidate bands",
                ));
            }
        }
    }
    if let Some(t) = checkpoint {
        if leaves
            .iter()
            .flat_map(|l| &l.sites)
            .any(|&s| t.site_to_step(s).is_none())
        {
            return Err(error("candidate outside shared checkpoint topology"));
        }
    }
    let mut names = BTreeSet::new();
    if leaves.iter().any(|l| !names.insert(&l.rule)) {
        return Err(error("duplicate placement rule"));
    }
    Ok(leaves)
}

// Subtrees with the same endpoints are interchangeable under sequence. Retain mount/site
// support only beneath inhibition, and shared bus bindings until both branches have joined.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct State {
    first: usize,
    last: usize,
    mounts: BTreeSet<(usize, MountPolicy)>,
    buses: BTreeMap<EpistemicBusId, usize>,
    sequence_starts: BTreeMap<NonZeroU64, usize>,
}
#[derive(Clone)]
struct Choice {
    score: f64,
    steps: Vec<usize>,
}

fn better(a: &Choice, b: &Choice) -> bool {
    a.score > b.score || (a.score == b.score && a.steps < b.steps)
}

struct Solver<'a> {
    m: &'a PlacementMeasurements,
    leaves: Vec<PlacedLeaf>,
    capture: Vec<CandidateCapture>,
    guided: usize,
}

impl Solver<'_> {
    fn solve(
        &mut self,
        c: &Circuit,
        mount: MountPolicy,
        need_mounts: bool,
    ) -> Result<BTreeMap<State, Choice>, V2CompilerError> {
        match c {
            Circuit::Mounted { span, inner } => self.solve(inner, span.mount, need_mounts),
            Circuit::Scoped { inner, .. } => self.solve(inner, mount, need_mounts),
            Circuit::Wire(w) => {
                let req = &self.capture[self.leaves.len()];
                let requested = w.requested_placement();
                let curve = match requested {
                    StagePlacement::Fixed { .. } => Vec::new(),
                    StagePlacement::ProfileGuided { .. } => {
                        self.guided += 1;
                        let curve = self.m.curves.get(&req.rule).ok_or_else(|| {
                            error(format!("missing measurements for {}", req.rule))
                        })?;
                        let by_site: BTreeMap<_, _> = curve.iter().map(|s| (s.site, s)).collect();
                        if curve.len() != req.sites.len()
                            || by_site.len() != curve.len()
                            || curve.iter().any(|s| {
                                !s.readability.is_finite() || !s.causal_leverage.is_finite()
                            })
                        {
                            return Err(error(format!(
                                "nonfinite, duplicate or incomplete curve for {}",
                                req.rule
                            )));
                        }
                        req.sites
                            .iter()
                            .map(|s| {
                                by_site
                                    .get(s)
                                    .map(|v| (*v).clone())
                                    .ok_or_else(|| error(format!("missing {} at {s}", req.rule)))
                            })
                            .collect::<Result<Vec<StageScore>, _>>()?
                    }
                };
                let mut table = BTreeMap::new();
                for (i, &site) in req.sites.iter().enumerate() {
                    let step = self
                        .m
                        .topology
                        .site_to_step(site)
                        .ok_or_else(|| error("site outside checkpoint"))?
                        .get();
                    let mut sequence_starts = BTreeMap::new();
                    if let StagePlacement::ProfileGuided { constraint, .. } = requested {
                        if let Some(pos) = constraint.consecutive() {
                            let Some(start) = step.checked_sub(usize::from(pos.offset)) else {
                                continue;
                            };
                            sequence_starts.insert(pos.group, start);
                        }
                    }
                    let mut buses = BTreeMap::new();
                    if let Organ::EpistemicRead { bus, .. } | Organ::EpistemicStamp { bus, .. } =
                        &w.organ
                    {
                        buses.insert(bus.id(), step);
                    }
                    let mounts = if need_mounts {
                        BTreeSet::from([(step, mount)])
                    } else {
                        BTreeSet::new()
                    };
                    let score = match requested {
                        StagePlacement::Fixed { .. } => 0.,
                        StagePlacement::ProfileGuided { role, .. } => curve[i].score(role),
                    };
                    table.insert(
                        State {
                            first: step,
                            last: step,
                            mounts,
                            buses,
                            sequence_starts,
                        },
                        Choice {
                            score,
                            steps: vec![step],
                        },
                    );
                }
                self.leaves.push(PlacedLeaf {
                    rule: req.rule.clone(),
                    requested,
                    chosen: req.sites[0],
                    upstream_of: w.organ.upstream_of(),
                    calibrated_layer: match &w.organ {
                        Organ::PinIntent { clipboard } => Some(clipboard.layer),
                        _ => None,
                    },
                    curve,
                });
                Ok(table)
            }
            Circuit::Seq(a, b) | Circuit::Parallel(a, b) | Circuit::Inhibit { high: a, low: b } => {
                let inhibit = matches!(c, Circuit::Inhibit { .. });
                let left = self.solve(a, mount, need_mounts || inhibit)?;
                let right = self.solve(b, mount, need_mounts || inhibit)?;
                let mut table = BTreeMap::new();
                for (l, lc) in &left {
                    for (r, rc) in &right {
                        if matches!(c, Circuit::Seq(..)) && l.last >= r.first {
                            continue;
                        }
                        if inhibit
                            && !l.mounts.iter().any(|(i, x)| {
                                r.mounts
                                    .iter()
                                    .any(|(j, y)| i == j && x.co_mounted_with(*y))
                            })
                        {
                            continue;
                        }
                        if l.buses
                            .iter()
                            .any(|(id, v)| r.buses.get(id).is_some_and(|other| other != v))
                        {
                            continue;
                        }
                        if l.sequence_starts
                            .iter()
                            .any(|(k, v)| r.sequence_starts.get(k).is_some_and(|other| other != v))
                        {
                            continue;
                        }
                        let mut sequence_starts = l.sequence_starts.clone();
                        sequence_starts.extend(&r.sequence_starts);
                        let mut buses = l.buses.clone();
                        buses.extend(&r.buses);
                        let mounts = if need_mounts {
                            l.mounts.union(&r.mounts).copied().collect()
                        } else {
                            BTreeSet::new()
                        };
                        let state = State {
                            first: l.first.min(r.first),
                            last: l.last.max(r.last),
                            mounts,
                            buses,
                            sequence_starts,
                        };
                        let score = lc.score + rc.score;
                        if !score.is_finite() {
                            return Err(error("placement objective overflow"));
                        }
                        let best = Choice {
                            score,
                            steps: [lc.steps.as_slice(), rc.steps.as_slice()].concat(),
                        };
                        if table.get(&state).is_none_or(|old| better(&best, old)) {
                            table.insert(state, best);
                        }
                    }
                }
                Ok(table)
            }
        }
    }
}

impl Circuit {
    /// Bind a measured program, or remap explicit fixed sites without calibration.
    pub(crate) fn physical_for_compile(
        &self,
        measurements: Option<&PlacementMeasurements>,
    ) -> Result<(std::borrow::Cow<'_, Circuit>, Option<PlacementProfileReceipt>), V2CompilerError> {
        use std::borrow::Cow;
        if let Some(m) = measurements {
            let (bound, receipt) = self.place(m)?;
            return Ok((Cow::Owned(bound.into_physical()?), Some(receipt)));
        }
        if self.has_canonical_hosts() {
            return Ok((Cow::Borrowed(self), None));
        }
        let physical = self.map_wires(&mut |w| {
            let StagePlacement::Fixed { site } = w.placement else {
                return Err(error("profile-guided placement requires measured candidate scores"));
            };
            if site.visit.get() != 0 {
                return Err(error("physical layer manifest cannot erase a nonzero loop visit"));
            }
            Ok(WireLeaf {
                placement: w.placement,
                trigger: w.trigger,
                organ: w.organ.at_layer(site.layer)?,
                leaf_name: w.leaf_name.clone(),
            })
        })?;
        Ok((Cow::Owned(physical), None))
    }

    fn has_canonical_hosts(&self) -> bool {
        match self {
            Circuit::Wire(w) => w.placement == StagePlacement::from(w.organ.host_mlp_layer()),
            Circuit::Parallel(a, b) | Circuit::Seq(a, b) | Circuit::Inhibit { high: a, low: b } =>
                a.has_canonical_hosts() && b.has_canonical_hosts(),
            Circuit::Scoped { inner, .. } | Circuit::Mounted { inner, .. } => inner.has_canonical_hosts(),
        }
    }

    pub fn place(
        &self,
        m: &PlacementMeasurements,
    ) -> Result<(Circuit<LoopSiteCoord>, PlacementProfileReceipt), V2CompilerError> {
        let mut solver = Solver {
            m,
            leaves: Vec::new(),
            capture: capture(self, Some(m.topology))?,
            guided: 0,
        };
        let table = solver.solve(self, MountPolicy::PermanentStatic, false)?;
        if m.curves.len() != solver.guided {
            return Err(error("measurements include unexpected rules"));
        }
        let best = table
            .into_values()
            .reduce(|a, b| if better(&a, &b) { a } else { b })
            .ok_or_else(|| error("no feasible assignment for circuit constraints"))?;
        for (leaf, step) in solver.leaves.iter_mut().zip(best.steps) {
            leaf.chosen = m
                .topology
                .step_to_site(VisitStepIndex::new(step))
                .ok_or_else(|| error("chosen site outside checkpoint"))?;
        }
        let mut leaves = solver.leaves.iter();
        let bound = self.map_wires(&mut |w| {
            let site = leaves
                .next()
                .ok_or_else(|| error("missing resolved leaf"))?
                .chosen;
            Ok(WireLeaf {
                placement: site,
                trigger: w.trigger,
                organ: w.organ.at_layer(site.layer)?,
                leaf_name: w.leaf_name.clone(),
            })
        })?;
        let receipt = PlacementProfileReceipt {
            source: m.source.clone(),
            topology: m.topology,
            leaves: solver.leaves,
            total_score: best.score,
        };
        receipt.validate().map_err(error)?;
        Ok((bound, receipt))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Locus, OrganRole, StageBand};
    use crate::numerics::sod::ChordalAngleRad;
    use portia_core::LayerIndex;
    use proptest::prelude::*;

    fn wire(name: &str, placement: StagePlacement) -> Circuit {
        let organ = Organ::ResidualRotation {
            layer: LayerIndex::new(0),
            target_dir: vec![1.],
            angle: ChordalAngleRad::new(0.2),
        };
        Circuit::wire(
            WireLeaf::new(Locus::new().into(), organ)
                .with_name(name)
                .with_placement(placement),
        )
    }
    fn guided(
        t: RecurrentLoopTopology,
        first: usize,
        last: usize,
        role: OrganRole,
    ) -> StagePlacement {
        StagePlacement::ProfileGuided {
            role,
            constraint: StageBand::new(t, VisitStepIndex::new(first), VisitStepIndex::new(last))
                .unwrap(),
        }
    }

    proptest! {
        // Independent exhaustive oracle considers all 4^4 assignments, including tied and negative scores.
        #[test]
        fn interval_dp_matches_brute_force(weights in prop::array::uniform16(-4i8..=4i8), shape in 0..3u8) {
            let t=RecurrentLoopTopology::feed_forward(4);
            let roles=[OrganRole::Readability,OrganRole::CausalLeverage,OrganRole::Readability,OrganRole::CausalLeverage];
            let [a,b,c,d]=std::array::from_fn(|i|wire(&i.to_string(),guided(t,0,3,roles[i])));
            let c=match shape {
                0=>(a&b)>>(c&d),
                1=>(a>>b)&(c>>d),
                _=>(a&b).inhibits(c>>d),
            };
            let curves=(0..4).map(|i|(i.to_string(),(0..4).map(|s|{
                let score=f64::from(weights[4*i+s]);
                StageScore{site:LayerIndex::new(s).into(),readability:score, causal_leverage:-score}
            }).collect())).collect();
            let m=PlacementMeasurements{source: None,topology:t,curves};
            let (_,receipt)=c.place(&m).unwrap();
            let mut optimum=f64::NEG_INFINITY;
            let mut chosen=Vec::new();
            for a in 0..4 {for b in 0..4 {for c in 0..4 {for d in 0..4 {
                let feasible=match shape {0=>a.max(b)<c.min(d),1=>a<b && c<d,_=>c<d && (a==c || a==d || b==c || b==d)};
                let coords=[a,b,c,d];
                let value: f64=coords.iter().enumerate().map(|(i,&s)|f64::from(weights[i*4+s])*if i%2==0{1.}else{-1.}).sum();
                if feasible && value>optimum {optimum=value;chosen=coords.to_vec();}
            }}}}
            prop_assert_eq!(receipt.total_score,optimum);
            prop_assert_eq!(receipt.leaves.iter().map(|l|l.chosen.layer.get()).collect::<Vec<_>>(),chosen);
            prop_assert!(receipt.validate().is_ok());
        }
    }

    #[test]
    fn consecutive_window_keeps_the_global_optimum_and_complete_curve() {
        use crate::wire::placement::ConsecutiveStep;
        let topology = RecurrentLoopTopology::feed_forward(5);
        let band =
            StageBand::new(topology, VisitStepIndex::new(0), VisitStepIndex::new(4)).unwrap();
        let make = |offset, name| {
            wire(
                name,
                StagePlacement::ProfileGuided {
                    role: OrganRole::CausalLeverage,
                    constraint: band
                        .in_sequence(ConsecutiveStep {
                            group: NonZeroU64::new(1).unwrap(),
                            offset,
                            length: 3,
                        })
                        .unwrap(),
                },
            )
        };
        let circuit = make(0, "a") >> make(1, "b") >> make(2, "c");
        let curves = [
            ("a", [10., 9., 0., 0., 0.]),
            ("b", [0., 0., 9., 0., 0.]),
            ("c", [0., 0., 0., 9., 10.]),
        ]
        .into_iter()
        .map(|(name, values)| {
            (
                name.to_owned(),
                values
                    .into_iter()
                    .enumerate()
                    .map(|(i, causal_leverage)| StageScore {
                        site: LayerIndex::new(i).into(),
                        readability: 0.,
                        causal_leverage,
                    })
                    .collect(),
            )
        })
        .collect();
        let (_, receipt) = circuit
            .place(&PlacementMeasurements { source: None, topology, curves })
            .unwrap();
        assert_eq!(receipt.total_score, 27.);
        assert_eq!(
            receipt
                .leaves
                .iter()
                .map(|leaf| leaf.chosen.layer.get())
                .collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
        let mut truncated = receipt.clone();
        truncated.leaves[0].curve.remove(0);
        assert!(truncated.validate().is_err());
        let mut nonconsecutive = receipt;
        nonconsecutive.leaves[0].chosen = LayerIndex::new(0).into();
        nonconsecutive.total_score += 1.;
        assert!(nonconsecutive.validate().is_err());
    }

    #[test]
    fn recurrent_capture_and_binding_preserve_visits_and_reject_physical_export() {
        let t = RecurrentLoopTopology::INKLING_2_MINI_3PASS;
        let c = wire("a", guided(t, 17, 19, OrganRole::Readability));
        let cap = c.capture_plan().unwrap();
        let sites = &cap.candidates[0].sites;
        assert_eq!(
            sites.iter().map(ToString::to_string).collect::<Vec<_>>(),
            ["17", "6@1", "7@1"]
        );
        assert!(cap.stages.is_empty());
        let mut m = PlacementMeasurements {
            source: None,
            topology: t,
            curves: BTreeMap::from([(
                "a".into(),
                sites
                    .iter()
                    .enumerate()
                    .map(|(i, &site)| StageScore {
                        site,
                        readability: i as f64,
                        causal_leverage: 0.,
                    })
                    .collect(),
            )]),
        };
        let (bound, r) = c.place(&m).unwrap();
        assert_eq!(r.leaves[0].chosen, sites[2]);
        assert!(bound.into_physical().is_err());
        m.curves.get_mut("a").unwrap().pop();
        assert!(c.place(&m).is_err());
        let fixed = StagePlacement::Fixed { site: sites[1] };
        let impossible = wire("a", fixed) >> wire("b", fixed);
        assert!(impossible
            .place(&PlacementMeasurements {
                source: None,
                topology: t,
                curves: BTreeMap::new()
            })
            .is_err());
    }

    #[test]
    fn physical_windows_filter_capture_and_resolve_the_original_organ() {
        use crate::ir::{DeltaNetActuation, DeltaNetWindow};
        let t = RecurrentLoopTopology::feed_forward(5);
        let organ = Organ::DeltaNetControl {
            window: DeltaNetWindow::new(LayerIndex::new(0), LayerIndex::new(3)).unwrap(),
            actuation: DeltaNetActuation::DecayScrub {
                flush_heads: vec![0],
                lock_heads: vec![],
            },
            angle: ChordalAngleRad::new(0.2),
        };
        let c = Circuit::wire(
            WireLeaf::new(Locus::new().into(), organ)
                .with_name("window")
                .with_placement(guided(t, 1, 4, OrganRole::Readability)),
        );
        let sites = c.capture_plan().unwrap().candidates.remove(0).sites;
        assert_eq!(sites.len(), 2);
        let m = PlacementMeasurements {
            source: None,
            topology: t,
            curves: BTreeMap::from([(
                "window".into(),
                sites
                    .iter()
                    .enumerate()
                    .map(|(i, &site)| StageScore {
                        site,
                        readability: i as f64,
                        causal_leverage: 0.,
                    })
                    .collect(),
            )]),
        };
        let (bound, _) = c.place(&m).unwrap();
        let Circuit::Wire(w) = bound.into_physical().unwrap() else {
            panic!()
        };
        assert_eq!(w.organ.host_mlp_layer(), LayerIndex::new(2));
    }
}
