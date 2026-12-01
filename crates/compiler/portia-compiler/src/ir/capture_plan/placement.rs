//! Exact interval dynamic programming for the series-parallel Circuit algebra.
use super::super::{Circuit, EpistemicBus, Organ, WireLeaf};
use crate::error::V2CompilerError;
use crate::ir::bus::check::verify_same_bus_geometry;
use crate::ir::regalloc::RegisterAllocationPlan;
use crate::wire::placement::{
    validate_topology, PlacedLeaf, PlacementAlternative, PlacementMeasurementPlan,
    PlacementMeasurements, PlacementProbe, PlacementProfileReceipt, StagePlacement,
};
use portia_arch::ir_id::EpistemicBusId;
use portia_core::{LoopSiteCoord, MountPolicy, RecurrentLoopTopology, VisitStepIndex};
use std::collections::{BTreeMap, BTreeSet};
use portia_arch::ir_id::ConsecutiveGroupId;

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
                .filter(|s| {
                    w.organ.upstream_of().is_none_or(|target| {
                        // Windows terminate on physical layers. Recurrent targets fire at the
                        // corresponding visit; a coda target executes just once after the loop.
                        let target_here = LoopSiteCoord {
                            layer: target,
                            visit: s.visit,
                        };
                        let end = t
                            .site_to_step(target_here)
                            .or_else(|| t.site_to_step(target.into()));
                        let start = t.site_to_step(*s);
                        matches!((start, end), (Some(start), Some(end)) if start < end)
                    })
                })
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
            if let Organ::EpistemicStamp { bus, .. } | Organ::EpistemicRead { bus, .. } = w.organ()
            {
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

// A subtree's measured response can depend on its concrete allocated precursor. Equal
// interval endpoints alone do not identify interchangeable states. Carry the chosen sites
// until Rust can project each actual allocation to its unique physical probe contexts.
const MAX_PLACEMENT_ASSIGNMENTS: usize = 65_536;
const MAX_PLACEMENT_TRANSFERS: usize = 16_777_216;

struct State {
    steps: Vec<usize>,
    first: usize,
    last: usize,
    mounts: BTreeSet<(usize, MountPolicy)>,
    buses: BTreeMap<EpistemicBusId, usize>,
    sensors: BTreeMap<portia_arch::ir_id::LocusId, usize>,
    consecutive: BTreeMap<ConsecutiveGroupId, usize>,
}

fn compatible<K: Ord>(a: &BTreeMap<K, usize>, b: &BTreeMap<K, usize>) -> bool {
    a.iter()
        .all(|(k, v)| b.get(k).is_none_or(|other| v == other))
}

fn assignments(
    c: &Circuit,
    mount: MountPolicy,
    sites: &[CandidateCapture],
    cursor: &mut usize,
    t: RecurrentLoopTopology,
) -> Result<Vec<State>, V2CompilerError> {
    match c {
        Circuit::Mounted { span, inner } => assignments(inner, span.mount, sites, cursor, t),
        Circuit::Scoped { inner, .. } => assignments(inner, mount, sites, cursor, t),
        Circuit::Wire(w) => {
            let req = &sites[*cursor];
            *cursor += 1;
            let mut states = Vec::new();
            for &site in &req.sites {
                let step = t
                    .site_to_step(site)
                    .ok_or_else(|| error("site outside checkpoint"))?
                    .get();
                let mut consecutive = BTreeMap::new();
                let mut sensors = BTreeMap::new();
                if let StagePlacement::ProfileGuided { constraint, .. } = req.requested {
                    if let Some(anchor) = constraint.sensor_anchor {
                        sensors.insert(anchor, step);
                    }
                    if let Some(pos) = constraint.consecutive() {
                        let Some(start) = step.checked_sub(usize::from(pos.offset)) else {
                            continue;
                        };
                        consecutive.insert(pos.group, start);
                    }
                }
                let mut buses = BTreeMap::new();
                if let Organ::EpistemicRead { bus, .. } | Organ::EpistemicStamp { bus, .. } =
                    &w.organ
                {
                    buses.insert(bus.id(), step);
                }
                states.push(State {
                    steps: vec![step],
                    first: step,
                    last: step,
                    mounts: BTreeSet::from([(step, mount)]),
                    buses,
                    sensors,
                    consecutive,
                });
            }
            Ok(states)
        }
        Circuit::Seq(a, b) | Circuit::Parallel(a, b) | Circuit::Inhibit { high: a, low: b } => {
            let left = assignments(a, mount, sites, cursor, t)?;
            let right = assignments(b, mount, sites, cursor, t)?;
            if left.len().saturating_mul(right.len()) > MAX_PLACEMENT_TRANSFERS {
                return Err(error(format!("placement join exceeds {MAX_PLACEMENT_TRANSFERS} transfers; narrow the measured candidate bands")));
            }
            let mut states = Vec::new();
            for l in &left {
                for r in &right {
                    if matches!(c, Circuit::Seq(..)) && l.last >= r.first
                        || matches!(c, Circuit::Inhibit { .. })
                            && !l.mounts.iter().any(|(s, x)| {
                                r.mounts
                                    .iter()
                                    .any(|(j, y)| s == j && x.co_mounted_with(*y))
                            })
                        || !compatible(&l.sensors, &r.sensors)
                        || !compatible(&l.buses, &r.buses)
                        || !compatible(&l.consecutive, &r.consecutive)
                    {
                        continue;
                    }
                    if states.len() >= MAX_PLACEMENT_ASSIGNMENTS {
                        return Err(error(format!("placement exceeds {MAX_PLACEMENT_ASSIGNMENTS} physical alternatives; narrow the measured candidate bands")));
                    }
                    let mut sensors = l.sensors.clone();
                    sensors.extend(&r.sensors);
                    let mut buses = l.buses.clone();
                    buses.extend(&r.buses);
                    let mut consecutive = l.consecutive.clone();
                    consecutive.extend(&r.consecutive);
                    states.push(State {
                        first: l.first.min(r.first),
                        last: l.last.max(r.last),
                        steps: [l.steps.as_slice(), r.steps.as_slice()].concat(),
                        mounts: l.mounts.union(&r.mounts).copied().collect(),
                        buses,
                        sensors,
                        consecutive,
                    });
                }
            }
            Ok(states)
        }
    }
}

fn physical_probe(
    alloc: &RegisterAllocationPlan,
    group_id: usize,
    sites: &[LoopSiteCoord],
    topology: RecurrentLoopTopology,
    rule: &str,
    site: LoopSiteCoord,
    role: crate::ir::OrganRole,
) -> Result<PlacementProbe, V2CompilerError> {
    use sha2::{Digest, Sha256};
    let group = &alloc.coalesced_groups[group_id];
    let mut required = group.predecessor_groups.clone();
    required.insert(group_id);
    let visit_context: Vec<_> = required
        .iter()
        .flat_map(|&id| &alloc.coalesced_groups[id].member_wire_indices)
        .map(|&i| (i, sites[i]))
        .collect();
    let mut hash = Sha256::new();
    hash.update(b"portia.placement.probe.v1");
    hash.update(alloc.physical_groups_sha256(&required)?);
    serde_json::to_writer(&mut hash, &(topology, visit_context))
        .map_err(|e| error(e.to_string()))?;
    Ok(PlacementProbe {
        rule: rule.to_owned(),
        site,
        role,
        allocation_sha256: format!("{:x}", hash.finalize()),
        predecessor_groups: group.predecessor_groups.clone(),
    })
}

/// Compare the measured winner to the real allocator that supplied the installed weights.
pub(crate) fn verify_selected_allocation(
    receipt: &PlacementProfileReceipt,
    alloc: &RegisterAllocationPlan,
) -> Result<(), V2CompilerError> {
    receipt.validate().map_err(error)?;
    let chosen = &receipt.feasible[receipt.selected];
    if chosen.allocation_sha256 != alloc.physical_sha256()?
        || receipt.leaves.len() != alloc.allocated_wires.len()
    {
        return Err(error("compiled allocation differs from measured placement"));
    }
    for ((leaf, id), w) in receipt
        .leaves
        .iter()
        .zip(&chosen.probes)
        .zip(&alloc.allocated_wires)
    {
        if w.host_mlp_layer != leaf.chosen.layer.get()
            || leaf.chosen.visit.get() != 0
            || w.wire.leaf_name().is_some() && leaf.rule != w.label
        {
            return Err(error(format!(
                "compiled receiver differs from selected placement for {}",
                leaf.rule
            )));
        }
        if let (StagePlacement::ProfileGuided { role, .. }, Some(id)) = (leaf.requested, *id) {
            let probe = physical_probe(
                alloc,
                w.coalesce_group_id,
                &chosen.sites,
                receipt.measurements.topology,
                &leaf.rule,
                leaf.chosen,
                role,
            )?;
            if receipt.measurements.observations[id].probe != probe {
                return Err(error(format!(
                    "compiled receiver or predecessor allocations differ for {}",
                    leaf.rule
                )));
            }
        }
    }
    Ok(())
}

impl Circuit {
    /// Bind a measured program, or remap explicit fixed sites without calibration.
    pub(crate) fn physical_for_compile(
        &self,
        measurements: Option<&PlacementMeasurements>,
        widened_slot_capacity: usize,
        kv_groups: Option<&BTreeMap<usize, usize>>,
    ) -> Result<
        (
            std::borrow::Cow<'_, Circuit>,
            Option<PlacementProfileReceipt>,
        ),
        V2CompilerError,
    > {
        use std::borrow::Cow;
        if let Some(m) = measurements {
            let (bound, receipt) =
                self.place_with_resources(m, widened_slot_capacity, kv_groups)?;
            return Ok((Cow::Owned(bound.into_physical()?), Some(receipt)));
        }
        if self.has_canonical_hosts() {
            return Ok((Cow::Borrowed(self), None));
        }
        let physical = self.map_wires(&mut |w| {
            let StagePlacement::Fixed { site } = w.placement else {
                return Err(error(
                    "profile-guided placement requires measured candidate scores",
                ));
            };
            if site.visit.get() != 0 {
                return Err(error(
                    "physical layer manifest cannot erase a nonzero loop visit",
                ));
            }
            Ok(WireLeaf {
                placement: w.placement,
                receiver_input_bound: w.receiver_input_bound,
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
            Circuit::Parallel(a, b) | Circuit::Seq(a, b) | Circuit::Inhibit { high: a, low: b } => {
                a.has_canonical_hosts() && b.has_canonical_hosts()
            }
            Circuit::Scoped { inner, .. } | Circuit::Mounted { inner, .. } => {
                inner.has_canonical_hosts()
            }
        }
    }

    fn bind_sites(
        &self,
        sites: &[LoopSiteCoord],
    ) -> Result<Circuit<LoopSiteCoord>, V2CompilerError> {
        let mut iter = sites.iter().copied();
        self.map_wires(&mut |w| {
            let site = iter.next().ok_or_else(|| error("missing placement site"))?;
            Ok(WireLeaf {
                placement: site,
                receiver_input_bound: w.receiver_input_bound,
                trigger: w.trigger,
                organ: w.organ.at_layer(site.layer)?,
                leaf_name: w.leaf_name.clone(),
            })
        })
    }

    /// The common physical execution topology declared by measured bands.
    pub fn placement_topology(&self) -> Result<Option<RecurrentLoopTopology>, V2CompilerError> {
        Ok(capture(self, None)?
            .into_iter()
            .find_map(|c| match c.requested {
                StagePlacement::Fixed { .. } => None,
                StagePlacement::ProfileGuided { constraint, .. } => Some(constraint.topology),
            }))
    }

    /// Enumerate exact legal placements and emit only the distinct physical measurement requests.
    pub fn placement_measurement_requests(
        &self,
        topology: RecurrentLoopTopology,
        widened_slot_capacity: usize,
        kv_groups: Option<&BTreeMap<usize, usize>>,
    ) -> Result<PlacementMeasurementPlan, V2CompilerError> {
        use crate::ir::regalloc::allocate_neural_registers_with_kv_groups;
        let leaves = capture(self, Some(topology))?;
        let states = assignments(
            self,
            MountPolicy::PermanentStatic,
            &leaves,
            &mut 0,
            topology,
        )?;
        let mut probes = Vec::new();
        let mut index = BTreeMap::new();
        let mut feasible = Vec::new();
        for state in states {
            let sites: Vec<_> = state
                .steps
                .into_iter()
                .map(|s| {
                    topology
                        .step_to_site(VisitStepIndex::new(s))
                        .expect("validated topology")
                })
                .collect();
            let bound = self.bind_sites(&sites)?;
            // Registers are physical, including on a repeated visit. The request and
            // the assignment preserve the actual visit on every leaf independently.
            let physical = bound.map_wires(&mut |w| {
                Ok::<_, V2CompilerError>(WireLeaf {
                    placement: w.placement.layer.into(),
                    receiver_input_bound: w.receiver_input_bound,
                    trigger: w.trigger,
                    organ: w.organ.clone(),
                    leaf_name: w.leaf_name.clone(),
                })
            })?;
            let alloc = match allocate_neural_registers_with_kv_groups(
                &physical,
                widened_slot_capacity,
                kv_groups,
            ) {
                Ok(a) => a,
                Err(
                    V2CompilerError::SlotCapacityExhausted { .. }
                    | V2CompilerError::NativeHeadwindHostOccupied { .. },
                ) => continue,
                Err(e) => return Err(e),
            };

            let mut references = Vec::with_capacity(leaves.len());
            for ((leaf, &site), wire) in leaves.iter().zip(&sites).zip(&alloc.allocated_wires) {
                let StagePlacement::ProfileGuided { role, .. } = leaf.requested else {
                    references.push(None);
                    continue;
                };
                let probe = physical_probe(
                    &alloc,
                    wire.coalesce_group_id,
                    &sites,
                    topology,
                    &leaf.rule,
                    site,
                    role,
                )?;
                let id = *index.entry(probe.clone()).or_insert_with(|| {
                    probes.push(probe);
                    probes.len() - 1
                });
                references.push(Some(id));
            }
            feasible.push(PlacementAlternative {
                allocation_sha256: alloc.physical_sha256()?,
                sites,
                probes: references,
            });
        }
        if feasible.is_empty() {
            return Err(error(
                "no capacity-feasible assignment for circuit constraints",
            ));
        }
        Ok(PlacementMeasurementPlan { probes, feasible })
    }

    pub fn place_with_resources(
        &self,
        m: &PlacementMeasurements,
        widened_slot_capacity: usize,
        kv_groups: Option<&BTreeMap<usize, usize>>,
    ) -> Result<(Circuit<LoopSiteCoord>, PlacementProfileReceipt), V2CompilerError> {
        let plan =
            self.placement_measurement_requests(m.topology, widened_slot_capacity, kv_groups)?;
        let by_probe: BTreeMap<_, _> = m.observations.iter().map(|o| (&o.probe, o)).collect();
        if by_probe.len() != m.observations.len() || by_probe.len() != plan.probes.len() {
            return Err(error(
                "duplicate or incomplete physical placement measurements",
            ));
        }
        let observations = plan
            .probes
            .iter()
            .map(|p| {
                by_probe.get(p).map(|o| (**o).clone()).ok_or_else(|| {
                    error(format!(
                        "missing measured {} at {} under the allocated predecessor",
                        p.rule, p.site
                    ))
                })
            })
            .collect::<Result<_, _>>()?;
        let leaves = capture(self, Some(m.topology))?
            .into_iter()
            .map(|c| PlacedLeaf {
                rule: c.rule,
                requested: c.requested,
                chosen: c.sites[0],
            })
            .collect();
        let mut receipt = PlacementProfileReceipt {
            measurements: PlacementMeasurements {
                source: m.source.clone(),
                topology: m.topology,
                observations,
            },
            leaves,
            feasible: plan.feasible,
            selected: 0,
            total_score: 0.,
            guard_score: 0.,
        };
        let (i, fit, guard) = receipt.replay_selection().map_err(error)?;
        receipt.selected = i;
        receipt.total_score = fit;
        receipt.guard_score = guard;
        let sites = &receipt.feasible[i].sites;
        for (leaf, &site) in receipt.leaves.iter_mut().zip(sites) {
            leaf.chosen = site;
        }
        let bound = self.bind_sites(sites)?;
        Ok((bound, receipt))
    }

    /// Replay against the authored circuit and its actual slot/head budget at publication.
    pub fn verify_placement(
        &self,
        receipt: &PlacementProfileReceipt,
        widened_slot_capacity: usize,
        kv_groups: Option<&BTreeMap<usize, usize>>,
    ) -> Result<(), V2CompilerError> {
        let (_, replayed) =
            self.place_with_resources(&receipt.measurements, widened_slot_capacity, kv_groups)?;
        if &replayed != receipt {
            return Err(error(
                "placement receipt disagrees with circuit allocation or measurements",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests;
