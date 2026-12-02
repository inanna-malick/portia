//! Bind operator selection before measuring candidate sites. A provisional assignment can fit
//! its mounted precursors; only a resolved assignment can prepare the final executable.
use super::OnlineLayout;
use crate::cartridge_compile::gpu_fit::FitSelection;
use crate::ir::{placement::{error, CompilePlacement}, regalloc::allocate_neural_registers, Circuit};
use crate::wire::{fitting::CompilationMode, placement::{PlacementAlternative, PlacementMeasurementPlan, PlacementMeasurements, PlacementProfileReceipt}};
use crate::V2CompilerError;
use portia_core::{LoopSiteCoord, RecurrentLoopTopology};
use std::{borrow::Cow, collections::{BTreeMap, BTreeSet}};

#[derive(Clone)]
pub(super) enum Binding {
    Capture,
    Pending {
        authored: Box<Circuit>,
        topology: RecurrentLoopTopology,
        supplied: Option<Box<PlacementMeasurements>>,
    },
    Candidate(Vec<LoopSiteCoord>),
    Resolved(Vec<LoopSiteCoord>),
}

impl Binding {
    pub(super) fn from_capture(
        authored: &Circuit, measured: Option<&PlacementMeasurements>, capacity: usize,
    ) -> Result<(Circuit, Option<PlacementProfileReceipt>, Self), V2CompilerError> {
        if !authored.has_canonical_hosts() {
            if let Some(topology) = authored.placement_topology()? {
                return Ok((authored.first_placement(topology, capacity)?, None,
                    Self::Pending { authored: Box::new(authored.clone()), topology, supplied: measured.cloned().map(Box::new) }));
            }
        }
        let (circuit, profile) = authored.physical_for_compile(CompilePlacement::captured(measured, capacity, None))?;
        Ok((circuit.into_owned(), profile, Self::Capture))
    }
}

/// Exact alternatives for the inhabited receiver groups and the originally declared circuit.
pub struct OnlinePlacement<'a> {
    pub topology: RecurrentLoopTopology,
    layout: &'a OnlineLayout,
    authored: &'a Circuit,
    supplied: Option<&'a PlacementMeasurements>,
    candidates: PlacementMeasurementPlan,
    omitted: BTreeSet<usize>,
}

impl OnlineLayout {
    pub fn ensure_bound(&self) -> Result<(), V2CompilerError> {
        if matches!(self.binding, Binding::Pending { .. }) {
            return Err(error("online placement must be resolved before staged fitting"));
        }
        Ok(())
    }

    pub fn pending_placement(&self, mode: CompilationMode, selection: &FitSelection) -> anyhow::Result<Option<OnlinePlacement<'_>>> {
        let Binding::Pending { authored, topology, supplied } = &self.binding else { return Ok(None) };
        let missing = self.evidence.uninhabited_groups(&self.program, &self.circuit, &self.allocation, mode, selection)?;
        let omitted = self.allocation.allocated_wires.iter().enumerate()
            .filter_map(|(i, w)| missing.contains_key(&w.coalesce_group_id).then_some(i)).collect();
        let candidates = authored.scoped_placement_requests(*topology, self.widened_slots, None, &omitted)?;
        Ok(Some(OnlinePlacement { topology: *topology, layout: self, authored, supplied: supplied.as_deref(), candidates, omitted }))
    }

    pub(crate) fn fit_binding<'a>(
        &self, authored: &'a Circuit, measured: Option<&PlacementMeasurements>, plan_sha256: &str, partial: bool,
    ) -> Result<(Cow<'a, Circuit>, Option<PlacementProfileReceipt>), V2CompilerError> {
        if self.plan_sha256 != plan_sha256 {
            return Err(error("physical placement belongs to another capture plan"));
        }
        match &self.binding {
            Binding::Capture => authored.physical_for_compile(CompilePlacement::captured(measured, self.widened_slots, None)),
            Binding::Pending { .. } => Err(error("unresolved online placement")),
            Binding::Candidate(_) if !partial => Err(error("an unmeasured placement candidate cannot publish a cartridge")),
            Binding::Candidate(sites) | Binding::Resolved(sites) => {
                let circuit = authored.bind_sites(sites)?.into_physical()?;
                Ok((Cow::Owned(circuit), self.placement_profile.clone()))
            }
        }
    }
}

impl OnlinePlacement<'_> {
    pub fn candidates(&self) -> &PlacementMeasurementPlan { &self.candidates }

    /// Reuse one capture-attested registration when it covers every required causal context.
    /// A changed mount needs a fresh experiment on a common corpus across all alternatives.
    pub fn supplied_measurements(&self) -> Result<Option<PlacementMeasurements>, V2CompilerError> {
        let Some(m) = self.supplied else { return Ok(None) };
        if m.topology != self.topology || m.source.checkpoint_revision != self.layout.checkpoint.revision {
            return Err(error("supplied placement belongs to another checkpoint"));
        }
        m.source.validate().map_err(error)?;
        let mut raw = BTreeMap::new();
        for observation in &m.observations {
            observation.scores(&m.source).map_err(error)?;
            if raw.insert(&observation.probe, observation).is_some() {
                return Err(error("duplicate supplied physical placement probe"));
            }
        }
        if self.candidates.probes.is_empty() { return Ok(None) }
        let observations = self.candidates.probes.iter()
            .map(|probe| raw.get(probe).map(|&observation| observation.clone()))
            .collect::<Option<Vec<_>>>();
        Ok(observations.map(|observations| PlacementMeasurements {
            source: m.source.clone(), topology: m.topology, observations,
        }))
    }

    pub fn candidate(&self, ordinal: usize) -> Result<OnlineLayout, V2CompilerError> {
        let candidate = self.candidates.feasible.get(ordinal).ok_or_else(|| error("unknown placement alternative"))?;
        let circuit = self.authored.bind_sites(&candidate.sites)?.into_physical()?;
        self.bind(circuit, candidate, None, Binding::Candidate)
    }

    pub fn resolve(&self, measured: Option<&PlacementMeasurements>) -> Result<OnlineLayout, V2CompilerError> {
        match measured {
            None if self.candidates.probes.is_empty() => {
                let candidate = &self.candidates.feasible[0];
                self.bind(self.authored.bind_sites(&candidate.sites)?.into_physical()?, candidate, None, Binding::Resolved)
            }
            None => Err(error("missing measurements for retained profile-guided receivers")),
            Some(m) => {
                if m.topology != self.topology || m.source.checkpoint_revision != self.layout.checkpoint.revision {
                    return Err(error("placement measurements belong to another checkpoint"));
                }
                let (circuit, profile) = self.authored.physical_for_compile(Some(CompilePlacement::Registered {
                    source: m, candidates: self.candidates.clone(), omitted: self.omitted.clone(),
                }))?;
                let selected = profile.as_ref().ok_or_else(|| error("missing measured placement receipt"))?.selected;
                self.bind(circuit.into_owned(), &self.candidates.feasible[selected], profile, Binding::Resolved)
            }
        }
    }

    fn bind(
        &self, circuit: Circuit, candidate: &PlacementAlternative, profile: Option<PlacementProfileReceipt>,
        binding: fn(Vec<LoopSiteCoord>) -> Binding,
    ) -> Result<OnlineLayout, V2CompilerError> {
        let layout = self.layout;
        let allocation = allocate_neural_registers(&circuit, layout.widened_slots)?;
        if candidate.allocation_sha256 != allocation.physical_sha256()? {
            return Err(error("candidate allocation changed after placement enumeration"));
        }
        if let Some(receipt) = &profile {
            crate::ir::placement::verify_selected_allocation(receipt, &allocation)?;
        }
        Ok(OnlineLayout { circuit, allocation, placement_profile: profile, binding: binding(candidate.sites.clone()), ..layout.clone() })
    }
}
