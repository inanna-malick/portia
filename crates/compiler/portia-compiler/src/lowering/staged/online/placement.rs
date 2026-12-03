//! Bind operator selection before measuring candidate sites. A provisional assignment can fit
//! its mounted precursors; only a resolved assignment can prepare the final executable.
use super::{OnlineLayout, RapidSemantics};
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
    Frozen(Box<Circuit>),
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
    /// Fail closed on sparse signed SQL write openers before any physical work.
    pub fn require_sealed_dml_support(&self, mode: CompilationMode) -> anyhow::Result<()> {
        self.evidence.require_sealed_dml_support(&self.allocation, mode)
    }

    /// Apply leaf-level Rapid decisions to the authored alternatives as well as the
    /// current physical layout. Every later reallocation sees the same leaf ordinals.
    pub fn with_rapid_selection(mut self, mode: CompilationMode, selection: &FitSelection) -> anyhow::Result<Self> {
        if mode != CompilationMode::WindTunnelRapid || self.rapid_semantics == RapidSemantics::FrozenCoalesced {
            return Ok(self);
        }
        let omitted = self.evidence.rapid_omitted_leaves(&self.allocation, selection)?;
        if omitted.is_empty() { return Ok(self); }
        self.circuit = self.circuit.with_rapid_omissions(&omitted);
        self.allocation = allocate_neural_registers(&self.circuit, self.widened_slots)?;
        if let Binding::Pending { authored, .. } = &mut self.binding {
            **authored = authored.with_rapid_omissions(&omitted);
        }
        Ok(self)
    }

    /// Historic SQL captures reconstructed different organs from precisely the same recipe
    /// bytes. Reopen that declaration only for an archive made under its original contract.
    pub fn recorded_for_replay<D: crate::ir::lowered_plan::PlanDomain + serde::Serialize>(
        &self, recorded: &crate::ir::LoweredCircuitPlan<D>,
    ) -> Result<Self, V2CompilerError> {
        let Binding::Pending { supplied, .. } = &self.binding else { return Ok(self.clone()) };
        let original = Self::for_plan(recorded, &self.evidence, &self.checkpoint.revision,
            self.base_intermediate_size, self.widened_slots, supplied.as_deref())?
            .ok_or_else(|| error("missing historical stage layout"))?;
        if original.plan_sha256 != self.plan_sha256 { return Err(error("historical SQL recipe digest changed")); }
        Ok(original)
    }

    /// Older frozen SQL transactions fitted the original declarative sequence alone.
    pub fn original_sql_schedule(mut self) -> Result<Self, V2CompilerError> {
        fn restore(circuit: &mut Circuit) {
            match circuit {
                Circuit::Wire(_) => {}
                Circuit::Mounted { span, inner } => { span.fit_history_banks.clear(); restore(inner); }
                Circuit::Scoped { inner, .. } => restore(inner),
                Circuit::Parallel(a,b) | Circuit::Seq(a,b) | Circuit::Inhibit { high:a, low:b } => { restore(a); restore(b); }
            }
        }
        if let Binding::Pending { authored, topology, .. } = &mut self.binding {
            restore(authored);
            self.circuit = authored.first_placement(*topology, self.widened_slots)?;
        } else {
            restore(&mut self.circuit);
        }
        self.allocation = allocate_neural_registers(&self.circuit, self.widened_slots)?;
        Ok(self)
    }

    /// Pre-bridge packages scored the full submitted profile before selecting any Rapid
    /// groups. Later source-attested packages can have the same v1 envelope; the recorded
    /// allocation digest distinguishes their winning assignments.
    pub fn original_full_placement(&self) -> Result<Option<Self>, V2CompilerError> {
        let Binding::Pending { authored, supplied: Some(measured), .. } = &self.binding else { return Ok(None) };
        let (circuit, profile) = authored.physical_for_compile(CompilePlacement::captured(Some(measured), self.widened_slots, None))?;
        let mut original = self.clone();
        original.circuit = circuit.into_owned();
        original.allocation = allocate_neural_registers(&original.circuit, self.widened_slots)?;
        if let Some(profile) = &profile { crate::ir::placement::verify_selected_allocation(profile, &original.allocation)?; }
        original.placement_profile = profile;
        original.binding = Binding::Capture;
        Ok(Some(original))
    }

    /// Preserve the baseline organs as well as the selected sites when preparation opens
    /// the same source through its current live-fit reader. Fit knobs are applied afterward.
    pub fn freeze_recorded_circuit(mut self) -> Result<Self, V2CompilerError> {
        self.ensure_bound()?;
        self.binding = Binding::Frozen(Box::new(self.circuit.clone()));
        Ok(self)
    }

    pub fn ensure_bound(&self) -> Result<(), V2CompilerError> {
        if matches!(self.binding, Binding::Pending { .. }) {
            return Err(error("online placement must be resolved before staged fitting"));
        }
        Ok(())
    }

    pub fn pending_placement(&self, mode: CompilationMode, selection: &FitSelection) -> anyhow::Result<Option<OnlinePlacement<'_>>> {
        let Binding::Pending { authored, topology, supplied } = &self.binding else { return Ok(None) };
        let missing = self.evidence.uninhabited_groups_with_semantics(
            &self.program, &self.circuit, &self.allocation, mode, selection, self.rapid_semantics,
        )?;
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
            Binding::Frozen(circuit) => Ok((Cow::Owned((**circuit).clone()), self.placement_profile.clone())),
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
        m.source.validate_rules(m.observations.iter().map(|o| o.probe.rule.as_str())).map_err(error)?;
        let mut raw = BTreeMap::new();
        for observation in &m.observations {
            observation.scores(&m.source).map_err(error)?;
            if raw.insert(&observation.probe, observation).is_some() {
                return Err(error("duplicate supplied physical placement probe"));
            }
        }
        if self.candidates.probes.is_empty() { return Ok(None) }
        // An online profile already carries the measurements that rejected unreachable
        // descendants. Replay the sparse set against the complete authored search.
        if m.guarded_readability {
            let considered: BTreeSet<_> = self.candidates.probes.iter().collect();
            let observations: Vec<_> = m.observations.iter().filter(|o| considered.contains(&o.probe)).cloned().collect();
            if observations.is_empty() { return Ok(None); }
            if self.candidates.probes.iter().any(|probe| m.source.cohort(&probe.rule).is_err()) {
                return Ok(None);
            }
            let m = PlacementMeasurements {
                source: m.source.restrict(&self.candidates.probes).map_err(error)?,
                topology: m.topology, observations, guarded_readability: true,
            };
            let rejected = m.observations.iter().filter_map(|o| {
                o.rejects_readability(&m.source).map(|reject| reject.then_some(&o.probe)).transpose()
            }).collect::<Result<BTreeSet<_>, _>>().map_err(error)?;
            if !self.candidates.feasible.iter().all(|a| {
                a.probes.iter().flatten().all(|&i| raw.contains_key(&self.candidates.probes[i]))
                    || a.probes.iter().flatten().any(|&i| rejected.contains(&self.candidates.probes[i]))
            }) { return Ok(None); }
            return Ok(Some(m));
        }
        let Some(observations) = self.candidates.probes.iter()
            .map(|probe| raw.get(probe).map(|&observation| observation.clone()))
            .collect::<Option<Vec<_>>>() else { return Ok(None) };
        Ok(Some(PlacementMeasurements {
            source: m.source.restrict(&self.candidates.probes).map_err(error)?, topology: m.topology, observations,
            guarded_readability: false,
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
                let receipt = profile.as_ref().ok_or_else(|| error("missing measured placement receipt"))?;
                let chosen = &receipt.feasible[receipt.selected];
                let candidate = self.candidates.feasible.iter().find(|a| a.sites == chosen.sites)
                    .ok_or_else(|| error("selected placement is outside the original alternatives"))?;
                self.bind(circuit.into_owned(), candidate, profile, Binding::Resolved)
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
