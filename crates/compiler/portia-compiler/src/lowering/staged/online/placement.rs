//! Bind operator selection before measuring candidate sites. A provisional assignment can fit
//! its mounted precursors; only a resolved assignment can prepare the final executable.
use super::{OnlineLayout, RapidSemantics, StageBankArithmetic};
use crate::cartridge_compile::gpu_fit::{EvidenceFold, EvidenceRole, FitEvidence, FitSelection};
use crate::ir::{placement::{error, CompilePlacement}, regalloc::{RegisterAllocationPlan, allocate_neural_registers}, Circuit};
use crate::wire::{fitting::CompilationMode, placement::{OrganRole, PlacementAlternative, PlacementCohort, PlacementCohorts, PlacementMeasurementPlan, PlacementMeasurements, PlacementProbe, PlacementProfileReceipt}};
use crate::V2CompilerError;
use portia_core::{CartridgeBank, LoopSiteCoord, MountPolicy, RecurrentLoopTopology};
use sha2::{Digest, Sha256};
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
        let (circuit, profile) = physical_supplied_placement(authored, &self.evidence, Some(measured), self.widened_slots)?;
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

    /// Unlike a verified raw stage transaction, a supplied summary does not record the
    /// producer's bank arithmetic. Prove it was unaffected before using any of its scores.
    pub fn first_unproven_supplied_probe(
        &self, measurements: &PlacementMeasurements,
    ) -> Result<Option<&str>, V2CompilerError> {
        first_unproven_supplied_probe(
            self.authored, &self.layout.evidence, self.layout.widened_slots, &self.candidates, measurements,
        )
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

/// Validate source-supplied studies on standalone fits and older frozen full-placement
/// packages. Verified detached raw transactions use the measured OnlinePlacement path.
pub(crate) fn physical_supplied_placement<'a>(
    authored: &'a Circuit, evidence: &FitEvidence, measured: Option<&PlacementMeasurements>, capacity: usize,
) -> Result<(Cow<'a, Circuit>, Option<PlacementProfileReceipt>), V2CompilerError> {
    let Some(measured) = measured else { return authored.physical_for_compile(None) };
    let omitted = BTreeSet::new();
    let candidates = authored.scoped_placement_requests(measured.topology, capacity, None, &omitted)?;
    if let Some(rule) = first_unproven_supplied_probe(authored, evidence, capacity, &candidates, measured)? {
        return Err(error(format!("{rule}: supplied placement lacks a physical single-rounding witness; recapture this evidence")));
    }
    authored.physical_for_compile(Some(CompilePlacement::Registered { source: measured, candidates, omitted }))
}

fn first_unproven_supplied_probe<'a>(
    authored: &Circuit, evidence: &FitEvidence, capacity: usize, candidates: &'a PlacementMeasurementPlan, measurements: &PlacementMeasurements,
) -> Result<Option<&'a str>, V2CompilerError> {
    let observed: BTreeSet<_> = measurements.observations.iter().map(|o| &o.probe).collect();
    let mut checked = BTreeSet::new();
    let mut requested_by_rule = BTreeMap::new();
    let mut shared = None;
    for alternative in &candidates.feasible {
        let needed: BTreeSet<_> = alternative.probes.iter().flatten().filter_map(|&index| {
            let probe = &candidates.probes[index];
            (!probe.predecessor_groups.is_empty() && observed.contains(probe) && checked.insert(index))
                .then_some(probe)
        }).collect();
        if needed.is_empty() { continue; }
        // Group ordinals (and coalescence) belong to the candidate that registered
        // this probe, not the layout's provisional first placement.
        let circuit = authored.bind_sites(&alternative.sites)?.into_physical()?;
        let allocation = allocate_neural_registers(&circuit, capacity)?;
        for probe in needed {
            let installed: BTreeSet<_> = probe.predecessor_groups.iter().filter_map(|&id| {
                let group = &allocation.coalesced_groups[id];
                match group.mount_policy {
                    MountPolicy::DynamicBank(bank) if group.rel_slot_lo < group.rel_slot_hi
                        && bank != CartridgeBank::Base => Some(bank),
                    _ => None,
                }
            }).collect();
            if installed.is_empty() { continue; }
            let requested = match &measurements.source.cohorts {
                PlacementCohorts::Shared(cohort) => shared.get_or_insert_with(|| {
                    shared_requested_banks(evidence, &allocation, candidates, cohort)
                }).as_ref().and_then(|all| all.get(probe.rule.as_str())),
                PlacementCohorts::PerRule { rule_cohorts } => {
                    requested_by_rule.entry(probe.rule.as_str()).or_insert_with(|| {
                        let cohort = rule_cohorts.get(&probe.rule)?;
                        let (corpus, banks) = source_corpus(evidence, &allocation, probe, cohort)?;
                        (corpus_digest(&corpus)? == cohort.worlds_sha256).then_some(banks)
                    }).as_ref()
                }
            };
            if !proven_single_bank(&installed, requested) {
                return Ok(Some(probe.rule.as_str()));
            }
        }
    }
    Ok(None)
}

fn shared_requested_banks<'a>(
    evidence: &FitEvidence, allocation: &RegisterAllocationPlan, candidates: &'a PlacementMeasurementPlan, cohort: &PlacementCohort,
) -> Option<BTreeMap<&'a str, BTreeSet<CartridgeBank>>> {
    let mut folds = BTreeMap::new();
    let mut shared_corpus = BTreeMap::<String, BTreeSet<String>>::new();
    let mut requested = BTreeMap::new();
    for probe in &candidates.probes {
        if requested.contains_key(probe.rule.as_str()) { continue; }
        let (corpus, banks) = source_corpus(evidence, allocation, probe, cohort)?;
        for (world, (fold, cursors)) in corpus {
            folds.insert(world.clone(), fold);
            shared_corpus.entry(world).or_default().extend(cursors);
        }
        requested.insert(probe.rule.as_str(), banks);
    }
    // Historical online studies used a union-of-cursors digest across enrolled rules.
    (corpus_digest(&(folds, shared_corpus))? == cohort.worlds_sha256).then_some(requested)
}

type PlacementCorpus = BTreeMap<String, (EvidenceFold, BTreeSet<String>)>;

fn corpus_digest(corpus: &impl serde::Serialize) -> Option<String> {
    let mut hash = Sha256::new();
    serde_json::to_writer(&mut hash, corpus).ok()?;
    Some(format!("{:x}", hash.finalize()))
}

fn source_corpus(
    evidence: &FitEvidence, allocation: &RegisterAllocationPlan, probe: &PlacementProbe, cohort: &PlacementCohort,
) -> Option<(PlacementCorpus, BTreeSet<CartridgeBank>)> {
    use EvidenceRole::{Negative, Positive};
    let histories = &evidence.physical_histories;
    let wires = &allocation.allocated_wires;
    let wire = wires.iter().find(|w| w.label == probe.rule)?;
    let name = if evidence.stages.contains_key(&probe.rule) { probe.rule.as_str() } else {
        let short = wire.wire.leaf_name().unwrap_or(&probe.rule);
        if wires.iter().filter(|w| w.wire.leaf_name() == Some(short)).count() > 1 { return None; }
        short
    };
    let mut worlds = BTreeMap::new();
    for (fold, ids) in [(EvidenceFold::Fit, &cohort.fit_worlds), (EvidenceFold::Guard, &cohort.guard_worlds)] {
        for id in ids {
            if worlds.insert(id.as_str(), (fold, BTreeSet::new())).is_some() { return None; }
        }
    }
    if cohort.fit_worlds.is_empty() || cohort.guard_worlds.is_empty() { return None; }
    let mut corpus = PlacementCorpus::new();
    let mut banks = BTreeSet::new();
    let mut add = |index, label: Option<&crate::cartridge_compile::gpu_fit::EvidenceRow>| {
        let history: &crate::lowering::CaptureHistory = histories.tapes.get(index)?;
        if label.is_some_and(|row| (&row.world_id, &row.pack, row.fold, row.role)
            != (&history.world_id, &history.pack, history.fold, history.role)) { return None; }
        if let Some((fold, roles)) = worlds.get_mut(history.world_id.as_str()) {
            if *fold != history.fold { return None; }
            if history.role == Positive || (history.role == Negative && probe.role == OrganRole::Readability) {
                histories.verify_source_history(history).ok()?;
                roles.insert(history.role);
                corpus.entry(history.world_id.clone()).or_insert_with(|| (*fold, BTreeSet::new()))
                    .1.insert(history.cursor_sha256().ok()?);
                banks.extend(history.spans.iter().map(|span| span.requested_bank));
            }
        }
        Some(())
    };
    if let Some(labels) = evidence.stages.get(name) {
        let rows = histories.rows.get(name)?;
        if labels.len() != rows.len() { return None; }
        for (index, label) in rows.iter().zip(labels) {
            if let Some(index) = index { add(*index, Some(label))?; }
        }
    } else {
        for &index in histories.native_cursors.get(&probe.rule)? { add(index, None)?; }
    }
    let required_roles = if probe.role == OrganRole::Readability { 2 } else { 1 };
    worlds.values().all(|(_, roles)| roles.len() == required_roles).then_some((corpus, banks))
}

fn proven_single_bank(installed: &BTreeSet<CartridgeBank>, requested: Option<&BTreeSet<CartridgeBank>>) -> bool {
    installed.is_empty() || requested.is_some_and(|banks| !banks.is_empty() &&
        StageBankArithmetic::for_effective_banks(banks.iter().map(|b| {
            if installed.contains(b) { *b } else { CartridgeBank::Base }
        })).is_none())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supplied_summary_only_proves_unaffected_arithmetic_on_a_bound_single_bank_corpus() {
        let read = CartridgeBank::ModePayload(portia_core::Mode::Read);
        let think = CartridgeBank::ThinkingStance;
        assert!(proven_single_bank(&BTreeSet::new(), None));
        assert!(!proven_single_bank(&[read].into(), None));
        assert!(proven_single_bank(&[read].into(), Some(&[read].into())));
        assert!(proven_single_bank(&[read].into(), Some(&[CartridgeBank::Base, think].into())));
        assert!(!proven_single_bank(&[read].into(), Some(&[CartridgeBank::Base, read].into())));
        assert!(!proven_single_bank(&[read, think].into(), Some(&[read, think].into())));
    }

    #[test]
    fn capture_supplied_placement_checks_its_actual_predecessor_and_bound_cursors() -> anyhow::Result<()> {
        use crate::ir::{HostSpan, Locus, Organ, StageBand, StagePlacement, WireLeaf};
        use crate::lowering::{CaptureBankSpan, CaptureHistory};
        use crate::numerics::sod::ChordalAngleRad;
        use crate::wire::placement::{PhysicalPlacementMeasurement, PlacementMeasurementSource, PlacementObservation};
        use portia_core::{LayerHookPoint, LayerIndex, VisitStepIndex};

        let bank = CartridgeBank::ThinkingStance;
        let topo = RecurrentLoopTopology::feed_forward(3);
        let wire = |name| WireLeaf::new(Locus::new().into(), Organ::ResidualRotation {
            layer: LayerIndex::new(0), target_dir: vec![1.], angle: ChordalAngleRad::new(0.2),
        }).with_name(name);
        let receiver = Circuit::wire(wire("reader").with_placement(StagePlacement::ProfileGuided {
            role: OrganRole::Readability,
            constraint: StageBand::new(topo, VisitStepIndex::new(1), VisitStepIndex::new(2)).map_err(anyhow::Error::msg)?,
        }));
        let authored = |span| Circuit::wire(wire("producer")).mounted_on(span) >> receiver.clone();
        let mut evidence = FitEvidence::default();
        for (fold, world_id) in [(EvidenceFold::Fit, "fit"), (EvidenceFold::Guard, "guard")] {
            for role in [EvidenceRole::Positive, EvidenceRole::Negative] {
                evidence.physical_histories.tapes.push(CaptureHistory {
                    fold, role, world_id: world_id.into(), pack: "cohort".into(), intervention: None,
                    spans: vec![CaptureBankSpan { requested_bank: bank, bank: CartridgeBank::Base, token_ids: vec![1] }],
                });
            }
        }
        let tapes = &mut evidence.physical_histories;
        tapes.native_cursors.insert("reader".into(), (0..tapes.tapes.len()).collect());
        let dynamic = authored(HostSpan::dynamic_bank(bank));
        let plan = dynamic.placement_measurement_requests(topo, 4, None)?;
        assert_eq!(plan.probes.len(), 2);
        let mut cohort = PlacementCohort {
            registration_sha256: "a".repeat(64), worlds_sha256: "f".repeat(64),
            fit_worlds: vec!["fit".into()], guard_worlds: vec!["guard".into()],
        };
        let summarize = |plan: &PlacementMeasurementPlan, cohort: PlacementCohort| PlacementMeasurements {
            source: PlacementMeasurementSource {
                checkpoint_revision: "study".into(), hook: LayerHookPoint::ResidPost,
                cohorts: PlacementCohorts::PerRule { rule_cohorts: [("reader".into(), cohort)].into() },
            },
            topology: topo, guarded_readability: true,
            observations: plan.probes.iter().map(|probe| PlacementObservation {
                probe: probe.clone(), upstream_executable_sha256: Some("b".repeat(64)),
                measurement: PhysicalPlacementMeasurement::DegenerateReadability,
            }).collect(),
        };
        let check = |evidence: &FitEvidence, cohort| {
            first_unproven_supplied_probe(&dynamic, evidence, 4, &plan, &summarize(&plan, cohort))
        };
        assert_eq!(check(&evidence, cohort.clone())?, Some("reader"), "world names alone are not proof");
        let allocation = allocate_neural_registers(&dynamic.bind_sites(&plan.feasible[0].sites)?.into_physical()?, 4)?;
        let bind = |evidence: &FitEvidence, cohort: &mut PlacementCohort| {
            let (corpus, _) = source_corpus(evidence, &allocation, &plan.probes[0], cohort).unwrap();
            cohort.worlds_sha256 = corpus_digest(&corpus).unwrap();
        };
        bind(&evidence, &mut cohort);
        assert_eq!(check(&evidence, cohort.clone())?, None, "stock source tapes project to one installed bank");
        evidence.physical_histories.tapes[3].spans[0].requested_bank = CartridgeBank::Base;
        assert_eq!(check(&evidence, cohort.clone())?, Some("reader"), "changed cursors must not inherit their earlier proof");
        bind(&evidence, &mut cohort);
        assert_eq!(check(&evidence, cohort.clone())?, Some("reader"), "a bound but switched bank still needs the raw witness");

        let static_ = authored(HostSpan::new(MountPolicy::PermanentStatic));
        let plan = static_.placement_measurement_requests(topo, 4, None)?;
        let study = summarize(&plan, cohort);
        assert_eq!(first_unproven_supplied_probe(&static_, &FitEvidence::default(), 4, &plan, &study)?, None);
        Ok(())
    }

}
