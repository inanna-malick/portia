//! Advance one physical allocation through installed ancestors, fitted receivers and deployed replay.
use super::{
    project_stage_manifest, replay, CaptureRegistry, StageCaptureRequest, StageInterferenceReport,
    StagePass, StageReplay,
};
use crate::error::V2CompilerError;
use crate::ir::{
    regalloc::RegisterAllocationPlan, CaptureStageSpec, Circuit, PlacementProfileReceipt,
};
use crate::wire::{fitting::CompilationMode, WireCartridgeManifestJson};
use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

fn invalid(message: impl Into<String>) -> V2CompilerError {
    V2CompilerError::WireIntegrity(message.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{regalloc::allocate_neural_registers, Locus, Organ};
    use crate::numerics::sod::ChordalAngleRad;
    use portia_core::LayerIndex;

    #[derive(Default)]
    struct ProbeDriver(Vec<(&'static str, usize)>);

    impl StageDriver for ProbeDriver {
        type Error = V2CompilerError;

        fn capture(&mut self, request: &StageCaptureRequest<'_>, _: Option<&WireCartridgeManifestJson>, _: Option<&CaptureRegistry>) -> Result<StageObservation, Self::Error> {
            self.0.push(("capture", request.stage.stage_index));
            Err(invalid("bad driver readback"))
        }

        fn retain(&mut self, _: &CaptureStageSpec, _: StagePass, _: StageObservation) -> Result<(), Self::Error> {
            unreachable!("the deliberate invalid capture cannot reach retention")
        }

        fn baseline(&self, _: &CaptureStageSpec) -> Result<Cow<'_, CaptureRegistry>, Self::Error> {
            unreachable!("placement does not request deployed replay")
        }

        fn fit(&mut self, _: &[usize], _: &BTreeSet<usize>, _: Option<&WireCartridgeManifestJson>) -> Result<WireCartridgeManifestJson, Self::Error> {
            unreachable!("the deliberate invalid capture cannot reach fitting")
        }
    }

    #[test]
    fn placement_checks_reader_before_mounting_it_and_does_not_demote_integrity_errors() {
        let wire = |name: &str, layer| Locus::new().drives(Organ::ResidualRotation {
            layer: LayerIndex::new(layer), target_dir: vec![1.], angle: ChordalAngleRad::new(0.1),
        }).named(name);
        for reader_layer in [0, 1] {
            let circuit = wire("reader", reader_layer).then(wire("actuator", 2));
            let allocation = allocate_neural_registers(&circuit, 2).unwrap();
            let groups = BTreeSet::from([0, 1]);
            let traversal = StageTraversal::new(&circuit, &allocation, groups.clone(),
                WireCartridgeManifestJson::default(), None, StageResident::Stock).unwrap();
            let mut driver = ProbeDriver::default();
            let result = traversal.visit_placement(&mut driver, &groups, |driver, capture, mount| {
                assert!(mount.is_none(), "the sensor cannot serve as a precursor before its probe");
                driver.0.push(("probe", capture.stage.stage_index));
                Ok(reader_layer == 1)
            });
            if reader_layer == 0 {
                assert!(!result.unwrap());
                assert_eq!(driver.0, [("probe", 0)]);
            } else {
                assert!(result.unwrap_err().to_string().contains("bad driver readback"));
                assert_eq!(driver.0, [("probe", 0), ("capture", 0)]);
            }
        }
    }
}

/// Physical base for all causal and deployed projections in this session.
#[derive(Debug)]
pub enum StageResident {
    /// In-process geometry supplied by the caller, without file-checkpoint custody.
    Stock,
    Installed(Box<super::online::SubstrateMount>),
}

impl StageResident {
    pub fn installed(&self) -> Option<&super::online::SubstrateMount> {
        match self {
            Self::Stock => None,
            Self::Installed(source) => Some(source),
        }
    }
}

pub struct StageObservation {
    pub registry: CaptureRegistry,
    pub replay: StageReplay,
}

type FittedGroups = BTreeMap<usize, (usize, Arc<WireCartridgeManifestJson>)>;

/// The driver owns tensor acquisition, storage and solving. The compiler alone chooses
/// which groups to fit, the substrate on which to observe them and when to publish them.
pub trait StageDriver {
    type Error: From<V2CompilerError>;
    fn capture(
        &mut self,
        request: &StageCaptureRequest<'_>,
        projection: Option<&WireCartridgeManifestJson>,
        calibration: Option<&CaptureRegistry>,
    ) -> Result<StageObservation, Self::Error>;
    fn retain(
        &mut self,
        stage: &CaptureStageSpec,
        pass: StagePass,
        observation: StageObservation,
    ) -> Result<(), Self::Error>;
    fn baseline(&self, stage: &CaptureStageSpec) -> Result<Cow<'_, CaptureRegistry>, Self::Error>;
    fn fit(
        &mut self,
        batch: &[usize],
        groups: &BTreeSet<usize>,
        predecessor: Option<&WireCartridgeManifestJson>,
    ) -> Result<WireCartridgeManifestJson, Self::Error>;
}

/// The original allocation ordinals survive Rapid pruning and cross-bank atomic fits.
pub struct StageTraversal<'a> {
    resident: StageResident,
    allocation: &'a RegisterAllocationPlan,
    original: Vec<CaptureStageSpec>,
    stages: Vec<CaptureStageSpec>,
    retained: BTreeSet<usize>,
    batches: Vec<Vec<usize>>,
    initial: WireCartridgeManifestJson,
    placement: Option<&'a PlacementProfileReceipt>,
}

impl<'a> StageTraversal<'a> {
    pub fn for_online(
        layout: &'a super::online::OnlineLayout,
        mode: CompilationMode,
        resident: super::online::SubstrateMount,
        selection: &crate::cartridge_compile::gpu_fit::FitSelection,
    ) -> anyhow::Result<Self> {
        layout.ensure_bound()?;
        anyhow::ensure!(
            layout.evidence.installed_substrate_sha256.as_deref() == Some(resident.sha256()),
            "installed checkpoint differs from capture"
        );
        let missing = layout.evidence.uninhabited_groups(
            &layout.program,
            &layout.circuit,
            &layout.allocation,
            mode,
            selection,
        )?;
        anyhow::ensure!(
            mode == CompilationMode::WindTunnelRapid || missing.is_empty(),
            "release has uninhabited physical groups: {missing:?}"
        );
        let retained = (0..layout.allocation.coalesced_groups.len())
            .filter(|g| !missing.contains_key(g))
            .collect();
        let mut session = Self::new(
            &layout.circuit,
            &layout.allocation,
            retained,
            WireCartridgeManifestJson {
                base_intermediate_size: layout.base_intermediate_size,
                widened_slots: layout.widened_slots,
                checkpoint_compatibility: Some(layout.checkpoint.compatibility.clone()),
                ..Default::default()
            },
            layout.placement_profile.as_ref(),
            StageResident::Installed(Box::new(resident)),
        )?;
        session.batches = super::online::relational::atomic_stage_batches(
            layout,
            &session.stages,
            &session.retained,
        )?;
        Ok(session)
    }

    pub(crate) fn new(
        circuit: &Circuit,
        allocation: &'a RegisterAllocationPlan,
        retained: BTreeSet<usize>,
        mut initial: WireCartridgeManifestJson,
        placement: Option<&'a PlacementProfileReceipt>,
        resident: StageResident,
    ) -> Result<Self, V2CompilerError> {
        if retained.is_empty()
            || retained
                .iter()
                .any(|&id| id >= allocation.coalesced_groups.len())
        {
            return Err(invalid("no valid retained physical receivers"));
        }
        initial.placement_profile = placement.cloned();
        let original = circuit.capture_plan()?.stages;
        let stages = circuit.capture_plan_for_groups(Some(&retained))?.stages;
        let batches = stages.iter().map(|s| vec![s.stage_index]).collect();
        Ok(Self {
            resident,
            allocation,
            original,
            stages,
            retained,
            batches,
            initial,
            placement,
        })
    }

    pub fn resident(&self) -> &StageResident {
        &self.resident
    }

    pub fn raw_allocation_plan(&self) -> &RegisterAllocationPlan {
        self.allocation
    }

    pub fn original_stages(&self) -> &[CaptureStageSpec] {
        &self.original
    }
    pub fn stages(&self) -> &[CaptureStageSpec] {
        &self.stages
    }
    pub fn sparse_selection(&self) -> Option<&BTreeSet<usize>> {
        (self.retained.len() != self.allocation.coalesced_groups.len()).then_some(&self.retained)
    }

    fn capture<D: StageDriver>(
        &self,
        driver: &mut D,
        request: &StageCaptureRequest<'_>,
        mount: Option<&WireCartridgeManifestJson>,
        calibration: Option<&CaptureRegistry>,
    ) -> Result<StageObservation, D::Error> {
        let mut observed = driver.capture(request, mount, calibration)?;
        let digest = mount
            .map(WireCartridgeManifestJson::physical_executable_sha256)
            .transpose()?;
        observed.replay.verify(
            digest.as_deref(),
            &replay::installed_banks(mount),
            request.stage,
            &observed.registry,
            &self.stages,
            self.allocation,
        )?;
        Ok(observed)
    }

    fn predecessor_request<'s>(&'s self, stage: &'s CaptureStageSpec) -> StageCaptureRequest<'s> {
        StageCaptureRequest {
            resident: &self.resident,
            pass: StagePass::Predecessors,
            stage,
            allocation: self.allocation,
            mounted_groups: &stage.predecessor_groups,
            replay_histories: None,
        }
    }

    /// Measure a batch at its candidate sites before any of its writes can become
    /// another probe's precursor. False rejects this alternative; errors abort the search.
    pub fn visit_placement<D: StageDriver>(
        &self,
        driver: &mut D,
        groups: &BTreeSet<usize>,
        observe: impl FnMut(
            &mut D,
            &StageCaptureRequest<'_>,
            Option<&WireCartridgeManifestJson>,
        ) -> Result<bool, D::Error>,
    ) -> Result<bool, D::Error> {
        if !groups.is_subset(&self.retained) {
            return Err(invalid("placement requested an omitted physical receiver").into());
        }
        let ancestors = self.stages.iter()
            .filter(|stage| !stage.receiver_groups.is_disjoint(groups))
            .flat_map(|stage| &stage.predecessor_groups)
            .copied()
            .collect();
        Ok(self.fit_groups(driver, &ancestors, groups, observe, |_, _| Ok(()))?.1)
    }

    fn fit_groups<D: StageDriver>(
        &self,
        driver: &mut D,
        groups: &BTreeSet<usize>,
        probes: &BTreeSet<usize>,
        mut observe: impl FnMut(
            &mut D,
            &StageCaptureRequest<'_>,
            Option<&WireCartridgeManifestJson>,
        ) -> Result<bool, D::Error>,
        mut record: impl FnMut(&CaptureStageSpec, &StageObservation) -> Result<(), V2CompilerError>,
    ) -> Result<(FittedGroups, bool), D::Error> {
        let by_index: BTreeMap<_, _> = self.stages.iter().map(|s| (s.stage_index, s)).collect();
        let mut fitted = BTreeMap::new();
        use portia_arch::wire::stage_replay::{CausalFitSchedule, PhysicalStageBatch};
        let batches = self
            .batches
            .iter()
            .map(|batch| {
                let first = batch
                    .first()
                    .and_then(|i| by_index.get(i))
                    .ok_or_else(|| invalid("unknown or empty stage batch"))?;
                let mut receivers = BTreeSet::new();
                for member in batch {
                    let stage = by_index
                        .get(member)
                        .ok_or_else(|| invalid("unknown physical receiver stage"))?;
                    if stage.predecessor_groups != first.predecessor_groups
                        || !receivers.is_disjoint(&stage.receiver_groups)
                    {
                        return Err(invalid(
                            "atomic fit overlaps groups or has different predecessors",
                        ));
                    }
                    receivers.extend(&stage.receiver_groups);
                }
                Ok(PhysicalStageBatch {
                    stages: batch,
                    predecessors: first.predecessor_groups.clone(),
                    receivers,
                })
            })
            .collect::<Result<Vec<_>, V2CompilerError>>()?;
        let mut needed = groups.clone();
        for batch in batches.iter().rev() {
            if !batch.receivers.is_disjoint(&needed) {
                needed.extend(&batch.predecessors);
            }
        }
        let mut viable = true;
        CausalFitSchedule::new(batches)?.execute(|batch_index, batch, predecessors, groups| {
            let fit = !groups.is_disjoint(&needed);
            let probe = !groups.is_disjoint(probes);
            if !viable || (!fit && !probe) {
                return Ok(());
            }
            let precursor = self.project(&fitted, predecessors)?;
            if probe {
                for i in batch {
                    let stage = by_index[i];
                    if !stage.receiver_groups.is_disjoint(probes)
                        && !observe(driver, &self.predecessor_request(stage), precursor.as_ref())?
                    {
                        viable = false;
                        return Ok(());
                    }
                }
            }
            if !fit {
                return Ok(());
            }
            let digest = precursor
                .as_ref()
                .map(WireCartridgeManifestJson::physical_executable_sha256)
                .transpose()?;
            for i in batch {
                let stage = by_index
                    .get(i)
                    .ok_or_else(|| invalid("unknown physical receiver stage"))?;
                if let Some(profile) = self.placement {
                    for &group in &stage.receiver_groups {
                        for &wire in &self.allocation.coalesced_groups[group].member_wire_indices {
                            profile
                                .verify_upstream(&profile.leaves[wire].rule, digest.as_deref())
                                .map_err(invalid)?;
                        }
                    }
                }
                let request = self.predecessor_request(stage);
                let observed = self.capture(driver, &request, precursor.as_ref(), None)?;
                record(stage, &observed)?;
                driver.retain(stage, request.pass, observed)?;
            }
            let output = driver.fit(batch, groups, precursor.as_ref())?;
            if (output.base_intermediate_size, output.widened_slots)
                != (
                    self.initial.base_intermediate_size,
                    self.initial.widened_slots,
                )
            {
                return Err(invalid("stage fit changed the allocated physical width").into());
            }
            let exact = project_stage_manifest(&output, self.allocation, groups)?
                .ok_or_else(|| invalid("empty physical batch"))?;
            if exact.physical_executable_sha256()? != output.physical_executable_sha256()? {
                return Err(invalid(
                    "fit returned a physical edit outside its registered stage batch",
                )
                .into());
            }
            let batch_manifest = Arc::new(output);
            for &group in groups {
                if fitted
                    .insert(group, (batch_index, Arc::clone(&batch_manifest)))
                    .is_some()
                {
                    return Err(invalid("a group was fitted twice").into());
                }
            }
            Ok::<_, D::Error>(())
        })?;
        Ok((fitted, viable))
    }

    pub fn execute<D: StageDriver>(
        &self,
        driver: &mut D,
    ) -> Result<(WireCartridgeManifestJson, StageInterferenceReport), D::Error> {
        let mut references = BTreeMap::new();
        let (fitted, _) = self.fit_groups(driver, &self.retained, &BTreeSet::new(), |_, _, _| Ok(true), |stage, observed| {
            let inputs = replay::receiver_inputs_digest(
                stage, self.allocation, &observed.registry, &observed.replay,
            )?;
            let calibration = observed.registry.calibration_operands();
            references.insert(stage.stage_index, (inputs, observed.replay.clone(), calibration));
            Ok(())
        })?;
        let candidate = self
            .project(&fitted, &self.retained)?
            .ok_or_else(|| invalid("empty staged executable"))?;
        if !fitted.keys().copied().eq(self.retained.iter().copied()) {
            return Err(invalid("stage fits differ from retained allocation").into());
        }
        let allocation_sha256 = self.allocation.physical_sha256()?;
        let mut checks = Vec::new();
        for stage in &self.stages {
            let (input_digest, source, calibration) = references
                .remove(&stage.stage_index)
                .ok_or_else(|| invalid("missing isolated capture"))?;
            let visible: BTreeSet<_> = source
                .deployed_groups(stage, self.allocation)
                .intersection(&self.retained)
                .copied()
                .collect();
            let bound = stage
                .receiver_groups
                .iter()
                .flat_map(|&id| &self.allocation.coalesced_groups[id].member_wire_indices)
                .map(|&wire| {
                    f64::from(
                        self.allocation.allocated_wires[wire]
                            .wire
                            .receiver_input_bound,
                    )
                })
                .fold(f64::INFINITY, f64::min);
            let observed = if visible != stage.predecessor_groups {
                let projected = self.project(&fitted, &visible)?;
                let request = StageCaptureRequest {
                    resident: &self.resident,
                    pass: StagePass::Deployed,
                    stage,
                    allocation: self.allocation,
                    mounted_groups: &visible,
                    replay_histories: Some(&source.histories),
                };
                Some(self.capture(driver, &request, projected.as_ref(), Some(&calibration))?)
            } else {
                None
            };
            let baseline = driver.baseline(stage)?;
            let physical = observed
                .as_ref()
                .map_or((&*baseline, &source), |s| (&s.registry, &s.replay));
            let measured = replay::compare(
                stage,
                (&baseline, &source),
                physical,
                bound,
                visible,
                (self.allocation, &allocation_sha256),
            )?;
            if measured.predecessor_inputs_sha256 != input_digest {
                return Err(invalid("isolated receiver inputs changed after fitting").into());
            }
            checks.push(measured);
            drop(baseline);
            if let Some(observed) = observed {
                driver.retain(stage, StagePass::Deployed, observed)?;
            }
        }
        let report = StageInterferenceReport {
            allocated_groups: self.allocation.coalesced_groups.len(),
            omitted_groups: (0..self.allocation.coalesced_groups.len())
                .filter(|g| !self.retained.contains(g))
                .collect(),
            allocation_sha256,
            executable_sha256: candidate.physical_executable_sha256()?,
            stages: checks,
        };
        report
            .verify(&report.executable_sha256, &report.allocation_sha256)
            .map_err(invalid)?;
        Ok((candidate, report))
    }

    fn project(
        &self,
        fitted: &FittedGroups,
        groups: &BTreeSet<usize>,
    ) -> Result<Option<WireCartridgeManifestJson>, V2CompilerError> {
        super::verify::project_registered_groups(&self.initial, self.allocation, groups, |id| {
            fitted.get(&id).map(|(batch, manifest)| (*batch, manifest.as_ref())).ok_or_else(|| {
                invalid(format!("physical precursor group {id} has not been fitted"))
            })
        })
    }
}
