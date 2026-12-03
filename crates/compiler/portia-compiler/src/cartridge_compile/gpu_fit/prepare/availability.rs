//! Derive the inhabited subgraph from signed capture rows before collecting or fitting it.
use super::*;
use super::super::operations::semantic::sensors::SensorPairs;
use crate::ir::{regalloc::RegisterAllocationPlan, Circuit};

impl FitEvidence {
    /// Associate a verified omission with its whole physical receiver group. This also
    /// applies to direct fits whose activation rows have no online replay tapes.
    pub(super) fn sql_readout_omissions(
        &self,
        allocation: &RegisterAllocationPlan,
    ) -> Result<BTreeMap<usize, FitOmission>> {
        let mut omitted = BTreeMap::new();
        for wire in &allocation.allocated_wires {
            if let Some(reason) = self.measured_sql_readout(wire)?.and_then(MeasuredSqlReadout::omission) {
                // Coalesced leaves share one physical omission. Retain the missing
                // competitor diagnosis even when a sibling also has a zero axis.
                let group_reason = omitted.entry(wire.coalesce_group_id).or_insert(reason);
                if reason == FitOmission::NoFitCompetitor {
                    *group_reason = reason;
                }
            }
        }
        Ok(omitted)
    }

    pub fn uninhabited_groups(
        &self,
        program: &FitProgram,
        circuit: &Circuit,
        allocation: &RegisterAllocationPlan,
        mode: CompilationMode,
        selection: &FitSelection,
    ) -> Result<BTreeMap<usize, FitOmission>> {
        self.uninhabited_groups_with_semantics(program, circuit, allocation, mode, selection, RapidSemantics::ScopedLeaf)
    }

    pub(crate) fn uninhabited_groups_with_semantics(
        &self,
        program: &FitProgram,
        circuit: &Circuit,
        allocation: &RegisterAllocationPlan,
        mode: CompilationMode,
        selection: &FitSelection,
        rapid_semantics: RapidSemantics,
    ) -> Result<BTreeMap<usize, FitOmission>> {
        self.require_sealed_dml_support(allocation, mode)?;
        let sensors = SensorPairs::resolve(program, self, allocation)?;
        self.uninhabited_groups_with_sensors(program, circuit, allocation, mode, selection, rapid_semantics, &sensors)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::cartridge_compile::gpu_fit) fn uninhabited_groups_with_sensors(
        &self,
        program: &FitProgram,
        circuit: &Circuit,
        allocation: &RegisterAllocationPlan,
        mode: CompilationMode,
        selection: &FitSelection,
        rapid_semantics: RapidSemantics,
        sensors: &SensorPairs,
    ) -> Result<BTreeMap<usize, FitOmission>> {
        let required_inventory=program.required_inventory(allocation);
        let mut unavailable = self.sql_readout_omissions(allocation)?;
        if mode == CompilationMode::WindTunnelRapid && rapid_semantics == RapidSemantics::ScopedLeaf {
            for wire in &allocation.allocated_wires {
                if let Some(reason) = self.dml_support_omission(wire)? {
                    unavailable.insert(wire.coalesce_group_id, reason);
                }
            }
        }
        let producers = super::selection::physical_producers(allocation, program)?;
        ensure!(selection.is_empty() || mode == CompilationMode::WindTunnelRapid, "operator stage selection is Rapid-only");
        // A requested real operand conflict is decidable before touching measurement files.
        if !selection.is_empty() {
            let excluded = if selection.enable.is_empty() {
                FitSelection::ids(&selection.disable, allocation)?
            } else {
                let requested = selection.retained_with_semantics(allocation, &producers, &BTreeMap::new(), rapid_semantics)?;
                (0..producers.len()).filter(|id| !requested.contains(id)).collect()
            };
            for (group, reason) in &mut unavailable {
                if excluded.contains(group) && *reason == FitOmission::NoFitCompetitor {
                    *reason = FitOmission::OperatorDisabled;
                }
            }
        }
        let mut measured = BTreeSet::new();

        for wire in &allocation.allocated_wires {
            if sensors.uninhabited(&wire.label, &self.physical_histories.tapes) {
                unavailable.entry(wire.coalesce_group_id).or_insert(FitOmission::MissingMeasurements);
            }
            if matches!(wire.wire.organ(),crate::ir::Organ::MarginAssist{..}) {
                let readout=self.measured_sql_readout(wire)?;
                let registered=self.physical_histories.native_cursors.contains_key(&wire.label) || readout.is_some() || self.receiver_rails.contains_key(&wire.label);
                if registered && (!self.receiver_rails.contains_key(&wire.label) || readout.is_none_or(|r| r.contrast().is_none())) {
                    unavailable.entry(wire.coalesce_group_id).or_insert(FitOmission::MissingMeasurements);
                }
            }
        }
        for kernel in program.kernels.iter().filter(|k| !k.receivers.is_empty()) {
            let op = super::super::operations::resolve_receivers(
                kernel,
                allocation,
                self,
                &required_inventory,
            )?;
            let (disposition, _) = super::super::operations::stage(&op, allocation, self, mode)?;
            for target in &op.receivers {
                let wire = allocation
                    .allocated_wires
                    .iter()
                    .find(|w| {
                        w.label == target.leaf()
                            || w.wire.leaf_name.as_deref() == Some(target.leaf())
                    })
                    .context("numerical receiver has no allocation")?;
                if !matches!(target, FitReceiver::Transport { .. }) {
                    measured.insert(wire.label.as_str());
                }
                if let FitDisposition::Omitted { reason } = disposition {
                    unavailable.entry(wire.coalesce_group_id).or_insert(reason);
                }
            }
        }
        for stage in circuit.capture_plan()?.stages {
            for &id in &stage.receiver_groups {
                for &index in &allocation.coalesced_groups[id].member_wire_indices {
                    let wire = &allocation.allocated_wires[index];
                    if measured.contains(wire.label.as_str()) {
                        continue;
                    }
                    let local = wire.wire.leaf_name.as_deref().unwrap_or(&wire.label);
                    let name = if self.stages.contains_key(&wire.label) {
                        wire.label.as_str()
                    } else {
                        local
                    };
                    if matches!(wire.wire.organ(), crate::ir::Organ::PhaseCarrier{..}) && !self.phase_carriers.contains_key(name) {
                        unavailable.entry(id).or_insert(FitOmission::MissingMeasurements);
                    }
                    let labels = self.stages.get(name).map(Vec::as_slice).unwrap_or_default();
                    let tapes = self.physical_histories.rows.get(name);
                    if let Some(tapes) = tapes {
                        ensure!(
                            labels.len() == tapes.len(),
                            "{name}: registered tape and row counts disagree"
                        );
                    }
                    let mut selectors = FitSelectors::default();
                    for (i, row) in self.fit_rows(name, labels)? {
                        if let Some(tapes) = tapes {
                            let Some(index) = tapes[i] else {
                                continue;
                            };
                            let tape = self
                                .physical_histories
                                .tapes
                                .get(index)
                                .context("registered tape index exceeds capture")?;
                            ensure!(
                                tape.world_id == row.world_id
                                    && tape.pack == row.pack
                                    && tape.fold == row.fold
                                    && tape.role == row.role,
                                "{name}: source tape disagrees with the signed observation"
                            );
                        }
                        super::selectors(&mut selectors, row.fold, row.role).push(row.row);
                    }
                    if let Some(reason) = self.payload_guard_omission(wire, &selectors)? {
                        unavailable.entry(id).or_insert(reason);
                    }
                    if let Some(reason) = super::insufficient(&selectors, mode) {
                        unavailable.entry(id).or_insert(reason);
                    }
                }
                if !unavailable.contains_key(&id)
                    && !stage.has_registered_inputs(allocation, self, id)?
                {
                    unavailable.insert(id, FitOmission::MissingMeasurements);
                }
            }
        }
        let retained = selection.retained_with_semantics(allocation, &producers, &unavailable, rapid_semantics)?;
        if !selection.is_empty() {
            for id in 0..producers.len() {
                if !retained.contains(&id) {
                    unavailable.entry(id).or_insert(FitOmission::OperatorDisabled);
                }
            }
        }
        loop {
            let before = unavailable.len();
            for (id, required) in producers.iter().enumerate() {
                if required.keys().any(|p| unavailable.contains_key(p)) {
                    unavailable.entry(id).or_insert(FitOmission::UpstreamUnavailable);
                }
            }
            if unavailable.len() == before {break;}
        }
        sensors.validate_retained(allocation, &unavailable, &self.physical_histories)?;
        ensure!(
            mode == CompilationMode::WindTunnelRapid || unavailable.is_empty(),
            "sealed compilation is missing registered inputs for physical groups {unavailable:?}"
        );
        if !unavailable.is_empty() && unavailable.len() == allocation.coalesced_groups.len() {
            let omissions: BTreeMap<_, _> = allocation.allocated_wires.iter()
                .map(|wire| (&wire.label, unavailable[&wire.coalesce_group_id]))
                .collect();
            bail!("no valid retained physical receivers: {omissions:?}");
        }
        Ok(unavailable)
    }
}
