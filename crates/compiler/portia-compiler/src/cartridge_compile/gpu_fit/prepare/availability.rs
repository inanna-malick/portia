//! Derive the inhabited subgraph from signed capture rows before collecting or fitting it.
use super::*;
use crate::ir::{regalloc::RegisterAllocationPlan, Circuit};

impl FitEvidence {
    pub fn uninhabited_groups(
        &self,
        program: &FitProgram,
        circuit: &Circuit,
        allocation: &RegisterAllocationPlan,
        mode: CompilationMode,
        selection: &FitSelection,
    ) -> Result<BTreeMap<usize, FitOmission>> {
        let required_inventory=program.required_inventory(allocation);
        let sensors = super::super::operations::semantic::sensors::SensorPairs::resolve(program, self, allocation)?;
        let mut unavailable = BTreeMap::new();
        let producers = super::selection::physical_producers(allocation, program)?;
        ensure!(selection.is_empty() || mode == CompilationMode::WindTunnelRapid, "operator stage selection is Rapid-only");
        // A requested real operand conflict is decidable before touching measurement files.
        if !selection.enable.is_empty() {
            selection.retained(allocation, &producers, &BTreeMap::new())?;
        }
        let mut measured = BTreeSet::new();

        for wire in &allocation.allocated_wires {
            if sensors.uninhabited(&wire.label, &self.physical_histories.tapes) {
                unavailable.insert(wire.coalesce_group_id, FitOmission::MissingMeasurements);
            }
            if self.measured_sql_readout(wire)?.is_some_and(|r| r.direction.is_none())
            {
                unavailable.insert(wire.coalesce_group_id, FitOmission::DegenerateReadout);
            }
            if matches!(wire.wire.organ(),crate::ir::Organ::MarginAssist{..}) {
                let readout=self.measured_sql_readout(wire)?;
                let registered=self.physical_histories.native_cursors.contains_key(&wire.label) || readout.is_some() || self.receiver_rails.contains_key(&wire.label);
                if registered && (!self.receiver_rails.contains_key(&wire.label) || !readout.is_some_and(|r|r.contrast.is_some() && r.direction.is_some())) {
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
                    for (i, row) in labels.iter().enumerate() {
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
        let retained = selection.retained(allocation, &producers, &unavailable)?;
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
        ensure!(
            mode == CompilationMode::WindTunnelRapid || unavailable.is_empty(),
            "sealed compilation is missing registered inputs for physical groups {unavailable:?}"
        );
        Ok(unavailable)
    }
}
