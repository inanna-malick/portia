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
    ) -> Result<BTreeMap<usize, FitOmission>> {
        let required_inventory=program.required_inventory(allocation);
        let sensors = super::super::operations::semantic::sensors::SensorPairs::resolve(program, self, allocation)?;
        let mut unavailable = BTreeMap::new();
        let mut links = Vec::new();
        let mut measured = BTreeSet::new();
        let mut requirements = BTreeMap::<String, BTreeSet<usize>>::new();
        let mut group_by_key = BTreeMap::new();
        for wire in &allocation.allocated_wires {
            group_by_key.insert(wire.label.as_str(), wire.coalesce_group_id);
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
            requirements
                .entry(wire.label.clone())
                .or_default()
                .insert(wire.coalesce_group_id);
            if let Some(local) = &wire.wire.leaf_name {
                requirements
                    .entry(local.clone())
                    .or_default()
                    .insert(wire.coalesce_group_id);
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
            let mut groups = BTreeSet::new();
            for target in &op.receivers {
                let wire = allocation
                    .allocated_wires
                    .iter()
                    .find(|w| {
                        w.label == target.leaf()
                            || w.wire.leaf_name.as_deref() == Some(target.leaf())
                    })
                    .context("numerical receiver has no allocation")?;
                groups.insert(wire.coalesce_group_id);
                if !matches!(target, FitReceiver::Transport { .. }) {
                    measured.insert(wire.label.as_str());
                }
                if let FitDisposition::Omitted { reason } = disposition {
                    unavailable.entry(wire.coalesce_group_id).or_insert(reason);
                }
            }
            requirements.insert(op.key.clone(), groups.clone());
            links.push(groups);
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
        let mut dependencies = Vec::new();
        for op in &program.kernels {
            for dependency in &op.depends_on {
                let upstream = requirements
                    .get(dependency)
                    .with_context(|| format!("unknown fit dependency {dependency:?}"))?;
                let users = requirements
                    .get(&op.key)
                    .context("analytical dependency has no physical consumer")?;
                dependencies.push((upstream, users));
            }
        }
        // Multi-receiver operations are atomic. A missing endpoint can invalidate a
        // different stage, which in turn may invalidate its causal descendants.
        loop {
            let before = unavailable.len();
            for groups in &links {
                if groups.iter().any(|id| unavailable.contains_key(id)) {
                    for &id in groups {
                        unavailable
                            .entry(id)
                            .or_insert(FitOmission::UpstreamUnavailable);
                    }
                }
            }
            for &(upstream, users) in &dependencies {
                if upstream.iter().any(|id| unavailable.contains_key(id)) {
                    for id in users {
                        unavailable
                            .entry(*id)
                            .or_insert(FitOmission::UpstreamUnavailable);
                    }
                }
            }
            for group in &allocation.coalesced_groups {
                let missing = group
                    .predecessor_groups
                    .iter()
                    .any(|p| unavailable.contains_key(p))
                    || group.inhibited_by.iter().any(|i| {
                        group_by_key
                            .get(i.label.as_str())
                            .is_some_and(|id| unavailable.contains_key(id))
                    });
                if missing {
                    unavailable
                        .entry(group.group_id)
                        .or_insert(FitOmission::UpstreamUnavailable);
                }
            }
            if before == unavailable.len() {
                break;
            }
        }
        ensure!(
            mode == CompilationMode::WindTunnelRapid || unavailable.is_empty(),
            "sealed compilation is missing registered inputs for physical groups {unavailable:?}"
        );
        Ok(unavailable)
    }
}
