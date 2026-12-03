//! Acquire each allocated placement probe under its fitted causal predecessor.
use super::*;
use placement_probe::Registration;
use portia_compiler::wire::placement::PlacementObservation;
use std::collections::BTreeMap;

pub(super) fn acquire(
    session: &Session<'_>,
    worker: &mut StageWorker,
    layout: &OnlineLayout,
    pending: &OnlinePlacement<'_>,
    mode: CompilationMode,
    work: &Path,
) -> Result<Option<PlacementMeasurements>> {
    let candidates = pending.candidates();
    if candidates.probes.is_empty() {
        return Ok(None);
    }
    let registration = Registration::new(layout, candidates)?;
    let mut measured = BTreeMap::<usize, PlacementObservation>::new();
    for (index, alternative) in candidates.feasible.iter().enumerate() {
        let needed: Vec<_> = alternative.probes.iter().enumerate().filter_map(|(wire, &probe)| {
            probe.filter(|id| !measured.contains_key(id)).map(|id| (wire, id))
        }).collect();
        if needed.is_empty() {
            continue;
        }
        let candidate = pending.candidate(index)?.with_fit_knobs(&session.args.resolved_knobs)?;
        let groups = needed.iter().map(|(wire, _)| {
            candidate.allocation.allocated_wires[*wire].coalesce_group_id
        }).collect();
        let dir = work.join(format!("placement-candidate-{index}"));
        std::fs::create_dir(&dir)?;
        let traversal = StageTraversal::for_online(&candidate, mode, session.substrate.clone(), &session.selection)?;
        let mut driver = session.driver(&candidate, &traversal, &dir, worker)?;
        traversal.visit_placement(&mut driver, &groups, |driver, capture, manifest| {
            let run = &driver.run;
            let (mount, _installation) = run.mount(capture.mounted_groups, manifest, &dir, &driver.completed)?;
            let mut forward = run.request(capture.stage, capture.pass, mount)?;
            forward.deflation_bases = portia_compiler::lowering::DeflationBasis::resolve(run.input, &forward.histories)?;
            for &(wire, id) in &needed {
                if !capture.stage.receiver_groups.contains(&candidate.allocation.allocated_wires[wire].coalesce_group_id) {
                    continue;
                }
                let probe = &candidates.probes[id];
                ensure!(&probe.predecessor_groups == capture.mounted_groups, "placement probe and mounted causal projection differ");
                let request = registration.request(probe, &forward)?;
                let req = dir.join(format!("probe-{id}.json"));
                let rsp = dir.join(format!("probe-{id}-response.json"));
                write_json(&req, &request)?;
                let issued = std::fs::read(&req)?;
                let observation = observations::placement::acquire(
                    session.args.stage_observation_cache.as_deref(), &session.imported,
                    &session.geometry, work, &issued, &registration.source, || {
                        driver.worker.submit(Operation::PlacementProbe, &req, &rsp, &issued)?;
                        Ok(std::fs::read(&rsp)?)
                    },
                )?;
                ensure!(measured.insert(id, observation).is_none(), "placement probe executed twice");
            }
            Ok(())
        }).with_context(|| format!("measuring placement candidate {index} under its fitted predecessors"))?;
    }
    ensure!(measured.len() == candidates.probes.len(), "placement traversal omitted a registered probe");
    Ok(Some(PlacementMeasurements {
        source: registration.source,
        topology: pending.topology,
        observations: measured.into_values().collect(),
    }))
}
