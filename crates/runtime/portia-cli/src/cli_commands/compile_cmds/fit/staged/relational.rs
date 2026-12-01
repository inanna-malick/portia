//! Co-schedule physically coupled banks, then measure all joined operands against their common precursor.
use super::*;
use portia_compiler::lowering::online::relational::{RelationalObservation, RelationalProbe};

pub(super) fn batches(
    layout: &OnlineLayout,
    stages: &[CaptureStageSpec],
    retained: &BTreeSet<usize>,
) -> Result<Vec<Vec<usize>>> {
    let mut components: Vec<BTreeSet<usize>> = stages
        .iter()
        .map(|s| BTreeSet::from([s.stage_index]))
        .collect();
    let originals = stages
        .iter()
        .map(|s| (s.stage_index, s))
        .collect::<std::collections::BTreeMap<_, _>>();
    for k in &layout.program.kernels {
        let Some(probe) =
            RelationalProbe::resolve(k, &layout.allocation, &layout.evidence.physical_histories)?
        else {
            continue;
        };
        if probe.groups.is_disjoint(retained) {
            continue;
        }
        ensure!(
            probe.groups.is_subset(retained),
            "incomplete physical relational endpoint pair"
        );
        let peers: BTreeSet<_> = stages
            .iter()
            .filter(|s| !s.receiver_groups.is_disjoint(&probe.groups))
            .map(|s| s.stage_index)
            .collect();
        ensure!(
            !peers.is_empty()
                && peers
                    .iter()
                    .all(|i| originals[i].predecessor_groups == probe.predecessors),
            "relational stages have causally different physical ancestors"
        );
        let mut joined = peers.clone();
        components.retain(|part| {
            if !part.is_disjoint(&peers) {
                joined.extend(part);
                false
            } else {
                true
            }
        });
        components.push(joined);
    }
    components.sort_by_key(|p| p.first().copied());
    let mut ready = BTreeSet::new();
    let mut batches = Vec::new();
    while !components.is_empty() {
        let i = components
            .iter()
            .position(|c| {
                c.iter()
                    .all(|s| originals[s].predecessor_groups.is_subset(&ready))
            })
            .context("joint physical receiver graph has a cycle or a missing predecessor")?;
        let batch = components.remove(i);
        for s in &batch {
            ready.extend(&originals[s].receiver_groups);
        }
        batches.push(batch.into_iter().collect());
    }
    ensure!(
        &ready == retained,
        "physical stage partition differs from admitted receiver groups"
    );
    Ok(batches)
}

pub(super) fn observe(
    run: &Run<'_>,
    batch: &[usize],
    manifest: Option<&WireCartridgeManifestJson>,
    completed: &[FittedGroup],
    archive: &mut StageEvidenceArchive,
) -> Result<()> {
    let stages = run
        .stages
        .iter()
        .filter(|s| batch.contains(&s.stage_index))
        .collect::<Vec<_>>();
    let groups = stages
        .iter()
        .flat_map(|s| s.receiver_groups.iter().copied())
        .collect();
    for (ordinal, op) in run.layout.program.kernels.iter().enumerate() {
        let Some(probe) = RelationalProbe::resolve(
            op,
            &run.layout.allocation,
            &run.layout.evidence.physical_histories,
        )?
        else {
            continue;
        };
        if probe.groups.is_disjoint(&groups) {
            continue;
        }
        ensure!(
            probe.groups.is_subset(&groups),
            "physical relational fit would replace an unobserved peer"
        );
        let peer = stages
            .iter()
            .find(|s| !s.receiver_groups.is_disjoint(&probe.groups))
            .context("no physical peer stage")?;
        let original = run
            .original_stages
            .iter()
            .find(|s| s.stage_index == peer.stage_index)
            .context("missing original stage")?;
        let name = format!("joint-{}-{ordinal}", peer.stage_index);
        let dir = run.work.join(&name);
        std::fs::create_dir(&dir)?;
        let (mount, _installation) = run.mount(&probe.predecessors, manifest, &dir, completed)?;
        let mut request = StageForwardRequest::new(
            &run.layout.plan_sha256,
            &run.layout.checkpoint,
            &run.substrate,
            &run.layout.allocation,
            peer,
            original,
            StagePass::Predecessors,
            mount,
            &run.layout.evidence,
            run.layout.bank_routing.as_ref().into(),
        )?;
        probe.select(&mut request)?;
        let (response, digest) = run.invoke(&request, &dir)?;
        let (mut binding, _) = request.verify_observation(&response, &digest, &dir)?;
        binding.sidecar_rel_path = format!("{name}/{}", binding.sidecar_rel_path);
        let observation = RelationalObservation {
            executable_sha256: request.mount.executable_sha256().map(str::to_owned),
            mounted_groups: probe.predecessors.clone(),
            request_sha256: digest,
            installed_substrate_sha256: run.substrate.sha256().into(),
            sidecar: binding,
            histories: response.histories,
            inputs: request.inputs,
        };
        let first = archive
            .stages
            .iter_mut()
            .find(|s| s.receiver_groups == peer.receiver_groups)
            .context("joint fit precedes its native canonical capture")?;
        ensure!(
            first
                .predecessor
                .relational
                .insert(op.key.clone(), observation)
                .is_none(),
            "repeated relational certificate"
        );
        probe.read(
            op,
            archive,
            run.work,
            run.substrate.sha256(),
            &run.layout.allocation,
        )?;
    }
    Ok(())
}
