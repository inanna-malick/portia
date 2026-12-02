//! Measure the joined operands of a compiler-scheduled relational batch against its common precursor.
use super::*;
use sha2::{Digest, Sha256};
use portia_compiler::lowering::online::relational::{RelationalObservation, RelationalProbe};

pub(super) fn observe(
    run: &Run<'_>,
    worker: &mut StageWorker,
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
        let Some(mut probe) = RelationalProbe::resolve(
            op,
            &run.layout.allocation,
            &run.layout.evidence.physical_histories,
        )?
        else {
            continue;
        };
        if let Some(retained) = &archive.retained_groups {
            probe.retain_ancestors(retained);
        }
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
            run.substrate,
            &run.layout.allocation,
            peer,
            original,
            StagePass::Predecessors,
            mount,
            &run.layout.evidence,
            run.layout.bank_routing.as_ref().into(),
        )?;
        probe.select(&mut request)?;
        let (response, digest) = run.invoke(worker, &mut request, &dir)?;
        let (mut binding, _) = request.verify_observation(&response, &digest, &dir)?;
        binding.sidecar_rel_path = format!("{name}/{}", binding.sidecar_rel_path);
        // The local issuance belongs to this plan. A cache receipt separately proves the
        // original worker transaction measured exactly this projected relation.
        let issued = format!("{:x}", Sha256::digest(std::fs::read(dir.join("request.json"))?));
        let observation = RelationalObservation {
            executable_sha256: request.mount.executable_sha256().map(str::to_owned),
            mounted_groups: probe.predecessors.clone(),
            request_sha256: issued,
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
