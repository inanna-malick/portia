//! Joint precursor readback for the key and query sides of a physical relational bridge.
use super::{CaptureHistory, ForwardOperand, OnlineLayout, StageForwardHook, StageForwardRequest};
use crate::cartridge_compile::gpu_fit::{
    EvidenceRole, EvidenceRow, FitKernel, FitReceiver, PhysicalFitHistories, PlannedKernel,
};
use crate::ir::{
    lowered_plan::SidecarRowMatrices, regalloc::RegisterAllocationPlan, CaptureStageSpec, SidecarBindingReceipt,
};
use crate::lowering::StageEvidenceArchive;
use anyhow::{ensure, Context, Result};
use portia_core::{CartridgeBank, MountPolicy};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path};

/// Plan atomic fit batches on the retained allocation. Both ends of a registered
/// relational fit must observe the identical installed precursor before either is fitted.
pub fn atomic_stage_batches(
    layout: &OnlineLayout,
    stages: &[CaptureStageSpec],
    retained: &BTreeSet<usize>,
) -> Result<Vec<Vec<usize>>> {
    let probes = layout.program.kernels.iter().map(|op| {
        RelationalProbe::resolve(op, &layout.allocation, &layout.evidence.physical_histories, Some(retained))
    });
    order_batches(stages, retained, probes)
}

fn order_batches(
    stages: &[CaptureStageSpec],
    retained: &BTreeSet<usize>,
    probes: impl IntoIterator<Item = Result<Option<RelationalProbe>>>,
) -> Result<Vec<Vec<usize>>> {
    let mut by_index = BTreeMap::new();
    let mut group_stage = BTreeMap::new();
    let mut components = Vec::new();
    for stage in stages {
        ensure!(
            by_index.insert(stage.stage_index, stage).is_none()
                && !stage.receiver_groups.is_empty(),
            "duplicate or empty physical capture stage {}",
            stage.stage_index
        );
        for group in &stage.receiver_groups {
            ensure!(
                group_stage.insert(*group, stage.stage_index).is_none(),
                "physical group {group} is assigned to two capture stages"
            );
        }
        components.push(BTreeSet::from([stage.stage_index]));
    }
    ensure!(
        group_stage.keys().eq(retained),
        "physical stage partition differs from admitted receiver groups"
    );

    for probe in probes {
        let Some(probe) = probe? else { continue };
        if probe.groups.is_disjoint(retained) {
            continue;
        }
        ensure!(
            probe.groups.is_subset(retained),
            "incomplete physical relational endpoint pair"
        );
        let peers: BTreeSet<_> = probe
            .groups
            .iter()
            .map(|group| group_stage[group])
            .collect();
        ensure!(
            peers
                .iter()
                .all(|stage| by_index[stage].predecessor_groups == probe.predecessors),
            "relational stages have causally different physical ancestors"
        );
        let mut joined = peers.clone();
        components.retain(|part| {
            if peers.is_disjoint(part) {
                true
            } else {
                joined.extend(part);
                false
            }
        });
        components.push(joined);
    }
    components.sort_by_key(|part| part.first().copied());
    let mut installed = BTreeSet::new();
    let mut batches = Vec::new();
    while !components.is_empty() {
        let next = components
            .iter()
            .position(|batch| {
                batch
                    .iter()
                    .all(|s| by_index[s].predecessor_groups.is_subset(&installed))
            })
            .context("joint physical receiver graph has a cycle or a missing predecessor")?;
        let batch = components.remove(next);
        for stage in &batch {
            installed.extend(&by_index[stage].receiver_groups);
        }
        batches.push(batch.into_iter().collect());
    }
    Ok(batches)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RelationalObservation {
    pub executable_sha256: Option<String>,
    pub mounted_groups: BTreeSet<usize>,
    pub request_sha256: String,
    pub installed_substrate_sha256: String,
    pub sidecar: SidecarBindingReceipt,
    pub histories: Vec<CaptureHistory>,
    pub inputs: Vec<ForwardOperand>,
}

pub struct RelationalProbe {
    pub groups: BTreeSet<usize>,
    pub predecessors: BTreeSet<usize>,
    pub histories: Vec<CaptureHistory>,
    pub inputs: Vec<ForwardOperand>,
}

impl RelationalProbe {
    pub fn resolve(
        op: &PlannedKernel,
        allocation: &RegisterAllocationPlan,
        source: &PhysicalFitHistories,
        retained: Option<&BTreeSet<usize>>,
    ) -> Result<Option<Self>> {
        let FitKernel::NopeRelationalBridge {
            gqa_layer, rank, ..
        } = &op.kernel
        else {
            return Ok(None);
        };
        let Some(edges) = source.relational.get(&op.key) else {
            return Ok(None);
        };
        ensure!(
            !edges.is_empty()
                && *rank > 0
                && op.layer.get().checked_add(1) == Some(gqa_layer.get()),
            "{}: invalid relational host or empty registration",
            op.key
        );
        let mut groups = BTreeSet::new();
        let mut key_banks = BTreeSet::new();
        let mut query_banks = BTreeSet::new();
        let mut predecessor = None;
        for r in &op.receivers {
            let mut matches = allocation
                .allocated_wires
                .iter()
                .filter(|w| w.label == r.leaf() || w.wire.leaf_name.as_deref() == Some(r.leaf()));
            let w = matches
                .next()
                .context("missing physical relational endpoint")?;
            ensure!(
                matches.next().is_none() && w.host_mlp_layer == op.layer.get(),
                "{}: ambiguous or displaced relational endpoint",
                op.key
            );
            let MountPolicy::DynamicBank(bank) = w.span.mount else {
                anyhow::bail!("{}: measured endpoint needs a named capture phase", op.key)
            };
            match r {
                FitReceiver::Key { .. } => key_banks.insert(bank),
                FitReceiver::Query { .. } => query_banks.insert(bank),
                _ => anyhow::bail!("unexpected relational receiver"),
            };
            groups.insert(w.coalesce_group_id);
            if retained.is_none_or(|active| active.contains(&w.coalesce_group_id)) {
                let mut p = allocation.coalesced_groups[w.coalesce_group_id].fit_predecessors();
                if let Some(active) = retained { p.retain(|id| active.contains(id)); }
                ensure!(predecessor.as_ref().is_none_or(|prev| prev == &p),
                    "{}: relational endpoints require different upstream executables", op.key);
                predecessor = Some(p);
            }
        }
        if retained.is_some_and(|active| groups.is_disjoint(active)) { return Ok(None); }
        ensure!(retained.is_none_or(|active| groups.is_subset(active)), "incomplete physical relational endpoint pair");
        let key_bank = only_bank(&key_banks)?;
        let query_bank = only_bank(&query_banks)?;
        let mut histories = Vec::<CaptureHistory>::new();
        let mut lookup = BTreeMap::new();
        let mut columns = BTreeMap::<&str, Vec<usize>>::new();
        for e in edges {
            let anchor = source
                .tapes
                .get(e.key)
                .context("unregistered relational key")?;
            ensure!(
                !e.table.is_empty()
                    && !e.column.is_empty()
                    && !e.decoys.is_empty()
                    && e.decoys.iter().copied().collect::<BTreeSet<_>>().len() == e.decoys.len()
                    && !e.decoys.contains(&e.key),
                "relational declaration has no matched unique decoys"
            );
            let query = source
                .tapes
                .get(e.query)
                .context("missing registered physical query")?;
            let tokens = |h: &CaptureHistory| {
                h.spans
                    .iter()
                    .flat_map(|s| s.token_ids.iter().map(move |id| (s.requested_bank, *id)))
                    .collect::<Vec<_>>()
            };
            let full = tokens(query);
            for i in [
                e.key,
                e.key_off,
                e.query_off,
                e.background,
                e.key_background,
            ]
            .into_iter()
            .chain(e.decoys.iter().copied())
            {
                let h = source
                    .tapes
                    .get(i)
                    .context("missing relational control cursor")?;
                let prefix = tokens(h);
                ensure!(prefix.len()<full.len() && full.starts_with(&prefix),"{}: relational controls are outside the registered matching query's token/bank ancestry",op.key);
            }
            let key_control = source
                .tapes
                .get(e.key_background)
                .context("no key-side background")?;
            ensure!(
                key_control.role == EvidenceRole::Background
                    && key_control.fold == anchor.fold
                    && key_control.world_id == anchor.world_id
                    && key_control.pack == anchor.pack
                    && key_control
                        .spans
                        .last()
                        .is_some_and(|s| s.requested_bank == key_bank),
                "invalid key-side relational background"
            );
            let mut add = |role: EvidenceRole,
                           bank: Option<CartridgeBank>,
                           index: usize,
                           names: &[&'static str]|
             -> Result<()> {
                let h = source
                    .tapes
                    .get(index)
                    .context("relational cursor outside registered tapes")?;
                ensure!(
                    h.role == role
                        && h.world_id == anchor.world_id
                        && h.pack == anchor.pack
                        && h.fold == anchor.fold
                        && !h.spans.is_empty()
                        && bank
                            .is_none_or(|b| h.spans.last().is_some_and(|s| s.requested_bank == b)),
                    "{}: relational cursor crosses worlds, phases or roles",
                    op.key
                );
                source.verify_source_history(h)?;
                let id = *lookup.entry(index).or_insert_with(|| {
                    let n = histories.len();
                    histories.push(h.clone());
                    n
                });
                for &name in names {
                    columns.entry(name).or_default().push(id);
                }
                Ok(())
            };
            add(
                EvidenceRole::Positive,
                Some(key_bank),
                e.key,
                &["ddl_positive", "ddl_residuals"],
            )?;
            add(
                EvidenceRole::Positive,
                Some(query_bank),
                e.query,
                &["query_positive", "query_residuals"],
            )?;
            for &d in &e.decoys {
                add(
                    EvidenceRole::Negative,
                    Some(key_bank),
                    d,
                    &["decoys", "decoy_residuals"],
                )?;
            }
            add(
                EvidenceRole::Negative,
                Some(key_bank),
                e.key_off,
                &["ddl_off"],
            )?;
            add(
                EvidenceRole::Negative,
                Some(query_bank),
                e.query_off,
                &["query_off"],
            )?;
            add(
                EvidenceRole::Background,
                None,
                e.background,
                &["background"],
            )?;
        }
        let inputs = columns
            .into_iter()
            .map(|(role, history_indices)| {
                let (layer, hook) = match role {
                    "ddl_residuals" | "query_residuals" | "decoy_residuals" => {
                        (*gqa_layer, StageForwardHook::ResidPre)
                    }
                    _ => (op.layer, StageForwardHook::PreMlpNormalized),
                };
                Ok(ForwardOperand {
                    tensor: op
                        .inputs
                        .get(role)
                        .context("missing authored relational tensor name")?
                        .clone(),
                    layer,
                    hook,
                    history_indices,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            inputs
                .iter()
                .map(|i| &i.tensor)
                .collect::<BTreeSet<_>>()
                .len()
                == inputs.len(),
            "duplicate relational output tensor"
        );
        Ok(Some(Self {
            groups,
            predecessors: predecessor.context("no relational endpoint")?,
            inputs,
            histories,
        }))
    }

    /// Verify that static CSR partitions and every fold/role selector name exactly the registered pairs.
    pub fn check_registration(
        &self,
        op: &PlannedKernel,
        evidence: &crate::cartridge_compile::gpu_fit::FitEvidence,
        source_dir: &Path,
    ) -> Result<()> {
        use sha2::{Digest, Sha256};
        let edges = evidence
            .physical_histories
            .relational
            .get(&op.key)
            .context("missing typed edge registration")?;
        let mut expected = vec![0i64];
        let mut labels_by_role = BTreeMap::new();
        for (i, e) in edges.iter().enumerate() {
            let n = expected
                .last()
                .copied()
                .unwrap()
                .checked_add(i64::try_from(e.decoys.len())?)
                .context("too many joined control rows")?;
            expected.push(n);
            for (role, index) in [
                (EvidenceRole::Positive, e.key),
                (EvidenceRole::Negative, e.key_off),
                (EvidenceRole::Background, e.key_background),
            ] {
                labels_by_role.insert(
                    (role, i),
                    EvidenceRow::from_history(i, &evidence.physical_histories.tapes[index]),
                );
            }
        }
        let declared = evidence
            .stages
            .get(&op.key)
            .context("missing registered relational fold selectors")?;
        ensure!(
            declared.len() == labels_by_role.len()
                && declared
                    .iter()
                    .all(|v| labels_by_role.remove(&(v.role, v.row)).as_ref() == Some(v)),
            "{}: relational supervision crosses its row, role or physical world",
            op.key
        );
        let file = evidence
            .operands
            .as_ref()
            .context("registered relational operands have no CSR binding")?;
        let raw = std::fs::read(source_dir.join(&file.path))?;
        ensure!(
            format!("{:x}", Sha256::digest(&raw)) == file.sha256,
            "registered relational offsets archive changed"
        );
        let name = op
            .inputs
            .get("decoy_offsets")
            .context("no relational offsets port")?;
        let archive = safetensors::SafeTensors::deserialize(&raw)?;
        let offsets = archive.tensor(name)?;
        ensure!(
            offsets.dtype() == safetensors::Dtype::I64
                && offsets.shape() == [expected.len()]
                && offsets
                    .data()
                    .chunks_exact(8)
                    .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
                    .eq(expected),
            "{}: CSR offsets joined a decoy to another registered identifier",
            op.key
        );
        Ok(())
    }

    pub fn select(&self, request: &mut StageForwardRequest<'_>) -> Result<()> {
        ensure!(
            request.mount.has_groups(&self.predecessors),
            "joint forward requires the exact physical predecessors"
        );
        request.logit_contrasts.clear();
        request.placement.verify(&request.mount, &self.histories)?;
        request.histories.clone_from(&self.histories);
        request.inputs.clone_from(&self.inputs);
        Ok(())
    }

    pub fn read(
        &self,
        op: &PlannedKernel,
        archive: &StageEvidenceArchive,
        dir: &Path,
        source_sha: &str,
        allocation: &RegisterAllocationPlan,
    ) -> Result<SidecarRowMatrices> {
        let mut observations = archive
            .stages
            .iter()
            .filter_map(|s| s.predecessor.relational.get(&op.key));
        let receipt = observations
            .next()
            .context("missing jointly installed physical relational observation")?;
        ensure!(
            observations.next().is_none(),
            "duplicate physical relational observation"
        );
        let banks = self
            .predecessors
            .iter()
            .filter_map(|&g| match allocation.coalesced_groups[g].mount_policy {
                MountPolicy::DynamicBank(b) => Some(b),
                _ => None,
            })
            .collect();
        ensure!(
            receipt.mounted_groups == self.predecessors
                && receipt.installed_substrate_sha256 == source_sha
                && receipt.inputs == self.inputs
                && receipt.histories.len() == self.histories.len()
                && self
                    .histories
                    .iter()
                    .zip(&receipt.histories)
                    .all(|(a, b)| a.same_requested_cursor(b))
                && portia_core::provenance::is_valid_sha256_hex(&receipt.request_sha256),
            "relational readback crosses physical substrate, hook, cursor or submount"
        );
        for h in &receipt.histories {
            h.verify_effective_banks(&banks)?;
        }
        for g in &self.groups {
            let p = &archive
                .stages
                .iter()
                .find(|s| s.receiver_groups.contains(g))
                .context("missing relational peer stage")?
                .predecessor;
            ensure!(
                p.executable_sha256 == receipt.executable_sha256
                    && self.predecessors.is_empty() == p.executable_sha256.is_none(),
                "relational readback disagrees with realized peer precursor"
            );
        }
        let binding = &receipt.sidecar;
        let rel = Path::new(&binding.sidecar_rel_path);
        ensure!(
            rel.components().all(|c| matches!(c, Component::Normal(_))),
            "invalid relational archive path"
        );
        let path = dir.join(rel).canonicalize()?;
        ensure!(
            path.starts_with(dir.canonicalize()?),
            "relational archive escaped capture directory"
        );
        let request_dir = path
            .parent()
            .context("relational observation has no request directory")?;
        let open = |name: &str| -> Result<Vec<u8>> {
            let p = request_dir.join(name).canonicalize()?;
            ensure!(
                p.starts_with(request_dir),
                "relational observation file escaped capture directory"
            );
            Ok(std::fs::read(p)?)
        };
        let request_bytes = open("request.json")?;
        use sha2::{Digest, Sha256};
        ensure!(
            format!("{:x}", Sha256::digest(&request_bytes)) == receipt.request_sha256,
            "physical joint request digest changed"
        );
        #[derive(Deserialize)]
        struct Issued {
            schema_version: String,
            plan_sha256: String,
            checkpoint_config_sha256: String,
            allocation_sha256: String,
            installed_substrate_sha256: super::mount::StageSha256,
            stage_index: usize,
            pass: super::StagePass,
            mount: super::StageMount<crate::wire::WireCartridgeManifestJson>,
            placement: super::StagePlacement<portia_arch::wire::deployment::BankRoutingPlan>,
            inputs: Vec<ForwardOperand>,
            histories: Vec<CaptureHistory>,
        }
        let req: Issued = serde_json::from_slice(&request_bytes)?;
        let rsp: super::StageForwardResponse = serde_json::from_slice(&open("response.json")?)?;
        req.mount.verify_projection(allocation)?;
        req.placement.verify(&req.mount, &req.histories)?;
        ensure!(
            req.schema_version == "portia-stage-forward-v2"
                && req.plan_sha256 == archive.plan_sha256
                && req.allocation_sha256 == archive.allocation_sha256
                && req.checkpoint_config_sha256 == archive.checkpoint_config_sha256
                && req.pass == super::StagePass::Predecessors
                && req.histories == self.histories
                && req.inputs == self.inputs
                && req.mount.executable_sha256() == receipt.executable_sha256.as_deref()
                && req.mount.has_groups(&self.predecessors)
                && req.installed_substrate_sha256.as_str() == source_sha
                && request_dir
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| s.starts_with(&format!("joint-{}-", req.stage_index))),
            "joined capture selection changed at replay"
        );
        let performed = super::observations::observed_request_sha256(request_dir, &request_bytes)?;
        ensure!(
            rsp.schema_version == "portia-stage-forward-result-v2"
                && rsp.request_sha256 == performed
                && rsp.histories == receipt.histories
                && super::observations::observed_mount_matches(
                    request_dir, &request_bytes, &req.mount, req.installed_substrate_sha256.as_str(), &rsp,
                )?
                && rsp.sidecar.sha256 == binding.raw_safetensors_sha256
                && rsp.sidecar.path.as_path()
                    == Path::new(path.file_name().context("no joined tensor name")?),
            "joint observed response or physical tensor archive was substituted"
        );
        super::StageBankArithmetic::verify(super::StageBankArithmetic::for_projection(&req.mount, &req.histories), rsp.bank_arithmetic)?;
        let (_, tensors) = crate::ir::bind_and_verify_activation_sidecar(
            &path,
            Some(&binding.raw_safetensors_sha256),
            Some(&binding.logical_capture_sha256),
        )?;
        ensure!(
            tensors.len() == self.inputs.len()
                && self.inputs.iter().all(|i| tensors
                    .get(&i.tensor)
                    .is_some_and(|r| r.len() == i.history_indices.len())),
            "relational capture does not match declared hook dimensions"
        );
        Ok(tensors)
    }
}

fn only_bank(banks: &BTreeSet<CartridgeBank>) -> Result<CartridgeBank> {
    ensure!(
        banks.len() == 1,
        "relational channels must name one physical bank per side"
    );
    Ok(*banks.first().unwrap())
}

/// Inspect the immutable worker transaction which supplied one archived receiver or joint pass.
#[allow(clippy::too_many_arguments)]
pub(in crate::lowering::staged) fn archived_forward_files(
    directory: &Path,
    archive: &StageEvidenceArchive,
    stage_index: usize,
    pass: super::StagePass,
    executable: Option<&str>,
    substrate: &super::SubstrateMount,
    joint: Option<&RelationalObservation>,
    ordinary: Option<&super::super::ArchivedStagePass>,
) -> Result<Vec<std::path::PathBuf>> {
    use super::observations::{observed_request_sha256, IssuedForward};
    use sha2::{Digest, Sha256};
    let mut files = vec!["request.json".into(), "response.json".into()];
    let checked = |name: &Path| -> Result<std::path::PathBuf> {
        ensure!(name.components().count() == 1 && matches!(name.components().next(), Some(Component::Normal(_))),
            "invalid detached forward member {}", name.display());
        let file = directory.join(name).canonicalize()?;
        ensure!(file.starts_with(directory) && file.is_file(), "detached forward member escapes {}", directory.display());
        Ok(file)
    };
    let raw = std::fs::read(checked(Path::new("request.json"))?)?;
    let issued: IssuedForward = serde_json::from_slice(&raw)?;
    let response: super::StageForwardResponse =
        serde_json::from_slice(&std::fs::read(checked(Path::new("response.json"))?)?)?;
    let has_cache = directory.join("observation.json").try_exists()?;
    ensure!(directory.join("observed-request.json").try_exists()? == has_cache,
        "detached forward is missing its original cache transaction");
    if has_cache {
        for name in ["observation.json", "observed-request.json"] {
            checked(Path::new(name))?;
            files.push(name.into());
        }
    }
    let actual_request = observed_request_sha256(directory, &raw)?;
    ensure!(issued.schema_version == "portia-stage-forward-v2"
        && issued.plan_sha256.as_str() == archive.plan_sha256
        && issued.allocation_sha256.as_str() == archive.allocation_sha256
        && issued.checkpoint_config_sha256.as_str() == archive.checkpoint_config_sha256
        && issued.checkpoint.compatibility.checkpoint_config_sha256() == archive.checkpoint_config_sha256
        && issued.installed_substrate_sha256.as_str() == substrate.sha256()
        && issued.stage_index == stage_index && issued.pass == pass
        && issued.mount.executable_sha256() == executable
        && response.schema_version == "portia-stage-forward-result-v2"
        && response.request_sha256 == actual_request
        && super::observations::observed_mount_matches(directory, &raw, &issued.mount, substrate.sha256(), &response)?
        && issued.histories.len() == response.histories.len()
        && issued.histories.iter().zip(&response.histories).all(|(a,b)| a.same_requested_cursor(b)),
        "detached forward disagrees with its registered stage, substrate, mount or measured histories");
    issued.mount.verify_realization()?;
    if let Some(acquisition) = &issued.acquisition {
        ensure!(acquisition.substrate_sha256() == substrate.sha256(), "detached acquisition belongs to another checkpoint");
        for row in &issued.histories { acquisition.verify_history(row)?; }
    } else {
        for row in &issued.histories { row.verify_effective_banks(&BTreeSet::new())?; }
    }
    issued.placement.verify(&issued.mount, &issued.histories)?;
    if let Some(manifest) = issued.mount.manifest() {
        ensure!(Some(manifest.physical_executable_sha256()?.as_str()) == executable,
            "detached stage mount has different coefficients");
    }
    let banks = super::super::replay::installed_banks(issued.mount.manifest());
    for row in &response.histories { row.verify_effective_banks(&banks)?; }
    super::StageBankArithmetic::verify(super::StageBankArithmetic::for_projection(&issued.mount, &issued.histories), response.bank_arithmetic)?;
    if let Some(joint) = joint {
        ensure!(format!("{:x}", Sha256::digest(&raw)) == joint.request_sha256
            && joint.installed_substrate_sha256 == substrate.sha256()
            && joint.inputs == issued.inputs && joint.histories == response.histories
            && issued.mount.has_groups(&joint.mounted_groups)
            && Some(response.sidecar.path.as_path()) == Path::new(&joint.sidecar.sidecar_rel_path).file_name().map(Path::new)
            && response.sidecar.sha256 == joint.sidecar.raw_safetensors_sha256,
            "detached joint certificate disagrees with its original physical observation");
    }
    let tensor = checked(&response.sidecar.path)?;
    ensure!(joint.is_some() != ordinary.is_some(), "detached forward needs one calibrated owner");
    if let Some(arm) = ordinary {
        verify_archived_receivers(
            directory.parent().context("detached forward needs an archive root")?,
            &tensor, archive, arm, &issued, &response,
        )?;
    } else {
        let mut bytes = std::fs::File::open(tensor)?;
        let mut hash = Sha256::new();
        std::io::copy(&mut bytes, &mut hash)?;
        ensure!(format!("{:x}", hash.finalize()) == response.sidecar.sha256, "detached raw stage tensor changed");
    }
    files.push(response.sidecar.path);
    Ok(files)
}

fn verify_archived_receivers(
    root: &Path,
    tensor: &Path,
    archive: &StageEvidenceArchive,
    arm: &super::super::ArchivedStagePass,
    issued: &super::observations::IssuedForward,
    response: &super::StageForwardResponse,
) -> Result<()> {
    use crate::ir::bind_and_verify_activation_sidecar;
    use crate::solvers::swiglu::polarity::CursorPolarity;

    let calibrated = super::super::archive::detached_file(root, Path::new(&arm.sidecar.sidecar_rel_path))?;
    let (_, captured) = bind_and_verify_activation_sidecar(tensor, Some(&response.sidecar.sha256), None)?;
    let (_, recorded) = bind_and_verify_activation_sidecar(
        &calibrated,
        Some(&arm.sidecar.raw_safetensors_sha256),
        Some(&arm.sidecar.logical_capture_sha256),
    )?;
    let margin_leaves: BTreeSet<_> = arm.observed_margins.keys().chain(arm.payload_margins.keys()).collect();
    ensure!(
        arm.inputs.len() == issued.inputs.len()
            && margin_leaves.into_iter().eq(arm.margin_receivers.keys())
            && captured.len() == issued.inputs.len() + issued.logit_contrasts.len(),
        "detached archive and physical forward have different receiver or margin operands"
    );
    for (i, (input, saved)) in issued.inputs.iter().zip(&arm.inputs).enumerate() {
        let rows = captured.get(&input.tensor).context("absent physical receiver matrix")?;
        let saved_rows = recorded.get(&saved.tensor).context("absent calibrated receiver matrix")?;
        ensure!(
            input.tensor == format!("receiver.{i}") && input.tensor == saved.tensor
                && saved.site == Some((input.layer, input.hook))
                && rows.len() == saved_rows.len()
                && rows.len() == input.history_indices.len()
                && rows.len() == saved.history_indices.len()
                && (saved.polarities.is_empty() || saved.polarities.len() == rows.len()),
            "detached receiver {i} differs from its measured matrix, order, or row count"
        );
        for (row, (&local, &global)) in input.history_indices.iter().zip(&saved.history_indices).enumerate() {
            let measured = &rows[row];
            let saved_row = &saved_rows[row];
            ensure!(measured.iter().map(|v| v.to_bits()).eq(saved_row.iter().map(|v| v.to_bits())),
                "detached receiver {i} row {row} differs from its measured values");
            let observed = response.histories.get(local).context("absent physical receiver history")?;
            ensure!(archive.histories.get(global) == Some(observed),
                "detached receiver {i} row {row} differs from its measured cursor");
            if let Some(polarity) = saved.polarities.get(row) {
                let expected = match observed.role {
                    EvidenceRole::Positive => CursorPolarity::PlusOne,
                    EvidenceRole::Negative => CursorPolarity::MinusOne,
                    EvidenceRole::Background => CursorPolarity::ZeroNeutral,
                };
                ensure!(*polarity == expected, "detached receiver {i} row {row} has different polarity");
            }
        }
    }
    let mut contrasts: BTreeMap<_, _> = issued.logit_contrasts.iter().map(|op| (op.tensor.as_str(), op)).collect();
    ensure!(contrasts.len() == issued.logit_contrasts.len(), "duplicate issued logit contrast tensor");
    let mut verify = |leaf, name: String, expected: &super::margin::NativeContrast, ordinals: Option<&[usize]>| -> Result<()> {
        let op = contrasts.remove(name.as_str()).context("absent or duplicated physical logit contrast")?;
        let pivot = issued.inputs.get(arm.margin_receivers[&leaf]).context("absent logit pivot receiver")?;
        let same_histories = match ordinals {
            Some(rows) => {
                !rows.is_empty() && rows.windows(2).all(|pair| pair[0] < pair[1])
                    && rows.len() == op.history_indices.len()
                    && rows.iter().zip(&op.history_indices)
                        .all(|(&ordinal, index)| pivot.history_indices.get(ordinal) == Some(index))
            }
            None => pivot.history_indices == op.history_indices,
        };
        let column = captured.get(&name).context("absent physical logit column")?;
        let calibrated = recorded.get(&name).context("absent calibrated logit row")?;
        ensure!(
            expected == &op.contrast
                && pivot.hook == StageForwardHook::PreMlpNormalized
                && same_histories
                && column.len() == op.history_indices.len()
                && matches!(calibrated.as_slice(), [values] if values.len() == column.len()
                    && values.iter().zip(column).all(|(x, row)|
                        matches!(row.as_slice(), [actual] if actual.to_bits() == x.to_bits()))),
            "detached margin {leaf} differs from its measured contrast or ordered logit column"
        );
        Ok(())
    };
    for (&leaf, expected) in &arm.observed_margins {
        verify(leaf, super::margin::NativeMarginTrace::tensor_name(leaf), expected, None)?;
    }
    for (&leaf, readouts) in &arm.payload_margins {
        ensure!(!readouts.is_empty(), "detached payload receiver omitted its token pairs");
        for readout in readouts {
            ensure!(issued.acquisition.as_ref().map(super::AcquisitionMount::identity_sha256).as_ref() == Some(&readout.acquisition_sha256),
                "detached payload readout carries a different original acquisition mount");
            let pivot = issued.inputs.get(arm.margin_receivers[&leaf]).context("missing detached payload pivot")?;
            ensure!(readout.ordinals.len() == readout.source_cursor_sha256.len(), "detached payload source tape count differs");
            for (&ordinal, source_sha) in readout.ordinals.iter().zip(&readout.source_cursor_sha256) {
                let history = pivot.history_indices.get(ordinal).and_then(|&i| issued.histories.get(i))
                    .context("detached payload source tape index exceeds the issued forward")?;
                ensure!(history.cursor_sha256()? == *source_sha, "detached payload comparison substituted its original tape");
            }
            verify(leaf, readout.tensor_name(leaf),
                &super::margin::NativeContrast::token_pair(readout.pair), Some(&readout.ordinals))?;
        }
    }
    ensure!(contrasts.is_empty(), "detached archive omitted issued logit contrasts");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stage(id: usize, receiver: usize, predecessors: &[usize]) -> CaptureStageSpec {
        CaptureStageSpec {
            stage_index: id,
            receiver_groups: [receiver].into(),
            predecessor_groups: predecessors.iter().copied().collect(),
            mount: MountPolicy::PermanentStatic,
            upstream_mounted_layers: Default::default(),
            triggers: Default::default(),
            key_spans: Default::default(),
            benign_contrasts: Default::default(),
        }
    }

    fn relation(groups: &[usize], predecessors: &[usize]) -> Result<Option<RelationalProbe>> {
        Ok(Some(RelationalProbe {
            groups: groups.iter().copied().collect(),
            predecessors: predecessors.iter().copied().collect(),
            inputs: Vec::new(),
            histories: Vec::new(),
        }))
    }

    #[test]
    fn joined_receiver_batches_wait_for_their_precursor_and_commit_before_their_descendant() {
        // Stage ordinals are original labels; the sparse retained scope is unordered.
        let stages = [
            stage(1, 6, &[3, 4, 5]),
            stage(2, 3, &[8]),
            stage(4, 8, &[]),
            stage(7, 4, &[8]),
            stage(9, 5, &[8]),
        ];
        let retained = [3, 4, 5, 6, 8].into();
        let joins = [
            relation(&[3, 4], &[8]),
            relation(&[4, 5], &[8]),
            relation(&[40, 41], &[]),
        ];
        assert_eq!(
            order_batches(&stages, &retained, joins).unwrap(),
            [vec![4], vec![2, 7, 9], vec![1]]
        );
    }

    #[test]
    fn joined_receiver_batches_reject_crossed_precursors_partial_endpoints_and_invalid_partitions()
    {
        let stages = [stage(0, 2, &[]), stage(1, 4, &[2])];
        let retained = [2, 4].into();
        assert!(order_batches(&stages, &retained, [relation(&[2, 4], &[])]).is_err());
        assert!(order_batches(&stages, &retained, [relation(&[4, 7], &[2])]).is_err());
        for malformed in [
            [stage(0, 2, &[4]), stage(1, 4, &[2])],
            [stage(0, 2, &[99]), stage(1, 4, &[])],
            [stage(0, 2, &[]), stage(0, 4, &[])],
            [stage(0, 2, &[]), stage(1, 2, &[])],
        ] {
            assert!(order_batches(&malformed, &retained, []).is_err());
        }
    }
}
