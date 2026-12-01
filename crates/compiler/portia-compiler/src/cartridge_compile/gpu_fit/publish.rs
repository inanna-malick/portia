//! Replay the exact lowering and independently execute the emitted coefficients in BF16.
mod native;
use super::prepare::digest;
use super::{FitKernel, FitResponse, PreparedFit};
use crate::wire::fitting::CompilationReceipt;
use crate::wire::{WireCartridgeHeader, WireCartridgeManifestJson, WireSlotEntryJson};
use anyhow::{bail, ensure, Context, Result};
use portia_core::{MountPolicy, WireBankKey};
use safetensors::{Dtype, SafeTensors};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::Write,
    path::{Component, Path},
};

pub fn write_json(path: &Path, value: &impl serde::Serialize) -> Result<()> {
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    serde_json::to_writer_pretty(tmp.as_file_mut(), value)?;
    tmp.write_all(b"\n")?;
    tmp.as_file().sync_all()?;
    tmp.persist(path)?;
    Ok(())
}

pub(super) fn rows(
    archive: &SafeTensors<'_>,
    key: &str,
    s: usize,
    h: usize,
) -> Result<Vec<Vec<f32>>> {
    let v = archive
        .tensor(key)
        .with_context(|| format!("missing fitted tensor {key}"))?;
    ensure!(
        v.shape() == [s, h] && s > 0 && h > 0,
        "{key}: expected [{s},{h}], got {:?}",
        v.shape()
    );
    let flat: Vec<f32> = match v.dtype() {
        Dtype::F32 => v
            .data()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        Dtype::BF16 => v
            .data()
            .chunks_exact(2)
            .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect(),
        _ => bail!(
            "{key}: unsupported fitted coefficient dtype {:?}",
            v.dtype()
        ),
    };
    ensure!(
        flat.iter().all(|v| v.is_finite()),
        "{key}: nonfinite fitted coefficient"
    );
    Ok(flat.chunks_exact(h).map(<[_]>::to_vec).collect())
}

pub(super) fn slot_entry(
    base: usize,
    (lo, hi): (usize, usize),
    gate: Vec<Vec<f32>>,
    up: Vec<Vec<f32>>,
    down: Vec<Vec<f32>>,
) -> Result<WireSlotEntryJson> {
    ensure!(
        hi > lo
            && down.len() == hi - lo
            && !down[0].is_empty()
            && down.iter().all(|r| r.len() == down[0].len()),
        "physical fit row shape differs from allocation"
    );
    let entry = WireSlotEntryJson {
        slot_lo: base.checked_add(lo).context("slot overflow")?,
        slot_hi: base.checked_add(hi).context("slot overflow")?,
        w_gate: gate,
        w_up: up,
        w_down: (0..down[0].len())
            .map(|i| down.iter().map(|r| r[i]).collect())
            .collect(),
        router_weights: None,
        router_biases: None,
        post_conv_calibrated: false,
        pass_scale: [1.; 3],
    };
    entry.verify_dimensions(down[0].len())?;
    Ok(entry)
}

pub(super) fn mount_entry(
    manifest: &mut WireCartridgeManifestJson,
    mount: MountPolicy,
    layer: portia_core::LayerIndex,
    entry: WireSlotEntryJson,
) {
    let bank = match mount {
        MountPolicy::PermanentStatic => &mut manifest.permanent_static,
        MountPolicy::DynamicBank(b) => manifest.banks.entry(WireBankKey(b)).or_default(),
    };
    bank.entry(layer).or_default().push(entry);
}

impl PreparedFit {
    /// A publication or exported request cannot replace any artifact consumed to produce it.
    pub fn check_output(
        &self,
        output: &Path,
        installed: Option<&Path>,
        other: &[&Path],
    ) -> Result<()> {
        if !output.exists() {
            return Ok(());
        }
        let target = output.canonicalize()?;
        if let Some(directory) = installed {
            ensure!(
                !target.starts_with(directory.canonicalize()?),
                "output overwrites the installed checkpoint"
            );
        }
        let mut protected = vec![self.source_path.clone(), self.request.capture.path.clone()];
        protected.extend(other.iter().map(|p| p.to_path_buf()));
        for file in [&self.request.supplemental, &self.request.operands]
            .into_iter()
            .flatten()
        {
            protected.push(file.path.clone());
        }
        for stage in self.stage_replay.iter().flat_map(|archive| &archive.stages) {
            for arm in std::iter::once(&stage.predecessor).chain(stage.deployed.as_ref()) {
                protected.push(self.source_directory.join(&arm.sidecar.sidecar_rel_path));
            }
        }
        for path in protected {
            ensure!(
                target != path.canonicalize()?,
                "output overwrites measured input {}",
                path.display()
            );
        }
        Ok(())
    }
}

pub fn publish_fit(
    mut prepared: PreparedFit,
    request_file: &Path,
    response_file: &Path,
    installed: Option<&Path>,
    output: &Path,
) -> Result<WireCartridgeManifestJson> {
    let request_bytes = std::fs::read(request_file)?;
    let incoming: serde_json::Value = serde_json::from_slice(&request_bytes)?;
    ensure!(
        incoming == serde_json::to_value(&prepared.request)?,
        "archived fitter request differs from replayed native lowering"
    );
    let response_bytes = std::fs::read(response_file)?;
    let response: FitResponse = serde_json::from_slice(&response_bytes)?;
    ensure!(
        response.schema_version == "portia-circuit-fit-response-v1"
            && response.request_sha256 == digest(&request_bytes),
        "fitter response belongs to another request"
    );
    ensure!(
        response
            .coefficients
            .path
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
            && !response.coefficients.path.as_os_str().is_empty(),
        "invalid relative coefficient archive path"
    );
    let coeff_path = response_file
        .parent()
        .unwrap_or(Path::new("."))
        .join(&response.coefficients.path);
    prepared.check_output(
        output,
        installed,
        &[request_file, response_file, &coeff_path],
    )?;
    let coeff = std::fs::read(&coeff_path)?;
    let coeff_sha = digest(&coeff);
    ensure!(
        coeff_sha == response.coefficients.sha256,
        "coefficient archive digest mismatch"
    );
    let archive = SafeTensors::deserialize(&coeff)?;
    let frozen_request = prepared.request.clone();
    let request = &frozen_request;
    let expected_keys: BTreeSet<_> = request
        .stages
        .iter()
        .flat_map(|s| s.outputs.values().map(String::as_str))
        .collect();
    ensure!(
        archive.names().into_iter().collect::<BTreeSet<_>>() == expected_keys,
        "coefficient archive does not exactly match the requested keys"
    );
    let expected_stages: BTreeSet<_> = request.stages.iter().map(|s| &s.key).collect();
    ensure!(
        response.measurements.keys().collect::<BTreeSet<_>>() == expected_stages
            && response
                .measurements
                .values()
                .all(|m| !m.is_empty() && m.values().all(|v| v.is_finite())),
        "missing, extra or nonfinite per-stage measurements"
    );
    let identity = &request.checkpoint.compatibility;
    let mut manifest = WireCartridgeManifestJson {
        header: Some(WireCartridgeHeader {
            model_family: identity.canonical_model_family().to_string(),
            checkpoint_revision: Some(request.checkpoint.revision.clone()),
            capture_sha256: Some(request.source_sha256.clone()),
        }),
        checkpoint_compatibility: Some(identity.clone()),
        base_intermediate_size: prepared.base_intermediate_size,
        widened_slots: prepared.widened_slots,
        placement_profile: prepared.placement_profile.clone(),
        ..Default::default()
    };
    let mut measurements = BTreeMap::new();
    let mut verified_companions = BTreeSet::new();
    let wanted = prepared
        .measured_kernels
        .iter()
        .flat_map(|k| k.inputs.values())
        .collect::<BTreeSet<_>>();
    let orig = if wanted.is_empty() {
        BTreeMap::new()
    } else {
        super::operands::measured(request, &wanted)?
    };
    let physical = request.stages.iter().any(|s| {
        matches!(
            s.kernel,
            FitKernel::LaminarTransport { .. } | FitKernel::NopeRelationalBridge { .. }
        )
    });
    if physical {
        let dir = installed
            .context("checkpoint-dependent numerical fit requires the installed checkpoint")?;
        let installed = portia_arch::wire::deployment::InstalledSubstrate::read(dir)?;
        ensure!(
            request.installed_substrate_sha256.as_deref() == Some(&installed.sha256),
            "numerical fit checkpoint payload changed"
        );
        let key = portia_arch::model_identity::compute_snapshot_compatibility_key(
            dir,
            Some(identity.canonical_model_family()),
            identity.compute_dtype(),
            identity.git_tree_digest().map(str::to_owned),
        )?;
        ensure!(
            &key == identity,
            "physical numerical fit topology/checkpoint mismatch"
        );
    }
    for stage in &request.stages {
        match &stage.kernel {
            FitKernel::LaminarTransport { .. } => {
                continue;
            }
            FitKernel::NopeRelationalBridge { .. } => {
                let op = prepared
                    .measured_kernels
                    .iter()
                    .find(|p| p.key == stage.key)
                    .context("relational kernel outside plan")?;
                super::relational::install(&prepared, op, stage, &archive, &mut manifest)?;
                continue;
            }
            FitKernel::SemanticDarkControl { .. } => {
                bail!("semantic controls require their physical compiled clipboard attachment")
            }
            FitKernel::FisherDiode { slots, .. } => {
                let (mount, lo, hi) = &prepared.allocated[&stage.key];
                let h = prepared.obligations[&stage.key].v_target.len();
                ensure!(*slots == hi - lo, "physical slot width differs from fit");
                let mat = |n: &str| rows(&archive, &stage.outputs[n], *slots, h);
                mount_entry(
                    &mut manifest,
                    mount.policy(),
                    stage.layer,
                    slot_entry(
                        prepared.base_intermediate_size,
                        (*lo, *hi),
                        mat("gate")?,
                        mat("up")?,
                        mat("down")?,
                    )?,
                );
            }
        }
    }
    for op in &prepared.measured_kernels {
        let Some(stage) = request.stages.iter().find(|s| s.key == op.key) else {
            continue;
        };
        if matches!(stage.kernel, FitKernel::LaminarTransport { .. }) {
            measurements.insert(
                op.key.clone(),
                super::transport::verify(op, stage, &orig, &archive, &mut prepared.obligations)?,
            );
        }
        if let FitKernel::NopeRelationalBridge { .. } = stage.kernel {
            let audit = super::relational::verify(
                &prepared,
                op,
                stage,
                &orig,
                &manifest,
                installed.context("missing numerical checkpoint")?,
            )?;
            for r in &op.receivers {
                let (mount, lo, hi) = &prepared.allocated[r.leaf()];
                verified_companions.insert((
                    mount.policy(),
                    stage.layer,
                    manifest.base_intermediate_size + lo,
                    manifest.base_intermediate_size + hi,
                ));
            }
            measurements.insert(op.key.clone(), audit);
        }
    }
    let obligations = std::mem::take(&mut prepared.obligations)
        .into_values()
        .collect::<Vec<_>>();
    if !obligations.is_empty() {
        manifest.bisimulation_receipt =
            Some(crate::lowering::bisimulation::verify_with_companions(
                &manifest,
                &prepared.capture,
                &obligations,
                &verified_companions,
            )?);
    }
    let executable_sha256 = manifest.physical_executable_sha256()?;
    let interference = prepared
        .stage_replay
        .as_ref()
        .map(|archive| {
            archive.measure(
                &prepared.circuit,
                &prepared.allocation,
                &manifest,
                &prepared.source_directory,
                &request.plan_sha256,
                identity.checkpoint_config_sha256(),
            )
        })
        .transpose()?;
    if let Some(profile) = &manifest.placement_profile {
        for (wire, leaf) in prepared
            .allocation
            .allocated_wires
            .iter()
            .zip(&profile.leaves)
        {
            let group = &prepared.allocation.coalesced_groups[wire.coalesce_group_id];
            let upstream = interference
                .as_ref()
                .and_then(|proof| {
                    proof
                        .stages
                        .iter()
                        .find(|s| s.receiver_groups.contains(&group.group_id))
                })
                .and_then(|stage| stage.predecessor_executable_sha256.as_deref());
            profile
                .verify_upstream(&leaf.rule, upstream)
                .map_err(anyhow::Error::msg)?;
        }
    }
    manifest.compilation = Some(CompilationReceipt {
        mode: request.compilation_mode,
        plan_sha256: request.plan_sha256.clone(),
        capture_sha256: request.source_sha256.clone(),
        numerical: Some(crate::wire::fitting::NumericalFitTransaction {
            request_sha256: response.request_sha256,
            response_sha256: digest(&response_bytes),
            coefficients_sha256: coeff_sha,
        }),
        executable_sha256,
        interference,
        measurements,
        required_packs: prepared.required_packs,
        packs: prepared.packs,
        stages: prepared.outcomes,
    });
    match (prepared.routing, installed) {
        (Some(routing), Some(dir)) => {
            let key = portia_arch::model_identity::compute_snapshot_compatibility_key(
                dir,
                Some(identity.canonical_model_family()),
                identity.compute_dtype(),
                identity.git_tree_digest().map(str::to_owned),
            )?;
            ensure!(
                &key == identity,
                "installed checkpoint differs from physical fit inputs"
            );
            let installed = portia_arch::wire::deployment::InstalledSubstrate::read(dir)?;
            ensure!(
                prepared.installed_substrate_sha256.as_ref() == Some(&installed.sha256),
                "missing or mismatched installed substrate digest in capture"
            );
            manifest.bind_dynamic_bank_release(&routing, installed)?;
        }
        (Some(_), None) => bail!("dynamic bank release requires the installed checkpoint"),
        (None, _) => ensure!(
            manifest.banks.is_empty(),
            "dynamic fitted leaves require an exhaustive authenticated bank policy"
        ),
    }
    manifest.verify_compiled_circuit_integrity()?;
    write_json(output, &manifest)?;
    Ok(manifest)
}
