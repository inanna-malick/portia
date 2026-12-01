//! Replay the exact lowering and independently execute the emitted coefficients in BF16.
use super::prepare::digest;
use super::{FitKernel, FitResponse, PreparedFit};
use crate::cartridge_compile::verify_wire_cartridge_bisimulation;
use crate::wire::fitting::CompilationReceipt;
use crate::wire::{WireCartridgeHeader, WireCartridgeManifestJson, WireSlotEntryJson};
use anyhow::{bail, ensure, Context, Result};
use portia_core::{MountPolicy, WireBankKey};
use safetensors::{Dtype, SafeTensors};
use std::{
    collections::BTreeSet,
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

fn rows(archive: &SafeTensors<'_>, key: &str, s: usize, h: usize) -> Result<Vec<Vec<f32>>> {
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

pub fn publish_fit(
    prepared: PreparedFit,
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
    let coeff = std::fs::read(&coeff_path)?;
    let coeff_sha = digest(&coeff);
    ensure!(
        coeff_sha == response.coefficients.sha256,
        "coefficient archive digest mismatch"
    );
    let archive = SafeTensors::deserialize(&coeff)?;
    let request = &prepared.request;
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
        placement_profile: prepared.placement_profile,
        ..Default::default()
    };
    for stage in &request.stages {
        let (mount, lo, hi) = &prepared.allocated[&stage.key];
        let FitKernel::FisherDiode { slots, .. } = stage.kernel else {
            bail!(
                "{}: physical consumer for {:?} requires its native organ realization",
                stage.key,
                stage.kernel
            )
        };
        let h = prepared.obligations[&stage.key].v_target.len();
        ensure!(
            slots == hi - lo,
            "{}: physical slot span differs from requested rows",
            stage.key
        );
        let matrix = |name: &str| rows(&archive, &stage.outputs[name], slots, h);
        let down = matrix("down")?;
        let entry = WireSlotEntryJson {
            slot_lo: manifest
                .base_intermediate_size
                .checked_add(*lo)
                .context("slot address overflow")?,
            slot_hi: manifest
                .base_intermediate_size
                .checked_add(*hi)
                .context("slot address overflow")?,
            w_gate: matrix("gate")?,
            w_up: matrix("up")?,
            w_down: (0..h)
                .map(|i| down.iter().map(|r| r[i]).collect())
                .collect(),
            router_weights: None,
            router_biases: None,
            post_conv_calibrated: false,
            pass_scale: [1.; 3],
        };
        let bank = match mount.policy() {
            MountPolicy::PermanentStatic => &mut manifest.permanent_static,
            MountPolicy::DynamicBank(b) => manifest.banks.entry(WireBankKey(b)).or_default(),
        };
        bank.entry(stage.layer).or_default().push(entry);
    }
    let obligations = prepared.obligations.into_values().collect::<Vec<_>>();
    manifest.bisimulation_receipt = Some(verify_wire_cartridge_bisimulation(
        &manifest,
        &prepared.capture,
        &obligations,
    )?);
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
    if output.exists() {
        let target = std::fs::canonicalize(output)?;
        for p in [
            request_file,
            response_file,
            coeff_path.as_path(),
            request.capture.path.as_path(),
        ] {
            ensure!(
                target != p.canonicalize()?,
                "output overwrites measured input"
            );
        }
    }
    write_json(output, &manifest)?;
    Ok(manifest)
}
