//! Rebuild the physical native checkpoint from the original measured program before fitting its overlay.
use super::{CategoryV2CompileInputSpec, FitArgs, FitInvocation, FitMode};
use anyhow::{ensure, Context, Result};
use portia_compiler::{
    cartridge_compile::gpu_fit::{NativeFitSource, TensorFile},
    export_safetensors::{
        export_cartridge_to_safetensors_dir_with_receipt, ExportSafetensorsOptions,
        ExportSafetensorsReceipt, PlacementExportUse,
    },
    model_identity::WorkerLaunchOptions,
    wire::{
        deployment::InstalledSubstrate, fitting::NativeOrigin, RailInitPolicy,
        WireCartridgeManifestJson,
    },
};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    path::{Component, Path, PathBuf},
};

pub(super) fn prospective(path: &Path) -> Result<PathBuf> {
    let path = std::path::absolute(path)?;
    let mut missing = Vec::new();
    let mut parent = path.as_path();
    while !parent.try_exists()? {
        ensure!(
            fs::symlink_metadata(parent).is_err(),
            "output traverses a dangling symbolic link"
        );
        let Some(Component::Normal(name)) = parent.components().next_back() else {
            anyhow::bail!("missing output ancestor has no physical directory");
        };
        missing.push(name);
        parent = parent.parent().context("output has no existing ancestor")?;
    }
    let mut result = parent.canonicalize()?;
    for name in missing.into_iter().rev() {
        result.push(name);
    }
    Ok(result)
}

pub(super) fn protect(output: &Path, checkpoint: &Path) -> Result<()> {
    ensure!(
        !prospective(output)?.starts_with(checkpoint.canonicalize()?),
        "fit output would modify an immutable checkpoint directory"
    );
    Ok(())
}

fn verified_file(dir: &Path, file: &TensorFile) -> Result<PathBuf> {
    let path = dir.join(&file.path).canonicalize()?;
    let mut content = fs::File::open(&path)?;
    let mut h = Sha256::new();
    std::io::copy(&mut content, &mut h)?;
    ensure!(
        format!("{:x}", h.finalize()) == file.sha256,
        "native source input digest changed: {}",
        path.display()
    );
    Ok(path)
}

fn verify_export(
    checkpoint: &Path,
    expected: &ExportSafetensorsReceipt,
    expected_substrate: &InstalledSubstrate,
) -> Result<()> {
    let actual = InstalledSubstrate::read(checkpoint)?;
    ensure!(
        &actual == expected_substrate,
        "preinstalled recurrent checkpoint differs from the recompiled native program"
    );
    let recorded: ExportSafetensorsReceipt = serde_json::from_reader(fs::File::open(
        checkpoint.join("portia_export_receipt.json"),
    )?)?;
    ensure!(
        recorded.installed_substrate.as_ref() == Some(&actual)
            && recorded.clipboard_slots == expected.clipboard_slots
            && recorded.physical_targets == expected.physical_targets,
        "preinstalled recurrent checkpoint has different physical addresses or target tensors"
    );
    Ok(())
}

pub(super) fn install_for_overlay(
    input: &Path,
    out: &Path,
    category: Option<&CategoryV2CompileInputSpec>,
    parsed_sql: Option<&portia_compiler::cartridge_compile::gpu_fit::FitEvidence>,
    args: &FitArgs,
    mode: FitMode,
) -> Result<Option<FitArgs>> {
    let sql;
    let evidence = if let Some(spec) = category {
        &spec.options.fit_evidence
    } else if let Some(evidence) = parsed_sql {
        evidence
    } else if portia_compiler::cartridge_compile::category_v2::topic_fence::read_capture(input)?
        .is_some()
    {
        return Ok(None);
    } else {
        sql = portia_sql::recipes::read_sql_capture(input)?;
        &sql.fit_evidence
    };
    let Some(original) = &evidence.native_source else {
        return Ok(None);
    };
    ensure!(
        matches!(args.invocation, FitInvocation::Operator),
        "nested native source captures are invalid"
    );
    let installed_sha = evidence
        .installed_substrate_sha256
        .as_deref()
        .context("overlay is missing its measured installed checkpoint")?;
    ensure!(
        portia_core::provenance::is_valid_sha256_hex(installed_sha)
            && evidence.recurrent_shutter_request.is_some(),
        "native overlay requires the registered installed checkpoint and shutter measurements"
    );
    install(input, out, args, mode, original, installed_sha).map(Some)
}

fn install(
    input: &Path,
    out: &Path,
    args: &FitArgs,
    mode: FitMode,
    original: &NativeFitSource,
    installed_sha: &str,
) -> Result<FitArgs> {
    let input = input.canonicalize()?;
    let dir = input.parent().context("overlay source has no directory")?;
    let source = dir.join(&original.checkpoint).canonicalize()?;
    let capture = verified_file(dir, &original.capture)?;
    ensure!(
        capture != input,
        "native and overlay captures must be independently measured"
    );
    let placement = original
        .placement_evidence
        .as_ref()
        .map(|f| {
            verified_file(dir, f).map(|result| PlacementExportUse::Verify {
                result,
                expected_sha256: f.sha256.clone(),
            })
        })
        .transpose()?;
    let offline = original
        .numerical
        .as_ref()
        .map(|f| -> Result<_> {
            Ok((
                verified_file(dir, &f.request)?,
                verified_file(dir, &f.response)?,
            ))
        })
        .transpose()?;
    let mut immutable = vec![capture.as_path(), input.as_path()];
    if let Some((r, s)) = &offline {
        immutable.extend([r.as_path(), s.as_path()]);
    }
    if let Some(PlacementExportUse::Verify { result, .. }) = &placement {
        immutable.push(result);
    }
    let target = prospective(out)?;
    ensure!(
        !immutable.contains(&target.as_path()),
        "fit output overwrites a registered original input"
    );
    let work = out.with_file_name(format!(
        "{}.fit",
        out.file_name()
            .context("fit output has no filename")?
            .to_string_lossy()
    ));
    for path in [out, work.as_path()] {
        protect(path, &source)?;
        if let Some(existing) = &args.installed_checkpoint {
            protect(path, existing)?;
        }
    }
    let w0 = InstalledSubstrate::read(&source)?;
    ensure!(
        w0.sha256 == original.source_substrate_sha256 && w0.recurrent_host.is_none(),
        "original native fit must start from its registered unmarked stock checkpoint"
    );
    fs::create_dir_all(&work)?;
    let run = tempfile::Builder::new()
        .prefix("native-source-")
        .tempdir_in(&work)?;
    let manifest_path = run.path().join("native.json");
    let (source_mode, source_knobs) = match &offline {
        Some((request, _)) => {
            let recorded: portia_compiler::cartridge_compile::gpu_fit::FitRequest =
                serde_json::from_reader(fs::File::open(request)?)?;
            ensure!(recorded.fit_knobs.sha256()? == recorded.fit_knobs_sha256, "native source fit-knob digest differs from its controls");
            let mode = match recorded.compilation_mode {
                portia_compiler::wire::fitting::CompilationMode::ReleaseSealed => {
                    FitMode::ReleaseSealed
                }
                portia_compiler::wire::fitting::CompilationMode::WindTunnelRapid => {
                    ensure!(
                        matches!(mode, FitMode::WindTunnelRapid),
                        "a sealed overlay requires a sealed native source"
                    );
                    FitMode::WindTunnelRapid
                }
            };
            (mode, recorded.fit_knobs)
        }
        None => (mode, Default::default()),
    };
    let (request, response) = offline.unzip();
    super::compile(
        &capture,
        &manifest_path,
        &FitArgs {
            resolved_knobs: source_knobs,
            fit_request: request,
            fit_response: response,
            installed_checkpoint: Some(source.clone()),
            fit_device: args.fit_device,
            // The inner publisher protects the outer report against its authenticated inputs.
            scorecard_out_json: args.scorecard_out_json.clone(),
            invocation: FitInvocation::RebuildingNativeSource,
            ..Default::default()
        },
        source_mode,
        false,
    )?;
    let published = fs::read(&manifest_path)?;
    let manifest: WireCartridgeManifestJson = serde_json::from_slice(&published)?;
    let receipt = manifest
        .compilation
        .as_ref()
        .context("missing original native compilation")?;
    ensure!(
        receipt.native_origin.is_none()
            && receipt.numerical.is_some()
            && receipt.interference.is_some()
            && receipt.capture_sha256 == original.capture.sha256
            && manifest.bank_release.is_none()
            && manifest
                .banks
                .values()
                .all(|b| b.values().all(|v| v.is_empty()))
            && !manifest.pin_intents.is_empty(),
        "native source must publish its complete independent measured permanent program"
    );
    receipt.validate()?;
    if let Some(files) = &original.numerical {
        let transaction = receipt
            .numerical
            .as_ref()
            .context("missing registered original numerical transaction")?;
        ensure!(
            transaction.request_sha256 == files.request.sha256
                && transaction.response_sha256 == files.response.sha256,
            "recompiled native source consumed different offline request or response bytes"
        );
    }
    let mut stages = BTreeMap::new();
    for pin in &manifest.pin_intents {
        let RailInitPolicy::FittedSemantic(proof) = &pin.rail_init else {
            anyhow::bail!("native origin needs fitted semantic control histories for each register")
        };
        proof.validate_receipt(receipt)?;
        ensure!(
            proof.installed_substrate_sha256 == w0.sha256,
            "native fit was measured on another source substrate"
        );
        for (slot, fit) in &proof.slots {
            ensure!(
                stages.insert(*slot, fit.stage_key.clone()).is_none(),
                "duplicate installed native register"
            );
        }
    }
    let independent_export = tempfile::Builder::new()
        .prefix("native-export-")
        .tempdir_in(&work)?;
    let staged = independent_export.path().join("checkpoint");
    let physical = export_cartridge_to_safetensors_dir_with_receipt(
        &source,
        &manifest_path,
        &staged,
        &[],
        false,
        &ExportSafetensorsOptions {
            static_only: true,
            placement_evidence: placement.unwrap_or_default(),
            launch_options: WorkerLaunchOptions {
                model_family: manifest.model_id.clone(),
                ..Default::default()
            },
            ..Default::default()
        },
    )?;
    w0.verify_at(&source)?;
    let independent = physical
        .installed_substrate
        .as_ref()
        .context("source surgery did not record physical installed bytes")?;
    let host = independent
        .recurrent_host
        .as_ref()
        .context("native installation lacks a phase-switched recurrent register")?;
    ensure!(
        independent.sha256 == installed_sha
            && host.pin_executable_sha256 == manifest.physical_executable_sha256()?,
        "overlay measurements do not belong to this recompiled physical native checkpoint"
    );
    let checkpoint = if let Some(existing) = &args.installed_checkpoint {
        verify_export(existing, &physical, independent)?;
        existing.canonicalize()?
    } else {
        // Each immutable checkpoint is installed once. Racing compilers verify the winning bytes.
        let retained = work.join(format!("native-{installed_sha}"));
        match safetensors_surgeon::publish_checkpoint_dir_no_clobber(&staged, &retained) {
            Ok(()) | Err(safetensors_surgeon::SurgeonError::DestinationAlreadyExists { .. }) => {}
            Err(error) => return Err(error.into()),
        }
        verify_export(&retained, &physical, independent)?;
        retained.canonicalize()?
    };
    let origin = NativeOrigin {
        source_substrate_sha256: w0.sha256,
        installed_substrate_sha256: independent.sha256.clone(),
        source_manifest_sha256: format!("{:x}", Sha256::digest(&published)),
        host: host.clone(),
        slot_stages: stages,
        compilation: Box::new(receipt.clone()),
    };
    let _transaction_directory = run.keep();
    Ok(FitArgs {
        installed_checkpoint: Some(checkpoint),
        invocation: FitInvocation::InstalledOverlay(Box::new(origin)),
        ..args.clone()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_outputs_cannot_enter_immutable_checkpoint_through_missing_directories() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let stock = dir.path().join("checkpoint");
        fs::create_dir(&stock)?;
        assert!(protect(&stock.join("absent/branch/output.json"), &stock).is_err());
        let sibling = dir.path().join("checkpoint-other/output.json");
        protect(&sibling, &stock)?;
        #[cfg(unix)]
        {
            let through = dir.path().join("published");
            std::os::unix::fs::symlink(&stock, &through)?;
            assert!(protect(&through.join("new/fit.json"), &stock).is_err());
        }
        Ok(())
    }
}
