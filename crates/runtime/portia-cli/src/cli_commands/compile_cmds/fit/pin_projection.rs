//! Independent native readback for a private recurrent checkpoint used by staged collection.
use super::{prepare_for_stage, realize_native, StageInputs, StageReplaySource};
use anyhow::{ensure, Context, Result};
use portia_compiler::{
    cartridge_compile::{
        category_v2::CategoryV2CompileInputSpec,
        gpu_fit::{self, CheckedPinProjection, PinProjectionRecord, PIN_PROJECTION_RECORD},
    },
    export_safetensors::{ExportSafetensorsReceipt, StageForwardFingerprint},
    wire::{deployment::InstalledSubstrate, WireCartridgeManifestJson},
};
use sha2::{Digest, Sha256};
use std::{fs::File, path::Path};

fn reopen(
    record: PinProjectionRecord,
    source: &Path,
    scratch: &Path,
) -> Result<CheckedPinProjection> {
    let mut checked_sources = Vec::new();
    for (i, s) in record.sources.iter().enumerate() {
        let captured = std::fs::read(&s.capture)?;
        ensure!(
            format!("{:x}", Sha256::digest(&captured)) == s.capture_sha256,
            "private stage source capture changed"
        );
        let category =
            if portia_compiler::cartridge_compile::is_category_v2_compile_input(&s.capture)? {
                Some(serde_json::from_slice::<CategoryV2CompileInputSpec>(
                    &captured,
                )?)
            } else {
                None
            };
        let own = scratch.join(format!("native-{i}"));
        let dir = if let Some((r, _)) = &s.numerical_files {
            r.parent()
                .context("private stage request has no directory")?
        } else {
            std::fs::create_dir(&own)?;
            &own
        };
        let prepared = prepare_for_stage(
            &s.capture,
            s.mode,
            dir,
            category.as_ref(),
            StageInputs {
                replay: s.stage_replay.as_ref().map(|archive| StageReplaySource {
                    archive,
                    directory: &s.stage_directory,
                }),
                groups: s.active_groups.as_ref(),
            },
            Some(source),
            &s.fit_knobs,
        )?;
        let native = realize_native(&s.capture, &prepared, Some(source))?;
        let files = s
            .numerical_files
            .as_ref()
            .map(|(r, s)| (r.as_path(), s.as_path()));
        let candidate =
            gpu_fit::realize_fitted_coefficients(&prepared, files, Some(source), native.as_ref())?;
        checked_sources.push((prepared, candidate));
    }
    let refs = checked_sources
        .iter()
        .map(|(p, c)| (p, c))
        .collect::<Vec<_>>();
    let check = gpu_fit::check_pin_projection(&record.projection, &refs, source, scratch)?;
    ensure!(
        check.record().installed_substrate_sha256 == record.installed_substrate_sha256,
        "private capture belongs to another original substrate"
    );
    Ok(check)
}

pub fn verify_stage_forward(
    source: &Path,
    manifest: Option<&Path>,
    native: Option<&Path>,
) -> Result<StageForwardFingerprint> {
    let origin = native
        .and_then(Path::parent)
        .map(|d| d.join(PIN_PROJECTION_RECORD));
    let Some(record) = origin.filter(|p| p.exists()) else {
        return portia_compiler::export_safetensors::verify_stage_forward(source, manifest, native);
    };
    let native = native.context("missing private native checkpoint")?;
    let manifest = manifest.context("missing projected executable for private stage readback")?;
    let record: PinProjectionRecord = serde_json::from_reader(File::open(record)?)?;
    let asked: WireCartridgeManifestJson = serde_json::from_reader(File::open(manifest)?)?;
    ensure!(
        serde_json::to_value(&asked)? == serde_json::to_value(&record.projection)?,
        "private stage differs from requested full executable"
    );
    let scratch = tempfile::tempdir()?;
    let checked = reopen(record, source, scratch.path())?;
    let witness = scratch.path().join("independent-native");
    checked.export(&witness)?;
    let installed = InstalledSubstrate::read(native)?;
    let expected = InstalledSubstrate::read(&witness)?;
    ensure!(expected==installed,"replayed private candidate differs from installed native weights, effective tokenizer or config");
    let receipt = |dir: &Path| -> Result<ExportSafetensorsReceipt> {
        Ok(serde_json::from_reader(File::open(
            dir.join("portia_export_receipt.json"),
        )?)?)
    };
    let actual = receipt(native)?;
    let expected_receipt = receipt(&witness)?;
    ensure!(
        actual.installed_substrate.as_ref() == Some(&installed)
            && actual.clipboard_slots == expected_receipt.clipboard_slots
            && actual.physical_targets == expected_receipt.physical_targets,
        "private native receipt differs at its physical slot or target tensor"
    );
    let base = InstalledSubstrate::read(source)?;
    Ok(StageForwardFingerprint {
        source_config_sha256: base.files["config.json"].clone(),
        source_substrate_sha256: base.sha256,
        checkpoint_config_sha256: installed.files["config.json"].clone(),
        installed_substrate_sha256: installed.sha256,
        executable_sha256: Some(asked.physical_executable_sha256()?),
    })
}
