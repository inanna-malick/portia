//! Only the Rust verifier may hand a private, pre-release native program to the stock exporter.
use super::*;
use crate::lowering::project_stage_manifest;

pub const PIN_PROJECTION_RECORD: &str = "portia_stage_pin_projection.json";
use crate::wire::fitting::CompilationMode;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinProjectionSource {
    #[serde(default, skip_serializing_if="super::super::super::FitKnobs::is_empty")]
    pub fit_knobs: super::super::super::FitKnobs,
    pub capture: PathBuf,
    pub capture_sha256: String,
    pub mode: CompilationMode,
    pub active_groups: Option<BTreeSet<usize>>,
    pub stage_replay: Option<crate::lowering::StageEvidenceArchive>,
    pub stage_directory: PathBuf,
    pub numerical_files: Option<(PathBuf, PathBuf)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinProjectionRecord {
    pub projection: WireCartridgeManifestJson,
    pub installed_substrate_sha256: String,
    pub sources: Vec<PinProjectionSource>,
}

/// Verified in memory; a deserialized transaction record must go through native replay first.
pub struct CheckedPinProjection {
    record: PinProjectionRecord,
    source: PathBuf,
    evidence_dir: tempfile::TempDir,
}
impl CheckedPinProjection {
    pub fn manifest(&self) -> &WireCartridgeManifestJson {
        &self.record.projection
    }
    pub fn source(&self) -> &Path {
        &self.source
    }
    pub fn evidence_dir(&self) -> &Path {
        self.evidence_dir.path()
    }
    pub fn export(&self, output: &Path) -> Result<()> {
        crate::export_safetensors::export_checked_pin_rows(
            self.source(),
            self.manifest(),
            self.evidence_dir(),
            output,
        )
    }
    pub fn record(&self) -> &PinProjectionRecord {
        &self.record
    }
}

/// Join named components with their already verified Rust realizations. Several distinct
/// numerical transactions may contribute to a private installed substrate in a staged run.
pub fn check_pin_projection(
    projection: &WireCartridgeManifestJson,
    sources: &[(&PreparedFit, &FittedCandidate)],
    installed: &Path,
    staging: &Path,
) -> Result<CheckedPinProjection> {
    let Some((first, _)) = sources.first().copied() else {
        anyhow::bail!("no native precursor sources")
    };
    let source = installed.canonicalize()?;
    let evidence_dir = tempfile::Builder::new()
        .prefix("checked-pin-")
        .tempdir_in(staging)?;
    let physical = portia_arch::wire::deployment::InstalledSubstrate::read(&source)?;
    ensure!(
        !projection.pin_intents.is_empty()
            && projection.header.is_some()
            && projection.checkpoint_compatibility.as_ref()
                == Some(&first.request.checkpoint.compatibility)
            && projection.base_intermediate_size == first.base_intermediate_size
            && projection.widened_slots == first.widened_slots,
        "physical projection has no allocated PIN or its checkpoint and slot bounds differ"
    );
    let mut records = Vec::new();
    let allocation_sha256 = first.allocation.physical_sha256()?;
    for &(p, c) in sources {
        c.verify_source(p)?;
        ensure!(
            p.request.plan_sha256 == first.request.plan_sha256
                && p.request.source_sha256 == first.request.source_sha256
                && p.request.fit_knobs_sha256 == first.request.fit_knobs_sha256
                && p.request.checkpoint.compatibility == first.request.checkpoint.compatibility
                && p.allocation.physical_sha256()? == allocation_sha256
                && p.placement_profile == projection.placement_profile
                && p.installed_substrate_sha256.as_deref() == Some(&physical.sha256)
                && projection.header == c.manifest.header,
            "stage candidates differ in substrate, authored capture or physical plan"
        );
        records.push(PinProjectionSource {
            fit_knobs: p.request.fit_knobs.clone(),
            capture: p.source_path.clone(),
            capture_sha256: p.request.source_sha256.clone(),
            mode: p.request.compilation_mode,
            active_groups: p.active_groups.clone(),
            stage_replay: p.stage_replay.clone(),
            stage_directory: p.stage_directory.clone(),
            numerical_files: c
                .numerical_files()
                .map(|(r, s)| (r.to_owned(), s.to_owned())),
        });
    }
    ensure!(
        projection.compilation.is_none()
            && projection.bank_release.is_none()
            && projection.softcapped_swiglu.is_none()
            && projection.vocab_patches.is_empty(),
        "unexpected executable or release metadata in a stage projection"
    );
    // Reissue the projection against the authentic allocation. A bag of individually
    // genuine rows can still repeat a slot or omit part of a physical receiver group.
    let groups = (0..first.allocation.coalesced_groups.len())
        .filter(|id| {
            project_stage_manifest(projection, &first.allocation, &BTreeSet::from([*id])).is_ok()
        })
        .collect();
    let exact = project_stage_manifest(projection, &first.allocation, &groups)?
        .context("empty physical PIN projection")?;
    ensure!(
        serde_json::to_value(exact)? == serde_json::to_value(projection)?,
        "stage rows or metadata do not equal a projection of allocated physical groups"
    );
    for (layer, rows) in &projection.permanent_static {
        ensure!(
            rows.iter().all(|row| sources.iter().any(|(_, c)| c
                .manifest
                .permanent_static
                .get(layer)
                .is_some_and(|r| r.contains(row)))),
            "unverified static SwiGLU address or coefficients"
        );
    }
    for (bank, layers) in &projection.banks {
        for (layer, rows) in layers {
            ensure!(
                rows.iter().all(|row| sources.iter().any(|(_, c)| c
                    .manifest
                    .banks
                    .get(bank)
                    .and_then(|ls| ls.get(layer))
                    .is_some_and(|r| r.contains(row)))),
                "unverified phase-bank SwiGLU address or coefficients"
            );
        }
    }
    ensure!(
        projection
            .native_slot_replacements
            .iter()
            .all(|edit| sources
                .iter()
                .any(|(_, c)| c.manifest.native_slot_replacements.contains(edit))),
        "unverified in-place native replacement"
    );
    portia_arch::wire::PinIntentSpec::slots_by_id(&projection.pin_intents)?;
    for pin in &projection.pin_intents {
        let (p, _) = sources
            .iter()
            .find(|(_, c)| c.manifest.pin_intents.contains(pin))
            .context("unverified slot, transaction, or source in projected clipboard")?;
        let isolated = WireCartridgeManifestJson {
            pin_intents: vec![pin.clone()],
            ..Default::default()
        };
        super::publish_sidecars(
            &isolated,
            &p.source_directory,
            &evidence_dir.path().join("projection.json"),
        )?;
    }
    Ok(CheckedPinProjection {
        record: PinProjectionRecord {
            projection: projection.clone(),
            installed_substrate_sha256: physical.sha256,
            sources: records,
        },
        source,
        evidence_dir,
    })
}

/// Install exactly this checked native precursor under operator-owned temporary storage.
/// The callback retains its immutable source transactions until all counterfactual forwards finish.
pub fn materialize_pin_precursor(
    projection: &WireCartridgeManifestJson,
    sources: &[(&PreparedFit, &FittedCandidate)],
    installed: &Path,
    staging: &Path,
) -> Result<PathBuf> {
    let checked = check_pin_projection(projection, sources, installed, staging)?;
    let work = tempfile::Builder::new()
        .prefix("pin-forward-")
        .tempdir_in(staging)?;
    let checkpoint = work.path().join("checkpoint");
    checked.export(&checkpoint)?;
    let record = std::fs::File::create_new(work.path().join(PIN_PROJECTION_RECORD))?;
    let mut writer = std::io::BufWriter::new(record);
    serde_json::to_writer(&mut writer, checked.record())?;
    std::io::Write::flush(&mut writer)?;
    Ok(work.keep().join("checkpoint"))
}
