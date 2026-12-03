//! Bind an independent installed-checkpoint test to the exact fitted candidate and mounting policy.
use super::super::ExportSafetensorsOptions;
use crate::model_identity::RuntimeProvenance;
use crate::wire::{placement::{PlacementCohorts, PlacementIntervention}, ManifestCoordKey, WireCartridgeManifest};
use anyhow::{bail, ensure, Context, Result};
use portia_arch::wire::fitting::{CompilationMode, FitDisposition};
use portia_core::{CheckpointCompatibilityKey, WireBankKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

mod confirmation;
#[cfg(test)]
mod tests;
use confirmation::{GuardWorld, Registration};

#[derive(Clone, Debug, Default)]
pub enum PlacementExportUse {
    #[default]
    RequireEvidence,
    Diagnostic,
    Verify {
        result: PathBuf,
        expected_sha256: String,
    },
}

/// A statically fused bank selection and a live phase-switched executable have different behavior.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PlacementMount {
    StaticExport {
        banks: BTreeSet<WireBankKey>,
    },
    DynamicBanks {
        banks: BTreeSet<WireBankKey>,
        replay_sha256: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "use", rename_all = "snake_case")]
pub enum PlacementCustody {
    Diagnostic {
        candidate_sha256: String,
    },
    VerifiedPlacement {
        candidate_sha256: String,
        registration_sha256: String,
        confirmation_sha256: String,
        allocation_sha256: String,
        mount: PlacementMount,
        fit_worlds: usize,
        guard_worlds: usize,
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Confirmation {
    schema: String,
    candidate_sha256: String,
    registration_sha256: String,
    plan_sha256: String,
    request_sha256: String,
    allocation_sha256: String,
    checkpoint_revision: String,
    installed_substrate_sha256: String,
    checkpoint_compatibility: CheckpointCompatibilityKey,
    mount: PlacementMount,
    sham_manifest_sha256: String,
    ablated_manifest_sha256: String,
    stages: BTreeMap<String, BTreeMap<String, GuardWorld>>,
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn checked_bytes(path: &Path, expected: &str) -> Result<Vec<u8>> {
    let data =
        fs::read(path).with_context(|| format!("reading placement evidence {}", path.display()))?;
    ensure!(
        digest(&data) == expected,
        "placement evidence digest mismatch at {}",
        path.display()
    );
    Ok(data)
}

pub(in crate::export_safetensors) fn checked_placement_custody<K: ManifestCoordKey>(
    manifest: &WireCartridgeManifest<K>,
    checkpoint_dir: &Path,
    source: &RuntimeProvenance,
    include_banks: &[String],
    options: &ExportSafetensorsOptions,
) -> Result<Option<PlacementCustody>> {
    let measured = manifest.placement_study.is_some()
        || manifest
            .placement_profile
            .as_ref()
            .is_some_and(|p| p.uses_measured_sites());
    match &options.placement_evidence {
        PlacementExportUse::RequireEvidence if !measured => Ok(None),
        PlacementExportUse::RequireEvidence => bail!(
            "measured placement requires a pinned physical confirmation or --placement-diagnostic"
        ),
        PlacementExportUse::Diagnostic => Ok(Some(PlacementCustody::Diagnostic {
            candidate_sha256: inspected_candidate(source)?.into(),
        })),
        PlacementExportUse::Verify {
            result,
            expected_sha256,
        } => {
            ensure!(
                options.projected_dense_edits.is_empty()
                    && options.native_slot_edits.is_empty()
                    && !options.patch_exo_tokenizer
                    && options.placement.is_none(),
                "additional edits would change the confirmed executable"
            );
            let banks = include_banks
                .iter()
                .map(|bank| bank.parse::<WireBankKey>())
                .collect::<Result<BTreeSet<_>, _>>()?;
            ensure!(
                banks.len() == include_banks.len()
                    && banks.iter().all(|b| manifest.banks.contains_key(b)),
                "static export has duplicate or unknown selected banks"
            );
            verify_placement(
                result,
                expected_sha256,
                manifest,
                checkpoint_dir,
                source,
                PlacementMount::StaticExport { banks },
            )
            .map(Some)
        }
    }
}

fn inspected_candidate(source: &RuntimeProvenance) -> Result<&str> {
    source
        .cartridge_sha256
        .as_deref()
        .filter(|s| portia_core::provenance::is_valid_sha256_hex(s))
        .context("missing SHA-256 of inspected candidate bytes")
}

/// Called by the fingerprint command after inspecting the actual local checkpoint and candidate.
pub fn verify_dynamic_placement<K: ManifestCoordKey>(
    proof: &Path,
    expected_sha256: &str,
    manifest: &WireCartridgeManifest<K>,
    checkpoint_dir: &Path,
    source: &RuntimeProvenance,
) -> Result<PlacementCustody> {
    let release = manifest
        .bank_release
        .as_ref()
        .context("dynamic placement lacks its installed bank-release receipt")?;

    ensure!(
        !manifest.banks.is_empty(),
        "dynamic placement has no switchable banks"
    );
    let mount = PlacementMount::DynamicBanks {
        banks: manifest.banks.keys().copied().collect(),
        replay_sha256: release.replay_sha256.clone(),
    };
    verify_placement(
        proof,
        expected_sha256,
        manifest,
        checkpoint_dir,
        source,
        mount,
    )
}

fn verify_placement<K: ManifestCoordKey>(
    path: &Path,
    expected: &str,
    manifest: &WireCartridgeManifest<K>,
    checkpoint: &Path,
    source: &RuntimeProvenance,
    mount: PlacementMount,
) -> Result<PlacementCustody> {
    let physical: Confirmation = serde_json::from_slice(&checked_bytes(path, expected)?)?;
    let candidate = inspected_candidate(source)?;
    ensure!(physical.schema == "portia.placement.confirmation.v2" && physical.candidate_sha256 == candidate
        && physical.mount == mount && !source.model_mismatch_override
        && manifest.placement_study != Some(PlacementIntervention::DonorSwap),
        "confirmation differs from the installed candidate, mounting policy or physical intervention");
    let substrate = portia_arch::wire::deployment::InstalledSubstrate::read(checkpoint)?;
    ensure!(
        physical.installed_substrate_sha256 == substrate.sha256,
        "placement checkpoint files changed after confirmation"
    );
    if let PlacementMount::DynamicBanks { .. } = &mount {
        ensure!(
            manifest
                .bank_release
                .as_ref()
                .is_some_and(|r| r.installed_substrate == substrate),
            "release and measured dynamic placement refer to different installed substrates"
        );
    }
    let compatibility = &physical.checkpoint_compatibility;
    ensure!(
        source.compatibility_key.as_deref() == Some(compatibility)
            && manifest.checkpoint_compatibility.as_ref() == Some(compatibility)
            && source.checkpoint_revision.as_ref() == Some(&physical.checkpoint_revision)
            && manifest
                .header
                .as_ref()
                .and_then(|h| h.checkpoint_revision.as_ref())
                == Some(&physical.checkpoint_revision),
        "placement confirmation belongs to a different checkpoint"
    );
    let compiled = manifest
        .compilation
        .as_ref()
        .context("placement has no signed fitting receipt")?;
    compiled.validate()?;
    ensure!(
        compiled.executable_sha256 == manifest.physical_executable_sha256()?,
        "placement proof refers to a different compiled payload"
    );
    ensure!(
        compiled.mode() == CompilationMode::ReleaseSealed
            && compiled.plan_sha256 == physical.plan_sha256
            && compiled.numerical.as_ref().is_some_and(|fit| fit.request_sha256 == physical.request_sha256),
        "placement release requires this sealed fit request"
    );
    let profile = manifest
        .placement_profile
        .as_ref()
        .context("placement lacks its physical stage profile")?;
    profile.validate().map_err(anyhow::Error::msg)?;
    let measured = &profile.measurements.source;
    let selected = &profile.feasible[profile.selected];
    let worlds = compiled.worlds();
    let PlacementCohorts::Shared(cohort) = &measured.cohorts else {
        bail!("native placement confirmation v2 requires one shared preregistration of guard targets and thresholds");
    };
    let fit: BTreeSet<_> = cohort.fit_worlds.iter().cloned().collect();
    let guard: BTreeSet<_> = cohort.guard_worlds.iter().cloned().collect();
    ensure!(
        physical.allocation_sha256 == selected.allocation_sha256
            && measured.checkpoint_revision == physical.checkpoint_revision
            && cohort.registration_sha256 == physical.registration_sha256
            && fit == worlds.fit
            && guard == worlds.guard,
        "chosen allocation, registration or physical folds disagree with the fitted executable"
    );
    let control_digests = [
        candidate,
        &physical.sham_manifest_sha256,
        &physical.ablated_manifest_sha256,
    ];
    ensure!(
        control_digests
            .iter()
            .all(|d| portia_core::provenance::is_valid_sha256_hex(d))
            && control_digests.into_iter().collect::<BTreeSet<_>>().len() == 3,
        "physical control manifests overlap"
    );
    let registration: Registration = serde_json::from_slice(&checked_bytes(
        &path.with_file_name("registration.json"),
        &physical.registration_sha256,
    )?)?;
    ensure!(
        registration.schema == "portia.placement.registration.v2"
            && registration.checkpoint_compatibility == *compatibility
            && registration.checkpoint_revision == physical.checkpoint_revision
            && registration.hook == measured.hook
            && registration.worlds_sha256 == cohort.worlds_sha256,
        "placement registration differs from its captured hook or source"
    );
    let rules: BTreeSet<_> = selected
        .probes
        .iter()
        .flatten()
        .map(|&i| profile.measurements.observations[i].probe.rule.as_str())
        .collect();
    ensure!(
        !rules.is_empty()
            && rules
                .iter()
                .copied()
                .eq(registration.stages.keys().map(String::as_str))
            && registration.stages.keys().eq(physical.stages.keys()),
        "placement confirmation must cover every selected physical probe"
    );
    let tokenizer =
        portia_arch::model_identity::EffectiveTokenizer::read(&checkpoint.join("tokenizer.json"))?;
    let vocab = tokenizer.effective_vocab_size();
    let encoder = tokenizer.encoder()?;
    let mut covered = BTreeSet::new();
    let mut fit_stages = BTreeSet::new();
    for &i in selected.probes.iter().flatten() {
        let observation = &profile.measurements.observations[i];
        let probe = &observation.probe;
        let stage = &registration.stages[&probe.rule];
        let Some(FitDisposition::Fitted {
            worlds: stage_worlds,
        }) = compiled.stages.get(&stage.fit_stage_key)
        else {
            bail!("{} has no fitted stage in the sealed receipt", probe.rule);
        };
        ensure!(
            fit_stages.insert(&stage.fit_stage_key),
            "multiple placement rules claim the same fitted stage"
        );
        ensure!(
            stage.role == probe.role,
            "registration differs from the selected physical role"
        );
        let rows = &physical.stages[&probe.rule];
        ensure!(
            !rows.is_empty() && rows.keys().eq(stage_worlds.guard.iter()),
            "physical confirmation does not cover the fitted stage's guard fold"
        );
        covered.extend(rows.keys().cloned());
        stage.verify(rows, &encoder, vocab)?;
    }
    ensure!(
        covered == guard,
        "physical confirmation does not cover every registered guard world"
    );
    Ok(PlacementCustody::VerifiedPlacement {
        candidate_sha256: candidate.into(),
        confirmation_sha256: expected.into(),
        registration_sha256: physical.registration_sha256,
        allocation_sha256: physical.allocation_sha256,
        mount,
        fit_worlds: fit.len(),
        guard_worlds: guard.len(),
    })
}
