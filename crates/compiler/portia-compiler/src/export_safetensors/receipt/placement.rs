//! A fitted placement selects an actuator for inspection. Static release additionally replays
//! the registered operator's independent paired evidence against this exact physical manifest.
use super::super::ExportSafetensorsOptions;
use crate::model_identity::RuntimeProvenance;
use crate::wire::{placement::PlacementIntervention, WireCartridgeManifestJson};
use anyhow::{bail, ensure, Context, Result};
use portia_core::{CheckpointCompatibilityKey, LayerIndex, Mode};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

mod confirmation;
#[cfg(test)]
mod tests;
use confirmation::{ArchiveIdentity, Confirmation};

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

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "use", rename_all = "snake_case")]
pub enum PlacementCustody {
    Diagnostic {
        candidate_sha256: String,
    },
    VerifiedStaticWriter {
        candidate_sha256: String,
        registration_sha256: String,
        selection_sha256: String,
        confirmation_receipt_sha256: String,
        fresh_worlds: usize,
    },
}

#[derive(Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Hook {
    PostAttentionLayernorm,
}

#[derive(Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Scope {
    PermanentStatic,
}

#[derive(Deserialize)]
struct RegisteredWriter {
    schema: String,
    checkpoint_revision: String,
    source_worlds_sha256: String,
    reader_layer: LayerIndex,
    candidate_writer_layers: Vec<LayerIndex>,
    confirmation_worlds: usize,
}

#[derive(Deserialize)]
struct Selection {
    registration_sha256: String,
    transfer_registration_sha256: String,
    original_worlds_sha256: String,
    checkpoint_revision: String,
    compatibility: CheckpointCompatibilityKey,
    hook: Hook,
    scope: Scope,
    closed_target: Mode,
    open_target: Mode,
    mode_first_token_ids: BTreeMap<Mode, u32>,
    reader_layer: LayerIndex,
    chosen_layer: Option<LayerIndex>,
    curve: BTreeMap<LayerIndex, f64>,
    fit_world_ids: Vec<String>,
    fit_archive: ArchiveIdentity,
    fit_wire_sha256: BTreeMap<String, BTreeMap<String, String>>,
    artifacts: BTreeMap<String, Artifact>,
}

#[derive(Deserialize)]
struct Artifact {
    sha256: String,
}

#[derive(Deserialize)]
struct ResultLedger {
    registration_sha256: String,
    selection_sha256: String,
    matched_count_registration_sha256: String,
    cohorts: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct TransferRegistration {
    schema: String,
    primary_registration_sha256: String,
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn is_digest(s: &str) -> bool {
    portia_core::provenance::is_valid_sha256_hex(s)
}

fn checked_file<T: DeserializeOwned>(dir: &Path, file: &str, sha: &str) -> Result<T> {
    let bytes =
        fs::read(dir.join(file)).with_context(|| format!("reading placement evidence {file}"))?;
    ensure!(
        digest(&bytes) == sha,
        "placement evidence digest mismatch for {file}"
    );
    serde_json::from_slice(&bytes).with_context(|| format!("decoding placement evidence {file}"))
}

pub(in crate::export_safetensors) fn checked_placement_custody(
    manifest: &WireCartridgeManifestJson,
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
    if !measured
        && matches!(
            options.placement_evidence,
            PlacementExportUse::RequireEvidence
        )
    {
        return Ok(None);
    }
    let candidate = source
        .cartridge_sha256
        .clone()
        .filter(|s| is_digest(s))
        .context("missing SHA-256 of inspected candidate bytes")?;
    match &options.placement_evidence {
        PlacementExportUse::RequireEvidence => bail!("measured placement requires independent physical release evidence or --placement-diagnostic"),
        PlacementExportUse::Diagnostic => Ok(Some(PlacementCustody::Diagnostic {candidate_sha256:candidate})),
        PlacementExportUse::Verify{result:proof, expected_sha256} => {
            ensure!(manifest.placement_study != Some(PlacementIntervention::DonorSwap), "donor swaps cannot attest a physical writer");
            ensure!(include_banks.is_empty() && manifest.banks.is_empty() && !source.model_mismatch_override
                && options.projected_dense_edits.is_empty() && options.native_slot_edits.is_empty()
                && !options.patch_exo_tokenizer && options.placement.is_none(),
                "deployment must reproduce the exact permanent static confirmation export");
            let tokenizer = portia_arch::bpe_encoder::HfPlainBpeEncoder::from_file(&checkpoint_dir.join("tokenizer.json"))?;
            let mut tokens = BTreeMap::new();
            for mode in Mode::ALL {
                let piece = tokenizer.encode_checkpoint_wire(&format!(" {}", mode.as_str()))?;
                tokens.insert(mode, *piece.first().context("empty checkpoint mode tag")?);
            }
            verify_physical_writer(proof, expected_sha256, &candidate, manifest, source, &tokens).map(Some)
        }
    }
}

fn verify_physical_writer(
    proof: &Path,
    expected_sha256: &str,
    candidate: &str,
    manifest: &WireCartridgeManifestJson,
    source: &RuntimeProvenance,
    tokens: &BTreeMap<Mode, u32>,
) -> Result<PlacementCustody> {
    let dir = proof
        .parent()
        .context("missing placement evidence directory")?;
    let result = fs::read(proof)?;
    ensure!(
        digest(&result) == expected_sha256,
        "result differs from operator-pinned confirmation receipt"
    );
    let ledger: ResultLedger = serde_json::from_slice(&result)?;
    let registration: RegisteredWriter =
        checked_file(dir, "registration.json", &ledger.registration_sha256)?;
    let transfer: TransferRegistration = checked_file(
        dir,
        "mode_transfer_registration.json",
        &ledger.matched_count_registration_sha256,
    )?;
    let selection: Selection = checked_file(dir, "selection.json", &ledger.selection_sha256)?;
    ensure!(
        registration.schema == "portia.sql.compiled_sensor_writer.v1"
            && transfer.schema == "portia.sql.compiled_writer.mode_transfer.v1"
            && registration.confirmation_worlds == 12
            && is_digest(&registration.source_worlds_sha256)
            && transfer.primary_registration_sha256 == ledger.registration_sha256
            && selection.registration_sha256 == ledger.registration_sha256
            && selection.transfer_registration_sha256 == ledger.matched_count_registration_sha256
            && selection.original_worlds_sha256 == registration.source_worlds_sha256,
        "inconsistent placement registrations"
    );
    ensure!(
        source.compatibility_key.as_deref() == Some(&selection.compatibility)
            && manifest.checkpoint_compatibility.as_ref() == Some(&selection.compatibility)
            && source.checkpoint_revision.as_ref() == Some(&selection.checkpoint_revision)
            && manifest
                .header
                .as_ref()
                .and_then(|h| h.checkpoint_revision.as_ref())
                == Some(&selection.checkpoint_revision)
            && registration.checkpoint_revision == selection.checkpoint_revision,
        "placement source checkpoint or tokenizer differs"
    );
    ensure!(
        selection.closed_target == Mode::Abstain
            && selection.open_target == Mode::Write
            && selection.hook == Hook::PostAttentionLayernorm
            && selection.scope == Scope::PermanentStatic
            && &selection.mode_first_token_ids == tokens
            && selection.mode_first_token_ids.len() == 6
            && selection
                .mode_first_token_ids
                .values()
                .collect::<BTreeSet<_>>()
                .len()
                == 6,
        "incompatible placement hook, scope or target polarity"
    );
    let chosen = selection
        .chosen_layer
        .context("no eligible writer was selected")?;
    ensure!(
        selection.curve.iter().all(|(site, score)| registration
            .candidate_writer_layers
            .contains(site)
            && score.is_finite())
            && selection
                .curve
                .iter()
                .max_by(|(a, sa), (b, sb)| sa.total_cmp(sb).then_with(|| b.cmp(a)))
                .map(|(k, _)| k)
                == Some(&chosen),
        "published placement is not the registered fit optimum"
    );
    ensure!(
        selection.reader_layer == registration.reader_layer
            && registration.candidate_writer_layers.contains(&chosen)
            && chosen > selection.reader_layer
            && manifest
                .permanent_static
                .keys()
                .copied()
                .collect::<BTreeSet<_>>()
                == BTreeSet::from([chosen, selection.reader_layer]),
        "physical writer sites differ from fitted selection"
    );
    ensure!(
        selection
            .artifacts
            .get("full")
            .is_some_and(|a| a.sha256 == candidate)
            && ["full", "sham", "reader", "writer"]
                .iter()
                .filter_map(|k| selection.artifacts.get(*k))
                .map(|a| &a.sha256)
                .filter(|s| is_digest(s))
                .collect::<BTreeSet<_>>()
                .len()
                == 4,
        "active or control artifacts differ from locked selection"
    );
    let fit: BTreeSet<_> = selection.fit_world_ids.iter().cloned().collect();
    ensure!(
        fit.len() == 12
            && selection.fit_world_ids.len() == 12
            && fit.iter().all(|id| !id.is_empty())
            && selection
                .fit_archive
                .validate(&selection.compatibility, &selection.original_worlds_sha256)
            && selection
                .fit_wire_sha256
                .keys()
                .cloned()
                .collect::<BTreeSet<_>>()
                == fit
            && selection
                .fit_wire_sha256
                .values()
                .all(|arms| arms.len() == 3
                    && ["open", "closed", "background"]
                        .iter()
                        .all(|arm| arms.get(*arm).is_some_and(|sha| is_digest(sha)))),
        "invalid placement fit cohort"
    );
    let load = |name: &str| -> Result<Confirmation> {
        let hash = ledger
            .cohorts
            .get(name)
            .with_context(|| format!("absent placement cohort {name}"))?;
        checked_file(dir, &format!("{name}_confirmation.json"), hash)
    };
    let canonical = load("fresh")?;
    let count = load("fresh_count")?;
    ensure!(
        canonical.worlds_sha256 != count.worlds_sha256
            && canonical.native_archive.captures != count.native_archive.captures,
        "COUNT control reused canonical wire"
    );
    let first = canonical.check(&selection, candidate)?;
    let second = count.check(&selection, candidate)?;
    count.check_count_control(&second)?;
    ensure!(
        first == second && first.is_disjoint(&fit),
        "confirmation worlds overlap fit or COUNT worlds are unpaired"
    );
    // Previously observed odd worlds are retrospective controls, never eligible as fresh guards.
    let fit_receipt = load("fit")?;
    let retro_receipt = load("retro")?;
    ensure!(
        fit_receipt.worlds_sha256 == selection.original_worlds_sha256
            && retro_receipt.worlds_sha256 == selection.original_worlds_sha256
            && fit_receipt.worlds()? == fit
            && fit_receipt.native_archive == selection.fit_archive
            && retro_receipt.native_archive == selection.fit_archive,
        "training and retrospective receipts differ from the original fit selection"
    );
    let retro = retro_receipt.worlds()?;
    ensure!(
        retro.is_disjoint(&fit) && first.is_disjoint(&retro),
        "retrospective placement world reused during fitting or confirmation"
    );
    Ok(PlacementCustody::VerifiedStaticWriter {
        candidate_sha256: candidate.into(),
        registration_sha256: ledger.registration_sha256,
        selection_sha256: ledger.selection_sha256,
        confirmation_receipt_sha256: digest(&result),
        fresh_worlds: first.len(),
    })
}
