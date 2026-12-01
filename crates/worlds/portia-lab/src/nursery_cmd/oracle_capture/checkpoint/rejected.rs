//! Failed attempts live outside resumable tree checkpoints and survive capture publication.
use super::super::{
    harvester::evidence::RejectedThinkingSite, procedural::CalibrationWorldFingerprint,
};
use super::{Checkpoints, File, ProceduralHarvestWorkUnit};
use anyhow::{ensure, Context, Result};
use portia_compiler::cartridge_compile::gpu_fit::EvidenceFold;
use portia_runtime::{
    CalibrationError, RejectedThinkingObservation, RuntimeError, SessionRunError,
};
use serde::Serialize;
use serde_json::value::RawValue;
use sha2::{Digest, Sha256};
use std::io::{ErrorKind, Write};

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum ThinkingFailure<'a> {
    Session { reason: &'a SessionRunError },
    WireBoundary { detail: String },
}

#[derive(Serialize)]
struct RejectedThinkingRecord<'a> {
    schema: &'static str,
    source_sha256: &'a str,
    source: &'a RawValue,
    worker_sha256: &'a str,
    unit_index: usize,
    unit_sha256: &'a str,
    world: &'a CalibrationWorldFingerprint,
    fold: EvidenceFold,
    cursor: &'a RejectedThinkingSite,
    observation: &'a RejectedThinkingObservation,
    failure: ThinkingFailure<'a>,
    message: String,
}

impl Checkpoints {
    pub(super) fn record_rejected_thinking(
        &self,
        index: usize,
        worker_slot: usize,
        unit: &ProceduralHarvestWorkUnit,
        error: &anyhow::Error,
    ) -> Result<()> {
        let Some(RuntimeError::Calibration(CalibrationError::RejectedThinking {
            observation,
            source,
        })) = error.downcast_ref::<RuntimeError>()
        else {
            return Ok(());
        };
        let cursor = error
            .downcast_ref::<RejectedThinkingSite>()
            .context("procedural rejected thinking has no source cursor")?;
        let failure = if let Some(reason) = source.downcast_ref::<SessionRunError>() {
            ThinkingFailure::Session { reason }
        } else {
            let boundary = source
                .downcast_ref::<portia_core::CoreProtocolError>()
                .context("unclassified thinking failure")?;
            ThinkingFailure::WireBoundary {
                detail: boundary.to_string(),
            }
        };
        let binding: Box<RawValue> =
            serde_json::from_reader(File::open(self.dir.join("source.json"))?)?;
        ensure!(
            format!("{:x}", Sha256::digest(binding.get().as_bytes())) == self.identity,
            "rejected thinking capture source has changed"
        );
        let record = RejectedThinkingRecord {
            schema: "portia.calibration.rejected_thinking.v1",
            source_sha256: &self.identity,
            source: &binding,
            worker_sha256: self.worker_slots.get(&worker_slot).context("unknown capture worker slot")?,
            unit_index: index,
            unit_sha256: &self.units[index],
            world: &unit.fold,
            fold: unit.fold.fold(),
            cursor,
            observation,
            failure,
            message: source.to_string(),
        };
        let bytes = serde_json::to_vec(&record)?;
        let digest = format!("{:x}", Sha256::digest(&bytes));
        let parts = self.output.with_added_extension("parts");
        let dir = parts.join("rejected");
        std::fs::create_dir_all(&dir)?;
        File::open(&parts)?.sync_all()?;
        let path = dir.join(format!("{digest}.json"));
        let mut pending = tempfile::NamedTempFile::new_in(&dir)?;
        pending.write_all(&bytes)?;
        pending.as_file().sync_all()?;
        match pending.persist_noclobber(&path) {
            Ok(_) => (),
            Err(e) if e.error.kind() == ErrorKind::AlreadyExists => {
                ensure!(
                    std::fs::read(&path)? == bytes,
                    "conflicting rejected thinking record {digest}"
                );
            }
            Err(e) => return Err(e.error.into()),
        }
        File::open(dir)?.sync_all()?;
        Ok(())
    }
}
