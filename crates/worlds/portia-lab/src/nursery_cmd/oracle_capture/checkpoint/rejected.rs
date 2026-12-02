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


/// Import only genuine cold censored attempts from this exact run when a resumed
/// harvest has also acquired healthy observations. The unavailable router row
/// and the final unconsumed scalar token never enter the prediction prefix.
impl Checkpoints {
    pub(in crate::nursery_cmd::oracle_capture) fn cold_entry_failures(
        &self, units:&[ProceduralHarvestWorkUnit], tokenizer:&lark_bpe_proptest::TokenizerHarness,
    ) -> Result<Vec<(u32,Vec<portia_compiler::lowering::CaptureBankSpan>)>> {
        use portia_compiler::lowering::CaptureBankSpan;
        use portia_core::CartridgeBank;
        use portia_runtime::EpisodeSpanKind;
        #[derive(serde::Deserialize)]
        struct Stored {
            schema:String, source_sha256:String, source:Box<RawValue>,worker_sha256:String,
            unit_index:usize,unit_sha256:String,world:serde_json::Value,fold:EvidenceFold,
            cursor:RejectedThinkingSite, observation:RejectedThinkingObservation,
        }
        let dir=self.output.with_added_extension("parts").join("rejected");
        if !dir.exists(){return Ok(Vec::new());}
        let mut rows=Vec::new();
        let mut paths=std::fs::read_dir(dir)?.map(|p|p.map(|p|p.path())).collect::<std::io::Result<Vec<_>>>()?;
        paths.sort();
        let opening=tokenizer.tokenize_str(portia_core::relay::POST_THINK_TURN_OPEN_PREFILL);
        for path in paths.into_iter().filter(|p|p.extension().is_some_and(|ext|ext=="json")) {
            let bytes=std::fs::read(&path)?;
            ensure!(path.file_stem().and_then(|p|p.to_str()) == Some(format!("{:x}",Sha256::digest(&bytes)).as_str()),
                "rejected thinking changed after the worker receipt was published");
            let record:Stored=serde_json::from_slice(&bytes)?;
            if record.source_sha256 != self.identity {continue;}
            ensure!(record.schema=="portia.calibration.rejected_thinking.v1"
                && format!("{:x}",Sha256::digest(record.source.get().as_bytes())) == self.identity
                && self.worker_slots.values().any(|s|s==&record.worker_sha256)
                && self.units.get(record.unit_index)==Some(&record.unit_sha256),"unbound rejected thinking worker/source");
            let unit=units.get(record.unit_index).context("rejected tree outside the current harvest")?;
            ensure!(serde_json::to_value(&unit.fold)?==record.world && record.fold==unit.fold.fold(),
                "rejected thought has foreign pack/world/fold");
            let Some(prompt)=record.cursor.cold_catalog_root(&unit.tree)? else {continue};
            let obs=record.observation;
            if !obs.emission.stop_reason.is_some_and(|r|r.is_censored()) {continue;}
            let [lo,hi]=obs.emission.span_tokens.context("censored thought lacks measured cursor range")?;
            ensure!(obs.requested_bank==CartridgeBank::ThinkingStance && obs.resolved_bank==CartridgeBank::Base
                && obs.thinking_token_ids.get(..lo)==Some(&opening) && hi==obs.thinking_token_ids.len()
                && obs.thinking_token_ids.get(lo..hi)==Some(&obs.emission.token_ids) && hi>lo,
                "rejected cold prefix does not end at a genuine budget-censored thought");
            let mut spans:Vec<CaptureBankSpan>=Vec::new();
            let mut prompt_wire=String::new();
            for s in obs.history_spans {
                match s.kind {
                    EpisodeSpanKind::EnvironmentSocket{..}=>(),
                    EpisodeSpanKind::UserPromptSegment{..}=>prompt_wire.push_str(&s.text),
                    _=>anyhow::bail!("rejected cold root has inherited assistant or tool history"),
                }
                ensure!(s.resolved_bank==CartridgeBank::Base && !s.token_ids.is_empty()
                    && tokenizer.tok_env().tok_trie().decode(&s.token_ids)==s.text.as_bytes(),
                    "rejected cold root differs from its observed stock BPE history");
                if let Some(end)=spans.last_mut().filter(|x|x.requested_bank==s.requested_bank) {
                    end.token_ids.extend(s.token_ids);
                } else {
                    spans.push(CaptureBankSpan{bank:s.resolved_bank,requested_bank:s.requested_bank,token_ids:s.token_ids});
                }
            }
            ensure!(prompt_wire==portia_runtime::format_task_user_prompt_envelope(prompt,None),"rejected cold attempt differs from the authenticated user task");
            spans.push(CaptureBankSpan{bank:obs.resolved_bank,requested_bank:obs.requested_bank,token_ids:opening.clone()});
            rows.push((unit.fold.world_id,spans));
        }
        Ok(rows)
    }
}
