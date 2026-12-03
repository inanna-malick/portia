//! Failed attempts share the physical reference source with their successful retries.
use super::super::{
    harvester::evidence::RejectedThinkingSite, procedural::CalibrationWorldFingerprint,
};
use super::{Checkpoints, File, ProceduralHarvestWorkUnit};
use anyhow::{ensure, Context, Result};
use portia_compiler::cartridge_compile::gpu_fit::EvidenceFold;
use portia_core::bpe::QwenThinkingTokens;
use portia_runtime::{
    CalibrationError, CalibrationThoughtEmission, RejectedThinkingObservation, RuntimeError, SessionRunError,
};
use serde::Serialize;
use serde_json::value::RawValue;
use sha2::{Digest, Sha256};
use std::io::{ErrorKind, Write};

#[derive(Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum ThinkingFailure {
    Session { reason: SessionRunError },
    WireBoundary { detail: String },
}

impl ThinkingFailure {
    fn is_censored_open_body(&self, emission: &CalibrationThoughtEmission, tokens: QwenThinkingTokens) -> bool {
        matches!(self, Self::Session { reason: SessionRunError::TokenBudgetExceeded {
            tokens_generated, token_budget, phase_at_exhaustion, ..
        }} if phase_at_exhaustion == "ThinkingBody" && *tokens_generated == *token_budget
            && *tokens_generated == emission.token_ids.len() && *token_budget > 0)
            && emission.stop_reason.is_some_and(|reason| reason.is_censored()
                && matches!(tokens.checked_raw_body(&emission.text, &emission.token_ids, reason), Ok(None)))
    }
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
    failure: ThinkingFailure,
    message: String,
}

impl Checkpoints {
    pub(in crate::nursery_cmd::oracle_capture) fn record_rejected_thinking(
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
            ThinkingFailure::Session { reason: reason.clone() }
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
        let dir = self.dir.join("rejected");
        std::fs::create_dir_all(&dir)?;
        File::open(&self.dir)?.sync_all()?;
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
        tokens: QwenThinkingTokens,
    ) -> Result<Vec<(u32,Vec<portia_compiler::lowering::CaptureBankSpan>)>> {
        use portia_compiler::lowering::CaptureBankSpan;
        use portia_core::CartridgeBank;
        use portia_runtime::EpisodeSpanKind;
        #[derive(serde::Deserialize)]
        struct Stored {
            schema:String, source_sha256:String, source:Box<RawValue>,worker_sha256:String,
            unit_index:usize,unit_sha256:String,world:serde_json::Value,fold:EvidenceFold,
            cursor:RejectedThinkingSite, observation:RejectedThinkingObservation, failure:ThinkingFailure,
        }
        let dir=self.dir.join("rejected");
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
            ensure!(record.source_sha256 == self.identity
                && record.schema=="portia.calibration.rejected_thinking.v1"
                && format!("{:x}",Sha256::digest(record.source.get().as_bytes())) == self.identity
                && self.worker_slots.values().any(|s|s==&record.worker_sha256)
                && self.units.get(record.unit_index)==Some(&record.unit_sha256),"unbound rejected thinking worker/source");
            let unit=units.get(record.unit_index).context("rejected tree outside the current harvest")?;
            ensure!(serde_json::to_value(&unit.fold)?==record.world && record.fold==unit.fold.fold(),
                "rejected thought has foreign pack/world/fold");
            let Some(prompt)=record.cursor.cold_catalog_root(&unit.tree)? else {continue};
            let obs=record.observation;
            if !record.failure.is_censored_open_body(&obs.emission, tokens) {continue;}
            let trie = tokenizer.tok_env().tok_trie();
            ensure!(obs.emission.token_ids.iter().all(|&id| (id as usize) < trie.vocab_size()),
                "rejected thought contains an unknown token");
            super::super::harvester::tape::verify_display(
                &mut Vec::new(), &trie.decode(&obs.emission.token_ids), &obs.emission.text, false,
            )?;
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


#[cfg(test)]
mod tests {
    use super::*;
    use portia_core::GenerationStopReason;

    #[test]
    fn rejected_wire_boundaries_and_worker_overruns_never_supply_cold_censor_evidence() {
        let tokens = QwenThinkingTokens::QWEN35;
        let budget_failure = |generated| ThinkingFailure::Session {
            reason: SessionRunError::TokenBudgetExceeded {
                tokens_generated: generated, token_budget: 3,
                phase_at_exhaustion: "ThinkingBody".into(), partial_text: String::new(),
            },
        };
        let mut emission = CalibrationThoughtEmission {
            stop_reason: Some(GenerationStopReason::LengthCapCensored), span_tokens: Some([4, 7]),
            token_ids: vec![1, 2, 3], text: "abc".into(),
        };
        assert!(budget_failure(3).is_censored_open_body(&emission, tokens));
        assert!(!ThinkingFailure::WireBoundary { detail: "reserved token".into() }.is_censored_open_body(&emission, tokens));
        assert!(!budget_failure(4).is_censored_open_body(&emission, tokens));
        assert!(!budget_failure(2).is_censored_open_body(&emission, tokens));
        for text in ["a</think>", "a</think>trailing", "a<|im_end|>"] {
            emission.text = text.into();
            assert!(!budget_failure(3).is_censored_open_body(&emission, tokens));
        }
        emission.text = "abc".into();
        emission.token_ids[2] = tokens.think_close;
        assert!(!budget_failure(3).is_censored_open_body(&emission, tokens));
    }
}
