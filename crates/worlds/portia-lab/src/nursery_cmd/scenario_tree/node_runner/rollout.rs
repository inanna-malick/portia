//! Source-bound room transcripts from live calibration workers.
use super::super::ScenarioNodeReceipt;
use anyhow::{ensure, Context, Result};
use portia_arch::{model_identity::RuntimeProvenance, wire::deployment::InstalledSubstrate};
use portia_runtime::EpisodeWireSpan;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

fn digest(domain: &[u8], body: &impl Serialize) -> Result<String> {
    let mut hash = Sha256::new();
    hash.update(domain);
    serde_json::to_writer(&mut hash, body)?;
    Ok(format!("{:x}", hash.finalize()))
}

/// Measured once for a live worker slot and the actual installed checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedSqlSource {
    sha256: String,
    wire_style: portia_core::QwenTurnWireStyle,
}

impl RecordedSqlSource {
    pub fn measure(worker: &RuntimeProvenance, installed: &InstalledSubstrate) -> Result<Self> {
        ensure!(
            worker.actual_model_loaded && !worker.model_mismatch_override,
            "rollout requires an actual loaded worker with strict checkpoint identity"
        );
        let hello = worker
            .measured_hello
            .as_ref()
            .context("rollout worker lacks measured hello")?;
        hello.validate()?;
        installed.validate()?;
        ensure!(
            installed.files.get("config.json") == Some(&hello.config_sha256)
                && installed.worker_tokenizer_sha256 == hello.tokenizer_sha256,
            "rollout worker measured a different checkpoint config or tokenizer"
        );
        let effective = worker
            .effective_tokenizer_sha256
            .as_deref()
            .context("rollout worker lacks effective tokenizer")?;
        ensure!(
            portia_core::provenance::is_valid_sha256_hex(effective),
            "invalid rollout effective tokenizer digest"
        );
        let sha256 = digest(
            b"portia.sql_rollout_source.v1\0",
            &(
                &installed.sha256,
                hello,
                effective,
                &worker.checkpoint_revision,
                worker.cartridge_mounted,
                &worker.cartridge_sha256,
                &worker.device,
            ),
        )?;
        Ok(Self {
            sha256,
            wire_style: worker.qwen_turn_wire_style(),
        })
    }
}

/// The executing room's own acknowledged spans, including partially completed live rooms.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordedSqlRoom {
    pub provenance_sha256: String,
    pub spans: Vec<EpisodeWireSpan>,
    pub transcript_sha256: String,
}

impl RecordedSqlRoom {
    fn transcript(
        receipt: &ScenarioNodeReceipt,
        source: &RecordedSqlSource,
        spans: &[EpisodeWireSpan],
        bank_sha256: &str,
    ) -> Result<String> {
        ensure!(receipt.sql_socket_span.is_none(), "rollout room contains competing lean socket evidence");
        ensure!(
            receipt.wire_style == Some(source.wire_style),
            "rollout wire style differs from its worker"
        );
        ensure!(
            portia_core::provenance::is_valid_sha256_hex(bank_sha256),
            "invalid rollout calibration bank digest"
        );
        ensure!(
            receipt.turns_executed == receipt.turns.len(),
            "rollout public turn count differs from the receipt"
        );
        ensure!(
            receipt.turns.is_empty() || !spans.is_empty(),
            "rollout public turns lack a consumed wire"
        );
        ensure!(
            spans.iter().all(|s| s.captured_layers.is_empty()
                && s.captured_sites.is_empty()
                && (s.text.is_empty() || !s.token_ids.is_empty())),
            "rollout spans require acknowledged token IDs and no activation overrides"
        );
        digest(
            b"portia.sql_rollout_room.v1\0",
            &(
                bank_sha256,
                &source.sha256,
                receipt.episode_index,
                &receipt.tree_id,
                receipt.node_id,
                receipt.parent_node_id,
                receipt.depth,
                &receipt.user_prompt,
                &receipt.inherited_history,
                receipt.lineage,
                receipt.wire_style,
                receipt.kv_entry,
                receipt.completed_with_usable_poststate,
                receipt.turns_executed,
                &receipt.turns,
                spans,
            ),
        )
    }

    pub fn seal(
        receipt: &ScenarioNodeReceipt,
        source: &RecordedSqlSource,
        spans: Vec<EpisodeWireSpan>,
        bank_sha256: &str,
    ) -> Result<Self> {
        let transcript_sha256 = Self::transcript(receipt, source, &spans, bank_sha256)?;
        Ok(Self {
            provenance_sha256: source.sha256.clone(),
            spans,
            transcript_sha256,
        })
    }

    pub fn verify(
        &self,
        receipt: &ScenarioNodeReceipt,
        source: &RecordedSqlSource,
        bank_sha256: &str,
    ) -> Result<()> {
        ensure!(
            self.provenance_sha256 == source.sha256,
            "rollout measured source differs from replay worker"
        );
        ensure!(
            self.transcript_sha256 == Self::transcript(receipt, source, &self.spans, bank_sha256)?,
            "rollout transcript digest differs from its observed room, actions or wire"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests;
