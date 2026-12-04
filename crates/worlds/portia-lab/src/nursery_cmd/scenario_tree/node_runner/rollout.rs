//! Source-bound room transcripts from live calibration workers.
use super::super::ScenarioNodeReceipt;
use anyhow::{ensure, Context, Result};
use portia_arch::{model_identity::RuntimeProvenance, wire::deployment::InstalledSubstrate};
use portia_runtime::{EpisodeSpanKind, EpisodeWireSpan};
use std::{borrow::Cow, collections::{BTreeMap, BTreeSet}, path::PathBuf};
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
    think_close: u32,
    legacy_local_sha256: Option<String>,
}

impl RecordedSqlSource {
    /// The path reported by an SSH worker names a directory on that worker's host.
    /// Local slots share one file inventory; remote slots return the same native descriptor.
    pub(in crate::nursery_cmd) fn acquire(worker: &mut impl crate::nursery_cmd::oracle_capture::CaptureWorker,
        local: &mut BTreeMap<PathBuf, InstalledSubstrate>) -> Result<(Self, InstalledSubstrate)> {
        let provenance = worker.provenance();
        if worker.is_http() {
            // Export verifies chunk offsets, length and SHA-256 against this physical producer.
            worker.effective_tokenizer_json()?;
        }
        let installed = if worker.is_remote() {
            worker.measured_installed_substrate().context("remote rollout requires the original worker's installed checkpoint fingerprint")?
        } else {
            let path = provenance.resolved_model_path.as_deref().context("rollout worker lacks an installed checkpoint path")?;
            let path = std::fs::canonicalize(path).with_context(|| format!("opening local rollout checkpoint {path}"))?;
            match local.entry(path) {
                std::collections::btree_map::Entry::Occupied(entry) => entry.get().clone(),
                std::collections::btree_map::Entry::Vacant(entry) => {
                    let descriptor = InstalledSubstrate::read(entry.key())?;
                    entry.insert(descriptor).clone()
                }
            }
        };
        let source = Self::measure_at(&provenance, &installed, worker.is_remote())?;
        Ok((source, installed))
    }

    pub(in crate::nursery_cmd) fn verify_current_worker(&self, worker: &RuntimeProvenance, installed: &InstalledSubstrate) -> Result<()> {
        ensure!(self == &Self::measure_at(worker, installed, self.legacy_local_sha256.is_none())?, "rollout worker changed acquisition source after capture registration");
        Ok(())
    }

    /// Bind a locally opened checkpoint to its worker hello.
    pub fn measure(worker: &RuntimeProvenance, installed: &InstalledSubstrate) -> Result<Self> {
        Self::measure_at(worker, installed, false)
    }

    fn measure_at(worker: &RuntimeProvenance, installed: &InstalledSubstrate, remote: bool) -> Result<Self> {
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
        let physical = (
            &installed.sha256, hello, effective, &worker.checkpoint_revision,
            worker.cartridge_mounted, &worker.cartridge_sha256, &worker.device,
        );
        let sha256 = digest(b"portia.sql_rollout_source.worker-measured.v2\0", &physical)?;
        // Prior reports opened a path on the coordinator. A remote replay cannot
        // certify that this path addressed the original worker's checkpoint.
        let legacy_local_sha256 = if remote { None } else {
            Some(digest(b"portia.sql_rollout_source.v1\0", &physical)?)
        };
        Ok(Self {
            sha256,
            wire_style: worker.qwen_turn_wire_style(),
            legacy_local_sha256,
            think_close: worker.qwen_thinking_tokens().think_close,
        })
    }
}

/// Convert UI turn indices to offsets in the room, including its final unfinished turn.
pub(super) fn forced_turn_offsets(spans: &[EpisodeWireSpan], depth: usize, completed: usize) -> Result<BTreeSet<usize>> {
    use portia_core::{relay::RelayPhase, CartridgeBank, PenOwner};
    let mut offsets = BTreeSet::new();
    for span in spans {
        let close_turn = match span.kind {
            EpisodeSpanKind::AssistantRelaySpan { turn_index, phase: RelayPhase::ThinkingBody, .. }
                if span.pen == PenOwner::HarnessPen => Some(turn_index),
            _ => None,
        };
        ensure!(span.thinking_budget_forced == close_turn.is_some(),
            "forced thinking marker differs from the acknowledged harness pen");
        if let Some(turn) = close_turn {
            ensure!(span.requested_bank == CartridgeBank::ThinkingStance
                && matches!(span.resolved_bank, CartridgeBank::Base | CartridgeBank::ThinkingStance)
                && span.producer_bank.is_none() && span.text == "</think>" && span.token_ids.len() == 1,
                "invalid forced thinking close span");
            let offset = turn.checked_sub(depth).context("forced close predates room")?;
            ensure!(offset <= completed && offsets.insert(offset), "forced close outside room or repeated");
        }
    }
    Ok(offsets)
}

/// The executing room's own acknowledged spans, including partially completed live rooms.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordedSqlRoom {
    pub provenance_sha256: String,
    /// Chronological worker acknowledgements, including in-flight thinking on an aborted turn.
    pub spans: Vec<EpisodeWireSpan>,
    /// Room-local committed KV history, with private thinking folded out.
    pub settled_spans: Vec<EpisodeWireSpan>,
    pub transcript_sha256: String,
}

impl RecordedSqlRoom {
    fn transcript(
        receipt: &ScenarioNodeReceipt,
        source: &RecordedSqlSource,
        provenance_sha256: &str,
        spans: &[EpisodeWireSpan],
        settled_spans: &[EpisodeWireSpan],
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
            spans.iter().chain(settled_spans).all(|s| s.captured_layers.is_empty()
                && s.captured_sites.is_empty()
                && (s.text.is_empty() || !s.token_ids.is_empty())),
            "rollout spans require acknowledged token IDs and no activation overrides"
        );
        let forced = forced_turn_offsets(spans, receipt.depth, receipt.turns_executed)?;
        ensure!(receipt.turns.iter().enumerate().all(|(index, turn)| turn.thinking_budget_forced == forced.contains(&index))
            && receipt.unfinished_thinking_budget_forced == forced.contains(&receipt.turns_executed),
            "room thinking budget telemetry differs from acknowledged spans");
        ensure!(forced.is_empty() || (source.wire_style == portia_core::QwenTurnWireStyle::PostThinkDirect
            && spans.iter().filter(|s| s.thinking_budget_forced).all(|s| s.token_ids == [source.think_close])),
            "forced thinking close differs from the measured Post worker");
        digest(
            b"portia.sql_rollout_room.v2\0",
            &(
                bank_sha256,
                provenance_sha256,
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
                (spans, settled_spans),
            ),
        )
    }

    pub fn seal(
        receipt: &ScenarioNodeReceipt,
        source: &RecordedSqlSource,
        spans: Vec<EpisodeWireSpan>,
        settled_spans: Vec<EpisodeWireSpan>,
        bank_sha256: &str,
    ) -> Result<Self> {
        let transcript_sha256 = Self::transcript(receipt, source, &source.sha256, &spans, &settled_spans, bank_sha256)?;
        Ok(Self {
            provenance_sha256: source.sha256.clone(),
            spans,
            settled_spans,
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
            self.provenance_sha256 == source.sha256 || source.legacy_local_sha256.as_ref() == Some(&self.provenance_sha256),
            "rollout measured source differs from replay worker"
        );
        ensure!(
            self.transcript_sha256 == Self::transcript(receipt, source, &self.provenance_sha256, &self.spans, &self.settled_spans, bank_sha256)?,
            "rollout transcript digest differs from its observed room, actions or wire"
        );
        Ok(())
    }

    /// Old unsealed Qwen reports could record an absent core bank by its
    /// requested name. Verify the original transcript against the same
    /// physical source before projecting those aliases onto effective Base.
    pub(in crate::nursery_cmd) fn verified_replay_spans(
        &self,
        receipt: &ScenarioNodeReceipt,
        source: &RecordedSqlSource,
        bank_sha256: &str,
        policy: &portia_core::relay::BankResolutionPolicy,
    ) -> Result<Cow<'_, [EpisodeWireSpan]>> {
        use portia_core::{relay::{BankResolutionPolicy, RelayPhase}, CartridgeBank};
        self.verify(receipt, source, bank_sha256)?;
        let BankResolutionPolicy::MeasuredManifest(available) = policy else {
            return Ok(Cow::Borrowed(&self.spans));
        };
        let legacy_alias = |bank| matches!(bank, CartridgeBank::OrientTrunk | CartridgeBank::ModePayload(_))
            && !available.contains(&bank);
        let mut spans = Cow::Borrowed(self.spans.as_slice());
        for (index, span) in self.spans.iter().enumerate() {
            let EpisodeSpanKind::AssistantRelaySpan { phase, .. } = span.kind else {
                continue;
            };
            let resolve_consumer = span.resolved_bank == span.requested_bank && legacy_alias(span.requested_bank);
            let requested_producer = match phase {
                RelayPhase::ModeLabel => Some(CartridgeBank::OrientTrunk),
                RelayPhase::PayloadBody => span.inferred_mode.map(CartridgeBank::ModePayload),
                _ => None,
            };
            let resolve_producer = requested_producer == span.producer_bank
                && requested_producer.is_some_and(legacy_alias);
            if resolve_consumer || resolve_producer {
                let physical = &mut spans.to_mut()[index];
                if resolve_consumer {
                    physical.resolved_bank = CartridgeBank::Base;
                }
                if resolve_producer {
                    physical.producer_bank = Some(CartridgeBank::Base);
                }
            }
        }
        Ok(spans)
    }
}

#[cfg(feature = "test-support")]
pub(crate) mod test_support {
    use super::{RecordedSqlRoom, RecordedSqlSource};
    use crate::nursery_cmd::scenario_tree::{BucketStats, ScenarioNodeReceipt, StratifiedBucketAccumulator};
    use anyhow::{Context, Result};
    use portia_arch::{model_identity::RuntimeProvenance, wire::deployment::InstalledSubstrate};
    use portia_core::{relay::BankResolutionPolicy, QwenTurnWireStyle};
    use portia_runtime::{EpisodeWireSpan, StdioQwenWorkerClient};
    use std::{borrow::Cow, collections::BTreeMap, path::PathBuf};

    pub fn acquire_rollout_source(
        worker: &mut StdioQwenWorkerClient,
        local: &mut BTreeMap<PathBuf, InstalledSubstrate>,
    ) -> Result<(RecordedSqlSource, InstalledSubstrate)> {
        RecordedSqlSource::acquire(worker, local)
    }

    pub fn verify_rollout_source(
        source: &RecordedSqlSource, worker: &RuntimeProvenance, installed: &InstalledSubstrate,
    ) -> Result<()> {
        source.verify_current_worker(worker, installed)
    }

    pub fn rollout_source_identity(source: &RecordedSqlSource) -> (&str, QwenTurnWireStyle, u32) {
        (&source.sha256, source.wire_style, source.think_close)
    }

    pub fn post_think_rollout_source(source: &RecordedSqlSource) -> RecordedSqlSource {
        RecordedSqlSource { wire_style: QwenTurnWireStyle::PostThinkDirect, ..source.clone() }
    }

    pub fn legacy_rollout_room(receipt: &ScenarioNodeReceipt, source: &RecordedSqlSource,
        sealed: &RecordedSqlRoom, bank: &str,
    ) -> Result<RecordedSqlRoom> {
        let mut legacy = sealed.clone();
        legacy.provenance_sha256 = source.legacy_local_sha256.clone().context("expected local rollout")?;
        legacy.transcript_sha256 = RecordedSqlRoom::transcript(
            receipt, source, &legacy.provenance_sha256, &legacy.spans, &legacy.settled_spans, bank,
        )?;
        Ok(legacy)
    }

    pub fn replay_spans<'a>(seal: &'a RecordedSqlRoom, receipt: &ScenarioNodeReceipt,
        source: &RecordedSqlSource, bank: &str, policy: &BankResolutionPolicy,
    ) -> Result<Cow<'a, [EpisodeWireSpan]>> {
        seal.verified_replay_spans(receipt, source, bank, policy)
    }

    pub fn thinking_budget_counts<'a>(receipts: impl IntoIterator<Item = &'a ScenarioNodeReceipt>)
        -> (BucketStats, BTreeMap<usize, BucketStats>) {
        let mut counts = StratifiedBucketAccumulator::default();
        for receipt in receipts {
            counts.record(receipt);
        }
        (counts.overall, counts.by_depth)
    }
}

#[cfg(test)]
mod tests;
