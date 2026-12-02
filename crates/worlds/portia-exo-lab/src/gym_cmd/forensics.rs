//! Structured per-episode forensic packet pairing causal `ActorScheduler` `EpisodeReplayTape`s,
//! `ActorTurnStreamRecord` trace, `WorktreePosture`, salvaged `model.patch`, verifier output,
//! optional `visit48` `.safetensors` sidecar path, and optional `t - 1` `SiblingMiningReceipt`.

use super::finalizer::FinalizedPatchReceipt;
use super::trace_deck::SiblingMiningReceipt;
use super::verifier::GymVerifierReceipt;
use portia_core::relay::BankResolutionPolicy;
use portia_exo::scheduler::{replay_episode_tape_on_cpu, ActorTurnStreamRecord, SchedulerError};
use portia_exo::{
    ActorId, ExoEpisodeState, ExoEpistemicState, ExoToolOutcome, HarnessInternalError,
};
use portia_runtime::{EpisodeReplayTape, EpisodeWireSpan, SessionSummaryReceipt};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Complete post-episode diagnostic record written to `--failures-jsonl` / `--out-json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GymEpisodeForensicPacket {
    pub task_id: String,
    #[serde(
        flatten,
        serialize_with = "serialize_episode_id",
        deserialize_with = "deserialize_attempt_id"
    )]
    pub episode_id: Option<String>,
    pub turns_executed: u32,
    pub final_epistemic_state: ExoEpistemicState,
    pub patch_receipt: FinalizedPatchReceipt,
    pub verifier_receipt: Option<GymVerifierReceipt>,
    pub visit48_sidecar_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_root_episode_state: Option<ExoEpisodeState>,
    #[serde(flatten, with = "replay_tapes")]
    pub episode_replay_tapes:
        BTreeMap<ActorId, EpisodeReplayTape<ExoToolOutcome, ExoEpisodeState>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub actor_turn_records: Vec<ActorTurnStreamRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aborted_attempts: Vec<portia_exo::scheduler::AbortedActorTurn>,
    #[serde(default)]
    pub termination_counts: BTreeMap<portia_core::exo::ExoTurnTerminationKind, u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sibling_mining: Option<SiblingMiningReceipt>,
}

/// Older trace and ledger writers used all three names for the same attempt.
/// Accept multiple copies only when their nonempty values agree.
pub(crate) fn consistent_attempt_id<'a>(
    ids: impl IntoIterator<Item = Option<&'a str>>,
) -> Result<Option<&'a str>, String> {
    let mut values = ids
        .into_iter()
        .flatten()
        .map(str::trim)
        .filter(|id| !id.is_empty());
    let first = values.next();
    if let Some(first) = first {
        if let Some(other) = values.find(|&id| id != first) {
            return Err(format!("conflicting attempt IDs {first:?} and {other:?}"));
        }
    }
    Ok(first)
}

pub(crate) fn deserialize_attempt_id<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    #[derive(Deserialize)]
    struct AttemptIds {
        episode_id: Option<String>,
        attempt_id: Option<String>,
        run_id: Option<String>,
    }
    let ids = AttemptIds::deserialize(deserializer)?;
    consistent_attempt_id([
        ids.episode_id.as_deref(),
        ids.attempt_id.as_deref(),
        ids.run_id.as_deref(),
    ])
    .map(|id| id.map(str::to_owned))
    .map_err(serde::de::Error::custom)
}

fn serialize_episode_id<S: serde::Serializer>(
    id: &Option<String>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    use serde::ser::SerializeMap;
    let mut map = serializer.serialize_map(None)?;
    if let Some(id) = id {
        map.serialize_entry("episode_id", id)?;
    }
    map.end()
}

fn validate_packet_task_ids(
    packet_id: &str,
    envelope_id: Option<&str>,
    patch_id: Option<&str>,
    verifier_id: Option<&str>,
) -> Result<(), String> {
    if packet_id.trim().is_empty() {
        return Err("empty packet task_id".into());
    }
    for (source, id) in [
        ("envelope", envelope_id),
        ("patch receipt", patch_id),
        ("verifier receipt", verifier_id),
    ] {
        if let Some(id) = id {
            if id != packet_id {
                return Err(format!(
                    "{source} task_id {id:?} disagrees with packet task_id {packet_id:?}"
                ));
            }
        }
    }
    Ok(())
}

/// Resolve identity for ledger rows, partial forensic packets, and streamed turns.
pub(crate) fn trace_row_identity(
    envelope: &serde_json::Value,
) -> Result<(Option<&str>, Option<String>), serde_json::Error> {
    use serde::de::Error;
    let packet = envelope.get("episode").filter(|v| v.is_object());
    fn task_id(v: &serde_json::Value) -> Result<Option<&str>, serde_json::Error> {
        Option::<&str>::deserialize(&v["task_id"])
    }
    let outer_task = task_id(envelope)?;
    let inner_task = packet.map(task_id).transpose()?.flatten();
    let task = inner_task.or(outer_task);
    if let Some(task) = task {
        let payload = packet.unwrap_or(envelope);
        validate_packet_task_ids(
            task,
            outer_task,
            task_id(&payload["patch_receipt"])?,
            task_id(&payload["verifier_receipt"])?,
        )
        .map_err(serde_json::Error::custom)?;
    }
    let inner_attempt = packet.map(deserialize_attempt_id).transpose()?.flatten();
    let outer_attempt = deserialize_attempt_id(envelope)?;
    let attempt = consistent_attempt_id([inner_attempt.as_deref(), outer_attempt.as_deref()])
        .map_err(serde_json::Error::custom)?
        .map(str::to_owned);
    Ok((task, attempt))
}

// Older packets stored the root tape separately, sometimes under both names.
mod replay_tapes {
    use super::*;
    use serde::ser::SerializeMap;

    type Tape = EpisodeReplayTape<ExoToolOutcome, ExoEpisodeState>;

    #[derive(Deserialize)]
    struct StoredTapes {
        #[serde(default)]
        episode_replay_tapes: BTreeMap<ActorId, Tape>,
        root_replay_tape: Option<Tape>,
        replay_tape: Option<Tape>,
    }

    pub(super) fn serialize<S: serde::Serializer>(
        tapes: &BTreeMap<ActorId, Tape>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        if !tapes.is_empty() {
            map.serialize_entry("episode_replay_tapes", tapes)?;
        }
        map.end()
    }

    pub(super) fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BTreeMap<ActorId, Tape>, D::Error> {
        let stored = StoredTapes::deserialize(deserializer)?;
        let mut tapes = stored.episode_replay_tapes;
        if let Some(root) = stored.root_replay_tape.or(stored.replay_tape) {
            tapes.entry(ActorId::root()).or_insert(root);
        }
        Ok(tapes)
    }
}

impl GymEpisodeForensicPacket {
    pub(crate) fn record_attempts(&mut self, turns: Vec<ActorTurnStreamRecord>, aborted: Vec<portia_exo::scheduler::AbortedActorTurn>) {
        let mut counts = BTreeMap::new();
        for kind in turns.iter().map(|r| r.termination).chain(
            aborted.iter().map(|_| portia_core::exo::ExoTurnTerminationKind::ThinkingBudgetAborted)) {
            *counts.entry(kind).or_default() += 1;
        }
        self.actor_turn_records = turns;
        self.aborted_attempts = aborted;
        self.termination_counts = counts;
    }

    pub(crate) fn validate_task_id(&self, expected: Option<&str>) -> Result<(), String> {
        validate_packet_task_ids(
            &self.task_id,
            expected,
            Some(&self.patch_receipt.task_id),
            self.verifier_receipt.as_ref().map(|r| r.task_id.as_str()),
        )
    }

    pub fn root_tape(&self) -> Option<&EpisodeReplayTape<ExoToolOutcome, ExoEpisodeState>> {
        self.episode_replay_tapes.get(&ActorId::root())
    }

    /// Replay the recorded root causal [`EpisodeReplayTape`] offline on CPU in `< 2 ms` (`R-1`).
    pub fn replay_root_on_cpu(
        &self,
        bank_resolution: BankResolutionPolicy,
    ) -> Result<(ExoEpisodeState, SessionSummaryReceipt, Vec<EpisodeWireSpan>), SchedulerError> {
        let init_state = self.initial_root_episode_state.as_ref().ok_or_else(|| {
            SchedulerError::Harness(HarnessInternalError::InvalidStateTransition {
                detail: format!(
                    "forensic packet for task {:?} has no initial_root_episode_state",
                    self.task_id
                ),
            })
        })?;
        let tape = self.root_tape().ok_or_else(|| {
            SchedulerError::Harness(HarnessInternalError::InvalidStateTransition {
                detail: format!("forensic packet for task {:?} has no recorded root actor tape", self.task_id),
            })
        })?;
        Ok(replay_episode_tape_on_cpu(
            init_state,
            tape,
            bank_resolution,
        )?)
    }
}

#[must_use]
pub fn build_gym_forensic_packet(
    task_id: impl Into<String>,
    turns_executed: u32,
    final_state: ExoEpistemicState,
    patch_receipt: FinalizedPatchReceipt,
    verifier_receipt: Option<GymVerifierReceipt>,
    visit48_sidecar_path: Option<PathBuf>,
) -> GymEpisodeForensicPacket {
    GymEpisodeForensicPacket {
        task_id: task_id.into(),
        episode_id: None,
        turns_executed,
        final_epistemic_state: final_state,
        patch_receipt,
        verifier_receipt,
        visit48_sidecar_path,
        initial_root_episode_state: None,
        episode_replay_tapes: BTreeMap::new(),
        actor_turn_records: Vec::new(),
        termination_counts: BTreeMap::new(),
        aborted_attempts: Vec::new(),
        sibling_mining: None,
    }
}
