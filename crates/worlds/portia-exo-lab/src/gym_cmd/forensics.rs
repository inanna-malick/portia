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
    #[serde(default, skip_serializing_if = "Option::is_none")]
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sibling_mining: Option<SiblingMiningReceipt>,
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
        sibling_mining: None,
    }
}
