//! Structured per-episode forensic packet pairing `EpisodeReplayTape`, `WorktreePosture` trace,
//! salvaged `model.patch`, verifier output, and optional `visit48` `.safetensors` sidecar path.

use super::finalizer::FinalizedPatchReceipt;
use super::verifier::GymVerifierReceipt;
use portia_exo::{ExoEpisodeState, ExoEpistemicState, ExoToolOutcome};
use portia_runtime::EpisodeReplayTape;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Complete post-episode diagnostic record written to `--failures-jsonl` / `--out-json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GymEpisodeForensicPacket {
    pub task_id: String,
    pub turns_executed: u32,
    pub final_epistemic_state: ExoEpistemicState,
    pub patch_receipt: FinalizedPatchReceipt,
    pub verifier_receipt: Option<GymVerifierReceipt>,
    pub visit48_sidecar_path: Option<PathBuf>,
    pub replay_tape: Option<EpisodeReplayTape<ExoToolOutcome, ExoEpisodeState>>,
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
        turns_executed,
        final_epistemic_state: final_state,
        patch_receipt,
        verifier_receipt,
        visit48_sidecar_path,
        replay_tape: None,
    }
}
