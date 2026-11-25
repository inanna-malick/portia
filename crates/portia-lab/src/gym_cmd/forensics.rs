//! Structured per-episode forensic packet pairing `EpisodeReplayTape`, `ActorTurnStreamRecord`
//! trace, `WorktreePosture`, salvaged `model.patch`, verifier output, optional `visit48`
//! `.safetensors` sidecar path, and optional `t - 1` `SiblingMiningReceipt`.

use super::finalizer::FinalizedPatchReceipt;
use super::trace_deck::SiblingMiningReceipt;
use super::verifier::GymVerifierReceipt;
use portia_core::machine::PrefillReply;
use portia_core::relay::protocol::ExoIsaTurnOutput;
use portia_core::relay::{PenSpanRecord, RelayPhase};
use portia_exo::scheduler::ActorTurnStreamRecord;
use portia_exo::{
    ContextNode, ContextTree, ExoEpisodeState, ExoEpistemicState, ExoToolOutcome,
};
use portia_runtime::{EpisodeReplayTape, ExecActionReply, RecordedEffectReply};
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub actor_turn_records: Vec<ActorTurnStreamRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sibling_mining: Option<SiblingMiningReceipt>,
}

/// Reconstruct a deterministic [`EpisodeReplayTape`] from a completed root [`ContextTree`] so
/// `GymEpisodeForensicPacket.replay_tape` is populated (`Some(...)`) for offline CPU inspection.
#[must_use]
pub fn build_replay_tape_from_context_tree(
    context_tree: &ContextTree,
    final_epistemic: &ExoEpistemicState,
) -> EpisodeReplayTape<ExoToolOutcome, ExoEpisodeState> {
    let mut entries = Vec::new();
    let final_env_snapshot = ExoEpisodeState::new(final_epistemic.clone(), context_tree.clone());

    for child in &context_tree.children {
        match &child.label {
            ContextNode::Byte0System { tokens, .. }
            | ContextNode::UserGoal { tokens, .. }
            | ContextNode::FoldedSection { tokens, .. }
            | ContextNode::PinnedFileExcerpt { tokens, .. } => {
                entries.push(RecordedEffectReply::Prefill(PrefillReply {
                    token_ids: tokens.as_slice().to_vec(),
                    ..PrefillReply::default()
                }));
            }
            ContextNode::TurnRecord(turn_node) => {
                let spans: Vec<PenSpanRecord> = if turn_node.action_spans.is_empty() {
                    vec![PenSpanRecord {
                        step_index: 0,
                        phase: RelayPhase::TurnComplete,
                        pen: turn_node.action_pen,
                        producer_bank: Some(turn_node.action_bank),
                        consumer_bank: turn_node.action_bank,
                        text: turn_node.action_wire_text.clone(),
                        token_ids: turn_node.action_tokens.as_slice().to_vec(),
                    }]
                } else {
                    turn_node
                        .action_spans
                        .iter()
                        .enumerate()
                        .map(|(idx, rs)| PenSpanRecord {
                            step_index: idx,
                            phase: if idx + 1 == turn_node.action_spans.len() {
                                RelayPhase::TurnComplete
                            } else {
                                RelayPhase::PayloadBody
                            },
                            pen: rs.pen,
                            producer_bank: Some(rs.bank),
                            consumer_bank: rs.bank,
                            text: String::new(),
                            token_ids: rs.token_ids.as_slice().to_vec(),
                        })
                        .collect()
                };
                entries.push(RecordedEffectReply::GenerateSpan(ExoIsaTurnOutput {
                    channel: turn_node.call.channel(),
                    pre_plan_channel: None,
                    orient_thinking_md: turn_node
                        .retained_thinking_md
                        .clone()
                        .unwrap_or_default(),
                    plan_section_md: None,
                    raw_payload: turn_node.raw_payload.clone(),
                    injected_hud: None,
                    thinking_truncated: false,
                    payload_truncated: false,
                    spans,
                    seq_len_after: turn_node.action_tokens.as_slice().len(),
                    captured_sites: Default::default(),
                    l23_clause_attn_mass: Vec::new(),
                    v41_whitened_max_lag4_cos: None,
                    visit41_anchor_id: None,
                    states_blob_sha256: None,
                    opcode_logits_13: Default::default(),
                }));
                entries.push(RecordedEffectReply::ExecAction(ExecActionReply {
                    env_state: final_env_snapshot.clone(),
                    observation: turn_node.outcome.clone(),
                }));
                if !turn_node.obs_tokens.as_slice().is_empty() {
                    entries.push(RecordedEffectReply::Prefill(PrefillReply {
                        token_ids: turn_node.obs_tokens.as_slice().to_vec(),
                        ..PrefillReply::default()
                    }));
                }
            }
            ContextNode::RootSession => {}
        }
    }
    EpisodeReplayTape(entries)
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
        actor_turn_records: Vec::new(),
        sibling_mining: None,
    }
}
