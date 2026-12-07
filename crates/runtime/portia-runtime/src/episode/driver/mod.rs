//! Thin generic interpreters (`drive_episode_sync`, `drive_episode_async`, `drive_episode_replay`,
//! `replay_episode_from_tape`) and algebraic [`EpisodeReplayTape`] over [`super::coalgebra::EpisodeStep`]
//! (`ADR-05`, `ADR-11`: `Logic ⊥ Driver`).

use super::coalgebra::{
    EpisodeEnvCoalgebra, EpisodeStep, ExecActionDemand, ExecActionReply, ReplayFromSnapshotReply,
    SpliceKvSlotReply,
};
use super::types::SessionResetPolicy;
use super::SessionSummaryReceipt;
use crate::env::{AskWidgetKind, EpisodeObservation};
use crate::error::{Result, RuntimeError};
use crate::stdio_client::{CaptureRequest, CaptureValues, WorkerTransport};
use crate::wire::{EpisodeSpanKind, EpisodeWireSpan};
use portia_core::exo::ExoSpliceReceipt;
use portia_core::machine::{
    ConsumeTokenReply, GenerateSpanDemand, GenerateSpanReply, IndexedContinuation, PrefillDemand,
    PrefillReply, SampleTokenReply,
};
use portia_core::relay::protocol::{ExoIsaTurnOutput, WireProtocol};
use portia_core::relay::{CompletedRelayTurn, PenSpanRecord, RelayPhase};
use portia_core::{
    CartridgeBank, ExoChannel, GrammarCartridgeSpec, SessionInterruptReply, TOK_END_MESSAGE,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::future::Future;

/// Single external GPU, sandbox, or operator reply recorded along an [`EpisodeStep`] execution (`ADR-11`).
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "effect", content = "reply", rename_all = "snake_case")]
pub enum RecordedEffectReply<Obs, EnvState> {
    Prefill(PrefillReply),
    SqlPrefill {
        demand: portia_core::machine::PrefillDemand,
        reply: PrefillReply,
    },
    SampleToken(SampleTokenReply),
    ConsumeToken(ConsumeTokenReply),
    /// Historical tapes carried only the worker reply.
    GenerateSpan(GenerateSpanReply),
    BoundGenerateSpan {
        binding: ExoGenerationBinding,
        reply: GenerateSpanReply,
    },
    ReplayFromSnapshot(ReplayFromSnapshotReply),
    SpliceKvSlot(SpliceKvSlotReply),
    ExecAction {
        #[serde(default, deserialize_with = "ActionWitness::read_present", skip_serializing_if = "Option::is_none")]
        witness: Option<ActionWitness>,
        env_state: EnvState,
        observation: Obs,
    },
    SuspendedAsk {
        ui_turn_index: usize,
        widget: AskWidgetKind,
        prompt: String,
        reply: SessionInterruptReply,
    },
    /// Historical tapes stored only the operator's reply.
    Interrupt(SessionInterruptReply),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExoGenerationBinding {
    effort: portia_core::exo::TmlReasoningEffort,
    sampling: portia_core::exo::ExoSamplingParams,
    wire_profile: portia_core::exo::ExoWireProfile,
    thinking_budget_policy: portia_core::ThinkingBudgetPolicy,
    orient_budget: usize,
    branch_budgets: BTreeMap<ExoChannel, (Option<usize>, usize)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    turn_actuation: Option<portia_core::exo::ExoTurnActuationWire>,
}

impl ExoGenerationBinding {
    fn for_reply(req: &GenerateSpanDemand, reply: &GenerateSpanReply) -> Self {
        // Sibling completion can remove a dormant opcode from the live action set
        // between two turns on this actor's tape. Bind both executed channels
        // when a plan pivots to a different payload.
        let branch_budgets = req.branches.iter()
            .filter(|branch| branch.channel == reply.channel || Some(branch.channel) == reply.pre_plan_channel)
            .map(|branch| {
                let plan = branch.plan_gear_shift.as_ref().map(|gear| gear.max_plan_tokens);
                (branch.channel, (plan, branch.max_payload_tokens))
            })
            .collect();
        Self {
            effort: req.effort,
            sampling: req.sampling.clone(),
            wire_profile: req.wire_profile,
            thinking_budget_policy: req.thinking_budget_policy,
            orient_budget: req.max_orient_thinking_tokens,
            branch_budgets,
            turn_actuation: req.turn_actuation.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionWitness {
    ui_turn_index: usize,
    mode: serde_json::Value,
    #[serde(deserialize_with = "portia_core::exo::tml_v0::deserialize_strict_json_value")]
    action: serde_json::Value,
    interrupt_reply: Option<SessionInterruptReply>,
}

impl ActionWitness {
    fn read_present<'de, D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Option<Self>, D::Error> {
        Self::deserialize(deserializer).map(Some)
    }

    fn new<P: WireProtocol>(
        ui_turn_index: usize,
        turn: &CompletedRelayTurn<P>,
        interrupt: Option<&SessionInterruptReply>,
    ) -> Result<Self> {
        Ok(Self {
            ui_turn_index,
            mode: serde_json::to_value(turn.mode)?,
            action: serde_json::to_value(&turn.action)?,
            interrupt_reply: interrupt.cloned(),
        })
    }

    fn mismatched_field<P: WireProtocol>(
        &self,
        req: &ExecActionDemand<P>,
    ) -> Result<Option<&'static str>> {
        Ok(if self.ui_turn_index != req.ui_turn_index {
            Some("ui_turn_index")
        } else if self.mode != serde_json::to_value(req.completed_turn.mode)? {
            Some("mode")
        } else if self.action != serde_json::to_value(&req.completed_turn.action)?
            || P::Action::deserialize(&self.action).as_ref().ok()
                != Some(&req.completed_turn.action)
        {
            Some("action")
        } else if self.interrupt_reply != req.interrupt_reply {
            Some("interrupt_reply")
        } else {
            None
        })
    }
}

/// Serializable effect-reply tape allowing any live GPU + Docker episode to replay deterministically
/// through the pure [`EpisodeStep`] coalgebra in `< 2 ms` on CPU (`ADR-11`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EpisodeReplayTape<Obs, EnvState>(pub Vec<RecordedEffectReply<Obs, EnvState>>);

impl<Obs, EnvState> EpisodeReplayTape<Obs, EnvState> {
    pub fn record_generate_span(&mut self, req: &GenerateSpanDemand, reply: GenerateSpanReply) {
        let binding = ExoGenerationBinding::for_reply(req, &reply);
        self.0.push(RecordedEffectReply::BoundGenerateSpan { binding, reply });
    }

    pub fn record_exec_action<P: WireProtocol>(
        &mut self,
        ui_turn_index: usize,
        turn: &CompletedRelayTurn<P>,
        interrupt: Option<&SessionInterruptReply>,
        reply: ExecActionReply<Obs, EnvState>,
    ) -> Result<()>
    where
        Obs: EpisodeObservation<P>,
    {
        super::validate_action_observation(turn, &reply.observation, interrupt, ui_turn_index)?;
        self.0.push(RecordedEffectReply::ExecAction {
            witness: Some(ActionWitness::new(ui_turn_index, turn, interrupt)?),
            env_state: reply.env_state,
            observation: reply.observation,
        });
        Ok(())
    }

    #[must_use]
    pub const fn new() -> Self {
        Self(Vec::new())
    }
}

impl<Obs, EnvState> Default for EpisodeReplayTape<Obs, EnvState> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests;

mod worker_effects;
use worker_effects::{
    execute_worker_generate_span, execute_worker_prefill, reconstruct_span_reply_from_wire,
};
mod live;
pub use live::{drive_episode_async, drive_episode_sync};
mod replay;
pub use replay::{drive_episode_replay, replay_episode_from_tape};
