//! Exact `CartridgeBank` & BPE span recording into `TwoPaneTuiState` for `ManagedSqlSubagent`.
//!
//! Tracks `Prefill:Schema`, `Prefill:User`, `OrientTrunk`, `ModePlan:<M>`, `ModePayload:<M>`,
//! `Prefill:ToolObs`, and `Base` spans alongside optional pre-MLP activation L2 norms.

use super::subagent::ManagedSqlSubagent;
use crate::driver::DriverObservation;
use crate::tui::state::ContextSpanKind;
use crate::tui::InteractionItem;
use crate::worker::{format_lotl_user_prompt_envelope, format_observation_wire_chunk};
use anyhow::Result;
use portia_core::relay::{CompletedRelayTurn, RelayPhase};
use portia_core::{
    CartridgeBank, KvPrefillDisposition, LotlNormalizedWireChunk, PenOwner, PrefillSegmentKind,
    RouteTag,
};

pub(super) fn record_unique_bank(banks: &mut Vec<String>, bank: CartridgeBank) {
    let key = bank.wire_key();
    if !banks.iter().any(|b| b == key) {
        banks.push(key.to_string());
    }
}

impl ManagedSqlSubagent {
    #[must_use]
    pub fn resolve_prefill_bank(&self, seg: PrefillSegmentKind) -> CartridgeBank {
        let preferred = CartridgeBank::PrefillSegment(seg);
        if self.unpatched_trunk {
            CartridgeBank::Base
        } else if self.has_loaded_manifest_file {
            self.worker.resolve_runtime_bank(preferred)
        } else {
            preferred
        }
    }

    pub fn drain_captured_l2_norms(&mut self) -> Vec<f64> {
        self.worker
            .take_captured_pre_mlp_trace()
            .into_iter()
            .map(|vec| {
                vec.iter()
                    .map(|&v| (v as f64) * (v as f64))
                    .sum::<f64>()
                    .sqrt()
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_recorded_span(
        &mut self,
        kind: ContextSpanKind,
        pen: PenOwner,
        producer_bank: Option<CartridgeBank>,
        mounted_bank: CartridgeBank,
        phase_bank: CartridgeBank,
        raw_text: String,
        token_ids: Vec<u32>,
        captured_norms: Vec<f64>,
    ) {
        self.tui_state.push_context_span(
            kind,
            pen,
            producer_bank,
            mounted_bank,
            raw_text,
            token_ids,
        );
        self.span_phase_banks.push(phase_bank);
        self.span_captured_norms.push(captured_norms);
    }

    pub fn clear_kv_tracking(&mut self) {
        self.tui_state.reset_kv_window_tracking();
        self.span_phase_banks.clear();
        self.span_captured_norms.clear();
    }

    #[must_use]
    pub fn next_interaction_turn_index(&self) -> usize {
        self.tui_state
            .interactions
            .iter()
            .filter_map(|item| match item {
                InteractionItem::UserPrompt { turn_index, .. }
                | InteractionItem::AssistantTurn { turn_index, .. }
                | InteractionItem::Observation { turn_index, .. } => Some(*turn_index + 1),
                InteractionItem::HarnessNote { .. } => None,
            })
            .max()
            .unwrap_or(0)
    }

    pub(super) fn prefill_user_prompt_spans(
        &mut self,
        turn_index: usize,
        user_prompt: &str,
        reset_kv: bool,
        mounted_banks: &mut Vec<String>,
    ) -> Result<()> {
        let envelope = format_lotl_user_prompt_envelope(user_prompt);
        self.tui_state.interactions.push(InteractionItem::UserPrompt {
            turn_index,
            schema_header: String::new(),
            user_text: user_prompt.trim().to_string(),
        });
        let init_disp = if reset_kv {
            KvPrefillDisposition::ResetSessionKv
        } else {
            KvPrefillDisposition::PreserveStatefulSessionKv
        };
        let schema_phase = CartridgeBank::PrefillSegment(PrefillSegmentKind::Schema);
        let user_phase = CartridgeBank::PrefillSegment(PrefillSegmentKind::User);
        let schema_mounted = self.resolve_prefill_bank(PrefillSegmentKind::Schema);
        let user_mounted = self.resolve_prefill_bank(PrefillSegmentKind::User);

        if let (Some(s_open), Some(s_close_rel)) = (
            envelope.find("<schema>"),
            envelope
                .find("<schema>")
                .and_then(|i| envelope[i..].find("</schema>")),
        ) {
            let s_end = s_open + s_close_rel + "</schema>".len();
            let mut cur_disp = init_disp;
            for (phase_bank, mount_bank, seg_str) in [
                (user_phase, user_mounted, &envelope[..s_open]),
                (schema_phase, schema_mounted, &envelope[s_open..s_end]),
                (user_phase, user_mounted, &envelope[s_end..]),
            ] {
                if !seg_str.is_empty() {
                    let _ = self.worker.take_captured_pre_mlp_trace();
                    let tids = self.worker.prefill_chunk_typed(
                        mount_bank,
                        PenOwner::HarnessPen,
                        LotlNormalizedWireChunk::from_user_prompt_envelope(seg_str),
                        cur_disp,
                    )?;
                    let norms = self.drain_captured_l2_norms();
                    record_unique_bank(mounted_banks, mount_bank);
                    self.push_recorded_span(
                        ContextSpanKind::UserPromptEnvelope { turn_index },
                        PenOwner::HarnessPen,
                        None,
                        mount_bank,
                        phase_bank,
                        seg_str.to_string(),
                        tids,
                        norms,
                    );
                    cur_disp = KvPrefillDisposition::AppendIntraTurnKv;
                }
            }
        } else {
            let _ = self.worker.take_captured_pre_mlp_trace();
            let tids = self.worker.prefill_chunk_typed(
                user_mounted,
                PenOwner::HarnessPen,
                LotlNormalizedWireChunk::from_user_prompt_envelope(&envelope),
                init_disp,
            )?;
            let norms = self.drain_captured_l2_norms();
            record_unique_bank(mounted_banks, user_mounted);
            self.push_recorded_span(
                ContextSpanKind::UserPromptEnvelope { turn_index },
                PenOwner::HarnessPen,
                None,
                user_mounted,
                user_phase,
                envelope,
                tids,
                norms,
            );
        }
        Ok(())
    }

    pub(super) fn prefill_tool_obs_span(
        &mut self,
        turn_index: usize,
        route: RouteTag,
        obs: &DriverObservation,
        mounted_banks: &mut Vec<String>,
    ) -> Result<()> {
        let raw_chunk = format_observation_wire_chunk(obs)?;
        let chunk = LotlNormalizedWireChunk::normalize(&raw_chunk, Some(obs.mode));
        let obs_phase = CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs);
        let obs_mounted = self.resolve_prefill_bank(PrefillSegmentKind::ToolObs);
        let _ = self.worker.take_captured_pre_mlp_trace();
        let tids = self.worker.prefill_chunk_typed(
            obs_mounted,
            PenOwner::HarnessPen,
            chunk,
            KvPrefillDisposition::AppendIntraTurnKv,
        )?;
        let norms = self.drain_captured_l2_norms();
        record_unique_bank(mounted_banks, obs_mounted);
        self.push_recorded_span(
            ContextSpanKind::ToolResponseEnvelope {
                turn_index,
                event_id: obs.event_id.clone(),
                route,
            },
            PenOwner::HarnessPen,
            None,
            obs_mounted,
            obs_phase,
            raw_chunk,
            tids,
            norms,
        );
        Ok(())
    }

    pub(super) fn record_assistant_turn_spans(
        &mut self,
        turn_index: usize,
        turn: &CompletedRelayTurn,
        turn_norms: &[f64],
        mounted_banks: &mut Vec<String>,
    ) {
        let single_pen_ok = portia_core::relay::verify_single_pen_schedule(&turn.spans).is_ok();
        self.tui_state
            .interactions
            .push(InteractionItem::AssistantTurn {
                turn_index,
                mode: turn.mode,
                route: turn.route,
                plan: turn.plan.clone(),
                payload: turn.payload.clone(),
                single_pen_verified: single_pen_ok,
            });
        let last_idx = turn.spans.len().saturating_sub(1);
        for (idx, span) in turn.spans.iter().enumerate() {
            let phase_bank = match span.phase {
                RelayPhase::TurnOpenPrefill | RelayPhase::ModeLabel => CartridgeBank::OrientTrunk,
                RelayPhase::PostModePrefill | RelayPhase::PlanBody => {
                    CartridgeBank::ModePlan(turn.mode)
                }
                RelayPhase::PostPlanPrefill => CartridgeBank::ModePayload(turn.mode),
                RelayPhase::PayloadBody => span.consumer_bank,
                RelayPhase::TurnComplete => CartridgeBank::Base,
            };
            let actual_mounted = if self.unpatched_trunk {
                CartridgeBank::Base
            } else {
                match span.phase {
                    RelayPhase::TurnOpenPrefill | RelayPhase::ModeLabel => {
                        CartridgeBank::OrientTrunk
                    }
                    RelayPhase::PostModePrefill | RelayPhase::PlanBody => self
                        .worker
                        .resolve_runtime_bank(CartridgeBank::ModePlan(turn.mode)),
                    RelayPhase::PostPlanPrefill | RelayPhase::PayloadBody => span.consumer_bank,
                    RelayPhase::TurnComplete => CartridgeBank::Base,
                }
            };
            record_unique_bank(mounted_banks, actual_mounted);
            let norms = if idx == last_idx {
                turn_norms.to_vec()
            } else {
                Vec::new()
            };
            self.push_recorded_span(
                ContextSpanKind::RelayPenSpan {
                    turn_index,
                    span_index: idx,
                    phase: span.phase,
                },
                span.pen,
                span.producer_bank,
                actual_mounted,
                phase_bank,
                span.text.clone(),
                span.token_ids.clone(),
                norms,
            );
        }
    }
}
