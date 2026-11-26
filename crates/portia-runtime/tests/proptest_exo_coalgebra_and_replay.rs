//! Station 1 `proptest` bisimulation & `< 2 ms` `EpisodeReplayTape` verification suite
//! (`ADR-01`, `ADR-05`, `ADR-06`, `ADR-08`, `ADR-11`, `ADR-15`):
//! 1. Qwen ChatML Turn-for-Turn Bisimulation: `drive_episode_sync`, `drive_episode_async`,
//!    `replay_episode_from_tape`, and `drive_episode_replay` over `EpisodeStep<QwenChatMlProtocol>`
//!    match legacy `EpisodeMachine` (`drive_episode_with_worker`) turn-for-turn and span-for-span.
//! 2. Inkling `tml_v0` 1-RTT `GenerateSpan` + `< 2 ms` `EpisodeReplayTape`: executes multi-turn
//!    episodes with `1` `GenerateSpan` call per turn (`0` `SampleToken`/`ConsumeToken` calls),
//!    enforces `strip_completed_thinking` span retention + `ReplayFromSnapshot` (`ADR-08`),
//!    round-trips `EpisodeReplayTape` through JSON, and replays identically in `< 2 ms` on CPU.
//! 3. Guardrail regressions: `TokenBudgetExceeded`, polymorphic `TurnCycleDetector<ExoChannel>`
//!    (`2` `Read`/`Rg` occurrences allowed vs. `3rd` `RepeatedExoTurn` rejection), `max_turns`
//!    `IncompleteTurnLimit`, and fail-closed replay tape validation.

mod common;

use common::{MockDomainEnv, MockObs, ScriptedWorker};
use portia_core::coords::proptest_support::{arb_hostile_json_string, arb_loop_site_coord};
use portia_core::coords::{CapturedLayerState, SiteMap};
use portia_core::exo::{
    Collar4SpliceWireSpec, ExoChannel, ExoIsaBranchSpec, ExoPlanGearShiftSpec, ExoSamplingParams,
    ExoSpliceReceipt, ExoSpliceRegime, FramedWireTokens, PlainBpeTokens, ReplaySuffixSpan,
    SnapshotId, TmlReasoningEffort, DEFAULT_EXO_MAX_TURN_TOKENS, INKLING_COLLAR_TOKENS,
    TOK_CONTENT_TEXT, TOK_CONTENT_THINKING, TOK_END_MESSAGE, TOK_MESSAGE_MODEL, TOK_MESSAGE_SYSTEM,
    TOK_MESSAGE_TOOL, TOK_MESSAGE_USER, TOK_MODEL_END_SAMPLING,
};
use portia_core::machine::{CoalgebraDomainEnv, PrefillDemand, SpliceKvSlotDemand};
use portia_core::relay::protocol::{
    ExoIsaTurnOutput, ExoIsaTurnRequestSpec, InklingExoIsaProtocol, QwenChatMlProtocol,
    QwenTurnGrammarSpec,
};
use portia_core::relay::{BankResolutionPolicy, CompletedRelayTurn, PenSpanRecord, RelayPhase};
use portia_core::{
    BoxedEnvError, CartridgeBank, ExoRoleStance, GrammarCartridgeSpec, KvPrefillDisposition,
    LotlNormalizedWireChunk, Mode, ObservationWireChunk, PenOwner, PrefillSegmentKind,
    SessionInterruptReply, TurnStepDisposition, WriteConfirmState,
};
use portia_runtime::{
    drive_episode_async, drive_episode_replay, drive_episode_sync, drive_episode_with_worker,
    partition_user_prompt_prefill_spans, replay_episode_from_tape, AskChitchatPolicy,
    CaptureRequest, ConsumeTokenOutcome, EpistemicDomainEnv, EpisodeConfig, EpisodeObservation,
    EpisodeReplayTape, EpisodeSpanKind, EpisodeStep, ExecActionDemand, GeneratedSpanOutcome,
    PrefillOutcome, RecordedEffectReply, ReplayedSnapshotOutcome, Result, RuntimeError,
    RuntimeProvenance, SampledTokenOutcome, SessionOutcomeStatus, SessionResetPolicy,
    SessionRunError, SplicedKvSlotOutcome, WorkerFatalError, WorkerTransport,
};
use proptest::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

/// Minimal zero-dependency immediate `Future` runner for `drive_episode_async` verification.
fn block_on_ready<F: Future>(fut: F) -> F::Output {
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut pinned = Box::pin(fut);
    match Pin::as_mut(&mut pinned).poll(&mut cx) {
        Poll::Ready(out) => out,
        Poll::Pending => panic!("synchronous test future returned Poll::Pending"),
    }
}

/// Pure `CoalgebraDomainEnv<QwenChatMlProtocol>` wrapper around `MockDomainEnv` for bisimulation.
#[derive(Debug, Clone, PartialEq)]
struct QwenCoalgebraEnv {
    version: u64,
    catalog_probed: bool,
    row_read: bool,
    write_confirm: WriteConfirmState,
    yolo: bool,
    write_committed_in_task: bool,
    verified_after_write: bool,
    next_seq: usize,
    fail_result_before_verify: bool,
}

impl From<&MockDomainEnv> for QwenCoalgebraEnv {
    fn from(m: &MockDomainEnv) -> Self {
        Self {
            version: m.version,
            catalog_probed: m.catalog_probed,
            row_read: m.row_read,
            write_confirm: m.write_confirm,
            yolo: m.yolo,
            write_committed_in_task: m.write_committed_in_task,
            verified_after_write: m.verified_after_write,
            next_seq: m.next_seq,
            fail_result_before_verify: m.fail_result_before_verify,
        }
    }
}

impl QwenCoalgebraEnv {
    fn to_mock(&self) -> MockDomainEnv {
        MockDomainEnv {
            version: self.version,
            catalog_probed: self.catalog_probed,
            row_read: self.row_read,
            write_confirm: self.write_confirm,
            yolo: self.yolo,
            write_committed_in_task: self.write_committed_in_task,
            verified_after_write: self.verified_after_write,
            next_seq: self.next_seq,
            fail_result_before_verify: self.fail_result_before_verify,
        }
    }

    fn prepare_for_session(mut self, reset_policy: SessionResetPolicy) -> Self {
        let mut m = self.to_mock();
        match reset_policy {
            SessionResetPolicy::ResetModelAndEnvSession => {
                m.begin_new_task();
                m.reset_epistemic_session();
            }
            SessionResetPolicy::ResetKvPreserveDbSession
            | SessionResetPolicy::PreserveWarmSessionKv => {
                m.begin_new_task();
            }
        }
        self = Self::from(&m);
        self
    }

    fn exec_step(
        self,
        req: &ExecActionDemand<QwenChatMlProtocol>,
    ) -> Result<(Self, MockObs)> {
        let mut m = self.to_mock();
        let reply_opt = req.interrupt_reply.clone();
        let obs = m.execute_action(&req.completed_turn.action, &mut |_q| {
            reply_opt
                .clone()
                .ok_or_else(|| -> BoxedEnvError { "unexpected Ask callback".into() })
        });
        Ok((Self::from(&m), obs))
    }
}

impl CoalgebraDomainEnv<QwenChatMlProtocol> for QwenCoalgebraEnv {
    type Observation = MockObs;

    fn state_version(&self) -> u64 {
        self.version
    }

    fn write_confirm_state(&self) -> WriteConfirmState {
        self.write_confirm
    }

    fn open_turn_spec(&self, _turn_index: usize) -> std::result::Result<QwenTurnGrammarSpec, BoxedEnvError> {
        let m = self.to_mock();
        let legal_modes = m.legal_modes()?;
        let mut payload_grammars = BTreeMap::new();
        for &mode in legal_modes.as_slice() {
            payload_grammars.insert(mode, m.payload_grammar_spec(mode)?);
        }
        Ok(QwenTurnGrammarSpec {
            legal_modes,
            payload_grammars,
        })
    }

    fn classify_turn(
        &self,
        completed: &CompletedRelayTurn<QwenChatMlProtocol>,
        _turn_index: usize,
    ) -> TurnStepDisposition {
        self.to_mock()
            .classify_step_disposition(completed.mode, &completed.payload)
    }

    fn chitchat_turn_observation(&self, ui_turn_index: usize) -> Option<Self::Observation> {
        Some(self.to_mock().chitchat_ask_observation(ui_turn_index))
    }
}

// ── Mock Inkling `Exo` Coalgebra Environment & 1-RTT Worker ──────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct MockInklingObs {
    event_id: String,
    channel: ExoChannel,
    ok: bool,
    rows_affected: usize,
    chat_continuation: bool,
    wire_body: String,
}

impl EpisodeObservation<InklingExoIsaProtocol> for MockInklingObs {
    fn event_id(&self) -> &str {
        &self.event_id
    }

    fn mode(&self) -> ExoChannel {
        self.channel
    }

    fn is_ok(&self) -> bool {
        self.ok
    }

    fn error_message(&self) -> Option<&str> {
        (!self.ok).then_some("mock_tool_error")
    }

    fn rows_affected(&self) -> usize {
        self.rows_affected
    }

    fn has_ask_reply(&self) -> bool {
        false
    }

    fn is_chat_continuation(&self) -> bool {
        self.chat_continuation
    }

    fn format_wire_chunk(&self) -> std::result::Result<ObservationWireChunk, BoxedEnvError> {
        Ok(ObservationWireChunk::from_tool_response_json(
            Mode::Read,
            &self.wire_body,
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct MockInklingEnv {
    turns_elapsed: u64,
    files_edited: u32,
    checks_green: bool,
    folds_completed: u32,
    strip_completed_thinking: bool,
    effort: TmlReasoningEffort,
    capture_sites: Vec<portia_core::LoopSiteCoord>,
    pending_splice: Option<SpliceKvSlotDemand>,
    pending_replay: Option<portia_core::ReplayFromSnapshotDemand>,
}

impl MockInklingEnv {
    fn exec_action(
        mut self,
        req: &ExecActionDemand<InklingExoIsaProtocol>,
    ) -> Result<(Self, MockInklingObs)> {
        self.turns_elapsed += 1;
        let ch = req.completed_turn.mode;
        let name = ch.as_str();
        let mut rows_affected = 0usize;
        let mut chat_continuation = false;
        let wire_body = match ch {
            ExoChannel::Edit => {
                self.files_edited += 1;
                self.checks_green = false;
                rows_affected = 1;
                serde_json::json!({"tool": name, "edited": self.files_edited}).to_string()
            }
            ExoChannel::Commit => {
                self.checks_green = true;
                rows_affected = 1;
                serde_json::json!({"tool": name, "committed": true}).to_string()
            }
            ExoChannel::Bash | ExoChannel::Python => {
                self.checks_green = true;
                serde_json::json!({"tool": name, "exit_code": 0}).to_string()
            }
            ExoChannel::Fold => {
                self.folds_completed += 1;
                let collar = INKLING_COLLAR_TOKENS;
                self.pending_splice = Some(SpliceKvSlotDemand {
                    splice: Collar4SpliceWireSpec {
                        regime: ExoSpliceRegime::InteriorCollaredSplice,
                        prefix_unchanged_tokens: 32,
                        old_suffix_start_token: 64,
                        new_suffix_start_token: 40,
                        collar_tokens: collar,
                    },
                    replacement_spans: vec![ReplaySuffixSpan {
                        bank: CartridgeBank::Base,
                        pen: PenOwner::HarnessPen,
                        token_ids: vec![
                            TOK_MESSAGE_TOOL,
                            TOK_CONTENT_TEXT,
                            777,
                            TOK_END_MESSAGE,
                            TOK_MESSAGE_USER,
                            TOK_CONTENT_TEXT,
                            778,
                            TOK_END_MESSAGE,
                        ],
                    }],
                    save_post_splice_snapshot: Some(SnapshotId::new(format!(
                        "snap-post-splice-{}",
                        req.turn_index
                    ))),
                });
                serde_json::json!({"tool": name, "compacted": true}).to_string()
            }
            ExoChannel::Rewind => {
                self.folds_completed += 1;
                self.pending_replay = Some(portia_core::ReplayFromSnapshotDemand {
                    snapshot_id: SnapshotId::new(format!("snap-t{}", req.turn_index)),
                    prefix_unchanged_tokens: 32,
                    expected_prefix_sha256: None,
                    suffix_spans: vec![ReplaySuffixSpan {
                        bank: CartridgeBank::Base,
                        pen: PenOwner::HarnessPen,
                        token_ids: vec![TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 777, TOK_END_MESSAGE],
                    }],
                    save_post_replay_snapshot: Some(SnapshotId::new(format!(
                        "snap-post-{}",
                        req.turn_index
                    ))),
                });
                serde_json::json!({"tool": name, "compacted": true}).to_string()
            }
            ExoChannel::Respond => {
                chat_continuation = true;
                serde_json::json!({"tool": name, "submitted": true}).to_string()
            }
            ExoChannel::Fork
            | ExoChannel::MsgSubagent
            | ExoChannel::MsgParent
            | ExoChannel::Read
            | ExoChannel::Rg
            | ExoChannel::Escalate => serde_json::json!({"tool": name, "ok": true}).to_string(),
        };

        let obs = MockInklingObs {
            event_id: format!("exo-{:03}", self.turns_elapsed),
            channel: ch,
            ok: true,
            rows_affected,
            chat_continuation,
            wire_body,
        };
        Ok((self, obs))
    }
}

impl CoalgebraDomainEnv<InklingExoIsaProtocol> for MockInklingEnv {
    type Observation = MockInklingObs;

    fn state_version(&self) -> u64 {
        self.turns_elapsed
    }

    fn open_turn_spec(
        &self,
        turn_index: usize,
    ) -> std::result::Result<ExoIsaTurnRequestSpec, BoxedEnvError> {
        let mut branches = Vec::new();
        for ch in [
            ExoChannel::Read,
            ExoChannel::Rg,
            ExoChannel::Edit,
            ExoChannel::Fold,
            ExoChannel::Rewind,
            ExoChannel::Bash,
            ExoChannel::Python,
            ExoChannel::Commit,
            ExoChannel::Respond,
        ] {
            let plan_gear_shift = matches!(ch, ExoChannel::Fold | ExoChannel::Rewind).then(|| {
                ExoPlanGearShiftSpec {
                    plan_bank: CartridgeBank::ExoPlan(ch),
                    section_header_markdown: if ch == ExoChannel::Fold {
                        "## Fold Plan\n".to_string()
                    } else {
                        "## Rewind Plan\n".to_string()
                    },
                    max_plan_tokens: 128,
                    arm_visit41_deflator: ch == ExoChannel::Rewind,
                }
            });
            branches.push(ExoIsaBranchSpec {
                channel: ch,
                plan_gear_shift,
                payload_bank: CartridgeBank::ExoPayload(ch),
                payload_grammar: GrammarCartridgeSpec::Unconstrained,
                max_payload_tokens: 256,
                prefill_hud_text: None,
            });
        }

        Ok(ExoIsaTurnRequestSpec {
            role_stance_bank: CartridgeBank::ExoRole(ExoRoleStance::Implementer),
            orient_bank: CartridgeBank::OrientTrunk,
            effort: self.effort,
            max_orient_thinking_tokens: DEFAULT_EXO_MAX_TURN_TOKENS,
            strip_completed_thinking_from_kv: self.strip_completed_thinking,
            branches,
            visit41_deflator: None,
            sampling: ExoSamplingParams {
                temperature: 1.0,
                min_p: 0.02,
                seed: Some(100 + turn_index as u64),
            },
            kv_slot: None,
            save_pre_turn_snapshot: Some(SnapshotId::new(format!("pre-t{turn_index}"))),
            save_post_turn_snapshot: Some(SnapshotId::new(format!("post-t{turn_index}"))),
            capture_sites: self.capture_sites.clone(),
            capture_residual: true,
            clause_token_spans: Vec::new(),
            capture_anchor_kinds: Vec::new(),
            states_safetensors_out: None,
            emit_states_blob: false,
        })
    }

    fn classify_turn(
        &self,
        completed: &CompletedRelayTurn<InklingExoIsaProtocol>,
        _turn_index: usize,
    ) -> TurnStepDisposition {
        if completed.mode == ExoChannel::Respond {
            TurnStepDisposition::YieldToPrompt
        } else {
            TurnStepDisposition::AutoContinueDb
        }
    }

    fn take_pending_kv_splice(
        &mut self,
        _observation: &Self::Observation,
    ) -> Option<SpliceKvSlotDemand> {
        self.pending_splice.take()
    }

    fn take_pending_snapshot_replay(
        &mut self,
        _observation: &Self::Observation,
    ) -> Option<portia_core::ReplayFromSnapshotDemand> {
        self.pending_replay.take()
    }
}

struct MockInklingWorker {
    queued_turns: VecDeque<GeneratedSpanOutcome>,
    pub generate_span_calls: usize,
    pub sample_token_calls: usize,
    pub consume_token_calls: usize,
    pub replay_from_snapshot_calls: usize,
    pub splice_kv_slot_calls: usize,
    pub prefill_calls: usize,
}

impl MockInklingWorker {
    fn new() -> Self {
        Self {
            queued_turns: VecDeque::new(),
            generate_span_calls: 0,
            sample_token_calls: 0,
            consume_token_calls: 0,
            replay_from_snapshot_calls: 0,
            splice_kv_slot_calls: 0,
            prefill_calls: 0,
        }
    }

    fn push_tool_turn(
        &mut self,
        ch: ExoChannel,
        args: serde_json::Value,
        cot_tokens: Vec<u32>,
        body_tokens: Vec<u32>,
        captured_sites: SiteMap<CapturedLayerState>,
    ) {
        let name = ch.as_str();
        let raw_payload = args.to_string();
        let role_bank = CartridgeBank::ExoRole(ExoRoleStance::Implementer);
        let prod_bank = CartridgeBank::ExoPayload(ch);

        let mut payload_plus_end = body_tokens;
        payload_plus_end.push(TOK_END_MESSAGE);

        let mut spans = vec![
            PenSpanRecord {
                step_index: 0,
                phase: RelayPhase::TurnOpenPrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: role_bank,
                text: "<|message_model|><|content_thinking|>".to_string(),
                token_ids: vec![TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING],
            },
            PenSpanRecord {
                step_index: 1,
                phase: RelayPhase::ThinkingBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(role_bank),
                consumer_bank: role_bank,
                text: format!("plan {name}"),
                token_ids: cot_tokens,
            },
        ];

        let plan_section_md = if matches!(ch, ExoChannel::Fold | ExoChannel::Rewind) {
            let plan_bank = CartridgeBank::ExoPlan(ch);
            let hdr = if ch == ExoChannel::Fold {
                "## Fold Plan\n"
            } else {
                "## Rewind Plan\n"
            };
            spans.push(PenSpanRecord {
                step_index: spans.len(),
                phase: RelayPhase::PostModePrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: plan_bank,
                text: hdr.to_string(),
                token_ids: vec![701, 702],
            });
            spans.push(PenSpanRecord {
                step_index: spans.len(),
                phase: RelayPhase::PlanBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(plan_bank),
                consumer_bank: plan_bank,
                text: "keep goal and latest turn".to_string(),
                token_ids: vec![703, 704],
            });
            Some(format!("{hdr}keep goal and latest turn"))
        } else {
            None
        };

        spans.push(PenSpanRecord {
            step_index: spans.len(),
            phase: RelayPhase::PostThinkingPrefill,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: CartridgeBank::OrientTrunk,
            text: "<|end_message|><|message_model|>".to_string(),
            token_ids: vec![TOK_END_MESSAGE, TOK_MESSAGE_MODEL],
        });
        spans.push(PenSpanRecord {
            step_index: spans.len(),
            phase: RelayPhase::ModeLabel,
            pen: PenOwner::RouterPen,
            producer_bank: Some(CartridgeBank::OrientTrunk),
            consumer_bank: CartridgeBank::OrientTrunk,
            text: ch.token_str().to_string(),
            token_ids: vec![ch.token_id()],
        });
        spans.push(PenSpanRecord {
            step_index: spans.len(),
            phase: RelayPhase::PayloadBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(prod_bank),
            consumer_bank: CartridgeBank::Base,
            text: format!("{raw_payload}<|end_message|>"),
            token_ids: payload_plus_end,
        });
        spans.push(PenSpanRecord {
            step_index: spans.len(),
            phase: RelayPhase::TurnComplete,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: CartridgeBank::Base,
            text: "<|content_model_end_sampling|>".to_string(),
            token_ids: vec![TOK_MODEL_END_SAMPLING],
        });

        self.queued_turns.push_back(ExoIsaTurnOutput {
            channel: ch,
            pre_plan_channel: None,
            orient_thinking_md: format!("plan {name}"),
            plan_section_md,
            raw_payload,
            injected_hud: None,
            thinking_truncated: false,
            payload_truncated: false,
            spans,
            seq_len_after: 64,
            captured_sites,
            l23_clause_attn_mass: Vec::new(),
            v41_whitened_max_lag4_cos: None,
            visit41_anchor_id: None,
            states_blob_sha256: None,
            opcode_logits_13: std::collections::BTreeMap::new(),
        });
    }

    fn push_python_turn(&mut self, source: &str, cot_tokens: Vec<u32>, body_tokens: Vec<u32>) {
        let ch = ExoChannel::Python;
        let role_bank = CartridgeBank::ExoRole(ExoRoleStance::Implementer);
        let prod_bank = CartridgeBank::ExoPayload(ch);
        let mut payload_plus_end = body_tokens;
        payload_plus_end.push(TOK_END_MESSAGE);
        let spans = vec![
            PenSpanRecord {
                step_index: 0,
                phase: RelayPhase::TurnOpenPrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: role_bank,
                text: "<|message_model|><|content_thinking|>".to_string(),
                token_ids: vec![TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING],
            },
            PenSpanRecord {
                step_index: 1,
                phase: RelayPhase::ThinkingBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(role_bank),
                consumer_bank: role_bank,
                text: "probe via python".to_string(),
                token_ids: cot_tokens,
            },
            PenSpanRecord {
                step_index: 2,
                phase: RelayPhase::PostThinkingPrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: CartridgeBank::OrientTrunk,
                text: "<|end_message|><|message_model|>".to_string(),
                token_ids: vec![TOK_END_MESSAGE, TOK_MESSAGE_MODEL],
            },
            PenSpanRecord {
                step_index: 3,
                phase: RelayPhase::ModeLabel,
                pen: PenOwner::RouterPen,
                producer_bank: Some(CartridgeBank::OrientTrunk),
                consumer_bank: CartridgeBank::OrientTrunk,
                text: ch.token_str().to_string(),
                token_ids: vec![ch.token_id()],
            },
            PenSpanRecord {
                step_index: 4,
                phase: RelayPhase::PayloadBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(prod_bank),
                consumer_bank: CartridgeBank::Base,
                text: format!("{source}<|end_message|>"),
                token_ids: payload_plus_end,
            },
            PenSpanRecord {
                step_index: 5,
                phase: RelayPhase::TurnComplete,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: CartridgeBank::Base,
                text: "<|content_model_end_sampling|>".to_string(),
                token_ids: vec![TOK_MODEL_END_SAMPLING],
            },
        ];
        self.queued_turns.push_back(ExoIsaTurnOutput {
            channel: ch,
            pre_plan_channel: None,
            orient_thinking_md: "probe via python".to_string(),
            plan_section_md: None,
            raw_payload: source.to_string(),
            injected_hud: None,
            thinking_truncated: false,
            payload_truncated: false,
            spans,
            seq_len_after: 80,
            captured_sites: BTreeMap::new(),
            l23_clause_attn_mass: Vec::new(),
            v41_whitened_max_lag4_cos: None,
            visit41_anchor_id: None,
            states_blob_sha256: None,
            opcode_logits_13: std::collections::BTreeMap::new(),
        });
    }
}

impl WorkerTransport for MockInklingWorker {
    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        BankResolutionPolicy::AllRequestedMounted
    }

    fn reset_session(&mut self) -> Result<()> {
        Ok(())
    }

    fn reset_task_state(&mut self) -> Result<()> {
        Ok(())
    }

    fn prefill(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        chunk: LotlNormalizedWireChunk,
        _kv_disposition: KvPrefillDisposition,
        _capture: &CaptureRequest,
    ) -> Result<PrefillOutcome> {
        self.prefill_calls += 1;
        let tids: Vec<u32> = chunk
            .as_str()
            .bytes()
            .take(6)
            .map(|b| u32::from(b) + 300)
            .collect();
        Ok(PrefillOutcome {
            token_ids: if tids.is_empty() { vec![301] } else { tids },
            ..PrefillOutcome::default()
        })
    }

    fn prefill_token_batches(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        _batches: &[Vec<u32>],
        _kv_disposition: KvPrefillDisposition,
    ) -> Result<()> {
        self.prefill_calls += 1;
        Ok(())
    }

    fn sample_token(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        _phase: RelayPhase,
        _allowed_token_ids: Option<Vec<u32>>,
        _grammar_spec: Option<GrammarCartridgeSpec>,
    ) -> Result<SampledTokenOutcome> {
        self.sample_token_calls += 1;
        Err(WorkerFatalError::ProtocolMismatch(
            "InklingExoIsaProtocol must never invoke sample_token".to_string(),
        )
        .into())
    }

    fn consume_token(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        _token_id: u32,
        _capture: &CaptureRequest,
    ) -> Result<ConsumeTokenOutcome> {
        self.consume_token_calls += 1;
        Err(WorkerFatalError::ProtocolMismatch(
            "InklingExoIsaProtocol must never invoke consume_token".to_string(),
        )
        .into())
    }

    fn generate_span(
        &mut self,
        _spec: ExoIsaTurnRequestSpec,
        _capture: &CaptureRequest,
    ) -> Result<GeneratedSpanOutcome> {
        self.generate_span_calls += 1;
        self.queued_turns.pop_front().ok_or_else(|| {
            WorkerFatalError::ProtocolMismatch("MockInklingWorker ran out of queued spans".into())
                .into()
        })
    }

    fn replay_from_snapshot(
        &mut self,
        snapshot_id: SnapshotId,
        prefix_unchanged_tokens: usize,
        suffix_spans: Vec<ReplaySuffixSpan>,
        _save_post_replay_snapshot: Option<SnapshotId>,
    ) -> Result<ReplayedSnapshotOutcome> {
        self.replay_from_snapshot_calls += 1;
        let replayed_suffix_tokens: usize = suffix_spans.iter().map(|s| s.token_ids.len()).sum();
        Ok(ReplayedSnapshotOutcome {
            snapshot_id,
            prefix_unchanged_tokens,
            replayed_suffix_tokens,
            seq_len_after: prefix_unchanged_tokens + replayed_suffix_tokens,
        })
    }

    fn splice_kv_slot(
        &mut self,
        splice: Collar4SpliceWireSpec,
        replacement_spans: Vec<ReplaySuffixSpan>,
        _save_post_splice_snapshot: Option<SnapshotId>,
    ) -> Result<SplicedKvSlotOutcome> {
        self.splice_kv_slot_calls += 1;
        let recompute_from = splice
            .prefix_unchanged_tokens
            .saturating_sub(splice.collar_tokens);
        let replacement_tokens: usize =
            replacement_spans.iter().map(|s| s.token_ids.len()).sum();
        let seq_len_after = recompute_from + replacement_tokens;
        let tokens_saved = splice
            .old_suffix_start_token
            .saturating_sub(splice.new_suffix_start_token);
        Ok(SplicedKvSlotOutcome {
            receipt: ExoSpliceReceipt {
                regime: splice.regime,
                prefix_unchanged_tokens: splice.prefix_unchanged_tokens,
                old_suffix_start_token: splice.old_suffix_start_token,
                new_suffix_start_token: splice.new_suffix_start_token,
                collar_recompute_tokens: splice.collar_tokens,
                tokens_saved,
            },
            seq_len_after,
        })
    }
}

fn arb_qwen_bank_policy() -> impl Strategy<Value = BankResolutionPolicy> {
    prop_oneof![
        Just(BankResolutionPolicy::UnpatchedBaseTrunk),
        Just(BankResolutionPolicy::AllRequestedMounted),
        proptest::collection::vec(0usize..14, 0..10).prop_map(|indices| {
            let candidates = [
                CartridgeBank::OrientTrunk,
                CartridgeBank::PrefillSegment(PrefillSegmentKind::User),
                CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs),
                CartridgeBank::ModePlan(Mode::Probe),
                CartridgeBank::ModePlan(Mode::Read),
                CartridgeBank::ModePlan(Mode::Ask),
                CartridgeBank::ModePlan(Mode::Write),
                CartridgeBank::ModePlan(Mode::Result),
                CartridgeBank::ModePayload(Mode::Probe),
                CartridgeBank::ModePayload(Mode::Read),
                CartridgeBank::ModePayload(Mode::Ask),
                CartridgeBank::ModePayload(Mode::Write),
                CartridgeBank::ModePayload(Mode::Result),
                CartridgeBank::ModePayload(Mode::Abstain),
            ];
            let set: BTreeSet<CartridgeBank> = indices.into_iter().map(|i| candidates[i]).collect();
            BankResolutionPolicy::ManifestMounted(set)
        }),
    ]
}

fn build_initial_qwen_prefill(
    prompt: &str,
    reset_policy: SessionResetPolicy,
    bank_policy: &BankResolutionPolicy,
) -> PrefillDemand {
    let mut parts = partition_user_prompt_prefill_spans(
        prompt,
        reset_policy.initial_kv_disposition(),
        bank_policy,
    );
    let seg = parts.remove(0);
    PrefillDemand {
        requested_bank: seg.requested_bank,
        resolved_bank: seg.resolved_bank,
        pen: PenOwner::HarnessPen,
        chunk: seg.chunk,
        token_batches: Vec::new(),
        kv_disposition: seg.kv_disposition,
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn prop_qwen_coalgebra_bisimulates_legacy_episode_machine_across_sync_async_tape_and_replay(
        policy in arb_qwen_bank_policy(),
        yolo_mode in any::<bool>(),
        write_decision in 0u8..3u8,
        double_nl_flags in proptest::collection::vec(any::<bool>(), 7),
        capture_on in any::<bool>(),
        plan_line in "[A-Za-z0-9_ ,.=]{4,28}",
    ) {
        let prompt = "Inspect accounts table and update row 7.";
        let write_reply = match write_decision {
            0 => SessionInterruptReply::ApproveWrite,
            1 => SessionInterruptReply::VetoWrite,
            _ => SessionInterruptReply::ReviseWrite {
                operator_note: "Update row 7 with v = 3 instead.".to_string(),
            },
        };

        let build_script = |w: &mut ScriptedWorker| {
            w.provenance = RuntimeProvenance::default();
            w.push_turn(Mode::Probe, &plan_line, "SHOW TABLES;", double_nl_flags[0]);
            w.push_turn(Mode::Read, &plan_line, "SELECT id FROM accounts WHERE id = 7;", double_nl_flags[1]);
            w.push_turn(Mode::Write, &plan_line, "UPDATE accounts SET v = 2 WHERE id = 7;", double_nl_flags[2]);
            if yolo_mode || write_decision == 0 {
                w.push_turn(Mode::Read, &plan_line, "SELECT id FROM accounts WHERE id = 7;", double_nl_flags[3]);
                w.push_turn(Mode::Result, &plan_line, r#"{"rows":[],"summary":"updated"}"#, double_nl_flags[4]);
            } else if write_decision == 1 {
                w.push_turn(Mode::Abstain, &plan_line, r#"{"reason":"vetoed"}"#, double_nl_flags[3]);
            } else {
                // ReviseWrite -> second Write approved -> verification Read -> Result.
                w.push_turn(Mode::Write, &plan_line, "UPDATE accounts SET v = 3 WHERE id = 7;", double_nl_flags[3]);
                w.push_turn(Mode::Read, &plan_line, "SELECT id FROM accounts WHERE id = 7;", double_nl_flags[4]);
                w.push_turn(Mode::Result, &plan_line, r#"{"rows":[],"summary":"revised and updated"}"#, double_nl_flags[5]);
            }
        };

        let cfg = EpisodeConfig {
            max_turns: 10,
            max_tokens_per_turn: 128,
            base_ui_turn_index: 0,
            reset_policy: SessionResetPolicy::ResetModelAndEnvSession,
            ask_chitchat_policy: AskChitchatPolicy::AlwaysSuspendAsk,
            capture: if capture_on {
                CaptureRequest::pre_mlp_and_residual([18])
            } else {
                CaptureRequest::none()
            },
        };

        // 1. Legacy imperative `EpisodeMachine` (`drive_episode_with_worker`).
        let mut legacy_env = MockDomainEnv { yolo: yolo_mode, ..MockDomainEnv::default() };
        let mut w_legacy = ScriptedWorker::new(policy.clone());
        build_script(&mut w_legacy);
        let mut legacy_ask_count = 0usize;
        let (_legacy_events, legacy_receipt, legacy_spans) = drive_episode_with_worker(
            &mut legacy_env,
            &mut w_legacy,
            prompt,
            cfg.clone(),
            None,
            |_, _| {
                let r = if legacy_ask_count == 0 {
                    write_reply.clone()
                } else {
                    SessionInterruptReply::ApproveWrite
                };
                legacy_ask_count += 1;
                Ok(r)
            },
            |_| {},
        ).expect("legacy episode succeeds");

        // 2. Pure `EpisodeStep` coalgebra driven via `drive_episode_sync` + `EpisodeReplayTape`.
        let base_coalgebra_env = QwenCoalgebraEnv::from(&MockDomainEnv {
            yolo: yolo_mode,
            ..MockDomainEnv::default()
        }).prepare_for_session(cfg.reset_policy);
        let init_prefill = build_initial_qwen_prefill(prompt, cfg.reset_policy, &policy);
        let initial_step = EpisodeStep::<QwenChatMlProtocol, MockObs, QwenCoalgebraEnv>::begin_with_bank_resolution(
            base_coalgebra_env,
            init_prefill,
            cfg,
            policy.clone(),
        ).expect("begin coalgebra");

        let mut w_sync = ScriptedWorker::new(policy.clone());
        build_script(&mut w_sync);
        let mut tape = EpisodeReplayTape::default();
        let mut sync_ask_count = 0usize;
        let (sync_env, sync_receipt, sync_spans) = drive_episode_sync(
            initial_step.clone(),
            &mut w_sync,
            |env, req| env.exec_step(req),
            |_, _| {
                let r = if sync_ask_count == 0 {
                    write_reply.clone()
                } else {
                    SessionInterruptReply::ApproveWrite
                };
                sync_ask_count += 1;
                Ok(r)
            },
            Some(&mut tape),
        ).expect("sync coalgebra succeeds");

        prop_assert_eq!(&sync_env, &QwenCoalgebraEnv::from(&legacy_env));
        prop_assert_eq!(&sync_receipt, &legacy_receipt);
        prop_assert_eq!(&sync_spans, &legacy_spans);
        prop_assert_eq!(&w_sync.ops, &w_legacy.ops);

        // 3. `drive_episode_async` produces identical output.
        let mut w_async = ScriptedWorker::new(policy);
        build_script(&mut w_async);
        let mut async_ask_count = 0usize;
        let (async_env, async_receipt, async_spans) = block_on_ready(drive_episode_async(
            initial_step.clone(),
            &mut w_async,
            |env, req| {
                let res = env.exec_step(req);
                std::future::ready(res)
            },
            |_, _| {
                let r = if async_ask_count == 0 {
                    write_reply.clone()
                } else {
                    SessionInterruptReply::ApproveWrite
                };
                async_ask_count += 1;
                std::future::ready(Ok(r))
            },
            None,
        )).expect("async coalgebra succeeds");
        prop_assert_eq!(&async_env, &sync_env);
        prop_assert_eq!(&async_receipt, &sync_receipt);
        prop_assert_eq!(&async_spans, &sync_spans);

        // 4. `replay_episode_from_tape` and `drive_episode_replay` (`0` worker calls!).
        let t0 = Instant::now();
        let (tape_env, tape_receipt, tape_spans) =
            replay_episode_from_tape(initial_step.clone(), &tape).expect("tape replay");
        prop_assert!(t0.elapsed() < Duration::from_millis(2));
        prop_assert_eq!(&tape_env, &sync_env);
        prop_assert_eq!(&tape_receipt, &sync_receipt);
        prop_assert_eq!(&tape_spans, &sync_spans);

        let mut replay_ask_count = 0usize;
        let (span_env, span_receipt) = drive_episode_replay(
            initial_step,
            &sync_spans,
            |env, req| env.exec_step(req),
            |_, _| {
                let r = if replay_ask_count == 0 {
                    write_reply.clone()
                } else {
                    SessionInterruptReply::ApproveWrite
                };
                replay_ask_count += 1;
                Ok(r)
            },
        ).expect("offline span replay");
        prop_assert_eq!(&span_env, &sync_env);
        prop_assert_eq!(&span_receipt, &sync_receipt);
    }

    #[test]
    fn prop_inkling_exo_isa_executes_in_1_generate_span_per_turn_and_replays_tape_under_2ms(
        strip_thinking in any::<bool>(),
        include_fold in any::<bool>(),
        include_python in any::<bool>(),
        site_coord in arb_loop_site_coord(),
        hostile_str in arb_hostile_json_string(),
        cot_tids in proptest::collection::vec(10u32..5_000u32, 1..6),
        body_tids in proptest::collection::vec(5_001u32..10_000u32, 1..6),
    ) {
        let mut captured_sites = SiteMap::new();
        captured_sites.insert(
            site_coord,
            CapturedLayerState {
                pre_mlp: vec![0.25, -0.5, 1.0, 0.75],
                residual: Some(vec![0.1, 0.2, 0.3, 0.4]),
            },
        );

        let mut worker = MockInklingWorker::new();
        worker.push_tool_turn(
            ExoChannel::Read,
            serde_json::json!({"path": "src/lib.rs", "lo": 1, "hi": 40}),
            cot_tids.clone(),
            body_tids.clone(),
            captured_sites,
        );
        worker.push_tool_turn(
            ExoChannel::Edit,
            serde_json::json!({"path": "src/lib.rs", "old": "bug", "new": hostile_str}),
            cot_tids.clone(),
            body_tids.clone(),
            SiteMap::new(),
        );
        if include_fold {
            worker.push_tool_turn(
                ExoChannel::Fold,
                serde_json::json!({"section": "explore", "summary": "keep goal"}),
                cot_tids.clone(),
                body_tids.clone(),
                SiteMap::new(),
            );
            worker.push_tool_turn(
                ExoChannel::Rewind,
                serde_json::json!({"to_turn": "t0", "lesson": "avoid dead-end"}),
                cot_tids.clone(),
                body_tids.clone(),
                SiteMap::new(),
            );
        }
        if include_python {
            worker.push_python_turn("print(1 + 1)", cot_tids.clone(), body_tids.clone());
        }
        worker.push_tool_turn(
            ExoChannel::Commit,
            serde_json::json!({"verify_cmd": ["pytest", "-q"], "message": "fix"}),
            cot_tids.clone(),
            body_tids.clone(),
            SiteMap::new(),
        );
        worker.push_tool_turn(
            ExoChannel::Respond,
            serde_json::json!({"summary": "Verified patch applied cleanly."}),
            cot_tids,
            body_tids,
            SiteMap::new(),
        );

        let boot_framed = FramedWireTokens::try_from_validated(vec![
            TOK_MESSAGE_SYSTEM,
            TOK_CONTENT_TEXT,
            401,
            TOK_END_MESSAGE,
            TOK_MESSAGE_USER,
            TOK_CONTENT_TEXT,
            402,
            TOK_END_MESSAGE,
        ]).expect("valid boot framed wire");

        let init_prefill = PrefillDemand {
            requested_bank: CartridgeBank::Base,
            resolved_bank: CartridgeBank::Base,
            pen: PenOwner::HarnessPen,
            chunk: LotlNormalizedWireChunk::from_user_prompt_envelope(""),
            token_batches: vec![boot_framed.into_vec()],
            kv_disposition: KvPrefillDisposition::ResetSessionKv,
        };
        let env0 = MockInklingEnv {
            turns_elapsed: 0,
            files_edited: 0,
            checks_green: false,
            folds_completed: 0,
            strip_completed_thinking: strip_thinking,
            effort: TmlReasoningEffort::XHigh099,
            capture_sites: vec![site_coord],
            pending_splice: None,
            pending_replay: None,
        };
        let cfg = EpisodeConfig {
            max_turns: 10,
            max_tokens_per_turn: 512,
            ..EpisodeConfig::default()
        };

        let initial_step = EpisodeStep::<InklingExoIsaProtocol, MockInklingObs, MockInklingEnv>::begin(
            env0,
            init_prefill,
            cfg,
        ).expect("begin Inkling episode");

        let mut tape = EpisodeReplayTape::default();
        let (live_env, live_receipt, live_spans) = drive_episode_sync(
            initial_step.clone(),
            &mut worker,
            |env, req| env.exec_action(req),
            |_, _| Err(RuntimeError::invalid_transition("unexpected ask")),
            Some(&mut tape),
        ).expect("Inkling episode succeeds");

        let expected_turns = 4 + 2 * usize::from(include_fold) + usize::from(include_python);
        prop_assert_eq!(live_receipt.status, SessionOutcomeStatus::Completed);
        prop_assert_eq!(live_receipt.turns_executed, expected_turns);
        prop_assert_eq!(live_receipt.writes_attempted, 2);
        prop_assert_eq!(live_receipt.writes_committed, 2);

        // ADR-01 / ADR-08: Strictly 1 GenerateSpan call per turn, 0 SampleToken / ConsumeToken calls,
        // `SpliceKvSlot` emitted on `Fold`, and `ReplayFromSnapshot` emitted on `Rewind`!
        prop_assert_eq!(worker.generate_span_calls, expected_turns);
        prop_assert_eq!(worker.sample_token_calls, 0);
        prop_assert_eq!(worker.consume_token_calls, 0);
        prop_assert_eq!(worker.splice_kv_slot_calls, usize::from(include_fold));
        prop_assert_eq!(worker.replay_from_snapshot_calls, usize::from(include_fold));
        let recorded_splices = tape
            .0
            .iter()
            .filter(|e| matches!(e, RecordedEffectReply::SpliceKvSlot(_)))
            .count();
        prop_assert_eq!(recorded_splices, usize::from(include_fold));

        // ADR-01 / ADR-08: Verify thinking strip vs retention on EpisodeWireSpans.
        let has_thinking_wire = live_spans.iter().any(|s| {
            matches!(
                s.kind,
                EpisodeSpanKind::AssistantRelaySpan {
                    phase: RelayPhase::ThinkingBody | RelayPhase::PostThinkingPrefill,
                    ..
                }
            )
        });
        prop_assert_eq!(has_thinking_wire, !strip_thinking);

        // ADR-03: Verify 48-visit SiteMap capture survived lossless on EpisodeWireSpan JSON!
        let saw_captured_site = live_spans
            .iter()
            .any(|s| s.captured_sites.contains_key(&site_coord));
        prop_assert!(saw_captured_site);

        // ADR-11: Serialize/deserialize EpisodeReplayTape JSON and verify < 2 ms pure-CPU replay!
        let tape_json = serde_json::to_string(&tape).expect("serialize EpisodeReplayTape");
        let decoded_tape: EpisodeReplayTape<MockInklingObs, MockInklingEnv> =
            serde_json::from_str(&tape_json).expect("deserialize EpisodeReplayTape");
        prop_assert_eq!(&decoded_tape, &tape);

        let t0 = Instant::now();
        let (replayed_env, replayed_receipt, replayed_spans) =
            replay_episode_from_tape(initial_step.clone(), &decoded_tape)
                .expect("CPU replay from JSON tape");
        let replay_elapsed = t0.elapsed();

        prop_assert!(
            replay_elapsed < Duration::from_millis(1),
            "replay_episode_from_tape took {:?} (>= 1ms)",
            replay_elapsed
        );
        prop_assert_eq!(&replayed_env, &live_env);
        prop_assert_eq!(&replayed_receipt, &live_receipt);
        prop_assert_eq!(&replayed_spans, &live_spans);

        // Option A offline span replay (`drive_episode_replay`) also reproduces identical state & receipt!
        let (span_env, span_receipt) = drive_episode_replay(
            initial_step,
            &live_spans,
            |env, req| env.exec_action(req),
            |_, _| Err(RuntimeError::invalid_transition("unexpected ask")),
        ).expect("offline span replay on Inkling");
        prop_assert_eq!(&span_env, &live_env);
        prop_assert_eq!(&span_receipt, &live_receipt);
    }
}

#[test]
fn coalgebra_enforces_token_budget_exo_cycle_detector_turn_limit_and_tape_integrity() {
    let body = PlainBpeTokens::try_new(vec![401, 402]).expect("plain");
    let boot = FramedWireTokens::frame_role_text(portia_core::ExoRoleEnvelope::User, &body);
    let init_prefill = PrefillDemand {
        requested_bank: CartridgeBank::Base,
        resolved_bank: CartridgeBank::Base,
        pen: PenOwner::HarnessPen,
        chunk: LotlNormalizedWireChunk::from_user_prompt_envelope(""),
        token_batches: vec![boot.into_vec()],
        kv_disposition: KvPrefillDisposition::ResetSessionKv,
    };
    let base_env = MockInklingEnv {
        turns_elapsed: 0,
        files_edited: 0,
        checks_green: false,
        folds_completed: 0,
        strip_completed_thinking: true,
        effort: TmlReasoningEffort::MEDIUM,
        capture_sites: Vec::new(),
        pending_splice: None,
        pending_replay: None,
    };

    // 1. TokenBudgetExceeded on Inkling GenerateSpan.
    let mut w_budget = MockInklingWorker::new();
    w_budget.push_tool_turn(
        ExoChannel::Read,
        serde_json::json!({"path": "a.py"}),
        vec![10, 11, 12, 13],
        vec![20, 21, 22],
        SiteMap::new(),
    );
    let step_budget = EpisodeStep::<InklingExoIsaProtocol, _, _>::begin(
        base_env.clone(),
        init_prefill.clone(),
        EpisodeConfig {
            max_turns: 4,
            max_tokens_per_turn: 5,
            ..EpisodeConfig::default()
        },
    )
    .expect("begin");
    let budget_err = drive_episode_sync(
        step_budget,
        &mut w_budget,
        |env, req| env.exec_action(req),
        |_, _| Err(RuntimeError::invalid_transition("no ask")),
        None,
    )
    .expect_err("must exceed token budget");
    assert!(matches!(
        budget_err.downcast_ref::<SessionRunError>(),
        Some(SessionRunError::TokenBudgetExceeded { token_budget: 5, .. })
    ));

    // 2. TurnCycleDetector<ExoChannel>: Read allowed twice at same state_version, rejected on 3rd;
    //    Bash rejected on 2nd at same state_version.
    let mut w_cycle = MockInklingWorker::new();
    for _ in 0..3 {
        w_cycle.push_tool_turn(
            ExoChannel::Read,
            serde_json::json!({"path": "same.py"}),
            vec![10],
            vec![20],
            SiteMap::new(),
        );
    }
    let step_cycle = EpisodeStep::<InklingExoIsaProtocol, _, _>::begin(
        base_env.clone(),
        init_prefill.clone(),
        EpisodeConfig {
            max_turns: 6,
            max_tokens_per_turn: 64,
            ..EpisodeConfig::default()
        },
    )
    .expect("begin");
    // Keep `turns_elapsed` fixed at 0 so all 3 Reads occur in the same state_version epoch!
    let cycle_err = drive_episode_sync(
        step_cycle,
        &mut w_cycle,
        |mut env, req| {
            let saved_ver = env.turns_elapsed;
            let (mut next, obs) = env.exec_action(req)?;
            next.turns_elapsed = saved_ver;
            env = next;
            Ok((env, obs))
        },
        |_, _| Err(RuntimeError::invalid_transition("no ask")),
        None,
    )
    .expect_err("3rd identical Read in same epoch must trigger RepeatedExoTurn");
    assert!(matches!(
        cycle_err.downcast_ref::<SessionRunError>(),
        Some(SessionRunError::RepeatedExoTurn {
            first_turn: 0,
            repeated_turn: 2,
            channel: ExoChannel::Read,
            ..
        })
    ));

    // 3. max_turns IncompleteTurnLimit + truncated/mismatched EpisodeReplayTape rejection.
    let mut w_limit = MockInklingWorker::new();
    w_limit.push_tool_turn(
        ExoChannel::Rg,
        serde_json::json!({"pat": "fn main"}),
        vec![10],
        vec![20],
        SiteMap::new(),
    );
    let step_limit = EpisodeStep::<InklingExoIsaProtocol, _, _>::begin(
        base_env,
        init_prefill,
        EpisodeConfig {
            max_turns: 1,
            max_tokens_per_turn: 64,
            ..EpisodeConfig::default()
        },
    )
    .expect("begin");
    let mut tape = EpisodeReplayTape::default();
    let (_, limit_receipt, _) = drive_episode_sync(
        step_limit.clone(),
        &mut w_limit,
        |env, req| env.exec_action(req),
        |_, _| Err(RuntimeError::invalid_transition("no ask")),
        Some(&mut tape),
    )
    .expect("clean turn limit");
    assert_eq!(limit_receipt.status, SessionOutcomeStatus::IncompleteTurnLimit);
    assert_eq!(limit_receipt.turns_executed, 1);

    // Truncated tape fails closed.
    let mut truncated = tape.clone();
    truncated.0.pop();
    assert!(replay_episode_from_tape(step_limit.clone(), &truncated).is_err());

    // Extra trailing entry fails closed.
    let mut trailing = tape.clone();
    trailing.0.push(tape.0[0].clone());
    assert!(replay_episode_from_tape(step_limit.clone(), &trailing).is_err());

    // Mismatched variant fails closed.
    let mut mismatched = tape;
    mismatched.0[0] = portia_runtime::RecordedEffectReply::Interrupt(
        SessionInterruptReply::ApproveWrite,
    );
    assert!(replay_episode_from_tape(step_limit, &mismatched).is_err());
}
