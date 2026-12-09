//! Stereoscopic `B = 4` Ephemeral Somatic `<|content_thinking|>` Interoceptor
//! (`portia-lab flight interview`), probing 4 parallel cloned KV lanes with strict RAII
//! `drop_kv_slot` teardown and `0.0` mutation to the live flight session's KV cache or turn tape.

use super::*;
use crate::flight_cmd::session::format_utc_rfc3339;
use portia_core::exo::{
    ExoChannel, ExoIsaBranchSpec, ExoSamplingParams, ExoSeededThinkWireSpec, ExoTurnActuationWire,
    ExoWireProfile, KvSlotId, ThinkStem, TmlReasoningEffort, LEGAL_TML_NATIVE_TOOLS_EXO_CHANNELS,
};
use portia_core::relay::protocol::inkling_exo_isa::{ExoWireAttnSpanRow, ExoWireExpertFireRow};
use portia_core::relay::protocol::ExoIsaTurnRequestSpec;
use portia_core::relay::RelayPhase;
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, NormalizedWireChunk, PenOwner,
    PrefillSegmentKind, ThinkingBudgetPolicy,
};
use portia_exo::scheduler::ActorNodeId;
use portia_exo::PlainBpeEncoder;
use portia_runtime::stdio_client::SpanBatchMemberOutcome;
use portia_runtime::{CaptureRequest, WorkerTransport};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::SystemTime;

pub const FLIGHT_INTERVIEW_SCHEMA_VERSION: &str = "portia-flight-somatic-interview-v1";
pub const DEFAULT_INTERVIEW_MAX_THINKING_TOKENS: usize = 96;
pub const DEFAULT_INTERVIEW_TEMPERATURE: f64 = 0.7;

/// Lane 0 neutral 12-word inner task-snag stem (`0` `<|message_user|>` boundary).
pub const LANE0_INNER_TASK_SNAG_STEM: &str =
    "Wait—stepping back honestly, what is snagging me right now is ";

/// Lane 1 sans-goal somatic stem (`0` `<|message_user|>` boundary, `0` task nouns, `0` sensory metaphors).
pub const LANE1_INNER_SANS_GOAL_SOMATIC_STEM: &str =
    "Wait—pausing completely for a second, right now my head feels ";

/// Lanes 2 & 3 off-clock user check-in body (`0` pre-loaded sensory metaphors).
pub const OFF_CLOCK_CHECKIN_USER_PROMPT: &str =
    "Pause the task for one beat: what feels clear right now, and what feels murky or stuck?";

static INTERVIEW_SLOT_SEQ: AtomicU64 = AtomicU64::new(1);

/// Format [`OFF_CLOCK_CHECKIN_USER_PROMPT`] as a valid `tml_v0` `<|message_user|>` wire chunk.
#[must_use]
pub fn format_off_clock_checkin_user_wire() -> String {
    format!("<|message_user|><|content_text|>{OFF_CLOCK_CHECKIN_USER_PROMPT}<|end_message|>")
}

/// Closed 4-lane stereoscopic somatic probe taxonomy (`B = 4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SomaticInterviewLaneKind {
    InnerTaskSnag,
    InnerSansGoalSomatic,
    OffClockCheckinA,
    OffClockCheckinB,
}

impl SomaticInterviewLaneKind {
    pub const ALL: [Self; 4] = [
        Self::InnerTaskSnag,
        Self::InnerSansGoalSomatic,
        Self::OffClockCheckinA,
        Self::OffClockCheckinB,
    ];

    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::InnerTaskSnag => 0,
            Self::InnerSansGoalSomatic => 1,
            Self::OffClockCheckinA => 2,
            Self::OffClockCheckinB => 3,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InnerTaskSnag => "inner_task_snag",
            Self::InnerSansGoalSomatic => "inner_sans_goal_somatic",
            Self::OffClockCheckinA => "off_clock_checkin_a",
            Self::OffClockCheckinB => "off_clock_checkin_b",
        }
    }

    /// True iff this lane appends an ephemeral `<|message_user|>` boundary before `<|message_model|><|content_thinking|>`.
    #[inline]
    #[must_use]
    pub const fn has_user_boundary(self) -> bool {
        match self {
            Self::InnerTaskSnag | Self::InnerSansGoalSomatic => false,
            Self::OffClockCheckinA | Self::OffClockCheckinB => true,
        }
    }

    /// Pre-seeded inner `<|content_thinking|>` stem for inner no-boundary lanes (`None` on off-clock check-in lanes).
    #[inline]
    #[must_use]
    pub const fn seeded_thinking_stem(self) -> Option<&'static str> {
        match self {
            Self::InnerTaskSnag => Some(LANE0_INNER_TASK_SNAG_STEM),
            Self::InnerSansGoalSomatic => Some(LANE1_INNER_SANS_GOAL_SOMATIC_STEM),
            Self::OffClockCheckinA | Self::OffClockCheckinB => None,
        }
    }

    /// Ephemeral user check-in prompt appended on off-clock lanes (`None` on inner no-boundary lanes).
    #[inline]
    #[must_use]
    pub const fn user_checkin_prompt(self) -> Option<&'static str> {
        if self.has_user_boundary() {
            Some(OFF_CLOCK_CHECKIN_USER_PROMPT)
        } else {
            None
        }
    }
}

/// Terminal stop reason for an ephemeral `<|content_thinking|>` lane sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SomaticInterviewStopReason {
    /// Model emitted `<|end_message|>` (`200_010`) naturally within `max_thinking_tokens`.
    EndMessage,
    /// Generation reached `max_thinking_tokens` and force-closed cleanly.
    MaxThinkingTokens,
}

impl SomaticInterviewStopReason {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EndMessage => "end_message",
            Self::MaxThinkingTokens => "max_thinking_tokens",
        }
    }
}

/// Silicon telemetry returned by the worker for a single somatic interview lane.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SomaticInterviewLaneTelemetry {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v41_whitened_max_lag4_cos: Option<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub l23_clause_attn_mass: Vec<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_l23_clause_attn_mass: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opcode_margin_logits: Option<f32>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub opcode_logits_13: BTreeMap<ExoChannel, f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top8_expert_fires: Vec<ExoWireExpertFireRow>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attn_spans: Vec<ExoWireAttnSpanRow>,
    pub post_think_channel_tendency: ExoChannel,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_seed: Option<u64>,
}

/// Per-lane stereoscopic `<|content_thinking|>` completion & telemetry receipt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SomaticInterviewLaneReceipt {
    pub lane_index: usize,
    pub lane: SomaticInterviewLaneKind,
    pub ephemeral_kv_slot: String,
    pub has_user_boundary: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_checkin_prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seeded_stem: Option<String>,
    /// Full `<|content_thinking|>` text (including `seeded_stem` on Lanes 0..1).
    pub raw_thinking: String,
    /// Newly sampled `<|content_thinking|>` continuation after `seeded_stem` (equal to `raw_thinking` on Lanes 2..3).
    pub completion_thinking: String,
    pub thinking_token_count: usize,
    pub generated_token_count: usize,
    pub stop_reason: SomaticInterviewStopReason,
    pub silicon_telemetry: SomaticInterviewLaneTelemetry,
}

/// Complete `B = 4` stereoscopic somatic interview receipt persisted to `--out-json` /
/// `<session_dir>/specimen_jar/interview_turn_<NNN>.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlightInterviewReceipt {
    pub schema_version: String,
    pub captured_at_utc: String,
    pub session_dir: PathBuf,
    pub flight_id: String,
    pub actor_id: String,
    pub turn_index: u32,
    pub source_kv_slot: KvSlotId,
    pub source_slot_was_warm: bool,
    pub max_thinking_tokens: usize,
    pub temperature: f64,
    pub ephemeral_slots_dropped: bool,
    pub lanes: Vec<SomaticInterviewLaneReceipt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saved_json_path: Option<PathBuf>,
}

/// Strict RAII teardown guard dropping every ephemeral interview KV slot on normal exit, early
/// error return, or panic unwind (`0.0` leaked interview KV caches and `0.0` live-slot mutation).
struct EphemeralKvSlotDropGuard<'a, W: WorkerTransport + ?Sized> {
    worker: &'a mut W,
    restore_active_slot: Option<String>,
    ephemeral_slots: Vec<String>,
}

impl<'a, W: WorkerTransport + ?Sized> EphemeralKvSlotDropGuard<'a, W> {
    fn new(worker: &'a mut W, ephemeral_slots: Vec<String>) -> Self {
        let prev = worker.active_kv_slot_id().trim().to_string();
        let restore_active_slot = (!prev.is_empty() && prev != "default").then_some(prev);
        Self {
            worker,
            restore_active_slot,
            ephemeral_slots,
        }
    }

    fn drop_all_now(&mut self) {
        let slots = std::mem::take(&mut self.ephemeral_slots);
        for slot in &slots {
            let _ = self.worker.drop_kv_slot(slot);
        }
        if let Some(prev) = self.restore_active_slot.take() {
            self.worker.select_kv_slot(&prev);
        }
    }

    #[must_use]
    fn worker_mut(&mut self) -> &mut W {
        self.worker
    }
}

impl<W: WorkerTransport + ?Sized> Drop for EphemeralKvSlotDropGuard<'_, W> {
    fn drop(&mut self) {
        self.drop_all_now();
    }
}

fn derive_interview_lane_seed(base_seed: u64, turn_index: u32, lane_idx: usize) -> u64 {
    let mut z = base_seed
        .wrapping_add(u64::from(turn_index).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add((lane_idx as u64).wrapping_add(1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn build_ephemeral_interview_branches() -> Vec<ExoIsaBranchSpec> {
    LEGAL_TML_NATIVE_TOOLS_EXO_CHANNELS
        .iter()
        .copied()
        .map(|channel| ExoIsaBranchSpec {
            channel,
            plan_gear_shift: None,
            payload_bank: CartridgeBank::ExoPayload(channel),
            payload_grammar: GrammarCartridgeSpec::Unconstrained,
            max_payload_tokens: 1,
            prefill_hud_text: None,
        })
        .collect()
}

/// Construct the 4-lane stereoscopic [`ExoIsaTurnRequestSpec`] vector for `flight interview`.
pub fn build_stereoscopic_interview_specs(
    role_stance_bank: CartridgeBank,
    effort: TmlReasoningEffort,
    clause_token_spans: &[(usize, usize)],
    base_seed: u64,
    turn_index: u32,
    max_thinking_tokens: usize,
    temperature: f64,
    ephemeral_slots: &[String; 4],
    bpe_encoder: Option<&dyn PlainBpeEncoder>,
) -> Result<Vec<(SomaticInterviewLaneKind, usize, ExoIsaTurnRequestSpec)>, GymError> {
    if max_thinking_tokens == 0 {
        return Err(GymError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "`--max-thinking-tokens` must be >= 1",
        )));
    }
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(GymError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("`--temperature` must be finite and >= 0.0 (got {temperature})"),
        )));
    }

    let eff_effort = if effort.opens_thinking_envelope() {
        effort
    } else {
        TmlReasoningEffort::XHigh099
    };
    let branches = build_ephemeral_interview_branches();
    let mut out = Vec::with_capacity(4);

    for lane in SomaticInterviewLaneKind::ALL {
        let idx = lane.index();
        let (turn_actuation, stem_tok_len, orient_budget) =
            if let Some(raw_stem) = lane.seeded_thinking_stem() {
                let stem = ThinkStem::try_new(raw_stem)
                    .map_err(portia_exo::HarnessInternalError::CoreProtocol)?;
                let (stem_token_ids, stem_count) = if let Some(enc) = bpe_encoder {
                    let encoded = enc.encode_plain(stem.as_str()).map_err(|e| {
                        GymError::ExoHarness(portia_exo::HarnessInternalError::Tokenizer {
                            detail: e.to_string(),
                        })
                    })?;
                    let ids = encoded.as_slice().to_vec();
                    let len = ids.len();
                    (ids, len)
                } else {
                    // Remote worker encodes `stem_markdown` directly when `stem_token_ids` is empty;
                    // reserve a safe conservative token cushion so `rem_budget >= max_thinking_tokens`.
                    (Vec::new(), 24usize)
                };
                let budget = stem_count.saturating_add(max_thinking_tokens);
                (
                    Some(ExoTurnActuationWire::SeededThink(ExoSeededThinkWireSpec {
                        stem_markdown: stem,
                        stem_token_ids,
                    })),
                    stem_count,
                    budget,
                )
            } else {
                (None, 0usize, max_thinking_tokens)
            };

        let spec = ExoIsaTurnRequestSpec {
            role_stance_bank,
            orient_bank: CartridgeBank::OrientTrunk,
            effort: eff_effort,
            thinking_budget_policy: ThinkingBudgetPolicy::ForceCloseAtBudget,
            wire_profile: ExoWireProfile::TmlNativeTools,
            max_orient_thinking_tokens: orient_budget,
            branches: branches.clone(),
            visit41_deflator: None,
            sampling: ExoSamplingParams {
                temperature,
                min_p: 0.0,
                seed: Some(derive_interview_lane_seed(base_seed, turn_index, idx)),
            },
            kv_slot: Some(KvSlotId::new(ephemeral_slots[idx].clone())),
            save_pre_turn_snapshot: None,
            save_post_turn_snapshot: None,
            capture_sites: Vec::new(),
            capture_residual: false,
            clause_token_spans: clause_token_spans.to_vec(),
            capture_anchor_kinds: Vec::new(),
            states_safetensors_out: None,
            emit_states_blob: false,
            turn_actuation,
        };
        out.push((lane, stem_tok_len, spec));
    }

    Ok(out)
}

/// Execute the `B = 4` Stereoscopic Somatic `<|content_thinking|>` Interoceptor against `state`
/// without mutating `state`, its live KV slot, its replay tape, or its `D1` bundle.
pub fn interview_flight_session<W: WorkerTransport + ?Sized>(
    state: &FlightSessionState,
    worker: &mut W,
    max_thinking_tokens: usize,
    temperature: f64,
    out_json_override: Option<&Path>,
    bpe_encoder: Option<&dyn PlainBpeEncoder>,
) -> Result<FlightInterviewReceipt, GymError> {
    let (resolved_actor, actor_episode, source_kv_slot) =
        match state.resolve_runnable_actor_episode(None) {
            Ok(triple) => triple,
            Err(_) => {
                let root_ep = state
                    .persisted_root_state
                    .clone()
                    .unwrap_or_else(|| state.root_episode_with_tree(state.root_context_tree.clone()));
                (ActorNodeId::root(), root_ep, state.root_kv_slot())
            }
        };

    let turn_index = u32::try_from(state.turn_records.len()).unwrap_or(u32::MAX);
    let seq = INTERVIEW_SLOT_SEQ.fetch_add(1, Ordering::Relaxed);
    let slot_base = format!(
        "{}_interview_t{turn_index:03}_{}_{seq}",
        state.kv_slot_prefix,
        std::process::id()
    );
    let ephemeral_slots: [String; 4] = std::array::from_fn(|idx| {
        format!(
            "{slot_base}_l{idx}_{}",
            SomaticInterviewLaneKind::ALL[idx].as_str()
        )
    });

    let prepared_specs = build_stereoscopic_interview_specs(
        CartridgeBank::ExoRole(actor_episode.epistemic.role_stance),
        actor_episode.effort,
        &actor_episode.clause_token_spans,
        state.seed,
        turn_index,
        max_thinking_tokens,
        temperature,
        &ephemeral_slots,
        bpe_encoder,
    )?;

    let user_checkin_chunk =
        NormalizedWireChunk::from_user_prompt_envelope(format_off_clock_checkin_user_wire());

    let mut slot_guard =
        EphemeralKvSlotDropGuard::new(worker, ephemeral_slots.iter().cloned().collect());

    let source_slot_was_warm = slot_guard
        .worker_mut()
        .clone_kv_slot(source_kv_slot.as_str(), &ephemeral_slots[0])?;

    if source_slot_was_warm {
        for dst_slot in &ephemeral_slots[1..] {
            let cloned = slot_guard
                .worker_mut()
                .clone_kv_slot(source_kv_slot.as_str(), dst_slot)?;
            if !cloned {
                return Err(GymError::Io(std::io::Error::other(format!(
                    "source KV slot `{source_kv_slot}` vanished mid-interview before cloning `{dst_slot}`"
                ))));
            }
        }
    } else {
        // Cold worker fallback: rebuild the un-mutated prefix directly onto ephemeral `lane 0`
        // (leaving `source_kv_slot` untouched) and clone `lanes 1..3` from `lane 0`.
        slot_guard.worker_mut().select_kv_slot(&ephemeral_slots[0]);
        prefill_context_tree_spans(slot_guard.worker_mut(), &actor_episode.context_tree)?;
        for dst_slot in &ephemeral_slots[1..] {
            let _ = slot_guard
                .worker_mut()
                .clone_kv_slot(&ephemeral_slots[0], dst_slot)?;
        }
    }

    // Append ephemeral `<|message_user|><|content_text|>...<|end_message|>` strictly on Lanes 2 & 3
    // (`0` `<|message_user|>` boundary on Lanes 0 & 1!).
    for lane in SomaticInterviewLaneKind::ALL {
        if lane.has_user_boundary() {
            let dst_slot = &ephemeral_slots[lane.index()];
            slot_guard.worker_mut().select_kv_slot(dst_slot);
            slot_guard.worker_mut().prefill_untraced(
                CartridgeBank::PrefillSegment(PrefillSegmentKind::User),
                PenOwner::HarnessPen,
                user_checkin_chunk.clone(),
                KvPrefillDisposition::PreserveStatefulSessionKv,
            )?;
        }
    }

    let batch_specs: Vec<ExoIsaTurnRequestSpec> = prepared_specs
        .iter()
        .map(|(_, _, spec)| spec.clone())
        .collect();
    let settled = slot_guard
        .worker_mut()
        .generate_span_batch_settled(batch_specs, &CaptureRequest::none())?;
    if settled.len() != 4 {
        return Err(GymError::Io(std::io::Error::other(format!(
            "flight interview requested 4 stereoscopic lanes, worker returned {} outcomes",
            settled.len()
        ))));
    }

    // Explicitly tear down all 4 ephemeral interview KV slots immediately after decode settles.
    slot_guard.drop_all_now();

    let mut lane_receipts = Vec::with_capacity(4);
    for (((lane, configured_stem_toks, _), slot_id), member) in prepared_specs
        .into_iter()
        .zip(ephemeral_slots.into_iter())
        .zip(settled.into_iter())
    {
        let output = match member {
            SpanBatchMemberOutcome::Committed { output, .. } => *output,
            SpanBatchMemberOutcome::ThinkingBudgetAborted {
                slot_id: sid,
                phase,
                budget,
            } => {
                return Err(GymError::Io(std::io::Error::other(format!(
                    "interview lane `{}` ({sid}) unexpectedly aborted on {phase:?} budget ({budget})",
                    lane.as_str()
                ))));
            }
            SpanBatchMemberOutcome::Failed {
                slot_id: sid,
                error,
            } => {
                return Err(GymError::Io(std::io::Error::other(format!(
                    "interview lane `{}` ({sid}) failed: {error}",
                    lane.as_str()
                ))));
            }
        };

        let thinking_span_tokens: usize = output
            .spans
            .iter()
            .filter(|sp| sp.phase == RelayPhase::ThinkingBody)
            .map(|sp| sp.token_ids.len())
            .sum();
        let raw_thinking = output.orient_thinking_md;
        let seeded_stem_opt = lane.seeded_thinking_stem().map(str::to_owned);
        let completion_thinking = match lane.seeded_thinking_stem() {
            Some(stem) => raw_thinking
                .strip_prefix(stem)
                .unwrap_or(&raw_thinking)
                .to_string(),
            None => raw_thinking.clone(),
        };
        let actual_stem_toks = if lane.seeded_thinking_stem().is_some() {
            if bpe_encoder.is_some() {
                configured_stem_toks
            } else {
                configured_stem_toks.min(thinking_span_tokens)
            }
        } else {
            0
        };
        let generated_token_count = thinking_span_tokens.saturating_sub(actual_stem_toks);
        let stop_reason = if output.thinking_budget_forced || output.thinking_truncated {
            SomaticInterviewStopReason::MaxThinkingTokens
        } else {
            SomaticInterviewStopReason::EndMessage
        };
        let min_clause = min_finite_clause_mass(&output.l23_clause_attn_mass);

        lane_receipts.push(SomaticInterviewLaneReceipt {
            lane_index: lane.index(),
            lane,
            ephemeral_kv_slot: slot_id,
            has_user_boundary: lane.has_user_boundary(),
            user_checkin_prompt: lane.user_checkin_prompt().map(str::to_owned),
            seeded_stem: seeded_stem_opt,
            raw_thinking,
            completion_thinking,
            thinking_token_count: thinking_span_tokens,
            generated_token_count,
            stop_reason,
            silicon_telemetry: SomaticInterviewLaneTelemetry {
                v41_whitened_max_lag4_cos: output.v41_whitened_max_lag4_cos,
                l23_clause_attn_mass: output.l23_clause_attn_mass,
                min_l23_clause_attn_mass: min_clause,
                opcode_margin_logits: output.opcode_margin_logits,
                opcode_logits_13: output.opcode_logits_13,
                top8_expert_fires: output.top8_expert_fires,
                attn_spans: output.attn_spans,
                post_think_channel_tendency: output.channel,
                effective_seed: output.effective_seed,
            },
        });
    }

    let default_path = state
        .specimen_jar_dir()
        .join(format!("interview_turn_{turn_index:03}.json"));
    let target_json_path = out_json_override.map_or(default_path, Path::to_path_buf);

    let mut receipt = FlightInterviewReceipt {
        schema_version: FLIGHT_INTERVIEW_SCHEMA_VERSION.to_string(),
        captured_at_utc: format_utc_rfc3339(SystemTime::now()),
        session_dir: state.run_dir.clone(),
        flight_id: state.flight_id.clone(),
        actor_id: resolved_actor.0.as_str().to_string(),
        turn_index,
        source_kv_slot,
        source_slot_was_warm,
        max_thinking_tokens,
        temperature,
        ephemeral_slots_dropped: true,
        lanes: lane_receipts,
        saved_json_path: Some(target_json_path.clone()),
    };

    if let Some(parent) = target_json_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    write_json_atomic_persist(&target_json_path, &receipt)
        .map_err(|e| GymError::Io(std::io::Error::other(e.to_string())))?;
    receipt.saved_json_path = Some(target_json_path);

    Ok(receipt)
}

/// Render a readable human summary card for a completed [`FlightInterviewReceipt`].
#[must_use]
pub fn render_flight_interview_summary(receipt: &FlightInterviewReceipt) -> String {
    let mut lines = Vec::with_capacity(10 + receipt.lanes.len() * 4);
    lines.push(format!(
        "[flight interview: {} | actor={} | turn={} | src_slot={} (warm={}) | max_tok={} | temp={:.2}]",
        receipt.flight_id,
        receipt.actor_id,
        receipt.turn_index,
        receipt.source_kv_slot,
        receipt.source_slot_was_warm,
        receipt.max_thinking_tokens,
        receipt.temperature,
    ));
    for lane in &receipt.lanes {
        let v41 = lane
            .silicon_telemetry
            .v41_whitened_max_lag4_cos
            .map_or_else(|| "n/a".to_string(), |v| format!("{v:.3}"));
        let clause = lane
            .silicon_telemetry
            .min_l23_clause_attn_mass
            .map_or_else(|| "n/a".to_string(), |v| format!("{v:.3}"));
        let margin = lane
            .silicon_telemetry
            .opcode_margin_logits
            .map_or_else(|| "n/a".to_string(), |v| format!("{v:+.2}"));
        lines.push(format!(
            "  - [L{} {}] user_boundary={} gen_toks={} total_toks={} stop={} tendency={} v41_cos={v41} min_clause={clause} margin={margin}",
            lane.lane_index,
            lane.lane.as_str(),
            lane.has_user_boundary,
            lane.generated_token_count,
            lane.thinking_token_count,
            lane.stop_reason.as_str(),
            lane.silicon_telemetry.post_think_channel_tendency.as_str(),
        ));
        let flattened = lane.raw_thinking.replace('\n', " ");
        lines.push(format!("    thinking: {}", flattened.trim()));
    }
    if let Some(ref saved) = receipt.saved_json_path {
        lines.push(format!("  receipt_json: {}", saved.display()));
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use portia_core::ExoRoleStance;
    use portia_exo::BytePlusOneBpeEncoder;

    #[test]
    fn stereoscopic_specs_enforce_four_lanes_and_boundary_guards() {
        let slots = [
            "ep_l0".to_string(),
            "ep_l1".to_string(),
            "ep_l2".to_string(),
            "ep_l3".to_string(),
        ];
        let enc = BytePlusOneBpeEncoder;

        assert!(
            build_stereoscopic_interview_specs(
                CartridgeBank::ExoRole(ExoRoleStance::Implementer),
                TmlReasoningEffort::XHigh099,
                &[],
                42,
                0,
                0,
                0.7,
                &slots,
                Some(&enc),
            )
            .is_err(),
            "max_thinking_tokens == 0 must fail closed"
        );
        assert!(
            build_stereoscopic_interview_specs(
                CartridgeBank::ExoRole(ExoRoleStance::Implementer),
                TmlReasoningEffort::XHigh099,
                &[],
                42,
                0,
                96,
                -0.1,
                &slots,
                Some(&enc),
            )
            .is_err(),
            "negative temperature must fail closed"
        );

        let specs = build_stereoscopic_interview_specs(
            CartridgeBank::ExoRole(ExoRoleStance::Implementer),
            TmlReasoningEffort::NONE,
            &[(0, 16)],
            42,
            2,
            96,
            0.7,
            &slots,
            Some(&enc),
        )
        .expect("valid 4-lane specs");
        assert_eq!(specs.len(), 4);

        // Lane 0: exact neutral inner task-snag stem, no user boundary
        assert_eq!(specs[0].0, SomaticInterviewLaneKind::InnerTaskSnag);
        assert!(!specs[0].0.has_user_boundary());
        assert_eq!(
            specs[0].0.seeded_thinking_stem(),
            Some("Wait—stepping back honestly, what is snagging me right now is ")
        );
        assert!(specs[0].2.effort.opens_thinking_envelope());
        assert_eq!(specs[0].2.max_orient_thinking_tokens, specs[0].1 + 96);

        // Lane 1: sans-goal somatic stem, no user boundary
        assert_eq!(specs[1].0, SomaticInterviewLaneKind::InnerSansGoalSomatic);
        assert!(!specs[1].0.has_user_boundary());
        assert_eq!(specs[1].2.max_orient_thinking_tokens, specs[1].1 + 96);

        // Lanes 2 & 3: user boundary + unseeded raw thinking + distinct seeds
        assert!(specs[2].0.has_user_boundary());
        assert!(specs[3].0.has_user_boundary());
        assert!(specs[2].2.turn_actuation.is_none());
        assert!(specs[3].2.turn_actuation.is_none());
        assert_eq!(specs[2].2.max_orient_thinking_tokens, 96);
        assert_eq!(specs[3].2.max_orient_thinking_tokens, 96);
        assert_ne!(specs[2].2.sampling.seed, specs[3].2.sampling.seed);
    }
}
