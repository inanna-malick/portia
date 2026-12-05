//! Anchor prefix preparation and `RelayMachine<QwenChatMlProtocol>` sibling turn continuation.

use super::{SqlDeflateAnchor, SqlFlightDeflateConfig};
use anyhow::{bail, ensure, Context, Result};
use portia_core::relay::protocol::{GenerationStopReason, QwenSiblingLaneOutput};
use portia_core::relay::{
    BankResolutionPolicy, CompletedRelayTurn, NonEmptyLiterals, QwenTurnWireStyle, RelayMachine,
    RelayPhase, TypedTurnAction, PLAN_BODY_SINGLE_LINE_LARK, POST_MODE_FRAMING,
    POST_THINK_MODE_OPEN_FRAMING, POST_THINK_TURN_OPEN_PREFILL,
};
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, NormalizedWireChunk,
    PayloadGrammarAutomaton, PenOwner,
};
use portia_runtime::{CachedTurnGrammar, CaptureRequest, WorkerTransport};

pub(super) struct PreparedAnchorPrefix {
    pub phase: RelayPhase,
    pub bank: CartridgeBank,
    pub opener_text: String,
    pub grammar: Option<GrammarCartridgeSpec>,
    pub max_new: usize,
    pub think_open_ids: Vec<u32>,
    pub think_body_ids: Vec<u32>,
    pub think_close_id: u32,
    pub mode_open_ids: Vec<u32>,
    pub mode_label_ids: Vec<u32>,
}

fn prefill_baseline_thinking<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    think_bank: CartridgeBank,
    baseline_thinking: &str,
    think_close_id: u32,
) -> Result<(Vec<u32>, Vec<u32>)> {
    let open_ids = worker
        .prefill(
            think_bank,
            PenOwner::HarnessPen,
            NormalizedWireChunk::normalize(POST_THINK_TURN_OPEN_PREFILL, None),
            KvPrefillDisposition::AppendIntraTurnKv,
            &CaptureRequest::none(),
        )?
        .token_ids;
    let body_ids = if baseline_thinking.is_empty() {
        Vec::new()
    } else {
        worker
            .prefill(
                think_bank,
                PenOwner::PayloadPen,
                NormalizedWireChunk::normalize(baseline_thinking, None),
                KvPrefillDisposition::AppendIntraTurnKv,
                &CaptureRequest::none(),
            )?
            .token_ids
    };
    worker.consume_token(
        think_bank,
        PenOwner::PayloadPen,
        think_close_id,
        &CaptureRequest::none(),
    )?;
    Ok((open_ids, body_ids))
}

pub(super) fn prepare_anchor_prefix_and_opener<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    cfg: &SqlFlightDeflateConfig,
    grammar: &CachedTurnGrammar,
    policy: &BankResolutionPolicy,
) -> Result<PreparedAnchorPrefix> {
    let think_bank = policy.resolve(CartridgeBank::ThinkingStance);
    let orient_bank = policy.resolve(CartridgeBank::OrientTrunk);
    let think_close_id = worker.provenance().qwen_thinking_tokens().think_close;
    match cfg.anchor {
        SqlDeflateAnchor::Thinking => Ok(PreparedAnchorPrefix {
            phase: RelayPhase::ThinkingBody,
            bank: think_bank,
            opener_text: POST_THINK_TURN_OPEN_PREFILL.to_string(),
            grammar: None,
            max_new: cfg.decode_policy.max_thinking_tokens.min(256),
            think_open_ids: Vec::new(),
            think_body_ids: Vec::new(),
            think_close_id,
            mode_open_ids: Vec::new(),
            mode_label_ids: Vec::new(),
        }),
        SqlDeflateAnchor::Mode => {
            let (think_open_ids, think_body_ids) = prefill_baseline_thinking(
                worker,
                think_bank,
                &cfg.baseline_thinking,
                think_close_id,
            )?;
            let mut lits = grammar
                .legal_modes()
                .into_iter()
                .map(|m| format!(" {}]", m.as_str()));
            let first = lits.next().context("no legal SQL modes")?;
            Ok(PreparedAnchorPrefix {
                phase: RelayPhase::ModeLabel,
                bank: orient_bank,
                opener_text: POST_THINK_MODE_OPEN_FRAMING.to_string(),
                grammar: Some(GrammarCartridgeSpec::LiteralSet(
                    NonEmptyLiterals::from_nonempty(first, lits),
                )),
                max_new: 4,
                think_open_ids,
                think_body_ids,
                think_close_id,
                mode_open_ids: Vec::new(),
                mode_label_ids: Vec::new(),
            })
        }
        SqlDeflateAnchor::Plan => {
            let mode = cfg
                .baseline_mode
                .context("Plan anchor requires baseline_mode")?;
            let plan_bank = policy.resolve(CartridgeBank::ModePlan(mode));
            let (think_open_ids, think_body_ids) = prefill_baseline_thinking(
                worker,
                think_bank,
                &cfg.baseline_thinking,
                think_close_id,
            )?;
            let mode_open_ids = worker
                .prefill(
                    orient_bank,
                    PenOwner::HarnessPen,
                    NormalizedWireChunk::normalize(POST_THINK_MODE_OPEN_FRAMING, Some(mode)),
                    KvPrefillDisposition::AppendIntraTurnKv,
                    &CaptureRequest::none(),
                )?
                .token_ids;
            let mode_label_ids = worker
                .prefill(
                    orient_bank,
                    PenOwner::RouterPen,
                    NormalizedWireChunk::normalize(&format!(" {}]", mode.as_str()), Some(mode)),
                    KvPrefillDisposition::AppendIntraTurnKv,
                    &CaptureRequest::none(),
                )?
                .token_ids;
            Ok(PreparedAnchorPrefix {
                phase: RelayPhase::PlanBody,
                bank: plan_bank,
                opener_text: POST_MODE_FRAMING.to_string(),
                grammar: Some(GrammarCartridgeSpec::lark(PLAN_BODY_SINGLE_LINE_LARK)),
                max_new: 64,
                think_open_ids,
                think_body_ids,
                think_close_id,
                mode_open_ids,
                mode_label_ids,
            })
        }
        SqlDeflateAnchor::Payload => {
            let mode = cfg
                .baseline_mode
                .context("Payload anchor requires baseline_mode")?;
            ensure!(
                !cfg.baseline_plan.trim().is_empty(),
                "Payload anchor requires non-empty baseline_plan"
            );
            let plan_bank = policy.resolve(CartridgeBank::ModePlan(mode));
            let payload_bank = policy.resolve(CartridgeBank::ModePayload(mode));
            let (think_open_ids, think_body_ids) = prefill_baseline_thinking(
                worker,
                think_bank,
                &cfg.baseline_thinking,
                think_close_id,
            )?;
            let mode_open_ids = worker
                .prefill(
                    orient_bank,
                    PenOwner::HarnessPen,
                    NormalizedWireChunk::normalize(POST_THINK_MODE_OPEN_FRAMING, Some(mode)),
                    KvPrefillDisposition::AppendIntraTurnKv,
                    &CaptureRequest::none(),
                )?
                .token_ids;
            let mode_label_ids = worker
                .prefill(
                    orient_bank,
                    PenOwner::RouterPen,
                    NormalizedWireChunk::normalize(&format!(" {}]", mode.as_str()), Some(mode)),
                    KvPrefillDisposition::AppendIntraTurnKv,
                    &CaptureRequest::none(),
                )?
                .token_ids;
            worker.prefill(
                plan_bank,
                PenOwner::PayloadPen,
                NormalizedWireChunk::normalize(
                    &format!("{POST_MODE_FRAMING} {}\n", cfg.baseline_plan.trim()),
                    Some(mode),
                ),
                KvPrefillDisposition::AppendIntraTurnKv,
                &CaptureRequest::none(),
            )?;
            Ok(PreparedAnchorPrefix {
                phase: RelayPhase::PayloadBody,
                bank: payload_bank,
                opener_text: format!("{}\n", mode.route_tag().open_tag()),
                grammar: Some(grammar.grammar_cartridge_spec(mode)),
                max_new: cfg.decode_policy.max_payload_tokens.min(256),
                think_open_ids,
                think_body_ids,
                think_close_id,
                mode_open_ids,
                mode_label_ids,
            })
        }
    }
}

pub(super) fn complete_sibling_turn<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    cfg: &SqlFlightDeflateConfig,
    lane: &QwenSiblingLaneOutput,
    opener_ids: &[u32],
    anchor_pre: &PreparedAnchorPrefix,
    grammar: &CachedTurnGrammar,
    policy: &BankResolutionPolicy,
) -> Result<CompletedRelayTurn> {
    if cfg.anchor == SqlDeflateAnchor::Payload {
        let mode = cfg.baseline_mode.context("missing baseline_mode")?;
        let close_tag = mode.route_tag().close_tag();
        let trimmed = lane.text.trim_end();
        let without_close = trimmed.strip_suffix(close_tag).with_context(|| {
            format!(
                "sibling payload did not close with {close_tag}: {:?}",
                lane.text
            )
        })?;
        let body = without_close
            .strip_suffix('\n')
            .unwrap_or(without_close)
            .to_string();
        let action = TypedTurnAction::parse_for_mode(mode, &body)?;
        return Ok(CompletedRelayTurn {
            mode,
            route: mode.route_tag(),
            thinking: cfg.baseline_thinking.clone(),
            plan: cfg.baseline_plan.clone(),
            payload: body,
            action,
            full_wire_text: lane.text.clone(),
            spans: Vec::new(),
        });
    }

    let slot = lane
        .persisted_kv_slot
        .as_deref()
        .context("non-Payload anchor requires persisted_kv_slot")?;
    worker.select_kv_slot(slot);
    let thinking_tokens = worker.provenance().qwen_thinking_tokens();
    let mut relay = RelayMachine::for_qwen_turn(
        policy.clone(),
        QwenTurnWireStyle::PostThinkDirect,
        thinking_tokens,
        portia_sql_types::lexer::sql_has_unclosed_quote,
    );
    relay.bind_legal_modes(grammar);

    let content_ids: Vec<u32> = match lane.stop_reason {
        GenerationStopReason::StopToken { token_id } => lane
            .emitted_token_ids
            .strip_suffix(&[token_id])
            .unwrap_or(&lane.emitted_token_ids)
            .to_vec(),
        GenerationStopReason::LengthCapCensored | GenerationStopReason::StopDelimiter => {
            lane.emitted_token_ids.clone()
        }
    };

    match cfg.anchor {
        SqlDeflateAnchor::Thinking => {
            let _ = relay.flush_harness_prefill(|_| opener_ids.to_vec())?;
            let think_bank = relay.resolve_bank(CartridgeBank::ThinkingStance);
            match lane.stop_reason {
                GenerationStopReason::StopDelimiter => {
                    relay.step_thinking_body_span(content_ids, &lane.text, None, "")?;
                }
                GenerationStopReason::StopToken { token_id }
                    if token_id == thinking_tokens.think_close =>
                {
                    relay.step_thinking_body_span(
                        content_ids,
                        &lane.text,
                        Some(token_id),
                        "</think>",
                    )?;
                    worker.consume_token(
                        think_bank,
                        PenOwner::PayloadPen,
                        token_id,
                        &CaptureRequest::none(),
                    )?;
                }
                GenerationStopReason::LengthCapCensored => {
                    if !content_ids.is_empty() {
                        relay.step_open_thinking_span(content_ids, lane.text.clone())?;
                    }
                    let span = relay.force_thinking_close()?;
                    worker.consume_token(
                        span.consumer_bank,
                        span.pen,
                        thinking_tokens.think_close,
                        &CaptureRequest::none(),
                    )?;
                }
                other => bail!("unexpected Thinking stop_reason {other:?}"),
            }
        }
        SqlDeflateAnchor::Mode => {
            let _ = relay.flush_harness_prefill(|_| anchor_pre.think_open_ids.clone())?;
            relay.step_thinking_body_span(
                anchor_pre.think_body_ids.clone(),
                &cfg.baseline_thinking,
                Some(anchor_pre.think_close_id),
                "</think>",
            )?;
            let _ = relay.flush_harness_prefill(|_| opener_ids.to_vec())?;
            ensure!(
                !content_ids.is_empty(),
                "Mode sibling emitted 0 content tokens (stop={:?})",
                lane.stop_reason
            );
            relay.step_router_mode_span(content_ids, &lane.text)?;
            ensure!(
                relay.phase() == RelayPhase::PostModePrefill,
                "Mode sibling did not close ']' in {:?}",
                lane.text
            );
        }
        SqlDeflateAnchor::Plan => {
            let mode = cfg.baseline_mode.context("missing baseline_mode")?;
            let _ = relay.flush_harness_prefill(|_| anchor_pre.think_open_ids.clone())?;
            relay.step_thinking_body_span(
                anchor_pre.think_body_ids.clone(),
                &cfg.baseline_thinking,
                Some(anchor_pre.think_close_id),
                "</think>",
            )?;
            let _ = relay.flush_harness_prefill(|_| anchor_pre.mode_open_ids.clone())?;
            relay.step_router_mode_span(
                anchor_pre.mode_label_ids.clone(),
                &format!(" {}]", mode.as_str()),
            )?;
            let _ = relay.flush_harness_prefill(|_| opener_ids.to_vec())?;
            ensure!(
                !content_ids.is_empty(),
                "Plan sibling emitted 0 content tokens (stop={:?})",
                lane.stop_reason
            );
            relay.step_payload_plan_span(content_ids, &lane.text)?;
            if relay.phase() == RelayPhase::PlanBody {
                ensure!(
                    lane.stop_reason == GenerationStopReason::LengthCapCensored
                        && !lane.text.trim().is_empty(),
                    "Plan sibling stopped before closing newline ({:?}): {:?}",
                    lane.stop_reason,
                    lane.text
                );
                let plan_bank = relay.resolve_bank(CartridgeBank::ModePlan(mode));
                let nl_out = worker.prefill(
                    plan_bank,
                    PenOwner::PayloadPen,
                    NormalizedWireChunk::normalize("\n", Some(mode)),
                    KvPrefillDisposition::AppendIntraTurnKv,
                    &CaptureRequest::none(),
                )?;
                ensure!(!nl_out.token_ids.is_empty(), "Plan newline prefill tokenized to 0 IDs");
                relay.step_payload_plan_span(nl_out.token_ids, "\n")?;
            }
        }
        SqlDeflateAnchor::Payload => unreachable!(),
    }

    let mut mounted_phase = None;
    let mut steps = 0usize;
    while relay.phase() != RelayPhase::TurnComplete {
        if relay.active_pen() == PenOwner::HarnessPen {
            mounted_phase = None;
            let bank = relay.active_cartridge_bank();
            let mode = relay.selected_mode();
            let mut prefill_err = None;
            let flush_res = relay.flush_harness_prefill(|text| {
                match worker.prefill(
                    bank,
                    PenOwner::HarnessPen,
                    NormalizedWireChunk::normalize(text, mode),
                    KvPrefillDisposition::AppendIntraTurnKv,
                    &CaptureRequest::none(),
                ) {
                    Ok(out) => out.token_ids,
                    Err(e) => {
                        prefill_err = Some(e);
                        Vec::new()
                    }
                }
            });
            if let Some(e) = prefill_err {
                return Err(e.into());
            }
            let _ = flush_res?;
        } else {
            steps += 1;
            ensure!(steps <= 256, "sibling tail decode exceeded 256 tokens");
            let (phase, pen) = (relay.phase(), relay.active_pen());
            let cart = relay.active_span_cartridge(grammar);
            let g_spec = (mounted_phase != Some(phase)).then(|| {
                mounted_phase = Some(phase);
                cart.grammar
            });
            let sampled = worker.sample_token(cart.weight_bank, pen, phase, None, g_spec, None)?;
            let planned = relay.plan_sampled_trunk_token_under_grammar(
                sampled.token_id,
                &sampled.token_piece,
                grammar,
            )?;
            for &tid in &planned.span.token_ids {
                worker.consume_token(
                    planned.consume_bank,
                    planned.span.pen,
                    tid,
                    &CaptureRequest::none(),
                )?;
            }
        }
    }

    let mut close_err = None;
    let completed_res = relay.into_completed_turn(|close_text| {
        match worker.prefill(
            CartridgeBank::Base,
            PenOwner::HarnessPen,
            NormalizedWireChunk::normalize(close_text, None),
            KvPrefillDisposition::AppendIntraTurnKv,
            &CaptureRequest::none(),
        ) {
            Ok(out) => out.token_ids,
            Err(e) => {
                close_err = Some(e);
                Vec::new()
            }
        }
    });
    if let Some(e) = close_err {
        return Err(e.into());
    }
    Ok(completed_res?)
}
