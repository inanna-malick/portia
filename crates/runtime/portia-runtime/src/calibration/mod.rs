//! Rust-driven calibration harvester (`drive_teacher_forced_or_on_policy_capture_turn` and
//! `drive_calibration_turn_with_prefix_cache`) over dumb-tensor `Prefill` / `SampleToken` /
//! `ConsumeToken` worker RPCs.

mod forced;
mod plan;
mod prefix_cache;
mod types;

pub use plan::plan_ended_complete_sentence;
pub use prefix_cache::{CalibrationPrefixSlotCache, MAX_CALIBRATION_PREFIX_SLOTS};
pub use types::{
    canonical_mode_header_tokens_with_pieces, classify_payload_capture_boundaries,
    validate_alternating_chatml_roles, validate_calibration_history, CalibrationHistoryEntry,
    CalibrationPlanMode, CalibrationTurnCapture, CaptureBoundary, CapturedPayloadBoundaryRow,
    CapturedPlanStepRow, ForcedPayloadSpec, RouterBackgroundStep,
};

use crate::error::{CalibrationError, Result, WorkerFatalError};
use crate::stdio_client::{CaptureRequest, WorkerTransport};
use crate::wire::{
    emit_replay_spans_for_turn_with_style, partition_user_prompt_prefill_spans, EpisodeSpanKind,
};
use forced::resolve_forced_payload_tokens;
use plan::step_calibration_plan;
use portia_core::bpe::{heal_delimiter_crossing, QwenThinkingTokens, TOKEN_CLOSE_BRACKET};
use portia_core::relay::{
    GenerateRawTokensRequest, QwenTurnWireStyle, RelayPhase, POST_THINK_MODE_OPEN_FRAMING,
    POST_THINK_TURN_OPEN_PREFILL, TURN_CLOSE_SUFFIX, TURN_OPEN_PREFILL,
};
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, Mode, NormalizedWireChunk,
    PenOwner, PrefillSegmentKind,
};

/// Drive a single calibration capture turn without cross-turn KV slot caching
/// (delegates to [`drive_calibration_turn_with_prefix_cache`] with `prefix_cache = None`).
pub fn drive_teacher_forced_or_on_policy_capture_turn<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    turn_index: usize,
    history: &[CalibrationHistoryEntry],
    oracle_mode: Mode,
    plan_mode: CalibrationPlanMode,
    forced_payload: ForcedPayloadSpec,
    capture: &CaptureRequest,
) -> Result<CalibrationTurnCapture> {
    drive_calibration_turn_with_prefix_cache(
        worker,
        None,
        turn_index,
        history,
        oracle_mode,
        plan_mode,
        forced_payload,
        capture,
    )
}

/// Drive a single calibration capture turn (`[MODE:` -> forced `" <MODE>]"` incl. `]` `tid=60` under
/// `OrientTrunk` -> on-policy or teacher-forced `Plan:` under `ModePlan(mode)` -> forced payload
/// under `ModePayload(mode)` -> close-tag + `<|im_end|>\n` under `Base`), optionally reusing and
/// snapshotting `history` KV prefixes via a bounded 6-slot [`CalibrationPrefixSlotCache`].
#[allow(clippy::too_many_arguments)]
pub fn drive_calibration_turn_with_prefix_cache<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    mut prefix_cache: Option<&mut CalibrationPrefixSlotCache>,
    turn_index: usize,
    history: &[CalibrationHistoryEntry],
    oracle_mode: Mode,
    plan_mode: CalibrationPlanMode,
    forced_payload: ForcedPayloadSpec,
    capture: &CaptureRequest,
) -> Result<CalibrationTurnCapture> {
    validate_calibration_history(history)?;
    let policy = worker.bank_resolution_policy();
    let wire_style = worker.provenance().qwen_turn_wire_style();
    let restored_k = match prefix_cache.as_deref_mut() {
        Some(cache) => cache.restore_longest_prefix_into_default(worker, history)?,
        None => 0,
    };
    if restored_k == 0 {
        worker.reset_session()?;
    }

    // 1. Reconstruct `prefix_wire` in pure Rust for any cloned prefix `history[..restored_k]`
    //    (0 worker RPCs!), prefill remaining `history[restored_k..]` via `prefill_untraced`,
    //    optionally snapshot `"default"` into LRU before turn-open, then drive `PreThinkWithPlan`
    //    or `PostThinkDirect` turn capture.
    let mut prefix_wire = String::new();
    let mut cur_disp = KvPrefillDisposition::ResetSessionKv;
    let mut hist_turn_idx = 0usize;
    for (entry_idx, entry) in history.iter().enumerate() {
        let is_cached_prefix = entry_idx < restored_k;
        match entry {
            CalibrationHistoryEntry::UserPrompt(prompt) => {
                for seg in partition_user_prompt_prefill_spans(prompt, cur_disp, &policy) {
                    prefix_wire.push_str(&seg.text);
                    if !is_cached_prefix {
                        worker.prefill_untraced(
                            seg.resolved_bank,
                            PenOwner::HarnessPen,
                            seg.chunk,
                            seg.kv_disposition,
                        )?;
                    }
                    cur_disp = KvPrefillDisposition::AppendIntraTurnKv;
                }
            }
            CalibrationHistoryEntry::AssistantTurn {
                mode,
                plan,
                payload,
            } => {
                let spans = emit_replay_spans_for_turn_with_style(
                    hist_turn_idx,
                    *mode,
                    plan,
                    payload,
                    &policy,
                    wire_style,
                );
                hist_turn_idx += 1;
                for span in spans {
                    prefix_wire.push_str(&span.text);
                    if !is_cached_prefix {
                        worker.prefill_untraced(
                            span.resolved_bank,
                            span.pen,
                            span.to_wire_chunk(),
                            cur_disp,
                        )?;
                    }
                    cur_disp = KvPrefillDisposition::AppendIntraTurnKv;
                }
            }
            CalibrationHistoryEntry::ToolObs(obs_chunk) => {
                prefix_wire.push_str(obs_chunk.as_str());
                if !is_cached_prefix {
                    let res_bank =
                        policy.resolve(CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs));
                    worker.prefill_untraced(
                        res_bank,
                        PenOwner::HarnessPen,
                        obs_chunk.clone().into_normalized(),
                        cur_disp,
                    )?;
                }
                cur_disp = KvPrefillDisposition::AppendIntraTurnKv;
            }
        }
    }

    if let Some(cache) = prefix_cache {
        if !history.is_empty() && restored_k < history.len() {
            let _ = cache.snapshot_default_into_lru(worker, history)?;
        }
    }

    if wire_style == QwenTurnWireStyle::PostThinkDirect {
        return drive_post_think_calibration_turn_after_history(
            worker,
            turn_index,
            &prefix_wire,
            oracle_mode,
            plan_mode,
            forced_payload,
            capture,
            &policy,
        );
    }
    let orient_res = policy.resolve(CartridgeBank::OrientTrunk);
    let open_out = worker.prefill(
        orient_res,
        PenOwner::HarnessPen,
        NormalizedWireChunk::normalize(TURN_OPEN_PREFILL, None),
        KvPrefillDisposition::AppendIntraTurnKv,
        capture,
    )?;
    let router_decision_layers = open_out.captured_layers;
    let mut span0_tids = open_out.token_ids;

    // 2. Consume `<space><MODE>]` INCLUDING closing `]` (`tid = 60`) under `OrientTrunk`!
    let mode_header = canonical_mode_header_tokens_with_pieces(oracle_mode);
    debug_assert_eq!(mode_header.last().map(|&(t, _)| t), Some(TOKEN_CLOSE_BRACKET));
    let mut router_background = Vec::with_capacity(mode_header.len());
    for (tid, piece) in mode_header {
        let out = worker.consume_token(orient_res, PenOwner::RouterPen, tid, capture)?;
        span0_tids.push(tid);
        router_background.push(RouterBackgroundStep {
            token_id: tid,
            token_piece: piece.to_string(),
            captured_layers: out.captured_layers,
        });
    }

    // 3. Switch to `ModePlan(oracle_mode)` at `\nPlan:` (`tid = 198`) and capture `PlanBody` states.
    let plan_res = policy.resolve(CartridgeBank::ModePlan(oracle_mode));
    let plan_open = worker.prefill(
        plan_res,
        PenOwner::HarnessPen,
        NormalizedWireChunk::normalize("\nPlan:", Some(oracle_mode)),
        KvPrefillDisposition::AppendIntraTurnKv,
        capture,
    )?;
    let mut span1_tids = plan_open.token_ids;
    let plan_outcome = step_calibration_plan(
        worker,
        oracle_mode,
        plan_res,
        plan_mode,
        capture,
        plan_open.captured_layers,
        plan_open.top_token_ids,
        &mut span1_tids,
    )?;
    let generated_plan_line = plan_outcome.generated_plan_line;
    let plan_rows = plan_outcome.plan_rows;

    // 4. Prefill remaining `</think>\n<{sql|to_user}>\n` under `ModePayload(oracle_mode)` WITH capture (pos 0 = `Opener`).
    let payload_res = policy.resolve(CartridgeBank::ModePayload(oracle_mode));
    let (mut span2_tids, mut prev_layers, mut prev_top_ids) =
        if plan_outcome.remaining_post_plan_framing.is_empty() {
            (Vec::new(), plan_outcome.last_layers, plan_outcome.last_top_ids)
        } else {
            let post_plan_out = worker.prefill(
                payload_res,
                PenOwner::HarnessPen,
                NormalizedWireChunk::normalize(
                    &plan_outcome.remaining_post_plan_framing,
                    Some(oracle_mode),
                ),
                KvPrefillDisposition::AppendIntraTurnKv,
                capture,
            )?;
            (
                post_plan_out.token_ids,
                post_plan_out.captured_layers,
                post_plan_out.top_token_ids,
            )
        };

    // 5. Force payload body under `ModePayload(oracle_mode)` and `\n<close_tag>` detaching to `Base`!
    let (body_tokens, close_tag_tokens) = resolve_forced_payload_tokens(
        worker,
        oracle_mode,
        payload_res,
        forced_payload,
        capture,
        &mut prev_layers,
        &mut prev_top_ids,
    )?;
    let boundaries = classify_payload_capture_boundaries(&body_tokens.tokens, &close_tag_tokens.tokens);
    let mut payload_rows = Vec::with_capacity(boundaries.len());
    for (pos, boundary) in boundaries {
        let step = if pos < body_tokens.steps.len() {
            &body_tokens.steps[pos]
        } else {
            &close_tag_tokens.steps[pos - body_tokens.steps.len()]
        };
        payload_rows.push(CapturedPayloadBoundaryRow {
            boundary,
            position: pos,
            target_token_id: step.target_token_id,
            competitor_token_id: step.competitor_token_id,
            captured_layers: step.preceding_layers.clone(),
        });
    }

    // 6. Prefill `<|im_end|>\n` under `Base` to close the assistant turn cleanly without capture.
    let base_res = policy.resolve(CartridgeBank::Base);
    let close_out = worker.prefill_untraced(
        base_res,
        PenOwner::HarnessPen,
        NormalizedWireChunk::normalize(TURN_CLOSE_SUFFIX, Some(oracle_mode)),
        KvPrefillDisposition::AppendIntraTurnKv,
    )?;
    let ((last_id, last_piece), preceding) = close_tag_tokens
        .tokens
        .split_last()
        .ok_or(CalibrationError::EmptyForcedRouteSuffix)?;
    span2_tids.extend(body_tokens.tokens.iter().chain(preceding).map(|(id, _)| id));
    let mut span3_tids = vec![*last_id];
    span3_tids.extend(close_out.token_ids);

    let payload_body_str: String = body_tokens.tokens.iter().map(|(_, p)| p.as_str()).collect();
    let mut spans = emit_replay_spans_for_turn_with_style(
        turn_index,
        oracle_mode,
        &generated_plan_line,
        &payload_body_str,
        &policy,
        QwenTurnWireStyle::PreThinkWithPlan,
    );
    // Only the token that completes the tag detaches ModePayload, even when the
    // tokenizer merges the suffix newline with part or all of the closing tag.
    spans[2].text.pop(); // canonical newline is included in the actual suffix pieces
    for (_, piece) in preceding {
        spans[2].text.push_str(piece);
    }
    spans[3].text = format!("{last_piece}{TURN_CLOSE_SUFFIX}");
    for (idx, span_tids) in [span0_tids, span1_tids, span2_tids, span3_tids].into_iter().enumerate() {
        spans[idx].kind = EpisodeSpanKind::AssistantCollapsedSpan { turn_index, collapsed_index: idx };
        spans[idx].token_ids = span_tids;
    }
    spans[0].captured_layers = router_decision_layers.clone();
    let full_turn_wire = format!(
        "{prefix_wire}{}{}{}{}",
        spans[0].text, spans[1].text, spans[2].text, spans[3].text
    );

    Ok(CalibrationTurnCapture {
        oracle_mode,
        generated_plan_line,
        router_decision_layers,
        router_background,
        plan_rows,
        payload_rows,
        full_turn_wire,
        spans,
    })
}

#[allow(clippy::too_many_arguments)]
fn drive_post_think_calibration_turn_after_history<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    turn_index: usize,
    prefix_wire: &str,
    oracle_mode: Mode,
    plan_mode: CalibrationPlanMode,
    forced_payload: ForcedPayloadSpec,
    capture: &CaptureRequest,
    policy: &portia_core::relay::BankResolutionPolicy,
) -> Result<CalibrationTurnCapture> {
    let base_res = policy.resolve(CartridgeBank::Base);
    let mut span0_tids = Vec::new();
    let (generated_plan_line, remaining_mode_open_framing) = step_post_think_untraced_thinking(
        worker,
        base_res,
        plan_mode,
        &mut span0_tids,
    )?;

    // 3. Prefill `\n[MODE:` under `OrientTrunk` WITH `capture` -> `router_decision_layers`!
    let orient_res = policy.resolve(CartridgeBank::OrientTrunk);
    let mode_open_out = worker.prefill(
        orient_res,
        PenOwner::HarnessPen,
        NormalizedWireChunk::normalize(&remaining_mode_open_framing, None),
        KvPrefillDisposition::AppendIntraTurnKv,
        capture,
    )?;
    let router_decision_layers = mode_open_out.captured_layers;
    let mut span1_tids = mode_open_out.token_ids;

    // 4. Consume `<space><MODE>]` INCLUDING closing `]` (`tid = 60`) under `OrientTrunk` WITH `capture`!
    let mode_header = canonical_mode_header_tokens_with_pieces(oracle_mode);
    debug_assert_eq!(
        mode_header.last().map(|&(t, _)| t),
        Some(TOKEN_CLOSE_BRACKET)
    );
    let mut router_background = Vec::with_capacity(mode_header.len());
    for (tid, piece) in mode_header {
        let out = worker.consume_token(orient_res, PenOwner::RouterPen, tid, capture)?;
        span1_tids.push(tid);
        router_background.push(RouterBackgroundStep {
            token_id: tid,
            token_piece: piece.to_string(),
            captured_layers: out.captured_layers,
        });
    }

    // 5. Skip `\nPlan:` completely! Prefill `\n<{sql|to_user|result}>\n` under `ModePayload(oracle_mode)` WITH `capture` (`pos 0 = Opener`).
    let payload_res = policy.resolve(CartridgeBank::ModePayload(oracle_mode));
    let route_open_framing = format!("\n{}\n", oracle_mode.route_tag().open_tag());
    let post_plan_out = worker.prefill(
        payload_res,
        PenOwner::HarnessPen,
        NormalizedWireChunk::normalize(&route_open_framing, Some(oracle_mode)),
        KvPrefillDisposition::AppendIntraTurnKv,
        capture,
    )?;
    let mut span2_tids = post_plan_out.token_ids;
    let mut prev_layers = post_plan_out.captured_layers;
    let mut prev_top_ids = post_plan_out.top_token_ids;

    // 6. Force payload body under `ModePayload(oracle_mode)` and `\n<close_tag>` detaching to `Base`!
    let (body_tokens, close_tag_tokens) = resolve_forced_payload_tokens(
        worker,
        oracle_mode,
        payload_res,
        forced_payload,
        capture,
        &mut prev_layers,
        &mut prev_top_ids,
    )?;
    let boundaries =
        classify_payload_capture_boundaries(&body_tokens.tokens, &close_tag_tokens.tokens);
    let mut payload_rows = Vec::with_capacity(boundaries.len());
    for (pos, boundary) in boundaries {
        let step = if pos < body_tokens.steps.len() {
            &body_tokens.steps[pos]
        } else {
            &close_tag_tokens.steps[pos - body_tokens.steps.len()]
        };
        payload_rows.push(CapturedPayloadBoundaryRow {
            boundary,
            position: pos,
            target_token_id: step.target_token_id,
            competitor_token_id: step.competitor_token_id,
            captured_layers: step.preceding_layers.clone(),
        });
    }

    // 7. Prefill `<|im_end|>\n` under `Base` untraced and assemble the 4 `PostThinkDirect` replay spans.
    let close_out = worker.prefill_untraced(
        base_res,
        PenOwner::HarnessPen,
        NormalizedWireChunk::normalize(TURN_CLOSE_SUFFIX, Some(oracle_mode)),
        KvPrefillDisposition::AppendIntraTurnKv,
    )?;
    let ((last_id, last_piece), preceding) = close_tag_tokens
        .tokens
        .split_last()
        .ok_or(CalibrationError::EmptyForcedRouteSuffix)?;
    span2_tids.extend(body_tokens.tokens.iter().chain(preceding).map(|(id, _)| id));
    let mut span3_tids = vec![*last_id];
    span3_tids.extend(close_out.token_ids);

    let payload_body_str: String = body_tokens.tokens.iter().map(|(_, p)| p.as_str()).collect();
    let mut spans = emit_replay_spans_for_turn_with_style(
        turn_index,
        oracle_mode,
        &generated_plan_line,
        &payload_body_str,
        policy,
        QwenTurnWireStyle::PostThinkDirect,
    );
    spans[2].text.pop();
    for (_, piece) in preceding {
        spans[2].text.push_str(piece);
    }
    spans[3].text = format!("{last_piece}{TURN_CLOSE_SUFFIX}");
    for (idx, span_tids) in [span0_tids, span1_tids, span2_tids, span3_tids]
        .into_iter()
        .enumerate()
    {
        spans[idx].kind = EpisodeSpanKind::AssistantCollapsedSpan {
            turn_index,
            collapsed_index: idx,
        };
        spans[idx].token_ids = span_tids;
    }
    spans[1].captured_layers = router_decision_layers.clone();
    let full_turn_wire = format!(
        "{prefix_wire}{}{}{}{}",
        spans[0].text, spans[1].text, spans[2].text, spans[3].text
    );

    Ok(CalibrationTurnCapture {
        oracle_mode,
        generated_plan_line,
        router_decision_layers,
        router_background,
        plan_rows: Vec::new(),
        payload_rows,
        full_turn_wire,
        spans,
    })
}

fn step_post_think_untraced_thinking<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    base_res: CartridgeBank,
    plan_mode: CalibrationPlanMode,
    span0_tids: &mut Vec<u32>,
) -> Result<(String, String)> {
    let untraced = CaptureRequest::none();
    if let CalibrationPlanMode::TeacherForced {
        plan_line,
        plan_tokens,
    } = &plan_mode
    {
        if plan_tokens.is_empty() {
            let split =
                heal_delimiter_crossing(plan_line, "</think>", POST_THINK_MODE_OPEN_FRAMING)?;
            let suffix = if split.is_some() { "" } else { "</think>" };
            let out = worker.prefill_untraced(
                base_res,
                PenOwner::HarnessPen,
                NormalizedWireChunk::from_user_prompt_envelope(format!(
                    "{POST_THINK_TURN_OPEN_PREFILL}{plan_line}{suffix}"
                )),
                KvPrefillDisposition::AppendIntraTurnKv,
            )?;
            span0_tids.extend(out.token_ids);
            return Ok(match split {
                Some(split) => (
                    split.head_before_delimiter,
                    split.remaining_framing_to_prefill,
                ),
                None => (plan_line.clone(), POST_THINK_MODE_OPEN_FRAMING.to_owned()),
            });
        }
    }
    span0_tids.extend(
        worker
            .prefill_untraced(
                base_res,
                PenOwner::HarnessPen,
                NormalizedWireChunk::normalize(POST_THINK_TURN_OPEN_PREFILL, None),
                KvPrefillDisposition::AppendIntraTurnKv,
            )?
            .token_ids,
    );
    match plan_mode {
        CalibrationPlanMode::TeacherForced { plan_tokens, .. } => {
            let mut acc = String::new();
            for (tid, piece) in plan_tokens {
                let _ = worker.consume_token(base_res, PenOwner::PayloadPen, tid, &untraced)?;
                span0_tids.push(tid);
                acc.push_str(&piece);
            }
            if let Some(split) =
                heal_delimiter_crossing(&acc, "</think>", POST_THINK_MODE_OPEN_FRAMING)?
            {
                return Ok((
                    split.head_before_delimiter,
                    split.remaining_framing_to_prefill,
                ));
            }
            let close_out = worker.prefill_untraced(
                base_res,
                PenOwner::HarnessPen,
                NormalizedWireChunk::from_user_prompt_envelope("</think>"),
                KvPrefillDisposition::AppendIntraTurnKv,
            )?;
            span0_tids.extend(close_out.token_ids);
            Ok((acc, POST_THINK_MODE_OPEN_FRAMING.to_string()))
        }
        CalibrationPlanMode::OnPolicy { max_plan_tokens } => {
            let max_plan_tokens = max_plan_tokens.max(1);
            let thinking_tokens =
                QwenThinkingTokens::for_family(worker.provenance().model_family().as_ref());
            let active_slot = worker.active_kv_slot_id().to_string();
            let raw_req = GenerateRawTokensRequest {
                slot_id: None,
                prompt_token_ids: Vec::new(),
                prefix_slot_id: Some(active_slot),
                append_token_ids: Vec::new(),
                max_new_tokens: max_plan_tokens,
                temperature: 0.0,
                top_p: 1.0,
                min_p: 0.0,
                seed: None,
                stop_token_ids: thinking_tokens.stop_ids(),
                bank: base_res,
                register_mux: None,
                tensor_vm_bundle_dir: None,
            };
            match worker.generate_raw_tokens(raw_req) {
                Ok(reply) => {
                    span0_tids.extend_from_slice(&reply.emitted_token_ids);
                    if let Some(body) = reply.exact_thinking_body()? {
                        return Ok((body.to_owned(), POST_THINK_MODE_OPEN_FRAMING.to_owned()));
                    }
                    if let Some(stop_tid) = reply
                        .raw_stop_token_id
                        .filter(|id| *id == thinking_tokens.think_close)
                    {
                        let _ = worker.consume_token(
                            base_res,
                            PenOwner::PayloadPen,
                            stop_tid,
                            &untraced,
                        )?;
                        span0_tids.push(stop_tid);
                        return Ok((reply.text, POST_THINK_MODE_OPEN_FRAMING.to_string()));
                    }
                    let close_out = worker.prefill_untraced(
                        base_res,
                        PenOwner::HarnessPen,
                        NormalizedWireChunk::from_user_prompt_envelope("\n</think>"),
                        KvPrefillDisposition::AppendIntraTurnKv,
                    )?;
                    span0_tids.extend(close_out.token_ids);
                    return Ok((
                        format!("{}\n", reply.text),
                        POST_THINK_MODE_OPEN_FRAMING.to_string(),
                    ));
                }
                Err(err)
                    if err.downcast_ref::<WorkerFatalError>().is_some_and(|wf| {
                        matches!(wf, WorkerFatalError::UnknownOp { .. })
                    }) => {}
                Err(err) => return Err(err),
            }

            let mut raw_think = String::new();
            for step_i in 0..max_plan_tokens {
                let gspec = (step_i == 0).then_some(GrammarCartridgeSpec::Unconstrained);
                let sampled = worker.sample_token(
                    base_res,
                    PenOwner::PayloadPen,
                    RelayPhase::ThinkingBody,
                    None,
                    gspec,
                )?;
                if thinking_tokens.forbidden_in_body(sampled.token_id)
                    || sampled.token_piece.contains("<|im_end|>")
                    || sampled.token_piece.contains("<|endoftext|>")
                {
                    break;
                }
                let mut candidate = raw_think.clone();
                candidate.push_str(&sampled.token_piece);
                if let Some(split) =
                    heal_delimiter_crossing(&candidate, "</think>", POST_THINK_MODE_OPEN_FRAMING)?
                {
                    let _ = worker.consume_token(
                        base_res,
                        PenOwner::PayloadPen,
                        sampled.token_id,
                        &untraced,
                    )?;
                    span0_tids.push(sampled.token_id);
                    return Ok((
                        split.head_before_delimiter,
                        split.remaining_framing_to_prefill,
                    ));
                }
                let _ = worker.consume_token(
                    base_res,
                    PenOwner::PayloadPen,
                    sampled.token_id,
                    &untraced,
                )?;
                span0_tids.push(sampled.token_id);
                raw_think = candidate;
            }

            let close_out = worker.prefill_untraced(
                base_res,
                PenOwner::HarnessPen,
                NormalizedWireChunk::from_user_prompt_envelope("\n</think>"),
                KvPrefillDisposition::AppendIntraTurnKv,
            )?;
            span0_tids.extend(close_out.token_ids);
            raw_think.push('\n');
            Ok((raw_think, POST_THINK_MODE_OPEN_FRAMING.to_string()))
        }
    }
}

#[cfg(test)]
mod tests;
