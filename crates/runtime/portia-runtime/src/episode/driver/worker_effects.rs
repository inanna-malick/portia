use super::*;

pub(super) fn execute_worker_prefill<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    req: &PrefillDemand,
    is_task_open: bool,
    reset_policy: SessionResetPolicy,
    capture: &CaptureRequest,
) -> Result<PrefillReply> {
    if is_task_open {
        match reset_policy {
            SessionResetPolicy::ResetModelAndEnvSession
            | SessionResetPolicy::ResetKvPreserveDbSession => worker.reset_session()?,
            SessionResetPolicy::PreserveWarmSessionKv => worker.reset_task_state()?,
        }
    }
    let model_family = if is_task_open {
        worker.provenance().protocol_family()
            .filter(|family| family.is_qwen3() || family.is_qwen3_5())
    } else {
        None
    };
    if req.token_batches.is_empty() {
        let out = worker.prefill(
            req.resolved_bank,
            req.pen,
            req.chunk.clone(),
            req.kv_disposition,
            capture,
        )?;
        Ok(PrefillReply {
            model_family,
            token_ids: out.token_ids,
            captured_layers: out.captured_layers,
            captured_sites: out.captured_sites,
        })
    } else {
        worker.prefill_token_batches(
            req.resolved_bank,
            req.pen,
            &req.token_batches,
            req.kv_disposition,
        )?;
        let token_ids = req.token_batches.iter().flatten().copied().collect();
        Ok(PrefillReply {
            model_family,
            token_ids,
            captured_layers: BTreeMap::new(),
            captured_sites: BTreeMap::new(),
        })
    }
}

pub(super) fn execute_worker_generate_span<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    mut req: GenerateSpanDemand,
    fallback_capture: &CaptureRequest,
) -> Result<GenerateSpanReply> {
    let explicit_capture = if req.capture_sites.is_empty() {
        if !fallback_capture.sites.is_empty() {
            req.capture_sites = fallback_capture.sites.clone();
            req.capture_residual = fallback_capture.values.includes_residual();
        }
        None
    } else {
        Some(CaptureRequest {
            layers: Vec::new(),
            sites: req.capture_sites.clone(),
            values: if req.capture_residual {
                CaptureValues::PreMlpAndResidual
            } else {
                CaptureValues::PreMlpOnly
            },
        })
    };
    let capture_ref = explicit_capture.as_ref().unwrap_or(fallback_capture);
    worker.generate_span(req, capture_ref)
}

pub(super) fn reconstruct_span_reply_from_wire(
    req: &GenerateSpanDemand,
    turn_wire_spans: &[EpisodeWireSpan],
) -> Result<GenerateSpanReply> {
    let mut spans = Vec::with_capacity(turn_wire_spans.len());
    let mut orient_thinking_md = String::new();
    let mut plan_buf = String::new();
    let mut saw_plan = false;
    let mut hud_buf = String::new();
    let mut saw_hud = false;
    let mut observed_channel: Option<ExoChannel> = None;
    let mut observed_plan_channel: Option<ExoChannel> = None;
    let mut plan_header = None;
    let mut payload_plain_tokens = 0usize;
    let mut raw_payload = String::new();
    let mut captured_sites = BTreeMap::new();
    let mut seq_len_after = 0usize;

    for (idx, ws) in turn_wire_spans.iter().enumerate() {
        let EpisodeSpanKind::AssistantRelaySpan {
            span_index, phase, ..
        } = ws.kind
        else {
            return Err(RuntimeError::invalid_transition(
                "expected AssistantRelaySpan during GenerateSpan replay",
            ));
        };
        if span_index != idx {
            return Err(RuntimeError::invalid_transition(format!(
                "non-contiguous AssistantRelaySpan index {span_index} (expected {idx})"
            )));
        }
        seq_len_after += ws.token_ids.len();
        for (site, state) in &ws.captured_sites {
            captured_sites.insert(*site, state.clone());
        }
        match phase {
            RelayPhase::ThinkingBody => {
                let body_str = if ws.token_ids.last() == Some(&TOK_END_MESSAGE) {
                    ws.text.strip_suffix("<|end_message|>").unwrap_or(&ws.text)
                } else {
                    &ws.text
                };
                orient_thinking_md.push_str(body_str);
            }
            RelayPhase::PostModePrefill | RelayPhase::PlanBody => {
                saw_plan = true;
                if let CartridgeBank::ExoPlan(channel) = ws.resolved_bank {
                    observed_plan_channel = Some(channel);
                } else if let Some(CartridgeBank::ExoPlan(channel)) = ws.producer_bank {
                    observed_plan_channel = Some(channel);
                }
                if phase == RelayPhase::PostModePrefill {
                    plan_header = Some(ws.text.as_str());
                }
                let body_str = if ws.token_ids.last() == Some(&TOK_END_MESSAGE) {
                    ws.text.strip_suffix("<|end_message|>").unwrap_or(&ws.text)
                } else {
                    &ws.text
                };
                plan_buf.push_str(body_str);
            }
            RelayPhase::ModeLabel => {
                let [tid] = ws.token_ids.as_slice() else {
                    return Err(RuntimeError::invalid_transition(
                        "recorded ModeLabel span must contain exactly 1 ExoChannel opcode token",
                    ));
                };
                let Some(ch) = ExoChannel::from_token_id(*tid) else {
                    return Err(RuntimeError::invalid_transition(format!(
                        "recorded ModeLabel token {tid} is not an ExoChannel opcode"
                    )));
                };
                observed_channel = Some(ch);
            }
            RelayPhase::PostPlanPrefill => {
                saw_hud = true;
                hud_buf.push_str(&ws.text);
            }
            RelayPhase::PayloadBody => {
                if ws.token_ids.last() == Some(&TOK_END_MESSAGE) {
                    payload_plain_tokens += ws.token_ids.len() - 1;
                    let body_str = ws.text.strip_suffix("<|end_message|>").unwrap_or(&ws.text);
                    raw_payload.push_str(body_str);
                } else {
                    payload_plain_tokens += ws.token_ids.len();
                    raw_payload.push_str(&ws.text);
                }
            }
            RelayPhase::TurnOpenPrefill
            | RelayPhase::PostThinkingPrefill
            | RelayPhase::TurnComplete => {}
        }
        spans.push(PenSpanRecord {
            thinking_budget_forced: ws.thinking_budget_forced,
            step_index: idx,
            phase,
            pen: ws.pen,
            producer_bank: ws.producer_bank,
            consumer_bank: ws.resolved_bank,
            text: ws.text.clone(),
            token_ids: ws.token_ids.clone(),
        });
    }

    let channel = observed_channel.ok_or_else(|| {
        RuntimeError::invalid_transition(
            "recorded AssistantRelaySpan block missing ModeLabel ExoChannel opcode",
        )
    })?;
    let branch = req
        .branches
        .iter()
        .find(|b| b.channel == channel)
        .ok_or_else(|| {
            RuntimeError::invalid_transition(format!(
                "recorded ExoChannel {channel:?} did not match any branch in ExoIsaTurnRequestSpec"
            ))
        })?;

    // Historical pivot records label the requested plan bank with the final opcode. When
    // the mounted bank was Base, the harness-authored header identifies the executed gear.
    if let (None, Some(header)) = (observed_plan_channel, plan_header) {
        let mut matches = req.branches.iter().filter(|b| {
            b.plan_gear_shift
                .as_ref()
                .is_some_and(|g| g.section_header_markdown == header)
        });
        if let Some(first) = matches.next() {
            if matches.next().is_some() {
                return Err(RuntimeError::invalid_transition(
                    "recorded Base plan header matches multiple branch gears",
                ));
            }
            observed_plan_channel = Some(first.channel);
        }
    }
    let pre_plan_channel = observed_plan_channel.filter(|&pre_ch| pre_ch != channel);
    let effective_payload = if saw_hud && !hud_buf.is_empty() && raw_payload.starts_with(&hud_buf) {
        &raw_payload[hud_buf.len()..]
    } else {
        raw_payload.as_str()
    };
    let payload_malformed_or_empty = if channel.uses_json_payload() {
        portia_core::exo::decode_strict_json_object(effective_payload).is_err()
    } else {
        effective_payload.trim().is_empty()
    };
    let payload_truncated = payload_malformed_or_empty
        && branch.max_payload_tokens > 0
        && payload_plain_tokens >= branch.max_payload_tokens;
    let exhausted = |phase, budget| {
        if budget == 0 {
            return false;
        }
        let mut sampled = 0;
        for span in spans.iter().filter(|s| s.phase == phase) {
            if span.token_ids.last() == Some(&TOK_END_MESSAGE) {
                return false;
            }
            sampled += span.token_ids.len();
        }
        sampled >= budget
    };
    let plan_channel = observed_plan_channel.unwrap_or(channel);
    let plan_gear = req
        .branches
        .iter()
        .find(|b| b.channel == plan_channel)
        .and_then(|b| b.plan_gear_shift.as_ref());
    let thinking_truncated = exhausted(RelayPhase::ThinkingBody, req.max_orient_thinking_tokens)
        || plan_gear.is_some_and(|g| exhausted(RelayPhase::PlanBody, g.max_plan_tokens));
    Ok(ExoIsaTurnOutput {
        channel,
        pre_plan_channel,
        orient_thinking_md,
        plan_section_md: saw_plan.then_some(plan_buf),
        raw_payload,
        injected_hud: saw_hud.then_some(hud_buf),
        thinking_truncated,
        payload_truncated,
        spans,
        seq_len_after,
        captured_sites,
        l23_clause_attn_mass: Vec::new(),
        v41_whitened_max_lag4_cos: None,
        visit41_anchor_id: None,
        states_blob_sha256: None,
        opcode_logits_13: std::collections::BTreeMap::new(),
        ..ExoIsaTurnOutput::default()
    })
}
