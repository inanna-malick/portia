//! Reopen native worker spans. Never tokenize report prose to approximate a recorded BPE boundary.
use super::*;
use portia_core::relay::{BankResolutionPolicy, PenSpanRecord, RelayPhase};
use portia_core::{KvPrefillDisposition, PenOwner};
use portia_runtime::{
    CaptureRequest, EpisodeObservation, EpisodeSpanKind, EpisodeWireSpan, WorkerTransport,
};
use portia_sql::session::{
    format_observation_wire_chunk, parse_sql_tool_response_wire, ParsedSqlToolResponse,
};

pub(super) fn check_span_bytes(
    spans: &[EpisodeWireSpan],
    tokenizer: &lark_bpe_proptest::TokenizerHarness,
    policy: &BankResolutionPolicy,
) -> Result<()> {
    let trie = tokenizer.tok_env().tok_trie();
    let close = tokenizer.tokenize_str("</think>");
    let mut pending = Vec::new();
    for (index, s) in spans.iter().enumerate() {
        ensure!(
            s.thinking_budget_forced == (s.pen == PenOwner::HarnessPen && matches!(
                s.kind, EpisodeSpanKind::AssistantRelaySpan {phase: RelayPhase::ThinkingBody, ..}
            )),
            "invalid forced thinking provenance at rollout span {index}"
        );
        ensure!(
            s.token_ids
                .iter()
                .all(|&id| (id as usize) < trie.vocab_size())
                && policy.resolve(s.requested_bank) == s.resolved_bank,
            "rollout span {index} differs from the effective tokenizer or installed bank policy"
        );
        let bytes = trie.decode(&s.token_ids);
        if s.pen == PenOwner::HarnessPen {
            // Qwen resets its incremental UTF-8 decoder on every prefill.
            pending.clear();
            ensure!(bytes == s.text.as_bytes(), "rollout prefill bytes differ at span {index}");
            continue;
        }
        ensure!(!s.token_ids.is_empty(), "rollout model span {index} lacks a consumed token");
        let atomic_close = matches!(s.kind, EpisodeSpanKind::AssistantRelaySpan {phase: RelayPhase::ThinkingBody, ..})
            && close.len() == 1 && s.token_ids.last() == close.first();
        crate::nursery_cmd::oracle_capture::harvester::tape::verify_display(&mut pending, &bytes, &s.text, atomic_close)
            .with_context(|| format!("rollout model span {index}"))?;
    }
    Ok(())
}

pub(super) fn verify_entry(
    spans: &[EpisodeWireSpan],
    node: &ScenarioBranchNode,
    driver: &LiveSqlSessionDriver,
    policy: &BankResolutionPolicy,
    cold: bool,
) -> Result<usize> {
    let disposition = if cold {
        KvPrefillDisposition::ResetSessionKv
    } else {
        KvPrefillDisposition::PreserveStatefulSessionKv
    };
    let parts = portia_runtime::partition_task_prompt_prefill_spans(
        &node.user_prompt,
        disposition,
        policy,
        Some(driver.session_socket()),
    );
    for (i, part) in parts.iter().enumerate() {
        let s = spans.get(i).context("rollout lacks entry span")?;
        ensure!(
            s.kind == part.kind(node.depth())
                && s.text == part.text
                && s.pen == PenOwner::HarnessPen
                && s.producer_bank.is_none()
                && s.inferred_mode.is_none()
                && s.requested_bank == part.requested_bank && s.resolved_bank == part.resolved_bank,
            "rollout differs from issued room/socket entry"
        );
    }
    Ok(parts.len())
}

pub(super) struct Turn<'a> {
    pub settled: [EpisodeWireSpan; 5],
    pub payload: String,
    pub fork: usize,
    pub plan_spans: Option<std::ops::Range<usize>>,
    pub payload_spans: std::ops::Range<usize>,
    pub next: usize,
    pub observation: Option<&'a EpisodeWireSpan>,
}

pub(super) fn verify_turn<'a>(
    spans: &'a [EpisodeWireSpan],
    start: usize,
    turn_index: usize,
    turn: &crate::nursery_cmd::scenario_tree::CompactNodeTranscriptTurn,
    style: portia_core::QwenTurnWireStyle,
    policy: &BankResolutionPolicy,
) -> Result<Turn<'a>> {
    let mut records = Vec::new();
    let mut idx = start;
    while let Some(span) = spans.get(idx) {
        let EpisodeSpanKind::AssistantRelaySpan {
            turn_index: ui,
            span_index,
            phase,
        } = span.kind
        else {
            break;
        };
        if ui != turn_index {
            break;
        }
        let record = PenSpanRecord {
            thinking_budget_forced: span.thinking_budget_forced,
            step_index: span_index,
            phase,
            pen: span.pen,
            producer_bank: span.producer_bank,
            consumer_bank: span.resolved_bank,
            text: span.text.clone(),
            token_ids: span.token_ids.clone(),
        };
        ensure!(
            span_index == records.len(),
            "rollout relay step out of order"
        );
        records.push(record);
        idx += 1;
    }
    let mode = turn.action.mode();
    let settled = portia_runtime::fold_settled_turn_from_recorded_spans(turn_index, mode, &records, policy)?;
    let closing_payload = records
        .iter()
        .rposition(|r| r.phase == RelayPhase::PayloadBody)
        .context("recorded SQL turn lacks payload")?;
    let opening_payload = records.iter().position(|r| r.phase == RelayPhase::PayloadBody)
        .context("recorded SQL turn lacks a payload opener")?;
    let before_close: String = records[..closing_payload]
        .iter()
        .filter(|r| r.phase == RelayPhase::PayloadBody)
        .map(|r| r.text.as_str())
        .collect();
    ensure!(
        !portia_core::relay::has_completed_close_tag_outside_literals(
            &before_close,
            mode,
            portia_sql_types::lexer::sql_has_unclosed_quote
        ),
        "payload already closed before final BPE"
    );
    for (span, record) in spans[start..idx].iter().zip(&records) {
        // A real closing tag can span several BPEs, including when every bank
        // resolves to Base. The verified DFA detaches on its completing BPE.
        let requested = if record.phase == RelayPhase::PayloadBody {
            if record.step_index == closing_payload {
                CartridgeBank::Base
            } else {
                CartridgeBank::ModePayload(mode)
            }
        } else {
            record.requested_consumer_bank(
                mode,
                style,
                portia_sql_types::lexer::sql_has_unclosed_quote,
            )
        };
        ensure!(
            span.requested_bank == requested
                && span.resolved_bank == policy.resolve(requested)
                && record.producer_bank
                    == record
                        .requested_producer_bank(mode)
                        .map(|p| policy.resolve(p)),
            "recorded SQL action crossed its scoped relay bank at {:?} span {}: expected {}, got {}", record.phase, record.step_index, portia_core::WireBankKey(requested), portia_core::WireBankKey(span.requested_bank)
        );
    }
    let fork = records
        .iter()
        .position(|s| s.phase == RelayPhase::ModeLabel)
        .context("rollout has no mode fork")?;
    ensure!(
        fork > 0
            && records[fork - 1].text.ends_with("[MODE:")
            && spans[start + fork - 1].requested_bank == CartridgeBank::OrientTrunk
            && !records[fork - 1].token_ids.is_empty(),
        "no complete worker-consumed OrientTrunk router cursor"
    );
    let mode_wire: String = records[fork..].iter().map(|r| r.text.as_str()).collect();
    let (label, rest) = mode_wire
        .split_once(']')
        .context("recorded turn lacks mode close")?;
    ensure!(
        portia_core::bpe::heal_mode_label_buffer(label)? == mode,
        "recorded action differs from sampled mode"
    );
    let before: String = records[..fork].iter().map(|r| r.text.as_str()).collect();
    let thought = before
        .strip_prefix(style.turn_open_prefill())
        .and_then(|text| text.strip_suffix(portia_core::relay::POST_THINK_MODE_OPEN_FRAMING))
        .context("invalid historical thinking frame")?;
    ensure!(portia_core::bpe::exact_thinking_body(thought)? == Some(turn.thinking.as_str()),
        "recorded thought differs from sampled ThinkingBody");
    let plan_wire: String = records.iter().filter(|r| r.phase == RelayPhase::PlanBody)
        .map(|r| r.text.as_str()).collect();
    let route = mode.route_tag();
    let route_open = format!("{}\n", route.open_tag());
    let healed = portia_core::bpe::heal_delimiter_crossing(&plan_wire, "\n", &route_open)?
        .context("missing plan terminator")?;
    ensure!(healed.head_before_delimiter.strip_prefix(' ').unwrap_or(&healed.head_before_delimiter) == turn.plan,
        "recorded plan differs from sampled PlanBody");
    let payload_wire = rest.strip_prefix(portia_core::relay::POST_MODE_FRAMING)
        .and_then(|r| r.strip_prefix(&plan_wire))
        .and_then(|r| r.strip_prefix(&healed.remaining_framing_to_prefill))
        .and_then(|r| r.strip_suffix(portia_core::relay::TURN_CLOSE_SUFFIX))
        .context("recorded turn differs from plan or route framing")?;
    let body = route.accepted_close_tags().iter()
        .find_map(|tag| payload_wire.strip_suffix(tag))
        .context("recorded payload differs from route")?;
    let payload = body.strip_suffix('\n').unwrap_or(body).to_owned();
    let observation = spans.get(idx).filter(
        |s| matches!(s.kind,EpisodeSpanKind::ToolObservation{turn_index:ui,..} if ui==turn_index),
    );
    if let Some(obs) = observation {
        ensure!(
            matches!(obs.kind, EpisodeSpanKind::ToolObservation { route, .. } if route==mode.route_tag())
                && obs.text == turn.observation
                && obs.requested_bank.is_tool_observation_prefill()
                && obs.resolved_bank == policy.resolve(obs.requested_bank)
                && obs.producer_bank.is_none()
                && obs.inferred_mode == Some(mode)
                && obs.pen == PenOwner::HarnessPen,
            "history contains a different tool observation"
        );
        idx += 1;
    }
    Ok(Turn {
        settled,
        payload,
        fork: start + fork,
        plan_spans: records.iter().position(|s| s.phase == RelayPhase::PlanBody).map(|first| {
            let len = records[first..].iter().take_while(|s| s.phase == RelayPhase::PlanBody).count();
            start + first..start + first + len
        }),
        payload_spans: start + opening_payload..start + closing_payload + 1,
        next: idx,
        observation,
    })
}

/// Only the deterministic opener is newly acknowledged during folding. Each
/// later collapsed span must contain exactly the tokens consumed on the active turn.
pub(super) fn verify_settled(
    turn: &Turn<'_>,
    settled: &[EpisodeWireSpan],
    tokenizer: &lark_bpe_proptest::TokenizerHarness,
) -> Result<usize> {
    let mut expected = turn.settled.clone();
    let open = settled.first().context("missing settled room turn")?;
    let trie = tokenizer.tok_env().tok_trie();
    ensure!(!open.token_ids.is_empty() && open.token_ids.iter().all(|&id| (id as usize) < trie.vocab_size())
        && trie.decode(&open.token_ids) == expected[0].text.as_bytes(),
        "settled opener differs from the worker tokenizer");
    expected[0].token_ids.clone_from(&open.token_ids);
    ensure!(settled.starts_with(&expected), "settled tail differs from active token or bank evidence");
    if let Some(observation) = turn.observation {
        ensure!(settled.get(expected.len()) == Some(observation), "settled tool observation differs from acquisition");
    }
    Ok(expected.len() + usize::from(turn.observation.is_some()))
}

pub(super) fn execute(
    driver: &mut LiveSqlSessionDriver,
    turn: &crate::nursery_cmd::scenario_tree::CompactNodeTranscriptTurn,
    payload: &str,
    index: usize,
    observed_span: Option<&EpisodeWireSpan>,
    node: &ScenarioBranchNode,
) -> Result<()> {
    use crate::nursery_cmd::scenario_tree::node_runner::observed_action;
    use portia_core::SessionInterruptReply::*;
    let mode = turn.action.mode();
    let reply = parse_sql_tool_response_wire(&turn.observation).map_err(anyhow::Error::msg)?;
    let interrupt = match (&reply, &turn.operator_reply) {
        (ParsedSqlToolResponse::AskClarified { clarification }, recorded) if mode == Mode::Ask => {
            match recorded {
                Some(typed @ (ClarifyAnswer(text) | PartialClarification(text)))
                    if text.trim() == clarification => typed.clone(),
                None => {
                    // The v1 public CLARIFIED receipt is identical for both paths.
                    // Recover the kind only when the sealed scenario's two replies differ.
                    let full = node.ask_reply.as_deref().map(str::trim) == Some(clarification.as_str());
                    let partial = crate::nursery_cmd::scenario_tree::node_runner::partial_causal_reply(node).trim() == clarification;
                    match (full, partial) {
                        (true, false) => ClarifyAnswer(clarification.clone()),
                        (false, true) => PartialClarification(clarification.clone()),
                        _ => anyhow::bail!("historical clarification lacks unique operator evidence"),
                    }
                }
                _ => anyhow::bail!("recorded operator clarification disagrees with its public receipt"),
            }
        }
        (ParsedSqlToolResponse::AskNudged { message }, recorded) if mode == Mode::Ask => {
            match recorded {
                Some(typed @ PrematureAskNudge(text)) if text.trim() == message => typed.clone(),
                None => PrematureAskNudge(message.clone()),
                _ => anyhow::bail!("recorded nudge disagrees with its public receipt"),
            }
        }
        (ParsedSqlToolResponse::WriteOk { .. }, Some(ApproveWrite)) if mode == Mode::Write
            && driver.write_policy() == portia_core::SessionWritePolicy::ConfirmWrites => ApproveWrite,
        (ParsedSqlToolResponse::WriteRejectedByOperator, None | Some(VetoWrite)) if mode == Mode::Write => VetoWrite,
        (ParsedSqlToolResponse::WriteRejectedWithFeedback { operator_note }, Some(revise @ ReviseWrite { operator_note: note }))
            if mode == Mode::Write && note == operator_note => revise.clone(),
        (ParsedSqlToolResponse::WriteRejectedWithFeedback { operator_note }, None) =>
            ReviseWrite { operator_note: operator_note.clone() },
        (_, Some(_)) => anyhow::bail!("recorded operator reply disagrees with its public receipt"),
        (_, None) => ApproveWrite,
    };
    let obs = if matches!(
        turn.action,
        ObservedTurnStep::Ask {
            resolution: portia_nursery::procedural_sql::AskResolution::YieldedToUser,
            ..
        }
    ) {
        driver.chitchat_ask_observation(index)
    } else {
        driver.execute_turn(mode, payload, |_| Ok(interrupt.clone()))
    };
    let expected_bank = CartridgeBank::tool_observation(obs.is_ok());
    ensure!(
        observed_span.is_none_or(|s| {
            let bank_matches = s.requested_bank == expected_bank
                || (!obs.is_ok()
                    && s.requested_bank == CartridgeBank::tool_observation(true)
                    && s.resolved_bank == CartridgeBank::Base);
            matches!(&s.kind, EpisodeSpanKind::ToolObservation { event_id, .. } if event_id == &obs.event_id)
                && bank_matches
        })
            && observed_action(mode, payload, &obs) == turn.action
            && format_observation_wire_chunk(&obs)?.as_ref() == turn.observation,
        "recorded action or public observation disagrees with replay on historical SQLite"
    );
    Ok(())
}

pub(super) fn measure<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    spans: &[EpisodeWireSpan],
    layers: &[usize],
) -> Result<portia_core::LayerMap<portia_core::CapturedLayerState>> {
    let (last, prior) = spans.split_last().context("empty rollout cursor")?;
    ensure!(!last.token_ids.is_empty(), "historical cursor lacks a worker acknowledgment");
    portia_runtime::replay_wire_spans_into_worker(
        worker,
        prior,
        KvPrefillDisposition::ResetSessionKv,
    )?;
    let capture = CaptureRequest::pre_mlp_and_residual(layers.to_vec());
    // A sampled BPE can contain only part of a UTF-8 scalar. Replay its ID
    // directly. Replay harness frames as their original measured forward batch.
    let (tokens, captured) = if last.pen == PenOwner::HarnessPen {
        let row = worker.prefill_token_batches_with_capture(last.resolved_bank, last.pen, std::slice::from_ref(&last.token_ids),
            KvPrefillDisposition::AppendIntraTurnKv, &capture)?;
        (row.token_ids, row.captured_layers)
    } else {
        let [id] = last.token_ids.as_slice() else {
            anyhow::bail!("historical pre-token capture requires the native model consume boundary")
        };
        let row = worker.consume_token(last.resolved_bank, last.pen, *id, &capture)?;
        (row.token_ids, row.captured_layers)
    };
    ensure!(
        tokens == last.token_ids
            && layers.iter().all(|&l| captured.contains_key(&portia_core::LayerIndex::new(l))),
        "worker failed to acknowledge historical fork or capture all requested layers"
    );
    Ok(captured)
}

pub(super) fn tape(spans: &[EpisodeWireSpan]) -> Vec<CaptureBankSpan> {
    let mut history: Vec<CaptureBankSpan> = Vec::new();
    for s in spans.iter().filter(|s| !s.token_ids.is_empty()) {
        if let Some(prev) = history
            .last_mut()
            .filter(|p| p.bank == s.resolved_bank && p.requested_bank == s.requested_bank)
        {
            prev.token_ids.extend(&s.token_ids);
        } else {
            history.push(CaptureBankSpan {
                requested_bank: s.requested_bank,
                bank: s.resolved_bank,
                token_ids: s.token_ids.clone(),
            });
        }
    }
    history
}
