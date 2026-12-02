//! Reopen native worker spans. Never tokenize report prose to approximate a recorded BPE boundary.
use super::*;
use portia_core::relay::{BankResolutionPolicy, PenSpanRecord, RelayPhase};
use portia_core::{CartridgeBank, KvPrefillDisposition, PenOwner, PrefillSegmentKind};
use portia_runtime::{CaptureRequest, EpisodeSpanKind, EpisodeWireSpan, WorkerTransport};
use portia_sql::session::{
    format_observation_wire_chunk, parse_sql_tool_response_wire, ParsedSqlToolResponse,
};

pub(super) fn check_span_bytes(
    spans: &[EpisodeWireSpan],
    tokenizer: &lark_bpe_proptest::TokenizerHarness,
    policy: &BankResolutionPolicy,
) -> Result<()> {
    let trie = tokenizer.tok_env().tok_trie();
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
        pending.extend(bytes);
        let mut raw = pending.as_slice();
        let mut shown = s.text.as_bytes();
        while !raw.is_empty() {
            let error = std::str::from_utf8(raw).err();
            let valid = error.map_or(raw.len(), |err| err.valid_up_to());
            shown = shown.strip_prefix(&raw[..valid])
                .with_context(|| format!("rollout decoded bytes differ at model span {index}"))?;
            raw = &raw[valid..];
            let Some(invalid) = error.and_then(|err| err.error_len()) else {
                // An incomplete trailing scalar emits nothing until another token arrives.
                break;
            };
            shown = shown.strip_prefix("�".as_bytes())
                .with_context(|| format!("rollout UTF-8 replacement differs at model span {index}"))?;
            raw = &raw[invalid..];
        }
        ensure!(shown.is_empty(), "rollout display has extra bytes at model span {index}");
        let consumed = pending.len() - raw.len();
        pending.drain(..consumed);
    }
    Ok(())
}

/// The old recorder wrote Base as the requested role when a User or ToolObs bank
/// fell back. A verified historical socket permits either convention until the
/// first actual fallback distinguishes them. Its descendants share that decision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum PrefillRequests {
    #[default]
    Logical,
    HistoricalUndetermined,
    HistoricalResolved,
}

impl PrefillRequests {
    fn accepts(
        &mut self,
        span: &EpisodeWireSpan,
        requested: CartridgeBank,
        resolved: CartridgeBank,
    ) -> bool {
        if span.resolved_bank != resolved {
            return false;
        }
        if resolved != CartridgeBank::Base
            || !matches!(
                requested,
                CartridgeBank::PrefillSegment(PrefillSegmentKind::User | PrefillSegmentKind::ToolObs)
            )
        {
            return span.requested_bank == requested;
        }
        if *self == Self::HistoricalUndetermined {
            *self = if span.requested_bank == requested {
                Self::Logical
            } else if span.requested_bank == CartridgeBank::Base {
                Self::HistoricalResolved
            } else {
                return false;
            };
        }
        span.requested_bank
            == if *self == Self::HistoricalResolved {
                resolved
            } else {
                requested
            }
    }
}

pub(super) fn verify_entry(
    spans: &[EpisodeWireSpan],
    node: &ScenarioBranchNode,
    driver: &LiveSqlSessionDriver,
    policy: &BankResolutionPolicy,
    prior_access: Option<portia_sql_types::SessionAccessMode>,
    requests: &mut PrefillRequests,
) -> Result<usize> {
    let disposition = if node.parent_node_id().is_none() {
        KvPrefillDisposition::ResetSessionKv
    } else {
        KvPrefillDisposition::PreserveStatefulSessionKv
    };
    let parts = portia_runtime::partition_task_prompt_prefill_spans(
        &node.user_prompt,
        disposition,
        policy,
        Some(driver.session_socket()),
        prior_access,
    );
    for (i, part) in parts.iter().enumerate() {
        let s = spans.get(i).context("rollout lacks entry span")?;
        let same_text = if let EpisodeSpanKind::EnvironmentSocket { socket, .. } = s.kind {
            portia_sql_types::SqlSessionSocket::strip_system_envelope(&s.text)
                == Some((socket, ""))
        } else {
            s.text == part.text
        };
        ensure!(
            s.kind == part.kind(node.depth())
                && same_text
                && s.pen == PenOwner::HarnessPen
                && s.producer_bank.is_none()
                && s.inferred_mode.is_none()
                && requests.accepts(s, part.requested_bank, part.resolved_bank),
            "rollout differs from issued room/socket entry"
        );
        if matches!(s.kind, EpisodeSpanKind::EnvironmentSocket { .. }) {
            *requests = if s.text == part.text {
                PrefillRequests::Logical
            } else {
                PrefillRequests::HistoricalUndetermined
            };
        }
    }
    Ok(parts.len())
}

pub(super) struct Turn<'a> {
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
    requests: &mut PrefillRequests,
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
    portia_core::relay::verify_single_pen_schedule(
        &records,
        portia_sql_types::lexer::sql_has_unclosed_quote,
    )?;
    ensure!(
        records
            .last()
            .is_some_and(|s| s.phase == RelayPhase::TurnComplete),
        "incomplete recorded turn"
    );
    let mode = turn.action.mode();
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
    let after_think = match style {
        portia_core::QwenTurnWireStyle::PreThinkWithPlan => {
            ensure!(
                before == style.turn_open_prefill(),
                "invalid historical router opener"
            );
            let plan = rest
                .strip_prefix(portia_core::relay::POST_MODE_FRAMING)
                .context("missing historical Plan frame")?;
            plan.strip_prefix(' ')
                .unwrap_or(plan)
                .strip_prefix(&turn.plan)
                .and_then(|p| p.strip_prefix("\n</think>\n"))
                .context("recorded plan differs from sampled PlanBody")?
        }
        portia_core::QwenTurnWireStyle::PostThinkDirect => {
            let thinking = before
                .strip_prefix(style.turn_open_prefill())
                .and_then(|p| p.strip_suffix(portia_core::relay::POST_THINK_MODE_OPEN_FRAMING))
                .context("invalid historical PostThinkDirect frame")?;
            ensure!(
                portia_core::bpe::exact_thinking_body(thinking)? == Some(&turn.plan),
                "recorded thought differs from sampled ThinkingBody"
            );
            rest.strip_prefix('\n')
                .context("missing post-think route framing")?
        }
    };
    let route = mode.route_tag();
    let body = after_think
        .strip_prefix(route.open_tag())
        .and_then(|p| p.strip_prefix('\n'))
        .and_then(|p| p.strip_suffix(portia_core::relay::TURN_CLOSE_SUFFIX))
        .and_then(|p| {
            route
                .accepted_close_tags()
                .iter()
                .find_map(|tag| p.strip_suffix(tag))
        })
        .context("recorded payload differs from route")?;
    let payload = body.strip_suffix('\n').unwrap_or(body).to_owned();
    let observation = spans.get(idx).filter(
        |s| matches!(s.kind,EpisodeSpanKind::ToolObservation{turn_index:ui,..} if ui==turn_index),
    );
    if let Some(obs) = observation {
        let requested = CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs);
        ensure!(
            matches!(obs.kind, EpisodeSpanKind::ToolObservation { route, .. } if route==mode.route_tag())
                && obs.text == turn.observation
                && requests.accepts(obs, requested, policy.resolve(requested))
                && obs.producer_bank.is_none()
                && obs.inferred_mode == Some(mode)
                && obs.pen == PenOwner::HarnessPen,
            "history contains a different tool observation"
        );
        idx += 1;
    }
    Ok(Turn {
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
    ensure!(
        observed_span.is_none_or(|s| matches!(&s.kind, EpisodeSpanKind::ToolObservation { event_id, .. } if event_id == &obs.event_id))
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
    // directly; only harness-prefilled bytes have an independent text encoding.
    let (tokens, captured) = if last.pen == PenOwner::HarnessPen {
        let row = worker.prefill(last.resolved_bank, last.pen, last.to_wire_chunk(),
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
