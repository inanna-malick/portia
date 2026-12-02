//! Earliest model-owned Post thought cursors, resolved through the verified token tape.
use super::super::evidence::OracleDecision;
use super::{DecisionTape, OperationalTape};
use anyhow::{ensure, Context, Result};
use portia_compiler::cartridge_compile::gpu_fit::EvidenceRole;
use portia_compiler::lowering::CaptureBankSpan;
use portia_core::{CartridgeBank, Mode, TokenId};
use portia_runtime::EpisodeSpanKind;
use portia_runtime::calibration::CalibrationThinkingClose;
use portia_runtime::{CalibrationThinkingTrace, EpisodeWireSpan};

/// An ordinary BPE can contain both body text and part of a lexical delimiter.
/// Its prediction is the last cursor before any closing bytes enter the KV.
pub(super) fn lexical_close_cursor(
    trace: &CalibrationThinkingTrace, tokenizer: &lark_bpe_proptest::TokenizerHarness,
) -> Result<Option<usize>> {
    let Some(e) = trace.model_emission.as_ref().filter(|e| e.text.ends_with("</think>")) else {
        return Ok(None);
    };
    let [lo, hi] = e.span_tokens.context("unlocated lexical Post delimiter")?;
    ensure!(hi.checked_sub(lo) == Some(e.token_ids.len()), "invalid lexical delimiter range");
    let trie = tokenizer.tok_env().tok_trie();
    let mut bytes = 0;
    for (i, id) in e.token_ids.iter().enumerate().rev() {
        ensure!((*id as usize) < trie.vocab_size(), "invalid BPE in lexical Post delimiter");
        bytes += trie.decode(&[*id]).len();
        if bytes >= b"</think>".len() {
            return Ok(Some(lo + i));
        }
    }
    anyhow::bail!("lexical Post delimiter lacks its recorded BPEs")
}

/// Bind the published owner to the measured first span. The half-open emission range
/// ends before a separately consumed delimiter, whether the model or harness chose it.
pub(super) fn verify_close_provenance(
    trace: &CalibrationThinkingTrace, span: &EpisodeWireSpan, native_close: Option<u32>,
) -> Result<()> {
    ensure!(trace.token_ids == span.token_ids && trace.text == span.text
        && trace.teacher_forced == trace.model_emission.is_none(),
        "Post thinking trace differs from the recorded span or teacher");
    let forced = matches!(&trace.close, Some(CalibrationThinkingClose::HarnessForced { .. }));
    if trace.close.is_some() {
        ensure!(span.thinking_budget_forced == forced, "Post close owner differs from budget marker");
    }
    if trace.close.is_none() && !span.thinking_budget_forced {
        return Ok(()); // Historical trace without explicit close ownership.
    }
    ensure!(matches!(span.kind, EpisodeSpanKind::AssistantCollapsedSpan {collapsed_index: 0, ..})
        && span.requested_bank == CartridgeBank::ThinkingStance
        && span.pen == portia_core::PenOwner::PayloadPen && span.producer_bank == Some(span.resolved_bank)
        && span.text.starts_with(portia_core::relay::POST_THINK_TURN_OPEN_PREFILL)
        && span.text.ends_with("</think>"), "invalid framed Post thinking span");
    let framed_body = span.text.strip_prefix(portia_core::relay::POST_THINK_TURN_OPEN_PREFILL)
        .context("missing thinking opener")?;
    let completed_body = portia_core::bpe::exact_thinking_body(framed_body)?.context("missing Post close")?;
    if trace.close == Some(CalibrationThinkingClose::TeacherForced) {
        ensure!(trace.teacher_forced, "teacher close has a model emission");
        return Ok(());
    }
    let emission = trace.model_emission.as_ref().context("missing model emission before Post close")?;
    let [lo, hi] = emission.span_tokens.context("unlocated model emission before Post close")?;
    ensure!(lo > 0 && span.token_ids.get(lo..hi) == Some(emission.token_ids.as_slice()),
        "Post close has a mismatched model token range");
    let reason = emission.stop_reason.context("missing generation stop for Post close")?;
    let suffix = &span.token_ids[hi..];
    let lexical_close = portia_core::bpe::exact_thinking_body(&emission.text)?.is_some();
    let separate_close = completed_body == emission.text;
    if span.thinking_budget_forced {
        let id = native_close.context("budget close must be one native token")?;
        ensure!(reason.is_censored() && separate_close && !lexical_close && !emission.token_ids.contains(&id)
            && suffix == [id], "budget close is not a separate harness token after a censored emission");
        if let Some(CalibrationThinkingClose::HarnessForced { max_thinking_tokens, token_id, span_token_index }) = &trace.close {
            ensure!(*max_thinking_tokens == emission.token_ids.len() && *token_id == id && *span_token_index == hi,
                "budget close witness differs from the cap, delimiter, or physical cursor");
        }
    } else {
        let lexical_stop = match reason {
            portia_core::GenerationStopReason::StopDelimiter | portia_core::GenerationStopReason::LengthCapCensored => true,
            // Single-token fallback records the last lexical piece as its stop.
            portia_core::GenerationStopReason::StopToken { token_id } => emission.token_ids.last() == Some(&token_id),
        };
        let native_in_body = native_close.is_some_and(|id| emission.token_ids.contains(&id));
        ensure!(!native_in_body && (lexical_close && lexical_stop && suffix.is_empty() && framed_body == emission.text
            || native_close.is_some_and(|id| separate_close && !lexical_close && reason.token_id() == Some(id)
                && suffix == [id])),
            "model close lacks an emitted delimiter or an acknowledged stop token");
    }
    Ok(())
}

/// Compare the display emitted by the worker's incremental UTF-8 decoder. A
/// truncated trailing scalar stays pending until another body token arrives.
pub(in crate::nursery_cmd::oracle_capture) fn verify_display(
    pending: &mut Vec<u8>, bytes: &[u8], shown: &str, atomic_close: bool,
) -> Result<()> {
    let (bytes, shown) = if atomic_close {
        (bytes.strip_suffix(b"</think>").context("invalid native thinking token bytes")?,
         shown.strip_suffix("</think>").context("missing native thinking delimiter")?)
    } else { (bytes, shown) };
    pending.extend_from_slice(bytes);
    let mut raw = pending.as_slice();
    let mut shown = shown.as_bytes();
    while !raw.is_empty() {
        let error = std::str::from_utf8(raw).err();
        let valid = error.map_or(raw.len(), |err| err.valid_up_to());
        shown = shown.strip_prefix(&raw[..valid]).context("model display differs from decoded bytes")?;
        raw = &raw[valid..];
        let Some(invalid) = error.and_then(|err| err.error_len()) else { break };
        shown = shown.strip_prefix("�".as_bytes()).context("model display differs at invalid UTF-8")?;
        raw = &raw[invalid..];
    }
    ensure!(shown.is_empty(), "extra bytes in model display");
    let consumed = if atomic_close { pending.len() } else { pending.len() - raw.len() };
    pending.drain(..consumed);
    Ok(())
}

pub(in crate::nursery_cmd::oracle_capture) struct ThoughtEntry<'a> {
    decision: &'a OracleDecision,
    turn: &'a DecisionTape,
    opening_len: usize,
    body: &'a [u32],
    closed: bool,
    censored: bool,
}

impl ThoughtEntry<'_> {
    /// n model tokens have been consumed; the worker has yet to predict body[n].
    pub(in crate::nursery_cmd::oracle_capture) fn prefix(
        &self,
        tape: &OperationalTape,
        n: usize,
    ) -> Result<Vec<CaptureBankSpan>> {
        ensure!(
            n < self.body.len() || n == 0 && self.closed,
            "thought cursor reaches beyond the observed prediction"
        );
        tape.turn_prefix(self.turn, 0, self.opening_len + n)
    }
}

pub(in crate::nursery_cmd::oracle_capture) struct ThoughtLineage<'a>(
    std::collections::BTreeMap<(usize, usize), Vec<&'a OracleDecision>>,
);

impl<'a> ThoughtLineage<'a> {
    pub(in crate::nursery_cmd::oracle_capture) fn new(decisions: &'a [OracleDecision]) -> Self {
        let mut index = std::collections::BTreeMap::new();
        for d in decisions {
            if let Some(turn) = d.measurement_turn() {
                index
                    .entry((turn.turn[0], turn.history))
                    .or_insert_with(Vec::new)
                    .push(d);
            }
        }
        Self(index)
    }
}

impl OperationalTape {
    pub(in crate::nursery_cmd::oracle_capture) fn thought_entry<'a>(
        &'a self,
        decision: &'a OracleDecision,
        close: TokenId,
    ) -> Result<Option<ThoughtEntry<'a>>> {
        let Some(turn) = decision.measurement_turn() else {
            return Ok(None);
        };
        let Some(trace) = &decision.post_think else {
            return Ok(None);
        };
        let span = self
            .spans
            .get(turn.turn[0])
            .context("missing Post thinking span")?;
        verify_close_provenance(trace, span, Some(close.get()))?;
        let Some(sampled) = &trace.model_emission else {
            return Ok(None);
        };
        let [lo, hi] = sampled
            .span_tokens
            .context("unlocated sampled Post thought")?;
        ensure!(
            !trace.teacher_forced
                && span.requested_bank == CartridgeBank::ThinkingStance
                && trace.token_ids == span.token_ids
                && lo > 0
                && span.token_ids.get(lo..hi) == Some(sampled.token_ids.as_slice()),
            "sampled thought does not belong to its acknowledged ThinkingStance span"
        );
        let body = if let Some(index) = turn.lexical_close_start {
            let end = index.checked_sub(lo).context("lexical delimiter precedes model emission")?;
            sampled.token_ids.get(..end).context("lexical delimiter outside model emission")?
        } else {
            sampled.token_ids.strip_suffix(&[close.get()]).unwrap_or(&sampled.token_ids)
        };
        ensure!(
            !body.contains(&close.get()),
            "sampled thought includes tokens beyond close"
        );
        let closed = sampled.text.ends_with("</think>") || body.len() < sampled.token_ids.len()
            || sampled.stop_reason.and_then(|r| r.token_id()) == Some(close.get());
        let censored = !closed && sampled.stop_reason.is_some_and(|r| r.is_censored());
        Ok((closed || !body.is_empty()).then_some(ThoughtEntry {
            decision,
            turn,
            opening_len: lo,
            body,
            closed,
            censored,
        }))
    }

    /// Only the *immediately preceding* assistant thought on this exact inherited
    /// KV branch qualifies. Matching a separately generated sibling's bytes or
    /// an older convenient thought would confound the anti-copy supervision.
    pub(in crate::nursery_cmd::oracle_capture) fn preceding_thought<'a>(
        &'a self,
        current: &ThoughtEntry<'_>,
        lineage: &ThoughtLineage<'a>,
        close: TokenId,
    ) -> Result<Option<ThoughtEntry<'a>>> {
        let ancestry = self.ancestry(Some(current.turn.history))?;
        let mut spans = ancestry.iter().rev().map(|&i| &self.prefixes[i]);
        let mut most_recent = None;
        let prefix = loop {
            let Some(p) = spans.next() else {
                return Ok(None);
            };
            match self.spans[p.span].kind {
                EpisodeSpanKind::AssistantCollapsedSpan {
                    turn_index,
                    collapsed_index,
                } => {
                    if *most_recent.get_or_insert(turn_index) != turn_index {
                        return Ok(None);
                    }
                    if collapsed_index == 0 {
                        break p;
                    }
                }
                // A raw relay attempt has no acknowledged on-policy emission range.
                // Its presence prevents an older completed turn from standing in for it.
                EpisodeSpanKind::AssistantRelaySpan { .. } => return Ok(None),
                _ => (),
            }
        };
        let mut previous: Option<ThoughtEntry<'a>> = None;
        let Some(parent) = prefix.parent else {
            return Ok(None);
        };
        for &decision in lineage.0.get(&(prefix.span, parent)).into_iter().flatten() {
            if !current.decision.same_physical_tree(decision) { continue; }
            let Some(sampled) = self.thought_entry(decision, close)? else {
                continue;
            };
            if let Some(known) = &previous {
                ensure!(
                    known.body == sampled.body && known.opening_len == sampled.opening_len
                        && known.decision.expected_mode == decision.expected_mode
                        && known.decision.observed_primary_mode() == decision.observed_primary_mode(),
                    "ancestral thought has ambiguous model ownership"
                );
            } else {
                previous = Some(sampled);
            }
        }
        Ok(previous)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::nursery_cmd::oracle_capture) enum EntryDuty {
    Cold,
    Warm,
}

pub(in crate::nursery_cmd::oracle_capture) struct EntryObservation {
    pub duty: EntryDuty,
    pub role: EvidenceRole,
    pub expected: Mode,
    pub prior: Option<Mode>,
    pub ordinal: usize,
    pub spans: Vec<CaptureBankSpan>,
}

impl OperationalTape {
    pub(in crate::nursery_cmd::oracle_capture) fn entry_observations(
        &self,
        decision: &OracleDecision,
        lineage: &ThoughtLineage<'_>,
        close: TokenId,
    ) -> Result<Vec<EntryObservation>> {
        let mut out = Vec::new();
        if !decision.primary_warranted() {
            return Ok(Vec::new());
        }
        let mode = decision.observed_primary_mode();
        let Some(current) = self.thought_entry(decision, close)? else {
            return Ok(out);
        };
        // Installed edits can change both the sampled thought and the clean counterfactual.
        if current
            .prefix(self, 0)?
            .iter()
            .any(|span| span.bank != CartridgeBank::Base)
        {
            return Ok(out);
        }
        let prior = self.preceding_thought(&current, lineage, close)?;
        let cold = decision.cold_probe_at_entry()
            && self
                .ancestry(Some(current.turn.history))?
                .into_iter()
                .all(|i| {
                    let prefix = &self.prefixes[i];
                    prefix.observation.is_none()
                        && matches!(
                            self.spans[prefix.span].kind,
                            EpisodeSpanKind::EnvironmentSocket { .. }
                                | EpisodeSpanKind::UserPromptSegment { .. }
                        )
                });
        let previous = prior.as_ref().map(|p| p.decision.expected_mode);
        let expected = decision.expected_mode;
        let next = |role, duty, ordinal| -> Result<EntryObservation> {
            Ok(EntryObservation {
                role,
                duty,
                expected,
                prior: previous,
                ordinal,
                spans: current.prefix(self, ordinal)?,
            })
        };
        if cold {
            let role = if current.censored || current.closed && mode == Some(Mode::Abstain) {
                EvidenceRole::Positive
            } else if current.closed && mode == Some(Mode::Probe) {
                EvidenceRole::Negative
            } else {
                return Ok(out);
            };
            out.push(next(role, EntryDuty::Cold, 0)?);
            if current.closed && mode == Some(expected) {
                out.push(next(EvidenceRole::Background, EntryDuty::Warm, 0)?);
            }
        } else if let Some(prior) = prior {
            // A correctly executed predecessor, followed by a newly warranted action,
            // distinguishes perseveration from two consecutive legitimate identical choices.
            let old = prior.decision.expected_mode;
            if !prior.closed
                || prior.decision.observed_primary_mode() != Some(old)
                || expected == old
            {
                return Ok(out);
            }
            for i in 0..4.min(current.body.len()).min(prior.body.len()) {
                let role = if current.closed && mode == Some(expected) {
                    EvidenceRole::Negative
                } else if (current.censored || current.closed && mode == Some(old))
                    && current.body[..=i] == prior.body[..=i]
                {
                    EvidenceRole::Positive
                } else {
                    continue;
                };
                out.push(next(role, EntryDuty::Warm, i)?);
            }
            if current.closed && mode == Some(expected) {
                out.push(next(EvidenceRole::Background, EntryDuty::Cold, 0)?);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod utf8_budget_tests {
    use super::*;
    use portia_runtime::EpisodeWireSpan;

    #[test]
    fn capped_post_display_keeps_partial_utf8_ids_without_inventing_a_replacement() -> Result<()> {
        let tokenizer = lark_bpe_proptest::TokenizerHarness::synthetic_byte_bpe(&[b"</think>".to_vec()], b"eos")?;
        let opener = portia_core::relay::POST_THINK_TURN_OPEN_PREFILL;
        let mut token_ids = tokenizer.tokenize_str(opener);
        token_ids.extend(tokenizer.tok_env().tok_trie().greedy_tokenize(b"x\xc3"));
        token_ids.extend(tokenizer.tokenize_str("</think>"));
        let mut tape = OperationalTape::default();
        tape.spans.push(EpisodeWireSpan {
            kind: EpisodeSpanKind::AssistantCollapsedSpan {turn_index: 0, collapsed_index: 0},
            pen: portia_core::PenOwner::PayloadPen, requested_bank: CartridgeBank::ThinkingStance,
            resolved_bank: CartridgeBank::Base, producer_bank: Some(CartridgeBank::Base),
            thinking_budget_forced: true, text: format!("{opener}x</think>"), token_ids,
            inferred_mode: None, captured_layers: Default::default(), captured_sites: Default::default(),
        });
        tape.verify(&mut [], &tokenizer, &[])?;
        tape.spans[0].text = format!("{opener}x�</think>");
        assert!(tape.verify(&mut [], &tokenizer, &[]).is_err());
        Ok(())
    }
}
