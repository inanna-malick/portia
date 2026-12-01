//! Earliest model-owned Post thought cursors, resolved through the verified token tape.
use super::super::evidence::OracleDecision;
use super::{DecisionTape, OperationalTape};
use anyhow::{ensure, Context, Result};
use portia_compiler::lowering::CaptureBankSpan;
use portia_core::{CartridgeBank, TokenId};
use portia_runtime::EpisodeSpanKind;

pub(in crate::nursery_cmd::oracle_capture) struct ThoughtEntry<'a> {
    turn: &'a DecisionTape,
    opening_len: usize,
    body: &'a [u32],
}

impl ThoughtEntry<'_> {
    /// n model tokens have been consumed; the worker has yet to predict body[n].
    pub(in crate::nursery_cmd::oracle_capture) fn prefix(
        &self, tape: &OperationalTape, n: usize,
    ) -> Result<Vec<CaptureBankSpan>> {
        ensure!(n < self.body.len(), "thought cursor reaches the close or empty body");
        tape.turn_prefix(self.turn, 0, self.opening_len + n)
    }
    pub(in crate::nursery_cmd::oracle_capture) fn tokens(&self) -> &[u32] { self.body }
}

impl OperationalTape {
    pub(in crate::nursery_cmd::oracle_capture) fn thought_entry<'a>(
        &'a self, decision: &'a OracleDecision, close: TokenId,
    ) -> Result<Option<ThoughtEntry<'a>>> {
        let Some(turn) = decision.measurement_turn() else { return Ok(None) };
        let Some(trace) = &decision.post_think else { return Ok(None) };
        let Some(sampled) = &trace.model_emission else { return Ok(None) };
        let [lo,hi] = sampled.span_tokens.context("unlocated sampled Post thought")?;
        let span = self.spans.get(turn.turn[0]).context("missing Post thinking span")?;
        ensure!(!trace.teacher_forced && span.requested_bank == CartridgeBank::ThinkingStance
            && trace.token_ids == span.token_ids && lo > 0 && span.token_ids.get(lo..hi) == Some(sampled.token_ids.as_slice()),
            "sampled thought does not belong to its acknowledged ThinkingStance span");
        let body = sampled.token_ids.strip_suffix(&[close.get()]).unwrap_or(&sampled.token_ids);
        ensure!(!body.contains(&close.get()), "sampled thought includes tokens beyond close");
        Ok((!body.is_empty()).then_some(ThoughtEntry {turn, opening_len:lo, body}))
    }

    /// Only the *immediately preceding* assistant thought on this exact inherited
    /// KV branch qualifies. Matching a separately generated sibling's bytes or
    /// an older convenient thought would confound the anti-copy supervision.
    pub(in crate::nursery_cmd::oracle_capture) fn preceding_thought<'a>(
        &'a self, current: &ThoughtEntry<'_>, decisions: &'a [OracleDecision], close: TokenId,
    ) -> Result<Option<ThoughtEntry<'a>>> {
        let ancestry = self.ancestry(Some(current.turn.history))?;
        let Some(prefix) = ancestry.iter().rev().map(|&i| &self.prefixes[i]).find(|p| {
            matches!(self.spans[p.span].kind, EpisodeSpanKind::AssistantCollapsedSpan{collapsed_index:0,..})
        }) else {return Ok(None)};
        let mut previous: Option<ThoughtEntry<'a>> = None;
        for decision in decisions {
            let Some(turn) = decision.measurement_turn() else { continue };
            if turn.turn[0] != prefix.span || Some(turn.history) != prefix.parent { continue }
            let Some(sampled) = self.thought_entry(decision,close)? else {continue};
            if let Some(known) = &previous {
                ensure!(known.body == sampled.body && known.opening_len == sampled.opening_len,
                        "ancestral thought has ambiguous model ownership");
            } else { previous = Some(sampled); }
        }
        Ok(previous)
    }
}
