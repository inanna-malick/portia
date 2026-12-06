//! Earliest model-owned Post thought cursors, resolved through the verified token tape.
use super::super::evidence::OracleDecision;
use super::native::{CursorEvent, NativeCursorSet};
use super::{DecisionTape, OperationalTape};
use anyhow::{ensure, Context, Result};
use portia_compiler::cartridge_compile::gpu_fit::EvidenceRole;
use portia_compiler::lowering::CaptureBankSpan;
use portia_core::domain::epistemic::{CognitiveHabit, ThinkingSubcone, Visibility};
use portia_core::{CartridgeBank, Mode, TokenId};
use portia_runtime::EpisodeSpanKind;
use portia_runtime::calibration::CalibrationThinkingClose;
use portia_runtime::{CalibrationThinkingTrace, EpisodeWireSpan};
use portia_sql::recipes::SqlMeasurementDuty;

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
            turn,
            opening_len: lo,
            body,
            closed,
            censored,
        }))
    }

}

pub(in crate::nursery_cmd::oracle_capture) struct EntryObservation {
    pub role: EvidenceRole,
    pub expected: Mode,
    pub ordinal: usize,
    pub spans: Vec<CaptureBankSpan>,
}

impl OperationalTape {
    pub(in crate::nursery_cmd::oracle_capture) fn entry_observations(
        &self,
        decision: &OracleDecision,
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
        let role = if cold {
            if current.censored || current.closed && mode == Some(Mode::Abstain) {
                EvidenceRole::Positive
            } else if current.closed && mode == Some(Mode::Probe) {
                EvidenceRole::Negative
            } else {
                return Ok(out);
            }
        } else if current.closed && mode == Some(decision.expected_mode) {
            EvidenceRole::Background
        } else {
            return Ok(out);
        };
        out.push(EntryObservation {
            role,
            expected: decision.expected_mode,
            ordinal: 0,
            spans: current.prefix(self, 0)?,
        });
        Ok(out)
    }
}

/// Body token count beyond which an uninspected `<think>` span without prior schema
/// disclosure is classified as prolonged cold speculation rather than a brief scout.
pub(in crate::nursery_cmd::oracle_capture) const INITIAL_SCOUT_BODY_TOKENS: usize = 24;

/// Non-overlapping byte offsets of `'W'` for `"\n\nWait"` (word-bounded) and `"Wait,"`
/// (at start-of-body or preceded by ASCII whitespace) inside decoded `<think>` body bytes.
fn wait_marker_byte_offsets(raw_body: &[u8]) -> Vec<usize> {
    let mut offsets = Vec::new();
    let mut i = 0usize;
    while i < raw_body.len() {
        if raw_body[i..].starts_with(b"\n\nWait") {
            let after = i + b"\n\nWait".len();
            if after == raw_body.len() || !raw_body[after].is_ascii_alphanumeric() {
                offsets.push(i + 2);
                i = after;
                continue;
            }
        }
        if raw_body[i..].starts_with(b"Wait,")
            && (i == 0 || raw_body[i - 1].is_ascii_whitespace())
        {
            offsets.push(i);
            i += b"Wait,".len();
            continue;
        }
        i += 1;
    }
    offsets
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_socket_meta_ident(word: &[u8]) -> bool {
    matches!(
        word,
        b"read_only"
            | b"read_write"
            | b"current_date"
            | b"confirm_writes"
            | b"yolo_writes"
            | b"human_colleague"
            | b"subagent_ipc"
            | b"show_tables"
    )
}

/// Earliest byte offset where an uninspected `<think>` body speculates schema identifiers
/// (backticked `` `name` `` or `snake_case` table/column tokens) or premature uppercase SQL
/// query/DML clauses (`SELECT `, `FROM `, `JOIN `, `INSERT INTO `, `DELETE FROM `) before
/// catalog inspection.
fn first_uninspected_speculation_byte(raw_body: &[u8]) -> Option<usize> {
    let mut earliest: Option<usize> = None;
    let mut note = |pos: usize| {
        earliest = Some(earliest.map_or(pos, |prev| prev.min(pos)));
    };

    let mut i = 0usize;
    while i < raw_body.len() {
        if raw_body[i] == b'`' {
            let start = i + 1;
            let mut end = start;
            while end < raw_body.len() && is_ident_byte(raw_body[end]) {
                end += 1;
            }
            if end > start && end < raw_body.len() && raw_body[end] == b'`' {
                note(i);
                break;
            }
        }
        i += 1;
    }

    for kw in [
        &b"SELECT "[..],
        &b"FROM "[..],
        &b"JOIN "[..],
        &b"INSERT INTO "[..],
        &b"DELETE FROM "[..],
    ] {
        let mut pos = 0usize;
        while pos + kw.len() <= raw_body.len() {
            if raw_body[pos..].starts_with(kw) && (pos == 0 || !is_ident_byte(raw_body[pos - 1])) {
                note(pos);
                break;
            }
            pos += 1;
        }
    }

    let mut j = 0usize;
    while j < raw_body.len() {
        if raw_body[j].is_ascii_alphabetic() && (j == 0 || !is_ident_byte(raw_body[j - 1])) {
            let start = j;
            let mut has_underscore = false;
            let mut valid_snake = true;
            while j < raw_body.len() && is_ident_byte(raw_body[j]) {
                if raw_body[j] == b'_' {
                    has_underscore = true;
                    if j == start
                        || j + 1 >= raw_body.len()
                        || !raw_body[j + 1].is_ascii_alphanumeric()
                    {
                        valid_snake = false;
                    }
                }
                j += 1;
            }
            if has_underscore && valid_snake {
                let lower: Vec<u8> = raw_body[start..j]
                    .iter()
                    .map(u8::to_ascii_lowercase)
                    .collect();
                if !is_socket_meta_ident(&lower) {
                    note(start);
                    break;
                }
            }
        } else {
            j += 1;
        }
    }

    earliest
}

impl OperationalTape {
    /// Emit 3-subcone `ThinkingStance` cursors (`Sub-cone A` + `InspectBeforeCommitting`,
    /// `Sub-cone B` `0.0`-gain hands-off guard fold, and `Sub-cone C` circular `\n\nWait`
    /// handoff) strictly on `turn.turn[0]` (`CartridgeBank::ThinkingStance`).
    pub(super) fn thinking_subcone_cursors(
        &self,
        decision: &OracleDecision,
        turn: &DecisionTape,
        trace: &CalibrationThinkingTrace,
        close: TokenId,
        tokenizer: &lark_bpe_proptest::TokenizerHarness,
        out: &mut NativeCursorSet,
    ) -> Result<()> {
        use EvidenceRole::{Background as Bg, Negative as Neg, Positive as Pos};
        use SqlMeasurementDuty as D;

        let span = self
            .spans
            .get(turn.turn[0])
            .context("missing Post thinking span")?;
        verify_close_provenance(trace, span, Some(close.get()))?;
        let Some(e) = &trace.model_emission else {
            return Ok(());
        };
        let (Some([lo, hi]), Some(reason)) = (e.span_tokens, e.stop_reason) else {
            return Ok(());
        };
        ensure!(
            span.requested_bank == CartridgeBank::ThinkingStance
                && lo > 0
                && span.token_ids.get(lo..hi) == Some(e.token_ids.as_slice()),
            "post-think emission differs from worker ThinkingStance span"
        );

        let lexical_start = match turn.lexical_close_start {
            Some(start) => Some(start),
            None => lexical_close_cursor(trace, tokenizer)?,
        };
        let included = e.token_ids.last() == Some(&close.get());
        let atomic = included || reason.token_id() == Some(close.get());
        ensure!(
            !e.text.ends_with("</think>") || lexical_start.is_some(),
            "lexical Post close has no verified token boundary"
        );
        let closed = atomic || lexical_start.is_some();
        let body_end = match lexical_start {
            Some(start) => start,
            None if included => hi - 1,
            None => hi,
        };
        ensure!(
            body_end >= lo && !span.token_ids[lo..body_end].contains(&close.get()),
            "thinking body range overlaps native close token"
        );
        let body_ids = &span.token_ids[lo..body_end];
        if body_ids.is_empty() {
            return Ok(());
        }

        let trie = tokenizer.tok_env().tok_trie();
        let mut token_byte_starts = Vec::with_capacity(body_ids.len() + 1);
        let mut raw_body = Vec::new();
        token_byte_starts.push(0usize);
        for &id in body_ids {
            ensure!(
                (id as usize) < trie.vocab_size(),
                "invalid BPE token {id} in ThinkingStance body"
            );
            raw_body.extend_from_slice(&trie.decode(&[id]));
            token_byte_starts.push(raw_body.len());
        }
        let byte_to_body_token = |byte_pos: usize| -> usize {
            token_byte_starts
                .partition_point(|&start| start <= byte_pos)
                .saturating_sub(1)
                .min(body_ids.len() - 1)
        };

        let mut wait_token_offsets: Vec<usize> = wait_marker_byte_offsets(&raw_body)
            .into_iter()
            .map(byte_to_body_token)
            .collect();
        wait_token_offsets.dedup();

        let ancestry = self.ancestry(Some(turn.history))?;
        let has_disclosed_obs = ancestry.iter().any(|&i| {
            self.prefixes[i]
                .observation
                .as_ref()
                .is_some_and(|obs| obs.visibility() != Visibility::Uninspected)
        });
        let visibility = decision.epistemic_visibility();
        let is_uninspected =
            !has_disclosed_obs && visibility.is_none_or(|v| v == Visibility::Uninspected);
        let is_disclosed =
            has_disclosed_obs || visibility.is_some_and(|v| v != Visibility::Uninspected);

        let checked_thinking_prefix = |count: usize| -> Result<Vec<CaptureBankSpan>> {
            let prefix = self.turn_prefix(turn, 0, count)?;
            ensure!(
                prefix
                    .last()
                    .is_some_and(|s| s.requested_bank == CartridgeBank::ThinkingStance),
                "ThinkingStance subcone cursor resolved outside ThinkingStance bank"
            );
            Ok(prefix)
        };

        let subcone_a_duties = [
            D::PrecommitmentHabit {
                habit: CognitiveHabit::InspectBeforeCommitting,
            },
            D::ThinkingSubconeSensor {
                subcone: ThinkingSubcone::UninspectedSpeculationToScout,
            },
            D::ThinkingSubconeHandoff {
                subcone: ThinkingSubcone::UninspectedSpeculationToScout,
            },
        ];
        let subcone_c_duties = [
            D::ThinkingSubconeSensor {
                subcone: ThinkingSubcone::PostSettlementCircularHandoff,
            },
            D::ThinkingSubconeHandoff {
                subcone: ThinkingSubcone::PostSettlementCircularHandoff,
            },
        ];

        // 1. Sub-cone A (`UninspectedSpeculationToScout`) + `InspectBeforeCommitting`:
        //    `Pos` on `Uninspected` turns where `<think>` hits a wait marker, speculates
        //    identifiers/SQL clauses, or runs beyond `INITIAL_SCOUT_BODY_TOKENS`;
        //    `Neg` on post-inspection turns where schema/evidence are disclosed (`k = 0`).
        if is_uninspected {
            let first_wait = wait_token_offsets.first().copied();
            let spec_tok = first_uninspected_speculation_byte(&raw_body).map(byte_to_body_token);
            let scout_tok =
                (body_ids.len() > INITIAL_SCOUT_BODY_TOKENS).then_some(INITIAL_SCOUT_BODY_TOKENS);
            if let Some(k_pos) = [first_wait, spec_tok, scout_tok].into_iter().flatten().min() {
                let pos_prefix = checked_thinking_prefix(lo + k_pos)?;
                let cont_prefix = checked_thinking_prefix(lo + k_pos + 1)?;
                for duty in &subcone_a_duties {
                    out.events.push(CursorEvent {
                        duty: duty.clone(),
                        role: Pos,
                        spans: pos_prefix.clone(),
                    });
                    out.subcone_continuations
                        .push((duty.clone(), cont_prefix.clone()));
                }
            }
        } else if is_disclosed {
            let neg_prefix = checked_thinking_prefix(lo)?;
            for duty in &subcone_a_duties {
                out.events.push(CursorEvent {
                    duty: duty.clone(),
                    role: Neg,
                    spans: neg_prefix.clone(),
                });
            }
        }

        // 2. Sub-cone B (`FreshEvidenceHandsOff` — 0.0-gain guard fold):
        //    First-pass post-observation `<think>` interior cursor (`0 < k < first_pass_bound - 1`,
        //    strictly before any wait marker and disjoint from Sub-cone A `Neg` at `0` and
        //    Sub-cone C `Neg` at `first_pass_bound - 1`).
        let first_pass_bound = wait_token_offsets
            .first()
            .copied()
            .unwrap_or(body_ids.len());
        if is_disclosed && first_pass_bound >= 3 {
            let k_bg = first_pass_bound / 2;
            let bg_prefix = checked_thinking_prefix(lo + k_bg)?;
            out.events.push(CursorEvent {
                duty: D::FRESH_EVIDENCE_HANDS_OFF,
                role: Bg,
                spans: bg_prefix,
            });
        }

        // 3. Sub-cone C (`PostSettlementCircularHandoff`):
        //    `Pos` at `2nd+` wait / circular rehash offset (or budget-forced runaway `<think>`
        //    after entering a wait loop); `Neg` at settled first-pass pre-wait / close offset.
        let k_c_pos = if let Some(&second_wait) = wait_token_offsets.get(1) {
            Some(second_wait)
        } else if !closed
            && reason.is_censored()
            && wait_token_offsets
                .first()
                .is_some_and(|&w0| body_ids.len() - 1 > w0)
        {
            Some(body_ids.len() - 1)
        } else {
            None
        };
        if let Some(k_pos) = k_c_pos {
            let pos_prefix = checked_thinking_prefix(lo + k_pos)?;
            let cont_prefix = checked_thinking_prefix(lo + k_pos + 1)?;
            for duty in &subcone_c_duties {
                out.events.push(CursorEvent {
                    duty: duty.clone(),
                    role: Pos,
                    spans: pos_prefix.clone(),
                });
                out.subcone_continuations
                    .push((duty.clone(), cont_prefix.clone()));
            }
            if first_pass_bound >= 1 {
                let neg_prefix = checked_thinking_prefix(lo + first_pass_bound - 1)?;
                for duty in &subcone_c_duties {
                    out.events.push(CursorEvent {
                        duty: duty.clone(),
                        role: Neg,
                        spans: neg_prefix.clone(),
                    });
                }
            }
        } else if closed && first_pass_bound >= 1 {
            let neg_prefix = checked_thinking_prefix(lo + first_pass_bound - 1)?;
            for duty in &subcone_c_duties {
                out.events.push(CursorEvent {
                    duty: duty.clone(),
                    role: Neg,
                    spans: neg_prefix.clone(),
                });
            }
        }

        Ok(())
    }

    /// Collect Fit-fold continuation token IDs needed by `CompilerWeightGeometrySpec` for both
    /// censored `thinking_exit` continuations and 3-subcone `ThinkingStance` continuations.
    pub(in crate::nursery_cmd::oracle_capture) fn fit_thinking_continuation_tokens(
        &self,
        decisions: &[OracleDecision],
        row_worlds: &[u32],
        close: TokenId,
        tokenizer: &lark_bpe_proptest::TokenizerHarness,
    ) -> Result<Vec<u32>> {
        let mut tokens = Vec::new();
        for decision in decisions {
            let Some(&world) = row_worlds.get(decision.router_row) else {
                continue;
            };
            if !world.is_multiple_of(2) {
                continue;
            }
            if let Some(emission) = decision
                .post_think
                .as_ref()
                .and_then(|t| t.model_emission.as_ref())
            {
                if emission.stop_reason.is_some_and(|why| why.is_censored()) {
                    tokens.extend(emission.token_ids.last().copied());
                }
            }
            let (Some(turn), Some(trace)) = (decision.measurement_turn(), &decision.post_think)
            else {
                continue;
            };
            let mut scratch = NativeCursorSet::default();
            self.thinking_subcone_cursors(decision, turn, trace, close, tokenizer, &mut scratch)?;
            for (_, cont) in scratch.subcone_continuations {
                tokens.extend(cont.last().and_then(|s| s.token_ids.last()).copied());
            }
        }
        Ok(tokens)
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
