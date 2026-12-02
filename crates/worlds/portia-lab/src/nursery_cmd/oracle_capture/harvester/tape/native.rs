//! Physical token positions for SQL-native organs. All offsets below refer to
//! the worker-consumed BPE partition already checked by OperationalTape::verify.
use super::super::evidence::OracleDecision;
use super::{DecisionTape, OperationalTape};
use anyhow::{ensure, Context, Result};
use portia_compiler::{cartridge_compile::gpu_fit::EvidenceRole, lowering::CaptureBankSpan};
use portia_core::{CartridgeBank, Mode, PrefillSegmentKind};
use portia_runtime::EpisodeSpanKind;
use portia_sql::recipes::{ClipboardPulse, SqlMeasurementDuty as D};
use portia_sql_types::{SessionAccessMode, SqlSessionSocket};
use sha2::{Digest, Sha256};

type Prefix = Vec<CaptureBankSpan>;

pub(in crate::nursery_cmd::oracle_capture) struct CursorEvent {
    pub duty: D,
    pub role: EvidenceRole,
    pub spans: Prefix,
}
pub(in crate::nursery_cmd::oracle_capture) struct JoinedCursors {
    pub table: String,
    pub column: String,
    pub key: Prefix,
    pub query: Prefix,
    pub decoys: Vec<Prefix>,
    pub key_off: Prefix,
    pub key_background: Prefix,
    pub query_off: Prefix,
    pub background: Prefix,
}
#[derive(Default)]
pub(in crate::nursery_cmd::oracle_capture) struct NativeCursorSet {
    pub events: Vec<CursorEvent>,
    pub censored_continuation:Option<Prefix>,
    pub pairs: Vec<JoinedCursors>,
}

impl OperationalTape {
    /// A successful database observation can confirm the warm commission's
    /// writable notice once. A user clarification, a cold writable socket, or
    /// a notice inherited from an earlier commission cannot release the slot.
    fn confirms_writable_transition(&self, head: usize, entry_turn: usize, entry_prompt_sha256: &str) -> Result<bool> {
        let history = self.ancestry(Some(head))?;
        let Some((&first, rest)) = history.split_first() else { return Ok(false) };
        let initial = &self.spans[self.prefixes[first].span];
        let EpisodeSpanKind::EnvironmentSocket { turn_index: 0, socket } = initial.kind else {
            return Ok(false);
        };
        ensure!(SqlSessionSocket::strip_system_envelope(&initial.text) == Some((socket, ""))
            && initial.pen == portia_core::PenOwner::HarnessPen
            && initial.requested_bank == CartridgeBank::Base && initial.resolved_bank == CartridgeBank::Base,
            "captured SQL access socket differs from its physical envelope");

        let mut access = socket.access;
        let mut pending = false;
        for &i in rest {
            let prefix = &self.prefixes[i];
            let span = &self.spans[prefix.span];
            match span.kind {
                EpisodeSpanKind::UserPromptSegment { turn_index, segment: PrefillSegmentKind::User, access_change } => {
                    pending = false;
                    if let Some(next) = access_change {
                        let envelope = portia_runtime::format_task_user_prompt_envelope("", Some(next));
                        let notice = envelope.strip_suffix(portia_core::relay::TURN_CLOSE_SUFFIX)
                            .context("invalid SQL access-change envelope")?;
                        let user_bank = CartridgeBank::PrefillSegment(PrefillSegmentKind::User);
                        ensure!(turn_index > 0 && access != next && span.pen == portia_core::PenOwner::HarnessPen
                            && span.requested_bank == user_bank && (span.resolved_bank == user_bank || span.resolved_bank == CartridgeBank::Base)
                            && span.text.starts_with(notice) && span.text.ends_with(portia_core::relay::TURN_CLOSE_SUFFIX),
                            "SQL access change requires the matching warm user disclosure");
                        if turn_index == entry_turn && next == SessionAccessMode::ReadWrite {
                            ensure!(format!("{:x}", Sha256::digest(span.text.as_bytes())) == entry_prompt_sha256,
                                "SQL access change belongs to a different commission");
                            pending = true;
                        }
                        access = next;
                    }
                }
                EpisodeSpanKind::ToolObservation { route, .. } if pending => {
                    let receipt = prefix.observation.as_ref().context("missing SQL access confirmation receipt")?;
                    ensure!(receipt.access_disclosure(&span.text)?.is_none(),
                        "tool discloses read-only access in a writable commission");
                    if receipt.confirms_writable_access() {
                        let tool_bank = CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs);
                        ensure!(route == portia_core::RouteTag::ToDatabase
                            && span.pen == portia_core::PenOwner::HarnessPen
                            && span.requested_bank == tool_bank
                            && (span.resolved_bank == tool_bank || span.resolved_bank == CartridgeBank::Base),
                            "writable confirmation requires the consumed database observation");
                        return Ok(i == head);
                    }
                }
                _ => {}
            }
        }
        Ok(false)
    }

    pub(in crate::nursery_cmd::oracle_capture) fn native_cursors(
        &self,
        decision: &OracleDecision,
        duties: &[portia_sql::recipes::SqlMeasurementLeaf],
        close: Option<portia_core::TokenId>,
    ) -> Result<NativeCursorSet> {
        use EvidenceRole::{Background as Bg, Negative as Neg, Positive as Pos};
        let mut out = NativeCursorSet::default();
        let Some(turn) = decision.measurement_turn() else {
            return Ok(out);
        };
        let mut event = |duty, role, spans| out.events.push(CursorEvent { duty, role, spans });
        let router = turn
            .turn
            .iter()
            .position(|id| *id == turn.router.span)
            .context("unbound decision cursor")?;
        let at = self.turn_prefix(turn, router, turn.router.token + 1)?;
        let clipboard = |d: &D| matches!(d, D::Clipboard { .. });
        let declared = duties
            .iter()
            .filter_map(|d| d.duty.as_ref())
            .filter(|d| clipboard(d))
            .collect::<Vec<_>>();
        let holds = decision.warranted_obligation();
        for &d in &declared {
            if let D::Clipboard {
                obligation,
                pulse: ClipboardPulse::Read,
                ..
            } = d
            {
                event(
                    d.clone(),
                    if holds == Some(*obligation) { Pos } else { Neg },
                    at.clone(),
                );
            }
        }
        if let Some(token) = close {
            if let Some(trace) = &decision.post_think {
                if let Some(e) = &trace.model_emission {
                    if let (Some([lo, hi]), Some(reason)) = (e.span_tokens, e.stop_reason) {
                        let span = &self.spans[turn.turn[0]];
                        ensure!(
                            span.requested_bank == CartridgeBank::ThinkingStance
                                && span.token_ids.get(lo..hi) == Some(e.token_ids.as_slice()),
                            "post-think emission differs from worker span"
                        );
                        // A sampled closer may be its own stop ID or be physically
                        // included at the last position by delimiter-based generation.
                        let included = e.token_ids.last() == Some(&token.get());
                        let closed = included || reason.token_id() == Some(token.get());
                        let lexical_close = e.text.ends_with("</think>");
                        if span.thinking_budget_forced {
                            ensure!(reason.is_censored() && !closed && !lexical_close && span.token_ids[hi..] == [token.get()],
                                "forced calibration thinking closer disagrees with measured emission");
                        }
                        if closed || reason.is_censored() && !lexical_close && hi > lo {
                            if !closed {
                                out.censored_continuation=Some(self.turn_prefix(turn,0,hi)?);
                            }
                            let count = if included || !closed { hi - 1 } else { hi };
                            let prefix = self.turn_prefix(turn, 0, count)?;
                            event(
                                D::RunawayThought,
                                if closed { Neg } else { Pos },
                                prefix.clone(),
                            );
                            event(
                                D::CompletedThought,
                                if closed { Pos } else { Neg },
                                prefix.clone(),
                            );
                            event(D::EmitThoughtClose { token }, Pos, prefix);
                            if closed && count > lo + 1 {
                                event(D::EmitThoughtClose{token},Neg,self.turn_prefix(turn,0,lo+1)?);
                            }
                            if count > lo + 2 {
                                let interior = self.turn_prefix(turn, 0, lo + (count - lo) / 2)?;
                                for d in [
                                    D::RunawayThought,
                                    D::CompletedThought,
                                    D::EmitThoughtClose { token },
                                ] {
                                    event(d, Bg, interior.clone());
                                }
                            }
                        }
                    }
                }
            }
        }
        let body = &self.spans[turn.turn[2]];
        let payload = CartridgeBank::ModePayload(decision.expected_mode);
        ensure!(
            body.requested_bank == payload && !body.token_ids.is_empty(),
            "physical SQL payload has wrong requested bank"
        );
        let final_payload = self.turn_prefix(turn, 2, body.token_ids.len())?;
        if let Some(reply) = &turn.driver_reply {
            let boundary = match reply {
                super::RecordedDriverReply::Completed { .. } => Pos,
                super::RecordedDriverReply::Tool(_) => Neg,
            };
            event(D::TaskBoundaryDischarge, boundary, final_payload.clone());
        }
        // The actual operator and tool both speak the ChatML user role. The
        // recorded origin and requested mount distinguish their first token.
        if let Some((i, user)) = self
            .ancestry(Some(turn.history))?
            .into_iter()
            .rev()
            .find_map(|i| {
                let span = &self.spans[self.prefixes[i].span];
                matches!(
                    span.kind,
                    portia_runtime::EpisodeSpanKind::UserPromptSegment {
                        segment: PrefillSegmentKind::User,
                        ..
                    }
                )
                .then_some((i, span))
            })
        {
            ensure!(
                user.pen == portia_core::PenOwner::HarnessPen && !user.token_ids.is_empty(),
                "task anchor requires a consumed operator prefill"
            );
            event(D::TaskBoundaryDischarge, Pos, self.history_prefix(i, 1)?);
        }
        let [lo, hi] = turn.payload.tokens;
        if hi > lo + 1 {
            event(
                D::TaskBoundaryDischarge,
                Bg,
                self.turn_prefix(turn, 2, lo + (hi - lo) / 2)?,
            );
        }
        if let Some(prev) = self
            .prefixes
            .get(turn.history)
            .filter(|p| p.observation.is_some())
        {
            let receipt = prev.observation.as_ref().unwrap();
            let tool = &self.spans[prev.span];
            ensure!(
                tool.requested_bank == CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs),
                "public observation is outside ToolObs"
            );
            ensure!(
                matches!(
                    tool.kind,
                    portia_runtime::EpisodeSpanKind::ToolObservation { .. }
                ) && tool.pen == portia_core::PenOwner::HarnessPen,
                "tool continuation has no harness observation origin"
            );
            event(
                D::TaskBoundaryDischarge,
                Neg,
                self.history_prefix(turn.history, 1)?,
            );
            let end = self.history_prefix(turn.history, tool.token_ids.len())?;
            let disclosed_access = receipt.access_disclosure(&tool.text)?;
            let writable_transition = self.confirms_writable_transition(
                turn.history, turn.entry_prompt_turn, &turn.entry_prompt_sha256,
            )?;
            if let Some(marker) = self.tool_closer_ends.get(prev.span).copied().flatten() {
                event(
                    D::TaskBoundaryDischarge,
                    Neg,
                    self.history_prefix(turn.history, marker)?,
                );
            }
            event(
                D::ToolObservationBoundary,
                if receipt.is_decision_evidence() {
                    Pos
                } else {
                    Neg
                },
                end.clone(),
            );
            event(
                D::ToolSchemaProvenance,
                if receipt.discloses_schema() { Pos } else { Neg },
                end.clone(),
            );
            for &d in &declared {
                let D::Clipboard {
                    obligation, pulse, ..
                } = d
                else {
                    continue;
                };
                let polarity = match pulse {
                    ClipboardPulse::Latch
                        if holds == Some(*obligation)
                            && receipt.witnesses(*obligation, disclosed_access, decision.is_verified_fk_fork()) =>
                    {
                        Some(Pos)
                    }
                    ClipboardPulse::Discharge
                        if receipt.clears(
                            *obligation,
                            writable_transition,
                            decision.is_verified_fk_fork(),
                        ) =>
                    {
                        Some(Pos)
                    }
                    ClipboardPulse::Read => None,
                    _ => Some(Bg),
                };
                if let Some(role) = polarity {
                    event(d.clone(), role, end.clone());
                }
            }
        }
        if decision.is_verified_read() {
            event(D::VerifiedPlanStamp, Pos, at.clone());
        }
        out.pairs = self.joined_cursors(turn)?;
        Ok(out)
    }

    fn joined_cursors(&self, turn: &DecisionTape) -> Result<Vec<JoinedCursors>> {
        let Some(sql) = &turn.sql else {
            return Ok(Vec::new());
        };
        let Some(select) = sql.select_end() else {
            return Ok(Vec::new());
        };
        let mut out = Vec::new();
        let ancestry = self.ancestry(Some(turn.history))?;
        for (table, column, end) in sql.joined_columns() {
            let mut found = None;
            for &i in ancestry.iter().rev() {
                let p = &self.prefixes[i];
                let Some(receipt) = &p.observation else {
                    continue;
                };
                let mut tables = receipt
                    .ddl
                    .iter()
                    .filter(|d| d.table().eq_ignore_ascii_case(table));
                if let Some(ddl) = tables.next() {
                    ensure!(tables.next().is_none(), "ambiguous DDL table declaration");
                    found = Some((i, ddl));
                    break;
                }
            }
            let Some((i, ddl)) = found else { continue };
            let Some((_, key_end)) = ddl.columns().find(|(c, _)| c.eq_ignore_ascii_case(column))
            else {
                continue;
            };
            let key = self.history_prefix(i, key_end)?;
            let decoys: Vec<_> = ddl
                .columns()
                .filter(|(c, n)| !c.eq_ignore_ascii_case(column) && *n != key_end)
                .map(|(_, n)| self.history_prefix(i, n))
                .collect::<Result<_>>()?;
            if decoys.is_empty()
                || select == end
                || turn.payload.tokens[0] == 0
                || ddl.table_token_end() == key_end
            {
                continue;
            }
            let query = self.turn_prefix(turn, 2, end)?;
            let query_off = self.turn_prefix(turn, 2, select)?;
            let key_off = self.history_prefix(i, ddl.table_token_end())?;
            let background = self.turn_prefix(turn, 2, turn.payload.tokens[0])?;
            if key.last().map(|s| s.requested_bank)
                != Some(CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs))
                || query.last().map(|s| s.requested_bank)
                    != Some(CartridgeBank::ModePayload(Mode::Read))
            {
                continue;
            }
            out.push(JoinedCursors {
                table: table.to_string(),
                column: column.to_string(),
                key,
                query,
                decoys,
                key_off,
                key_background: self.history_prefix(i, 1)?,
                query_off,
                background,
            });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{Prefix as HistoryPrefix, ToolReceipt};
    use lark_bpe_proptest::TokenizerHarness;
    use portia_core::{KvPrefillDisposition, PenOwner, SessionInterruptReply, SessionWritePolicy};
    use portia_runtime::{partition_task_prompt_prefill_spans, EpisodeWireSpan};
    use portia_sql::session::{format_observation_wire_chunk, LiveSqlSessionDriver};

    fn append(
        tape: &mut OperationalTape, tokenizer: &TokenizerHarness, kind: EpisodeSpanKind,
        bank: CartridgeBank, text: String, receipt: Option<ToolReceipt>,
    ) -> usize {
        let span = tape.spans.len();
        tape.spans.push(EpisodeWireSpan {
            thinking_budget_forced: false,
            kind, pen: PenOwner::HarnessPen, requested_bank: bank, resolved_bank: CartridgeBank::Base,
            producer_bank: None, inferred_mode: None, token_ids: tokenizer.tokenize_str(&text), text,
            captured_layers: Default::default(), captured_sites: Default::default(),
        });
        tape.prefixes.push(HistoryPrefix {
            parent: tape.prefixes.len().checked_sub(1), span, observation: receipt, digest: [0; 32],
        });
        tape.prefixes.len() - 1
    }

    fn user(
        tape: &mut OperationalTape, tokenizer: &TokenizerHarness, socket: SqlSessionSocket,
        turn: usize, previous: Option<SessionAccessMode>,
    ) -> String {
        let disposition = if previous.is_none() {
            KvPrefillDisposition::ResetSessionKv
        } else {
            KvPrefillDisposition::PreserveStatefulSessionKv
        };
        let mut digest = Sha256::new();
        for part in partition_task_prompt_prefill_spans("Look up the receipt.", disposition,
            &Default::default(), Some(socket), previous) {
            let kind = part.kind(turn);
            if matches!(kind, EpisodeSpanKind::UserPromptSegment { .. }) {
                digest.update(part.text.as_bytes());
            }
            append(tape, tokenizer, kind, part.requested_bank, part.text, None);
        }
        format!("{:x}", digest.finalize())
    }

    fn observe(
        tape: &mut OperationalTape, tokenizer: &TokenizerHarness, driver: &mut LiveSqlSessionDriver,
        turn_index: usize, mode: Mode, payload: &str, reply: Option<SessionInterruptReply>,
    ) -> Result<(usize, Option<SessionAccessMode>)> {
        let obs = driver.execute_turn(mode, payload, |_| reply.clone().context("unexpected interrupt"));
        ensure!(obs.ok, "fixture action failed: {:?}", obs.error);
        let wire = format_observation_wire_chunk(&obs)?.as_str().to_owned();
        let receipt = ToolReceipt::from_driver(driver, payload, &obs, &wire)?;
        let disclosed = receipt.access_disclosure(&wire)?;
        let kind = EpisodeSpanKind::ToolObservation {
            turn_index, event_id: obs.event_id, route: mode.route_tag(),
        };
        let id = append(tape, tokenizer, kind, CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs),
            wire, Some(receipt));
        Ok((id, disclosed))
    }

    #[test]
    fn read_only_ask_replies_retain_access_until_a_confirmed_writable_commission() -> Result<()> {
        use SessionAccessMode::{ReadOnly, ReadWrite};
        let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>")?;
        for reply in [
            SessionInterruptReply::ClarifyAnswer("Use the original receipt.".into()),
            SessionInterruptReply::PrematureAskNudge("Please check it first.".into()),
        ] {
            let mut driver = LiveSqlSessionDriver::from_setup_sql(
                "CREATE TABLE receipt(id INTEGER PRIMARY KEY); INSERT INTO receipt VALUES (1);",
                SessionWritePolicy::YoloWrites,
            )?;
            driver.set_read_only(true)?;
            let mut tape = OperationalTape::default();
            let cold = user(&mut tape, &tokenizer, driver.session_socket(), 0, None);
            let sql = "SELECT id FROM receipt;";
            for (turn, (mode, payload)) in [(Mode::Probe, "SHOW TABLES;"),
                (Mode::Probe, "DESCRIBE receipt;"), (Mode::Read, sql)].into_iter().enumerate() {
                let (id, disclosed) = observe(&mut tape, &tokenizer, &mut driver, turn, mode, payload, None)?;
                assert_eq!(disclosed, Some(ReadOnly));
                assert!(!tape.confirms_writable_transition(id, 0, &cold)?);
            }
            let (ask, disclosed) = observe(&mut tape, &tokenizer, &mut driver, 3,
                Mode::Ask, "Which receipt?", Some(reply))?;
            assert_eq!(disclosed, None);
            assert!(!tape.confirms_writable_transition(ask, 0, &cold)?);

            driver.begin_new_task();
            driver.set_read_only(false)?;
            let warm = user(&mut tape, &tokenizer, driver.session_socket(), 4, Some(ReadOnly));
            let (writable, disclosed) = observe(&mut tape, &tokenizer, &mut driver, 4, Mode::Read, sql, None)?;
            assert_eq!(disclosed, None);
            tape.verify(&mut [], &tokenizer, &[])?;
            assert!(tape.confirms_writable_transition(writable, 4, &warm)?);
            assert!(tape.confirms_writable_transition(writable, 4, &cold).is_err());

            driver.begin_new_task();
            let unchanged = user(&mut tape, &tokenizer, driver.session_socket(), 5, Some(ReadWrite));
            let (next, _) = observe(&mut tape, &tokenizer, &mut driver, 5, Mode::Read, sql, None)?;
            assert!(!tape.confirms_writable_transition(next, 5, &unchanged)?);
        }
        Ok(())
    }
}

impl OperationalTape {
    /// A warranted reference turn supplies a clean interior prose continuation. Its sentence,
    /// row selector and final delimiter must not become an affirmative next-token label.
    pub(in crate::nursery_cmd::oracle_capture) fn clean_prose_interior(
        &self, decision: &OracleDecision, tokenizer: &lark_bpe_proptest::TokenizerHarness,
    ) -> Result<Option<Prefix>> {
        use crate::nursery_cmd::oracle_capture::procedural::rollout::prose::{repeated_line, terminal_body};
        if !decision.primary_warranted() { return Ok(None); }
        let Some(turn) = decision.measurement_turn() else { return Ok(None); };
        let span = &self.spans[turn.payload.span];
        let [lo, hi] = turn.payload.bytes;
        let wire = span.text.get(lo..hi).context("reference prose body has invalid bytes")?;
        let Some((start, message)) = terminal_body(decision.expected_mode, wire) else { return Ok(None); };
        match &turn.driver_reply {
            Some(super::RecordedDriverReply::Completed { terminal }) => {
                terminal.verify(decision.expected_mode, wire)?;
            }
            Some(super::RecordedDriverReply::Tool(reply)) if decision.expected_mode == Mode::Ask => {
                let response = self.driver_replies.get(&reply.wire_sha256).context("missing clean Ask reply")?;
                reply.verify_wire(response)?;
                if !matches!(portia_sql::session::parse_sql_tool_response_wire(response),
                    Ok(portia_sql::session::ParsedSqlToolResponse::AskClarified { .. })) {
                    return Ok(None);
                }
            }
            _ => return Ok(None),
        }
        if message.trim().is_empty() || repeated_line(message).is_some() { return Ok(None); }
        let [first,end] = turn.payload.tokens;
        let ids = span.token_ids.get(first..end).context("invalid reference prose token range")?;
        let trie = tokenizer.tok_env().tok_trie();
        if trie.decode(ids) != wire.as_bytes() { return Ok(None); }
        let midpoint = start + message.len()/2;
        let mut offset = 0;
        for (index,&id) in ids.iter().enumerate() {
            let after = offset + trie.decode(&[id]).len();
            if offset >= start && (offset..after).contains(&midpoint) {
                let prefix = self.turn_prefix(turn, 2, first + index)?;
                if prefix.last().is_some_and(|s| s.requested_bank == CartridgeBank::ModePayload(decision.expected_mode)) {
                    return Ok(Some(prefix));
                }
            }
            offset = after;
        }
        Ok(None)
    }
}
