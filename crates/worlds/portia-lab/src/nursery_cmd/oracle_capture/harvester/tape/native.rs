//! Physical token positions for SQL-native organs. All offsets below refer to
//! the worker-consumed BPE partition already checked by OperationalTape::verify.
use super::super::evidence::OracleDecision;
use super::{DecisionTape, OperationalTape};
use anyhow::{ensure, Context, Result};
use portia_compiler::{cartridge_compile::gpu_fit::EvidenceRole, lowering::CaptureBankSpan};
use portia_core::{CartridgeBank, Mode, PrefillSegmentKind};
use portia_sql::recipes::{ClipboardPulse, SqlMeasurementDuty as D};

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
                        if closed || reason.is_censored() && hi > lo {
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
            let prior_read_only = self.ancestry(prev.parent)?.into_iter().rev().find_map(|i| {
                self.prefixes[i]
                    .observation
                    .as_ref()
                    .and_then(|o| o.session_read_only())
            });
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
                            && receipt.witnesses(*obligation, decision.is_verified_fk_fork()) =>
                    {
                        Some(Pos)
                    }
                    ClipboardPulse::Discharge
                        if receipt.clears(
                            *obligation,
                            prior_read_only,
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
