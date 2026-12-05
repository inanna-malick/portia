//! Reopen the exact bank/token prefix that produced a selected activation.
//! A prediction row excludes its target token. The forced router background
//! rows were captured after consumption and include their labeled token.
use super::{DecisionTape, OperationalTape};
use crate::nursery_cmd::oracle_capture::harvester::evidence::OracleDecision;
use anyhow::{ensure, Context, Result};
use portia_compiler::lowering::CaptureBankSpan;
use portia_runtime::EpisodeWireSpan;
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
pub(super) struct RowPosition {
    /// Index into this decision's five measured spans.
    pub turn: usize,
    pub label: usize,
    pub consumed: usize,
}

impl DecisionTape {
    pub(super) fn row_positions(&self, spans: &[EpisodeWireSpan]) -> Result<Vec<RowPosition>> {
        let pos = &self.capture_positions;
        let router = self
            .turn
            .iter()
            .position(|&s| s == self.router.span)
            .context("router outside its captured turn")?;
        let first = self
            .router
            .token
            .checked_add(1)
            .context("invalid router index")?;
        let router_span = spans.get(self.router.span).context("missing router span")?;
        let prediction = if first == router_span.token_ids.len() {
            // ModePlan's first BPE contains the entire label and closing newline.
            RowPosition { turn: 2, label: 0, consumed: 0 }
        } else {
            RowPosition { turn: router, label: first, consumed: first }
        };
        let mut result = vec![prediction];
        for i in first
            ..first
                .checked_add(pos.router_background_count)
                .context("router extent overflow")?
        {
            result.push(RowPosition {
                turn: router,
                label: i,
                consumed: i + 1,
            });
        }
        if let Some(start) = pos.plan_start {
            let plan_len = spans
                .get(self.turn[2])
                .context("missing plan span")?
                .token_ids
                .len();
            for &off in &pos.plan_offsets {
                let label = start.checked_add(off).context("plan extent overflow")?;
                ensure!(label < plan_len, "plan rows outside span");
                result.push(RowPosition {
                    turn: 2,
                    label,
                    consumed: label,
                });
            }
        } else {
            ensure!(
                pos.plan_offsets.is_empty(),
                "plan rows lack their span offset"
            );
        }
        let body_len = spans
            .get(self.turn[3])
            .context("missing payload span")?
            .token_ids
            .len();
        ensure!(
            self.payload.span == self.turn[3],
            "payload outside its turn"
        );
        for off in &pos.payload_offsets {
            let i = self.payload.tokens[0]
                .checked_add(*off)
                .context("payload extent overflow")?;
            let (turn, label) = if i < body_len {
                (3, i)
            } else {
                (4, i - body_len)
            };
            result.push(RowPosition {
                turn,
                label,
                consumed: label,
            });
        }
        Ok(result)
    }
}

pub(in crate::nursery_cmd::oracle_capture) struct StageRowOrigins<'a> {
    tape: &'a OperationalTape,
    rows: BTreeMap<usize, (&'a DecisionTape, RowPosition)>,
}

impl OperationalTape {
    pub(in crate::nursery_cmd::oracle_capture) fn stage_row_origins<'a>(
        &'a self,
        decisions: &'a [OracleDecision],
    ) -> Result<StageRowOrigins<'a>> {
        let mut rows = BTreeMap::new();
        for decision in decisions {
            let Some(tape) = &decision.tape else { continue };
            let positions = tape.row_positions(&self.spans)?;
            ensure!(
                positions.len() == decision.capture_row_count,
                "stage prefix and physical activation-row count differ"
            );
            for (offset, pos) in positions.into_iter().enumerate() {
                let row = decision
                    .router_row
                    .checked_add(offset)
                    .context("capture-row index overflow")?;
                ensure!(
                    rows.insert(row, (tape, pos)).is_none(),
                    "multiple measured origins for activation row {row}"
                );
            }
        }
        Ok(StageRowOrigins { tape: self, rows })
    }
}

impl StageRowOrigins<'_> {
    pub(in crate::nursery_cmd::oracle_capture) fn prefix(
        &self,
        row: usize,
    ) -> Result<Option<Vec<CaptureBankSpan>>> {
        let Some(&(decision, pos)) = self.rows.get(&row) else {
            return Ok(None);
        };
        self.tape.consumed_prefix(decision, pos).map(Some)
    }
}

impl OperationalTape {
    pub(super) fn ancestry(&self, mut next: Option<usize>) -> Result<Vec<usize>> {
        let mut result=Vec::new();
        while let Some(i)=next {
            let prefix=self.prefixes.get(i).context("missing captured prefix")?;
            ensure!(prefix.parent.is_none_or(|p|p<i),"invalid stage capture ancestry");
            result.push(i);
            next=prefix.parent;
        }
        result.reverse();
        Ok(result)
    }
    fn consumed_prefix(&self,d:&DecisionTape,pos:RowPosition)->Result<Vec<CaptureBankSpan>> {
        self.turn_prefix(d,pos.turn,pos.consumed)
    }
    pub(super) fn turn_prefix(&self,d:&DecisionTape,turn:usize,count:usize)->Result<Vec<CaptureBankSpan>> {
        let ancestry=self.ancestry(Some(d.history))?;
        let previous=ancestry.into_iter().map(|i|self.prefixes[i].span).chain(d.turn[..turn].iter().copied());
        self.prefix_at(previous,d.turn[turn],count)
    }
    pub(super) fn history_prefix(&self, prefix:usize, count:usize)->Result<Vec<CaptureBankSpan>> {
        let p=self.prefixes.get(prefix).context("unknown tool observation")?;
        let ancestry=self.ancestry(p.parent)?;
        self.prefix_at(ancestry.into_iter().map(|i|self.prefixes[i].span),p.span,count)
    }
    fn prefix_at(&self,previous:impl Iterator<Item=usize>,span:usize,count:usize)->Result<Vec<CaptureBankSpan>> {
        let mut out: Vec<CaptureBankSpan> = Vec::new();
        let mut append = |span: usize, count: Option<usize>| -> Result<()> {
            let span = self.spans.get(span).context("missing stage capture span")?;
            let ids = span
                .token_ids
                .get(..count.unwrap_or(span.token_ids.len()))
                .context("stage cursor lies beyond captured tokens")?;
            if ids.is_empty() {
                return Ok(());
            }
            if let Some(last) = out
                .last_mut()
                .filter(|last| last.bank == span.resolved_bank && last.requested_bank == span.requested_bank)
            {
                last.token_ids.extend_from_slice(ids);
            } else {
                out.push(CaptureBankSpan {
                    requested_bank: span.requested_bank,
                    bank: span.resolved_bank,
                    token_ids: ids.to_vec(),
                });
            }
            Ok(())
        };
        for id in previous {append(id,None)?;}
        append(span,Some(count))?;
        ensure!(!out.is_empty(), "measured receiver has empty context");
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use portia_core::CartridgeBank;
    use portia_runtime::EpisodeSpanKind;
    use serde_json::json;

    fn sparse_plan_tape(plan_start: Option<usize>, plan_offsets: Vec<usize>) -> Result<String> {
        Ok(serde_json::to_string(&json!({
            "history":0,"history_sha256":"fixture","entry_prompt_sha256":"fixture","entry_prompt_turn":0,
            "turn":[0,1,2,3,4],"router":{"span":1,"token":0},
            "payload":{"span":3,"bytes":[0,1],"tokens":[0,2]},"result_fork":null,"sql":null,
            "capture_positions":{"router_background_count":0,"plan_start":plan_start,
                "plan_offsets":plan_offsets,"payload_offsets":[]},
            "driver_reply":null
        }))?)
    }

    #[test]
    fn subsampled_plan_rows_still_name_their_physical_plan_tokens() -> Result<()> {
        let span = |ids: &[u32], requested: &str, resolved: &str, index: usize| {
            json!({
                "kind": EpisodeSpanKind::AssistantCollapsedSpan {turn_index:0, collapsed_index:index},
                "pen":"HarnessPen", "requested_bank":requested, "resolved_bank":resolved,
                "token_ids":ids, "text":"fixture"
            })
        };
        let tape: OperationalTape = serde_json::from_value(json!({
            "schema_version":2,"spans":[
                span(&[10],"Base","Base",0), span(&[11,12],"OrientTrunk","OrientTrunk",1),
                span(&[13,14,15,16,17,18,19,20],"ModePlan:Read","ModePlan:Read",2),
                span(&[30,31],"ModePayload:Read","ModePayload:Read",3), span(&[32],"Base","Base",4)],
            "prefixes":[{"span":0,"parent":null}],
            "driver_replies":{}
        }))?;
        let mut decision: DecisionTape = serde_json::from_str(&sparse_plan_tape(Some(0), vec![0, 3, 6])?)?;
        // Router prediction row plus the three subsampled plan rows, and nothing else.
        assert_eq!(decision.capture_positions.plan_offsets, [0, 3, 6]);
        assert_eq!(decision.row_positions(&tape.spans)?.len(), 4);
        decision.check_capture_rows(&tape.spans, &[12, 13, 16, 19])?;
        let drifted: DecisionTape = serde_json::from_str(&sparse_plan_tape(Some(0), vec![0, 1, 2])?)?;
        assert!(drifted.check_capture_rows(&tape.spans, &[12, 13, 16, 19]).is_err());
        let outside: DecisionTape = serde_json::from_str(&sparse_plan_tape(Some(5), vec![0, 3, 6])?)?;
        assert!(outside.row_positions(&tape.spans).is_err());
        Ok(())
    }

    #[test]
    fn stage_row_positions_follow_observed_banks_and_prediction_boundaries() -> Result<()> {
        let span = |ids: &[u32], requested: &str, resolved: &str| {
            json!({
                "kind": EpisodeSpanKind::AssistantCollapsedSpan {turn_index:0, collapsed_index:0},
                "pen":"HarnessPen", "requested_bank":requested, "resolved_bank":resolved,
                "token_ids":ids, "text":"fixture"
            })
        };
        let tape: OperationalTape = serde_json::from_value(json!({
            "schema_version":2,"spans":[span(&[10,11],"Base","Base"),span(&[12],"Prefill:ToolObs","Base"),
                 span(&[13,14,15],"OrientTrunk","OrientTrunk"),span(&[16,17],"ModePlan:Read","ModePlan:Read"),
                 span(&[18,19],"ModePayload:Read","ModePayload:Read"),span(&[20,21],"Base","Base"),span(&[9],"ThinkingStance","Base")],
            "prefixes":[{"span":0,"parent":null},{"span":1,"parent":0}],
            "driver_replies":{}
        }))?;
        let mut decision: DecisionTape = serde_json::from_value(json!({
            "history":1,"history_sha256":"fixture","entry_prompt_sha256":"fixture","entry_prompt_turn":0,
            "turn":[6,2,3,4,5],"router":{"span":2,"token":0},
            "payload":{"span":4,"bytes":[0,2],"tokens":[0,2]},"result_fork":null,"sql":null,
            "capture_positions":{"router_background_count":2,"plan_start":0,"plan_offsets":[0,1],"payload_offsets":[0,1,2,3]},
            "driver_reply":null
        }))?;
        let labels = [14, 14, 15, 16, 17, 18, 19, 20, 21];
        decision.check_capture_rows(&tape.spans, &labels)?;
        let positions = decision.row_positions(&tape.spans)?;
        for (pos, last) in positions
            .into_iter()
            .zip([13, 14, 15, 15, 16, 17, 18, 19, 20])
        {
            let spans = tape.consumed_prefix(&decision, pos)?;
            assert_eq!(
                spans[0],
                CaptureBankSpan {
                    requested_bank: CartridgeBank::Base,
                    bank: CartridgeBank::Base,
                    token_ids: vec![10, 11]
                }
            );
            assert_eq!(spans[1].bank, CartridgeBank::Base);
            assert_eq!(spans[1].requested_bank, CartridgeBank::PrefillSegment(portia_core::PrefillSegmentKind::ToolObs));
            assert_eq!(spans[1].token_ids, [12]);
            assert_eq!(
                spans
                    .iter()
                    .flat_map(|s| s.token_ids.iter().copied())
                    .collect::<Vec<_>>(),
                [10,11,12,9].into_iter().chain(13..=last).collect::<Vec<_>>()
            );
            assert_eq!(
                spans.last().unwrap().bank,
                match last {
                    13..=15 => CartridgeBank::OrientTrunk,
                    16..=17 => CartridgeBank::ModePlan(portia_core::Mode::Read),
                    18..=19 => CartridgeBank::ModePayload(portia_core::Mode::Read),
                    20 => CartridgeBank::Base,
                    _ => unreachable!(),
                }
            );
        }
        decision.router.token = 2;
        decision.capture_positions.router_background_count = 0;
        decision.check_capture_rows(&tape.spans, &[16, 16, 17, 18, 19, 20, 21])?;
        let prediction = decision.row_positions(&tape.spans)?[0];
        let prefix = tape.consumed_prefix(&decision, prediction)?;
        assert_eq!(prefix.last().unwrap().requested_bank, CartridgeBank::OrientTrunk);
        assert_eq!(prefix.last().unwrap().token_ids, [13, 14, 15]);
        Ok(())
    }
}
