//! Exact fit identities for a single acquisition and measured layer.
use super::OperationalTape;
use crate::nursery_cmd::oracle_capture::harvester::evidence::OracleDecision;
use anyhow::{ensure, Context, Result};
use portia_compiler::lowering::CaptureBankSpan;
use portia_core::CartridgeBank;
use std::collections::HashMap;

#[derive(Default)]
struct Prefixes {
    edges: HashMap<(usize, CartridgeBank, CartridgeBank, u32), usize>,
}

impl Prefixes {
    // Zero identifies the empty history. Equal edges share an ID across all
    // reference branches and replay reports, independent of span boundaries.
    fn consume(
        &mut self,
        parent: usize,
        requested: CartridgeBank,
        resolved: CartridgeBank,
        token: u32,
    ) -> usize {
        let next = self.edges.len() + 1;
        *self
            .edges
            .entry((parent, requested, resolved, token))
            .or_insert(next)
    }
}

impl OperationalTape {
    pub(in crate::nursery_cmd::oracle_capture) fn fit_cursor_ids<'a>(
        &self,
        decisions: &[OracleDecision],
        imported: impl Iterator<Item = (usize, &'a [CaptureBankSpan])>,
        row_count: usize,
    ) -> Result<Vec<Option<usize>>> {
        let mut rows = vec![None; row_count];
        let mut record = |row, cursor| -> Result<()> {
            let slot: &mut Option<usize> =
                rows.get_mut(row).context("cursor outside captured rows")?;
            ensure!(
                slot.replace(cursor).is_none(),
                "multiple cursor origins for row {row}"
            );
            Ok(())
        };
        let mut prefixes = Prefixes::default();
        let mut history_ends = Vec::with_capacity(self.prefixes.len());
        for history in &self.prefixes {
            let mut cursor = match history.parent {
                Some(parent) => *history_ends
                    .get(parent)
                    .context("invalid fit cursor ancestry")?,
                None => 0,
            };
            let span = self
                .spans
                .get(history.span)
                .context("missing fit history span")?;
            for &id in &span.token_ids {
                cursor = prefixes.consume(cursor, span.requested_bank, span.resolved_bank, id);
            }
            history_ends.push(cursor);
        }
        for decision in decisions {
            let Some(tape) = &decision.tape else { continue };
            let positions = tape.row_positions(&self.spans)?;
            ensure!(
                positions.len() == decision.capture_row_count,
                "fit cursor and activation counts differ"
            );
            let mut cursor = *history_ends
                .get(tape.history)
                .context("missing fit history")?;
            for (turn, &index) in tape.turn.iter().enumerate() {
                let span = self.spans.get(index).context("missing fit turn span")?;
                let mut cursors = Vec::with_capacity(span.token_ids.len() + 1);
                cursors.push(cursor);
                for &id in &span.token_ids {
                    cursor = prefixes.consume(cursor, span.requested_bank, span.resolved_bank, id);
                    cursors.push(cursor);
                }
                for (offset, pos) in positions
                    .iter()
                    .enumerate()
                    .filter(|(_, pos)| pos.turn == turn)
                {
                    let row = decision
                        .router_row
                        .checked_add(offset)
                        .context("fit row overflow")?;
                    record(
                        row,
                        *cursors
                            .get(pos.consumed)
                            .context("fit cursor beyond turn span")?,
                    )?;
                }
            }
        }
        for (row, history) in imported {
            let mut cursor = 0;
            for span in history {
                for &id in &span.token_ids {
                    cursor = prefixes.consume(cursor, span.requested_bank, span.bank, id);
                }
            }
            record(row, cursor)?;
        }
        Ok(rows)
    }
}
