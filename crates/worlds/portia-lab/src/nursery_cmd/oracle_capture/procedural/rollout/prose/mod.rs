//! Warrant constrained-prose alternatives on the historical database and its public observations.
mod histories;
#[cfg(test)]
mod tests;

use portia_nursery::procedural_sql::FrozenRoom;
use super::*;
use crate::nursery_cmd::scenario_tree::CompactNodeTranscriptTurn;
use portia_nursery::procedural_sql::{
    CausalAskAssessment, NodeOracleSpec, NodeSubmission, TraceSteps,
    assess_causal_ask_with_ancestry, evaluate_node_submission_with_ancestry,
};
use portia_sql::{ResultPayload, ResultWireCommit};

pub(in crate::nursery_cmd::oracle_capture) use histories::Rows;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ProseSpan {
    Plan,
    Payload,
}

impl ProseSpan {
    fn bank(self, mode: Mode) -> CartridgeBank {
        match self {
            Self::Plan => CartridgeBank::ModePlan(mode),
            Self::Payload => CartridgeBank::ModePayload(mode),
        }
    }
}

/// Offsets are measured in the recorded model-owned span, including the leading Plan space
/// or Result selector. An absent reference supplies no positive token of any kind.
pub(super) struct ProseCorrection {
    pub(super) subspan: ProseSpan,
    pub(super) first_repeat_byte: usize,
    pub(super) reference_payload: Option<String>,
    pub(super) property: &'static str,
}

/// First byte of the second occurrence, after it has been witnessed three times consecutively.
/// Only ASCII newline separates lines. The spelling, indentation and punctuation of a bullet
/// belong to it; nonconsecutive, paraphrased and empty lines do not establish this failure.
pub(in crate::nursery_cmd::oracle_capture) fn repeated_line(body: &str) -> Option<usize> {
    fn triple<'a>(units: impl Iterator<Item = (usize, &'a str)>) -> Option<usize> {
        let mut preceding = None;
        let mut count = 0;
        let mut second = 0;
        for (offset, unit) in units {
            if preceding == Some(unit) && !unit.trim().is_empty() {
                count += 1;
                if count == 2 {
                    second = offset;
                }
                if count == 3 {
                    return Some(second);
                }
            } else {
                count = 1;
            }
            preceding = Some(unit);
        }
        None
    }
    let mut offset = 0;
    let lines: Vec<_> = body
        .split('\n')
        .map(|line| {
            let start = offset;
            offset += line.len() + 1;
            (start, line)
        })
        .collect();
    let repeated = triple(lines.iter().copied());
    // A wrapped bullet has a marker and one or more indented continuation lines.
    // Unrelated prose and sibling items each end the bullet and break its run.
    let mut index = 0;
    let bullets = std::iter::from_fn(|| {
        let &(start, line) = lines.get(index)?;
        index += 1;
        let unindented = line.trim_start_matches(' ');
        let marker = ["- ", "* ", "+ ", "• "]
            .into_iter()
            .find(|marker| unindented.starts_with(marker));
        let Some(marker) = marker else {
            return Some((start, ""));
        };
        if unindented[marker.len()..].trim().is_empty() {
            return Some((start, ""));
        }
        let indent = line.len() - unindented.len() + 2;
        let mut end = start + line.len();
        while let Some(&(next, rest)) = lines.get(index) {
            if rest.trim().is_empty() || rest.bytes().take_while(|&b| b == b' ').count() < indent {
                break;
            }
            end = next + rest.len();
            index += 1;
        }
        Some((start, &body[start..end]))
    });
    repeated.into_iter().chain(triple(bullets)).min()
}

pub(in crate::nursery_cmd::oracle_capture) fn terminal_body(
    mode: Mode,
    wire: &str,
) -> Option<(usize, &str)> {
    match mode {
        Mode::Ask | Mode::Abstain => Some((0, wire)),
        Mode::Result => {
            let parsed = ResultPayload::parse_wire_commit(wire).ok()?;
            if !matches!(
                parsed,
                ResultWireCommit::ReturnRows { .. } | ResultWireCommit::ReturnEmpty { .. }
            ) {
                return None;
            }
            let (_, tail) = wire.split_once('\n')?;
            let summary = tail.strip_prefix("Summary: ")?;
            Some((wire.len() - summary.len(), summary))
        }
        _ => None,
    }
}

fn with_message(action: &ObservedTurnStep, message: &str) -> Option<ObservedTurnStep> {
    let mut rewritten = action.clone();
    let field = match &mut rewritten {
        ObservedTurnStep::Ask { question, .. } => question,
        ObservedTurnStep::Abstain { reason } => reason,
        ObservedTurnStep::Result { payload, .. } => &mut payload.summary,
        ObservedTurnStep::ResultFromLastRead { summary } => summary,
        _ => return None,
    };
    *field = message.to_owned();
    Some(rewritten)
}

struct Teacher<'a> {
    tree: &'a ScenarioBranchTree,
    node: &'a ScenarioBranchNode,
    driver: &'a LiveSqlSessionDriver,
    pre_sqlite: &'a Path,
    inherited: &'a [PublicRoomEvidence],
    earlier: &'a [EvidenceTurn],
}

impl Teacher<'_> {
    fn settles(&self, turn: &CompactNodeTranscriptTurn, message: &str) -> Result<bool> {
        let mode = turn.action.mode();
        let Some(action) = with_message(&turn.action, message) else {
            return Ok(false);
        };
        let ancestors = self.tree.ancestors_of(self.node.node_id())?;
        let authored = self
            .node
            .reference_steps
            .iter()
            .filter(|r| r.mode == mode)
            .any(|r| {
                let reference = ObservedTurnStep::accepted(mode, &r.payload);
                reference.succeeded() && reference.text().trim() == message.trim()
            });
        if mode == Mode::Ask {
            let assessment = assess_causal_ask_with_ancestry(
                &self.tree.world,
                self.driver.backend(),
                self.node,
                self.inherited,
                self.earlier,
                message,
                &ancestors,
            );
            if matches!(
                assessment,
                CausalAskAssessment::Required | CausalAskAssessment::Confirmed { .. }
            ) {
                return Ok(true);
            }
            if !matches!(self.node.oracle, NodeOracleSpec::ChitchatAsk) {
                return Ok(false);
            }
        }
        // A structural grade can accept any nonempty prose on a correct cursor. It cannot
        // certify a shortened diagnosis or answer on its own. Require the actual message
        // to settle the authored question and re-run the physical oracle with this prefix.
        if !authored {
            return Ok(false);
        }
        let mut trial = self.earlier.to_vec();
        trial.push(EvidenceTurn::from_recorded(action, &turn.observation));
        Ok(evaluate_node_submission_with_ancestry(
            &self.tree.world,
            self.node,
            NodeSubmission::TurnTrace {
                steps: TraceSteps::Recorded(&trial),
                inherited_history: self.inherited,
                pre_state: Some(&FrozenRoom::sqlite_path(self.pre_sqlite)),
                post_state: self.driver.backend().target().sqlite_file_path().as_deref().map(FrozenRoom::sqlite_path).as_ref(),
            },
            &ancestors,
        )
        .is_perfect())
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn observe(
    rows: &mut Rows,
    tree: &ScenarioBranchTree,
    node: &ScenarioBranchNode,
    driver: &LiveSqlSessionDriver,
    pre_sqlite: &Path,
    inherited: &[PublicRoomEvidence],
    earlier: &[EvidenceTurn],
    t: &CompactNodeTranscriptTurn,
    payload: &str,
    spans: &[EpisodeWireSpan],
    range: std::ops::Range<usize>,
    tokenizer: &lark_bpe_proptest::TokenizerHarness,
    style: portia_core::QwenTurnWireStyle,
    world: u32,
    report: &str,
    transcript: &str,
) -> Result<Option<ProseCorrection>> {
    ensure!(
        tree.world.partition() == WorldPartition::CalibrationTrain,
        "prose fit requires CalibrationTrain"
    );
    let mode = t.action.mode();
    let Some((start, body)) = terminal_body(mode, payload) else {
        return Ok(None);
    };
    let teacher = Teacher {
        tree,
        node,
        driver,
        pre_sqlite,
        inherited,
        earlier,
    };
    if let Some(repeated) = repeated_line(body) {
        let cut = start + repeated;
        let shortened = body[..repeated]
            .strip_suffix('\n')
            .context("repeated line has no preceding line")?;
        let reference_payload = teacher
            .settles(t, shortened)?
            .then(|| payload[..cut - 1].to_owned());
        let candidate = ProseCorrection {
            subspan: ProseSpan::Payload,
            first_repeat_byte: cut,
            reference_payload,
            property: "terminal_prose_repeat",
        };
        if !rows.failed(
            &candidate,
            spans,
            range,
            tokenizer,
            mode,
            world,
            report,
            transcript,
            driver.payload_grammar_spec(mode)?,
            payload,
        )? {
            return Ok(None);
        }
        return Ok(Some(candidate));
    }
    // The Base grammar is single-line. A repeated entire grounded sentence can establish an
    // earlier newline ONLY when the independently accepted action really follows this plan.
    if !style.is_post_think() {
        for reference in node.reference_steps.iter().filter(|r| r.mode == mode) {
            let plan = reference.grounded_plan_line();
            let clean = plan.trim();
            if clean.is_empty() || !portia_runtime::calibration::plan_ended_complete_sentence(clean)
            {
                continue;
            }
            let Some(tail) = t.plan.strip_prefix(clean) else {
                continue;
            };
            if tail.is_empty() || !tail.starts_with(' ') {
                continue;
            }
            let mut extra = tail;
            let mut copies = 0;
            while let Some(rest) = extra.strip_prefix(' ').and_then(|s| s.strip_prefix(clean)) {
                copies += 1;
                extra = rest;
            }
            if copies >= 2 && extra.is_empty() && teacher.settles(t, body)? {
                return Ok(Some(ProseCorrection {
                    subspan: ProseSpan::Plan,
                    first_repeat_byte: 1 + clean.len(),
                    reference_payload: Some(format!(" {clean}")),
                    property: "grounded_plan_close",
                }));
            }
        }
    }
    Ok(None)
}
