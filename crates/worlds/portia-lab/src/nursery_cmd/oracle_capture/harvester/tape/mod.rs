//! Intern worker-acknowledged spans and their ordered prefixes once per physical world.
//! Source indices are private to one capture. Fold and decision identity live in OracleDecision.
use anyhow::{ensure, Context, Result};
use lark_bpe_proptest::TokenizerHarness;
use portia_core::Mode;
use portia_runtime::{CalibrationTurnCapture, EpisodeSpanKind, EpisodeWireSpan};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};

mod mode_label;
mod observation;
mod stage;
mod cursor;
mod native;
mod thinking;
pub(in crate::nursery_cmd::oracle_capture) use thinking::verify_display;
pub(in crate::nursery_cmd::oracle_capture) use native::NativeCursorSet;
pub(in crate::nursery_cmd) mod sql;
pub(in crate::nursery_cmd) use observation::ToolReceipt;

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::nursery_cmd) struct Cursor {
    span: usize,
    token: usize,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
pub(in crate::nursery_cmd) struct SpanRange {
    pub(in crate::nursery_cmd::oracle_capture) span: usize,
    pub(in crate::nursery_cmd::oracle_capture) bytes: [usize; 2],
    pub(in crate::nursery_cmd::oracle_capture) tokens: [usize; 2],
}

#[derive(Serialize, Deserialize)]
pub(in crate::nursery_cmd) struct DecisionTape {
    history: usize,
    history_sha256: String,
    entry_prompt_sha256: String,
    entry_prompt_turn: usize,
    pub(in crate::nursery_cmd::oracle_capture) turn: [usize; 5],
    router: Cursor,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mode_label_grammar: Option<mode_label::ModeLabelGrammar>,
    #[serde(skip)]
    lexical_close_start: Option<usize>,
    pub(in crate::nursery_cmd::oracle_capture) payload: SpanRange,
    result_fork: Option<Cursor>,
    sql: Option<sql::BoundSqlTape>,
    pub(in crate::nursery_cmd::oracle_capture) capture_positions: CapturePositions,
    pub(super) driver_reply: Option<RecordedDriverReply>,
}

/// An accepted terminal action ends the task. Incomplete tapes can also have no tool reply.
#[derive(Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub(super) enum RecordedDriverReply {
    Tool(observation::ToolOutcome),
    Completed { terminal: AcceptedTerminal },
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum AcceptedTerminal {
    Result { payload_sha256: String },
    Abstain { payload_sha256: String },
}

impl AcceptedTerminal {
    pub(super) fn from_driver(obs: &portia_sql::DriverObservation) -> Result<Self> {
        ensure!(
            obs.ok && !obs.is_chat_continuation,
            "expected an accepted terminal SQL action"
        );
        let body = obs
            .message
            .as_deref()
            .context("terminal receipt lacks its accepted payload")?;
        let payload_sha256 = format!("{:x}", Sha256::digest(body.trim().as_bytes()));
        match obs.mode {
            Mode::Result if obs.resolved_result.is_some() => Ok(Self::Result { payload_sha256 }),
            Mode::Abstain => Ok(Self::Abstain { payload_sha256 }),
            _ => anyhow::bail!("driver did not settle a terminal result"),
        }
    }

    fn verify(&self, mode: Mode, body: &str) -> Result<()> {
        let digest = format!("{:x}", Sha256::digest(body.trim().as_bytes()));
        ensure!(
            matches!((self,mode),(Self::Result{payload_sha256},Mode::Result) | (Self::Abstain{payload_sha256},Mode::Abstain) if *payload_sha256==digest),
            "terminal driver receipt differs from the measured mode or payload"
        );
        Ok(())
    }
}

/// Consecutive activation rows after the router, in harvester insertion order. Router
/// background states follow their labeled token; plan and payload states precede it.
#[derive(Serialize, Deserialize)]
pub(in crate::nursery_cmd::oracle_capture) struct CapturePositions {
    pub(in crate::nursery_cmd::oracle_capture) router_background_count: usize,
    pub(in crate::nursery_cmd::oracle_capture) plan_start: Option<usize>,
    /// Captured plan rows as offsets from `plan_start`; interior negatives are subsampled.
    pub(in crate::nursery_cmd::oracle_capture) plan_offsets: Vec<usize>,
    // Relative to the start of the body, continuing into the fifth span on a split close.
    pub(in crate::nursery_cmd::oracle_capture) payload_offsets: Vec<usize>,
}

#[derive(Serialize, Deserialize)]
struct Prefix {
    parent: Option<usize>,
    span: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    observation: Option<ToolReceipt>,
    #[serde(skip)]
    digest: [u8; 32],
}

#[derive(Serialize, Deserialize)]
pub struct OperationalTape {
    schema_version: u8,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    requires_environment_socket: bool,
    pub(in crate::nursery_cmd::oracle_capture) spans: Vec<EpisodeWireSpan>,
    prefixes: Vec<Prefix>,
    driver_replies: BTreeMap<String, String>,
    #[serde(skip)]
    span_ids: HashMap<Vec<u8>, usize>,
    #[serde(skip)]
    prefix_ids: HashMap<(Option<usize>, usize), Vec<usize>>,
    #[serde(skip)]
    span_digests: Vec<[u8; 32]>,
    #[serde(skip)]
    tool_closer_ends: Vec<Option<usize>>,
}

impl Default for OperationalTape {
    fn default() -> Self {
        Self {
            schema_version: 2,
            requires_environment_socket: true,
            spans: Vec::new(),
            prefixes: Vec::new(),
            driver_replies: BTreeMap::new(),
            span_ids: HashMap::new(),
            prefix_ids: HashMap::new(),
            span_digests: Vec::new(),
            tool_closer_ends: Vec::new(),
        }
    }
}

pub(in crate::nursery_cmd) type HistoryObservations = BTreeMap<usize, ToolReceipt>;

fn span_digest(span: &EpisodeWireSpan) -> Result<[u8; 32]> {
    let mut canonical = serde_json::to_value(span)?;
    canonical.sort_all_objects();
    Ok(Sha256::digest(serde_json::to_vec(&canonical)?).into())
}

fn history_digest(trajectory: &str, reference_step: usize, prefix: [u8; 32]) -> String {
    format!("{:x}", Sha256::new().chain_update(b"portia-operational-history-v1\0")
        .chain_update(trajectory.as_bytes()).chain_update((reference_step as u64).to_le_bytes())
        .chain_update(prefix).finalize())
}

impl OperationalTape {
    fn intern_span(&mut self, span: &EpisodeWireSpan) -> Result<usize> {
        let mut span = span.clone();
        span.captured_layers.clear();
        span.captured_sites.clear();
        let key = serde_json::to_vec(&span)?;
        if let Some(index) = self.span_ids.get(&key) {
            return Ok(*index);
        }
        self.span_digests.push(span_digest(&span)?);
        let index = self.spans.len();
        self.spans.push(span);
        self.span_ids.insert(key, index);
        Ok(index)
    }

    pub(in crate::nursery_cmd) fn record(
        &mut self,
        capture: &CalibrationTurnCapture,
        result_fork_offset: Option<usize>,
        plan_offsets: &[usize],
        source: super::evidence::TeacherDecision<'_>,
        tokenizer: &TokenizerHarness,
    ) -> Result<DecisionTape> {
        let super::evidence::TeacherDecision { observations, bindings, warranted, trajectory,
            reference_step, legal_modes, .. } = source;
        let mut history = None;
        let mut entry_prompt = Sha256::new();
        let mut actor_turns = 0;
        let mut saw_prompt = false;
        for span in &capture.history_spans {
            match span.kind {
                EpisodeSpanKind::UserPromptSegment { turn_index, .. }
                    if turn_index == trajectory.entry_prompt_turn =>
                {
                    entry_prompt.update(span.text.as_bytes());
                    saw_prompt = true;
                }
                EpisodeSpanKind::AssistantCollapsedSpan {
                    collapsed_index: 0, ..
                } => {
                    ensure!(span.requested_bank == portia_core::CartridgeBank::Base
                        && span.text == portia_core::relay::SETTLED_TURN_OPEN_MODE_FRAMING,
                        "history contains an unsettled assistant opener");
                    actor_turns += 1;
                }
                _ => {}
            }
            let receipt = if let EpisodeSpanKind::ToolObservation { turn_index, .. } = span.kind {
                let receipt = observations
                    .get(&turn_index)
                    .context("worker tool span lacks a physical driver receipt")?;
                ensure!(
                    receipt.matches_wire(&span.text),
                    "worker tool span differs from the physical driver reply"
                );
                Some(receipt)
            } else {
                None
            };
            let span = self.intern_span(span)?;
            let key = (history, span);
            let variants = self.prefix_ids.entry(key).or_default();
            history = Some(
                if let Some(id) = variants
                    .iter()
                    .find(|&&i| self.prefixes[i].observation.as_ref() == receipt)
                {
                    *id
                } else {
                    let id = self.prefixes.len();
                    let parent = history.map_or([0; 32], |i| self.prefixes[i].digest);
                    let digest = Sha256::new()
                        .chain_update(parent)
                        .chain_update(self.span_digests[span])
                        .finalize()
                        .into();
                    self.prefixes.push(Prefix {
                        digest,
                        parent: history,
                        span,
                        observation: receipt.cloned(),
                    });
                    variants.push(id);
                    id
                },
            );
        }
        let history = history.context("operational turn has no worker history")?;
        ensure!(
            saw_prompt
                && format!("{:x}", entry_prompt.finalize()) == trajectory.entry_prompt_sha256,
            "worker prefix does not contain the original framed task prompt"
        );
        ensure!(
            actor_turns == trajectory.entry_prompt_turn + reference_step,
            "worker history has {actor_turns} previous turns at entry {} step {reference_step}",
            trajectory.entry_prompt_turn
        );
        let history_sha256 = history_digest(&trajectory.trajectory_id, reference_step, self.prefixes[history].digest);
        let mut turn = [0; 5];
        for (dst, span) in turn.iter_mut().zip(&capture.spans) {
            *dst = self.intern_span(span)?;
        }
        let router = 1;
        let token = capture.spans[router]
            .token_ids
            .len()
            .checked_sub(capture.router_background.len() + 1)
            .context("router has no observed decision token")?;
        let payload = SpanRange {
            span: turn[3],
            bytes: [capture.payload_bytes.start, capture.payload_bytes.end],
            tokens: [capture.payload_tokens.start, capture.payload_tokens.end],
        };
        let body = capture.spans[3]
            .text
            .get(capture.payload_bytes.clone())
            .context("invalid recorded payload byte range")?;
        let mode_label_grammar = mode_label::ModeLabelGrammar::measure(
            legal_modes, capture.oracle_mode, &history_sha256,
            capture.history_spans.iter().chain(&capture.spans[..router]),
            [&capture.spans[router], &capture.spans[2]], token, tokenizer,
        )?;
        Ok(DecisionTape {
            mode_label_grammar: Some(mode_label_grammar),
            lexical_close_start: match &capture.post_think {
                Some(trace) => thinking::lexical_close_cursor(trace, tokenizer)?,
                None => None,
            },
            history,
            history_sha256,
            entry_prompt_turn: trajectory.entry_prompt_turn,
            entry_prompt_sha256: trajectory.entry_prompt_sha256.clone(),
            turn,
            router: Cursor {
                span: turn[router],
                token,
            },
            payload,
            result_fork: result_fork_offset.map(|offset| Cursor {
                span: payload.span, token: payload.tokens[0] + offset,
            }),
            driver_reply: None,
            capture_positions: CapturePositions {
                router_background_count: if warranted {
                    capture.router_background.len()
                } else {
                    0
                },
                plan_start: capture
                    .plan_token_start
                    .filter(|_| warranted && !plan_offsets.is_empty()),
                plan_offsets: if warranted { plan_offsets.to_vec() } else { Vec::new() },
                payload_offsets: if warranted {
                    capture.payload_rows.iter().map(|p| p.position).collect()
                } else {
                    Vec::new()
                },
            },
            sql: bindings
                .map(|s| s.locate(body, payload.bytes[0]))
                .transpose()?,
        })
    }

    pub(super) fn record_reply(
        &mut self,
        tape: &mut DecisionTape,
        receipt: &ToolReceipt,
        wire: &str,
    ) {
        self.driver_replies
            .entry(receipt.outcome.wire_sha256.clone())
            .or_insert_with(|| wire.to_owned());
        tape.driver_reply = Some(RecordedDriverReply::Tool(receipt.outcome.clone()));
    }

    /// Each shard owns an independent physical tree. Keep deterministic clean indices in canonical tree order.
    pub(in crate::nursery_cmd) fn append(
        &mut self,
        mut shard: Self,
        decisions: &mut [super::evidence::OracleDecision],
    ) {
        let spans = self.spans.len();
        let prefixes = self.prefixes.len();
        if !shard.prefixes.is_empty() {
            self.requires_environment_socket = shard.requires_environment_socket
                || (prefixes > 0 && self.requires_environment_socket);
        }
        for prefix in &mut shard.prefixes {
            prefix.span += spans;
            prefix.parent = prefix.parent.map(|id| id + prefixes);
        }
        for decision in decisions {
            if let Some(t) = &mut decision.tape {
                t.history += prefixes;
                for i in &mut t.turn {
                    *i += spans;
                }
                t.router.span += spans;
                t.payload.span += spans;
                if let Some(c) = &mut t.result_fork {
                    c.span += spans;
                }
            }
        }
        // Interning maps and digest caches belong to the recording worker. Finished
        // shards, including restored shards, only contribute immutable arena entries.
        // Final verification uses their original bytes and token IDs.
        self.driver_replies.extend(shard.driver_replies);
        self.spans.extend(shard.spans);
        self.prefixes.extend(shard.prefixes);
    }

    /// Reassemble independently measured rooms in canonical order, interning their
    /// original prefixes exactly as a single recorder would within this tree.
    pub(super) fn append_within_tree(
        &mut self,
        shard: Self,
        decisions: &mut [super::evidence::OracleDecision],
    ) -> Result<()> {
        let spans: Vec<_> = shard.spans.iter().map(|span| self.intern_span(span)).collect::<Result<_>>()?;
        let mut prefixes = Vec::<usize>::with_capacity(shard.prefixes.len());
        if !shard.prefixes.is_empty() {
            self.requires_environment_socket = shard.requires_environment_socket
                || (!self.prefixes.is_empty() && self.requires_environment_socket);
        }
        for prefix in shard.prefixes {
            let parent = prefix.parent.map(|id| prefixes[id]);
            let span = spans[prefix.span];
            let variants = self.prefix_ids.entry((parent, span)).or_default();
            let id = variants.iter().find(|&&id| self.prefixes[id].observation == prefix.observation)
                .copied().unwrap_or_else(|| {
                    let id = self.prefixes.len();
                    self.prefixes.push(Prefix { parent, span, ..prefix });
                    variants.push(id);
                    id
                });
            prefixes.push(id);
        }
        for decision in decisions {
            if let Some(t) = &mut decision.tape {
                t.history = prefixes[t.history];
                t.turn = t.turn.map(|id| spans[id]);
                t.router.span = spans[t.router.span];
                t.payload.span = spans[t.payload.span];
                if let Some(cursor) = &mut t.result_fork {
                    cursor.span = spans[cursor.span];
                }
            }
        }
        self.driver_replies.extend(shard.driver_replies);
        Ok(())
    }

    /// A single BPE carrying the complete mode and newline is consumed on ModePlan.
    /// Keep the empty OrientTrunk slot in the settled history to preserve its five roles.
    fn empty_settled_orientations(&self, tokenizer: &TokenizerHarness) -> Result<std::collections::HashSet<usize>> {
        use portia_core::{CartridgeBank, PenOwner};
        let mut verified = std::collections::HashSet::new();
        if self.spans.iter().all(|s| !s.token_ids.is_empty()) {
            return Ok(verified);
        }
        let trie = tokenizer.tok_env().tok_trie();
        for prefix in &self.prefixes {
            let Some(header) = prefix.parent.and_then(|i| self.prefixes.get(i)) else { continue };
            let span = self.spans.get(header.span).context("missing history span")?;
            if !span.token_ids.is_empty() {
                continue;
            }
            let opener = header.parent.and_then(|i| self.prefixes.get(i))
                .and_then(|p| self.spans.get(p.span)).context("missing settled opener")?;
            let plan = self.spans.get(prefix.span).context("missing settled plan")?;
            let EpisodeSpanKind::AssistantCollapsedSpan { turn_index, collapsed_index: 1 } = span.kind else {
                anyhow::bail!("empty history span outside settled orientation");
            };
            let collapsed = |collapsed_index| EpisodeSpanKind::AssistantCollapsedSpan { turn_index, collapsed_index };
            let mode = plan.inferred_mode.context("missing mode on settled plan")?;
            let expected_label = format!(" {}]\n", mode.as_str());
            let first = plan.token_ids.first().copied().context("missing plan label BPE")?;
            ensure!(
                span.text.is_empty()
                    && span.pen == PenOwner::RouterPen
                    && span.requested_bank == CartridgeBank::OrientTrunk
                    && matches!(span.resolved_bank, CartridgeBank::OrientTrunk | CartridgeBank::Base)
                    && span.producer_bank == Some(span.resolved_bank)
                    && span.inferred_mode.is_none()
                    && !span.thinking_budget_forced
                    && opener.kind == collapsed(0)
                    && opener.requested_bank == CartridgeBank::Base
                    && opener.pen == PenOwner::HarnessPen
                    && opener.text == portia_core::relay::SETTLED_TURN_OPEN_MODE_FRAMING
                    && plan.kind == collapsed(2)
                    && plan.requested_bank == CartridgeBank::ModePlan(mode)
                    && plan.pen == PenOwner::PayloadPen
                    && (first as usize) < trie.vocab_size()
                    && trie.decode(&[first]) == expected_label.as_bytes(),
                "empty settled orientation lacks its single mode-and-newline token"
            );
            verified.insert(header.span);
        }
        Ok(verified)
    }

    /// Verify every span against the mounted checkpoint vocabulary and project byte evidence onto
    /// its actual BPE partition. Canonical retokenization would lose alternative valid partitions.
    pub fn verify(
        &mut self,
        decisions: &mut [super::evidence::OracleDecision],
        tokenizer: &TokenizerHarness,
        row_tokens: &[u32],
    ) -> Result<()> {
        let trie = tokenizer.tok_env().tok_trie();
        let close = tokenizer.tokenize_str("</think>");
        let native_close = match close.as_slice() {
            [id] => Some(*id),
            _ => None,
        };
        let empty_headers = self.empty_settled_orientations(tokenizer)?;
        let mut offsets = Vec::with_capacity(self.spans.len());
        let mut widths = vec![None; trie.vocab_size()];
        self.span_digests.clear();
        self.tool_closer_ends.clear();
        for (index, span) in self.spans.iter().enumerate() {
            ensure!(
                (!span.token_ids.is_empty() || empty_headers.contains(&index))
                    && span
                        .token_ids
                        .iter()
                        .all(|&id| (id as usize) < trie.vocab_size()),
                "invalid checkpoint token in operational span {index}"
            );
            let mut ends = vec![0];
            let mut byte_count = 0;
            for &id in &span.token_ids {
                byte_count += *widths[id as usize].get_or_insert_with(|| trie.decode(&[id]).len());
                ends.push(byte_count);
            }
            let bytes = trie.decode(&span.token_ids);
            let collapsed_thinking = span.requested_bank == portia_core::CartridgeBank::ThinkingStance
                && matches!(span.kind, EpisodeSpanKind::AssistantCollapsedSpan {collapsed_index: 0, ..});
            let raw_harness_thought = span.pen == portia_core::PenOwner::HarnessPen && matches!(span.kind,
                EpisodeSpanKind::AssistantRelaySpan {phase: portia_core::relay::RelayPhase::ThinkingBody, ..});
            if span.thinking_budget_forced || raw_harness_thought {
                let raw_close = raw_harness_thought && span.requested_bank == portia_core::CartridgeBank::ThinkingStance
                    && span.producer_bank.is_none() && span.token_ids == close;
                ensure!((collapsed_thinking || raw_close) && close.len() == 1
                    && span.thinking_budget_forced && span.token_ids.last() == close.first(), "invalid budget-close marker on span {index}");
            }
            if collapsed_thinking {
                let atomic = close.len() == 1 && span.token_ids.last() == close.first();
                verify_display(&mut Vec::new(), &bytes, &span.text, atomic)
                    .with_context(|| format!("collapsed Post display at span {index}"))?;
            } else {
                ensure!(bytes == span.text.as_bytes(), "worker BPE does not decode to operational span {index}");
            }
            // Preserve the exact consumed prefix through the tool turn delimiter. The
            // following newline is the separate ToolObs boundary that may write the slot.
            let marker = span.text.strip_suffix('\n').filter(|text| text.ends_with("<|im_end|>"))
                .and_then(|text| ends.binary_search(&text.len()).ok());
            self.tool_closer_ends.push(marker);
            offsets.push(ends);
            self.span_digests.push(span_digest(span)?);
        }
        for i in 0..self.prefixes.len() {
            let (earlier, current) = self.prefixes.split_at_mut(i);
            let prefix = &mut current[0];
            let parent = match prefix.parent {
                Some(index) => earlier.get(index).context("invalid captured history ancestry")?.digest,
                None => [0; 32],
            };
            let span = self.span_digests.get(prefix.span).context("missing captured history span")?;
            prefix.digest = Sha256::new().chain_update(parent).chain_update(span).finalize().into();
            if let Some(obs) = &mut prefix.observation {
                obs.outcome.verify_wire(&self.spans[prefix.span].text)?;
                obs.locate(&offsets[prefix.span])?;
            }
        }
        for d in decisions {
            if let Some(t) = &mut d.tape {
                if let Some(RecordedDriverReply::Tool(reply)) = &t.driver_reply {
                    let wire = self
                        .driver_replies
                        .get(&reply.wire_sha256)
                        .context("outgoing driver receipt is missing")?;
                    reply.verify_wire(wire)?;
                }
                if let Some(trace) = &d.post_think {
                    let span = self.spans.get(t.turn[0]).context("missing Post thinking span")?;
                    thinking::verify_close_provenance(trace, span, native_close)?;
                    if let Some(emission) = &trace.model_emission {
                        let [lo, hi] = emission
                            .span_tokens
                            .context("model emission lacks worker positions")?;
                        let prefix = portia_core::relay::POST_THINK_TURN_OPEN_PREFILL;
                        ensure!(offsets[t.turn[0]].get(lo) == Some(&prefix.len()) && span.text.starts_with(prefix)
                            && span.token_ids.get(lo..hi) == Some(emission.token_ids.as_slice()),
                            "model emission is not the exact sampled data following the worker prefill");
                        let included = close.len() == 1 && emission.token_ids.last() == close.first();
                        verify_display(&mut Vec::new(), &trie.decode(&emission.token_ids), &emission.text, included)?;
                    }
                    t.lexical_close_start = thinking::lexical_close_cursor(trace, tokenizer)?;
                }
                let head = self.prefixes.get(t.history).context("unknown captured history head")?;
                ensure!(history_digest(&d.trajectory_id, d.reference_step, head.digest) == t.history_sha256,
                    "ModeLabel decision belongs to a different tape history");
                let mut history = Vec::new();
                let mut next = Some(t.history);
                while let Some(i) = next {
                    let prefix = self.prefixes.get(i).context("unknown captured history prefix")?;
                    ensure!(prefix.parent.is_none_or(|p| p < i), "invalid captured history ancestry");
                    history.push(self.spans.get(prefix.span).context("missing captured history span")?);
                    next = prefix.parent;
                }
                use portia_core::CartridgeBank::{Base, ModePayload, ModePlan, OrientTrunk, ThinkingStance};
                for (index, (id, bank)) in t.turn.iter().zip([
                    ThinkingStance, OrientTrunk, ModePlan(d.expected_mode), ModePayload(d.expected_mode), Base,
                ]).enumerate() {
                    let span = self.spans.get(*id).context("missing active turn span")?;
                    ensure!(!span.token_ids.is_empty() && span.requested_bank == bank && matches!(span.kind,
                        EpisodeSpanKind::AssistantCollapsedSpan { collapsed_index, .. } if collapsed_index == index),
                        "unexpected bank or span index on active turn at {index}");
                }
                let router = 1;
                ensure!(t.router.span == t.turn[router] && t.payload.span == t.turn[3],
                    "router or payload cursor belongs to a different span");
                let prefix = history.into_iter().rev().chain(t.turn[..router].iter().map(|&i| &self.spans[i]));
                t.mode_label_grammar.as_ref().context("decision lacks its pre-action ModeLabel grammar")?
                    .verify(d.expected_mode, &t.history_sha256, prefix,
                        [&self.spans[t.router.span], &self.spans[t.turn[2]]], t.router.token, tokenizer)?;
                if let Some(choice)=&d.completed_choice{t.mode_label_grammar.as_ref().context("missing observed choice grammar")?.verify_observed(choice,tokenizer)?;}
                t.check_capture_rows(
                    &self.spans,
                    &row_tokens[d.router_row..d.router_row + d.capture_row_count],
                )?;
                let off = &offsets[t.payload.span];
                ensure!(
                    t.payload.tokens[0] < t.payload.tokens[1]
                        && t.payload
                            .tokens
                            .iter()
                            .zip(t.payload.bytes)
                            .all(|(&i, b)| off.get(i) == Some(&b)),
                    "payload token range differs from measured payload bytes on row {}",
                    d.router_row
                );
                let span = &self.spans[t.payload.span];
                let body = span
                    .text
                    .get(t.payload.bytes[0]..t.payload.bytes[1])
                    .context("invalid payload byte range")?;
                if let Some(RecordedDriverReply::Completed { terminal }) = &t.driver_reply {
                    terminal.verify(d.expected_mode, body)?;
                }
                t.verify_result_selector(d.expected_mode, body, off)?;
                ensure!(d.result_selector.is_some() == (d.warranted && t.result_fork.is_some()),
                    "warranted Result selector lacks a captured activation row");
                if let (Some(fork), Some(selector)) = (&t.result_fork, &d.result_selector) {
                    let offset = fork.token - t.payload.tokens[0];
                    let saved = t.capture_positions.payload_offsets.binary_search(&offset)
                        .ok().context("Result selector is absent from the sparse capture")?;
                    let row = d.router_row + d.capture_row_count - t.capture_positions.payload_offsets.len() + saved;
                    ensure!(row == selector.result_payload_row && row_tokens[row] == selector.target_token_id
                        && span.token_ids[t.payload.tokens[0]..fork.token] == selector.return_prefix_token_ids,
                        "Result selector witness disagrees with activation rows or physical prefix");
                }
                if let Some(sql) = &mut t.sql {
                    sql.project(off)?;
                }
            }
        }
        Ok(())
    }
}

impl DecisionTape {
    pub(super) fn result_fork_offset(capture: &CalibrationTurnCapture, tokenizer: &TokenizerHarness) -> Result<Option<usize>> {
        if capture.oracle_mode != Mode::Result { return Ok(None) }
        let span = &capture.spans[3];
        let body = span.text.get(capture.payload_bytes.clone()).context("invalid Result body bytes")?;
        let Some(byte) = portia_sql::ResultPayload::selector_byte(body) else { return Ok(None) };
        let ids = span.token_ids.get(capture.payload_tokens.clone()).context("invalid Result body tokens")?;
        let trie = tokenizer.tok_env().tok_trie();
        ensure!(ids.iter().all(|&id| (id as usize) < trie.vocab_size()) &&
            trie.decode(ids) == body.as_bytes(), "Result worker tokens differ from its payload bytes");
        let mut total = 0;
        let mut offsets = vec![total];
        for &id in ids {
            total += trie.decode(&[id]).len();
            offsets.push(total);
        }
        Ok(Some(Self::project_byte(&offsets, byte)?))
    }

    fn project_byte(offsets: &[usize], byte: usize) -> Result<usize> {
        ensure!(offsets.first() == Some(&0) && offsets.last().is_some_and(|&end| byte < end),
            "Result selector byte outside token partition");
        Ok(offsets.partition_point(|&end| end <= byte) - 1)
    }

    fn verify_result_selector(&self, mode: Mode, body: &str, offsets: &[usize]) -> Result<()> {
        let expected = (mode == Mode::Result).then(|| portia_sql::ResultPayload::selector_byte(body)).flatten()
            .map(|byte| Self::project_byte(offsets, self.payload.bytes[0] + byte)
                .map(|token| Cursor { span: self.payload.span, token })).transpose()?;
        ensure!(self.result_fork == expected, "saved Result selector differs from the worker token partition");
        Ok(())
    }

    fn check_capture_rows(&self, spans: &[EpisodeWireSpan], rows: &[u32]) -> Result<()> {
        let positions=self.row_positions(spans)?;
        ensure!(positions.len()==rows.len(), "activation row labels have the wrong count");
        for (pos, id) in positions.into_iter().zip(rows) {
            let span=spans.get(self.turn[pos.turn]).context("missing stage receiver span")?;
            ensure!(span.token_ids.get(pos.label) == Some(id), "activation row label differs from the worker-consumed token ID");
        }
        Ok(())
    }
}

#[cfg(test)]
mod shard_metadata_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn terminal_supervision_requires_the_live_action_and_its_recorded_body() -> Result<()> {
        let observation = portia_sql::DriverObservation::ok_terminal(
            "terminal",
            Mode::Abstain,
            0,
            BTreeMap::new(),
            Some("insufficient rows".into()),
            Default::default(),
        );
        let receipt = AcceptedTerminal::from_driver(&observation)?;
        receipt.verify(Mode::Abstain, "insufficient rows")?;
        assert!(receipt.verify(Mode::Abstain, "sufficient rows").is_err());
        assert!(receipt.verify(Mode::Result, "insufficient rows").is_err());
        let mut unresolved_result = observation;
        unresolved_result.mode = Mode::Result;
        assert!(AcceptedTerminal::from_driver(&unresolved_result).is_err());
        Ok(())
    }

    #[test]
    fn restored_selector_must_still_cover_the_original_branch_byte() -> Result<()> {
        let recorded = json!({
            "history": 0, "history_sha256": "h", "entry_prompt_sha256": "p",
            "entry_prompt_turn": 0, "turn": [0, 1, 2, 3, 4], "router": {"span": 1, "token": 1},
            "payload": {"span": 3, "bytes": [0, 11], "tokens": [0, 2]},
            "result_fork": {"span": 3, "token": 1}, "sql": null,
            "capture_positions": {"router_background_count": 1, "plan_start": null, "plan_offsets": [], "payload_offsets": [1]},
            "driver_reply": null
        });
        let mut restored: DecisionTape = serde_json::from_value(recorded.clone())?;
        assert_eq!(serde_json::to_value(&restored)?, recorded);
        restored.verify_result_selector(Mode::Result, "RETURN rows", &[0, 6, 11])?;
        restored.result_fork.as_mut().unwrap().token = 0;
        assert!(restored.verify_result_selector(Mode::Result, "RETURN rows", &[0, 6, 11]).is_err());
        Ok(())
    }

    #[test]
    fn empty_settled_orientation_requires_the_whole_mode_and_newline_in_one_plan_bpe() -> Result<()> {
        let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[b" Read]\n".to_vec()], b"<eos>")?;
        let policy = portia_core::relay::BankResolutionPolicy::AllRequestedMounted;
        let mut spans = portia_runtime::emit_settled_replay_spans_for_turn(2, Mode::Read, "Check.", "SELECT 1;", &policy);
        let label = std::mem::take(&mut spans[1].text);
        spans[2].text.insert_str(0, &label);
        let mut active = portia_runtime::emit_active_replay_spans_for_turn(2, Mode::Read, ".", "Check.", "SELECT 1;", &policy);
        active[1].text = portia_core::relay::POST_THINK_MODE_OPEN_FRAMING.into();
        active[2].text.clone_from(&spans[2].text);
        for span in &mut active {
            span.token_ids = tokenizer.tokenize_str(&span.text);
        }
        let cursor = active[1].token_ids.len() - 1;
        mode_label::ModeLabelGrammar::measure(
            &portia_core::LegalModeSet::new([Mode::Read]), Mode::Read, "history",
            [&active[0]], [&active[1], &active[2]], cursor, &tokenizer,
        )?;
        let mut tape = OperationalTape::default();
        for (i, mut span) in spans.into_iter().enumerate() {
            span.token_ids = tokenizer.tokenize_str(&span.text);
            let span = tape.intern_span(&span)?;
            tape.prefixes.push(Prefix { parent: i.checked_sub(1), span, observation: None, digest: [0; 32] });
        }
        tape.verify(&mut [], &tokenizer, &[])?;
        let plan = &mut tape.spans[2];
        let prefix = tokenizer.tokenize_str(" Read]");
        plan.token_ids.splice(..1, prefix.into_iter().chain(tokenizer.tokenize_str("\n")));
        assert!(tape.verify(&mut [], &tokenizer, &[]).is_err());
        Ok(())
    }

    #[test]
    fn recovered_observation_arena_retains_wire_and_typed_receipt() -> Result<()> {
        let wire = portia_core::ObservationWireChunk::from_tool_response_text(
            Mode::Write, "UPDATE 2 (APPLIED)",
        );
        let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>")?;
        let hash = format!("{:x}", Sha256::digest(wire.as_str().as_bytes()));
        let public = json!({
            "schema_version": 2, "spans": [{
                "kind": (EpisodeSpanKind::ToolObservation {
                    turn_index: 0, event_id: "write-0".into(), route: portia_core::RouteTag::ToDatabase,
                }),
                "pen": "HarnessPen", "requested_bank": "Prefill:ToolObs", "resolved_bank": "Base",
                "text": wire.as_str(), "token_ids": tokenizer.tokenize_str(wire.as_str())
            }], "prefixes": [{
                "parent": null, "span": 0, "observation": {
                    "kind": "write", "rows_affected": 2, "visible_rows": 0,
                    "complete": true, "operation": "UPDATE", "read_completeness": null,
                    "wire_sha256": hash, "ddl": []
                }
            }], "driver_replies": {hash.as_str(): wire.as_str()}
        });
        let restored: OperationalTape = serde_json::from_value(public.clone())?;
        let mut merged = OperationalTape::default();
        merged.append(restored, &mut []);
        merged.verify(&mut [], &tokenizer, &[])?;
        assert_eq!(serde_json::to_value(&merged)?, public);
        Ok(())
    }
}
