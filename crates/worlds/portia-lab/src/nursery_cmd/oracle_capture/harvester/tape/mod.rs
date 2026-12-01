//! Intern worker-acknowledged spans and their ordered prefixes once per physical world.
//! Source indices are private to one capture. Fold and decision identity live in OracleDecision.
use anyhow::{ensure, Context, Result};
use lark_bpe_proptest::TokenizerHarness;
use portia_core::Mode;
use portia_runtime::{CalibrationTurnCapture, EpisodeSpanKind, EpisodeWireSpan};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};

mod observation;
pub(in crate::nursery_cmd) mod sql;
pub(in crate::nursery_cmd) use observation::ToolReceipt;

#[derive(Clone, Copy, Serialize, Deserialize)]
pub(in crate::nursery_cmd) struct Cursor {
    span: usize,
    token: usize,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
pub(in crate::nursery_cmd) struct SpanRange {
    span: usize,
    bytes: [usize; 2],
    tokens: [usize; 2],
}

#[derive(Serialize, Deserialize)]
pub(in crate::nursery_cmd) struct DecisionTape {
    history: usize,
    history_sha256: String,
    entry_prompt_sha256: String,
    entry_prompt_turn: usize,
    turn: [usize; 4],
    router: Cursor,
    payload: SpanRange,
    result_fork: Option<Cursor>,
    // Needed until verification maps the original worker byte to its BPE cursor.
    // Finalized public tapes expose only result_fork.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    result_selector_byte: Option<usize>,
    sql: Option<sql::BoundSqlTape>,
    capture_positions: CapturePositions,
    pub(super) driver_reply: Option<observation::ToolOutcome>,
}

/// Consecutive activation rows after the router, in harvester insertion order. Router
/// background states follow their labeled token; plan and payload states precede it.
#[derive(Serialize, Deserialize)]
struct CapturePositions {
    router_background_count: usize,
    plan_tokens: Option<[usize; 2]>,
    // Relative to the start of the body, continuing into the fourth span on a split close.
    payload_offsets: Vec<usize>,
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
pub(in crate::nursery_cmd) struct OperationalTape {
    schema_version: u8,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    requires_environment_socket: bool,
    spans: Vec<EpisodeWireSpan>,
    prefixes: Vec<Prefix>,
    driver_replies: BTreeMap<String, String>,
    #[serde(skip)]
    span_ids: HashMap<Vec<u8>, usize>,
    #[serde(skip)]
    prefix_ids: HashMap<(Option<usize>, usize), Vec<usize>>,
    #[serde(skip)]
    span_digests: Vec<[u8; 32]>,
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
        }
    }
}

pub(in crate::nursery_cmd) type HistoryObservations = BTreeMap<usize, ToolReceipt>;

impl OperationalTape {
    fn intern_span(&mut self, span: &EpisodeWireSpan) -> Result<usize> {
        let mut span = span.clone();
        span.captured_layers.clear();
        span.captured_sites.clear();
        let key = serde_json::to_vec(&span)?;
        if let Some(index) = self.span_ids.get(&key) {
            return Ok(*index);
        }
        let mut canonical = serde_json::to_value(&span)?;
        canonical.sort_all_objects();
        self.span_digests
            .push(Sha256::digest(serde_json::to_vec(&canonical)?).into());
        let index = self.spans.len();
        self.spans.push(span);
        self.span_ids.insert(key, index);
        Ok(index)
    }

    pub(in crate::nursery_cmd) fn record(
        &mut self,
        capture: &CalibrationTurnCapture,
        observations: &HistoryObservations,
        bindings: Option<&sql::BoundSource>,
        warranted: bool,
        trajectory: &super::evidence::CaptureTrajectory,
        reference_step: usize,
    ) -> Result<DecisionTape> {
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
                } => actor_turns += 1,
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
        let history_sha256 = format!(
            "{:x}",
            Sha256::new()
                .chain_update(b"portia-operational-history-v1\0")
                .chain_update(trajectory.trajectory_id.as_bytes())
                .chain_update((reference_step as u64).to_le_bytes())
                .chain_update(self.prefixes[history].digest)
                .finalize()
        );
        let mut turn = [0; 4];
        for (dst, span) in turn.iter_mut().zip(&capture.spans) {
            *dst = self.intern_span(span)?;
        }
        let router = usize::from(capture.wire_style.is_post_think());
        let token = capture.spans[router]
            .token_ids
            .len()
            .checked_sub(capture.router_background.len() + 1)
            .context("router has no observed decision token")?;
        let payload = SpanRange {
            span: turn[2],
            bytes: [capture.payload_bytes.start, capture.payload_bytes.end],
            tokens: [capture.payload_tokens.start, capture.payload_tokens.end],
        };
        let body = capture.spans[2]
            .text
            .get(capture.payload_bytes.clone())
            .context("invalid recorded payload byte range")?;
        // Only the SQL RETURN envelope has a typed rows/empty selector. Explicit result JSON
        // uses its own wire grammar. Map the first *distinguishing byte* to the recorded BPE
        // during verification; leading space or the entire directive can share that token.
        let result_selector_byte = if capture.oracle_mode == Mode::Result {
            match portia_sql::ResultPayload::parse_wire_commit(body)? {
                portia_sql::ResultWireCommit::Explicit(_) => None,
                portia_sql::ResultWireCommit::ReturnRows { .. }
                | portia_sql::ResultWireCommit::ReturnEmpty { .. } => Some(
                    payload.bytes[0] + (body.len() - body.trim_start().len()) + "RETURN ".len(),
                ),
            }
        } else {
            None
        };
        Ok(DecisionTape {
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
            result_fork: None,
            result_selector_byte,
            driver_reply: None,
            capture_positions: CapturePositions {
                router_background_count: if warranted {
                    capture.router_background.len()
                } else {
                    0
                },
                plan_tokens: capture
                    .plan_token_start
                    .filter(|_| warranted && !capture.plan_rows.is_empty())
                    .map(|start| [start, start + capture.plan_rows.len()]),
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
        tape.driver_reply = Some(receipt.outcome.clone());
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

    /// Verify every span against the mounted checkpoint vocabulary and project byte evidence onto
    /// its actual BPE partition. Canonical retokenization would lose alternative valid partitions.
    pub(in crate::nursery_cmd) fn verify(
        &mut self,
        decisions: &mut [super::evidence::OracleDecision],
        tokenizer: &TokenizerHarness,
        row_tokens: &[u32],
    ) -> Result<()> {
        let trie = tokenizer.tok_env().tok_trie();
        let mut offsets = Vec::with_capacity(self.spans.len());
        let mut widths = vec![None; trie.vocab_size()];
        for (index, span) in self.spans.iter().enumerate() {
            ensure!(
                !span.token_ids.is_empty()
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
            ensure!(
                trie.decode(&span.token_ids) == span.text.as_bytes(),
                "worker BPE does not decode to operational span {index}"
            );
            offsets.push(ends);
        }
        for prefix in &mut self.prefixes {
            if let Some(obs) = &mut prefix.observation {
                obs.outcome.verify_wire(&self.spans[prefix.span].text)?;
                obs.locate(&offsets[prefix.span])?;
            }
        }
        for d in decisions {
            if let Some(t) = &mut d.tape {
                if let Some(reply) = &t.driver_reply {
                    let wire = self
                        .driver_replies
                        .get(&reply.wire_sha256)
                        .context("outgoing driver receipt is missing")?;
                    reply.verify_wire(wire)?;
                }
                if let Some(trace) = &d.post_think {
                    let span = &self.spans[t.turn[0]];
                    ensure!(
                        trace.text == span.text
                            && trace.token_ids == span.token_ids
                            && trace.teacher_forced == trace.model_emission.is_none(),
                        "thinking trace does not match worker span or ownership"
                    );
                    if let Some(emission) = &trace.model_emission {
                        let [lo, hi] = emission
                            .span_tokens
                            .context("model emission lacks worker positions")?;
                        let prefix = portia_core::relay::POST_THINK_TURN_OPEN_PREFILL;
                        ensure!(offsets[t.turn[0]].get(lo) == Some(&prefix.len()) && span.text.starts_with(prefix)
                            && span.token_ids.get(lo..hi) == Some(emission.token_ids.as_slice())
                            && trie.decode(&emission.token_ids) == emission.text.as_bytes(),
                            "model emission is not the exact sampled data following the worker prefill");
                    }
                }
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
                t.project_result_selector(off)?;
                if let Some(sql) = &mut t.sql {
                    sql.project(off)?;
                }
            }
        }
        Ok(())
    }
}

impl DecisionTape {
    fn project_result_selector(&mut self, offsets: &[usize]) -> Result<()> {
        if let Some(byte) = self.result_selector_byte {
            ensure!(
                self.payload.bytes[0] <= byte && byte < self.payload.bytes[1],
                "result selector falls outside payload"
            );
            self.result_fork = Some(Cursor {
                span: self.payload.span,
                token: offsets.partition_point(|&end| end <= byte) - 1,
            });
            self.result_selector_byte = None;
        }
        Ok(())
    }

    fn check_capture_rows(&self, spans: &[EpisodeWireSpan], rows: &[u32]) -> Result<()> {
        let positions = &self.capture_positions;
        let router_ids = &spans[self.router.span].token_ids;
        let first_mode = self.router.token + 1;
        let plan = &spans[self.turn[1]].token_ids;
        let body = &spans[self.payload.span].token_ids;
        let close = &spans[self.turn[3]].token_ids;
        let mut expected = vec![router_ids[first_mode]];
        expected.extend_from_slice(
            &router_ids[first_mode..first_mode + positions.router_background_count],
        );
        if let Some([lo, hi]) = positions.plan_tokens {
            expected.extend_from_slice(plan.get(lo..hi).context("plan rows exceed worker span")?);
        }
        for offset in &positions.payload_offsets {
            let index = self.payload.tokens[0] + offset;
            let id = if index < body.len() {
                body.get(index)
            } else {
                close.get(index - body.len())
            };
            expected.push(*id.context("payload capture row exceeds worker span")?);
        }
        ensure!(
            rows == expected,
            "activation row labels do not match the worker-consumed token IDs"
        );
        Ok(())
    }
}

#[cfg(test)]
mod shard_metadata_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn restore_selector_before_projecting_the_original_bpe_and_keep_final_public_shape() -> Result<()> {
        let recorded = json!({
            "history": 0, "history_sha256": "h", "entry_prompt_sha256": "p",
            "entry_prompt_turn": 0, "turn": [1, 2, 3, 4], "router": {"span": 1, "token": 1},
            "payload": {"span": 3, "bytes": [0, 11], "tokens": [0, 2]},
            "result_selector_byte": 7, "result_fork": null, "sql": null,
            "capture_positions": {"router_background_count": 1, "plan_tokens": null, "payload_offsets": [1]},
            "driver_reply": null
        });
        let mut restored: DecisionTape = serde_json::from_value(recorded.clone())?;
        assert_eq!(serde_json::to_value(&restored)?, recorded);
        // The second worker BPE spells " rows", crossing the distinguishing byte.
        restored.project_result_selector(&[0, 6, 11])?;
        let mut public = recorded;
        public.as_object_mut().unwrap().remove("result_selector_byte");
        public["result_fork"] = json!({"span": 3, "token": 1});
        assert_eq!(serde_json::to_value(&restored)?, public);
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
