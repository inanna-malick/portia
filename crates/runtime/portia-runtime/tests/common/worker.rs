//! Deterministic dumb-tensor mock worker transport (`ScriptedWorker`) for `portia-runtime` suites.

#![allow(dead_code)]

use portia_core::coords::LayerMap;
use portia_core::bpe::{TOKEN_CLOSE_BRACKET, TOKEN_DOUBLE_NEWLINE, TOKEN_NEWLINE};
use portia_core::proptest_support::qwen_token_fixtures::qwen35_mode_token_id;
use portia_core::relay::{BankResolutionPolicy, GenerateRawTokensReply, GenerateRawTokensRequest, RelayPhase};
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, LayerIndex, NormalizedWireChunk,
    Mode, PenOwner,
};
use portia_runtime::{
    CaptureRequest, CapturedLayerState, ConsumeTokenOutcome, PrefillOutcome, Result, RuntimeError,
    RuntimeProvenance, SampledTokenOutcome, WorkerFatalError, WorkerTransport,
};
use std::collections::{BTreeMap, VecDeque};

/// Recorded worker operation for white-box bank/pen/token audit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecordedOp {
    ResetSession,
    ResetTaskState,
    Prefill {
        bank: CartridgeBank,
        pen: PenOwner,
        text: String,
        reset_kv: bool,
        capture_layers: Vec<usize>,
        capture_residual: bool,
    },
    ReplayBatches {
        bank: CartridgeBank,
        pen: PenOwner,
        batches: Vec<Vec<u32>>,
        reset_kv: bool,
    },
    SampleToken {
        bank: CartridgeBank,
        pen: PenOwner,
        phase: RelayPhase,
        grammar_mounted: bool,
    },
    ConsumeToken {
        bank: CartridgeBank,
        pen: PenOwner,
        token_id: u32,
        capture_layers: Vec<usize>,
        capture_residual: bool,
    },
}

/// Deterministic mock worker queueing `(token_id, piece, top_token_ids)` samples.
pub struct ScriptedWorker {
    pub policy: BankResolutionPolicy,
    pub samples: VecDeque<(u32, String, Vec<u32>)>,
    pub raw_reply: Option<GenerateRawTokensReply>,
    pub ops: Vec<RecordedOp>,
    pub step_counter: usize,
    pub active_kv_slot: String,
    pub slot_step_counters: BTreeMap<String, usize>,
    pub created_snapshots: usize,
    pub cancel_during_replay: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    pub slots: BTreeMap<String, Vec<(CartridgeBank, Vec<u32>)>>,
    pub provenance: RuntimeProvenance,
    pub manifest_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
}

impl ScriptedWorker {
    pub fn new(policy: BankResolutionPolicy) -> Self {
        Self {
            policy,
            samples: VecDeque::new(),
            raw_reply: None,
            ops: Vec::new(),
            step_counter: 0,
            active_kv_slot: "default".to_string(),
            slot_step_counters: BTreeMap::from([("default".to_string(), 0)]),
            created_snapshots: 0,
            cancel_during_replay: None,
            slots: BTreeMap::from([("default".to_string(), Vec::new())]),
            provenance: RuntimeProvenance {
                requested_model: "mock-qwen3.5".to_string(),
                ..RuntimeProvenance::default()
            },
            manifest_grammars: BTreeMap::new(),
        }
    }

    pub fn push_turn(
        &mut self,
        mode: Mode,
        plan: &str,
        payload: &str,
        use_double_newline_271: bool,
    ) {
        let close = portia_core::bpe::QwenThinkingTokens::for_family(
            self.provenance.resolved_model_family.as_ref(),
        ).think_close;
        self.samples.push_back((close, "</think>".into(), vec![close]));
        for (tid, piece) in mode_tokens(mode) {
            self.samples
                .push_back((tid, piece.to_string(), vec![tid, 999]));
        }
        self.samples
            .push_back((3001, format!(" {}", plan.trim()), vec![3001, 3002]));
        if use_double_newline_271 {
            self.samples.push_back((
                TOKEN_DOUBLE_NEWLINE,
                "\n\n".to_string(),
                vec![TOKEN_DOUBLE_NEWLINE, TOKEN_NEWLINE],
            ));
        } else {
            self.samples
                .push_back((TOKEN_NEWLINE, "\n".to_string(), vec![TOKEN_NEWLINE, 3003]));
        }
        self.samples
            .push_back((4001, payload.trim().to_string(), vec![4001, 4002]));
        self.samples
            .push_back((TOKEN_NEWLINE, "\n".to_string(), vec![TOKEN_NEWLINE, 4003]));
        let close_tag = mode.route_tag().close_tag().to_string();
        self.samples.push_back((5001, close_tag, vec![5001, 5002]));
    }

    fn make_captures(&mut self, req: &CaptureRequest, tag_val: u32) -> LayerMap<CapturedLayerState> {
        let slot_counter = self
            .slot_step_counters
            .entry(self.active_kv_slot.clone())
            .or_insert(0);
        *slot_counter += 1;
        self.step_counter = *slot_counter;
        let mut out = LayerMap::new();
        for &layer in &req.layers {
            let base =
                (layer as f64) * 100.0 + (self.step_counter as f64) + f64::from(tag_val % 17) * 0.1;
            out.insert(
                LayerIndex(layer),
                CapturedLayerState {
                    pre_mlp: vec![base, base + 1.0, base + 2.0, base + 3.0],
                    residual: req.values.includes_residual().then(|| {
                        vec![
                            base * 0.5,
                            base * 0.5 + 0.25,
                            base * 0.5 + 0.5,
                            base * 0.5 + 0.75,
                        ]
                    }),
                },
            );
        }
        out
    }
}

pub fn mode_tokens(mode: Mode) -> [(u32, &'static str); 2] {
    let piece = match mode {
        Mode::Probe => " Probe",
        Mode::Read => " Read",
        Mode::Ask => " Ask",
        Mode::Write => " Write",
        Mode::Result => " Result",
        Mode::Abstain => " Hold",
    };
    [(qwen35_mode_token_id(mode), piece), (TOKEN_CLOSE_BRACKET, "]")]
}

impl WorkerTransport for ScriptedWorker {
    fn generate_raw_tokens(&mut self, request: GenerateRawTokensRequest) -> Result<GenerateRawTokensReply> {
        request.validate()?;
        let reply = self.raw_reply.take().ok_or_else(|| WorkerFatalError::UnknownOp {
            op: "generate_raw_tokens".to_owned(),
        })?;
        self.slots.entry(self.active_kv_slot.clone()).or_default().extend(
            reply.emitted_token_ids.iter().map(|id| (request.bank, vec![*id]))
        );
        Ok(reply)
    }

    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        self.policy.clone()
    }

    fn manifest_mode_grammar(&self, mode: Mode) -> Option<GrammarCartridgeSpec> {
        self.manifest_grammars.get(&mode).cloned()
    }

    fn provenance(&self) -> RuntimeProvenance {
        self.provenance.clone()
    }

    fn reset_session(&mut self) -> Result<()> {
        self.ops.push(RecordedOp::ResetSession);
        self.slots.insert(self.active_kv_slot.clone(), Vec::new());
        self.slot_step_counters.insert(self.active_kv_slot.clone(), 0);
        Ok(())
    }

    fn reset_task_state(&mut self) -> Result<()> {
        self.ops.push(RecordedOp::ResetTaskState);
        Ok(())
    }

    fn active_kv_slot_id(&self) -> &str {
        &self.active_kv_slot
    }

    fn select_kv_slot(&mut self, kv_slot: &str) {
        let trimmed = kv_slot.trim();
        let slot_id = if trimmed.is_empty() { "default" } else { trimmed };
        self.active_kv_slot = slot_id.to_string();
        self.slot_step_counters.entry(slot_id.to_string()).or_insert(0);
        self.slots.entry(slot_id.to_string()).or_default();
    }

    fn clone_kv_slot(&mut self, src_slot: &str, dst_slot: &str) -> Result<bool> {
        let src_trimmed = src_slot.trim();
        let dst_trimmed = dst_slot.trim();
        if dst_trimmed.is_empty() {
            return Err(RuntimeError::invalid_transition(
                "clone_kv_slot requires a non-empty dst_slot",
            ));
        }
        let src_id = if src_trimmed.is_empty() { "default" } else { src_trimmed };
        if src_id == dst_trimmed {
            return Ok(self.slot_step_counters.contains_key(src_id));
        }
        if let Some(&src_steps) = self.slot_step_counters.get(src_id) {
            self.slot_step_counters.insert(dst_trimmed.to_string(), src_steps);
            self.created_snapshots += usize::from(dst_trimmed.contains(".__pre_turn_"));
            self.slots.insert(dst_trimmed.to_string(), self.slots[src_id].clone());
            Ok(true)
        } else {
            self.slot_step_counters.insert(dst_trimmed.to_string(), 0);
            self.slots.insert(dst_trimmed.to_string(), Vec::new());
            Ok(false)
        }
    }

    fn drop_kv_slot(&mut self, kv_slot: &str) -> Result<bool> {
        let trimmed = kv_slot.trim();
        let slot_id = if trimmed.is_empty() { "default" } else { trimmed };
        self.slots.remove(slot_id);
        let removed = self.slot_step_counters.remove(slot_id);
        if self.active_kv_slot == slot_id {
            self.active_kv_slot = "default".to_string();
        }
        Ok(removed.is_some())
    }

    fn prefill(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        chunk: NormalizedWireChunk,
        kv_disposition: KvPrefillDisposition,
        capture: &CaptureRequest,
    ) -> Result<PrefillOutcome> {
        let text = chunk.into_inner();
        let tids: Vec<u32> = match text.as_str() {
            portia_core::relay::POST_THINK_TURN_OPEN_PREFILL => vec![100, TOKEN_NEWLINE],
            _ => text.bytes().map(u32::from).collect(),
        };
        self.ops.push(RecordedOp::Prefill {
            bank,
            pen,
            text,
            reset_kv: kv_disposition.should_reset_kv(),
            capture_layers: capture.layers.clone(),
            capture_residual: capture.values.includes_residual(),
        });
        let tids = if tids.is_empty() { vec![1] } else { tids };
        if kv_disposition.should_reset_kv() { self.slots.entry(self.active_kv_slot.clone()).or_default().clear(); }
        self.slots.entry(self.active_kv_slot.clone()).or_default().push((bank, tids.clone()));
        let captured_layers = self.make_captures(capture, 11);
        Ok(PrefillOutcome {
            token_ids: tids,
            captured_layers,
            top_token_ids: vec![777, 888],
            ..PrefillOutcome::default()
        })
    }

    fn prefill_token_batches_with_capture(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        batches: &[Vec<u32>],
        disposition: KvPrefillDisposition,
        capture: &CaptureRequest,
    ) -> Result<PrefillOutcome> {
        let resident = self.slots.entry(self.active_kv_slot.clone()).or_default();
        if disposition.should_reset_kv() { resident.clear(); }
        resident.extend(batches.iter().map(|batch| (bank, batch.clone())));
        if let Some(flag) = self.cancel_during_replay.take() {
            flag.store(true, std::sync::atomic::Ordering::SeqCst);
        }
        self.ops.push(RecordedOp::ReplayBatches {
            bank,
            pen,
            batches: batches.to_vec(),
            reset_kv: disposition.should_reset_kv(),
        });
        let token_ids: Vec<u32> = batches.iter().flatten().copied().collect();
        let seed = token_ids.last().copied().unwrap_or(11);
        let captured_layers = self.make_captures(capture, seed);
        Ok(PrefillOutcome {
            token_ids,
            captured_layers,
            top_token_ids: vec![seed + 10, seed + 20],
            ..PrefillOutcome::default()
        })
    }

    fn sample_token(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        phase: RelayPhase,
        _allowed_token_ids: Option<Vec<u32>>,
        grammar_spec: Option<GrammarCartridgeSpec>,
        _sampling: Option<portia_runtime::ThinkingSampling>,
    ) -> Result<SampledTokenOutcome> {
        let grammar_mounted = grammar_spec.is_some();
        if let Some(GrammarCartridgeSpec::LiteralSet(lits)) = grammar_spec {
            if self.samples.is_empty() {
                let target = lits.as_slice()[0].clone();
                if let Some(rest) = target.strip_prefix('\n') {
                    self.samples.push_back((
                        TOKEN_NEWLINE,
                        "\n".to_string(),
                        vec![TOKEN_NEWLINE, 901],
                    ));
                    if !rest.is_empty() {
                        self.samples
                            .push_back((5001, rest.to_string(), vec![5001, 902]));
                    }
                } else {
                    for (idx, chunk) in target.as_bytes().chunks(4).enumerate() {
                        let s = std::str::from_utf8(chunk)
                            .unwrap_or(target.as_str())
                            .to_string();
                        let tid = 6000 + (idx as u32);
                        self.samples
                            .push_back((tid, s, vec![tid, 950 + (idx as u32)]));
                    }
                }
            }
        }
        let Some((token_id, token_piece, top_token_ids)) = self.samples.pop_front() else {
            return Err(WorkerFatalError::ProtocolMismatch(format!(
                "ScriptedWorker ran out of queued tokens in phase {phase:?}"
            ))
            .into());
        };
        self.ops.push(RecordedOp::SampleToken {
            bank,
            pen,
            phase,
            grammar_mounted,
        });
        Ok(SampledTokenOutcome {
            token_id,
            token_piece,
            token_ids: vec![token_id],
            top_token_ids,
        })
    }

    fn consume_token(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        token_id: u32,
        capture: &CaptureRequest,
    ) -> Result<ConsumeTokenOutcome> {
        self.ops.push(RecordedOp::ConsumeToken {
            bank,
            pen,
            token_id,
            capture_layers: capture.layers.clone(),
            capture_residual: capture.values.includes_residual(),
        });
        self.slots.entry(self.active_kv_slot.clone()).or_default().push((bank, vec![token_id]));
        let captured_layers = self.make_captures(capture, token_id);
        Ok(ConsumeTokenOutcome {
            token_ids: vec![token_id],
            captured_layers,
            top_token_ids: vec![token_id + 10, token_id + 20],
            ..ConsumeTokenOutcome::default()
        })
    }
}
