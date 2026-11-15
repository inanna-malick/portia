//! Deterministic dumb-tensor mock worker transport (`ScriptedWorker`) for `portia-runtime` suites.

#![allow(dead_code)]

use anyhow::{bail, Result};
use portia_compiler::wire_layer::LayerMap;
use portia_core::bpe::{
    TOKEN_CLOSE_BRACKET, TOKEN_CONT_AIN, TOKEN_CONT_BE, TOKEN_CONT_K, TOKEN_CONT_ST,
    TOKEN_DOUBLE_NEWLINE, TOKEN_NEWLINE, TOKEN_SPACE_AB, TOKEN_SPACE_AS, TOKEN_SPACE_PRO,
    TOKEN_SPACE_READ, TOKEN_SPACE_RESULT, TOKEN_SPACE_WRITE,
};
use portia_core::relay::{BankResolutionPolicy, RelayPhase};
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, LayerIndex, LotlNormalizedWireChunk,
    Mode, PenOwner,
};
use portia_runtime::{
    CaptureRequest, CapturedLayerState, ConsumeTokenOutcome, PrefillOutcome, RuntimeProvenance,
    SampledTokenOutcome, WorkerTransport,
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
    pub ops: Vec<RecordedOp>,
    pub step_counter: usize,
    pub provenance: RuntimeProvenance,
    pub manifest_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
}

impl ScriptedWorker {
    pub fn new(policy: BankResolutionPolicy) -> Self {
        Self {
            policy,
            samples: VecDeque::new(),
            ops: Vec::new(),
            step_counter: 0,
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
        self.step_counter += 1;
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

pub fn mode_tokens(mode: Mode) -> Vec<(u32, &'static str)> {
    let mut v = match mode {
        Mode::Probe => vec![(TOKEN_SPACE_PRO, " PRO"), (TOKEN_CONT_BE, "BE")],
        Mode::Read => vec![(TOKEN_SPACE_READ, " READ")],
        Mode::Ask => vec![(TOKEN_SPACE_AS, " AS"), (TOKEN_CONT_K, "K")],
        Mode::Write => vec![(TOKEN_SPACE_WRITE, " WRITE")],
        Mode::Result => vec![(TOKEN_SPACE_RESULT, " RESULT")],
        Mode::Abstain => vec![
            (TOKEN_SPACE_AB, " AB"),
            (TOKEN_CONT_ST, "ST"),
            (TOKEN_CONT_AIN, "AIN"),
        ],
    };
    v.push((TOKEN_CLOSE_BRACKET, "]"));
    v
}

impl WorkerTransport for ScriptedWorker {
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
        Ok(())
    }

    fn reset_task_state(&mut self) -> Result<()> {
        self.ops.push(RecordedOp::ResetTaskState);
        Ok(())
    }

    fn prefill(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        chunk: LotlNormalizedWireChunk,
        kv_disposition: KvPrefillDisposition,
        capture: &CaptureRequest,
    ) -> Result<PrefillOutcome> {
        let text = chunk.into_inner();
        let tids: Vec<u32> = text.bytes().take(8).map(u32::from).collect();
        self.ops.push(RecordedOp::Prefill {
            bank,
            pen,
            text,
            reset_kv: kv_disposition.should_reset_kv(),
            capture_layers: capture.layers.clone(),
            capture_residual: capture.values.includes_residual(),
        });
        let captured_layers = self.make_captures(capture, 11);
        Ok(PrefillOutcome {
            token_ids: if tids.is_empty() { vec![1] } else { tids },
            captured_layers,
            top_token_ids: vec![777, 888],
        })
    }

    fn sample_token(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        phase: RelayPhase,
        _allowed_token_ids: Option<Vec<u32>>,
        grammar_spec: Option<GrammarCartridgeSpec>,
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
            bail!("ScriptedWorker ran out of queued tokens in phase {phase:?}");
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
        let captured_layers = self.make_captures(capture, token_id);
        Ok(ConsumeTokenOutcome {
            token_ids: vec![token_id],
            captured_layers,
            top_token_ids: vec![token_id + 10, token_id + 20],
        })
    }
}
