//! JSONL pipe transport, timeout-guarded RPC framing, and token-by-token `RelayMachine`
//! streaming methods on [`StdioQwenWorkerClient`].

use super::{
    StdioQwenWorkerClient, DEFAULT_WORKER_RPC_TIMEOUT_SECS, MAX_WORKER_LINE_BYTES,
    WORKER_STDOUT_CHANNEL_BOUND,
};
use crate::driver::DriverObservation;
use crate::worker::protocol::{
    format_observation_wire_chunk, ObservationWireChunk, WorkerRequest, WorkerResponse,
};
use crate::worker::summary::SessionRunError;
use anyhow::{bail, Context, Result};
use portia_core::relay::{CompletedRelayTurn, RelayMachine, RelayPhase, RelayStreamEvent};
use portia_core::{
    CartridgeBank, KvPrefillDisposition, LotlNormalizedWireChunk, PenOwner, PrefillSegmentKind,
    RouteTag,
};
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{ChildStderr, ChildStdout};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub(super) fn default_worker_rpc_timeout() -> Duration {
    if let Ok(raw) = std::env::var("PORTIA_WORKER_TIMEOUT_SECS") {
        if let Ok(secs) = raw.trim().parse::<u64>() {
            if secs > 0 {
                return Duration::from_secs(secs);
            }
        }
    }
    Duration::from_secs(DEFAULT_WORKER_RPC_TIMEOUT_SECS)
}

pub(super) fn spawn_stdout_line_reader(stdout: ChildStdout) -> Receiver<std::io::Result<String>> {
    let (tx, rx) = mpsc::sync_channel(WORKER_STDOUT_CHANNEL_BOUND);
    std::thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        loop {
            let mut line = String::new();
            match (&mut reader).take((MAX_WORKER_LINE_BYTES + 1) as u64).read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    let body_len = line
                        .strip_suffix('\n')
                        .map_or(line.len(), |s| s.strip_suffix('\r').map_or(s.len(), str::len));
                    if body_len > MAX_WORKER_LINE_BYTES {
                        let _ = tx.send(Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            format!(
                                "worker stdout line exceeded MAX_WORKER_LINE_BYTES ({MAX_WORKER_LINE_BYTES} bytes)"
                            ),
                        )));
                        break;
                    }
                    if tx.send(Ok(line)).is_err() {
                        break;
                    }
                }
                Err(e) => {
                    let _ = tx.send(Err(e));
                    break;
                }
            }
        }
    });
    rx
}

pub(super) fn spawn_stderr_drain(stderr: ChildStderr) -> Arc<Mutex<Vec<String>>> {
    let buf = Arc::new(Mutex::new(Vec::new()));
    let buf_clone = Arc::clone(&buf);
    std::thread::spawn(move || {
        let mut reader = BufReader::new(stderr);
        loop {
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    let trimmed = line.trim_end().to_string();
                    if !trimmed.is_empty() {
                        if let Ok(mut guard) = buf_clone.lock() {
                            if guard.len() >= 32 {
                                guard.remove(0);
                            }
                            guard.push(trimmed);
                        }
                    }
                }
            }
        }
    });
    buf
}

impl StdioQwenWorkerClient {
    pub fn set_rpc_timeout(&mut self, timeout: Duration) {
        self.rpc_timeout = timeout;
    }

    pub(super) fn send_raw_rpc(&mut self, req: &WorkerRequest) -> Result<WorkerResponse> {
        let mut line = serde_json::to_string(req)?;
        line.push('\n');
        self.stdin.write_all(line.as_bytes())?;
        self.stdin.flush()?;

        let resp_line = match self.stdout_rx.recv_timeout(self.rpc_timeout) {
            Ok(Ok(s)) => s,
            Ok(Err(io_err)) => bail!("Qwen stdio worker stdout read error: {}", io_err),
            Err(RecvTimeoutError::Timeout) => {
                let _ = self.child.kill();
                bail!(
                    "Qwen stdio worker timed out after {:?} waiting for RPC response",
                    self.rpc_timeout
                );
            }
            Err(RecvTimeoutError::Disconnected) => {
                let tail = self
                    .stderr_log
                    .lock()
                    .ok()
                    .map(|g| g.join("\n"))
                    .unwrap_or_default();
                if tail.is_empty() {
                    bail!("Qwen stdio worker closed stdout unexpectedly");
                }
                bail!("Qwen stdio worker closed stdout unexpectedly:\n{tail}");
            }
        };
        serde_json::from_str(resp_line.trim())
            .with_context(|| format!("invalid JSON from worker: {:?}", resp_line))
    }

    pub fn query_stdio_worker(&mut self, req: &WorkerRequest) -> Result<WorkerResponse> {
        let resp = self.send_raw_rpc(req)?;
        if let WorkerResponse::Error { message } = &resp {
            bail!("Qwen stdio worker error: {}", message);
        }
        if let WorkerResponse::UnknownOp { op } = &resp {
            bail!("Qwen stdio worker reported unknown op: {op:?}");
        }
        match &resp {
            WorkerResponse::Prefilled { captured_pre_mlp: Some(vec), .. }
            | WorkerResponse::ConsumedToken { captured_pre_mlp: Some(vec), .. } => {
                self.captured_pre_mlp_trace.push(vec.clone());
            }
            WorkerResponse::Prefilled { captured_pre_mlp: None, .. }
            | WorkerResponse::ConsumedToken { captured_pre_mlp: None, .. }
            | WorkerResponse::RuntimeMetadata { .. }
            | WorkerResponse::SampledToken { .. }
            | WorkerResponse::WeightGeometry(_)
            | WorkerResponse::PayloadActivations { .. }
            | WorkerResponse::OnPolicyPlanCaptured { .. }
            | WorkerResponse::Error { .. }
            | WorkerResponse::UnknownOp { .. } => {}
        }
        Ok(resp)
    }

    pub fn send_request(&mut self, req: &WorkerRequest) -> Result<WorkerResponse> {
        self.query_stdio_worker(req)
    }

    pub fn reset_session(&mut self) -> Result<()> {
        let _ = self.query_stdio_worker(&WorkerRequest::ResetSession)?;
        self.captured_pre_mlp_trace.clear();
        Ok(())
    }

    pub fn begin_task(&mut self) -> Result<()> {
        match self.send_raw_rpc(&WorkerRequest::BeginTask)? {
            WorkerResponse::Prefilled { .. } | WorkerResponse::UnknownOp { .. } => Ok(()),
            WorkerResponse::Error { message } => bail!("Qwen stdio worker error: {message}"),
            other => bail!("unexpected response to begin_task: {other:?}"),
        }
    }

    pub fn prefill_chunk_typed(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        chunk: LotlNormalizedWireChunk,
        kv_disposition: KvPrefillDisposition,
    ) -> Result<Vec<u32>> {
        let capture_layer = self.capture_layer;
        match self.query_stdio_worker(&WorkerRequest::Prefill {
            bank,
            pen,
            text: chunk,
            reset_kv: kv_disposition.should_reset_kv(),
            capture_layer,
        })? {
            WorkerResponse::Prefilled { token_ids, .. } => Ok(token_ids),
            other => bail!("expected Prefilled response, got {:?}", other),
        }
    }

    pub fn prefill_chunk(&mut self, bank: CartridgeBank, pen: PenOwner, text: &str) -> Result<Vec<u32>> {
        let inferred_mode = match bank {
            CartridgeBank::ModePayload(mode) | CartridgeBank::ModePlan(mode) => Some(mode),
            CartridgeBank::Base | CartridgeBank::OrientTrunk | CartridgeBank::PrefillSegment(_) => None,
        };
        let chunk = LotlNormalizedWireChunk::normalize(text, inferred_mode);
        self.prefill_chunk_typed(bank, pen, chunk, KvPrefillDisposition::AppendIntraTurnKv)
    }

    pub fn step_one_token(&mut self, bank: CartridgeBank, pen: PenOwner, phase: RelayPhase) -> Result<(u32, String)> {
        self.step_one_token_masked(bank, pen, phase, None)
    }

    pub fn step_one_token_masked(
        &mut self, bank: CartridgeBank, pen: PenOwner, phase: RelayPhase, allowed_token_ids: Option<Vec<u32>>,
    ) -> Result<(u32, String)> {
        let (token_id, token_piece, _) = self.step_one_token_full(bank, pen, phase, allowed_token_ids)?;
        Ok((token_id, token_piece))
    }

    pub fn step_one_token_full(
        &mut self, bank: CartridgeBank, pen: PenOwner, phase: RelayPhase, allowed_token_ids: Option<Vec<u32>>,
    ) -> Result<(u32, String, Vec<u32>)> {
        self.step_one_token_with_grammar(bank, pen, phase, allowed_token_ids, None)
    }

    pub fn sample_one_token_with_grammar(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        phase: RelayPhase,
        allowed_token_ids: Option<Vec<u32>>,
        grammar_spec: Option<portia_core::GrammarCartridgeSpec>,
    ) -> Result<(u32, String, Vec<u32>)> {
        let req = WorkerRequest::SampleToken { bank, pen, phase, allowed_token_ids, grammar_spec };
        match self.send_raw_rpc(&req)? {
            WorkerResponse::SampledToken { token_id, token_piece, token_ids } => {
                let resolved_ids = if token_ids.is_empty() { vec![token_id] } else { token_ids };
                Ok((token_id, token_piece, resolved_ids))
            }
            WorkerResponse::Error { message } => bail!("Qwen stdio worker error: {}", message),
            other => bail!("expected SampledToken response, got {:?}", other),
        }
    }

    pub fn consume_sampled_token(
        &mut self,
        consume_bank: CartridgeBank,
        pen: PenOwner,
        token_id: u32,
    ) -> Result<()> {
        let capture_layer = self.capture_layer;
        match self.query_stdio_worker(&WorkerRequest::ConsumeToken {
            bank: consume_bank,
            pen,
            token_id,
            capture_layer,
        })? {
            WorkerResponse::ConsumedToken { .. } | WorkerResponse::Prefilled { .. } => Ok(()),
            other => bail!("expected ConsumedToken response, got {:?}", other),
        }
    }

    pub fn step_one_token_with_grammar(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        phase: RelayPhase,
        allowed_token_ids: Option<Vec<u32>>,
        grammar_spec: Option<portia_core::GrammarCartridgeSpec>,
    ) -> Result<(u32, String, Vec<u32>)> {
        let (token_id, token_piece, resolved_ids) =
            self.sample_one_token_with_grammar(bank, pen, phase, allowed_token_ids, grammar_spec)?;
        for &tid in &resolved_ids {
            self.consume_sampled_token(bank, pen, tid)?;
        }
        Ok((token_id, token_piece, resolved_ids))
    }

    pub fn generate_turn_streaming_with_grammar<
        G: portia_core::PayloadGrammarAutomaton + ?Sized,
    >(
        &mut self,
        max_tokens_per_turn: usize,
        grammar: &G,
        on_event: impl FnMut(&RelayStreamEvent),
    ) -> Result<CompletedRelayTurn> {
        self.generate_turn_streaming_with_grammar_cancellable(
            max_tokens_per_turn,
            grammar,
            None,
            on_event,
        )
    }

    pub fn generate_turn_streaming_with_grammar_cancellable<
        G: portia_core::PayloadGrammarAutomaton + ?Sized,
    >(
        &mut self,
        max_tokens_per_turn: usize,
        grammar: &G,
        cancel_requested: Option<&std::sync::atomic::AtomicBool>,
        mut on_event: impl FnMut(&RelayStreamEvent),
    ) -> Result<CompletedRelayTurn> {
        use std::sync::atomic::Ordering;

        let mut relay = RelayMachine::with_bank_resolution(self.bank_resolution_policy());
        let mut steps = 0usize;
        let mut partial_text = String::new();
        let mut step_token_id_overrides: Vec<(usize, Vec<u32>)> = Vec::new();
        let mut grammar_mounted_for_phase: Option<RelayPhase> = None;

        while relay.phase() != RelayPhase::TurnComplete {
            if cancel_requested.is_some_and(|flag| flag.load(Ordering::SeqCst)) {
                return Err(SessionRunError::Cancelled {
                    tokens_generated: steps,
                    phase_at_cancel: format!("{:?}", relay.phase()),
                }
                .into());
            }
            if relay.active_pen() == PenOwner::HarnessPen {
                grammar_mounted_for_phase = None;
                let selected_mode = relay.selected_mode();
                let bank = relay.active_cartridge_bank();
                let mut err_slot: Option<anyhow::Error> = None;
                let maybe_span = relay.flush_harness_prefill(|text| {
                    partial_text.push_str(text);
                    let chunk = LotlNormalizedWireChunk::normalize(text, selected_mode);
                    match self.prefill_chunk_typed(
                        bank,
                        PenOwner::HarnessPen,
                        chunk,
                        KvPrefillDisposition::AppendIntraTurnKv,
                    ) {
                        Ok(tids) => tids,
                        Err(e) => {
                            err_slot = Some(e);
                            vec![]
                        }
                    }
                })?;
                if let Some(e) = err_slot {
                    return Err(e);
                }
                if let Some(span) = maybe_span {
                    on_event(&RelayStreamEvent::HarnessPrefillSpan { span });
                }
            } else {
                if steps >= max_tokens_per_turn {
                    return Err(SessionRunError::TokenBudgetExceeded {
                        tokens_generated: steps,
                        token_budget: max_tokens_per_turn,
                        phase_at_exhaustion: format!("{:?}", relay.phase()),
                        partial_text,
                    }
                    .into());
                }
                steps += 1;
                let (phase, pen) = (relay.phase(), relay.active_pen());
                let mut span_cart = relay.active_span_cartridge(grammar);
                let producer_bank = span_cart.weight_bank;
                if phase == RelayPhase::PayloadBody
                    && matches!(span_cart.grammar, portia_core::GrammarCartridgeSpec::Unconstrained)
                {
                    if let Some(mode) = relay.selected_mode() {
                        if let Some(manifest_spec) = self.manifest_mode_grammars.get(&mode) {
                            span_cart.grammar = manifest_spec.clone();
                        }
                    }
                }
                let grammar_spec = if grammar_mounted_for_phase != Some(phase) {
                    grammar_mounted_for_phase = Some(phase);
                    Some(span_cart.grammar)
                } else {
                    None
                };
                let (tid, piece, token_ids) =
                    self.sample_one_token_with_grammar(producer_bank, pen, phase, None, grammar_spec)?;
                if cancel_requested.is_some_and(|flag| flag.load(Ordering::SeqCst)) {
                    return Err(SessionRunError::Cancelled {
                        tokens_generated: steps,
                        phase_at_cancel: format!("{:?}", relay.phase()),
                    }
                    .into());
                }
                let mut planned =
                    relay.plan_sampled_trunk_token_under_grammar(tid, &piece, grammar)?;
                let step_healed =
                    planned.span.text != piece || planned.span.token_ids.as_slice() != [tid];
                let consume_tid = planned.span.token_ids.first().copied().unwrap_or(tid);
                partial_text.push_str(&planned.span.text);
                self.consume_sampled_token(planned.consume_bank, planned.span.pen, consume_tid)?;
                if !step_healed && !token_ids.is_empty() {
                    planned.span.token_ids = token_ids.clone();
                    step_token_id_overrides.push((planned.span.step_index, token_ids));
                }
                let emitted_piece = planned.span.text.clone();
                on_event(&RelayStreamEvent::TrunkTokenStepped {
                    phase_after: planned.phase_after,
                    selected_mode: relay.selected_mode(),
                    piece: emitted_piece,
                    span: planned.span,
                    plan_so_far: relay.plan_buf().to_string(),
                    payload_so_far: relay.payload_buf().to_string(),
                });
            }
        }

        let selected_mode = relay.selected_mode();
        let close_bank = relay.active_cartridge_bank();
        let mut close_err: Option<anyhow::Error> = None;
        let mut completed = relay.into_completed_turn(|text| {
            let chunk = LotlNormalizedWireChunk::normalize(text, selected_mode);
            match self.prefill_chunk_typed(
                close_bank,
                PenOwner::HarnessPen,
                chunk,
                KvPrefillDisposition::AppendIntraTurnKv,
            ) {
                Ok(tids) => tids,
                Err(e) => {
                    close_err = Some(e);
                    vec![]
                }
            }
        })?;
        if let Some(e) = close_err {
            return Err(e);
        }
        for (step_idx, full_tids) in step_token_id_overrides {
            if let Some(span) = completed.spans.get_mut(step_idx) {
                span.token_ids = full_tids;
            }
        }
        if let Some(close_span) = completed.spans.last().cloned() {
            on_event(&RelayStreamEvent::HarnessPrefillSpan { span: close_span });
        }
        Ok(completed)
    }

    pub fn prefill_observation_chunk(
        &mut self,
        obs_chunk: ObservationWireChunk,
    ) -> Result<(CartridgeBank, Vec<u32>)> {
        let obs_bank =
            self.resolve_runtime_bank(CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs));
        let tids = self.prefill_chunk_typed(
            obs_bank,
            PenOwner::HarnessPen,
            obs_chunk.into_lotl(),
            KvPrefillDisposition::AppendIntraTurnKv,
        )?;
        Ok((obs_bank, tids))
    }

    pub fn prefill_observation(&mut self, _route: RouteTag, obs: &DriverObservation) -> Result<Vec<u32>> {
        let obs_chunk = format_observation_wire_chunk(obs)?;
        let (_bank, tids) = self.prefill_observation_chunk(obs_chunk)?;
        Ok(tids)
    }
}
