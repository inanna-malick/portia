//! Ergonomic single-token, chunk-prefill, and single-layer activation-trace helpers on
//! [`StdioQwenWorkerClient`] delegating directly to [`WorkerTransport`].

use crate::env::EpisodeObservation;
use crate::protocol::{CaptureRequest, WorkerRequest, WorkerResponse, WorkerTransport};
use crate::stdio_client::StdioQwenWorkerClient;
use anyhow::Result;
use portia_core::relay::{BankResolutionPolicy, CompletedRelayTurn, RelayPhase, RelayStreamEvent};
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, LotlNormalizedWireChunk,
    PayloadGrammarAutomaton, PenOwner, RouteTag,
};

impl StdioQwenWorkerClient {
    pub fn send_request(&mut self, req: &WorkerRequest) -> Result<WorkerResponse> {
        self.query_stdio_worker(req)
    }

    #[must_use]
    pub fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        <Self as WorkerTransport>::bank_resolution_policy(self)
    }

    pub fn reset_session(&mut self) -> Result<()> {
        <Self as WorkerTransport>::reset_session(self)
    }

    pub fn begin_task(&mut self) -> Result<()> {
        <Self as WorkerTransport>::reset_task_state(self)
    }

    /// Enable or disable default single-layer `pre_mlp` capture across prefill/consume RPCs.
    pub fn set_capture_layer(&mut self, layer: Option<usize>) {
        match layer {
            Some(l) => self.set_default_capture(CaptureRequest::pre_mlp(vec![l])),
            None => self.set_default_capture(CaptureRequest::none()),
        }
    }

    /// Drain captured single-layer `pre_mlp` vectors as `Vec<Vec<f32>>`.
    pub fn take_captured_pre_mlp_trace(&mut self) -> Vec<Vec<f32>> {
        self.take_captured_layer_trace()
            .into_iter()
            .filter_map(|map| {
                map.into_values()
                    .next()
                    .map(|st| st.pre_mlp.into_iter().map(|v| v as f32).collect())
            })
            .collect()
    }

    pub fn prefill_chunk_typed(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        chunk: LotlNormalizedWireChunk,
        kv_disposition: KvPrefillDisposition,
    ) -> Result<Vec<u32>> {
        let out = <Self as WorkerTransport>::prefill(
            self,
            bank,
            pen,
            chunk,
            kv_disposition,
            &CaptureRequest::none(),
        )?;
        Ok(out.token_ids)
    }

    pub fn prefill_chunk(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        text: &str,
    ) -> Result<Vec<u32>> {
        let inferred_mode = match bank {
            CartridgeBank::ModePayload(mode) | CartridgeBank::ModePlan(mode) => Some(mode),
            CartridgeBank::Base | CartridgeBank::OrientTrunk | CartridgeBank::PrefillSegment(_) => {
                None
            }
        };
        let chunk = LotlNormalizedWireChunk::normalize(text, inferred_mode);
        self.prefill_chunk_typed(bank, pen, chunk, KvPrefillDisposition::AppendIntraTurnKv)
    }

    pub fn sample_one_token_with_grammar(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        phase: RelayPhase,
        allowed_token_ids: Option<Vec<u32>>,
        grammar_spec: Option<GrammarCartridgeSpec>,
    ) -> Result<(u32, String, Vec<u32>)> {
        let out = <Self as WorkerTransport>::sample_token(
            self,
            bank,
            pen,
            phase,
            allowed_token_ids,
            grammar_spec,
        )?;
        Ok((out.token_id, out.token_piece, out.token_ids))
    }

    pub fn consume_sampled_token(
        &mut self,
        consume_bank: CartridgeBank,
        pen: PenOwner,
        token_id: u32,
    ) -> Result<()> {
        let _ = <Self as WorkerTransport>::consume_token(
            self,
            consume_bank,
            pen,
            token_id,
            &CaptureRequest::none(),
        )?;
        Ok(())
    }

    pub fn step_one_token_with_grammar(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        phase: RelayPhase,
        allowed_token_ids: Option<Vec<u32>>,
        grammar_spec: Option<GrammarCartridgeSpec>,
    ) -> Result<(u32, String, Vec<u32>)> {
        let (token_id, token_piece, resolved_ids) =
            self.sample_one_token_with_grammar(bank, pen, phase, allowed_token_ids, grammar_spec)?;
        for &tid in &resolved_ids {
            self.consume_sampled_token(bank, pen, tid)?;
        }
        Ok((token_id, token_piece, resolved_ids))
    }

    pub fn step_one_token_full(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        phase: RelayPhase,
        allowed_token_ids: Option<Vec<u32>>,
    ) -> Result<(u32, String, Vec<u32>)> {
        self.step_one_token_with_grammar(bank, pen, phase, allowed_token_ids, None)
    }

    pub fn step_one_token_masked(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        phase: RelayPhase,
        allowed_token_ids: Option<Vec<u32>>,
    ) -> Result<(u32, String)> {
        let (token_id, token_piece, _) =
            self.step_one_token_full(bank, pen, phase, allowed_token_ids)?;
        Ok((token_id, token_piece))
    }

    pub fn step_one_token(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        phase: RelayPhase,
    ) -> Result<(u32, String)> {
        self.step_one_token_masked(bank, pen, phase, None)
    }

    pub fn generate_turn_streaming_with_grammar<G: PayloadGrammarAutomaton + ?Sized>(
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

    pub fn prefill_observation<Obs: EpisodeObservation>(
        &mut self,
        _route: RouteTag,
        obs: &Obs,
    ) -> Result<Vec<u32>> {
        let obs_chunk = obs.format_wire_chunk()?;
        let (_bank, tids) = self.prefill_observation_chunk(obs_chunk)?;
        Ok(tids)
    }
}
