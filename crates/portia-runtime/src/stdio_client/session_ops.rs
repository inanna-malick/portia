//! Ergonomic single-token, chunk-prefill, and single-layer activation-trace helpers on
//! [`StdioQwenWorkerClient`] delegating directly to [`WorkerTransport`].

use super::launch::resolve_explicit_cartridge_against_roots;
use super::mount_state::{
    is_unpatched_base_cartridge_sentinel, validate_explicit_cartridge_path, MountedCartridgeState,
    RuntimeProvenance,
};
use super::pipes::load_manifest_mode_grammars_and_banks;
use super::protocol::{CaptureRequest, WorkerRequest, WorkerResponse, WorkerTransport};
use super::StdioQwenWorkerClient;
use crate::env::EpisodeObservation;
use crate::episode::drive_single_relay_turn;
use crate::error::{Result, RuntimeError, WorkerLaunchError};
use crate::wire::ObservationWireChunk;
use portia_core::relay::protocol::QwenChatMlProtocol;
use portia_core::relay::{BankResolutionPolicy, CompletedRelayTurn, RelayPhase, RelayStreamEvent};
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, LotlNormalizedWireChunk,
    PayloadGrammarAutomaton, PenOwner, PrefillSegmentKind, RouteTag,
};
use std::collections::BTreeSet;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::AtomicBool;

impl StdioQwenWorkerClient {
    fn apply_handshake_metadata(
        &mut self,
        requested_model: &str,
        mut provenance: RuntimeProvenance,
        available_banks: BTreeSet<CartridgeBank>,
    ) -> Result<()> {
        if self.provenance.cartridge_sha256.is_some()
            && provenance.cartridge_sha256.is_some()
            && provenance.cartridge_sha256 != self.provenance.cartridge_sha256
        {
            return Err(WorkerLaunchError::CartridgeChangedDuringHandshake.into());
        }
        provenance.requested_model = requested_model.to_string();
        let was_shell_temp = matches!(
            self.mounted_cartridge,
            MountedCartridgeState::ShellWorkerAllBanks
        );
        if was_shell_temp {
            if !available_banks.is_empty() {
                self.mounted_cartridge = MountedCartridgeState::LoadedManifest { available_banks };
            } else {
                let unpatched = provenance
                    .cartridge_path
                    .as_deref()
                    .is_none_or(|p| is_unpatched_base_cartridge_sentinel(Path::new(p)))
                    && !provenance.cartridge_mounted;
                if unpatched {
                    self.mounted_cartridge = MountedCartridgeState::UnpatchedBaseTrunk;
                } else {
                    self.mounted_cartridge =
                        MountedCartridgeState::LoadedManifest { available_banks };
                }
            }
        } else if !self.mounted_cartridge.is_unpatched_base_trunk() && !available_banks.is_empty() {
            self.mounted_cartridge = MountedCartridgeState::LoadedManifest { available_banks };
        }
        self.provenance = provenance;
        Ok(())
    }

    pub fn handshake_runtime_metadata(&mut self, requested_model: &str) -> Result<()> {
        match self.query_stdio_worker(&WorkerRequest::RuntimeMetadata)? {
            WorkerResponse::RuntimeMetadata {
                provenance,
                available_banks,
            } => self.apply_handshake_metadata(requested_model, provenance, available_banks),
            other => Err(WorkerLaunchError::HandshakeProtocolMismatch {
                detail: format!("{other:?}"),
            }
            .into()),
        }
    }

    /// Best-effort `runtime_metadata` handshake for custom `--worker-cmd` (`spawn_shell`) bridges.
    pub fn try_handshake_runtime_metadata(&mut self, requested_model: &str) -> Result<bool> {
        match self.send_raw_rpc(&WorkerRequest::RuntimeMetadata) {
            Ok(WorkerResponse::RuntimeMetadata {
                provenance,
                available_banks,
            }) => {
                self.apply_handshake_metadata(requested_model, provenance, available_banks)?;
                Ok(true)
            }
            Ok(
                WorkerResponse::UnknownOp { .. }
                | WorkerResponse::Error { .. }
                | WorkerResponse::Prefilled { .. }
                | WorkerResponse::SampledToken { .. }
                | WorkerResponse::ConsumedToken { .. }
                | WorkerResponse::GeneratedSpan { .. }
                | WorkerResponse::GeneratedSpanBatch { .. }
                | WorkerResponse::GeneratedDeflatedSiblings { .. }
                | WorkerResponse::ReplayedFromSnapshot { .. }
                | WorkerResponse::KvSlotSpliced { .. }
                | WorkerResponse::CapturedVisit48Sidecar { .. }
                | WorkerResponse::KvSlotCloned { .. }
                | WorkerResponse::KvSlotDropped { .. }
                | WorkerResponse::DroppedKvSlots { .. }
                | WorkerResponse::InactiveSlotsPaged { .. },
            )
            | Err(_) => Ok(false),
        }
    }

    pub fn load_manifest_from_cartridge_path(&mut self, cartridge_path: &Path) -> Result<()> {
        if is_unpatched_base_cartridge_sentinel(cartridge_path) {
            self.mounted_cartridge = MountedCartridgeState::UnpatchedBaseTrunk;
            self.manifest_mode_grammars.clear();
            return Ok(());
        }
        let resolved = resolve_explicit_cartridge_against_roots(cartridge_path);
        validate_explicit_cartridge_path(&resolved)?;
        let (grammars, banks) = load_manifest_mode_grammars_and_banks(&resolved)?;
        self.manifest_mode_grammars = grammars;
        self.mounted_cartridge = MountedCartridgeState::LoadedManifest {
            available_banks: banks,
        };
        Ok(())
    }

    pub fn set_trace_jsonl(&mut self, path: &Path) -> Result<()> {
        self.trace_file = Some(
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .map_err(|source| WorkerLaunchError::TraceOpenFailed {
                    path: path.to_path_buf(),
                    source,
                })?,
        );
        Ok(())
    }
    pub fn clear_trace_jsonl(&mut self) {
        self.trace_file = None;
    }
    pub fn advance_trace_task_id(&mut self) {
        self.trace_task_id += 1;
    }

    pub fn trace_record(&mut self, mut record: serde_json::Value) -> Result<()> {
        if let Some(file) = &mut self.trace_file {
            record["task_id"] = self.trace_task_id.into();
            record["provenance"] = serde_json::to_value(&self.provenance)?;
            serde_json::to_writer(&mut *file, &record)?;
            file.write_all(b"\n")?;
            file.flush()?;
        }
        Ok(())
    }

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
            CartridgeBank::Base
            | CartridgeBank::OrientTrunk
            | CartridgeBank::ExoRole(_)
            | CartridgeBank::ExoPlan(_)
            | CartridgeBank::ExoPayload(_)
            | CartridgeBank::PrefillSegment(_) => None,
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

    pub fn generate_turn_streaming_with_grammar_cancellable<G: PayloadGrammarAutomaton + ?Sized>(
        &mut self,
        max_tokens_per_turn: usize,
        grammar: &G,
        cancel_requested: Option<&AtomicBool>,
        on_event: impl FnMut(&RelayStreamEvent),
    ) -> Result<CompletedRelayTurn<QwenChatMlProtocol>> {
        let capture = self.default_capture.clone();
        let (completed, _) = drive_single_relay_turn(
            self,
            0,
            max_tokens_per_turn,
            grammar,
            &capture,
            cancel_requested,
            on_event,
        )?;
        Ok(completed)
    }

    pub fn generate_turn_streaming_with_grammar<G: PayloadGrammarAutomaton + ?Sized>(
        &mut self,
        max_tokens_per_turn: usize,
        grammar: &G,
        on_event: impl FnMut(&RelayStreamEvent),
    ) -> Result<CompletedRelayTurn<QwenChatMlProtocol>> {
        self.generate_turn_streaming_with_grammar_cancellable(
            max_tokens_per_turn,
            grammar,
            None,
            on_event,
        )
    }

    pub fn prefill_observation_chunk(
        &mut self,
        obs_chunk: ObservationWireChunk,
    ) -> Result<(CartridgeBank, Vec<u32>)> {
        let bank =
            self.resolve_runtime_bank(CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs));
        let capture = self.default_capture.clone();
        let out = <Self as WorkerTransport>::prefill(
            self,
            bank,
            PenOwner::HarnessPen,
            obs_chunk.into_lotl(),
            KvPrefillDisposition::AppendIntraTurnKv,
            &capture,
        )?;
        Ok((bank, out.token_ids))
    }

    pub fn prefill_observation<Obs: EpisodeObservation>(
        &mut self,
        _route: RouteTag,
        obs: &Obs,
    ) -> Result<Vec<u32>> {
        let obs_chunk = obs.format_wire_chunk().map_err(RuntimeError::DomainEnv)?;
        let (_bank, tids) = self.prefill_observation_chunk(obs_chunk)?;
        Ok(tids)
    }
}
