//! Ergonomic single-token, chunk-prefill, and single-layer activation-trace helpers on
//! [`StdioQwenWorkerClient`] delegating directly to [`WorkerTransport`].

use super::launch::resolve_explicit_cartridge_against_roots;
use super::mount_state::{
    is_unpatched_base_or_stock_sentinel, MountedCartridgeState, RuntimeProvenance,
};
use super::protocol::{CaptureRequest, WorkerRequest, WorkerResponse, WorkerTransport};
use super::StdioQwenWorkerClient;
use crate::episode::drive_single_relay_turn;
use crate::error::{Result, RuntimeError, WorkerLaunchError};
use portia_arch::model_identity::{normalize_model_identifier, resolve_model_family, WorkerLaunchOptions};
use portia_arch::model_identity::{inspect_cartridge, verify_measured_worker_hello, InspectedCartridge};
use portia_core::relay::protocol::QwenChatMlProtocol;
use portia_core::relay::{BankResolutionPolicy, CompletedRelayTurn, RelayPhase, RelayStreamEvent};
use portia_core::{
    CartridgeBank, CartridgeRequestSpec, KvPrefillDisposition, NormalizedWireChunk,
    PayloadGrammarAutomaton, PenOwner,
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
        executable_ready: bool,
    ) -> Result<()> {
        if let Some((expected_mounted, ref expected_sha)) = self.expected_handshake_cartridge {
            let actual_mounted = provenance.cartridge_mounted;
            let sha_matches = match (expected_sha.as_deref(), provenance.cartridge_sha256.as_deref())
            {
                (None, None) => true,
                (Some(exp), Some(act)) => exp.trim().eq_ignore_ascii_case(act.trim()),
                (Some(_), None) | (None, Some(_)) => false,
            };
            if actual_mounted != expected_mounted || !sha_matches {
                return Err(WorkerLaunchError::CartridgeHandshakeMismatch {
                    expected_mounted,
                    expected_sha256: expected_sha.clone(),
                    actual_mounted,
                    actual_sha256: provenance.cartridge_sha256.clone(),
                }
                .into());
            }
        } else if let Some(ref local_sha) = self.provenance.cartridge_sha256 {
            let sha_matches = provenance
                .cartridge_sha256
                .as_deref()
                .is_some_and(|act| act.trim().eq_ignore_ascii_case(local_sha.trim()));
            if !sha_matches {
                return Err(WorkerLaunchError::CartridgeChangedDuringHandshake.into());
            }
        }
        if self.last_explicit_executable_ready() == Some(false)
            || (provenance.measured_hello.is_some() && !executable_ready)
        {
            self.mark_unhealthy_poisoned();
            return Err(WorkerLaunchError::MeasuredHelloMismatch {
                detail: "worker reported executable_ready=false".to_string(),
            }
            .into());
        }
        if !self.provenance.model_mismatch_override && !provenance.model_mismatch_override {
            if let (Some(ref exp_ck), Some(ref act_ck)) = (
                &self.provenance.compatibility_key,
                &provenance.compatibility_key,
            ) {
                let env_dt = std::env::var("PORTIA_DTYPE")
                    .ok()
                    .and_then(|raw| portia_core::ComputeDtype::parse_canonical(&raw).ok());
                let adjusted_exp = match env_dt {
                    Some(dt) if dt != exp_ck.compute_dtype() => {
                        portia_core::CheckpointCompatibilityKey::new(
                            exp_ck.canonical_model_family(),
                            exp_ck.checkpoint_config_sha256(),
                            exp_ck.tokenizer_sha256(),
                            dt,
                            exp_ck.git_tree_digest().map(str::to_owned),
                        )
                        .ok()
                    }
                    _ => None,
                };
                let eff_exp = adjusted_exp.as_ref().unwrap_or(exp_ck);
                eff_exp.verify_compatible_with(act_ck).map_err(|err| {
                    WorkerLaunchError::MeasuredHelloMismatch {
                        detail: format!("compatibility_key mismatch: {err:#}"),
                    }
                })?;
            }
        }
        if let Some(ref hello) = provenance.measured_hello {
            let mut expected = self.provenance.clone();
            if expected.resolved_model_family.is_none() && !requested_model.trim().is_empty() {
                let norm_req = normalize_model_identifier(requested_model);
                expected.resolved_model_family =
                    resolve_model_family(&norm_req, None).ok().flatten();
            }
            let local_dir = (!self.is_remote())
                .then(|| Path::new(requested_model.trim()))
                .filter(|p| p.is_dir());
            verify_measured_worker_hello(hello, &expected, local_dir).map_err(|err| {
                WorkerLaunchError::MeasuredHelloMismatch {
                    detail: format!("{err:#}"),
                }
            })?;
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
                    .is_none_or(|p| is_unpatched_base_or_stock_sentinel(Path::new(p)))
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
        self.executable_ready = executable_ready;
        self.provenance = provenance;
        Ok(())
    }

    /// Fetch the loaded worker tokenizer without exceeding the stdio frame limit.
    pub fn effective_tokenizer_json(&mut self) -> Result<Vec<u8>> {
        use crate::error::WorkerFatalError::ProtocolMismatch;
        use sha2::{Digest, Sha256};
        const CHUNK: usize = 512 * 1024;
        const MAX_BYTES: usize = 128 * 1024 * 1024;
        let expected = self.provenance.effective_tokenizer_sha256.clone().ok_or_else(|| {
            ProtocolMismatch("capture worker did not identify its effective tokenizer".into())
        })?;
        let mut bytes = Vec::new();
        let mut length = None;
        loop {
            let offset = bytes.len();
            let reply = self.query_stdio_worker(&WorkerRequest::EffectiveTokenizerChunk { offset })?;
            let WorkerResponse::EffectiveTokenizerChunk { total_bytes, hex } = reply else {
                return Err(ProtocolMismatch("expected an effective_tokenizer_chunk response".into()).into());
            };
            if !(1..=MAX_BYTES).contains(&total_bytes) || offset >= total_bytes
                || length.replace(total_bytes).is_some_and(|last| last != total_bytes)
                || hex.len() != 2 * CHUNK.min(total_bytes - offset)
            {
                return Err(ProtocolMismatch(format!("invalid effective tokenizer chunk at byte {offset}")).into());
            }
            bytes.extend(hex::decode(hex).map_err(|e| ProtocolMismatch(format!("invalid tokenizer chunk hex: {e}")))?);
            if bytes.len() == total_bytes {
                break;
            }
        }
        let actual = format!("{:x}", Sha256::digest(&bytes));
        if actual != expected {
            return Err(ProtocolMismatch(format!("effective tokenizer SHA-256 mismatch: worker announced {expected}, received {actual}")).into());
        }
        Ok(bytes)
    }

    pub fn handshake_runtime_metadata(&mut self, requested_model: &str) -> Result<()> {
        match self.query_stdio_worker(&WorkerRequest::RuntimeMetadata)? {
            WorkerResponse::RuntimeMetadata {
                provenance,
                available_banks,
                executable_ready,
            } => self.apply_handshake_metadata(
                requested_model,
                provenance,
                available_banks,
                executable_ready,
            ),
            other => Err(WorkerLaunchError::HandshakeProtocolMismatch {
                detail: format!("{other:?}"),
            }
            .into()),
        }
    }

    pub fn load_manifest_from_cartridge_path(&mut self, cartridge_path: &Path) -> Result<()> {
        match CartridgeRequestSpec::from_optional_cli_path(Some(cartridge_path)) {
            CartridgeRequestSpec::UnpatchedBase | CartridgeRequestSpec::AutoDefaultForModel => {
                self.mounted_cartridge = MountedCartridgeState::UnpatchedBaseTrunk;
                self.manifest_mode_grammars.clear();
                self.provenance.cartridge_mounted = false;
                self.provenance.cartridge_sha256 = None;
                self.provenance.cartridge_path = None;
                self.expected_handshake_cartridge = Some((false, None));
                Ok(())
            }
            CartridgeRequestSpec::ExplicitFile(raw_path) => {
                let resolved = resolve_explicit_cartridge_against_roots(&raw_path);
                if !resolved.exists() {
                    return Err(WorkerLaunchError::CartridgeNotFound { path: resolved }.into());
                }
                if !resolved.is_file() {
                    return Err(
                        WorkerLaunchError::CartridgeNotRegularFile { path: resolved }.into(),
                    );
                }
                let opts = WorkerLaunchOptions {
                    allow_cartridge_model_mismatch: true,
                    ..Default::default()
                };
                let inspected = inspect_cartridge("unverified", &resolved, &opts).map_err(|e| {
                    RuntimeError::from(WorkerLaunchError::InvalidCartridgeManifest {
                        path: resolved.clone(),
                        detail: format!("{e:#}"),
                    })
                })?;
                let (grammars, banks, mounted, sha) = match inspected {
                    InspectedCartridge::UnpatchedBase { .. } => {
                        (std::collections::BTreeMap::new(), BTreeSet::new(), false, None)
                    }
                    InspectedCartridge::Layer {
                        provenance,
                        manifest,
                    } => {
                        let mounted =
                            !manifest.banks.is_empty() || !manifest.permanent_static.is_empty();
                        let banks = manifest
                            .banks
                            .keys()
                            .map(|k| k.bank())
                            .filter(|b| *b != CartridgeBank::Base)
                            .collect();
                        (
                            manifest.mode_grammars,
                            banks,
                            mounted,
                            provenance.cartridge_sha256,
                        )
                    }
                    InspectedCartridge::Site {
                        provenance,
                        manifest,
                    } => {
                        let mounted = !manifest.banks.is_empty()
                            || !manifest.permanent_static.is_empty()
                            || !manifest.vocab_patches.is_empty();
                        let banks = manifest
                            .banks
                            .keys()
                            .map(|k| k.bank())
                            .filter(|b| *b != CartridgeBank::Base)
                            .collect();
                        (
                            manifest.mode_grammars,
                            banks,
                            mounted,
                            provenance.cartridge_sha256,
                        )
                    }
                };
                self.manifest_mode_grammars = grammars;
                self.mounted_cartridge = MountedCartridgeState::LoadedManifest {
                    available_banks: banks,
                };
                self.provenance.cartridge_mounted = mounted;
                self.provenance.cartridge_sha256 = sha.clone();
                self.provenance.cartridge_path = Some(resolved.display().to_string());
                self.expected_handshake_cartridge = Some((mounted, sha));
                Ok(())
            }
        }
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

    #[must_use]
    pub fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        <Self as WorkerTransport>::bank_resolution_policy(self)
    }

    pub fn reset_session(&mut self) -> Result<()> {
        <Self as WorkerTransport>::reset_session(self)
    }

    /// Enable or disable default single-layer `pre_mlp` capture across prefill/consume RPCs.
    pub fn set_capture_layer(&mut self, layer: Option<usize>) {
        match layer {
            Some(l) => self.set_default_capture(CaptureRequest::pre_mlp(vec![l])),
            None => self.set_default_capture(CaptureRequest::none()),
        }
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
        let chunk = NormalizedWireChunk::normalize(text, inferred_mode);
        let out = <Self as WorkerTransport>::prefill(
            self,
            bank,
            pen,
            chunk,
            KvPrefillDisposition::AppendIntraTurnKv,
            &CaptureRequest::none(),
        )?;
        Ok(out.token_ids)
    }

    pub fn step_one_token(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        phase: RelayPhase,
    ) -> Result<(u32, String)> {
        let out = <Self as WorkerTransport>::sample_token(self, bank, pen, phase, None, None)?;
        for &tid in &out.token_ids {
            let _ = <Self as WorkerTransport>::consume_token(
                self,
                bank,
                pen,
                tid,
                &CaptureRequest::none(),
            )?;
        }
        Ok((out.token_id, out.token_piece))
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
}
