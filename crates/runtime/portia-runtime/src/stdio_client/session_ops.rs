//! Ergonomic single-token, chunk-prefill, and single-layer activation-trace helpers on
//! [`StdioQwenWorkerClient`] delegating directly to [`WorkerTransport`].

use super::launch::resolve_explicit_cartridge_against_roots;
use super::mount_state::{
    MountedCartridgeState, RuntimeProvenance,
};
use super::protocol::{CaptureRequest, WorkerRequest, WorkerResponse, WorkerTransport};
use super::StdioQwenWorkerClient;
use crate::episode::drive_single_relay_turn;
use crate::error::{Result, WorkerLaunchError};
use portia_arch::model_identity::{normalize_model_identifier, resolve_model_family};
use portia_arch::model_identity::{verify_measured_worker_hello, InspectedCartridge};
use portia_arch::wire::deployment::InstalledSubstrate;
use portia_core::relay::protocol::QwenChatMlProtocol;
use portia_core::relay::{BankResolutionPolicy, CompletedRelayTurn, RelayPhase, RelayStreamEvent};
use portia_core::{
    CartridgeBank, KvPrefillDisposition, NormalizedWireChunk,
    PayloadGrammarAutomaton, PenOwner,
};
use std::collections::BTreeSet;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::AtomicBool;

#[derive(Default)]
pub(super) struct StdioTrace {
    file: Option<std::fs::File>,
    task_id: u64,
}

impl StdioTrace {
    pub(super) fn set_path(&mut self, path: &Path) -> Result<()> {
        self.file = Some(std::fs::OpenOptions::new().create(true).append(true).open(path)
            .map_err(|source| WorkerLaunchError::TraceOpenFailed { path: path.to_owned(), source })?);
        Ok(())
    }

    pub(super) fn clear(&mut self) {
        self.file = None;
    }

    pub(super) fn advance(&mut self) {
        self.task_id += 1;
    }

    pub(super) fn record(&mut self, mut record: serde_json::Value, provenance: &RuntimeProvenance) -> Result<()> {
        if let Some(file) = &mut self.file {
            record["task_id"] = self.task_id.into();
            record["provenance"] = serde_json::to_value(provenance)?;
            serde_json::to_writer(&mut *file, &record)?;
            file.write_all(b"\n")?;
            file.flush()?;
        }
        Ok(())
    }
}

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
        self.mounted_cartridge = self.mounted_cartridge.observe(&provenance, available_banks)?;
        self.executable_ready = executable_ready;
        self.provenance = provenance;
        Ok(())
    }

    /// Fetch the loaded worker tokenizer without exceeding the stdio frame limit.
    pub fn effective_tokenizer_json(&mut self) -> Result<Vec<u8>> {
        let expected = self.provenance.effective_tokenizer_sha256.clone();
        collect_tokenizer(expected, |req| self.query_stdio_worker(req))
    }

    pub fn handshake_runtime_metadata(&mut self, requested_model: &str) -> Result<()> {
        match self.query_stdio_worker(&WorkerRequest::RuntimeMetadata { include_installed_substrate: false })? {
            WorkerResponse::RuntimeMetadata {
                provenance,
                available_banks,
                executable_ready,
                ..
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

    /// Ask the resident worker for the content identity of the checkpoint it loaded. This is
    /// an opt-in full shard measurement and does not advance the active KV slot.
    pub fn measured_installed_substrate(&mut self) -> Result<InstalledSubstrate> {
        let reply = self.query_stdio_worker(&WorkerRequest::RuntimeMetadata {
            include_installed_substrate: true,
        })?;
        validate_substrate(reply, &self.provenance, &self.mounted_cartridge, self.executable_ready)
    }

    pub fn load_manifest_from_cartridge_path(&mut self, cartridge_path: Option<&Path>) -> Result<()> {
        match cartridge_path {
            None => {
                self.mounted_cartridge = MountedCartridgeState::UnpatchedBaseTrunk;
                self.manifest_mode_grammars.clear();
                self.provenance.cartridge_mounted = false;
                self.provenance.bank_release = None;
                self.provenance.cartridge_sha256 = None;
                self.provenance.cartridge_path = None;
                self.expected_handshake_cartridge = Some((false, None));
                Ok(())
            }
            Some(raw_path) => {
                let resolved = resolve_explicit_cartridge_against_roots(raw_path);
                if !resolved.exists() {
                    return Err(WorkerLaunchError::CartridgeNotFound { path: resolved }.into());
                }
                if !resolved.is_file() {
                    return Err(
                        WorkerLaunchError::CartridgeNotRegularFile { path: resolved }.into(),
                    );
                }
                let inspected = super::pipes::load_inspected_manifest(&resolved)?;
                let mount = MountedCartridgeState::from_inspected(&inspected);
                let sha = inspected.provenance().cartridge_sha256.clone();
                let release = inspected.provenance().bank_release.clone();
                let (grammars, mounted) = match inspected {
                    InspectedCartridge::UnpatchedBase { .. } => (Default::default(), false),
                    InspectedCartridge::Layer { manifest, .. } => {
                        let has_steered = !manifest.effective_steered_banks().is_empty();
                        (
                            manifest.mode_grammars,
                            release.is_some() || has_steered || !manifest.permanent_static.is_empty(),
                        )
                    }
                    InspectedCartridge::Site { manifest, .. } => {
                        let has_steered = !manifest.effective_steered_banks().is_empty();
                        (
                            manifest.mode_grammars,
                            release.is_some()
                                || has_steered
                                || !manifest.permanent_static.is_empty()
                                || !manifest.vocab_patches.is_empty(),
                        )
                    }
                };
                self.manifest_mode_grammars = grammars;
                self.mounted_cartridge = mount;
                self.provenance.bank_release = release;
                self.provenance.cartridge_mounted = mounted;
                self.provenance.cartridge_sha256 = sha.clone();
                self.provenance.cartridge_path = Some(resolved.display().to_string());
                self.expected_handshake_cartridge = Some((mounted, sha));
                Ok(())
            }
        }
    }

    pub fn set_trace_jsonl(&mut self, path: &Path) -> Result<()> {
        self.trace.set_path(path)
    }
    pub fn clear_trace_jsonl(&mut self) {
        self.trace.clear();
    }
    pub fn advance_trace_task_id(&mut self) {
        self.trace.advance();
    }

    pub fn trace_record(&mut self, record: serde_json::Value) -> Result<()> {
        self.trace.record(record, &self.provenance)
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
            | CartridgeBank::ThinkingStance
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
        let out = <Self as WorkerTransport>::sample_token(self, bank, pen, phase, None, None, None)?;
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
        decode_policy: crate::TurnDecodePolicy,
        grammar: &G,
        cancel_requested: Option<&AtomicBool>,
        on_event: impl FnMut(&RelayStreamEvent),
    ) -> Result<CompletedRelayTurn<QwenChatMlProtocol>> {
        let capture = self.default_capture.clone();
        let (completed, _) = drive_single_relay_turn(
            self,
            0,
            decode_policy,
            grammar,
            &capture,
            cancel_requested,
            on_event,
        )?;
        Ok(completed)
    }

    pub fn generate_turn_streaming_with_grammar<G: PayloadGrammarAutomaton + ?Sized>(
        &mut self,
        decode_policy: crate::TurnDecodePolicy,
        grammar: &G,
        on_event: impl FnMut(&RelayStreamEvent),
    ) -> Result<CompletedRelayTurn<QwenChatMlProtocol>> {
        self.generate_turn_streaming_with_grammar_cancellable(
            decode_policy,
            grammar,
            None,
            on_event,
        )
    }
}


pub(super) fn collect_tokenizer(
    expected: Option<String>,
    mut query: impl FnMut(&WorkerRequest) -> Result<WorkerResponse>,
) -> Result<Vec<u8>> {
    use crate::error::WorkerFatalError::ProtocolMismatch;
    use sha2::{Digest, Sha256};
    const CHUNK: usize = 512 * 1024;
    const MAX_BYTES: usize = 128 * 1024 * 1024;
    let expected = expected.ok_or_else(|| {
        ProtocolMismatch("capture worker did not identify its effective tokenizer".into())
    })?;
    let mut bytes = Vec::new();
    let mut length = None;
    loop {
        let offset = bytes.len();
        let reply = query(&WorkerRequest::EffectiveTokenizerChunk { offset })?;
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

pub(super) fn validate_substrate(
    reply: WorkerResponse,
    expected: &RuntimeProvenance,
    mounted: &MountedCartridgeState,
    ready: bool,
) -> Result<InstalledSubstrate> {
    let mismatch = |detail: &str| WorkerLaunchError::MeasuredHelloMismatch {
        detail: detail.into(),
    };
    let WorkerResponse::RuntimeMetadata {
        mut provenance,
        available_banks,
        executable_ready: true,
        installed_substrate: Some(installed),
        ..
    } = reply else {
        return Err(mismatch("capture requires an executable worker with an installed substrate receipt").into());
    };
    // Handshake normalizes this one caller-side label, which can be a remote launch alias.
    provenance.requested_model.clone_from(&expected.requested_model);
    let inventory_matches = match mounted {
        MountedCartridgeState::UnpatchedBaseTrunk => available_banks.is_empty(),
        MountedCartridgeState::LoadedManifest { available_banks: expected } => &available_banks == expected,
        MountedCartridgeState::Released(release) => {
            available_banks == release.routing.steered_banks && installed == release.installed_substrate
        }
        MountedCartridgeState::ShellWorkerAllBanks => false,
    };
    if !ready || !provenance.actual_model_loaded
        || provenance.model_mismatch_override || &provenance != expected || !inventory_matches
    {
        return Err(mismatch("capture worker identity or bank inventory differs from its measured handshake").into());
    }
    let hello = provenance.measured_hello.as_ref()
        .ok_or_else(|| mismatch("capture worker lacks measured hello"))?;
    let valid_sha = portia_core::provenance::is_valid_sha256_hex;
    if !provenance.effective_tokenizer_sha256.as_deref().is_some_and(valid_sha)
        || (provenance.cartridge_mounted && (!provenance.cartridge_sha256.as_deref().is_some_and(valid_sha)
            || !hello.mounted_banks_sha256.as_deref().is_some_and(valid_sha)))
        || installed.files.get("config.json") != Some(&hello.config_sha256)
        || installed.worker_tokenizer_sha256 != hello.tokenizer_sha256
        || installed.base_intermediate_size != hello.intermediate_size
    {
        return Err(mismatch("installed substrate differs from the loaded checkpoint, tokenizer or cartridge").into());
    }
    installed.validate().map_err(|e| mismatch(&e.to_string()))?;
    Ok(installed)
}
