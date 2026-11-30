//! Cartridge mounting and measured worker identity.

use super::HttpInklingWorkerClient;
use crate::error::{Result, RuntimeError, WorkerFatalError, WorkerLaunchError};
use crate::stdio_client::mount_state::{
    is_unpatched_base_or_stock_sentinel, MountedCartridgeState, RuntimeProvenance,
};
use crate::stdio_client::protocol::{WorkerRequest, WorkerResponse};
use portia_arch::model_identity::{normalize_model_identifier, resolve_model_family};
use portia_arch::model_identity::verify_measured_worker_hello;
use portia_core::{CartridgeBank, CartridgeRequestSpec};
use std::collections::BTreeSet;
use std::path::Path;

impl HttpInklingWorkerClient {
    pub fn load_manifest_from_cartridge_path(&mut self, cartridge_path: &Path) -> Result<()> {
        if is_unpatched_base_or_stock_sentinel(cartridge_path) {
            self.mounted_cartridge = MountedCartridgeState::UnpatchedBaseTrunk;
            self.manifest_mode_grammars.clear();
            return Ok(());
        }
        let resolved =
            crate::stdio_client::launch::resolve_explicit_cartridge_against_roots(cartridge_path);
        let (grammars, banks) =
            crate::stdio_client::pipes::load_manifest_mode_grammars_and_banks(&resolved)?;
        self.manifest_mode_grammars = grammars;
        self.mounted_cartridge = MountedCartridgeState::LoadedManifest {
            available_banks: banks,
        };
        Ok(())
    }

    #[must_use]
    pub fn is_executable_ready(&self) -> bool {
        self.executable_ready && self.core.poisoned_reason.get().is_none()
    }

    fn verify_measured_hello_if_present(
        &self,
        requested_model: &str,
        provenance: &RuntimeProvenance,
    ) -> Result<()> {
        if let Some(ref hello) = provenance.measured_hello {
            let mut expected = self.provenance.clone();
            if expected.resolved_model_family.is_none() && !requested_model.trim().is_empty() {
                let norm_req = normalize_model_identifier(requested_model);
                expected.resolved_model_family =
                    resolve_model_family(&norm_req, None).ok().flatten();
            }
            let is_remote = super::is_remote_http_worker_url(&self.endpoint_url());
            let local_dir = (!is_remote)
                .then(|| Path::new(requested_model.trim()))
                .filter(|p| p.is_dir());
            verify_measured_worker_hello(hello, &expected, local_dir).map_err(|err| {
                WorkerLaunchError::MeasuredHelloMismatch {
                    detail: format!("{err:#}"),
                }
            })?;
        }
        Ok(())
    }

    fn apply_handshake_metadata(
        &mut self,
        requested_model: &str,
        mut provenance: RuntimeProvenance,
        available_banks: BTreeSet<CartridgeBank>,
        executable_ready: bool,
    ) -> Result<()> {
        if self.provenance.cartridge_sha256.is_some()
            && provenance.cartridge_sha256.is_some()
            && provenance.cartridge_sha256 != self.provenance.cartridge_sha256
        {
            return Err(WorkerLaunchError::CartridgeChangedDuringHandshake.into());
        }
        if provenance.measured_hello.is_some() && !executable_ready {
            self.executable_ready = false;
            return Err(WorkerLaunchError::MeasuredHelloMismatch {
                detail: "HTTP worker reported executable_ready=false".to_string(),
            }
            .into());
        }
        self.verify_measured_hello_if_present(requested_model, &provenance)?;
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

    pub fn handshake_runtime_metadata(&mut self, requested_model: &str) -> Result<()> {
        match self.query_http_worker_on_slot(None, &WorkerRequest::RuntimeMetadata)? {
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

    pub fn try_handshake_runtime_metadata(&mut self, requested_model: &str) -> Result<bool> {
        match self.send_raw_rpc_on_slot(None, &WorkerRequest::RuntimeMetadata) {
            Ok(WorkerResponse::RuntimeMetadata {
                provenance,
                available_banks,
                executable_ready,
            }) => {
                self.apply_handshake_metadata(
                    requested_model,
                    provenance,
                    available_banks,
                    executable_ready,
                )?;
                Ok(true)
            }
            Err(err @ RuntimeError::WorkerFatal(WorkerFatalError::WorkerPoisoned { .. })) => Err(err),
            Ok(_) | Err(_) => Ok(false),
        }
    }

    /// Hot-swap or unmount (`cartridge_blob_sha256: None`) the active sidecar cartridge bundle on
    /// the resident HTTP worker and apply its refreshed `RuntimeMetadata`.
    pub fn reload_cartridge_bundle(
        &mut self,
        requested_model: &str,
        cartridge_blob_sha256: Option<String>,
    ) -> Result<()> {
        let req = WorkerRequest::ReloadCartridgeBundle {
            cartridge_blob_sha256: cartridge_blob_sha256.clone(),
        };
        match self.send_raw_rpc_on_slot(None, &req)? {
            WorkerResponse::RuntimeMetadata {
                mut provenance,
                available_banks,
                executable_ready,
            } => {
                if provenance.measured_hello.is_some() && !executable_ready {
            self.executable_ready = false;
            return Err(WorkerLaunchError::MeasuredHelloMismatch {
                detail: "HTTP worker reported executable_ready=false".to_string(),
            }
            .into());
        }
        self.verify_measured_hello_if_present(requested_model, &provenance)?;
                provenance.requested_model = requested_model.to_string();
                if cartridge_blob_sha256.is_none() {
                    if provenance.cartridge_mounted {
                        return Err(WorkerFatalError::ProtocolMismatch(
                            "ReloadCartridgeBundle(None) returned cartridge_mounted == true"
                                .to_string(),
                        )
                        .into());
                    }
                    self.mounted_cartridge = MountedCartridgeState::UnpatchedBaseTrunk;
                    self.manifest_mode_grammars.clear();
                } else {
                    self.mounted_cartridge =
                        MountedCartridgeState::LoadedManifest { available_banks };
                }
                self.executable_ready = executable_ready;
                self.provenance = provenance;
                Ok(())
            }
            WorkerResponse::UnknownOp { .. } => Err(WorkerFatalError::ProtocolMismatch(format!(
                "remote HTTP worker does not support `reload_cartridge_bundle` (requested blob={cartridge_blob_sha256:?}, remote cartridge_sha256={:?})",
                self.provenance.cartridge_sha256
            ))
            .into()),
            WorkerResponse::Error { message, .. } => {
                Err(WorkerFatalError::RemoteWorkerError { message }.into())
            }
            other => Err(WorkerLaunchError::HandshakeProtocolMismatch {
                detail: format!("unexpected ReloadCartridgeBundle response: {other:?}"),
            }
            .into()),
        }
    }

    /// Synchronize a resolved [`CartridgeRequestSpec`] against the remote HTTP worker's mounted
    /// `RuntimeProvenance`, sending `ReloadCartridgeBundle(None)` on
    /// [`CartridgeRequestSpec::UnpatchedBase`] strictly when a global cartridge is currently
    /// mounted (`cartridge_mounted || cartridge_sha256.is_some()`, preserving warm episode KV slots
    /// across `flight resume/fork/deflate/xray` and `--jobs N` sweeps when already unmounted), and
    /// uploading via `/blobs/{sha256}` + `ReloadCartridgeBundle(Some(sha))` on
    /// [`CartridgeRequestSpec::ExplicitFile`] digest mismatches.
    pub fn sync_cartridge_spec_over_http(
        &mut self,
        requested_model: &str,
        spec: &CartridgeRequestSpec,
    ) -> Result<()> {
        match spec {
            CartridgeRequestSpec::UnpatchedBase => {
                self.load_manifest_from_cartridge_path(Path::new("none"))?;
                if self.provenance.cartridge_mounted || self.provenance.cartridge_sha256.is_some() {
                    self.reload_cartridge_bundle(requested_model, None)?;
                    if self.provenance.cartridge_mounted {
                        return Err(WorkerFatalError::ProtocolMismatch(
                            "HTTP worker remained cartridge_mounted == true when unpatched base was requested"
                                .to_string(),
                        )
                        .into());
                    }
                }
                Ok(())
            }
            CartridgeRequestSpec::ExplicitFile(cartridge_path) => {
                if is_unpatched_base_or_stock_sentinel(cartridge_path) {
                    return self.sync_cartridge_spec_over_http(
                        requested_model,
                        &CartridgeRequestSpec::UnpatchedBase,
                    );
                }
                let resolved =
                    crate::stdio_client::launch::resolve_explicit_cartridge_against_roots(
                        cartridge_path,
                    );
                self.load_manifest_from_cartridge_path(&resolved)?;
                let (local_sha, _) = self
                    .core
                    .blob_client
                    .compute_cached_file_sha256(&resolved)?;
                if self.provenance.cartridge_sha256.as_deref() != Some(local_sha.as_str()) {
                    let uploaded_sha = self.ensure_blob_uploaded(&resolved)?;
                    debug_assert_eq!(uploaded_sha, local_sha);
                    self.reload_cartridge_bundle(requested_model, Some(local_sha.clone()))?;
                    if self.provenance.cartridge_sha256.as_deref() != Some(local_sha.as_str()) {
                        return Err(WorkerFatalError::ProtocolMismatch(format!(
                            "HTTP worker cartridge_sha256 ({:?}) still mismatches local {:?} ({local_sha}) after reload_cartridge_bundle",
                            self.provenance.cartridge_sha256, resolved
                        ))
                        .into());
                    }
                }
                Ok(())
            }
            CartridgeRequestSpec::AutoDefaultForModel => Ok(()),
        }
    }

    /// Synchronize an explicit `--cartridge` path (`none`, `stock`, or local JSON manifest) against
    /// the remote HTTP worker's mounted `RuntimeProvenance`.
    pub fn sync_cartridge_over_http(
        &mut self,
        requested_model: &str,
        cartridge_path: &Path,
    ) -> Result<()> {
        let spec = CartridgeRequestSpec::from_optional_cli_path(Some(cartridge_path));
        self.sync_cartridge_spec_over_http(requested_model, &spec)
    }
}
