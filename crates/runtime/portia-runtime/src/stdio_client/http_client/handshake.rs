//! Cartridge mounting and measured worker identity.

use super::HttpInklingWorkerClient;
use crate::error::{Result, RuntimeError, WorkerFatalError, WorkerLaunchError};
use crate::stdio_client::mount_state::{MountedCartridgeState, RuntimeProvenance};
use crate::stdio_client::protocol::{WorkerRequest, WorkerResponse};
use portia_arch::model_identity::verify_measured_worker_hello;
use portia_arch::model_identity::{normalize_model_identifier, resolve_model_family};
use portia_core::{CartridgeBank, CartridgeRequestSpec};
use std::collections::BTreeSet;
use std::path::Path;

impl HttpInklingWorkerClient {
    pub fn load_manifest_from_cartridge_path(
        &mut self,
        cartridge_path: Option<&Path>,
    ) -> Result<()> {
        let Some(cartridge_path) = cartridge_path else {
            self.mounted_cartridge = MountedCartridgeState::UnpatchedBaseTrunk;
            self.manifest_mode_grammars.clear();
            return Ok(());
        };
        let resolved =
            crate::stdio_client::launch::resolve_explicit_cartridge_against_roots(cartridge_path);
        let inspected = crate::stdio_client::pipes::load_inspected_manifest(&resolved)?;
        self.mounted_cartridge = MountedCartridgeState::from_inspected(&inspected);
        self.manifest_mode_grammars = match inspected {
            portia_arch::model_identity::InspectedCartridge::UnpatchedBase { .. } => {
                Default::default()
            }
            portia_arch::model_identity::InspectedCartridge::Layer { manifest, .. } => {
                manifest.mode_grammars
            }
            portia_arch::model_identity::InspectedCartridge::Site { manifest, .. } => {
                manifest.mode_grammars
            }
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
        self.mounted_cartridge = self
            .mounted_cartridge
            .observe(&provenance, available_banks)?;
        self.executable_ready = executable_ready;
        self.provenance = provenance;
        Ok(())
    }

    pub fn handshake_runtime_metadata(&mut self, requested_model: &str) -> Result<()> {
        match self.query_http_worker_on_slot(None, &WorkerRequest::RuntimeMetadata { include_installed_substrate: false })? {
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

    pub fn try_handshake_runtime_metadata(&mut self, requested_model: &str) -> Result<bool> {
        match self.send_raw_rpc_on_slot(None, &WorkerRequest::RuntimeMetadata { include_installed_substrate: false }) {
            Ok(WorkerResponse::RuntimeMetadata {
                provenance,
                available_banks,
                executable_ready,
                ..
            }) => {
                self.apply_handshake_metadata(
                    requested_model,
                    provenance,
                    available_banks,
                    executable_ready,
                )?;
                Ok(true)
            }
            Err(err @ RuntimeError::WorkerFatal(WorkerFatalError::WorkerPoisoned { .. })) => {
                Err(err)
            }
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
        self.reload_checked(
            requested_model,
            cartridge_blob_sha256,
            &MountedCartridgeState::ShellWorkerAllBanks,
        )
    }

    fn reload_checked(
        &mut self,
        requested_model: &str,
        cartridge_blob_sha256: Option<String>,
        expected_mount: &MountedCartridgeState,
    ) -> Result<()> {
        let req = WorkerRequest::ReloadCartridgeBundle {
            cartridge_blob_sha256: cartridge_blob_sha256.clone(),
        };
        match self.send_raw_rpc_on_slot(None, &req)? {
            WorkerResponse::RuntimeMetadata {
                mut provenance,
                available_banks,
                executable_ready,
                ..
            } => {
                let observed = (|| -> Result<MountedCartridgeState> {
                    if (provenance.measured_hello.is_some() || provenance.bank_release.is_some()) && !executable_ready {
                        return Err(WorkerLaunchError::MeasuredHelloMismatch { detail: "HTTP worker reported executable_ready=false".into() }.into());
                    }
                    self.verify_measured_hello_if_present(requested_model, &provenance)?;
                    if let Some(previous) = &self.provenance.measured_hello {
                        let resident = provenance.measured_hello.as_ref()
                            .and_then(|hello| hello.resident_pin_sha256.as_ref());
                        if previous.resident_pin_sha256.as_ref() != resident {
                            return Err(WorkerLaunchError::MeasuredHelloMismatch {
                                detail: "bank reload changed the resident recurrent register".into(),
                            }.into());
                        }
                    }
                    if provenance.cartridge_sha256 != cartridge_blob_sha256 {
                        return Err(WorkerLaunchError::CartridgeChangedDuringHandshake.into());
                    }
                    if cartridge_blob_sha256.is_none() {
                        if provenance.cartridge_mounted || provenance.bank_release.is_some() || !available_banks.is_empty() {
                            return Err(WorkerFatalError::ProtocolMismatch("unmount left an active cartridge".into()).into());
                        }
                        return MountedCartridgeState::UnpatchedBaseTrunk.observe(&provenance, available_banks);
                    }
                    expected_mount.observe(&provenance, available_banks)
                })().inspect_err(|err| { self.core.record_poison(&err.to_string()); })?;
                self.mounted_cartridge = observed;
                self.manifest_mode_grammars.clear();
                provenance.requested_model = requested_model.to_owned();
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
                if self.provenance.cartridge_mounted || self.provenance.cartridge_sha256.is_some() {
                    self.reload_cartridge_bundle(requested_model, None)?;
                }
                self.load_manifest_from_cartridge_path(None)?;
                Ok(())
            }
            CartridgeRequestSpec::ExplicitFile(cartridge_path) => {
                let resolved =
                    crate::stdio_client::launch::resolve_explicit_cartridge_against_roots(
                        cartridge_path,
                    );
                let inspected = crate::stdio_client::pipes::load_inspected_manifest(&resolved)?;
                let expected_mount = MountedCartridgeState::from_inspected(&inspected);
                let local_sha = inspected
                    .provenance()
                    .cartridge_sha256
                    .as_ref()
                    .ok_or(WorkerLaunchError::CartridgeChangedDuringHandshake)?;
                if self.provenance.cartridge_sha256.as_ref() == Some(local_sha) {
                    if self.provenance.bank_release.as_deref() != inspected.bank_release() {
                        return Err(WorkerLaunchError::CartridgeChangedDuringHandshake.into());
                    }
                    self.mounted_cartridge = expected_mount;
                } else {
                    let uploaded_sha = self.ensure_blob_uploaded(&resolved)?;
                    if uploaded_sha != *local_sha {
                        return Err(WorkerLaunchError::CartridgeChangedDuringHandshake.into());
                    }
                    self.reload_checked(requested_model, Some(uploaded_sha), &expected_mount)?;
                }
                self.manifest_mode_grammars = match inspected {
                    portia_arch::model_identity::InspectedCartridge::UnpatchedBase { .. } => {
                        Default::default()
                    }
                    portia_arch::model_identity::InspectedCartridge::Layer { manifest, .. } => {
                        manifest.mode_grammars
                    }
                    portia_arch::model_identity::InspectedCartridge::Site { manifest, .. } => {
                        manifest.mode_grammars
                    }
                };
                Ok(())
            }
            CartridgeRequestSpec::AutoDefaultForModel => Ok(()),
        }
    }
}
