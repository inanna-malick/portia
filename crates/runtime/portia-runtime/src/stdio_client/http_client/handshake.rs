//! Cartridge mounting and measured worker identity.

use super::HttpInklingWorkerClient;
use crate::error::{Result, RuntimeError, WorkerFatalError, WorkerLaunchError};
use crate::stdio_client::mount_state::{MountedCartridgeState, RuntimeProvenance};
use crate::stdio_client::protocol::{WorkerRequest, WorkerResponse};
use portia_arch::model_identity::verify_measured_worker_hello;
use portia_arch::model_identity::{normalize_model_identifier, resolve_model_family};
use std::path::Path;

impl HttpInklingWorkerClient {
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
        reply: WorkerResponse,
    ) -> Result<()> {
        let WorkerResponse::RuntimeMetadata {
            mut provenance, available_banks, executable_ready,
            frontier_max_batch_size, worker_pid, mount_epoch, ..
        } = reply else {
            return Err(WorkerLaunchError::HandshakeProtocolMismatch {
                detail: format!("{reply:?}")
            }.into());
        };
        if self.mount_epoch.is_some() && self.mount_epoch != mount_epoch {
            return Err(RuntimeError::StaleMountEpoch {
                message: format!("handshake changed from {:?} to {mount_epoch:?}", self.mount_epoch)
            });
        }
        if self.worker_pid.is_some() && self.worker_pid != worker_pid {
            return Err(WorkerLaunchError::MeasuredHelloMismatch {
                detail: "runtime metadata came from another resident process".into(),
            }.into());
        }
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
        self.mount_epoch = mount_epoch;
        self.worker_pid = worker_pid;
        self.frontier_max_batch_size = frontier_max_batch_size;
        self.executable_ready = executable_ready;
        self.remote_cartridge_path.clone_from(&provenance.cartridge_path);
        self.provenance = provenance;
        Ok(())
    }

    pub fn handshake_runtime_metadata(&mut self, requested_model: &str) -> Result<()> {
        let reply = self.query_http_worker_on_slot(None, &WorkerRequest::RuntimeMetadata {
            include_installed_substrate: false,
        })?;
        self.apply_handshake_metadata(requested_model, reply)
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
                frontier_max_batch_size, worker_pid, mount_epoch,
                ..
            } => {
                let observed = (|| -> Result<MountedCartridgeState> {
                    if let Some(previous) = self.mount_epoch {
                        if mount_epoch.is_none() || previous.checked_add(1) != mount_epoch {
                            return Err(WorkerFatalError::ProtocolMismatch(format!(
                                "reload from mount epoch {previous} returned {mount_epoch:?}"
                            )).into());
                        }
                    }
                    if (provenance.measured_hello.is_some() || provenance.bank_release.is_some()) && !executable_ready {
                        return Err(WorkerLaunchError::MeasuredHelloMismatch { detail: "HTTP worker reported executable_ready=false".into() }.into());
                    }
                    self.verify_measured_hello_if_present(requested_model, &provenance)?;
                    if let Some(previous) = &self.provenance.measured_hello {
                        if provenance.measured_hello.as_ref().is_none_or(|hello|
                            hello.config_sha256 != previous.config_sha256 ||
                            hello.tokenizer_sha256 != previous.tokenizer_sha256 ||
                            hello.canonical_model_family != previous.canonical_model_family)
                            || self.worker_pid.is_some() && self.worker_pid != worker_pid {
                            return Err(WorkerLaunchError::MeasuredHelloMismatch {
                                detail: "bank reload changed the resident checkpoint or process".into()
                            }.into());
                        }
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
                    if let MountedCartridgeState::LoadedManifest { available_banks: expected } = expected_mount {
                        if provenance.measured_hello.is_some() && expected != &available_banks {
                            return Err(WorkerFatalError::ProtocolMismatch("reloaded bank inventory differs from manifest".into()).into());
                        }
                    }
                    expected_mount.observe(&provenance, available_banks)
                })().inspect_err(|err| { self.core.record_poison(&err.to_string()); })?;
                self.mounted_cartridge = observed;
                self.manifest_mode_grammars.clear();
                provenance.requested_model = requested_model.to_owned();
                self.default_dirty.store(false, std::sync::atomic::Ordering::Relaxed);
                super::http_policy::lock_unpoisoned(&self.owned_kv_slots).clear();
                super::http_policy::lock_unpoisoned(&self.core.active_slots_registry).clear();
                self.mount_epoch = mount_epoch;
                self.worker_pid = worker_pid;
                self.frontier_max_batch_size = frontier_max_batch_size;
                self.executable_ready = executable_ready;
                self.remote_cartridge_path.clone_from(&provenance.cartridge_path);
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

    pub(in crate::stdio_client) fn sync_resolved_cartridge(
        &mut self,
        model: &str,
        resolved: &crate::stdio_client::launch::ResolvedWorkerCartridge,
    ) -> Result<()> {
        let expected = resolved.mounted_cartridge_state();
        if self.provenance.cartridge_sha256 != resolved.expected_sha256
            || self.provenance.cartridge_mounted != resolved.expected_mounted
        {
            if let Some(path) = &resolved.resolved_path {
                let uploaded = self.ensure_blob_uploaded(path)?;
                if Some(&uploaded) != resolved.expected_sha256.as_ref() {
                    return Err(WorkerLaunchError::CartridgeChangedDuringHandshake.into());
                }
            }
            self.reload_checked(model, resolved.expected_sha256.clone(), &expected)?;
        }
        if self.provenance.cartridge_sha256 != resolved.expected_sha256
            || self.provenance.cartridge_mounted != resolved.expected_mounted
            || self.provenance.bank_release.as_deref() != resolved.inspected.bank_release()
            || (self.provenance.measured_hello.is_some() && self.mounted_cartridge != expected)
        {
            return Err(WorkerLaunchError::CartridgeChangedDuringHandshake.into());
        }
        self.mounted_cartridge = expected;
        self.manifest_mode_grammars.clone_from(&resolved.mode_grammars);
        self.provenance.cartridge_path = resolved.report_cartridge_path();
        Ok(())
    }
}
