//! HTTP worker transport (`HttpInklingWorkerClient`) over `http://.../rpc` or `http://.../v1/rpc`
//! (e.g. `:18880` resident `InklingHttpDaemon`), scheme/remote detection helpers, and unified
//! [`ConfiguredWorkerClient`] sum type (`Alpha P0-7a`, `P2-1`, `Beta P1-4`).

use super::mount_state::{
    is_unpatched_base_cartridge_sentinel, MountedCartridgeState, RuntimeProvenance,
};
use super::pipes::{
    default_worker_rpc_timeout_with_flag, effective_timeout_for_request, merge_legacy_capture,
    prepare_remote_safe_deflated_siblings_request, prepare_remote_safe_turn_spec,
    SharedStdioWorkerHandle,
};
use super::protocol::{
    CaptureRequest, CapturedLayerState, ClonedKvSlotOutcome, ConsumeTokenOutcome,
    GeneratedDeflatedSiblingsOutcome, GeneratedSpanOutcome, InactiveSlotsPagedOutcome,
    PrefillOutcome, ReplayedSnapshotOutcome, SampledTokenOutcome, SplicedKvSlotOutcome,
    Visit48SidecarOutcome, WorkerRequest, WorkerResponse, WorkerTransport,
};
use super::StdioQwenWorkerClient;
use crate::error::{Result, RuntimeError, WorkerFatalError, WorkerLaunchError};
use portia_compiler::wire_layer::LayerMap;
use portia_core::coords::VisitStepIndex;
use portia_core::exo::{
    Collar4SpliceWireSpec, ExoDeflatedSiblingsRequest, KvSlotId, ReplaySuffixSpan, SnapshotId,
};
use portia_core::relay::protocol::ExoIsaTurnRequestSpec;
use portia_core::relay::{BankResolutionPolicy, RelayPhase};
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, LotlNormalizedWireChunk, Mode,
    PenOwner,
};
use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

/// Return `true` when `raw` uses an `http://` or `https://` worker endpoint scheme.
#[must_use]
pub fn is_http_worker_url(raw: &str) -> bool {
    let trimmed = raw.trim();
    trimmed
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case("http://"))
        || trimmed
            .get(..8)
            .is_some_and(|p| p.eq_ignore_ascii_case("https://"))
}

fn is_loopback_host(host: &str) -> bool {
    let clean = host.trim().trim_start_matches('[').trim_end_matches(']');
    clean.eq_ignore_ascii_case("localhost") || clean == "127.0.0.1" || clean == "::1"
}

/// Return `true` when `raw_url` points to a non-loopback remote HTTP worker host.
#[must_use]
pub fn is_remote_http_worker_url(raw_url: &str) -> bool {
    match reqwest::Url::parse(raw_url.trim()) {
        Ok(parsed) => parsed.host_str().is_none_or(|h| !is_loopback_host(h)),
        Err(_) => true,
    }
}

/// Return `true` when the configured worker runs on a remote filesystem (`--worker-cmd` shell/SSH
/// bridge, non-loopback `--worker-url`, or `PORTIA_REMOTE_WORKER=1`), requiring inline
/// `Visit41DeflationWireSpec::prior_whitened_vectors` instead of host-local `.safetensors` paths.
#[must_use]
pub fn is_remote_worker_target(worker_cmd: Option<&str>, worker_url: Option<&str>) -> bool {
    if std::env::var("PORTIA_REMOTE_WORKER")
        .ok()
        .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE"))
    {
        return true;
    }
    if let Some(url) = worker_url.map(str::trim).filter(|s| !s.is_empty()) {
        return is_remote_http_worker_url(url);
    }
    if let Some(cmd) = worker_cmd.map(str::trim).filter(|s| !s.is_empty()) {
        if is_http_worker_url(cmd) {
            return is_remote_http_worker_url(cmd);
        }
        return true;
    }
    false
}

/// Normalize a raw `http://` / `https://` worker URL into `(primary_rpc_url, fallback_rpc_url)`
/// supporting bare `:18880` origins, `/rpc`, and `/v1/rpc`.
pub fn normalize_worker_rpc_endpoints(raw_url: &str) -> Result<(String, Option<String>)> {
    let trimmed = raw_url.trim();
    let mut url = reqwest::Url::parse(trimmed).map_err(|err| {
        WorkerLaunchError::InvalidHttpWorkerUrl {
            url: trimmed.to_string(),
            detail: err.to_string(),
        }
    })?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err(WorkerLaunchError::InvalidHttpWorkerUrl {
            url: trimmed.to_string(),
            detail: format!("unsupported scheme {:?}; expected http or https", url.scheme()),
        }
        .into());
    }

    let path = url.path().to_string();
    if path.is_empty() || path == "/" {
        url.set_path("/rpc");
        let primary = url.to_string();
        url.set_path("/v1/rpc");
        let fallback = url.to_string();
        Ok((primary, Some(fallback)))
    } else if let Some(prefix) = path.strip_suffix("/v1/rpc") {
        let primary = url.to_string();
        let alt_path = if prefix.is_empty() {
            "/rpc".to_string()
        } else {
            format!("{prefix}/rpc")
        };
        url.set_path(&alt_path);
        Ok((primary, Some(url.to_string())))
    } else if let Some(prefix) = path.strip_suffix("/rpc") {
        let primary = url.to_string();
        let alt_path = if prefix.is_empty() {
            "/v1/rpc".to_string()
        } else {
            format!("{prefix}/v1/rpc")
        };
        url.set_path(&alt_path);
        Ok((primary, Some(url.to_string())))
    } else {
        Ok((url.to_string(), None))
    }
}

fn shared_http_runtime() -> Result<&'static tokio::runtime::Runtime> {
    static HTTP_RT: OnceLock<std::result::Result<tokio::runtime::Runtime, String>> =
        OnceLock::new();
    match HTTP_RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .map_err(|e| e.to_string())
    }) {
        Ok(rt) => Ok(rt),
        Err(msg) => Err(WorkerFatalError::HttpTransport(format!(
            "failed initializing HTTP tokio runtime: {msg}"
        ))
        .into()),
    }
}

fn run_http_future<T, F>(fut: F) -> Result<T>
where
    T: Send,
    F: Future<Output = Result<T>> + Send,
{
    match tokio::runtime::Handle::try_current() {
        Err(_) => shared_http_runtime()?.block_on(fut),
        Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(|| handle.block_on(fut))
        }
        Ok(_) => std::thread::scope(|scope| {
            scope
                .spawn(|| shared_http_runtime()?.block_on(fut))
                .join()
                .map_err(|_| {
                    RuntimeError::from(WorkerFatalError::HttpTransport(
                        "HTTP worker request thread panicked".to_string(),
                    ))
                })?
        }),
    }
}

struct HttpWorkerSharedCore {
    client: reqwest::Client,
    active_endpoint: Mutex<String>,
    fallback_endpoint: Option<String>,
    is_remote: bool,
    trace_sink: Mutex<Option<(std::fs::File, u64)>>,
}

/// HTTP dumb-tensor / JSON-RPC client implementing [`WorkerTransport`] over `:18880`
/// (`/rpc` or `/v1/rpc`) with isolated per-handle `kv_slot` tracking (`Alpha P0-7a`, `P2-1`).
pub struct HttpInklingWorkerClient {
    core: Arc<HttpWorkerSharedCore>,
    rpc_timeout: Duration,
    rpc_timeout_explicit: bool,
    active_kv_slot: Option<String>,
    owned_kv_slots: BTreeSet<String>,
    default_capture: CaptureRequest,
    captured_layer_trace: Vec<LayerMap<CapturedLayerState>>,
    manifest_mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
    mounted_cartridge: MountedCartridgeState,
    slot_closed: bool,
    pub provenance: RuntimeProvenance,
}

impl std::fmt::Debug for HttpInklingWorkerClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ep = lock_unpoisoned(&self.core.active_endpoint).clone();
        f.debug_struct("HttpInklingWorkerClient")
            .field("active_endpoint", &ep)
            .field("is_remote", &self.core.is_remote)
            .field("active_kv_slot", &self.active_kv_slot)
            .field("mounted_cartridge", &self.mounted_cartridge)
            .finish()
    }
}

impl Drop for HttpInklingWorkerClient {
    fn drop(&mut self) {
        self.close_slot();
    }
}

fn lock_unpoisoned<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn parse_http_worker_response(body_str: &str, http_status: u16) -> Result<WorkerResponse> {
    let trimmed = body_str.trim();
    if trimmed.is_empty() {
        return Err(WorkerFatalError::HttpTransport(format!(
            "HTTP worker returned empty body (status {http_status})"
        ))
        .into());
    }
    let val: serde_json::Value = serde_json::from_str(trimmed).map_err(|e| {
        WorkerFatalError::InvalidWireJson {
            raw: trimmed.chars().take(512).collect(),
            detail: format!("HTTP {http_status}: {e}"),
        }
    })?;

    if let Some(obj) = val.as_object() {
        if obj.contains_key("jsonrpc") {
            if let Some(err_obj) = obj.get("error").filter(|v| !v.is_null()) {
                let msg = err_obj
                    .get("message")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned)
                    .unwrap_or_else(|| err_obj.to_string());
                return Err(WorkerFatalError::RemoteWorkerError { message: msg }.into());
            }
            if let Some(res_val) = obj.get("result") {
                return serde_json::from_value(res_val.clone()).map_err(|e| {
                    WorkerFatalError::InvalidWireJson {
                        raw: res_val.to_string(),
                        detail: e.to_string(),
                    }
                    .into()
                });
            }
        }
    }

    if !(200..300).contains(&http_status) {
        if let Ok(WorkerResponse::Error { message }) = serde_json::from_value::<WorkerResponse>(val.clone()) {
            return Err(WorkerFatalError::RemoteWorkerError { message }.into());
        }
        return Err(WorkerFatalError::HttpTransport(format!(
            "HTTP {http_status}: {}",
            trimmed.chars().take(512).collect::<String>()
        ))
        .into());
    }

    serde_json::from_value(val).map_err(|e| {
        WorkerFatalError::InvalidWireJson {
            raw: trimmed.chars().take(512).collect(),
            detail: e.to_string(),
        }
        .into()
    })
}

impl HttpInklingWorkerClient {
    /// Connect to an HTTP worker URL (`http://127.0.0.1:18880`, `.../rpc`, or `.../v1/rpc`)
    /// without running an automatic handshake yet.
    pub fn new_unhandshaken(
        raw_url: &str,
        mounted_cartridge: MountedCartridgeState,
        manifest_mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
        provenance: RuntimeProvenance,
    ) -> Result<Self> {
        let (primary, fallback) = normalize_worker_rpc_endpoints(raw_url)?;
        let is_remote = is_remote_worker_target(None, Some(raw_url));
        let (rpc_timeout, rpc_timeout_explicit) = default_worker_rpc_timeout_with_flag();
        let client = reqwest::Client::builder()
            .pool_max_idle_per_host(8)
            .build()
            .map_err(|e| WorkerFatalError::HttpTransport(e.to_string()))?;

        let core = Arc::new(HttpWorkerSharedCore {
            client,
            active_endpoint: Mutex::new(primary),
            fallback_endpoint: fallback,
            is_remote,
            trace_sink: Mutex::new(None),
        });

        Ok(Self {
            core,
            rpc_timeout,
            rpc_timeout_explicit,
            active_kv_slot: None,
            owned_kv_slots: BTreeSet::new(),
            default_capture: CaptureRequest::none(),
            captured_layer_trace: Vec::new(),
            manifest_mode_grammars,
            mounted_cartridge,
            slot_closed: false,
            provenance,
        })
    }

    /// Create an isolated `kv_slot`-bound handle sharing the underlying HTTP connection pool.
    #[must_use]
    pub fn fork_kv_slot(&self, kv_slot: impl Into<String>) -> Self {
        let slot_str = kv_slot.into();
        let trimmed = slot_str.trim();
        let resolved = if trimmed.is_empty() {
            "default".to_string()
        } else {
            trimmed.to_string()
        };
        let mut owned = BTreeSet::new();
        owned.insert(resolved.clone());
        Self {
            core: Arc::clone(&self.core),
            rpc_timeout: self.rpc_timeout,
            rpc_timeout_explicit: self.rpc_timeout_explicit,
            active_kv_slot: Some(resolved),
            owned_kv_slots: owned,
            default_capture: self.default_capture.clone(),
            captured_layer_trace: Vec::new(),
            manifest_mode_grammars: self.manifest_mode_grammars.clone(),
            mounted_cartridge: self.mounted_cartridge.clone(),
            slot_closed: false,
            provenance: self.provenance.clone(),
        }
    }

    #[must_use]
    pub fn endpoint_url(&self) -> String {
        lock_unpoisoned(&self.core.active_endpoint).clone()
    }

    #[must_use]
    pub fn is_remote(&self) -> bool {
        self.core.is_remote || is_remote_worker_target(None, None)
    }

    #[must_use]
    pub const fn mounted_cartridge(&self) -> &MountedCartridgeState {
        &self.mounted_cartridge
    }

    #[must_use]
    pub fn active_kv_slot(&self) -> Option<&str> {
        self.active_kv_slot.as_deref()
    }

    pub fn set_rpc_timeout(&mut self, timeout: Duration) {
        self.rpc_timeout = timeout;
        self.rpc_timeout_explicit = true;
    }

    pub fn set_default_capture(&mut self, capture: CaptureRequest) {
        self.default_capture = capture;
    }

    pub fn set_trace_jsonl(&mut self, path: &Path) -> Result<()> {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(|source| WorkerLaunchError::TraceOpenFailed {
                path: path.to_path_buf(),
                source,
            })?;
        *lock_unpoisoned(&self.core.trace_sink) = Some((file, 0));
        Ok(())
    }

    pub fn trace_record(&self, mut record: serde_json::Value) -> Result<()> {
        let mut guard = lock_unpoisoned(&self.core.trace_sink);
        if let Some((ref mut file, task_id)) = *guard {
            record["task_id"] = task_id.into();
            record["provenance"] = serde_json::to_value(&self.provenance)?;
            serde_json::to_writer(&mut *file, &record)?;
            file.write_all(b"\n")?;
            file.flush()?;
        }
        Ok(())
    }

    pub fn load_manifest_from_cartridge_path(&mut self, cartridge_path: &Path) -> Result<()> {
        if is_unpatched_base_cartridge_sentinel(cartridge_path) {
            self.mounted_cartridge = MountedCartridgeState::UnpatchedBaseTrunk;
            self.manifest_mode_grammars.clear();
            return Ok(());
        }
        let resolved = super::launch::resolve_explicit_cartridge_against_roots(cartridge_path);
        super::mount_state::validate_explicit_cartridge_path(&resolved)?;
        let (grammars, banks) = super::pipes::load_manifest_mode_grammars_and_banks(&resolved)?;
        self.manifest_mode_grammars = grammars;
        self.mounted_cartridge = MountedCartridgeState::LoadedManifest {
            available_banks: banks,
        };
        Ok(())
    }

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
        match self.query_http_worker_on_slot(None, &WorkerRequest::RuntimeMetadata)? {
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

    pub fn try_handshake_runtime_metadata(&mut self, requested_model: &str) -> Result<bool> {
        match self.send_raw_rpc_on_slot(None, &WorkerRequest::RuntimeMetadata) {
            Ok(WorkerResponse::RuntimeMetadata {
                provenance,
                available_banks,
            }) => {
                self.apply_handshake_metadata(requested_model, provenance, available_banks)?;
                Ok(true)
            }
            Ok(_) | Err(_) => Ok(false),
        }
    }

    fn send_raw_rpc_on_slot(
        &self,
        kv_slot: Option<&str>,
        req: &WorkerRequest,
    ) -> Result<WorkerResponse> {
        let body_json = req.to_wire_json_with_slot(kv_slot)?;
        let timeout =
            effective_timeout_for_request(self.rpc_timeout, self.rpc_timeout_explicit, req);
        let client = self.core.client.clone();
        let primary_url = lock_unpoisoned(&self.core.active_endpoint).clone();
        let fallback_url = self.core.fallback_endpoint.clone();

        let (status, resp_text, latched_fallback) = run_http_future(async move {
            let send_once = |url: String, payload: String| {
                let c = client.clone();
                async move {
                    let resp = c
                        .post(&url)
                        .header("Content-Type", "application/json")
                        .timeout(timeout)
                        .body(payload)
                        .send()
                        .await
                        .map_err(|err| {
                            if err.is_timeout() {
                                WorkerFatalError::Timeout(timeout)
                            } else {
                                WorkerFatalError::HttpTransport(format!("POST {url} failed: {err}"))
                            }
                        })?;
                    let code = resp.status().as_u16();
                    let text = resp.text().await.map_err(|err| {
                        WorkerFatalError::HttpTransport(format!("read {url} body failed: {err}"))
                    })?;
                    Ok::<(u16, String), WorkerFatalError>((code, text))
                }
            };

            let (code, text) = send_once(primary_url.clone(), body_json.clone()).await?;
            if code == 404 {
                if let Some(alt) = fallback_url.filter(|u| u != &primary_url) {
                    let (alt_code, alt_text) = send_once(alt.clone(), body_json).await?;
                    if alt_code != 404 {
                        return Ok((alt_code, alt_text, Some(alt)));
                    }
                }
            }
            Ok((code, text, None))
        })?;

        if let Some(latched) = latched_fallback {
            *lock_unpoisoned(&self.core.active_endpoint) = latched;
        }
        parse_http_worker_response(&resp_text, status)
    }

    pub fn query_http_worker_on_slot(
        &self,
        kv_slot: Option<&str>,
        req: &WorkerRequest,
    ) -> Result<WorkerResponse> {
        let resp = self.send_raw_rpc_on_slot(kv_slot, req)?;
        if let WorkerResponse::Error { message } = &resp {
            return Err(WorkerFatalError::RemoteWorkerError {
                message: message.clone(),
            }
            .into());
        }
        if let WorkerResponse::UnknownOp { op } = &resp {
            return Err(WorkerFatalError::UnknownOp { op: op.clone() }.into());
        }
        Ok(resp)
    }

    pub fn close_slot(&mut self) {
        if !self.slot_closed {
            self.slot_closed = true;
            let slots: Vec<String> =
                std::mem::take(&mut self.owned_kv_slots).into_iter().collect();
            if Arc::strong_count(&self.core) > 1 {
                for s in slots {
                    if s != "default" {
                        let req = WorkerRequest::DropKvSlot { kv_slot: s };
                        let _ = self.send_raw_rpc_on_slot(None, &req);
                    }
                }
            }
        }
    }

    fn effective_capture<'a>(&'a self, explicit: &'a CaptureRequest) -> &'a CaptureRequest {
        if explicit.is_empty() {
            &self.default_capture
        } else {
            explicit
        }
    }
}

impl WorkerTransport for HttpInklingWorkerClient {
    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        self.mounted_cartridge.bank_resolution_policy()
    }
    fn manifest_mode_grammar(&self, mode: Mode) -> Option<GrammarCartridgeSpec> {
        self.manifest_mode_grammars.get(&mode).cloned()
    }
    fn provenance(&self) -> RuntimeProvenance {
        self.provenance.clone()
    }

    fn reset_session(&mut self) -> Result<()> {
        let slot = self.active_kv_slot.clone();
        let _ = self.query_http_worker_on_slot(slot.as_deref(), &WorkerRequest::ResetSession)?;
        self.captured_layer_trace.clear();
        Ok(())
    }

    fn reset_task_state(&mut self) -> Result<()> {
        let slot = self.active_kv_slot.clone();
        match self.send_raw_rpc_on_slot(slot.as_deref(), &WorkerRequest::ResetTaskState)? {
            WorkerResponse::Prefilled { .. } | WorkerResponse::UnknownOp { .. } => Ok(()),
            WorkerResponse::Error { message } => {
                Err(WorkerFatalError::RemoteWorkerError { message }.into())
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "unexpected response to reset_task_state: {other:?}"
            ))
            .into()),
        }
    }

    fn select_kv_slot(&mut self, kv_slot: &str) {
        let trimmed = kv_slot.trim();
        if trimmed.is_empty() {
            self.active_kv_slot = None;
        } else {
            self.owned_kv_slots.insert(trimmed.to_string());
            self.active_kv_slot = Some(trimmed.to_string());
            self.slot_closed = false;
        }
    }

    fn clone_kv_slot(&mut self, src_slot: &str, dst_slot: &str) -> Result<bool> {
        self.clone_kv_slot_with_role(src_slot, dst_slot, None, Vec::new())
            .map(|out| out.existed)
    }

    fn clone_kv_slot_with_role(
        &mut self,
        src_slot: &str,
        dst_slot: &str,
        dst_role_bank: Option<CartridgeBank>,
        reprefill_spans: Vec<ReplaySuffixSpan>,
    ) -> Result<ClonedKvSlotOutcome> {
        let src_trimmed = src_slot.trim();
        let dst_trimmed = dst_slot.trim();
        if dst_trimmed.is_empty() {
            return Err(RuntimeError::invalid_transition(
                "clone_kv_slot requires a non-empty dst_slot",
            ));
        }
        let resolved_src = if src_trimmed.is_empty() {
            "default".to_string()
        } else {
            src_trimmed.to_string()
        };
        self.owned_kv_slots.insert(dst_trimmed.to_string());
        self.slot_closed = false;
        let req = WorkerRequest::CloneKvSlot {
            src_kv_slot: resolved_src.clone(),
            dst_kv_slot: dst_trimmed.to_string(),
            dst_role_bank,
            reprefill_spans,
        };
        match self.send_raw_rpc_on_slot(None, &req)? {
            WorkerResponse::KvSlotCloned {
                src_kv_slot,
                dst_kv_slot,
                existed,
                reprefilled,
                seq_len,
            } => {
                if existed && dst_trimmed == self.active_kv_slot.as_deref().unwrap_or("default") {
                    self.captured_layer_trace.clear();
                }
                Ok(ClonedKvSlotOutcome {
                    src_kv_slot,
                    dst_kv_slot,
                    existed,
                    reprefilled,
                    seq_len,
                })
            }
            WorkerResponse::UnknownOp { .. } => Ok(ClonedKvSlotOutcome {
                src_kv_slot: resolved_src,
                dst_kv_slot: dst_trimmed.to_string(),
                existed: false,
                reprefilled: false,
                seq_len: 0,
            }),
            WorkerResponse::Error { message } => {
                Err(WorkerFatalError::RemoteWorkerError { message }.into())
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "unexpected response to clone_kv_slot: {other:?}"
            ))
            .into()),
        }
    }

    fn drop_kv_slot(&mut self, kv_slot: &str) -> Result<bool> {
        let trimmed = kv_slot.trim();
        let target = if trimmed.is_empty() {
            "default"
        } else {
            trimmed
        };
        self.owned_kv_slots.remove(target);
        if self.active_kv_slot.as_deref() == Some(target) {
            self.active_kv_slot = None;
        }
        let req = WorkerRequest::DropKvSlot {
            kv_slot: target.to_string(),
        };
        match self.send_raw_rpc_on_slot(None, &req)? {
            WorkerResponse::KvSlotDropped { existed, .. } => Ok(existed),
            WorkerResponse::UnknownOp { .. } | WorkerResponse::Error { .. } => Ok(false),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "unexpected response to drop_kv_slot: {other:?}"
            ))
            .into()),
        }
    }

    fn page_inactive_slots(
        &mut self,
        active_kv_slots: Vec<KvSlotId>,
    ) -> Result<InactiveSlotsPagedOutcome> {
        let req = WorkerRequest::PageInactiveSlots { active_kv_slots };
        match self.send_raw_rpc_on_slot(None, &req)? {
            WorkerResponse::InactiveSlotsPaged {
                paged_to_cpu_slots,
                resident_gpu_slots,
            } => Ok(InactiveSlotsPagedOutcome {
                paged_to_cpu_slots,
                resident_gpu_slots,
            }),
            WorkerResponse::UnknownOp { .. } => Ok(InactiveSlotsPagedOutcome::default()),
            WorkerResponse::Error { message } => {
                Err(WorkerFatalError::RemoteWorkerError { message }.into())
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "unexpected response to page_inactive_slots: {other:?}"
            ))
            .into()),
        }
    }

    fn prefill(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        chunk: LotlNormalizedWireChunk,
        kv_disposition: KvPrefillDisposition,
        capture: &CaptureRequest,
    ) -> Result<PrefillOutcome> {
        let eff = self.effective_capture(capture);
        let fb = eff.layers.first().copied();
        let req = WorkerRequest::Prefill {
            token_batches: Vec::new(),
            bank,
            pen,
            text: chunk,
            reset_kv: kv_disposition.should_reset_kv(),
            capture_layers: eff.layers.clone(),
            capture_sites: eff.sites.clone(),
            capture_residual: eff.values.includes_residual(),
        };
        let slot = self.active_kv_slot.clone();
        match self.query_http_worker_on_slot(slot.as_deref(), &req)? {
            WorkerResponse::Prefilled {
                token_ids,
                captured_layers,
                captured_sites,
                captured_pre_mlp,
                top_token_ids,
            } => {
                let merged = merge_legacy_capture(captured_layers, captured_pre_mlp, fb);
                if !merged.is_empty() {
                    self.captured_layer_trace.push(merged.clone());
                }
                Ok(PrefillOutcome {
                    token_ids,
                    captured_layers: merged,
                    captured_sites,
                    top_token_ids,
                })
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected Prefilled response, got {other:?}"
            ))
            .into()),
        }
    }

    fn prefill_untraced(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        chunk: LotlNormalizedWireChunk,
        kv_disposition: KvPrefillDisposition,
    ) -> Result<PrefillOutcome> {
        let req = WorkerRequest::Prefill {
            token_batches: Vec::new(),
            bank,
            pen,
            text: chunk,
            reset_kv: kv_disposition.should_reset_kv(),
            capture_layers: Vec::new(),
            capture_sites: Vec::new(),
            capture_residual: false,
        };
        let slot = self.active_kv_slot.clone();
        match self.query_http_worker_on_slot(slot.as_deref(), &req)? {
            WorkerResponse::Prefilled {
                token_ids,
                top_token_ids,
                ..
            } => Ok(PrefillOutcome {
                token_ids,
                captured_layers: LayerMap::new(),
                captured_sites: portia_compiler::wire_layer::SiteMap::new(),
                top_token_ids,
            }),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected Prefilled response, got {other:?}"
            ))
            .into()),
        }
    }

    fn prefill_token_batches(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        batches: &[Vec<u32>],
        kv_disposition: KvPrefillDisposition,
    ) -> Result<()> {
        let req = WorkerRequest::Prefill {
            bank,
            pen,
            text: LotlNormalizedWireChunk::from_user_prompt_envelope(""),
            token_batches: batches.to_vec(),
            reset_kv: kv_disposition.should_reset_kv(),
            capture_layers: Vec::new(),
            capture_sites: Vec::new(),
            capture_residual: false,
        };
        let slot = self.active_kv_slot.clone();
        match self.query_http_worker_on_slot(slot.as_deref(), &req)? {
            WorkerResponse::Prefilled { token_ids, .. }
                if token_ids.iter().eq(batches.iter().flatten()) =>
            {
                Ok(())
            }
            WorkerResponse::Prefilled { .. } => Err(WorkerFatalError::ProtocolMismatch(
                "HTTP worker acknowledged different replay token IDs".into(),
            )
            .into()),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected Prefilled response, got {other:?}"
            ))
            .into()),
        }
    }

    fn sample_token(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        phase: RelayPhase,
        allowed_token_ids: Option<Vec<u32>>,
        grammar_spec: Option<GrammarCartridgeSpec>,
    ) -> Result<SampledTokenOutcome> {
        let req = WorkerRequest::SampleToken {
            bank,
            pen,
            phase,
            allowed_token_ids,
            grammar_spec,
        };
        let slot = self.active_kv_slot.clone();
        match self.query_http_worker_on_slot(slot.as_deref(), &req)? {
            WorkerResponse::SampledToken {
                token_id,
                token_piece,
                token_ids,
                top_token_ids,
            } => {
                let resolved_ids = if token_ids.is_empty() {
                    vec![token_id]
                } else {
                    token_ids
                };
                Ok(SampledTokenOutcome {
                    token_id,
                    token_piece,
                    token_ids: resolved_ids,
                    top_token_ids,
                })
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected SampledToken response, got {other:?}"
            ))
            .into()),
        }
    }

    fn consume_token(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        token_id: u32,
        capture: &CaptureRequest,
    ) -> Result<ConsumeTokenOutcome> {
        let eff = self.effective_capture(capture);
        let fb = eff.layers.first().copied();
        let req = WorkerRequest::ConsumeToken {
            bank,
            pen,
            token_id,
            capture_layers: eff.layers.clone(),
            capture_sites: eff.sites.clone(),
            capture_residual: eff.values.includes_residual(),
        };
        let slot = self.active_kv_slot.clone();
        match self.query_http_worker_on_slot(slot.as_deref(), &req)? {
            WorkerResponse::ConsumedToken {
                token_ids,
                captured_layers,
                captured_sites,
                captured_pre_mlp,
                top_token_ids,
            }
            | WorkerResponse::Prefilled {
                token_ids,
                captured_layers,
                captured_sites,
                captured_pre_mlp,
                top_token_ids,
            } => {
                let merged = merge_legacy_capture(captured_layers, captured_pre_mlp, fb);
                if !merged.is_empty() {
                    self.captured_layer_trace.push(merged.clone());
                }
                Ok(ConsumeTokenOutcome {
                    token_ids,
                    captured_layers: merged,
                    captured_sites,
                    top_token_ids,
                })
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected ConsumedToken response, got {other:?}"
            ))
            .into()),
        }
    }

    fn generate_span(
        &mut self,
        mut spec: ExoIsaTurnRequestSpec,
        capture: &CaptureRequest,
    ) -> Result<GeneratedSpanOutcome> {
        let eff = self.effective_capture(capture);
        if spec.capture_sites.is_empty() && !eff.sites.is_empty() {
            spec.capture_sites = eff.sites.clone();
            spec.capture_residual = eff.values.includes_residual();
        }
        prepare_remote_safe_turn_spec(&mut spec, self.is_remote())?;
        let req = WorkerRequest::GenerateSpan { spec };
        let slot = self.active_kv_slot.clone();
        match self.query_http_worker_on_slot(slot.as_deref(), &req)? {
            WorkerResponse::GeneratedSpan { output } => Ok(output),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected GeneratedSpan response, got {other:?}"
            ))
            .into()),
        }
    }

    fn generate_span_batch(
        &mut self,
        mut specs: Vec<ExoIsaTurnRequestSpec>,
        capture: &CaptureRequest,
    ) -> Result<Vec<GeneratedSpanOutcome>> {
        if specs.is_empty() {
            return Ok(Vec::new());
        }
        let eff = self.effective_capture(capture);
        if !eff.sites.is_empty() {
            let sites = eff.sites.clone();
            let include_residual = eff.values.includes_residual();
            for spec in &mut specs {
                if spec.capture_sites.is_empty() {
                    spec.capture_sites = sites.clone();
                    spec.capture_residual = include_residual;
                }
            }
        }
        let is_remote = self.is_remote();
        for spec in &mut specs {
            prepare_remote_safe_turn_spec(spec, is_remote)?;
        }
        let req = WorkerRequest::GenerateSpanBatch { specs };
        let slot = self.active_kv_slot.clone();
        match self.query_http_worker_on_slot(slot.as_deref(), &req)? {
            WorkerResponse::GeneratedSpanBatch { outputs } => Ok(outputs),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected GeneratedSpanBatch response, got {other:?}"
            ))
            .into()),
        }
    }

    fn generate_deflated_siblings(
        &mut self,
        mut request: ExoDeflatedSiblingsRequest,
    ) -> Result<GeneratedDeflatedSiblingsOutcome> {
        request.validate()?;
        if request.base_turn.capture_sites.is_empty() && !self.default_capture.sites.is_empty() {
            request.base_turn.capture_sites = self.default_capture.sites.clone();
            request.base_turn.capture_residual = self.default_capture.values.includes_residual();
        }
        prepare_remote_safe_deflated_siblings_request(&mut request, self.is_remote())?;
        let req = WorkerRequest::GenerateDeflatedSiblings {
            request: request.clone(),
        };
        let slot = self.active_kv_slot.clone();
        match self.query_http_worker_on_slot(slot.as_deref(), &req)? {
            WorkerResponse::GeneratedDeflatedSiblings { reply } => {
                reply.validate_against(&request)?;
                Ok(reply)
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected GeneratedDeflatedSiblings response, got {other:?}"
            ))
            .into()),
        }
    }

    fn replay_from_snapshot(
        &mut self,
        snapshot_id: SnapshotId,
        prefix_unchanged_tokens: usize,
        suffix_spans: Vec<ReplaySuffixSpan>,
        save_post_replay_snapshot: Option<SnapshotId>,
    ) -> Result<ReplayedSnapshotOutcome> {
        let req = WorkerRequest::ReplayFromSnapshot {
            snapshot_id,
            prefix_unchanged_tokens,
            suffix_spans,
            save_post_replay_snapshot,
        };
        let slot = self.active_kv_slot.clone();
        match self.query_http_worker_on_slot(slot.as_deref(), &req)? {
            WorkerResponse::ReplayedFromSnapshot {
                snapshot_id,
                prefix_unchanged_tokens,
                replayed_suffix_tokens,
                seq_len_after,
            } => Ok(ReplayedSnapshotOutcome {
                snapshot_id,
                prefix_unchanged_tokens,
                replayed_suffix_tokens,
                seq_len_after,
            }),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected ReplayedFromSnapshot response, got {other:?}"
            ))
            .into()),
        }
    }

    fn splice_kv_slot(
        &mut self,
        splice: Collar4SpliceWireSpec,
        replacement_spans: Vec<ReplaySuffixSpan>,
        save_post_splice_snapshot: Option<SnapshotId>,
    ) -> Result<SplicedKvSlotOutcome> {
        let req = WorkerRequest::SpliceKvSlot {
            splice,
            replacement_spans,
            save_post_splice_snapshot,
        };
        let slot = self.active_kv_slot.clone();
        match self.query_http_worker_on_slot(slot.as_deref(), &req)? {
            WorkerResponse::KvSlotSpliced {
                receipt,
                seq_len_after,
            } => Ok(SplicedKvSlotOutcome {
                receipt,
                seq_len_after,
            }),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected KvSlotSpliced response, got {other:?}"
            ))
            .into()),
        }
    }

    fn capture_visit48_sidecar(
        &mut self,
        output_safetensors_path: PathBuf,
        site_steps: Vec<VisitStepIndex>,
        spans: Vec<ReplaySuffixSpan>,
        top_k_coda_logits: usize,
    ) -> Result<Visit48SidecarOutcome> {
        let req = WorkerRequest::CaptureVisit48Sidecar {
            output_safetensors_path,
            site_steps,
            spans,
            top_k_coda_logits,
        };
        let slot = self.active_kv_slot.clone();
        match self.query_http_worker_on_slot(slot.as_deref(), &req)? {
            WorkerResponse::CapturedVisit48Sidecar {
                output_safetensors_path,
                schema_version,
                num_tokens,
                num_visit_steps,
                sha256,
            } => Ok(Visit48SidecarOutcome {
                output_safetensors_path,
                schema_version,
                num_tokens,
                num_visit_steps,
                sha256,
            }),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected CapturedVisit48Sidecar response, got {other:?}"
            ))
            .into()),
        }
    }
}

/// Unified sum type multiplexing exclusive [`StdioQwenWorkerClient`], `kv_slot`-shared
/// [`SharedStdioWorkerHandle`], and resident `:18880` [`HttpInklingWorkerClient`] behind
/// [`WorkerTransport`] (`|Type| == |ValidStates|`).
pub enum ConfiguredWorkerClient {
    Stdio(StdioQwenWorkerClient),
    SharedStdio(SharedStdioWorkerHandle),
    Http(HttpInklingWorkerClient),
}

impl WorkerTransport for ConfiguredWorkerClient {
    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        match self {
            Self::Stdio(w) => WorkerTransport::bank_resolution_policy(w),
            Self::SharedStdio(w) => WorkerTransport::bank_resolution_policy(w),
            Self::Http(w) => WorkerTransport::bank_resolution_policy(w),
        }
    }

    fn manifest_mode_grammar(&self, mode: Mode) -> Option<GrammarCartridgeSpec> {
        match self {
            Self::Stdio(w) => w.manifest_mode_grammar(mode),
            Self::SharedStdio(w) => w.manifest_mode_grammar(mode),
            Self::Http(w) => w.manifest_mode_grammar(mode),
        }
    }

    fn provenance(&self) -> RuntimeProvenance {
        match self {
            Self::Stdio(w) => w.provenance(),
            Self::SharedStdio(w) => w.provenance(),
            Self::Http(w) => w.provenance(),
        }
    }

    fn reset_session(&mut self) -> Result<()> {
        match self {
            Self::Stdio(w) => WorkerTransport::reset_session(w),
            Self::SharedStdio(w) => WorkerTransport::reset_session(w),
            Self::Http(w) => WorkerTransport::reset_session(w),
        }
    }

    fn reset_task_state(&mut self) -> Result<()> {
        match self {
            Self::Stdio(w) => WorkerTransport::reset_task_state(w),
            Self::SharedStdio(w) => WorkerTransport::reset_task_state(w),
            Self::Http(w) => WorkerTransport::reset_task_state(w),
        }
    }

    fn select_kv_slot(&mut self, kv_slot: &str) {
        match self {
            Self::Stdio(w) => WorkerTransport::select_kv_slot(w, kv_slot),
            Self::SharedStdio(w) => WorkerTransport::select_kv_slot(w, kv_slot),
            Self::Http(w) => WorkerTransport::select_kv_slot(w, kv_slot),
        }
    }

    fn clone_kv_slot(&mut self, src_slot: &str, dst_slot: &str) -> Result<bool> {
        match self {
            Self::Stdio(w) => WorkerTransport::clone_kv_slot(w, src_slot, dst_slot),
            Self::SharedStdio(w) => WorkerTransport::clone_kv_slot(w, src_slot, dst_slot),
            Self::Http(w) => WorkerTransport::clone_kv_slot(w, src_slot, dst_slot),
        }
    }

    fn clone_kv_slot_with_role(
        &mut self,
        src: &str,
        dst: &str,
        dst_role_bank: Option<CartridgeBank>,
        reprefill_spans: Vec<ReplaySuffixSpan>,
    ) -> Result<ClonedKvSlotOutcome> {
        match self {
            Self::Stdio(w) => {
                WorkerTransport::clone_kv_slot_with_role(w, src, dst, dst_role_bank, reprefill_spans)
            }
            Self::SharedStdio(w) => {
                WorkerTransport::clone_kv_slot_with_role(w, src, dst, dst_role_bank, reprefill_spans)
            }
            Self::Http(w) => {
                WorkerTransport::clone_kv_slot_with_role(w, src, dst, dst_role_bank, reprefill_spans)
            }
        }
    }

    fn drop_kv_slot(&mut self, kv_slot: &str) -> Result<bool> {
        match self {
            Self::Stdio(w) => WorkerTransport::drop_kv_slot(w, kv_slot),
            Self::SharedStdio(w) => WorkerTransport::drop_kv_slot(w, kv_slot),
            Self::Http(w) => WorkerTransport::drop_kv_slot(w, kv_slot),
        }
    }

    fn page_inactive_slots(
        &mut self,
        active_kv_slots: Vec<KvSlotId>,
    ) -> Result<InactiveSlotsPagedOutcome> {
        match self {
            Self::Stdio(w) => WorkerTransport::page_inactive_slots(w, active_kv_slots),
            Self::SharedStdio(w) => WorkerTransport::page_inactive_slots(w, active_kv_slots),
            Self::Http(w) => WorkerTransport::page_inactive_slots(w, active_kv_slots),
        }
    }

    fn prefill(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        chunk: LotlNormalizedWireChunk,
        kv_disposition: KvPrefillDisposition,
        capture: &CaptureRequest,
    ) -> Result<PrefillOutcome> {
        match self {
            Self::Stdio(w) => WorkerTransport::prefill(w, bank, pen, chunk, kv_disposition, capture),
            Self::SharedStdio(w) => {
                WorkerTransport::prefill(w, bank, pen, chunk, kv_disposition, capture)
            }
            Self::Http(w) => WorkerTransport::prefill(w, bank, pen, chunk, kv_disposition, capture),
        }
    }

    fn prefill_untraced(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        chunk: LotlNormalizedWireChunk,
        kv_disposition: KvPrefillDisposition,
    ) -> Result<PrefillOutcome> {
        match self {
            Self::Stdio(w) => WorkerTransport::prefill_untraced(w, bank, pen, chunk, kv_disposition),
            Self::SharedStdio(w) => {
                WorkerTransport::prefill_untraced(w, bank, pen, chunk, kv_disposition)
            }
            Self::Http(w) => WorkerTransport::prefill_untraced(w, bank, pen, chunk, kv_disposition),
        }
    }

    fn prefill_token_batches(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        batches: &[Vec<u32>],
        kv_disposition: KvPrefillDisposition,
    ) -> Result<()> {
        match self {
            Self::Stdio(w) => {
                WorkerTransport::prefill_token_batches(w, bank, pen, batches, kv_disposition)
            }
            Self::SharedStdio(w) => {
                WorkerTransport::prefill_token_batches(w, bank, pen, batches, kv_disposition)
            }
            Self::Http(w) => {
                WorkerTransport::prefill_token_batches(w, bank, pen, batches, kv_disposition)
            }
        }
    }

    fn sample_token(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        phase: RelayPhase,
        allowed_token_ids: Option<Vec<u32>>,
        grammar_spec: Option<GrammarCartridgeSpec>,
    ) -> Result<SampledTokenOutcome> {
        match self {
            Self::Stdio(w) => {
                WorkerTransport::sample_token(w, bank, pen, phase, allowed_token_ids, grammar_spec)
            }
            Self::SharedStdio(w) => {
                WorkerTransport::sample_token(w, bank, pen, phase, allowed_token_ids, grammar_spec)
            }
            Self::Http(w) => {
                WorkerTransport::sample_token(w, bank, pen, phase, allowed_token_ids, grammar_spec)
            }
        }
    }

    fn consume_token(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        token_id: u32,
        capture: &CaptureRequest,
    ) -> Result<ConsumeTokenOutcome> {
        match self {
            Self::Stdio(w) => WorkerTransport::consume_token(w, bank, pen, token_id, capture),
            Self::SharedStdio(w) => WorkerTransport::consume_token(w, bank, pen, token_id, capture),
            Self::Http(w) => WorkerTransport::consume_token(w, bank, pen, token_id, capture),
        }
    }

    fn generate_span(
        &mut self,
        spec: ExoIsaTurnRequestSpec,
        capture: &CaptureRequest,
    ) -> Result<GeneratedSpanOutcome> {
        match self {
            Self::Stdio(w) => WorkerTransport::generate_span(w, spec, capture),
            Self::SharedStdio(w) => WorkerTransport::generate_span(w, spec, capture),
            Self::Http(w) => WorkerTransport::generate_span(w, spec, capture),
        }
    }

    fn generate_span_batch(
        &mut self,
        specs: Vec<ExoIsaTurnRequestSpec>,
        capture: &CaptureRequest,
    ) -> Result<Vec<GeneratedSpanOutcome>> {
        match self {
            Self::Stdio(w) => WorkerTransport::generate_span_batch(w, specs, capture),
            Self::SharedStdio(w) => WorkerTransport::generate_span_batch(w, specs, capture),
            Self::Http(w) => WorkerTransport::generate_span_batch(w, specs, capture),
        }
    }

    fn generate_deflated_siblings(
        &mut self,
        request: ExoDeflatedSiblingsRequest,
    ) -> Result<GeneratedDeflatedSiblingsOutcome> {
        match self {
            Self::Stdio(w) => WorkerTransport::generate_deflated_siblings(w, request),
            Self::SharedStdio(w) => WorkerTransport::generate_deflated_siblings(w, request),
            Self::Http(w) => WorkerTransport::generate_deflated_siblings(w, request),
        }
    }

    fn replay_from_snapshot(
        &mut self,
        snapshot_id: SnapshotId,
        prefix_unchanged_tokens: usize,
        suffix_spans: Vec<ReplaySuffixSpan>,
        save_post_replay_snapshot: Option<SnapshotId>,
    ) -> Result<ReplayedSnapshotOutcome> {
        match self {
            Self::Stdio(w) => WorkerTransport::replay_from_snapshot(
                w,
                snapshot_id,
                prefix_unchanged_tokens,
                suffix_spans,
                save_post_replay_snapshot,
            ),
            Self::SharedStdio(w) => WorkerTransport::replay_from_snapshot(
                w,
                snapshot_id,
                prefix_unchanged_tokens,
                suffix_spans,
                save_post_replay_snapshot,
            ),
            Self::Http(w) => WorkerTransport::replay_from_snapshot(
                w,
                snapshot_id,
                prefix_unchanged_tokens,
                suffix_spans,
                save_post_replay_snapshot,
            ),
        }
    }

    fn splice_kv_slot(
        &mut self,
        splice: Collar4SpliceWireSpec,
        replacement_spans: Vec<ReplaySuffixSpan>,
        save_post_splice_snapshot: Option<SnapshotId>,
    ) -> Result<SplicedKvSlotOutcome> {
        match self {
            Self::Stdio(w) => WorkerTransport::splice_kv_slot(
                w,
                splice,
                replacement_spans,
                save_post_splice_snapshot,
            ),
            Self::SharedStdio(w) => WorkerTransport::splice_kv_slot(
                w,
                splice,
                replacement_spans,
                save_post_splice_snapshot,
            ),
            Self::Http(w) => WorkerTransport::splice_kv_slot(
                w,
                splice,
                replacement_spans,
                save_post_splice_snapshot,
            ),
        }
    }

    fn capture_visit48_sidecar(
        &mut self,
        output_safetensors_path: PathBuf,
        site_steps: Vec<VisitStepIndex>,
        spans: Vec<ReplaySuffixSpan>,
        top_k_coda_logits: usize,
    ) -> Result<Visit48SidecarOutcome> {
        match self {
            Self::Stdio(w) => WorkerTransport::capture_visit48_sidecar(
                w,
                output_safetensors_path,
                site_steps,
                spans,
                top_k_coda_logits,
            ),
            Self::SharedStdio(w) => WorkerTransport::capture_visit48_sidecar(
                w,
                output_safetensors_path,
                site_steps,
                spans,
                top_k_coda_logits,
            ),
            Self::Http(w) => WorkerTransport::capture_visit48_sidecar(
                w,
                output_safetensors_path,
                site_steps,
                spans,
                top_k_coda_logits,
            ),
        }
    }
}
