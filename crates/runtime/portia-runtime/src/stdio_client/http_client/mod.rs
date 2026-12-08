//! HTTP worker transport (`HttpInklingWorkerClient`) over `http://.../rpc` or `http://.../v1/rpc`
//! paired with content-addressable `/blobs/{sha256}` streaming (`HttpBlobClient`), `backon`
//! idempotent retries (`Idempotency-Key` + `X-Portia-Request-Id`), `CancellationToken` +
//! `episode_deadline` `/cancel/{slot}` abort, and hot-swappable `ReloadCartridgeBundle` sync.

mod cas_blobs;
mod configured;
mod d1_states;
mod handshake;
mod http_policy;
mod rpc;
mod transport;

pub use cas_blobs::HttpBlobClient;
pub use configured::ConfiguredWorkerClient;
pub use http_policy::{
    build_http_worker_reqwest_client, derive_worker_origin_url, hash_local_file_sha256,
};

use crate::error::{Result, WorkerLaunchError};
use crate::stdio_client::mount_state::{MountedCartridgeState, RuntimeProvenance};
use crate::stdio_client::pipes::default_worker_rpc_timeout_with_flag;
use crate::stdio_client::protocol::{CaptureRequest, WorkerRequest};
use http_policy::{
    lock_unpoisoned, run_http_future, send_cancel_best_effort_async,
    send_cancel_slots_best_effort_async, shared_http_runtime,
};
use portia_core::{GrammarCartridgeSpec, Mode};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

/// Default periodic `POST /lease/heartbeat` interval in seconds.
pub const DEFAULT_HTTP_LEASE_HEARTBEAT_SECS: u64 = 60;
const LEASE_HEARTBEAT_RPC_TIMEOUT: Duration = Duration::from_secs(10);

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
/// bridge, non-loopback `--worker-url`, or `PORTIA_REMOTE_WORKER=1`).
///
/// Note: [`HttpInklingWorkerClient`] itself NEVER relies on `is_loopback_host` (`127.0.0.1` may be
/// a Docker container or SSH/`dstack` tunnel) and always exchanges `.safetensors` / cartridge
/// payloads via `/blobs/{sha256}`.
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
    let mut url =
        reqwest::Url::parse(trimmed).map_err(|err| WorkerLaunchError::InvalidHttpWorkerUrl {
            url: trimmed.to_string(),
            detail: err.to_string(),
        })?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err(WorkerLaunchError::InvalidHttpWorkerUrl {
            url: trimmed.to_string(),
            detail: format!(
                "unsupported scheme {:?}; expected http or https",
                url.scheme()
            ),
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

enum WorkerRetirement {
    Poisoned(String),
    FrontierTransportLost,
}

impl WorkerRetirement {
    fn reason(&self) -> &str {
        match self {
            Self::Poisoned(message) => message,
            Self::FrontierTransportLost => "frontier transport failed before commitment was acknowledged",
        }
    }
}

struct HttpWorkerSharedCore {
    poisoned_reason: std::sync::OnceLock<WorkerRetirement>,
    blob_client: HttpBlobClient,
    active_endpoint: Mutex<String>,
    fallback_endpoint: Option<String>,
    trace_sink: Mutex<Option<(std::fs::File, u64)>>,
    lease_id: String,
    active_slots_registry: Mutex<BTreeSet<String>>,
    heartbeat_interval_ms: AtomicU64,
    heartbeat_notify: Arc<Notify>,
    heartbeat_cancel: CancellationToken,
}

impl Drop for HttpWorkerSharedCore {
    fn drop(&mut self) {
        self.heartbeat_cancel.cancel();
    }
}

async fn send_lease_heartbeat_async(core: &HttpWorkerSharedCore) -> bool {
    let url = format!("{}/lease/heartbeat", core.blob_client.origin_url());
    let slots: Vec<String> = lock_unpoisoned(&core.active_slots_registry)
        .iter()
        .cloned()
        .collect();
    let payload = serde_json::json!({
        "lease_id": core.lease_id,
        "active_slots": slots,
    });
    let Ok(body_str) = serde_json::to_string(&payload) else {
        return false;
    };
    let req_id = Uuid::new_v4().to_string();
    match core
        .blob_client
        .reqwest_client()
        .post(&url)
        .header("Content-Type", "application/json")
        .header("Idempotency-Key", &req_id)
        .header("X-Portia-Request-Id", &req_id)
        .timeout(LEASE_HEARTBEAT_RPC_TIMEOUT)
        .body(body_str)
        .send()
        .await
    {
        Ok(resp) => (200..300).contains(&resp.status().as_u16()),
        Err(_) => false,
    }
}

fn spawn_lease_heartbeat_keepalive(core: &Arc<HttpWorkerSharedCore>) {
    let Ok(rt) = shared_http_runtime() else {
        return;
    };
    let weak_core = Arc::downgrade(core);
    let cancel_tok = core.heartbeat_cancel.clone();
    let notify = Arc::clone(&core.heartbeat_notify);
    rt.spawn(async move {
        loop {
            let Some(strong) = weak_core.upgrade() else {
                break;
            };
            let interval_ms = strong.heartbeat_interval_ms.load(Ordering::Relaxed);
            drop(strong);

            if interval_ms == 0 {
                tokio::select! {
                    biased;
                    () = cancel_tok.cancelled() => break,
                    () = notify.notified() => continue,
                }
            }

            let sleep_dur = Duration::from_millis(interval_ms);
            tokio::select! {
                biased;
                () = cancel_tok.cancelled() => break,
                () = notify.notified() => continue,
                () = tokio::time::sleep(sleep_dur) => {}
            }

            let Some(strong) = weak_core.upgrade() else {
                break;
            };
            let _ = send_lease_heartbeat_async(&strong).await;
        }
    });
}
/// HTTP worker client implementing [`crate::WorkerTransport`] over `:18880`
/// (`/rpc` or `/v1/rpc`) with isolated per-handle `kv_slot` tracking, content-addressable
/// `/blobs/{sha256}` streaming, `backon` retries, and `CancellationToken` abort.
pub struct HttpInklingWorkerClient {
    core: Arc<HttpWorkerSharedCore>,
    rpc_timeout: Duration,
    rpc_timeout_explicit: bool,
    cancel_token: CancellationToken,
    episode_deadline: Option<Instant>,
    active_kv_slot: Option<String>,
    owned_kv_slots: Mutex<BTreeSet<String>>,
    default_capture: CaptureRequest,
    manifest_mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
    mounted_cartridge: MountedCartridgeState,
    slot_closed: AtomicBool,
    default_dirty: AtomicBool,
    remote_cartridge_path: Option<String>,
    mount_epoch: Option<u64>,
    worker_pid: Option<u32>,
    frontier_max_batch_size: Option<usize>,
    executable_ready: bool,
    pub provenance: RuntimeProvenance,
}

impl std::fmt::Debug for HttpInklingWorkerClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ep = lock_unpoisoned(&self.core.active_endpoint).clone();
        f.debug_struct("HttpInklingWorkerClient")
            .field("active_endpoint", &ep)
            .field("origin_url", &self.core.blob_client.origin_url())
            .field("active_kv_slot", &self.active_kv_slot)
            .field("episode_deadline", &self.episode_deadline)
            .field("mounted_cartridge", &self.mounted_cartridge)
            .finish()
    }
}

impl Drop for HttpInklingWorkerClient {
    fn drop(&mut self) {
        self.close_slot();
    }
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
        let origin_url = derive_worker_origin_url(raw_url)?;
        let (rpc_timeout, rpc_timeout_explicit) = default_worker_rpc_timeout_with_flag();
        let client = build_http_worker_reqwest_client()?;
        let blob_client = HttpBlobClient::from_client_and_origin(client, origin_url);

        let core = Arc::new(HttpWorkerSharedCore {
            poisoned_reason: std::sync::OnceLock::new(),
            blob_client,
            active_endpoint: Mutex::new(primary),
            fallback_endpoint: fallback,
            trace_sink: Mutex::new(None),
            lease_id: Uuid::new_v4().to_string(),
            active_slots_registry: Mutex::new(BTreeSet::new()),
            heartbeat_interval_ms: AtomicU64::new(DEFAULT_HTTP_LEASE_HEARTBEAT_SECS * 1_000),
            heartbeat_notify: Arc::new(Notify::new()),
            heartbeat_cancel: CancellationToken::new(),
        });
        spawn_lease_heartbeat_keepalive(&core);

        Ok(Self {
            core,
            rpc_timeout,
            rpc_timeout_explicit,
            cancel_token: CancellationToken::new(),
            episode_deadline: None,
            active_kv_slot: None,
            owned_kv_slots: Mutex::new(BTreeSet::new()),
            default_capture: CaptureRequest::none(),
            manifest_mode_grammars,
            mounted_cartridge,
            slot_closed: AtomicBool::new(false),
            default_dirty: AtomicBool::new(false),
            remote_cartridge_path: None,
            mount_epoch: None,
            worker_pid: None,
            frontier_max_batch_size: None,
            executable_ready: false,
            provenance,
        })
    }

    /// Create an isolated `kv_slot`-bound handle sharing the underlying HTTP & `/blobs` cache.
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
        lock_unpoisoned(&self.core.active_slots_registry).insert(resolved.clone());
        Self {
            core: Arc::clone(&self.core),
            rpc_timeout: self.rpc_timeout,
            rpc_timeout_explicit: self.rpc_timeout_explicit,
            cancel_token: self.cancel_token.child_token(),
            episode_deadline: self.episode_deadline,
            active_kv_slot: Some(resolved),
            owned_kv_slots: Mutex::new(owned),
            default_capture: self.default_capture.clone(),
            manifest_mode_grammars: self.manifest_mode_grammars.clone(),
            mounted_cartridge: self.mounted_cartridge.clone(),
            slot_closed: AtomicBool::new(false),
            default_dirty: AtomicBool::new(false),
            remote_cartridge_path: self.remote_cartridge_path.clone(),
            mount_epoch: self.mount_epoch,
            worker_pid: self.worker_pid,
            frontier_max_batch_size: self.frontier_max_batch_size,
            executable_ready: self.executable_ready,
            provenance: self.provenance.clone(),
        }
    }

    #[must_use]
    pub fn with_cancellation_token(mut self, token: CancellationToken) -> Self {
        self.cancel_token = token;
        self
    }

    pub fn set_cancellation_token(&mut self, token: CancellationToken) {
        self.cancel_token = token;
    }

    #[must_use]
    pub const fn cancellation_token(&self) -> &CancellationToken {
        &self.cancel_token
    }

    #[must_use]
    pub fn with_episode_deadline(mut self, deadline: Option<Instant>) -> Self {
        self.episode_deadline = deadline;
        self
    }

    pub fn set_episode_deadline(&mut self, deadline: Option<Instant>) {
        self.episode_deadline = deadline;
    }

    #[must_use]
    pub const fn episode_deadline(&self) -> Option<Instant> {
        self.episode_deadline
    }

    #[must_use]
    pub fn blob_client(&self) -> &HttpBlobClient {
        &self.core.blob_client
    }

    #[must_use]
    pub fn endpoint_url(&self) -> String {
        lock_unpoisoned(&self.core.active_endpoint).clone()
    }

    #[must_use]
    pub fn origin_url(&self) -> &str {
        self.core.blob_client.origin_url()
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

    /// Configure the background `POST /lease/heartbeat` keepalive interval (`Duration::ZERO` pauses
    /// automatic ticks while handles stay live).
    #[must_use]
    pub fn with_lease_heartbeat_interval(self, interval: Duration) -> Self {
        self.set_lease_heartbeat_interval(interval);
        self
    }

    pub fn set_lease_heartbeat_interval(&self, interval: Duration) {
        let ms = u64::try_from(interval.as_millis()).unwrap_or(u64::MAX);
        self.core.heartbeat_interval_ms.store(ms, Ordering::Relaxed);
        self.core.heartbeat_notify.notify_waiters();
    }

    /// Send an immediate `POST /lease/heartbeat` keepalive request (`true` on `2xx`).
    pub fn send_lease_heartbeat_once(&self) -> Result<bool> {
        let core = Arc::clone(&self.core);
        run_http_future(async move { Ok(send_lease_heartbeat_async(&core).await) })
    }

    /// Stream `local_path` to `<origin>/blobs/{sha256}` (with local hash memoization & `HEAD` dedup).
    pub fn ensure_blob_uploaded(&self, local_path: &Path) -> Result<String> {
        self.core.blob_client.ensure_blob_uploaded_with_context(
            local_path,
            Some(&self.cancel_token),
            self.episode_deadline,
            self.active_kv_slot.as_deref().map(|slot| (slot, self.mount_guard())),
        )
    }

    /// Stream `GET <origin>/blobs/{sha256}` atomically into `dest_path`, verifying SHA-256 on the fly.
    pub fn download_blob_to_path(
        &self,
        sha256: &str,
        dest_path: &Path,
        delete_remote: bool,
    ) -> Result<()> {
        self.core.blob_client.download_blob_to_path_with_context(
            sha256,
            dest_path,
            delete_remote,
            Some(&self.cancel_token),
            self.episode_deadline,
            self.active_kv_slot.as_deref().map(|slot| (slot, self.mount_guard())),
        )
    }

    /// Fire a short (`3s` timeout) best-effort `POST /cancel-slots` for exact `slot_ids` (`B6`).
    pub fn cancel_remote_slots(&self, slot_ids: &[String]) {
        let targets: Vec<String> = slot_ids
            .iter()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .collect();
        if targets.is_empty() {
            return;
        }
        let client = self.core.blob_client.reqwest_client().clone();
        let origin = self.core.blob_client.origin_url().to_string();
        let _ = run_http_future(async move {
            send_cancel_slots_best_effort_async(&client, &origin, &targets, self.mount_guard()).await;
            Ok(())
        });
    }

    /// Fire a short (`3s` timeout) best-effort `POST /cancel/{slot_or_prefix}` to abort orphaned GPU decodes.
    pub fn cancel_remote_slot_or_prefix(&self, slot_or_prefix: &str) {
        let client = self.core.blob_client.reqwest_client().clone();
        let origin = self.core.blob_client.origin_url().to_string();
        let target = slot_or_prefix.trim().to_string();
        if target.is_empty() {
            return;
        }
        let _ = run_http_future(async move {
            send_cancel_best_effort_async(&client, &origin, &target, self.mount_guard()).await;
            Ok(())
        });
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

    pub fn clear_trace_jsonl(&mut self) {
        *lock_unpoisoned(&self.core.trace_sink) = None;
    }

    pub fn advance_trace_task_id(&self) {
        if let Some((_, ref mut task_id)) = *lock_unpoisoned(&self.core.trace_sink) {
            *task_id += 1;
        }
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

    /// Disarm `Drop`-time [`Self::close_slot`] cleanup for all currently tracked `owned_kv_slots`
    /// (and `default_dirty`), leaving warm KV slots resident on the HTTP worker across CLI slices.
    pub fn retain_owned_kv_slots_on_drop(&mut self) {
        self.default_dirty.store(false, Ordering::Relaxed);
        self.slot_closed.store(true, Ordering::Relaxed);
        let retained = std::mem::take(&mut *lock_unpoisoned(&self.owned_kv_slots));
        if !retained.is_empty() {
            let mut registry = lock_unpoisoned(&self.core.active_slots_registry);
            for slot in &retained {
                registry.remove(slot);
            }
        }
    }

    pub fn close_slot(&mut self) {
        let dirty_default = self.default_dirty.swap(false, Ordering::Relaxed);
        let was_closed = self.slot_closed.swap(true, Ordering::Relaxed);
        let mut slots = std::mem::take(&mut *lock_unpoisoned(&self.owned_kv_slots));
        if was_closed && !dirty_default && slots.is_empty() {
            return;
        }
        {
            let mut registry = lock_unpoisoned(&self.core.active_slots_registry);
            for slot in &slots {
                registry.remove(slot);
            }
        }
        if self.core.poisoned_reason.get().is_some() {
            for slot in slots {
                if self.can_cleanup_after_frontier_transport_loss(&slot) {
                    let _ = self.drop_slot_after_frontier_transport_loss(&slot);
                }
            }
            return;
        }
        slots.remove("default");
        if dirty_default {
            slots.insert("default".into());
        }
        for slot in slots {
            let request = if slot == "default" {
                WorkerRequest::ResetSession
            } else {
                WorkerRequest::DropKvSlot { kv_slot: slot.clone() }
            };
            let _ = self.send_close_slot_request(&slot, &request);
        }
    }

    pub(super) fn can_cleanup_after_frontier_transport_loss(&self, slot: &str) -> bool {
        // Only reclaim explicit names on the measured mount. The default
        // slot is shared and a later mount may have reused any old name.
        self.mount_epoch.is_some()
            && self.provenance.measured_hello.is_some()
            && matches!(self.core.poisoned_reason.get(), Some(WorkerRetirement::FrontierTransportLost))
            && !matches!(slot.trim(), "" | "default")
    }

    fn mount_guard(&self) -> http_policy::MountGuard<'_> {
        http_policy::MountGuard {
            release: self.provenance.bank_release.as_ref()
                .map_or("unreleased", |r| r.replay_sha256.as_str()),
            epoch: self.mount_epoch,
        }
    }

    pub const fn mount_epoch(&self) -> Option<u64> {
        self.mount_epoch
    }

    pub const fn worker_pid(&self) -> Option<u32> {
        self.worker_pid
    }

    pub fn frontier_max_batch_size(&self) -> Option<usize> {
        self.provenance.measured_hello.as_ref()
            .filter(|hello| hello.capabilities.contains("frontier_slot_batch"))
            .map(|_| self.frontier_max_batch_size.filter(|cap| *cap > 0).unwrap_or(8))
    }

    pub fn is_healthy(&self) -> bool {
        self.is_executable_ready()
    }

    pub(crate) fn mark_unhealthy_poisoned(&self, frontier_transport_lost: bool) {
        if frontier_transport_lost {
            self.core.retire(WorkerRetirement::FrontierTransportLost);
        } else {
            self.core.record_poison("fatal physical worker protocol violation");
        }
    }

    pub fn effective_tokenizer_json(&self) -> Result<Vec<u8>> {
        super::session_ops::collect_tokenizer(self.provenance.effective_tokenizer_sha256.clone(),
            |req| self.query_http_worker_on_slot(None, req))
    }

    pub fn measured_installed_substrate(&self) -> Result<portia_arch::wire::deployment::InstalledSubstrate> {
        let reply = self.query_http_worker_on_slot(None, &WorkerRequest::RuntimeMetadata {
            include_installed_substrate: true,
        })?;
        if let crate::stdio_client::protocol::WorkerResponse::RuntimeMetadata { mount_epoch, worker_pid, .. } = &reply {
            if self.mount_epoch.is_some() && self.mount_epoch != *mount_epoch {
                return Err(crate::RuntimeError::StaleMountEpoch {
                    message: format!("substrate measurement returned epoch {mount_epoch:?} for handle {:?}", self.mount_epoch),
                });
            }
            if self.worker_pid.is_some() && self.worker_pid != *worker_pid {
                return Err(WorkerLaunchError::MeasuredHelloMismatch {
                    detail: "substrate measurement came from a different resident process".into(),
                }.into());
            }
        }
        let mut expected = self.provenance.clone();
        expected.cartridge_path.clone_from(&self.remote_cartridge_path);
        super::session_ops::validate_substrate(reply, &expected, &self.mounted_cartridge, self.is_executable_ready())
    }

    fn effective_capture<'a>(&'a self, explicit: &'a CaptureRequest) -> &'a CaptureRequest {
        if explicit.is_empty() {
            &self.default_capture
        } else {
            explicit
        }
    }
}
