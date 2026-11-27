//! HTTP worker transport (`HttpInklingWorkerClient`) over `http://.../rpc` or `http://.../v1/rpc`
//! paired with content-addressable `/blobs/{sha256}` streaming (`HttpBlobClient`), `backon`
//! idempotent retries (`Idempotency-Key` + `X-Portia-Request-Id`), `CancellationToken` +
//! `episode_deadline` `/cancel/{slot}` abort, and hot-swappable `ReloadCartridgeBundle` sync.

mod cas_blobs;
mod configured;

pub use cas_blobs::{
    build_http_worker_reqwest_client, derive_worker_origin_url, hash_local_file_sha256,
    HttpBlobClient,
};
pub use configured::ConfiguredWorkerClient;

use super::mount_state::{
    is_unpatched_base_or_stock_sentinel, MountedCartridgeState, RuntimeProvenance,
};
use super::pipes::{
    default_worker_rpc_timeout_with_flag, effective_timeout_for_request, merge_legacy_capture,
};
use super::protocol::{
    CaptureRequest, ClonedKvSlotOutcome, ConsumeTokenOutcome,
    GeneratedDeflatedSiblingsOutcome, GeneratedQwenDeflatedSiblingsOutcome,
    GeneratedRawTokensBatchOutcome, GeneratedRawTokensOutcome, GeneratedSpanOutcome,
    InactiveSlotsPagedOutcome, InspectedBf16ForwardOutcome, PrefillOutcome,
    ReplayedDeflatedTurnOutcome, ReplayedSnapshotOutcome, SampledTokenOutcome,
    SpanBatchMemberOutcome, SplicedKvSlotOutcome, Visit48SidecarOutcome, WorkerRequest,
    WorkerResponse, WorkerTransport,
};
use crate::error::{Result, RuntimeError, WorkerFatalError, WorkerLaunchError};
use backon::Retryable;
use cas_blobs::{
    clamp_timeout_to_deadline, classify_reqwest_err, idempotent_backoff_policy,
    is_transient_http_status, lock_unpoisoned, run_http_future, send_cancel_best_effort_async,
    send_cancel_slots_best_effort_async, shared_http_runtime, HttpAttemptError,
};
use portia_compiler::inkling::d1_bundle::states_io::append_d1_states_safetensors;
use portia_compiler::model_identity::{
    normalize_model_identifier, resolve_model_family, verify_measured_worker_hello,
};
use portia_compiler::wire_layer::LayerMap;
use portia_core::coords::VisitStepIndex;
use portia_core::exo::{
    Collar4SpliceWireSpec, ExoAnchorKind, ExoDeflatedSiblingsRequest, KvSlotId, ReplaySuffixSpan,
    SnapshotId, Visit41DeflationWireSpec,
};
use portia_core::relay::protocol::inkling_exo_isa::{
    ExoDeflatedTurnInterventionSpec, ExoIsaTurnOutput,
};
use portia_core::relay::protocol::{
    DeflatedSiblingsWireReply, DeflatedSiblingsWireRequest, ExoIsaTurnRequestSpec,
    GenerateRawTokensBatchRequest, GenerateRawTokensRequest, InspectBf16ForwardRequest,
    QwenDeflatedSiblingsRequest,
};
use portia_core::relay::{BankResolutionPolicy, RelayPhase};
use portia_core::{
    CartridgeBank, CartridgeRequestSpec, GrammarCartridgeSpec, KvPrefillDisposition,
    LotlNormalizedWireChunk, Mode, PenOwner,
};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

/// Default periodic `POST /lease/heartbeat` interval (`60s`) keeping active HTTP worker leases
/// warm during long Docker `Commit.verify_cmd` or separate-container verifier runs.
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

struct HttpWorkerSharedCore {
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

fn compute_v41_anchor_offset(kinds: &[ExoAnchorKind], k_rows: usize) -> usize {
    if k_rows <= 1 {
        return 0;
    }
    kinds
        .iter()
        .take(k_rows)
        .position(|k| matches!(k, ExoAnchorKind::TurnOpenThink | ExoAnchorKind::CotEndHandoff))
        .unwrap_or(0)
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

    if !(200..300).contains(&http_status) {
        if let Ok(WorkerResponse::Error { message }) =
            serde_json::from_value::<WorkerResponse>(val)
        {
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

fn is_daemon_json_error_body(raw: &str) -> bool {
    matches!(
        serde_json::from_str::<WorkerResponse>(raw.trim()),
        Ok(WorkerResponse::Error { .. })
    )
}

#[derive(Debug, Clone)]
enum HttpCancelTarget {
    ExactSlots(Vec<String>),
    Prefix(String),
}

async fn send_http_cancel_target_async(
    client: &reqwest::Client,
    origin_url: &str,
    target: &HttpCancelTarget,
) {
    match target {
        HttpCancelTarget::ExactSlots(slots) => {
            send_cancel_slots_best_effort_async(client, origin_url, slots).await;
        }
        HttpCancelTarget::Prefix(prefix) => {
            send_cancel_best_effort_async(client, origin_url, prefix).await;
        }
    }
}

fn infer_cancel_target_for_request(
    kv_slot: Option<&str>,
    req: &WorkerRequest,
) -> Option<HttpCancelTarget> {
    let clean_slot = || {
        kv_slot
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    };
    let single = |opt: Option<String>| opt.map(|s| HttpCancelTarget::ExactSlots(vec![s]));
    match req {
        WorkerRequest::RuntimeMetadata
        | WorkerRequest::ReloadCartridgeBundle { .. }
        | WorkerRequest::ReloadCartridge { .. }
        | WorkerRequest::PageInactiveSlots { .. }
        | WorkerRequest::DropKvSlot { .. }
        | WorkerRequest::GenerateRawTokensBatch { .. }
        | WorkerRequest::InspectBf16Forward { .. } => None,
        WorkerRequest::DropKvSlotsPrefix { prefix } => {
            let p = prefix.trim();
            (!p.is_empty()).then(|| HttpCancelTarget::Prefix(p.to_owned()))
        }
        WorkerRequest::CloneKvSlot { dst_kv_slot, .. } => {
            let d = dst_kv_slot.trim();
            single((!d.is_empty()).then(|| d.to_owned()))
        }
        WorkerRequest::GenerateSpan { spec } => single(
            spec.kv_slot
                .as_ref()
                .map(|s| s.as_str().trim().to_owned())
                .filter(|s| !s.is_empty())
                .or_else(clean_slot)
                .or_else(|| Some("default".to_string())),
        ),
        WorkerRequest::GenerateDeflatedSiblings { request } => {
            let mut slots = Vec::new();
            let src = request
                .explicit_kv_slot()
                .map(|s| s.as_str().trim().to_owned())
                .filter(|s| !s.is_empty())
                .or_else(clean_slot)
                .unwrap_or_else(|| "default".to_string());
            slots.push(src);
            if let DeflatedSiblingsWireRequest::Inkling(ref ink) = request {
                for tgt in &ink.target_kv_slots {
                    let clean = tgt.as_str().trim();
                    if !clean.is_empty() && !slots.iter().any(|s| s == clean) {
                        slots.push(clean.to_owned());
                    }
                }
            }
            Some(HttpCancelTarget::ExactSlots(slots))
        }
        WorkerRequest::GenerateRawTokens { request } => single(
            request
                .slot_id
                .as_deref()
                .or(request.prefix_slot_id.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .or_else(clean_slot)
                .or_else(|| Some("default".to_string())),
        ),
        WorkerRequest::GenerateSpanBatch { specs } => {
            let default_slot = clean_slot().unwrap_or_else(|| "default".to_string());
            let mut slots: Vec<String> = Vec::with_capacity(specs.len());
            for s in specs {
                let sid = s
                    .kv_slot
                    .as_ref()
                    .map(|k| k.as_str().trim())
                    .filter(|k| !k.is_empty())
                    .map_or_else(|| default_slot.clone(), str::to_owned);
                if !slots.iter().any(|existing| existing == &sid) {
                    slots.push(sid);
                }
            }
            (!slots.is_empty()).then_some(HttpCancelTarget::ExactSlots(slots))
        }
        WorkerRequest::ResetSession
        | WorkerRequest::ResetTaskState
        | WorkerRequest::Prefill { .. }
        | WorkerRequest::SampleToken { .. }
        | WorkerRequest::ConsumeToken { .. }
        | WorkerRequest::ReplayFromSnapshot { .. }
        | WorkerRequest::ReplayDeflatedTurn { .. }
        | WorkerRequest::SpliceKvSlot { .. }
        | WorkerRequest::CaptureVisit48Sidecar { .. } => {
            single(clean_slot().or_else(|| Some("default".to_string())))
        }
    }
}

fn persist_inline_basis(path: &Path, rows: &[Vec<f32>]) -> Result<()> {
    use safetensors::tensor::{Dtype, TensorView};

    let width = rows.first().map_or(0, Vec::len);
    if let Some(row) = rows.iter().find(|row| row.len() != width) {
        return Err(WorkerFatalError::ProtocolMismatch(format!(
            "ragged basis_vectors row len {} != {width}",
            row.len()
        ))
        .into());
    }
    let data: Vec<u8> = rows.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    let basis = TensorView::new(Dtype::F32, vec![rows.len(), width], &data)
        .map_err(|e| WorkerFatalError::ProtocolMismatch(format!("invalid inline basis: {e}")))?;

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    let tmp = tempfile::NamedTempFile::new_in(parent)?.into_temp_path();
    safetensors::serialize_to_file([("basis", basis)], None, &tmp).map_err(std::io::Error::other)?;
    // The serializer replaces its output inode. Sync the completed file before publishing it.
    std::fs::File::open(&tmp)?.sync_all()?;
    tmp.persist(path).map_err(|e| e.error)?;
    Ok(())
}

/// HTTP worker client implementing [`WorkerTransport`] over `:18880`
/// (`/rpc` or `/v1/rpc`) with isolated per-handle `kv_slot` tracking, content-addressable
/// `/blobs/{sha256}` streaming, `backon` retries, and `CancellationToken` abort.
pub struct HttpInklingWorkerClient {
    core: Arc<HttpWorkerSharedCore>,
    rpc_timeout: Duration,
    rpc_timeout_explicit: bool,
    cancel_token: CancellationToken,
    episode_deadline: Option<Instant>,
    active_kv_slot: Option<String>,
    owned_kv_slots: BTreeSet<String>,
    default_capture: CaptureRequest,
    manifest_mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
    mounted_cartridge: MountedCartridgeState,
    slot_closed: bool,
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
            owned_kv_slots: BTreeSet::new(),
            default_capture: CaptureRequest::none(),
            manifest_mode_grammars,
            mounted_cartridge,
            slot_closed: false,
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
            owned_kv_slots: owned,
            default_capture: self.default_capture.clone(),
            manifest_mode_grammars: self.manifest_mode_grammars.clone(),
            mounted_cartridge: self.mounted_cartridge.clone(),
            slot_closed: false,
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
        self.core
            .heartbeat_interval_ms
            .store(ms, Ordering::Relaxed);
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
            self.active_kv_slot.as_deref(),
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
            self.active_kv_slot.as_deref(),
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
            send_cancel_slots_best_effort_async(&client, &origin, &targets).await;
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
            send_cancel_best_effort_async(&client, &origin, &target).await;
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

    pub fn load_manifest_from_cartridge_path(&mut self, cartridge_path: &Path) -> Result<()> {
        if is_unpatched_base_or_stock_sentinel(cartridge_path) {
            self.mounted_cartridge = MountedCartridgeState::UnpatchedBaseTrunk;
            self.manifest_mode_grammars.clear();
            return Ok(());
        }
        let resolved = super::launch::resolve_explicit_cartridge_against_roots(cartridge_path);
        let (grammars, banks) = super::pipes::load_manifest_mode_grammars_and_banks(&resolved)?;
        self.manifest_mode_grammars = grammars;
        self.mounted_cartridge = MountedCartridgeState::LoadedManifest {
            available_banks: banks,
        };
        Ok(())
    }

    #[must_use]
    pub const fn is_executable_ready(&self) -> bool {
        self.executable_ready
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
            WorkerResponse::Error { message } => {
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
                    super::launch::resolve_explicit_cartridge_against_roots(cartridge_path);
                self.load_manifest_from_cartridge_path(&resolved)?;
                let (local_sha, _) = self.core.blob_client.compute_cached_file_sha256(&resolved)?;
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

    fn prepare_http_visit41_spec(&self, def: &mut Visit41DeflationWireSpec) -> Result<()> {
        if let Some(st_path) = def.safetensors_path.take() {
            let sha = self.ensure_blob_uploaded(&st_path)?;
            def.safetensors_blob_sha256 = Some(sha);
            def.safetensors_path = None;
        }
        Ok(())
    }

    fn append_states_blob_and_rebase_output(
        &self,
        sha256: &str,
        dest_path: &Path,
        fallback_anchor_kinds: &[ExoAnchorKind],
        output: &mut ExoIsaTurnOutput,
    ) -> Result<()> {
        let parent = dest_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent)?;
        let stage_path = parent.join(format!(
            ".{}.slab.{}.safetensors",
            dest_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("states"),
            Uuid::new_v4()
        ));
        if let Err(err) = self.download_blob_to_path(sha256, &stage_path, false) {
            let _ = std::fs::remove_file(&stage_path);
            return Err(err);
        }
        let (base_row, k_rows) =
            append_d1_states_safetensors(dest_path, &stage_path).map_err(|err| {
                WorkerFatalError::ProtocolMismatch(format!(
                    "appending states to {} failed: {err}. Staged slab retained at {}",
                    dest_path.display(),
                    stage_path.display()
                ))
            })?;
        let _ = std::fs::remove_file(stage_path);
        let local_base = i64::try_from(base_row)
            .map_err(|_| WorkerFatalError::ProtocolMismatch("anchor ID exceeds i64".into()))?;

        if let Some(&worker_min_aid) = output.anchor_ids_by_kind.values().min() {
            let delta = local_base - worker_min_aid;
            for aid in output.anchor_ids_by_kind.values_mut() {
                *aid += delta;
            }
            for ef in &mut output.top8_expert_fires {
                ef.anchor_id += delta;
            }
            for sp in &mut output.attn_spans {
                sp.anchor_id += delta;
            }
            output.visit41_anchor_id = output
                .anchor_ids_by_kind
                .get(&ExoAnchorKind::TurnOpenThink)
                .or_else(|| output.anchor_ids_by_kind.get(&ExoAnchorKind::CotEndHandoff))
                .copied()
                .or_else(|| output.visit41_anchor_id.map(|old| old + delta));
            return Ok(());
        }

        let effective_kinds = if !output.captured_anchor_kinds.is_empty() {
            output.captured_anchor_kinds.as_slice()
        } else {
            fallback_anchor_kinds
        };
        let offset = compute_v41_anchor_offset(effective_kinds, k_rows);
        let local_aid = i64::try_from(base_row + offset)
            .map_err(|_| WorkerFatalError::ProtocolMismatch("anchor ID exceeds i64".into()))?;
        if let Some(old_v41) = output.visit41_anchor_id {
            let delta = local_aid - old_v41;
            for ef in &mut output.top8_expert_fires {
                ef.anchor_id += delta;
            }
            for sp in &mut output.attn_spans {
                sp.anchor_id += delta;
            }
        }
        output.visit41_anchor_id = Some(local_aid);
        Ok(())
    }

    fn prepare_http_turn_spec(&self, spec: &mut ExoIsaTurnRequestSpec) -> Result<Option<PathBuf>> {
        if let Some(ref mut def) = spec.visit41_deflator {
            self.prepare_http_visit41_spec(def)?;
        }
        let out_states = spec.states_safetensors_out.take();
        if out_states.is_some() {
            spec.emit_states_blob = true;
        }
        Ok(out_states)
    }

    fn send_raw_rpc_on_slot(
        &self,
        kv_slot: Option<&str>,
        req: &WorkerRequest,
    ) -> Result<WorkerResponse> {
        let body_json = req.to_wire_json_with_slot(kv_slot)?;
        let base_timeout =
            effective_timeout_for_request(self.rpc_timeout, self.rpc_timeout_explicit, req);
        let episode_deadline = self.episode_deadline;
        let cancel_tok = self.cancel_token.clone();
        let cancel_target = infer_cancel_target_for_request(kv_slot, req);

        let client = self.core.blob_client.reqwest_client().clone();
        let origin_url = self.core.blob_client.origin_url().to_string();
        let primary_url = lock_unpoisoned(&self.core.active_endpoint).clone();
        let fallback_url = self.core.fallback_endpoint.clone();
        let request_id = Uuid::new_v4().to_string();

        let overall_timeout = match clamp_timeout_to_deadline(base_timeout, episode_deadline) {
            Ok(d) => d,
            Err(zero) => {
                if let Some(ref target) = cancel_target {
                    run_http_future(async move {
                        send_http_cancel_target_async(&client, &origin_url, target).await;
                        Ok(())
                    })?;
                }
                return Err(WorkerFatalError::Timeout(zero).into());
            }
        };

        let (status, resp_text, latched_fallback) = run_http_future(async move {
            let send_with_retries = |target_url: String, payload: String, rid: String| {
                let c = client.clone();
                let tok = cancel_tok.clone();
                async move {
                    (|| {
                        let c_inner = c.clone();
                        let u_inner = target_url.clone();
                        let p_inner = payload.clone();
                        let rid_inner = rid.clone();
                        let tok_inner = tok.clone();
                        async move {
                            if tok_inner.is_cancelled() {
                                return Err(HttpAttemptError::Cancelled);
                            }
                            let attempt_to = clamp_timeout_to_deadline(base_timeout, episode_deadline)
                                .map_err(HttpAttemptError::Timeout)?;

                            let resp = c_inner
                                .post(&u_inner)
                                .header("Content-Type", "application/json")
                                .header("Idempotency-Key", &rid_inner)
                                .header("X-Portia-Request-Id", &rid_inner)
                                .timeout(attempt_to)
                                .body(p_inner)
                                .send()
                                .await
                                .map_err(|e| {
                                    classify_reqwest_err(e, &format!("POST {u_inner}"), attempt_to)
                                })?;

                            let code = resp.status().as_u16();
                            let text = resp.text().await.map_err(|e| {
                                classify_reqwest_err(e, &format!("read {u_inner} body"), attempt_to)
                            })?;
                            if is_transient_http_status(code) {
                                return Err(HttpAttemptError::Transient(format!(
                                    "POST {u_inner} returned HTTP {code}: {}",
                                    text.chars().take(256).collect::<String>()
                                )));
                            }
                            Ok::<(u16, String), HttpAttemptError>((code, text))
                        }
                    })
                    .retry(idempotent_backoff_policy())
                    .when(|err: &HttpAttemptError| {
                        err.is_retryable()
                            && !tok.is_cancelled()
                            && episode_deadline.is_none_or(|dl| Instant::now() < dl)
                    })
                    .await
                }
            };

            let rpc_fut = async {
                let (code, text) =
                    send_with_retries(primary_url.clone(), body_json.clone(), request_id.clone())
                        .await?;
                if code == 404 && !is_daemon_json_error_body(&text) {
                    if let Some(alt) = fallback_url.filter(|u| u != &primary_url) {
                        let (alt_code, alt_text) =
                            send_with_retries(alt.clone(), body_json, request_id).await?;
                        if alt_code != 404 {
                            return Ok((alt_code, alt_text, Some(alt)));
                        }
                    }
                }
                Ok::<(u16, String, Option<String>), HttpAttemptError>((code, text, None))
            };

            tokio::select! {
                biased;
                () = cancel_tok.cancelled() => {
                    if let Some(ref target) = cancel_target {
                        send_http_cancel_target_async(&client, &origin_url, target).await;
                    }
                    Err(HttpAttemptError::Cancelled.into_runtime_error())
                }
                timed = tokio::time::timeout(overall_timeout, rpc_fut) => {
                    match timed {
                        Ok(Ok(triple)) => Ok(triple),
                        Ok(Err(err)) => {
                            if matches!(err, HttpAttemptError::Timeout(_) | HttpAttemptError::Cancelled) {
                                if let Some(ref target) = cancel_target {
                                    send_http_cancel_target_async(&client, &origin_url, target).await;
                                }
                            }
                            Err(err.into_runtime_error())
                        }
                        Err(_) => {
                            if let Some(ref target) = cancel_target {
                                send_http_cancel_target_async(&client, &origin_url, target).await;
                            }
                            Err(WorkerFatalError::Timeout(overall_timeout).into())
                        }
                    }
                }
            }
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
            {
                let mut reg = lock_unpoisoned(&self.core.active_slots_registry);
                for s in &slots {
                    reg.remove(s);
                }
            }
            if Arc::strong_count(&self.core) > 1 && !self.cancel_token.is_cancelled() {
                let client = self.core.blob_client.reqwest_client().clone();
                let url = self.endpoint_url();
                for s in slots {
                    if s != "default" {
                        let req = WorkerRequest::DropKvSlot { kv_slot: s };
                        if let Ok(body_json) = req.to_wire_json_with_slot(None) {
                            let c = client.clone();
                            let u = url.clone();
                            let rid = Uuid::new_v4().to_string();
                            let _ = run_http_future(async move {
                                let _ = c
                                    .post(&u)
                                    .header("Content-Type", "application/json")
                                    .header("Idempotency-Key", &rid)
                                    .header("X-Portia-Request-Id", &rid)
                                    .timeout(Duration::from_secs(2))
                                    .body(body_json)
                                    .send()
                                    .await;
                                Ok(())
                            });
                        }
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
            lock_unpoisoned(&self.core.active_slots_registry).insert(trimmed.to_string());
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
                prefix_sha256,
            } => {
                if src_kv_slot.trim() != resolved_src || dst_kv_slot.trim() != dst_trimmed {
                    return Err(WorkerFatalError::ProtocolMismatch(format!(
                        "clone_kv_slot echoed mismatched slot IDs: requested ({resolved_src:?} -> {dst_trimmed:?}), got ({src_kv_slot:?} -> {dst_kv_slot:?})"
                    ))
                    .into());
                }
                if existed {
                    self.owned_kv_slots.insert(dst_kv_slot.clone());
                    lock_unpoisoned(&self.core.active_slots_registry).insert(dst_kv_slot.clone());
                    self.slot_closed = false;
                }
                Ok(ClonedKvSlotOutcome {
                    src_kv_slot,
                    dst_kv_slot,
                    existed,
                    reprefilled,
                    seq_len,
                    prefix_sha256,
                })
            }
            WorkerResponse::UnknownOp { .. } => Ok(ClonedKvSlotOutcome {
                src_kv_slot: resolved_src,
                dst_kv_slot: dst_trimmed.to_string(),
                existed: false,
                reprefilled: false,
                seq_len: 0,
                prefix_sha256: None,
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
        lock_unpoisoned(&self.core.active_slots_registry).remove(target);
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

    fn drop_kv_slots_prefix(&mut self, prefix: &str) -> Result<Vec<String>> {
        let trimmed = prefix.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        let matching_owned: Vec<String> = self
            .owned_kv_slots
            .iter()
            .filter(|s| s.starts_with(trimmed))
            .cloned()
            .collect();
        for s in &matching_owned {
            self.owned_kv_slots.remove(s);
        }
        lock_unpoisoned(&self.core.active_slots_registry).retain(|s| !s.starts_with(trimmed));
        if self
            .active_kv_slot
            .as_deref()
            .is_some_and(|s| s.starts_with(trimmed))
        {
            self.active_kv_slot = None;
        }
        let req = WorkerRequest::DropKvSlotsPrefix {
            prefix: trimmed.to_string(),
        };
        match self.send_raw_rpc_on_slot(None, &req)? {
            WorkerResponse::DroppedKvSlots { dropped_slots } => Ok(dropped_slots),
            WorkerResponse::UnknownOp { .. } => {
                let mut fallback_dropped = Vec::new();
                for s in matching_owned {
                    let single_req = WorkerRequest::DropKvSlot { kv_slot: s.clone() };
                    if matches!(
                        self.send_raw_rpc_on_slot(None, &single_req),
                        Ok(WorkerResponse::KvSlotDropped { existed: true, .. })
                    ) {
                        fallback_dropped.push(s);
                    }
                }
                Ok(fallback_dropped)
            }
            WorkerResponse::Error { .. } => Ok(Vec::new()),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "unexpected response to drop_kv_slots_prefix: {other:?}"
            ))
            .into()),
        }
    }

    fn set_episode_deadline(&mut self, deadline: Option<Instant>) {
        Self::set_episode_deadline(self, deadline);
    }

    fn set_cancellation_token(&mut self, token: CancellationToken) {
        Self::set_cancellation_token(self, token);
    }

    fn cancel_slots(&mut self, slot_ids: &[String]) {
        self.cancel_remote_slots(slot_ids);
    }

    fn cancel_slot_or_prefix(&mut self, slot_or_prefix: &str) {
        self.cancel_remote_slot_or_prefix(slot_or_prefix);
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
            } => Ok(PrefillOutcome {
                token_ids,
                captured_layers: merge_legacy_capture(captured_layers, captured_pre_mlp, fb),
                captured_sites,
                top_token_ids,
            }),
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
            } => Ok(ConsumeTokenOutcome {
                token_ids,
                captured_layers: merge_legacy_capture(captured_layers, captured_pre_mlp, fb),
                captured_sites,
                top_token_ids,
            }),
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
        let anchor_kinds = spec.capture_anchor_kinds.clone();
        let requested_states_out = self.prepare_http_turn_spec(&mut spec)?;
        let req = WorkerRequest::GenerateSpan { spec };
        let slot = self.active_kv_slot.clone();
        match self.query_http_worker_on_slot(slot.as_deref(), &req)? {
            WorkerResponse::GeneratedSpan { mut output } => {
                if let (Some(out_p), Some(sha)) =
                    (requested_states_out, output.states_blob_sha256.clone())
                {
                    self.append_states_blob_and_rebase_output(
                        &sha,
                        &out_p,
                        &anchor_kinds,
                        &mut output,
                    )?;
                }
                Ok(output)
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected GeneratedSpan response, got {other:?}"
            ))
            .into()),
        }
    }

    fn generate_span_batch_settled(
        &mut self,
        mut specs: Vec<ExoIsaTurnRequestSpec>,
        capture: &CaptureRequest,
    ) -> Result<Vec<SpanBatchMemberOutcome>> {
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
        let default_slot = self.active_kv_slot.as_deref().unwrap_or("default");
        let mut requested_states_outs = Vec::with_capacity(specs.len());
        let mut slot_ids = Vec::with_capacity(specs.len());
        for spec in &mut specs {
            let sid = spec
                .kv_slot
                .as_ref()
                .map_or_else(|| default_slot.to_string(), |k| k.as_str().trim().to_string());
            if !sid.is_empty() {
                self.owned_kv_slots.insert(sid.clone());
                lock_unpoisoned(&self.core.active_slots_registry).insert(sid.clone());
                self.slot_closed = false;
            }
            slot_ids.push(sid);
            let kinds = spec.capture_anchor_kinds.clone();
            requested_states_outs.push((self.prepare_http_turn_spec(spec)?, kinds));
        }
        let req = WorkerRequest::GenerateSpanBatch { specs };
        let slot = self.active_kv_slot.clone();
        match self.send_raw_rpc_on_slot(slot.as_deref(), &req)? {
            WorkerResponse::GeneratedSpanBatch { mut outputs } => {
                if outputs.len() != slot_ids.len() {
                    return Err(WorkerFatalError::ProtocolMismatch(format!(
                        "GeneratedSpanBatch returned {} outputs for {} requested specs",
                        outputs.len(),
                        slot_ids.len()
                    ))
                    .into());
                }
                for ((out_opt, kinds), output) in
                    requested_states_outs.into_iter().zip(outputs.iter_mut())
                {
                    if let (Some(out_p), Some(sha)) = (out_opt, output.states_blob_sha256.clone()) {
                        self.append_states_blob_and_rebase_output(&sha, &out_p, &kinds, output)?;
                    }
                }
                Ok(slot_ids
                    .into_iter()
                    .zip(outputs)
                    .map(|(slot_id, out)| SpanBatchMemberOutcome::Committed {
                        slot_id,
                        output: Box::new(out),
                    })
                    .collect())
            }
            WorkerResponse::GeneratedSpanBatchPartial { mut outcomes } => {
                if outcomes.len() != slot_ids.len() {
                    return Err(WorkerFatalError::ProtocolMismatch(format!(
                        "GeneratedSpanBatchPartial returned {} outcomes for {} requested specs",
                        outcomes.len(),
                        slot_ids.len()
                    ))
                    .into());
                }
                for ((out_opt, kinds), outcome) in
                    requested_states_outs.into_iter().zip(outcomes.iter_mut())
                {
                    if let SpanBatchMemberOutcome::Committed { output, .. } = outcome {
                        if let (Some(out_p), Some(sha)) =
                            (out_opt, output.states_blob_sha256.clone())
                        {
                            self.append_states_blob_and_rebase_output(
                                &sha, &out_p, &kinds, output,
                            )?;
                        }
                    }
                }
                Ok(outcomes)
            }
            WorkerResponse::Error { message } => {
                Err(WorkerFatalError::RemoteWorkerError { message }.into())
            }
            WorkerResponse::UnknownOp { op } => Err(WorkerFatalError::UnknownOp { op }.into()),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected GeneratedSpanBatch response, got {other:?}"
            ))
            .into()),
        }
    }

    fn generate_span_batch(
        &mut self,
        specs: Vec<ExoIsaTurnRequestSpec>,
        capture: &CaptureRequest,
    ) -> Result<Vec<GeneratedSpanOutcome>> {
        let outcomes = self.generate_span_batch_settled(specs, capture)?;
        let mut outputs = Vec::with_capacity(outcomes.len());
        let mut first_err: Option<String> = None;
        for item in outcomes {
            match item {
                SpanBatchMemberOutcome::Committed { output, .. } => outputs.push(*output),
                SpanBatchMemberOutcome::Failed { slot_id, error } => {
                    if first_err.is_none() {
                        first_err = Some(format!("slot {slot_id:?}: {error}"));
                    }
                }
            }
        }
        if let Some(message) = first_err {
            return Err(WorkerFatalError::RemoteWorkerError { message }.into());
        }
        Ok(outputs)
    }

    fn generate_deflated_siblings(
        &mut self,
        mut request: ExoDeflatedSiblingsRequest,
    ) -> Result<GeneratedDeflatedSiblingsOutcome> {
        request.validate()?;
        for sid in &request.target_kv_slots {
            let clean = sid.as_str().trim();
            if !clean.is_empty() {
                self.owned_kv_slots.insert(clean.to_string());
                lock_unpoisoned(&self.core.active_slots_registry).insert(clean.to_string());
                self.slot_closed = false;
            }
        }
        if request.base_turn.capture_sites.is_empty() && !self.default_capture.sites.is_empty() {
            request.base_turn.capture_sites = self.default_capture.sites.clone();
            request.base_turn.capture_residual = self.default_capture.values.includes_residual();
        }
        if let Some(ref mut ws) = request.whitener_spec {
            self.prepare_http_visit41_spec(ws)?;
        }
        let base_anchor_kinds = request.base_turn.capture_anchor_kinds.clone();
        let base_states_out = self.prepare_http_turn_spec(&mut request.base_turn)?;
        let requested_basis_out = request.basis_safetensors_out.take();
        if requested_basis_out.is_some() {
            request.emit_basis_blob = true;
        }
        let req = WorkerRequest::GenerateDeflatedSiblings {
            request: DeflatedSiblingsWireRequest::Inkling(request.clone()),
        };
        let slot = self.active_kv_slot.clone();
        match self.query_http_worker_on_slot(slot.as_deref(), &req)? {
            WorkerResponse::GeneratedDeflatedSiblings {
                reply: DeflatedSiblingsWireReply::Inkling(mut reply),
            } => {
                reply.validate_against(&request)?;
                if let Some(out_p) = requested_basis_out {
                    if let Some(ref sha) = reply.basis_blob_sha256 {
                        self.download_blob_to_path(sha, &out_p, false)?;
                        reply.basis_safetensors_path = Some(out_p);
                    } else if !reply.basis_vectors.is_empty() {
                        persist_inline_basis(&out_p, &reply.basis_vectors)?;
                        reply.basis_safetensors_path = Some(out_p);
                    }
                }
                if let Some(ref st_p) = base_states_out {
                    for sib in &mut reply.siblings {
                        if let Some(sha) = sib.states_blob_sha256.clone() {
                            self.append_states_blob_and_rebase_output(
                                &sha,
                                st_p,
                                &base_anchor_kinds,
                                sib,
                            )?;
                        }
                    }
                }
                Ok(reply)
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected Inkling GeneratedDeflatedSiblings response, got {other:?}"
            ))
            .into()),
        }
    }

    fn generate_qwen_deflated_siblings(
        &mut self,
        mut request: QwenDeflatedSiblingsRequest,
    ) -> Result<GeneratedQwenDeflatedSiblingsOutcome> {
        request.validate()?;
        if request.qwen_turn.capture_layers.is_empty() && !self.default_capture.layers.is_empty() {
            request.qwen_turn.capture_layers = self.default_capture.layers.clone();
            request.qwen_turn.capture_residual = self.default_capture.values.includes_residual();
        }
        let is_remote = super::is_remote_http_worker_url(&self.endpoint_url());
        if let Some(ref mut wr) = request.whitener_ref {
            if wr.blob_sha256.is_none() {
                if let Some(ref st_path) = wr.safetensors_path {
                    if st_path.is_file() {
                        let uploaded_sha = self.ensure_blob_uploaded(st_path)?;
                        if !uploaded_sha.eq_ignore_ascii_case(&wr.sha256) {
                            return Err(WorkerFatalError::ProtocolMismatch(format!(
                                "whitener_ref file {} SHA-256 ({uploaded_sha}) != declared whitener_ref.sha256 ({})",
                                st_path.display(),
                                wr.sha256
                            ))
                            .into());
                        }
                        wr.blob_sha256 = Some(uploaded_sha);
                        if is_remote {
                            wr.safetensors_path = None;
                        }
                    } else if is_remote {
                        return Err(WorkerFatalError::ProtocolMismatch(format!(
                            "remote HTTP worker cannot read missing local whitener_ref.safetensors_path {}",
                            st_path.display()
                        ))
                        .into());
                    }
                }
            }
        }
        let requested_basis_out = if is_remote {
            let p = request.basis_safetensors_out.take();
            if p.is_some() {
                request.emit_basis_blob = true;
            }
            p
        } else {
            None
        };
        let requested_sidecar_out = if is_remote {
            let p = request.qwen_turn.sidecar_safetensors_out.take();
            if p.is_some() {
                request.qwen_turn.emit_sidecar_blob = true;
            }
            p
        } else {
            None
        };
        let req = WorkerRequest::GenerateDeflatedSiblings {
            request: DeflatedSiblingsWireRequest::Qwen(request.clone()),
        };
        let slot = self.active_kv_slot.clone();
        match self.query_http_worker_on_slot(slot.as_deref(), &req)? {
            WorkerResponse::GeneratedDeflatedSiblings {
                reply: DeflatedSiblingsWireReply::Qwen(mut reply),
            } => {
                reply.validate_against(&request)?;
                if let (Some(out_p), Some(ref sha)) =
                    (requested_basis_out, &reply.basis_blob_sha256)
                {
                    self.download_blob_to_path(sha, &out_p, true)?;
                    reply.basis_safetensors_path = Some(out_p);
                }
                if let (Some(out_p), Some(ref sha)) =
                    (requested_sidecar_out, &reply.sidecar_blob_sha256)
                {
                    self.download_blob_to_path(sha, &out_p, true)?;
                    reply.sidecar_safetensors_path = Some(out_p);
                }
                Ok(reply)
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected Qwen GeneratedDeflatedSiblings response, got {other:?}"
            ))
            .into()),
        }
    }

    fn generate_raw_tokens(
        &mut self,
        request: GenerateRawTokensRequest,
    ) -> Result<GeneratedRawTokensOutcome> {
        request.validate()?;
        let req = WorkerRequest::GenerateRawTokens { request };
        let slot = self.active_kv_slot.clone();
        match self.query_http_worker_on_slot(slot.as_deref(), &req)? {
            WorkerResponse::GeneratedRawTokens { reply } => Ok(reply),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected GeneratedRawTokens response, got {other:?}"
            ))
            .into()),
        }
    }

    fn generate_raw_tokens_batch(
        &mut self,
        request: GenerateRawTokensBatchRequest,
    ) -> Result<GeneratedRawTokensBatchOutcome> {
        request.validate()?;
        let req = WorkerRequest::GenerateRawTokensBatch {
            request: request.clone(),
        };
        match self.query_http_worker_on_slot(None, &req)? {
            WorkerResponse::GeneratedRawTokensBatch { reply } => {
                reply.validate_against(&request)?;
                Ok(reply)
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected GeneratedRawTokensBatch response, got {other:?}"
            ))
            .into()),
        }
    }

    fn inspect_bf16_forward(
        &mut self,
        request: InspectBf16ForwardRequest,
    ) -> Result<InspectedBf16ForwardOutcome> {
        request.validate()?;
        let req = WorkerRequest::InspectBf16Forward { request };
        match self.query_http_worker_on_slot(None, &req)? {
            WorkerResponse::InspectedBf16Forward { reply } => Ok(reply),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected InspectedBf16Forward response, got {other:?}"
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
        self.replay_from_snapshot_with_sha(
            snapshot_id,
            prefix_unchanged_tokens,
            None,
            suffix_spans,
            save_post_replay_snapshot,
        )
    }

    fn replay_from_snapshot_with_sha(
        &mut self,
        snapshot_id: SnapshotId,
        prefix_unchanged_tokens: usize,
        expected_prefix_sha256: Option<String>,
        suffix_spans: Vec<ReplaySuffixSpan>,
        save_post_replay_snapshot: Option<SnapshotId>,
    ) -> Result<ReplayedSnapshotOutcome> {
        let req = WorkerRequest::ReplayFromSnapshot {
            snapshot_id,
            prefix_unchanged_tokens,
            expected_prefix_sha256,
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

    fn replay_deflated_turn(
        &mut self,
        spans: Vec<ReplaySuffixSpan>,
        mut intervention: ExoDeflatedTurnInterventionSpec,
        save_post_turn_snapshot: Option<SnapshotId>,
    ) -> Result<ReplayedDeflatedTurnOutcome> {
        intervention
            .validate("HttpInklingWorkerClient::replay_deflated_turn")
            .map_err(|e| WorkerFatalError::ProtocolMismatch(e.to_string()))?;
        if let Some(ref mut ws) = intervention.whitener_spec {
            self.prepare_http_visit41_spec(ws)?;
        }
        let req = WorkerRequest::ReplayDeflatedTurn {
            spans,
            intervention,
            save_post_turn_snapshot,
        };
        let slot = self.active_kv_slot.clone();
        match self.query_http_worker_on_slot(slot.as_deref(), &req)? {
            WorkerResponse::ReplayedDeflatedTurn { seq_len_after } => {
                Ok(ReplayedDeflatedTurnOutcome { seq_len_after })
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected ReplayedDeflatedTurn response, got {other:?}"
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
        caller_output_path: PathBuf,
        site_steps: Vec<VisitStepIndex>,
        spans: Vec<ReplaySuffixSpan>,
        top_k_coda_logits: usize,
    ) -> Result<Visit48SidecarOutcome> {
        let req = WorkerRequest::CaptureVisit48Sidecar {
            output_safetensors_path: None,
            emit_output_blob: true,
            site_steps,
            spans,
            top_k_coda_logits,
        };
        let slot = self.active_kv_slot.clone();
        match self.query_http_worker_on_slot(slot.as_deref(), &req)? {
            WorkerResponse::CapturedVisit48Sidecar {
                output_blob_sha256,
                schema_version,
                num_tokens,
                num_visit_steps,
                sha256,
                ..
            } => {
                if let Some(ref blob_sha) = output_blob_sha256 {
                    self.download_blob_to_path(blob_sha, &caller_output_path, true)?;
                } else if !caller_output_path.is_file() {
                    return Err(WorkerFatalError::ProtocolMismatch(
                        "HTTP worker capture_visit48_sidecar did not emit output_blob_sha256"
                            .to_string(),
                    )
                    .into());
                }
                Ok(Visit48SidecarOutcome {
                    output_safetensors_path: caller_output_path,
                    output_blob_sha256,
                    schema_version,
                    num_tokens,
                    num_visit_steps,
                    sha256,
                })
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected CapturedVisit48Sidecar response, got {other:?}"
            ))
            .into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{persist_inline_basis, RuntimeError, WorkerFatalError};
    use safetensors::{Dtype, SafeTensors};

    #[test]
    fn inline_basis_preserves_f32_bits_and_rejects_ragged_replacement() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested/basis.safetensors");
        let values = [-0.0_f32, 1.0, -2.5, f32::from_bits(1), f32::MAX, 0.25];
        persist_inline_basis(&path, &[values[..3].to_vec(), values[3..].to_vec()]).unwrap();

        let original = std::fs::read(&path).unwrap();
        let archive = SafeTensors::deserialize(&original).unwrap();
        let basis = archive.tensor("basis").unwrap();
        assert_eq!(basis.dtype(), Dtype::F32);
        assert_eq!(basis.shape(), &[2, 3]);
        assert_eq!(basis.data(), values.map(f32::to_le_bytes).concat());

        let result = persist_inline_basis(&path, &[vec![0.0], vec![1.0, 2.0]]);
        assert!(matches!(
            result,
            Err(RuntimeError::WorkerFatal(WorkerFatalError::ProtocolMismatch(_)))
        ));
        assert_eq!(std::fs::read(path).unwrap(), original);
    }
}
