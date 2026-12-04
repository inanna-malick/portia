//! Shared HTTP runtime, retry policy, URL normalization, hashing and best-effort cancellation.

use crate::error::{Result, RuntimeError, WorkerFatalError, WorkerLaunchError};
use backon::ExponentialBuilder;
use sha2::{Digest, Sha256};
use std::future::Future;
use std::io::Read;
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use uuid::Uuid;

pub(crate) const CANCEL_RPC_TIMEOUT: Duration = Duration::from_secs(3);
pub(super) fn lock_unpoisoned<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Build a hardened `reqwest::Client` for SSH/`dstack` GPU worker tunnels (`connect_timeout = 5s`,
/// `tcp_keepalive = 15s`, `tcp_nodelay = true`, `pool_max_idle_per_host = 0` so dead idle tunnel
/// sockets are never reused across long turns).
pub fn build_http_worker_reqwest_client() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .tcp_keepalive(Duration::from_secs(15))
        .tcp_nodelay(true)
        .pool_max_idle_per_host(0)
        .build()
        .map_err(|e| WorkerFatalError::HttpTransport(e.to_string()).into())
}

/// Derive the clean base origin URL (`http://host:port` or `https://host:port[/prefix]`) from any
/// worker URL (`http://host:port`, `.../rpc`, or `.../v1/rpc`).
pub fn derive_worker_origin_url(raw_url: &str) -> Result<String> {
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
    url.set_query(None);
    url.set_fragment(None);
    let raw_path = url.path().trim_end_matches('/').to_string();
    let stripped_path = raw_path
        .strip_suffix("/v1/rpc")
        .or_else(|| raw_path.strip_suffix("/rpc"))
        .unwrap_or(&raw_path)
        .trim_end_matches('/')
        .to_string();
    url.set_path(&stripped_path);
    Ok(url.to_string().trim_end_matches('/').to_string())
}

/// Stream `path` in `64 KiB` chunks and return its lowercase 64-character SHA-256 hex digest + byte length.
pub fn hash_local_file_sha256(path: &Path) -> Result<(String, u64)> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total_bytes: u64 = 0;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total_bytes = total_bytes.saturating_add(n as u64);
    }
    Ok((hex::encode(hasher.finalize()), total_bytes))
}

pub(super) fn shared_http_runtime() -> Result<&'static tokio::runtime::Runtime> {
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

pub(super) fn run_http_future<T, F>(fut: F) -> Result<T>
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

pub(super) fn idempotent_backoff_policy() -> ExponentialBuilder {
    ExponentialBuilder::default()
        .with_min_delay(Duration::from_millis(200))
        .with_max_delay(Duration::from_secs(4))
        .with_max_times(5)
        .with_jitter()
}

pub(super) fn is_transient_http_status(status: u16) -> bool {
    matches!(status, 502..=504)
}

pub(super) fn is_retryable_reqwest_error(err: &reqwest::Error) -> bool {
    if err.is_builder() || err.is_decode() || err.is_status() || err.is_timeout() {
        return false;
    }
    if err.is_connect() {
        return true;
    }
    let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(source) = cur {
        if let Some(io_err) = source.downcast_ref::<std::io::Error>() {
            if matches!(
                io_err.kind(),
                std::io::ErrorKind::BrokenPipe
                    | std::io::ErrorKind::ConnectionReset
                    | std::io::ErrorKind::ConnectionAborted
                    | std::io::ErrorKind::UnexpectedEof
                    | std::io::ErrorKind::NotConnected
            ) {
                return true;
            }
        }
        let msg = source.to_string().to_ascii_lowercase();
        if msg.contains("broken pipe")
            || msg.contains("connection reset")
            || msg.contains("unexpected eof")
            || msg.contains("incomplete message")
            || msg.contains("connection closed before message completed")
            || msg.contains("connection aborted")
            || msg.contains("channel closed")
        {
            return true;
        }
        cur = source.source();
    }
    false
}

#[derive(Debug)]
pub(super) enum HttpAttemptError {
    Transient(String),
    Timeout(Duration),
    Cancelled,
    HttpStatus { status: u16, body: String },
    Fatal(WorkerFatalError),
}

impl HttpAttemptError {
    #[inline]
    pub(super) const fn is_retryable(&self) -> bool {
        matches!(self, Self::Transient(_))
    }

    pub(super) fn into_runtime_error(self) -> RuntimeError {
        match self {
            Self::Transient(msg) => WorkerFatalError::HttpTransport(msg).into(),
            Self::Timeout(d) => WorkerFatalError::Timeout(d).into(),
            Self::Cancelled => {
                WorkerFatalError::HttpTransport("HTTP worker request cancelled".to_string()).into()
            }
            Self::HttpStatus { status, body } => WorkerFatalError::HttpTransport(format!(
                "HTTP {status}: {}",
                body.chars().take(512).collect::<String>()
            ))
            .into(),
            Self::Fatal(wfe) => wfe.into(),
        }
    }
}

pub(super) fn classify_reqwest_err(
    err: reqwest::Error,
    context: &str,
    attempt_timeout: Duration,
) -> HttpAttemptError {
    if err.is_timeout() {
        HttpAttemptError::Timeout(attempt_timeout)
    } else if is_retryable_reqwest_error(&err) {
        HttpAttemptError::Transient(format!("{context}: {err}"))
    } else {
        HttpAttemptError::Fatal(WorkerFatalError::HttpTransport(format!("{context}: {err}")))
    }
}

pub(super) fn clamp_timeout_to_deadline(
    base_timeout: Duration,
    episode_deadline: Option<Instant>,
) -> std::result::Result<Duration, Duration> {
    match episode_deadline {
        None => Ok(base_timeout),
        Some(dl) => {
            let rem = dl.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                Err(Duration::ZERO)
            } else {
                Ok(base_timeout.min(rem))
            }
        }
    }
}

pub(super) fn build_subpath_url(origin_url: &str, segments: &[&str]) -> Result<String> {
    let mut url =
        reqwest::Url::parse(origin_url).map_err(|err| WorkerLaunchError::InvalidHttpWorkerUrl {
            url: origin_url.to_string(),
            detail: err.to_string(),
        })?;
    {
        let mut path_segs =
            url.path_segments_mut()
                .map_err(|()| WorkerLaunchError::InvalidHttpWorkerUrl {
                    url: origin_url.to_string(),
                    detail: "URL cannot be a base".to_string(),
                })?;
        path_segs.pop_if_empty();
        for seg in segments {
            path_segs.push(seg);
        }
    }
    Ok(url.to_string())
}

/// Identity observed by this handle, held fixed across retries and cancellation.
#[derive(Clone, Copy)]
pub(super) struct MountGuard<'a> {
    pub release: &'a str,
    pub epoch: Option<u64>,
}

impl MountGuard<'_> {
    pub fn apply(self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        let request = request.header("X-Portia-Bank-Release", self.release);
        match self.epoch {
            Some(epoch) => request.header("X-Portia-Mount-Epoch", epoch),
            None => request,
        }
    }
}

pub(super) async fn send_cancel_best_effort_async(
    client: &reqwest::Client,
    origin_url: &str,
    slot_or_prefix: &str,
    guard: MountGuard<'_>,
) {
    let trimmed = slot_or_prefix.trim();
    if trimmed.is_empty() {
        return;
    }
    let Ok(cancel_url) = build_subpath_url(origin_url, &["cancel", trimmed]) else {
        return;
    };
    let req_id = Uuid::new_v4().to_string();
    let _ = guard.apply(client.post(&cancel_url))
        .header("Content-Type", "application/json")
        .header("Idempotency-Key", &req_id)
        .header("X-Portia-Request-Id", &req_id)
        .timeout(CANCEL_RPC_TIMEOUT)
        .body("{}")
        .send()
        .await;
}

pub(super) async fn send_cancel_slots_best_effort_async(
    client: &reqwest::Client,
    origin_url: &str,
    slot_ids: &[String],
    guard: MountGuard<'_>,
) {
    let clean: Vec<&str> = slot_ids
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if clean.is_empty() {
        return;
    }
    let Ok(cancel_url) = build_subpath_url(origin_url, &["cancel-slots"]) else {
        return;
    };
    let Ok(body_json) = serde_json::to_string(&serde_json::json!({ "slot_ids": clean })) else {
        return;
    };
    let req_id = Uuid::new_v4().to_string();
    let _ = guard.apply(client.post(&cancel_url))
        .header("Content-Type", "application/json")
        .header("Idempotency-Key", &req_id)
        .header("X-Portia-Request-Id", &req_id)
        .timeout(CANCEL_RPC_TIMEOUT)
        .body(body_json)
        .send()
        .await;
}
