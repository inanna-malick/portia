//! Streaming content-addressed blob upload/download and lab requests.

use crate::error::{Result, WorkerFatalError};
use backon::Retryable;
use futures::StreamExt;
use portia_core::exo::is_valid_lowercase_sha256_hex;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};
use tokio_util::io::ReaderStream;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use super::http_policy::{
    build_http_worker_reqwest_client, build_subpath_url, clamp_timeout_to_deadline,
    classify_reqwest_err, derive_worker_origin_url, hash_local_file_sha256,
    idempotent_backoff_policy, is_transient_http_status, lock_unpoisoned, run_http_future,
    send_cancel_best_effort_async, HttpAttemptError,
};

const DEFAULT_BLOB_XFER_TIMEOUT: Duration = Duration::from_secs(600);

#[derive(Debug, Clone)]
struct CachedLocalFileHash {
    mtime: Option<SystemTime>,
    len: u64,
    sha256: String,
}

struct HttpBlobClientInner {
    client: reqwest::Client,
    origin_url: String,
    local_hash_cache: Mutex<BTreeMap<PathBuf, CachedLocalFileHash>>,
    confirmed_remote_blobs: Mutex<BTreeSet<String>>,
}

/// Content-addressable `/blobs/{sha256}` streaming upload/download client with local `(path, mtime, len)`
/// SHA-256 memoization, remote `HEAD` deduplication, `backon` retries, and atomic `NamedTempFile` downloads.
#[derive(Clone)]
pub struct HttpBlobClient {
    inner: Arc<HttpBlobClientInner>,
}

impl std::fmt::Debug for HttpBlobClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HttpBlobClient")
            .field("origin_url", &self.inner.origin_url)
            .finish()
    }
}

impl HttpBlobClient {
    /// Construct a new [`HttpBlobClient`] targeting the base origin of `raw_worker_url`.
    pub fn new(raw_worker_url: &str) -> Result<Self> {
        let origin_url = derive_worker_origin_url(raw_worker_url)?;
        let client = build_http_worker_reqwest_client()?;
        Ok(Self::from_client_and_origin(client, origin_url))
    }

    #[must_use]
    pub fn from_client_and_origin(client: reqwest::Client, origin_url: String) -> Self {
        Self {
            inner: Arc::new(HttpBlobClientInner {
                client,
                origin_url,
                local_hash_cache: Mutex::new(BTreeMap::new()),
                confirmed_remote_blobs: Mutex::new(BTreeSet::new()),
            }),
        }
    }

    #[must_use]
    pub fn reqwest_client(&self) -> &reqwest::Client {
        &self.inner.client
    }

    #[must_use]
    pub fn origin_url(&self) -> &str {
        &self.inner.origin_url
    }

    pub fn blob_url(&self, sha256: &str) -> Result<String> {
        if !is_valid_lowercase_sha256_hex(sha256) {
            return Err(WorkerFatalError::ProtocolMismatch(format!(
                "invalid blob SHA-256 digest {sha256:?} (expected 64 lowercase hex chars)"
            ))
            .into());
        }
        build_subpath_url(&self.inner.origin_url, &["blobs", sha256])
    }

    pub fn cancel_url(&self, slot_or_prefix: &str) -> Result<String> {
        build_subpath_url(&self.inner.origin_url, &["cancel", slot_or_prefix.trim()])
    }

    pub fn lab_url(&self, endpoint: &str) -> Result<String> {
        build_subpath_url(
            &self.inner.origin_url,
            &["lab", endpoint.trim_start_matches('/')],
        )
    }

    /// Compute `(sha256_hex, file_len)` of `local_path`, reusing the cached digest when
    /// `(canonical_or_raw_path, modified_time, len)` is unchanged.
    pub fn compute_cached_file_sha256(&self, local_path: &Path) -> Result<(String, u64)> {
        let meta = std::fs::metadata(local_path)?;
        let mtime = meta.modified().ok();
        let len = meta.len();
        let cache_key =
            std::fs::canonicalize(local_path).unwrap_or_else(|_| local_path.to_path_buf());

        if mtime.is_some() {
            let guard = lock_unpoisoned(&self.inner.local_hash_cache);
            if let Some(hit) = guard.get(&cache_key) {
                if hit.mtime == mtime && hit.len == len {
                    return Ok((hit.sha256.clone(), hit.len));
                }
            }
        }

        let (sha256, actual_len) = hash_local_file_sha256(&cache_key)?;
        lock_unpoisoned(&self.inner.local_hash_cache).insert(
            cache_key,
            CachedLocalFileHash {
                mtime,
                len: actual_len,
                sha256: sha256.clone(),
            },
        );
        Ok((sha256, actual_len))
    }

    /// Ensure `local_path` is stored at `<origin>/blobs/{sha256}`:
    /// 1. Hashes `local_path` once per `(mtime, len)` and skips network I/O completely if `sha256`
    ///    was already confirmed on the remote server during this client's lifetime.
    /// 2. Sends `HEAD /blobs/{sha256}`; if `404`, streams `tokio::fs::File` via
    ///    `tokio_util::io::ReaderStream` + `reqwest::Body::wrap_stream` in `PUT /blobs/{sha256}`
    ///    with `backon` retry and `Idempotency-Key`.
    pub fn ensure_blob_uploaded(&self, local_path: &Path) -> Result<String> {
        self.ensure_blob_uploaded_with_context(local_path, None, None, None)
    }

    pub(super) fn ensure_blob_uploaded_with_context(
        &self,
        local_path: &Path,
        cancel_token: Option<&CancellationToken>,
        episode_deadline: Option<Instant>,
        cancel_target: Option<(&str, super::http_policy::MountGuard<'_>)>,
    ) -> Result<String> {
        let (sha256, file_len) = self.compute_cached_file_sha256(local_path)?;
        if lock_unpoisoned(&self.inner.confirmed_remote_blobs).contains(&sha256) {
            return Ok(sha256);
        }

        let url = self.blob_url(&sha256)?;
        let path_owned = local_path.to_path_buf();
        let client = self.inner.client.clone();
        let origin = self.inner.origin_url.clone();
        let req_id = Uuid::new_v4().to_string();
        let cancel_tok = cancel_token.cloned().unwrap_or_default();

        let overall_timeout =
            match clamp_timeout_to_deadline(DEFAULT_BLOB_XFER_TIMEOUT, episode_deadline) {
                Ok(d) => d,
                Err(zero) => {
                    if let Some((target, guard)) = cancel_target {
                        run_http_future(async move {
                            send_cancel_best_effort_async(&client, &origin, target, guard).await;
                            Ok(())
                        })?;
                    }
                    return Err(WorkerFatalError::Timeout(zero).into());
                }
            };

        run_http_future(async move {
            let upload_fut = (|| {
                let c = client.clone();
                let u = url.clone();
                let p = path_owned.clone();
                let rid = req_id.clone();
                let cancel_inner = cancel_tok.clone();
                async move {
                    if cancel_inner.is_cancelled() {
                        return Err(HttpAttemptError::Cancelled);
                    }
                    let attempt_to =
                        clamp_timeout_to_deadline(DEFAULT_BLOB_XFER_TIMEOUT, episode_deadline)
                            .map_err(HttpAttemptError::Timeout)?;

                    let head_resp = c
                        .head(&u)
                        .header("Idempotency-Key", &rid)
                        .header("X-Portia-Request-Id", &rid)
                        .timeout(attempt_to)
                        .send()
                        .await
                        .map_err(|e| classify_reqwest_err(e, &format!("HEAD {u}"), attempt_to))?;

                    let head_code = head_resp.status().as_u16();
                    if (200..300).contains(&head_code) {
                        return Ok(());
                    }
                    if is_transient_http_status(head_code) {
                        return Err(HttpAttemptError::Transient(format!(
                            "HEAD {u} returned HTTP {head_code}"
                        )));
                    }
                    if head_code != 404 {
                        let body = head_resp.text().await.unwrap_or_default();
                        return Err(HttpAttemptError::HttpStatus {
                            status: head_code,
                            body,
                        });
                    }

                    let async_file = tokio::fs::File::open(&p).await.map_err(|io_err| {
                        HttpAttemptError::Fatal(WorkerFatalError::HttpTransport(format!(
                            "opening {} for PUT {u}: {io_err}",
                            p.display()
                        )))
                    })?;
                    let reader_stream = ReaderStream::new(async_file);
                    let body = reqwest::Body::wrap_stream(reader_stream);

                    let put_to =
                        clamp_timeout_to_deadline(DEFAULT_BLOB_XFER_TIMEOUT, episode_deadline)
                            .map_err(HttpAttemptError::Timeout)?;
                    let put_resp = c
                        .put(&u)
                        .header("Content-Type", "application/octet-stream")
                        .header("Content-Length", file_len.to_string())
                        .header("Idempotency-Key", &rid)
                        .header("X-Portia-Request-Id", &rid)
                        .timeout(put_to)
                        .body(body)
                        .send()
                        .await
                        .map_err(|e| classify_reqwest_err(e, &format!("PUT {u}"), put_to))?;

                    let put_code = put_resp.status().as_u16();
                    if (200..300).contains(&put_code) {
                        return Ok(());
                    }
                    let err_txt = put_resp.text().await.unwrap_or_default();
                    if is_transient_http_status(put_code) {
                        return Err(HttpAttemptError::Transient(format!(
                            "PUT {u} returned HTTP {put_code}: {err_txt}"
                        )));
                    }
                    Err(HttpAttemptError::HttpStatus {
                        status: put_code,
                        body: err_txt,
                    })
                }
            })
            .retry(idempotent_backoff_policy())
            .when(|e: &HttpAttemptError| {
                e.is_retryable()
                    && !cancel_tok.is_cancelled()
                    && episode_deadline.is_none_or(|dl| Instant::now() < dl)
            });

            tokio::select! {
                biased;
                () = cancel_tok.cancelled() => {
                    if let Some((target, guard)) = cancel_target {
                        send_cancel_best_effort_async(&client, &origin, target, guard).await;
                    }
                    Err(HttpAttemptError::Cancelled.into_runtime_error())
                }
                timed = tokio::time::timeout(overall_timeout, upload_fut) => {
                    match timed {
                        Ok(Ok(())) => Ok(()),
                        Ok(Err(err)) => {
                            if matches!(err, HttpAttemptError::Timeout(_) | HttpAttemptError::Cancelled) {
                                if let Some((target, guard)) = cancel_target {
                                    send_cancel_best_effort_async(&client, &origin, target, guard).await;
                                }
                            }
                            Err(err.into_runtime_error())
                        }
                        Err(_) => {
                            if let Some((target, guard)) = cancel_target {
                                send_cancel_best_effort_async(&client, &origin, target, guard).await;
                            }
                            Err(WorkerFatalError::Timeout(overall_timeout).into())
                        }
                    }
                }
            }
        })?;

        lock_unpoisoned(&self.inner.confirmed_remote_blobs).insert(sha256.clone());
        Ok(sha256)
    }

    /// Stream `GET /blobs/{sha256}` to a sibling `tempfile::NamedTempFile` inside `dest_path.parent()`,
    /// verify the SHA-256 digest on the fly, and atomically `.persist(dest_path)`.
    ///
    /// Remote CAS blobs are immutable (`SHA-256 -> bytes`) and evicted strictly by the worker's
    /// server-side capacity budget (`0` client `DELETE /blobs/{sha256}` races; `_delete_remote`
    /// is retained as an ignored compatibility parameter).
    pub fn download_blob_to_path(
        &self,
        sha256: &str,
        dest_path: &Path,
        _delete_remote: bool,
    ) -> Result<()> {
        self.download_blob_to_path_with_context(sha256, dest_path, false, None, None, None)
    }

    pub(super) fn download_blob_to_path_with_context(
        &self,
        sha256: &str,
        dest_path: &Path,
        _delete_remote: bool,
        cancel_token: Option<&CancellationToken>,
        episode_deadline: Option<Instant>,
        cancel_target: Option<(&str, super::http_policy::MountGuard<'_>)>,
    ) -> Result<()> {
        let normalized_sha = sha256.trim().to_ascii_lowercase();
        let url = self.blob_url(&normalized_sha)?;
        let parent = dest_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent)?;

        let parent_owned = parent.to_path_buf();
        let dest_owned = dest_path.to_path_buf();
        let expected_sha = normalized_sha.clone();
        let client = self.inner.client.clone();
        let origin = self.inner.origin_url.clone();
        let req_id = Uuid::new_v4().to_string();
        let cancel_tok = cancel_token.cloned().unwrap_or_default();

        let overall_timeout =
            match clamp_timeout_to_deadline(DEFAULT_BLOB_XFER_TIMEOUT, episode_deadline) {
                Ok(d) => d,
                Err(zero) => {
                    if let Some((target, guard)) = cancel_target {
                        run_http_future(async move {
                            send_cancel_best_effort_async(&client, &origin, target, guard).await;
                            Ok(())
                        })?;
                    }
                    return Err(WorkerFatalError::Timeout(zero).into());
                }
            };

        run_http_future(async move {
            let dl_fut = (|| {
                let c = client.clone();
                let u = url.clone();
                let par = parent_owned.clone();
                let dst = dest_owned.clone();
                let exp = expected_sha.clone();
                let rid = req_id.clone();
                let cancel_inner = cancel_tok.clone();
                async move {
                    if cancel_inner.is_cancelled() {
                        return Err(HttpAttemptError::Cancelled);
                    }
                    let attempt_to = clamp_timeout_to_deadline(DEFAULT_BLOB_XFER_TIMEOUT, episode_deadline)
                        .map_err(HttpAttemptError::Timeout)?;

                    let resp = c
                        .get(&u)
                        .header("Idempotency-Key", &rid)
                        .header("X-Portia-Request-Id", &rid)
                        .timeout(attempt_to)
                        .send()
                        .await
                        .map_err(|e| classify_reqwest_err(e, &format!("GET {u}"), attempt_to))?;

                    let code = resp.status().as_u16();
                    if is_transient_http_status(code) {
                        let body = resp.text().await.unwrap_or_default();
                        return Err(HttpAttemptError::Transient(format!(
                            "GET {u} returned HTTP {code}: {body}"
                        )));
                    }
                    if !(200..300).contains(&code) {
                        let body = resp.text().await.unwrap_or_default();
                        return Err(HttpAttemptError::HttpStatus { status: code, body });
                    }

                    let mut tmp = tempfile::NamedTempFile::new_in(&par).map_err(|io_err| {
                        HttpAttemptError::Fatal(WorkerFatalError::HttpTransport(format!(
                            "creating NamedTempFile in {}: {io_err}",
                            par.display()
                        )))
                    })?;
                    let mut hasher = Sha256::new();
                    let mut byte_stream = resp.bytes_stream();
                    while let Some(chunk_res) = byte_stream.next().await {
                        let chunk = chunk_res.map_err(|e| {
                            classify_reqwest_err(e, &format!("streaming GET {u}"), attempt_to)
                        })?;
                        hasher.update(&chunk);
                        tmp.write_all(&chunk).map_err(|io_err| {
                            HttpAttemptError::Fatal(WorkerFatalError::HttpTransport(format!(
                                "writing temp blob in {}: {io_err}",
                                par.display()
                            )))
                        })?;
                    }
                    tmp.as_file().sync_all().map_err(|io_err| {
                        HttpAttemptError::Fatal(WorkerFatalError::HttpTransport(format!(
                            "syncing temp blob in {}: {io_err}",
                            par.display()
                        )))
                    })?;

                    let actual_sha = hex::encode(hasher.finalize());
                    if actual_sha != exp {
                        return Err(HttpAttemptError::Fatal(WorkerFatalError::ProtocolMismatch(
                            format!(
                                "downloaded blob SHA-256 mismatch from {u}: expected {exp}, got {actual_sha}"
                            ),
                        )));
                    }

                    tmp.persist(&dst).map_err(|persist_err| {
                        HttpAttemptError::Fatal(WorkerFatalError::HttpTransport(format!(
                            "persisting blob to {}: {}",
                            dst.display(),
                            persist_err.error
                        )))
                    })?;
                    Ok(())
                }
            })
            .retry(idempotent_backoff_policy())
            .when(|e: &HttpAttemptError| {
                e.is_retryable()
                    && !cancel_tok.is_cancelled()
                    && episode_deadline.is_none_or(|dl| Instant::now() < dl)
            });

            tokio::select! {
                biased;
                () = cancel_tok.cancelled() => {
                    if let Some((target, guard)) = cancel_target {
                        send_cancel_best_effort_async(&client, &origin, target, guard).await;
                    }
                    return Err(HttpAttemptError::Cancelled.into_runtime_error());
                }
                timed = tokio::time::timeout(overall_timeout, dl_fut) => {
                    match timed {
                        Ok(Ok(())) => {}
                        Ok(Err(err)) => {
                            if matches!(err, HttpAttemptError::Timeout(_) | HttpAttemptError::Cancelled) {
                                if let Some((target, guard)) = cancel_target {
                                    send_cancel_best_effort_async(&client, &origin, target, guard).await;
                                }
                            }
                            return Err(err.into_runtime_error());
                        }
                        Err(_) => {
                            if let Some((target, guard)) = cancel_target {
                                send_cancel_best_effort_async(&client, &origin, target, guard).await;
                            }
                            return Err(WorkerFatalError::Timeout(overall_timeout).into());
                        }
                    }
                }
            }

            Ok(())
        })?;

        lock_unpoisoned(&self.inner.confirmed_remote_blobs).insert(normalized_sha);
        Ok(())
    }

    /// Execute an idempotent JSON `POST` to `<origin>/lab/<endpoint>` with `backon` transient-error
    /// retries and `Idempotency-Key` / `X-Portia-Request-Id` headers.
    pub fn post_lab_json(
        &self,
        lab_endpoint: &str,
        payload: &serde_json::Value,
        timeout: Duration,
    ) -> Result<serde_json::Value> {
        let full_url = self.lab_url(lab_endpoint)?;
        let body_json = serde_json::to_string(payload)?;
        let req_id = Uuid::new_v4().to_string();
        let client = self.inner.client.clone();

        let (status, resp_text) = run_http_future(async move {
            let fut = (|| {
                let c = client.clone();
                let u = full_url.clone();
                let b = body_json.clone();
                let rid = req_id.clone();
                async move {
                    let resp = c
                        .post(&u)
                        .header("Content-Type", "application/json")
                        .header("Idempotency-Key", &rid)
                        .header("X-Portia-Request-Id", &rid)
                        .timeout(timeout)
                        .body(b)
                        .send()
                        .await
                        .map_err(|e| classify_reqwest_err(e, &format!("POST {u}"), timeout))?;

                    let code = resp.status().as_u16();
                    let text = resp
                        .text()
                        .await
                        .map_err(|e| classify_reqwest_err(e, &format!("read {u}"), timeout))?;
                    if is_transient_http_status(code) {
                        return Err(HttpAttemptError::Transient(format!(
                            "POST {u} returned HTTP {code}: {text}"
                        )));
                    }
                    Ok((code, text))
                }
            })
            .retry(idempotent_backoff_policy())
            .when(HttpAttemptError::is_retryable);

            fut.await.map_err(HttpAttemptError::into_runtime_error)
        })?;

        let trimmed = resp_text.trim();
        if !(200..300).contains(&status) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
                if let Some(msg) = val
                    .get("message")
                    .or_else(|| val.get("error").and_then(|e| e.get("message")))
                    .and_then(serde_json::Value::as_str)
                {
                    return Err(WorkerFatalError::RemoteWorkerError {
                        message: format!("HTTP {status}: {msg}"),
                    }
                    .into());
                }
            }
            return Err(WorkerFatalError::HttpTransport(format!(
                "POST {lab_endpoint} failed with HTTP {status}: {}",
                trimmed.chars().take(512).collect::<String>()
            ))
            .into());
        }

        let val: serde_json::Value =
            serde_json::from_str(trimmed).map_err(|e| WorkerFatalError::InvalidWireJson {
                raw: trimmed.chars().take(512).collect(),
                detail: e.to_string(),
            })?;
        if val.get("status").and_then(serde_json::Value::as_str) == Some("error")
            || val.get("ok").and_then(serde_json::Value::as_bool) == Some(false)
        {
            let msg = val
                .get("message")
                .or_else(|| val.get("error").and_then(|e| e.as_str().map(|_| e)))
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
                .unwrap_or_else(|| val.to_string());
            return Err(WorkerFatalError::RemoteWorkerError { message: msg }.into());
        }
        Ok(val)
    }
}
