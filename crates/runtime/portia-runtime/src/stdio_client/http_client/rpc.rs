//! HTTP RPC attempts, cancellation, response decoding and endpoint fallback.

use super::http_policy::{
    clamp_timeout_to_deadline, classify_reqwest_err, idempotent_backoff_policy,
    is_transient_http_status, lock_unpoisoned, run_http_future, send_cancel_best_effort_async,
    send_cancel_slots_best_effort_async, HttpAttemptError,
};
use super::{HttpInklingWorkerClient, HttpWorkerSharedCore, WorkerRetirement};
use crate::error::{Result, WorkerFatalError};
use crate::stdio_client::pipes::effective_timeout_for_request;
use crate::stdio_client::protocol::raw_rpc::{decode_raw_worker_response, drop_slot, promote_query_response};
use crate::stdio_client::protocol::{WorkerRequest, WorkerResponse};
use backon::Retryable;
use portia_core::RawKvPersistence;
use portia_core::relay::protocol::DeflatedSiblingsWireRequest;
use std::time::Instant;
use uuid::Uuid;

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

fn preserves_raw_target(request: &WorkerRequest) -> bool {
    matches!(request, WorkerRequest::GenerateRawTokens { request }
        if request.kv_persistence == RawKvPersistence::DiscardEphemeral)
}

async fn send_http_cancel_target_async(
    client: &reqwest::Client,
    origin_url: &str,
    target: &HttpCancelTarget,
    guard: super::http_policy::MountGuard<'_>,
) {
    match target {
        HttpCancelTarget::ExactSlots(slots) => {
            send_cancel_slots_best_effort_async(client, origin_url, slots, guard).await;
        }
        HttpCancelTarget::Prefix(prefix) => {
            send_cancel_best_effort_async(client, origin_url, prefix, guard).await;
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
        WorkerRequest::RuntimeMetadata { .. }
        | WorkerRequest::EffectiveTokenizerChunk { .. }
        | WorkerRequest::ReloadCartridgeBundle { .. }
        | WorkerRequest::ReloadCartridge { .. }
        | WorkerRequest::PageInactiveSlots { .. }
        | WorkerRequest::DropKvSlot { .. }
        | WorkerRequest::GenerateRawTokensBatch { .. }
        | WorkerRequest::InspectBf16Forward { .. }
        | WorkerRequest::VerifyCausalForkSwap { .. } => None,
        WorkerRequest::FrontierSlotBatch { requests } => {
            let slots: Vec<_> = requests
                .iter()
                .filter(|lane| !preserves_raw_target(&lane.request))
                .map(|lane| lane.kv_slot.clone())
                .collect();
            (!slots.is_empty()).then_some(HttpCancelTarget::ExactSlots(slots))
        }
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
        WorkerRequest::GenerateDeflatedSiblings { request } => match request {
            DeflatedSiblingsWireRequest::Inkling(ink) => {
                let mut slots = Vec::new();
                let src = ink
                    .base_turn
                    .kv_slot
                    .as_ref()
                    .map(|s| s.as_str().trim().to_owned())
                    .filter(|s| !s.is_empty())
                    .or_else(clean_slot)
                    .unwrap_or_else(|| "default".to_string());
                slots.push(src);
                for tgt in &ink.target_kv_slots {
                    let clean = tgt.as_str().trim();
                    if !clean.is_empty() && !slots.iter().any(|s| s == clean) {
                        slots.push(clean.to_owned());
                    }
                }
                Some(HttpCancelTarget::ExactSlots(slots))
            }
            DeflatedSiblingsWireRequest::Qwen(qwen) => {
                let mut slots = Vec::new();
                if let Some(explicit) = qwen
                    .qwen_turn
                    .kv_slot
                    .as_ref()
                    .map(|s| s.as_str().trim())
                    .filter(|s| !s.is_empty())
                {
                    slots.push(explicit.to_owned());
                }
                for dst in qwen.qwen_turn.persist_lane_kv_slots.iter().flatten() {
                    let clean = dst.trim();
                    if !clean.is_empty() && !slots.iter().any(|s| s == clean) {
                        slots.push(clean.to_owned());
                    }
                }
                (!slots.is_empty()).then_some(HttpCancelTarget::ExactSlots(slots))
            }
        },
        // Slot cancellation drops committed state, even when the operation
        // that timed out never intended to publish to that slot.
        WorkerRequest::GenerateRawTokens { .. } if preserves_raw_target(req) => None,
        WorkerRequest::GenerateRawTokens { request } => single(
            request
                .slot_id
                .as_deref()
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

impl HttpWorkerSharedCore {
    pub(super) fn record_poison(&self, message: &str) -> WorkerFatalError {
        self.retire(WorkerRetirement::Poisoned(message.to_owned()))
    }

    pub(super) fn retire(&self, retirement: WorkerRetirement) -> WorkerFatalError {
        let reason = self.poisoned_reason.get_or_init(|| retirement);
        self.heartbeat_cancel.cancel();
        WorkerFatalError::WorkerPoisoned {
            message: reason.reason().to_owned(),
        }
    }

    fn check_worker_health(&self) -> std::result::Result<(), WorkerFatalError> {
        match self.poisoned_reason.get() {
            Some(retirement) => Err(WorkerFatalError::WorkerPoisoned {
                message: retirement.reason().to_owned(),
            }),
            None => Ok(()),
        }
    }
}

impl HttpInklingWorkerClient {
    // Cleanup deliberately ignores an episode deadline and local inference
    // retirement. The daemon still checks the original mount guard.
    pub(super) fn send_close_slot_request(
        &self,
        slot: &str,
        req: &WorkerRequest,
    ) -> Result<reqwest::Response> {
        let body = req.to_wire_json_with_slot(Some(slot))?;
        let id = Uuid::new_v4().to_string();
        let request = self.mount_guard()
            .apply(self.core.blob_client.reqwest_client().post(self.endpoint_url()))
            .header("Content-Type", "application/json")
            .header("Idempotency-Key", &id)
            .header("X-Portia-Request-Id", &id)
            .timeout(std::time::Duration::from_secs(2))
            .body(body);
        run_http_future(async move {
            request.send().await.map_err(|err| WorkerFatalError::HttpTransport(err.to_string()).into())
        })
    }

    pub(in crate::stdio_client) fn drop_slot_after_frontier_transport_loss(&self, slot: &str) -> Result<bool> {
        drop_slot(slot, |req| {
            let response = self.send_close_slot_request(slot, req)?;
            let status = response.status().as_u16();
            let body = run_http_future(async move {
                response.text().await
                    .map_err(|err| WorkerFatalError::HttpTransport(err.to_string()).into())
            })?;
            self.parse_http_worker_response(&body, status)
        })
    }

    /// Register writable generation slots in the shared HTTP lease registry and per-handle
    /// `owned_kv_slots` set for `slot` + `req`.
    pub(in crate::stdio_client) fn register_generation_slots_on_slot(
        &self,
        slot: Option<&str>,
        req: &WorkerRequest,
    ) -> Vec<String> {
        if let Some(HttpCancelTarget::ExactSlots(slots)) =
            infer_cancel_target_for_request(slot, req)
        {
            if !slots.is_empty() {
                let mut owned = lock_unpoisoned(&self.owned_kv_slots);
                for sid in &slots {
                    owned.insert(sid.clone());
                }
                self.slot_closed
                    .store(false, std::sync::atomic::Ordering::Relaxed);
            }
            let mut registry = lock_unpoisoned(&self.core.active_slots_registry);
            for sid in &slots {
                registry.insert(sid.clone());
            }
            slots
        } else {
            Vec::new()
        }
    }

    pub(in crate::stdio_client) fn unregister_active_slot(&self, slot: &str) {
        let trimmed = slot.trim();
        let target = if trimmed.is_empty() { "default" } else { trimmed };
        lock_unpoisoned(&self.owned_kv_slots).remove(target);
        lock_unpoisoned(&self.core.active_slots_registry).remove(target);
    }

    pub(in crate::stdio_client) fn unregister_active_slots_prefix(&self, prefix: &str) {
        let trimmed = prefix.trim();
        if !trimmed.is_empty() {
            lock_unpoisoned(&self.owned_kv_slots).retain(|s| !s.starts_with(trimmed));
            lock_unpoisoned(&self.core.active_slots_registry).retain(|s| !s.starts_with(trimmed));
        }
    }

    #[cfg(test)]
    pub(in crate::stdio_client) fn owned_kv_slots_snapshot(&self) -> std::collections::BTreeSet<String> {
        lock_unpoisoned(&self.owned_kv_slots).clone()
    }

    #[cfg(test)]
    pub(in crate::stdio_client) fn active_registry_slots_snapshot(&self) -> std::collections::BTreeSet<String> {
        lock_unpoisoned(&self.core.active_slots_registry).clone()
    }

    fn parse_http_worker_response(
        &self,
        body_str: &str,
        http_status: u16,
    ) -> Result<WorkerResponse> {
        let trimmed = body_str.trim();
        if trimmed.is_empty() {
            return Err(WorkerFatalError::HttpTransport(format!(
                "HTTP worker returned empty body (status {http_status})"
            ))
            .into());
        }
        let val: serde_json::Value =
            serde_json::from_str(trimmed).map_err(|e| WorkerFatalError::InvalidWireJson {
                raw: trimmed.chars().take(512).collect(),
                detail: format!("HTTP {http_status}: {e}"),
            })?;

        match serde_json::from_value::<WorkerResponse>(val) {
            Ok(parsed) => {
                let response = decode_raw_worker_response(
                    parsed,
                    http_status == 409,
                    |message| self.core.record_poison(message),
                )?;
                if !(200..300).contains(&http_status) {
                    if let WorkerResponse::Error { message, .. } = response {
                        return Err(WorkerFatalError::RemoteWorkerError { message }.into());
                    }
                    return Err(WorkerFatalError::HttpTransport(format!(
                        "HTTP {http_status}: {}",
                        trimmed.chars().take(512).collect::<String>()
                    ))
                    .into());
                }
                Ok(response)
            }
            Err(e) => {
                if !(200..300).contains(&http_status) {
                    return Err(WorkerFatalError::HttpTransport(format!(
                        "HTTP {http_status}: {}",
                        trimmed.chars().take(512).collect::<String>()
                    ))
                    .into());
                }
                Err(WorkerFatalError::InvalidWireJson {
                    raw: trimmed.chars().take(512).collect(),
                    detail: e.to_string(),
                }
                .into())
            }
        }
    }

    pub(in crate::stdio_client) fn send_raw_rpc_on_slot(
        &self,
        kv_slot: Option<&str>,
        req: &WorkerRequest,
    ) -> Result<WorkerResponse> {
        self.core.check_worker_health()?;
        let body_json = req.to_wire_json_with_slot(kv_slot)?;
        let base_timeout =
            effective_timeout_for_request(self.rpc_timeout, self.rpc_timeout_explicit, req);
        let episode_deadline = self.episode_deadline;
        let guard = self.mount_guard();
        let cancel_tok = self.cancel_token.clone();
        let cancel_target = infer_cancel_target_for_request(kv_slot, req);

        if matches!(&cancel_target, Some(HttpCancelTarget::ExactSlots(slots)) if slots.iter().any(|slot| slot == "default"))
            && !matches!(req, WorkerRequest::ResetSession)
        {
            self.default_dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let client = self.core.blob_client.reqwest_client().clone();
        let origin_url = self.core.blob_client.origin_url().to_string();
        let primary_url = lock_unpoisoned(&self.core.active_endpoint).clone();
        let fallback_url = self.core.fallback_endpoint.clone();
        let request_id = Uuid::new_v4().to_string();

        let overall_timeout = clamp_timeout_to_deadline(base_timeout, episode_deadline)
            .map_err(WorkerFatalError::Timeout)?;

        let core = self.core.clone();
        let request_sent = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (status, resp_text, latched_fallback) = run_http_future(async move {
            let sent_flag = std::sync::Arc::clone(&request_sent);
            let send_with_retries = |target_url: String, payload: String, rid: String| {
                let c = client.clone();
                let tok = cancel_tok.clone();
                let core = &core;
                let sent_outer = std::sync::Arc::clone(&sent_flag);
                async move {
                    (|| {
                        let c_inner = c.clone();
                        let u_inner = target_url.clone();
                        let p_inner = payload.clone();
                        let rid_inner = rid.clone();
                        let tok_inner = tok.clone();
                        let sent_inner = std::sync::Arc::clone(&sent_outer);
                        async move {
                            core.check_worker_health().map_err(HttpAttemptError::Fatal)?;
                            if tok_inner.is_cancelled() {
                                return Err(HttpAttemptError::Cancelled);
                            }
                            let attempt_to =
                                clamp_timeout_to_deadline(base_timeout, episode_deadline)
                                    .map_err(HttpAttemptError::Timeout)?;

                            sent_inner.store(true, std::sync::atomic::Ordering::Relaxed);
                            let resp = guard.apply(c_inner.post(&u_inner))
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
                                if let Ok(reply) = serde_json::from_str::<WorkerResponse>(&text) {
                                    if let Some(message) = reply.poisoned_reason() {
                                        return Err(HttpAttemptError::Fatal(core.record_poison(message)));
                                    }
                                }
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
                        if alt_code != 404 || is_daemon_json_error_body(&alt_text) {
                            return Ok((alt_code, alt_text, Some(alt)));
                        }
                    }
                }
                Ok::<(u16, String, Option<String>), HttpAttemptError>((code, text, None))
            };

            tokio::select! {
                biased;
                () = cancel_tok.cancelled() => {
                    if request_sent.load(std::sync::atomic::Ordering::Relaxed) {
                        if let Some(ref target) = cancel_target {
                            send_http_cancel_target_async(&client, &origin_url, target, guard).await;
                        }
                    }
                    Err(HttpAttemptError::Cancelled.into_runtime_error())
                }
                timed = tokio::time::timeout(overall_timeout, rpc_fut) => {
                    match timed {
                        Ok(Ok(triple)) => Ok(triple),
                        Ok(Err(err)) => {
                            if request_sent.load(std::sync::atomic::Ordering::Relaxed)
                                && matches!(
                                    err,
                                    HttpAttemptError::Timeout(_)
                                        | HttpAttemptError::Cancelled
                                        | HttpAttemptError::Transient(_)
                                )
                            {
                                if let Some(ref target) = cancel_target {
                                    send_http_cancel_target_async(&client, &origin_url, target, guard).await;
                                }
                            }
                            Err(err.into_runtime_error())
                        }
                        Err(_) => {
                            if request_sent.load(std::sync::atomic::Ordering::Relaxed) {
                                if let Some(ref target) = cancel_target {
                                    send_http_cancel_target_async(&client, &origin_url, target, guard).await;
                                }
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
        self.parse_http_worker_response(&resp_text, status)
    }

    pub(in crate::stdio_client) fn query_http_worker_on_slot(
        &self,
        kv_slot: Option<&str>,
        req: &WorkerRequest,
    ) -> Result<WorkerResponse> {
        promote_query_response(self.send_raw_rpc_on_slot(kv_slot, req)?)
    }
}
