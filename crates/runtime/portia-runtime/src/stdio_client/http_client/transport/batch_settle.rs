//! Batch settlement and sibling generation.

use super::super::http_policy::lock_unpoisoned;
use super::super::{persist_inline_basis, HttpInklingWorkerClient};
use crate::error::{Result, WorkerFatalError};
use crate::stdio_client::protocol::{
    CaptureRequest, GeneratedDeflatedSiblingsOutcome, GeneratedQwenDeflatedSiblingsOutcome,
    GeneratedSpanOutcome, SpanBatchMemberOutcome, WorkerRequest, WorkerResponse,
};
use crate::stdio_client::WorkerTransport;
use portia_core::exo::ExoDeflatedSiblingsRequest;
use portia_core::relay::protocol::{
    DeflatedSiblingsWireReply, DeflatedSiblingsWireRequest, ExoIsaTurnRequestSpec,
    QwenDeflatedSiblingsRequest,
};

impl HttpInklingWorkerClient {
    pub(super) fn http_generate_span_batch_settled(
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
            let sid = spec.kv_slot.as_ref().map_or_else(
                || default_slot.to_string(),
                |k| k.as_str().trim().to_string(),
            );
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
            WorkerResponse::Error { message, .. } => {
                Err(WorkerFatalError::RemoteWorkerError { message }.into())
            }
            WorkerResponse::UnknownOp { op } => Err(WorkerFatalError::UnknownOp { op }.into()),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected GeneratedSpanBatch response, got {other:?}"
            ))
            .into()),
        }
    }

    pub(super) fn http_generate_span_batch(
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

    pub(super) fn http_generate_deflated_siblings(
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

    pub(super) fn http_generate_qwen_deflated_siblings(
        &mut self,
        mut request: QwenDeflatedSiblingsRequest,
    ) -> Result<GeneratedQwenDeflatedSiblingsOutcome> {
        request.validate()?;
        if request.qwen_turn.capture_layers.is_empty() && !self.default_capture.layers.is_empty() {
            request.qwen_turn.capture_layers = self.default_capture.layers.clone();
            request.qwen_turn.capture_residual = self.default_capture.values.includes_residual();
        }
        let is_remote = crate::stdio_client::is_remote_http_worker_url(&self.endpoint_url());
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
}
