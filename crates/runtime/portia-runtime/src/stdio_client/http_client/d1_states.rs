//! Visit-41 basis staging, `/blobs` CAS request/reply hooks, and D1 slab output reconciliation.

use super::HttpInklingWorkerClient;
use crate::error::{Result, WorkerFatalError};
use crate::stdio_client::protocol::raw_rpc::PreparedRpcStaging;
use crate::stdio_client::protocol::{
    SpanBatchMemberOutcome, WorkerRequest, WorkerResponse,
};
use portia_arch::inkling::d1_bundle::states_io::append_d1_states_safetensors;
use portia_core::exo::{ExoAnchorKind, Visit41DeflationWireSpec};
use portia_core::relay::protocol::inkling_exo_isa::ExoIsaTurnOutput;
use portia_core::relay::protocol::{
    DeflatedSiblingsWireReply, DeflatedSiblingsWireRequest, ExoIsaTurnRequestSpec,
};
use std::path::{Path, PathBuf};
use uuid::Uuid;

fn compute_v41_anchor_offset(kinds: &[ExoAnchorKind], k_rows: usize) -> usize {
    if k_rows <= 1 {
        return 0;
    }
    kinds
        .iter()
        .take(k_rows)
        .position(|k| {
            matches!(
                k,
                ExoAnchorKind::TurnOpenThink | ExoAnchorKind::CotEndHandoff
            )
        })
        .unwrap_or(0)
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
    let data: Vec<u8> = rows
        .iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let basis = TensorView::new(Dtype::F32, vec![rows.len(), width], &data)
        .map_err(|e| WorkerFatalError::ProtocolMismatch(format!("invalid inline basis: {e}")))?;

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    let tmp = tempfile::NamedTempFile::new_in(parent)?.into_temp_path();
    safetensors::serialize_to_file([("basis", basis)], None, &tmp)
        .map_err(std::io::Error::other)?;
    // The serializer replaces its output inode. Sync the completed file before publishing it.
    std::fs::File::open(&tmp)?.sync_all()?;
    tmp.persist(path).map_err(|e| e.error)?;
    Ok(())
}

impl HttpInklingWorkerClient {
    pub(super) fn prepare_http_visit41_spec(
        &self,
        def: &mut Visit41DeflationWireSpec,
    ) -> Result<()> {
        if let Some(st_path) = def.safetensors_path.take() {
            let sha = self.ensure_blob_uploaded(&st_path)?;
            def.safetensors_blob_sha256 = Some(sha);
            def.safetensors_path = None;
        }
        Ok(())
    }

    pub(super) fn append_states_blob_and_rebase_output(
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

    pub(super) fn prepare_http_turn_spec(
        &self,
        spec: &mut ExoIsaTurnRequestSpec,
    ) -> Result<Option<PathBuf>> {
        if let Some(ref mut def) = spec.visit41_deflator {
            self.prepare_http_visit41_spec(def)?;
        }
        let out_states = spec.states_safetensors_out.take();
        if out_states.is_some() {
            spec.emit_states_blob = true;
        }
        Ok(out_states)
    }

    /// Stage local `.safetensors` inputs to `/blobs/{sha256}`, strip host-only paths from `req`,
    /// and register writable destination slots in the active HTTP lease registry.
    pub(in crate::stdio_client) fn prepare_http_request(
        &self,
        slot: Option<&str>,
        req: &mut WorkerRequest,
    ) -> Result<(PreparedRpcStaging, Vec<String>)> {
        let tracks_generation_slots = matches!(
            req,
            WorkerRequest::GenerateSpan { .. }
                | WorkerRequest::GenerateSpanBatch { .. }
                | WorkerRequest::GenerateDeflatedSiblings { .. }
                | WorkerRequest::GenerateRawTokens { .. }
        );
        let staging = match req {
            WorkerRequest::GenerateSpan { spec } => {
                let anchor_kinds = spec.capture_anchor_kinds.clone();
                let states_out = self.prepare_http_turn_spec(spec)?;
                PreparedRpcStaging::SpanStates {
                    states_out,
                    anchor_kinds,
                }
            }
            WorkerRequest::GenerateSpanBatch { specs } => {
                let mut states_outs = Vec::with_capacity(specs.len());
                for spec in specs {
                    let kinds = spec.capture_anchor_kinds.clone();
                    states_outs.push((self.prepare_http_turn_spec(spec)?, kinds));
                }
                PreparedRpcStaging::SpanBatchStates(states_outs)
            }
            WorkerRequest::GenerateDeflatedSiblings {
                request: DeflatedSiblingsWireRequest::Inkling(request),
            } => {
                if let Some(ref mut ws) = request.whitener_spec {
                    self.prepare_http_visit41_spec(ws)?;
                }
                let base_anchor_kinds = request.base_turn.capture_anchor_kinds.clone();
                let base_states_out = self.prepare_http_turn_spec(&mut request.base_turn)?;
                let basis_out = request.basis_safetensors_out.take();
                if basis_out.is_some() {
                    request.emit_basis_blob = true;
                }
                PreparedRpcStaging::InklingDeflated {
                    basis_out,
                    base_states_out,
                    base_anchor_kinds,
                }
            }
            WorkerRequest::GenerateDeflatedSiblings {
                request: DeflatedSiblingsWireRequest::Qwen(request),
            } => {
                // `HttpInklingWorkerClient` NEVER relies on `is_loopback_host` (`127.0.0.1` may be
                // an SSH tunnel or container): always stage `whitener_ref`, basis, and sidecars via `/blobs`.
                if let Some(ref mut wr) = request.whitener_ref {
                    if wr.blob_sha256.is_none() {
                        if let Some(ref st_path) = wr.safetensors_path {
                            if !st_path.is_file() {
                                return Err(WorkerFatalError::ProtocolMismatch(format!(
                                    "HTTP worker cannot upload missing local whitener_ref.safetensors_path {}",
                                    st_path.display()
                                ))
                                .into());
                            }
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
                        }
                    }
                    wr.safetensors_path = None;
                }
                let basis_out = request.basis_safetensors_out.take();
                if basis_out.is_some() {
                    request.emit_basis_blob = true;
                }
                let sidecar_out = request.qwen_turn.sidecar_safetensors_out.take();
                if sidecar_out.is_some() {
                    request.qwen_turn.emit_sidecar_blob = true;
                }
                PreparedRpcStaging::QwenDeflated {
                    basis_out,
                    sidecar_out,
                }
            }
            WorkerRequest::ReplayDeflatedTurn { intervention, .. } => {
                if let Some(ref mut ws) = intervention.whitener_spec {
                    self.prepare_http_visit41_spec(ws)?;
                }
                PreparedRpcStaging::None
            }
            WorkerRequest::CaptureVisit48Sidecar {
                output_safetensors_path,
                emit_output_blob,
                ..
            } => {
                let caller_output_path = output_safetensors_path.take().ok_or_else(|| {
                    WorkerFatalError::ProtocolMismatch(
                        "CaptureVisit48Sidecar missing caller output_safetensors_path".into(),
                    )
                })?;
                *emit_output_blob = true;
                PreparedRpcStaging::Visit48Sidecar { caller_output_path }
            }
            WorkerRequest::RuntimeMetadata { .. }
            | WorkerRequest::EffectiveTokenizerChunk { .. }
            | WorkerRequest::ResetSession
            | WorkerRequest::ResetTaskState
            | WorkerRequest::Prefill { .. }
            | WorkerRequest::SampleToken { .. }
            | WorkerRequest::ConsumeToken { .. }
            | WorkerRequest::GenerateRawTokens { .. }
            | WorkerRequest::GenerateRawTokensBatch { .. }
            | WorkerRequest::FrontierSlotBatch { .. }
            | WorkerRequest::InspectBf16Forward { .. }
            | WorkerRequest::VerifyCausalForkSwap { .. }
            | WorkerRequest::ReplayFromSnapshot { .. }
            | WorkerRequest::SpliceKvSlot { .. }
            | WorkerRequest::ReloadCartridgeBundle { .. }
            | WorkerRequest::ReloadCartridge { .. }
            | WorkerRequest::CloneKvSlot { .. }
            | WorkerRequest::DropKvSlot { .. }
            | WorkerRequest::DropKvSlotsPrefix { .. }
            | WorkerRequest::PageInactiveSlots { .. } => PreparedRpcStaging::None,
        };
        let tracked = if tracks_generation_slots {
            self.register_generation_slots_on_slot(slot, req)
        } else {
            Vec::new()
        };
        Ok((staging, tracked))
    }

    /// Reconcile `/blobs/{sha256}` outputs downloaded from the HTTP worker back into caller paths.
    pub(in crate::stdio_client) fn finish_http_reply(
        &self,
        staging: PreparedRpcStaging,
        resp: &mut WorkerResponse,
    ) -> Result<()> {
        match (staging, resp) {
            (PreparedRpcStaging::None, _) => Ok(()),
            (
                PreparedRpcStaging::SpanStates {
                    states_out: Some(out_p),
                    anchor_kinds,
                },
                WorkerResponse::GeneratedSpan { output },
            ) => {
                if let Some(sha) = output.states_blob_sha256.clone() {
                    self.append_states_blob_and_rebase_output(&sha, &out_p, &anchor_kinds, output)?;
                }
                Ok(())
            }
            (
                PreparedRpcStaging::SpanBatchStates(states_outs),
                WorkerResponse::GeneratedSpanBatch { outputs },
            ) => {
                for ((out_opt, kinds), output) in states_outs.into_iter().zip(outputs.iter_mut()) {
                    if let (Some(out_p), Some(sha)) = (out_opt, output.states_blob_sha256.clone()) {
                        self.append_states_blob_and_rebase_output(&sha, &out_p, &kinds, output)?;
                    }
                }
                Ok(())
            }
            (
                PreparedRpcStaging::SpanBatchStates(states_outs),
                WorkerResponse::GeneratedSpanBatchPartial { outcomes },
            ) => {
                for ((out_opt, kinds), outcome) in states_outs.into_iter().zip(outcomes.iter_mut())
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
                Ok(())
            }
            (
                PreparedRpcStaging::InklingDeflated {
                    basis_out,
                    base_states_out,
                    base_anchor_kinds,
                },
                WorkerResponse::GeneratedDeflatedSiblings {
                    reply: DeflatedSiblingsWireReply::Inkling(reply),
                },
            ) => {
                if let Some(out_p) = basis_out {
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
                Ok(())
            }
            (
                PreparedRpcStaging::QwenDeflated {
                    basis_out,
                    sidecar_out,
                },
                WorkerResponse::GeneratedDeflatedSiblings {
                    reply: DeflatedSiblingsWireReply::Qwen(reply),
                },
            ) => {
                if let Some(out_p) = basis_out {
                    let sha = reply.basis_blob_sha256.as_deref().ok_or_else(|| {
                        WorkerFatalError::ProtocolMismatch(
                            "HTTP worker omitted basis_blob_sha256 when emit_basis_blob=true".into(),
                        )
                    })?;
                    self.download_blob_to_path(sha, &out_p, true)?;
                    reply.basis_safetensors_path = Some(out_p);
                }
                if let Some(out_p) = sidecar_out {
                    let sha = reply.sidecar_blob_sha256.as_deref().ok_or_else(|| {
                        WorkerFatalError::ProtocolMismatch(
                            "HTTP worker omitted sidecar_blob_sha256 when emit_sidecar_blob=true"
                                .into(),
                        )
                    })?;
                    self.download_blob_to_path(sha, &out_p, true)?;
                    reply.sidecar_safetensors_path = Some(out_p);
                }
                Ok(())
            }
            (
                PreparedRpcStaging::Visit48Sidecar { caller_output_path },
                WorkerResponse::CapturedVisit48Sidecar {
                    output_safetensors_path,
                    output_blob_sha256,
                    ..
                },
            ) => {
                if let Some(ref blob_sha) = output_blob_sha256 {
                    self.download_blob_to_path(blob_sha, &caller_output_path, true)?;
                } else if !caller_output_path.is_file() {
                    return Err(WorkerFatalError::ProtocolMismatch(
                        "HTTP worker capture_visit48_sidecar did not emit output_blob_sha256"
                            .to_string(),
                    )
                    .into());
                }
                *output_safetensors_path = caller_output_path;
                Ok(())
            }
            // Mismatched response variants fall through unaltered so the shared RPC decoder
            // raises its exact `ProtocolMismatch` error.
            (
                PreparedRpcStaging::SpanStates { .. }
                | PreparedRpcStaging::SpanBatchStates(_)
                | PreparedRpcStaging::InklingDeflated { .. }
                | PreparedRpcStaging::QwenDeflated { .. }
                | PreparedRpcStaging::Visit48Sidecar { .. },
                _,
            ) => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::persist_inline_basis;
    use crate::error::{RuntimeError, WorkerFatalError};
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
            Err(RuntimeError::WorkerFatal(
                WorkerFatalError::ProtocolMismatch(_)
            ))
        ));
        assert_eq!(std::fs::read(path).unwrap(), original);
    }
}
