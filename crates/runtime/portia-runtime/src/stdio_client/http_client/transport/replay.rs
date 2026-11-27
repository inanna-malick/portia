//! Replay, splice and sidecar responses.

use super::super::HttpInklingWorkerClient;
use crate::error::{Result, WorkerFatalError};
use crate::stdio_client::protocol::{
    ReplayedDeflatedTurnOutcome, ReplayedSnapshotOutcome, SplicedKvSlotOutcome,
    Visit48SidecarOutcome, WorkerRequest, WorkerResponse,
};
use crate::stdio_client::WorkerTransport;
use portia_core::coords::VisitStepIndex;
use portia_core::exo::{Collar4SpliceWireSpec, ReplaySuffixSpan, SnapshotId};
use portia_core::relay::protocol::inkling_exo_isa::ExoDeflatedTurnInterventionSpec;
use std::path::PathBuf;

impl HttpInklingWorkerClient {
    pub(super) fn http_replay_from_snapshot(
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

    pub(super) fn http_replay_from_snapshot_with_sha(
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

    pub(super) fn http_replay_deflated_turn(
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

    pub(super) fn http_splice_kv_slot(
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

    pub(super) fn http_capture_visit48_sidecar(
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
