//! Visit-41 basis staging and D1 slab output reconciliation.

use super::HttpInklingWorkerClient;
use crate::error::{Result, WorkerFatalError};
use portia_arch::inkling::d1_bundle::states_io::append_d1_states_safetensors;
use portia_core::exo::{ExoAnchorKind, Visit41DeflationWireSpec};
use portia_core::relay::protocol::inkling_exo_isa::ExoIsaTurnOutput;
use portia_core::relay::protocol::ExoIsaTurnRequestSpec;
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

pub(super) fn persist_inline_basis(path: &Path, rows: &[Vec<f32>]) -> Result<()> {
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
