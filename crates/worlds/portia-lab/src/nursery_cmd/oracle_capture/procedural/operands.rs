//! Join SQL's typed measurement duties to actual rows, exact bank histories,
//! and checkpoint readouts before the capture JSON is made visible.
use anyhow::{ensure, Context, Result};
use portia_compiler::cartridge_compile::gpu_fit::{
    EvidenceRole, EvidenceRow, FitEvidence, FitKernel, TensorFile,
};
use portia_sql::recipes::{LoweredSqlCircuitPlan, SqlMeasurementDuty};
use safetensors::{tensor::TensorView, Dtype};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

struct Tensor {
    shape: Vec<usize>,
    dtype: Dtype,
    bytes: Vec<u8>,
}

impl Tensor {
    fn integers(values: Vec<i64>) -> Self {
        Self {
            shape: vec![values.len()],
            dtype: Dtype::I64,
            bytes: values.into_iter().flat_map(i64::to_le_bytes).collect(),
        }
    }

    fn rows(rows: &[&Vec<f64>], width: usize) -> Result<Self> {
        ensure!(
            !rows.is_empty()
                && rows
                    .iter()
                    .all(|r| r.len() == width && r.iter().all(|x| x.is_finite())),
            "invalid measured forbidden readouts"
        );
        Ok(Self {
            shape: vec![rows.len(), width],
            dtype: Dtype::F64,
            bytes: rows
                .iter()
                .flat_map(|r| r.iter().flat_map(|x| x.to_le_bytes()))
                .collect(),
        })
    }
}

fn publish(tensors: &BTreeMap<String, Tensor>, output: &Path) -> Result<TensorFile> {
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let temp = tempfile::NamedTempFile::new_in(parent)?;
    let views = tensors
        .iter()
        .map(|(name, t)| Ok((name, TensorView::new(t.dtype, t.shape.clone(), &t.bytes)?)))
        .collect::<Result<Vec<_>>>()?;
    safetensors::tensor::serialize_to_file(views, None, temp.path())?;
    temp.as_file().sync_all()?;
    let sha256 = portia_runtime::hash_local_file_sha256(temp.path())?.0;
    let file = format!(
        "{}.{}.operands.safetensors",
        output
            .file_name()
            .and_then(|n| n.to_str())
            .context("output has no filename")?,
        sha256
    );
    let path = parent.join(&file);
    match temp.persist_noclobber(&path) {
        Ok(_) => std::fs::File::open(parent)?.sync_all()?,
        Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => {
            ensure!(
                portia_runtime::hash_local_file_sha256(&path)?.0 == sha256,
                "published SQL operand bytes changed"
            );
        }
        Err(e) => return Err(e.error.into()),
    }
    Ok(TensorFile {
        path: file.into(),
        sha256,
    })
}

pub(super) fn bind(
    plan: &LoweredSqlCircuitPlan,
    evidence: &mut FitEvidence,
    geometry: &BTreeMap<String, Vec<Vec<f64>>>,
    output: &Path,
) -> Result<()> {
    let Some(program) = plan.lowered().fitting.as_ref() else {
        return Ok(());
    };
    let authored = plan.native_measurement_duties();
    let raw = std::mem::take(&mut evidence.stages);
    let histories = std::mem::take(&mut evidence.physical_histories.rows);
    for leaf in &authored {
        let source = match &leaf.duty {
            Some(SqlMeasurementDuty::Decision { rule }) => rule.as_str(),
            _ => leaf.name.as_str(),
        };
        let Some(rows) = raw.get(source) else {
            continue;
        };
        let tapes = histories
            .get(source)
            .context("captured SQL stage lacks its history index")?;
        ensure!(
            tapes.len() == rows.len(),
            "SQL source row and history counts differ"
        );
        // A historical comparison may involve an intervention which the worker never
        // consumed. Keep that observation in the raw capture, not a replayable fit row.
        let (labels, origins) = rows
            .iter()
            .zip(tapes)
            .filter_map(|(row, id)| id.map(|id| (row.clone(), Some(id))))
            .unzip();
        ensure!(
            evidence
                .stages
                .insert(leaf.scoped.clone(), labels)
                .is_none(),
            "two SQL duties share a scoped leaf"
        );
        evidence
            .physical_histories
            .rows
            .insert(leaf.scoped.clone(), origins);
    }
    let mut tensors = BTreeMap::new();
    for operation in &program.kernels {
        if !matches!(operation.kernel, FitKernel::LaminarTransport { .. }) {
            continue;
        }
        // Each channel's captured source/destination share the same task decision.
        let mut origin_set = BTreeSet::new();
        for receiver in &operation.receivers {
            let Some(rows) = evidence.stages.get(receiver.leaf()) else {
                continue;
            };
            let tapes = &evidence.physical_histories.rows[receiver.leaf()];
            for (label, origin) in rows.iter().zip(tapes) {
                if label.role == EvidenceRole::Positive {
                    origin_set.insert(
                        origin
                            .context("positive SQL transport cursor lacks its measured prefix")?,
                    );
                }
            }
        }
        if origin_set.is_empty() {
            continue;
        }
        let mut labels = Vec::new();
        let mut ids = Vec::new();
        let mut offsets = vec![0i64];
        let mut tapes = Vec::new();
        for index in origin_set {
            let source = evidence
                .physical_histories
                .tapes
                .get(index)
                .context("transport references missing source history")?;
            let n = ids.len();
            ids.extend(
                source
                    .spans
                    .iter()
                    .flat_map(|s| s.token_ids.iter().copied().map(i64::from)),
            );
            ensure!(
                ids.len() > n && source.role == EvidenceRole::Positive,
                "transport probe is not a measured positive prefix"
            );
            offsets.push(i64::try_from(ids.len())?);
            labels.push(EvidenceRow {
                world_id: source.world_id.clone(),
                pack: source.pack.clone(),
                fold: source.fold,
                role: source.role,
                row: tapes.len(),
            });
            tapes.push(Some(index));
        }
        let protected: Vec<_> = [
            "geometry.vocab_top_k_eigvecs",
            "geometry.protected_sql_embeddings",
        ]
        .iter()
        .filter_map(|k| geometry.get(*k))
        .flatten()
        .collect();
        let inputs = &operation.inputs;
        tensors.insert(inputs["probe_ids"].clone(), Tensor::integers(ids));
        tensors.insert(inputs["probe_offsets"].clone(), Tensor::integers(offsets));
        tensors.insert(
            inputs["forbidden"].clone(),
            Tensor::rows(&protected, plan.d_model)?,
        );
        evidence.stages.insert(operation.key.clone(), labels);
        evidence
            .physical_histories
            .rows
            .insert(operation.key.clone(), tapes);
    }
    if !tensors.is_empty() {
        ensure!(
            evidence.operands.is_none(),
            "SQL fit already names an unrelated operand archive"
        );
        evidence.operands = Some(publish(&tensors, output)?);
    }
    Ok(())
}
