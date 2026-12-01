//! Read a requested subset of measured numerical tensors, authenticating each archive before use.
use super::{prepare::digest, FitRequest};
use anyhow::{bail, ensure, Context, Result};
use safetensors::{tensor::TensorView, Dtype, SafeTensors};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

pub(super) struct Array {
    pub shape: Vec<usize>,
    pub values: Vec<f64>,
    pub dtype: Dtype,
}
impl Array {
    pub fn read(view: TensorView<'_>) -> Result<Self> {
        let data = view.data();
        let values: Vec<f64> = match view.dtype() {
            Dtype::F64 => data
                .chunks_exact(8)
                .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
                .collect(),
            Dtype::F32 => data
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64)
                .collect(),
            Dtype::BF16 => data
                .chunks_exact(2)
                .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f64())
                .collect(),
            Dtype::F16 => data
                .chunks_exact(2)
                .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f64())
                .collect(),
            Dtype::I32 => data
                .chunks_exact(4)
                .map(|b| i32::from_le_bytes(b.try_into().unwrap()) as f64)
                .collect(),
            Dtype::I64 => data
                .chunks_exact(8)
                .map(|b| {
                    let n = i64::from_le_bytes(b.try_into().unwrap());
                    ensure!(
                        n.unsigned_abs() <= 1 << 53,
                        "tensor integer cannot be represented exactly"
                    );
                    Ok(n as f64)
                })
                .collect::<Result<_>>()?,
            kind => bail!("unsupported physical operand {kind:?}"),
        };
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "nonfinite numerical evidence"
        );
        Ok(Self {
            shape: view.shape().to_vec(),
            dtype: view.dtype(),
            values,
        })
    }
    pub fn matrix(&self) -> Result<Vec<&[f64]>> {
        ensure!(
            self.shape.len() == 2
                && self.shape[1] > 0
                && matches!(
                    self.dtype,
                    Dtype::F32 | Dtype::F64 | Dtype::F16 | Dtype::BF16
                ),
            "expected a physical floating point matrix"
        );
        Ok(self.values.chunks_exact(self.shape[1]).collect())
    }
    pub fn integers(&self) -> Result<Vec<i64>> {
        ensure!(
            self.shape.len() == 1 && matches!(self.dtype, Dtype::I32 | Dtype::I64),
            "expected physical integer vector"
        );
        Ok(self.values.iter().map(|x| *x as i64).collect())
    }
    pub fn column(&self, i: usize) -> Result<Vec<f64>> {
        ensure!(
            self.shape.len() == 2 && i < self.shape[1],
            "carrier column exceeds tensor shape"
        );
        Ok(self.matrix()?.into_iter().map(|r| r[i]).collect())
    }
}

pub(super) fn measured(
    request: &FitRequest,
    names: &BTreeSet<&String>,
) -> Result<BTreeMap<String, Array>> {
    let mut result = BTreeMap::new();
    let mut load = |p: &Path, sha: &str| -> Result<()> {
        let raw = std::fs::read(p)?;
        ensure!(
            digest(&raw) == sha,
            "bound numerical archive changed: {}",
            p.display()
        );
        let archive = SafeTensors::deserialize(&raw)?;
        for name in archive.names() {
            if names.iter().any(|key| key.as_str() == name) {
                ensure!(
                    result
                        .insert(name.to_owned(), Array::read(archive.tensor(name)?)?)
                        .is_none(),
                    "duplicated measured tensor {name}"
                );
            }
        }
        Ok(())
    };
    load(&request.capture.path, &request.capture.sha256)?;
    for file in [&request.operands, &request.supplemental]
        .into_iter()
        .flatten()
    {
        load(&file.path, &file.sha256)?;
    }
    for key in names {
        result
            .get(key.as_str())
            .with_context(|| format!("missing authenticated numerical operand {key}"))?;
    }
    Ok(result)
}
