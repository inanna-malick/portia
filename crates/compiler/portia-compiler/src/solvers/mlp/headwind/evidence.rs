//! World/row binding for calibrated and withheld native-channel evidence.
use super::invalid;
use crate::{error::V2CompilerError, ir::lowered_plan::SidecarRowMatrices, numerics::StateMatrix};
use portia_core::LayerIndex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeadwindWorldRow {
    pub world_id: String,
    pub row_sha256: String,
}

impl HeadwindWorldRow {
    pub fn measure(world_id: String, row: &[f64]) -> Self {
        Self {
            world_id,
            row_sha256: Self::digest(row),
        }
    }
    pub fn digest(row: &[f64]) -> String {
        let mut digest = Sha256::new();
        digest.update(b"portia.headwind.pre_mlp.f64.v1");
        digest.update((row.len() as u64).to_le_bytes());
        for value in row {
            digest.update(value.to_le_bytes());
        }
        format!("{:x}", digest.finalize())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeadwindEvidence {
    pub wrong_minus_right_sha256: String,
    pub fit_failed: Vec<HeadwindWorldRow>,
    pub fit_passed: Vec<HeadwindWorldRow>,
    pub fit_background: Vec<HeadwindWorldRow>,
    pub guard_failed: Vec<HeadwindWorldRow>,
    pub guard_passed: Vec<HeadwindWorldRow>,
    pub guard_background: Vec<HeadwindWorldRow>,
}

#[derive(Debug, Clone)]
pub struct HeadwindCapture {
    pub(crate) provenance: HeadwindEvidence,
    pub(crate) failed: StateMatrix,
    pub(crate) passed: StateMatrix,
    pub(crate) background: StateMatrix,
}

impl HeadwindEvidence {
    pub fn bind(
        self,
        matrices: &SidecarRowMatrices,
        layer: LayerIndex,
    ) -> Result<HeadwindCapture, V2CompilerError> {
        let read = |kind| {
            let key = format!("headwind.guard_{kind}_pre_mlp.{}", layer.get());
            let rows = matrices
                .get(&key)
                .ok_or_else(|| invalid(format!("missing held-out matrix {key}")))?;
            StateMatrix::from_rows("headwind held-out", rows)
        };
        self.bind_rows(read("failed")?, read("passed")?, read("background")?)
    }

    pub fn bind_rows(
        self,
        failed: StateMatrix,
        passed: StateMatrix,
        background: StateMatrix,
    ) -> Result<HeadwindCapture, V2CompilerError> {
        let fit = validate_pair(&self.fit_failed, &self.fit_passed)?;
        let guard = validate_pair(&self.guard_failed, &self.guard_passed)?;
        let fit_bg = worlds(&self.fit_background)?;
        let guard_bg = worlds(&self.guard_background)?;
        // Blocks are independent physical worlds. No withheld control can enter any selection or fit.
        if !fit.is_disjoint(&guard)
            || !fit.is_disjoint(&fit_bg)
            || !fit.is_disjoint(&guard_bg)
            || !guard.is_disjoint(&fit_bg)
            || !guard.is_disjoint(&guard_bg)
            || !fit_bg.is_disjoint(&guard_bg)
        {
            return Err(invalid(
                "headwind physical world reused across controls or folds",
            ));
        }
        validate_rows(&self.guard_failed, &failed)?;
        validate_rows(&self.guard_passed, &passed)?;
        validate_rows(&self.guard_background, &background)?;
        if failed.hidden_dim() != passed.hidden_dim()
            || failed.hidden_dim() != background.hidden_dim()
        {
            return Err(invalid("held-out headwind matrices have different widths"));
        }
        Ok(HeadwindCapture {
            provenance: self,
            failed,
            passed,
            background,
        })
    }
}

fn worlds(rows: &[HeadwindWorldRow]) -> Result<BTreeSet<&str>, V2CompilerError> {
    let ids: BTreeSet<_> = rows.iter().map(|r| r.world_id.as_str()).collect();
    if ids.is_empty() || ids.len() != rows.len() || ids.iter().any(|id| id.trim().is_empty()) {
        return Err(invalid(
            "headwind requires distinct named physical worlds in every evidence block",
        ));
    }
    Ok(ids)
}

fn validate_pair<'a>(
    failed: &'a [HeadwindWorldRow],
    passed: &[HeadwindWorldRow],
) -> Result<BTreeSet<&'a str>, V2CompilerError> {
    let ids = worlds(failed)?;
    if !failed
        .iter()
        .map(|r| &r.world_id)
        .eq(passed.iter().map(|r| &r.world_id))
    {
        return Err(invalid(
            "failed and passing headwind rows differ in world identity or ordering",
        ));
    }
    Ok(ids)
}

fn validate_rows(labels: &[HeadwindWorldRow], matrix: &StateMatrix) -> Result<(), V2CompilerError> {
    if labels.len() != matrix.nrows()
        || labels.iter().enumerate().any(|(i, label)| {
            !matrix.row(i).iter().all(|x| x.is_finite())
                || HeadwindWorldRow::measure(label.world_id.clone(), matrix.row(i)) != *label
        })
    {
        return Err(invalid(
            "headwind source row count or activation SHA-256 mismatch",
        ));
    }
    Ok(())
}

impl HeadwindCapture {
    pub(crate) fn verify_fit(
        &self,
        failed: &StateMatrix,
        passed: &StateMatrix,
        background: &StateMatrix,
        axis: &[f64],
    ) -> Result<(), V2CompilerError> {
        if self.provenance.wrong_minus_right_sha256 != HeadwindWorldRow::digest(axis) {
            return Err(invalid(
                "headwind wrong-minus-right readout SHA-256 mismatch",
            ));
        }
        if failed.hidden_dim() != self.failed.hidden_dim() {
            return Err(invalid("headwind held-out/fit layer widths differ"));
        }
        validate_rows(&self.provenance.fit_failed, failed)?;
        validate_rows(&self.provenance.fit_passed, passed)?;
        validate_rows(&self.provenance.fit_background, background)
    }

    pub(crate) fn digest(&self) -> Result<String, V2CompilerError> {
        let bytes = serde_json::to_vec(&self.provenance).map_err(|e| invalid(e.to_string()))?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }
}
