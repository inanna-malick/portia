//! Join leaf-local sidecar rows to the measured before/after cursor and its physical fold.
use super::spec::{
    bind_sidecar_if_present, CategoryCompileOptions, CategoryV2CompileInputSpec, CorrectionTarget,
    GateRowSource, ResidualContrastSite, ScopedReadout,
};
use crate::cartridge_compile::gpu_fit::{EvidenceFold, EvidenceRole, EvidenceRow};
use crate::discovery::sibling_cov::SiblingObservationSplit;
use crate::ir::lowered_plan::SidecarRowMatrices;
use anyhow::{ensure, Context, Result};
use portia_core::relay::protocol::LayerHookPoint;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

impl ScopedReadout {
    /// Equal physical-root mass prevents a root with many sampled siblings dominating the target.
    pub fn measure(
        &self,
        positive: &[Vec<f64>],
        negative: &[Vec<f64>],
        rows: &[EvidenceRow],
    ) -> Result<Vec<f64>> {
        let width = positive.first().context("empty residual readout")?.len();
        ensure!(
            width > 0
                && positive.len() == negative.len()
                && positive
                    .iter()
                    .chain(negative)
                    .all(|row| row.len() == width && row.iter().all(|x| x.is_finite())),
            "invalid paired residual readout geometry"
        );
        let fit = rows
            .iter()
            .filter(|r| r.fold == EvidenceFold::Fit && r.role == EvidenceRole::Positive);
        let mut counts = BTreeMap::new();
        for r in fit.clone() {
            *counts.entry(&r.world_id).or_insert(0usize) += 1;
        }
        let mut target = vec![0.0; width];
        let orientation = match self.towards {
            CorrectionTarget::GateOn => 1.0,
            CorrectionTarget::GateOff => -1.0,
        };
        for r in fit {
            let pos = positive
                .get(r.row)
                .context("fit readout row out of bounds")?;
            let neg = &negative[r.row];
            let weight = orientation / counts[&r.world_id] as f64;
            for (d, (on, off)) in target.iter_mut().zip(pos.iter().zip(neg)) {
                *d += weight * (on - off);
            }
        }
        let norm = target.iter().map(|x| x * x).sum::<f64>().sqrt();
        ensure!(
            norm.is_finite() && norm > 1e-12,
            "degenerate readout from measured {:?} fit contrasts",
            self.site
        );
        for d in &mut target {
            *d /= norm;
        }
        Ok(target)
    }
}

/// Witness issued after matching the signed fit rows, physical sibling cursors, and plan readout.
#[derive(Debug, Default, Clone)]
pub struct VerifiedScopedGates {
    raw_sha256: Option<String>,
    stages: BTreeMap<String, VerifiedStageGate>,
}

#[derive(Debug, Clone)]
struct VerifiedStageGate {
    layer: usize,
    target: Vec<f64>,
    sibling_labels: BTreeMap<(EvidenceRole, usize), EvidenceRow>,
}

impl VerifiedScopedGates {
    pub(crate) fn matches(
        &self,
        stage: &str,
        layer: usize,
        raw_sha256: &str,
        organ: &crate::ir::Organ,
    ) -> bool {
        self.raw_sha256.as_deref() == Some(raw_sha256) && self.stages.get(stage).is_some_and(|gate|
            gate.layer == layer && matches!(organ, crate::ir::Organ::ResidualRotation { target_dir, .. } if target_dir == &gate.target))
    }

    pub(crate) fn observed_sibling(&self, stage: &str, row: &EvidenceRow) -> Result<bool> {
        let Some(measured) = self.stages.get(stage)
            .and_then(|gate| gate.sibling_labels.get(&(row.role, row.row))) else { return Ok(false) };
        ensure!(measured == row, "{stage}: evidence label differs from the verified sibling cursor");
        Ok(true)
    }
}

impl CategoryV2CompileInputSpec {
    pub fn validate_scoped_siblings(&self, input: &Path) -> Result<VerifiedScopedGates> {
        let mut verified = VerifiedScopedGates::default();
        if !self.options.has_scoped_rows() {
            return Ok(verified);
        }
        let capture = bind_sidecar_if_present(input, &self.options, self.plan.lowered())?;
        self.options
            .validate_scoped_rows(capture.as_ref().map(|c| c.matrices.as_ref()))?;
        let physical = &self.options.fit_evidence.physical_histories;
        let binding = physical.deflation_binding()?;
        let expected = binding.as_ref().map(std::slice::from_ref);
        let recorded = capture.as_ref().and_then(|c| c.matrices.get("deflation_history_sha256")).map(Vec::as_slice);
        ensure!(recorded == expected, "deflation histories differ from the recorded activation sidecar");
        if binding.is_some() {
            crate::lowering::DeflationBasis::resolve(input, &physical.tapes)?;
        }
        let circuit = self
            .plan
            .lowered()
            .circuit
            .as_ref()
            .context("scoped readout requires an authored circuit")?;
        let leaves = circuit.leaves();
        for ob in &self.options.slot_obligations {
            if let GateRowSource::ScopedSidecar {
                readout,
                sibling_rows,
            } = &ob.gate_rows
            {
                let mut sibling_labels = BTreeMap::new();
                if readout.site == ResidualContrastSite::PostMlpResidual {
                    let indices: BTreeSet<_> = sibling_rows.values().copied().collect();
                    let rows = &self.options.fit_evidence.stages[&ob.obligation_id];
                    for r in rows {
                        if r.role != EvidenceRole::Background && indices.contains(&r.row) {
                            sibling_labels.insert((r.role, r.row), r.clone());
                        }
                    }
                }
                verified.stages.insert(
                    ob.obligation_id.clone(),
                    VerifiedStageGate {
                        layer: ob.layer_idx,
                        target: ob.target_readout_vector.clone(),
                        sibling_labels,
                    },
                );
                let leaf = leaves
                    .iter()
                    .find(|w| w.leaf_name() == Some(&ob.obligation_id))
                    .context("scoped readout has no authored leaf")?;
                ensure!(
                    matches!(leaf.organ(), crate::ir::Organ::ResidualRotation { target_dir, .. }
                    if target_dir == &ob.target_readout_vector),
                    "authored target differs from the measured scoped readout"
                );
            }
        }
        verified.raw_sha256 = capture.map(|c| c.receipt.raw_safetensors_sha256);
        Ok(verified)
    }
}

impl CategoryCompileOptions {
    fn has_scoped_rows(&self) -> bool {
        !self.fit_evidence.paired_midpoints.is_empty()
            || self
                .slot_obligations
                .iter()
                .any(|o| matches!(o.gate_rows, GateRowSource::ScopedSidecar { .. }))
    }

    pub(super) fn validate_scoped_rows(&self, matrices: Option<&SidecarRowMatrices>) -> Result<()> {
        if !self.has_scoped_rows() {
            return Ok(());
        }
        let matrices = matrices.context("scoped gate rows require a bound activation sidecar")?;
        let observations: BTreeMap<_, _> =
            self.sibling_pairs.iter().map(|p| (&p.pair_id, p)).collect();
        ensure!(
            observations.len() == self.sibling_pairs.len(),
            "duplicate scoped sibling observation ID"
        );
        let mut scoped = BTreeSet::new();
        for ob in &self.slot_obligations {
            let GateRowSource::ScopedSidecar {
                sibling_rows,
                readout,
            } = &ob.gate_rows
            else {
                continue;
            };
            let key = &ob.obligation_id;
            ensure!(scoped.insert(key), "duplicate scoped obligation {key}");
            let matrix = |name| matrices.get(&format!("{key}.{name}"));
            let on = matrix("positive_activations").context("missing scoped positive gate")?;
            let off = matrix("negative_activations").context("missing scoped negative gate")?;
            let rows = self
                .fit_evidence
                .stages
                .get(key)
                .context("missing scoped fold labels")?;
            let labels: BTreeMap<_, _> = rows.iter().map(|r| ((r.role, r.row), r)).collect();
            ensure!(
                labels.len() == rows.len() && !on.is_empty() && on.len() == off.len(),
                "{key}: unpaired or duplicate gate evidence"
            );
            for row in 0..on.len() {
                let pos = labels
                    .get(&(EvidenceRole::Positive, row))
                    .context("missing positive gate label")?;
                let neg = labels
                    .get(&(EvidenceRole::Negative, row))
                    .context("missing negative gate label")?;
                ensure!(
                    (pos.fold, &pos.world_id, &pos.pack) == (neg.fold, &neg.world_id, &neg.pack),
                    "{key}: gate row crosses worlds or folds"
                );
            }
            ensure!(
                labels
                    .values()
                    .all(|r| r.role == EvidenceRole::Background || r.row < on.len()),
                "{key}: gate label out of bounds"
            );
            let (positive, negative) = match readout.site {
                ResidualContrastSite::PreMlpResidual => {
                    ("positive_residuals", "negative_residuals")
                }
                ResidualContrastSite::PostMlpResidual => {
                    ("positive_post_mlp_residuals", "negative_post_mlp_residuals")
                }
            };
            let positive = matrix(positive).context("missing positive readout witness")?;
            let negative = matrix(negative).context("missing negative readout witness")?;
            ensure!(
                positive.len() == on.len(),
                "{key}: readout row count differs from gate"
            );
            let direction = readout.measure(positive, negative, rows)?;
            ensure!(
                direction.len() == ob.target_readout_vector.len()
                    && direction
                        .iter()
                        .zip(&ob.target_readout_vector)
                        .all(|(a, b)| (a - b).abs() <= 1e-10),
                "{key}: signed readout differs from the paired fit-only residual contrast"
            );
            let means = self
                .fit_evidence
                .paired_midpoints
                .get(key)
                .map(Vec::as_slice)
                .unwrap_or_default();
            let posts: BTreeMap<_, _> = means
                .iter()
                .enumerate()
                .map(|(i, p)| (&p.pair_id, (i, p)))
                .collect();
            ensure!(
                means.len() == posts.len() && posts.keys().all(|id| sibling_rows.contains_key(*id)),
                "{key}: invalid scoped sibling IDs for suffix means"
            );
            let pos_mean = matrix("post_positive_means");
            let neg_mean = matrix("post_negative_means");
            let post_count = (!means.is_empty()).then_some(means.len());
            ensure!(
                pos_mean.map(Vec::len) == post_count && neg_mean.map(Vec::len) == post_count,
                "{key}: unmatched post-divergence observations"
            );
            let mut used = BTreeSet::new();
            for (id, &index) in sibling_rows {
                let pair = observations.get(id).context("invalid scoped sibling IDs")?;
                ensure!(
                    used.insert(index)
                        && index < on.len()
                        && pair.layer_idx == Some(ob.layer_idx)
                        && pair.hook_point == Some(LayerHookPoint::PreMlpNormalized),
                    "{key}: sibling cursor has wrong site or row"
                );
                let label = labels[&(EvidenceRole::Positive, index)];
                let fold = match pair.split() {
                    SiblingObservationSplit::CalibrationFit => EvidenceFold::Fit,
                    SiblingObservationSplit::DevGuard => EvidenceFold::Guard,
                };
                ensure!(
                    label.fold == fold && pair.pre_rows() == (Some(&on[index]), Some(&off[index])),
                    "{key}: sibling before-decision rows disagree with bound gate"
                );
                match (posts.get(id), &pair.post_means) {
                    (Some((i, w)), Some(p)) => {
                        ensure!(fold == EvidenceFold::Fit && w.gate_row == index && w.world_id == label.world_id &&
                            pos_mean.and_then(|rows| rows.get(*i)) == Some(&p.positive) && neg_mean.and_then(|rows| rows.get(*i)) == Some(&p.negative),
                            "{key}: sibling suffix differs from its physical fit root or captured post-divergence means");
                    }
                    (None, None) => {}
                    _ => anyhow::bail!("{key}: sibling post-divergence capture is incomplete"),
                }
            }
        }
        ensure!(
            self.fit_evidence
                .paired_midpoints
                .keys()
                .all(|key| scoped.contains(key)),
            "sibling curvature has no scoped gate obligation"
        );
        Ok(())
    }
}
