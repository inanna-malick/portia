//! Join leaf-local sidecar rows to the measured before/after cursor and its physical fold.
use super::spec::{
    bind_sidecar_if_present, CategoryCompileOptions, CategoryV2CompileInputSpec, GateRowSource,
};
use crate::cartridge_compile::gpu_fit::{EvidenceFold, EvidenceRole};
use crate::discovery::sibling_cov::SiblingObservationSplit;
use crate::ir::lowered_plan::SidecarRowMatrices;
use anyhow::{ensure, Context, Result};
use portia_core::relay::protocol::LayerHookPoint;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

impl CategoryV2CompileInputSpec {
    pub fn validate_scoped_siblings(&self, input: &Path) -> Result<()> {
        if !self.options.has_scoped_rows() {
            return Ok(());
        }
        let capture = bind_sidecar_if_present(input, &self.options, self.plan.lowered())?;
        self.options
            .validate_scoped_rows(capture.as_ref().map(|c| &c.matrices))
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
            let GateRowSource::ScopedSidecar { sibling_rows } = &ob.gate_rows else {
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
