//! Compute the paired residual contrast with equal weight for each fit world.
use super::*;
use crate::lowering::ArchivedStagePass;
use sha2::{Digest, Sha256};

pub(super) type Observation<'a> = (&'a CaptureHistory, &'a [f64]);

#[derive(Debug)]
pub(super) struct Measurement {
    pub axis: Vec<f64>,
    fit_mean: Vec<f64>,
    fit_norm: f64,
    // [registered positive ordinal, registered negative ordinal, fit=0/guard=1, signed projection]
    projections: Vec<Vec<f64>>,
    sources: [u8; 32],
}

pub(super) fn validate_pairs(pairs: &BTreeSet<[usize; 2]>, tapes: &[CaptureHistory]) -> Result<()> {
    let mut worlds = BTreeMap::new();
    let mut prefixes = BTreeMap::new();
    for &[p, n] in pairs {
        let (p, n) = (
            tapes.get(p).context("unknown positive sensor tape")?,
            tapes.get(n).context("unknown negative sensor tape")?,
        );
        ensure!(
            p.role == EvidenceRole::Positive && n.role == EvidenceRole::Negative,
            "semantic pair has reversed or unsigned arms"
        );
        ensure!(
            !p.world_id.is_empty()
                && !p.pack.is_empty()
                && p.world_id == n.world_id
                && p.pack == n.pack
                && p.fold == n.fold,
            "semantic pair crosses a physical world, pack or fold"
        );
        ensure!(
            worlds
                .insert(&p.world_id, (&p.pack, p.fold))
                .is_none_or(|v| v == (&p.pack, p.fold)),
            "sensor world reused across packs or folds"
        );
        // Registration comes from stock and pairs must be actual distinct trajectories.
        for h in [p, n] {
            h.verify_effective_banks(&BTreeSet::new())?;
            ensure!(
                prefixes
                    .insert((&h.spans, &h.intervention), (h.fold, h.role))
                    .is_none_or(|v| v == (h.fold, h.role)),
                "sensor prefix relabeled across a role or fold"
            );
        }
    }
    Ok(())
}

pub(super) fn measure(
    pairs: &BTreeSet<[usize; 2]>,
    tapes: &[CaptureHistory],
    observed: &[Observation<'_>],
    fixed: Option<&[f64]>,
) -> Result<Measurement> {
    validate_pairs(pairs, tapes)?;
    let width = observed.first().context("no measured sensor rows")?.1.len();
    ensure!(width > 0, "zero-width sensor residual");
    let mut worlds = BTreeMap::<&str, (Vec<f64>, usize)>::new();
    let mut deltas = Vec::new();
    let mut source = Sha256::new();
    source.update(b"portia.semantic-sensor.paired-residuals.v1\0");
    // The original registration resolves to Base on stock. The predecessor may have
    // installed real banks; compare requested phases/tokens while retaining its measured banks.
    fn request_key(h: &CaptureHistory) -> impl Ord + '_ {
        (
            &h.world_id,
            &h.pack,
            h.fold,
            h.role,
            &h.intervention,
            h.spans
                .iter()
                .map(|s| (s.requested_bank, s.token_ids.as_slice()))
                .collect::<Vec<_>>(),
        )
    }
    let mut indexed = BTreeMap::new();
    for &(actual, residual) in observed {
        ensure!(
            indexed
                .insert(request_key(actual), (actual, residual))
                .is_none(),
            "ambiguous semantic sensor predecessor history"
        );
    }
    for &[p, n] in pairs {
        let mut values = Vec::with_capacity(2);
        for id in [p, n] {
            let registered = &tapes[id];
            let &(actual, row) = indexed
                .get(&request_key(registered))
                .context("registered semantic sensor arm absent at its physical receiver")?;
            ensure!(
                row.len() == width && row.iter().all(|x| x.is_finite()),
                "invalid measured sensor row"
            );
            serde_json::to_writer(&mut source, &(id, actual))?;
            source.update((row.len() as u64).to_le_bytes());
            for value in row {
                source.update(value.to_le_bytes());
            }
            values.push(row);
        }
        let delta: Vec<_> = values[0]
            .iter()
            .zip(values[1])
            .map(|(a, b)| a - b)
            .collect();
        if tapes[p].fold == EvidenceFold::Fit {
            let (sum, count) = worlds
                .entry(&tapes[p].world_id)
                .or_insert_with(|| (vec![0.; width], 0));
            for (acc, x) in sum.iter_mut().zip(&delta) {
                *acc += x;
            }
            *count += 1;
        }
        deltas.push(([p, n], delta));
    }
    ensure!(!worlds.is_empty(), "semantic sensor lacks fit world pairs");
    let mut fit_mean = vec![0.; width];
    for (sum, count) in worlds.values() {
        for (acc, v) in fit_mean.iter_mut().zip(sum) {
            *acc += v / (*count as f64);
        }
    }
    for x in &mut fit_mean {
        *x /= worlds.len() as f64;
    }
    let fit_norm = crate::numerics::dot_f64(&fit_mean, &fit_mean).sqrt();
    ensure!(
        fit_norm.is_finite() && (fixed.is_some() || fit_norm > 0.),
        "degenerate fit-world sensor contrast"
    );
    let axis = fixed.map_or_else(
        || fit_mean.iter().map(|x| x / fit_norm).collect(),
        <[f64]>::to_vec,
    );
    ensure!(
        axis.len() == width && axis.iter().all(|v| v.is_finite()),
        "incorrect frozen sensor direction"
    );
    let mut guard = false;
    let mut projections = Vec::new();
    for ([p, n], delta) in deltas {
        let y = crate::numerics::dot_f64(&axis, &delta);
        let hold = tapes[p].fold == EvidenceFold::Guard;
        ensure!(
            y.is_finite() && (!hold || y > 0.),
            "sensor reverses or vanishes on guard world {}",
            tapes[p].world_id
        );
        guard |= hold;
        projections.push(vec![p as f64, n as f64, f64::from(hold), y]);
    }
    ensure!(guard, "semantic sensor lacks independent guard pairs");
    Ok(Measurement {
        axis,
        fit_mean,
        fit_norm,
        projections,
        sources: source.finalize().into(),
    })
}

impl Measurement {
    /// These tensors live in the numerical request's hash-bound supplemental sidecar.
    pub(super) fn record(
        &self,
        w: &AllocatedWireLeaf,
        arm: &ArchivedStagePass,
        out: &mut crate::ir::lowered_plan::SidecarRowMatrices,
    ) -> Result<()> {
        let mut digest = Sha256::new();
        digest.update(b"portia.semantic-sensor.predecessor.v1\0");
        serde_json::to_writer(
            &mut digest,
            &(
                &w.label,
                w.coalesce_group_id,
                w.host_mlp_layer,
                "residual_after_attention",
                &arm.executable_sha256,
                &arm.sidecar.raw_safetensors_sha256,
                self.sources,
            ),
        )?;
        let hash = digest.finalize().into_iter().map(f64::from).collect();
        for (name, values) in [
            ("fit_mean", vec![self.fit_mean.clone()]),
            ("fit_norm", vec![vec![self.fit_norm]]),
            ("pairs", self.projections.clone()),
            ("source_sha256", vec![hash]),
        ] {
            ensure!(
                out.insert(format!("fit.{}.sensor.{name}", w.label), values)
                    .is_none(),
                "duplicate semantic sensor witness"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
