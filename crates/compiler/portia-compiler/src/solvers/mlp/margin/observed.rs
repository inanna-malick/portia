//! Fit a local homogeneous decision readout against observed final logits at a
//! registered pivot. Each independent fit world has the same total weight.
use super::{MarginAssistCapture, MarginFitScale};
use crate::cartridge_compile::gpu_fit::{EvidenceFold, EvidenceRole};
use crate::lowering::{CaptureHistory, RuleCaptureData};
use crate::numerics::{dot_f64, StateMatrix};
use crate::V2CompilerError;
use faer::Mat;
use portia_arch::wire::RailConsumerWitness;
use std::collections::BTreeMap;

fn invalid(reason: &str) -> V2CompilerError {
    V2CompilerError::InvalidConfig {
        context: "observed native margin",
        reason: reason.into(),
    }
}

impl MarginAssistCapture {
    pub(crate) fn same_measured_readouts(&self, other: &Self) -> bool {
        let same = |a: &[f64], b: &[f64]| {
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|(a, b)| (a - b).abs() <= 1e-11 * (1. + a.abs()))
        };
        self.homogeneous_rail == other.homogeneous_rail
            && match (&self.fit_scale, &other.fit_scale) {
                (Some(a), Some(b)) => same(
                    &[a.reference_floor, a.mean_pivot_radius],
                    &[b.reference_floor, b.mean_pivot_radius],
                ),
                (None, None) => true,
                _ => false,
            }
            && self.target_margin == other.target_margin
            && same(&[self.saturation_deficit], &[other.saturation_deficit])
            && same(&self.unit_bias_readout, &other.unit_bias_readout)
            && same(&self.commitment_readout, &other.commitment_readout)
            && same(&self.native_margin_readout, &other.native_margin_readout)
    }
}
pub(crate) struct MarginRows<'a> {
    pass: crate::lowering::StagePass,
    pub pivot: &'a StateMatrix,
    pub residuals: &'a StateMatrix,
    pub released: &'a StateMatrix,
    pub native_logits: &'a [f64],
    pub pivot_histories: &'a [CaptureHistory],
    pub released_histories: &'a [CaptureHistory],
}

impl<'a> MarginRows<'a> {
    pub fn from_capture(
        pass: crate::lowering::StagePass,
        capture: &'a RuleCaptureData,
        logits: &'a [f64],
        pivot: &'a [CaptureHistory],
        released: &'a [CaptureHistory],
    ) -> Result<Self, V2CompilerError> {
        let result = Self {
            pass,
            pivot: &capture.on_cursor_pre_mlp,
            residuals: &capture.pos_residuals,
            released: &capture.off_cursor_pre_mlp,
            native_logits: logits,
            pivot_histories: pivot,
            released_histories: released,
        };
        if result.residuals.nrows() != pivot.len()
            || result.residuals.hidden_dim() != result.pivot.hidden_dim()
            || result.pivot.nrows() != pivot.len()
            || logits.len() != pivot.len()
            || result.released.nrows() != released.len()
            || !logits.iter().all(|v| v.is_finite())
            || result.pivot.hidden_dim() != result.released.hidden_dim()
            || pivot.iter().any(|h| h.role != EvidenceRole::Positive)
            || released.iter().any(|h| h.role == EvidenceRole::Positive)
        {
            return Err(invalid(
                "pivot or release rows differ from the signed physical history",
            ));
        }
        let mut folds = BTreeMap::new();
        for h in pivot.iter().chain(released) {
            if h.world_id.is_empty()
                || h.pack.is_empty()
                || folds
                    .insert(&h.world_id, (h.fold, &h.pack))
                    .is_some_and(|old| old != (h.fold, &h.pack))
            {
                return Err(invalid(
                    "the same physical world crosses packs or fit/guard folds",
                ));
            }
        }
        Ok(result)
    }

    pub fn fit(
        &self,
        rail: &RailConsumerWitness,
        reader: Vec<f64>,
    ) -> Result<MarginAssistCapture, V2CompilerError> {
        if self.pass != crate::lowering::StagePass::Predecessors {
            return Err(invalid(
                "post-treatment logits cannot fit a native margin reader",
            ));
        }
        if reader.len() != self.pivot.hidden_dim() || !reader.iter().all(|v| v.is_finite()) {
            return Err(invalid("invalid installed pre-MLP rail reader"));
        }
        let mut native = Vec::new();
        let mut commitment = Vec::new();
        let mut losing_by_world = BTreeMap::<&str, f64>::new();
        let mut clear = false;
        let mut floor = f64::INFINITY;
        let mut radii = BTreeMap::<&str, (f64, usize)>::new();
        for (i, h) in self
            .pivot_histories
            .iter()
            .enumerate()
            .filter(|(_, h)| h.fold == EvidenceFold::Fit)
        {
            let x = self.pivot.row(i);
            let r = dot_f64(&reader, x);
            if !r.is_finite() || r <= 0. {
                return Err(invalid(
                    "native producer does not supply a positive rail at the fit pivot",
                ));
            }
            floor = floor.min(r);
            let radius = radii.entry(&h.world_id).or_default();
            radius.0 += crate::numerics::l2_norm(self.residuals.row(i));
            radius.1 += 1;
            let y = self.native_logits[i];
            native.push((h.world_id.as_str(), x, y * r));
            commitment.push((h.world_id.as_str(), x, 1. / r));
            if y < 0. {
                losing_by_world
                    .entry(&h.world_id)
                    .and_modify(|v| *v = v.max(-y))
                    .or_insert(-y);
            } else {
                clear = true;
            }
        }
        let off = self
            .released_histories
            .iter()
            .enumerate()
            .filter(|(_, h)| h.fold == EvidenceFold::Fit)
            .collect::<Vec<_>>();
        if !clear || losing_by_world.is_empty() || off.is_empty() {
            return Err(invalid("fit requires observed deficient and sufficient pivots and independent release cursors"));
        }
        for (i, h) in off {
            commitment.push((h.world_id.as_str(), self.released.row(i), 0.));
        }
        // A tie is the physical decision boundary. Saturation uses the lower
        // median of independent losing worlds’ worst fit deficits.
        let mut deficits = losing_by_world.into_values().collect::<Vec<_>>();
        deficits.sort_by(f64::total_cmp);
        let envelope = MarginAssistCapture {
            native_margin_readout: solve(&native)?,
            commitment_readout: solve(&commitment)?,
            unit_bias_readout: reader,
            fit_scale: Some(MarginFitScale {
                reference_floor: floor,
                mean_pivot_radius: radii.values().map(|(r, n)| r / (*n as f64)).sum::<f64>()
                    / (radii.len() as f64),
            }),
            homogeneous_rail: Some(Box::new(rail.clone())),
            target_margin: 0.,
            saturation_deficit: deficits[(deficits.len() - 1) / 2],
        };
        self.verify(&envelope)?;
        Ok(envelope)
    }

    pub fn verify(&self, env: &MarginAssistCapture) -> Result<(), V2CompilerError> {
        let d = self.pivot.hidden_dim();
        if env.homogeneous_rail.is_none()
            || env.target_margin != 0.
            || !env.saturation_deficit.is_finite()
            || env.saturation_deficit <= 0.
            || [
                &env.unit_bias_readout,
                &env.native_margin_readout,
                &env.commitment_readout,
            ]
            .iter()
            .any(|v| v.len() != d || !v.iter().all(|x| x.is_finite()))
        {
            return Err(invalid("malformed physically fitted margin readouts"));
        }
        for (i, &observed) in self.native_logits.iter().enumerate() {
            let x = self.pivot.row(i);
            let rail = dot_f64(&env.unit_bias_readout, x);
            let predicted = dot_f64(&env.native_margin_readout, x) / rail;
            let commitment = dot_f64(&env.commitment_readout, x) * rail;
            if !rail.is_finite()
                || rail <= 0.
                || !predicted.is_finite()
                || !commitment.is_finite()
                || (commitment - 1.).abs() > 0.02
                || self.pass == crate::lowering::StagePass::Predecessors
                    && ((predicted - observed).abs() > 0.02 * env.saturation_deficit
                        || observed != 0. && predicted.signum() != observed.signum())
            {
                return Err(invalid("fit or guard pivot fails its actual signed logit margin, homogeneous reference or commitment"));
            }
        }
        for i in 0..self.released.nrows() {
            let x = self.released.row(i);
            let r = dot_f64(&env.unit_bias_readout, x);
            let c = dot_f64(&env.commitment_readout, x);
            if !r.is_finite() || r <= 0. || !c.is_finite() || (r * c).abs() > 0.02 {
                return Err(invalid("commitment remains active or the installed rail is absent on a released cursor"));
            }
        }
        Ok(())
    }
}

// Moore-Penrose solution in the observed row span. Row weights prevent
// additional branches of one root from displacing another physical world.
fn solve(rows: &[(&str, &[f64], f64)]) -> Result<Vec<f64>, V2CompilerError> {
    let d = rows
        .first()
        .ok_or_else(|| invalid("empty fitted design"))?
        .1
        .len();
    let mut counts = BTreeMap::<&str, usize>::new();
    for (world, _, _) in rows {
        *counts.entry(world).or_default() += 1;
    }
    let weights = rows
        .iter()
        .map(|(world, _, _)| 1. / (counts[world] as f64).sqrt())
        .collect::<Vec<_>>();
    let matrix = Mat::from_fn(rows.len(), d, |i, j| weights[i] * rows[i].1[j]);
    let svd = matrix
        .thin_svd()
        .map_err(|_| invalid("native margin SVD did not converge"))?;
    let s = svd.S().column_vector();
    let rank = rows.len().min(d);
    let cutoff = s[0] * f64::EPSILON * (rows.len().max(d) as f64);
    let mut result = vec![0.; d];
    for k in 0..rank {
        if s[k] <= cutoff {
            continue;
        }
        let gain = rows
            .iter()
            .enumerate()
            .map(|(i, (_, _, y))| svd.U()[(i, k)] * weights[i] * y)
            .sum::<f64>()
            / s[k];
        for (i, v) in result.iter_mut().enumerate() {
            *v += gain * svd.V()[(i, k)];
        }
    }
    Ok(result)
}
