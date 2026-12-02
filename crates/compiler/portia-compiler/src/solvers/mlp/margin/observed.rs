//! Fit a local homogeneous decision readout against observed final logits at a
//! registered pivot. Each independent fit world has the same total weight.
use super::{MarginAssistCapture, MarginFitScale, MarginReadoutSpectrum};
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
        let same_spectrum =
            |a: &Option<MarginReadoutSpectrum>, b: &Option<MarginReadoutSpectrum>| match (a, b) {
                (Some(a), Some(b)) => {
                    a.retained_rank == b.retained_rank
                        && same(&a.singular_values, &b.singular_values)
                        && same(&[a.cutoff, a.reader_norm], &[b.cutoff, b.reader_norm])
                }
                _ => false,
            };
        self.homogeneous_rail == other.homogeneous_rail
            && match (&self.fit_scale, &other.fit_scale) {
                (Some(a), Some(b)) => {
                    same(
                        &[a.reference_floor, a.mean_pivot_radius],
                        &[b.reference_floor, b.mean_pivot_radius],
                    ) && ((same_spectrum(&a.native_spectrum, &b.native_spectrum)
                        && same_spectrum(&a.commitment_spectrum, &b.commitment_spectrum))
                        || (other.target_margin == 0.
                            && b.native_spectrum.is_none()
                            && b.commitment_spectrum.is_none()))
                }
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
    target_margin: f64,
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
        target_margin: f64,
    ) -> Result<Self, V2CompilerError> {
        let result = Self {
            pass,
            target_margin,
            pivot: &capture.on_cursor_pre_mlp,
            residuals: &capture.pos_residuals,
            released: &capture.off_cursor_pre_mlp,
            native_logits: logits,
            pivot_histories: pivot,
            released_histories: released,
        };
        if !target_margin.is_finite() || target_margin < 0. {
            return Err(invalid(
                "native logit margin floor must be finite and nonnegative",
            ));
        }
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
            let measured_radius = crate::numerics::l2_norm(self.residuals.row(i));
            if !measured_radius.is_finite() || measured_radius <= 0. {
                return Err(invalid("fit pivot has no finite positive residual radius"));
            }
            radius.0 += measured_radius;
            radius.1 += 1;
            let y = self.native_logits[i];
            native.push((h.world_id.as_str(), x, y * r));
            commitment.push((h.world_id.as_str(), x, 1. / r));
            let deficit = self.target_margin - y;
            if deficit > 0. {
                losing_by_world
                    .entry(&h.world_id)
                    .and_modify(|v| *v = v.max(deficit))
                    .or_insert(deficit);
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
        // Saturation uses the lower median of the worst registered-floor
        // deficit in each independently sampled deficient fit world.
        let mut deficits = losing_by_world.into_values().collect::<Vec<_>>();
        deficits.sort_by(f64::total_cmp);
        let (native_margin_readout, native_spectrum) = solve(&native)?;
        let (commitment_readout, commitment_spectrum) = solve(&commitment)?;
        let envelope = MarginAssistCapture {
            native_margin_readout,
            commitment_readout,
            unit_bias_readout: reader,
            fit_scale: Some(MarginFitScale {
                reference_floor: floor,
                native_spectrum: Some(native_spectrum),
                commitment_spectrum: Some(commitment_spectrum),
                mean_pivot_radius: radii.values().map(|(r, n)| r / (*n as f64)).sum::<f64>()
                    / (radii.len() as f64),
            }),
            homogeneous_rail: Some(Box::new(rail.clone())),
            target_margin: self.target_margin,
            saturation_deficit: deficits[(deficits.len() - 1) / 2],
        };
        self.verify(&envelope)?;
        Ok(envelope)
    }

    pub fn verify(&self, env: &MarginAssistCapture) -> Result<(), V2CompilerError> {
        let d = self.pivot.hidden_dim();
        if env.homogeneous_rail.is_none()
            || env.target_margin != self.target_margin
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
                        || observed != 0. && predicted.signum() != observed.signum()
                        || observed != self.target_margin
                            && (predicted < self.target_margin) != (observed < self.target_margin))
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

// World-weighted truncated SVD. The fit rows set the spectral scale; BF16
// unit roundoff (half an ULP at one) sets the relative precision of the
// deployed operands. Guard rows never choose which directions survive.
fn solve(
    rows: &[(&str, &[f64], f64)],
) -> Result<(Vec<f64>, MarginReadoutSpectrum), V2CompilerError> {
    let d = rows
        .first()
        .ok_or_else(|| invalid("empty fitted design"))?
        .1
        .len();
    if d == 0
        || rows
            .iter()
            .any(|(_, x, y)| x.len() != d || !y.is_finite() || x.iter().any(|v| !v.is_finite()))
    {
        return Err(invalid("nonfinite or unaligned native margin design"));
    }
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
    let singular_values = (0..rows.len().min(d)).map(|k| s[k]).collect::<Vec<_>>();
    if singular_values.iter().any(|x| !x.is_finite()) || s[0] <= 0. {
        return Err(invalid("empty or nonfinite native margin spectrum"));
    }
    let cutoff = s[0] * (1. / 256.);
    let retained_rank = singular_values.iter().take_while(|&&v| v > cutoff).count();
    let mut result = vec![0.; d];
    for k in 0..retained_rank {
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
    let reader_norm = crate::numerics::l2_norm(&result);
    if !reader_norm.is_finite() {
        return Err(invalid("nonfinite fitted native margin reader"));
    }
    Ok((
        result,
        MarginReadoutSpectrum {
            singular_values,
            cutoff,
            retained_rank,
            reader_norm,
        },
    ))
}

#[test]
fn fit_spectrum_discards_sub_bf16_directions() {
    let tiny = 1e-10;
    let observations = [
        ("fit-a", 1., 0., tiny, 3.),
        ("fit-b", 1., 0., -tiny, 1.),
        ("fit-c", 0., 1., tiny, -2.),
        ("fit-d", 0., 1., -tiny, -4.),
        ("fit-e", 1., 1., 0., -1.),
        ("fit-f", 1., 1., 0., -1.),
    ];
    let design = observations.map(|(world, first, second, weak, logit)| {
        let mut row = vec![0.; 2048];
        row[0] = first;
        row[1023] = second;
        row[2047] = weak;
        (world, row, logit)
    });
    let rows = design.each_ref().map(|(world, x, logit)| (*world, x.as_slice(), *logit));
    let (reader, spectrum) = solve(&rows).unwrap();
    assert_eq!(spectrum.singular_values.len(), 6);
    assert_eq!(spectrum.retained_rank, 2);
    assert!(spectrum.singular_values[1] > spectrum.cutoff);
    let weak = spectrum.singular_values[2];
    assert!(weak > 0. && weak < 1e-8 && weak < spectrum.cutoff);
    assert!((reader[0] - 2.).abs() < 1e-10 && (reader[1023] + 3.).abs() < 1e-10);
    assert!(reader[2047].abs() < 1e-10);
    assert!((spectrum.reader_norm - 13_f64.sqrt()).abs() < 1e-10);
    // The first pair has opposite deviations along the discarded direction.
    assert!((dot_f64(&reader, rows[0].1) - rows[0].2).abs() > 0.9);
}
