//! Replay central differences on the fitted and held-out probe sets. The source
//! basis and the measured destination image become the two bf16 receiver targets.
use super::{operands::Array, FitKernel, FitReceiver, FitStage, PlannedKernel};
use crate::cartridge_compile::PipeSlotObligationSpec;
use anyhow::{ensure, Context, Result};
use faer::Mat;
use safetensors::{Dtype, SafeTensors};
use std::collections::{BTreeMap, BTreeSet};

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt()
}
fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

struct Fold {
    transported: Vec<Vec<f64>>,
    min_gain: f64,
    max_error: f64,
}
struct Stencil<'a, 's> {
    stage: &'a FitStage,
    archive: &'a SafeTensors<'s>,
    basis: &'a [Vec<f64>],
    width: usize,
    channels: usize,
    rank: usize,
    eps: f64,
}
impl Stencil<'_, '_> {
    fn read(&self, key: &str) -> Result<Array> {
        Array::read(
            self.archive.tensor(
                self.stage
                    .outputs
                    .get(key)
                    .with_context(|| format!("undeclared S1 output {key}"))?,
            )?,
        )
    }
    fn replay(&self, guard: bool, count: usize) -> Result<Fold> {
        let prefix = if guard { "guard_" } else { "" };
        let tensor = |role: &str| self.read(&format!("{prefix}{role}"));
        let probe = tensor("probe_basis")?;
        let plus = tensor("plus_means")?;
        let minus = tensor("minus_means")?;
        let scales = tensor("source_norms")?;
        ensure!(
            probe.shape.len() == 2
                && probe.shape[0] == self.width
                && plus.shape == probe.shape
                && minus.shape == probe.shape,
            "S1 finite-difference endpoints must match the source probe matrix"
        );
        let r = probe.shape[1];
        ensure!(
            r >= self.channels && r <= self.rank.min(self.width) && (!guard || r == self.channels),
            "S1 search basis has invalid rank"
        );
        ensure!(
            count > 0
                && scales.shape == [count]
                && scales.dtype == Dtype::F64
                && scales.values.iter().all(|x| *x >= 0.),
            "S1 source scales differ from the physical probe fold"
        );
        let mut scales = scales.values;
        scales.sort_by(f64::total_cmp);
        let eps = self.eps * scales[(scales.len() - 1) / 2].max(1.);
        ensure!(
            eps.is_finite() && eps > 0.,
            "invalid S1 central-difference scale"
        );
        let cols = (0..r)
            .map(|j| probe.column(j))
            .collect::<Result<Vec<_>>>()?;
        let mut jac = Mat::<f64>::zeros(self.width, r);
        for (j, x) in cols.iter().enumerate() {
            for (k, y) in cols[..=j].iter().enumerate() {
                ensure!(
                    (dot(x, y) - f64::from(j == k)).abs() <= 1e-5,
                    "S1 injection directions are not orthonormal"
                );
            }
            if guard {
                ensure!(
                    distance(x, &self.basis[j]) <= 1e-5,
                    "S1 held-out probe did not use the fit-selected direction"
                );
            }
            let pos = plus.column(j)?;
            let neg = minus.column(j)?;
            for h in 0..self.width {
                let slope = (pos[h] - neg[h]) / (2. * eps);
                ensure!(slope.is_finite(), "nonfinite S1 central difference");
                jac[(h, j)] = slope;
            }
        }
        let gains = tensor(if guard { "gains" } else { "singular_gains" })?;
        let carried = self.read(if guard {
            "guard_transport"
        } else {
            "transported"
        })?;
        ensure!(
            gains.shape == [self.channels]
                && matches!(gains.dtype, Dtype::F32 | Dtype::F64)
                && carried.shape == [self.width, self.channels],
            "S1 gain or transported channel shape mismatch"
        );
        let svd = jac
            .thin_svd()
            .map_err(|e| anyhow::anyhow!("S1 finite-difference SVD failed: {e:?}"))?;
        let spectrum = svd.S().column_vector();
        let mut transported = Vec::new();
        let mut max_error = 0.0_f64;
        for (c, b) in self.basis.iter().enumerate() {
            let gain = spectrum[c];
            ensure!(
                gain > 1e-8 && gains.values[c] > 0. && (gain - gains.values[c]).abs() <= 1e-5 * gain,
                "S1 gain disagrees with signed physical perturbations"
            );
            let weights = cols.iter().map(|q| dot(q, b)).collect::<Vec<_>>();
            let lifted = (0..self.width)
                .map(|h| cols.iter().zip(&weights).map(|(q, w)| q[h] * w).sum())
                .collect::<Vec<_>>();
            ensure!(
                distance(b, &lifted) <= 1e-5,
                "S1 carrier outside the actual source probe span"
            );
            let predicted = (0..self.width)
                .map(|h| (0..r).map(|j| jac[(h, j)] * weights[j]).sum())
                .collect::<Vec<_>>();
            let observed = carried.column(c)?;
            let err = distance(&predicted, &observed);
            ensure!(
                err <= 1e-5 * norm(&predicted).max(1.),
                "S1 transported vector disagrees with central-difference replay"
            );
            max_error = max_error.max(err);
            transported.push(predicted);
        }
        // Every selected carrier must span a leading right-singular subspace (ties may rotate).
        let image = Mat::<f64>::from_fn(self.width, self.channels, |h, c| transported[c][h]);
        let svd_image = image
            .thin_svd()
            .map_err(|e| anyhow::anyhow!("S1 selected image SVD failed: {e:?}"))?;
        for c in 0..self.channels {
            ensure!(
                (svd_image.S().column_vector()[c] - spectrum[c]).abs()
                    <= 1e-5 * spectrum[c].max(1.),
                "S1 receiver uses an unselected or rank-deficient carrier"
            );
        }
        Ok(Fold {
            transported,
            min_gain: spectrum[self.channels - 1],
            max_error,
        })
    }
}

pub(in crate::cartridge_compile::gpu_fit) fn verify(
    op: &PlannedKernel,
    stage: &FitStage,
    inputs: &BTreeMap<String, Array>,
    archive: &SafeTensors<'_>,
    obligations: &mut BTreeMap<String, PipeSlotObligationSpec>,
    partial:bool,
) -> Result<BTreeMap<String, f64>> {
    let FitKernel::LaminarTransport {
        channels,
        probe_rank,
        fd_eps,
        ..
    } = stage.kernel
    else {
        anyhow::bail!("wrong S1 kernel")
    };
    let measured = |role: &str| {
        inputs
            .get(&stage.inputs[role])
            .with_context(|| format!("missing S1 {role}"))
    };
    let ids = measured("probe_ids")?.integers()?;
    let offsets = measured("probe_offsets")?.integers()?;
    ensure!(
        offsets.first() == Some(&0)
            && offsets.last() == Some(&(ids.len() as i64))
            && offsets.windows(2).all(|w| w[0] < w[1])
            && ids.iter().all(|&i| u32::try_from(i).is_ok()),
        "invalid physical S1 token sequences"
    );
    let mut used = BTreeSet::new();
    for &i in stage
        .selectors
        .fit_positive
        .iter()
        .chain(&stage.selectors.guard_positive)
    {
        ensure!(
            i < offsets.len() - 1
                && used.insert(&ids[offsets[i] as usize..offsets[i + 1] as usize]),
            "S1 selected duplicate or missing physical token cursor"
        );
    }
    let basis = Array::read(archive.tensor(&stage.outputs["basis"])?)?;
    ensure!(
        basis.shape.len() == 2 && basis.shape[1] == channels && channels > 0,
        "S1 source basis has incorrect channel count"
    );
    let width = basis.shape[0];
    ensure!(width >= channels && width > 0, "invalid S1 hidden width");
    let basis = (0..channels)
        .map(|c| basis.column(c))
        .collect::<Result<Vec<_>>>()?;
    let forbidden = measured("forbidden")?;
    ensure!(
        forbidden.shape.len() == 2 && forbidden.shape[1] == width,
        "S1 forbidden readouts have wrong width"
    );
    let rows = forbidden.matrix()?;
    let mut leakage = 0.;
    for (c, b) in basis.iter().enumerate() {
        for (j, other) in basis[..=c].iter().enumerate() {
            ensure!(
                (dot(b, other) - f64::from(c == j)).abs() <= 1e-5,
                "S1 non-orthonormal dark basis"
            );
        }
        leakage += rows.iter().map(|row| dot(row, b).powi(2)).sum::<f64>();
    }
    ensure!(
        leakage.sqrt() <= 1e-5,
        "S1 source carrier leaks into a forbidden readout"
    );
    let stencil = Stencil {
        stage,
        archive,
        basis: &basis,
        width,
        channels,
        rank: probe_rank,
        eps: fd_eps,
    };
    let fit = stencil.replay(false, stage.selectors.fit_positive.len())?;
    let mut metrics = BTreeMap::from([
        ("fit_min_gain".into(), fit.min_gain),
        ("fit_replay_error".into(), fit.max_error),
        ("forbidden_leak".into(), leakage.sqrt()),
    ]);
    if !stage.selectors.guard_positive.is_empty() {
        let holdout = stencil.replay(true, stage.selectors.guard_positive.len())?;
        let mut least = f64::INFINITY;
        let mut worst = 0.0_f64;
        for (a, b) in fit.transported.iter().zip(&holdout.transported) {
            let cosine = dot(a, b) / (norm(a) * norm(b));
            ensure!(
                cosine.is_finite() && cosine > 0.,
                "S1 independently observed guard transmission loses its signed fitted direction"
            );
            least = least.min(cosine);
            worst = worst.max(distance(a, b));
        }
        metrics.extend([
            ("guard_min_gain".into(), holdout.min_gain),
            ("guard_min_cosine".into(), least),
            ("guard_max_prediction_error_l2".into(), worst),
            ("guard_replay_error".into(), holdout.max_error),
        ]);
    }
    for receiver in &op.receivers {
        let FitReceiver::Transport {
            leaf,
            column,
            at_destination,
        } = receiver
        else {
            anyhow::bail!("S1 has a nontransport consumer")
        };
        let target = if *at_destination {
            &fit.transported[*column]
        } else {
            &basis[*column]
        };
        if partial && !obligations.contains_key(leaf){continue;}
        let ob = obligations
            .get_mut(leaf)
            .with_context(|| format!("S1 fitted channel missing actual receiver {leaf}"))?;
        ensure!(
            ob.v_target.len() == width,
            "S1 output disagrees with consumer residual width"
        );
        ob.v_target = target.clone();
    }
    Ok(metrics)
}
