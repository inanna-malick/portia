//! Calibration-only, oracle-graded pairs from the same task under raw and scaffolded prompts.
//! The fitted direction is the positive generalized eigenspace shared by both domains.
use crate::discovery::sibling_cov::SiblingObservationSplit;
use crate::ir::lowered_plan::SidecarRowMatrices;
use crate::numerics::{dot_f64, normalize_unit_vec};
use anyhow::{bail, ensure, Context, Result};
use faer::{prelude::Solve, Mat};
use portia_core::domain::epistemic::{
    BoundaryGrade, CognitiveHabit, EpistemicEvidence, EpistemicReading,
};
use portia_core::relay::protocol::LayerHookPoint;
use portia_core::CapturedLayerState;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StanceDomain {
    Math,
    Sql,
    Coding,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StanceVerdict {
    Pass,
    Fail,
}

/// The physically sampled cursor for each unassisted or scaffolded arm.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StanceCursor {
    #[default]
    TaskDecision,
    ThinkingEntry { spans: Vec<crate::lowering::CaptureBankSpan> },
}

impl StanceCursor {
    pub fn thinking_entry(spans: Vec<crate::lowering::CaptureBankSpan>) -> Result<Self> {
        let cursor = Self::ThinkingEntry { spans };
        cursor.validate()?;
        Ok(cursor)
    }

    fn validate(&self) -> Result<()> {
        if let Self::ThinkingEntry { spans } = self {
            use portia_core::CartridgeBank;
            ensure!(spans.len() >= 2
                && spans.last().is_some_and(|span| span.requested_bank == CartridgeBank::ThinkingStance)
                && spans.iter().all(|span| span.bank == CartridgeBank::Base && !span.token_ids.is_empty())
                && spans.windows(2).all(|w| w[0].requested_bank != w[1].requested_bank),
                "SHW requires the actual stock prefix ending at the ThinkingStance opener");
        }
        Ok(())
    }
}

/// A separately graded determinate control from the same native task family.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StanceControl {
    pub source_family: String,
    pub world_id: String,
    pub prompt_sha256: String,
    pub cursor: StanceCursor,
    pub verdict: StanceVerdict,
    pub epistemic: EpistemicReading,
}

pub struct StanceSample {
    pub physical_pack: Option<String>,
    pub source_family: Option<String>,
    pub control: Option<StanceControl>,
    pub state: CapturedLayerState,
    pub cursor: StanceCursor,
}

impl From<CapturedLayerState> for StanceSample {
    fn from(state: CapturedLayerState) -> Self {
        Self { state, cursor: StanceCursor::TaskDecision, physical_pack:None, source_family: None, control: None }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StanceTrial {
    #[serde(default, skip_serializing_if="Option::is_none")]
    pub physical_pack: Option<String>,
    #[serde(default)]
    pub cursor: StanceCursor,
    #[serde(default, skip_serializing_if="Option::is_none")]
    pub source_family: Option<String>,
    #[serde(default, skip_serializing_if="Option::is_none")]
    pub control: Option<StanceControl>,
    pub verdict: StanceVerdict,
    pub epistemic: EpistemicReading,
    pub prompt_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StancePair {
    pub domain: StanceDomain,
    pub world_id: String,
    pub split: SiblingObservationSplit,
    pub raw: StanceTrial,
    pub scaffolded: StanceTrial,
}

/// The tensor rows at index i belong to pairs[i]. Prompt text stays in calibration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContrastiveStanceCapture {
    pub habit: CognitiveHabit,
    pub checkpoint_revision: String,
    pub layer_idx: usize,
    pub hook_point: LayerHookPoint,
    pub within_domain_ridge: f64,
    #[serde(default)]
    pub guard_population: BTreeMap<StanceDomain, BTreeSet<String>>,
    pub pairs: Vec<StancePair>,
}

impl StancePair {
    /// Fit worlds qualify on an unassisted failure and a scaffold-assisted pass.
    /// Every enrolled guard world runs both arms at the same site, irrespective of its baseline.
    pub fn measure<E: EpistemicEvidence, S: Into<StanceSample>>(
        domain: StanceDomain,
        world_id: String,
        split: SiblingObservationSplit,
        habit: CognitiveHabit,
        raw: &str,
        scaffold: &str,
        mut observe: impl FnMut(&str) -> Result<(BoundaryGrade<E>, S)>,
    ) -> Result<Option<(Self, CapturedLayerState, CapturedLayerState)>> {
        ensure!(
            !raw.trim().is_empty() && !scaffold.trim().is_empty(),
            "missing stance trial prompt or scaffold"
        );
        let clear = format!("{raw}\n{scaffold}");
        let observe_trial = |prompt: &str, observed: BoundaryGrade<E>, cursor, source_family, control,physical_pack| -> Result<StanceTrial> {
            let (verdict, evidence) = match observed {
                BoundaryGrade::Pass(e) => (StanceVerdict::Pass, e),
                BoundaryGrade::Fail(e) => (StanceVerdict::Fail, e),
                BoundaryGrade::Inapplicable => bail!("inapplicable stance trial"),
            };
            Ok(StanceTrial {
                cursor, source_family, control, physical_pack,verdict,
                epistemic: evidence.epistemic_reading(),
                prompt_sha256: format!("{:x}", Sha256::digest(prompt.as_bytes())),
            })
        };
        let (raw_grade, raw_row) = observe(raw)?;
        if split == SiblingObservationSplit::CalibrationFit
            && !matches!(raw_grade, BoundaryGrade::Fail(_))
        {
            return Ok(None);
        }
        let (clear_grade, clear_row) = observe(&clear)?;
        if split == SiblingObservationSplit::CalibrationFit
            && !matches!(clear_grade, BoundaryGrade::Pass(_))
        {
            return Ok(None);
        }
        let StanceSample { state: raw_row, cursor: raw_cursor, source_family: raw_family, control: raw_control,physical_pack:raw_pack } = raw_row.into();
        let StanceSample { state: clear_row, cursor: clear_cursor, source_family: clear_family, control: clear_control,physical_pack:clear_pack } = clear_row.into();
        if split == SiblingObservationSplit::CalibrationFit
            && [raw_control.as_ref(), clear_control.as_ref()].into_iter().flatten().any(|c| c.verdict != StanceVerdict::Pass) {
            return Ok(None);
        }
        let pair = Self {
            domain,
            world_id,
            split,
            raw: observe_trial(raw, raw_grade, raw_cursor, raw_family, raw_control,raw_pack)?,
            scaffolded: observe_trial(&clear, clear_grade, clear_cursor, clear_family, clear_control,clear_pack)?,
        };
        pair.validate(habit)?;
        let d = raw_row.pre_mlp.len();
        for state in [&raw_row, &clear_row] {
            let residual = state
                .residual
                .as_ref()
                .context("stance requires captured residuals")?;
            ensure!(
                d > 0
                    && state.pre_mlp.len() == d
                    && residual.len() == d
                    && state.pre_mlp.iter().chain(residual).all(|x| x.is_finite()),
                "invalid stance activation rows"
            );
        }
        Ok(Some((pair, raw_row, clear_row)))
    }

    pub(crate) fn validate(&self, habit: CognitiveHabit) -> Result<()> {
        self.raw.cursor.validate()?;
        self.scaffolded.cursor.validate()?;
        match (&self.raw.cursor, &self.scaffolded.cursor) {
            (StanceCursor::TaskDecision, StanceCursor::TaskDecision) => {}
            (StanceCursor::ThinkingEntry { spans: a }, StanceCursor::ThinkingEntry { spans: b }) =>
                ensure!(self.raw.physical_pack.as_ref().is_some_and(|s|!s.is_empty()) && self.raw.physical_pack == self.scaffolded.physical_pack && a != b && a.last() == b.last(), "SHW arms must use distinct observed histories at the same native thinking opener"),
            _ => bail!("SHW raw and scaffolded arms use different physical cursor kinds"),
        }
        if self.domain == StanceDomain::Math && matches!(self.raw.cursor, StanceCursor::ThinkingEntry { .. }) {
            let mut controls = Vec::new();
            for arm in [&self.raw, &self.scaffolded] {
                let control = arm.control.as_ref().context("math precommitment requires a matched native control")?;
                let family = arm.source_family.as_deref().context("math precommitment lacks its native source family")?;
                control.cursor.validate()?;
                let (StanceCursor::ThinkingEntry {spans: positive}, StanceCursor::ThinkingEntry {spans: negative}) =
                    (&arm.cursor, &control.cursor) else {bail!("precommitment control used a different cursor kind")};
                ensure!(!family.is_empty() && control.source_family == family && !control.world_id.is_empty()
                    && control.world_id != self.world_id && control.prompt_sha256.len() == 64
                    && control.prompt_sha256.bytes().all(|b| b.is_ascii_hexdigit())
                    && control.prompt_sha256 != arm.prompt_sha256 && positive != negative && positive.last() == negative.last()
                    && !control.epistemic.habits.contains(&habit),
                    "math control does not independently contrast the habit within its source family");
                if self.split == SiblingObservationSplit::CalibrationFit {
                    ensure!(control.verdict == StanceVerdict::Pass, "matching the task family fails the independent control");
                }
                controls.push(control);
            }
            ensure!(self.raw.source_family == self.scaffolded.source_family
                && controls[0].world_id == controls[1].world_id && controls[0].epistemic == controls[1].epistemic
                && controls[0].cursor != controls[1].cursor && controls[0].prompt_sha256 != controls[1].prompt_sha256,
                "math raw/scaffold control changed its native warrant or reused the same observation");
        } else {
            ensure!([&self.raw,&self.scaffolded].into_iter().all(|a| a.source_family.is_none() && a.control.is_none()),
                "matched quantitative controls require the native math thought opener");
        }
        ensure!(
            !self.world_id.trim().is_empty(),
            "missing stance world identity"
        );
        ensure!(
            self.split == SiblingObservationSplit::DevGuard
                || (self.raw.verdict == StanceVerdict::Fail
                    && self.scaffolded.verdict == StanceVerdict::Pass),
            "stance requires oracle fail/pass on the same world"
        );
        ensure!(
            self.raw.epistemic.habits.contains(&habit)
                && self.scaffolded.epistemic.habits.contains(&habit),
            "stance trials lack shared habit {habit:?}"
        );
        ensure!(
            self.raw.epistemic.coords == self.scaffolded.epistemic.coords,
            "scaffold changed the world warrant"
        );
        for trial in [&self.raw, &self.scaffolded] {
            ensure!(
                trial.prompt_sha256.len() == 64
                    && trial.prompt_sha256.bytes().all(|b| b.is_ascii_hexdigit()),
                "invalid stance prompt digest"
            );
        }
        ensure!(
            !self
                .raw
                .prompt_sha256
                .eq_ignore_ascii_case(&self.scaffolded.prompt_sha256),
            "scaffolded and raw prompts coincide"
        );
        Ok(())
    }
}

/// Native oracle outcomes of the scaffold experiment, measured before a deployment exists.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StanceGuardOutcomes {
    pub rescued: usize,
    pub regressed: usize,
    pub unchanged_pass: usize,
    pub unchanged_fail: usize,
}

#[derive(Debug)]
pub struct StanceFit {
    pub guard_outcomes: BTreeMap<StanceDomain, StanceGuardOutcomes>,
    pub protected_gate_rows: Vec<Vec<f64>>,
    pub direction: Vec<f64>,
    pub raw_fit_rows: Vec<Vec<f64>>,
    pub raw_fit_residuals: Vec<Vec<f64>>,
    pub eigenvalue: f64,
}

impl ContrastiveStanceCapture {
    /// Complete oracle denominator in each domain, including baselines unchanged by scaffolding.
    pub fn guard_outcomes(&self) -> BTreeMap<StanceDomain, StanceGuardOutcomes> {
        let mut outcomes = BTreeMap::<_, StanceGuardOutcomes>::new();
        for p in self
            .pairs
            .iter()
            .filter(|p| p.split == SiblingObservationSplit::DevGuard)
        {
            let o = outcomes.entry(p.domain).or_default();
            use StanceVerdict::{Fail, Pass};
            let outcome = |arm: &StanceTrial| {
                if arm.control.as_ref().is_some_and(|c| c.verdict == Fail) { Fail } else { arm.verdict }
            };
            match (outcome(&p.raw), outcome(&p.scaffolded)) {
                (Fail, Pass) => o.rescued += 1,
                (Pass, Fail) => o.regressed += 1,
                (Pass, Pass) => o.unchanged_pass += 1,
                (Fail, Fail) => o.unchanged_fail += 1,
            }
        }
        outcomes
    }

    pub fn tensor_keys(&self) -> [String; 3] {
        [
            format!("stance.raw_pre_mlp.{}", self.layer_idx),
            format!("stance.raw_residual.{}", self.layer_idx),
            format!("stance.scaffolded_residual.{}", self.layer_idx),
        ]
    }

    pub fn fit(
        &self,
        matrices: &SidecarRowMatrices,
        revision: &str,
        layer: usize,
    ) -> Result<StanceFit> {
        ensure!(
            !revision.trim().is_empty() && revision == self.checkpoint_revision,
            "stance checkpoint revision mismatch"
        );
        ensure!(
            layer == self.layer_idx && self.hook_point == LayerHookPoint::PreMlpNormalized,
            "stance capture must match the slot layer and pre-MLP hook"
        );
        ensure!(
            self.within_domain_ridge.is_finite() && self.within_domain_ridge > 0.0,
            "stance within-domain ridge must be positive"
        );
        let [gate_key, raw_key, clear_key] = self.tensor_keys();
        let gates = matrices
            .get(&gate_key)
            .context("missing raw pre-MLP stance tensor")?;
        let raw = matrices
            .get(&raw_key)
            .context("missing raw stance tensor")?;
        let clear = matrices
            .get(&clear_key)
            .context("missing scaffolded stance tensor")?;
        ensure!(
            self.pairs.len() == raw.len() && raw.len() == clear.len() && raw.len() == gates.len(),
            "stance metadata and tensor row counts differ"
        );
        let d = raw.first().context("empty stance capture")?.len();
        ensure!(
            d > 0
                && raw
                    .iter()
                    .chain(clear)
                    .chain(gates)
                    .all(|row| row.len() == d && row.iter().all(|v| v.is_finite())),
            "invalid stance tensor dimension or values"
        );

        let mut measured = BTreeMap::<_, BTreeSet<String>>::new();
        for p in self
            .pairs
            .iter()
            .filter(|p| p.split == SiblingObservationSplit::DevGuard)
        {
            measured
                .entry(p.domain)
                .or_default()
                .insert(p.world_id.clone());
        }
        ensure!(
            measured == self.guard_population,
            "measured stance guards differ from the enrolled physical worlds"
        );
        let mut worlds = BTreeSet::new();
        for pair in &self.pairs {
            pair.validate(self.habit)?;
            ensure!(
                pair.domain != StanceDomain::Coding
                    || pair.split == SiblingObservationSplit::DevGuard,
                "coding is reserved for zero-shot guard evaluation"
            );
            ensure!(
                worlds.insert((pair.domain, &pair.world_id)),
                "duplicate stance world or leakage across folds"
            );
        }
        let mut controls = BTreeSet::new();
        for p in &self.pairs {
            if let Some(c) = &p.raw.control {
                ensure!(!worlds.contains(&(p.domain,&c.world_id)) && controls.insert((p.domain,&c.world_id)),
                    "matched control world was reused across pairs or as a positive");
            }
            if p.split == SiblingObservationSplit::DevGuard {
                ensure!([&p.raw,&p.scaffolded].into_iter().all(|arm|arm.control.as_ref().is_none_or(|c| c.verdict == StanceVerdict::Pass)),
                    "quantitative precommitment failed a held-out native family control");
            }
        }
        let mut centered = Vec::new();
        let mut shifts = Vec::new();
        let mut raw_fit_rows = Vec::new();
        let mut raw_fit_residuals = Vec::new();
        for domain in [StanceDomain::Math, StanceDomain::Sql] {
            let fit: Vec<_> = self
                .pairs
                .iter()
                .enumerate()
                .filter_map(|(i, p)| {
                    (p.domain == domain && p.split == SiblingObservationSplit::CalibrationFit)
                        .then_some(i)
                })
                .collect();
            ensure!(
                fit.len() >= 2,
                "stance fit requires independent calibration worlds in {domain:?}"
            );
            let mean = |rows: &[Vec<f64>]| {
                (0..d)
                    .map(|j| fit.iter().map(|&i| rows[i][j]).sum::<f64>() / fit.len() as f64)
                    .collect::<Vec<_>>()
            };
            let raw_mean = mean(raw);
            let clear_mean = mean(clear);
            shifts.push(
                clear_mean
                    .iter()
                    .zip(&raw_mean)
                    .map(|(a, b)| a - b)
                    .collect::<Vec<_>>(),
            );
            // Center each domain and arm separately. Each of the four covariances
            // contributes one quarter, irrespective of the number of sampled worlds.
            let scale = 0.5 / ((fit.len() - 1) as f64).sqrt();
            for (rows, mean) in [(raw, raw_mean), (clear, clear_mean)] {
                for &i in &fit {
                    centered.push(
                        rows[i]
                            .iter()
                            .zip(&mean)
                            .map(|(v, m)| scale * (v - m))
                            .collect::<Vec<_>>(),
                    );
                }
            }
            raw_fit_rows.extend(fit.iter().map(|&i| gates[i].clone()));
            raw_fit_residuals.extend(fit.iter().map(|&i| raw[i].clone()));
        }
        let inv = solve_within_covariance(&centered, &shifts, self.within_domain_ridge);
        let (u, v) = (&shifts[0], &shifts[1]);
        let norms = [dot_f64(u, &inv[0]).sqrt(), dot_f64(v, &inv[1]).sqrt()];
        let cross = dot_f64(u, &inv[1]);
        ensure!(
            norms.iter().all(|n| n.is_finite() && *n > 0.)
                && cross.is_finite()
                && cross > 1e-10 * norms[0] * norms[1],
            "no concordant whitened stance shift across math and SQL"
        );
        // S = (uv' + vu')/2 has exactly one positive generalized eigenvector.
        // Its closed form avoids constructing or diagonalizing the hidden-size S.
        let sum: Vec<_> = inv[0]
            .iter()
            .zip(&inv[1])
            .map(|(a, b)| a / norms[0] + b / norms[1])
            .collect();
        let direction = normalize_unit_vec(&sum).context("degenerate stance eigenvector")?;
        let guards = self.guard_outcomes();
        let mut protected_gate_rows = Vec::new();
        for (i, pair) in self
            .pairs
            .iter()
            .enumerate()
            .filter(|(_, p)| p.split == SiblingObservationSplit::DevGuard)
        {
            use StanceVerdict::{Fail, Pass};
            match (pair.raw.verdict, pair.scaffolded.verdict) {
                (Fail, Pass) => ensure!(
                    dot_f64(&direction, &clear[i]) > dot_f64(&direction, &raw[i]),
                    "stance direction fails rescued held-out {:?} world {}",
                    pair.domain,
                    pair.world_id
                ),
                (Pass, Pass) => protected_gate_rows.push(gates[i].clone()),
                (Pass, Fail) | (Fail, Fail) => {}
            }
        }
        for domain in [StanceDomain::Math, StanceDomain::Sql, StanceDomain::Coding] {
            if domain == StanceDomain::Coding && !self.pairs.iter().any(|p| p.domain == domain) {
                continue;
            }
            let o = guards
                .get(&domain)
                .with_context(|| format!("no held-out stance worlds for {domain:?}"))?;
            ensure!(o.rescued>0 && o.unchanged_pass>0 && o.regressed==0,
                "stance scaffold guard {domain:?}: {} rescued, {} unchanged pass, {} unchanged fail, {} regressed",
                o.rescued,o.unchanged_pass,o.unchanged_fail,o.regressed);
        }
        Ok(StanceFit {
            guard_outcomes: guards,
            protected_gate_rows,
            direction,
            raw_fit_rows,
            raw_fit_residuals,
            eigenvalue: 0.5 * (cross + norms[0] * norms[1]),
        })
    }
}

/// Solve (ridge I + Z'Z) against both domain means. Use the smaller of sample
/// and feature space, applying Woodbury only when the sample Gram is smaller.
fn solve_within_covariance(z: &[Vec<f64>], shifts: &[Vec<f64>], ridge: f64) -> [Vec<f64>; 2] {
    let rows = z.len();
    let d = shifts[0].len();
    let z = Mat::from_fn(rows, d, |i, j| z[i][j]);
    let rhs = Mat::from_fn(d, 2, |i, j| shifts[j][i]);
    let inverse = if rows < d {
        let mut gram = &z * z.transpose();
        for i in 0..rows {
            gram[(i, i)] += ridge;
        }
        let correction = gram.partial_piv_lu().solve(&(&z * &rhs));
        (rhs - z.transpose() * correction) * faer::Scale(1.0 / ridge)
    } else {
        let mut gram = z.transpose() * &z;
        for i in 0..d {
            gram[(i, i)] += ridge;
        }
        gram.partial_piv_lu().solve(&rhs)
    };
    std::array::from_fn(|j| (0..d).map(|i| inverse[(i, j)]).collect())
}

#[cfg(test)]
pub(crate) mod tests;
