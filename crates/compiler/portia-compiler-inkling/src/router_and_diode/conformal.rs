use super::*;

/// Default target false-positive rate for split-conformal diode calibration (`0.0025 <= 0.005`).
pub const DEFAULT_CONFORMAL_ALPHA: f64 = 0.0025;

/// Hard Gate-1 ceiling on split-conformal significance level (`Spec 02 §1`, `alpha <= 0.005`).
pub const MAX_GATE1_CONFORMAL_ALPHA: f64 = 0.005;

/// Default Hippocratic ceiling on Shannon-entropy-weighted chain-rule KL (`1e-3` nats, `Spec 02 §1`).
pub const DEFAULT_HIPPOCRATIC_KL_H_BUDGET_NATS: f64 = 1e-3;

/// Exact finite-sample Vovk `(n + 1)` split-conformal upper-tail gate receipt (`Spec 02 §1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SplitConformalThreshold {
    pub threshold: f64,
    pub alpha: f64,
    pub certified_fpr_bound: f64,
    pub empirical_fpr: f64,
    pub empirical_tpr: Option<f64>,
    pub min_pos_margin: Option<f64>,
    pub n_bg: usize,
    pub rank_index_1based: usize,
    pub clamped_to_max_bg: bool,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case", deny_unknown_fields)]
pub enum ConformalGuardAudit {
    InsufficientSupport {
        background_repos: usize,
        positive_cursors: usize,
    },
    Calibrated {
        threshold: SplitConformalThreshold,
    },
}

impl ConformalGuardAudit {
    /// Each control is the maximum activation across all histories from one
    /// held-out repository. A strict infinite tail has no finite certificate.
    pub fn calibrate(
        background_repo_maxima: &[f64],
        positives: &[f64],
        alpha: f64,
    ) -> Result<Self, InklingCompilerError> {
        let insufficient = Self::InsufficientSupport {
            background_repos: background_repo_maxima.len(),
            positive_cursors: positives.len(),
        };
        if !alpha.is_finite() || !(0.0..=MAX_GATE1_CONFORMAL_ALPHA).contains(&alpha) || alpha == 0.0
        {
            return Err(InklingCompilerError::InvalidSpec {
                context: "ConformalGuardAudit",
                reason: "Gate-1 significance must be positive and at most 0.005".into(),
            });
        }
        if background_repo_maxima.is_empty() || positives.is_empty() {
            return Ok(insufficient);
        }
        let threshold = SplitConformalThreshold::calibrate(
            background_repo_maxima,
            Some(positives),
            alpha,
            true,
        )?;
        Ok(if threshold.threshold.is_finite() {
            Self::Calibrated { threshold }
        } else {
            insufficient
        })
    }

    pub fn certified(&self) -> bool {
        matches!(self, Self::Calibrated {threshold}
            if threshold.verify_gate1().is_ok() && threshold.min_pos_margin.is_some_and(|m|m>0.))
    }
}

impl SplitConformalThreshold {
    /// Calibrate an exact Vovk `(n + 1)` finite-sample conformal threshold over exchangeable
    /// calibration background scores `scores_bg` (`rank = (n + 1) - floor((n + 1) * alpha)`).
    pub fn calibrate(
        scores_bg: &[f64],
        scores_pos: Option<&[f64]>,
        alpha: f64,
        strict_infinite_tail: bool,
    ) -> Result<Self, InklingCompilerError> {
        if scores_bg.is_empty() {
            return Err(InklingCompilerError::EmptyInput {
                context: "SplitConformalThreshold::calibrate::scores_bg",
            });
        }
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return Err(InklingCompilerError::InvalidSpec {
                context: "SplitConformalThreshold::calibrate",
                reason: format!("alpha ({alpha}) must lie strictly in (0.0, 1.0)"),
            });
        }
        if scores_bg.iter().any(|v| !v.is_finite()) {
            return Err(InklingCompilerError::NonFinite {
                context: "SplitConformalThreshold::calibrate::scores_bg",
            });
        }
        if let Some(sp) = scores_pos {
            if sp.is_empty() {
                return Err(InklingCompilerError::EmptyInput {
                    context: "SplitConformalThreshold::calibrate::scores_pos",
                });
            }
            if sp.iter().any(|v| !v.is_finite()) {
                return Err(InklingCompilerError::NonFinite {
                    context: "SplitConformalThreshold::calibrate::scores_pos",
                });
            }
        }

        let mut sorted_bg = scores_bg.to_vec();
        sorted_bg.sort_by(f64::total_cmp);
        let n = sorted_bg.len();
        let m = n + 1;
        let mut tail_count = ((m as f64) * alpha).round() as usize;
        if (tail_count as f64) / (m as f64) > alpha {
            tail_count = tail_count.saturating_sub(1);
        }
        let mut rank_1based = m - tail_count;
        let clamped_to_max_bg = rank_1based > n && !strict_infinite_tail;
        if clamped_to_max_bg {
            rank_1based = n;
        }
        let threshold = if rank_1based <= n {
            sorted_bg[rank_1based - 1]
        } else {
            f64::INFINITY
        };
        let certified_fpr_bound = ((m - rank_1based.min(m)) as f64) / (m as f64);
        let bg_exceed = sorted_bg.iter().filter(|&&s| s > threshold).count();
        let empirical_fpr = (bg_exceed as f64) / (n as f64);

        let (empirical_tpr, min_pos_margin) = if let Some(sp) = scores_pos {
            let hits = sp.iter().filter(|&&p| p > threshold).count();
            let min_p = sp.iter().copied().fold(f64::INFINITY, f64::min);
            (
                Some((hits as f64) / (sp.len() as f64)),
                Some(min_p - threshold),
            )
        } else {
            (None, None)
        };

        Ok(Self {
            threshold,
            alpha,
            certified_fpr_bound,
            empirical_fpr,
            empirical_tpr,
            min_pos_margin,
            n_bg: n,
            rank_index_1based: rank_1based,
            clamped_to_max_bg,
        })
    }

    /// Enforce `Spec 02 §1` Gate-1 conformal significance requirement (`alpha <= 0.005` and un-clamped finite tail).
    pub fn verify_gate1(&self) -> Result<(), InklingCompilerError> {
        if self.alpha > MAX_GATE1_CONFORMAL_ALPHA {
            return Err(InklingCompilerError::InvalidSpec {
                context: "SplitConformalThreshold::verify_gate1",
                reason: format!(
                    "alpha ({}) exceeds Gate-1 ceiling ({MAX_GATE1_CONFORMAL_ALPHA})",
                    self.alpha
                ),
            });
        }
        if !self.threshold.is_finite() || self.certified_fpr_bound > self.alpha + 1e-15 {
            return Err(InklingCompilerError::InvalidSpec {
                context: "SplitConformalThreshold::verify_gate1",
                reason: format!(
                    "insufficient calibration background samples (n_bg={}) for certified alpha={}",
                    self.n_bg, self.alpha
                ),
            });
        }
        Ok(())
    }
}

/// Verify that training and conformal-calibration folds share `0` repository identifiers (`Spec 02 §1`).
pub fn verify_disjoint_repo_groups(
    train_repo_ids: &[usize],
    cal_repo_ids: &[usize],
) -> Result<(), InklingCompilerError> {
    let mut tr_set: Vec<usize> = train_repo_ids.to_vec();
    tr_set.sort_unstable();
    tr_set.dedup();
    for &cid in cal_repo_ids {
        if tr_set.binary_search(&cid).is_ok() {
            return Err(InklingCompilerError::InvalidSpec {
                context: "verify_disjoint_repo_groups",
                reason: format!(
                    "shared repo identifier {cid} violates Leave-Repo-Out conformal split"
                ),
            });
        }
    }
    Ok(())
}

/// Leave-Repo-Out / group cross-validation conformal diode report (`Spec 02 §1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConformalRepoCvReport {
    pub alpha: f64,
    pub num_repo_groups: usize,
    pub pooled_conformal: SplitConformalThreshold,
    pub out_of_fold_bg_fpr: f64,
    pub out_of_fold_pos_tpr: f64,
    pub min_out_of_fold_pos_margin: f64,
    pub gate1_conformal_passed: bool,
}

/// Evaluate Leave-Repo-Out group cross-validation + Vovk `(n + 1)` conformal calibration (`alpha <= 0.005`),
/// guaranteeing `0` shared repo identifiers between train folds (`pos_tr ∪ neg_tr ∪ bg_tr`) and held-out
/// calibration/evaluation folds (`M-2`).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_conformal_diode_repo_cv(
    x_pos: &StateMatrix,
    pos_repo_ids: &[usize],
    x_neg: &StateMatrix,
    neg_repo_ids: &[usize],
    x_bg: &StateMatrix,
    bg_repo_ids: &[usize],
    diode: &DiodeTargets,
    alpha: f64,
) -> Result<ConformalRepoCvReport, InklingCompilerError> {
    evaluate_conformal_diode_repo_cv_with_midpoints(
        x_pos,
        pos_repo_ids,
        x_neg,
        neg_repo_ids,
        x_bg,
        bg_repo_ids,
        None,
        None,
        diode,
        alpha,
    )
}

/// Like [`evaluate_conformal_diode_repo_cv`], additionally filtering optional `pair_midpoints` by
/// `midpoint_repo_ids` inside each fold so Leave-Repo-Out conformal calibration evaluates the exact
/// same fitting procedure (`xn_eff` + in-fold `pair_midpoints`, quantized to `f32`) as the deployed slot (`B13.3`).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_conformal_diode_repo_cv_with_midpoints(
    x_pos: &StateMatrix,
    pos_repo_ids: &[usize],
    x_neg: &StateMatrix,
    neg_repo_ids: &[usize],
    x_bg: &StateMatrix,
    bg_repo_ids: &[usize],
    pair_midpoints: Option<&StateMatrix>,
    midpoint_repo_ids: Option<&[usize]>,
    diode: &DiodeTargets,
    alpha: f64,
) -> Result<ConformalRepoCvReport, InklingCompilerError> {
    diode.verify()?;
    if alpha <= 0.0 || alpha > MAX_GATE1_CONFORMAL_ALPHA || !alpha.is_finite() {
        return Err(InklingCompilerError::InvalidSpec {
            context: "evaluate_conformal_diode_repo_cv",
            reason: format!(
                "alpha ({alpha}) must lie in (0.0, {MAX_GATE1_CONFORMAL_ALPHA}] per Spec 02 §1"
            ),
        });
    }
    let d = x_pos.hidden_dim();
    if x_neg.hidden_dim() != d
        || x_bg.hidden_dim() != d
        || pair_midpoints.is_some_and(|pm| pm.hidden_dim() != d)
    {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "evaluate_conformal_diode_repo_cv::hidden_dim",
            expected: d,
            actual: x_neg.hidden_dim().min(x_bg.hidden_dim()),
        });
    }
    if pos_repo_ids.len() != x_pos.nrows()
        || neg_repo_ids.len() != x_neg.nrows()
        || bg_repo_ids.len() != x_bg.nrows()
    {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "evaluate_conformal_diode_repo_cv::repo_ids",
            expected: x_pos.nrows() + x_neg.nrows() + x_bg.nrows(),
            actual: pos_repo_ids.len() + neg_repo_ids.len() + bg_repo_ids.len(),
        });
    }
    if let Some(pm) = pair_midpoints {
        let Some(pm_repos) = midpoint_repo_ids else {
            return Err(InklingCompilerError::InvalidSpec {
                context: "evaluate_conformal_diode_repo_cv::midpoint_repo_ids",
                reason: "pair_midpoints requires midpoint_repo_ids to enforce fold disjointness"
                    .to_string(),
            });
        };
        if pm_repos.len() != pm.nrows() {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "evaluate_conformal_diode_repo_cv::midpoint_repo_ids",
                expected: pm.nrows(),
                actual: pm_repos.len(),
            });
        }
    }

    let mut all_repos: Vec<usize> = pos_repo_ids
        .iter()
        .chain(neg_repo_ids.iter())
        .chain(bg_repo_ids.iter())
        .copied()
        .collect();
    all_repos.sort_unstable();
    all_repos.dedup();
    if all_repos.len() < 2 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "evaluate_conformal_diode_repo_cv",
            reason: "Leave-Repo-Out conformal CV requires at least 2 distinct repo groups"
                .to_string(),
        });
    }

    let mut oof_bg_scores = Vec::with_capacity(x_bg.nrows());
    let mut oof_pos_scores = Vec::with_capacity(x_pos.nrows());

    for &heldout_repo in &all_repos {
        let p_tr_idx: Vec<usize> = (0..x_pos.nrows())
            .filter(|&i| pos_repo_ids[i] != heldout_repo)
            .collect();
        let p_va_idx: Vec<usize> = (0..x_pos.nrows())
            .filter(|&i| pos_repo_ids[i] == heldout_repo)
            .collect();
        let n_tr_idx: Vec<usize> = (0..x_neg.nrows())
            .filter(|&i| neg_repo_ids[i] != heldout_repo)
            .collect();
        let b_tr_idx: Vec<usize> = (0..x_bg.nrows())
            .filter(|&i| bg_repo_ids[i] != heldout_repo)
            .collect();
        let b_va_idx: Vec<usize> = (0..x_bg.nrows())
            .filter(|&i| bg_repo_ids[i] == heldout_repo)
            .collect();
        if p_tr_idx.is_empty() || n_tr_idx.is_empty() || b_tr_idx.is_empty() {
            return Err(InklingCompilerError::InvalidSpec {
                context: "evaluate_conformal_diode_repo_cv",
                reason: format!(
                    "holding out repo {heldout_repo} left an empty training split (pos_tr={}, neg_tr={}, bg_tr={})",
                    p_tr_idx.len(),
                    n_tr_idx.len(),
                    b_tr_idx.len()
                ),
            });
        }
        let mut tr_repos: Vec<usize> = p_tr_idx
            .iter()
            .map(|&i| pos_repo_ids[i])
            .chain(n_tr_idx.iter().map(|&i| neg_repo_ids[i]))
            .chain(b_tr_idx.iter().map(|&i| bg_repo_ids[i]))
            .collect();

        let pm_tr_owned = if let (Some(pm), Some(pm_repos)) = (pair_midpoints, midpoint_repo_ids) {
            let pm_idx: Vec<usize> = (0..pm.nrows())
                .filter(|&i| pm_repos[i] != heldout_repo)
                .collect();
            tr_repos.extend(pm_idx.iter().map(|&i| pm_repos[i]));
            if pm_idx.is_empty() {
                None
            } else {
                Some(slice_rows(pm, &pm_idx, "conformal_cv_pm_tr")?)
            }
        } else {
            None
        };
        verify_disjoint_repo_groups(&tr_repos, &[heldout_repo])?;

        let xp_tr = slice_rows(x_pos, &p_tr_idx, "conformal_cv_xp_tr")?;
        let xn_tr = slice_rows(x_neg, &n_tr_idx, "conformal_cv_xn_tr")?;
        let xb_tr = slice_rows(x_bg, &b_tr_idx, "conformal_cv_xb_tr")?;
        let fit = fit_subcone_bank(&xp_tr, &xn_tr, &xb_tr, diode, pm_tr_owned.as_ref())?;
        let fit_wg_f32: Vec<Vec<f64>> = fit
            .w_gates
            .iter()
            .map(|wg| wg.iter().map(|&v| f64::from(v as f32)).collect())
            .collect();
        let fit_wu_f32: Vec<Vec<f64>> = fit
            .w_ups
            .iter()
            .map(|wu| wu.iter().map(|&v| f64::from(v as f32)).collect())
            .collect();

        if !b_va_idx.is_empty() {
            let xb_va = slice_rows(x_bg, &b_va_idx, "conformal_cv_xb_va")?;
            let (bg_g, _) = eval_patch_bank(
                &xb_va,
                &fit_wg_f32,
                &fit_wu_f32,
                diode.gate_softcap,
                diode.up_softcap,
            );
            oof_bg_scores.extend(bg_g);
        }
        if !p_va_idx.is_empty() {
            let xp_va = slice_rows(x_pos, &p_va_idx, "conformal_cv_xp_va")?;
            let (pos_g, _) = eval_patch_bank(
                &xp_va,
                &fit_wg_f32,
                &fit_wu_f32,
                diode.gate_softcap,
                diode.up_softcap,
            );
            oof_pos_scores.extend(pos_g);
        }
    }

    let pooled_conformal =
        SplitConformalThreshold::calibrate(&oof_bg_scores, Some(&oof_pos_scores), alpha, false)?;
    let oof_bg_fpr = pooled_conformal.empirical_fpr;
    let oof_pos_tpr = pooled_conformal.empirical_tpr.unwrap_or(0.0);
    let min_margin = pooled_conformal.min_pos_margin.unwrap_or(f64::NEG_INFINITY);
    let gate1_conformal_passed = pooled_conformal.certified_fpr_bound <= alpha + 1e-15
        && oof_pos_tpr >= 1.0 - 1e-12
        && min_margin > 0.0;

    Ok(ConformalRepoCvReport {
        alpha,
        num_repo_groups: all_repos.len(),
        pooled_conformal,
        out_of_fold_bg_fpr: oof_bg_fpr,
        out_of_fold_pos_tpr: oof_pos_tpr,
        min_out_of_fold_pos_margin: min_margin,
        gate1_conformal_passed,
    })
}

/// Receipt for Shannon-entropy-weighted chain-rule KL ($\overline{\mathrm{KL}}_H$, `Spec 02 §1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EntropyWeightedKlReport {
    /// $\overline{\mathrm{KL}}_H = \frac{\sum_t H(P_t)\,\mathrm{KL}(P_t \| Q_t)}{\sum_t H(P_t)}$ in nats.
    pub kl_h_nats: f64,
    pub unweighted_mean_kl_nats: f64,
    pub max_step_kl_nats: f64,
    pub total_entropy_nats: f64,
    pub num_tokens: usize,
    pub budget_nats: f64,
    pub within_budget: bool,
}

fn log_softmax_row(row: &[f64], logit_softcap: Option<f64>) -> Vec<f64> {
    let mapped: Vec<f64> = match logit_softcap {
        Some(cap) => row.iter().map(|&z| cap * (z / cap).tanh()).collect(),
        None => row.to_vec(),
    };
    let max_z = mapped.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum_exp: f64 = mapped.iter().map(|&z| (z - max_z).exp()).sum();
    let lse = max_z + sum_exp.ln();
    mapped.into_iter().map(|z| z - lse).collect()
}

/// Compute Shannon-entropy-weighted chain-rule KL ($\overline{\mathrm{KL}}_H = \frac{\sum_t H(P_t)\,\mathrm{KL}(P_t \| Q_t)}{\sum_t H(P_t)}$)
/// from `[num_tokens, vocab]` base and patched logits (optionally applying `30 * tanh(z / 30)` softcapping),
/// eliminating `H ~ 0` deterministic syntax-token dilution (`Spec 02 §1`).
pub fn shannon_entropy_weighted_kl_from_logits(
    base_logits: &StateMatrix,
    patched_logits: &StateMatrix,
    logit_softcap: Option<f64>,
    budget_nats: f64,
) -> Result<EntropyWeightedKlReport, InklingCompilerError> {
    let t_cnt = base_logits.nrows();
    let v_cnt = base_logits.hidden_dim();
    if patched_logits.nrows() != t_cnt || patched_logits.hidden_dim() != v_cnt {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "shannon_entropy_weighted_kl_from_logits",
            expected: t_cnt * v_cnt,
            actual: patched_logits.nrows() * patched_logits.hidden_dim(),
        });
    }
    if let Some(cap) = logit_softcap {
        if !cap.is_finite() || cap <= 0.0 {
            return Err(InklingCompilerError::InvalidSpec {
                context: "shannon_entropy_weighted_kl_from_logits",
                reason: format!("logit_softcap ({cap}) must be finite and > 0"),
            });
        }
    }
    if !budget_nats.is_finite() || budget_nats < 0.0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "shannon_entropy_weighted_kl_from_logits",
            reason: format!("budget_nats ({budget_nats}) must be finite and >= 0"),
        });
    }

    let mut weighted_kl_sum = 0.0_f64;
    let mut entropy_sum = 0.0_f64;
    let mut unweighted_kl_sum = 0.0_f64;
    let mut max_step_kl = 0.0_f64;

    for t in 0..t_cnt {
        let log_p = log_softmax_row(base_logits.row(t), logit_softcap);
        let log_q = log_softmax_row(patched_logits.row(t), logit_softcap);
        let mut h_t = 0.0_f64;
        let mut kl_t = 0.0_f64;
        for (&lp, &lq) in log_p.iter().zip(log_q.iter()) {
            let p = lp.exp();
            if p > 0.0 {
                h_t -= p * lp;
                kl_t += p * (lp - lq);
            }
        }
        let h_t = h_t.max(0.0);
        let kl_t = kl_t.max(0.0);
        entropy_sum += h_t;
        weighted_kl_sum += h_t * kl_t;
        unweighted_kl_sum += kl_t;
        max_step_kl = max_step_kl.max(kl_t);
    }

    let unweighted_mean_kl = unweighted_kl_sum / (t_cnt as f64);
    let kl_h = if entropy_sum > 1e-15 {
        weighted_kl_sum / entropy_sum
    } else {
        unweighted_mean_kl
    };

    Ok(EntropyWeightedKlReport {
        kl_h_nats: kl_h,
        unweighted_mean_kl_nats: unweighted_mean_kl,
        max_step_kl_nats: max_step_kl,
        total_entropy_nats: entropy_sum,
        num_tokens: t_cnt,
        budget_nats,
        within_budget: kl_h <= budget_nats,
    })
}

/// Compute Shannon-entropy-weighted chain-rule KL ($\overline{\mathrm{KL}}_H$) directly from
/// normalized probability distributions `base_probs` ($P_t$) and `patched_probs` ($Q_t$) of shape `[T, V]`.
pub fn shannon_entropy_weighted_kl_from_probs(
    base_probs: &StateMatrix,
    patched_probs: &StateMatrix,
    budget_nats: f64,
) -> Result<EntropyWeightedKlReport, InklingCompilerError> {
    let t_cnt = base_probs.nrows();
    let v_cnt = base_probs.hidden_dim();
    if patched_probs.nrows() != t_cnt || patched_probs.hidden_dim() != v_cnt {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "shannon_entropy_weighted_kl_from_probs",
            expected: t_cnt * v_cnt,
            actual: patched_probs.nrows() * patched_probs.hidden_dim(),
        });
    }
    if !budget_nats.is_finite() || budget_nats < 0.0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "shannon_entropy_weighted_kl_from_probs",
            reason: format!("budget_nats ({budget_nats}) must be finite and >= 0"),
        });
    }

    let mut weighted_kl_sum = 0.0_f64;
    let mut entropy_sum = 0.0_f64;
    let mut unweighted_kl_sum = 0.0_f64;
    let mut max_step_kl = 0.0_f64;

    for t in 0..t_cnt {
        let p_row = base_probs.row(t);
        let q_row = patched_probs.row(t);
        let p_sum: f64 = p_row.iter().sum();
        let q_sum: f64 = q_row.iter().sum();
        if p_row.iter().any(|&v| v < -1e-12)
            || q_row.iter().any(|&v| v < -1e-12)
            || (p_sum - 1.0).abs() > 1e-4
            || (q_sum - 1.0).abs() > 1e-4
        {
            return Err(InklingCompilerError::InvalidSpec {
                context: "shannon_entropy_weighted_kl_from_probs",
                reason: format!(
                    "step {t} rows must be valid simplex probability distributions (sums=({p_sum:.6}, {q_sum:.6}))"
                ),
            });
        }
        let mut h_t = 0.0_f64;
        let mut kl_t = 0.0_f64;
        for (&p_raw, &q_raw) in p_row.iter().zip(q_row.iter()) {
            let p = p_raw.max(0.0) / p_sum;
            let q = (q_raw.max(0.0) / q_sum).max(1e-30);
            if p > 0.0 {
                let lp = p.ln();
                h_t -= p * lp;
                kl_t += p * (lp - q.ln());
            }
        }
        let h_t = h_t.max(0.0);
        let kl_t = kl_t.max(0.0);
        entropy_sum += h_t;
        weighted_kl_sum += h_t * kl_t;
        unweighted_kl_sum += kl_t;
        max_step_kl = max_step_kl.max(kl_t);
    }

    let unweighted_mean_kl = unweighted_kl_sum / (t_cnt as f64);
    let kl_h = if entropy_sum > 1e-15 {
        weighted_kl_sum / entropy_sum
    } else {
        unweighted_mean_kl
    };

    Ok(EntropyWeightedKlReport {
        kl_h_nats: kl_h,
        unweighted_mean_kl_nats: unweighted_mean_kl,
        max_step_kl_nats: max_step_kl,
        total_entropy_nats: entropy_sum,
        num_tokens: t_cnt,
        budget_nats,
        within_budget: kl_h <= budget_nats,
    })
}
