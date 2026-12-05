use super::*;
use anyhow::Context;

fn build_obligation_solver_options(
    spec: &CategoryCompileOptions,
    ob: &CategorySlotObligationSpec,
    d: usize,
    fit_mat: &StateMatrix,
    ob_fit_pairs: &[SiblingPairObservation],
    base_q_protected: Option<&OrthonormalSubspace>,
    w_u_top_down: Option<OrthonormalSubspace>,
) -> Result<CategorySlotSolverOptions> {
    let unnormalized_residual_norm = ob
        .unnormalized_residual_norm
        .or(spec.unnormalized_residual_norm);
    let min_positive_gate_margin = ob
        .min_positive_gate_margin
        .or(spec.min_positive_gate_margin);
    let universal_positive_w_up_carrier = ob
        .universal_positive_w_up_carrier
        .or(spec.universal_positive_w_up_carrier)
        .unwrap_or(false);
    let use_midpoint_deflation = ob
        .pair_midpoint_gate_deflation
        .or(spec.pair_midpoint_gate_deflation)
        .unwrap_or(false);

    let mount_policy = ob
        .mount
        .as_ref()
        .map_or(portia_core::MountPolicy::PermanentStatic, crate::cartridge_compile::MountTarget::policy);
    if !use_midpoint_deflation {
        return Ok(CategorySlotSolverOptions {
            mount_policy,
            unnormalized_residual_norm,
            min_positive_gate_margin,
            universal_positive_w_up_carrier,
            q_protected_gate: None,
            w_u_top_down,
            gate_nuisance_cov_rows: Vec::new(),
            gate_gamma_nuisance: 0.0,
        });
    }

    let mut midpoints: Vec<Vec<f64>> = Vec::new();
    if !ob.paired_lookalike_activations.is_empty() {
        if ob.paired_lookalike_activations.len() != fit_mat.nrows() {
            bail!(
                "obligation `{}` sets `paired_lookalike_activations` len ({}) != `positive_activations` len ({})",
                ob.obligation_id,
                ob.paired_lookalike_activations.len(),
                fit_mat.nrows()
            );
        }
        for (r, lk_row) in ob.paired_lookalike_activations.iter().enumerate() {
            if lk_row.len() != d {
                bail!(
                    "obligation `{}` `paired_lookalike_activations[{r}]` len ({}) != hidden_dim ({d})",
                    ob.obligation_id,
                    lk_row.len()
                );
            }
            let pos_row = fit_mat.row(r);
            midpoints.push(
                pos_row
                    .iter()
                    .zip(lk_row.iter())
                    .map(|(&a, &b)| 0.5 * (a + b))
                    .collect(),
            );
        }
    } else if !spec.twin_groups_at(ob.layer_idx).is_empty() {
        let scoped_groups: Vec<&TwinFamilyFitGroup> = if let Some(ref ob_s) = ob.stratum {
            let matching: Vec<&TwinFamilyFitGroup> = spec
                .twin_groups_at(ob.layer_idx)
                .iter()
                .filter(|g| &g.stratum_key == ob_s)
                .collect();
            if matching.len() >= 2 {
                matching
            } else {
                spec.twin_groups_at(ob.layer_idx).iter().collect()
            }
        } else {
            spec.twin_groups_at(ob.layer_idx).iter().collect()
        };
        for g in scoped_groups {
            if g.target_arm_states.hidden_dim() != d || g.lookalike_arm_states.hidden_dim() != d {
                bail!(
                    "twin_family_group `{}` hidden_dim mismatch for obligation `{}`",
                    g.family_id,
                    ob.obligation_id
                );
            }
            let mu_t = g.target_arm_states.mean_row();
            let mu_l = g.lookalike_arm_states.mean_row();
            midpoints.push(
                mu_t.iter()
                    .zip(mu_l.iter())
                    .map(|(&a, &b)| 0.5 * (a + b))
                    .collect(),
            );
        }
    } else {
        for sp in ob_fit_pairs {
            if let Some(rows) = sp.pre_decision() {
                if rows.positive.len() == d && rows.negative.len() == d {
                    midpoints.push(
                        rows.positive
                            .iter()
                            .zip(&rows.negative)
                            .map(|(&a, &b)| 0.5 * (a + b))
                            .collect(),
                    );
                }
            }
        }
    }

    if midpoints.is_empty() {
        bail!(
            "obligation `{}` sets `pair_midpoint_gate_deflation=true`, but no twin midpoints (`paired_lookalike_activations`, `twin_family_groups`, or `sibling_pairs`) were supplied",
            ob.obligation_id
        );
    }

    let null_rank = ob
        .pair_midpoint_nullspace_rank
        .or(spec.pair_midpoint_nullspace_rank)
        .unwrap_or(1);
    let q_protected_gate = if null_rank > 0 {
        let mid_mat = StateMatrix::from_rows("pair_midpoint_uncentered", &midpoints)?;
        let mid_sub = OrthonormalSubspace::from_row_space_svd(
            "pair_midpoint_uncentered",
            &mid_mat,
            1e-7,
            null_rank.min((d / 4).max(1)),
        )?;
        let mut combined_rows: Vec<Vec<f64>> = Vec::new();
        if !matches!(mount_policy, portia_core::MountPolicy::DynamicBank(_)) {
            if let Some(qp) = base_q_protected {
                for k in 0..qp.rank() {
                    combined_rows.push(qp.basis_col(k).to_vec());
                }
            }
        }
        for k in 0..mid_sub.rank() {
            combined_rows.push(mid_sub.basis_col(k).to_vec());
        }
        if combined_rows.is_empty() {
            None
        } else {
            let cm = StateMatrix::from_rows("q_prot_gate_merged", &combined_rows)?;
            Some(OrthonormalSubspace::from_row_space_svd(
                "q_prot_gate_merged",
                &cm,
                1e-7,
                combined_rows.len().min(d.saturating_sub(2).max(1)),
            )?)
        }
    } else {
        None
    };

    let (gate_nuisance_cov_rows, gate_gamma_nuisance) = if midpoints.len() >= 2 {
        let mid_mat = StateMatrix::from_rows("pair_midpoint_centered", &midpoints)?;
        let mu = mid_mat.mean_row();
        let centered: Vec<Vec<f64>> = midpoints
            .iter()
            .map(|r| r.iter().zip(mu.iter()).map(|(&v, &m)| v - m).collect())
            .collect();
        (centered, 20.0)
    } else {
        (Vec::new(), 0.0)
    };

    Ok(CategorySlotSolverOptions {
        mount_policy,
        unnormalized_residual_norm,
        min_positive_gate_margin,
        universal_positive_w_up_carrier,
        q_protected_gate,
        w_u_top_down,
        gate_nuisance_cov_rows,
        gate_gamma_nuisance,
    })
}

#[derive(Default)]
pub(in super::super) struct ScopedGateRows {
    fit_on: Vec<Vec<f64>>,
    fit_off: Vec<Vec<f64>>,
    guard_on: Vec<Vec<f64>>,
    guard_off: Vec<Vec<f64>>,
}

impl ScopedGateRows {
    /// Record a gate observation only after its fold, arm and exact cursor have
    /// been matched against an independently registered stance fragment.
    pub(in super::super) fn push_stance(
        &mut self,
        fold: crate::cartridge_compile::gpu_fit::EvidenceFold,
        verdict: crate::discovery::epistemic::stance::StanceVerdict,
        row: &[f64],
    ) {
        use crate::cartridge_compile::gpu_fit::EvidenceFold::{Fit, Guard};
        use crate::discovery::epistemic::stance::StanceVerdict::{Fail, Pass};
        let bucket = match (fold, verdict) {
            (Fit, Fail) => &mut self.fit_on,
            (Fit, Pass) => &mut self.fit_off,
            (Guard, Fail) => &mut self.guard_on,
            (Guard, Pass) => &mut self.guard_off,
        };
        bucket.push(row.to_vec());
    }

    fn from_evidence(
        key: &str,
        evidence: &crate::cartridge_compile::gpu_fit::FitEvidence,
        on: &[Vec<f64>],
        off: &[Vec<f64>],
    ) -> Result<Self> {
        use crate::cartridge_compile::gpu_fit::{EvidenceFold, EvidenceRole};
        let mut rows = Self::default();
        let evidence = evidence.stages.get(key).with_context(|| format!("missing physical fold labels for {key}"))?;
        for r in evidence {
            let source = match (r.fold, r.role) {
                (EvidenceFold::Fit, EvidenceRole::Positive) => (on, &mut rows.fit_on),
                (EvidenceFold::Fit, EvidenceRole::Negative) => (off, &mut rows.fit_off),
                (EvidenceFold::Guard, EvidenceRole::Positive) => (on, &mut rows.guard_on),
                (EvidenceFold::Guard, EvidenceRole::Negative) => (off, &mut rows.guard_off),
                (_, EvidenceRole::Background) => continue,
            };
            source.1.push(source.0.get(r.row).context("unbound scoped gate row")?.clone());
        }
        anyhow::ensure!(!rows.fit_on.is_empty() && !rows.fit_off.is_empty(), "{key}: empty fit fold");
        Ok(rows)
    }
}

#[cfg(test)]
#[test]
fn signed_stance_gate_rows_separate_both_guard_arms_from_calibration() {
    use crate::cartridge_compile::gpu_fit::EvidenceFold::{Fit, Guard};
    use crate::discovery::epistemic::stance::StanceVerdict::{Fail, Pass};
    let mut rows = ScopedGateRows::default();
    for (fold, verdict, measurement) in [
        (Guard, Pass, 5.), (Fit, Fail, 2.), (Guard, Fail, 7.), (Fit, Pass, 3.),
    ] {
        rows.push_stance(fold, verdict, &[measurement]);
    }
    assert_eq!(rows.fit_on, [[2.]]);
    assert_eq!(rows.fit_off, [[3.]]);
    assert_eq!(rows.guard_on, [[7.]]);
    assert_eq!(rows.guard_off, [[5.]]);
}

pub(in super::super) fn compile_obligation_records(
    spec: &CategoryCompileOptions,
    geom: &HydratedTopLevelGeometry,
    sc_mats: Option<&SidecarRowMatrices>,
    obligations: &[CategorySlotObligationSpec],
    stance_rows: &std::collections::BTreeMap<String, ScopedGateRows>,
    dom_exact_zero: bool,
) -> Result<(Vec<CompiledObligationRecord>, bool)> {
    let d = geom.hidden_dim;
    let mut compiled = Vec::with_capacity(obligations.len());
    let mut exact_zero_all = true;

    for (ord, ob) in obligations.iter().enumerate() {
        let l = ob.layer_idx;
        use super::super::spec::GateRowSource;
        let (scoped, selected) = match &ob.gate_rows {
            GateRowSource::Inherited => (None, None),
            GateRowSource::ScopedSidecar { sibling_rows, .. } => {
                anyhow::ensure!(ob.positive_activations.is_empty() && ob.negative_activations.is_empty(),
                    "obligation {} declares both inline and scoped gate rows", ob.obligation_id);
                let rows = |suffix| sc_mats.and_then(|m| m.get(&format!("{}.{suffix}", ob.obligation_id)))
                    .with_context(|| format!("missing {}.{suffix}", ob.obligation_id));
                let on = rows("positive_activations")?;
                let off = rows("negative_activations")?;
                anyhow::ensure!(!on.is_empty() && on.len() == off.len(), "unpaired scoped rows in {}", ob.obligation_id);
                (Some(ScopedGateRows::from_evidence(&ob.obligation_id, &spec.fit_evidence, on, off)?), Some(sibling_rows))
            }
        };
        let measured = stance_rows.get(&ob.obligation_id);
        if let Some(rows) = measured {
            anyhow::ensure!(scoped.is_none() && ob.contrastive_stance.is_some()
                && rows.fit_on == ob.positive_activations
                && !rows.fit_off.is_empty() && ob.negative_activations.is_empty()
                && ob.guard_negative_activations.is_empty(),
                "ambiguous or incomplete signed stance gate rows for {}", ob.obligation_id);
        }
        let scoped = measured.or(scoped.as_ref());
        let ob_pairs: Vec<SiblingPairObservation> = spec
            .sibling_pairs
            .iter()
            .filter(|p| p.layer_idx.is_none_or(|pl| pl == l) && selected.is_none_or(|ids| ids.contains_key(&p.pair_id)))
            .cloned()
            .collect();
        if selected.is_none() && !spec.sibling_pairs.is_empty() && ob_pairs.is_empty() {
            bail!(
                "sibling_pairs supplied ({} total), but 0 match obligation `{}` at layer_idx={l}",
                spec.sibling_pairs.len(),
                ob.obligation_id
            );
        }
        let mut seen_hp = None;
        for sp in &ob_pairs {
            if let Some(hp) = sp.hook_point {
                if let Some(prev) = seen_hp {
                    if prev != hp {
                        bail!(
                            "mixed sibling_pairs hook_point ({prev:?} vs {hp:?}) for obligation `{}` at layer_idx={l}",
                            ob.obligation_id
                        );
                    }
                } else {
                    seen_hp = Some(hp);
                }
            }
        }
        let ob_fit_pairs: Vec<SiblingPairObservation> = ob_pairs
            .iter()
            .filter(|p| p.split() == SiblingObservationSplit::CalibrationFit)
            .cloned()
            .collect();
        if spec.sibling_cov_gamma > 0.0 && !ob_pairs.is_empty() && ob_fit_pairs.is_empty() {
            let _ = fit_weighted_sibling_midpoint_covariance(&ob_pairs, d, None, 1)?;
        }
        let mut ob_guard_rows = geom.base_guard_rows.clone();
        let mut ob_dev_neg_rows = if !ob.guard_negative_activations.is_empty() {
            ob.guard_negative_activations.clone()
        } else {
            geom.base_guard_neg_rows.clone()
        };
        // Signed staged observations already include both arms of each passing guard.
        if measured.is_none() {
            ob_dev_neg_rows.extend(ob.protected_stance_rows.iter().cloned());
        }
        if let Some(rows) = &scoped {
            ob_guard_rows.extend(rows.guard_on.iter().cloned());
            ob_dev_neg_rows.extend(rows.guard_off.iter().cloned());
        }
        for sp in ob_pairs.iter().filter(|_| scoped.is_none()) {
            if let SiblingCapture::DevGuard { observations, .. } = &sp.capture {
                let (positive, negative) = observations.rows();
                ob_guard_rows.extend(positive.cloned());
                ob_dev_neg_rows.extend(negative.cloned());
            }
        }
        let guard_mat = (!ob_guard_rows.is_empty())
            .then(|| StateMatrix::from_rows("guard", &ob_guard_rows))
            .transpose()?;
        let dev_neg_mat = (!ob_dev_neg_rows.is_empty())
            .then(|| StateMatrix::from_rows("dev_guard_neg", &ob_dev_neg_rows))
            .transpose()?;
        let pre_div = if scoped.is_none() && spec.use_strict_pre_divergence_cursors {
            if !ob_pairs.is_empty() && ob_fit_pairs.is_empty() {
                return Err(V2CompilerError::InvalidConfig {
                    context: "realize_native_category",
                    reason: format!(
                        "obligation `{}` received only DevGuard sibling_pairs (0 CalibrationFit pairs) under use_strict_pre_divergence_cursors",
                        ob.obligation_id
                    ),
                }
                .into());
            }
            if !ob_fit_pairs.is_empty() || ob.positive_activations.is_empty() {
                Some(extract_strict_pre_divergence_cursors(
                    &strict_pre_decision_pairs(&ob_fit_pairs)?,
                    d,
                )?)
            } else {
                None
            }
        } else {
            None
        };

        let pos_r = if let Some(rows) = &scoped { rows.fit_on.clone() } else if !ob.positive_activations.is_empty() {
            ob.positive_activations.clone()
        } else if let Some((ref pc, _)) = pre_div {
            (0..pc.nrows()).map(|i| pc.row(i).to_vec()).collect()
        } else if !geom.top_pos.is_empty() {
            geom.top_pos.clone()
        } else if let Some(r) = sc_mats
            .as_ref()
            .and_then(|m| m.get(&format!("activations.{l}")))
        {
            r.clone()
        } else {
            bail!(
                "obligation `{}` lacks positive activations",
                ob.obligation_id
            );
        };
        let fit_mat = StateMatrix::from_rows("fit", &pos_r)?;
        let p0_r = if !ob.pos0_activations.is_empty() {
            ob.pos0_activations.clone()
        } else {
            geom.top_pos0.clone()
        };
        let bg_r = if !ob.background_activations.is_empty() {
            ob.background_activations.clone()
        } else {
            geom.top_bg.clone()
        };
        let protect_stock = ob
            .protect_stock_pass_stems
            .unwrap_or(spec.protect_stock_pass_stems);
        let stock_off_r = if !ob.stock_pass_off_activations.is_empty() {
            ob.stock_pass_off_activations.clone()
        } else if protect_stock || !geom.top_stock_pass_off.is_empty() {
            geom.top_stock_pass_off.clone()
        } else {
            Vec::new()
        };
        let mut off_r = Vec::new();
        let mut extra_off_r = Vec::new();
        if spec.pos0_is_off_state {
            off_r.extend(p0_r.iter().cloned());
        }
        if let Some(rows) = &scoped { off_r.extend(rows.fit_off.iter().cloned()); } else if !ob.negative_activations.is_empty() {
            off_r.extend(ob.negative_activations.iter().cloned());
        } else if let Some((_, ref nc)) = pre_div {
            off_r.extend((0..nc.nrows()).map(|i| nc.row(i).to_vec()));
        } else if !geom.top_neg.is_empty() {
            off_r.extend(geom.top_neg.iter().cloned());
        }
        off_r.extend(stock_off_r.iter().cloned());
        off_r.extend(bg_r.iter().cloned());
        extra_off_r.extend(stock_off_r);
        extra_off_r.extend(bg_r);
        if spec.pos0_is_off_state {
            extra_off_r.extend(p0_r.iter().cloned());
        }
        let pos0_opt_mat = (!spec.pos0_is_off_state && !p0_r.is_empty())
            .then(|| StateMatrix::from_rows("pos0", &p0_r))
            .transpose()?;
        let off_mat = (!off_r.is_empty())
            .then(|| StateMatrix::from_rows("off", &off_r))
            .transpose()?;
        let extra_off_mat = (!extra_off_r.is_empty())
            .then(|| StateMatrix::from_rows("extra_off", &extra_off_r))
            .transpose()?;

        let unscaled: Vec<f64> = if let Some(p) =
            ob.promote_unembed.as_ref().or(spec.promote_unembed.as_ref())
        {
            match ob
                .suppress_unembed
                .as_ref()
                .or(spec.suppress_unembed.as_ref())
            {
                Some(s) => {
                    anyhow::ensure!(p.len() == d && s.len() == d, "promoted and suppressed unembedding rows must match hidden width");
                    p.iter().zip(s).map(|(a, b)| a - b).collect()
                }
                None => p.clone(),
            }
        } else if !ob.target_readout_vector.is_empty() {
            ob.target_readout_vector.clone()
        } else {
            spec.target_readout_vector.clone()
        };
        if unscaled.len() != d {
            bail!(
                "readout vector length ({}) != hidden_dim ({d})",
                unscaled.len()
            );
        }
        if !ob.declared_target_dir.is_empty() {
            let measured = normalize_unit_vec(&unscaled);
            let declared = normalize_unit_vec(&ob.declared_target_dir);
            anyhow::ensure!(measured.zip(declared).is_some_and(|(m, c)| {
                m.len() == c.len() && m.iter().zip(c).all(|(x, y)| (x-y).abs() <= 1e-8)
            }), "readout conflicts with the direction of declared circuit leaf {}", ob.obligation_id);
        }
        let whiten_lam = ob
            .norm_gram_whiten_lambda
            .or(spec.norm_gram_whiten_lambda);
        let scaled: Vec<f64> = match (geom.norm_scale_by_layer.get(&l).or(geom.norm_scale.as_ref()), whiten_lam) {
            // Both sources measure their readout in the residual write basis.
            _ if ob.contrastive_stance.is_some() || matches!(ob.gate_rows, GateRowSource::ScopedSidecar { .. }) => unscaled,
            (Some(sc), Some(lam)) => whiten_readout_against_norm_weight(&unscaled, sc, lam)?,
            (Some(sc), None) => unscaled.iter().zip(sc).map(|(u, s)| u * s).collect(),
            (None, _) => unscaled,
        };
        let raw_dir =
            normalize_unit_vec(&scaled).ok_or_else(|| V2CompilerError::DegenerateProjectedTarget {
                rule: ob.obligation_id.clone(),
                norm: 0.0,
            })?;
        let mut conditioned_dir = if spec.sibling_cov_gamma > 0.0 && !ob_fit_pairs.is_empty() {
            condition_readout_with_sibling_cov(
                &raw_dir,
                &ob_fit_pairs,
                geom.q_protected.as_ref(),
                spec.sibling_cov_gamma,
                spec.sibling_max_nuisance_rank,
            )?
            .0
        } else {
            raw_dir
        };
        let req_exact_zero = ob.require_exact_bf16_zero.unwrap_or(dom_exact_zero);
        anyhow::ensure!(
            ob.write_scale.is_finite() && ob.write_scale != 0.0,
            "obligation {} has an invalid zero or nonfinite write scale",
            ob.obligation_id
        );
        let write_scale = ob.write_scale.abs();
        if ob.write_scale.is_sign_negative() {
            for component in &mut conditioned_dir {
                *component = -*component;
            }
        }
        let ob_wu_down = if ob.contrastive_stance.is_some() {
            geom.w_u_top_basis.clone()
        } else {
            None
        };
        let solver_opts = build_obligation_solver_options(
            spec,
            ob,
            d,
            &fit_mat,
            &ob_fit_pairs,
            geom.q_protected.as_ref(),
            ob_wu_down,
        )?;
        let (slot, audit) = compile_one_category_slot_with_options(
            &ob.obligation_id,
            ord,
            pos0_opt_mat.as_ref(),
            &fit_mat,
            off_mat.as_ref(),
            guard_mat.as_ref(),
            dev_neg_mat.as_ref(),
            &conditioned_dir,
            write_scale,
            req_exact_zero,
            geom.q_protected.as_ref(),
            &solver_opts,
        )?;
        if !req_exact_zero || !audit.exact_zero_ok {
            exact_zero_all = false;
        }
        let on_cal_mat = match pos0_opt_mat.as_ref() {
            Some(p0) => stack_state_matrices("cal_pos0_fit", p0, &fit_mat)?,
            None => fit_mat.clone(),
        };
        let mean_pos_firing = mean_deployed_bf16_firing_l2(&on_cal_mat, &slot)?;
        compiled.push(CompiledObligationRecord {
            obligation: ob.clone(),
            slot,
            conditioned_dir,
            on_cal_mat,
            pos0_opt_mat,
            off_mat,
            extra_off_mat,
            guard_mat,
            dev_neg_mat,
            audit,
            req_exact_zero,
            write_scale,
            solver_opts,
            mean_pos_firing,
            stance_sod_pair: None,
        });
    }

    Ok((compiled, exact_zero_all))
}
